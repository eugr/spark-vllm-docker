"""Compare prompt buffer reuse with separate outputs before serving."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import spark_dense
import spark_pfx
import torch
from safetensors import safe_open
from vllm_exl3_moe import tf_experts, tf_prompt
from vllm_exl3_moe.bank import Exl3Bank
from vllm_exl3_moe.plan import ExpertBits, LayerPlan


def sample_bank(rank):
    layer = json.loads(Path("/model/exl3_moe_plan.json").read_text())["layers"]["0"]
    experts = [6, 16, 5, 0, 1, 250, 7, 2]  # every layer-zero pair of gate/up and down rates
    bits = [ExpertBits(int(layer["k"][i]), int(layer["k_down"][i])) for i in experts]
    bank = Exl3Bank(LayerPlan.build(0, bits), 5120, 2304, 2, rank)
    bank.allocate("cuda")
    with safe_open("/model/model-exl3-L00.safetensors", framework="pt", device="cpu") as f:
        for index, expert in enumerate(experts):
            for proj in ("w1", "w2", "w3"):
                for kind in ("trellis", "suh", "svh"):
                    key = f"layers.0.ffn.experts.{expert}.{proj}.{kind}"
                    bank.load_piece(kind, proj, index, f.get_tensor(key))
    return bank


def check_prompt(bank):
    ex = tf_prompt.tables(bank, False, True)
    d, slots, rows = ex.dims, 6, 3072
    x = torch.randn((rows, d), device="cuda", dtype=torch.bfloat16)
    pick = torch.rand((rows, ex.count), device="cuda").topk(slots).indices.int()
    pick[::13, 0] = ex.count
    pick[::101] = ex.count
    weights = torch.rand((rows, slots), device="cuda").softmax(-1)
    scratch = tf_experts.Scratch(ex, rows, slots, device=x.device, prompt=True)
    separate = tf_experts.Scratch(ex, rows, slots, device=x.device, prompt=True)
    separate.z = torch.zeros(rows * slots * tf_experts.prompt_z(d, ex.width), device=x.device)
    original = spark_pfx.extension()

    def down(xd, ptr, k2, ids, count, members, work, svh, wts, y, *shape):
        # Replay the former output layout. The next kernel reads this buffer
        # instead of xg, so a stale dependency on either buffer is observable.
        original.down(
            xd, ptr, k2, ids, count, members, work, svh, wts, separate.z.view(torch.bfloat16), *shape
        )

    def combine(y, *args):
        original.combine_bf16(separate.z.view(torch.bfloat16), *args)

    control = SimpleNamespace(gateup=original.gateup, down=down, combine_bf16=combine)
    for n in (3072, 65, 1025, 1024, 3067):
        args = (x[:n], pick[:n], weights[:n], ex)
        if spark_pfx.usable(x, ex, n):
            actual = spark_pfx.routed(*args, scratch, n, 7.0)
            with patch.object(spark_pfx, "extension", return_value=control):
                reference = spark_pfx.routed(*args, separate, n, 7.0)
            if n == rows:
                assert scratch.z.numel() == 0
        else:
            opts = {"prompt": True, "kernel": "rows", "prompt_group": 1, "limit": 7.0}
            actual = tf_experts.routed(*args, scratch, None, n, **opts)
            reference = tf_experts.routed(*args, separate, None, n, **opts)
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
        assert (
            torch.isfinite(actual).all() and actual.abs().max() > 0 and actual[::101].count_nonzero() == 0
        )
    assert scratch.z.numel() <= 1024 * slots * d
    return separate.z.nbytes - scratch.z.nbytes


def check_dense(bank):
    trellis, suh, svh, k = bank.views(0)[0]
    lin = SimpleNamespace(
        trellis=trellis,
        suh=suh,
        svh=svh,
        K=k,
        mul1=True,
        mcg=False,
        in_features=5120,
        out_features=1152,
    )
    device = trellis.device
    w = spark_dense._weight(lin, device)
    ref = torch.empty_like(w)
    spark_dense._recon_ext().reconstruct_had_bf16(ref, trellis, suh, svh, int(k))
    assert torch.equal(w, ref) and torch.isfinite(w).all()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        aux = spark_dense._weight(lin, device)
        assert aux.data_ptr() != w.data_ptr() and torch.equal(aux, ref)


def main():
    torch.manual_seed(1214)
    banks = [sample_bank(rank) for rank in range(2)]
    for rank, bank in enumerate(banks):
        saved = check_prompt(bank)
        check_dense(bank)
        print(
            f"Rank {rank}: prompt outputs bit-identical; {saved} fewer scratch bytes; dense streams isolated."
        )


if __name__ == "__main__":
    main()
