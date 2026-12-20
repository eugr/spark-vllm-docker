"""Prompt chunks' routed experts through pfx.cu (decode-into-registers EXL3 MoE kernels at DeepSeek-V4.1 TP2 shapes).

Selected TensorFold prompt path at a 3,068-row chunk, one rank: 23-28 ms a layer. pfx: 17-23 ms, the same inputs
(relative L2 1.7e-3 against it: bf16 slot outputs; deterministic). tf_prompt.routed() hands chunks of at least
MIN_ROWS rows here while ENABLED; smaller chunks keep TensorFold's rows kernel.

SPARK_PFX=0 disables; SPARK_PFX_MIN_ROWS (default 1025, the rows at which the selected path takes its mma kernel);
SPARK_PFX_VG / SPARK_PFX_VD pick pfx.cu's gate/up and down variants. SPARK_PFX_SOURCE: the directory holding pfx.cu.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

ENABLED = os.environ.get("SPARK_PFX", "1") == "1"
MIN_ROWS = int(os.environ.get("SPARK_PFX_MIN_ROWS", "1025"))
VG = int(os.environ.get("SPARK_PFX_VG", "1"))
VD = int(os.environ.get("SPARK_PFX_VD", "3"))
ROWS = 64  # pfx.cu's member rows a program (work-list groups)
OBSERVED = {"calls": 0, "rows": 0, "fallback_calls": 0}


def source_dir() -> Path:
    return Path(os.environ.get("SPARK_PFX_SOURCE", Path(__file__).resolve().parent))


@lru_cache(maxsize=1)
def extension():
    import vllm_exl3_moe
    from torch.utils.cpp_extension import load

    csrc = Path(vllm_exl3_moe.__file__).parent / "csrc"
    src = source_dir() / "pfx.cu"
    arch = os.environ.get("PFX_ARCH", os.environ.get("EXL3_KERNEL_ARCH", "121"))
    h = hashlib.md5(
        src.read_bytes() + (csrc / "tf_experts" / "experts_grouped.cuh").read_bytes() + arch.encode()
    )
    return load(
        name=f"pfx_{h.hexdigest()[:10]}",
        sources=[str(src)],
        extra_include_paths=[str(csrc / "tf_experts"), str(csrc / "tf_shim")],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
        verbose=bool(os.environ.get("PFX_VERBOSE")),
    )


def usable(x: torch.Tensor, ex, m: int) -> bool:
    return (
        ENABLED
        and m >= MIN_ROWS
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and ex.width % 128 == 0
        and ex.dims % 256 == 0
        and ex.dims % 64 == 0
        and ex.width % 64 == 0
        and ex.cb == 2
        and ex.k2_gu[0] >= 4
        and ex.k2_gu[1] <= 10
        and ex.k2_d[0] >= 4
        and ex.k2_d[1] <= 10
        and getattr(ex, "aligned16", False)
    )


def routed(
    x: torch.Tensor, pick: torch.Tensor, wts: torch.Tensor, ex, s, R: int, limit: float
) -> torch.Tensor:
    """bf16 [R, D]: the wts-weighted sum of the routed slots (pick >= E skipped), pfx's arithmetic."""
    from vllm_exl3_moe import tf_experts as T

    P_ = extension()
    ext = T._ext()
    D, I, E, slots = ex.dims, ex.width, ex.count, s.slots
    P = R * slots
    ids, _ = s.window(R)
    maxu = ids.shape[0]
    maxm = -(-R // 32) * 32
    members = s.members_buf[: maxu * maxm].view(maxu, maxm)
    ext.group_count(pick, s.counts, R, slots, E)
    ext.group_place(pick, s.counts, ids, s.count, members, R, slots, E)
    work = torch.empty(((P + maxu * (ROWS - 1)) // ROWS, 2), dtype=torch.int32, device=x.device)
    ext.work_list(s.counts, ids, s.count, work, ROWS, s.no_work, ROWS)
    strided = any(not t.is_contiguous() for t in (ex.suh_g, ex.suh_u))
    if s.xg is None:
        s.xg = torch.zeros((s.rows * slots, D), dtype=torch.float16, device=x.device)
        s.xu = torch.zeros((s.rows * slots, D), dtype=torch.float16, device=x.device)
    sign_ext = ext
    if strided:
        from spark_sign_views import extension as sign_views

        sign_ext = sign_views()
    sign_ext.rot_in(x, x.stride(0), pick, ex.suh_g, ex.suh_u, s.xg, s.xu, R, D, slots, E)
    P_.gateup(
        s.xg,
        s.xu,
        ex.gate_ptr,
        ex.up_ptr,
        ex.gate_k2,
        ex.up_k2,
        ids,
        s.count,
        members,
        work,
        ex.svh_g,
        ex.svh_u,
        ex.suh_d,
        s.xd,
        D,
        I,
        slots,
        float(limit),
        ex.k2_gu[1],
        VG,
    )
    # gateup finished reading xg on this stream. Down reads xd and writes a
    # complete bf16 row for every live slot; combine skips the other slots.
    # The next rot_in overwrites every live slot before gateup reads it.
    Y = s.xg[:P].view(torch.bfloat16)
    P_.down(
        s.xd,
        ex.down_ptr,
        ex.down_k2,
        ids,
        s.count,
        members,
        work,
        ex.svh_d,
        wts,
        Y,
        I,
        D,
        slots,
        ex.k2_d[1],
        VD,
    )
    out = torch.empty((R, D), dtype=torch.bfloat16, device=x.device)
    P_.combine_bf16(Y, pick, out, R, D, slots, E)
    OBSERVED["calls"] += 1
    OBSERVED["rows"] += R
    return out
