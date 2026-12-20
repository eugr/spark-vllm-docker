"""Prompt chunks' dense EXL3 linears with bf16 GEMM outputs (attention projections, shared expert; not main_proj).

Selected prefill path per linear at >= 1024 rows: x.to(fp16), fused reconstruct (original-basis fp16 W),
hgemm_recon with an fp32 output, then .to(bf16). Here: the same fused reconstruct, W.to(bf16), one bf16 cuBLAS GEMM
writing bf16 (x is bf16 already; bf16 -> fp16 was exact). GB10, one TP2 rank's layer at 3,072 rows: 12.8 -> 8.4 ms;
output error against an fp32 product of the same fp16 W: 1.7e-3 -> 2.4e-3 relative (W rounded to bf16).

SPARK_DENSE_BF16=0 disables; SPARK_DENSE_MIN_ROWS (default 1024: the selected path's fused-reconstruct threshold).
SPARK_DENSE_RECON_BF16=0 keeps exllamav3's fp16 reconstruct plus a W.to(bf16) pass instead of recon_bf16.cu, which
stores the same fused reconstruct in bf16 (8.4 -> 7.1 ms a layer).
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

ENABLED = os.environ.get("SPARK_DENSE_BF16", "1") == "1"
RECON_BF16 = os.environ.get("SPARK_DENSE_RECON_BF16", "1") == "1"
MIN_ROWS = int(os.environ.get("SPARK_DENSE_MIN_ROWS", "1024"))
MAX_N = 32768  # exllamav3's MAX_RECONSTRUCT_SLICE_N: one reconstruct a matrix
OBSERVED = {"calls": 0, "rows": 0, "grouped_calls": 0, "fallback_calls": 0}
_ws: dict = {}


def _buffer(n: int, device, dtype) -> torch.Tensor:
    # Shared experts can run on an auxiliary stream. Most projections write
    # bf16 directly, so reserve an fp16 intermediate only on the fallback.
    key = (device, torch.cuda.current_stream(device).cuda_stream, dtype)
    b = _ws.get(key)
    if b is None or b.numel() < n:
        b = torch.empty((n,), dtype=dtype, device=device)
        _ws[key] = b
    return b[:n]


def usable(x: torch.Tensor, rows: int, lins) -> bool:
    ok = (
        ENABLED
        and rows >= MIN_ROWS
        and x.dtype == torch.bfloat16
        and all(
            l.in_features % 128 == 0
            and l.out_features % 128 == 0
            and l.out_features <= MAX_N
            and l.bias is None
            and float(l.K).is_integer()
            for l in lins
        )
    )
    if not ok and ENABLED and rows >= MIN_ROWS:
        OBSERVED["fallback_calls"] += 1
    return ok


@lru_cache(maxsize=1)
def _recon_ext():
    import exllamav3
    import vllm_exl3_moe
    from torch.utils.cpp_extension import load

    src = Path(os.environ.get("SPARK_PFX_SOURCE", Path(__file__).resolve().parent)) / "recon_bf16.cu"
    xdir = Path(exllamav3.__file__).parent / "exllamav3_ext"
    shim = Path(vllm_exl3_moe.__file__).parent / "csrc" / "tf_shim"
    arch = os.environ.get("EXL3_KERNEL_ARCH", "121")
    h = hashlib.md5(src.read_bytes() + arch.encode()).hexdigest()[:10]
    return load(
        name=f"recon_bf16_{h}",
        sources=[str(src)],
        extra_include_paths=[str(shim), str(xdir)],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
    )


def _weight(lin, device) -> torch.Tensor:
    from exllamav3.ext import exllamav3_ext as ext

    n = lin.in_features * lin.out_features
    wb = _buffer(n, device, torch.bfloat16).view(lin.in_features, lin.out_features)
    if RECON_BF16 and lin.mul1 and not lin.mcg and 2 <= int(lin.K) <= 6:
        _recon_ext().reconstruct_had_bf16(wb, lin.trellis, lin.suh, lin.svh, int(lin.K))
        return wb
    w = _buffer(n, device, torch.half).view(lin.in_features, lin.out_features)
    ext.reconstruct_had_slice(w, lin.trellis, lin.suh, lin.svh, lin.K, lin.mcg, lin.mul1, 0)
    wb.copy_(w)
    return wb


def forward(lins, x: torch.Tensor) -> torch.Tensor:
    rows = x.numel() // x.shape[-1]
    x2 = x.reshape(rows, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    outs = [torch.mm(x2, _weight(l, x.device)) for l in lins]
    y = outs[0] if len(outs) == 1 else torch.cat(outs, -1)
    OBSERVED["calls"] += 1
    OBSERVED["rows"] += rows
    return y.reshape(*x.shape[:-1], -1)


def grouped(lins, o_rot: torch.Tensor) -> torch.Tensor:
    """[T, G, in] -> [T, G, out]: wo_a's per-group linears."""
    out = torch.stack([torch.mm(o_rot[:, i], _weight(l, o_rot.device)) for i, l in enumerate(lins)], 1)
    OBSERVED["grouped_calls"] += 1
    OBSERVED["rows"] += o_rot.shape[0]
    return out
