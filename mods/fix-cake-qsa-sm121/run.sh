#!/bin/bash
set -euo pipefail

# Let FlashInfer's experimental Cake QSA NVFP4 decode run on compute capability 12.1
# (GB10 / DGX Spark), so Qwen4 MoE can serve with --kv-cache-dtype nvfp4.
#
# The package exports sm_120a (RTX PRO 6000 Blackwell) but maps capabilities exactly,
# so 12.1 is reported unsupported and vLLM fails with "QSA NVFP4 on SM12x requires
# cake_qsa_nvfp4 kernel sources". 12.1, like 12.0, has no tcgen05 and no tensor memory,
# so it takes the same SM80-style mma.sync program. This mod maps (12, 1) to that
# variant, compiles it for compute_121a, and drops the sm_120a prebuilt libraries so
# FlashInfer JIT-builds them (cached in ~/.cache/flashinfer, a few minutes on first use).

PREFIX="[fix-cake-qsa-sm121]"

python3 - "$PREFIX" <<'PY'
import json, pathlib, sys

prefix = sys.argv[1]
try:
    import flashinfer.experimental.cake_qsa_nvfp4 as pkg
except ImportError:
    print(f"{prefix} flashinfer.experimental.cake_qsa_nvfp4 not found; nothing to do")
    sys.exit(0)

d = pathlib.Path(pkg.__file__).parent
jit = d / "cake_jit.py"
src = jit.read_text()
anchor = '    (12, 0): "sm_120a",\n'
if "(12, 1):" in src:
    print(f"{prefix} capability (12, 1) already mapped")
elif anchor not in src:
    sys.exit(f"{prefix} ARCH_BY_CAPABILITY entry for (12, 0) not found; package layout changed")
else:
    jit.write_text(src.replace(anchor, anchor + '    (12, 1): "sm_120a",  # GB10: same mma.sync program, built for compute_121a\n', 1))
    print(f"{prefix} mapped capability (12, 1) to the sm_120a program")

bj = d / "build.json"
cfg = json.loads(bj.read_text())
flags = ["-gencode=arch=compute_121a,code=sm_121a"]
if cfg["arch_flags"].get("sm_120a") != flags:
    cfg["arch_flags"]["sm_120a"] = flags
    bj.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{prefix} sm_120a program now compiles for compute_121a")

aot = d / "aot"
removed = [p.name for p in aot.glob("*_sm_120a.so")]
for name in removed:
    (aot / name).unlink()
info = aot / "build_info.json"
if info.is_file():
    bi = json.loads(info.read_text())
    if "sm_120a" in bi.get("arches", []):
        bi["arches"] = [a for a in bi["arches"] if a != "sm_120a"]
        info.write_text(json.dumps(bi, indent=2) + "\n")
if removed:
    print(f"{prefix} removed {len(removed)} sm_120a prebuilt libraries (JIT-built instead)")
PY
