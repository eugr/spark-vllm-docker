#!/bin/bash
# DeepSeek-V4.1-Flash-1214 EXL3 dual-Spark runtime stack.
#
# Vendored from avifenesh/drinkme (Apache-2.0), branch serve/deepseek-1214-spark,
# commit 81b99921c5c4a6fc129dd4104ff96f83fa7b2c50, recipes/deepseek-1214-spark/.
# See README.md in this directory for attribution and licensing.
#
# Requirements:
#   - Image: ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark pinned to
#     digest 5817414f92e9bec0406dfc4575e16b282209f0cb1ead16fe53d51bac7ac9e9e4
#     (tag sha256-5817414f...). The sha256 manifests below fail closed on any
#     other source tree.
#   - Model: the model directory must be mounted read-only at /model
#     (-v <dir>:/model:ro) and contain the EXL3 checkpoint plus the native
#     Engram shards model-00047/00048-of-00048.safetensors.
set -euo pipefail

MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE_PACKAGES="/usr/local/lib/python3.12/dist-packages"
KERNEL_STAGING="/opt/dsv41-1214-spark"

echo "=== DeepSeek-V4.1-Flash-1214 EXL3 Spark mod ==="

# 1. Fail closed unless the installed sources match the pinned image build.
if ! (cd "$SITE_PACKAGES" && sha256sum --quiet -c "$MOD_DIR/before.sha256"); then
    echo "[dsv41-1214] Image source check failed." >&2
    echo "[dsv41-1214] This mod pins ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark:sha256-5817414f92e9bec0406dfc4575e16b282209f0cb1ead16fe53d51bac7ac9e9e4." >&2
    exit 1
fi

# 2. Apply the six patch groups in order (forward only, no fuzz).
for patch_file in "$MOD_DIR"/patches/*.patch; do
    patch --quiet --batch --forward --fuzz=0 -p1 -d "$SITE_PACKAGES" < "$patch_file"
done

# 3. Prove the patched tree matches the expected post-patch sources.
if ! (cd "$SITE_PACKAGES" && sha256sum --quiet -c "$MOD_DIR/after.sha256"); then
    echo "[dsv41-1214] Post-patch source check failed." >&2
    exit 1
fi

# 4. Stable source mtimes let Ninja reuse the matching prebuilt JIT modules
#    across launches instead of rebuilding on every container start.
touch -d @1767225600 \
    "$SITE_PACKAGES/vllm_exl3_moe/csrc/exl3_mrow.cu" \
    "$SITE_PACKAGES/vllm_exl3_moe/csrc/exl3_rdma.cu" \
    "$SITE_PACKAGES/vllm_exl3_moe/csrc/exl3_smoe.cu"

# 5. Install the Spark kernel modules and their CUDA/C++ sources at a stable
#    path (the recipe env points SPARK_PFX_SOURCE/SPARK_SIGN_SOURCE_DIR here).
cp "$MOD_DIR/kernels/spark_dense.py" \
   "$MOD_DIR/kernels/spark_pfx.py" \
   "$MOD_DIR/kernels/spark_sign_views.py" \
   "$SITE_PACKAGES"/
mkdir -p "$KERNEL_STAGING/kernels"
cp -R "$MOD_DIR/kernels/spark_pfx" "$MOD_DIR/kernels/spark_signs" "$KERNEL_STAGING/kernels/"

# 6. Install the pinned 1214 prompt encoder from the mounted model directory.
if [ ! -f /model/encoding/encoding.py ]; then
    echo "[dsv41-1214] /model/encoding/encoding.py is missing." >&2
    echo "[dsv41-1214] Mount the model directory read-only at /model, e.g.:" >&2
    echo "  -v \$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw:/model:ro" >&2
    exit 1
fi
if ! echo 'bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f  /model/encoding/encoding.py' | sha256sum --quiet -c -; then
    echo "[dsv41-1214] /model/encoding/encoding.py does not match the pinned 1214 encoder." >&2
    exit 1
fi
cp /model/encoding/encoding.py "$SITE_PACKAGES/vllm/tokenizers/deepseek_v41_encoding.py"
patch --quiet --batch --forward --fuzz=0 -p1 -d "$SITE_PACKAGES" < "$MOD_DIR/encoder/sanitize-image-placeholder.patch"

# 7. FlashInfer sparse-MLA decode table for sm_121 (FLASHINFER_AUTOTUNE_DIR).
mkdir -p /opt/fi_dec16
cp /opt/dsv41/recipe/data/flashinfer/sparse_mla_sm120_cpb.gb10_dec16.json \
   /opt/fi_dec16/sparse_mla_sm120_cpb.json

# 8. Compile the JIT extensions and run the bit-exactness scratch check before
#    the engine loads ~95 GiB of weights, so nvcc has room on GB10 unified
#    memory. Builds cache under TORCH_EXTENSIONS_DIR (the recipe points it at
#    the host-mounted vLLM cache); the first launch on a node pays the
#    compile (~5 minutes per Spark), later launches reuse it.
python3 "$MOD_DIR/prebuild.py"

echo "[dsv41-1214] verified image sources, applied 6 patch groups, installed kernels and the pinned prompt encoder"
