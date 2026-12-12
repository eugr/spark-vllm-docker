#!/bin/bash
# Raise nvidia-cutlass-dsl to the release the installed vLLM's CuTe DSL kernels
# expect. vLLM main pins nvidia-cutlass-dsl[cu13]==4.8.0 and the qwen4_exp,
# kimi_k3, glm5next, ergo and minimax_m3 CuTe kernels call
# `cutlass.memory.SmemAllocator` directly, while the image-wide pin (Dockerfile
# ARG CUTLASS_DSL_VERSION) is 4.7.0, where that class is only exported as
# `cutlass.utils.SmemAllocator`. Every such kernel then dies at compile time
# with `AttributeError: module 'cutlass' has no attribute 'memory'` — for
# Qwen4 during the MTP profile run, i.e. after the weights have loaded.
#
# The bump is applied at launch instead of in the Dockerfile so the B12X images
# keep their tested 4.7.0 pairing: mods/exp-b12x pins that version back for the
# recipes that need it.
set -euo pipefail

TAG="[fix-cutlass-dsl-memory]"
TARGET_VERSION="${CUTLASS_DSL_VERSION:-4.8.0}"
DISTRIBUTIONS=(
    nvidia-cutlass-dsl
    nvidia-cutlass-dsl-libs-base
    nvidia-cutlass-dsl-libs-core
    nvidia-cutlass-dsl-libs-cu13
)

# The exact import surface the CuTe kernels use; vLLM's own compat layer
# (vllm/vllm_flash_attn/cute/compat.py) picks between these two spellings.
api_ready() {
    python3 -c \
        'from cutlass.memory import SmemAllocator, TmemAllocator, get_smem_capacity_in_bytes' \
        >/dev/null 2>&1
}

versions() {
    python3 - "$@" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

for name in sys.argv[1:]:
    try:
        print(f"{name}={version(name)}")
    except PackageNotFoundError:
        print(f"{name}=none")
PY
}

if api_ready; then
    echo "$TAG cutlass.memory already importable ($(versions nvidia-cutlass-dsl)); nothing to do."
    exit 0
fi

echo "$TAG CuTe DSL kernels need cutlass.memory (nvidia-cutlass-dsl >= 4.8); installed:"
versions "${DISTRIBUTIONS[@]}" | sed 's/^/    /'
echo "$TAG installing nvidia-cutlass-dsl[cu13]==${TARGET_VERSION}"

if command -v uv >/dev/null 2>&1; then
    uv pip install -q \
        "nvidia-cutlass-dsl[cu13]==${TARGET_VERSION}" \
        "nvidia-cutlass-dsl-libs-base==${TARGET_VERSION}" \
        "nvidia-cutlass-dsl-libs-core==${TARGET_VERSION}" \
        "nvidia-cutlass-dsl-libs-cu13==${TARGET_VERSION}" \
        || echo "$TAG WARNING: uv pip install returned non-zero"
else
    pip install -q --root-user-action=ignore \
        "nvidia-cutlass-dsl[cu13]==${TARGET_VERSION}" \
        || echo "$TAG WARNING: pip install returned non-zero"
fi

# Drop stale bytecode from the previous release so the new package is what
# Python imports.
DSL_ROOT="$(python3 -c 'from importlib.util import find_spec
spec = find_spec("cutlass")
print(spec.submodule_search_locations[0] if spec and spec.submodule_search_locations else "")' 2>/dev/null || true)"
if [ -n "$DSL_ROOT" ] && [ -d "$DSL_ROOT" ]; then
    find "$DSL_ROOT" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
fi

if ! api_ready; then
    echo "$TAG FAILED: cutlass.memory is still not importable." >&2
    versions "${DISTRIBUTIONS[@]}" | sed 's/^/    /' >&2
    echo "$TAG Check that this node can reach PyPI, or raise CUTLASS_DSL_VERSION in the" >&2
    echo "$TAG Dockerfile and build-and-copy.sh and rebuild the image." >&2
    exit 1
fi

echo "$TAG ready:"
versions "${DISTRIBUTIONS[@]}" | sed 's/^/    /'
