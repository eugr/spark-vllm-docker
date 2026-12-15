#!/bin/bash
set -euo pipefail

MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="$MOD_DIR/qwen4-runtime.patch"

# Resolve the installed package without importing vLLM or initializing CUDA.
SITE_PACKAGES="$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("vllm")
if spec is None or not spec.origin:
    raise SystemExit("[qwen4] vLLM is not installed for python3.")
print(Path(spec.origin).parent.parent)
PY
)"

cd "$SITE_PACKAGES"

# The baked qwen4_exp CuTe-DSL kernels need cutlass.memory, absent in the
# image-pinned nvidia-cutlass-dsl 4.7.0. Upgrade minimally to 4.8.0 (idempotent).
if ! python3 -c 'import cutlass,sys; sys.exit(0 if hasattr(cutlass, "memory") else 1)' 2>/dev/null; then
    echo "[qwen4] nvidia-cutlass-dsl 4.7.0 lacks cutlass.memory; upgrading to 4.8.0..."
    pip install -q "nvidia-cutlass-dsl[cu13]==4.8.0" 2>&1 | grep -v "pip as the .root. user" || true
    python3 -c 'import cutlass,sys; sys.exit(0 if hasattr(cutlass, "memory") else 1)'         || { echo "[qwen4] DSL upgrade failed - cutlass.memory still missing" >&2; exit 1; }
    echo "[qwen4] nvidia-cutlass-dsl upgraded OK."
fi
if git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "[qwen4] Runtime patch is already applied."
elif [ -f "$SITE_PACKAGES/vllm/parser/qwen4.py" ] &&      grep -q Qwen4MoeForConditionalGeneration "$SITE_PACKAGES/vllm/config/engram.py"; then
    echo "[qwen4] Support already present in image; skipping runtime patch."
elif git apply --check "$PATCH_FILE"; then
    git apply "$PATCH_FILE"
    echo "[qwen4] Applied checkpoint and chat support."
else
    echo "[qwen4] Runtime patch does not match the installed vLLM." >&2
    exit 1
fi
