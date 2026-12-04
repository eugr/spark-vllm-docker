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
if git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "[qwen4] Runtime patch is already applied."
elif git apply --check "$PATCH_FILE"; then
    git apply "$PATCH_FILE"
    echo "[qwen4] Applied checkpoint and chat support."
else
    echo "[qwen4] Runtime patch does not match the installed vLLM." >&2
    exit 1
fi
