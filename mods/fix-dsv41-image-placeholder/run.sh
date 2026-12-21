#!/bin/bash
set -euo pipefail

PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-/usr/local/lib/python3.12/dist-packages}}"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="$MOD_DIR/sanitize-image-placeholder.patch"
TARGET="$PYTHON_ROOT/vllm/tokenizers/deepseek_v41_encoding.py"
PREFIX="[fix-dsv41-image-placeholder]"

if ! command -v git >/dev/null 2>&1; then
    echo "$PREFIX git is required to apply this mod." >&2
    exit 1
fi

if [ ! -f "$TARGET" ]; then
    echo "$PREFIX DeepSeek-V4.1 encoder not found at $TARGET" >&2
    exit 1
fi

cd "$PYTHON_ROOT"

if git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "$PREFIX Patch is already applied; skipping."
elif git apply --check "$PATCH_FILE"; then
    git apply "$PATCH_FILE"
    echo "$PREFIX Applied DeepSeek-V4.1 image-placeholder sanitize patch (jundot/omlx#3591)."
else
    echo "$PREFIX Patch could not be applied to $TARGET." >&2
    echo "$PREFIX Expected the pinned DeepSeek-V4.1-Flash-1214 prompt encoder." >&2
    exit 1
fi
