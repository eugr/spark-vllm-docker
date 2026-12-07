#!/usr/bin/env bash
set -euo pipefail
patches=$(cd "$(dirname "$0")" && pwd)
site=${1:-$(python3 -c 'from importlib.util import find_spec;from pathlib import Path;print(Path(find_spec("vllm").origin).parent.parent)')}
cd "$site"
apply_one() {
    local name=$1
    shift
    if git apply -R --check "$@" "$patches/$name.diff" 2>/dev/null; then
        echo "$name already applied"
    else
        git apply --check "$@" "$patches/$name.diff"
        git apply "$@" "$patches/$name.diff"
    fi
}
apply_one 71242 --include=vllm/models/qwen4_exp/common/qsa_indexer.py
apply_one body
