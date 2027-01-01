#!/usr/bin/env bash
set -euo pipefail
patches=$(cd "$(dirname "$0")" && pwd)
site=${1:-$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')}
cd "$site"
if ! sha256sum --status --check "$patches/after.sha256"; then
    sha256sum --check "$patches/before.sha256"
    git apply --check "$patches/split128.diff"
    git apply "$patches/split128.diff"
fi
sha256sum --check "$patches/after.sha256"
