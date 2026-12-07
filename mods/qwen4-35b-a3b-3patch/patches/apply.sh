#!/usr/bin/env bash
# Verify and apply the three vLLM patches to the installed vllm package. Run it inside the
# container. Running it twice is safe: an applied patch is detected and skipped.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq --no-install-recommends git >/dev/null; }
site=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')
(cd "$p" && sha256sum --quiet -c SHA256SUMS)
bash "$p/s1-c/apply.sh" "$site"
(cd "$site" && sha256sum --quiet -c "$p/s1-c/replay.sha256")
bash "$p/w5-02-split128/apply.sh" "$site"
(cd "$site" && { git apply -R --check "$p/w5-07-sync-fix/noobserve.diff" 2>/dev/null || git apply "$p/w5-07-sync-fix/noobserve.diff"; })
echo "All three patches verified and applied."
