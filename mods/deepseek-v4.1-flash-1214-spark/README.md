# DeepSeek-V4.1-Flash-1214 EXL3 dual-Spark stack

Runtime mod that turns the pinned Sybil/sudoingX serving image into a working
DeepSeek-V4.1-Flash-1214 EXL3 server for a dual DGX Spark (2x GB10) cluster.
Used by `recipes/deepseek-v4.1-flash-1214.yaml`.

The native `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint (~475 GiB, ~189 GiB
of it Engram tables) cannot fit two 128 GB Sparks: with the Engram tables on
NVMe the resident weights are still ~143-145 GiB per TP2 rank against ~121.7 GiB
usable memory. This recipe therefore serves the EXL3 trellis quantization
(`Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw`, ~190 GiB core weights) plus
the two native Engram shards from `deepseek-ai/DeepSeek-V4.1-Flash-1214`.

## What it does

Applied to a freshly created container, in order:

1. Verifies the installed vLLM/plugin sources against `before.sha256` (fails
   closed on any image other than the pinned one).
2. Applies the six vendored patch groups with `patch -p1 --forward --fuzz=0`:
   - `01-rank-block.patch` — rank-block loader for the split EXL3 gate/up
     projections (stock vLLM cannot read this layout);
   - `02-chat-1214.patch` — 1214 chat/tokenizer compatibility (the 1214
     `tokenize_prompt` control-token boundaries);
   - `03-memory.patch`, `04-prefill.patch`, `05-decode.patch`,
     `06-transport.patch` — memory layout, prompt kernels, decode and
     transport fixes measured by upstream.
3. Verifies the patched tree against `after.sha256`.
4. Normalizes the `vllm_exl3_moe` CUDA source mtimes so the Ninja/JIT cache is
   reused across launches.
5. Installs the Spark kernel modules (`spark_dense.py`, `spark_pfx.py`,
   `spark_sign_views.py`) into site-packages and their CUDA/C++ sources under
   `/opt/dsv41-1214-spark/kernels/` (the recipe env points
   `SPARK_PFX_SOURCE`/`SPARK_SIGN_SOURCE_DIR` there).
6. Installs the pinned 1214 prompt encoder from `/model/encoding/encoding.py`
   (sha256-checked) as `vllm/tokenizers/deepseek_v41_encoding.py`.
7. Installs the sm_121 FlashInfer sparse-MLA decode table at
   `/opt/fi_dec16/sparse_mla_sm120_cpb.json` (the recipe sets
   `FLASHINFER_AUTOTUNE_DIR=/opt/fi_dec16`).
8. Runs `prebuild.py`: JIT-compiles all extensions (plugin kernels, Engram disk
   reader, Spark kernels) and runs `check_scratch.py`, a bit-exactness check of
   the prompt kernels against the reference path. Compilation happens before
   the engine loads weights so nvcc has headroom on unified memory. Builds
   cache under `TORCH_EXTENSIONS_DIR`; the recipe points it at the host-mounted
   `~/.cache/vllm/torch_extensions`, so only the first launch on a node pays
   the ~5-minute compile.

`check_scratch.py` reads `/model/exl3_moe_plan.json` and
`/model/model-exl3-L00.safetensors`, so the model mount must exist when the mod
runs. The mod fails fast with instructions if `/model` is missing.

## Requirements

- **Image**: `ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark` pinned to
  digest `5817414f92e9bec0406dfc4575e16b282209f0cb1ead16fe53d51bac7ac9e9e4`
  (tag `sha256-5817414f...`). The image stacks vLLM main
  `6e517b15c1833cf72a7f557ee32524d98682e617` compiled for `12.1a`, ExLlamaV3
  v1.6.0 `151539c77abc7ab7425d30da7a4e8e3c5c154e7b`, and the sudoingX
  `vllm_exl3_moe` plugin (`cc59c3609e8e671418f39eb92aa16b0e4f770b77`). It is
  linux/arm64 only.
- **Model directory** mounted read-only at `/model` containing:
  - `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (all files), and
  - `model-00047-of-00048.safetensors` + `model-00048-of-00048.safetensors`
    from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (the ~203 GB Engram tables),
    placed in the same directory.
  About 407 GB per Spark. `encoding/encoding.py` must match the pinned sha256
  in `run.sh`; a different 1214 revision will fail the check by design.
- **Hardware**: two DGX Sparks (GB10) with a RoCE link, ~112 GiB
  `MemAvailable` per idle node, local NVMe for the weights.

## Provenance and licensing

Vendored verbatim (except `run.sh`, which adapts upstream's `install.sh` plus
the `build`/prebuild step to this repository's mod flow) from:

- https://github.com/avifenesh/drinkme, branch `serve/deepseek-1214-spark`,
  commit `81b99921c5c4a6fc129dd4104ff96f83fa7b2c50`,
  `recipes/deepseek-1214-spark/` (patches, kernels, `prebuild.py`,
  `check_scratch.py`, `before.sha256`, `after.sha256`, NOTICE files).

The drinkme recipe tree is Apache-2.0 (see `LICENSE.apache-2.0`). The vendored
`NOTICE` and `NOTICE.tensorfold` carry the upstream sudoingX/TensorFold
attribution; `LICENSE.exllamav3` is the ExLlamaV3 MIT notice for the kernel
headers the plugins reference. The model checkpoint and the native Engram
shards are DeepSeek's under MIT and are not redistributed here.
