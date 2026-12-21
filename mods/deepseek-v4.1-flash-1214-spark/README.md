# DeepSeek-V4.1-Flash-1214 EXL3 dual-Spark stack

The vendored runtime stack that makes a pinned EXL3-capable vLLM image serve
DeepSeek-V4.1-Flash-1214 on a dual DGX Spark (2x GB10) cluster. It has two
consumers:

1. **Build time (primary)** — the regular `Dockerfile`'s runner stage bakes
   this directory's patches, kernels, encoder, and `prebuild_image.py` into
   the `vllm-node-dsv41-exl3` image when the build's vLLM tree is the pinned
   commit `6e517b15c1833cf72a7f557ee32524d98682e617` (self-gating: the
   builder applies the series only on that tree, and the runner builds the
   EXL3 components only when the wheel's `.vllm-commit` matches; see
   `docker/patches/dsv41-exl3/`). The six patch groups are applied with GNU
   `patch --forward --fuzz=0` and verified against the `before/after.sha256`
   manifests with the three files the regular lane's own builder patches
   legitimately change excluded (`docker/patches/dsv41-exl3/manifest-exclusions.txt`);
   the excluded files stay fail-closed through patch's own context matching.
   The regular build's vLLM series also carries six compatible sudoingX v2.1
   patches from `docker/patches/dsv41-exl3/vllm/` (0023, 0024, 0027, 0028,
   0032, 0038; 0038 is context-rebased onto this subset with its payload
   unchanged); they touch none of the 26 manifest files, so `before.sha256`,
   `after.sha256`, and `manifest-exclusions.txt` are unchanged and the six
   patch groups still apply (see
   `docs/research/deepseek-v4.1-more-patches.md`). The runtime fallback on
   the published Sybil image keeps that image's v1.1 series and matching
   manifests.
   The kernel modules and sources are installed at stable paths, the pinned
   1214 prompt encoder is installed, and `prebuild_image.py` precompiles the
   JIT extensions into the image-baked cache.
   `recipes/deepseek-v4.1-flash-1214.yaml` uses this flow.
2. **Runtime (fallback)** — `run.sh` applies the same steps at container
   start (with the full, unfiltered manifest verification) for the
   alternative flow that pulls the published
   `ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark` image instead of
   building one.

The native `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint (~475 GiB, ~189 GiB
of it Engram tables) cannot fit two 128 GB Sparks: with the Engram tables on
NVMe the resident weights are still ~143-145 GiB per TP2 rank against ~121.7 GiB
usable memory. This stack therefore serves the EXL3 trellis quantization
(`Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw`, ~190 GiB core weights) plus
the two native Engram shards from `deepseek-ai/DeepSeek-V4.1-Flash-1214`.

## What the stack does

Applied in order (at image build or container start):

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
   `/opt/dsv41-1214-spark/kernels/` (`SPARK_PFX_SOURCE`/`SPARK_SIGN_SOURCE_DIR`
   point there; the lane image sets both).
6. Installs the pinned 1214 prompt encoder and applies
   `encoder/sanitize-image-placeholder.patch` (adapted from `jundot/omlx`
   PR #4011 / issue #3591) so literal `<｜deepseek_image｜>` text in message
   content, `reasoning_content`, or list-content text blocks is replaced with
   `[image]` instead of raising a `400` error, while real image content blocks
   keep their special span and `encode_messages` avoids mutating caller-owned
   message dicts. `encoding.py` and `encoder.sha256` remain verbatim. Runtime
   flow: copies `/model/encoding/encoding.py` (sha256-checked) into the vLLM
   package and patches it. Build flow: installs the vendored
   `encoder/encoding.py` (same sha256, verified at build time) and patches it.
7. Installs the sm_121 FlashInfer sparse-MLA decode table at
   `/opt/fi_dec16/sparse_mla_sm120_cpb.json` (`FLASHINFER_AUTOTUNE_DIR`).
8. Compiles the JIT extensions (plugin kernels, Engram disk reader, Spark
   kernels) before the engine loads ~95 GiB of weights, so nvcc has headroom
   on unified memory. Build flow: `prebuild_image.py` compiles everything into
   the image-baked `TORCH_EXTENSIONS_DIR` (no GPU needed). Runtime flow:
   `prebuild.py` additionally runs `check_scratch.py`, a bit-exactness check of
   the prompt kernels against the reference path, which needs a GPU and the
   mounted model (`/model/exl3_moe_plan.json`,
   `/model/model-exl3-L00.safetensors`).

## Requirements

Runtime flow only:

- **Image**: `ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark` pinned to
  digest `5817414f92e9bec0406dfc4575e16b282209f0cb1ead16fe53d51bac7ac9e9e4`
  (tag `sha256-5817414f...`). The image stacks vLLM main
  `6e517b15c1833cf72a7f557ee32524d98682e617` compiled for `12.1a`, ExLlamaV3
  v1.6.0 `151539c77abc7ab7425d30da7a4e8e3c5c154e7b`, and the sudoingX
  `vllm_exl3_moe` plugin (`cc59c3609e8e671418f39eb92aa16b0e4f770b77`). It is
  linux/arm64 only. The lane image (`vllm-node-dsv41-exl3`) reproduces this
  stack from checksum-pinned archives and adds the layer below.
- **Model directory** mounted read-only at `/model` containing:
  - `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (all files), and
  - `model-00047-of-00048.safetensors` + `model-00048-of-00048.safetensors`
    from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (the ~203 GB Engram tables),
    placed in the same directory.
  About 407 GB per Spark. `encoding/encoding.py` must match the pinned sha256;
  a different 1214 revision will fail the check by design.
- **Hardware**: two DGX Sparks (GB10) with a RoCE link, ~112 GiB
  `MemAvailable` per idle node, local NVMe for the weights.
- **RoCE GID**: `recipes/deepseek-v4.1-flash-1214.yaml` sets
  `EXL3_RDMA_GID=1` so the two-device EXL3 RDMA all-reduce uses the link-local
  RoCEv2 GID present on both twin functions of the active port. Only the
  primary function carries IPv4 GID 3 (the plugin's default), which fails with
  `transport retry counter exceeded` when both twins are named. The recipe
  sets it, and autodiscovery saves `CONTAINER_EXL3_RDMA_GID=1` in `.env`; set
  the same variable in the runtime-mod flow. `-e EXL3_RDMA_DEVICES=...` can
  select a single device instead.

## Provenance and licensing

Vendored verbatim (except `run.sh` and `prebuild_image.py`, which adapt
upstream's `install.sh`, `build`/prebuild step, and `prebuild.py` to this
repository's flows) from:

- https://github.com/avifenesh/drinkme, branch `serve/deepseek-1214-spark`,
  commit `81b99921c5c4a6fc129dd4104ff96f83fa7b2c50`,
  `recipes/deepseek-1214-spark/` (patches, kernels, `prebuild.py`,
  `check_scratch.py`, `before.sha256`, `after.sha256`, NOTICE files), and
  `encoding/encoding.py` from the `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw`
  checkpoint (sha256 `bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f`).

The drinkme recipe tree is Apache-2.0 (see `LICENSE.apache-2.0`). The vendored
`NOTICE` and `NOTICE.tensorfold` carry the upstream sudoingX/TensorFold
attribution; `LICENSE.exllamav3` is the ExLlamaV3 MIT notice for the kernel
headers the plugins reference. The model checkpoint and the native Engram
shards are DeepSeek's under MIT and are not redistributed here. The encoder
file is DeepSeek's reference encoding code (MIT).
