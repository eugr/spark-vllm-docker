# docker/patches/dsv41-exl3

Build-time patch assets for the DeepSeek-V4.1-Flash EXL3 stack on the regular
(`vllm-node`) lane. There is no separate Dockerfile lane and no enable flag:
the regular `Dockerfile` applies this series and builds the EXL3 components
only when the build's vLLM tree is the pinned commit the stack is anchored to.

## Trigger

Self-gating on the checked-out tree. The builder stage applies this series
only when `git rev-parse HEAD` equals the pinned commit
`6e517b15c1833cf72a7f557ee32524d98682e617` from the upstream
`vllm-project/vllm` repository (`ARG DSV41_EXL3_VLLM_PIN`, declared
identically in both stages), and records that requested commit in
`/workspace/.dsv41-exl3-commit` before the series' patch commits move HEAD.
The dump-refs step copies the marker into the wheel set, and the runner stage
builds the EXL3 components only when the wheel set carries
`.dsv41-exl3-commit` equal to the pin (the builder's `.vllm-commit` records
the post-patch HEAD and can never equal the pin). Every patch in `vllm/` and
every component step is anchored to that tree; any other ref skips the series
and the components, leaving the regular image untouched. The recipe selects
the tree with `--vllm-ref` (see `recipes/deepseek-v4.1-flash-1214.yaml`);
keep the recipe's ref and both `ARG` defaults in sync.

## Contents

- `vllm/` — the 20 sudoingX `dgx-spark-deepseek-v41` v1.1 patches
  (0001-0008, 0010-0021; upstream numbering skips the withdrawn 0009),
  vendored unmodified from `sudoingX/dgx-spark-deepseek-v41` @
  `cc59c3609e8e671418f39eb92aa16b0e4f770b77` (Apache-2.0), applied to the
  vLLM source by `docker/apply_patch_series.sh` in `vllm/series` order.
- `manifest-exclusions.txt` — files the regular lane's own builder patches
  legitimately modify (see the file for which patch touches which file). The
  drinkme `before/after.sha256` manifests vendored in
  `mods/deepseek-v4.1-flash-1214-spark/` describe the published Sybil image
  tree, which does not include those regular-lane changes; the build-time
  verification therefore checks the manifest with these files excluded. The
  excluded files are still fail-closed: the drinkme patches apply with GNU
  `patch --forward --fuzz=0`, which errors on any context mismatch.

## Related pieces (not in this directory)

- The drinkme 1214 layer (six patch groups, Spark kernels, pinned prompt
  encoder, prebuild script) is vendored in
  `mods/deepseek-v4.1-flash-1214-spark/` and applied by the runner stage from
  there — one vendored copy serves both the build-time lane and the runtime
  mod fallback for the published `ghcr.io/sybil-solutions` image.
- ExLlamaV3 `151539c77abc7ab7425d30da7a4e8e3c5c154e7b` (MIT) and the
  `vllm_exl3_moe` plugin (from the sudoingX recipe archive, Apache-2.0 with
  TensorFold code) are compiled/installed by the runner stage's gated block,
  mirroring the published Sybil image build.

## Licensing

Apache-2.0 (sudoingX patches, drinkme layer) and MIT (ExLlamaV3, DeepSeek
encoder reference). Attribution notices: `mods/deepseek-v4.1-flash-1214-spark/NOTICE*`,
`LICENSE.apache-2.0`, `LICENSE.exllamav3`.
