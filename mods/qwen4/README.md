# Qwen4 runtime mod

> **Obsolete on current images.** Recent `vllm-node` builds already register
> `Qwen4MoeForConditionalGeneration` and ship `vllm.parser.qwen4`,
> `vllm.renderers.qwen4`, and the `qwen4` reasoning and tool-call adapters, so this
> patch is redundant there. `run.sh` fails closed when `git apply --check` no longer
> matches the installed package, which makes `launch-cluster.sh` abort before the model
> loads. Use [recipes/qwen4-35b-nvfp4-nomod.yaml](../../recipes/qwen4-35b-nvfp4-nomod.yaml)
> on those images.

This mod adds Qwen4 checkpoint registration, native chat rendering, and
reasoning and tool-call parsers to the standard `vllm-node` image. It uses
the image's existing Qwen4 model, MTP implementation, and CUDA kernels.
The patch was verified against the image with vLLM revision `df2accab4`.

The [Qwen4-35B-A3B NVFP4 recipe](../../recipes/qwen4-35b-nvfp4.yaml)
applies the mod automatically.

```bash
./run-recipe.sh qwen4-35b-nvfp4 --solo --setup
```

Omit `--setup` when the image and checkpoint are already available.
The recipe listens at `127.0.0.1:8000` by default.
