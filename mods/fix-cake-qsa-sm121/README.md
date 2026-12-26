# Cake QSA NVFP4 on DGX Spark (SM121)

This runtime mod lets `--kv-cache-dtype nvfp4` work for Qwen4 MoE on DGX Spark
(GB10, compute capability 12.1) with the `vllm/vllm-openai:qwen4` image.

Without it, vLLM stops at engine start:

```
RuntimeError: QSA NVFP4 on SM12x requires cake_qsa_nvfp4 kernel sources (run `python3 tools/install_cake_qsa_nvfp4.py`)
```

The kernel sources are in the image. The check fails because FlashInfer's
`flashinfer.experimental.cake_qsa_nvfp4` maps compute capabilities exactly: it
exports `sm_120a` (RTX PRO 6000 Blackwell, 12.0) and has no entry for 12.1, so
`is_supported()` is false on a Spark. 12.1, like 12.0, has no tcgen05 and no
tensor memory, so the package's `mma.sync` program for `sm_120a` is the right one.

The mod:

1. maps capability `(12, 1)` to the `sm_120a` program in `cake_jit.py`;
2. compiles that program for `compute_121a` (`build.json` `arch_flags`);
3. removes the `sm_120a` prebuilt libraries from `aot/`, so FlashInfer
   JIT-builds them for the Spark. The build is cached in `~/.cache/flashinfer`
   (mounted by `launch-cluster.sh`) and takes a few minutes on first use.

It is idempotent and does nothing on an image without the package.

Checked on a Spark against a PyTorch reference over FlashInfer-dequantized K/V
(rows 4-64, selections 64-2048, GQA groups 1 and 8): relative L2 error ~0.3%,
cosine similarity >= 0.999996. Serving Qwen4-35B-A3B-NVFP4 at TP1, NVFP4 KV
doubles the KV pool versus FP8 (2.69M vs 1.29M tokens) at the same decode
speed; at TP2 on two Sparks the pool is 3.83M tokens (FP8: 2.24M) at ~50-54 tok/s,
and both find 5/5 needles at 163K tokens.

Apply it after `mods/use-official-vllm`, for example:

```bash
./run-recipe.sh qwen4-35b-a3b-nvfp4
```
