# Qwen4-35B-A3B three-patch mod

This mod applies three small Python patches to the vLLM inside
`myllmbox/qwen4-35b-a3b-vllm` (pinned by digest in the recipe). No CUDA or
native code is built. `run.sh` checks the SHA-256 of every file in `patches/`,
checks the patched vLLM files against known hashes, and skips a patch that is
already applied.

| Patch | What it changes |
|---|---|
| `s1-c` | Aligns the QSA indexer ring for 7 speculative tokens and lets the DFlash2 draft run quantized (NVFP4 MLP, FP8 attention). |
| `w5-07-sync-fix` | Removes a GPU-to-CPU sync from every draft round (`W5_NO_DEPTH_OBSERVE=1`). |
| `w5-02-split128` | Sends small batches (decode, verify) to the Humming kernel and large ones (prefill) to DeepGEMM (`W5_DENSE_SPLIT=128`). |

The [Qwen4-35B-A3B NVFP4 + DFlash2 recipe](../../recipes/qwen4-35b-a3b-3patch.yaml)
applies the mod automatically. `--setup` pulls the image and downloads the
target checkpoint; download the draft model yourself first:

```bash
./hf-download.sh RadixArk/Qwen4-35B-A3B-Dflash2
./run-recipe.sh qwen4-35b-a3b-3patch --dry-run --solo
./run-recipe.sh qwen4-35b-a3b-3patch --solo --setup
```

The patches match that image digest only. On another vLLM build `run.sh`
fails at a patch or hash check, so the launch stops instead of serving a
half-patched vLLM.

Benchmarks, raw receipts and a standalone launcher:
<https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune/tree/main/qwen4-35b-a3b>
