# Qwen4-35B-A3B NVFP4 on Two Sparks: Strategy and Debugging

This document explains how [recipes/qwen4-35b-nvfp4-cluster.yaml](../recipes/qwen4-35b-nvfp4-cluster.yaml)
gets the fastest two-node Qwen4 serving configuration out of two DGX Sparks,
what evidence each choice rests on, what is proven versus what still needs a
first live run, and how to debug the launch when something goes wrong.

For operating a recipe in general, follow [AGENT_RUNBOOK.md](AGENT_RUNBOOK.md).
For cluster networking prerequisites, follow [NETWORKING.md](NETWORKING.md).

## Evidence base

Three sources drive the strategy:

1. **Bhimani et al., "Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace
   Blackwell Clusters" (arXiv:2611.20289, Nov 2026).** Two DGX Spark GB10
   systems over 200 GbE RDMA, 17 checkpoints (including Qwen3.6-35B-A3B,
   Qwen3-Next-80B-A3B, Nemotron-3.5-Lightning-30B-A3B — all A3B hybrid MoE
   like Qwen4), vLLM 0.29/NGC 26.09. 141 launches, zero failed requests.
2. **rajatsadh24/dgx-spark-benchmarks.** Two Sparks, NVFP4 A3B hybrid MoE
   models (Nemotron-3.5-Lightning-30B-A3B-NVFP4 and Qwen3.6-35B-A3B-NVFP4 —
   the latter is structurally identical to Qwen4-35B-A3B: 40 layers,
   `full_attention_interval=4`, 256 experts/8 active, vision tower, MTP layer,
   `mamba_ssm_dtype=float32`).
3. **The installed vLLM itself** (`0.35.0rc1.dev865+g36cdfe71c.d20261211` in
   `vllm-node`): code paths for GDN state dtype, DFlash2 registration, and
   flag availability were verified directly in the image.

Qwen4-35B-A3B-NVFP4 is the same model family as the Qwen3.6-35B-A3B-NVFP4
benchmark subject (hybrid linear/full attention, 256-expert MoE with 8 active,
vision encoder, embedded MTP draft), so those measurements transfer more
directly than any generic guidance.

## Strategy: why tensor parallel 2

### What the measurements say

| Deployment (2 Sparks) | Peak throughput vs 1 Spark | Unloaded ITL | Source |
|---|---|---|---|
| TP=2 | 1.36–1.68× (median 1.59×) | 0.52–0.73× (MoE: 0.60–0.73×) | arXiv:2611.20289, 13 complete checkpoints |
| PP=2 | 1.17–1.65× (median 1.39×) | ~1.0× (no latency gain) | same |
| Twin replicas + LB | ~2.0× | 1.0× per stream | rajatsadh24 (Qwen3.6 sibling: 2412–2502 tok/s) |
| vLLM coordinated DP=2 | ~1.6–1.9× | degraded (PIECEWISE only) | rajatsadh24 (1566 tok/s; Xid 13 bug) |

TP=2 beats PP=2 in 93 of 96 matched comparisons and never loses. PP buys
capacity, not speed: for a model that fits on one Spark (Qwen4 NVFP4 is ~20 GB
of weights), PP=2 measured 814 vs 824 tok/s on a single node — pointless.

### Why not twin/DP as the recipe default

Twin mode (two independent servers plus a load balancer) measured best
(2.05× scaling), but it requires LB tooling this repository does not ship, and
vLLM's own coordinated `--data-parallel-size 2` is penalized on sm_121: the
distributed executor could not capture FULL cudagraphs under vLLM 0.26.1 (Xid
13, `Graphics SM Warp Exception`), forcing PIECEWISE and losing roughly a
third of decode speed. TP=2 with FULL_AND_PIECEWISE is the configuration the
launcher supports natively, the arXiv campaign ran it cleanly with cudagraphs
on vLLM 0.29, and the identical compilation config is proven on this checkpoint
in the solo recipe. It also wins the metrics that matter for interactive use:
lowest inter-token latency and highest strict-tier goodput.

If peak aggregate throughput on independent requests ever matters more than
latency, run two solo instances behind an external balancer (see
[Alternatives considered](#alternatives-considered-and-rejected)).

### Why not expert parallel

`--enable-expert-parallel` partitions the 256 experts across ranks instead of
splitting each expert's weights. No benchmark covers EP on two-Spark RDMA for
this model class, and the only working NVFP4 MoE backend on sm_121 is Marlin
(see below); EP+Marlin compatibility is unverified. Not added.

## Why not the B12X image

`vllm-node-b12x` plus `mods/exp-b12x` is the fastest stack for models that
ship dedicated B12X kernels (DeepSeek-V4, GLM-5.3, Qwen3.8-Flash-Next). It is
the wrong choice for Qwen4-35B-A3B-NVFP4 for two concrete reasons:

1. **Dependency conflict.** `mods/exp-b12x` pins `nvidia-cutlass-dsl` and its
   companion libs to 4.7.0 at container launch, and patches 4.7.0 sources for
   SM121. The Qwen4 HyperConnection CuTe DSL kernels
   (`vllm/models/qwen4_exp/nvidia/ops/cute_dsl/...`) import
   `cutlass.memory.SmemAllocator`, which only exists in DSL 4.8+. The engine
   crashes during the MTP profile run with
   `AttributeError: module 'cutlass' has no attribute 'memory'`. Applying both
   mods does not work either: whichever runs last undoes the other.
2. **No benefit, and a known-broken kernel.** The rajatsadh24 campaign found
   `--moe-backend flashinfer_b12x` **broken on sm_121** for NVFP4 MoE
   (`RuntimeError: shape '[344064, 116]' is invalid ...` — scale-factor column
   mismatch); "MARLIN is the only working NVFP4 MoE backend here." The b12x
   attention/linear backends also target other architectures.

The recipe therefore uses `vllm-node` and applies
[mods/fix-cutlass-dsl-memory](../mods/fix-cutlass-dsl-memory/README.md),
which raises the DSL to 4.8.0 — the release the installed vLLM pins — on the
head and on every worker. The mod needs PyPI access at launch and no-ops on
images that already ship 4.8+.

## Performance knobs

Values follow the benchmark-verified configuration for the structurally
identical Qwen3.6-35B-A3B-NVFP4 on the same hardware wherever one exists.

| Knob | Value | Rationale |
|---|---|---|
| `--tensor-parallel-size` | 2 | Split weights and GEMMs across both GPUs; 1.59× median peak, 0.58× median ITL (arXiv:2611.20289). |
| `--gpu-memory-utilization` | 0.85 | Benchmark-verified for the sibling model on unified memory, where "headroom matters more than on a discrete GPU"; 0.85 OOMed a 130 GB model but this one is ~20 GB. Raise with `--gpu-mem` if profiling shows slack. |
| `--kv-cache-dtype fp8` | — | Halves KV memory per token; proven in the solo run. |
| `--mamba-ssm-cache-dtype float16` | — | The GDN/linear-attention state dtype comes from `cache_config.mamba_ssm_cache_dtype` (verified in the image: `qwen4_exp/nvidia/model.py` → `MambaStateDtypeCalculator.gated_delta_net_state_dtype`). On vLLM 0.35 the default already resolves to bf16 (2 bytes), so this flag pins the fp16 state the sibling-model campaign validated (**+35%** over that campaign's vLLM 0.26.1 fp32 default: 903.9 → 1222.9 tok/s single node) instead of relying on defaults; same memory as the default, deterministic across vLLM versions. |
| `--max-num-seqs` | 128 | Sibling benchmark peaks at 128–256 concurrent sequences once SSM state is fp16 (the 1024 default reserves ~50 GB of state). TP2 halves GDN state per rank; 128 is the conservative first-launch value, 256 is the measured optimum to try after. |
| `--max-num-batched-tokens` | 8192 | Benchmark-verified; also sidesteps the GB10 quirk where vLLM 0.29 defaulted to 2,048 because NVML reports no memory total on GB10. |
| `--speculative-config mtp` | 3 | Built-in MTP draft; proven in the solo run. The draft runs inside the same TP group. See [DFlash2](#dflash2-experimental) for the higher-acceptance alternative. |
| `--async-scheduling` | on | Overlaps scheduling with execution; used by the Qwen3.6/3.8 35B recipes. |
| `--enable-prefix-caching` | on | Default in vLLM v1; stated explicitly. |
| `--mm-encoder-tp-mode data` | data | Replicates the vision encoder per rank and splits input data. The default `weights` mode shards encoder weights, which the Qwen4 vision tower does not declare support for. |
| `--no-enable-flashinfer-autotune` | off | The arXiv campaign hit multi-node startup deadlocks from FlashInfer autotuning (differing kernel configurations per node) and disabled it across all deployments; the repo's Qwen3.8-Flash-Next cluster recipe does the same. Costs nothing when autotuning is already off. |
| `VLLM_MARLIN_USE_ATOMIC_ADD` | 1 | The engine prints this recommendation for the small-size_n Marlin kernels this checkpoint uses; Marlin is the only working NVFP4 MoE backend on sm_121. |
| `VLLM_ENABLE_ROCE_ALLREDUCE`, `VLLM_ROCE_ALLREDUCE_MAX_SIZE`, `NCCL_BUFFSIZE`, `NCCL_MAX_CTAS` | — | Same CX7 RoCE tuning as the other multi-node Spark recipes (`glm-5.3-flash`, `qwen3.8-flash-next-nvfp4-cluster`). |
| `--compilation-config` | FULL_AND_PIECEWISE | Full CUDA graphs plus piecewise fallback; proven in the solo run; TP=2 with cudagraphs ran cleanly across 141 launches on vLLM 0.29 (arXiv:2611.20289). |
| `--load-format instanttensor` | — | Fast checkpoint load on both nodes; proven in the solo run. |

Knobs deliberately not used: `--enforce-eager` (trades CUDA graphs for
debuggability), `--enable-mamba-cache-stochastic-rounding` (the `.rs` PTX
feature is unsupported on sm_121 — `ptxas` rejects it), B12X backends (see
above), and `--moe-backend marlin` pinned explicitly (the vLLM oracle already
selects Marlin for this checkpoint — the solo run's startup hint proves it —
and the proven solo command does not pin it).

## DFlash2 (experimental)

The user-facing question "can speculative decoding be better than MTP?" has a
real candidate: **RadixArk/Qwen4-35B-A3B-Dflash2**, a 395M-parameter BF16
draft (`DFlash2DraftModel`, 5 causal GQA layers) that proposes 8 tokens per
verification step. Measured acceptance length on the target: **4.35 (T=1.0) /
4.66 (greedy)** pooled across GSM8K, MATH-500, AIME, HumanEval, MBPP, and
MT-Bench — well above what the embedded MTP draft typically achieves.

Why it is **not** the recipe default:

- The draft card is SGLang-only: serving it requires the
  `radixark/sglang-day0-qwen4` SGLang build to capture the Qwen4 DFlash taps.
- vLLM 0.35 does register `DFlash2DraftModel`
  (`qwen3_dflash2.DFlash2Qwen3ForCausalLM`) and the repo's DFlash2 recipes
  serve z-lab drafts for Qwen3.x targets, but tap extraction from the Qwen4
  target (HyperConnection 4-stream state, `indexed_attention` layers, auxiliary
  target layers `[19, 23, 27, 31, 35]`) is unverified in vLLM.
- The draft's own card warns its CUDA graph capture fails when the draft KV
  cache is FP4; the SGLang command forces BF16 draft KV. The vLLM equivalent
  is unverified.

To try it after the TP2 recipe is proven, on a solo instance first:

```bash
./run-recipe.sh qwen4-35b-nvfp4-nomod --solo \
  --apply-mod mods/instanttensor-hybrid-draft-loader \
  -e INSTANTTENSOR_DRAFT_LOADER=safetensors \
  -- --speculative-config '{"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":8}'
```

The hybrid-draft-loader mod keeps InstantTensor for the target while the
separate draft loads via lazy safetensors (`auto` mode only handles
same-checkpoint drafts, so `INSTANTTENSOR_DRAFT_LOADER=safetensors` is
required here). If the draft loads and acceptance length beats MTP's, port the
`--speculative-config` override into the cluster recipe with
`draft_tensor_parallel_size` matching TP, exactly as
[recipes/qwen3.8-27b-nvfp4-dflash2.yaml](../recipes/qwen3.8-27b-nvfp4-dflash2.yaml)
does for its cluster form.

## Launching

Run these from the head Spark's SSH shell. **Do not run them from inside an
agent session whose server is the `vllm_node` container on the head node**:
the cluster launch stops and replaces that container on every node, including
the head.

```bash
# 1. Preview. Uses the saved .env node list; check TP, mods, and the command.
./run-recipe.sh qwen4-35b-nvfp4-cluster --dry-run

# 2. First launch: prepares the image if missing and distributes the
#    checkpoint to the worker (hf-download.sh copies the HF cache over SSH).
./run-recipe.sh qwen4-35b-nvfp4-cluster --setup

# 3. Later launches, once image and checkpoint exist on both nodes:
./run-recipe.sh qwen4-35b-nvfp4-cluster
```

Useful variations:

```bash
# More conservative memory while validating
./run-recipe.sh qwen4-35b-nvfp4-cluster --gpu-mem 0.8

# Different port
./run-recipe.sh qwen4-35b-nvfp4-cluster --port 8001

# Verbose NCCL diagnostics for the first cluster bring-up
./run-recipe.sh qwen4-35b-nvfp4-cluster -e NCCL_DEBUG=INFO
```

The launcher derives `--nnodes`, `--node-rank`, `--master-addr`, and
`--headless` itself; the recipe command must not contain them.

## Verifying a successful launch

```bash
# On the head node:
curl -s http://127.0.0.1:8000/health                      # expect {"status":"ok"} or HTTP 200
docker exec vllm_node python3 -c \
  'from importlib.metadata import version; print(version("nvidia-cutlass-dsl"))'   # expect 4.8.0
docker logs vllm_node 2>&1 | grep -E "tensor.parallel|rank|Starting vLLM API" | head
docker logs vllm_node 2>&1 | grep -iE "mamba|ssm|gdn" | head   # fp16 state cache picked up

# A real completion, with a tool-call and a reasoning model:
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-inference-lab/Qwen4-35B-A3B-NVFP4",
       "messages":[{"role":"user","content":"Reply with exactly: OK"}],
       "max_tokens":16}'

# On the worker node (ssh to it):
docker logs vllm_node 2>&1 | tail -20                     # worker joins, no engine crash
```

What a healthy TP2 log shows: both ranks initialize, the MTP draft compiles
during profile run (this is where the `cutlass.memory` crash would appear on a
missing DSL bump), the GDN state cache is allocated at fp16, KV cache is
allocated per rank, and the API server starts on the head.

## Debugging playbook

| Symptom | Likely cause | Fix |
|---|---|---|
| `AttributeError: module 'cutlass' has no attribute 'memory'` during startup | The DSL mod did not run, or PyPI was unreachable on a node | Check the mod's `[fix-cutlass-dsl-memory]` lines in the launch output; verify `version('nvidia-cutlass-dsl')` inside each container; fix node network access or rebuild the image with a 4.8+ pin. |
| Worker never joins; head waits at `--nnodes` | SSH to the worker broken, or the worker container did not start | `ssh <worker> docker ps`; check the launcher output for the worker's `docker exec`/`docker run` errors. |
| NCCL hang or timeout at TP init | CX7 interface or RDMA misconfigured | Follow [NETWORKING.md](NETWORKING.md); rerun with `-e NCCL_DEBUG=INFO` and check `ibdev2netdev` on both nodes. |
| `model not found` on the worker | Checkpoint only on the head | Run with `--setup` once, or copy the HF cache to the worker per `hf-download.sh`. |
| OOM during memory profiling or first decode | `gpu_memory_utilization` too high, or SSM state too large for `max_num_seqs` | `--gpu-mem 0.8`; if still tight, lower `--max-num-seqs` (128 → 64) or drop `--mamba-ssm-cache-dtype float16` back to the fp32 default and accept the throughput loss. |
| Xid 13 / CUDA graph capture failure under TP2 | FULL cudagraphs under a distributed executor on sm_121 (seen on vLLM 0.26.1 with PP/DP) | Retry with `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`; report the driver/vLLM versions if it recurs on 0.35. |
| Startup hangs before either rank logs | FlashInfer kernel autotuning deadlocking across nodes | Already mitigated by `--no-enable-flashinfer-autotune`; if the hang persists, add `-e VLLM_LOGGING_LEVEL=DEBUG` and capture both nodes' logs. |
| MTP or spec-decode errors only in cluster mode | Draft path at TP2 | Drop `--speculative-config` from the command (or launch the solo recipe) and report; the draft is the least cluster-tested piece. |
| Vision/image requests fail at TP2 | Encoder sharding assumption | `--mm-encoder-tp-mode data` is already set; if the encoder still errors, retry with `weights` and report. |
| Port already in use | Another service on 8000 | `--port <other>`. |
| Slow tokens/s versus solo | Allreduce bottleneck or graphs not captured | Compare `docker logs` for "Capturing CUDA graphs"; try removing the RoCE/NCCL env block to fall back to plain NCCL, and check CX7 link state. |

General log access:

```bash
docker logs -f vllm_node                                  # head
ssh <worker> 'docker logs -f vllm_node'                   # worker
```

`launch-cluster.sh` prints progress to the launching terminal; redirect it to a
file if you want the orchestration transcript (`./run-recipe.sh ... 2>&1 | tee
cluster-launch.log`). The mod's own output appears in that transcript and in
the container's early startup, before vLLM loads.

## Alternatives considered and rejected

| Option | Verdict | Why |
|---|---|---|
| Twin replicas + external LB | Best measured peak (~2.05×), not shipped | Requires load-balancer tooling the repo does not have; two endpoints to manage; no shared KV/prefix reuse. Run two solo instances behind your own balancer if aggregate throughput ever beats latency priorities. |
| vLLM coordinated DP=2 | Rejected as default | Distributed executor on sm_121 could not capture FULL cudagraphs (Xid 13 on vLLM 0.26.1) → PIECEWISE-only → ~⅓ decode loss (1566 vs 2389 tok/s twin). Launcher support exists (`-dp`), so it is testable, but the evidence says it underperforms. |
| PP=2 | Rejected | Model fits on one Spark; PP measured −1% vs single node for a fitting model. PP is for capacity (e.g. MiniMax-M2.5's 130 GB), not speed. |
| Expert parallel (`--enable-expert-parallel`) | Rejected | No two-Spark EP benchmark for this model class; Marlin is the only working NVFP4 MoE backend on sm_121 and EP+Marlin is unverified. |
| B12X image + mods | Rejected | DSL 4.7.0 pin conflicts with the Qwen4 CuTe kernels; `flashinfer_b12x` NVFP4 MoE is broken on sm_121. |
| `--moe-backend marlin` pinned | Not added | The vLLM oracle already selects Marlin for this checkpoint (solo startup hint); the proven solo command does not pin it. |
| `--enable-mamba-cache-stochastic-rounding` | Rejected | `.rs` PTX feature unsupported on sm_121 (`ptxas` rejects it). |
| `--mamba-ssm-cache-dtype int8`/`fp8` | Not added | The dtype set accepts quantized SSM state (would halve the 2-byte state again), but no benchmark covers it on sm_121 for this model class; test on solo before the cluster recipe. |
| `--max-cudagraph-capture-size` | Not added | Only needed if graph capture memory becomes the bottleneck; the deepseek recipe uses 48 as a precedent if required. |
| `VLLM_USE_FLASHINFER_SAMPLER=1` | Not added | Used by B12X recipes; unverified for qwen4_exp. |

## Fallback

If the cluster configuration cannot be brought up, the solo recipe
[recipes/qwen4-35b-nvfp4-nomod.yaml](../recipes/qwen4-35b-nvfp4-nomod.yaml)
still serves the same checkpoint on one Spark with the same mods and parsers;
it is the configuration this document's proven column describes.
