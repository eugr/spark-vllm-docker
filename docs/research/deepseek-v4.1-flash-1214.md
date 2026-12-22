# DeepSeek-V4.1-Flash-1214 on dual DGX Spark with vLLM — research notes

- Date: 2026-12-20
- Author: background research agent (spark-vllm-docker research thread)
- Scope: what it takes to serve `deepseek-ai/DeepSeek-V4.1-Flash-1214` on a 2× DGX Spark
  (GB10, 128 GB unified memory each) cluster, which vLLM patches/PRs are involved, and
  whether the community has done it.
- Method: Hugging Face API/model cards, GitHub API (PRs, repos, file trees), direct
  README/Dockerfile/patch fetches, plus this repo's own recipes/README. The web-search
  tool was unavailable during this research (HTTP 402, billing), so community evidence
  is limited to GitHub + Hugging Face; no Reddit/X/NVIDIA-forum sweep was possible.
- Confidence markers: **[verified]** = fetched from the cited primary source during
  this research; **[requester-provided]** = supplied by the parent session's reference
  list; **[inference]** = my reasoning, not a source claim.

---

## 1. Executive summary

1. **The model exists.** `deepseek-ai/DeepSeek-V4.1-Flash-1214` is a real Hugging Face
   repo: 763B-parameter multimodal (image-text-to-text) MoE, architecture
   `DeepseekV41ForCausalLM` / `model_type: deepseek_v41`, ~510 GB across 48 safetensors
   shards, MIT license, published mid-December 2026. It is a later revision of the same
   763B `DeepSeek-V4.1-Flash` model family (the original has byte-for-byte the same
   safetensors parameter mix and nearly the same total file size). **[verified]** [S1][S2][S3][S4]

2. **The native checkpoint cannot fit on 2× Spark.** After moving the two Engram
   n-gram tables (shards 47–48, ~189 GiB) to NVMe/disk, the GPU-resident part is
   ~286–305 GiB; at TP=2 that is ~143–145 GiB per rank against ~121.7 GiB usable per
   Spark. Mia AI Lab's 3x/4x repo states this explicitly ("2 ranks → 145 GiB → does NOT
   fit 121.7 GiB"), and 0xSero's image patcher documents that native routed experts
   alone cost ~134 GiB/rank at TP2 on GB10 ("GB10 runs out of memory"). This is why
   this repo only ships DeepSeek-V4.1 recipes for **3x and 4x** clusters. **[verified]** [S3][S22][S24][S27][S30]

3. **"Some people can run it" — true, with caveats.** Dual-Spark deployments of the
   V4.1 family exist and are measured, but they all compress the routed experts
   (EXL3/ExLlamaV3 trellis quantization) and move Engram tables to disk:
   - `0xSero/DeepSeek-V4.1-Flash-Two-Sparks`: **vLLM**, TP2 over QSFP/RoCE, serving
     `0xSero/DeepSeek-V4.1-Flash-Spark` (EXL3 trellis routed experts, 2.77 bpw) on top of
     `deepseek-ai/DeepSeek-V4.1-Flash`. Measured: ~2,050 tok/s prefill (8k), ~39–41 tok/s
     decode (1 stream), 2M-token KV pool, 262,144 context, vision/tools/reasoning. **[verified]** [S22][S23]
   - `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`: serves **`-1214` specifically**
     on 2× Spark, but via the **TensorFold** engine (`dsv41-serve`, Zig), not vLLM, with
     `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (mul1, 2.92 bpw, ~198 GiB,
     ~99 GiB/rank) plus the native Engram shards 47–48 kept external on NVMe. **[verified]** [S25][S26]

4. **No primary source yet shows vLLM serving `-1214` specifically on dual Spark.**
   The proven vLLM dual-Spark stacks target `DeepSeek-V4.1-Flash` / `-1017` EXL3
   checkpoints; the proven `-1214` dual-Spark stack is TensorFold. Upstream vLLM's recipe
   metadata picked up a "1214 variant" around 2026-12-15 (per PR #67142's rebase note),
   so upstream recognizes the revision, but that is recipe metadata, not a Spark
   deployment. **[verified + gap]** [S17][S22][S25]

5. **The "patches" the user heard about are real.** Serving V4.1-family models on Spark
   needs more than stock vLLM: (a) EXL3 trellis wiring into the DeepSeek-V4.1 model
   package (0xSero's MIT `patch/` or sudoingX's `vllm_exl3_moe` plugin), (b) the B12X
   sm_121a kernel stack (local-inference-lab fork), (c) Engram tables on disk,
   (d) DSpark speculative decoding against the checkpoint's embedded draft layers.
   Base model execution support **is** merged upstream (vllm-project/vllm #56214,
   merged 2026-09-11; frontend #56208, merged 2026-09-10; DSpark #46995, merged
   2026-07-01). The Spark-specific work is memory compression + sm_121 kernels, and it
   lives in forks/images, **not** in a runtime-only `--apply-vllm-pr` patch (it needs
   native extensions: `exllamav3_ext`, `st_moe_ext`). **[verified]** [S5][S6][S9][S19][S21][S24]

6. **Recommended shape for this repo** (synthesis, §6): ship the native V4.1 3x/4x
   recipes as-is; for dual Spark, either (A) document/launch the external proven stacks
   (0xSero image + checkpoint for vLLM on V4.1-Flash/-1017; Mia-AiLab TensorFold stack
   for `-1214`), or (B) add a build-time `--exp-exl3`-style profile to the B12X image
   (exllamav3 for sm_121 + EXL3 wiring + engram disk) — B is real engineering work and
   should be gated on a live Spark test. **[inference]**

---

## 2. Model identity and requirements

### 2.1 The native checkpoint

| Property | Value | Source |
|---|---|---|
| Repo ID | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (exists; not gated) | [S1][S2] |
| Pipeline / modality | `image-text-to-text` (vision tower included) | [S1][S4] |
| Parameters | 763,205,315,794 total (~763B) | [S2] |
| Tensor mix | F8_E4M3 204.0B, I8 557.2B, BF16 1.98B, F32 42.3M | [S2] |
| Total file size | 510,304,183,238 B ≈ 475.3 GiB, 48 safetensors shards | [S2][S3] |
| Engram shards | shards 47–48 ≈ 101.5 GB each (203.07 GB ≈ 189.1 GiB combined) | [S3] |
| Architecture | `DeepseekV41ForCausalLM`, `model_type: deepseek_v41` | [S4] |
| Quantization (native) | `quant_method: fp8`, dynamic activations, 32×32 weight blocks, `scale_fmt: ue8m0`, `expert_dtype: fp4` | [S4] |
| Text config | 40 layers, hidden 5120, 384 routed experts + 1 shared, top-6, MoE intermediate 2304, sliding_window 128, sparse indexer (`index_topk: 512`), `kv_source_layer_ids: [2,8,14,20]` | [S4] |
| Context | `max_position_embeddings: 1048576` (1M), YaRN factor 16 over original 65536 | [S4] |
| DSpark draft | **Embedded in the checkpoint**: `num_nextn_predict_layers: 3`, `dspark_block_size: 5`, `dspark_target_layer_ids: [37,38,39]`, `dspark_markov_rank: 256`, `dspark_n_routed_experts: 128`, `dspark_num_experts_per_tok: 3` (draft layers are named layers 40–42) | [S4][S24] |
| Engram | tables at layers 1 and 14; `engram_num_embeddings: [384006168, 384016682]`, `engram_head_dim: 256`, `engram_n_heads: 8`, `engram_compressed_vocab_size: 99092` | [S4] |
| Vision | `deepseek_v41_vision`, 32 layers, hidden 1024, patch 14 | [S4] |
| transformers_version | 5.6.0 (config field) | [S4] |
| License | MIT | [S1] |
| Draft/speculator models | None required: DSpark draft is embedded (same pattern as this repo's DeepSeek-V4-Flash-Vision-Exp dual-Spark recipe, which notes it "avoids a second full InstantTensor load for the embedded draft"). HF also lists third-party "drafter" repos, and quantized derivatives ship their own draft weights (e.g. Mia's `mtp-*.safetensors`). | [S1][S4][S30][S28] |

Related revisions in the same family (same 763B size class): `deepseek-ai/DeepSeek-V4.1-Flash`
(original), `deepseek-ai/DeepSeek-V4.1-Flash-1017` (October revision), and `-1214`
(December revision). Mia AI Lab's 3x/4x repo pins `-1017` at
`1bae0e1088993b9b82de08f59de5be5a34e42170` and measures 476 GiB on disk for it;
0xSero's quant derives from `DeepSeek-V4.1-Flash@fb2764a5cf321eaa5070ca8f9e892818f477c16d`.
The `-1214` repo's own config is architecturally identical to the config shipped inside
both EXL3 derivatives (same text_config/vision_config), confirming `-1214` is a
revision of the same model, not a new architecture. **[verified]** [S4][S23][S26][S27]

### 2.2 Serving requirements implied by the checkpoint

- **Engram tables must leave GPU memory** (or the model cannot fit anywhere but ≥3
  Sparks): 189 GiB of the 475 GiB checkpoint is the two n-gram tables. All community
  Spark stacks run them from disk/NVMe (`--engram-config '{"cpu_offload":false,
  "table_memory":"disk"}'` in this repo's V4.1 recipes; `table_memory=disk` in 0xSero's
  image label and launcher; Mia's packed NVMe row store). **[verified]** [S30][S22][S24][S25][S27]
- **DSpark is the intended speculative method** (embedded 3-layer draft); every
  community stack uses it (0xSero: 7 draft tokens adaptive; Mia: DSpark on with
  `DSPARK_WIDTH=5`; this repo's recipes: `method: dspark`, 7 tokens). **[verified]** [S22][S25][S30]
- **Parsers**: `deepseek_v41` reasoning + tool-call parsers (upstream frontend support
  merged in #56208; used by this repo's recipes and both dual-Spark stacks). **[verified]** [S6][S22][S25][S30]
- **Vision** is part of the model (`--limit-mm-per-prompt '{"image":1}'` in the
  measured configs). **[verified]** [S22][S30]

---

## 3. vLLM support status and the specific patch/PR(s)

### 3.1 Upstream vllm-project/vllm (merged)

| PR | Title / role | Merged | Notes |
|---|---|---|---|
| [#46995](https://github.com/vllm-project/vllm/pull/46995) | `[Spec Decode] DSpark` | 2026-07-01 | Introduces DSpark speculative decoding (DeepSeek-V4 DSpark models + Qwen3-DSpark) via SparseMLA backends with non-causal topk expansion; full-backbone CUDA graph capture. Predecessor draft #46965 closed unmerged. |
| [#47093](https://github.com/vllm-project/vllm/pull/47093) | DSpark speculators checkpoint support | 2026-07-02 | External DSpark speculator checkpoints (e.g. GLM-5.2 DSpark). |
| [#47808](https://github.com/vllm-project/vllm/pull/47808) | DSpark confidence-scheduled (adaptive) verification | 2026-08-12 | The `enable_adaptive_verification` knob used by this repo's recipes. |
| [#54371](https://github.com/vllm-project/vllm/pull/54371) | Qwen4Exp UVA PLE-offload + Engram tensor parallelism | 2026-09-09 | Documents `--engram-config` semantics (`cpu_offload`, `embedding_across_dp`). |
| [#56208](https://github.com/vllm-project/vllm/pull/56208) | DeepSeek-V4.1-Flash frontends (Rust + Python) | 2026-09-10 | Tokenization/rendering, reasoning + tool parsing (`deepseek_v41`), tool grammar, image preprocessing, config adapters. |
| [#56214](https://github.com/vllm-project/vllm/pull/56214) | `[Model] Support DeepSeek-V4.1-Flash` | 2026-09-11 | **The model-execution PR**: 49 files, +3996/−138 (branch `dsv41-feat`, merged by ywang96). #56201 (same title, earlier) was closed unmerged as superseded. |
| [#56512](https://github.com/vllm-project/vllm/pull/56512) | DS V4.1 Engram async prefetch + DP sharding | 2026-09-13 | |
| [#57152](https://github.com/vllm-project/vllm/pull/57152) | Restore causal image SWA for DeepSeek V4.1 | 2026-09-16 | Vision correctness fix vs the official reference `inference/model.py`. |
| [#57491](https://github.com/vllm-project/vllm/pull/57491) | ROCm: keep Engram tables in host memory | 2026-09-21 | +43.2% KV cache on MI355X TP4 (107.8→154.4 GiB) by offloading the 2×94.4 GiB tables. |
| [#57651](https://github.com/vllm-project/vllm/pull/57651) | Share host Engram tables across co-located DP replicas by default | 2026-09-21 | Documents `/dev/shm` requirement (188.8 GiB tables for V4.1-Flash); GSM8K 0.931 on GB200 DEP4 + DSpark 5. |

**[verified]** — all merge dates/statuses from the GitHub API during this research.

Notable upstream items that are **open/unmerged** (relevant context, not requirements):
#56757 "Disk-backed Engram n-gram tables for DeepSeek-V4.1" (closed, **not merged** —
the disk-table support Spark stacks use lives in forks, see §3.2/3.3); #63619 "DeepSeek
V4.1: enable DSpark speculative decoding under pipeline parallelism" (2× DGX Station
GB300 PP2, overlays at `ebfio/deepseek-v41-flash-pp2-pair`); #71239 (SM120 PCIe
owner-MHC overlap, `VLLM_ENABLE_DSV41_OWNER_MHC`, FlashInfer sparse MLA recipe
discussion); #71811, #75877 (SM120 MXFP4 DSA indexer K cache); various ROCm DSv4.1
perf PRs (#69290, #73133 merged 2026-12-19, #73759, #74648, #75188). **[verified]** [S13–S18 + search outputs]

Upstream also has a **recipe system** for this model: open PR
[#67142](https://github.com/vllm-project/vllm/pull/67142) adds a verified 4× RTX PRO
6000 (SM120) row for DeepSeek-V4.1-Flash-1017 on vLLM 0.34.0 with
`--attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41"}'`,
`--engram-config '{"cpu_offload":true}'`, `--tokenizer-mode deepseek_v41`, DSpark k5.
Key facts from it: vLLM ≤0.33.0 cannot start on SM120 (kernel block-size assertion;
fixed by #60762, first released in 0.34.0); the mxfp4 indexer is SM10x-only; adaptive
verification is refused on SM120 in 0.34.0/0.35.0 (#65527 adds SM120 after 0.35.0);
measured pre-KV footprint `vram_minimum_gb: 370`; and its rebase note says main
(`99ba8f3a028`) "**adds the 1214 variant**" to the DSV4.1 recipe file — i.e. upstream
recipe metadata recognizes `-1214` as of ~2026-12-15. **[verified]** [S17]

### 3.2 The local-inference-lab/vllm fork (what this repo's B12X image is built from)

- This repo's B12X source builds use `local-inference-lab/vllm@dev/infernal-invocation`
  (repo README changelog 2026-08-14); the prebuilt `eugr/spark-vllm-b12x:latest` image
  is the nightly-built artifact of that branch. The fork's B12X kernels now come via
  `local-inference-lab/flashinfer` (README changelog 2026-10-07). **[verified]** [S30]
- **EXL3 backend exists on `dev/infernal-invocation`**:
  `vllm/model_executor/layers/quantization/exl3.py` (98,815 bytes, blob
  `bcb58fb8dc637f6ebfa6183e5f7bb20e62ac2a64`) is present on that branch. **[verified]**
  (GitHub contents API) [S21]
- What that `exl3.py` does (read in full): `Exl3Config` / `Exl3LinearMethod` /
  `Exl3MoEMethod`; selects from `quantization_config.json` with a non-empty
  `tensor_storage` map, or via `hybrid_tr3_tail` rank-sliced metadata
  (`format: "exl3-trellis"`, MCG codebook only for rank-sliced; mixed K3–K6 bitrates
  supported); codebooks `mcg`/`mul1`. Execution: rank-sliced routed experts go through
  **B12X's planned fused-MoE API** (`b12x.moe.fused_moe`,
  `source_format="exl3_trellis_mcg"`, `quant_mode="w4a16"`, plus
  `b12x.moe._shared.kernels.w4a16.mixed_trellis`), with the **ExLlamaV3 extension**
  (`exllamav3_ext.exl3_gemm` / `exl3_moe` / `exl3_moe_fused`, located via
  `VLLM_EXL3_EXT_PATH` / `VLLM_EXL3_ABI_SHIM`) for eager parity windows. Non-rank-sliced
  EXL3 checkpoints **require `--enforce-eager`** (the `exl3_gemm` autotuner faults under
  CUDA-graph capture); rank-sliced checkpoints get a Trellis m-window (default 1..32)
  plus a planned prefill capacity. Draft/target runtime isolation is built in. **[verified]** [S21]
- **But**: the fork's EXL3 PRs are all still open/unmerged as feature PRs (#279, #280,
  #297, #300, #306, #312, #314, #316, #397, #455, #474, #562 "[Quantization] Add EXL3
  Trellis support on Jovian", #766 "adapted for B12X 1.3.0"); the original EXL3 Trellis
  backend was merged into `dev/gilded-gnosis` via
  [#190](https://github.com/local-inference-lab/vllm/pull/190) (2026-07-30, merged by
  lukealonso, 19 files +3642/−55), and `exl3.py` is present on `dev/infernal-invocation`
  too. Several PRs depend on B12X-side APIs (`local-inference-lab/b12x` PRs #144, #221,
  #223; B12X 1.3.0 removed `prepare_rank_sliced_trellis_weights` /
  `adopt_btx_weights`, per #766). Open issues document gaps: #435 (row-indexed Trellis
  reconstruct for embeddings), #311/#312 (MXFP8 fallback shapes), #406 (K6 lm_head slow
  path), #282 (loader tensor retention), #263/#265 (security: unvalidated `.so` loading,
  config path traversal). **[verified]** [S19][S20]
- This repo's B12X image builds the `b12x` wheel from `lukealonso/b12x@master`
  (README 2026-07-14); whether that ref exposes the `exl3_trellis_mcg` fused-MoE API the
  fork's `exl3.py` demands is **unverified** [inference gap → §7].

### 3.3 The dual-Spark EXL3 stacks (what actually works today)

**0xSero stack** (`0xSero/DeepSeek-V4.1-Flash-Two-Sparks` + image repo, MIT): **[verified]** [S22][S23][S24]

- Checkpoint `0xSero/DeepSeek-V4.1-Flash-Spark` (quant of `deepseek-ai/DeepSeek-V4.1-Flash`):
  every backbone routed expert (layers 0–39, 15,360 experts) re-encoded as EXL3 trellis
  (MUL1 codebook), per-expert K2/K3/K5 mix, **2.77 bpw average**; everything else
  (attention, shared experts, routers, Engram tables, DSpark/MTP draft layers, vision
  tower, embeddings, head) byte-identical to upstream. ~462 GB (296 files); Engram
  shards stored as `.partNN` (HF 50 GB cap) and reassembled by `reassemble.sh`. Layout:
  `exl3/{qn,q31,q31s}` expert banks + `exl3/plan/J268-ho-v31-K5n.json` +
  `provenance.json`; config.json still declares the native fp8/fp4-expert quantization
  (EXL3 is selected by `ST_EXL3_PLAN`, not by `quantization_config`). **[verified]** [S23][S4]
- Image `ghcr.io/0xsero/deepseek-v4.1-flash-spark` (linux/arm64 only), built in
  `0xSero/local-ai-images` — **repo now lives at `sybil-solutions/local-ai-images`**
  (GitHub transfer; the API redirects). Stack pins (from `deepseek-v4.1-flash-spark/Dockerfile`):
  base `vllm/vllm-openai:v0.30.0` (arm64; its vLLM is removed entirely) +
  **`local-inference-lab/vllm` r38 @ `66c293578412417476f842c1da5805d3a3d959a8`** (the
  "jovian" tree; label `ai.omarchy.engine.version="0.26.1rc0+glm53.r38.sm121"`) rebuilt
  with `TORCH_CUDA_ARCH_LIST=12.1a` (build_wheels.sh adds CUDA arch `12.1` and skips
  Hopper-only FA3) + `local-inference-lab/b12x@ce419b52681b7922bb0972d4b58b590a3fd005b2`
  + **`turboderp-org/exllamav3` v1.5.3 @ `d3739fd393337b1ff4d6c2a342b12f0c87a9592f`**
  (upstream, NOT the brandonmmusic fork other Spark images bundle) with `exllamav3_ext`
  built for sm_121 + CuTe-DSL 4.6.2 / quack 0.6.4 (`--no-deps`) + liburing (Engram disk
  via io_uring). **[verified]** [S24]
- The EXL3 MoE path is the image repo's own MIT `patch/` directory, wired in at
  **build time** by `patch_vllm.py` (each edit asserts its anchor appears exactly once):
  `st_exl3_moe.py` (EXL3 routed-expert method), `st_exl3_prefill.py` + `st_moe_ext`
  (**a CUDA extension**, `st_moe_ext.cu`, prefill grouped GEMM over EXL3 experts, 1.3–1.65×
  on routed MoE with `ST_EXL3_PREFILL=st`). For `deepseek_v4_1` it edits
  `quant_config.py` (RoutedExperts → `Exl3RoutedMoEMethod` when `ST_EXL3_PLAN` is set;
  `backbone_layer` only takes layer ids < 40, so the DSpark draft layers 40–42 stay
  native) and `nvidia/model.py` (`skip_checkpoint_tensor` skips native routed-expert
  tensors). The patcher's comment is the key memory datapoint: without this wiring,
  "the backbone routed experts load as native MXFP4 (**~134 GiB/rank on TP2**) and GB10
  runs out of memory." **[verified]** [S24]
- Published CI image: `ghcr.io/0xsero/deepseek-v4.1-flash-spark@sha256:3cbc8ec016f5fbfc82eba3480de12399cbce31e7b76aa3108b8fe8246c42a79d`
  (tag `s016-ci`), from GitHub-hosted ARM64 main build
  [run 37138684406](https://github.com/0xSero/local-ai-images/actions/runs/37138684406)
  at source `93e001cf4ecafeb71c6e737eeefad9a9b4ce9235`, signed SLSA provenance; fresh
  six-gate acceptance on this exact image still pending in
  [0xSero/local-ai-registry#154](https://github.com/0xSero/local-ai-registry/pull/154).
  The historical host-built image `sha256:5668e35e5ee021da4b9ce88a1964caf0e082e8ca01d81d1d64b6213a55c6add5`
  carries the published measurements. **[verified]** [S22][S24]

**sybil-solutions/sudoingX stack** (newer, same image repo): `deepseek-v4.1-flash-exl3-spark/`
builds `ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark` from **upstream vLLM main
@ `6e517b15c1833cf72a7f557ee32524d98682e617`** (compiled for 12.1a) + exllamav3 v1.6.0
@ `151539c7` + `sudoingX/dgx-spark-deepseek-v41` v1.1 patches 0001–0008, 0010–0021 and
its `vllm_exl3_moe` plugin @ `cc59c3609e8e671418f39eb92aa16b0e4f770b77` (Apache-2.0,
includes TensorFold code). It serves `0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw` and
`sudoingx/DeepSeek-V4.1-Flash-EXL3-2.7bpw` — note: `-1017`/base, **not `-1214`**.
**[verified]** [S24][S29]

**Mia-AiLab stack for `-1214` (TensorFold, not vLLM)**: see §4. **[verified]** [S25][S26]

### 3.4 Runtime-only patch (`--apply-vllm-pr`) vs build-time

- This repo's `--apply-vllm-pr` fetches a PR `.diff` and applies it at container runtime;
  it only accepts changes to installed Python files under `vllm/` and rejects anything
  needing native compilation, dependency changes, or packaging changes (README changelog
  2026-08-19; it also accepts full GitHub PR URLs, changelog 2026-09-05 — the repo's
  example being `local-inference-lab/vllm` PR #669, whose contents this research did not
  fetch). **[verified]** [S30]
- Therefore the EXL3 dual-Spark path **cannot** be delivered as a runtime PR patch:
  1. `exllamav3_ext` is a native CUDA extension that must be built for sm_121 (0xSero
     builds turboderp v1.5.3 from source in CI; the fork's `exl3.py` imports it lazily
     and fails without it). **[verified]** [S21][S24]
  2. `st_moe_ext` (0xSero's prefill grouped GEMM) is a `.cu` extension. **[verified]** [S24]
  3. The wiring edits anchor on the r38/jovian tree layout (`vllm/models/deepseek_v4_1/…`);
     `dev/infernal-invocation` uses a different package layout (its EXL3 backend lives
     under `vllm/model_executor/layers/quantization/`), so 0xSero's anchors would not
     apply there verbatim — and a fetch of
     `vllm/models/deepseek_v4_1` on `dev/infernal-invocation` failed (path not present
     on that branch). **[verified + inference]** [S21][F2]
  4. A purely-Python subset (the `st_exl3_moe.py`/`st_exl3_prefill.py` files + anchor
     edits) could in principle be shipped as a repo **mod** applied to the installed
     vLLM at runtime — but only against a vLLM whose B12X build exposes the trellis
     fused-MoE API, and only without the `ST_EXL3_PREFILL=st` fast path (which needs
     the `.so`). This is untested here. **[inference → §7]**

---

## 4. Dual-Spark deployment evidence

### 4.1 vLLM on 2× Spark — DeepSeek-V4.1-Flash (EXL3), measured

`0xSero/DeepSeek-V4.1-Flash-Two-Sparks` (MIT; 97 stars at fetch time; created 2026-10-03).
**[verified]** [S22]

- Topology: 2× DGX Spark (GB10, sm_121, arm64, 128 GB unified each), TP=2 over the
  QSFP/RoCE link; head serves the API on :8000, worker runs rank 1 headless; containers
  need `--network host --ipc host --privileged` + RDMA devices; host `memguard.sh` kills
  the containers if `MemAvailable` < 1 GiB (steady state with defaults: 2–3 GiB free).
- Serving config (campaign S016, measured on the historical host image `5668e35e`,
  ledger `sovereign-trellis campaigns/dsv41-2spark/serve2spark/LEDGER.md@a9ea365`,
  captured 2026-10-03):
  - `--kv-cache-dtype fp8 --block-size 256 --swa-block-size 128 --kv-cache-memory-bytes 2700000000` → 2,023,717 KV tokens
  - `--max-model-len 262144 --max-num-seqs 2 --max-num-batched-tokens 2048`
  - DSpark speculative decoding, k=7, adaptive verification
  - Engram `table_memory=disk` (io_uring/liburing in the image)
  - `--attention-backend B12X --linear-backend b12x --moe-backend b12x`
  - `FULL_DECODE_ONLY` CUDA graphs, `VLLM_USE_BREAKABLE_CUDAGRAPH=0`
  - `VLLM_ENABLE_ROCE_ALLREDUCE=1` (B12X RoCE one-shot all-reduce), NCCL over RoCE otherwise
  - `ST_EXL3_PREFILL=st`, `ST_EXL3_FUSED_ROWS=512`, `MALLOC_ARENA_MAX=2`
  - `--limit-mm-per-prompt '{"image":1}'`; `deepseek_v41` reasoning + tool-call parsers
  - Mounts: `/model` (HF repo root), `--workdir /model/exl3`, `ST_EXL3_PLAN=/model/exl3/plan/J268-ho-v31-K5n.json`
    (bank paths rewritten to `/model/exl3/{qn,q31,q31s}`); the checkpoint carries no
    native routed-expert tensors.
- Measured results (S016/S012, historical image): prefill 8k **2,050.1 tok/s**, 32k
  **2,060.6 tok/s**; code decode C1 **39.26–40.58 tok/s**, prose C1 ~29 tok/s, code C2
  aggregate 60.15 tok/s; KV pool 2,023,717 tokens; 262,144 max context; vision/tool/reasoning
  smoke-tested; 175k-token context recall passed (6/6 local-ai-registry lab gates);
  first boot ~11–13 min (weights + EXL3 banks ~15 s/layer + B12X JIT + graph capture).
- Quality vs native checkpoint (64 windows/panel, bootstrap 95% CI): v3.1 panel mean KLD
  0.0742 nats, top-1 agreement 0.917; legacy panel 0.0449 / 0.926.
- Disk: ~700 GB free NVMe on head (462 GB weights + ~197 GB during Engram reassembly),
  ~470 GB on worker.
- Caveat stated by the authors: these measurements used the **historical host image** and
  the full-upstream-checkpoint-plus-separate-expert-banks layout; they "have not been
  relabeled as results for the CI image or the compact public checkpoint." CI-image
  acceptance is pending (registry PR #154).

### 4.2 `-1214` on 2× Spark — TensorFold (not vLLM), measured

`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (Apache-2.0 recipe). **[verified]** [S25]

- Engine: upstream `ashhart/TensorFold` @ `83b5b7f1` (Zig 0.17.0, sm_121) +
  `zig/patches-upstream/0001`–`0118` (117 CUDA/Zig patches), TP=2 (one rank per Spark),
  dual-rail 200 GbE ConnectX-7 RoCEv2, GPU vision/video sidecar on rank 0.
- Checkpoint: `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` — EXL3 1.7.1, `mul1`
  codebook, 2.92 bpw, `mtp_bits: 4`, `head_bits: 6`; 212,879,193,699 B ≈ **198.3 GiB**
  (41 shards; `quantization_config.quant_method: "exl3"` in config.json; keeps the full
  native `original_quantization_config` fp8/fp4-expert record). **[verified]** [S26]
- Engram: **external** — native `-1214` shards 47–48 (~189 GiB, head only), packed to
  NVMe (+~94 GiB per Spark); ~600 GiB free needed on head, ~300 GiB on worker; ~390 GiB
  downloaded to head total. **[verified]** [S25][S28]
- Memory: "~99 GiB EXL3 weights + ~2.62 GiB FP8 KV pool per Spark (~7.8–11.5 GiB free
  RAM after load with v1.5.2 defaults)". KV pool: 1,572,864 tokens shared FP8 MLA
  (1,790 B/token, `KV_SPLIT=0` replicated), native 1M context per stream, `PARALLEL=4`.
- Measured (spark5+spark6, `EXPERT_TOPP=0.85`, DSpark on): prose decode C1–C4 aggregate
  66.2 / 93.3 / 114.2 / 129.6 tok/s; code C1 86–93 tok/s (peak 99.0); prefill 2K–256K
  2,328–3,006 tok/s (256K: 112.86 s TTFT); OpenAI `prediction` copy-drafting 196.4 tok/s;
  structured C1 131.6 tok/s; needle-in-haystack 8K/32K/128K 3/3 PASS.
- Features: Anthropic Messages API, vision up to 50 images + video, DSpark drafts
  (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`), loop guard,
  memguard floors (`FLOOR_GIB=3.5`, `MEMGUARD_GIB=2.0`).
- A sister **4× Spark** `-1214` recipe exists (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`
  / `Picom-code/pico-dgx-ds4`), referenced in credits but not fetched here. [S25; §7]

### 4.3 Native V4.1 on 3x/4× Spark (context for the fit math)

`MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks` (AGPL-3.0; SGLang, not vLLM) serves native
`deepseek-ai/DeepSeek-V4.1-Flash-1017` on 3×/4× Sparks: decode prose C1 51.0 tok/s (TP3),
87.7 tok/s (TP4, production line), prefill ~2,000 tok/s (TP3) and 4,059–5,925 tok/s
(TP4 cold), 1M-context needle passed on TP4. Its "Why three Sparks" table is the
authoritative native-fit statement (§5). **[verified]** [S27]

### 4.4 What was NOT found

- No GitHub/HF primary source showing **vLLM** serving **`-1214`** on 2× Spark (the
  vLLM dual-Spark evidence is `-Flash`/`-1017` EXL3; the `-1214` dual-Spark evidence is
  TensorFold). **[verified absence within GitHub+HF scope]**
- No NVIDIA Developer forums / Reddit / X sweep was possible (web-search tool 402);
  treat community chatter beyond GitHub/HF as unsearched. **[limitation]** [F1]

---

## 5. Memory / fit analysis

### 5.1 Native `-1214` checkpoint (HF API arithmetic)

| Quantity | Bytes | GiB | Source |
|---|---:|---:|---|
| Total checkpoint (48 shards) | 510,304,183,238 | 475.3 | [S2] |
| Engram shards 47+48 (101,535,150,936 + 101,537,926,640) | 203,073,077,576 | 189.1 | [S3] |
| Everything else (46 shards) | 307,231,105,662 | 286.1 | arithmetic on [S3] |

Cross-checks: Mia AI Lab measures the `-1017` sibling at "476 GiB on disk", Engram
"189 GiB", GPU-resident "**~305 GiB** of MXFP4 experts plus FP8 dense weights" after
Engram→NVMe (their figure runs ~19 GiB above my shard arithmetic — likely runtime
structures or a different revision; both numbers are cited as-is). **[verified]** [S27]
The requester's reference list quotes "~188.83 GiB" for the Engram tables — consistent
with the 189.1 GiB shard sum. **[requester-provided]**

### 5.2 Dual-Spark fit

- Raw pool: 2 × 128 GB = 256 GB ≈ 238.4 GiB; usable per Spark measured by Mia AI Lab:
  **121.7 GiB** (their GB10 figure; note the GB/GiB conventions in community reports are
  not perfectly consistent — 121.7 GiB ≈ 130.7 GB, above the nominal 128 GB decimal;
  flagged in §7). **[verified + inference]** [S25][S27]
- Native V4.1 at TP2, Engram on disk: ~286–305 GiB resident ÷ 2 = **~143–145 GiB per
  rank > 121.7 GiB → does NOT fit** (Mia's table: "2 ranks | 145 GiB | no"; 3 ranks
  ~101 GiB → yes; TP4 ~77 GiB → yes). Even at `gpu_memory_utilization=1.0` the 238 GiB
  raw pool is below the resident weights. 0xSero's patcher independently documents
  native routed experts alone at ~134 GiB/rank on TP2 → GB10 OOM. **[verified]** [S27][S24]
- This matches this repo's own shipping decision: native DeepSeek-V4.1 recipes exist
  only for **3x** (`recipes/3x-spark-cluster/deepseek-v4.1-flash.yaml`, TP3,
  `gpu_memory_utilization: 0.87`, `--engram-config '{"cpu_offload":false,"table_memory":"disk"}'`,
  `max_num_seqs: 2`) and **4x** (`recipes/4x-spark-cluster/deepseek-v4.1-flash.yaml`,
  TP4, same pattern); no dual-Spark V4.1 recipe exists. **[verified]** [S30]
- KV is cheap once weights fit: only the 4 `kv_source` layers (2, 8, 14, 20) store full
  KV — Mia measures 1,670.75 B/token/rank (SGLang TP3, replicated FP8 MLA latent);
  0xSero's 2.7 GB fp8 pool holds 2,023,717 tokens (~1,334 B/token); Mia's 2× stack uses
  1,790 B/token. So the binding constraint is weights, not KV. **[verified]** [S27][S22][S25]

### 5.3 EXL3 dual-Spark fit (the working path)

| Checkpoint | Size | Per rank (TP2) | Headroom vs 121.7 GiB | Source |
|---|---:|---:|---|---|
| `Mia-AiLab/...-1214-EXL3-v3-2.9bpw` (mul1, 2.92 bpw) | 212.9 GB = 198.3 GiB | ~99 GiB (Mia's measurement) | ~22 GiB → 1.5M-token KV pool (2.62 GiB/rank) + DSpark + vision sidecar, 7.8–11.5 GiB still free | [S26][S25] |
| `0xSero/DeepSeek-V4.1-Flash-Spark` (MUL1, 2.77 bpw; incl. native Engram shards) | ~462 GB (430.2 GiB usedStorage) | measured working: 2.7 GB KV pool, 2–3 GiB free steady state | fits per S016/S012 measurements | [S23][S22] |
| `Mia-AiLab/...-1214-One-DGX-Spark` (1.55 bpw adaptive, single Spark, TensorFold) | 116.5 GB = 108.5 GiB | n/a (1 rank) | fits one Spark; Engram external (`external_engram.json` + shards 47–48 of native repo) | [S28] |

Sanity check on bpw→size: routed experts are ~543B of the 763B params (384 experts × 40
layers × 3 × 5120 × 2304, derived from [S4]'s config); at 2.77–2.92 bpw that is ~188–198
GB for the expert block alone, consistent with the observed totals after subtracting the
byte-identical dense/attention/Engram parts. **[inference]**

**Conclusion:** dual Spark can serve the V4.1 family **only** with EXL3-class routed-expert
compression (~2.8–2.9 bpw) + Engram on disk + (for `-1214`) either the TensorFold stack
(proven) or a vLLM stack with EXL3 wiring proven on the `-Flash`/`-1017` revisions.
**[verified + inference]**

---

## 6. Recommended recipe shape for spark-vllm-docker (SYNTHESIS — not a sourced fact)

The following is my recommendation, synthesized from §3–§5. It is deliberately separated
from the sourced findings above.

### 6.1 Do not promise native `-1214` on dual Spark

Keep the existing native V4.1 3x/4x recipes untouched (`recipes/3x-spark-cluster/`,
`recipes/4x-spark-cluster/`; image `vllm-node-b12x`, `--load-format b12x`, B12X
attention/linear/moe backends, `--engram-config '{"cpu_offload":false,"table_memory":"disk"}'`,
DSpark 7 tokens, `deepseek_v41` parsers, `gpu_memory_utilization: 0.87`). Any dual-Spark
V4.1 documentation should state plainly that the native checkpoint needs ≥3 Sparks.

### 6.2 Option A (recommended first step): external proven stacks, documented not rebuilt

- **vLLM on dual Spark (V4.1-Flash/-1017 EXL3):** use
  `ghcr.io/0xsero/deepseek-v4.1-flash-spark@sha256:3cbc8ec0…` (or the measured historical
  `5668e35e…`) with `0xSero/DeepSeek-V4.1-Flash-Spark` and the flag set in §4.1. In
  repo terms: launch manually with `launch-cluster.sh -t <image>` (the repo's launcher
  supports arbitrary tags), or extend the recipe system to accept an external image.
  Keep 0xSero's memguard idea — the repo already has `--earlyoom`, which covers the same
  failure mode (unified-memory wedge).
- **`-1214` specifically on dual Spark:** the only proven path is Mia-AiLab's
  TensorFold stack (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` +
  `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` + native Engram shards 47–48).
  That is outside this repo's vLLM-centric model; document it as a pointer, do not
  wrap it.
- Rationale: zero build engineering, measured performance, and the CI-image acceptance
  gate (registry PR #154) is owned upstream.

### 6.3 Option B (follow-up engineering): an in-repo B12X+EXL3 build profile

Smallest viable patch path if the repo wants a first-class dual-Spark V4.1 recipe on
`vllm-node-b12x`:

1. **Build-time, not runtime.** Add a build profile (e.g. `--exp-exl3` next to
   `--exp-b12x`) that (a) builds `turboderp-org/exllamav3` (v1.5.3 per 0xSero's pin, or
   v1.6.0 per the newer sybil image) with `exllamav3_ext` for sm_121, and (b) applies the
   EXL3 routed-expert wiring. `--apply-vllm-pr` cannot do this (native compilation is
   rejected by design, §3.4).
2. **Wiring choice:** either vendor 0xSero's MIT `patch/` (st_exl3_moe/st_exl3_prefill/
   st_moe_ext, adapted to the fork's package layout — their anchors target the r38/jovian
   tree, not `dev/infernal-invocation`), or rely on the fork's generic
   `vllm/model_executor/layers/quantization/exl3.py` (already on the branch) and feed it
   a checkpoint in its expected format (`quantization_config.json` + `tensor_storage`,
   or `hybrid_tr3_tail` rank-sliced). Whether Mia's `-1214` EXL3 checkpoint satisfies
   that format **and** avoids the `--enforce-eager` requirement (which would cost CUDA
   graphs and decode throughput) is untested — this is the main risk of Option B.
3. **B12X API check:** confirm the `b12x` wheel this repo builds (`lukealonso/b12x@master`)
   exposes `fused_moe` with `exl3_trellis_mcg` / `mixed_trellis`; otherwise pin
   `local-inference-lab/b12x@ce419b52` (0xSero's pin) as Option B does.
4. **Checkpoint + flags:** `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (the only
   `-1214` EXL3 quant found) + native `-1214` Engram shards 47–48 on NVMe; flags modeled
   on §4.1 (TP2, fp8 KV with explicit `--kv-cache-memory-bytes`, block 256 / SWA 128,
   `--max-model-len` bounded (0xSero used 262144; Mia runs 1M per stream),
   `--max-num-seqs 2`, DSpark adaptive, `table_memory: disk`, B12X backends,
   `FULL_DECODE_ONLY` graphs, `VLLM_USE_BREAKABLE_CUDAGRAPH=0`,
   `VLLM_ENABLE_ROCE_ALLREDUCE=1`, `MALLOC_ARENA_MAX=2`, `--limit-mm-per-prompt '{"image":1}'`,
   `deepseek_v41` parsers).
5. **Gate on a live Spark test** before any recipe ships (repo convention: recipes are
   tested on real clusters; the B12X image is nightly-CI-built but EXL3 would be new).

### 6.4 What NOT to do

- Do not try to serve native `-1214` (or native V4.1) on 2× Spark by raising
  `gpu_memory_utilization` or shrinking `max_model_len`: the weights alone (~286–305 GiB)
  exceed the 2×128 GB pool (§5).
- Do not expect a single `--apply-vllm-pr <N>` to unlock dual-Spark V4.1: no such
  upstream PR exists (upstream merged the model, DSpark, parsers, and Engram config, but
  the Spark-specific EXL3/sm_121 memory work lives in forks/images, §3).

---

## 7. Open questions / uncertainties

1. **`-1214` on vLLM dual Spark is unproven.** The vLLM dual-Spark evidence covers
   `DeepSeek-V4.1-Flash` / `-1017` EXL3 checkpoints; the `-1214` dual-Spark evidence is
   TensorFold. Whether Mia's `-1214` EXL3 checkpoint runs on 0xSero's vLLM image (or the
   fork's generic `exl3.py`) is untested: formats differ (0xSero: fp8 config + external
   `exl3/` banks + `ST_EXL3_PLAN`; Mia: `quant_method: exl3` + `quantization_config.json`
   `tensor_storage`, mul1). **[gap]**
2. **Fork branch layout.** `exl3.py` exists on `dev/infernal-invocation`, but the
   `vllm/models/deepseek_v4_1/` package does not (fetch failed); whether that branch's
   DeepSeek-V4.1 model package can resolve an `exl3` quantization for RoutedExperts
   without 0xSero-style wiring is unverified. **[gap, F2]**
3. **B12X trellis API availability** in `lukealonso/b12x@master` (the wheel this repo
   builds) vs `local-inference-lab/b12x@ce419b52` (0xSero's pin) vs B12X 1.3.0 (which
   #766 says removed the older rank-sliced entry points). **[gap]**
4. **`--enforce-eager` risk:** the fork's generic EXL3 path requires eager execution for
   non-rank-sliced checkpoints; if Mia's checkpoint is not rank-sliced (`hybrid_tr3_tail`
   unknown — their config.json was only partially inspected), CUDA graphs would be off
   and decode throughput would suffer vs 0xSero's measured 39–41 tok/s. **[inference]**
5. **Upstream `-1214` recognition:** PR #67142's rebase note says main `99ba8f3a028`
   "adds the 1214 variant" to the DSV4.1 recipe file; the recipe file itself was not
   fetched. Upstream stock-vLLM support for `-1214` on sm_121a Spark hardware is
   otherwise unestablished (SM120 caveats in #67142: ≥0.34.0, no mxfp4 indexer, no
   adaptive verification until #65527). **[partial]**
6. **GB/GiB conventions:** Mia's "121.7 GiB usable" per Spark exceeds 128 GB decimal
   (119.2 GiB); community numbers are not unit-consistent. Fit conclusions use each
   source's internally consistent figures; the "does not fit" verdict holds under any
   convention (286+ GiB resident vs ≤256 GB raw). **[note]**
7. **0xSero CI image acceptance** (registry PR #154) was pending at fetch time; published
   measurements belong to the historical host image. **[verified-pending]**
8. **Not searched:** Reddit/X/NVIDIA forums (websearch 402), `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`
   (engine unverified), `sudoingX/dgx-spark-deepseek-v41` (cited via sybil README only),
   `deepseek-ai/DeepSeek-V4.1-Flash-1017` repo itself, and `local-inference-lab/vllm` PR
   #669 (repo README example only). **[limitation]**

---

## 8. Sources

Numbered sources cited above. "Fetched" = retrieved during this research thread
(2026-12-20) via webfetch/GitHub API/HF API.

- **[S1]** https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 — model card (exists; 763B; MIT; image-text-to-text; benchmarks; created 2026-12-12 per API metadata fetched earlier in this research thread).
- **[S2]** https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 — API: safetensors params (F8_E4M3 204.0B / I8 557.2B / BF16 1.98B / F32 42.3M; total 763,205,315,794), totalFileSize 510,304,183,238.
- **[S3]** https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main — file listing: 48 shards; shards 47–48 ≈ 101.54 GB each.
- **[S4]** https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json — architectures/quant/text/vision/engram/dspark config (also cross-checked against the identical text_config inside [S23] and [S26]).
- **[S5]** https://github.com/vllm-project/vllm/pull/56214 — `[Model] Support DeepSeek-V4.1-Flash`, merged 2026-09-11 (API).
- **[S6]** https://github.com/vllm-project/vllm/pull/56208 — V4.1 frontends/parsers, merged 2026-09-10 (API). (Also #56201 closed unmerged: https://github.com/vllm-project/vllm/pull/56201)
- **[S7]** https://github.com/vllm-project/vllm/pull/57152 — causal image SWA fix, merged 2026-09-16 (API).
- **[S8]** https://github.com/vllm-project/vllm/pull/60762 — the SM120 kernel-block-size fix first released in vLLM 0.34.0 (without it, vLLM ≤0.33.0 cannot start DeepSeek-V4.1 on SM120); cited via [S17], not fetched directly.
- **[S9]** https://github.com/vllm-project/vllm/pull/46995 — DSpark, merged 2026-07-01 (API). (Also #46965 closed unmerged.)
- **[S10]** https://github.com/vllm-project/vllm/pull/47093 — DSpark speculator checkpoints, merged 2026-07-02 (API).
- **[S11]** https://github.com/vllm-project/vllm/pull/47808 — adaptive verification, merged 2026-08-12 (API).
- **[S12]** https://github.com/vllm-project/vllm/pull/54371 — `--engram-config` semantics, merged 2026-09-09 (API).
- **[S13]** https://github.com/vllm-project/vllm/pull/56512 — DS V4.1 Engram async prefetch/DP sharding, merged 2026-09-13 (API search listing).
- **[S14]** https://github.com/vllm-project/vllm/pull/56757 — Disk-backed Engram tables for V4.1, closed **unmerged** (API search listing).
- **[S15]** https://github.com/vllm-project/vllm/pull/57491 — ROCm host-memory Engram, merged 2026-09-21 (API search listing).
- **[S16]** https://github.com/vllm-project/vllm/pull/57651 — dp_shared_memory default, merged 2026-09-21; 188.8 GiB `/dev/shm` tables; GSM8K 0.931 GB200 (API).
- **[S17]** https://github.com/vllm-project/vllm/pull/67142 — SM120 recipe row (open); vLLM ≥0.34.0 for SM120 (#60762); "main adds the 1214 variant" (API).
- **[S18]** https://github.com/vllm-project/vllm/pull/63619 — DSpark under PP on 2× GB300 (open; overlays: https://github.com/ebfio/deepseek-v41-flash-pp2-pair) (search listing).
- **[S19]** https://github.com/local-inference-lab/vllm/pull/190 — EXL3 Trellis backend merged into `dev/gilded-gnosis` 2026-07-30 (API).
- **[S20]** Fork EXL3 sweep (GitHub search API, `repo:local-inference-lab/vllm exl3`, 132 hits): open PRs #279, #280, #297, #300, #306, #312, #314, #316, #397, #455, #474, #562, #766; issues #203, #204, #263, #265, #282, #311, #396, #406, #408, #435, #451, #452. Representative: https://github.com/local-inference-lab/vllm/pull/562 , https://github.com/local-inference-lab/vllm/pull/766 , https://github.com/local-inference-lab/vllm/issues/435 .
- **[S21]** https://github.com/local-inference-lab/vllm/blob/dev/infernal-invocation/vllm/model_executor/layers/quantization/exl3.py — 98,815 B on the branch behind this repo's B12X image (contents API + full file read); blob `bcb58fb8dc637f6ebfa6183e5f7bb20e62ac2a64`.
- **[S22]** https://github.com/0xSero/DeepSeek-V4.1-Flash-Two-Sparks — README (fetched raw): topology, S016/S012 measurements, config table, memguard, troubleshooting, credits.
- **[S23]** https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-Spark — HF repo (API + config.json + file listing): `exl3/{qn,q31,q31s}` banks, plan `J268-ho-v31-K5n.json`, ~461.9 GB usedStorage, base_model `deepseek-ai/DeepSeek-V4.1-Flash`.
- **[S24]** https://github.com/sybil-solutions/local-ai-images (redirects from `0xSero/local-ai-images`) — `deepseek-v4.1-flash-spark/{Dockerfile,README.md,patch/patch_vllm.py}` and `deepseek-v4.1-flash-exl3-spark/README.md` (fetched raw); pins, build-time patcher, ~134 GiB/rank native-expert OOM note, CI image digest + run 37138684406 @ `93e001cf…`, registry PR #154 pending.
- **[S25]** https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks — README (fetched raw): TensorFold engine + patches 0001–0118, 198 GiB checkpoint / ~99 GiB per rank, 1.5M-token KV pool, performance tables, disk requirements.
- **[S26]** https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw — API + config.json: `quant_method: exl3`, EXL3 1.7.1, mul1, avg_bits 2.92, mtp_bits 4; totalFileSize 212,879,193,699; 41 shards; no Engram shards (external).
- **[S27]** https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks — README (fetched raw): native `-1017` on 3x/4x Sparks via SGLang; 476 GiB on disk / 189 GiB Engram / ~305 GiB resident; fit table (2 ranks 145 GiB → no; 3 ranks ~101 GiB → yes; TP4 ~77 GiB); KV 1,670.75 B/token/rank; attribution to 0xSero's 4× RTX PRO recipe and knapcio's TP4 fork.
- **[S28]** https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark — API: single-Spark 1.55 bpw TensorFold quant; totalFileSize 116,505,540,238; `external_engram.json`; `mtp-*.safetensors`, `dense-*`, `routed-*`, `vision.safetensors` layout.
- **[S29]** https://github.com/sudoingX/dgx-spark-deepseek-v41 — referenced via [S24] (v1.1 `dsv41-serve:v4`, patches 0001–0021, `vllm_exl3_moe` plugin @ `cc59c360…`); not fetched directly.
- **[S30]** This repo: `README.md` (changelogs: B12X branch `dev/infernal-invocation` 2026-08-14; `--apply-vllm-pr` 2026-08-19/2026-09-05; V4.1 3x/4x recipes ~73 t/s 2026-10-05; b12x-from-lukealonso/b12x 2026-07-14), `recipes/3x-spark-cluster/deepseek-v4.1-flash.yaml`, `recipes/4x-spark-cluster/deepseek-v4.1-flash.yaml`, `recipes/deepseek-v4-flash-vision-exp.yaml` (dual-Spark V4 pattern), `AGENTS.md`.
- **[requester-provided]** Facts supplied by the parent session's verified-reference list (0xSero Two-Sparks details, Mia One-DGX-Spark TensorFold 1.55 bpw + patches 0001–0102, Mia 3x/4x fit numbers, Mia 2x TensorFold 2.92 bpw): cross-checked against [S22]–[S28] wherever they overlap; no contradictions found.

### Failed / empty fetches

- **[F1]** Web-search tool: HTTP 402 (payment required) for the entire session — no
  general web search was possible; community sweep limited to GitHub API + HF.
- **[F2]** `https://api.github.com/repos/local-inference-lab/vllm/contents/vllm/models/deepseek_v4_1?ref=dev/infernal-invocation`
  — fetch failed (path not present on that branch; the fork's EXL3 backend lives under
  `vllm/model_executor/layers/quantization/` instead, and the r38/jovian tree uses
  `vllm/models/deepseek_v4_1/`).
- `0xSero/local-ai-images` → resolved via GitHub's repo-transfer redirect to
  `sybil-solutions/local-ai-images` (not a failure, but note the rename).
---

## 9. Addendum (2026-12-20, parent session): the dual-Spark `-1214` vLLM path

The sections above predate the user-supplied references and the follow-up
fetches below. This addendum records what was verified afterwards and what it
changed.

### 9.1 The proven vLLM path for `-1214` on two Sparks is Avifenesh's

`avifenesh/drinkme`, branch `serve/deepseek-1214-spark` (HEAD
`81b99921c5c4a6fc129dd4104ff96f83fa7b2c50`, 2026-12-16), recipe
`recipes/deepseek-1214-spark/`:

- **Checkpoint**: `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (created
  2026-12-15; MIT; `quant_method: deepseek_v41_exl3`; routed experts average
  2.7944 bpw; 189.67 GiB core weights; per-layer `model-exl3-L00..L39`,
  `model-exl3-head`, `model-exl3-mtp`, `model-exl3-mtp-experts` shards;
  `exl3_moe_plan.json`; `dspark_conf_feat_head.npz`; its own
  `chat_template.jinja` and `encoding/encoding.py`). Built specifically to run
  "across two 128 GB DGX Sparks"; stock vLLM cannot load the split gate/up
  projections without the rank-block patch. Quality vs the native `-1214`
  checkpoint on 254,846 assistant positions: mean KL 0.01462, top-1 96.43%
  (better than Mia v3 2.9 bpw's 0.02145 / 95.53% on the same panel).
- **Engram**: native `deepseek-ai/DeepSeek-V4.1-Flash-1214` shards
  `model-00047/00048-of-00048.safetensors` (~203 GB, revision
  `8108c1f477ea07125394e8be834696f6f9b13cfe`) downloaded into the same flat
  directory; ~407 GB per Spark.
- **Image**: `ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark` pinned by
  digest `5817414f92e9bec0406dfc4575e16b282209f0cb1ead16fe53d51bac7ac9e9e4`;
  the registry also carries tags `v1.1-ci` and
  `sha256-5817414f92e9bec0406dfc4575e16b282209f0cb1ead16fe53d51bac7ac9e9e4`
  (ghcr tags list, fetched 2026-12-20). Stack per the Sybil README: base
  `vllm/vllm-openai` v0.31.0 arm64, vLLM main
  `6e517b15c1833cf72a7f557ee32524d98682e617` compiled for `12.1a`, ExLlamaV3
  v1.6.0 `151539c77abc7ab7425d30da7a4e8e3c5c154e7b`, sudoingX
  `dgx-spark-deepseek-v41` v1.1 `cc59c3609e8e671418f39eb92aa16b0e4f770b77`
  (patches 0001-0021 + `vllm_exl3_moe` plugin). linux/arm64 only.
- **Runtime patches** (six groups, applied per container start by
  `install.sh`, sha256-verified before/after): `01-rank-block` (rank-block
  loader for split EXL3 gate/up), `02-chat-1214` (1214 `tokenize_prompt`
  control-token boundaries), `03-memory`, `04-prefill`, `05-decode`,
  `06-transport`. Plus Spark kernel modules (`spark_dense.py`, `spark_pfx.py`,
  `spark_sign_views.py` + CUDA/C++ sources), the pinned 1214 prompt encoder
  installed from `/model/encoding/encoding.py`, and the sm_121 FlashInfer
  sparse-MLA decode table.
- **Measured serve config** (text profile): TP2, `--gpu-memory-utilization
  0.88`, `--load-format auto`, `--max-model-len 1048576`, `--max-num-seqs 8`,
  `--max-num-batched-tokens 3072`, `--kv-cache-memory-bytes 2214592512`,
  `--engram-config '{"cpu_offload":true,"dp_shared_memory":false,
  "disk_offload":true,"disk_threads":256}'`, DSpark k=5 probabilistic,
  `FULL_DECODE_ONLY` CUDA graphs (capture sizes 1-48), `deepseek_v41`
  tokenizer/reasoning/tool parsers, `--limit-mm-per-prompt {"image":0}`;
  vision profile: 131072 context, 2 seqs, 2048 batch, 671088640 KV bytes,
  1 image. Upstream results: 1,048,064-token retrieval (first token 525.4 s),
  130,336-token vision request (77.8 s), ≥112 GiB `MemAvailable` per idle node
  required.
- **Prebuild**: `prebuild.py` JIT-compiles all extensions (plugin kernels,
  Engram disk reader, Spark kernels) and runs `check_scratch.py` (bit-exact
  prompt-kernel parity) before weights load "so nvcc has room on GB10";
  ~5 min per Spark on a fresh clone, cached under `TORCH_EXTENSIONS_DIR`.

This is the "patches on vLLM" the user heard about: they are Avifenesh's six
patch groups (rank-block loader among them) on the Sybil/sudoingX image — not
an upstream vLLM PR. §1 item 4 ("no primary source shows vLLM serving `-1214`
on dual Spark") is superseded: no such source existed at research time, but
Avifenesh's repo (fetched 2026-12-20 at the pinned commit above) is exactly
that.

### 9.2 The in-repo B12X EXL3 path remains checkpoint-blocked

- `local-inference-lab/vllm@dev/karmic-kraken` (the branch `build-and-copy.sh`
  currently pins for `--exp-b12x`) has a clean B12X-native EXL3 backend:
  `vllm/model_executor/layers/quantization/exl3.py` (10,255 B) +
  `utils/exl3.py` (TP extent planning), selecting `quant_method: "exl3"`
  checkpoints with an `exl3-manifest.json` + `exl3-layer-*.safetensors`
  (`exl3-v1`) container and MXFP8 dense weights; no `exllamav3_ext`
  dependency; modular-kernel path.
- The pinned FlashInfer B12X wheel (`local-inference-lab/flashinfer@9873d7a`,
  arch 12.1a — the exact commit in `build-and-copy.sh` and the cached
  `.wheel-cache` wheel) ships the matching side: top-level `b12x` compat
  package, `b12x.moe.checkpoints.exl3` (`read_exl3_manifest`,
  `read_exl3_layer`, `trellis_from_exl3`), trellis fused-MoE kernels,
  W4A16/mixed-trellis kernels.
- **But** no `-1214` EXL3 checkpoint in the `exl3-v1` manifest format was
  found: Mia's `-1214` EXL3 quants are TensorFold/ExLlamaV3-format
  (`quant_method: "exl3"` + `quantization_config.json`, 41 standard shards),
  Avifenesh's is `deepseek_v41_exl3` format, and 0xSero's is the `-Flash`
  revision with external expert banks. An in-repo `vllm-node-b12x` recipe for
  `-1214` therefore still awaits a compatible checkpoint (or a converter);
  §6.3 Option B stands as the follow-up engineering path.

### 9.3 What this repo now ships

- `recipes/deepseek-v4.1-flash-1214.yaml` — dual-Spark (TP2, cluster-only)
  recipe wrapping §9.1: `pull_image: true` on the pinned Sybil tag, the new
  mod, upstream's measured env/flags adapted to this repo's launcher
  (node ranks/master addresses come from `launch-cluster.sh`;
  `TORCH_EXTENSIONS_DIR` redirected into the host-mounted `~/.cache/vllm` so
  JIT builds persist; fabric/NCCL vars per the repo's RoCE conventions;
  `EXL3_RDMA_GID=1` because both twin RoCE functions carry the link-local GID
  at index 1 while the plugin default index 3 is primary-function-only).
- `mods/deepseek-v4.1-flash-1214-spark/` — vendored patch groups, kernels,
  sha256 manifests, prebuild/check-scratch scripts and notices from
  `avifenesh/drinkme@81b9992` (Apache-2.0), with a `run.sh` adapting upstream
  `install.sh` + `build` to this repo's fresh-container mod flow.
- Status: dry-run validated only (`tests/test_recipes.sh` 68/68). Not tested
  on live Sparks; the model directory must be assembled manually (two HF
  repos in one flat directory) and mounted at `/model`. The upstream
  `guard.py` supervisor (1.5 GiB memory floor, TP2 peer heartbeat) is not
  vendored; use `--earlyoom` for the memory floor and be aware a dead peer
  rank can leave the survivor hanging.

The shipped recipe defaults `--max-model-len` to 524288 (512K) at the
requester's preference; upstream's measured text profile ran 1048576. The
fixed ~2.06 GiB KV pool (~1.5M tokens at the measured ~1,334-1,790 B/token)
still covers 512K contexts. It defaults `--limit-mm-per-prompt` to
`{"image":2}` and enables `VLLM_USE_RUST_FRONTEND=1` for the regular-lane
Rust OpenAI frontend.

### 9.4 The wider `-1214` EXL3 ecosystem (fetched 2026-12-20, after §9.1-9.3)

Every measured dual-Spark vLLM path for `-1214` is a **custom image on top of
upstream vLLM plus an EXL3 plugin** — none uses the B12X fork's `exl3.py`:

- **sfxnz** (`sfxnz/DeepSeek-V4.1-Flash-1214-EXL3`, MIT pack; recipe
  `sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark`): MCG
  per-expert mixed-K (K∈{2,3,4}), 2.780 bpw, ExLlamaV3 v1.7.4. Image
  `dsv41-flash-exl3-sm121:e23-1214`. Serving stack: vLLM + **AGPL-3.0-only**
  `vcruz305/vllm-exl3` plugin and `p2b` kernels, patched in the recipe's
  `docker/patch/` (dozens of scripts: decoder_replay, dspark_block2/fast_draft,
  dense_gemv(+.cu), widen_p2b_*, chat_encoder_1214, engram disk/prestage,
  uma/vision/decoder hooks; network serving of the patched `vllm-exl3` carries
  AGPL disclosure obligations). Their model card states stock vLLM and
  ExLlamaV3 wheels cannot load per-expert mixed-K packs. Measured on 2× Spark:
  prose decode C1 49.28 tok/s, C4 aggregate 100.41, prefill up to 4,407 tok/s,
  2.28M lossless FP8 KV tokens (6 GiB), cold startup 95.5 s, served KL vs
  native 0.018067 (top-1 0.9598), MMLU 94.74%.
- **diffbot** (`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`):
  MUL1 3-bit + int4 Engram + DSpark EXL3 drafter, but built for **2× RTX PRO
  6000 (sm_120 discrete)**: prebuilt sm_120 kernels (xmoe, n114, n154), PCIe
  P2P 8-bit all-reduce, host-RAM expert offload with an AVX-512 CPU runtime,
  pinned to vLLM `nightly-5555a2d8` + PRs #59585/#61039/#61142/#60792/#62196 +
  their patches; `patches/vllm-exl3/` is AGPL-3.0-only. Not portable to Spark's
  unified-memory GB10 (no PCIe host/device split, ARM hosts).
- **local-inference-lab/vllm PR #766** (open, "adapted for B12X 1.3.0"): adds
  the 2,965-line rank-sliced EXL3 stack (`hybrid_tr3_tail` metadata,
  per-expert `trellis|suh|svh|mcg` tensors, GLM-5.3-Flash/GLM5next integration,
  draft-quant hydration, `VLLM_EXL3_*` env knobs). Targets GLM-style tr3
  checkpoints, not any `-1214` pack; the merged karmic-kraken `exl3.py` (10 KB)
  still expects the `exl3-v1` manifest container with MXFP8 dense.

Conclusion: integrating a community `-1214` stack into this repo's B12X build
lane means porting that stack's patches/plugin/kernels onto the
`dev/karmic-kraken` tree (different package layout and anchors), building
ExLlamaV3 for sm_121, and iterating against live Sparks — build-time
engineering, not a runtime mod, and gated on hardware this development
environment does not have. The alternative in-repo paths remain §6.3 Option B
(checkpoint in `exl3-v1` format or a converter) and tracking the fork's open
EXL3 PRs.

### 9.5 In-repo build via the regular lane's patchset (added 2026-12-20;
replaces the earlier separate-lane draft after the repository owner chose a
Qwen3.8-style patchset on the regular lane)

The stack is built in-repo rather than pulled from a third-party registry.
There is no separate Dockerfile lane: the regular `Dockerfile` gains a
ref-gated patchset and component block, following the `docker/patches/qwen3.8`
pattern.

- **Trigger.** Self-gating, no enable flag. The `Dockerfile` builder stage
  applies the series only when `git rev-parse HEAD` equals the pinned commit
  `6e517b15c1833cf72a7f557ee32524d98682e617` from the upstream
  `vllm-project/vllm` repository (`ARG DSV41_EXL3_VLLM_PIN`, declared
  identically in both stages) and, when the gate fires, records the
  requested commit in `/workspace/.dsv41-exl3-commit` *before* the series'
  patch commits move HEAD; the dump-refs step copies that marker into the
  wheel set. The runner stage builds the EXL3 components only when the wheel
  set carries `.dsv41-exl3-commit` equal to the pin (the builder's
  `.vllm-commit` records the post-patch HEAD and can never equal the pin).
  The recipe selects the tree via `--vllm-ref` in `build_args`, alongside the
  torch pins (`2.13.0`/`0.28.0`/`2.11.0`) that mirror the measured stack's
  base image. Every other build is unaffected (series skipped, components
  skipped).
- **Builder stage.** `docker/patches/dsv41-exl3/vllm/` holds the 26-patch
  sudoingX `dgx-spark-deepseek-v41` series, applied by
  `docker/apply_patch_series.sh` in `vllm/series` order when the checkout
  matches the pin: the 20 v1.1 patches (0001-0008, 0010-0021; upstream
  numbering skips the withdrawn 0009), vendored unmodified from
  `sudoingX/dgx-spark-deepseek-v41@cc59c360` (Apache-2.0), plus six
  compatible v2.1 patches (0023, 0024, 0027, 0028, 0032, 0038) from
  `sudoingX/dgx-spark-deepseek-v41@a66a7f29` (Apache-2.0); five are
  byte-identical to upstream and 0038 is context-rebased onto this subset
  (upstream's hunk context assumed unvendored patch 0036; payload unchanged),
  so all 26 apply with plain `git apply` without three-way base blobs.
  The six v2.1 patches require neither the v2.1 plugin nor any change to the
  drinkme manifests; 0024 is on by default, and the recipe enables 0028,
  0032, and 0038, while 0027 stays off under the recipe's probabilistic
  DSpark drafting (it needs greedy drafts). The other eleven v2.1 patches
  are omitted because they need the v2.1 plugin, conflict with the drinkme
  layer, or are superseded by it — see
  `docs/research/deepseek-v4.1-more-patches.md`. The qwen3.8 preset series
  is auto-skipped for non-main refs, so the two series never mix.
- **Runner stage.** A `.vllm-commit`-gated block builds ExLlamaV3
  `151539c7` (MIT) for the stage's `TORCH_CUDA_ARCH_LIST`, clones the sudoingX
  recipe at `cc59c360` to build/install the `vllm_exl3_moe` plugin (entry-point
  checked) and install `data/flashinfer/sparse_mla_sm120_cpb.gb10_dec16.json`
  (`/opt/fi_dec16`) plus `data/dspark/markov_top_tokens.json`
  (`/opt/dsv41-1214/data/`), then applies the vendored drinkme layer from
  `mods/deepseek-v4.1-flash-1214-spark/` (six patch groups via GNU patch,
  kernel modules + sources, the sha256-pinned `encoder/encoding.py`, and
  `prebuild_image.py` compiling the JIT extensions into the image-baked
  `/root/.cache/torch_extensions`).
- **Manifest verification.** The drinkme `before/after.sha256` manifests
  describe the published Sybil tree. The regular lane's own builder patches
  legitimately change three of its files (`gpu_worker.py`,
  `sparse_attn_indexer.py`, `attn_utils.py` — listed in
  `docker/patches/dsv41-exl3/manifest-exclusions.txt` with the patch that
  touches each), so the build-time check verifies the manifests with those
  files excluded (23 of 26, including the entire `vllm_exl3_moe` plugin tree).
  The excluded files remain fail-closed: GNU `patch --forward --fuzz=0` errors
  on any context mismatch. The runtime mod flow keeps the full unfiltered
  verification against the published image.
- **Known fidelity risks (first live build may need tuning; all fail loudly
  before serving).** FlashInfer is not pinned by the recipe — the regular lane
  builds it from its default ref, while vLLM `6e517b15` may expect an older
  API (the build/startup error names the missing symbol; pin
  `--flashinfer-ref` then). The regular lane's main-anchored builder patches
  must still apply at the older pinned ref; failures surface before the long
  compile. The torch pins match the measured stack's base image but not every
  transitive dependency version.

Status: dry-run and script-level validation only (recipe dry-run, patch-series
content checks, `build-and-copy.sh` arg wiring tests). The image build itself
(arm64 + CUDA, hours-long vLLM compile) and the live dual-Spark test must run
on real hardware.

**Follow-up (2026-12-21): more proven patches from sudoingX v2.1.**
`sudoingX/dgx-spark-deepseek-v41` v2.1 (`a66a7f291097df7f44828911c67dd4d8d3c4c5ae`)
adds 17 patches (0023-0039) on the same vLLM `6e517b15` pin; six are
compatible with this stack's plugin `cc59c360` and drinkme 1214 layer without
touching any manifest file and are now vendored in the series: 0023, 0024,
0027, 0028, 0032, 0038. 0024 (RoPE table cap, ~0.37 GiB/rank) is active by
default; the recipe enables 0028 (row-parallel Engram wkv, rounding-class),
0032 (concurrent SM12x MXFP8 bmm streams, bit-exact), 0038 (fused conf depth
rule, tokens unchanged), and sets `EXL3_RDMA_AR_MAX_KB=1024` for 0028.
0027 (greedy verify from a vocab-shard argmax, bit-exact) is vendored but its
flag is left off: this recipe keeps Avifenesh's probabilistic DSpark drafting,
under which the speculator allocates `draft_logits` and patch 0027 declines
the fast path; upstream v2.1 instead runs greedy drafting with
`VLLM_DSPARK_LOCAL_ARGMAX=1`. The other eleven v2.1 patches need the v2.1
plugin, conflict with the drinkme layer, or are superseded by it. Evidence,
per-patch decisions, and validation: `docs/research/deepseek-v4.1-more-patches.md`.

---

## 10. New references (2026-12-20, second round)

Two references researched this round:

1. `npushkarev/dsv41-1214-dgx-spark-toolkit` (GitHub) — fetched via the GitHub
   API (metadata, file tree, commits, license) plus raw fetches of the full
   README, both host scripts, the config example, two archived benchmark JSONs,
   and the headers/diffstats of all six patch files. **[verified]** [S31][S33]
2. NVIDIA Developer forums thread 392654 — fetched via the Discourse raw JSON
   endpoint (`/t/392654.json`); every post retrieved (6 post records; posts 4–5
   carry no content — a `discourse_ai_spam`-named placeholder and a `system`
   message). **[verified]** [S32]

Method note: websearch was not used this round (round 1 returned HTTP 402
[F1]); direct GitHub/HF/forum fetches all succeeded — no failed fetches (§10.4).

### 10.1 Reference A — `npushkarev/dsv41-1214-dgx-spark-toolkit`

**What it is.** An MIT-licensed "production companion toolkit" (© 2026 Nikita
Pushkarev; created 2026-12-15T16:08Z, last push 2026-12-19, 18 commits, 3 stars
at fetch, default branch `main`, HEAD `c23f5d1c`) for serving
`DeepSeek-V4.1-Flash-1214` on 2× DGX Spark — but **not** a vLLM stack, **not** a
new engine, and **not** a new checkpoint. It is a downstream companion to the
**MiaAI-Lab TensorFold stack already documented in §4.2** ([S25][S26]): engine
`ashhart/TensorFold` (Zig) + recipe `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
serving the same stock `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`
(EXL3 v3, mul1, 2.92 bpw, ~198 GiB, [S26]). Contributions: (a) engine perf/
correctness patches proposed upstream to MiaAI-Lab and TensorFold, (b) benchmark
+ quality-gate harnesses with archived raw results, (c) host helpers (kdump RAM
reclaim, cache cleanup, systemd supervisor), (d) an abliteration ("drowzeys
λ=3.5") EXL3 overlay for the same checkpoint. **[verified]** [S31][S33]

**Stack (question A).** Engine TensorFold (Zig), TP2 over dual-rail 200GbE CX7
RoCEv2 — same topology as §4.2. No vLLM anywhere in the tree (verified against
the complete file list); the only `exllamav3` usage is the abliteration
requantizer's own `abliteration/Dockerfile.exllamav3-sm121`
(`TORCH_CUDA_ARCH_LIST="12.1"`). Checkpoint: stock Mia `-1214` EXL3 2.9bpw
(no new base quant); native Engram shards 47–48 stay external on NVMe (inherited
from the Mia recipe). Verified against MiaAI-Lab v1.4.2 (forum A/B) and v1.4.5
+ patches 0111–0114 (README headlines), driver 595.112.07. **[verified]**
[S31][S32][S33]

**Measured numbers** (v1.4.5 + 0111–0114, C=1, VISION=1, EXPERT_TOPP=0.85,
`--reasoning-effort high`; raw JSONs archived in `benchmarks/results/`):
50.5K cold prefill **3,635.5 tok/s** (13.89 s; +22.0% vs v1.4.2's 2,980.3),
60.2K 3,528.6 tok/s, 122.4K cold 3,333.6 tok/s (36.71 s, 3/3 needles), warm
prefix TTFT 0.344 s (50.5K) / 0.699 s (122.4K); T=1.0 thinking=high prose mean
62.71 tok/s (peak 67.15); greedy prose 72.0; fresh code 118.1; executable-Python
codegen 127.7; history code edit 193.9; `prediction` edit 215.4; FP8 Engram
W_K/W_V (0114a, opt-in) −157.2 MB/rank (−314.4 MB cluster), decode 1.97–2.09×,
prefill 1.58–1.74×; `fuse_dec` 5.77–7.64×; `x3seg.rot_in` 1.78–2.10×;
`router_group_rot` −50% CTAs; calib-zig verify R=1 20.54 ms, W=5 draft 3.44 ms;
Intelligence Gate 100% PASS. **[verified]** [S31][S32][S33]

**Patches (question A: vLLM-side?).** No — all six patch files target the
TensorFold Zig/CUDA tree (`zig/src/families/deepseek_v41/…`,
`zig/kernels/cuda/…`, `zig/src/fabric/tp/…`), confirmed from each patch's
header/diffstat: **[verified]** [S33]

| Patch | Anchors (diffstat) | Content | Upstream status (API-verified) |
|---|---|---|---|
| `0079` RoCE boot barrier + Agreement check | `fabric/tp/roce.zig`, `roce_multi.zig`, `deepseek_v41/cuda_model.zig`, `graphs.zig` (94+/4−) | First-request `PoolExhausted` when ranks boot >120 s apart (`COMM_BACKEND=roce`): 4-byte `Agreement` collectives ran before `comm.barrier()`, tripping tp_roce's 120 s spin timeout (MiaAI-Lab issue #158) | Shipped in Mia v1.4.1+ as **`0083`** (file present in Mia's `zig/patches-upstream/`); TensorFold #8461 merged 2026-12-17 |
| `0094` per-stream `pfd_fp8_scratch` | `deepseek_v41/kernels_ops.zig` (84+/12−) | Multi-stream CUDA race in Mia's `0026-pfdense-fp8-qmma-mul1`: one global `DeviceBuffer` shared by `main`/`side` streams under `PF_TBO=1 + PF_DENSE_FP8=1`, freed without sync past 16 MiB → corrupt FP8 activations/scales, token-0 loops at 50K; fix = 8-slot per-stream table + sync-before-free + host unit test | Shipped in Mia v1.4.3 as **`0095`** (file present); PR #236 closed 2026-12-17 without a GitHub merge record |
| `0111` FP8 QMMA routed-MoE prefill | `zig/build/dsv41_units.zig` + `dsv41_x3gm_fp8` kernels | Opt-in `TF_DSV41_PF_MOE_FP8=1` (default 0): native sm_89+/sm_121 FP8 E4M3 `QMMA.16832` routed-MoE EXL3 prefill, all 7 half-bit widths K2∈{3,4,5,6,7,8,10} per expert; gateup2 −25.0%, rot −45.5%; reuses 0095's lease API | Open: MiaAI-Lab #257 (with 0112) |
| `0112` BF16 down2 + TC router + persistent 4K ws | 13 files: `router_gemv.cu`, `x3gm_fp8.cuh`, `block_prefill_moe.zig`, … (180+/14−) | `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `PF_WS_KEEP=1` → 50.5K cold prefill 3,581–3,636 tok/s | Open: MiaAI-Lab #257 |
| `0113` C=1 decode turbo + DSML fix | `zig/kernels/cuda/deepseek_v41/router_gemv.cu` + DSML server recovery | `ld_nc_evict_first` streaming loads, release-GPU atomics, router_gemv 1.6–1.9×; recovers invoke after aborted/orphan DSML parameter openers | Open: MiaAI-Lab #262; TensorFold #10346 merged via carry PR #10446 (2026-12-18) |
| `0114` FP8 Engram W_K/W_V + CUDA fuse_dec/rot_in | new `zig/kernels/cuda/deepseek_v41/engram_fp8.cuh` (626 lines) + router glue | Opt-in `TF_DSV41_ENGRAM_WKV_FP8=1` (default 0, BF16 default stays bit-exact); native CUDA `fuse_dec` (`CUDA_FUSE_DEC=1`, default ON); bit-exact `bf16_sq_f64` rot_in; paired router rotations | Open: MiaAI-Lab #263; TensorFold #10347/#10348/#10373 merged via carry PRs #10435/#10437/#10443 (2026-12-18); #10374 (FP8 wkv opt-in) still open |

Numbering caveat: the toolkit's proposed numbers collide with files already in
Mia's `zig/patches-upstream/` (117 entries) — Mia's own `0079` is a CED-encoder
fix, `0094` is "open-engram-before-check", and Mia's `0111–0114` are different
patches entirely. So 0111–0114 are open proposals, not shipped numbers.
**[verified]** [S33][S35]

**Engram / DSpark (question A).** Engram: unchanged from the Mia recipe (native
tables on NVMe; 0114a only quantizes the active GPU-resident `W_K`/`W_V`).
Source nit: README/forum say the tables are at "L1, L15" while patch 0114's own
header says `L{1,14}` (the native `-1214` config puts tables at layers 1 and 14,
§2.1) — likely a 0-/1-based indexing difference. DSpark: `DSPARK_FORCE_W=5`,
`DSPARK_NARROW=0`, `PARALLEL=2` (PARALLEL=1 disables `slot_drafts`/`MARKOV_FP8`),
`HYBRID_SPARK=1` (32-row copy-draft + logistic prior + Contains tail),
`LOOKUP_MIN=3`, `MHC_PROJ_MIN_ROWS=2`; observed MTP up to 6.80 tok/round.
Consistent with §4.2's Mia DSpark W=5. **[verified + note]** [S31][S33]

**Abliteration overlay (ecosystem fact; §10.3 item 5 for disposition).** A
"drowzeys λ=3.5" overlay for the stock checkpoint: 651 MB, 104 tensors, gated-auto,
EXL3 `5.0 bpw mul1`, replacing **only** `attn.wo_b` at L10–L35 (<0.25% of
weights; experts, Engram, vision, MTP/DSpark, L0–9, L36–39 stay stock),
requantized from `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`'s FP8
weights in ~94 s on 1 Spark (`mean_roundtrip_nmse = 0.001152`, codebook parity
`0x83dcd12d`, 104/104 shape/dtype checks). Its 300-generation eval (100 prompts
× 3) reports 0/300 hard refusals, 0.0% false refusals, 93.3% answered; the full
re-quantized `zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit` (~199 GiB,
MIT-tagged, ungated) is also published. This is a safety-behavior modification
of a third-party quant, not an engine improvement. **[verified]** [S31][S34]

**Timeline vs Sybil/Avifenesh.** The toolkit (created 2026-12-15) is roughly
contemporaneous with the Avifenesh/Sybil vLLM work (§9.1: checkpoint created
2026-12-15, drinkme HEAD 2026-12-16) but is an independent lineage: it descends
from MiaAI-Lab's `-1214` TensorFold recipe ([S25]), not from the
0xSero/sudoingX/Avifenesh vLLM lane. It neither cites nor uses anything from the
Sybil image or the drinkme patch groups. Sister repo
`npushkarev/tensorfold-dsv41-gb10-patches` (MIT, created 2026-12-15) archives 55
custom `e19` patches `0069–0123`. **[verified]** [S31][S37]

### 10.2 Reference B — NVIDIA forum thread 392654

**Identity.** "DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (CX7 RoCEv2): 120.5
tok/s code, 216.8 tok/s copy-edit, 3,182 tok/s prefill, 1M ctx + 2.1 GiB kdump
fix" — posted 2026-12-17T12:54Z by `nikita79194106849`, i.e. the toolkit author
(Nikita Pushkarev / `npushkarev`: patch files are authored
`npushkarev`/`Nikita Pushkarev`), last updated 2026-12-18T15:06Z; ~128 reads /
107 incoming links at fetch time. The parent session's "3.182 tok/s prefill(?)"
is resolved: the figure is **3,182 tok/s** (comma thousands separator), not
3.182. Post 1 = the v1.4.2+0094 writeup; post 2 = `copycat73`'s driver question
(595.112.07 vs the DGX Spark guide's 580.178.04); post 3 = the OP's driver
reply; post 6 (2026-12-18) = the v1.4.5+0111–0114 follow-up. The repo
description quoted in post 1 ("v1.2.0 … patch 0094") is the older one; the
live description now carries the 0111–0114 numbers. **[verified]** [S32][S31]

**Stack (question B).** TensorFold + `MiaAI-Lab/...-2x-DGX-Sparks` (v1.4.2,
later v1.4.5+0111–0114) serving `DeepSeek-V4.1-Flash-1214` EXL3 v3 2.9 bpw mul1
(= Mia's checkpoint [S26]), `CONTEXT=1048576`, `POOL_TOKENS=1572864` shared FP8
MLA KV pool (~2.62 GiB/rank), `EXPERT_TOPP=0.85`, `VISION=1` (BF16), DSpark W=5
+ Hybrid Spark drafting. Hardware: 2× DGX Spark GB10 (sm_121), **121 GiB
symmetric unified LPDDR5X per node after the kdump reclaim**,
`multi-user.target`; switchless direct QSFP dual-rail 200GbE ConnectX-7
(10.10.0.0/30 + 10.10.1.0/30, MTU 9000, RoCEv2 GID 3, 0.16 ms RTT at 8972 B
DF). DGX OS (Ubuntu 24.04.5 LTS, kernel 7.0.0-1024-nvidia), driver 595.112.07,
nvidia-container-toolkit 1.20.3; the TensorFold container runs CUDA Forward
Compatibility 610.43.02 on both 580.x and 595.x hosts. **[verified]** [S32]

**Measured results (question B).** Two A/B generations, every run gated by a
mandatory "Intelligence Gate" (5/5 math/logic, needle retrieval at 32K–122.4K
depths, executable-Python unit tests, strict parallel tool calling,
`toolcheck`/`anthropiccheck`, 8-gram repetition `dup8=0.0`):

- v1.4.1 stock → v1.4.2 + 0094 (post 1): greedy prose 68.93→71.6 tok/s; sampled
  T=1 prose 72.74→82.4; fresh code 117.75→120.5; executable Python ~114→124.6;
  parallel tool calls ~120→130.1; history code edit 182.85→189.6; `prediction`
  copy-edit 204.22→216.8 (+6.2%); 50.5K cold prefill 2,858→3,010–3,182 tok/s
  (needle PASS, +11.3% peak); 103K cold 3,039 tok/s (33.91 s, 3/3 needles);
  warm-prefix TTFT 0.346 s; math 5/5 at 96–135 tok/s (+7–19% via
  `HYBRID_SPARK=1`); MemAvailable 5.0–7.2 GiB (swap 36 KiB) vs a 2.0 GiB hard
  floor. Plus an 8-turn 61.5K-context autonomous coding stress test: 2,371 LOC
  / 4 modules, 72/72 valid tool-call JSONs, prefix-cache hits 99.3–99.7%
  (0.48–0.67 s TTFT at 56–61K). **[verified]** [S32]
- v1.4.2 → v1.4.5+0111–0113 → +0114 (post 6 + README): 50.5K cold prefill
  2,980.3→3,581.1→**3,635.5 tok/s** (+22.0%); 60.2K 3,528.6 tok/s (17.05 s);
  122.4K cold 3,333.6 tok/s (36.71 s, 3/3 needles); warm 0.512→0.344 s
  (−32.8%); T=1 thinking=high prose mean 62.71 (peak 67.15, +5.4%); RU prose
  T=0 82.64; greedy 72.00 (dipped to 68.79 under 0113, recovered under 0114);
  fresh code 118.14; code_exec 127.7; history edit 193.91; prediction edit
  215.36; Engram FP8 −157.2 MB/rank; verify R=1 20.54 ms, W=5 draft 3.44 ms;
  Intelligence Gate 100% PASS at every stage. **[verified]** [S32][S31][S33]

**The "kdump fix" / "2.1 GiB" (question B).** One Spark reported `119Gi` total
RAM while its peer reported `121Gi`: `kdump-tools` was still holding 2048 MB +
128 MB (`2,281,701,376 B = 2.125 GiB`) via `crashkernel=1G-:2048M` (visible in
`dmesg` + `/sys/kernel/kexec_crash_size`). Live reclaim, zero reboot:
`sudo kdump-config unload && sudo systemctl disable --now kdump-tools; echo 0 |
sudo tee /sys/kernel/kexec_crash_size`, then persist `crashkernel=1G-:0M` in
`/etc/default/grub.d/kdump-tools.cfg` + `update-grub`. Worker `MemAvailable`
jumped 3.8→5.9 GiB with the 1M-context model live. Automated by the toolkit's
`scripts/reclaim_kdump_ram.sh` (default `--dry-run`; `--apply`; optional
`--worker user@host` SSH pass; also persists the GRUB change). This is a
**host-level** fix — engine-agnostic, applies to any stack on DGX Spark.
Observed on the authors' pair; the toolkit treats it as a common DGX Spark
condition ("if one of your Sparks shows 119 GiB …"). Prior art in the same
forum's related-topics list: thread 383583 ("+2GB free RAM Unlock for all
GB10s", coolbho3k's 2× Spark EXL3 3bpw recipe, 2026-09-18) announced the same
trick ~3 months earlier. **[verified]** [S32][S33][S36]

**Other findings in the thread.**

- *FP8 scratch race (post §3B):* `PF_TBO=1 + PF_DENSE_FP8=1` showed a tempting
  3,482 tok/s at 50.5K but collapsed to `<｜begin▁of▁sentence｜>` token-0 —
  a real multi-stream CUDA race in Mia's `0026` patch (global scratch buffer,
  freed without sync past 16 MiB); fixed by 0094/0095; after the fix,
  `PF_TBO=1` (2,876 tok/s) is still slower than `PF_4K=1 + GM_GU2=1` (3,182
  tok/s, +10.7%), so the winning config keeps PF_4K. Lesson: speed tuning
  without a long-context needle gate can "measure" corruption as throughput.
  **[verified]** [S32][S31]
- *RoCE skewed-boot `PoolExhausted` (post §3C):* ranks booting >120 s apart
  tripped `tp_roce`'s spin timeout on pre-barrier 4-byte `Agreement`
  collectives (MiaAI-Lab issue #158); fixed by 0079/0083 + TensorFold #8461
  (merged 2026-12-17). Independently verified by forum user `@Majestic81` on a
  second 2× OEM pair on driver **580.178.04** + kernel 7.0.0-1024-nvidia:
  72-request agentic run, 0 failures, C=1 56.63 / C=4 120.81 tok/s on RoCE
  (vs 32.7 / 56.2 on NCCL). **[verified]** [S32][S31][S35]
- *GB10 CPU pinning:* CPUs 5–9 / 15–19 are 3.9 GHz Cortex-X925 P-cores, 0–4 /
  10–14 are 2.8 GHz Cortex-A725 E-cores; `TF_TP_PLAN_PIN=auto` claims CPU 19,
  so the RoCEv2 busy-spin proxy is pinned to `ROCE_CPU=18`; merged upstream as
  `TF_TP_ROCE_CPU=auto` (TensorFold #8395). **[verified]** [S32][S35]
- *Driver A/B (post 3, reply to copycat73):* the OP had **not** A/B'd 580 vs
  595; measured the same v1.4.2+0094 container across 595.99.02→595.112.07
  (clean reboot): prose 70.5→71.6, sampled 76.7→82.4, code 118.3→120.5,
  history edit 182.4→189.6, prediction edit 212.6→216.8, warm prefix
  0.363→0.346 s — with the honest caveat that part of the gain is likely the
  clean reboot (swap 2.6 GiB→36 KiB). Advice: move to 1214 on 580.178.04
  first (change one variable at a time); if upgrading to 595 DKMS, upgrade both
  nodes together, confirm `dkms status` for the running kernel before reboot,
  keep the `linux-image-nvidia-hwe-24.04` hold on 7.0.0-1024-nvidia. **[verified]** [S32]
- *Harness tip:* `reasoning_effort` alone does not hard-cap `<think>` length in
  TensorFold dsv41 (unbounded turns can spend 32K–49K tokens thinking); pass an
  explicit `thinking_budget` (e.g. 4096–8192) in agent harnesses. **[verified]** [S31]
- *Winning config + rejected knobs:* full `C=1` profile in
  `configs/local.sh.c1-lossless-example` (CONTEXT=1048576; POOL_TOKENS=1572864
  leaving 6.54/5.46 GiB free head/worker vs PF_4K's transient 2.36 GiB
  workspace and FLOOR_HARD_GIB=2.0; FLOOR_GIB=3.5, MEMGUARD_GIB=2.0,
  MIN_AVAIL_GIB=108; SPARK_ATTIC=auto borrows ~2 GiB/Spark on headless nodes;
  EMC=0, EXPERT_TOPP=0.85, ROCE_CPU=18, COEF_LATE=1, LIN2_CLUSTER=1,
  DENSE_PDL=1, PF_4K=1, PF_WS_SHARE=1, GM_GU2=1, PREFILL_PIECES=0; for C≥2
  interactivity keep PREFILL_PIECES=1 and omit PF_4K/GM_GU2). Documented
  rejections: PARALLEL=1, EMC=1 (−9.1% prose / −15.3% code), PF_OVERLAP=2
  (−2.5%), HYBRID_MAX_ROWS=64 (185→181), DRAFT_TEMP_SCALE/ADAPT (72.7→70.3),
  L2PF_PACE_GBPS=185 (−13%), EXPERT_TOPP=0.80, MEMGUARD_GIB=2.5 with a 2M pool
  (false Exit 137 at 2461 MiB), SESSION_RAM_MIB=1024 (3.82 GiB free), and
  static 2D-tree verify (−10..−14 tok/s; GB10 verify cost scales ~linearly with
  rows, +2.8–3.7 ms/row). **[verified]** [S31][S33]

### 10.3 Implications for this repo's current design (question C)

Bottom line: **changes nothing** about the shipped recipe/patchset design;
**validates** several of its premises; **opens one host-prep option** (kdump
reclaim) and **one validation-methodology option** (needle gates).

1. **Different lane — no effect on the vLLM recipe.** The toolkit and thread
   are TensorFold-lane artifacts built on Mia's recipe and Mia's checkpoint;
   they ship zero vLLM-side patches (every patch anchor is `zig/…`), propose no
   simpler vLLM base, and never mention the Sybil image, sudoingX patches, or
   the drinkme patch groups. The repo's dual-Spark `-1214` recipe (§9.1–9.5:
   vLLM `6e517b15` pin + sudoingX v1.1 series + ExLlamaV3 1.6.0 +
   `vllm_exl3_moe` plugin + Avifenesh 2.8 bpw checkpoint) remains the only
   measured vLLM path for `-1214` on 2× Spark. Nothing here would let the
   `6e517b15` pin be dropped or simplify the patchset. **[verified + inference]**
2. **Validates the fit math and checkpoint choice.** Independent measurements
   corroborate §5: EXL3 ~2.8–3.1 bpw routed-expert compression is the 2-Spark
   fit band (Mia 2.92 bpw ≈ 99 GiB/rank; cglab's 3.07 bpw = 207.68 GiB/41
   shards is another data point [S36]); Engram tables must stay off GPU
   (disk/NVMe); TP2 RoCE is the working topology; KV is cheap next to weights
   (1.57M-token FP8 MLA pool ≈ 2.62 GiB/rank at 1M context); a ~2 GiB memory
   floor is the right guard band; and "121 GiB usable per Spark" matches §7.6's
   GB/GiB caveat exactly (119 GiB + 2.125 GiB reclaim ≈ 121 GiB). **[verified]**
   [S32][S36][S25][S26]
3. **Opens option Y (host prep): kdump/crashkernel reclaim.** This repo has
   **no** kdump/crashkernel handling anywhere (verified by grep across
   `*.sh`/`*.py`/`*.md`/`*.yaml`; the only memory-floor mechanism is
   `--earlyoom`, `run-recipe.py`, default args `-M 524288,102400 -s 100 -r 60`).
   The toolkit's `scripts/reclaim_kdump_ram.sh` demonstrates a zero-reboot,
   engine-agnostic **+2.125 GiB per node** on DGX Spark (kdump-tools default
   reservation `crashkernel=1G-:2048M`). Candidate follow-up (not done in this
   research): a check/step in `docs/AGENT_RUNBOOK.md` host prep or
   `setup-cluster` that reports `/sys/kernel/kexec_crash_size` and offers
   reclaim. It directly helps memory-tight recipes like `-1214` (Avifenesh's
   measured profile requires ≥112 GiB MemAvailable per idle node, §9.1; Mia's
   floors are 2.0/3.5 GiB). Tradeoff to state in any doc: disabling kdump means
   no crash dump on panic — a support/diagnosability decision, not purely free.
   Prior art predates the thread (forum 383583, 2026-09-18, coolbho3k).
   **[verified + inference]** [S33][S31][S32][S36]
4. **Opens option Z (validation methodology): needle-gated acceptance.** The
   thread's most transferable lesson is methodological: `PF_TBO=1`'s corrupted
   3,482 tok/s "beat" the honest 3,182 tok/s only because a long-context needle
   gate caught the token-0 collapse. This repo's live-Spark acceptance for the
   `-1214` recipe (§9.3: currently dry-run only) could adopt the same pattern —
   32K–122K needle retrieval + tool-call + repetition checks after any
   flag/patch change — to catch silent KV/MoE corruption that throughput alone
   would celebrate. The toolkit's `quality_gate_1214.py`/`perf_intel_bench.py`
   are MIT and drive an OpenAI-compatible SSE API, so they are plausible
   templates even for the vLLM lane. **[inference]** [S32][S31][S33]
5. **Do not adopt: the abliteration overlay.** The drowzeys/zerozik overlay and
   full `*-Ablit` checkpoint remove refusal behavior (0/300 refusals claimed) —
   a safety-posture change to a third-party quant, distributed via gated HF
   repos, and its tensor grafts target the TensorFold/ExLlamaV3 loader layout
   (not this repo's `deepseek_v41_exl3` Avifenesh layout). Recorded as an
   ecosystem fact only. **[verified + inference]** [S31][S34]
6. **Ecosystem map update (dual-Spark `-1214`, as of 2026-12-20).**
   - vLLM lane: Avifenesh/Sybil (vendored in this repo, §9.1–9.5) — still the
     only vLLM path; sfxnz (§9.4) unchanged.
   - TensorFold lane: MiaAI-Lab recipe — now tagged up to **v1.5.2** (repo
     pushed 2026-12-20; its README centers on v1.5.x) — plus the npushkarev
     toolkit (verified against v1.4.5 + 0111–0114; its Mia PRs #257/#262/#263
     are still **open**, and Mia's tree has since used numbers 0111–0114 for
     other patches, so the toolkit's optimizations are proposals against a
     moving target).
   - warpgrid lane (new; observed via the thread's related-topics list, first
     post fetched): CG/lab's `warpgrid` engine serving
     `cglab-org/DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw` (standard integer EXL3 —
     also loads in ExLlamaV3; MTP/DSpark head 4-bit, vision 6-bit; quality vs
     native BF16: overall KL 0.03093 / top-1 95.86%, code KL 0.01935 / 97.81%,
     math KL 0.02100 / 97.10%; throughput "still verifying" as of the OP post;
     thread 392547, 41 posts, last activity 2026-12-20). Not fetched beyond the
     first post; not vLLM; no in-repo implication. **[verified-partial]** [S36]
   - Older adjacent: coolbho3k/DeepSeek-v4.1-Flash-2x-DGX-Spark (2026-09-18;
     `-Flash` not `-1214`; EXL3 3bpw, ~3M KV tokens, C6; headless + UEFI 2 GB
     display carveout required). **[verified-partial]** [S36]
7. **Contradictions:** none found between the new references and §1–§9. Only
   friction is cosmetic: the L1/L15-vs-L1/L14 Engram-layer notation (§10.1) and
   the toolkit-vs-Mia patch-number collisions (§10.1). The thread's numbers do
   not compete with the repo's vLLM-lane expectations (§4.1/§9) — different
   engine, not comparable (e.g. TensorFold's 120.5 tok/s code decode vs the
   vLLM-lane measurements). **[verified + inference]**

### 10.4 Cross-checks and failed fetches (question D)

HF artifacts — all verified to exist via the HF API on 2026-12-20: **[verified]** [S34]

| Repo | Type | Gated | License tag | Created / last modified | Notes |
|---|---|---|---|---|---|
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | model | — | — | see [S26] (round 1; not re-fetched) | stock checkpoint the toolkit targets |
| `zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit` | model | no | mit | 2026-12-17 / 2026-12-19 | 67 files, 41 shards, `ABLIT_META.json`, own `encoding/` + `chat_template.jinja` |
| `zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit` | model | auto | mit | 2026-12-15 / 2026-12-18 | 8 files; `exl3_wo_b_l10_35_drowzeys.safetensors` (651 MB overlay) + installer/graft/quantize scripts |
| `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo` | model | auto | mit | 2026-12-15 / 2026-12-15 | 12 files; `wo_b_l10_35_1214.safetensors` (FP8 source), `ABLIT.md`, `RESPONSIBLE_USE.md` |
| `zerozik/dsv41-1214-dgx-spark-benchmarks` | dataset | no | mit | 2026-12-17 / 2026-12-19 | 8 files; tags include tensorfold/exl3/gb10/sm121/rocev2 |
| `cglab-org/DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw` | model | no | mit | 2026-12-14 / 2026-12-16 | warpgrid-lane checkpoint (adjacent thread 392547) |

GitHub cross-checks (API, 2026-12-20): every PR cited by the toolkit/thread
resolves. Status pattern worth recording: npushkarev's TensorFold PRs
#10346/#10347/#10348/#10373 are **closed without merge records**; the
maintainer (`ashhart`) re-landed them as "Carries" PRs #10446/#10435/#10437/
#10443, all **merged 2026-12-18** — consistent with the README's "merged (via
#104xx)" claims. MiaAI-Lab #172 merged (2026-12-15); #171/#200/#236 closed
without merge records, but their content is confirmed present in Mia's
`zig/patches-upstream/` as `0083-…-roce-boot-barrier-and-agreement-check` and
`0095-…-per-stream-pfd-fp8-scratch` (the "shipped as 0083/0095" claims verified
by file existence); #257/#262/#263 (0111–0114) **open**. TensorFold #8395
(merged 2026-12-17), #8410 (merged 2026-12-17), #8461 (merged 2026-12-17),
#10374 (open). MiaAI-Lab issue #158 closed. Toolkit repo: MIT, 18 commits, HEAD
`c23f5d1c` (2026-12-19, "fix(0114): pass plain_blas directly, default
TF_DSV41_ENGRAM_WKV_FP8=0, update merged TensorFold PRs"). **[verified]** [S35][S31]

Failed fetches this round: **none**. Websearch was not used (round 1's 402 [F1]
was not re-encountered because direct fetches sufficed); the Discourse JSON
endpoint returned the full thread including all replies; two `curl` "Failure
writing output" notices were only `head` closing the pipe on long patch files
(content retrieved).

### 10.5 Updated open questions (additions to §7)

9. **warpgrid lane unquantified:** thread 392547's OP said throughput was
   "still verifying" at post time; the thread has 41 posts through 2026-12-20 —
   fetch the replies if the repo ever documents non-vLLM alternatives. **[gap]** [S36]
10. **Mia v1.5.x vs the toolkit's v1.4.5 pin:** Mia's repo is now tagged
    v1.5.0–v1.5.2 (pushed 2026-12-20) while the toolkit's verified stack is
    v1.4.5 + open PRs #257/#262/#263; whether any 0111–0114 content landed in
    v1.5.x under different patch numbers is unverified. **[gap]** [S35][S31]
11. **kdump reclaim interaction with this repo's guards:** whether reclaiming
    2.125 GiB interacts with `--earlyoom`'s default thresholds or the `-1214`
    recipe's memory-floor assumptions is untested here; plus the support
    tradeoff (no crash dumps on panic). **[gap]** [S33][S31]
12. **Tooling for live acceptance:** whether to vendor/adapt the toolkit's
    needle-gate harnesses (MIT) into this repo's live-Spark test conventions is
    a repo-owner decision, not a research finding. **[open]**

### Sources added in §10 (second round, fetched 2026-12-20)

- **[S31]** https://github.com/npushkarev/dsv41-1214-dgx-spark-toolkit — repo
  metadata (API: created 2026-12-15, pushed 2026-12-19, MIT © Nikita Pushkarev,
  3 stars, 18 commits, HEAD `c23f5d1c481334acc8646a6a8cf89f62fd41413d`), full
  README (42,428 B), complete file tree, LICENSE.
- **[S32]** https://forums.developer.nvidia.com/t/392654.json — full thread
  JSON: OP post (2026-12-17), copycat73 driver question, OP driver reply,
  v1.4.5+0111–0114 follow-up (2026-12-18); related-topics list.
- **[S33]** Toolkit raw files: `scripts/reclaim_kdump_ram.sh`,
  `configs/local.sh.c1-lossless-example`, `benchmarks/results/bench_v145_p0114_warm.json`,
  `benchmarks/results/quality_gate-v145-p0114.json`, and patch
  headers/diffstats for 0079/0094/0111/0112/0113/0114.
- **[S34]** HF API: `zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit`,
  `zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit`,
  `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`,
  `zerozik/dsv41-1214-dgx-spark-benchmarks`.
- **[S35]** GitHub API PR/issue status: MiaAI-Lab #158, #171, #172, #200,
  #236, #257, #262, #263 + repo tags (v1.4.2…v1.4.6, v1.5.0…v1.5.2, v1017,
  v1214; pushed 2026-12-20) + `zig/patches-upstream/` listing (117 entries;
  0083/0095 present, 0111–0114 occupied by other patches); ashhart/TensorFold
  #8395, #8410, #8461, #10346, #10347, #10348, #10373, #10374, #10435, #10437,
  #10443, #10446.
- **[S36]** Adjacent forum threads (first posts fetched via Discourse JSON):
  392547 "DeepSeek V4.1 Flash 1214 EXL3 3.07 bpw on 2x DGX Spark with warpgrid"
  (2026-12-16, 41 posts) + `cglab-org/DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw`
  (HF API); 383583 "DeepSeek V4.1 Flash for 2x DGX Spark EXL3 3bpw, ~3M KV
  cache, C6, NEW: +2GB free RAM Unlock for all GB10s" (2026-09-18, coolbho3k);
  392270 "Xmas came early: DeepSeek V4.1 Flash 1214" (metadata only, 128 posts).
- **[S37]** https://github.com/npushkarev/tensorfold-dsv41-gb10-patches —
  sister archive repo (API: created 2026-12-15, MIT, 55 patches 0069–0123).
- In-repo check (this round): grep of `kdump|crashkernel` across the repo → no
  matches; `--earlyoom` defaults from `run-recipe.py` (`-M 524288,102400 -s 100
  -r 60`).
