# More proven vLLM / DeepSeek-V4.1 patches: sudoingX v2.1 evaluation (2026-12-21)

This report records the follow-up research into additional proven patches for
vLLM / DeepSeek-V4.1 (`dsv4.1`) beyond the vendored sudoingX v1.1 series
(`docker/patches/dsv41-exl3/vllm/`, upstream patches 0001-0021), and the
compatibility-vetted subset that was added to this repository.

**Outcome:** sudoingX/dgx-spark-deepseek-v41 v2.1 (tag `v2.1`, commit
`a66a7f291097df7f44828911c67dd4d8d3c4c5ae`, 2026-12-17) publishes 17 new
patches (0023-0039) against the exact same upstream vLLM commit this repo
already pins (`6e517b15c1833cf72a7f557ee32524d98682e617`) and ships them in
its proven GB10 image `dsv41-serve:v6`. All 17 apply cleanly on plain
vLLM `6e517b15` + patches 0001-0021, but this repository is not that plain
stack: the runner applies the vendored avifenesh/drinkme 1214 layer
(six patch groups verified by `before/after.sha256` manifests over the
plugin `cc59c360` and 13 vLLM files), and it serves Avifenesh's 2.8 bpw pack
rather than sudoingX's pack. Six v2.1 patches are compatible with that layer
without changing a single manifest file, and are now vendored: **0023, 0024,
0027, 0028, 0032, 0038**. 0024 is active by default and the recipe enables
0028, 0032, and 0038; 0027 is vendored but its flag is not set because the
recipe uses probabilistic DSpark drafting, under which the patch declines the
fast path (upstream v2.1 runs greedy drafting instead; see §5). The other
eleven v2.1 patches are documented below with the concrete conflict or
dependency that blocks them.

No images were generated or requested for this research.

## 1. Sources and proof bar

Primary sources used:

- `sudoingX/dgx-spark-deepseek-v41` tag `v2.1`:
  `README.md`, `install.sh`, `tp2.sh`, `patches/0023-*.patch` through
  `patches/0039-*.patch`, `patches/tests/`, `patches/exl3_moe/` from the
  archive of commit `a66a7f291097df7f44828911c67dd4d8d3c4c5ae`.
  - https://github.com/sudoingX/dgx-spark-deepseek-v41/releases/tag/v2.1
  - https://github.com/sudoingX/dgx-spark-deepseek-v41/commit/a66a7f291097df7f44828911c67dd4d8d3c4c5ae
- The v1.1 baseline already vendored here: tag `v1.1`, commit
  `cc59c3609e8e671418f39eb92aa16b0e4f770b77`.
- Hugging Face API / raw files for
  `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw`
  (revision `982bd4a31a1f1bab6176c9b9981d126b7b95acb8`, modified
  2026-12-16): `config.json`, `model.safetensors.index.json` (`mtp.*` keys).
- Hugging Face raw `config.json` for
  `sudoingx/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (commit
  `db6f2794e385412c663942b21e6c89ba8f65c79b`).
- This repository's own files: `Dockerfile`, `docker/apply_patch_series.sh`,
  `docker/patches/dsv41-exl3/`, `mods/deepseek-v4.1-flash-1214-spark/`,
  `recipes/deepseek-v4.1-flash-1214.yaml`.

Proof bar (as requested): a candidate is accepted only when it is
demonstrably shipped or measured upstream with primary-source evidence —
here, included in the v2.1 release image and accompanied by measured A/B
results and/or tests in the same archive. "Proven in v2.1" means proven in
sudoingX's stack (its checkpoint, plugin, launcher, TP=2 GB10 configuration),
not yet re-measured on this repo's hybrid stack; this report keeps that
distinction explicit.

## 2. What v2.1 adds (patch table and proof)

From the v2.1 `README.md` "Patches" table, "The engine on GB10" measurements,
and the per-patch headers. v2.1's test status: **702 passed, 9 skipped** in
the v2.0/v2.1 image on a GB10 (v5); the v2.1 patch 0039 test **20 passed**
over 12 edge cases and 2,174 real prompts. v2.0's engine (patches 0023-0038)
measured **+5.7% / +4.4% / +5.5%** (code / prose / structured) over v1.2's
own engine on v1.2's weights in one session, and **+7.9% / +7.0% / +5.0%**
in another; end-to-end v2.1 decoded 100.5 / 142.9 / 54.3 tok/s
(code / structured / prose) against Mia-AiLab's 1214 TensorFold recipe in
one session.

| Patch | What it does | v2.1 proof / measurement | Needs v2.1 plugin? | This repo compatibility | Decision |
|---|---|---|---|---|---|
| 0023 dspark-conf-calibration | Per-position temperature/bias calibration for the patch-0010 confidence depth rule, plus a per-round JSONL confidence log (both off by default). | Test `test_dspark_conf_calibration.py`; shipped in image v5. Its calibration is replaced by 0036's fitted model in v2.1's recipe, but the code is the dependency of 0038's `inv_temp` attribute. | No | Applies cleanly; no manifest file. | **Vendored** (dependency of 0038). |
| 0024 rope-table-cap | Builds DeepSeek-V4 fp32 RoPE tables to `max(max_model_len, max_num_batched_tokens) + 2048` rows instead of 1,048,576; rows kept are bit-identical; `VLLM_DSV41_ROPE_CAP=0` restores. | On in v2.1 image; **0.37 GiB/rank less from load** (from shapes); test `test_dsv41_memory_caps.py` (CPU). | No | Applies cleanly; touches only `deepseek_scaling_rope.py`. | **Vendored** (on by default). |
| 0025 indexer-prefill-buffer | Indexer prefill gather buffer at 8x context instead of 40x (`VLLM_INDEXER_PREFILL_BUFFER_FACTOR=40` restores). | On in v2.1 image; **1.03 GiB/rank less** per the patch (from code); test `test_dsv41_memory_caps.py`. | No | **Conflicts** with drinkme `03-memory.patch` at `vllm/v1/attention/backends/mla/indexer.py`, which already replaces the 40x bound with a tighter one-context, alignment-rounded bound. Manifest file. | Skipped: superseded by the drinkme layer; not applied. |
| 0026 dspark-own-head | Optional lighter EXL3 drafter `lm_head` loaded from checkpoint `mtp.head.*` pieces under a `mtp_head` prefix (`VLLM_DSPARK_OWN_HEAD=1`). | Test `test_dspark_own_head.py` + plugin `test_drafter_head_cpu.py`; in v2.1 recipe (`drafter_head_k: 4`). | **Yes**: v2.1 plugin config/head supports `drafter_head_k` and `mtp.head.*`. | **Conflicts** with drinkme `05-decode.patch` at `dspark.py` (needs rebase; manifest file). Avifenesh's pack has **no** `mtp.head.*` keys and its config has no `drafter_head_k`; only sudoingX's own 204 GB pack has them. | Skipped: unavailable on the served checkpoint and needs the v2.1 plugin. |
| 0027 greedy-verify-local-argmax | Greedy steps sample from a vocabulary-shard `(max, index)` argmax instead of all-gathering full logits (`VLLM_GREEDY_LOCAL_ARGMAX=1`). Bit-exact by construction. | In v2.1 recipe; **163-187 us/round** saved, bit-exact; tests `test_greedy_local_argmax.py`, `test_greedy_argmax_reduction.py`. | No | Applies cleanly; touches `model.py`, `vl_model.py`, `model_runner.py`, new `greedy_local_argmax.py`, `rejection_sampler_utils.py`; no manifest file. | **Vendored; not enabled** in this recipe: probabilistic DSpark drafting sets `speculator.draft_logits`, so the patch logs a warning and stays on the full path (upstream v2.1 uses greedy drafts). |
| 0028 engram-wkv-rowpar | Engram `wkv` becomes a `RowParallelLinear` over each rank's hash heads; one all-reduce replaces two all-gathers (`VLLM_ENGRAM_WKV_ROWPAR=1`). Rounding-class change. | In v2.1 recipe; **+1.2% / +3.3% / +1.9%** (code / prose / structured) in one A/B; tests `test_engram_wkv_rowpar_math.py` (CPU), `test_engram_wkv_rowpar.py` (GPU). | No: plugin `cc59c360` already cuts EXL3 row-parallel generically; Avifenesh's Engram `wkv` is native FP8/MXFP8, so vLLM's `RowParallelLinear` loader handles it exactly as in v2.1's pack. | Applies cleanly; only `common/engram.py`; no manifest file. | **Vendored and enabled** in the recipe (with `EXL3_RDMA_AR_MAX_KB=1024` per upstream). |
| 0029 rowmm-attn-inputs | Small bf16 attention-input projections (compressor `wkv/wgate`, indexer `weights_proj/wk`) on the plugin's row GEMM (`EXL3_ROWMM=1`). | In v2.1 recipe; code/structured rounds **-0.61 / -0.38 ms**; plugin test `test_rowmm_gpu.py`. | **Yes**: imports `vllm_exl3_moe.rowmm` and requires `csrc/exl3_router.cu` rowmm, both new in the v2.1 plugin. | Applies cleanly to `attention.py` (no manifest file), but `rowmm.py` does not exist in plugin `cc59c360`. | Skipped: needs v2.1 plugin. |
| 0030 dspark-main-proj-rowpar | Drafter `main_proj` row-parallel over the concatenated target taps (`VLLM_DSPARK_MAIN_PROJ_ROWPAR=1`). | In v2.1 recipe; **~-0.17 ms/round** (Oct 21 prose profile); target outputs untouched, acceptance rounding-class. | No (vLLM `RowParallelLinear` + Marlin MXFP8). | **Conflicts** with 0026's import hunk on unpatched `dspark.py` (it was authored after 0026); touches manifest file `dspark.py`. | Skipped: would need a manual rebase and a manifest exclusion; not verbatim-proven here. |
| 0031 dspark-markov-fused-argmax | Fuses the Markov bias/add/shard-argmax into two launches (`VLLM_DSPARK_MARKOV_FUSED=1`). Bit-equal to unfused. | In v2.1 recipe; RTX 5090 graph replay 20.6 -> 16.9 us (all cached), 32.5 -> 25.9 us (one uncached); test `test_dspark_markov_fused.py`. | No | **Conflicts** with drinkme `05-decode.patch`, which already rewrote the Markov cache kernel (`markov_cache.py`) and added a request-count cap in `dspark.py`; manifest files. | Skipped: conflict with the drinkme layer. |
| 0032 sm12x-mxfp8-bmm-group-streams | Runs SM12x MXFP8 bmm groups concurrently at decode sizes (`VLLM_SM12X_BMM_STREAMS=1`). Bit-identical. | In v2.1 recipe; drafter `wo_a` ~0.32 ms/round; test `test_sm12x_bmm_streams.py` (GPU, eager + graph). | No | Applies cleanly; touches only patch-0004's `sm12x_bmm.py`; no manifest file. | **Vendored and enabled** in the recipe. |
| 0033 dspark-context-kv-grouped | Draft layers' context-KV `wkv` in one EXL3 launch (`VLLM_DSPARK_CONTEXT_KV_GROUPED=1`). Drafter-only rounding-class. | In v2.1 recipe; plugin `test_dense_gpu.py::test_context_kv_group`. | **Yes**: calls `vllm_exl3_moe.dense.context_kv_group`, added in v2.1 `dense.py`. | Conflicts with drinkme `05` on `dspark.py` (manifest) and needs the v2.1 plugin. | Skipped: needs v2.1 plugin. |
| 0034 dspark-conf-log-features | Logging-only: adds draft logit margin/top-1 probability (and optional hidden-state records) to the 0023 round log (`VLLM_DSPARK_CONF_LOG_FEATURES=1`). | Test `test_dspark_conf_features.py`; used to fit 0036. | No | Conflicts with drinkme `05` on `dspark.py` (manifest) and depends on 0031's record path. | Skipped: logging/fit tooling tied to the unported 0031/0035/0036 chain. |
| 0035 dspark-conf-head-file | Reads per-position confidences from a fitted `.npz` head (`VLLM_DSPARK_CONF_HEAD`). | Test `test_dspark_conf_head.py`; superseded in v2.1's image by 0036 (`conf+feat`). | No | Conflicts with 0034's context in `speculator.py` (not applied). | Skipped: only useful with 0034/0036; off by default. |
| 0036 dspark-conf-feat-head | `conf+feat` depth policy: confidence logit + draft margin/top-1 through a fitted model (`VLLM_DSPARK_CONF_FEAT_HEAD=<npz>`). | In v2.1 recipe; **+1.1% code / +1.8% prose** request-by-request vs the confidence head alone (11,357 fixed rounds); tests `test_dspark_conf_feat_head.py`, `test_dspark_conf_features.py`, `test_dspark_conf_head.py`. | No | **Conflicts** with drinkme `05` on `dspark.py` and `markov_cache.py` (manifest files); depends on 0031/0034/0035. Avifenesh's pack does ship `dspark_conf_feat_head.npz` (416 B), so a future rebase could be worthwhile — but it would not be verbatim-proven on this hybrid stack. | Skipped for now; documented as the main follow-up candidate. |
| 0037 swa-decode-builds-batched | Batches every SWA metadata build of a decode step into one launch (`VLLM_DSV41_SWA_BATCH=1`). Bit-exact. | In v2.1 recipe; ~0.2 ms/round; test `test_dsv41_swa_batch.py`. | No | **Conflicts** with drinkme `03-memory.patch`, which already adds sibling SWA builder batching in `sparse_swa.py` and `attn_utils.py`; manifest files. | Skipped: overlapping implementation in the drinkme layer. |
| 0038 dspark-depth-rule-fused | Runs patch 0010's conf depth rule + depth slot write as one Triton launch (`VLLM_DSPARK_DEPTH_FUSED=1`) and dead-row mask in one launch. | In v2.1 recipe; ~13 eager launches -> 1 between rounds; test `test_dspark_depth_fused.py`; only depth can move at a near-tie, tokens never change. | No | Context-rebased for this subset after 0023: upstream's hunk context assumed unvendored patch 0036's `conf+feat` branch; payload is unchanged. Touches only `depth_policy.py`; no manifest file. | **Vendored and enabled** in the recipe. |
| 0039 1214-client-text-plain | Tokenizes client text (user/tool/tool schema text, reasoning, arguments) so a control-token string stays plain text instead of becoming a turn boundary; forces renderer tokenize=True. | v2.1 image v6: test `test_dsv41_client_text_plain.py` **20 passed** over 12 edge cases + 2,174 real prompts. | No | **Conflicts** with drinkme `02-chat-1214.patch` in `vllm/tokenizers/deepseek_v41.py` (manifest file); that layer already routes chat tokenization through the pinned reference encoder's `tokenize_prompt` (`_Prompt` special spans). | Skipped: overlapping tokenizer fix already in the drinkme layer; rebase would touch a manifest file. |

## 3. Compatibility validation performed here

All validation was development-only (no image build, no weights downloaded,
no Spark launch):

1. **Upstream series check.** vLLM `6e517b15` + this repo's 20 v1.1 patches
   applied in order; all 17 v2.1 patches 0023-0039 then applied cleanly in
   order with `git apply --3way --index --binary` (the builder's method).
2. **Drinkme-layer check.** On vLLM `6e517b15` + patches 0001-0021 + the six
   drinkme vLLM patch groups, individual v2.1 patches gave:
   - clean: 0023, 0024, 0027, 0028, 0029, 0032, and 0038 after 0023;
   - conflicts: 0025, 0026, 0030, 0031, 0033, 0034, 0035, 0036, 0037, 0039
     (reasons in the table above).
3. **Vendored subset ordering.** The final 26-patch series
   (0001-0021 + 0023, 0024, 0027, 0028, 0032, 0038) applies cleanly in order
   on `6e517b15` with plain `git apply --index --binary` (no three-way
   fallback). A direct-apply check caught that upstream 0038's hunk context
   assumed unvendored patch 0036's `conf+feat` branch; 0038 was
   context-rebased onto this subset (payload unchanged; the resulting tree is
   identical to the three-way result), and all 26 patches then applied
   directly. This matters because the Docker builder's cached vLLM tree may
   lack the three-way base blobs (`repository lacks the necessary blob`).
4. **End-to-end runner simulation.** The patched vLLM tree plus plugin
   `cc59c360` was staged as a site tree:
   - the drinkme `before.sha256` check (minus the three existing
     manifest-exclusions) passed for all 23 remaining files **before** the
     drinkme patches, proving the six added patches touch none of the 26
     manifest files;
   - all six drinkme patch groups then applied with GNU
     `patch --quiet --batch --forward --fuzz=0 -p1`;
   - the filtered `after.sha256` check passed after patching.
   No changes to `manifest-exclusions.txt` were needed.
5. **Plugin bump rejected.** Applying the drinkme plugin patch groups to the
   v2.1 plugin `a66a7f291097` fails (e.g. `04-prefill.patch` fails 2/5 hunks
   in `dense.py`; `06-transport.patch` fails 2/2 hunks in `rdma.py`), and a
   plugin bump would invalidate the pinned manifests' plugin hashes. The
   plugin therefore stays at `cc59c360`; patches requiring v2.1 plugin
   kernels (0026, 0029, 0033) are out of scope for this change.
6. **Recipe drafting mode vs patch 0027.** Inspecting the patched vLLM tree
   showed that this recipe's existing `"draft_sample_method":"probabilistic"`
   (from Avifenesh's measured serve config) allocates
   `BaseSpeculator.draft_logits` (`vllm/v1/worker/gpu/spec_decode/speculator.py`),
   and patch 0027's `maybe_create_greedy_local_argmax`
   (`vllm/v1/worker/gpu/sample/greedy_local_argmax.py`) rejects that
   configuration (`speculator.draft_logits is not None` → warning
   `VLLM_GREEDY_LOCAL_ARGMAX ignored: probabilistic drafting.`). v1.1 patch
   0012's `use_local_argmax_reduction` likewise raises under probabilistic
   drafting (`BaseSpeculator._validate_local_argmax_reduction`), and its
   DSpark `_local_argmax` is gated on `self.draft_logits is None`
   (`vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`); the recipe already
   sets `VLLM_DSPARK_LOCAL_ARGMAX=0` for that reason. Upstream v2.1's launcher
   instead uses greedy drafting by default (`SPEC` has no
   `draft_sample_method`) and sets `VLLM_DSPARK_LOCAL_ARGMAX=1` plus
   `VLLM_GREEDY_LOCAL_ARGMAX=1`. Because the recipe's probabilistic drafting
   is part of its measured configuration (and its `conf` depth-policy table
   comes from the existing stack profile), `VLLM_GREEDY_LOCAL_ARGMAX` is not
   set; patch 0027 is vendored, and enabling its flag requires switching to
   greedy drafting (`VLLM_DSPARK_LOCAL_ARGMAX=1` +
   `VLLM_GREEDY_LOCAL_ARGMAX=1`, dropping `draft_sample_method:
   probabilistic`) and revalidating acceptance, throughput, and the depth
   table separately.
7. **Repository checks run locally (2026-12-21).**
   `python3 -m unittest tests.test_regular_patch_series -v` ran 47 tests
   (4 skipped because `torch` is unavailable), all others OK, including the
   series completeness, pin-gate, and manifest-exclusion tests.
   `tests/test_recipes.sh` passed 68/68. `tests.test_run_recipe` passed 12/12
   and the `RecipeTests` class of `tests.test_cluster_topology` passed,
   including `test_exl3_recipe_sets_shared_gid_and_cli_can_override`. The
   recipe dry-run
   (`run-recipe.py recipes/deepseek-v4.1-flash-1214.yaml --config /dev/null
   --dry-run -n 10.0.0.1,10.0.0.2`) succeeded and emitted
   `EXL3_RDMA_AR_MAX_KB=1024`, `VLLM_ENGRAM_WKV_ROWPAR=1`,
   `VLLM_SM12X_BMM_STREAMS=1`, and `VLLM_DSPARK_DEPTH_FUSED=1` with no
   `VLLM_GREEDY_LOCAL_ARGMAX`. The host's default Python 3.14 lacks PyYAML
   and `torch`; PyYAML 6.0.5 was installed in an isolated venv for the
   dry-run. Nine `tests.test_cluster_topology.IntegrationTests` cases fail on
   this macOS host for unrelated reasons (bash 3.2 lacks `declare -A`, BSD
   `realpath`, and host image-helper files).

## 4. Repository changes made

- **Vendored** into `docker/patches/dsv41-exl3/vllm/` (from v2.1
  @ `a66a7f291097df7f44828911c67dd4d8d3c4c5ae`, Apache-2.0):
  `0023-dsv41-dspark-conf-calibration.patch`,
  `0024-dsv41-rope-table-cap.patch`,
  `0027-greedy-verify-local-argmax.patch`,
  `0028-dsv41-engram-wkv-rowpar.patch`,
  `0032-sm12x-mxfp8-bmm-group-streams.patch`,
  `0038-dspark-depth-rule-fused.patch`. Five are byte-identical to upstream;
  0038's diff context and hunk offsets were rebased onto this subset (upstream
  context assumed patch 0036; payload unchanged) so the builder's plain
  `git apply` path does not need three-way base blobs.
- **Series** updated to apply them after 0021 in upstream numbering order
  (0023 before 0038). `tests/test_regular_patch_series.py` expects the
  26-name series.
- **Recipe** `recipes/deepseek-v4.1-flash-1214.yaml` now enables:
  - `VLLM_ENGRAM_WKV_ROWPAR: "1"` (patch 0028; rounding-class, upstream
    +1.2/3.3/1.9%),
  - `EXL3_RDMA_AR_MAX_KB: "1024"` (upstream v2.1 recipe value for 0028's
    row-parallel Engram all-reduce: 51.2 KB/token, 307 KB at 6-row verify),
  - `VLLM_SM12X_BMM_STREAMS: "1"` (patch 0032; bit-exact),
  - `VLLM_DSPARK_DEPTH_FUSED: "1"` (patch 0038; tokens unchanged).
  Patch 0024 is on by default (`VLLM_DSV41_ROPE_CAP=0` restores full tables);
  0023's calibration/logging stays off unless its env vars are set. Patch
  0027 is vendored and its series entry is active, but its
  `VLLM_GREEDY_LOCAL_ARGMAX` flag is intentionally not set: this recipe keeps
  Avifenesh's measured `draft_sample_method: "probabilistic"` profile, and
  probabilistic drafting allocates `speculator.draft_logits`, making patch
  0027 decline the fast path with a startup warning. Upstream v2.1 instead
  uses greedy drafting with `VLLM_DSPARK_LOCAL_ARGMAX=1` (patch 0012) and
  `VLLM_GREEDY_LOCAL_ARGMAX=1`; switching this recipe to that profile is a
  decoding-behavior change that needs its own live validation, so it is left
  as a follow-up.
- **Docs** updated: `docker/patches/dsv41-exl3/README.md`,
  `mods/deepseek-v4.1-flash-1214-spark/README.md`, `README.md` changelog,
  `docs/research/deepseek-v4.1-flash-1214.md` section 9.5, and this report.

## 5. Limits and what remains unproven here

- **Not built or run on GPUs.** The repository's checks verify patch
  application, ordering, manifest compatibility, and recipe wiring. The
  upstream v2.1 tests (`test_dspark_conf_calibration.py`,
  `test_dsv41_memory_caps.py`, `test_greedy_local_argmax.py`,
  `test_greedy_argmax_reduction.py`, `test_engram_wkv_rowpar_math.py`,
  `test_engram_wkv_rowpar.py`, `test_sm12x_bmm_streams.py`,
  `test_dspark_depth_fused.py`) exist in the v2.1 archive but need torch /
  a serve image and, for several, CUDA; they have not been executed in this
  repository. A real build and dual-Spark run remain necessary to confirm the
  recipe-level gains.
- **Upstream measurements are from a different configuration.** v2.1
  measured 262,144 max context, `MAX_SEQS=2`, vision on/off as stated per
  table, GPUs locked at 2,000 MHz, and sudoingX's own checkpoint/launcher.
  This recipe defaults to 524,288 context and 8 sequences on Avifenesh's
  pack; 0024's memory saving remains bit-identical by construction, but the
  per-round millisecond savings and the 0028 percentage gains are upstream
  numbers, not local ones.
- **Patch 0027 is inactive until drafting changes.** With the recipe's
  probabilistic DSpark drafting, `maybe_create_greedy_local_argmax` sees
  `speculator.draft_logits` and logs `VLLM_GREEDY_LOCAL_ARGMAX ignored:
  probabilistic drafting.` (verified in the patched tree; the recipe does
  not set the flag). Its 163-187 us/round saving requires greedy drafting, as
  in upstream v2.1 (`SPEC={"method":"dspark","num_speculative_tokens":5}`
  with `VLLM_DSPARK_LOCAL_ARGMAX=1`). No local measurement has been run for
  that profile on this recipe.
- **Patch 0028 is rounding-class.** Per its header, partials are rounded to
  bf16 before the cross-rank sum, so greedy text can differ at near-ties
  (upstream: suites within noise of native 1214, and a prose reply departed
  at character 387 of 400 compared on a near tie). If exact v1.1 text is
  required, set `VLLM_ENGRAM_WKV_ROWPAR=0`.
- **Cost table and depth policy unchanged.** The recipe keeps the existing
  `VLLM_DSPARK_DEPTH_POLICY=conf` and `VLLM_DSPARK_ROUND_MS=28.90,...`
  table from this stack. Patch 0036's `conf+feat` (+1.1% code / +1.8% prose
  upstream) is not enabled because its chain conflicts with the drinkme
  layer. Rebased versions of 0031/0034-0036 could be evaluated later — the
  served checkpoint does include `dspark_conf_feat_head.npz` — but they
  would require new patches and GPU validation, so they are not part of this
  proven-verbatim addition.
- **Other v2.1 flags remain out of scope** because their patches or plugin
  pieces are not vendored: `EXL3_ROWMM`, `VLLM_DSPARK_MAIN_PROJ_ROWPAR`,
  `VLLM_DSPARK_MARKOV_FUSED`, `VLLM_DSPARK_CONTEXT_KV_GROUPED`,
  `VLLM_DSV41_SWA_BATCH`, `VLLM_DSPARK_OWN_HEAD`, `EXL3_L2PF_DRAFTER`,
  `VLLM_EXL3_HEAD_MROW`. Enabling them without the corresponding patches
  would be inert or, for plugin-dependent flags, unsupported by `cc59c360`.

## 6. References

- [sudoingX v2.1 release notes / README](https://github.com/sudoingX/dgx-spark-deepseek-v41/blob/a66a7f291097df7f44828911c67dd4d8d3c4c5ae/README.md)
- [sudoingX v2.1 tree (patches 0023-0039, tests, plugin)](https://github.com/sudoingX/dgx-spark-deepseek-v41/tree/a66a7f291097df7f44828911c67dd4d8d3c4c5ae)
- [sudoingX v1.1 baseline vendored previously](https://github.com/sudoingX/dgx-spark-deepseek-v41/tree/cc59c3609e8e671418f39eb92aa16b0e4f770b77)
- [v2.1 proven launcher env (`tp2.sh`)](https://github.com/sudoingX/dgx-spark-deepseek-v41/blob/a66a7f291097df7f44828911c67dd4d8d3c4c5ae/tp2.sh)
- [Avifenesh 2.8 bpw checkpoint](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) (revision `982bd4a31a1f1bab6176c9b9981d126b7b95acb8`)
- [sudoingX 2.8 bpw 1214 checkpoint](https://huggingface.co/sudoingx/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw)
- This repo: `docker/patches/dsv41-exl3/vllm/series`,
  `mods/deepseek-v4.1-flash-1214-spark/patches/`,
  `recipes/deepseek-v4.1-flash-1214.yaml`,
  `docs/research/deepseek-v4.1-flash-1214.md`.
