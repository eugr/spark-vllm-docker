# Regular-lane Qwen3.8 patches

These frozen source patches are applied before wheel compilation. The `series`
files define application order. Builds do not fetch moving PR heads for this
stack; refresh the files deliberately when updating it.

The vLLM series follows the existing preset selection: ordinary upstream source
builds include it; custom refs, local sources, and explicit PR selections skip it
unless `--apply-preset-vllm-prs` is requested. The FlashInfer series is enabled
for the regular upstream lane with the default FlashInfer ref and no explicit
FlashInfer PRs. Custom FlashInfer refs/PRs skip it.

Both series also check the source repository before applying anything. Neither
can apply to `local-inference-lab/vllm` or `local-inference-lab/flashinfer`, even
if its enable flag is accidentally set. The B12X build script disables both.
Existing explicit `--apply-vllm-pr` and `--apply-flashinfer-pr` behavior remains
available independently.

## Included changes

The vLLM order is:

1. [#59740](https://github.com/vllm-project/vllm/pull/59740) and [#60226](https://github.com/vllm-project/vllm/pull/60226): sparse draft vocabulary, including quantized heads.
2. [#60068](https://github.com/vllm-project/vllm/pull/60068): adaptive draft depth.
3. [#54912](https://github.com/vllm-project/vllm/pull/54912): QSA ring sizing.
4. [#50897](https://github.com/vllm-project/vllm/pull/50897): invalidate stale lookahead hashes on streaming updates. Core and connector hashing are now supplied by upstream #61589 and #64096.
5. [#54614](https://github.com/vllm-project/vllm/pull/54614): dynamic NVFP4 linear kernels.
6. [#54617](https://github.com/vllm-project/vllm/pull/54617): dynamic NVFP4 MoE.
7. [#59021](https://github.com/vllm-project/vllm/pull/59021): separate unquantized linear selection.
8. The supplied 32,768-token Flash Next draft vocabulary.
9. [#60646](https://github.com/vllm-project/vllm/pull/60646): CSF-compressed NVFP4 scale loading.
10. Wheel package-data inclusion for the draft vocabulary.
11. The local Flash Next FP4 mod from `mods/draft/flash-next-fp4`:
    opt-in resident CSF expert scales, ModelOpt dispatch, nested scale loading,
    weight-transfer helpers, and post-load host-heap trimming. Its vocabulary
    path is packaged alongside the identical existing vocabulary.
12. `17-flash-next-b12x-loader.patch`: opt-in `--load-format b12x` for Flash
    Next and its embedded MTP draft on Spark, using FlashInfer's checkpoint
    reader and the weight-transfer helpers supplied by patch 16.
13. Gather MLA prefill queries before latent expansion under decode context
    parallelism. Set `mla_dcp_query_gather_min_tokens` to a positive threshold
    to enable it. The default is zero. [vLLM #66906](https://github.com/vllm-project/vllm/pull/66906)
14. Enable decode context parallelism in the FlashInfer sparse MLA backend on
    SM120 and SM121 with BF16 queries and a packed FP8 KV cache.
    [vLLM #66909](https://github.com/vllm-project/vllm/pull/66909)
15. Support NVIDIA Nemotron Labs Dory2.0 models, including gated delta
    product layers, per-request recurrent loop counts, and prefix caching
    by loop count. [vLLM #69214](https://github.com/vllm-project/vllm/pull/69214)
16. Pass the shared FC1 activation scale as a scalar when FlashInfer CUTLASS
    receives pre-quantized NVFP4 tokens. vLLM repeats the same calibrated scale
    for each expert during weight preparation. A vector selects per-expert
    scaling in FlashInfer and prevents both Gemma NVFP4 recipes from starting.
    [FlashInfer #10373](https://github.com/flashinfer-ai/flashinfer/pull/10373)
17. [Dynamic expert offload](#dynamic-expert-offload) with incremental EPLB,
    CUDA expert tiers, staging, prefetch and DSpark draft compatibility.
18. Upstream [#72364](https://github.com/vllm-project/vllm/pull/72364) enables
    [DSpark and DFlash for Qwen4Exp](#qwen4exp-speculative-decoding) with
    auxiliary hidden states from the HyperConnection layers.
19. [#75379](https://github.com/vllm-project/vllm/pull/75379) registers
    NVIDIA Mistral Large 4's local routed layers with EPLB. It skips the
    dense prefix and pipeline placeholders and refreshes expert maps when
    the physical expert count changes.
20. [#73631](https://github.com/vllm-project/vllm/pull/73631) adds UVA weight
    offload for Inkling 2 Small on SM100-family GPUs, including DGX Station
    GB300. Use `--cpu-offload-params experts` with a positive `--cpu-offload-gb`
    budget. Leave the budget at zero on DGX Spark (SM121).
21. [#488](https://github.com/eugr/spark-vllm-docker/pull/488) brings
    [dbotwinick/vllm#3](https://github.com/dbotwinick/vllm/pull/3) to the
    dynamic expert offload stack. It includes the hybrid MoE layer count from
    [#2](https://github.com/dbotwinick/vllm/pull/2), releases unused allocator
    blocks before CUDA VMM mapping and moves live MXFP4 scale tiles with their
    packed expert weights on a single rank.
22. [#76062](https://github.com/vllm-project/vllm/pull/76062) registers the
    Mistral 5 target's routed experts for EPLB and keeps its MTP draft untiered.
23. [#75384](https://github.com/vllm-project/vllm/pull/75384) prefers b12x
    over CUTLASS for supported SM12x MXFP8 linear layers.
24. [#78318](https://github.com/vllm-project/vllm/pull/78318) reduces SM12x
    FP8 indexer padding on long prefills and budgets for aligned logits.
25. [#77274](https://github.com/vllm-project/vllm/pull/77274) adds a
    latency-specialized Blackwell decode path. See the configuration limits below.
26. [#74505](https://github.com/vllm-project/vllm/pull/74505) extends UVA
    offload to models such as Amazon Ergo that construct their own
    `nn.ModuleList`. It requires active UVA and explicit `--cpu-offload-params`.

Disk-offloaded PLE tables from
[#59958](https://github.com/vllm-project/vllm/pull/59958) are supplied by upstream
commit `b44a48cef1c08cbdc30a0953c724f18cd434e612`; duplicate patch 01 is retired.
[#55601](https://github.com/vllm-project/vllm/pull/55601) is already in the
validated upstream base. Quantized draft heads from
[#59973](https://github.com/vllm-project/vllm/pull/59973) are supplied by upstream
commit `784d1fff0c491b9add10ecd732de8f707a7e7dbe`; the duplicate patch 02 is retired.
[#59244](https://github.com/vllm-project/vllm/pull/59244)
modified a BF16-only warmup workaround that upstream
[#60434](https://github.com/vllm-project/vllm/pull/60434) subsequently removed.
The series retains the current full-model autotune path, including cuDNN, and
does not restore the obsolete 32-token cap or BF16-only pass.

DFlash2 divisor-aware cache sizing from
[#60252](https://github.com/vllm-project/vllm/pull/60252) and cuDNN BF16 GEMMs from
[#59025](https://github.com/vllm-project/vllm/pull/59025) are supplied by upstream
commits `59519ec0ee0bc6b124c60fd50a82e94de98933e1` and
`ca3c154d26749c2b59d9d99050d2bd631d2c63f7`; duplicate patches 09 and 11 are retired.

The FlashInfer series contains
[#5943](https://github.com/flashinfer-ai/flashinfer/pull/5943)
(SM12x CuTe DSL MXFP8 GEMMs), at head
`15c5c8d21388c118558c8370299204aa4b110ced`.
Canonical NVFP4 W4A4 MoE from
[#5863](https://github.com/flashinfer-ai/flashinfer/pull/5863) is supplied by
upstream commit `397b9607c83cf201f3c44684c555c3698869b6bd`.

## Dynamic expert offload

Patch 24 carries the full eight changes from `reduced-stack-20261217` by
Kaloyan Naumov and Drew Botwinick. The original
[integration](https://github.com/dbotwinick/vllm/tree/e057d5aa1b1f35761386117435a5047c3ae805d0)
targets vLLM `1bafc737293f1bc52ae1240cf8eb6cc93c986138`. Its combined diff,
including the optimization that copies only host-backed bytes, is rebased
after patch 23. The patch header records the source digest and community PRs.
The [Apache 2.0 license](vllm/24-dynamic-expert-offload.LICENSE) accompanies it.

See the [build and serving flags](../../../README.md#1-building-the-docker-image).
LFRU uses frequency and recency to move active experts into device slots.
It requires a single CUDA rank, no redundant experts, incremental rebalancing
and at least two moves per rank for a swap. Sleep mode is unsupported.
For DSpark, set `"draft_enable_eplb":false` in `--speculative-config` to
keep tiering on the target only.

Optional `--cpu-offload-stage-min-tokens auto --cpu-offload-stage-prefetch`
uses two device buffers per layout to overlap transfers with computation on
large steps outside CUDA graphs. Budget for those buffers separately.
The bundle's serving results are for a DGX Station GB300. Its memory settings
and performance figures do not establish a serving configuration for Spark.

### Mistral 5 Flash on one Station

Use the regular decode path with the single-rank expert tiers above. Patches
29 and 30 already include the hybrid layer count and target-only EPLB for MTP.
Do not pass either PR again on the command line.

The draft specialized decode PR is independent of offload. It defaults on only
for eligible SM100 configurations. SM103 requires an explicit
`--additional-config '{"decode_backend":"latency_specialized"}'` and a supported
configuration including Nano TP1 or Flash TP4, three MTP tokens, FP8 DS-MLA
cache and EPLB disabled. Leave the backend on `auto` for Flash TP1 with offload.

## Integration and refresh

All 27 vLLM patches apply to `9c0c12dca14efb04ea18b9d2de97c652cb08f526`
and both FlashInfer patches apply to `efe5f580f024bc2fcd5c65d16ccc6d37881a81e0`.
The PR heads still match their frozen revisions. Patch 04 keeps #60068's
confidence stop alongside the tree rejection sampler and tree inputs from
#71940. Patch 16 keeps the post-load heap trim after #79663 removed the
cached stream import. The selected vLLM source still needs the carried
changes from #54617, #59021, #59740, #69214 and #76062, as well as the
Python authentication backport from #58028.

The regular stack was replayed on vLLM
`537c0cbd2dfb611dcb7841b1380139688450a2fd` and FlashInfer
`81e98f988c00c5205112b04392e268e5fdd6cae6`. Two series PR heads moved.
Patch 30 follows #76062 at `b59bac2a474bb595a3932d76f6e238e74e7379c5`
and reuses the Mistral MoE layer's existing parallel configuration.
Patch 32 follows #78318 at `02b1b1bcef979834629c67485ffabc90fb0a1d40`
and retains the 16-head SM12x path. FlashInfer #5943 remains at
`15c5c8d21388c118558c8370299204aa4b110ced`.

Patch 04 preserves the speculator's graph manager and checks adaptive capture
shapes through the prepared graph plan. Patch 22 uses the plan's FULL descriptor
count for each Dory2 variant. Releasing the graphs clears every variant and
the shared output buffers while preserving the plan for recapture.

All 27 regular vLLM patches apply to `26546a74cb5b85f8fc1a685f957d7b15ffe044d5`.
Patch 33 keeps upstream #77292's sparse attention draft metadata updates and
DCP slot mapping. It masks padding lengths only when there is one DCP rank.
Patch 34 uses the current UVA fallback-device API, preserves expert staging,
and defers registration hooks inside towers and `make_layers` that account for
their own offload budget. Check the open performance PRs (31–33) at image
cut time and retire changes that upstream has incorporated.

The regular series applies to vLLM `b773ea223c679893dc2d3df842c0953f88a6d888`
and FlashInfer `cc8fce04be6d1948d0705fd8fec6a755db8f7688`. Patches 07, 08
and 24 are rebased for the new vLLM source. Dory2 #69214 at
`abc513cb3e7e17244a694d377bfdea22e1809948` documents how sharing the final
loop's KV cache affects prefix hits and chunked prefill. Inkling #73631 at
`593f41fcad6445ac680d862265727268c6df5ce0` merged main with the same stable
patch ID. The other 13 vendored PR heads match their recorded revisions.
The closed #54912, #59021 and #60646 backports still apply.

On vLLM `f3068dd7bc7eb2628c27b719caae32db0ee792d3` and FlashInfer
`63fc08d161e2e1fc0627d95c28ddc8fcd6ff60bd`, all 21 vLLM patches and both
FlashInfer patches apply. Two vendored PR heads advanced:

- Dory2 #69214 at `fe16db0856fb2404f4380f24f67b94ce5c6029f7` isolates loop
  variants during CUDA graph profiling and replay, updates prefix cache salts,
  guards GDP prefill and decode, and checks Marlin support before packing.
- Inkling #73631 at `7023d09d76d3e26b88e30fa424573d3d5ee6c82c` merged main.
  Its diff against the new main parent has the same stable patch ID.

Patch 08 retains upstream's SiTU activation documentation. Patch 24 preserves
the self-dispatching FlashInfer expert class and the platform allocator type
alongside the local offload changes. The closed #54912, #59021 and #60646
backports still supply changes missing from this target.

On vLLM `cd4d2f7007a51d0cfddfa36991c46c166edb8b8d` and FlashInfer
`5faa8cd5045ca6ba7f0dc0949797a492153a2f17`, the regular series contains
21 vLLM patches and two FlashInfer patches. PR #73631 merged main into its
branch at `eb636911225389deeb3d2a27ed9b0ea3361c6421`. Its Inkling
implementation, guide changes and regression test are unchanged. The other
14 vendored PR revisions match the recorded heads, including the patch 21
follow-up for #60226. The closed #54912, #59021 and #60646 backports remain
necessary. Both default preset PR lists are empty.

Patch 04 preserves the draft model's parallel configuration. Patch 19 keeps
the upstream parallelism-group guide and gathers narrow MLA queries only
on compatible paths. Its distributed test compares queries after gathering
the local heads. Patch 22 applies Dory2's model salt before the upstream
auxiliary-output window checks. Patch 24 retains the group configuration
tests alongside the expert-offload tests.

The complete regular series applies to vLLM
`5c813964f5b4ae3af9e400d179b79ffe219f0afe` and FlashInfer
`7a651a1fefde573bf38eaef273a73d1f09815ef4`. All 15 vendored PR heads
match the recorded revisions, including the #60226 follow-up in patch 21.
The closed, unmerged #54912, #59021 and #60646 backports still apply.
The regular Dockerfile source patchers and CUTLASS DSL pin pass on these trees.

On vLLM `c5b74da384abfc251e8472605dcab28e061c82f4`, patch 22 inserts
the Dory2 jobs after the expanded ROCm tests. Patch 24 retains the EP-group
profiling barrier and the bounded staging rows for offloaded weights.
Inkling PR #73631 merged main at `ed780bdfef6f5b7694151d7d20591d9344613e47`.
Its offload changes are identical. The other vendored PR heads are unchanged.

On vLLM `34925c2e8866429a2ab5d4492bf0107d240ca1d7`, patches 03 and 21
filter sparse-head weights inside the Qwen3.5 MTP loaders and preserve the
upstream missing-MTP-weight check and its weight-update exemption. Patch 04
observes either precomputed or model-produced logits before sampling. Inkling
PR #73631 rebased to `ffcda4ad10b8123b910397171110204a7544374a` with the
same integrated changes. The remaining vendored heads match their recorded
revisions, including FlashInfer #5943 on `7a651a1fefde573bf38eaef273a73d1f09815ef4`.

On vLLM `63e71198aabc0bede331cbc32fc7bbba9283d881`, patch 22 preserves
the Eka entries beside Dory2 in the config registry and supported-model table.
Patch 28 tracked #73631 at `77e85ff9c03da0babac95811192f84e09b25ea80`.
Its regression test checks expert-only offload within decoder layers so an
offloaded embedding can coexist with the selected experts.

On FlashInfer `2a56e6ea1e4745ba2dfe129267356e1cf6c64b79`, patch 02 retains
the upstream low-latency backend's 16-byte scale alignment requirement alongside
the SM12x CuTe DSL backend documentation. The other vendored PR heads match
the recorded revisions, including #60226's follow-up in patch 21.

The series through patch 28 applies to vLLM
`1962218ab44de15dace87130f2fe6274eec0ed51` and
`db7c12f0675337de3af720093f2a18c5e1759f35`. Patch 22 inserts Dory2 before
Dory in both registries so the upstream Eka entry is preserved. Patch 28
includes the Inkling 2 model change, guide and SM100 regression test from
PR head `3951a3fa3737139696377661caca2376e1c87a8f`.

The regular series applies to vLLM `db7c12f0675337de3af720093f2a18c5e1759f35`
and FlashInfer `7bfe2eb0c69a13f344ca6093da7d30a0cf3d8c74`. Patches 07 and 21
request weight-only NVFP4 with `activation_quant_key=None` for the dynamic
selection test and the sparse draft head. Patch 22 adds Dory2 to the updated
supported-model table. Patch 21 carries
the current #60226 head, `28c245c0f874c31e11b437503e94174446b1b361`,
on top of the combined sparse-head implementation in patch 03.
Qwen4Exp PR #72364 merged at PR head `ae6dbc014e2bdac04bd28e776efe294117323c22`.
The target supplies the PR changes. The local trained-state selection,
extraction test and documentation still apply on top. The remaining vendored
PR heads match their recorded revisions.

CUTLASS DSL 4.8.0 provides `cutlass.memory.SmemAllocator` for the upstream
Qwen4Exp small-M kernel, so the allocator workaround from
[#73744](https://github.com/vllm-project/vllm/pull/73744) is retired.
`25-qwen4-aux-hidden-state.patch` retains the trained-state selection,
extraction support, tests and docs.

The regular FlashInfer series applies to
`75e3017d5bb042077e4bf4f2503d5fb52df52a1e`.

The complete series through patch 27 applies to vLLM
`254f5daec0b76f223d4e2af103099841103c4380`. Patch 27 keeps the expert
offload documentation from patch 24 alongside the Mistral Large 4 notes.

The December 17 regular vLLM series applies to
`81d0c4e40c4821867615da73379c7624d2ea66b6`. The offload integration keeps
upstream's `lpt_2d` policy and separate prefill statistics alongside
`incremental`. Earlier patches follow upstream's `QuantSpec`, draft early
exit and worker allocation contexts. Patch 17 materializes deferred reads
before the new loader transforms incoming weights.

The December 13 regular stack applies to vLLM
`b052dcda175ed3cd9c912dce9ee367c4a54db757` and FlashInfer
`4dccc37c68803818aa5b4bc2a765532fbe58d5a7`. All vendored PR heads
match their recorded revisions. Patch 17 follows the upstream Mamba slice
copy and flushes deferred checkpoint reads before the composed loader
transforms dense weights or computes the sparse update mask. Patch 22
registers the Dory2 graph boundary alongside the expanded Zaya operator list.

The December 12 regular stack applies to vLLM
`5f121cffb49909094ea8bc34ed6523656296afb0` and FlashInfer
`e6ef468cd7ecd78036bd35bcb720618dfcc12115`. All vendored PR heads still
match the recorded revisions, including the #60226 update in patch 21.
Patch 04 retains the array-based adaptive verification call, and FlashInfer
patch 02 preserves the cuDNN batched MXFP8 input handling.
Patch 03 keeps DFlash's attention-context import and follows the AMD MTP
import cleanup. Patches 04, 07 and 10 follow the target configuration changes,
including the runtime default for FlashInfer autotuning. Patch 22 registers
the Dory2 graph boundary in the target attention operator list. The cuDNN
patcher skips both regular sources at these revisions.

The December 9 regular stack targets vLLM
`f6313a38f91b86a0bfb64e1a3899620fe9570ce5` and FlashInfer
`f1d6774a7565e5fe4645d80833353ae399ef643a`. The vendored PR heads are
unchanged. Patch 21 carries the current #60226 revision on top of patch 03.
Patch 03 preserves the target's shared-head assertion on AMD and NVIDIA.
Patch 16 retains the GPU worker's peak-tracking imports. Patch 17 skips
checkpoint reads for the embeddings and output head that Qwen4 MTP shares
with its target, and exercises lazy loader selection through
`get_model_loader_cls`. Closed, unmerged #54912, #59021 and #60646 remain
necessary for QSA ring sizing, independent linear backend selection and CSF
scale decoding respectively.

The December 4 regular series applied to vLLM
`2dab11399a5f302f93101fc696284640974564d0` and FlashInfer
`66180d5d4d9ecd6dce29584f90f1272eeb52dbe6`. The vendored PR heads are
unchanged. vLLM patches 03 and 21 follow upstream's removal of unused logger
imports. Patch 22 registers Dory2 alongside the new Ergo entries. FlashInfer
patch 03 compares rank-normalized tactic keys while retaining upstream's
cache invalidation on group rejection and cleanup after successful selection.

The December 2 regular stack was checked on vLLM
`44693d5111dff8a720b76311e4d81f28cb56be1d` and FlashInfer
`7d7a8146674b7f3cd507b3d8cf0f3a8bdd3d25b5`. Patch 05 tracks #54912 at
`83eb5568c0d8048ac33ff97ace373fdcecaeac65`. The upstream QSA planner
aligns the shared attention block to a multiple of the power-of-two raw ring
size. The backport then chooses the smallest bounded whole-group ring that
divides the planned block.

The November 30 regular target `18936e9e24c777ca476bc1612e297f337688f503`
includes [#65182](https://github.com/vllm-project/vllm/pull/65182) at
`1687c2e0aa82f1aa384c2ca47212918486380906`. The full patch, including
its aliasing tests, passes a reverse application check on this target.

On November 26 the regular series was validated on vLLM
`e4ac319d203f3dad675d71b0b36e35e293ec291f` and FlashInfer
`74fb3fb8a64cd36b8f4452a5ef1a7f865eef013e`. Patch 08 preserves the
updated monokernel documentation. Patch 18 tracks the revised Mamba2
per-group graph-input binding and its ReplaySSM staging tests.

On November 23 the complete series applied to vLLM
`179ebd9896cff5fddc27f622649ff4c99ed5c733` and FlashInfer
`560d7e296484ce898d1ff508a02916f51ad2287d` from clean source archives.
All eleven vendored PR heads match their patch headers. vLLM #59021 and
#60646 closed without merging. Patch 10 still supplies independent unquantized
linear selection, and patches 16 and 17 still use the CSF decoder from patch 14.
The separate Python authentication backport tracks closed, unmerged #58028 at
`ab14efdfba010131813212021363282d1b41f2e3`.

The selected FlashInfer already includes the output fix from #9765. The
shared cuDNN patcher skips that source and lifts the cap from vLLM #68566 on
the selected vLLM source. The CUDA-on-WSL guard is already present in vLLM.
All 40 regular-series tests passed with CPU Torch and NumPy.

On November 21 the regular series was replayed on vLLM
`a5a902d02328e48493775ed75e352059e9d3b3b0` and FlashInfer
`9bd0a68c94687ad920d2de04284370397a073798`. All vendored PR heads still
match their patch headers. Closed vLLM #60646 still supplies the CSF decoder.
The sparse draft vocabulary and SM12x MXFP8 patches were refreshed against
the new source. The local cuBLASLt patch keeps FlashInfer's policy and tactic
pool cache identity, compares normalized tactics across ranks on a cache hit,
and returns the original rank-local tactics. The #58028 middleware adaptation
preserves Starlette's segment-aware route lookup on newer vLLM revisions.

The November 16 refresh fixes the FlashInfer patch conflict reproduced in
pipeline 398, job 733, on `a2e3d1e7075edf57c87248c63f206c3a3b87a185`.
Upstream added batch-invariant benchmarks and multi-runner CuTe DSL dispatch.
Patch 02 preserves them while routing SM120/121 to its own kernels before
SM100 experimental runner selection. Mixed auto-backend lists retain upstream
CuTe DSL tuning; explicit SM12x CuTe DSL keeps its CUPTI configuration.

Replaying vLLM `b409a4f0d787fdddb75ec2e8ddb6dfcfd36235b7` exposed follow-on
conflicts in patches 03, 04, 05, 07, 08, 10, 16 and 18. The refresh uses current
speculative configuration, cache-manager and Mamba interfaces, preserves NVFP4
embedding dispatch, and retires merged #60252/#59025 and removed Model Runner
V1/Qwen2MoE hunks. Confidence stopping now uses upstream's separate drafted and
verified metrics, excluding stale slots without discarding the proposal count
when verification is shorter. The SWA helper recognizes the merged divisor fix
through the new per-layer cache API and preserves backend constraints.

Fresh archive replays pass without historical patch-base objects: FlashInfer
on the failed revision and main `45e0842d4a48b5849422e2f55b04af5e8b7a7163`,
and all 13 vLLM entries on the revision above. FlashInfer's loader include-order
fix and compilation of all 17 changed Python files pass on both revisions.
All 19 vLLM source patchers, CUTLASS pinning and compilation of all 77 changed
Python files pass. All 39 series regressions, 29 SWA tests and 109 build checks
pass. GPU compilation and inference remain for CI.

The November 6 refresh fixes pipeline 388, job 711, which stopped in the
FlashInfer MXFP8 patch on `555dd84ea4d94890c095dddf5144291861368818`. The
autotuner now records all candidate timings and confirms near ties before
publishing a winner. The optional first-tactic margin is applied after that
selection, so both the cached tactic and its selection record agree. The
SM12x requirement retains upstream's new `batch_invariant` argument. CUPTI
selection, distributed fallback and ordinary tuning remain intact.

Checking vLLM main `ad457ad7440bf0da7a7a8edd67ba9e66a9dec590` exposed subsequent
conflicts in patches 01, 03, 06, 07, 14 and 16. Merged #59958 is retired along
with its backport-only fixtures and four tests; upstream supplies disk offload
and its newer staging changes. The remaining refreshes preserve ngram defaults,
streaming's `extend_from_slice` and prefix-cache hit limit, config hash tests,
EPLB expert filtering and external-weight memory accounting. Host-heap trimming
still runs after loading and before recalculating the fallback memory budget.
The API-key helper accepts the revised CLI help mentioning `/cohere`, with
the same authentication policy and validation before writing either file.

Fresh archives replay the FlashInfer series on the failed revision and main
`b1cc4f35a5e30bdf378ccb5f6c398ce154375774`, without historical patch-base objects.
The loader include-order fix and compilation of all 17 changed Python files
pass on both. All 15 remaining vLLM entries replay: merged patch 09 skips and
the other 14 apply. All 19 source patchers, CUTLASS pinning and compilation of
all 81 changed Python files pass. All 39 series regressions, nine API-key
tests and 109 build checks pass. GPU compilation and inference remain for CI.

The November 4 follow-up refresh catches a new patch 18 conflict after the
successful pipeline 386, job 708, built vLLM
`c902b75ac1239b07f1f6816965479765f75726ee`. On main
`46f36fa294559d080edc61a09e5b57826218a2bf`, upstream's FlashInfer ReplaySSM
support changed `MambaHybridModelState` initialization. Patch 18 now allocates
its persistent accepted-token batch after the existing align-mode flag,
preserving ReplaySSM's query-start tracking, prefill buffer and shared Mamba
context initialization. The graph-input aliasing and fallback paths remain.

All 16 vLLM entries replay from a fresh archive without historical patch-base
objects: patches 01 and 09 skip, and the remaining 14 apply. All 19 source
patchers, CUTLASS pinning and compilation of all 81 changed Python files pass.
The FlashInfer series and loader include-order helper also pass on
`9ae6fe46349bb4aff8e2c82b07ce4412f1c69518`; all 17 changed Python files compile.
All 40 series tests and 109 build checks pass. The new regression covers
ReplaySSM with and without align mode and speculative decoding, including
separate batch and per-request acceptance buffers. GPU compilation and
inference remain for CI.

The November 4 refresh fixes pipeline 386, job 705, which stopped at patch 04
on vLLM `790be385c8a69f45ec9a7a85ef00836d1684060f`. Upstream moved the shared
autoregressive decode loop into `AutoRegressiveSpeculator` and moved decode
graph shapes into `VllmConfig.get_decode_cudagraph_query_lens`. Patch 04 now
uses those interfaces, preserving metadata construction before confidence
checks, distributed dispatch, graph specialization and decode hooks. Adaptive
verification lengths retain their single-request limits; full and fallback
depths support larger batches within upstream's request and token budgets.

Newer main already includes #60252. Patch 09 now matches its merged test
imports and type narrowing, allowing the existing reverse-apply check to
recognize it without changing its runtime code. It remains in the series for
the failed revision, where that fix is still needed.

All 16 entries replay from fresh archives of the failed revision and main
`101cfd10011bc104849622709b8f59d7ea9d1ff9`, without historical patch-base
objects. Patch 01 skips on both; patch 09 also skips on main. All 19 subsequent
source patchers, including the WSL helper, and CUTLASS pinning pass. All changed
Python files compile: 83 on the failed revision and 81 on main. All 39 series
tests pass with CPU tensor dependencies, including adaptive/fixed draft
forwarding, metadata ordering, fused-decode selection, distributed dispatch
and graph budgets. All 109 build checks pass. GPU wheel compilation and
inference remain for CI.

The November 3 refresh fixes pipeline 385, job 702, which stopped at patch 04
on vLLM `c7a760751977e4e3396d586956d8767a9bc44a82`. Adaptive draft dispatch now
preserves upstream's `decode_graph_eligible` check, including rejection of short
prefills. Replaying the remaining series exposed conflicts in patches 06, 08
and 17. Patch 08 retains the new `refill_derived` import. Patch 17 routes scoped
checkpoint transfers through upstream's `copy_weight_` helper after its
integrated-GPU mmap prefaulting, preserving both normal copies and deferred
loader reads.

Upstream [#64096](https://github.com/vllm-project/vllm/pull/64096), commit
`75be1384286d6f4c5ca3ad493bc9390159d93f5b`, now supplies connector lookahead
hashing alongside core [#61589](https://github.com/vllm-project/vllm/pull/61589).
Patch 06 retains only the streaming-session invalidation fix and its regression.
The superseded backports and their fixtures are retired, preserving upstream's
configuration-time connector capability API, multi-token lookahead, Mooncake
replay handling and prefix-cache tests. Patch 18 adds #65182 without changes to
its runtime code.

All 16 entries replay from fresh archives of the failed revision and main
`39dbf518390ddbadf05c6712ee6aefa1c9190219`, without historical patch-base objects:
merged patch 01 skips and the other 15 apply. All 19 subsequent source patchers,
CUTLASS pinning and compilation of all 83 changed Python files pass on both
revisions. All 35 series tests pass with CPU tensor dependencies, including
graph eligibility, multi-token streaming invalidation, mmap prefaulting and
Mamba buffer aliasing/fallback padding. The loader suite has 28 passes and one
GPU-only skip; all 109 build checks pass. GPU wheel compilation and inference
remain for CI.

The November 2 refresh fixes pipeline 384, job 700,
which stopped at patch 06 on vLLM `5c8ae7c74aaa99d1f7fbeea942fd7282e3413810`.
Mooncake's new `supports_divergent_local_hybrid_hits` property now coexists with
the patch's lookahead-hash capability. Replaying the remaining series exposed
additional conflicts in patches 07, 08, and 16. Their refreshed sections keep
upstream's removal of the batch-invariant W4A16 test, DeepSeek indexer
autotuning, expanded MonoKernel documentation, and worker VMM driver import.
Dynamic NVFP4 logits warmup and host-heap trimming remain intact.

All 15 entries replay from fresh archives of the failed revision and current
main `bb197a852fbc3bf0a2b15bd57189dde616bf12c5`, without historical patch-base
objects: merged patch 01 skips and the remaining 14 apply. All 19 subsequent
source patchers and CUTLASS pinning pass; all 108 changed Python files compile
on both revisions. The 37-test series suite has 35 passes and two optional
tensor-dependency skips; all 109 build checks pass. New regressions exercise
both Mooncake capability properties and preservation of indexer autotuning
with dynamic NVFP4, including draft-expanded token buckets and attention
skipping. GPU compilation and inference remain for CI. Pipeline 384's B12X
build, tests, and image publication succeeded independently.

The October 31 refresh follows pipeline 382's patch 06 conflict on vLLM
`87cb835db2bbbaa03e3faa6ae588ba92dce1eea4`. Upstream added a Qwen3.5 multi-module
MTP test and imports shared with patches 04 and 06. Their refreshed test sections
preserve that coverage alongside adaptive draft depth and prefix-cache reuse.

The complete series is validated on main
`564ac0de1b228568cafcbfbe8ccaccc82d6023eb`. Patch 03 retains the refactored
`share_target_lm_head` helper and its validation, deferring quantization until
sparse vocabulary rows are selected when a token map is configured. It also
keeps upstream's MTP step argument and DSpark local-logit path. Patch 06 gives
the new frontend prefix-hash configuration the same effective connector
lookahead depth as the engine hasher. Patch 07 preserves the new batch-invariant
W4A16 test, and patch 17 retains the current embedding imports.

All 15 series entries replay on a fresh archive without historical patch-base
objects: merged patch 01 skips and the other 14 apply, producing the reviewed
tree exactly. All 19 subsequent source patchers and CUTLASS pinning pass, and all
108 changed Python files compile. The 35-test series suite has 33 passes and two
optional tensor-dependency skips; all 107 build checks pass. Regressions cover
both MTP patches together, deferred shared-head quantization and its rejection
rules, matching frontend/engine hash policy, and preservation of upstream's
batch-invariant test. GPU wheel compilation and inference remain for CI. This
refresh does not change the separate B12X startup metadata-exchange failure.

The October 30 refresh fixes pipeline 381's patch 05 failure on vLLM
`deacc3670153845db2f013ea24085d6eaf338874`. Upstream
[#64110](https://github.com/vllm-project/vllm/pull/64110) moved the QSA cache
implementation to `qsa_indexer.py` and renamed its classes. Patch 05 now targets
`QSARawKeyCache` there while retaining the ring-sizing limits and tests.

The full series also targets main
`dc4dd5a2217bc757232e9fa4d8a8b59e207ca068`. Patch 01 matches the merged #59958
implementation, including its GPU synchronization guard, so the series detects
it as already present. Patch 06 preserves the new Mooncake storage layouts from
[#54307](https://github.com/vllm-project/vllm/pull/54307), the consumer decode
replay boundary, and the offload event ordering from
[#63249](https://github.com/vllm-project/vllm/pull/63249).

Validation replays the entire series on a fresh archive without old patch-base
objects: patch 01 skips and the other 14 patches apply. All 19 subsequent source
patchers and CUTLASS pinning pass; all 108 changed Python files compile. The
31-test series suite has 29 passes and two tensor tests skipped because their
optional dependencies are unavailable; all 107 build checks pass. New regressions cover
the renamed QSA cache's ring limits and preservation of Mooncake's consumer
decode replay boundary with lookahead enabled or disabled. Wheel compilation
and inference remain for CI; the separate B12X startup metadata-exchange failure
is outside this source refresh.

The October 29 full PR refresh validates vLLM main
`8084f0624dba24aba6ebac62d8e10cc00730a0fe` and FlashInfer main
`0d5bbf50b3fb3695dd2a4cf9feddabd2ab172412`. Three referenced PR heads changed:

- #59958 at `396e7e0102896dda576dd1660fb64bc2f6ffd232` replaces
  `engram_config.host_file_gather` with `engram_config.disk_offload`. It reads
  checkpoint rows with `preadv`, stages them in fixed buffers, and reports
  truncated files and unsupported weight reloads explicitly. BF16, FP8 and
  NVFP4 storage retain upstream decoding and sequence-parallel behavior.
- #59740 at `178caf8dfb0908542ffb7dbf0f72c42f11b99fc0` uses
  `draft_lm_head_quantization` for sparse rows, fixes the dynamic scorer rank
  at 256, and rejects tensor parallelism for `draft_token_map`. The old
  `draft_token_map_quantization` and `draft_token_map_dynamic_rank` fields are
  removed. #60226's checkpoint-quantized heads remain supported through the
  new API, including padded vocabulary outputs and retained checkpoint weights.
- #59025 at `67b308c2f75f7e26b33055afed0310f771afeee2` limits the cuDNN
  BF16 dispatch to SM12x and output widths at most 128.

All other active PR heads, including FlashInfer #5943, are unchanged. Merged
dependencies remain supplied by main. The refresh resolves pipeline 380 job
692's three MTP import conflicts without restoring the removed fused-expert
helper. It also preserves upstream draft-logit caching, target attention
metadata reuse, Qwen2MoE fused activation quantization, and online shared-expert
name redirection. The lookahead integration test uses upstream's current
`get_tokenizer` API.

Validation uses fresh archives without old patch-base objects: all 15 vLLM
patches and the FlashInfer patch reproduce the prepared source trees exactly.
All 19 subsequent vLLM source patchers, CUTLASS pinning and the FlashInfer
loader patch pass. All 114 changed vLLM and 17 FlashInfer Python files compile
and pass undefined-name checks. The 29 series tests include CPU tensor checks
for PLE checkpoint bytes, stable staging buffers, truncation, sparse logits
and quantized vocabulary padding. Install `torch`, `safetensors` and `numpy`
in an isolated test environment to run those two tensor tests; without them,
the standard-library suite skips them. The loader's CPU tests pass with its
GPU check skipped. Wheel compilation and inference remain for CI; this source
refresh does not resolve the separate B12X memory-budget failures.

On October 29, pipeline 380 stopped at FlashInfer patch 02 on upstream
`82e93625e87b196a9cb0d83fd5d85a29b8e7bdc7`. Upstream now coordinates CUPTI
availability, initialization, and failure handling across tuning ranks. The
autotuner section preserves that coordination, including initialization before
warmup and graph capture, while retaining per-operation timer selection and
profiling repeats. The recorded PR snapshot and all other file sections are
unchanged.

The complete patch applies to the failed revision without old patch-base
objects, all 17 changed Python files compile, and reapplication is detected.
All 23 CPU series tests pass. The new regression reproduces the old conflict,
preserves upstream collective fallback, verifies timer-policy precedence, and
checks that peer initialization failure prevents local warmup. Full wheel
compilation and inference remain for CI.

The next October 27 run, job 685, reached patch 10 on upstream vLLM
`c4f2bb4abbdbad9ed5b0a71acd0bd585056eeab8` and conflicted with the new RDNA
hybrid prefill-dequantization setting. Patch 10 now retains that setting and
its validator alongside the independent unquantized-linear backend override.

All 15 patches and 19 subsequent Docker source patchers replay on fresh
archives of both the failed revision and upstream main
`c56706e88e0a699274e7ed807e072274048d1c33`. CUTLASS pinning passes and all 114
changed Python files compile on both revisions. The 22 CPU series tests and
101 build checks pass; the new regression preserves the RDNA setting and
normalization while adding the unquantized override. Full wheel compilation
and inference remain for CI.

Later on October 27, job 684 stopped at patch 05 on upstream vLLM
`6aa70c4beca4f85c44b9f04c23f46326d9261f14`. Upstream added model imports and
a BF16-indexer regression test in `tests/models/qwen4_exp/test_config.py`.
Patch 05's test section now preserves those additions alongside all three QSA
ring tests. Its runtime patch is unchanged.

All 15 patches replay from a fresh source archive without old patch-base
objects and produce the same tree as the development replay. All 19 subsequent
Docker source patchers and CUTLASS pinning pass; all 114 changed Python files
compile. The 21 CPU series tests and 101 build checks pass. The new regression
reproduces the old import conflict and checks that upstream's BF16-indexer test
survives. Full wheel compilation and inference remain for CI.

On October 27, pipeline 378 stopped at patch 04 on upstream vLLM
`90309f6b742cdb1d6305778b81063918cf61be81`. The draft sampler now dispatches
watermarked and ordinary probabilistic sampling through separate branches.
Patch 04 keeps both branches, including the sharded-logit arguments, and
updates confidence before either sampler can modify the logits in place.
Patch 05's test-import context was also refreshed after upstream removed the
Qwen3.5 model-config import; the QSA ring implementation and tests are retained.

All 15 patches apply directly to a fresh archive of that revision without old
patch-base objects, and the resulting tree matches the development replay.
All 19 subsequent Docker source patchers pass and all 114 changed Python files
compile. The 20 CPU series tests and 101 build checks pass. The new regression
covers watermark, sharded probabilistic, greedy, and local-argmax draft sampling,
including confidence checks before in-place logit modification. Full wheel
compilation and inference remain for CI.

On October 26, patches 03, 04, 06, 07, and 08 were refreshed against pipeline
377's failed vLLM base `fe5fe8ba5fb9412ac6deafd192ae8b7c466b96c5`. Patch 03 keeps
the new Parse MTP validation beside the draft-vocabulary guard. Upstream
[#61589](https://github.com/vllm-project/vllm/pull/61589) now supplies the core
lookahead hashing, including multi-token lookahead and the current KV-event
format. Patch 06 retains the one-token KV-connector extensions and streaming
hash invalidation, using the upstream integer API. HiSparse retains the legacy
block-drop behavior. Patch 07 preserves upstream's disabled B12X Buildkite job
and its AMD router mirror; patch 08 preserves the expanded monokernel settings.

All 15 patches apply directly to a fresh copy of that source tree without old
patch-base objects. All 107 changed Python files compile, all 19 subsequent
Docker source patchers apply, and the 19 CPU series tests and 101 build checks
pass. The regressions cover the Parse MTP guard and local multi-token versus
connector one-token hashing. GPU compilation and inference remain for CI.

On October 25, conflicting sections of vLLM patches 01, 03, 04, 05, 06, and 16
were refreshed after nightly pipeline 376 stopped at patch 01's PLE test imports.
Patch 02 was retired because #59973 is merged; keeping the upstream versions of
its three conflicting files leaves no changes from that patch. The remaining
15 patches replay on both the failed base
`24324ef0f667c633ee9bbb9412343d829f7e6d4e` and upstream main
`0765565f103d5579382ad61994a041654684778b`.

The refresh preserves upstream FLy and heterogeneous-vocabulary validation,
the Model Runner V1 dynamic-depth guard, the speculator's live model-length
property, QSA cache views, and loader configuration access. Streaming updates
retain all emitted tokens except the final sampled token; lookahead hashes
covering that discarded token are invalidated. Only conflicting file sections
were regenerated, and the headers record their refresh base. Strict conflict
handling remains enabled for tests, documentation, and runtime code.

All 118 Python files changed by the series compile on both bases. The 18 CPU
patch-series tests pass, including streaming updates whose emitted tokens are
ahead of computation. GPU compilation and inference remain for CI.

On October 24, the FlashInfer series was refreshed against the failed nightly
base `431c9687f3bb9a048e194c74a178d7cfb02b1585` and replayed on
`03f82fddadaebed69879b4e7d28f3df38c4e28d2`. Patch 01 was retired: its added
lines exactly match the merged #5863 implementation. Patch 02 retains its
recorded PR snapshot while preserving upstream cold-chain and individual
timing, `dataclasses.replace` configuration overrides, and SM107 low-M GEMM
dispatch. Strict patch-conflict handling is unchanged.

Both replays include the loader include-order fix, and all 17 Python files
changed by the remaining FlashInfer patch compile. CPU regression tests cover
tuning-policy preservation and SM107/SM12x dispatch. GPU compilation and
inference remain for CI.

On October 14, the series was refreshed against vLLM
`355553ac22dca4080929ea8f88a446f15df1f3ba` and FlashInfer
`2895577720741ddfedff118202c89584996b8875`. The complete vLLM series also
replays on the failed nightly base `3f466c852cfd3882820af8dd7963ac775174bce4`.

[#56273](https://github.com/vllm-project/vllm/pull/56273) merged as
`4e0681ed5654c1d8afb3c104d4381afd08529de8`. At that point, patch 01 retained
only the file-gather integration; merged NVFP4 definitions and tests came
from main. The October 14 compatibility fix preserved `host_file_gather`,
sequence-parallel behavior, and loader fixes without adopting #59958's newer
`disk_offload` rewrite. The October 29 full PR refresh above supersedes that
snapshot and adopts `disk_offload`.

Two other PR snapshots were updated:

- #59973 at `c8ce09384e` selects the NVFP4 draft-head kernel through
  `init_nvfp4_linear_kernel`, retaining the platform/backend selection policy.
- #50897 at `7f7139246a` keeps legacy EAGLE dropping with HiSparse, updates
  Mooncake lookahead tails, and moves the shared gating helper to
  `kv_cache_utils.py`. Its conflicts with newer Mooncake capacity-only workers,
  sleep-mode declarations, offload metrics, and Mamba checkpoint code are
  resolved while preserving those upstream features.

Validation: all 16 vLLM patches and all 17 subsequent Docker source patchers
pass on both vLLM bases. The 2 FlashInfer patches and loader include-order fix
pass on the recorded FlashInfer base. All 151 changed Python files compile;
both draft vocabularies and wheel package-data rules remain intact. The 16
series tests, 28 SWA tests, 100 build-selection checks, 28 CPU loader tests,
nine PLE constructor cases, and three Mooncake integration checks pass.
The new regression applies the decoder integration to the merged NVFP4 code
and checks device, pinned, and file-gather dispatch. Existing upstream PLE
tests remain unchanged. The native-reader test is skipped on CPU; GPU builds
and inference remain for CI. Validation applies to the recorded commits.

Later on October 13, patch 16 was rebased on vLLM
`624a5ddafd96df23fe2b9f6d4b8f52a08b9fe9ea` after
[#59604](https://github.com/vllm-project/vllm/pull/59604) added IQ2/Q8 ModelOpt
dispatch at the resident-CSF insertion point. The reported `modelopt.py`
conflict reproduces on this base. The refreshed patch retains upstream block
quantization dispatch before the opt-in resident-CSF NVFP4 path, preserving
both features. No upstream PR revisions or series selection changed.

The full 16-patch vLLM series replays cleanly and reproduces the prepared source
tree. All 17 Docker source patchers pass, all 129 changed Python files compile,
and both draft vocabularies remain packaged. The 15 series tests, 100
build-selection checks, and 28 CPU loader tests pass; the native-reader test
is skipped. The new regression fails with the previous patch and covers
IQ2/Q8 linear, embedding, and expert dispatch, plus resident-CSF opt-in and
default NVFP4 dispatch. GPU compilation and inference remain for CI.

All 18 patches were refreshed on October 13, 2026 against upstream vLLM
`12b005eefa06f97eeebfae3e14bcac5fa3b81197` and FlashInfer
`74ca44b318a3be013649baabca698099d0862e3c`. Eight referenced PR heads changed:
vLLM #56273, #59973, #59740, #60226, #60068, #50897, and #54614, plus
FlashInfer #5863. All 17 referenced PRs remain open. The patch headers record
their current revisions; existing local integration fixes are retained.
#56273 updates the pinned PLE test for the current prefetch API and trims its
test coverage to loader/lookup validation. The other head updates merge main;
their conflict resolutions are incorporated without duplicating tests or hooks.

The refresh resolves two new source conflicts:

- [#61183](https://github.com/vllm-project/vllm/pull/61183) moved KV-cache
  planning out of `kv_cache_utils.py`, overlapping #50897's hash helpers.
  The helpers remain in that file without restoring the moved planning code.
- [#61082](https://github.com/vllm-project/vllm/pull/61082) added the
  `monokernel` setting at #54617's insertion point. Both that setting and the
  dynamic NVFP4 MoE settings are preserved.

Validation: the complete 16-patch vLLM and 2-patch FlashInfer series replay
cleanly and reproduce the prepared source trees. All 17 subsequent vLLM source
patchers and the FlashInfer loader patch pass; all 153 changed Python files
compile. The 14 series tests, 28 SWA tests, 100 build-selection checks, 28 CPU
loader tests, and nine PLE constructor cases pass. The new series regression
reproduces the old KV-cache patch failure and checks lookahead metadata and
the non-lookahead fallback after application. Both draft vocabularies and their
wheel package-data rules remain intact. The native-reader test is skipped on
CPU; image compilation and GPU inference remain for CI. These results apply
to the recorded commits; builds following moving main can need another refresh.

The host-file-gather implementation in `01-pr59958.patch` now implements the
current PLE base class's `finalize_prefetch` method and single-argument
`start_prefetch` signature. File gather keeps synchronous row staging and
rejects prefetch finalization, as the device backend does. This fixes the
abstract-class construction error before weight loading with both `safetensors`
and `b12x`. Rebuild the regular vLLM wheel and runner to include the correction.
The dependency-free series regression reproduces the original exception, and
the patch includes construction checks for BF16, FP8, and NVFP4 with dummy,
safetensors, and b12x load configurations. All nine constructor cases pass with
CPU tensors and mocked platform services. The full series and all 17 Docker
source patchers replay on the base below; 13 series tests and 28 CPU loader
tests pass. Full checkpoint loading and Spark inference remain unverified.

`17-flash-next-b12x-loader.patch` follows patch 16, bringing the series to 16
vLLM patches and 2 FlashInfer patches. It adapts the loader and transfer hooks
from `local-inference-lab/vllm` commit
`3a947437cf1eb734299de91370c9b37fcdbcc42b` to the regular source interfaces.
The patch contains its implementation and focused tests; FlashInfer remains
on the regular upstream lane. Rebuild the regular vLLM wheel and runner to
include it, using a current compatible regular FlashInfer wheel.

The included tests exercise actual source definitions with CPU tensors without
importing unrelated inference kernels. After applying the series to a source
checkout, run them with Torch, safetensors, NumPy, and pytest installed:

```bash
python -m pytest --noconftest --import-mode=importlib \
  <vllm-source>/tests/model_executor/model_loader/test_flash_next_b12x_loader.py
```

The native-reader case additionally requires Spark CUDA and FlashInfer, and
skips on a CPU-only test environment. Full model loading, output parity, and
startup memory/time comparisons still require GPU validation.

Validation on `fe341a53dda00472c281a2d1f4bd34a74e7eae6e`: the complete
16-patch vLLM series applies cleanly and reproduces the prepared source.
All 17 subsequent Docker source patchers pass, and all 129 changed Python
files parse. The 28 CPU loader checks, 12 series tests, and 100 build-selection
checks pass; the native-reader test is skipped in the CPU environment.
Lint and formatting checks pass for all 14 files in patch 17. No image build
or live inference was performed for this addition.

`16-flash-next-fp4.patch` integrates the supplied runtime mod after the October
12 refresh, bringing the series to 15 vLLM patches and 2 FlashInfer patches.
Its header records the original patch path and SHA-256. All 13 source changes
are retained, including the mod's `setup.py` package-data rule, so the exported
wheel includes them. The runtime mod is unnecessary on images built with this
series. The original mod remains available for the older image it documents.
The source mod directory is ignored by Git; the vendored patch is self-contained
and does not require that directory at build time.

The extended 15-patch vLLM series replays cleanly on
`fe341a53dda00472c281a2d1f4bd34a74e7eae6e`. All 17 subsequent source patchers
pass, and all 122 changed Python files parse. Validation also covers both
vocabulary paths and their wheel package-data rules, 12 series tests (including
default CSF decoding versus resident-scale pass-through), 14 heap-cleanup tests,
and 100 build-selection checks. The original mod's runtime changes remain
present after the Docker patchers. GPU build and inference checks remain for CI.

All 16 patches were refreshed on October 12, 2026 against upstream vLLM
`fe341a53dda00472c281a2d1f4bd34a74e7eae6e` and FlashInfer
`b77de25d433ff5082247b8e306c3aa54857e3ed7`. All 17 referenced PRs remain open;
two revisions changed since the previous refresh:

- #56273 at `5f70b31388895bfd8ced626b9ae89dc00b61f410` validates NVFP4 global
  scales like FP8, supports loaders that copy state without calling
  `load_weights`, and rejects unsupported PLE quantization formats. File-gather
  binding and the shared byte-scale decoder are retained.
- #50897 at `ff08350f20b036b36b3a033001d6f9b4b5448e75` adds the
  `disable_lookahead_block_hashes` opt-out and consolidates EAGLE block dropping
  through `drop_eagle_group_ids`. The Mooncake partial-tail and finished-save
  integrations are retained alongside the updated upstream tests.

The refresh also resolves conflicts introduced by
[#56322](https://github.com/vllm-project/vllm/pull/56322)'s Qwen sequence
parallelism and [#60692](https://github.com/vllm-project/vllm/pull/60692)'s draft
decode-metadata refactor. Pinned and file-gather PLE lookups retain full token
rows until sharding; file-gather rows already contain all vocabulary owners and
must not be summed again by reduce-scatter. The sparse-draft MTP imports are
preserved, and confidence stopping disables fused decoding through the new
`supports_decode_metadata_update` API.

Validation: both exported series apply without conflicts and reproduce the
prepared source trees. All 17 subsequent vLLM source patchers and the FlashInfer
loader patch pass; all 138 changed Python files parse. The 11 series tests,
28 SWA tests, and 100 build-selection checks pass. New CPU regressions cover PLE
storage/sharding combinations and confidence stopping with the new metadata
API; Mooncake save-limit and block-reference checks also pass. The vocabulary
and wheel package-data rule remain intact. GPU compilation and inference remain
for CI. These results apply to the recorded commits; later main revisions may
require another refresh.

On October 11, #59973 and #50897 were rebased after two upstream changes
landed between validation and the nightly build. Their PR revisions are
unchanged; the integration diffs now preserve:

- [#60937](https://github.com/vllm-project/vllm/pull/60937)'s native MRV2 weight
  reload implementation and cache resets, with quantized draft heads refreshed
  through `reset_lora_state` after target reloads and weight transfers.
- [#61012](https://github.com/vllm-project/vllm/pull/61012)'s shared
  `replay_boundaries` helper. Core caching and Mooncake both disable EAGLE
  back-off when lookahead hashes already prove the boundary, and retain the
  upstream sliding-window tail fix when EAGLE block dropping applies.

The complete 14-patch vLLM series and all 17 subsequent source patchers pass on
the failed nightly base `2339bd39d661965b821bfbe652db8f536e0b3dcd` and current main
`b99fdbe1f896abd7f4b133685a37397c3427f7d5`. All 117 changed Python files parse on
both bases, and vocabulary packaging is intact. The 9 series tests (including
CPU regressions for native reload and shared replay boundaries), 28 SWA tests,
and 100 build-selection checks pass. GPU compilation and inference remain for
nightly CI. Validation applies to these commits; builds that track moving main
can encounter later upstream conflicts.

All 16 patches were refreshed on October 10, 2026 against upstream vLLM
`3c062d391d15cfa41d3f321cad24f3030c892a97` and FlashInfer
`34bb66e4d0b420b5a03c99b2b6a1c0831dfaa738`. Each patch header records the full
upstream PR revision(s) and integration base, including bundled dependencies.
The vocabulary and package-data patches remain local additions. These are
validation bases; normal builds still follow their selected refs.

The refresh includes:

- #56273's review fixes, which were missing from #59958's bundled dependency:
  dummy-load handling, byte-based E4M3 scale decoding, 64-bit lookup row indices,
  pinned-row sizing, and an explicit ROCm rejection. The shared NVFP4 row decoder
  serves resident, pinned, and file-gather storage; dummy file-gather tables still
  bind their staging buffers even though checkpoint validation is skipped.
- #50897 at `5f36a6cd20f83e660876f432facbf2ed07a998e7`, including updated Mamba
  prefix-cache expectations, spawned MRV2 tests, and missing test imports/mock
  arguments. The allocation-time cache fix and Mooncake integration below remain.
- #5943's autotuner override fix, preserving the selected timer and first-tactic
  margin, plus parallel SM12x MXFP8 compilation and queued bucket preparation.
- A refreshed #54614 test hunk preserving both its bounded-logits test and the
  autotune cache-key test added by upstream
  [#60085](https://github.com/vllm-project/vllm/pull/60085). The overlapping
  insertion previously stopped regular-lane builds.

Validation: both exported series replay cleanly from the bases above and
reproduce the prepared source trees exactly. All 17 subsequent vLLM source
patchers and the FlashInfer loader patch pass; all 141 changed Python files
parse. The 7 series tests, 28 SWA tests, and 100 build-selection checks pass.
Focused CPU checks cover cache-boundary publication, Mooncake save limits and
references, PLE dummy binding/byte-scale lookup, and autotuner overrides. The
32,768-token vocabulary and its wheel package-data rule are retained. GPU
compilation and inference remain for nightly CI.

The October 8, 2026 series was replayed against upstream vLLM
`ab905a885dfbfc60a2c02286cc9c608c93884de3` and FlashInfer
`fa7c741e0af4493a73352bf240c1bbc802cca288`. These identify the validation bases;
normal builds still follow their selected refs.

On October 9, the #54614 test hunk was refreshed to preserve the quantized-input
shape test added by upstream [#59612](https://github.com/vllm-project/vllm/pull/59612).
Both tests had been inserted at the same location, which caused the October 9
nightly to stop on a test-file conflict. The complete vLLM series was then
replayed successfully against the failed nightly's base
`59ffd73e8597d860730f4a8c4f778f27c75a0dfa` and current main
`75e3b17c055c609f02c64cd4ad3f8692b8170d8e`. That test-only refresh left runtime
patch content and lane selection unchanged. A CPU-only regression in
`tests/test_regular_patch_series.py` checks that both tests survive application.

Later on October 9, #50897 was refreshed to upstream head
`92176bd44606a3cd5857b5fd05b739cbcc434daf`. The old snapshot registered Mamba
tails at allocation but deferred full-block publication until step output.
At a full-block checkpoint, that could publish the same boundary twice and
trip `BlockPool.cache_full_blocks`'s `block_hash_num_tokens` assertion. The
updated PR restores allocation-time caching, removes the publication fence
and special Mamba-tail path, and only publishes the final lookahead block at
request finish. It also includes the upstream multi-module MTP fallback and
unified lookahead hasher.

The full 14-patch vLLM series was replayed against upstream main
`7d0b4e57aac4c4323225b0eee9ae960ce75ffffe`. Integration with the newer
Mooncake fix [#60695](https://github.com/vllm-project/vllm/pull/60695) preserves
explicit boundary puts, original prompt and resumed-prefill lengths, and
references for asynchronous store jobs. Lookahead hashes replace the extra
EAGLE proof margin for partial-tail saves too. Both sides of the overlapping
MTP tests are retained, and the Mooncake tests cover lookahead partial tails.
Focused CPU checks using extracted source methods reproduced the old cache
assertion and passed with the refreshed source; save limits, tail-block
references, and the build-selection tests also passed. Full inference
validation remains with the next nightly CI run.

The supplied conflict resolutions are retained, with adaptations for newer
upstream Mamba cache-boundary and KV-transfer fixes (#60533, #59197, and #60695).
Lookahead hashing disables the EAGLE block drop while retaining the resolved
cache-hit alignment and the one-token replay boundary. Both sets of tests/docs
are preserved. Dynamic linear warmup keeps upstream's `round_up=True` and
full-model BF16 tuning. FlashInfer's benchmark retains both cuDNN and SM12x MoE.
The existing SWA workaround recognizes #60252's divisor-aware replacement and
leaves it intact; its behavior on the B12X source is unchanged.

To refresh, compare the referenced PR revisions, reapply the complete sequence
to the intended upstream bases, resolve conflicts, and export the updated
per-step diffs. Remove changes already provided by the selected base. Preserve
both sides of test/doc conflicts; the series applier fails on unresolved
conflicts instead of choosing one side. Recheck source application, wheel
packaging, and the regular/B12X build-selection tests.

No additional wheel-cache metadata is introduced. Rebuild and publish both
regular FlashInfer and vLLM wheels when introducing or updating this series.

## Runtime options

### Qwen4Exp speculative decoding

For Qwen4Exp with a `dspark` or `dflash` draft, `aux_hidden_state` must match
the hidden states used to train the draft. If the draft checkpoint omits
this setting, pass the matching value with `--hf-overrides`.

- `--hf-overrides '{"aux_hidden_state":"hc_mean"}'` selects the mean of the
  HyperConnection streams.
- `--hf-overrides '{"aux_hidden_state":"hc_mix"}'` selects the mixed attention
  input and uses the final mixer at the last boundary.

Missing or unsupported values raise an error. Auxiliary states cannot cross
pipeline stages. Native MTP and n-gram decoding need no override.

### Flash Next loading and expert scales

`--load-format b12x` is opt-in for Qwen3.8 Flash Next NVFP4 and its embedded
MTP draft (the upstream `Qwen4Exp` classes). This backport supports Spark with
TP=1 or TP=2, without EP, DP, pipeline/context parallelism, EPLB, sleep mode,
or standalone weight reload. Other model architectures are rejected.
`--model-loader-extra-config '{"io_threads":8}'` sets the reader's I/O threads
(1–16, default 8). `read_mode` accepts `auto` or `bounce`, both selecting the
Spark transport; this backport does not expose the fork's shared-GDS path.
Multithread checkpoint routing and non-default safetensors read strategies
are rejected.

Ordinary weights use direct reads into CUDA parameter slices. PLE weights
retain the regular lane's mmap transport so device, pinned-host, and
`engram_config.disk_offload` tables preserve their storage behavior.
Use the regular PLE configuration; the fork's `VLLM_PLE_TABLE_MEMORY` selector
is not introduced. B12X I/O counters exclude those mmap-loaded PLE bytes.
Both decoded CSF scales and opt-in resident CSF scales are supported; retained
quantized draft-head weights are materialized before their values are used.
The load format does not select inference kernels or change other load formats.

Flash Next FP4 resident compressed expert scales require `VLLM_CSF_RESIDENT=1`
and a CSF checkpoint with per-layer ModelOpt `weight_scale_encoding: csf`
metadata, using `--quantization modelopt_mixed`. This path requires SM12x B12X,
bias-free BF16 SwiGLU experts, and TP without EP, DP, EPLB, pipeline parallelism,
or ubatching. With the option unset, the default loader continues decoding CSF
scales through #60646. The additional post-load heap trim defaults to enabled;
set `VLLM_TRIM_HOST_HEAP_AFTER_LOAD=0` to disable that trim. GPU execution of the
resident-scale path remains unvalidated.

### Draft vocabulary

The series supplies capabilities; recipe choices remain explicit. In particular,
`--prefix-match-unit 48`, adaptive draft depth, and dynamic kernel backends are
not enabled globally.

For an MTP drafter using Model Runner V2 and tensor parallel size 1, set
`draft_token_map` to the installed vocabulary path. For an unquantized lm_head,
set `draft_lm_head_quantization` to `nvfp4` in `--speculative-config` to quantize
only the selected rows. Checkpoint-quantized heads retain their own format;
leave that option unset. Resolve the path inside the built image with:

```bash
python3 -c 'from importlib.resources import files; print(files("vllm") / "model_executor/layers/draft_vocab_lists/qwen38_flash_next_32k.json")'
```

The JSON is included in the exported vLLM wheel, so the runner does not need the
builder's source checkout.

The same vocabulary is also packaged at
`vllm/v1/worker/gpu/spec_decode/draft_vocab_lists/qwen38_flash_next_32k.json`
to preserve the Flash Next FP4 mod's documented `draft_token_map` path.
