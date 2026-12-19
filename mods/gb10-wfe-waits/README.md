# gb10-wfe-waits

On DGX Spark (GB10), multi-node serving keeps several CPU cores at 100% for the whole generation, just waiting:

- the b12x RoCE proxy on every node (`VLLM_ENABLE_ROCE_ALLREDUCE=1`) polls its doorbell word;
- on the head node, `EngineCore` and the local worker poll the shared-memory broadcast queue;
- every worker's main thread spins inside libcuda while it waits for the GPU (CUDA's default `AUTO` scheduling spins
  whenever a process has fewer CUDA contexts than logical CPUs);
- without `VLLM_ENABLE_ROCE_ALLREDUCE=1`, NCCL's proxy thread on every node polls its completion queue for as long as
  each tensor-parallel collective runs.

Those cores run at full clock inside the same power and thermal budget as the GPU. This mod makes them wait in
**WFET** instead: the core arms the exclusive monitor on the watched word (`LDXR`) and stays in a low-power wait until
another core or the GPU writes it, an event-stream tick or a 1 ms deadline. In standalone tests the median wake-up was
0.6–0.9 µs after another core's store. It changes how threads wait, not what is computed. An idle server still sleeps:
after a long idle stretch the proxy naps between polls exactly as the stock loop does, so the kernel's idle states can
take the core.

## What it changes (inside each container, head and workers)

1. `b12x/comm/roce/_roce_proxy.c` (standalone b12x or FlashInfer's `flashinfer/experimental/b12x`): the idle doorbell
   wait uses `LDXR` + WFET for its first 8192 waits (8192 nominal 1 ms park budgets, about 8.2 s total, excluding
   loop work and scheduling delays), then naps between polls as the unpatched loop does. b12x builds the proxy from
   this source at startup.
2. `vllm/spinloop*.so`: rebuilt from the bundled `spinloop.cpp` with an aarch64 `LDXR` + WFET branch next to the
   existing AMD `MONITORX`/`MWAITX` one.
3. `vllm/distributed/device_communicators/shm_broadcast.py`: a reader also passes its own read flag to `spinloop()`
   (`check()` reads that byte too).
4. `vllm/envs.py`: `VLLM_USE_SPINLOOP_EXT` defaults to `1`, only if part 2 is in place.
5. `shm_broadcast.py`, `MessageQueue.wait_for_message()`: a local reader first waits in `spinloop()` on the current
   slot's flags (same predicate as `acquire_read()`), then falls back to the stock wait for the remaining time. Newer
   vLLM gathers worker replies in `_gather_responses()` through `ready()` + `wait_for_message()`, which never reaches
   `spinloop()`, so without this part EngineCore spins in `os.sched_yield()` for the whole generation. On a vLLM
   without `wait_for_message()` the part reports "not needed": EngineCore there reads replies through
   `acquire_read()`, which part 2 covers. Only if part 2 is in place.
6. CUDA host waits: the bundled `gb10_cudawait.c` is built into `vllm/gb10_cudawait.so` and listed in
   `/etc/ld.so.preload`. It interposes the CUDA runtime's `cudaStreamSynchronize` and `cudaEventSynchronize`. If the
   GPU is still busy, the GPU is asked to write a sequence number into a host-mapped word once the awaited work is
   done (`cuStreamWriteValue32`; for an event, on a private per-thread stream that waits for it), and the thread
   parks on that word with `LDXR` + WFET; the GPU's store wakes it. Every park is bounded at 1 ms with a re-query in
   between, the return value always comes from `cudaStreamQuery` / `cudaEventQuery` (errors surface as from the
   stock call), and a wait whose write cannot be set up runs the stock call. Allocating the word page and the
   per-thread stream switches the thread to relaxed capture mode, so it cannot invalidate another thread's graph
   capture. The mod self-tests the library before listing it. With a GPU visible, the test checks four things:
   the results are correct; every wait that had to block parked and none fell back; the median wait is within
   25 µs of CUDA's own spin; and a synchronize inside a stream capture fails as the stock call does. A preloaded
   library that fails the test on a later run is taken out of `/etc/ld.so.preload` again.
   `/etc/ld.so.preload` puts the library into every process of the container, including `docker exec` shells,
   pip and profilers. That covers every executor (TP=1 inside EngineCore, forked or spawned workers) without
   touching vLLM's Python. It has no constructor, so a process that never calls these two functions only maps it.
   Set `VLLM_CUDA_WAIT_WFE=0` to pass both calls through, e.g. under cuda-gdb or Nsight. Not covered:
   `cudaDeviceSynchronize`, blocking `cudaMemcpy`, and the driver API's own synchronize calls. None of them showed up
   in steady-state profiles. If the GPU's store ever stopped waking the park, Linux's event stream would still end
   each WFET. With the monitor deliberately left unarmed, the median wait was 13 µs slower instead of 3 µs (about
   100 µs of GPU work). The alternative, `CU_CTX_SCHED_BLOCKING_SYNC`, sleeps on the driver's interrupt and cost
   6.5 % single-stream decode here (47.3 against 50.6 tok/s). This part measured 50.5 (see below).

Each part applies completely or is skipped with a message, leaving the existing file unchanged. The mod is
idempotent, keeps the original files as `*.stock`, test-builds the patched proxy, and self-tests the rebuilt
extension before installing it. It does nothing on hosts without FEAT_WFxT. `WFE_WAITS_STRICT=1` makes it exit 1 if
any part was skipped.

**Use b12x RoCE for the tensor-parallel collectives.** No part of the mod can park NCCL's proxy thread. With
`VLLM_ENABLE_ROCE_ALLREDUCE=1` the all-reduce / all-gather of the TP group go through b12x RoCE, whose proxy part 1
parks; set `VLLM_ROCE_ALLREDUCE_MAX_SIZE` / `VLLM_ROCE_ALLGATHER_MAX_SIZE` above the largest prefill chunk (we use
`32MB` / `64MB` for `--max-num-batched-tokens 4096` at hidden size 2560: 4096 x 2560 x 2 bytes = 21 MB), otherwise the
large prefill collectives fall back to NCCL and its proxy polls while they run. The mod prints a note when the
variable is not set in its own environment; a recipe's `env:` is exported only at launch, so the note also appears when
the recipe sets it.

`spinloop()` parks only if the watched flags fit in one aligned 64-bit word; otherwise it polls with `yield`. The
reply queues of part 5 have one reader (2-byte slots), and on DGX Spark every node runs one worker, so the broadcast
queue has one local reader too: all waits qualify. A single node with three or more local workers would have some
slots straddle a word and poll there.

## Opt-outs at runtime

| Variable | Effect |
| --- | --- |
| `B12X_ROCE_WFE=0` | RoCE proxy spins again |
| `VLLM_SPINLOOP_WFE=0` | `spinloop` uses its stock `yield` loop |
| `VLLM_USE_SPINLOOP_EXT=0` | stock Python wait in `shm_broadcast` |
| `VLLM_REPLY_WAIT_WFE=0` | part 5 off: EngineCore's reply wait yields again |
| `VLLM_CUDA_WAIT_WFE=0` | part 6 passes CUDA's waits straight through (CUDA's own spin) |
| `B12X_ROCE_DEBUG=1` | the proxy prints which wait it uses |

While requests are being served, `top` keeps showing these threads at ~100%: WFET does not deschedule the task. The
difference is at the wall. On an idle server the proxy's nap takes over, as it does without the mod: in a settled
120 s idle window with this mod applied, the mid-window sample's hottest thread in the lane container's process tree
was at 3.0% on the head and 3.2% on the worker, and wall power was 47.45 / 47.34 W against stock's 47.78 / 47.67 W.

## Measured (2× DGX Spark, TP=2, GLM-5.3-Flash W4A16, `spark-vllm-b12x:nightly-20260927`)

CPU uncapped, GPU locked at 1800 MHz, wall power at the plugs, means of two repeats in mirrored order; tool-eval-bench
hardmode (28 scenarios, `--parallel 3`) plus single-stream decode.

| | stock | proxy only | proxy + spinloop (tested runtime patches) |
| --- | ---: | ---: | ---: |
| Head / worker power, benchmark | 120.2 / 101.1 W | 111.7 / 93.8 W | **96.6 / 93.9 W** |
| Head peak temperature | 82 °C | 81.5 °C | **65.5 °C** |
| Energy per output token, benchmark / decode | 5.34 / 9.00 J | 5.28 / 8.82 J | **4.87 / 7.87 J** |

Greedy single-stream decode, stock against the full patch, alternated A Y A Y A Y with a restart per arm: −0.9%, +0.3%,
+0.8%. That small, noisy test did not resolve a consistent slowdown; the same prompt repeated within one arm varies by
2.2%. Proxy and queue errors in the container logs: 0 in every arm. Tested on GB10 only.

These numbers come from images with the same patched files installed directly; the mod itself was then checked by applying it to `spark-vllm-b12x:nightly-20260927` (by digest) with `run.sh` in a `docker build` on a GB10 node. All four parts applied; a second pass with `WFE_WAITS_STRICT=1` reported every part already applied and self-tested; the `.stock` backups are present; `VLLM_USE_SPINLOOP_EXT` defaults to 1 and the extension selects WFET; the patched proxy builds with b12x's own compile command. CPU-only smoke tests in that image: wake latency after another process's store p50 0.77–0.93 µs (stock `yield` loop 0.38–0.43 µs), timeouts, callback exceptions and GIL release all fine; vLLM `MessageQueue` ping-pong, 20,000 round trips, every message verified, both with the new default and with `VLLM_USE_SPINLOOP_EXT=0`. Both were later exercised by v2: `run-recipe.sh` -> `launch-cluster.sh --apply-mod` on two nodes, on `spark-vllm-b12x:nightly-20261102`, whose b12x is FlashInfer's (`flashinfer/experimental/b12x`); see part 6's measurements below.

Those runs predate the idle nap described above. After it, the mod was measured again on the same two nodes with the
production clock caps on (CPU 3.0 GHz, GPU 1800 MHz), stock image against the mod's image, one lane start and one
repeat per arm: four greedy 512-token replies one at a time gave 29.38 against 29.05 tok/s mean decode (−1.1%, not
resolved by one repeat) at 98.5 / 89.1 against 86.4 / 84.5 W and 62.4 / 57.8 against 52.7 / 51.7 °C peak; the first
request after a 120 s idle window took 0.198 against 0.206 s to its first token. The full-benchmark numbers in the
table were not repeated after the nap.

Stock ran first, then the mod. These single-run power, temperature and first-token differences are descriptive, not
demonstrated savings, equivalence or latency effects; repeatability and thermal/order effects remain uncharacterized.
Both proxy and queue waits changed, so this comparison does not isolate the proxy.

Part 6 was measured on `spark-vllm-b12x:nightly-20261102`, 2× DGX Spark, TP=2 on b12x RoCE, both caps on, one boot per
arm: greedy single-stream decode (1000 tokens, 3 repeats) 50.5 tok/s against 50.6 with CUDA's own spin and 47.3 with
`BLOCKING_SYNC`; 3 parallel 98.2 / 92.4 / 92.9 tok/s. The non-head worker's main thread had 7.5 % of its samples in
libcuda (32-37 % plus a third in the kernel with spin or `BLOCKING_SYNC`); the head's output-copy thread, which does
the waiting, ran at 0.11 Gcyc/s, 90 % of it parked. Standalone (sleep kernel, then synchronize) the parked wait returned
2-4 µs later than CUDA's spin.

The mod v2 was also applied the way a recipe applies it: `mods:` in a `run-recipe.sh` recipe, so
`launch-cluster.sh --apply-mod` on both nodes of a TP=2 cluster (`spark-vllm-b12x@sha256:19ab778d...`). All six parts
applied on both nodes and the GPU self-test parked 99 of 99 blocking waits. Through that service, tool-eval-bench (101
scenarios, `--parallel 3`, both production caps) scored 90, against 91 for the same engine configuration started by
hand.

The full mod v2 ran tool-eval-bench on nvidia/Qwen3.8-Flash-Next-FP4-Local: 101 scenarios, `--parallel 3`, one run
per cap state, wall power at the plugs, the same two nodes, TP=2 on b12x RoCE. Energy per 1000 output tokens was
0.64 / 0.48 / 0.46 Wh against stock's 0.76 / 0.62 / 0.55 (no caps / GPU at 1800 MHz / both production caps). Time at
equal output tokens was 0.89 / 0.92 / 0.90 of stock's, all of it from the RoCE transport: 1.00 against stock on b12x
RoCE. The head's hottest thermal zone peaked at 79.1 / 62.4 / 60.1 °C against 93.7 / 88.4 / 67.5 °C. Scores were
92 / 89 / 91 against 93 / 89 / 91.

Related: local-inference-lab/vllm#800, vllm-project/vllm#52916, flashinfer-ai/flashinfer#9352.
