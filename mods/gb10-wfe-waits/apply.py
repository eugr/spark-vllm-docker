"""gb10-wfe-waits: park busy-waiting host threads in WFET instead of spinning (aarch64 FEAT_WFxT).

Applied inside every container (head and workers) before the engine starts. Six independent parts; each one
either applies completely, is already applied, or is skipped with a reason and leaves the existing file unchanged:

  1. b12x RoCE proxy (`b12x/comm/roce/_roce_proxy.c`, standalone b12x or FlashInfer's experimental b12x): the idle
     doorbell wait arms the exclusive monitor (LDXR) and parks in WFET instead of spinning, and after a long idle
     stretch it naps between polls exactly as the stock loop does. b12x compiles the proxy from this source at
     runtime (cache keyed by source hash), so only the source changes.
  2. vLLM `spinloop` extension: rebuilt from the bundled spinloop.cpp, which adds an aarch64 branch with the same
     monitor + WFET wait for the shared-memory broadcast queue (EngineCore <-> local workers).
  3. vLLM `shm_broadcast.py`: a reader passes its own read flag to `spinloop()` as well (`rank + 2` instead of
     `rank + 1`); `check()` reads that byte, and the WFET path compares exactly the bytes it is given.
  4. vLLM `envs.py`: `VLLM_USE_SPINLOOP_EXT` defaults to 1 (only if part 2 is in place), so the queue uses it.
  5. vLLM `shm_broadcast.py`, `MessageQueue.wait_for_message()`: a local reader first waits in `spinloop()` on the
     current slot's written / read flags (only if part 2 is in place). Newer vLLM gathers worker replies in
     `_gather_responses()` through `ready()` + `wait_for_message()`, which never reaches `spinloop()`, so the
     EngineCore spun in `os.sched_yield()` for the whole generation. Not needed (and not applied) on a vLLM without
     `wait_for_message()`: there EngineCore reads replies through `acquire_read()`, which part 2 already covers.
  6. CUDA host waits: builds the bundled gb10_cudawait.c into `vllm/gb10_cudawait.so` and lists it in
     /etc/ld.so.preload. It interposes `cudaStreamSynchronize` / `cudaEventSynchronize`: when the GPU is still busy it
     has the GPU write a host-mapped word after the awaited work (`cuStreamWriteValue32`) and parks the thread on
     that word in WFET. CUDA's default (`AUTO`) spins in libcuda on any GB10 worker; `BLOCKING_SYNC` sleeps on an
     interrupt and costs ~6.5 % single-stream decode. Processes that never wait on CUDA only map the library.

Runtime opt-outs: B12X_ROCE_WFE=0 (proxy spins again), VLLM_SPINLOOP_WFE=0 (spinloop yields again),
VLLM_USE_SPINLOOP_EXT=0 (stock Python wait), VLLM_REPLY_WAIT_WFE=0 (part 5 off),
VLLM_CUDA_WAIT_WFE=0 (part 6 passes CUDA's waits through). B12X_ROCE_DEBUG=1 prints the proxy's wait mode.
Parts 1-5 park host threads; NCCL's own proxy thread is not touched and polls its completion queue for as long as an
NCCL operation runs. Route the tensor-parallel collectives through b12x RoCE instead (VLLM_ENABLE_ROCE_ALLREDUCE=1, with
VLLM_ROCE_ALLREDUCE_MAX_SIZE / VLLM_ROCE_ALLGATHER_MAX_SIZE large enough for the largest prefill chunk) so that part 1
covers them; see README.md.
WFE_WAITS_STRICT=1 makes the mod exit 1 if any part had to be skipped.
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

TAG = "[gb10-wfe-waits]"
ROOT = Path(sys.argv[1])
MOD = Path(sys.argv[2])
STRICT = os.environ.get("WFE_WAITS_STRICT") == "1"
skipped: list[str] = []


def log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


class Fatal(Exception):
    """A state the mod cannot leave behind: always exits non-zero, regardless of WFE_WAITS_STRICT."""


def skip(part: str, why: str) -> None:
    log(f"{part}: SKIPPED, unchanged - {why}")
    skipped.append(part)


def first_tool(*names: str | None) -> str | None:
    for n in names:
        if n and shutil.which(n):
            return n
    return None


def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    """Bounded subprocess; raises OSError/TimeoutExpired, callers turn both into a skipped part."""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _atomic_write(dest: Path, data: bytes, mode_from: Path) -> None:
    """Write data to a staging file beside dest, fsync it, copy the mode, then os.replace() it into place."""
    tmp = dest.with_name(f".{dest.name}.wfe-{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        shutil.copymode(mode_from, tmp)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def install(dest: Path, data: bytes) -> None:
    """Publish a complete .stock backup once (never a partial one), then replace dest atomically."""
    backup = dest.with_name(dest.name + ".stock")
    if not backup.exists():
        _atomic_write(backup, dest.read_bytes(), dest)
    _atomic_write(dest, data, dest)


def has_wfxt() -> bool:
    try:
        libc = ctypes.CDLL(None)
        libc.getauxval.restype = ctypes.c_ulong
        return bool(libc.getauxval(26) & (1 << 31))  # AT_HWCAP2, HWCAP2_WFXT
    except Exception:
        return False


def sub_once(text: str, pattern: str, repl, what: str) -> str:
    rx = re.compile(pattern, re.M)
    hits = rx.findall(text)
    if len(hits) != 1:
        raise LookupError(f"anchor '{what}' found {len(hits)} times, expected 1")
    return rx.sub(repl, text, count=1)


# ---------------------------------------------------------------- 1. RoCE proxy
PROXY_HELPERS = r"""// gb10-wfe-waits: idle doorbell wait.  On aarch64 cores with FEAT_WFxT the proxy
// parks in WFET with the exclusive monitor armed on ctrl[0]'s cache line instead
// of spinning; the GPU's store of the next sequence clears the monitor and wakes
// the core.  The absolute 1 ms deadline bounds every park so the running flag
// and the CQ drain stay serviced.  B12X_ROCE_WFE=0 restores the spin.
#if defined(__aarch64__)
// After this many parks without a doorbell the proxy naps between polls instead,
// exactly as the unpatched loop does, so a long idle stretch leaves the core to
// the kernel's idle states: 8192 nominal 1 ms park budgets, about 8.2 s total,
// excluding loop work and scheduling delays.
#define ROCE_WFE_IDLE_PARKS 8192
static inline uint64_t roce_cntvct(void) {
@@uint64_t t;
@@__asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t)::"memory");
@@return t;
}
static inline uint64_t roce_cntfrq(void) {
@@uint64_t f;
@@__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
@@return f;
}
// Same sequence as Linux __cmpwait_case_32, with WFET bounded by an absolute CNTVCT deadline.
static inline void roce_wait_change(volatile uint32_t* p, uint32_t old, uint64_t deadline) {
@@uint32_t tmp;
@@__asm__ volatile("mov x9, %[dl]\n\t"
@@@@"sevl\n\t"
@@@@"wfe\n\t"
@@@@"ldxr %w[tmp], %[v]\n\t"
@@@@"eor %w[tmp], %w[tmp], %w[old]\n\t"
@@@@"cbnz %w[tmp], 1f\n\t"
@@@@".inst 0xd5031009\n"  // wfet x9
@@@@"1:"
@@@@: [tmp] "=&r"(tmp), [v] "+Q"(*p)
@@@@: [old] "r"(old), [dl] "r"(deadline)
@@@@: "x9", "memory");
}
static int roce_use_wfe(void) {
@@const char* e = getenv("B12X_ROCE_WFE");
@@if (e != NULL && e[0] == '0') {
@@@@return 0;
@@}
@@return (getauxval(AT_HWCAP2) & HWCAP2_WFXT) != 0;
}
#endif

"""
PROXY_INCLUDES = """#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_WFXT
#define HWCAP2_WFXT (1UL << 31)
#endif
#endif
"""


def patch_proxy_text(text: str) -> str:
    m = re.search(r"^([ \t]+)const struct timespec nap = \{0, 20000\};\n", text, re.M)
    if not m:
        raise LookupError("anchor 'nap' not found")
    u = m.group(1)  # one indent level of this file (4 spaces in b12x, 2 in FlashInfer)
    text = sub_once(text, r"^#include <time\.h>\n", lambda mm: mm.group(0) + PROXY_INCLUDES, "#include <time.h>")
    text = sub_once(text, r"^static void\s*\*\s*proxy_main\(void\s*\*\s*arg\)\s*\{\n",
                    lambda mm: PROXY_HELPERS.replace("@@", u) + mm.group(0), "proxy_main")
    setup = (f"{u}const struct timespec nap = {{0, 20000}};\n"
             "#if defined(__aarch64__)\n"
             f"{u}const int use_wfe = roce_use_wfe();\n"
             f"{u}const uint64_t wfe_slice = roce_cntfrq() / 1000;  // bounded park: 1 ms\n"
             f"{u}if (getenv(\"B12X_ROCE_DEBUG\") != NULL) {{\n"
             f"{u}{u}fprintf(stderr, \"[b12x roce proxy] doorbell wait: %s\\n\", use_wfe ? \"WFET\" : \"spin\");\n"
             f"{u}}}\n"
             "#else\n"
             f"{u}const int use_wfe = 0;\n"
             "#endif\n"
             f"{u}// A parked iteration lasts until the next store to the line, an event-stream\n"
             f"{u}// event (~100-130 us on GB10) or the 1 ms deadline; drain the CQs every 8\n"
             f"{u}// parked iterations instead of every 64 spins.\n"
             f"{u}const uint64_t drain_mask = use_wfe ? 7 : 63;\n")
    text = sub_once(text, r"^[ \t]+const struct timespec nap = \{0, 20000\};\n", lambda mm: setup, "nap")
    text = sub_once(text, r"^([ \t]+)if \(idle % 64 == 0\) \{\n",
                    lambda mm: f"{mm.group(1)}if ((idle & drain_mask) == 0) {{\n", "idle % 64")

    def wfe_block(mm):
        i = mm.group(1)
        return ("#if defined(__aarch64__)\n"
                f"{i}if (use_wfe) {{\n"
                f"{i}{u}if (idle > ROCE_WFE_IDLE_PARKS) {{\n"
                f"{i}{u}{u}nanosleep(&nap, NULL);  // a long idle stretch naps, as the unpatched loop does\n"
                f"{i}{u}}} else {{\n"
                f"{i}{u}{u}roce_wait_change(&ctrl[0], seq, roce_cntvct() + wfe_slice);\n"
                f"{i}{u}}}\n"
                f"{i}{u}continue;\n"
                f"{i}}}\n"
                "#endif\n" + mm.group(0))
    return sub_once(text, r"^([ \t]+)if \(idle >= ROCE_IDLE_SPINS\) \{\n", wfe_block, "ROCE_IDLE_SPINS")


def proxy_part() -> None:
    cands = [ROOT / "b12x/comm/roce/_roce_proxy.c", ROOT / "flashinfer/experimental/b12x/comm/roce/_roce_proxy.c"]
    files, seen = [], set()
    for c in cands:
        if c.is_file() and c.resolve() not in seen:
            seen.add(c.resolve())
            files.append(c)
    if not files:
        skip("roce-proxy", "no b12x/comm/roce/_roce_proxy.c (image without b12x RoCE all-reduce)")
        return
    cc = first_tool(os.environ.get("CC"), "gcc", "cc", "clang")
    for f in files:
        text = f.read_text()
        if "ROCE_WFE_IDLE_PARKS" in text:
            log(f"roce-proxy: already applied ({f})")
            continue
        if "roce_wait_change" in text:
            # an older gb10-wfe-waits parked without the idle nap: re-patch the stock source it kept
            backup = f.with_name(f.name + ".stock")
            if not backup.is_file():
                skip("roce-proxy", f"{f}: patched by an older gb10-wfe-waits, no {backup.name} to re-patch from")
                continue
            log(f"roce-proxy: re-patching {f} from {backup.name} (the older patch parked without the idle nap)")
            text = backup.read_text()
        try:
            new = patch_proxy_text(text)
        except LookupError as e:
            skip("roce-proxy", f"{f}: {e}")
            continue
        if not cc:
            # a changed source changes b12x's build-cache key; without a compiler that would break startup
            skip("roce-proxy", f"{f}: no C compiler to test-build the patched source")
            continue
        try:
            with tempfile.TemporaryDirectory() as td:  # same command b12x uses at runtime
                src = Path(td) / "_roce_proxy.c"
                src.write_text(new)
                r = run([cc, "-O2", "-std=gnu11", "-shared", "-fPIC", "-o", str(Path(td) / "p.so"),
                         str(src), "-libverbs", "-lpthread"], timeout=300)
            if r.returncode != 0:
                skip("roce-proxy", f"{f}: patched source does not compile: {r.stderr.strip()[:300]}")
                continue
            install(f, new.encode())
        except (OSError, subprocess.TimeoutExpired) as e:
            skip("roce-proxy", f"{f}: {e!r}")
            continue
        log(f"roce-proxy: applied ({f})")


# ---------------------------------------------------------------- 2. spinloop extension
SELFTEST = """
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("vllm.spinloop", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
v = memoryview(bytearray(64))
if m.spinloop(v[0:2], lambda: True, timeout=0.1) is not True:
    sys.exit("ready callback did not return True")
t = time.perf_counter()
r = m.spinloop(v[0:2], lambda: False, timeout=0.05)
dt = time.perf_counter() - t
if r is not False or not 0.04 < dt < 1.0:
    sys.exit(f"timeout path returned {r!r} after {dt:.3f} s")
"""


def selftest(path: Path) -> str | None:
    """Load the extension in a fresh interpreter and exercise it; None on success, else the reason."""
    try:
        r = run([sys.executable, "-c", SELFTEST, str(path)], timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return repr(e)
    if r.returncode != 0:
        # never empty: an import-time SIGSEGV/SIGILL exits with a negative code and no output
        return f"self-test exit code {r.returncode}: {(r.stderr or r.stdout).strip()[-300:] or '(no output)'}"
    if "aarch64 wait: WFET" not in r.stderr:
        return f"extension did not select WFET: {r.stderr.strip()[-200:]}"
    return None


def spinloop_part() -> bool:
    targets = sorted((ROOT / "vllm").glob("spinloop*.so"))
    if not targets:
        skip("spinloop", "vllm/spinloop*.so not found (this vLLM has no spinloop extension)")
        return False
    target = targets[0]
    if b"aarch64 wait: %s" in target.read_bytes():
        why = selftest(target)
        if why is not None:
            # a broken extension is installed and may already be enabled by default: refuse to start
            raise Fatal(f"spinloop: installed {target} carries the patch marker but fails its self-test: {why}; "
                        f"restore {target.name}.stock or recreate the container")
        log(f"spinloop: already applied and self-tested ({target})")
        return True
    cxx = first_tool(os.environ.get("CXX"), "g++", "c++", "clang++")
    inc = Path(sysconfig.get_paths()["include"])
    if not cxx or not (inc / "Python.h").is_file():
        skip("spinloop", f"needs a C++ compiler and Python headers (compiler={cxx}, {inc}/Python.h present="
                         f"{(inc / 'Python.h').is_file()})")
        return False
    try:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / target.name
            cmd = [cxx, "-O2", "-fPIC", "-shared", f"-I{inc}", "-o", str(out), str(MOD / "spinloop.cpp")]
            if ".abi3." in target.name:
                cmd.insert(4, "-DPy_LIMITED_API=0x030B0000")
            r = run(cmd, timeout=300)
            if r.returncode != 0:
                skip("spinloop", f"build failed: {r.stderr.strip()[:300]}")
                return False
            why = selftest(out)
            if why is not None:
                skip("spinloop", f"self-test of the new build failed: {why}")
                return False
            install(target, out.read_bytes())
    except (OSError, subprocess.TimeoutExpired) as e:
        skip("spinloop", repr(e))
        return False
    why = selftest(target)  # the installed file, not just the staged one
    if why is not None:
        try:
            install(target, target.with_name(target.name + ".stock").read_bytes())
        except OSError as e:
            raise Fatal(f"spinloop: installed extension failed its self-test ({why}) and restoring "
                        f"{target.name}.stock failed: {e!r}") from e
        skip("spinloop", f"installed extension failed its self-test, stock restored: {why}")
        return False
    log(f"spinloop: applied and self-tested ({target})")
    return True


# ---------------------------------------------------------------- 3. shm_broadcast reader slice
def slice_part() -> None:
    f = ROOT / "vllm/distributed/device_communicators/shm_broadcast.py"
    if not f.is_file():
        skip("shm-slice", f"{f} not found")
        return
    text = f.read_text()
    if "metadata_buffer[0 : self.local_reader_rank + 2]" in text:
        log("shm-slice: already applied")
        return
    try:
        new = sub_once(text, r"metadata_buffer\[0 : self\.local_reader_rank \+ 1\],",
                       lambda mm: "metadata_buffer[0 : self.local_reader_rank + 2],", "reader spinloop slice")
    except LookupError as e:
        skip("shm-slice", f"{e} (the WFET wait still works; a rare race can then wait up to its 1 ms deadline)")
        return
    try:
        install(f, new.encode())
    except OSError as e:
        skip("shm-slice", repr(e))
        return
    log("shm-slice: applied")


# ---------------------------------------------------------------- 4. VLLM_USE_SPINLOOP_EXT default
def env_default_part() -> None:
    f = ROOT / "vllm/envs.py"
    text = f.read_text() if f.is_file() else ""
    if re.search(r'os\.getenv\("VLLM_USE_SPINLOOP_EXT",\s*"1"\)', text):
        log("spinloop-default: already applied")
        return
    try:
        new = sub_once(text, r'os\.getenv\("VLLM_USE_SPINLOOP_EXT",\s*"0"\)',
                       lambda mm: 'os.getenv("VLLM_USE_SPINLOOP_EXT", "1")', "VLLM_USE_SPINLOOP_EXT default")
    except LookupError as e:
        skip("spinloop-default", f"{e}; set VLLM_USE_SPINLOOP_EXT=1 in the container environment instead")
        return
    try:
        install(f, new.encode())
    except OSError as e:
        skip("spinloop-default", f"{e!r}; set VLLM_USE_SPINLOOP_EXT=1 in the container environment instead")
        return
    log("spinloop-default: applied (VLLM_USE_SPINLOOP_EXT now defaults to 1; set it to 0 to opt out)")


# ---------------------------------------------------------------- 5. EngineCore reply wait
REPLY_WAIT_STOCK = """        if self._is_local_reader:
            self._spin_condition.wait(timeout_ms=timeout_ms)
        elif self._is_remote_reader:
            self.remote_socket.poll(timeout=timeout_ms)"""
REPLY_WAIT_CONST_ANCHOR = "SPINLOOP_TIMEOUT_SECONDS = 0.1\n"
REPLY_WAIT_CONST = REPLY_WAIT_CONST_ANCHOR + """# gb10-wfe-waits: a local reader's wait_for_message() first waits in spinloop() (VLLM_REPLY_WAIT_WFE=0: stock wait)
REPLY_WAIT_WFE = SPINLOOP_EXT_ENABLED and os.environ.get("VLLM_REPLY_WAIT_WFE", "1") != "0"
"""
REPLY_WAIT_NEW = """        if self._is_local_reader:
            # gb10-wfe-waits: wait on the slot's flags in spinloop() (WFET) before the SpinCondition fallback.
            if REPLY_WAIT_WFE:
                started = time.monotonic()
                park_s = SPINLOOP_TIMEOUT_SECONDS
                if timeout_ms is not None:
                    park_s = min(park_s, max(timeout_ms, 1) / 1000)
                with self.buffer.get_metadata(self.current_idx) as metadata_buffer:

                    def check():
                        memory_fence()
                        return bool(metadata_buffer[0]) and not bool(
                            metadata_buffer[self.local_reader_rank + 1]
                        )

                    if not check():
                        spinloop(metadata_buffer[0 : self.local_reader_rank + 2], check, timeout=park_s)
                    ready_now = check()
                if self.shutting_down:
                    raise RuntimeError("cancelled")
                if ready_now:
                    return
                if timeout_ms is not None:
                    timeout_ms -= int((time.monotonic() - started) * 1000)
                    if timeout_ms <= 0:
                        return  # callers re-check ready() and their own deadline
            self._spin_condition.wait(timeout_ms=timeout_ms)
        elif self._is_remote_reader:
            self.remote_socket.poll(timeout=timeout_ms)"""


def reply_wait_part() -> None:
    f = ROOT / "vllm/distributed/device_communicators/shm_broadcast.py"
    text = f.read_text() if f.is_file() else ""
    if "VLLM_REPLY_WAIT_WFE" in text:
        log("reply-wait: already applied")
        return
    if "def wait_for_message(" not in text:
        log("reply-wait: not needed (this vLLM reads worker replies through acquire_read)")
        return
    missing = [n.strip() for n in ("SPINLOOP_EXT_ENABLED", "def memory_fence", "\nimport os\n", "\nimport time\n")
               if n not in text]
    if text.count(REPLY_WAIT_CONST_ANCHOR) != 1:
        missing.append("SPINLOOP_TIMEOUT_SECONDS = 0.1")
    if text.count(REPLY_WAIT_STOCK) != 1 or missing:
        skip("reply-wait", f"wait_for_message() is not the expected shape (anchor x{text.count(REPLY_WAIT_STOCK)}, "
                           f"missing {missing}); EngineCore keeps its sched_yield wait")
        return
    try:
        new = text.replace(REPLY_WAIT_CONST_ANCHOR, REPLY_WAIT_CONST).replace(REPLY_WAIT_STOCK, REPLY_WAIT_NEW)
        install(f, new.encode())
    except OSError as e:
        skip("reply-wait", repr(e))
        return
    log("reply-wait: applied (VLLM_REPLY_WAIT_WFE=0 to opt out)")


# ---------------------------------------------------------------- 6. CUDA host waits
CUDAWAIT_MARK = b"cuda-wait pid %d: cudaStreamSynchronize / cudaEventSynchronize park in WFET"
PRELOAD = Path(os.environ.get("WFE_WAITS_LD_PRELOAD_FILE", "/etc/ld.so.preload"))
CUDAWAIT_SELFTEST = r"""
import ctypes, re, sys, time
lib = ctypes.CDLL(sys.argv[1])
assert lib.cudaStreamSynchronize and lib.cudaEventSynchronize
try:
    import torch
    gpu = torch.cuda.is_available()
except Exception:
    gpu = False
if not gpu:
    print("cuda-wait self-test: no GPU visible, load test only", file=sys.stderr)
    sys.exit(0)
s = torch.cuda.current_stream()
x = torch.arange(1 << 20, device="cuda", dtype=torch.int64)
for i in range(20):  # results after both waits, stream and event
    torch.cuda._sleep(2_000_000)
    y = (x * 2).sum()
    if i % 2:
        s.synchronize()
    else:
        e = torch.cuda.Event()
        e.record()
        e.synchronize()
    c = y.to("cpu", non_blocking=True)
    s.synchronize()
    assert c.item() == (1 << 20) * ((1 << 20) - 1), c.item()
# The GPU's store must wake the park: same short kernel, the runtime's own entry point (CUDA's spin) against the
# interposed one. Without that wake-up a park ends on the event stream or the 1 ms deadline instead.
path = next(l.split()[-1] for l in open("/proc/self/maps") if re.search(r"/libcudart\.so[.0-9]*$", l.strip()))
stock = ctypes.CDLL(path).cudaStreamSynchronize
stock.argtypes, stock.restype = [ctypes.c_void_p], ctypes.c_int
h = s.cuda_stream


def p50(fn, n=60):
    t = []
    for _ in range(n):
        torch.cuda._sleep(200_000)
        t0 = time.perf_counter()
        assert fn() in (None, 0)
        t.append(time.perf_counter() - t0)
    return sorted(t)[n // 2]


p50(lambda: stock(h), 10)
a, b, a2 = p50(lambda: stock(h)), p50(s.synchronize), p50(lambda: stock(h))
print(f"cuda-wait self-test: p50 wait {b * 1e6:.0f} us parked, {min(a, a2) * 1e6:.0f} us stock", file=sys.stderr)
if b > min(a, a2) + 25e-6:
    sys.exit("parked waits are not woken by the GPU's store")
# Inside a stream capture a synchronize must fail exactly as the stock call does.
raised = None
try:
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        y = x * 3
        try:
            torch.cuda.current_stream().synchronize()
        except RuntimeError as err:
            raised = str(err)
except RuntimeError:
    pass
if not raised or "capturing" not in raised:
    sys.exit(f"synchronize during stream capture: {raised!r}")
assert int((x * 2).sum().item()) == (1 << 20) * ((1 << 20) - 1)
print("cuda-wait self-test: GPU waits ok", file=sys.stderr)
"""


cudawait_tested = "load test only, no GPU visible"


def cudawait_selftest(so: Path) -> str | None:
    """Preload the library into a fresh interpreter. With a GPU visible: results correct, every wait that had to block
    parked on the GPU-written word (none fell back), the GPU's store wakes the park (median wait within 25 us of CUDA's
    own spin), and a synchronize inside a stream capture fails as the stock call does."""
    global cudawait_tested
    env = dict(os.environ, LD_PRELOAD=str(so))
    env.pop("VLLM_CUDA_WAIT_WFE", None)
    try:
        r = subprocess.run([sys.executable, "-c", CUDAWAIT_SELFTEST, str(so)], capture_output=True, text=True,
                           timeout=180, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return repr(e)
    err = r.stderr
    if r.returncode != 0 or "cannot be preloaded" in err:
        return f"self-test exit code {r.returncode}: {err.strip()[-300:] or '(no output)'}"
    if "GPU waits ok" in err:
        m = re.search(r"(\d+) waits, (\d+) had to block: (\d+) parked on a GPU-written word, (\d+) stock", err)
        lat = re.search(r"p50 wait \d+ us parked, \d+ us stock", err)
        if not m or int(m.group(3)) == 0 or int(m.group(3)) != int(m.group(2)) or int(m.group(4)) != 0:
            return f"GPU waits did not all park: {(m.group(0) if m else err.strip()[-200:])}"
        cudawait_tested = f"GPU: {m.group(0)}; {lat.group(0) if lat else ''}"
        return None
    return None if "load test only" in err else f"unexpected self-test output: {err.strip()[-200:]}"


def cudawait_part() -> None:
    so = ROOT / "vllm" / "gb10_cudawait.so"
    entry = str(so)
    listed = PRELOAD.is_file() and entry in PRELOAD.read_text().split()
    if listed and so.is_file() and CUDAWAIT_MARK in so.read_bytes():
        why = cudawait_selftest(so)
        if why is not None:
            # every process in this container preloads it: take it out, CUDA's own waits come back
            try:
                kept = [ln for ln in PRELOAD.read_text().splitlines() if ln.strip() != entry]
                _atomic_write(PRELOAD, "".join(f"{ln}\n" for ln in kept).encode(), PRELOAD)
            except OSError as e:
                raise Fatal(f"cuda-wait: {so} is preloaded, fails its self-test ({why}) and could not be removed from "
                            f"{PRELOAD}: {e!r}") from e
            skip("cuda-wait", f"preloaded library failed its self-test and was removed from {PRELOAD}: {why}")
            return
        log(f"cuda-wait: already applied and self-tested ({so} in {PRELOAD}; {cudawait_tested})")
        return
    cc = first_tool(os.environ.get("CC"), "gcc", "cc", "clang")
    if not cc:
        skip("cuda-wait", "needs a C compiler; CUDA host waits stay stock")
        return
    try:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / so.name
            r = run([cc, "-O2", "-Wall", "-shared", "-fPIC", "-o", str(out), str(MOD / "gb10_cudawait.c"), "-ldl",
                     "-lpthread"], timeout=120)
            if r.returncode != 0:
                skip("cuda-wait", f"build failed: {r.stderr.strip()[:300]}")
                return
            why = cudawait_selftest(out)
            if why is not None:
                skip("cuda-wait", f"self-test failed: {why}")
                return
            _atomic_write(so, out.read_bytes(), out)
        old = PRELOAD.read_text() if PRELOAD.is_file() else ""
        if entry not in old.split():
            if PRELOAD.is_file():
                install(PRELOAD, (old.rstrip("\n") + "\n" if old.strip() else "").encode() + f"{entry}\n".encode())
            else:
                PRELOAD.write_text(f"{entry}\n")
                PRELOAD.chmod(0o644)
    except (OSError, subprocess.TimeoutExpired) as e:
        skip("cuda-wait", repr(e))
        return
    log(f"cuda-wait: applied and self-tested ({so} in {PRELOAD}; {cudawait_tested}; VLLM_CUDA_WAIT_WFE=0 to opt out)")


def main() -> int:
    if platform.machine() != "aarch64":
        log(f"{platform.machine()} host: nothing to do")
        return 0
    if not has_wfxt():
        log("this CPU has no FEAT_WFxT (HWCAP2_WFXT): nothing to do")
        return 0
    proxy_part()
    if spinloop_part():
        slice_part()
        env_default_part()
        reply_wait_part()
    else:
        log("shm-slice, spinloop-default and reply-wait not applied because the spinloop extension is stock")
    cudawait_part()
    if os.environ.get("VLLM_ENABLE_ROCE_ALLREDUCE", "0") != "1":
        log("note: VLLM_ENABLE_ROCE_ALLREDUCE is not 1 in the mod's environment (a recipe's env: is only exported at "
            "launch). If the server runs without it, NCCL carries the tensor-parallel collectives on a multi-node "
            "world and its proxy thread polls for as long as each one runs; no part of this mod parks it")
    if skipped:
        log(f"done with skipped parts: {', '.join(skipped)}")
        return 1 if STRICT else 0
    log("done: all parts applied")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Fatal as e:
        log(f"FATAL: {e}")
        sys.exit(1)
