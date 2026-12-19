// gb10-wfe-waits part 6: host threads wait for the GPU in WFET instead of spinning in libcuda (aarch64 FEAT_WFxT).
//
// Preloaded (/etc/ld.so.preload) and interposes the CUDA runtime's two host waits, cudaStreamSynchronize and
// cudaEventSynchronize. When the awaited work is still running, the GPU is asked to write a sequence number into a
// host-mapped word once it is done (cuStreamWriteValue32 on that stream, or, for an event, on a private per-thread
// stream that waits for the event), and the thread parks on that word: LDXR arms the exclusive monitor, WFET sleeps
// until the GPU's store clears it. CUDA's own waits either spin in libcuda (AUTO / SPIN scheduling: AUTO spins on any
// GB10 worker) or sleep on the driver's interrupt (BLOCKING_SYNC, which cost ~6.5 % single-stream decode in vLLM).
//
// Every park is bounded (1 ms) and the stream / event is re-queried between parks, and the result always comes from
// cudaStreamQuery / cudaEventQuery, so errors surface as they do from the stock call. If the write cannot be set up the
// stock call runs instead. The library has no constructor: a process that never calls these two functions only maps
// it. VLLM_CUDA_WAIT_WFE=0 passes both calls straight through. Not covered: cudaDeviceSynchronize, blocking cudaMemcpy,
// the driver API's own synchronize calls. A process with more than 1024 threads that ever blocked uses the stock wait
// for the later ones; each thread that waited on an event keeps one stream until the process exits.
// Build: gcc -O2 -Wall -shared -fPIC -o gb10_cudawait.so gb10_cudawait.c -ldl -lpthread
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/auxv.h>
#include <unistd.h>

#ifndef HWCAP2_WFXT
#define HWCAP2_WFXT (1UL << 31)
#endif
#define CUDA_ERROR_NOT_READY 600
#define CUDA_ERROR_UNKNOWN 999
#define SLOTS 1024 /* threads per process that can park; later ones use the stock wait */

typedef int cudaError_t;
typedef int CUresult;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef unsigned long long CUdeviceptr;
typedef cudaError_t (*query_fn)(void*);

static cudaError_t (*r_stream_sync)(cudaStream_t), (*r_stream_query)(cudaStream_t);
static cudaError_t (*r_event_sync)(cudaEvent_t), (*r_event_query)(cudaEvent_t);
static cudaError_t (*r_stream_create)(cudaStream_t*, unsigned int);
static cudaError_t (*r_stream_wait_event)(cudaStream_t, cudaEvent_t, unsigned int);
static cudaError_t (*r_capture_mode)(int*);  // cudaThreadExchangeStreamCaptureMode
static CUresult (*d_write_value32)(void*, CUdeviceptr, unsigned int, unsigned int);
static CUresult (*d_host_alloc)(void**, size_t, unsigned int);
static CUresult (*d_host_devptr)(CUdeviceptr*, void*, unsigned int);

static int enabled;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static pthread_mutex_t page_lock = PTHREAD_MUTEX_INITIALIZER;
static int page_tries;
static volatile uint32_t* page;  // host-mapped words, one 64-byte line per thread
static CUdeviceptr page_dev;
static atomic_int next_slot;
static __thread int my_slot = -1;
static __thread uint32_t my_seq;
static __thread cudaStream_t my_stream;  // private stream for event waits
static uint64_t park_ticks;
static atomic_ulong n_calls, n_blocked, n_parked, n_fallback;

static inline uint64_t cntvct(void) {
  uint64_t t;
  __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t)::"memory");
  return t;
}
static inline uint64_t cntfrq(void) {
  uint64_t f;
  __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return f;
}
static inline void wfet(uint64_t deadline) {
  __asm__ volatile("mov x9, %0\n\t.inst 0xd5031009\n" : : "r"(deadline) : "x9", "memory");  // wfet x9
}
// Linux's __cmpwait with a WFET deadline: returns at once if *p != old, else sleeps until a store to *p, an event,
// an interrupt or the deadline.
static inline void wait_change(volatile uint32_t* p, uint32_t old, uint64_t deadline) {
  uint32_t tmp;
  __asm__ volatile("mov x9, %[dl]\n\t"
                   "sevl\n\t"
                   "wfe\n\t"
                   "ldxr %w[tmp], %[v]\n\t"
                   "eor %w[tmp], %w[tmp], %w[old]\n\t"
                   "cbnz %w[tmp], 1f\n\t"
                   ".inst 0xd5031009\n"  // wfet x9
                   "1:"
                   : [tmp] "=&r"(tmp), [v] "+Q"(*p)
                   : [old] "r"(old), [dl] "r"(deadline)
                   : "x9", "memory");
}

static void report(void) {
  fprintf(stderr, "[gb10-wfe-waits] cuda-wait pid %d: %lu waits, %lu had to block: %lu parked on a GPU-written word, "
          "%lu stock\n", getpid(), atomic_load(&n_calls), atomic_load(&n_blocked), atomic_load(&n_parked),
          atomic_load(&n_fallback));
}

static void* real(const char* name) {
  void* f = dlsym(RTLD_NEXT, name);
  // a caller whose libcudart is not in the global scope (loaded RTLD_LOCAL) still resolves to us first
  static const char* const sonames[] = {"libcudart.so.13", "libcudart.so.12", "libcudart.so"};
  for (unsigned i = 0; !f && i < sizeof sonames / sizeof *sonames; i++) {
    void* h = dlopen(sonames[i], RTLD_NOW | RTLD_NOLOAD);
    if (h) f = dlsym(h, name);
  }
  return f;
}

static void init_once(void) {
  r_stream_sync = real("cudaStreamSynchronize");
  r_stream_query = real("cudaStreamQuery");
  r_event_sync = real("cudaEventSynchronize");
  r_event_query = real("cudaEventQuery");
  r_stream_create = real("cudaStreamCreateWithFlags");
  r_stream_wait_event = real("cudaStreamWaitEvent");
  r_capture_mode = real("cudaThreadExchangeStreamCaptureMode");
  void* cu = dlopen("libcuda.so.1", RTLD_NOW);  // the runtime may not have loaded it yet on its first call
  if (cu) {
    d_write_value32 = dlsym(cu, "cuStreamWriteValue32_v2");
    if (!d_write_value32) d_write_value32 = dlsym(cu, "cuStreamWriteValue32");
    d_host_alloc = dlsym(cu, "cuMemHostAlloc");
    d_host_devptr = dlsym(cu, "cuMemHostGetDevicePointer_v2");
  }
  const char* e = getenv("VLLM_CUDA_WAIT_WFE");
  enabled = !(e && e[0] == '0') && (getauxval(AT_HWCAP2) & HWCAP2_WFXT) && r_stream_sync && r_stream_query &&
            r_event_sync && r_event_query && r_stream_create && r_stream_wait_event && r_capture_mode &&
            d_write_value32 && d_host_alloc && d_host_devptr;
  park_ticks = cntfrq() / 1000;
  if (enabled) {
    fprintf(stderr, "[gb10-wfe-waits] cuda-wait pid %d: cudaStreamSynchronize / cudaEventSynchronize park in WFET\n",
            getpid());
    atexit(report);
  } else if (!(e && e[0] == '0')) {
    fprintf(stderr, "[gb10-wfe-waits] cuda-wait pid %d: NOT active, CUDA's own waits (WFxT %d, runtime %d, driver %d)\n",
            getpid(), !!(getauxval(AT_HWCAP2) & HWCAP2_WFXT),
            !!(r_stream_sync && r_stream_query && r_event_sync && r_event_query && r_stream_create &&
               r_stream_wait_event && r_capture_mode),
            !!(d_write_value32 && d_host_alloc && d_host_devptr));
  }
}

// Allocations and stream creation are "potentially unsafe" while another thread captures a CUDA graph in global
// mode; relaxed mode for this thread keeps them from invalidating that capture.
static int relaxed_begin(void) {
  int mode = 2;  // cudaStreamCaptureModeRelaxed
  return r_capture_mode(&mode) == 0 ? mode : -1;
}
static void relaxed_end(int mode) {
  if (mode >= 0) r_capture_mode(&mode);
}

static void page_init(void) {  // on a wait that has to block: a context is current by then; 8 tries per process
  void* p = NULL;
  CUdeviceptr d = 0;
  int mode = relaxed_begin();
  if (d_host_alloc(&p, SLOTS * 64, 0x01 | 0x02) == 0) {  // PORTABLE | DEVICEMAP
    if (d_host_devptr(&d, p, 0) == 0) {
      for (int i = 0; i < SLOTS * 16; i++) ((volatile uint32_t*)p)[i] = 0;
      page_dev = d;
      __atomic_store_n(&page, (volatile uint32_t*)p, __ATOMIC_RELEASE);
    }  // else: keep the (small) allocation, the next try allocates afresh
  }
  relaxed_end(mode);
}

static volatile uint32_t* slot_word(CUdeviceptr* dev) {
  volatile uint32_t* pg = __atomic_load_n(&page, __ATOMIC_ACQUIRE);
  if (!pg) {
    pthread_mutex_lock(&page_lock);
    if (!__atomic_load_n(&page, __ATOMIC_ACQUIRE) && page_tries < 8) {
      page_tries++;
      page_init();
    }
    pthread_mutex_unlock(&page_lock);
    pg = __atomic_load_n(&page, __ATOMIC_ACQUIRE);
    if (!pg) return NULL;
  }
  if (my_slot < 0) {
    int s = atomic_fetch_add(&next_slot, 1);
    if (s >= SLOTS) return NULL;
    my_slot = s;
    my_seq = pg[s * 16];  // continue from what the word holds
  }
  *dev = page_dev + (CUdeviceptr)my_slot * 64;
  return pg + my_slot * 16;
}

static cudaError_t fallback(void) {
  if (atomic_fetch_add_explicit(&n_fallback, 1, memory_order_relaxed) == 0)
    fprintf(stderr, "[gb10-wfe-waits] cuda-wait pid %d: could not ask the GPU for a host write, this wait uses the "
            "stock call\n", getpid());
  return 0;
}

// Park until the GPU has written `seq`, re-querying between bounded parks; the result is always query(arg)'s.
static cudaError_t park(volatile uint32_t* w, uint32_t seq, query_fn query, void* arg) {
  if (atomic_fetch_add_explicit(&n_parked, 1, memory_order_relaxed) == 16383) report();  // once: proof it works
  for (;;) {
    uint32_t v = __atomic_load_n(w, __ATOMIC_ACQUIRE);
    if (v == seq) break;
    wait_change(w, v, cntvct() + park_ticks);
    if (__atomic_load_n(w, __ATOMIC_ACQUIRE) == seq) break;
    cudaError_t r = query(arg);  // an error, or work finished without our write (stream error paths), ends it
    if (r != CUDA_ERROR_NOT_READY) return r;
  }
  // The word is written after all awaited work; never hand NOT_READY to a caller that asked to synchronize.
  for (;;) {
    cudaError_t r = query(arg);
    if (r != CUDA_ERROR_NOT_READY) return r;
    wfet(cntvct() + park_ticks / 1000 + 1);
  }
}

cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  pthread_once(&once, init_once);
  if (!enabled) return r_stream_sync ? r_stream_sync(s) : CUDA_ERROR_UNKNOWN;
  atomic_fetch_add_explicit(&n_calls, 1, memory_order_relaxed);
  cudaError_t r = r_stream_query(s);  // also the stock error for a capturing stream
  if (r != CUDA_ERROR_NOT_READY) return r;
  atomic_fetch_add_explicit(&n_blocked, 1, memory_order_relaxed);
  CUdeviceptr dev;
  volatile uint32_t* w = slot_word(&dev);
  uint32_t seq = ++my_seq;
  if (!w || d_write_value32(s, dev, seq, 0) != 0) return fallback(), r_stream_sync(s);
  return park(w, seq, (query_fn)r_stream_query, s);
}

cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
  pthread_once(&once, init_once);
  if (!enabled) return r_event_sync ? r_event_sync(ev) : CUDA_ERROR_UNKNOWN;
  atomic_fetch_add_explicit(&n_calls, 1, memory_order_relaxed);
  cudaError_t r = r_event_query(ev);
  if (r != CUDA_ERROR_NOT_READY) return r;
  atomic_fetch_add_explicit(&n_blocked, 1, memory_order_relaxed);
  CUdeviceptr dev;
  volatile uint32_t* w = slot_word(&dev);
  uint32_t seq = ++my_seq;
  if (w && !my_stream) {
    int mode = relaxed_begin();
    if (r_stream_create(&my_stream, 0x01) != 0) my_stream = NULL;  // cudaStreamNonBlocking
    relaxed_end(mode);
  }
  if (!w || !my_stream || r_stream_wait_event(my_stream, ev, 0) != 0 || d_write_value32(my_stream, dev, seq, 0) != 0)
    return fallback(), r_event_sync(ev);
  return park(w, seq, (query_fn)r_event_query, ev);
}
