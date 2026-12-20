// Prompt-chunk routed experts for EXL3 MoE at DeepSeek-V4.1 TP2 shapes (gate/up 5120 -> 1152, down 1152 -> 5120).
//
// Why: at a 3,068-row chunk the selected path spends ~25 ms a layer per rank in the routed experts (gate/up mma 12-15 ms,
// down rows 6-8 ms, rot_in 2.1, down_combine 2.0, epilogue 0.9), 24-28 TFLOP/s and 67-108 GB/s of trellis against GB10's
// 92 TFLOP/s fp16 and 239 GB/s. Nsight: 42% issue utilization, 4 (gate/up) and 2 (down) warps a scheduler, barrier and
// fixed-latency stalls, 2.26G instructions for gate/up.
//
// What: each warp decodes its own weight tiles straight into mma B fragments (no shared-memory round trip, no barrier
// for them); the trellis words and the member rows come through cp.async rings; one fp32 chain over K per output.
// gate/up: a program is 64 member rows x (128 gate + 128 up) columns, so SwiGLU, the down input's sign scale and both
// 128-point rotations run in the program (no fp32 Z, no epilogue launch). down: a program is 64 rows x 256 columns with
// the output rotation, svh and the routing weight inside; slot outputs as bf16 Y, summed per row by combine_y.
#include <torch/extension.h>
#include "experts_grouped.cuh"

namespace pfx {
using namespace tf_exl3x;

constexpr float HS = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr int ROWS = 64;                    // member rows a program
constexpr int GU_ELD = 128 + 4;             // floats an epilogue row (gate/up, per mat)
constexpr int DN_ELD = 256 + 4;             // floats an epilogue row (down)

__host__ __device__ constexpr int lda(int kb) { return kb * 16 + 8; }
__host__ __device__ constexpr size_t a_bytes(int s, int na, int kb) { return (size_t)s * na * ROWS * lda(kb) * 2; }
__host__ __device__ constexpr size_t warp_words(int s, int kb, int nw, int k2max) { return (size_t)s * kb * nw * 4 * k2max; }

template <int CB, int K2, int NW, int KB, int S, int NA, int LIVE>
__device__ __forceinline__ void pfx_loop(const uint32_t* __restrict__ T, int NTILES, int KT, int ntw,
                                         const half* __restrict__ X0, const half* __restrict__ X1, int K,
                                         const int* rows_sh, int warp, int lane, half* As, uint32_t* Wr,
                                         float (&acc)[4][2 * NW][4]) {
    // LIVE (16-row tiles with members) is a template argument so each k tile's decode and mma are one basic block:
    // with a runtime bound the per-tile branches kept ptxas from interleaving the next tile's decode with the mma
    constexpr int TW = Fmt<K2>::TW;
    constexpr int LDA = lda(KB);
    constexpr int CPR = KB * 2;               // 16-byte chunks of a staged row
    constexpr int WCH = NW * TW / 4;          // 16-byte chunks of this warp's tiles in one k tile
    const LaneMap<K2> map(lane);
    const int NS = KT / KB;
    const int amat = NA == 2 ? (warp >> 2) : 0;
    const uint32_t* tsrc = T + (size_t)ntw * TW;
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lcol = (lane >> 4) * 8;
    constexpr int nl = LIVE * 16;

    auto load = [&](int st) {
        const int slot = st % S;
        const int kb = st * KB * 16;
        half* as = As + (size_t)slot * NA * ROWS * LDA;
        const int per = nl * CPR;
        for (int c = threadIdx.x; c < NA * per; c += 256) {
            const int m = NA == 2 ? (c >= per) : 0;
            const int rem = c - m * per;
            const int r = rem / CPR, q = rem - (rem / CPR) * CPR;
            const int p = rows_sh[r];
            const half* X = m ? X1 : X0;
            cp_async16(as + ((size_t)m * ROWS + r) * LDA + q * 8, X + (size_t)(p < 0 ? 0 : p) * K + kb + q * 8, p >= 0);
        }
        uint32_t* ws = Wr + (size_t)slot * KB * NW * TW;
        for (int c = lane; c < KB * WCH; c += 32) {
            const int kk = c / WCH, q = c - (c / WCH) * WCH;
            cp_async16(ws + kk * NW * TW + q * 4, tsrc + (size_t)(st * KB + kk) * NTILES * TW + q * 4, true);
        }
    };
#pragma unroll
    for (int st = 0; st < S - 1; ++st) {
        if (st < NS) load(st);
        cp_async_commit();
    }
    for (int st = 0; st < NS; ++st) {
        cp_async_wait<S - 2>();
        __syncthreads();                      // stage st landed for every thread; every warp is done with st - 1
        if (st + S - 1 < NS) load(st + S - 1);
        cp_async_commit();
        const int slot = st % S;
        const half* as = As + ((size_t)slot * NA + amat) * ROWS * LDA;
        const uint32_t* ws = Wr + (size_t)slot * KB * NW * TW;
#pragma unroll
        for (int kk = 0; kk < KB; ++kk) {
            uint32_t b[NW][4];
            m2_decode<CB, K2, NW>(ws + kk * NW * TW, TW, map, lane, b);
#pragma unroll
            for (int i = 0; i < LIVE; ++i) {
                uint32_t a[4];
                ldmatrix_x4(a, as + (size_t)(16 * i + lrow) * LDA + kk * 16 + lcol);
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    const uint32_t bl[2] = {b[j][0], b[j][1]}, bh[2] = {b[j][2], b[j][3]};
                    mma16816(acc[i][2 * j], a, bl);
                    mma16816(acc[i][2 * j + 1], a, bh);
                }
            }
        }
    }
    cp_async_wait<0>();
}

template <int CB, int NW, int KB, int S, int NA, int K2>
__device__ __forceinline__ void pfx_live(int live, const uint32_t* T, int NTILES, int KT, int ntw, const half* X0,
                                         const half* X1, int K, const int* rows_sh, int warp, int lane, half* As,
                                         uint32_t* Wr, float (&acc)[4][2 * NW][4]) {
    switch (live) {
        case 1: pfx_loop<CB, K2, NW, KB, S, NA, 1>(T, NTILES, KT, ntw, X0, X1, K, rows_sh, warp, lane, As, Wr, acc); break;
        case 2: pfx_loop<CB, K2, NW, KB, S, NA, 2>(T, NTILES, KT, ntw, X0, X1, K, rows_sh, warp, lane, As, Wr, acc); break;
        case 3: pfx_loop<CB, K2, NW, KB, S, NA, 3>(T, NTILES, KT, ntw, X0, X1, K, rows_sh, warp, lane, As, Wr, acc); break;
        default: pfx_loop<CB, K2, NW, KB, S, NA, 4>(T, NTILES, KT, ntw, X0, X1, K, rows_sh, warp, lane, As, Wr, acc); break;
    }
}


// The program's member rows: slot indexes p (row * slots + slot) in rows_sh, -1 past the expert's members.
__device__ __forceinline__ int load_rows(const int* __restrict__ members, int u, int mb, int maxm, int slots,
                                         int* rows_sh, int* n_sh) {
    if (threadIdx.x < ROWS) {
        const int m = mb * ROWS + threadIdx.x;
        const int code = m < maxm ? members[(size_t)u * maxm + m] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        while (n < ROWS && rows_sh[n] >= 0) ++n;
        *n_sh = n;
    }
    __syncthreads();
    return *n_sh;
}

template <int CB, int GU_KB, int GU_S, int MINB>
__global__ void __launch_bounds__(256, MINB) gateup_kernel(
    const half* __restrict__ Xg, const half* __restrict__ Xu, const int64_t* __restrict__ TPg,
    const int64_t* __restrict__ TPu, const int* __restrict__ K2g, const int* __restrict__ K2u,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    const int* __restrict__ work, const half* __restrict__ svh_g, int svg_s, const half* __restrict__ svh_u, int svu_s,
    const half* __restrict__ suh_d, int sud_s, half* __restrict__ xd, int K, int N, int maxm, int slots, float limit,
    int k2max) {
    const int cb = blockIdx.x, wi = blockIdx.y;
    const int u = work[2 * wi];
    if (u >= ucount[0]) return;
    const int mb = work[2 * wi + 1];
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ int rows_sh[ROWS];
    __shared__ int n_sh;
    const int nrows = load_rows(members, u, mb, maxm, slots, rows_sh, &n_sh);
    if (nrows == 0) return;
    const int live = (nrows + 15) >> 4;
    const int e = uids[u];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g8 = lane >> 2, t = lane & 3;
    const int mat = warp >> 2;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TPu[e] : TPg[e]);
    const int k2 = K2g[e];
    if (K2u[e] != k2) __trap();               // one rate for gate and up (exllamav3's own invariant)
    const int ntw = cb * 8 + (warp & 3) * 2;
    half* As = reinterpret_cast<half*>(sm);
    uint32_t* Wr = reinterpret_cast<uint32_t*>(sm + a_bytes(GU_S, 2, GU_KB)) + (size_t)warp * warp_words(GU_S, GU_KB, 2, k2max);

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;

    switch (k2) {
#define PFX_CASE(K2_)                                                                                            \
    case K2_:                                                                                                    \
        pfx_live<CB, 2, GU_KB, GU_S, 2, K2_>(live, T, N >> 4, K >> 4, ntw, Xg, Xu, K, rows_sh, warp, lane, As, Wr, acc); \
        break;
        PFX_CASE(4)
        PFX_CASE(6)
        PFX_CASE(8)
        PFX_CASE(10)
#undef PFX_CASE
        default:
            __trap();
    }
    const int n = cb * 128 + 4 * lane;
    float sg[4], su[4], sd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sg[j] = __half2float(svh_g[(size_t)e * svg_s + n + j]);
        su[j] = __half2float(svh_u[(size_t)e * svu_s + n + j]);
        sd[j] = __half2float(suh_d[(size_t)e * sud_s + n + j]);
    }
    float* Es = reinterpret_cast<float*>(sm);  // [2 mats][16 rows][GU_ELD]: one 16-row tile a pass
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= live) break;
        __syncthreads();                      // the rings (first pass) or the last pass's rows are free
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = (warp & 3) * 32 + q * 8 + 2 * t;
            *reinterpret_cast<float2*>(Es + ((size_t)mat * 16 + g8) * GU_ELD + col) = make_float2(acc[i][q][0], acc[i][q][1]);
            *reinterpret_cast<float2*>(Es + ((size_t)mat * 16 + g8 + 8) * GU_ELD + col) = make_float2(acc[i][q][2], acc[i][q][3]);
        }
        __syncthreads();
        for (int rr = warp; rr < 16; rr += 8) {
            const int r = 16 * i + rr;
            if (r >= nrows) break;
            const int p = rows_sh[r];
            const float4 zg = *reinterpret_cast<const float4*>(Es + (size_t)rr * GU_ELD + 4 * lane);
            const float4 zu = *reinterpret_cast<const float4*>(Es + ((size_t)16 + rr) * GU_ELD + 4 * lane);
            float gv[4] = {zg.x, zg.y, zg.z, zg.w}, uv[4] = {zu.x, zu.y, zu.z, zu.w};
            m3_fwht128(gv, lane);
            m3_fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gg = fminf(gv[j] * HS * sg[j], limit);
                const float uu = fminf(fmaxf(uv[j] * HS * su[j], -limit), limit);
                v[j] = gg / (1.f + expf(-gg)) * uu * sd[j];
            }
            m3_fwht128(v, lane);
            half2 o0 = __floats2half2_rn(v[0] * HS, v[1] * HS), o1 = __floats2half2_rn(v[2] * HS, v[3] * HS);
            uint2 o;
            o.x = *reinterpret_cast<uint32_t*>(&o0);
            o.y = *reinterpret_cast<uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = o;
        }
    }
}

template <int CB, int DN_KB, int DN_S, int MINB>
__global__ void __launch_bounds__(256, MINB) down_kernel(
    const half* __restrict__ Xd, const int64_t* __restrict__ TP, const int* __restrict__ K2s,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    const int* __restrict__ work, const half* __restrict__ svh, int sv_s, const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ Y, int K, int N, int maxm, int slots, int k2max) {
    const int cb = blockIdx.x, wi = blockIdx.y;
    const int u = work[2 * wi];
    if (u >= ucount[0]) return;
    const int mb = work[2 * wi + 1];
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ int rows_sh[ROWS];
    __shared__ int n_sh;
    const int nrows = load_rows(members, u, mb, maxm, slots, rows_sh, &n_sh);
    if (nrows == 0) return;
    const int live = (nrows + 15) >> 4;
    const int e = uids[u];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g8 = lane >> 2, t = lane & 3;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(TP[e]);
    const int k2 = K2s[e];
    const int ntw = cb * 16 + warp * 2;
    half* As = reinterpret_cast<half*>(sm);
    uint32_t* Wr = reinterpret_cast<uint32_t*>(sm + a_bytes(DN_S, 1, DN_KB)) + (size_t)warp * warp_words(DN_S, DN_KB, 2, k2max);

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;

    switch (k2) {
#define PFX_CASE(K2_)                                                                                            \
    case K2_:                                                                                                    \
        pfx_live<CB, 2, DN_KB, DN_S, 1, K2_>(live, T, N >> 4, K >> 4, ntw, Xd, Xd, K, rows_sh, warp, lane, As, Wr, acc); \
        break;
        PFX_CASE(4)
        PFX_CASE(6)
        PFX_CASE(8)
        PFX_CASE(10)
#undef PFX_CASE
        default:
            __trap();
    }
    float* Es = reinterpret_cast<float*>(sm);  // [16 rows][DN_ELD]: one 16-row tile a pass
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= live) break;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = warp * 32 + q * 8 + 2 * t;
            *reinterpret_cast<float2*>(Es + (size_t)g8 * DN_ELD + col) = make_float2(acc[i][q][0], acc[i][q][1]);
            *reinterpret_cast<float2*>(Es + (size_t)(g8 + 8) * DN_ELD + col) = make_float2(acc[i][q][2], acc[i][q][3]);
        }
        __syncthreads();
        for (int it = warp; it < 32; it += 8) {
            const int rr = it >> 1, blk = it & 1;
            const int r = 16 * i + rr;
            if (r >= nrows) break;
            const int p = rows_sh[r];
            const float4 z = *reinterpret_cast<const float4*>(Es + (size_t)rr * DN_ELD + blk * 128 + 4 * lane);
            float v[4] = {z.x, z.y, z.z, z.w};
            m3_fwht128(v, lane);
            const int n = cb * 256 + blk * 128 + 4 * lane;
            const float w = wts[p];
            const half2* sv = reinterpret_cast<const half2*>(svh + (size_t)e * sv_s + n);
            const float2 s0 = __half22float2(sv[0]), s1 = __half22float2(sv[1]);
            __nv_bfloat162 y0 = __floats2bfloat162_rn(w * (v[0] * HS * s0.x), w * (v[1] * HS * s0.y));
            __nv_bfloat162 y1 = __floats2bfloat162_rn(w * (v[2] * HS * s1.x), w * (v[3] * HS * s1.y));
            uint2 yy;
            yy.x = *reinterpret_cast<uint32_t*>(&y0);
            yy.y = *reinterpret_cast<uint32_t*>(&y1);
            *reinterpret_cast<uint2*>(Y + (size_t)p * N + n) = yy;
        }
    }
}


// out[r] (bf16) = the sum over slots in order of the routed slots' weighted bf16 outputs Y (fp32 adds), 4 columns a thread
__global__ void combine_bf16_kernel(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ pick,
                                    __nv_bfloat16* __restrict__ out, int D, int slots, int E) {
    const int r = blockIdx.x;
    const int d = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (d >= D) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < slots; ++k) {
        const int e = pick[r * slots + k];
        if (e < 0 || e >= E) continue;
        const uint2 v = *reinterpret_cast<const uint2*>(Y + ((size_t)r * slots + k) * D + d);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        acc[0] += a.x; acc[1] += a.y; acc[2] += b.x; acc[3] += b.y;
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0], acc[1]), o1 = __floats2bfloat162_rn(acc[2], acc[3]);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)r * D + d) = o;
}

template <int KB, int S>
size_t gu_smem(int k2max) {
    const size_t main = a_bytes(S, 2, KB) + 8 * warp_words(S, KB, 2, k2max) * 4;
    const size_t epi = (size_t)2 * 16 * GU_ELD * 4;
    return main > epi ? main : epi;
}
template <int KB, int S>
size_t dn_smem(int k2max) {
    const size_t main = a_bytes(S, 1, KB) + 8 * warp_words(S, KB, 2, k2max) * 4;
    const size_t epi = (size_t)16 * DN_ELD * 4;
    return main > epi ? main : epi;
}

}  // namespace pfx

static int row_stride(const at::Tensor& t) { return (int)t.stride(0); }

template <int KB, int S, int MINB>
static void launch_gu(const at::Tensor& xg, const at::Tensor& xu, const at::Tensor& gp, const at::Tensor& up,
                      const at::Tensor& gk, const at::Tensor& uk, const at::Tensor& uids, const at::Tensor& ucount,
                      const at::Tensor& members, const at::Tensor& work, const at::Tensor& svh_g,
                      const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor& xd, int64_t K, int64_t N,
                      int64_t slots, double limit, int64_t k2max) {
    TORCH_CHECK(K % (16 * KB) == 0, "pfx_gateup K");
    const size_t smem = pfx::gu_smem<KB, S>((int)k2max);
    TORCH_CHECK(smem <= 101376 - 1024, "pfx_gateup shared memory ", smem);
    auto fn = pfx::gateup_kernel<2, KB, S, MINB>;
    static size_t set = 0;
    if (set < smem) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess, "smem attr");
        set = smem;
    }
    const dim3 grid((unsigned)(N / 128), (unsigned)work.size(0));
    fn<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const half*)xg.data_ptr(), (const half*)xu.data_ptr(), gp.data_ptr<int64_t>(), up.data_ptr<int64_t>(),
        gk.data_ptr<int>(), uk.data_ptr<int>(), uids.data_ptr<int>(), ucount.data_ptr<int>(), members.data_ptr<int>(),
        work.data_ptr<int>(), (const half*)svh_g.data_ptr(), row_stride(svh_g), (const half*)svh_u.data_ptr(),
        row_stride(svh_u), (const half*)suh_d.data_ptr(), row_stride(suh_d), (half*)xd.data_ptr(), (int)K, (int)N,
        (int)members.size(1), (int)slots, (float)limit, (int)k2max);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// variants (k tiles a stage, stages, blocks an SM); GB10 at 3,068 rows favored 1 for gate/up, 3 for down
void pfx_gateup(const at::Tensor& xg, const at::Tensor& xu, const at::Tensor& gp, const at::Tensor& up,
                const at::Tensor& gk, const at::Tensor& uk, const at::Tensor& uids, const at::Tensor& ucount,
                const at::Tensor& members, const at::Tensor& work, const at::Tensor& svh_g, const at::Tensor& svh_u,
                const at::Tensor& suh_d, at::Tensor xd, int64_t K, int64_t N, int64_t slots, double limit,
                int64_t k2max, int64_t variant) {
    TORCH_CHECK(N % 128 == 0, "pfx_gateup N");
    TORCH_CHECK(svh_g.stride(1) == 1 && svh_u.stride(1) == 1 && suh_d.stride(1) == 1, "sign rows must be dense");
    const at::cuda::OptionalCUDAGuard guard(xd.device());
#define PFX_GU(KB_, S_, B_) launch_gu<KB_, S_, B_>(xg, xu, gp, up, gk, uk, uids, ucount, members, work, svh_g, svh_u, suh_d, xd, K, N, slots, limit, k2max)
    switch (variant) {
        case 0: PFX_GU(4, 3, 1); break;
        case 1: PFX_GU(2, 3, 2); break;
        case 2: PFX_GU(2, 4, 2); break;
        case 3: PFX_GU(4, 2, 2); break;
        default: TORCH_CHECK(false, "pfx_gateup variant");
    }
#undef PFX_GU
}

template <int KB, int S, int MINB>
static void launch_dn(const at::Tensor& xd, const at::Tensor& dp, const at::Tensor& dk, const at::Tensor& uids,
                      const at::Tensor& ucount, const at::Tensor& members, const at::Tensor& work,
                      const at::Tensor& svh_d, const at::Tensor& wts, at::Tensor& Y, int64_t K, int64_t N,
                      int64_t slots, int64_t k2max) {
    TORCH_CHECK(K % (16 * KB) == 0, "pfx_down K");
    const size_t smem = pfx::dn_smem<KB, S>((int)k2max);
    auto fn = pfx::down_kernel<2, KB, S, MINB>;
    static size_t set = 0;
    if (set < smem) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess, "smem attr");
        set = smem;
    }
    const dim3 grid((unsigned)(N / 256), (unsigned)work.size(0));
    fn<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const half*)xd.data_ptr(), dp.data_ptr<int64_t>(), dk.data_ptr<int>(), uids.data_ptr<int>(),
        ucount.data_ptr<int>(), members.data_ptr<int>(), work.data_ptr<int>(), (const half*)svh_d.data_ptr(),
        row_stride(svh_d), wts.data_ptr<float>(), (__nv_bfloat16*)Y.data_ptr(), (int)K, (int)N, (int)members.size(1),
        (int)slots, (int)k2max);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pfx_down(const at::Tensor& xd, const at::Tensor& dp, const at::Tensor& dk, const at::Tensor& uids,
              const at::Tensor& ucount, const at::Tensor& members, const at::Tensor& work, const at::Tensor& svh_d,
              const at::Tensor& wts, at::Tensor Y, int64_t K, int64_t N, int64_t slots, int64_t k2max,
              int64_t variant) {
    TORCH_CHECK(N % 256 == 0, "pfx_down N");
    TORCH_CHECK(svh_d.stride(1) == 1 && wts.is_contiguous(), "down signs / weights layout");
    const at::cuda::OptionalCUDAGuard guard(xd.device());
#define PFX_DN(KB_, S_, B_) launch_dn<KB_, S_, B_>(xd, dp, dk, uids, ucount, members, work, svh_d, wts, Y, K, N, slots, k2max)
    switch (variant) {
        case 0: PFX_DN(4, 4, 1); break;
        case 1: PFX_DN(2, 4, 2); break;
        case 2: PFX_DN(2, 3, 2); break;
        case 3: PFX_DN(4, 2, 2); break;
        default: TORCH_CHECK(false, "pfx_down variant");
    }
#undef PFX_DN
}


void pfx_combine_bf16(const at::Tensor& Y, const at::Tensor& pick, at::Tensor out, int64_t R, int64_t D, int64_t slots,
                      int64_t E) {
    TORCH_CHECK(D % 4 == 0 && out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "pfx_combine_bf16 output");
    const at::cuda::OptionalCUDAGuard guard(Y.device());
    const dim3 grid((unsigned)R, (unsigned)((D / 4 + 255) / 256));
    pfx::combine_bf16_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)Y.data_ptr(), pick.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr(), (int)D, (int)slots,
        (int)E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gateup", &pfx_gateup);
    m.def("down", &pfx_down);
    m.def("combine_bf16", &pfx_combine_bf16);
}
