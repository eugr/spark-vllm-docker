// exllamav3's fused reconstruct (W = diag(suh) . H128 . W_hat . H128 . diag(svh), original basis) with the final store
// in bf16 instead of fp16, so a prompt chunk's dense linear can feed a bf16 GEMM without a separate W.to(bf16) pass
// (GB10, one TP2 rank's dense linears at 3,072 rows: 8.4 -> ~6.1 ms a layer). The tile phases are exllamav3 v1.6's
// reconstruct_had_tile unchanged (exllamav3, MIT, Copyright (c) 2025 Turboderp); only the store differs: the last
// butterfly's fp16 output times suh and svh is formed in fp32 and rounded once to bf16.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/hadamard_inner.cuh"

#define RB_THREADS 256

template <int K, int cb>
__global__ __launch_bounds__(RB_THREADS) void reconstruct_had_bf16_kernel(
    __nv_bfloat16* __restrict__ g_unpacked, const uint16_t* __restrict__ g_packed, const half* __restrict__ suh,
    const half* __restrict__ svh, int packed_blocks_n) {
    constexpr int packed_size = 16 * K;
    constexpr float r_scale = 0.08838834764831845f;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int kb = blockIdx.y;
    int nb = blockIdx.x;
    int n = nb * 8;
    int row_len = gridDim.x * 128;

    __shared__ uint32_t s_packed[8][8][packed_size / 2];
    __shared__ half2 stile[128 * 64];
    auto tix = [&](int R, int q, int p) { return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p; };

    constexpr int j_int4 = packed_size / 8;
    for (int u = t; u < 8 * 8 * j_int4; u += RB_THREADS) {
        int j = u / (8 * j_int4);
        int r = u % (8 * j_int4);
        const uint16_t* gp = g_packed + ((size_t)((kb * 8 + j) * packed_blocks_n + n)) * packed_size;
        ((int4*)s_packed[j])[r] = ((const int4*)gp)[r];
    }
    __syncthreads();

    for (int jj = 0; jj < 8 * 8 / (RB_THREADS / 32); ++jj) {
        int j = (warp_id / 8) * (8 / (RB_THREADS / 256)) + jj;
        int wn = warp_id % 8;
        FragB frag[2];
        dq_dispatch<K, cb, false>(s_packed[j][wn], lane_id * 8, frag[0], frag[1]);
        half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
        half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
        half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
        half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);
        if (!(lane_id & 4)) {
            half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
            half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
            half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
            half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
            half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
            half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
            half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
            half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
            int r0 = j * 16 + (lane_id % 4) * 2;
            int r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
            int c0 = lane_id / 8;
            int q0 = (wn * 8 + c0) >> 1, p0 = c0 & 1;
            int q1 = (wn * 8 + c0 + 4) >> 1, p1 = c0 & 1;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncthreads();

    const half2 rs2 = __float2half2_rn(r_scale);
    constexpr int CHUNKS_PW = 32 / (RB_THREADS / 32);
#pragma unroll
    for (int qq = 0; qq < CHUNKS_PW; ++qq) {
        int q = warp_id * CHUNKS_PW + qq;
        int qs = q ^ lane_id;
        half2 a[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half4 v = *((const half4*)(stile + (lane_id * 4 + i) * 64 + qs * 2));
            a[i] = v.x;
            b[i] = v.y;
        }
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            half2* v = x == 0 ? a : b;
            half2 s0 = __hadd2(v[0], v[1]), d0 = __hsub2(v[0], v[1]);
            half2 s1 = __hadd2(v[2], v[3]), d1 = __hsub2(v[2], v[3]);
            v[0] = __hmul2(__hadd2(s0, s1), rs2);
            v[1] = __hmul2(__hadd2(d0, d1), rs2);
            v[2] = __hmul2(__hsub2(s0, s1), rs2);
            v[3] = __hmul2(__hsub2(d0, d1), rs2);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = shuffle_had_h2x32(v[i], lane_id);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half4 v;
            v.x = a[i];
            v.y = b[i];
            *((half4*)(stile + (lane_id * 4 + i) * 64 + qs * 2)) = v;
        }
    }
    __syncthreads();

    constexpr int ROWS_PW = 128 / (RB_THREADS / 32);
    const half4 sv4 = ((const half4*)svh)[nb * 32 + lane_id];
    const float2 sva = __half22float2(sv4.x), svb = __half22float2(sv4.y);
#pragma unroll
    for (int rr = 0; rr < ROWS_PW; ++rr) {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 v01 = stile[base];
        half2 v23 = stile[base + 1];
        float v0 = __low2float(v01), v1 = __high2float(v01);
        float v2 = __low2float(v23), v3 = __high2float(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01 = shuffle_had_h2x32(h01, lane_id);
        h23 = shuffle_had_h2x32(h23, lane_id);
        const float su = __half2float(suh[kb * 128 + R]);
        const float2 fa = __half22float2(h01), fb = __half22float2(h23);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(fa.x * su * sva.x, fa.y * su * sva.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(fb.x * su * svb.x, fb.y * su * svb.y);
        uint2 o;
        o.x = *reinterpret_cast<uint32_t*>(&o0);
        o.y = *reinterpret_cast<uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(g_unpacked + (size_t)(kb * 128 + R) * row_len + nb * 128 + lane_id * 4) = o;
    }
}

void reconstruct_had_bf16(at::Tensor unpacked, const at::Tensor& packed, const at::Tensor& suh, const at::Tensor& svh,
                          int64_t K) {
    TORCH_CHECK(unpacked.scalar_type() == at::kBFloat16 && unpacked.is_contiguous(), "bf16 output");
    TORCH_CHECK(unpacked.size(0) % 128 == 0 && unpacked.size(1) % 128 == 0, "dims divisible by 128");
    TORCH_CHECK(packed.size(0) * 16 == unpacked.size(0) && packed.size(1) * 16 == unpacked.size(1) &&
                packed.size(2) == 16 * K, "whole matrix, integer K");
    TORCH_CHECK(suh.scalar_type() == at::kHalf && svh.scalar_type() == at::kHalf && suh.is_contiguous() &&
                svh.is_contiguous(), "signs");
    const at::cuda::OptionalCUDAGuard guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid(unpacked.size(1) / 128, unpacked.size(0) / 128);
    auto args = std::make_tuple((__nv_bfloat16*)unpacked.data_ptr(), (const uint16_t*)packed.data_ptr(),
                                (const half*)suh.data_ptr(), (const half*)svh.data_ptr(), (int)packed.size(1));
    switch (K) {
#define RB_CASE(K_)                                                                                               \
    case K_:                                                                                                      \
        reconstruct_had_bf16_kernel<K_, 2><<<grid, RB_THREADS, 0, stream>>>(                                      \
            std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args), std::get<4>(args));        \
        break;
        RB_CASE(2) RB_CASE(3) RB_CASE(4) RB_CASE(5) RB_CASE(6)
#undef RB_CASE
        default: TORCH_CHECK(false, "reconstruct_had_bf16: K ", K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("reconstruct_had_bf16", &reconstruct_had_bf16); }
