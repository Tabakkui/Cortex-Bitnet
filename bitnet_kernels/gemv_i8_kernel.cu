// int8 x int8 GEMV Kernel (fuer int8-quantisierte lm_head) — RTX 3070 (sm_86)
//
// out[m, n] = bf16( (sum_k q[m,k] * w[n,k]) / s_act[m] * ws[n] )
//   q:  int8 [M, K]  (Aktivierung, aus ffn_quant/_b)
//   w:  int8 [N, K]  (Gewicht, per-row amax-quantisiert, KEIN 2-bit-Packing)
//   ws: bf16 [N]     (per-row weight scale = max|W_row| / 127)
//   s_act: float [M] (Aktivierungs-Scale aus dem Quant-Kernel)
//
// Design: warp-per-row, int4-Loads (16 int8 Gewichte pro Lane-Iteration),
// q als int4 in Shared, dp4a direkt auf int8-Lanes (kein Decode noetig).
// Batched via grid.y = M.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DLL_EXPORT __declspec(dllexport)

template <int WPB>
__global__ __launch_bounds__(WPB * 32) void ffn_gemv_i8(
    const int8_t* __restrict__ q,          // [M, K]
    const int8_t* __restrict__ w,          // [N, K] int8
    const float* __restrict__ ws,          // [N] fp32
    __nv_bfloat16* __restrict__ out,       // [M, N]
    const float* __restrict__ s_ptr,       // [M]
    int K,
    int N
)
{
    extern __shared__ int8_t s_q_raw[];
    const int n4_row = K >> 4;              // int4-Worte pro Row (16 Gewichte je int4)
    const int m = blockIdx.y;

    // q (Row m) in Shared laden (int4 = 16 Bytes)
    int4* s_q4 = reinterpret_cast<int4*>(s_q_raw);
    const int4* q_m4 = reinterpret_cast<const int4*>(q) + (size_t)m * n4_row;
    for (int i = threadIdx.x; i < n4_row; i += blockDim.x) {
        s_q4[i] = q_m4[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WPB + warp;
    if (row >= N) return;

    const int4* wrow4 = reinterpret_cast<const int4*>(w) + (size_t)row * n4_row;

    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll 4
    for (int it = 0; it * 32 < n4_row; it++) {
        int idx = it * 32 + lane;
        if (idx < n4_row) {
            int4 ww = wrow4[idx];       // 16 int8 Gewichte
            int4 qv = s_q4[idx];        // passende 16 int8 Aktivierungen
            a0 = __dp4a(qv.x, ww.x, a0);
            a1 = __dp4a(qv.y, ww.y, a1);
            a2 = __dp4a(qv.z, ww.z, a2);
            a3 = __dp4a(qv.w, ww.w, a3);
        }
    }
    int acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        out[(size_t)m * N + row] =
            __float2bfloat16((float)acc / s_ptr[m] * ws[row]);
    }
}

extern "C" DLL_EXPORT int ffn_gemv_i8_launch(
    const int8_t* q, const int8_t* w, const float* ws,
    __nv_bfloat16* out, const float* s_ptr,
    int K, int N, int M, int wpb, cudaStream_t stream)
{
    if (K % 16 != 0) return 900;
    size_t smem = (size_t)K;
    dim3 block(wpb * 32);
    dim3 grid((N + wpb - 1) / wpb, M);
    if (wpb == 8)      ffn_gemv_i8<8><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, K, N);
    else if (wpb == 4) ffn_gemv_i8<4><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, K, N);
    else return 903;
    return (int)cudaGetLastError();
}
