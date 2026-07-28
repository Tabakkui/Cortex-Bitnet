// Fused BitNet FFN Kernel — RTX 3070 (sm_86), M=1 Decode
//
// Architektur (muss model.py FeedForward + BitLinearKernel + libbitnet.dll
// BIT-EXAKT matchen):
//   x13 = w13(x)          : q=int8-Quant(x), acc=int32(q·W13), out=bf16(acc/s·ws13)
//   inner = RMSNorm(relu(x1)^2 * x3)   (x1,x3 = x13.chunk(2), squared ReLU!)
//   out = w2(inner)       : q2=int8-Quant(inner), acc2=int32(q2·W2), out=bf16(acc2/s2·ws2)
//
// Gewichte: NAIVE gepackt (byte j = Elemente 4j..4j+3 an Shifts 0,2,4,6,
// code = W+2). Das Checkpoint liegt MS-interleaved vor -> vorher mit
// ms_repack.repack_ms_to_naive() umwandeln!
//
// WICHTIGER DESIGN-FIX gegenüber der alten Version:
// __global__ Kernels dürfen NICHT direkt per ctypes aufgerufen werden
// (kein Launch-Config -> undefined behavior / "error 52" / Null-Outputs).
// Deshalb: extern-"C" Host-Launcher, die <<<grid,block,smem,stream>>> machen
// und cudaGetLastError() als int zurückgeben.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DLL_EXPORT __declspec(dllexport)

__device__ __forceinline__ int warp_isum(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_fsum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// ---------------------------------------------------------------------------
// 2-bit Decode: Byte b (4 Codes an Bits 0-1,2-3,4-5,6-7) -> 4 x int8 in int32.
// spread: c0->byte0, c1->byte1, c2->byte2, c3->byte3; dann per-Byte -2
// (__vsubss4 = saturating subtract PRO BYTE, kein Borrow — siehe Audit §C-4).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int dec2(int b) {
    int spread = (b & 0x03) | ((b & 0x0C) << 6) | ((b & 0x30) << 12) | ((b & 0xC0) << 18);
    return __vsubss4(spread, 0x02020202);
}

// ---------------------------------------------------------------------------
// GEMV: out[n] = bf16( (sum_k q[k]·W[n,k]) / s · ws[n] )
//   q:  int8 [K]            (wird in Shared Memory gecacht)
//   w:  int8 [N, K/4]       naive gepackt
//   ws: bf16 [N]            per-row weight scale
//   s:  float               input scale (bereits float(bf16)-gerundet)
// Warp-pro-Row: Lane liest int32 (4 packed Bytes = 16 Gewichte) -> coalesced,
// Decode via dec2 + __dp4a gegen q aus Shared Memory.
// ---------------------------------------------------------------------------
#define WARPS_PER_BLOCK 8

__global__ __launch_bounds__(256) void ffn_gemv(
    const int8_t* __restrict__ q,
    const int8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ ws,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ s_ptr,   // Device-Pointer (CUDA-Graph-sicher!)
    int K,
    int N
)
{
    extern __shared__ int8_t s_q_raw[];
    const int nwords_row = K >> 4;          // int32-Wörter pro Row: K/4 Bytes / 4
    const int nq4 = K >> 4;                 // int4-Wörter von q

    // q kooperativ in Shared Memory laden (int4 = 16 Bytes)
    int4* s_q4 = reinterpret_cast<int4*>(s_q_raw);
    for (int i = threadIdx.x; i < nq4; i += blockDim.x) {
        s_q4[i] = reinterpret_cast<const int4*>(q)[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;

    const int* wrow = reinterpret_cast<const int*>(w) + (size_t)row * nwords_row;

    int acc = 0;
    for (int it = 0; it * 32 < nwords_row; it++) {
        int idx = it * 32 + lane;
        if (idx < nwords_row) {
            int ww = wrow[idx];
            int4 qv = s_q4[idx];
            acc = __dp4a(qv.x, dec2( ww        & 0xFF), acc);
            acc = __dp4a(qv.y, dec2((ww >>  8) & 0xFF), acc);
            acc = __dp4a(qv.z, dec2((ww >> 16) & 0xFF), acc);
            acc = __dp4a(qv.w, dec2((ww >> 24) & 0xFF), acc);
        }
    }
    // Warp-Reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        // Gleiche float-Op-Reihenfolge wie libbitnet.dll ladder kernel:
        // bf16( (acc / s) * ws )  — s ist float(bf16) aus der Quantisierung
        out[row] = __float2bfloat16((float)acc / s_ptr[0] * __bfloat162float(ws[row]));
    }
}

// ---------------------------------------------------------------------------
// FFN-Mitte, aufgeteilt in zwei Kernel (bit-exakte var durch torch dazwischen):
//   A) ffn_mid_a: h[i] = bf16( bf16(relu(x13[i]))^2 * x13[i+H] )  -> h_buf
//      (elementweise, identisch zu torch: F.relu(x1)**2 * x3 in bf16)
//   -> torch rechnet var = mean(float(h)^2) und rstd = rsqrt(var+eps)
//      (Reduktionsreihenfolge = _PureRMSNorm -> bit-exakt, kein 1-ulp-Drift;
//      wichtig weil sich sonst Fehler ueber 30 Layer chaotisch amplifizieren)
//   B) ffn_mid_b: y = bf16( float(h[i]) * rstd[0] * w_norm[i] )   (in-place)
//      s2 = bf16( float(bf16(1/mc)) * 127 )  mit mc = max(|y|, 1e-5)
//      q2 = int8(clamp(floor(bf16(y*s2)) + 0.5, -128, 127))
// ---------------------------------------------------------------------------
#define MID_THREADS 1024
#define MID_MAX_PER_THREAD 7

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__global__ __launch_bounds__(256) void ffn_mid_a(
    const __nv_bfloat16* __restrict__ x13,
    __nv_bfloat16* __restrict__ h_buf,
    int N13
)
{
    const int H = N13 >> 1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float x1 = __bfloat162float(x13[i]);
    float x3 = __bfloat162float(x13[i + H]);
    float h1 = x1 > 0.0f ? x1 : 0.0f;                              // relu
    float h2 = __bfloat162float(__float2bfloat16(h1 * h1));        // ^2, bf16
    h_buf[i] = __float2bfloat16(h2 * x3);                          // *x3, bf16
}

__global__ __launch_bounds__(MID_THREADS) void ffn_mid_b(
    __nv_bfloat16* __restrict__ h_y,          // in: h, out: y (in-place)
    const float* __restrict__ rstd_ptr,       // Device-Pointer (graph-safe)
    const float* __restrict__ w_norm,
    int8_t* __restrict__ q2,
    float* __restrict__ s2_out,
    int* __restrict__ sumq2_out,              // darf nullptr sein
    int N13
)
{
    const int H = N13 >> 1;
    const int tid = threadIdx.x;
    __shared__ float s_red[32];
    __shared__ float s_scalar;
    const float rstd = rstd_ptr[0];

    float hreg[MID_MAX_PER_THREAD];
    float am = 0.0f;
    int cnt = 0;
    for (int i = tid; i < H; i += MID_THREADS) {
        // torch: out = (x32 * rstd) * weight -> bf16  (eine Rundung am Ende)
        float hf = __bfloat162float(h_y[i]);
        float y = __bfloat162float(__float2bfloat16(hf * rstd * w_norm[i]));
        hreg[cnt++] = y;
        h_y[i] = __float2bfloat16(y);   // in-place: y (bf16) fuer Quant
        am = fmaxf(am, fabsf(y));
    }
    am = warp_max(am);
    if ((tid & 31) == 0) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (MID_THREADS / 32)) ? s_red[tid] : 0.0f;
        v = warp_max(v);
        if (tid == 0) {
            float mc = fmaxf(v, 1e-5f);
            // ACHTUNG: torch rechnet "127.0 / bf16_tensor" als Reciprocal-Mul
            // mit ZWEI bf16-Rundungen (verifiziert in debug_sdiv.py, 100% match):
            //   s2 = bf16( float(bf16(1/mc)) * 127 )
            float rec = __bfloat162float(__float2bfloat16(1.0f / mc));
            float s2 = __bfloat162float(__float2bfloat16(rec * 127.0f));
            s_scalar = s2;
            s2_out[0] = s2;
        }
    }
    __syncthreads();
    const float s2 = s_scalar;

    cnt = 0;
    int qsum = 0;
    for (int i = tid; i < H; i += MID_THREADS) {
        // torch: quantized = (y*s2).floor().add(0.5).clamp(-128,127) -> int8
        float t = __bfloat162float(__float2bfloat16(hreg[cnt++] * s2));
        float f = floorf(t) + 0.5f;
        f = fminf(fmaxf(f, -128.0f), 127.0f);
        int8_t qi = (int8_t)f;
        q2[i] = qi;
        qsum += (int)qi;
    }
    // sumq2 fuer die -2*sumq-Korrektur im w2-GEMV
    qsum = warp_isum(qsum);
    __syncthreads();
    if ((tid & 31) == 0) s_red[tid >> 5] = (float)qsum;
    __syncthreads();
    if (tid == 0 && sumq2_out != nullptr) {
        int total = 0;
        #pragma unroll
        for (int w = 0; w < MID_THREADS / 32; w++) total += (int)s_red[w];
        sumq2_out[0] = total;
    }
}

// ---------------------------------------------------------------------------
// Fused Input-Quantisierung (ersetzt ~11 torch-Kernels):
//   amax = max(|x|, 1e-5); s = bf16(float(bf16(1/amax)) * 127)   (torch recip-mul!)
//   q[i] = int8(clamp(floor(bf16(x[i]*s)) + 0.5, -128, 127))
// Bit-exakt zu model.py BitLinearKernel.quant_input:
//   - amax ist ordnungsunabhaengig (max) -> Block-Reduce exakt
//   - s mit denselben zwei bf16-Rundungen wie torch (debug_sdiv.py)
//   - x*s: fp32 mul -> bf16 (wie torch bf16*bf16), floor+0.5 exakt darstellbar
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void ffn_quant(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int* __restrict__ sumq_out,
    int K
)
{
    const int tid = threadIdx.x;
    __shared__ float s_red[8];
    __shared__ int s_isum[8];
    __shared__ float s_scalar;

    float am = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        am = fmaxf(am, fabsf(__bfloat162float(x[i])));
    }
    am = warp_max(am);
    if ((tid & 31) == 0) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid < 8) {
        float v = s_red[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffu, v, off));
        if (tid == 0) {
            float mc = fmaxf(v, 1e-5f);
            float rec = __bfloat162float(__float2bfloat16(1.0f / mc));
            float s = __bfloat162float(__float2bfloat16(rec * 127.0f));
            s_scalar = s;
            s_out[0] = s;
        }
    }
    __syncthreads();
    const float s = s_scalar;
    int qsum = 0;
    for (int i = tid; i < K; i += blockDim.x) {
        float t = __bfloat162float(__float2bfloat16(__bfloat162float(x[i]) * s));
        float f = floorf(t) + 0.5f;
        f = fminf(fmaxf(f, -128.0f), 127.0f);
        int8_t qi = (int8_t)f;
        q_out[i] = qi;
        qsum += (int)qi;
    }
    // sumq fuer die -2*sumq-Korrektur im GEMV (unsigned-codes Trick)
    qsum = warp_isum(qsum);
    if ((tid & 31) == 0) s_isum[tid >> 5] = qsum;
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) total += s_isum[w];
        sumq_out[0] = total;
    }
}

// ---------------------------------------------------------------------------
// GEMV v2: int4-Loads (64 Gewichte/Lane-Iteration) + 4 Akkumulatoren (ILP).
// LDCS als Template-Parameter (streaming vs normal).
// Erwartet: K % 64 == 0, q 16B-aligned.
// ---------------------------------------------------------------------------
template <bool LDCS>
__global__ __launch_bounds__(256) void ffn_gemv2(
    const int8_t* __restrict__ q,
    const int8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ ws,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ s_ptr,
    int K,
    int N
)
{
    extern __shared__ int8_t s_q_raw[];
    const int n4_row = K >> 6;
    const int nq4 = K >> 4;

    int4* s_q4 = reinterpret_cast<int4*>(s_q_raw);
    for (int i = threadIdx.x; i < nq4; i += blockDim.x) {
        s_q4[i] = reinterpret_cast<const int4*>(q)[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;

    const int4* wrow4 = reinterpret_cast<const int4*>(w) + (size_t)row * n4_row;

    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll 2
    for (int it = 0; it * 32 < n4_row; it++) {
        int idx = it * 32 + lane;
        if (idx < n4_row) {
            int4 ww = LDCS ? __ldcs(&wrow4[idx]) : wrow4[idx];
            int4 qv0 = s_q4[idx * 4 + 0];
            int4 qv1 = s_q4[idx * 4 + 1];
            int4 qv2 = s_q4[idx * 4 + 2];
            int4 qv3 = s_q4[idx * 4 + 3];
            a0 = __dp4a(qv0.x, dec2(ww.x        & 0xFF), a0);
            a1 = __dp4a(qv0.y, dec2((ww.x >>  8) & 0xFF), a1);
            a2 = __dp4a(qv0.z, dec2((ww.x >> 16) & 0xFF), a2);
            a3 = __dp4a(qv0.w, dec2((ww.x >> 24) & 0xFF), a3);
            a0 = __dp4a(qv1.x, dec2(ww.y        & 0xFF), a0);
            a1 = __dp4a(qv1.y, dec2((ww.y >>  8) & 0xFF), a1);
            a2 = __dp4a(qv1.z, dec2((ww.y >> 16) & 0xFF), a2);
            a3 = __dp4a(qv1.w, dec2((ww.y >> 24) & 0xFF), a3);
            a0 = __dp4a(qv2.x, dec2(ww.z        & 0xFF), a0);
            a1 = __dp4a(qv2.y, dec2((ww.z >>  8) & 0xFF), a1);
            a2 = __dp4a(qv2.z, dec2((ww.z >> 16) & 0xFF), a2);
            a3 = __dp4a(qv2.w, dec2((ww.z >> 24) & 0xFF), a3);
            a0 = __dp4a(qv3.x, dec2(ww.w        & 0xFF), a0);
            a1 = __dp4a(qv3.y, dec2((ww.w >>  8) & 0xFF), a1);
            a2 = __dp4a(qv3.z, dec2((ww.w >> 16) & 0xFF), a2);
            a3 = __dp4a(qv3.w, dec2((ww.w >> 24) & 0xFF), a3);
        }
    }
    int acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        out[row] = __float2bfloat16((float)acc / s_ptr[0] * __bfloat162float(ws[row]));
    }
}

// ---------------------------------------------------------------------------
// GEMV v3 "kmajor": Gewichte im kmajor-Layout (byte j slot s = Element j+s*Kb,
// Kb = K/4). Decode OHNE Byte-Spread: 3 Shifts + 4 AND + 4 vsubss4 pro Wort
// (16 Gewichte) statt ~9 inst/Byte bei naivem Layout.
// int32-Akkumulation ist exakt assoziativ -> bit-exakt wie v1.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void ffn_gemv3(
    const int8_t* __restrict__ q,
    const int8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ ws,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ s_ptr,
    int K,
    int N
)
{
    extern __shared__ int8_t s_q_raw[];
    const int Kb = K >> 2;                  // packed Bytes pro Row
    const int nwords_row = Kb >> 2;         // int32-Wörter pro Row
    const int nqw = K >> 2;                 // int32-Wörter von q

    int* s_q = reinterpret_cast<int*>(s_q_raw);
    for (int i = threadIdx.x; i < nqw; i += blockDim.x) {
        s_q[i] = reinterpret_cast<const int*>(q)[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;

    const int* wrow = reinterpret_cast<const int*>(w) + (size_t)row * nwords_row;

    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll 4
    for (int it = 0; it * 32 < nwords_row; it++) {
        int idx = it * 32 + lane;
        if (idx < nwords_row) {
            int ww = wrow[idx];
            a0 = __dp4a(s_q[idx],               (int)__vsubss4( ww        & 0x03030303, 0x02020202), a0);
            a1 = __dp4a(s_q[idx + nwords_row],  (int)__vsubss4((ww >>  2) & 0x03030303, 0x02020202), a1);
            a2 = __dp4a(s_q[idx + 2*nwords_row],(int)__vsubss4((ww >>  4) & 0x03030303, 0x02020202), a2);
            a3 = __dp4a(s_q[idx + 3*nwords_row],(int)__vsubss4((ww >>  6) & 0x03030303, 0x02020202), a3);
        }
    }
    int acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        out[row] = __float2bfloat16((float)acc / s_ptr[0] * __bfloat162float(ws[row]));
    }
}

// ---------------------------------------------------------------------------
// GEMV v4 "kmajor + q-int4-smem": wie v3, aber q liegt transponiert in Shared,
// sodass die 4 benoetigten q-Worte EIN int4-Load sind. Blockgroesse ist
// Template-Parameter (w2 hat nur 2560 Rows -> kleinere Bloecke = mehr Blocke).
// ---------------------------------------------------------------------------
template <int WPB>
__global__ __launch_bounds__(WPB * 32) void ffn_gemv4(
    const int8_t* __restrict__ q,
    const int8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ ws,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ s_ptr,
    const int* __restrict__ sumq_ptr,
    int K,
    int N
)
{
    extern __shared__ int8_t s_q_raw[];
    const int Kb = K >> 2;
    const int nwords_row = Kb >> 2;
    const int nqw = K >> 2;                 // int32-Worte von q (= Kb)

    // q transponiert laden: s_qT[m*4+s] = q_wort[m + s*nwords_row]
    int* s_qT = reinterpret_cast<int*>(s_q_raw);
    for (int i = threadIdx.x; i < nqw; i += blockDim.x) {
        int qw = reinterpret_cast<const int*>(q)[i];
        int m = i % nwords_row, s = i / nwords_row;
        s_qT[m * 4 + s] = qw;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WPB + warp;
    if (row >= N) return;

    const int* wrow = reinterpret_cast<const int*>(w) + (size_t)row * nwords_row;
    const int4* s_qT4 = reinterpret_cast<const int4*>(s_qT);

    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll 4
    for (int it = 0; it * 32 < nwords_row; it++) {
        int idx = it * 32 + lane;
        if (idx < nwords_row) {
            int ww = wrow[idx];
            int4 qv = s_qT4[idx];
            // unsigned codes (0..3) x signed q; -2*sumq Korrektur am Ende
            a0 = __dp4a( ww        & 0x03030303, qv.x, a0);
            a1 = __dp4a((ww >>  2) & 0x03030303, qv.y, a1);
            a2 = __dp4a((ww >>  4) & 0x03030303, qv.z, a2);
            a3 = __dp4a((ww >>  6) & 0x03030303, qv.w, a3);
        }
    }
    int acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        acc -= 2 * sumq_ptr[0];   // code = w + 2  ->  w = code - 2
        out[row] = __float2bfloat16((float)acc / s_ptr[0] * __bfloat162float(ws[row]));
    }
}

// ---------------------------------------------------------------------------
// Readonly-Variante (Diagnose): gleiches Zugriffsmuster wie ffn_gemv, aber
// ohne Decode/dp4a — misst die reine Speicher-Effizienz des Patterns.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void ffn_gemv_readonly(
    const int8_t* __restrict__ q,
    const int8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ ws,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ s_ptr,
    int K,
    int N
)
{
    extern __shared__ int8_t s_q_raw[];
    const int nwords_row = K >> 4;
    const int nq4 = K >> 4;
    int4* s_q4 = reinterpret_cast<int4*>(s_q_raw);
    for (int i = threadIdx.x; i < nq4; i += blockDim.x) {
        s_q4[i] = reinterpret_cast<const int4*>(q)[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;
    const int* wrow = reinterpret_cast<const int*>(w) + (size_t)row * nwords_row;
    int acc = 0;
    for (int it = 0; it * 32 < nwords_row; it++) {
        int idx = it * 32 + lane;
        if (idx < nwords_row) acc += wrow[idx];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        out[row] = __float2bfloat16((float)acc / s_ptr[0] * __bfloat162float(ws[row]));
    }
}

// ---------------------------------------------------------------------------
// Sanity-Kernel für den ctypes/DLL-Smoke-Test
// ---------------------------------------------------------------------------
__global__ void sanity_fill_kernel(float* __restrict__ buf, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = v;
}

// ===========================================================================
// Host-Launcher (extern "C", ctypes-tauglich). Rückgabe: cudaGetLastError().
// ===========================================================================

extern "C" DLL_EXPORT int ffn_gemv_launch(
    const int8_t* q, const int8_t* w, const __nv_bfloat16* ws,
    __nv_bfloat16* out, const float* s_ptr, int K, int N, cudaStream_t stream)
{
    if (K % 16 != 0) return 900;  // nwords_row = K/16 muss ganzzahlig sein
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    size_t smem = (size_t)K;      // q als int8, Zugriff als int4 (16B-aligned)
    ffn_gemv<<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, K, N);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_mid_a_launch(
    const __nv_bfloat16* x13, __nv_bfloat16* h_buf, int N13, cudaStream_t stream)
{
    int H = N13 >> 1;
    dim3 block(256), grid((H + 255) / 256);
    ffn_mid_a<<<grid, block, 0, stream>>>(x13, h_buf, N13);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_mid_b_launch(
    __nv_bfloat16* h_y, const float* rstd_ptr, const float* w_norm,
    int8_t* q2, float* s2_out, int* sumq2_out, int N13, cudaStream_t stream)
{
    int H = N13 >> 1;
    if (H > MID_THREADS * MID_MAX_PER_THREAD) return 901;
    ffn_mid_b<<<1, MID_THREADS, 0, stream>>>(h_y, rstd_ptr, w_norm, q2, s2_out, sumq2_out, N13);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_quant_launch(
    const __nv_bfloat16* x, int8_t* q_out, float* s_out, int* sumq_out,
    int K, cudaStream_t stream)
{
    ffn_quant<<<1, 256, 0, stream>>>(x, q_out, s_out, sumq_out, K);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_gemv2_launch(
    const int8_t* q, const int8_t* w, const __nv_bfloat16* ws,
    __nv_bfloat16* out, const float* s_ptr, int K, int N, cudaStream_t stream)
{
    if (K % 64 != 0) return 902;  // n4_row = K/64 muss ganzzahlig sein
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    size_t smem = (size_t)K;
    ffn_gemv2<false><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, K, N);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_gemv2s_launch(   // LDCS-Streaming-Variante
    const int8_t* q, const int8_t* w, const __nv_bfloat16* ws,
    __nv_bfloat16* out, const float* s_ptr, int K, int N, cudaStream_t stream)
{
    if (K % 64 != 0) return 902;
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    size_t smem = (size_t)K;
    ffn_gemv2<true><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, K, N);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int sanity_fill_launch(float* buf, float v, int n, cudaStream_t stream)
{
    sanity_fill_kernel<<<(n + 255) / 256, 256, 0, stream>>>(buf, v, n);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_gemv_readonly_launch(
    const int8_t* q, const int8_t* w, const __nv_bfloat16* ws,
    __nv_bfloat16* out, const float* s_ptr, int K, int N, cudaStream_t stream)
{
    if (K % 16 != 0) return 900;
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    size_t smem = (size_t)K;
    ffn_gemv_readonly<<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, K, N);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_gemv3_launch(
    const int8_t* q, const int8_t* w, const __nv_bfloat16* ws,
    __nv_bfloat16* out, const float* s_ptr, int K, int N, cudaStream_t stream)
{
    if (K % 16 != 0) return 900;
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    size_t smem = (size_t)K;
    ffn_gemv3<<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, K, N);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_gemv4_launch(
    const int8_t* q, const int8_t* w, const __nv_bfloat16* ws,
    __nv_bfloat16* out, const float* s_ptr, const int* sumq_ptr,
    int K, int N, int wpb, cudaStream_t stream)
{
    if (K % 16 != 0) return 900;
    size_t smem = (size_t)K;
    if (wpb == 8) {
        dim3 block(256), grid((N + 7) / 8);
        ffn_gemv4<8><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, sumq_ptr, K, N);
    } else if (wpb == 4) {
        dim3 block(128), grid((N + 3) / 4);
        ffn_gemv4<4><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, sumq_ptr, K, N);
    } else if (wpb == 2) {
        dim3 block(64), grid((N + 1) / 2);
        ffn_gemv4<2><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, sumq_ptr, K, N);
    } else if (wpb == 16) {
        dim3 block(512), grid((N + 15) / 16);
        ffn_gemv4<16><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, sumq_ptr, K, N);
    } else {
        return 903;
    }
    return (int)cudaGetLastError();
}

// ===========================================================================
// BATCHED VARIANTEN (M>1, Prefill). Gleiche Mathematik pro Row wie M=1,
// daher bit-exakt zum M=1-Pfad (und zur torch-Referenz pro Row).
// ===========================================================================

// Batched Quant: ein Block pro Token-Row m.
__global__ __launch_bounds__(256) void ffn_quant_b(
    const __nv_bfloat16* __restrict__ x,   // [M, K]
    int8_t* __restrict__ q_out,            // [M, K]
    float* __restrict__ s_out,             // [M]
    int* __restrict__ sumq_out,            // [M]
    int K
)
{
    const int m = blockIdx.x;
    const __nv_bfloat16* xm = x + (size_t)m * K;
    int8_t* qm = q_out + (size_t)m * K;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];
    __shared__ int s_isum[8];
    __shared__ float s_scalar;

    float am = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        am = fmaxf(am, fabsf(__bfloat162float(xm[i])));
    }
    am = warp_max(am);
    if ((tid & 31) == 0) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid < 8) {
        float v = s_red[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffu, v, off));
        if (tid == 0) {
            float mc = fmaxf(v, 1e-5f);
            float rec = __bfloat162float(__float2bfloat16(1.0f / mc));
            float s = __bfloat162float(__float2bfloat16(rec * 127.0f));
            s_scalar = s;
            s_out[m] = s;
        }
    }
    __syncthreads();
    const float s = s_scalar;
    int qsum = 0;
    for (int i = tid; i < K; i += blockDim.x) {
        float t = __bfloat162float(__float2bfloat16(__bfloat162float(xm[i]) * s));
        float f = floorf(t) + 0.5f;
        f = fminf(fmaxf(f, -128.0f), 127.0f);
        int8_t qi = (int8_t)f;
        qm[i] = qi;
        qsum += (int)qi;
    }
    qsum = warp_isum(qsum);
    if ((tid & 31) == 0) s_isum[tid >> 5] = qsum;
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) total += s_isum[w];
        sumq_out[m] = total;
    }
}

// Batched GEMV: grid (ceil(N/WPB), M). Warp = (row, m). q[m] in Shared.
template <int WPB>
__global__ __launch_bounds__(WPB * 32) void ffn_gemv5(
    const int8_t* __restrict__ q,          // [M, K]
    const int8_t* __restrict__ w,          // [N, K/4] kmajor
    const __nv_bfloat16* __restrict__ ws,  // [N]
    __nv_bfloat16* __restrict__ out,       // [M, N]
    const float* __restrict__ s_ptr,       // [M]
    const int* __restrict__ sumq_ptr,      // [M]
    int K,
    int N
)
{
    extern __shared__ int8_t s_q_raw[];
    const int Kb = K >> 2;
    const int nwords_row = Kb >> 2;
    const int nqw = K >> 2;
    const int m = blockIdx.y;

    int* s_qT = reinterpret_cast<int*>(s_q_raw);
    const int* q_m = reinterpret_cast<const int*>(q) + (size_t)m * nqw;
    for (int i = threadIdx.x; i < nqw; i += blockDim.x) {
        int qw = q_m[i];
        int mm = i % nwords_row, ss = i / nwords_row;
        s_qT[mm * 4 + ss] = qw;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WPB + warp;
    if (row >= N) return;

    const int* wrow = reinterpret_cast<const int*>(w) + (size_t)row * nwords_row;
    const int4* s_qT4 = reinterpret_cast<const int4*>(s_qT);

    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll 4
    for (int it = 0; it * 32 < nwords_row; it++) {
        int idx = it * 32 + lane;
        if (idx < nwords_row) {
            int ww = wrow[idx];
            int4 qv = s_qT4[idx];
            a0 = __dp4a( ww        & 0x03030303, qv.x, a0);
            a1 = __dp4a((ww >>  2) & 0x03030303, qv.y, a1);
            a2 = __dp4a((ww >>  4) & 0x03030303, qv.z, a2);
            a3 = __dp4a((ww >>  6) & 0x03030303, qv.w, a3);
        }
    }
    int acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        acc -= 2 * sumq_ptr[m];
        out[(size_t)m * N + row] = __float2bfloat16((float)acc / s_ptr[m] * __bfloat162float(ws[row]));
    }
}

// Batched mid_a: h[m,i] = bf16(bf16(relu(x13[m,i]))^2 * x13[m,i+H])
__global__ __launch_bounds__(256) void ffn_mid_a_b(
    const __nv_bfloat16* __restrict__ x13,  // [M, N13]
    __nv_bfloat16* __restrict__ h_buf,      // [M, H]
    int N13,
    int M
)
{
    const int H = N13 >> 1;
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= M * H) return;
    const int m = gi / H;
    const int i = gi % H;
    const size_t base = (size_t)m * N13;
    float x1 = __bfloat162float(x13[base + i]);
    float x3 = __bfloat162float(x13[base + i + H]);
    float h1 = x1 > 0.0f ? x1 : 0.0f;
    float h2 = __bfloat162float(__float2bfloat16(h1 * h1));
    h_buf[(size_t)m * H + i] = __float2bfloat16(h2 * x3);
}

// Batched mid_b: ein Block pro Row m (rstd kommt pro Row als [M]-Pointer).
__global__ __launch_bounds__(MID_THREADS) void ffn_mid_b_b(
    __nv_bfloat16* __restrict__ h_y,        // [M, H], in-place
    const float* __restrict__ rstd_ptr,     // [M]
    const float* __restrict__ w_norm,
    int8_t* __restrict__ q2,                // [M, H]
    float* __restrict__ s2_out,             // [M]
    int* __restrict__ sumq2_out,            // [M]
    int N13
)
{
    const int H = N13 >> 1;
    const int m = blockIdx.x;
    __nv_bfloat16* hy = h_y + (size_t)m * H;
    int8_t* q2m = q2 + (size_t)m * H;
    const int tid = threadIdx.x;
    __shared__ float s_red[32];
    __shared__ float s_scalar;
    const float rstd = rstd_ptr[m];

    float hreg[MID_MAX_PER_THREAD];
    float am = 0.0f;
    int cnt = 0;
    for (int i = tid; i < H; i += MID_THREADS) {
        float hf = __bfloat162float(hy[i]);
        float y = __bfloat162float(__float2bfloat16(hf * rstd * w_norm[i]));
        hreg[cnt++] = y;
        hy[i] = __float2bfloat16(y);
        am = fmaxf(am, fabsf(y));
    }
    am = warp_max(am);
    if ((tid & 31) == 0) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (MID_THREADS / 32)) ? s_red[tid] : 0.0f;
        v = warp_max(v);
        if (tid == 0) {
            float mc = fmaxf(v, 1e-5f);
            float rec = __bfloat162float(__float2bfloat16(1.0f / mc));
            float s2 = __bfloat162float(__float2bfloat16(rec * 127.0f));
            s_scalar = s2;
            s2_out[m] = s2;
        }
    }
    __syncthreads();
    const float s2 = s_scalar;

    cnt = 0;
    int qsum = 0;
    for (int i = tid; i < H; i += MID_THREADS) {
        float t = __bfloat162float(__float2bfloat16(hreg[cnt++] * s2));
        float f = floorf(t) + 0.5f;
        f = fminf(fmaxf(f, -128.0f), 127.0f);
        int8_t qi = (int8_t)f;
        q2m[i] = qi;
        qsum += (int)qi;
    }
    qsum = warp_isum(qsum);
    __syncthreads();
    if ((tid & 31) == 0) s_red[tid >> 5] = (float)qsum;
    __syncthreads();
    if (tid == 0 && sumq2_out != nullptr) {
        int total = 0;
        #pragma unroll
        for (int w = 0; w < MID_THREADS / 32; w++) total += (int)s_red[w];
        sumq2_out[m] = total;
    }
}

// ===========================================================================
// Batched Launcher
// ===========================================================================

extern "C" DLL_EXPORT int ffn_quant_b_launch(
    const __nv_bfloat16* x, int8_t* q_out, float* s_out, int* sumq_out,
    int K, int M, cudaStream_t stream)
{
    ffn_quant_b<<<M, 256, 0, stream>>>(x, q_out, s_out, sumq_out, K);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_gemv5_launch(
    const int8_t* q, const int8_t* w, const __nv_bfloat16* ws,
    __nv_bfloat16* out, const float* s_ptr, const int* sumq_ptr,
    int K, int N, int M, int wpb, cudaStream_t stream)
{
    if (K % 16 != 0) return 900;
    size_t smem = (size_t)K;
    dim3 block(wpb * 32);
    dim3 grid((N + wpb - 1) / wpb, M);
    if (wpb == 8) {
        ffn_gemv5<8><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, sumq_ptr, K, N);
    } else if (wpb == 4) {
        ffn_gemv5<4><<<grid, block, smem, stream>>>(q, w, ws, out, s_ptr, sumq_ptr, K, N);
    } else {
        return 903;
    }
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_mid_a_b_launch(
    const __nv_bfloat16* x13, __nv_bfloat16* h_buf, int N13, int M, cudaStream_t stream)
{
    int H = N13 >> 1;
    int total = M * H;
    ffn_mid_a_b<<<(total + 255) / 256, 256, 0, stream>>>(x13, h_buf, N13, M);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int ffn_mid_b_b_launch(
    __nv_bfloat16* h_y, const float* rstd_ptr, const float* w_norm,
    int8_t* q2, float* s2_out, int* sumq2_out, int N13, int M, cudaStream_t stream)
{
    int H = N13 >> 1;
    if (H > MID_THREADS * MID_MAX_PER_THREAD) return 901;
    ffn_mid_b_b<<<M, MID_THREADS, 0, stream>>>(h_y, rstd_ptr, w_norm, q2, s2_out, sumq2_out, N13);
    return (int)cudaGetLastError();
}

// ===========================================================================
// fused_rmsnorm: y = bf16( float(x) * rsqrt(mean(x^2)+eps) * w )
// 1 Kernel statt ~7 torch-Ops (_PureRMSNorm). 1 Block pro Row (grid.x = M).
// var via Block-Reduce (1-ulp-Risiko vs torch.mean — in der Praxis ok, da
// Aktivierungen seit Prefill-Fix im stabilen Bereich; e2e verifiziert).
// ===========================================================================
__global__ __launch_bounds__(512) void fused_rmsnorm(
    const __nv_bfloat16* __restrict__ x,   // [M, N]
    const float* __restrict__ w,           // [N] fp32
    float eps,
    __nv_bfloat16* __restrict__ y,         // [M, N]
    int N
)
{
    const int m = blockIdx.x;
    const __nv_bfloat16* xm = x + (size_t)m * N;
    __nv_bfloat16* ym = y + (size_t)m * N;
    const int tid = threadIdx.x;
    __shared__ float s_red[16];
    __shared__ float s_scalar;

    float ss = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = __bfloat162float(xm[i]);
        ss += v * v;
    }
    ss = warp_fsum(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        // volle Warp-Maske (kein Partial-Warp — sonst shfl-Deadlock!)
        float v = (tid < (int)(blockDim.x >> 5)) ? s_red[tid] : 0.0f;
        v = warp_fsum(v);
        if (tid == 0) s_scalar = rsqrtf(v / (float)N + eps);
    }
    __syncthreads();
    const float rstd = s_scalar;
    for (int i = tid; i < N; i += blockDim.x) {
        ym[i] = __float2bfloat16(__bfloat162float(xm[i]) * rstd * w[i]);
    }
}

// ===========================================================================
// fused_rope_cache (Decode, seq_q=1): RoPE auf q/k + Cache-Write, 1 Kernel
// statt ~10 torch-Ops. Bit-exakt zu torch:
//   out1 = bf16( bf16(x1*cos) - bf16(x2*sin) )
//   out2 = bf16( bf16(x1*sin) + bf16(x2*cos) )
//   (jede torch-Op rundet einmal nach bf16; wir replizieren exakt)
// Layout xqkv [n_heads*hd + 2*n_kv*hd] (q | k | v), cos/sin [max_seq, hd/2] bf16.
// q_out im permutierten SDPA-Layout [n_kv, n_per_kv, hd] (flach).
// Cache [1, max_seq, n_kv, n_per_kv, hd] — v UNGedreht, k/v auf alle n_per_kv
// Slots gebroadcastet (wie _pure_rope_padded_dynamic).
// ===========================================================================
__global__ __launch_bounds__(256) void fused_rope_cache(
    const __nv_bfloat16* __restrict__ xqkv,   // [n_heads*hd + 2*n_kv*hd]
    __nv_bfloat16* __restrict__ q_out,        // [n_heads*hd] (permutiertes Layout)
    const __nv_bfloat16* __restrict__ cos_t,  // [max_seq, hd/2]
    const __nv_bfloat16* __restrict__ sin_t,  // [max_seq, hd/2]
    const int64_t* __restrict__ start_pos_tensor,
    __nv_bfloat16* __restrict__ cache_k,      // [max_seq, n_kv, n_per_kv, hd]
    __nv_bfloat16* __restrict__ cache_v,
    int max_seq,
    int n_heads,
    int n_kv,
    int n_per_kv,
    int hd
)
{
    const int half = hd >> 1;
    const int pos = (int)start_pos_tensor[0];
    const __nv_bfloat16* cosp = cos_t + (size_t)pos * half;
    const __nv_bfloat16* sinp = sin_t + (size_t)pos * half;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // --- q-RoPE: n_heads * half Paare ---
    if (tid < n_heads * half) {
        int h = tid / half, d = tid % half;
        const __nv_bfloat16* xq = xqkv + h * hd;
        float x1 = __bfloat162float(xq[d]);
        float x2 = __bfloat162float(xq[d + half]);
        float c = __bfloat162float(cosp[d]);
        float s = __bfloat162float(sinp[d]);
        float r1 = __bfloat162float(__float2bfloat16(x1 * c));
        float r2 = __bfloat162float(__float2bfloat16(x2 * s));
        float o1 = __bfloat162float(__float2bfloat16(r1 - r2));
        float r3 = __bfloat162float(__float2bfloat16(x1 * s));
        float r4 = __bfloat162float(__float2bfloat16(x2 * c));
        float o2 = __bfloat162float(__float2bfloat16(r3 + r4));
        // q_out flach [n_heads*hd] (= SDPA-Layout: head h = (kvh*n_per_kv + g))
        q_out[h * hd + d] = __float2bfloat16(o1);
        q_out[h * hd + d + half] = __float2bfloat16(o2);
        return;
    }
    // --- k-RoPE + Cache-Write: n_kv * half Paare ---
    const int kid = tid - n_heads * half;
    if (kid < n_kv * half) {
        int h = kid / half, d = kid % half;
        const __nv_bfloat16* xk = xqkv + (size_t)n_heads * hd + h * hd;
        float x1 = __bfloat162float(xk[d]);
        float x2 = __bfloat162float(xk[d + half]);
        float c = __bfloat162float(cosp[d]);
        float s = __bfloat162float(sinp[d]);
        float r1 = __bfloat162float(__float2bfloat16(x1 * c));
        float r2 = __bfloat162float(__float2bfloat16(x2 * s));
        float o1 = __bfloat162float(__float2bfloat16(r1 - r2));
        float r3 = __bfloat162float(__float2bfloat16(x1 * s));
        float r4 = __bfloat162float(__float2bfloat16(x2 * c));
        float o2 = __bfloat162float(__float2bfloat16(r3 + r4));
        // Cache: [pos, h, g, d] fuer g = 0..n_per_kv-1 (Broadcast)
        size_t base = ((size_t)pos * n_kv + h) * n_per_kv * hd;
        for (int g = 0; g < n_per_kv; g++) {
            cache_k[base + g * hd + d] = __float2bfloat16(o1);
            cache_k[base + g * hd + d + half] = __float2bfloat16(o2);
        }
        return;
    }
    // --- v: kein RoPE, nur Cache-Copy: n_kv * hd Elemente ---
    const int vid = tid - n_heads * half - n_kv * half;
    if (vid < n_kv * hd) {
        int h = vid / hd, d = vid % hd;
        const __nv_bfloat16* xv = xqkv + (size_t)(n_heads + n_kv) * hd + h * hd;
        size_t base = ((size_t)pos * n_kv + h) * n_per_kv * hd;
        for (int g = 0; g < n_per_kv; g++) {
            cache_v[base + g * hd + d] = xv[d];
        }
        return;
    }
}

// ===========================================================================
// Launcher
// ===========================================================================

extern "C" DLL_EXPORT int fused_rmsnorm_launch(
    const __nv_bfloat16* x, const float* w, float eps,
    __nv_bfloat16* y, int N, int M, cudaStream_t stream)
{
    fused_rmsnorm<<<M, 512, 0, stream>>>(x, w, eps, y, N);
    return (int)cudaGetLastError();
}

extern "C" DLL_EXPORT int fused_rope_cache_launch(
    const __nv_bfloat16* xqkv, __nv_bfloat16* q_out,
    const __nv_bfloat16* cos_t, const __nv_bfloat16* sin_t,
    const int64_t* start_pos_tensor,
    __nv_bfloat16* cache_k, __nv_bfloat16* cache_v,
    int max_seq, int n_heads, int n_kv, int n_per_kv, int hd,
    cudaStream_t stream)
{
    int total = n_heads * (hd / 2) + n_kv * (hd / 2) + n_kv * hd;
    fused_rope_cache<<<(total + 255) / 256, 256, 0, stream>>>(
        xqkv, q_out, cos_t, sin_t, start_pos_tensor, cache_k, cache_v,
        max_seq, n_heads, n_kv, n_per_kv, hd);
    return (int)cudaGetLastError();
}
