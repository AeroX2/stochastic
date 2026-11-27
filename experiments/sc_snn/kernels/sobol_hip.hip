/*
 * Native AMD Vega 20 (gfx906 / Radeon VII) HIP kernels for HS-Sobol-SC (K=32 and K=64).
 *
 * Implements:
 *   1. Fused Block-FWHT (B=64 or 128) + Group Absmax + Exact Rank-LUT Dual-Rail
 *      Sobol-2D Encoding (x_pos, x_neg, x_scales) in a single kernel launch.
 *   2. Exact Weight Packing (W_fp -> block-FWHT -> 1-byte sign+rank W_codes + W_scales).
 *   3. Fused HS-Sobol-SC Linear GEMV/GEMM (K=32 uint32 __popc & K=64 uint64 __popcll):
 *        - 1 byte/weight HBM2 load (4x smaller than FP32, 2x smaller than FP16)
 *        - 132B / 520B Sobol LUT cached in LDS
 *        - Native 1-cycle Vega 20 hardware popcount (v_bcnt_u32_b32)
 *        - Wavefront-64 butterfly shuffle reduction
 *        - Tile-4 over tokens N so each weight byte is reused across up to 4 tokens
 *        - ZERO multipliers in the inner bit-accumulation loop!
 *
 * Compiled via:
 *   hipcc --offload-arch=gfx906 -O3 -shared -fPIC sobol_hip.hip -o libsobol_hip.so
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

// Binary search in sorted threshold array t_sorted[0..K-1]:
// returns exact count r in [0..K] of thresholds strictly less than val.
__device__ __forceinline__ int exact_rank(float val, const float* __restrict__ t_sorted, int K) {
    int lo = 0, hi = K;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (t_sorted[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Wavefront-64 max reduction (float)
__device__ __forceinline__ float wave64_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 32));
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

// Wavefront-64 sum reduction (int32)
__device__ __forceinline__ int wave64_sum(int v) {
    v += __shfl_down(v, 32);
    v += __shfl_down(v, 16);
    v += __shfl_down(v, 8);
    v += __shfl_down(v, 4);
    v += __shfl_down(v, 2);
    v += __shfl_down(v, 1);
    return v;
}

// In-place normalized FWHT in LDS of size B (64 or 128) using 64 threads (1 wavefront!)
__device__ __forceinline__ void lds_fwht_64t(float* s, int B, int lane) {
    // Stage loop: step = 1, 2, 4, ..., B/2
    // With 64 threads and B=128: each thread handles 1 butterfly pair per stage!
    // With 64 threads and B=64 : first 32 threads handle 1 butterfly pair per stage!
    const int n_pairs = B >> 1;
    for (int step = 1; step < B; step <<= 1) {
        __syncthreads();
        if (lane < n_pairs) {
            int blk = lane / step;
            int rem = lane - blk * step;
            int i0 = blk * (step << 1) + rem;
            int i1 = i0 + step;
            float a = s[i0];
            float b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
    }
    __syncthreads();
    const float inv_sqrt_b = rsqrtf(static_cast<float>(B));
    if (lane < B) s[lane] *= inv_sqrt_b;
    if (B == 128) s[lane + 64] *= inv_sqrt_b;
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 1. Fused Activation Encoder: X (N, D) -> Block-FWHT -> (x_pos, x_neg, x_scales)
// Grid: (G, N), Block: (64)  [one wavefront per (token, group)!]
// ---------------------------------------------------------------------------
template <typename InT, typename BitT, int K>
__global__ void fwht_encode_act_kernel(
    const InT* __restrict__ X,
    const float* __restrict__ sign,
    const float* __restrict__ t1_sorted,
    const BitT* __restrict__ lut_x,
    BitT* __restrict__ x_pos,
    BitT* __restrict__ x_neg,
    float* __restrict__ x_scales,
    int N, int D, int B, int rotate
) {
    __shared__ float s_buf[128];
    __shared__ float s_t[K];
    __shared__ BitT  s_lut[K + 1];

    const int lane = threadIdx.x;  // 0..63
    const int g = blockIdx.x;      // 0..G-1
    const int n = blockIdx.y;      // 0..N-1
    const int G = D / B;
    const size_t base = static_cast<size_t>(n) * D + g * B;

    if (lane < K) s_t[lane] = t1_sorted[lane];
    if (lane <= K) s_lut[lane] = lut_x[lane];
    if (K == 64 && lane == 0) s_lut[64] = lut_x[64];
    __syncthreads();

    auto to_f = [](InT v) -> float {
        if constexpr (sizeof(InT) == 2) return __half2float(v);
        else return v;
    };

    if (rotate) {
        if (lane < B) s_buf[lane] = to_f(X[base + lane]) * sign[g * B + lane];
        if (B == 128) s_buf[lane + 64] = to_f(X[base + lane + 64]) * sign[g * B + lane + 64];
        lds_fwht_64t(s_buf, B, lane);
    } else {
        if (lane < B) s_buf[lane] = to_f(X[base + lane]);
        if (B == 128) s_buf[lane + 64] = to_f(X[base + lane + 64]);
        __syncthreads();
    }

    float v0 = (lane < B) ? s_buf[lane] : 0.0f;
    float v1 = (B == 128) ? s_buf[lane + 64] : 0.0f;
    float local_max = fmaxf(fabsf(v0), fabsf(v1));
    float amax = fmaxf(wave64_max(local_max), 1e-8f);
    float inv_s = 1.0f / amax;

    if (lane == 0) x_scales[static_cast<size_t>(n) * G + g] = amax;

    if (lane < B) {
        float u = v0 * inv_s;
        int r = exact_rank(fabsf(u), s_t, K);
        BitT bm = s_lut[r];
        x_pos[base + lane] = (u > 0.0f) ? bm : static_cast<BitT>(0);
        x_neg[base + lane] = (u < 0.0f) ? bm : static_cast<BitT>(0);
    }
    if (B == 128) {
        float u = v1 * inv_s;
        int r = exact_rank(fabsf(u), s_t, K);
        BitT bm = s_lut[r];
        x_pos[base + lane + 64] = (u > 0.0f) ? bm : static_cast<BitT>(0);
        x_neg[base + lane + 64] = (u < 0.0f) ? bm : static_cast<BitT>(0);
    }
}

// ---------------------------------------------------------------------------
// 2. Weight Packer: W (O, D) -> Block-FWHT -> W_codes uint8[O, D] + W_scales float[O, G]
//    code byte: bit 7 = sign (1 if negative), bits 0..6 = exact rank r in [0..K]
// Grid: (G, O), Block: (64)
// ---------------------------------------------------------------------------
template <typename InT, int K>
__global__ void pack_weights_kernel(
    const InT* __restrict__ W,
    const float* __restrict__ sign,
    const float* __restrict__ t2_sorted,
    uint8_t* __restrict__ W_codes,
    float* __restrict__ W_scales,
    int O, int D, int B, int rotate
) {
    __shared__ float s_buf[128];
    __shared__ float s_t[K];

    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int o = blockIdx.y;
    const int G = D / B;
    const size_t base = static_cast<size_t>(o) * D + g * B;

    if (lane < K) s_t[lane] = t2_sorted[lane];
    __syncthreads();

    auto to_f = [](InT v) -> float {
        if constexpr (sizeof(InT) == 2) return __half2float(v);
        else return v;
    };

    if (rotate) {
        if (lane < B) s_buf[lane] = to_f(W[base + lane]) * sign[g * B + lane];
        if (B == 128) s_buf[lane + 64] = to_f(W[base + lane + 64]) * sign[g * B + lane + 64];
        lds_fwht_64t(s_buf, B, lane);
    } else {
        if (lane < B) s_buf[lane] = to_f(W[base + lane]);
        if (B == 128) s_buf[lane + 64] = to_f(W[base + lane + 64]);
        __syncthreads();
    }

    float v0 = (lane < B) ? s_buf[lane] : 0.0f;
    float v1 = (B == 128) ? s_buf[lane + 64] : 0.0f;
    float amax = fmaxf(wave64_max(fmaxf(fabsf(v0), fabsf(v1))), 1e-8f);
    float inv_s = 1.0f / amax;

    if (lane == 0) W_scales[static_cast<size_t>(o) * G + g] = amax;

    if (lane < B) {
        float u = v0 * inv_s;
        int r = exact_rank(fabsf(u), s_t, K);
        uint8_t sgn = (u < 0.0f) ? 0x80u : 0x00u;
        W_codes[base + lane] = static_cast<uint8_t>(sgn | (r & 0x7F));
    }
    if (B == 128) {
        float u = v1 * inv_s;
        int r = exact_rank(fabsf(u), s_t, K);
        uint8_t sgn = (u < 0.0f) ? 0x80u : 0x00u;
        W_codes[base + lane + 64] = static_cast<uint8_t>(sgn | (r & 0x7F));
    }
}

// Wavefront-64 float sum reduction (ONLY called ONCE at the end of the row!)
__device__ __forceinline__ float wave64_sum_f(float v) {
    v += __shfl_down(v, 32);
    v += __shfl_down(v, 16);
    v += __shfl_down(v, 8);
    v += __shfl_down(v, 4);
    v += __shfl_down(v, 2);
    v += __shfl_down(v, 1);
    return v;
}

// ---------------------------------------------------------------------------
// 3A. Ultra-Fast N=1 Decode GEMV Kernel (Vectorized uint16_t / 128B coalesced HBM2 loads,
//     ZERO inner-loop shuffles, 1 single wave64_sum_f at end of row!)
// Grid: ((O + 3)/4), Block: (256)
// ---------------------------------------------------------------------------
template <typename OutT, typename BitT, int K>
__global__ void sobol_gemv_n1_kernel(
    const BitT* __restrict__ x_pos,
    const BitT* __restrict__ x_neg,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ W_codes,
    const float* __restrict__ W_scales,
    const OutT* __restrict__ bias,
    const BitT* __restrict__ lut_w,
    OutT* __restrict__ Y,
    int O, int D, int B
) {
    __shared__ BitT s_lut[K + 1];
    const int tid = threadIdx.x;
    if (tid <= K) s_lut[tid] = lut_w[tid];
    __syncthreads();

    const int wave_id = tid >> 6;   // 0..3
    const int lane = tid & 63;      // 0..63
    const int o = blockIdx.x * 4 + wave_id;
    if (o >= O) return;

    const int G = D / B;
    const float inv_K = 1.0f / static_cast<float>(K);
    const uint8_t* w_row = W_codes + static_cast<size_t>(o) * D;
    const float*   ws_row = W_scales + static_cast<size_t>(o) * G;

    auto pop = [](BitT v) -> int {
        if constexpr (sizeof(BitT) == 4) return __popc(v);
        else return __popcll(v);
    };

    float acc = 0.0f;

    if (B == 128) {
        // 64 lanes x uint16_t (2 consecutive bytes) = 128B single coalesced HBM2 load per group!
        const uint16_t* w16_row = reinterpret_cast<const uint16_t*>(w_row);
        for (int g = 0; g < G; ++g) {
            const float sc = ws_row[g] * x_scales[g] * inv_K;
            uint16_t pair = w16_row[g * 64 + lane];
            uint8_t c0 = static_cast<uint8_t>(pair & 0xFFu);
            uint8_t c1 = static_cast<uint8_t>(pair >> 8);
            BitT bw0 = s_lut[c0 & 0x7F];
            BitT bw1 = s_lut[c1 & 0x7F];
            int j0 = g * 128 + lane * 2;
            int d0 = pop(x_pos[j0] & bw0) - pop(x_neg[j0] & bw0);
            int d1 = pop(x_pos[j0 + 1] & bw1) - pop(x_neg[j0 + 1] & bw1);
            if (c0 & 0x80) d0 = -d0;
            if (c1 & 0x80) d1 = -d1;
            acc = fmaf(static_cast<float>(d0 + d1), sc, acc);
        }
    } else {
        for (int g = 0; g < G; ++g) {
            const float sc = ws_row[g] * x_scales[g] * inv_K;
            int j0 = g * 64 + lane;
            uint8_t c0 = w_row[j0];
            BitT bw0 = s_lut[c0 & 0x7F];
            int d0 = pop(x_pos[j0] & bw0) - pop(x_neg[j0] & bw0);
            if (c0 & 0x80) d0 = -d0;
            acc = fmaf(static_cast<float>(d0), sc, acc);
        }
    }

    float total = wave64_sum_f(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            if constexpr (sizeof(OutT) == 2) total += __half2float(bias[o]);
            else total += bias[o];
        }
        if constexpr (sizeof(OutT) == 2) Y[o] = __float2half(total);
        else Y[o] = total;
    }
}

// ---------------------------------------------------------------------------
// 3B. LDS-Tiled Batched HS-Sobol-SC Linear GEMM Kernel
//     - Caches TILE_N=8 token bitstreams (x_pos, x_neg, x_scales) in LDS once per group
//     - 4 waves x 2 output rows/wave = 8 output rows reuse the same LDS activation tile (8x less HBM2 X traffic!)
//     - Each 1-byte weight code is reused across 8 tokens in VGPRs (8x less HBM2 W traffic!)
//     - ZERO inner-loop shuffles, native 1-cycle __popc / __popcll
// Grid: ((O + 7)/8, (N + 7)/8), Block: (256)
// ---------------------------------------------------------------------------
template <typename OutT, typename BitT, int K>
__global__ void sobol_linear_kernel(
    const BitT* __restrict__ x_pos,
    const BitT* __restrict__ x_neg,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ W_codes,
    const float* __restrict__ W_scales,
    const OutT* __restrict__ bias,
    const BitT* __restrict__ lut_w,
    OutT* __restrict__ Y,
    int N, int O, int D, int B
) {
    __shared__ BitT  s_lut[K + 1];
    __shared__ BitT  s_xp[8][128];
    __shared__ BitT  s_xn[8][128];
    __shared__ float s_xsc[8];

    const int tid = threadIdx.x;    // 0..255
    if (tid <= K) s_lut[tid] = lut_w[tid];
    __syncthreads();

    const int wave_id = tid >> 6;   // 0..3
    const int lane = tid & 63;      // 0..63
    const int o0 = blockIdx.x * 8 + wave_id * 2;
    const int o1 = o0 + 1;
    const bool has_o0 = (o0 < O);
    const bool has_o1 = (o1 < O);
    const int n0 = blockIdx.y * 8;
    const int n_rem = min(8, N - n0);
    const int G = D / B;
    const float inv_K = 1.0f / static_cast<float>(K);

    const uint8_t*  w_row0  = has_o0 ? (W_codes  + static_cast<size_t>(o0) * D) : nullptr;
    const uint8_t*  w_row1  = has_o1 ? (W_codes  + static_cast<size_t>(o1) * D) : nullptr;
    const uint16_t* w16_0   = reinterpret_cast<const uint16_t*>(w_row0);
    const uint16_t* w16_1   = reinterpret_cast<const uint16_t*>(w_row1);
    const float*    ws_row0 = has_o0 ? (W_scales + static_cast<size_t>(o0) * G) : nullptr;
    const float*    ws_row1 = has_o1 ? (W_scales + static_cast<size_t>(o1) * G) : nullptr;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto pop = [](BitT v) -> int {
        if constexpr (sizeof(BitT) == 4) return __popc(v);
        else return __popcll(v);
    };

    const int ld_half = tid >> 7;   // 0 -> x_pos, 1 -> x_neg
    const int ld_d    = tid & 127;  // 0..127

    for (int g = 0; g < G; ++g) {
        // Cooperatively load x_pos, x_neg, and x_scales for this group into LDS (100% coalesced)
        if (tid < n_rem) {
            s_xsc[tid] = x_scales[static_cast<size_t>(n0 + tid) * G + g];
        }
        if (ld_d < B) {
            const int g_off = g * B + ld_d;
            if (ld_half == 0) {
                for (int t = 0; t < n_rem; ++t) {
                    s_xp[t][ld_d] = x_pos[static_cast<size_t>(n0 + t) * D + g_off];
                }
            } else {
                for (int t = 0; t < n_rem; ++t) {
                    s_xn[t][ld_d] = x_neg[static_cast<size_t>(n0 + t) * D + g_off];
                }
            }
        }
        __syncthreads();

        if (B == 128) {
            const int l0 = lane * 2;
            const int l1 = l0 + 1;
            if (has_o0) {
                const float ws0 = ws_row0[g] * inv_K;
                uint16_t pair = w16_0[g * 64 + lane];
                uint8_t c0 = static_cast<uint8_t>(pair & 0xFFu);
                uint8_t c1 = static_cast<uint8_t>(pair >> 8);
                BitT bw0 = s_lut[c0 & 0x7F];
                BitT bw1 = s_lut[c1 & 0x7F];
                int s0 = (c0 & 0x80) ? -1 : 1;
                int s1 = (c1 & 0x80) ? -1 : 1;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < n_rem) {
                        int d = s0 * (pop(s_xp[t][l0] & bw0) - pop(s_xn[t][l0] & bw0))
                              + s1 * (pop(s_xp[t][l1] & bw1) - pop(s_xn[t][l1] & bw1));
                        acc0[t] = fmaf(static_cast<float>(d), ws0 * s_xsc[t], acc0[t]);
                    }
                }
            }
            if (has_o1) {
                const float ws1 = ws_row1[g] * inv_K;
                uint16_t pair = w16_1[g * 64 + lane];
                uint8_t c0 = static_cast<uint8_t>(pair & 0xFFu);
                uint8_t c1 = static_cast<uint8_t>(pair >> 8);
                BitT bw0 = s_lut[c0 & 0x7F];
                BitT bw1 = s_lut[c1 & 0x7F];
                int s0 = (c0 & 0x80) ? -1 : 1;
                int s1 = (c1 & 0x80) ? -1 : 1;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < n_rem) {
                        int d = s0 * (pop(s_xp[t][l0] & bw0) - pop(s_xn[t][l0] & bw0))
                              + s1 * (pop(s_xp[t][l1] & bw1) - pop(s_xn[t][l1] & bw1));
                        acc1[t] = fmaf(static_cast<float>(d), ws1 * s_xsc[t], acc1[t]);
                    }
                }
            }
        } else {
            if (has_o0) {
                const float ws0 = ws_row0[g] * inv_K;
                uint8_t c0 = w_row0[g * 64 + lane];
                BitT bw0 = s_lut[c0 & 0x7F];
                int s0 = (c0 & 0x80) ? -1 : 1;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < n_rem) {
                        int d = s0 * (pop(s_xp[t][lane] & bw0) - pop(s_xn[t][lane] & bw0));
                        acc0[t] = fmaf(static_cast<float>(d), ws0 * s_xsc[t], acc0[t]);
                    }
                }
            }
            if (has_o1) {
                const float ws1 = ws_row1[g] * inv_K;
                uint8_t c0 = w_row1[g * 64 + lane];
                BitT bw0 = s_lut[c0 & 0x7F];
                int s0 = (c0 & 0x80) ? -1 : 1;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < n_rem) {
                        int d = s0 * (pop(s_xp[t][lane] & bw0) - pop(s_xn[t][lane] & bw0));
                        acc1[t] = fmaf(static_cast<float>(d), ws1 * s_xsc[t], acc1[t]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (has_o0) {
        float bval = 0.0f;
        if (lane == 0 && bias != nullptr) {
            if constexpr (sizeof(OutT) == 2) bval = __half2float(bias[o0]);
            else bval = bias[o0];
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n_rem) {
                float tot = wave64_sum_f(acc0[t]);
                if (lane == 0) {
                    tot += bval;
                    if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(n0 + t) * O + o0] = __float2half(tot);
                    else Y[static_cast<size_t>(n0 + t) * O + o0] = tot;
                }
            }
        }
    }
    if (has_o1) {
        float bval = 0.0f;
        if (lane == 0 && bias != nullptr) {
            if constexpr (sizeof(OutT) == 2) bval = __half2float(bias[o1]);
            else bval = bias[o1];
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n_rem) {
                float tot = wave64_sum_f(acc1[t]);
                if (lane == 0) {
                    tot += bval;
                    if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(n0 + t) * O + o1] = __float2half(tot);
                    else Y[static_cast<size_t>(n0 + t) * O + o1] = tot;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Same-Code Integer Control & Full 8-Bit W8A8 Kernels (1 byte/weight, identical
//    Block-FWHT + group-128 scales + 128B coalesced HBM2 loads + wave64 reduction!)
//    Isolates Sobol AND+popcount arithmetic from 1-byte weight compression & dispatch.
// ---------------------------------------------------------------------------
template <typename InT, int K>
__global__ void fwht_encode_rank_int_kernel(
    const InT* __restrict__ X,
    const float* __restrict__ sign,
    const float* __restrict__ t1_sorted,
    int8_t* __restrict__ x_ranks,
    float* __restrict__ x_scales,
    int N, int D, int B, int rotate
) {
    __shared__ float s_buf[128];
    __shared__ float s_t[K];
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int n = blockIdx.y;
    const int G = D / B;
    const size_t base = static_cast<size_t>(n) * D + g * B;

    if (lane < K) s_t[lane] = t1_sorted[lane];
    __syncthreads();

    auto to_f = [](InT v) -> float {
        if constexpr (sizeof(InT) == 2) return __half2float(v);
        else return v;
    };

    if (rotate) {
        if (lane < B) s_buf[lane] = to_f(X[base + lane]) * sign[g * B + lane];
        if (B == 128) s_buf[lane + 64] = to_f(X[base + lane + 64]) * sign[g * B + lane + 64];
        lds_fwht_64t(s_buf, B, lane);
    } else {
        if (lane < B) s_buf[lane] = to_f(X[base + lane]);
        if (B == 128) s_buf[lane + 64] = to_f(X[base + lane + 64]);
        __syncthreads();
    }

    float v0 = (lane < B) ? s_buf[lane] : 0.0f;
    float v1 = (B == 128) ? s_buf[lane + 64] : 0.0f;
    float amax = fmaxf(wave64_max(fmaxf(fabsf(v0), fabsf(v1))), 1e-8f);
    float inv_s = 1.0f / amax;
    if (lane == 0) x_scales[static_cast<size_t>(n) * G + g] = amax;

    if (lane < B) {
        float u = v0 * inv_s;
        int r = exact_rank(fabsf(u), s_t, K);
        x_ranks[base + lane] = static_cast<int8_t>((u < 0.0f) ? -r : r);
    }
    if (B == 128) {
        float u = v1 * inv_s;
        int r = exact_rank(fabsf(u), s_t, K);
        x_ranks[base + lane + 64] = static_cast<int8_t>((u < 0.0f) ? -r : r);
    }
}

// Same-code integer GEMV (N=1): consumes the EXACT SAME 1-byte W_codes as Sobol!
template <typename OutT, int K>
__global__ void rank_int_gemv_n1_kernel(
    const int8_t* __restrict__ x_ranks,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ W_codes,
    const float* __restrict__ W_scales,
    const OutT* __restrict__ bias,
    OutT* __restrict__ Y,
    int O, int D, int B
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int o = blockIdx.x * 4 + wave_id;
    if (o >= O) return;

    const int G = D / B;
    const float inv_K2 = 1.0f / static_cast<float>(K * K);
    const uint8_t* w_row = W_codes + static_cast<size_t>(o) * D;
    const float*   ws_row = W_scales + static_cast<size_t>(o) * G;
    float acc = 0.0f;

    if (B == 128) {
        const uint16_t* w16_row = reinterpret_cast<const uint16_t*>(w_row);
        const int16_t*  x16_row = reinterpret_cast<const int16_t*>(x_ranks);
        for (int g = 0; g < G; ++g) {
            const float sc = ws_row[g] * x_scales[g] * inv_K2;
            uint16_t wpair = w16_row[g * 64 + lane];
            uint16_t xpair = static_cast<uint16_t>(x16_row[g * 64 + lane]);
            uint8_t c0 = static_cast<uint8_t>(wpair & 0xFFu);
            uint8_t c1 = static_cast<uint8_t>(wpair >> 8);
            int w0 = (c0 & 0x80) ? -static_cast<int>(c0 & 0x7F) : static_cast<int>(c0 & 0x7F);
            int w1 = (c1 & 0x80) ? -static_cast<int>(c1 & 0x7F) : static_cast<int>(c1 & 0x7F);
            int x0 = static_cast<int>(static_cast<int8_t>(xpair & 0xFFu));
            int x1 = static_cast<int>(static_cast<int8_t>(xpair >> 8));
            acc = fmaf(static_cast<float>(x0 * w0 + x1 * w1), sc, acc);
        }
    } else {
        for (int g = 0; g < G; ++g) {
            const float sc = ws_row[g] * x_scales[g] * inv_K2;
            int j0 = g * 64 + lane;
            uint8_t c0 = w_row[j0];
            int w0 = (c0 & 0x80) ? -static_cast<int>(c0 & 0x7F) : static_cast<int>(c0 & 0x7F);
            int x0 = static_cast<int>(x_ranks[j0]);
            acc = fmaf(static_cast<float>(x0 * w0), sc, acc);
        }
    }

    float total = wave64_sum_f(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            if constexpr (sizeof(OutT) == 2) total += __half2float(bias[o]);
            else total += bias[o];
        }
        if constexpr (sizeof(OutT) == 2) Y[o] = __float2half(total);
        else Y[o] = total;
    }
}

// Standard uniform H-W8A8 INT8 packer + encoder + N=1 GEMV (same 1 byte/weight!)
template <typename InT>
__global__ void pack_w8_kernel(
    const InT* __restrict__ W,
    const float* __restrict__ sign,
    int8_t* __restrict__ W_q,
    float* __restrict__ W_scales,
    int O, int D, int B, int rotate
) {
    __shared__ float s_buf[128];
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int o = blockIdx.y;
    const int G = D / B;
    const size_t base = static_cast<size_t>(o) * D + g * B;

    auto to_f = [](InT v) -> float {
        if constexpr (sizeof(InT) == 2) return __half2float(v);
        else return v;
    };

    if (rotate) {
        if (lane < B) s_buf[lane] = to_f(W[base + lane]) * sign[g * B + lane];
        if (B == 128) s_buf[lane + 64] = to_f(W[base + lane + 64]) * sign[g * B + lane + 64];
        lds_fwht_64t(s_buf, B, lane);
    } else {
        if (lane < B) s_buf[lane] = to_f(W[base + lane]);
        if (B == 128) s_buf[lane + 64] = to_f(W[base + lane + 64]);
        __syncthreads();
    }

    float v0 = (lane < B) ? s_buf[lane] : 0.0f;
    float v1 = (B == 128) ? s_buf[lane + 64] : 0.0f;
    float amax = fmaxf(wave64_max(fmaxf(fabsf(v0), fabsf(v1))), 1e-8f);
    float sc = 127.0f / amax;
    if (lane == 0) W_scales[static_cast<size_t>(o) * G + g] = amax / 127.0f;
    if (lane < B) W_q[base + lane] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v0 * sc))));
    if (B == 128) W_q[base + lane + 64] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v1 * sc))));
}

template <typename InT>
__global__ void fwht_encode_a8_kernel(
    const InT* __restrict__ X,
    const float* __restrict__ sign,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scales,
    int N, int D, int B, int rotate
) {
    __shared__ float s_buf[128];
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int n = blockIdx.y;
    const int G = D / B;
    const size_t base = static_cast<size_t>(n) * D + g * B;

    auto to_f = [](InT v) -> float {
        if constexpr (sizeof(InT) == 2) return __half2float(v);
        else return v;
    };

    if (rotate) {
        if (lane < B) s_buf[lane] = to_f(X[base + lane]) * sign[g * B + lane];
        if (B == 128) s_buf[lane + 64] = to_f(X[base + lane + 64]) * sign[g * B + lane + 64];
        lds_fwht_64t(s_buf, B, lane);
    } else {
        if (lane < B) s_buf[lane] = to_f(X[base + lane]);
        if (B == 128) s_buf[lane + 64] = to_f(X[base + lane + 64]);
        __syncthreads();
    }

    float v0 = (lane < B) ? s_buf[lane] : 0.0f;
    float v1 = (B == 128) ? s_buf[lane + 64] : 0.0f;
    float amax = fmaxf(wave64_max(fmaxf(fabsf(v0), fabsf(v1))), 1e-8f);
    float sc = 127.0f / amax;
    if (lane == 0) X_scales[static_cast<size_t>(n) * G + g] = amax / 127.0f;
    if (lane < B) X_q[base + lane] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v0 * sc))));
    if (B == 128) X_q[base + lane + 64] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v1 * sc))));
}

template <typename OutT>
__global__ void w8a8_gemv_n1_kernel(
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_scales,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ W_scales,
    const OutT* __restrict__ bias,
    OutT* __restrict__ Y,
    int O, int D, int B
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int o = blockIdx.x * 4 + wave_id;
    if (o >= O) return;

    const int G = D / B;
    const int8_t* w_row = W_q + static_cast<size_t>(o) * D;
    const float*  ws_row = W_scales + static_cast<size_t>(o) * G;
    float acc = 0.0f;

    if (B == 128) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w_row);
        const uint16_t* x16 = reinterpret_cast<const uint16_t*>(X_q);
        for (int g = 0; g < G; ++g) {
            const float sc = ws_row[g] * X_scales[g];
            uint16_t wp = w16[g * 64 + lane];
            uint16_t xp = x16[g * 64 + lane];
            int w0 = static_cast<int>(static_cast<int8_t>(wp & 0xFFu));
            int w1 = static_cast<int>(static_cast<int8_t>(wp >> 8));
            int x0 = static_cast<int>(static_cast<int8_t>(xp & 0xFFu));
            int x1 = static_cast<int>(static_cast<int8_t>(xp >> 8));
            acc = fmaf(static_cast<float>(x0 * w0 + x1 * w1), sc, acc);
        }
    } else {
        for (int g = 0; g < G; ++g) {
            const float sc = ws_row[g] * X_scales[g];
            int j0 = g * 64 + lane;
            acc = fmaf(static_cast<float>(static_cast<int>(X_q[j0]) * static_cast<int>(w_row[j0])), sc, acc);
        }
    }

    float total = wave64_sum_f(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            if constexpr (sizeof(OutT) == 2) total += __half2float(bias[o]);
            else total += bias[o];
        }
        if constexpr (sizeof(OutT) == 2) Y[o] = __float2half(total);
        else Y[o] = total;
    }
}

// Batched fallback (N>1) for W8A8 / Same-Code Int: tile over 8 tokens using LDS
template <typename OutT, bool IS_SIGNMAG, int K_DIV>
__global__ void int8_linear_batched_kernel(
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_scales,
    const uint8_t* __restrict__ W_raw,
    const float* __restrict__ W_scales,
    const OutT* __restrict__ bias,
    OutT* __restrict__ Y,
    int N, int O, int D, int B
) {
    __shared__ int8_t s_xq[8][128];
    __shared__ float  s_xsc[8];

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int o0 = blockIdx.x * 8 + wave_id * 2;
    const int o1 = o0 + 1;
    const bool has_o0 = (o0 < O);
    const bool has_o1 = (o1 < O);
    const int n0 = blockIdx.y * 8;
    const int n_rem = min(8, N - n0);
    const int G = D / B;
    const float inv_div = IS_SIGNMAG ? (1.0f / static_cast<float>(K_DIV * K_DIV)) : 1.0f;

    const uint8_t* w_row0 = has_o0 ? (W_raw + static_cast<size_t>(o0) * D) : nullptr;
    const uint8_t* w_row1 = has_o1 ? (W_raw + static_cast<size_t>(o1) * D) : nullptr;
    const float*   ws0    = has_o0 ? (W_scales + static_cast<size_t>(o0) * G) : nullptr;
    const float*   ws1    = has_o1 ? (W_scales + static_cast<size_t>(o1) * G) : nullptr;

    float acc0[8] = {0}, acc1[8] = {0};
    auto decode_w = [](uint8_t c) -> int {
        if constexpr (IS_SIGNMAG) return (c & 0x80) ? -static_cast<int>(c & 0x7F) : static_cast<int>(c & 0x7F);
        else return static_cast<int>(static_cast<int8_t>(c));
    };

    for (int g = 0; g < G; ++g) {
        if (tid < n_rem) s_xsc[tid] = X_scales[static_cast<size_t>(n0 + tid) * G + g];
        if (tid < 128 && tid < B) {
            for (int t = 0; t < n_rem; ++t)
                s_xq[t][tid] = X_q[static_cast<size_t>(n0 + t) * D + g * B + tid];
        }
        __syncthreads();

        if (B == 128) {
            const int l0 = lane * 2, l1 = l0 + 1;
            if (has_o0) {
                uint16_t wp = reinterpret_cast<const uint16_t*>(w_row0)[g * 64 + lane];
                int w0 = decode_w(wp & 0xFFu), w1 = decode_w(wp >> 8);
                float s = ws0[g] * inv_div;
                #pragma unroll
                for (int t = 0; t < 8; ++t) if (t < n_rem)
                    acc0[t] = fmaf(static_cast<float>(int(s_xq[t][l0]) * w0 + int(s_xq[t][l1]) * w1), s * s_xsc[t], acc0[t]);
            }
            if (has_o1) {
                uint16_t wp = reinterpret_cast<const uint16_t*>(w_row1)[g * 64 + lane];
                int w0 = decode_w(wp & 0xFFu), w1 = decode_w(wp >> 8);
                float s = ws1[g] * inv_div;
                #pragma unroll
                for (int t = 0; t < 8; ++t) if (t < n_rem)
                    acc1[t] = fmaf(static_cast<float>(int(s_xq[t][l0]) * w0 + int(s_xq[t][l1]) * w1), s * s_xsc[t], acc1[t]);
            }
        } else {
            if (has_o0) {
                int w0 = decode_w(w_row0[g * 64 + lane]);
                float s = ws0[g] * inv_div;
                #pragma unroll
                for (int t = 0; t < 8; ++t) if (t < n_rem)
                    acc0[t] = fmaf(static_cast<float>(int(s_xq[t][lane]) * w0), s * s_xsc[t], acc0[t]);
            }
            if (has_o1) {
                int w0 = decode_w(w_row1[g * 64 + lane]);
                float s = ws1[g] * inv_div;
                #pragma unroll
                for (int t = 0; t < 8; ++t) if (t < n_rem)
                    acc1[t] = fmaf(static_cast<float>(int(s_xq[t][lane]) * w0), s * s_xsc[t], acc1[t]);
            }
        }
        __syncthreads();
    }

    auto store = [&](int o, float* acc) {
        float bval = 0.0f;
        if (lane == 0 && bias != nullptr) {
            if constexpr (sizeof(OutT) == 2) bval = __half2float(bias[o]);
            else bval = bias[o];
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) if (t < n_rem) {
            float tot = wave64_sum_f(acc[t]);
            if (lane == 0) {
                tot += bval;
                if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(n0 + t) * O + o] = __float2half(tot);
                else Y[static_cast<size_t>(n0 + t) * O + o] = tot;
            }
        }
    };
    if (has_o0) store(o0, acc0);
    if (has_o1) store(o1, acc1);
}

// ---------------------------------------------------------------------------
// C ABI entrypoints (called cleanly from Python via ctypes + torch data_ptr)
// ---------------------------------------------------------------------------
extern "C" {

void hip_rank_int_linear(
    const void* X, const float* sign, const float* t1_sorted,
    const uint8_t* W_codes, const float* W_scales, const void* bias,
    int8_t* x_rank_buf, float* x_scales_buf, void* Y,
    int N, int O, int D, int B, int K, int rotate, int is_fp16, hipStream_t stream
) {
    dim3 enc_grid(D / B, N), enc_block(64);
    dim3 gemv_grid((O + 3) / 4), gemm_grid((O + 7) / 8, (N + 7) / 8), gemm_block(256);
    if (K == 32) {
        if (is_fp16) {
            hipLaunchKernelGGL((fwht_encode_rank_int_kernel<__half, 32>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const __half*>(X), sign, t1_sorted, x_rank_buf, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((rank_int_gemv_n1_kernel<__half, 32>), gemv_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((int8_linear_batched_kernel<__half, true, 32>), gemm_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(Y), N, O, D, B);
        } else {
            hipLaunchKernelGGL((fwht_encode_rank_int_kernel<float, 32>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const float*>(X), sign, t1_sorted, x_rank_buf, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((rank_int_gemv_n1_kernel<float, 32>), gemv_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((int8_linear_batched_kernel<float, true, 32>), gemm_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(Y), N, O, D, B);
        }
    } else if (K == 64) {
        if (is_fp16) {
            hipLaunchKernelGGL((fwht_encode_rank_int_kernel<__half, 64>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const __half*>(X), sign, t1_sorted, x_rank_buf, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((rank_int_gemv_n1_kernel<__half, 64>), gemv_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((int8_linear_batched_kernel<__half, true, 64>), gemm_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(Y), N, O, D, B);
        } else {
            hipLaunchKernelGGL((fwht_encode_rank_int_kernel<float, 64>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const float*>(X), sign, t1_sorted, x_rank_buf, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((rank_int_gemv_n1_kernel<float, 64>), gemv_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((int8_linear_batched_kernel<float, true, 64>), gemm_grid, gemm_block, 0, stream,
                                   x_rank_buf, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(Y), N, O, D, B);
        }
    }
}

void hip_pack_w8(
    const void* W, const float* sign, int8_t* W_q, float* W_scales,
    int O, int D, int B, int rotate, int is_fp16, hipStream_t stream
) {
    dim3 grid(D / B, O), block(64);
    if (is_fp16) hipLaunchKernelGGL((pack_w8_kernel<__half>), grid, block, 0, stream,
                                    reinterpret_cast<const __half*>(W), sign, W_q, W_scales, O, D, B, rotate);
    else         hipLaunchKernelGGL((pack_w8_kernel<float>),  grid, block, 0, stream,
                                    reinterpret_cast<const float*>(W),  sign, W_q, W_scales, O, D, B, rotate);
}

void hip_w8a8_linear(
    const void* X, const float* sign,
    const int8_t* W_q, const float* W_scales, const void* bias,
    int8_t* x_q_buf, float* x_scales_buf, void* Y,
    int N, int O, int D, int B, int rotate, int is_fp16, hipStream_t stream
) {
    dim3 enc_grid(D / B, N), enc_block(64);
    dim3 gemv_grid((O + 3) / 4), gemm_grid((O + 7) / 8, (N + 7) / 8), gemm_block(256);
    if (is_fp16) {
        hipLaunchKernelGGL((fwht_encode_a8_kernel<__half>), enc_grid, enc_block, 0, stream,
                           reinterpret_cast<const __half*>(X), sign, x_q_buf, x_scales_buf, N, D, B, rotate);
        if (N == 1)
            hipLaunchKernelGGL((w8a8_gemv_n1_kernel<__half>), gemv_grid, gemm_block, 0, stream,
                               x_q_buf, x_scales_buf, W_q, W_scales, reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(Y), O, D, B);
        else
            hipLaunchKernelGGL((int8_linear_batched_kernel<__half, false, 1>), gemm_grid, gemm_block, 0, stream,
                               x_q_buf, x_scales_buf, reinterpret_cast<const uint8_t*>(W_q), W_scales, reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(Y), N, O, D, B);
    } else {
        hipLaunchKernelGGL((fwht_encode_a8_kernel<float>), enc_grid, enc_block, 0, stream,
                           reinterpret_cast<const float*>(X), sign, x_q_buf, x_scales_buf, N, D, B, rotate);
        if (N == 1)
            hipLaunchKernelGGL((w8a8_gemv_n1_kernel<float>), gemv_grid, gemm_block, 0, stream,
                               x_q_buf, x_scales_buf, W_q, W_scales, reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(Y), O, D, B);
        else
            hipLaunchKernelGGL((int8_linear_batched_kernel<float, false, 1>), gemm_grid, gemm_block, 0, stream,
                               x_q_buf, x_scales_buf, reinterpret_cast<const uint8_t*>(W_q), W_scales, reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(Y), N, O, D, B);
    }
}

void hip_pack_weights(
    const void* W, const float* sign, const float* t2_sorted,
    uint8_t* W_codes, float* W_scales,
    int O, int D, int B, int K, int rotate, int is_fp16, hipStream_t stream
) {
    dim3 grid(D / B, O);
    dim3 block(64);
    if (K == 32) {
        if (is_fp16) hipLaunchKernelGGL((pack_weights_kernel<__half, 32>), grid, block, 0, stream,
                                        reinterpret_cast<const __half*>(W), sign, t2_sorted, W_codes, W_scales, O, D, B, rotate);
        else         hipLaunchKernelGGL((pack_weights_kernel<float, 32>),  grid, block, 0, stream,
                                        reinterpret_cast<const float*>(W),  sign, t2_sorted, W_codes, W_scales, O, D, B, rotate);
    } else if (K == 64) {
        if (is_fp16) hipLaunchKernelGGL((pack_weights_kernel<__half, 64>), grid, block, 0, stream,
                                        reinterpret_cast<const __half*>(W), sign, t2_sorted, W_codes, W_scales, O, D, B, rotate);
        else         hipLaunchKernelGGL((pack_weights_kernel<float, 64>),  grid, block, 0, stream,
                                        reinterpret_cast<const float*>(W),  sign, t2_sorted, W_codes, W_scales, O, D, B, rotate);
    }
}

void hip_sobol_linear(
    const void* X, const float* sign,
    const float* t1_sorted, const void* lut_x, const void* lut_w,
    const uint8_t* W_codes, const float* W_scales, const void* bias,
    void* x_pos_buf, void* x_neg_buf, float* x_scales_buf,
    void* Y,
    int N, int O, int D, int B, int K, int rotate, int is_fp16, hipStream_t stream
) {
    dim3 enc_grid(D / B, N);
    dim3 enc_block(64);
    dim3 gemv_grid((O + 3) / 4);
    dim3 gemm_grid((O + 7) / 8, (N + 7) / 8);
    dim3 gemm_block(256);

    if (K == 32) {
        auto* xp = reinterpret_cast<uint32_t*>(x_pos_buf);
        auto* xn = reinterpret_cast<uint32_t*>(x_neg_buf);
        auto* lx = reinterpret_cast<const uint32_t*>(lut_x);
        auto* lw = reinterpret_cast<const uint32_t*>(lut_w);
        if (is_fp16) {
            hipLaunchKernelGGL((fwht_encode_act_kernel<__half, uint32_t, 32>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const __half*>(X), sign, t1_sorted, lx, xp, xn, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((sobol_gemv_n1_kernel<__half, uint32_t, 32>), gemv_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), lw,
                                   reinterpret_cast<__half*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((sobol_linear_kernel<__half, uint32_t, 32>), gemm_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), lw,
                                   reinterpret_cast<__half*>(Y), N, O, D, B);
        } else {
            hipLaunchKernelGGL((fwht_encode_act_kernel<float, uint32_t, 32>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const float*>(X), sign, t1_sorted, lx, xp, xn, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((sobol_gemv_n1_kernel<float, uint32_t, 32>), gemv_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), lw,
                                   reinterpret_cast<float*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((sobol_linear_kernel<float, uint32_t, 32>), gemm_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), lw,
                                   reinterpret_cast<float*>(Y), N, O, D, B);
        }
    } else if (K == 64) {
        auto* xp = reinterpret_cast<uint64_t*>(x_pos_buf);
        auto* xn = reinterpret_cast<uint64_t*>(x_neg_buf);
        auto* lx = reinterpret_cast<const uint64_t*>(lut_x);
        auto* lw = reinterpret_cast<const uint64_t*>(lut_w);
        if (is_fp16) {
            hipLaunchKernelGGL((fwht_encode_act_kernel<__half, uint64_t, 64>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const __half*>(X), sign, t1_sorted, lx, xp, xn, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((sobol_gemv_n1_kernel<__half, uint64_t, 64>), gemv_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), lw,
                                   reinterpret_cast<__half*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((sobol_linear_kernel<__half, uint64_t, 64>), gemm_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const __half*>(bias), lw,
                                   reinterpret_cast<__half*>(Y), N, O, D, B);
        } else {
            hipLaunchKernelGGL((fwht_encode_act_kernel<float, uint64_t, 64>), enc_grid, enc_block, 0, stream,
                               reinterpret_cast<const float*>(X), sign, t1_sorted, lx, xp, xn, x_scales_buf, N, D, B, rotate);
            if (N == 1)
                hipLaunchKernelGGL((sobol_gemv_n1_kernel<float, uint64_t, 64>), gemv_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), lw,
                                   reinterpret_cast<float*>(Y), O, D, B);
            else
                hipLaunchKernelGGL((sobol_linear_kernel<float, uint64_t, 64>), gemm_grid, gemm_block, 0, stream,
                                   xp, xn, x_scales_buf, W_codes, W_scales, reinterpret_cast<const float*>(bias), lw,
                                   reinterpret_cast<float*>(Y), N, O, D, B);
        }
    }
}

} // extern "C"
