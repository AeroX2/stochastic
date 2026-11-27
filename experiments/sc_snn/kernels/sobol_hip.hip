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
// C ABI entrypoints (called cleanly from Python via ctypes + torch data_ptr)
// ---------------------------------------------------------------------------
extern "C" {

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
