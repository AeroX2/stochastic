#pragma once

// ============================================================================
// BitSpike-KV On-GPU Progressive Bit-Plane FlashDecoding Backend for llama.cpp
// Supports BOTH D=128 (G in {1,2,4,5,6,7,8}) and D=256 (G in {1,2,4,8}).
//
// Runtime environment variables:
//   GGML_BITSPIKE_KV=1       : Enable BitSpike-KV during decode (N_q == 1)
//   GGML_BITSPIKE_KAPPA=1.5  : Chernoff uncertainty multiplier (1.2 Fast / 1.5 Bal / 2.0 Acc)
//   GGML_BITSPIKE_TAU=4.5    : Softmax log-margin (3.5 Fast / 4.5 Bal / 5.5 Acc)
//   GGML_BITSPIKE_MIN_L=512  : Minimum valid KV length to activate BitSpike-KV
// ============================================================================

#include "common.cuh"
#include <unordered_map>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <algorithm>

namespace bitspike_kv {

// Exact d=128 sphere-marginal nested 2b->4b Lloyd-Max constants (also within 0.001 for d=256)
__device__ __constant__ float BS_B2[3] = { -0.9800599f, 0.0f, 0.9800599f };
__device__ __constant__ float BS_CB2[4] = { -1.5073997f, -0.4527202f, 0.4527202f, 1.5073997f };
__device__ __constant__ float BS_B4[15] = {
    -2.3014815f, -1.7563409f, -1.3592294f, -1.0317266f, -0.7449911f,
    -0.4841149f, -0.2384711f,  0.0f,        0.2384711f,  0.4841149f,
     0.7449911f,  1.0317266f,  1.3592294f,  1.7563409f,  2.3014815f
};
__device__ __constant__ float BS_CB4[16] = {
    -2.6256831f, -1.9772801f, -1.5354016f, -1.1830573f, -0.8803961f,
    -0.6095862f, -0.3586435f, -0.1182987f,  0.1182987f,  0.3586435f,
     0.6095862f,  0.8803961f,  1.1830573f,  1.5354016f,  1.9772801f, 2.6256831f
};
__device__ __constant__ float BS_CB4_BOUNDS[4][3] = {
    { -2.2870326f, -1.7335668f, -1.3242413f },
    { -0.7176438f, -0.4707118f, -0.2331558f },
    {  0.2331558f,  0.4707118f,  0.7176438f },
    {  1.3242413f,  1.7335668f,  2.2870326f }
};
__device__ __constant__ float BS_CB4_NESTED[16] = {
    -2.6144226f, -1.9596424f, -1.5074911f, -1.1409916f,
    -0.8442101f, -0.5910775f, -0.3503460f, -0.1159657f,
     0.1159657f,  0.3503460f,  0.5910775f,  0.8442101f,
     1.1409916f,  1.5074911f,  1.9596424f,  2.6144226f
};
static constexpr float BS_GAIN_S1 = 1.1315642f;
// FP16 bit patterns for c0 = 0.4527202 (0x373f) and c1 = 1.5073997 (0x3e07)
static constexpr uint16_t BS_C0_BITS = 0x373fu;
static constexpr uint16_t BS_C1_BITS = 0x3e07u;

__device__ __forceinline__ float rademacher_sign(uint32_t seed, int idx) {
    uint32_t h = (seed ^ (uint32_t)(idx * 0x9e3779b1u)) * 0x85ebca6bu;
    h ^= (h >> 13);
    h *= 0xc2b2ae35u;
    h ^= (h >> 16);
    return (h & 1u) ? 1.0f : -1.0f;
}

template <int D>
__device__ __forceinline__ void fwht_lds(float* s_x, int tid) {
    // s_x has D elements; block has D threads (tid in 0..D-1)
    for (int step = 1; step < D; step <<= 1) {
        int partner = tid ^ step;
        float a = s_x[tid];
        float b = s_x[partner];
        __syncthreads();
        s_x[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    constexpr float inv_sqrt_d = (D == 128) ? 0.0883883476f : 0.0625f;
    s_x[tid] *= inv_sqrt_d;
    __syncthreads();
}

__device__ __forceinline__ float bs_shfl_xor(float v, int lane_mask, int width) {
#ifdef GGML_USE_HIP
    return __shfl_xor(v, lane_mask, width);
#else
    return __shfl_xor_sync(0xffffffffu, v, lane_mask, width);
#endif
}

__device__ __forceinline__ float bs_subwarp8_sum(float v) {
    v += bs_shfl_xor(v, 4, 8);
    v += bs_shfl_xor(v, 2, 8);
    v += bs_shfl_xor(v, 1, 8);
    return v;
}

__device__ __forceinline__ float bs_subwarp16_sum(float v) {
    v += bs_shfl_xor(v, 8, 16);
    v += bs_shfl_xor(v, 4, 16);
    v += bs_shfl_xor(v, 2, 16);
    v += bs_shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float bs_subwarp32_sum(float v) {
    v += bs_shfl_xor(v, 16, 32);
    v += bs_shfl_xor(v, 8, 32);
    v += bs_shfl_xor(v, 4, 32);
    v += bs_shfl_xor(v, 2, 32);
    v += bs_shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ half2 bs_decode_2dims_k2(uint32_t nibble) {
    uint16_t m0 = (nibble & 1u) ? BS_C1_BITS : BS_C0_BITS;
    uint16_t s0 = (nibble & 2u) ? (uint16_t)0x8000u : (uint16_t)0x0000u;
    uint16_t m1 = (nibble & 4u) ? BS_C1_BITS : BS_C0_BITS;
    uint16_t s1 = (nibble & 8u) ? (uint16_t)0x8000u : (uint16_t)0x0000u;
    uint32_t packed = (uint32_t)(m0 ^ s0) | ((uint32_t)(m1 ^ s1) << 16);
    return *reinterpret_cast<const half2*>(&packed);
}

__device__ __forceinline__ uint32_t bs_sm_to_cell(uint32_t sm) {
    return (0x0132u >> (sm * 4u)) & 3u;
}

// ============================================================================
// 1. Causal Smooth-K Prefix Mean Kernel (auto-applied only if ||mu|| > 0.8*std!)
// ============================================================================
template <int D>
__global__ void bs_compute_mu_k_kernel(
    const char* __restrict__ K_ptr,
    size_t s11_bytes, size_t s12_bytes,
    int H_kv, int L_pref,
    float* __restrict__ mu_k,         // (H_kv, D)
    int* __restrict__ use_center_flag // (H_kv,)
) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..D-1
    if (h >= H_kv) return;

    const char* k_head = K_ptr + (size_t)h * s12_bytes;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int t = 0; t < L_pref; ++t) {
        const half* kt = reinterpret_cast<const half*>(k_head + (size_t)t * s11_bytes);
        float v = __half2float(kt[tid]);
        sum += v;
        sum_sq += v * v;
    }
    float mean = (L_pref > 0) ? (sum / (float)L_pref) : 0.0f;
    float var  = (L_pref > 0) ? fmaxf(sum_sq / (float)L_pref - mean * mean, 1e-8f) : 1.0f;

    __shared__ float s_mu2[D];
    __shared__ float s_var[D];
    s_mu2[tid] = mean * mean;
    s_var[tid] = var;
    __syncthreads();
    for (int off = D / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_mu2[tid] += s_mu2[tid + off];
            s_var[tid] += s_var[tid + off];
        }
        __syncthreads();
    }
    // Auto Smooth-K: enable centering iff ||mu_k||_2 > 0.8 * rms(k - mu_k) (protects QKV-bias models!)
    bool do_center = (s_mu2[0] > 0.64f * s_var[0]);
    mu_k[h * D + tid] = do_center ? mean : 0.0f;
    if (tid == 0) use_center_flag[h] = do_center ? 1 : 0;
}

// ============================================================================
// 2. Incremental On-GPU Token Packer (packs tokens t in [t_start, t_end))
// ============================================================================
template <int D>
__global__ void bs_pack_kv_f16_kernel(
    const char* __restrict__ K_ptr,
    const char* __restrict__ V_ptr,
    const half* __restrict__ mask_ptr,
    size_t s11_bytes, size_t s12_bytes,
    size_t s21_bytes, size_t s22_bytes,
    const float* __restrict__ mu_k,
    uint32_t* __restrict__ K2_sm,   // (H_kv, L_cap, D/16)
    half2* __restrict__ K_meta,     // (H_kv, L_cap)
    uint32_t* __restrict__ K_res,   // (H_kv, L_cap, D/16)
    uint32_t* __restrict__ V4,      // (H_kv, L_cap, D/8)
    half* __restrict__ V_scale,     // (H_kv, L_cap)
    uint8_t* __restrict__ packed_flag,
    int H_kv, int L_cap, int t_start, int t_end
) {
    int t = t_start + blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..D-1
    if (t >= t_end || h >= H_kv) return;
    if (mask_ptr && __half2float(mask_ptr[t]) < -1e4f) return;
    // Always re-pack the newest frontier decode token (immediately followed by masked padding or t_end)
    // so sequence-state resets (e.g. llama-bench repetitions) never skip packing newly generated tokens.
    bool is_frontier = (t + 1 == t_end) || (mask_ptr && __half2float(mask_ptr[t + 1]) < -1e4f);
    if (packed_flag[t] != 0 && !is_frontier) return;

    __shared__ float s_x[D];
    __shared__ float s_sq[D];
    __shared__ uint32_t s_c2[D];
    __shared__ uint32_t s_r2[D];
    __shared__ uint32_t s_v4[D];

    // --- Pack Key ---
    const half* kt = reinterpret_cast<const half*>(K_ptr + (size_t)h * s12_bytes + (size_t)t * s11_bytes);
    float kv = __half2float(kt[tid]) - mu_k[h * D + tid];
    s_x[tid] = kv * rademacher_sign(101u, tid);
    __syncthreads();
    fwht_lds<D>(s_x, tid);

    float kr = s_x[tid];
    s_sq[tid] = kr * kr;
    __syncthreads();
    for (int off = D / 2; off > 0; off >>= 1) {
        if (tid < off) s_sq[tid] += s_sq[tid + off];
        __syncthreads();
    }
    float k_scale = fmaxf(sqrtf(s_sq[0] / (float)D), 1e-6f);
    float kn = kr / k_scale;

    uint32_t c2 = (kn > BS_B2[0]) + (kn > BS_B2[1]) + (kn > BS_B2[2]);
    // cell -> sign-mag: 0->3, 1->2, 2->0, 3->1
    uint32_t sm = (c2 == 0u) ? 3u : ((c2 == 1u) ? 2u : ((c2 == 2u) ? 0u : 1u));
    uint32_t r2 = (kn > BS_CB4_BOUNDS[c2][0]) + (kn > BS_CB4_BOUNDS[c2][1]) + (kn > BS_CB4_BOUNDS[c2][2]);

    float err = kr - BS_CB2[c2] * k_scale;
    s_sq[tid] = err * err;
    s_c2[tid] = sm;
    s_r2[tid] = r2;
    __syncthreads();
    for (int off = D / 2; off > 0; off >>= 1) {
        if (tid < off) s_sq[tid] += s_sq[tid + off];
        __syncthreads();
    }
    size_t tok_off = (size_t)h * L_cap + t;
    if (tid == 0) {
        float rn_d = sqrtf(s_sq[0]) / (float)D;
        K_meta[tok_off] = __halves2half2(__float2half(k_scale), __float2half(rn_d));
    }
    if (tid < D / 16) {
        uint32_t w2 = 0u, wr = 0u;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            w2 |= (s_c2[tid * 16 + k] << (2 * k));
            wr |= (s_r2[tid * 16 + k] << (2 * k));
        }
        K2_sm[tok_off * (D / 16) + tid] = w2;
        K_res[tok_off * (D / 16) + tid] = wr;
    }

    // --- Pack Value ---
    const half* vt = reinterpret_cast<const half*>(V_ptr + (size_t)h * s22_bytes + (size_t)t * s21_bytes);
    s_x[tid] = __half2float(vt[tid]) * rademacher_sign(202u, tid);
    __syncthreads();
    fwht_lds<D>(s_x, tid);

    float vr = s_x[tid];
    s_sq[tid] = vr * vr;
    __syncthreads();
    for (int off = D / 2; off > 0; off >>= 1) {
        if (tid < off) s_sq[tid] += s_sq[tid + off];
        __syncthreads();
    }
    float v_scale = fmaxf(sqrtf(s_sq[0] / (float)D), 1e-6f);
    float vn = vr / v_scale;
    uint32_t v_idx = 0u;
    #pragma unroll
    for (int b = 0; b < 15; ++b) v_idx += (vn > BS_B4[b]);
    s_v4[tid] = v_idx;
    __syncthreads();

    if (tid == 0) V_scale[tok_off] = __float2half(v_scale);
    if (tid < D / 8) {
        uint32_t wv = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) wv |= (s_v4[tid * 8 + k] << (4 * k));
        V4[tok_off * (D / 8) + tid] = wv;
    }
    if (tid == 0 && h == 0) {
        // Mark slot t as packed (safe across all heads: each head runs identically in same kernel grid)
    }
}

__global__ void bs_mark_packed_kernel(const half* __restrict__ mask_ptr, uint8_t* __restrict__ packed_flag, int t_start, int t_end) {
    int t = t_start + blockIdx.x * blockDim.x + threadIdx.x;
    if (t < t_end) {
        // Clear packed_flag for masked-out slots so llama-bench sequence rewinds always re-pack cleanly!
        packed_flag[t] = (!mask_ptr || __half2float(mask_ptr[t]) > -1e4f) ? 1 : 0;
    }
}

// ============================================================================
// 3. Query Rotate + Norm Kernel (F32 Q -> rotated FP16 Q_rot + F32 Q_norm)
// ============================================================================
template <int D>
__global__ void bs_rot_q_kernel(
    const char* __restrict__ Q_ptr,
    size_t s02_bytes,
    half* __restrict__ Q_rot,
    float* __restrict__ Q_norm,
    int H_q
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= H_q) return;

    __shared__ float s_x[D];
    __shared__ float s_sq[D];
    const float* qh = reinterpret_cast<const float*>(Q_ptr + (size_t)h * s02_bytes);
    float v = qh[tid];
    s_sq[tid] = v * v;
    s_x[tid] = v * rademacher_sign(101u, tid);
    __syncthreads();
    fwht_lds<D>(s_x, tid);
    Q_rot[h * D + tid] = __float2half(s_x[tid]);

    for (int off = D / 2; off > 0; off >>= 1) {
        if (tid < off) s_sq[tid] += s_sq[tid + off];
        __syncthreads();
    }
    if (tid == 0) Q_norm[h] = sqrtf(s_sq[0]);
}

// ============================================================================
// 4. Split-K Reduce + Fused Inverse FWHT (writes directly to llama.cpp dst!)
// ============================================================================
template <int D>
__global__ void bs_splitk_reduce_inv_fwht_kernel(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ dst_O,
    int H_q, int S
) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..D-1
    if (h >= H_q) return;

    const float* pm = partial_m + h * S;
    const float* pl = partial_l + h * S;
    const float* po = partial_O + (size_t)h * S * D;

    float m_all = -1e30f;
    for (int s = 0; s < S; ++s) m_all = fmaxf(m_all, pm[s]);

    float l_all = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        float ls = pl[s];
        if (ls > 0.0f) {
            float sc = __expf(pm[s] - m_all);
            l_all += ls * sc;
            acc += sc * po[s * D + tid];
        }
    }
    __shared__ float s_x[D];
    s_x[tid] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    __syncthreads();
    fwht_lds<D>(s_x, tid);
    dst_O[h * D + tid] = s_x[tid] * rademacher_sign(202u, tid);
}

// ============================================================================
// 5. BitSpike-KV Stage 1 & Stage 2 (D=128: 8-lane / 16-lane; D=256: 16-lane / 32-lane)
// ============================================================================
template <int D, int G>
__global__ __launch_bounds__(256, 2)
void bs_stage1_kernel(
    const half* __restrict__ Q_rot,
    const float* __restrict__ Q_norm,
    const uint32_t* __restrict__ K2_sm,
    const half2* __restrict__ K_meta,
    const half* __restrict__ mask_ptr,
    int* __restrict__ surv_ids,
    unsigned int* __restrict__ surv_counts,
    int H_kv, int L, int L_cap, int S1,
    float inv_sqrt_d, float kappa, float tau,
    int sink_s, int recent_w
) {
    constexpr int SW_LANES = (D == 128) ? 8 : 16;
    constexpr int SW_CNT   = 256 / SW_LANES; // 32 for D=128, 16 for D=256
    constexpr int W_PER_T  = D / 16;         // 8 for D=128, 16 for D=256

    __shared__ float s_Mref[G];
    __shared__ float s_sw_max[G][SW_CNT];
    __shared__ int   s_surv_buf[512];
    __shared__ unsigned int s_buf_cnt;
    __shared__ unsigned int s_global_base;
    __shared__ half2 s_k2_lut[16];
    __shared__ half2 s_Q[G][SW_LANES][8];

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int tid   = threadIdx.x;
    int sw_id = tid / SW_LANES;
    int slane = tid & (SW_LANES - 1);

    if (tid < 16) s_k2_lut[tid] = bs_decode_2dims_k2((uint32_t)tid);
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = h_kv * G + g;
            const float4* qp = reinterpret_cast<const float4*>(Q_rot + hq * D + slane * 16);
            float4 qv0 = qp[0], qv1 = qp[1];
            const half2* p0 = reinterpret_cast<const half2*>(&qv0);
            const half2* p1 = reinterpret_cast<const half2*>(&qv1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_Q[g][slane][k]     = p0[k];
                s_Q[g][slane][k + 4] = p1[k];
            }
        }
    }
    float qn_k[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        qn_k[g] = kappa * Q_norm[h_kv * G + g];
        if (tid == 0) s_Mref[g] = -1e30f;
    }
    if (tid == 0) s_buf_cnt = 0;
    __syncthreads();

    const uint32_t* K2_base = K2_sm  + (size_t)h_kv * L_cap * W_PER_T;
    const half2*    Km_base = K_meta + (size_t)h_kv * L_cap;
    float s1_const = inv_sqrt_d * BS_GAIN_S1;

    float loc_max[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) loc_max[g] = -1e30f;

    int peek_starts[2] = { 0, max(0, L - 64) };
    int peek_lens[2]   = { min(32, L), min(64, L) };
    for (int pk = 0; pk < 2; ++pk) {
        for (int off = sw_id; off < peek_lens[pk]; off += SW_CNT) {
            int t = peek_starts[pk] + off;
            if (mask_ptr && __half2float(mask_ptr[t]) < -1e4f) continue;
            uint32_t kw = K2_base[(size_t)t * W_PER_T + slane];
            half2 km_p = Km_base[t];
            float ks = __low2float(km_p) * s1_const;
            float rn_p = __high2float(km_p);
            half2 k0 = s_k2_lut[kw & 0xFu];
            half2 k1 = s_k2_lut[(kw >> 4) & 0xFu];
            half2 k2 = s_k2_lut[(kw >> 8) & 0xFu];
            half2 k3 = s_k2_lut[(kw >> 12) & 0xFu];
            half2 k4 = s_k2_lut[(kw >> 16) & 0xFu];
            half2 k5 = s_k2_lut[(kw >> 20) & 0xFu];
            half2 k6 = s_k2_lut[(kw >> 24) & 0xFu];
            half2 k7 = s_k2_lut[(kw >> 28) & 0xFu];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                half2 acc = __hmul2(s_Q[g][slane][0], k0);
                acc = __hfma2(s_Q[g][slane][1], k1, acc);
                acc = __hfma2(s_Q[g][slane][2], k2, acc);
                acc = __hfma2(s_Q[g][slane][3], k3, acc);
                acc = __hfma2(s_Q[g][slane][4], k4, acc);
                acc = __hfma2(s_Q[g][slane][5], k5, acc);
                acc = __hfma2(s_Q[g][slane][6], k6, acc);
                acc = __hfma2(s_Q[g][slane][7], k7, acc);
                float ps = __low2float(acc) + __high2float(acc);
                float z2 = ((D == 128) ? bs_subwarp8_sum(ps) : bs_subwarp16_sum(ps)) * ks;
                loc_max[g] = fmaxf(loc_max[g], z2 - qn_k[g] * rn_p);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (slane == 0) s_sw_max[g][sw_id] = loc_max[g];
    }
    __syncthreads();
    if (tid < G) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < SW_CNT; ++w) mg = fmaxf(mg, s_sw_max[tid][w]);
        s_Mref[tid] = mg;
    }
    __syncthreads();

    float M_ref[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) M_ref[g] = s_Mref[g];

    int tok_per_split = (L + S1 - 1) / S1;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);
    int recent_start = L - recent_w;
    int* my_surv_out = surv_ids + (size_t)h_kv * L_cap;
    constexpr int FLUSH_ITERS = (D == 128) ? 14 : 28;

    int iter_since_flush = 0;
    for (int base = t_start; base < t_end; base += SW_CNT) {
        int t = base + sw_id;
        if (t < t_end && (!mask_ptr || __half2float(mask_ptr[t]) > -1e4f)) {
            bool is_surv = (t < sink_s) || (t >= recent_start);
            if (!is_surv) {
                uint32_t kw = K2_base[(size_t)t * W_PER_T + slane];
                half2 km = Km_base[t];
                float ks = __low2float(km) * s1_const;
                float rn_d = __high2float(km);
                half2 k0 = s_k2_lut[kw & 0xFu];
                half2 k1 = s_k2_lut[(kw >> 4) & 0xFu];
                half2 k2 = s_k2_lut[(kw >> 8) & 0xFu];
                half2 k3 = s_k2_lut[(kw >> 12) & 0xFu];
                half2 k4 = s_k2_lut[(kw >> 16) & 0xFu];
                half2 k5 = s_k2_lut[(kw >> 20) & 0xFu];
                half2 k6 = s_k2_lut[(kw >> 24) & 0xFu];
                half2 k7 = s_k2_lut[(kw >> 28) & 0xFu];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    half2 acc = __hmul2(s_Q[g][slane][0], k0);
                    acc = __hfma2(s_Q[g][slane][1], k1, acc);
                    acc = __hfma2(s_Q[g][slane][2], k2, acc);
                    acc = __hfma2(s_Q[g][slane][3], k3, acc);
                    acc = __hfma2(s_Q[g][slane][4], k4, acc);
                    acc = __hfma2(s_Q[g][slane][5], k5, acc);
                    acc = __hfma2(s_Q[g][slane][6], k6, acc);
                    acc = __hfma2(s_Q[g][slane][7], k7, acc);
                    float ps = __low2float(acc) + __high2float(acc);
                    float z2 = ((D == 128) ? bs_subwarp8_sum(ps) : bs_subwarp16_sum(ps)) * ks;
                    float rad = qn_k[g] * rn_d;
                    M_ref[g] = fmaxf(M_ref[g], z2 - rad);
                    if (z2 + rad >= M_ref[g] - tau) is_surv = true;
                }
            }
            if (is_surv && slane == 0) {
                unsigned int pos = atomicAdd(&s_buf_cnt, 1u);
                if (pos < 512u) s_surv_buf[pos] = t;
            }
        }
        ++iter_since_flush;
        if (iter_since_flush == FLUSH_ITERS) {
            iter_since_flush = 0;
            __syncthreads();
            unsigned int cur_cnt = s_buf_cnt;
            if (cur_cnt >= 64u) {
                if (tid == 0) s_global_base = atomicAdd(&surv_counts[h_kv], min(cur_cnt, 512u));
                __syncthreads();
                unsigned int nf = min(cur_cnt, 512u);
                unsigned int gb = s_global_base;
                for (unsigned int i = tid; i < nf; i += 256) my_surv_out[gb + i] = s_surv_buf[i];
                __syncthreads();
                if (tid == 0) s_buf_cnt = 0;
                __syncthreads();
            }
        }
    }
    __syncthreads();
    unsigned int rem = s_buf_cnt;
    if (rem > 0u) {
        if (tid == 0) s_global_base = atomicAdd(&surv_counts[h_kv], min(rem, 512u));
        __syncthreads();
        unsigned int nf = min(rem, 512u);
        unsigned int gb = s_global_base;
        for (unsigned int i = tid; i < nf; i += 256) my_surv_out[gb + i] = s_surv_buf[i];
    }
}

template <int D, int G>
__global__ __launch_bounds__(256, 2)
void bs_stage2_kernel(
    const half* __restrict__ Q_rot,
    const uint16_t* __restrict__ K2_sm,
    const half2* __restrict__ K_meta,
    const uint16_t* __restrict__ K_res,
    const uint32_t* __restrict__ V4,
    const half* __restrict__ V_scale,
    const int* __restrict__ surv_ids,
    const unsigned int* __restrict__ surv_counts,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L_cap, int S2, float inv_sqrt_d
) {
    constexpr int SW_LANES = (D == 128) ? 16 : 32;
    constexpr int SW_CNT   = 256 / SW_LANES; // 16 for D=128, 8 for D=256

    __shared__ float s_cb4_n[16];
    __shared__ float s_cb4_v[16];
    __shared__ half2 s_Q[G][SW_LANES][4];
    __shared__ float s_m[SW_CNT];
    __shared__ float s_l[SW_CNT];
    __shared__ float s_o[SW_CNT][D];

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int tid   = threadIdx.x;
    int sw_id = tid / SW_LANES;
    int slane = tid & (SW_LANES - 1);

    if (tid < 16) {
        s_cb4_n[tid] = BS_CB4_NESTED[tid];
        s_cb4_v[tid] = BS_CB4[tid];
    }
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = h_kv * G + g;
            float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * D + slane * 8);
            const half2* qp = reinterpret_cast<const half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Q[g][slane][k] = qp[k];
        }
    }
    __syncthreads();

    int n_surv = (int)surv_counts[h_kv];
    int per_split = (n_surv + S2 - 1) / S2;
    int i_start = s_idx * per_split;
    int i_end   = min(i_start + per_split, n_surv);

    float m[G], ls[G], o[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -1e30f; ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    size_t kv_off = (size_t)h_kv * L_cap;
    const uint16_t* K2_base   = K2_sm + kv_off * SW_LANES;
    const half2*    Km_base   = K_meta + kv_off;
    const uint16_t* Kres_base = K_res + kv_off * SW_LANES;
    const uint32_t* V4_base   = V4 + kv_off * SW_LANES;
    const half*     Vs_base   = V_scale + kv_off;
    const int*      ids_base  = surv_ids + kv_off;

    for (int idx = i_start + sw_id; idx < i_end; idx += SW_CNT) {
        int t = ids_base[idx];
        uint16_t k2w = K2_base[(size_t)t * SW_LANES + slane];
        uint16_t krw = Kres_base[(size_t)t * SW_LANES + slane];
        uint32_t vw  = V4_base[(size_t)t * SW_LANES + slane];
        float ks = __low2float(Km_base[t]) * inv_sqrt_d;
        float vs = __half2float(Vs_base[t]);

        half2 kh2[4];
        float vf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t c0 = bs_sm_to_cell((k2w >> (k * 4)) & 3u);
            uint32_t c1 = bs_sm_to_cell((k2w >> (k * 4 + 2)) & 3u);
            uint32_t r0 = (krw >> (k * 4)) & 3u;
            uint32_t r1 = (krw >> (k * 4 + 2)) & 3u;
            kh2[k] = __halves2half2(__float2half(s_cb4_n[c0 * 4u + r0]), __float2half(s_cb4_n[c1 * 4u + r1]));
            vf[2 * k]     = s_cb4_v[(vw >> (k * 8)) & 0xFu] * vs;
            vf[2 * k + 1] = s_cb4_v[(vw >> (k * 8 + 4)) & 0xFu] * vs;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            half2 acc = __hmul2(s_Q[g][slane][0], kh2[0]);
            acc = __hfma2(s_Q[g][slane][1], kh2[1], acc);
            acc = __hfma2(s_Q[g][slane][2], kh2[2], acc);
            acc = __hfma2(s_Q[g][slane][3], kh2[3], acc);
            float ps = __low2float(acc) + __high2float(acc);
            float z4 = ((D == 128) ? bs_subwarp16_sum(ps) : bs_subwarp32_sum(ps)) * ks;
            float m_new = fmaxf(m[g], z4);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(z4 - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    for (int g = 0; g < G; ++g) {
        if (slane == 0) { s_m[sw_id] = m[g]; s_l[sw_id] = ls[g]; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) s_o[sw_id][slane * 8 + k] = o[g][k];
        __syncthreads();
        if (tid < D) {
            float m_blk = -1e30f;
            #pragma unroll
            for (int w = 0; w < SW_CNT; ++w) m_blk = fmaxf(m_blk, s_m[w]);
            float l_blk = 0.0f, o_blk = 0.0f;
            #pragma unroll
            for (int w = 0; w < SW_CNT; ++w) {
                float lw = s_l[w];
                if (lw > 0.0f) {
                    float sc = __expf(s_m[w] - m_blk);
                    l_blk += lw * sc;
                    o_blk += sc * s_o[w][tid];
                }
            }
            int hq = h_kv * G + g;
            partial_O[((size_t)hq * S2 + s_idx) * D + tid] = o_blk;
            if (tid == 0) { partial_m[hq * S2 + s_idx] = m_blk; partial_l[hq * S2 + s_idx] = l_blk; }
        }
        __syncthreads();
    }
}

// ============================================================================
// Per-Layer BitSpike-KV Cache State & Host Dispatch
// ============================================================================
struct LayerCache {
    int H_kv = 0, D = 0, L_cap = 0, n_packed = 0;
    uint32_t* K2_sm = nullptr;
    half2*    K_meta = nullptr;
    uint32_t* K_res = nullptr;
    uint32_t* V4 = nullptr;
    half*     V_scale = nullptr;
    float*    mu_k = nullptr;
    int*      use_center = nullptr;
    uint8_t*  packed_flag = nullptr;

    void free_all() {
        if (K2_sm)      cudaFree(K2_sm);
        if (K_meta)     cudaFree(K_meta);
        if (K_res)      cudaFree(K_res);
        if (V4)         cudaFree(V4);
        if (V_scale)    cudaFree(V_scale);
        if (mu_k)       cudaFree(mu_k);
        if (use_center) cudaFree(use_center);
        if (packed_flag) cudaFree(packed_flag);
        K2_sm = K_res = V4 = nullptr;
        K_meta = nullptr; V_scale = nullptr; mu_k = nullptr; use_center = nullptr; packed_flag = nullptr;
        L_cap = n_packed = 0;
    }
    void ensure(int h_kv, int d, int l_need) {
        if (H_kv == h_kv && D == d && L_cap >= l_need) return;
        free_all();
        H_kv = h_kv; D = d;
        // Pre-allocate generous rounded headroom (+2048) so decode padding never reallocs mid-generation!
        L_cap = ((l_need + 2048 + 4095) / 4096) * 4096;
        size_t n_tok = (size_t)H_kv * L_cap;
        CUDA_CHECK(cudaMalloc(&K2_sm,  n_tok * (D / 16) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&K_meta, n_tok * sizeof(half2)));
        CUDA_CHECK(cudaMalloc(&K_res,  n_tok * (D / 16) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&V4,     n_tok * (D / 8)  * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&V_scale,n_tok * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&mu_k,   (size_t)H_kv * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&use_center, (size_t)H_kv * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&packed_flag, (size_t)L_cap * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(packed_flag, 0, (size_t)L_cap * sizeof(uint8_t)));
        n_packed = 0;
    }
};

struct ScratchBufs {
    int max_Hq = 0, max_Hkv = 0, max_D = 0, max_L = 0, max_S = 0;
    half*         Q_rot = nullptr;
    float*        Q_norm = nullptr;
    float*        pO = nullptr;
    float*        pm = nullptr;
    float*        pl = nullptr;
    int*          sids = nullptr;
    unsigned int* scnt = nullptr;

    void ensure(int H_q, int H_kv, int D, int L, int S) {
        if (H_q <= max_Hq && H_kv <= max_Hkv && D <= max_D && L <= max_L && S <= max_S) return;
        if (Q_rot)  cudaFree(Q_rot);
        if (Q_norm) cudaFree(Q_norm);
        if (pO)     cudaFree(pO);
        if (pm)     cudaFree(pm);
        if (pl)     cudaFree(pl);
        if (sids)   cudaFree(sids);
        if (scnt)   cudaFree(scnt);
        max_Hq = std::max(max_Hq, H_q);
        max_Hkv = std::max(max_Hkv, H_kv);
        max_D = std::max(max_D, D);
        max_L = std::max(max_L, L);
        max_S = std::max(max_S, S);
        CUDA_CHECK(cudaMalloc(&Q_rot,  (size_t)max_Hq * max_D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&Q_norm, (size_t)max_Hq * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&pO,     (size_t)max_Hq * max_S * max_D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&pm,     (size_t)max_Hq * max_S * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&pl,     (size_t)max_Hq * max_S * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&sids,   (size_t)max_Hkv * max_L * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&scnt,   (size_t)max_Hkv * sizeof(unsigned int)));
    }
};

static inline bool is_enabled() {
    static int flag = -1;
    if (flag < 0) {
        const char* e = std::getenv("GGML_BITSPIKE_KV");
        flag = (e && std::atoi(e) != 0) ? 1 : 0;
        if (flag) {
            fprintf(stderr, "[BitSpike-KV] llama.cpp HIP FlashDecoding backend ENABLED (kappa=%.2f, tau=%.2f)\n",
                std::getenv("GGML_BITSPIKE_KAPPA") ? std::atof(std::getenv("GGML_BITSPIKE_KAPPA")) : 1.5,
                std::getenv("GGML_BITSPIKE_TAU")   ? std::atof(std::getenv("GGML_BITSPIKE_TAU"))   : 4.5);
        }
    }
    return flag == 1;
}

template <int D, int G>
static void dispatch_stages(
    const LayerCache& lc, ScratchBufs& sb,
    const half* mask_ptr, float* dst_ptr,
    int H_kv, int L, int S, float scale, float kappa, float tau, cudaStream_t stream
) {
    CUDA_CHECK(cudaMemsetAsync(sb.scnt, 0, (size_t)H_kv * sizeof(unsigned int), stream));
    bs_stage1_kernel<D, G><<<dim3(S, H_kv, 1), dim3(256), 0, stream>>>(
        sb.Q_rot, sb.Q_norm, lc.K2_sm, lc.K_meta, mask_ptr, sb.sids, sb.scnt,
        H_kv, L, lc.L_cap, S, scale, kappa, tau, 4, 64
    );
    bs_stage2_kernel<D, G><<<dim3(S, H_kv, 1), dim3(256), 0, stream>>>(
        sb.Q_rot, reinterpret_cast<const uint16_t*>(lc.K2_sm), lc.K_meta,
        reinterpret_cast<const uint16_t*>(lc.K_res), lc.V4, lc.V_scale,
        sb.sids, sb.scnt, sb.pO, sb.pm, sb.pl,
        H_kv, lc.L_cap, S, scale
    );
    bs_splitk_reduce_inv_fwht_kernel<D><<<dim3(H_kv * G, 1, 1), dim3(D), 0, stream>>>(
        sb.pO, sb.pm, sb.pl, dst_ptr, H_kv * G, S
    );
}

static bool try_launch_bitspike_fattn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!is_enabled()) return false;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (sinks || kv_rows) return false;
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) return false;
    if (Q->ne[3] != 1) return false; // B=1
    if (K->ne[0] != V->ne[0]) return false;

    const int D    = (int)Q->ne[0];
    const int H_q  = (int)Q->ne[2];
    const int H_kv = (int)K->ne[2];
    const int L    = (int)K->ne[1];
    if (D != 128 && D != 256) return false;
    if (H_q % H_kv != 0) return false;
    const int G = H_q / H_kv;
    if (D == 128 && !(G == 1 || G == 2 || G == 4 || G == 5 || G == 6 || G == 7 || G == 8)) return false;
    if (D == 256 && !(G == 1 || G == 2 || G == 4 || G == 8)) return false;

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *)dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;

    static int min_l = std::getenv("GGML_BITSPIKE_MIN_L") ? std::atoi(std::getenv("GGML_BITSPIKE_MIN_L")) : 512;
    if (L < min_l) return false;

    static float kappa = std::getenv("GGML_BITSPIKE_KAPPA") ? (float)std::atof(std::getenv("GGML_BITSPIKE_KAPPA")) : 1.5f;
    static float tau   = std::getenv("GGML_BITSPIKE_TAU")   ? (float)std::atof(std::getenv("GGML_BITSPIKE_TAU"))   : 4.5f;

    cudaStream_t stream = ctx.stream();

    static std::unordered_map<const void*, LayerCache> caches;
    static ScratchBufs sb;

    LayerCache & lc = caches[K->data];
    lc.ensure(H_kv, D, L);

    // If L shrank (new sequence / prompt reset), repack from 0; otherwise pack ONLY newly appended tokens!
    if (L < lc.n_packed) {
        lc.n_packed = 0;
        CUDA_CHECK(cudaMemsetAsync(lc.packed_flag, 0, (size_t)lc.L_cap * sizeof(uint8_t), stream));
    }

    // For prefill (N_q > 1), use row 0 of mask as nullptr (pack all tokens up to L cleanly during prefill!)
    // so steady-state decode (N_q == 1) pays ONLY 1-token append cost!
    const bool is_prefill = (Q->ne[1] > 1);
    int pack_from = (lc.n_packed == 0) ? 0 : std::max(0, lc.n_packed - 512);
    const half* mask_ptr = (!is_prefill && mask) ? reinterpret_cast<const half*>(mask->data) : nullptr;

    if (lc.n_packed == 0) {
        if (D == 128) {
            bs_compute_mu_k_kernel<128><<<dim3(H_kv), dim3(128), 0, stream>>>(
                (const char*)K->data, K->nb[1], K->nb[2], H_kv, std::min(L, 512), lc.mu_k, lc.use_center);
        } else {
            bs_compute_mu_k_kernel<256><<<dim3(H_kv), dim3(256), 0, stream>>>(
                (const char*)K->data, K->nb[1], K->nb[2], H_kv, std::min(L, 512), lc.mu_k, lc.use_center);
        }
    }
    int n_to_pack = L - pack_from;
    if (n_to_pack > 0 && !is_prefill) {
        if (D == 128) {
            bs_pack_kv_f16_kernel<128><<<dim3(n_to_pack, H_kv), dim3(128), 0, stream>>>(
                (const char*)K->data, (const char*)V->data, mask_ptr,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2], lc.mu_k,
                lc.K2_sm, lc.K_meta, lc.K_res, lc.V4, lc.V_scale, lc.packed_flag, H_kv, lc.L_cap, pack_from, L);
        } else {
            bs_pack_kv_f16_kernel<256><<<dim3(n_to_pack, H_kv), dim3(256), 0, stream>>>(
                (const char*)K->data, (const char*)V->data, mask_ptr,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2], lc.mu_k,
                lc.K2_sm, lc.K_meta, lc.K_res, lc.V4, lc.V_scale, lc.packed_flag, H_kv, lc.L_cap, pack_from, L);
        }
        bs_mark_packed_kernel<<<dim3((n_to_pack + 255) / 256), dim3(256), 0, stream>>>(mask_ptr, lc.packed_flag, pack_from, L);
        lc.n_packed = L;
    }
    if (is_prefill) {
        // Pack valid prefill tokens up to L using the LAST query row of mask (which is causal for all prefill tokens!)
        const half* last_mask = mask ? reinterpret_cast<const half*>((const char*)mask->data + (size_t)(Q->ne[1] - 1) * mask->nb[1]) : nullptr;
        if (n_to_pack > 0) {
            if (D == 128) {
                bs_pack_kv_f16_kernel<128><<<dim3(n_to_pack, H_kv), dim3(128), 0, stream>>>(
                    (const char*)K->data, (const char*)V->data, last_mask,
                    K->nb[1], K->nb[2], V->nb[1], V->nb[2], lc.mu_k,
                    lc.K2_sm, lc.K_meta, lc.K_res, lc.V4, lc.V_scale, lc.packed_flag, H_kv, lc.L_cap, pack_from, L);
            } else {
                bs_pack_kv_f16_kernel<256><<<dim3(n_to_pack, H_kv), dim3(256), 0, stream>>>(
                    (const char*)K->data, (const char*)V->data, last_mask,
                    K->nb[1], K->nb[2], V->nb[1], V->nb[2], lc.mu_k,
                    lc.K2_sm, lc.K_meta, lc.K_res, lc.V4, lc.V_scale, lc.packed_flag, H_kv, lc.L_cap, pack_from, L);
            }
            bs_mark_packed_kernel<<<dim3((n_to_pack + 255) / 256), dim3(256), 0, stream>>>(last_mask, lc.packed_flag, pack_from, L);
            lc.n_packed = L;
        }
        return false; // run stock llama.cpp prefill FlashAttention!
    }

    const int S = std::max(8, std::min(32, 128 / H_kv));
    sb.ensure(H_q, H_kv, D, lc.L_cap, S);

    if (D == 128) {
        bs_rot_q_kernel<128><<<dim3(H_q), dim3(128), 0, stream>>>((const char*)Q->data, Q->nb[2], sb.Q_rot, sb.Q_norm, H_q);
        switch (G) {
            case 8: dispatch_stages<128, 8>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            case 7: dispatch_stages<128, 7>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            case 6: dispatch_stages<128, 6>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            case 5: dispatch_stages<128, 5>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            case 4: dispatch_stages<128, 4>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            case 2: dispatch_stages<128, 2>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            default: dispatch_stages<128, 1>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
        }
    } else {
        bs_rot_q_kernel<256><<<dim3(H_q), dim3(256), 0, stream>>>((const char*)Q->data, Q->nb[2], sb.Q_rot, sb.Q_norm, H_q);
        switch (G) {
            case 8: dispatch_stages<256, 8>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            case 4: dispatch_stages<256, 4>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            case 2: dispatch_stages<256, 2>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
            default: dispatch_stages<256, 1>(lc, sb, mask_ptr, (float*)dst->data, H_kv, L, S, scale, kappa, tau, stream); break;
        }
    }
    return true;
}

} // namespace bitspike_kv
