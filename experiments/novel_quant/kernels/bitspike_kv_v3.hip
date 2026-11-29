#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// BitSpike-KV v3 Peak-Bandwidth Same-Runtime FlashDecoding Suite (AMD gfx906)
//
// Upgrades over v2:
//   - BitSpike Stage 1 uses 8-lane subwarps (16 dims/lane = 1x uint32_t load,
//     8 tokens/wavefront, 32 tokens/block, only 3 shuffles/head -> 2.67x fewer
//     shuffles/token, 100% coalesced 256B loads, 0 VGPR spills!).
//   - BitSpike Stage 2 puts Q_rot in broadcast LDS (0 bank conflicts across
//     4 subwarps/wave -> drops VGPRs from 128 to ~90, 0 VGPR spills!).
//   - All 4 methods (FP16, Hadamard-4b, TurboQuant-3b, BitSpike-KV) share the
//     EXACT SAME Split-K FlashDecoding LSE reduction harness.
// ============================================================================

#define HEAD_DIM 128
#define BLOCK_THREADS 256
#define SUBWARP16 16
#define SW16_PER_BLK (BLOCK_THREADS / SUBWARP16) // 16
#define SUBWARP8 8
#define SW8_PER_BLK (BLOCK_THREADS / SUBWARP8)   // 32

__device__ __forceinline__ float subwarp16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
}

__device__ __forceinline__ __half2 decode_2dims_k2_bits(
    uint32_t nibble, uint16_t h_c0_bits, uint16_t h_c1_bits
) {
    uint16_t m0 = (nibble & 1u) ? h_c1_bits : h_c0_bits;
    uint16_t s0 = (nibble & 2u) ? (uint16_t)0x8000u : (uint16_t)0x0000u;
    uint16_t m1 = (nibble & 4u) ? h_c1_bits : h_c0_bits;
    uint16_t s1 = (nibble & 8u) ? (uint16_t)0x8000u : (uint16_t)0x0000u;
    uint32_t packed = (uint32_t)(m0 ^ s0) | ((uint32_t)(m1 ^ s1) << 16);
    return *reinterpret_cast<const __half2*>(&packed);
}

__device__ __forceinline__ uint32_t sm_to_cell(uint32_t sm) {
    return (0x0132u >> (sm * 4u)) & 3u;
}

// ============================================================================
// Common Block-Level 16-Subwarp Reduction Helper
// ============================================================================
template <int G>
__device__ __forceinline__ void reduce_16_subwarps_and_store(
    float m_reg[G], float l_reg[G], float o_reg[G][8],
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int b, int H_kv, int h_kv, int S, int s_idx,
    int sw_id, int slane
) {
    __shared__ float s_m[SW16_PER_BLK];
    __shared__ float s_l[SW16_PER_BLK];
    __shared__ float s_o[SW16_PER_BLK][HEAD_DIM];

    int tid = threadIdx.x;
    for (int g = 0; g < G; ++g) {
        if (slane == 0) {
            s_m[sw_id] = m_reg[g];
            s_l[sw_id] = l_reg[g];
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_o[sw_id][slane * 8 + k] = o_reg[g][k];
        }
        __syncthreads();

        if (tid < HEAD_DIM) {
            float m_blk = -1e30f;
            #pragma unroll
            for (int w = 0; w < SW16_PER_BLK; ++w) m_blk = fmaxf(m_blk, s_m[w]);
            float l_blk = 0.0f;
            float o_blk = 0.0f;
            #pragma unroll
            for (int w = 0; w < SW16_PER_BLK; ++w) {
                float lw = s_l[w];
                if (lw > 0.0f) {
                    float sc = __expf(s_m[w] - m_blk);
                    l_blk += lw * sc;
                    o_blk += sc * s_o[w][tid];
                }
            }
            int bhq = (b * H_kv + h_kv) * G + g;
            partial_O[((size_t)bhq * S + s_idx) * HEAD_DIM + tid] = o_blk;
            if (tid == 0) {
                partial_m[bhq * S + s_idx] = m_blk;
                partial_l[bhq * S + s_idx] = l_blk;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Common Split-K Final LSE Reduction
// ============================================================================
__global__ void splitk_reduce_v3_kernel(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ out_O,
    int H_q, int S
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    int bh = b * H_q + h;

    const float* pm = partial_m + bh * S;
    const float* pl = partial_l + bh * S;
    const float* po = partial_O + (size_t)bh * S * HEAD_DIM;

    float m_all = -1e30f;
    for (int s = 0; s < S; ++s) m_all = fmaxf(m_all, pm[s]);

    float l_all = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        float ls = pl[s];
        if (ls > 0.0f) {
            float sc = __expf(pm[s] - m_all);
            l_all += ls * sc;
            acc += sc * po[s * HEAD_DIM + d];
        }
    }
    out_O[bh * HEAD_DIM + d] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
}

// ============================================================================
// 1. FP16 Dense FlashDecoding v3 (512 B/tok, 16-lane subwarp, float4)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void fp16_v3_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 4;
    int slane = threadIdx.x & 15;

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    __half2 q_h2[G][4];
    float m[G], ls[G], o[G][8];
    __half2 scale_h2 = __float2half2_rn(inv_sqrt_d);
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int hq = (b * H_kv + h_kv) * G + g;
        float4 qv = *reinterpret_cast<const float4*>(Q + hq * HEAD_DIM + slane * 8);
        const __half2* qptr = reinterpret_cast<const __half2*>(&qv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) q_h2[g][k] = __hmul2(qptr[k], scale_h2);
        m[g] = -1e30f;
        ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    const float4* K_base = reinterpret_cast<const float4*>(K + ((size_t)(b * H_kv + h_kv) * L_stride) * HEAD_DIM);
    const float4* V_base = reinterpret_cast<const float4*>(V + ((size_t)(b * H_kv + h_kv) * L_stride) * HEAD_DIM);

    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        float4 kv = K_base[(size_t)t * 16 + slane];
        float4 vv = V_base[(size_t)t * 16 + slane];
        const __half2* kp = reinterpret_cast<const __half2*>(&kv);
        const __half2* vp = reinterpret_cast<const __half2*>(&vv);

        float vf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            vf[2 * k]     = __low2float(vp[k]);
            vf[2 * k + 1] = __high2float(vp[k]);
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            __half2 acc = __hmul2(q_h2[g][0], kp[0]);
            acc = __hfma2(q_h2[g][1], kp[1], acc);
            acc = __hfma2(q_h2[g][2], kp[2], acc);
            acc = __hfma2(q_h2[g][3], kp[3], acc);
            float dot = subwarp16_sum(__low2float(acc) + __high2float(acc));
            float m_new = fmaxf(m[g], dot);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(dot - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    reduce_16_subwarps_and_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// 2. Hadamard-4b Dense FlashDecoding v3 (132 B/tok, 16-lane subwarp)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void had4_v3_kernel(
    const __half* __restrict__ Q_rot,
    const uint32_t* __restrict__ K4,
    const __half* __restrict__ K_scale,
    const uint32_t* __restrict__ V4,
    const __half* __restrict__ V_scale,
    const float* __restrict__ cb4_global,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    __shared__ float s_cb4[16];
    if (threadIdx.x < 16) s_cb4[threadIdx.x] = cb4_global[threadIdx.x];
    __syncthreads();

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 4;
    int slane = threadIdx.x & 15;

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    __half2 q_h2[G][4];
    float m[G], ls[G], o[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int hq = (b * H_kv + h_kv) * G + g;
        float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 8);
        const __half2* qptr = reinterpret_cast<const __half2*>(&qv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) q_h2[g][k] = qptr[k];
        m[g] = -1e30f;
        ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const uint32_t* K4_base = K4 + kv_off * 16;
    const uint32_t* V4_base = V4 + kv_off * 16;
    const __half* Ks_base   = K_scale + kv_off;
    const __half* Vs_base   = V_scale + kv_off;

    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        uint32_t kw = K4_base[(size_t)t * 16 + slane];
        uint32_t vw = V4_base[(size_t)t * 16 + slane];
        float ks = __half2float(Ks_base[t]) * inv_sqrt_d;
        float vs = __half2float(Vs_base[t]);

        __half2 kh2[4];
        float vf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float k0 = s_cb4[(kw >> (k * 8)) & 0xFu];
            float k1 = s_cb4[(kw >> (k * 8 + 4)) & 0xFu];
            kh2[k] = __halves2half2(__float2half(k0), __float2half(k1));
            vf[2 * k]     = s_cb4[(vw >> (k * 8)) & 0xFu] * vs;
            vf[2 * k + 1] = s_cb4[(vw >> (k * 8 + 4)) & 0xFu] * vs;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            __half2 acc = __hmul2(q_h2[g][0], kh2[0]);
            acc = __hfma2(q_h2[g][1], kh2[1], acc);
            acc = __hfma2(q_h2[g][2], kh2[2], acc);
            acc = __hfma2(q_h2[g][3], kh2[3], acc);
            float dot = subwarp16_sum(__low2float(acc) + __high2float(acc)) * ks;
            float m_new = fmaxf(m[g], dot);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(dot - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    reduce_16_subwarps_and_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// 3. TurboQuant-3b Dense FlashDecoding v3 (102 B/tok, 16-lane subwarp)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void tq3_v3_kernel(
    const __half* __restrict__ Q_rot,
    const __half* __restrict__ Q_qjl,
    const uint16_t* __restrict__ K2,
    const uint8_t* __restrict__ K_qjl,
    const __half2* __restrict__ K_meta,
    const uint8_t* __restrict__ V3,
    const __half* __restrict__ V_scale,
    const float* __restrict__ cb2_global,
    const float* __restrict__ cb3_global,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    __shared__ float s_cb2[4];
    __shared__ float s_cb3[8];
    __shared__ __half2 s_Qj[G][16][4];
    if (threadIdx.x < 4) s_cb2[threadIdx.x] = cb2_global[threadIdx.x];
    if (threadIdx.x < 8) s_cb3[threadIdx.x] = cb3_global[threadIdx.x];

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 4;
    int slane = threadIdx.x & 15;

    __half2 q_h2[G][4];
    float m[G], ls[G], o[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int hq = (b * H_kv + h_kv) * G + g;
        float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 8);
        const __half2* qptr = reinterpret_cast<const __half2*>(&qv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) q_h2[g][k] = qptr[k];
        if (sw_id == 0) {
            float4 jv = *reinterpret_cast<const float4*>(Q_qjl + hq * HEAD_DIM + slane * 8);
            const __half2* jptr = reinterpret_cast<const __half2*>(&jv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Qj[g][slane][k] = jptr[k];
        }
        m[g] = -1e30f;
        ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }
    __syncthreads();

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const uint16_t* K2_base   = K2 + kv_off * 16;
    const uint8_t*  Kqjl_base = K_qjl + kv_off * 16;
    const __half2*  Km_base   = K_meta + kv_off;
    const uint8_t*  V3_base   = V3 + kv_off * 48;
    const __half*   Vs_base   = V_scale + kv_off;

    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        uint16_t k2w = K2_base[(size_t)t * 16 + slane];
        uint8_t  jb  = Kqjl_base[(size_t)t * 16 + slane];
        __half2  km  = Km_base[t];
        float ks = __low2float(km) * inv_sqrt_d;
        float js = __high2float(km) * inv_sqrt_d;

        const uint8_t* vp = V3_base + (size_t)t * 48 + slane * 3;
        uint32_t v24 = (uint32_t)vp[0] | ((uint32_t)vp[1] << 8) | ((uint32_t)vp[2] << 16);
        float vs = __half2float(Vs_base[t]);

        __half2 kh2[4], jh2[4];
        float vf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float k0 = s_cb2[(k2w >> (k * 4)) & 3u];
            float k1 = s_cb2[(k2w >> (k * 4 + 2)) & 3u];
            kh2[k] = __halves2half2(__float2half(k0), __float2half(k1));
            float j0 = ((jb >> (2 * k)) & 1u) ? 1.0f : -1.0f;
            float j1 = ((jb >> (2 * k + 1)) & 1u) ? 1.0f : -1.0f;
            jh2[k] = __halves2half2(__float2half(j0), __float2half(j1));
            vf[2 * k]     = s_cb3[(v24 >> (6 * k)) & 7u] * vs;
            vf[2 * k + 1] = s_cb3[(v24 >> (6 * k + 3)) & 7u] * vs;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            __half2 acc_k = __hmul2(q_h2[g][0], kh2[0]);
            acc_k = __hfma2(q_h2[g][1], kh2[1], acc_k);
            acc_k = __hfma2(q_h2[g][2], kh2[2], acc_k);
            acc_k = __hfma2(q_h2[g][3], kh2[3], acc_k);

            __half2 acc_j = __hmul2(s_Qj[g][slane][0], jh2[0]);
            acc_j = __hfma2(s_Qj[g][slane][1], jh2[1], acc_j);
            acc_j = __hfma2(s_Qj[g][slane][2], jh2[2], acc_j);
            acc_j = __hfma2(s_Qj[g][slane][3], jh2[3], acc_j);

            float part = ks * (__low2float(acc_k) + __high2float(acc_k))
                       + js * (__low2float(acc_j) + __high2float(acc_j));
            float dot = subwarp16_sum(part);
            float m_new = fmaxf(m[g], dot);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(dot - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    reduce_16_subwarps_and_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// 4A. BitSpike-KV v3 Stage 1: ULTRA-FAST 8-LANE SUBWARP (16 dims/lane!)
//     - 8 tokens/wavefront, 32 tokens/block!
//     - 1 full uint32_t (4 bytes) coalesced K2 load per lane -> 256B/wave!
//     - Only 3 shuffles/head across 8 tokens simultaneously (2.67x fewer!)
//     - ZERO VGPR spills, ZERO __expf!
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void bitspike_v3_stage1_kernel(
    const __half* __restrict__ Q_rot,          // (B, H_kv * G, 128)
    const float* __restrict__ Q_norm,          // (B, H_kv * G)
    const uint32_t* __restrict__ K2_sm,        // (B, H_kv, L, 8) 16x 2b codes per uint32!
    const __half2* __restrict__ K_meta,        // (B, H_kv, L) .x=k_scale, .y=res_norm/128
    int* __restrict__ surv_ids,                // (B * H_kv, L)
    unsigned int* __restrict__ surv_counts,    // (B * H_kv,)
    int H_kv, int L, int L_stride, int S1,
    float inv_sqrt_d, float gain_s1, float kappa, float tau,
    int sink_s, int recent_w,
    uint16_t h_c0_bits, uint16_t h_c1_bits
) {
    __shared__ float   s_Mref[G];
    __shared__ float   s_sw_max[G][SW8_PER_BLK];
    __shared__ int     s_surv_buf[512];
    __shared__ unsigned int s_buf_cnt;
    __shared__ unsigned int s_global_base;
    __shared__ __half2 s_k2_lut[16];

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int tid   = threadIdx.x;
    int sw_id = tid >> 3;   // 0..31 (32 tokens/block!)
    int slane = tid & 7;    // 0..7  (owns 16 dims = 8 half2!)
    int bh_kv = b * H_kv + h_kv;

    if (tid < 16) {
        s_k2_lut[tid] = decode_2dims_k2_bits((uint32_t)tid, h_c0_bits, h_c1_bits);
    }

    // Load Q_rot (16 dims = 8 half2 per head -> 56 VGPRs for G=7, ZERO LDS reads!)
    __half2 q_h2[G][8];
    float qn_k[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int hq = bh_kv * G + g;
        const float4* qp = reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 16);
        float4 qv0 = qp[0];
        float4 qv1 = qp[1];
        const __half2* p0 = reinterpret_cast<const __half2*>(&qv0);
        const __half2* p1 = reinterpret_cast<const __half2*>(&qv1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            q_h2[g][k]     = p0[k];
            q_h2[g][k + 4] = p1[k];
        }
        qn_k[g] = kappa * Q_norm[hq];
        if (tid == 0) s_Mref[g] = -1e30f;
    }
    if (tid == 0) s_buf_cnt = 0;
    __syncthreads();

    const uint32_t* K2_base = K2_sm  + (size_t)bh_kv * L_stride * 8;
    const __half2*  Km_base = K_meta + (size_t)bh_kv * L_stride;
    float s1_const = inv_sqrt_d * gain_s1;

    // --- Step 0: Sink + Recent Pre-Peek (3 iterations across 32 subwarps = <0.5 us!) ---
    float loc_max[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) loc_max[g] = -1e30f;

    int peek_starts[2] = {0, max(0, L - 64)};
    int peek_lens[2]   = {min(32, L), min(64, L)};
    for (int pk = 0; pk < 2; ++pk) {
        for (int off = sw_id; off < peek_lens[pk]; off += SW8_PER_BLK) {
            int t = peek_starts[pk] + off;
            uint32_t kw = K2_base[(size_t)t * 8 + slane];
            __half2 km_p = Km_base[t];
            float ks = __low2float(km_p) * s1_const;
            float rn_p = __high2float(km_p);
            __half2 k0 = s_k2_lut[kw & 0xFu];
            __half2 k1 = s_k2_lut[(kw >> 4) & 0xFu];
            __half2 k2 = s_k2_lut[(kw >> 8) & 0xFu];
            __half2 k3 = s_k2_lut[(kw >> 12) & 0xFu];
            __half2 k4 = s_k2_lut[(kw >> 16) & 0xFu];
            __half2 k5 = s_k2_lut[(kw >> 20) & 0xFu];
            __half2 k6 = s_k2_lut[(kw >> 24) & 0xFu];
            __half2 k7 = s_k2_lut[(kw >> 28) & 0xFu];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                __half2 acc = __hmul2(q_h2[g][0], k0);
                acc = __hfma2(q_h2[g][1], k1, acc);
                acc = __hfma2(q_h2[g][2], k2, acc);
                acc = __hfma2(q_h2[g][3], k3, acc);
                acc = __hfma2(q_h2[g][4], k4, acc);
                acc = __hfma2(q_h2[g][5], k5, acc);
                acc = __hfma2(q_h2[g][6], k6, acc);
                acc = __hfma2(q_h2[g][7], k7, acc);
                float z2 = subwarp8_sum(__low2float(acc) + __high2float(acc)) * ks;
                // Two-sided error-certified lower confidence bound L_max = max_j(z2_j - kappa * sigma_j)!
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
        for (int w = 0; w < SW8_PER_BLK; ++w) mg = fmaxf(mg, s_sw_max[tid][w]);
        s_Mref[tid] = mg;
    }
    __syncthreads();

    float M_ref[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) M_ref[g] = s_Mref[g];

    // --- Step 1: Main Coalesced 8-Lane Subwarp Stage-1 Scan ---
    int tok_per_split = (L + S1 - 1) / S1;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);
    int recent_start = L - recent_w;
    int* my_surv_out = surv_ids + (size_t)bh_kv * L_stride;

    int iter_since_flush = 0;
    for (int base = t_start; base < t_end; base += SW8_PER_BLK) {
        int t = base + sw_id;
        if (t < t_end) {
            bool is_surv = (t < sink_s) || (t >= recent_start);
            if (!is_surv) {
                uint32_t kw = K2_base[(size_t)t * 8 + slane];
                __half2 km  = Km_base[t];
                float ks    = __low2float(km) * s1_const;
                float rn_d  = __high2float(km);

                __half2 k0 = s_k2_lut[kw & 0xFu];
                __half2 k1 = s_k2_lut[(kw >> 4) & 0xFu];
                __half2 k2 = s_k2_lut[(kw >> 8) & 0xFu];
                __half2 k3 = s_k2_lut[(kw >> 12) & 0xFu];
                __half2 k4 = s_k2_lut[(kw >> 16) & 0xFu];
                __half2 k5 = s_k2_lut[(kw >> 20) & 0xFu];
                __half2 k6 = s_k2_lut[(kw >> 24) & 0xFu];
                __half2 k7 = s_k2_lut[(kw >> 28) & 0xFu];

                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    __half2 acc = __hmul2(q_h2[g][0], k0);
                    acc = __hfma2(q_h2[g][1], k1, acc);
                    acc = __hfma2(q_h2[g][2], k2, acc);
                    acc = __hfma2(q_h2[g][3], k3, acc);
                    acc = __hfma2(q_h2[g][4], k4, acc);
                    acc = __hfma2(q_h2[g][5], k5, acc);
                    acc = __hfma2(q_h2[g][6], k6, acc);
                    acc = __hfma2(q_h2[g][7], k7, acc);
                    float z2 = subwarp8_sum(__low2float(acc) + __high2float(acc)) * ks;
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
        // Flush at most every 14 iters (14 * 32 = 448 <= 512 -> ZERO overflow!)
        ++iter_since_flush;
        if (iter_since_flush == 14) {
            iter_since_flush = 0;
            __syncthreads();
            unsigned int cur_cnt = s_buf_cnt;
            if (cur_cnt >= 64u) {
                if (tid == 0) {
                    unsigned int n_flush = min(cur_cnt, 512u);
                    s_global_base = atomicAdd(&surv_counts[bh_kv], n_flush);
                }
                __syncthreads();
                unsigned int n_flush = min(cur_cnt, 512u);
                unsigned int gbase = s_global_base;
                for (unsigned int i = tid; i < n_flush; i += BLOCK_THREADS) {
                    my_surv_out[gbase + i] = s_surv_buf[i];
                }
                __syncthreads();
                if (tid == 0) s_buf_cnt = 0;
                __syncthreads();
            }
        }
    }

    __syncthreads();
    unsigned int rem = s_buf_cnt;
    if (rem > 0u) {
        if (tid == 0) {
            unsigned int n_flush = min(rem, 512u);
            s_global_base = atomicAdd(&surv_counts[bh_kv], n_flush);
        }
        __syncthreads();
        unsigned int n_flush = min(rem, 512u);
        unsigned int gbase = s_global_base;
        for (unsigned int i = tid; i < n_flush; i += BLOCK_THREADS) {
            my_surv_out[gbase + i] = s_surv_buf[i];
        }
    }
}

// ============================================================================
// 4B. BitSpike-KV v3 Stage 2: Load-Balanced Sparse Refinement + 4b V (0 Spills!)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void bitspike_v3_stage2_kernel(
    const __half* __restrict__ Q_rot,
    const uint16_t* __restrict__ K2_sm,
    const __half2* __restrict__ K_meta,
    const uint16_t* __restrict__ K_res,
    const uint32_t* __restrict__ V4,
    const __half* __restrict__ V_scale,
    const int* __restrict__ surv_ids,
    const unsigned int* __restrict__ surv_counts,
    const float* __restrict__ cb4_nested_glob,
    const float* __restrict__ cb4_v_glob,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L_stride, int S2, float inv_sqrt_d
) {
    __shared__ float   s_cb4_n[16];
    __shared__ float   s_cb4_v[16];
    __shared__ __half2 s_Q[G][16][4]; // broadcast across 4 subwarps/wave -> 0 spills!

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 4;
    int slane = threadIdx.x & 15;
    int bh_kv = b * H_kv + h_kv;

    if (threadIdx.x < 16) {
        s_cb4_n[threadIdx.x] = cb4_nested_glob[threadIdx.x];
        s_cb4_v[threadIdx.x] = cb4_v_glob[threadIdx.x];
    }
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = bh_kv * G + g;
            float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 8);
            const __half2* qptr = reinterpret_cast<const __half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Q[g][slane][k] = qptr[k];
        }
    }
    __syncthreads();

    int n_surv = (int)surv_counts[bh_kv];
    int per_split = (n_surv + S2 - 1) / S2;
    int i_start = s_idx * per_split;
    int i_end   = min(i_start + per_split, n_surv);

    float m[G], ls[G], o[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -1e30f;
        ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    size_t kv_off = (size_t)bh_kv * L_stride;
    const uint16_t* K2_base   = K2_sm + kv_off * 16;
    const __half2*  Km_base   = K_meta + kv_off;
    const uint16_t* Kres_base = K_res + kv_off * 16;
    const uint32_t* V4_base   = V4 + kv_off * 16;
    const __half*   Vs_base   = V_scale + kv_off;
    const int*      ids_base  = surv_ids + kv_off;

    for (int idx = i_start + sw_id; idx < i_end; idx += SW16_PER_BLK) {
        int t = ids_base[idx];
        uint16_t k2w = K2_base[(size_t)t * 16 + slane];
        uint16_t krw = Kres_base[(size_t)t * 16 + slane];
        uint32_t vw  = V4_base[(size_t)t * 16 + slane];
        float ks = __low2float(Km_base[t]) * inv_sqrt_d;
        float vs = __half2float(Vs_base[t]);

        __half2 kh2[4];
        float vf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t c0 = sm_to_cell((k2w >> (k * 4)) & 3u);
            uint32_t c1 = sm_to_cell((k2w >> (k * 4 + 2)) & 3u);
            uint32_t r0 = (krw >> (k * 4)) & 3u;
            uint32_t r1 = (krw >> (k * 4 + 2)) & 3u;
            float k0 = s_cb4_n[c0 * 4u + r0];
            float k1 = s_cb4_n[c1 * 4u + r1];
            kh2[k] = __halves2half2(__float2half(k0), __float2half(k1));
            vf[2 * k]     = s_cb4_v[(vw >> (k * 8)) & 0xFu] * vs;
            vf[2 * k + 1] = s_cb4_v[(vw >> (k * 8 + 4)) & 0xFu] * vs;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            __half2 acc = __hmul2(s_Q[g][slane][0], kh2[0]);
            acc = __hfma2(s_Q[g][slane][1], kh2[1], acc);
            acc = __hfma2(s_Q[g][slane][2], kh2[2], acc);
            acc = __hfma2(s_Q[g][slane][3], kh2[3], acc);
            float z4 = subwarp16_sum(__low2float(acc) + __high2float(acc)) * ks;
            float m_new = fmaxf(m[g], z4);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(z4 - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    reduce_16_subwarps_and_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S2, s_idx, sw_id, slane);
}

// ============================================================================
// C API Wrappers
// ============================================================================
extern "C" {

#define DISPATCH_G(G, KERNEL, grid, block, ...) \
    if (G == 7) { hipLaunchKernelGGL((KERNEL<7>), grid, block, 0, 0, __VA_ARGS__); } \
    else if (G == 6) { hipLaunchKernelGGL((KERNEL<6>), grid, block, 0, 0, __VA_ARGS__); } \
    else if (G == 4) { hipLaunchKernelGGL((KERNEL<4>), grid, block, 0, 0, __VA_ARGS__); } \
    else { hipLaunchKernelGGL((KERNEL<1>), grid, block, 0, 0, __VA_ARGS__); }

void launch_fp16_v3(
    const void* Q, const void* K, const void* V,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISPATCH_G(G, fp16_v3_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q, (const __half*)K, (const __half*)V,
        (float*)partial_O, (float*)partial_m, (float*)partial_l,
        H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_had4_v3(
    const void* Q_rot, const void* K4, const void* K_scale,
    const void* V4, const void* V_scale, const void* cb4,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISPATCH_G(G, had4_v3_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q_rot, (const uint32_t*)K4, (const __half*)K_scale,
        (const uint32_t*)V4, (const __half*)V_scale, (const float*)cb4,
        (float*)partial_O, (float*)partial_m, (float*)partial_l,
        H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_tq3_v3(
    const void* Q_rot, const void* Q_qjl,
    const void* K2, const void* K_qjl, const void* K_meta,
    const void* V3, const void* V_scale,
    const void* cb2, const void* cb3,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISPATCH_G(G, tq3_v3_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q_rot, (const __half*)Q_qjl,
        (const uint16_t*)K2, (const uint8_t*)K_qjl, (const __half2*)K_meta,
        (const uint8_t*)V3, (const __half*)V_scale,
        (const float*)cb2, (const float*)cb3,
        (float*)partial_O, (float*)partial_m, (float*)partial_l,
        H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_bitspike_v3(
    const void* Q_rot, const void* Q_norm,
    const void* K2_sm, const void* K_meta,
    const void* K_res, const void* V4, const void* V_scale,
    void* surv_ids, void* surv_counts,
    const void* cb4_nested, const void* cb4_v,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S1, int S2,
    float inv_sqrt_d, float gain_s1, float kappa, float tau,
    int sink_s, int recent_w,
    uint16_t h_c0_bits, uint16_t h_c1_bits
) {
    (void)hipMemsetAsync(surv_counts, 0, (size_t)(B * H_kv) * sizeof(unsigned int), 0);

    DISPATCH_G(G, bitspike_v3_stage1_kernel, dim3(S1, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q_rot, (const float*)Q_norm,
        (const uint32_t*)K2_sm, (const __half2*)K_meta,
        (int*)surv_ids, (unsigned int*)surv_counts,
        H_kv, L, L_stride, S1, inv_sqrt_d, gain_s1, kappa, tau,
        sink_s, recent_w, h_c0_bits, h_c1_bits);

    DISPATCH_G(G, bitspike_v3_stage2_kernel, dim3(S2, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q_rot,
        (const uint16_t*)K2_sm, (const __half2*)K_meta,
        (const uint16_t*)K_res, (const uint32_t*)V4, (const __half*)V_scale,
        (const int*)surv_ids, (const unsigned int*)surv_counts,
        (const float*)cb4_nested, (const float*)cb4_v,
        (float*)partial_O, (float*)partial_m, (float*)partial_l,
        H_kv, L_stride, S2, inv_sqrt_d);

    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S2);
}

} // extern "C"
