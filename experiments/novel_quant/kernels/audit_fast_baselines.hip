#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// HOSTILE BASELINE AUDIT SUITE (AMD gfx906):
//   Tests the FASTEST POSSIBLE dense baselines with ZERO LDS LUTs & ZERO spills!
//   1. int4_reg_dense_kernel<G>   : Uniform 4-bit K & V using IEEE-FP16 0x6400
//                                   magic bit-hack (0 LDS lookups, 0 spills!)
//   2. tq3_nospill_kernel<G>      : TurboQuant-3b with Q in LDS (0 spills for G=7!)
//   3. bitspike_reg_stage1<G>     : BitSpike Stage-1 using register bit-select
//                                   (0 LDS lookups!) + fused Q/O FWHT timing!
// ============================================================================

#define HEAD_DIM 128
#define BLOCK_THREADS 256
#define SW16_PER_BLK 16
#define SW8_PER_BLK 32

__device__ __forceinline__ float sw16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float sw8_sum(float v) {
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
}

// IEEE-754 FP16 magic bit-hack: converts 2x 4-bit unsigned ints (0..15) in bits [3:0] and [7:4]
// directly into __half2 (val0 - 8, val1 - 8) in 3 ALU instructions, ZERO LDS, ZERO int->float!
__device__ __forceinline__ __half2 unpack_2x_int4_h2(uint32_t byte_val, __half2 h_sub) {
    uint32_t lo = (byte_val & 0x0Fu) | 0x6400u;
    uint32_t hi = ((byte_val >> 4) & 0x0Fu) | 0x6400u;
    uint32_t pk = lo | (hi << 16);
    __half2 h = *reinterpret_cast<const __half2*>(&pk);
    return __hsub2(h, h_sub);
}

template <int G>
__device__ __forceinline__ void reduce16_store(
    float m_reg[G], float l_reg[G], float o_reg[G][8],
    float* __restrict__ partial_O, float* __restrict__ partial_m, float* __restrict__ partial_l,
    int b, int H_kv, int h_kv, int S, int s_idx, int sw_id, int slane
) {
    __shared__ float s_m[SW16_PER_BLK];
    __shared__ float s_l[SW16_PER_BLK];
    __shared__ float s_o[SW16_PER_BLK][HEAD_DIM];
    int tid = threadIdx.x;
    for (int g = 0; g < G; ++g) {
        if (slane == 0) { s_m[sw_id] = m_reg[g]; s_l[sw_id] = l_reg[g]; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) s_o[sw_id][slane * 8 + k] = o_reg[g][k];
        __syncthreads();
        if (tid < HEAD_DIM) {
            float mb = -1e30f;
            #pragma unroll
            for (int w = 0; w < SW16_PER_BLK; ++w) mb = fmaxf(mb, s_m[w]);
            float lb = 0.0f, ob = 0.0f;
            #pragma unroll
            for (int w = 0; w < SW16_PER_BLK; ++w) {
                float lw = s_l[w];
                if (lw > 0.0f) { float sc = __expf(s_m[w] - mb); lb += lw * sc; ob += sc * s_o[w][tid]; }
            }
            int bhq = (b * H_kv + h_kv) * G + g;
            partial_O[((size_t)bhq * S + s_idx) * HEAD_DIM + tid] = ob;
            if (tid == 0) { partial_m[bhq * S + s_idx] = mb; partial_l[bhq * S + s_idx] = lb; }
        }
        __syncthreads();
    }
}

__global__ void audit_splitk_reduce(
    const float* __restrict__ partial_O, const float* __restrict__ partial_m, const float* __restrict__ partial_l,
    float* __restrict__ out_O, int H_q, int S
) {
    int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    int bh = b * H_q + h;
    const float* pm = partial_m + bh * S;
    const float* pl = partial_l + bh * S;
    const float* po = partial_O + (size_t)bh * S * HEAD_DIM;
    float ma = -1e30f;
    for (int s = 0; s < S; ++s) ma = fmaxf(ma, pm[s]);
    float la = 0.0f, acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        if (pl[s] > 0.0f) { float sc = __expf(pm[s] - ma); la += pl[s] * sc; acc += sc * po[s * HEAD_DIM + d]; }
    }
    out_O[bh * HEAD_DIM + d] = (la > 0.0f) ? (acc / la) : 0.0f;
}

// ============================================================================
// 1. ULTRA-FAST REGISTER-ONLY UNIFORM INT4 DENSE KERNEL (0 LDS LUTs, 0 Spills!)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void int4_reg_dense_kernel(
    const __half* __restrict__ Q,
    const uint32_t* __restrict__ K4,
    const __half* __restrict__ K_scale,
    const uint32_t* __restrict__ V4,
    const __half* __restrict__ V_scale,
    float* __restrict__ partial_O, float* __restrict__ partial_m, float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    __shared__ __half2 s_Q[G][16][4];
    int s_idx = blockIdx.x, h_kv = blockIdx.y, b = blockIdx.z;
    int sw_id = threadIdx.x >> 4, slane = threadIdx.x & 15;
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = (b * H_kv + h_kv) * G + g;
            float4 qv = *reinterpret_cast<const float4*>(Q + hq * HEAD_DIM + slane * 8);
            const __half2* qp = reinterpret_cast<const __half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Q[g][slane][k] = qp[k];
        }
    }
    __syncthreads();

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    float m[G], ls[G], o[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) { m[g] = -1e30f; ls[g] = 0.0f; for (int k = 0; k < 8; ++k) o[g][k] = 0.0f; }

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const uint32_t* K4_base = K4 + kv_off * 16;
    const uint32_t* V4_base = V4 + kv_off * 16;
    const __half* Ks_base = K_scale + kv_off;
    const __half* Vs_base = V_scale + kv_off;

    __half2 h_sub = __float2half2_rn(1032.0f); // 1024.0 + 8.0 -> exact signed (-8..+7)!

    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        uint32_t kw = K4_base[(size_t)t * 16 + slane];
        uint32_t vw = V4_base[(size_t)t * 16 + slane];
        float ks = __half2float(Ks_base[t]) * inv_sqrt_d;
        __half2 vs_h2 = __half2half2(Vs_base[t]);

        __half2 kh0 = unpack_2x_int4_h2(kw,       h_sub);
        __half2 kh1 = unpack_2x_int4_h2(kw >> 8,  h_sub);
        __half2 kh2 = unpack_2x_int4_h2(kw >> 16, h_sub);
        __half2 kh3 = unpack_2x_int4_h2(kw >> 24, h_sub);

        __half2 vh0 = __hmul2(unpack_2x_int4_h2(vw,       h_sub), vs_h2);
        __half2 vh1 = __hmul2(unpack_2x_int4_h2(vw >> 8,  h_sub), vs_h2);
        __half2 vh2 = __hmul2(unpack_2x_int4_h2(vw >> 16, h_sub), vs_h2);
        __half2 vh3 = __hmul2(unpack_2x_int4_h2(vw >> 24, h_sub), vs_h2);
        float vf[8] = {
            __low2float(vh0), __high2float(vh0), __low2float(vh1), __high2float(vh1),
            __low2float(vh2), __high2float(vh2), __low2float(vh3), __high2float(vh3)
        };

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            __half2 acc = __hmul2(s_Q[g][slane][0], kh0);
            acc = __hfma2(s_Q[g][slane][1], kh1, acc);
            acc = __hfma2(s_Q[g][slane][2], kh2, acc);
            acc = __hfma2(s_Q[g][slane][3], kh3, acc);
            float dot = sw16_sum(__low2float(acc) + __high2float(acc)) * ks;
            float m_new = fmaxf(m[g], dot);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(dot - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }
    reduce16_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// 1b. ZERO-LDS INT4 WITH DYNAMIC V-SKIP (Skips V4 load/dequant if max_g(dot-m) < -14)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void int4_skipv_dense_kernel(
    const __half* __restrict__ Q,
    const uint32_t* __restrict__ K4,
    const __half* __restrict__ K_scale,
    const uint32_t* __restrict__ V4,
    const __half* __restrict__ V_scale,
    float* __restrict__ partial_O, float* __restrict__ partial_m, float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    __shared__ __half2 s_Q[G][16][4];
    int s_idx = blockIdx.x, h_kv = blockIdx.y, b = blockIdx.z;
    int sw_id = threadIdx.x >> 4, slane = threadIdx.x & 15;
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = (b * H_kv + h_kv) * G + g;
            float4 qv = *reinterpret_cast<const float4*>(Q + hq * HEAD_DIM + slane * 8);
            const __half2* qp = reinterpret_cast<const __half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Q[g][slane][k] = qp[k];
        }
    }
    __syncthreads();

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    float m[G], ls[G], o[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) { m[g] = -1e30f; ls[g] = 0.0f; for (int k = 0; k < 8; ++k) o[g][k] = 0.0f; }

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const uint32_t* K4_base = K4 + kv_off * 16;
    const uint32_t* V4_base = V4 + kv_off * 16;
    const __half* Ks_base = K_scale + kv_off;
    const __half* Vs_base = V_scale + kv_off;

    __half2 h_sub = __float2half2_rn(1032.0f);
    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        uint32_t kw = K4_base[(size_t)t * 16 + slane];
        float ks = __half2float(Ks_base[t]) * inv_sqrt_d;
        __half2 kh0 = unpack_2x_int4_h2(kw,       h_sub);
        __half2 kh1 = unpack_2x_int4_h2(kw >> 8,  h_sub);
        __half2 kh2 = unpack_2x_int4_h2(kw >> 16, h_sub);
        __half2 kh3 = unpack_2x_int4_h2(kw >> 24, h_sub);

        float dots[G];
        bool need_v = false;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            __half2 acc = __hmul2(s_Q[g][slane][0], kh0);
            acc = __hfma2(s_Q[g][slane][1], kh1, acc);
            acc = __hfma2(s_Q[g][slane][2], kh2, acc);
            acc = __hfma2(s_Q[g][slane][3], kh3, acc);
            dots[g] = sw16_sum(__low2float(acc) + __high2float(acc)) * ks;
            if (dots[g] - m[g] >= -14.0f) need_v = true;
        }
        if (need_v) {
            uint32_t vw = V4_base[(size_t)t * 16 + slane];
            __half2 vs_h2 = __half2half2(Vs_base[t]);
            __half2 vh0 = __hmul2(unpack_2x_int4_h2(vw,       h_sub), vs_h2);
            __half2 vh1 = __hmul2(unpack_2x_int4_h2(vw >> 8,  h_sub), vs_h2);
            __half2 vh2 = __hmul2(unpack_2x_int4_h2(vw >> 16, h_sub), vs_h2);
            __half2 vh3 = __hmul2(unpack_2x_int4_h2(vw >> 24, h_sub), vs_h2);
            float vf[8] = {
                __low2float(vh0), __high2float(vh0), __low2float(vh1), __high2float(vh1),
                __low2float(vh2), __high2float(vh2), __low2float(vh3), __high2float(vh3)
            };
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float dot = dots[g];
                float m_new = fmaxf(m[g], dot);
                float alpha = __expf(m[g] - m_new);
                float beta  = __expf(dot - m_new);
                ls[g] = ls[g] * alpha + beta;
                #pragma unroll
                for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
                m[g] = m_new;
            }
        }
    }
    reduce16_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// 2. ZERO-SPILL TURBOQUANT-3B KERNEL (Fixes the 69 VGPR spills in tq3_v3<7>!)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void tq3_nospill_kernel(
    const __half* __restrict__ Q_rot,
    const __half* __restrict__ Q_qjl,
    const uint16_t* __restrict__ K2,
    const uint8_t* __restrict__ K_qjl,
    const __half2* __restrict__ K_meta,
    const uint8_t* __restrict__ V3,
    const __half* __restrict__ V_scale,
    const float* __restrict__ cb2_global,
    const float* __restrict__ cb3_global,
    float* __restrict__ partial_O, float* __restrict__ partial_m, float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    __shared__ float s_cb2[4];
    __shared__ float s_cb3[8];
    __shared__ __half2 s_Qr[G][16][4];
    __shared__ __half2 s_Qj[G][16][4];

    int s_idx = blockIdx.x, h_kv = blockIdx.y, b = blockIdx.z;
    int sw_id = threadIdx.x >> 4, slane = threadIdx.x & 15;
    if (threadIdx.x < 4) s_cb2[threadIdx.x] = cb2_global[threadIdx.x];
    if (threadIdx.x < 8) s_cb3[threadIdx.x] = cb3_global[threadIdx.x];
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = (b * H_kv + h_kv) * G + g;
            float4 qr = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 8);
            float4 qj = *reinterpret_cast<const float4*>(Q_qjl + hq * HEAD_DIM + slane * 8);
            const __half2* pr = reinterpret_cast<const __half2*>(&qr);
            const __half2* pj = reinterpret_cast<const __half2*>(&qj);
            #pragma unroll
            for (int k = 0; k < 4; ++k) { s_Qr[g][slane][k] = pr[k]; s_Qj[g][slane][k] = pj[k]; }
        }
    }
    __syncthreads();

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    float m[G], ls[G], o[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) { m[g] = -1e30f; ls[g] = 0.0f; for (int k = 0; k < 8; ++k) o[g][k] = 0.0f; }

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const uint16_t* K2_base = K2 + kv_off * 16;
    const uint8_t*  Kq_base = K_qjl + kv_off * 16;
    const __half2*  Km_base = K_meta + kv_off;
    const uint8_t*  V3_base = V3 + kv_off * 48;
    const __half*   Vs_base = V_scale + kv_off;

    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        uint16_t k2w = K2_base[(size_t)t * 16 + slane];
        uint8_t  kqb = Kq_base[(size_t)t * 16 + slane];
        __half2  km  = Km_base[t];
        float ks = __low2float(km) * inv_sqrt_d;
        float qs_c = __high2float(km) * inv_sqrt_d;
        float vs = __half2float(Vs_base[t]);
        const uint8_t* vp = V3_base + (size_t)t * 48 + slane * 3;
        uint32_t v24 = (uint32_t)vp[0] | ((uint32_t)vp[1] << 8) | ((uint32_t)vp[2] << 16);

        __half2 kh[4], sgn[4];
        float vf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            kh[k] = __halves2half2(__float2half(s_cb2[(k2w >> (k * 4)) & 3u]), __float2half(s_cb2[(k2w >> (k * 4 + 2)) & 3u]));
            float s0 = ((kqb >> (2 * k)) & 1u) ? 1.0f : -1.0f;
            float s1 = ((kqb >> (2 * k + 1)) & 1u) ? 1.0f : -1.0f;
            sgn[k] = __halves2half2(__float2half(s0), __float2half(s1));
            vf[2 * k]     = s_cb3[(v24 >> (k * 6)) & 7u] * vs;
            vf[2 * k + 1] = s_cb3[(v24 >> (k * 6 + 3)) & 7u] * vs;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            __half2 ar = __hmul2(s_Qr[g][slane][0], kh[0]);
            ar = __hfma2(s_Qr[g][slane][1], kh[1], ar);
            ar = __hfma2(s_Qr[g][slane][2], kh[2], ar);
            ar = __hfma2(s_Qr[g][slane][3], kh[3], ar);
            __half2 aj = __hmul2(s_Qj[g][slane][0], sgn[0]);
            aj = __hfma2(s_Qj[g][slane][1], sgn[1], aj);
            aj = __hfma2(s_Qj[g][slane][2], sgn[2], aj);
            aj = __hfma2(s_Qj[g][slane][3], sgn[3], aj);
            float dot = sw16_sum(__low2float(ar) + __high2float(ar)) * ks
                      + sw16_sum(__low2float(aj) + __high2float(aj)) * qs_c;
            float m_new = fmaxf(m[g], dot);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(dot - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }
    reduce16_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// 3. REGISTER-ONLY ZERO-LDS BIT-DECODE FOR BITSPIKE STAGE 1 (Even Faster!)
//    Replaces 8 LDS s_k2_lut[] lookups with pure register bit-ops:
//      half2_k = (mag_bit ? c1 : c0) ^ sign_bit_mask!
// ============================================================================
__device__ __forceinline__ __half2 decode_2dims_reg(uint32_t nib, uint32_t c0_lo, uint32_t diff_lo) {
    // nib bit0: mag0, bit1: sign0, bit2: mag1, bit3: sign1
    uint32_t m0 = c0_lo ^ (-(nib & 1u) & diff_lo);
    uint32_t s0 = (nib & 2u) << 14;
    uint32_t m1 = c0_lo ^ (-((nib >> 2) & 1u) & diff_lo);
    uint32_t s1 = (nib & 8u) << 12;
    uint32_t pk = (m0 ^ s0) | ((m1 ^ s1) << 16);
    return *reinterpret_cast<const __half2*>(&pk);
}

template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void bitspike_reg_stage1_kernel(
    const __half* __restrict__ Q_rot,
    const float* __restrict__ Q_norm,
    const uint32_t* __restrict__ K2_sm,
    const __half2* __restrict__ K_meta,
    int* __restrict__ surv_ids,
    unsigned int* __restrict__ surv_counts,
    int H_kv, int L, int L_stride, int S1,
    float inv_sqrt_d, float gain_s1, float kappa, float tau,
    int sink_s, int recent_w,
    uint16_t h_c0_bits, uint16_t h_c1_bits
) {
    __shared__ float s_Mref[G];
    __shared__ float s_sw_max[G][SW8_PER_BLK];
    __shared__ int   s_surv_buf[512];
    __shared__ unsigned int s_buf_cnt;
    __shared__ unsigned int s_global_base;

    int s_idx = blockIdx.x, h_kv = blockIdx.y, b = blockIdx.z;
    int tid = threadIdx.x, sw_id = tid >> 3, slane = tid & 7;
    int bh_kv = b * H_kv + h_kv;
    uint32_t c0_lo = (uint32_t)h_c0_bits;
    uint32_t diff_lo = (uint32_t)(h_c0_bits ^ h_c1_bits);

    __half2 q_h2[G][8];
    float qn_k[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int hq = bh_kv * G + g;
        const float4* qp = reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 16);
        float4 qv0 = qp[0], qv1 = qp[1];
        const __half2* p0 = reinterpret_cast<const __half2*>(&qv0);
        const __half2* p1 = reinterpret_cast<const __half2*>(&qv1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) { q_h2[g][k] = p0[k]; q_h2[g][k + 4] = p1[k]; }
        qn_k[g] = kappa * Q_norm[hq];
        if (tid == 0) s_Mref[g] = -1e30f;
    }
    if (tid == 0) s_buf_cnt = 0;
    __syncthreads();

    const uint32_t* K2_base = K2_sm + (size_t)bh_kv * L_stride * 8;
    const __half2*  Km_base = K_meta + (size_t)bh_kv * L_stride;
    float s1_const = inv_sqrt_d * gain_s1;

    float loc_max[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) loc_max[g] = -1e30f;

    int peek_starts[2] = {0, max(0, L - 64)};
    int peek_lens[2]   = {min(32, L), min(64, L)};
    for (int pk = 0; pk < 2; ++pk) {
        for (int off = sw_id; off < peek_lens[pk]; off += SW8_PER_BLK) {
            int t = peek_starts[pk] + off;
            uint32_t kw = K2_base[(size_t)t * 8 + slane];
            __half2 km = Km_base[t];
            float ks = __low2float(km) * s1_const, rn_p = __high2float(km);
            __half2 k0 = decode_2dims_reg(kw,       c0_lo, diff_lo);
            __half2 k1 = decode_2dims_reg(kw >> 4,  c0_lo, diff_lo);
            __half2 k2 = decode_2dims_reg(kw >> 8,  c0_lo, diff_lo);
            __half2 k3 = decode_2dims_reg(kw >> 12, c0_lo, diff_lo);
            __half2 k4 = decode_2dims_reg(kw >> 16, c0_lo, diff_lo);
            __half2 k5 = decode_2dims_reg(kw >> 20, c0_lo, diff_lo);
            __half2 k6 = decode_2dims_reg(kw >> 24, c0_lo, diff_lo);
            __half2 k7 = decode_2dims_reg(kw >> 28, c0_lo, diff_lo);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                __half2 acc = __hmul2(q_h2[g][0], k0);
                acc = __hfma2(q_h2[g][1], k1, acc); acc = __hfma2(q_h2[g][2], k2, acc);
                acc = __hfma2(q_h2[g][3], k3, acc); acc = __hfma2(q_h2[g][4], k4, acc);
                acc = __hfma2(q_h2[g][5], k5, acc); acc = __hfma2(q_h2[g][6], k6, acc);
                acc = __hfma2(q_h2[g][7], k7, acc);
                float z2 = sw8_sum(__low2float(acc) + __high2float(acc)) * ks;
                loc_max[g] = fmaxf(loc_max[g], z2 - qn_k[g] * rn_p);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) if (slane == 0) s_sw_max[g][sw_id] = loc_max[g];
    __syncthreads();
    if (tid < G) {
        float mg = -1e30f;
        for (int w = 0; w < SW8_PER_BLK; ++w) mg = fmaxf(mg, s_sw_max[tid][w]);
        s_Mref[tid] = mg;
    }
    __syncthreads();
    float M_ref[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) M_ref[g] = s_Mref[g];

    int tok_per_split = (L + S1 - 1) / S1;
    int t_start = s_idx * tok_per_split, t_end = min(t_start + tok_per_split, L);
    int recent_start = L - recent_w;
    int* my_surv_out = surv_ids + (size_t)bh_kv * L_stride;
    int iter_since_flush = 0;
    for (int base = t_start; base < t_end; base += SW8_PER_BLK) {
        int t = base + sw_id;
        if (t < t_end) {
            bool is_surv = (t < sink_s) || (t >= recent_start);
            if (!is_surv) {
                uint32_t kw = K2_base[(size_t)t * 8 + slane];
                __half2 km = Km_base[t];
                float ks = __low2float(km) * s1_const, rn_d = __high2float(km);
                __half2 k0 = decode_2dims_reg(kw,       c0_lo, diff_lo);
                __half2 k1 = decode_2dims_reg(kw >> 4,  c0_lo, diff_lo);
                __half2 k2 = decode_2dims_reg(kw >> 8,  c0_lo, diff_lo);
                __half2 k3 = decode_2dims_reg(kw >> 12, c0_lo, diff_lo);
                __half2 k4 = decode_2dims_reg(kw >> 16, c0_lo, diff_lo);
                __half2 k5 = decode_2dims_reg(kw >> 20, c0_lo, diff_lo);
                __half2 k6 = decode_2dims_reg(kw >> 24, c0_lo, diff_lo);
                __half2 k7 = decode_2dims_reg(kw >> 28, c0_lo, diff_lo);
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    __half2 acc = __hmul2(q_h2[g][0], k0);
                    acc = __hfma2(q_h2[g][1], k1, acc); acc = __hfma2(q_h2[g][2], k2, acc);
                    acc = __hfma2(q_h2[g][3], k3, acc); acc = __hfma2(q_h2[g][4], k4, acc);
                    acc = __hfma2(q_h2[g][5], k5, acc); acc = __hfma2(q_h2[g][6], k6, acc);
                    acc = __hfma2(q_h2[g][7], k7, acc);
                    float z2 = sw8_sum(__low2float(acc) + __high2float(acc)) * ks;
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
        if (++iter_since_flush == 14) {
            iter_since_flush = 0;
            __syncthreads();
            unsigned int cc = s_buf_cnt;
            if (cc >= 64u) {
                if (tid == 0) s_global_base = atomicAdd(&surv_counts[bh_kv], min(cc, 512u));
                __syncthreads();
                unsigned int nf = min(cc, 512u), gb = s_global_base;
                for (unsigned int i = tid; i < nf; i += BLOCK_THREADS) my_surv_out[gb + i] = s_surv_buf[i];
                __syncthreads();
                if (tid == 0) s_buf_cnt = 0;
                __syncthreads();
            }
        }
    }
    __syncthreads();
    unsigned int rem = s_buf_cnt;
    if (rem > 0u) {
        if (tid == 0) s_global_base = atomicAdd(&surv_counts[bh_kv], min(rem, 512u));
        __syncthreads();
        unsigned int nf = min(rem, 512u), gb = s_global_base;
        for (unsigned int i = tid; i < nf; i += BLOCK_THREADS) my_surv_out[gb + i] = s_surv_buf[i];
    }
}

// Fast on-GPU FWHT (for Q rotation & O inverse rotation inside timed E2E latency!)
__global__ void audit_fwht128_kernel(const __half* __restrict__ in, __half* __restrict__ out, int N) {
    int row = blockIdx.x, tid = threadIdx.x;
    if (row >= N) return;
    __shared__ float s[128];
    s[tid] = __half2float(in[row * 128 + tid]);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        int p = tid ^ step;
        float a = s[tid], b = s[p];
        __syncthreads();
        s[tid] = (tid < p) ? (a + b) : (b - a);
        __syncthreads();
    }
    out[row * 128 + tid] = __float2half(s[tid] * 0.0883883476f);
}

extern "C" {

#define DISP_AUDIT(G, K, grid, blk, ...) \
    if (G == 7) { hipLaunchKernelGGL((K<7>), grid, blk, 0, 0, __VA_ARGS__); } \
    else if (G == 4) { hipLaunchKernelGGL((K<4>), grid, blk, 0, 0, __VA_ARGS__); } \
    else { hipLaunchKernelGGL((K<1>), grid, blk, 0, 0, __VA_ARGS__); }

void launch_int4_reg(
    const void* Q, const void* K4, const void* Ks, const void* V4, const void* Vs,
    void* pO, void* pm, void* pl, void* oO,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISP_AUDIT(G, int4_reg_dense_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q, (const uint32_t*)K4, (const __half*)Ks, (const uint32_t*)V4, (const __half*)Vs,
        (float*)pO, (float*)pm, (float*)pl, H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(audit_splitk_reduce, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)pO, (const float*)pm, (const float*)pl, (float*)oO, H_kv * G, S);
}

void launch_int4_skipv(
    const void* Q, const void* K4, const void* Ks, const void* V4, const void* Vs,
    void* pO, void* pm, void* pl, void* oO,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISP_AUDIT(G, int4_skipv_dense_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q, (const uint32_t*)K4, (const __half*)Ks, (const uint32_t*)V4, (const __half*)Vs,
        (float*)pO, (float*)pm, (float*)pl, H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(audit_splitk_reduce, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)pO, (const float*)pm, (const float*)pl, (float*)oO, H_kv * G, S);
}

void launch_tq3_nospill(
    const void* Qr, const void* Qj, const void* K2, const void* Kq, const void* Km,
    const void* V3, const void* Vs, const void* cb2, const void* cb3,
    void* pO, void* pm, void* pl, void* oO,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISP_AUDIT(G, tq3_nospill_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Qr, (const __half*)Qj, (const uint16_t*)K2, (const uint8_t*)Kq, (const __half2*)Km,
        (const uint8_t*)V3, (const __half*)Vs, (const float*)cb2, (const float*)cb3,
        (float*)pO, (float*)pm, (float*)pl, H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(audit_splitk_reduce, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)pO, (const float*)pm, (const float*)pl, (float*)oO, H_kv * G, S);
}

void launch_bs_reg_s1(
    const void* Qr, const void* Qn, const void* K2, const void* Km,
    void* sids, void* scnt, int B, int H_kv, int G, int L, int L_stride, int S1,
    float inv_sqrt_d, float gain_s1, float kappa, float tau, int sink_s, int recent_w,
    uint16_t c0, uint16_t c1
) {
    (void)hipMemsetAsync(scnt, 0, (size_t)(B * H_kv) * sizeof(unsigned int), 0);
    DISP_AUDIT(G, bitspike_reg_stage1_kernel, dim3(S1, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Qr, (const float*)Qn, (const uint32_t*)K2, (const __half2*)Km,
        (int*)sids, (unsigned int*)scnt, H_kv, L, L_stride, S1, inv_sqrt_d, gain_s1, kappa, tau, sink_s, recent_w, c0, c1);
}

void launch_fwht128(const void* in, void* out, int N) {
    hipLaunchKernelGGL(audit_fwht128_kernel, dim3(N), dim3(128), 0, 0, (const __half*)in, (__half*)out, N);
}

} // extern "C"
