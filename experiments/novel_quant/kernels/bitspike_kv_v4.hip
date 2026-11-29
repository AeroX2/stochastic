// ============================================================================
// BitSpike-KV v4: Adds G=5 (Qwen2.5-14B/32B) and Full D=256 Suite (Qwen3.5/3.8)
// Built cleanly on top of bitspike_kv_v3.hip (zero modifications to v3!).
// ============================================================================
#include "bitspike_kv_v3.hip"

#define HEAD_DIM_256 256
#define SUBWARP32 32
#define SW32_PER_BLK (BLOCK_THREADS / SUBWARP32) // 8

__device__ __forceinline__ float subwarp32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

template <int G>
__device__ __forceinline__ void reduce_8_subwarps_d256_and_store(
    float m_reg[G], float l_reg[G], float o_reg[G][8],
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int b, int H_kv, int h_kv, int S, int s_idx,
    int sw_id, int slane
) {
    __shared__ float s_m[SW32_PER_BLK];
    __shared__ float s_l[SW32_PER_BLK];
    __shared__ float s_o[SW32_PER_BLK][HEAD_DIM_256];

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

        float m_blk = -1e30f;
        #pragma unroll
        for (int w = 0; w < SW32_PER_BLK; ++w) m_blk = fmaxf(m_blk, s_m[w]);
        float l_blk = 0.0f;
        float o_blk = 0.0f;
        #pragma unroll
        for (int w = 0; w < SW32_PER_BLK; ++w) {
            float lw = s_l[w];
            if (lw > 0.0f) {
                float sc = __expf(s_m[w] - m_blk);
                l_blk += lw * sc;
                o_blk += sc * s_o[w][tid];
            }
        }
        int bhq = (b * H_kv + h_kv) * G + g;
        partial_O[((size_t)bhq * S + s_idx) * HEAD_DIM_256 + tid] = o_blk;
        if (tid == 0) {
            partial_m[bhq * S + s_idx] = m_blk;
            partial_l[bhq * S + s_idx] = l_blk;
        }
        __syncthreads();
    }
}

__global__ void splitk_reduce_d256_kernel(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ out_O,
    int H_q, int S
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..255
    int bh = b * H_q + h;

    const float* pm = partial_m + bh * S;
    const float* pl = partial_l + bh * S;
    const float* po = partial_O + (size_t)bh * S * HEAD_DIM_256;

    float m_all = -1e30f;
    for (int s = 0; s < S; ++s) m_all = fmaxf(m_all, pm[s]);

    float l_all = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        float ls = pl[s];
        if (ls > 0.0f) {
            float sc = __expf(pm[s] - m_all);
            l_all += ls * sc;
            acc += sc * po[s * HEAD_DIM_256 + d];
        }
    }
    out_O[bh * HEAD_DIM_256 + d] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
}

// ============================================================================
// D=256 FP16 Dense FlashDecoding (1024 B/tok, 32-lane subwarp, float4)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void fp16_d256_kernel(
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
    int sw_id = threadIdx.x >> 5;
    int slane = threadIdx.x & 31;

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    __shared__ __half2 s_Q[G][32][4];
    float m[G], ls[G], o[G][8];
    __half2 scale_h2 = __float2half2_rn(inv_sqrt_d);
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = (b * H_kv + h_kv) * G + g;
            float4 qv = *reinterpret_cast<const float4*>(Q + hq * HEAD_DIM_256 + slane * 8);
            const __half2* qp = reinterpret_cast<const __half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Q[g][slane][k] = __hmul2(qp[k], scale_h2);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -1e30f;
        ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    const float4* K_base = reinterpret_cast<const float4*>(K + ((size_t)(b * H_kv + h_kv) * L_stride) * HEAD_DIM_256);
    const float4* V_base = reinterpret_cast<const float4*>(V + ((size_t)(b * H_kv + h_kv) * L_stride) * HEAD_DIM_256);

    for (int t = t_start + sw_id; t < t_end; t += SW32_PER_BLK) {
        float4 kv = K_base[(size_t)t * 32 + slane];
        float4 vv = V_base[(size_t)t * 32 + slane];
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
            __half2 acc = __hmul2(s_Q[g][slane][0], kp[0]);
            acc = __hfma2(s_Q[g][slane][1], kp[1], acc);
            acc = __hfma2(s_Q[g][slane][2], kp[2], acc);
            acc = __hfma2(s_Q[g][slane][3], kp[3], acc);
            float dot = subwarp32_sum(__low2float(acc) + __high2float(acc));
            float m_new = fmaxf(m[g], dot);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(dot - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    reduce_8_subwarps_d256_and_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// D=256 Hadamard-4b Dense FlashDecoding (260 B/tok, 32-lane subwarp)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void had4_d256_kernel(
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
    __shared__ __half2 s_Q[G][32][4];
    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 5;
    int slane = threadIdx.x & 31;

    if (threadIdx.x < 16) s_cb4[threadIdx.x] = cb4_global[threadIdx.x];
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = (b * H_kv + h_kv) * G + g;
            float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM_256 + slane * 8);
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
    for (int g = 0; g < G; ++g) {
        m[g] = -1e30f; ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const uint32_t* K4_base = K4 + kv_off * 32;
    const uint32_t* V4_base = V4 + kv_off * 32;
    const __half* Ks_base   = K_scale + kv_off;
    const __half* Vs_base   = V_scale + kv_off;

    for (int t = t_start + sw_id; t < t_end; t += SW32_PER_BLK) {
        uint32_t kw = K4_base[(size_t)t * 32 + slane];
        uint32_t vw = V4_base[(size_t)t * 32 + slane];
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
            __half2 acc = __hmul2(s_Q[g][slane][0], kh2[0]);
            acc = __hfma2(s_Q[g][slane][1], kh2[1], acc);
            acc = __hfma2(s_Q[g][slane][2], kh2[2], acc);
            acc = __hfma2(s_Q[g][slane][3], kh2[3], acc);
            float dot = subwarp32_sum(__low2float(acc) + __high2float(acc)) * ks;
            float m_new = fmaxf(m[g], dot);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(dot - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    reduce_8_subwarps_d256_and_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S, s_idx, sw_id, slane);
}

// ============================================================================
// D=256 BitSpike-KV Stage 1: 16-Lane Subwarp (16 dims/lane = 1x uint32_t load!)
//   - 4 tokens/wavefront, 16 tokens/block, 68 B/tok (15.1x less than FP16!)
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void bitspike_d256_stage1_kernel(
    const __half* __restrict__ Q_rot,
    const float* __restrict__ Q_norm,
    const uint32_t* __restrict__ K2_sm,      // (B, H_kv, L, 16)
    const __half2* __restrict__ K_meta,      // (B, H_kv, L) .x=k_scale, .y=res_norm/256
    int* __restrict__ surv_ids,
    unsigned int* __restrict__ surv_counts,
    int H_kv, int L, int L_stride, int S1,
    float inv_sqrt_d, float gain_s1, float kappa, float tau,
    int sink_s, int recent_w,
    uint16_t h_c0_bits, uint16_t h_c1_bits
) {
    __shared__ float   s_Mref[G];
    __shared__ float   s_sw_max[G][SW16_PER_BLK];
    __shared__ int     s_surv_buf[512];
    __shared__ unsigned int s_buf_cnt;
    __shared__ unsigned int s_global_base;
    __shared__ __half2 s_k2_lut[16];
    __shared__ __half2 s_Q[G][16][8]; // 16 lanes x 8 half2 = 256 dims per head -> 0 spills even for G=8!

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int tid   = threadIdx.x;
    int sw_id = tid >> 4;   // 0..15 (16 tokens/block)
    int slane = tid & 15;   // 0..15 (owns 16 dims = 8 half2)
    int bh_kv = b * H_kv + h_kv;

    if (tid < 16) s_k2_lut[tid] = decode_2dims_k2_bits((uint32_t)tid, h_c0_bits, h_c1_bits);
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = bh_kv * G + g;
            const float4* qp = reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM_256 + slane * 16);
            float4 qv0 = qp[0];
            float4 qv1 = qp[1];
            const __half2* p0 = reinterpret_cast<const __half2*>(&qv0);
            const __half2* p1 = reinterpret_cast<const __half2*>(&qv1);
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
        qn_k[g] = kappa * Q_norm[bh_kv * G + g];
        if (tid == 0) s_Mref[g] = -1e30f;
    }
    if (tid == 0) s_buf_cnt = 0;
    __syncthreads();

    const uint32_t* K2_base = K2_sm  + (size_t)bh_kv * L_stride * 16;
    const __half2*  Km_base = K_meta + (size_t)bh_kv * L_stride;
    float s1_const = inv_sqrt_d * gain_s1;

    float loc_max[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) loc_max[g] = -1e30f;

    int peek_starts[2] = {0, max(0, L - 64)};
    int peek_lens[2]   = {min(32, L), min(64, L)};
    for (int pk = 0; pk < 2; ++pk) {
        for (int off = sw_id; off < peek_lens[pk]; off += SW16_PER_BLK) {
            int t = peek_starts[pk] + off;
            uint32_t kw = K2_base[(size_t)t * 16 + slane];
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
                __half2 acc = __hmul2(s_Q[g][slane][0], k0);
                acc = __hfma2(s_Q[g][slane][1], k1, acc);
                acc = __hfma2(s_Q[g][slane][2], k2, acc);
                acc = __hfma2(s_Q[g][slane][3], k3, acc);
                acc = __hfma2(s_Q[g][slane][4], k4, acc);
                acc = __hfma2(s_Q[g][slane][5], k5, acc);
                acc = __hfma2(s_Q[g][slane][6], k6, acc);
                acc = __hfma2(s_Q[g][slane][7], k7, acc);
                float z2 = subwarp16_sum(__low2float(acc) + __high2float(acc)) * ks;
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
        for (int w = 0; w < SW16_PER_BLK; ++w) mg = fmaxf(mg, s_sw_max[tid][w]);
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
    int* my_surv_out = surv_ids + (size_t)bh_kv * L_stride;

    int iter_since_flush = 0;
    for (int base = t_start; base < t_end; base += SW16_PER_BLK) {
        int t = base + sw_id;
        if (t < t_end) {
            bool is_surv = (t < sink_s) || (t >= recent_start);
            if (!is_surv) {
                uint32_t kw = K2_base[(size_t)t * 16 + slane];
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
                    __half2 acc = __hmul2(s_Q[g][slane][0], k0);
                    acc = __hfma2(s_Q[g][slane][1], k1, acc);
                    acc = __hfma2(s_Q[g][slane][2], k2, acc);
                    acc = __hfma2(s_Q[g][slane][3], k3, acc);
                    acc = __hfma2(s_Q[g][slane][4], k4, acc);
                    acc = __hfma2(s_Q[g][slane][5], k5, acc);
                    acc = __hfma2(s_Q[g][slane][6], k6, acc);
                    acc = __hfma2(s_Q[g][slane][7], k7, acc);
                    float z2 = subwarp16_sum(__low2float(acc) + __high2float(acc)) * ks;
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
        if (iter_since_flush == 28) {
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
// D=256 BitSpike-KV Stage 2: 32-Lane Subwarp Load-Balanced Refinement + 4b V
// ============================================================================
template <int G>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void bitspike_d256_stage2_kernel(
    const __half* __restrict__ Q_rot,
    const uint16_t* __restrict__ K2_sm,      // (B, H_kv, L, 32)
    const __half2* __restrict__ K_meta,
    const uint16_t* __restrict__ K_res,      // (B, H_kv, L, 32)
    const uint32_t* __restrict__ V4,         // (B, H_kv, L, 32)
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
    __shared__ __half2 s_Q[G][32][4];

    int s_idx = blockIdx.x;
    int h_kv  = blockIdx.y;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 5;
    int slane = threadIdx.x & 31;
    int bh_kv = b * H_kv + h_kv;

    if (threadIdx.x < 16) {
        s_cb4_n[threadIdx.x] = cb4_nested_glob[threadIdx.x];
        s_cb4_v[threadIdx.x] = cb4_v_glob[threadIdx.x];
    }
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int hq = bh_kv * G + g;
            float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM_256 + slane * 8);
            const __half2* qp = reinterpret_cast<const __half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Q[g][slane][k] = qp[k];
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
        m[g] = -1e30f; ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    size_t kv_off = (size_t)bh_kv * L_stride;
    const uint16_t* K2_base   = K2_sm + kv_off * 32;
    const __half2*  Km_base   = K_meta + kv_off;
    const uint16_t* Kres_base = K_res + kv_off * 32;
    const uint32_t* V4_base   = V4 + kv_off * 32;
    const __half*   Vs_base   = V_scale + kv_off;
    const int*      ids_base  = surv_ids + kv_off;

    for (int idx = i_start + sw_id; idx < i_end; idx += SW32_PER_BLK) {
        int t = ids_base[idx];
        uint16_t k2w = K2_base[(size_t)t * 32 + slane];
        uint16_t krw = Kres_base[(size_t)t * 32 + slane];
        uint32_t vw  = V4_base[(size_t)t * 32 + slane];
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
            float z4 = subwarp32_sum(__low2float(acc) + __high2float(acc)) * ks;
            float m_new = fmaxf(m[g], z4);
            float alpha = __expf(m[g] - m_new);
            float beta  = __expf(z4 - m_new);
            ls[g] = ls[g] * alpha + beta;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = o[g][k] * alpha + beta * vf[k];
            m[g] = m_new;
        }
    }

    reduce_8_subwarps_d256_and_store<G>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv, h_kv, S2, s_idx, sw_id, slane);
}

// ============================================================================
// ZERO-SPILL G=8 (2 x G=4) D=128 Kernels for Qwen2.5-72B (H_kv=8, G=8):
//   Splits each G=8 group into 2 blocks of G=4 (grid.y = H_kv * 2), dropping
//   VGPRs from 128+spills down to ~70-90 VGPRs with ZERO VGPR spills!
// ============================================================================
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void fp16_g8_nospill_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    int s_idx = blockIdx.x;
    int h_blk = blockIdx.y; // 0 .. 2*H_kv - 1
    int h_kv  = h_blk >> 1;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 4;
    int slane = threadIdx.x & 15;

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    __half2 q_reg[4][4];
    float m[4], ls[4], o[4][8];
    __half2 scale_h2 = __float2half2_rn(inv_sqrt_d);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int hq = (b * (H_kv * 2) + h_blk) * 4 + g;
        float4 qv = *reinterpret_cast<const float4*>(Q + hq * HEAD_DIM + slane * 8);
        const __half2* qp = reinterpret_cast<const __half2*>(&qv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) q_reg[g][k] = __hmul2(qp[k], scale_h2);
        m[g] = -1e30f; ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const __half* K_base = K + kv_off * HEAD_DIM;
    const __half* V_base = V + kv_off * HEAD_DIM;

    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        float4 kv = *reinterpret_cast<const float4*>(K_base + (size_t)t * HEAD_DIM + slane * 8);
        float4 vv = *reinterpret_cast<const float4*>(V_base + (size_t)t * HEAD_DIM + slane * 8);
        const __half2* kp = reinterpret_cast<const __half2*>(&kv);
        const __half2* vp = reinterpret_cast<const __half2*>(&vv);
        float vf[8] = {
            __low2float(vp[0]), __high2float(vp[0]), __low2float(vp[1]), __high2float(vp[1]),
            __low2float(vp[2]), __high2float(vp[2]), __low2float(vp[3]), __high2float(vp[3])
        };
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            __half2 acc = __hmul2(q_reg[g][0], kp[0]);
            acc = __hfma2(q_reg[g][1], kp[1], acc);
            acc = __hfma2(q_reg[g][2], kp[2], acc);
            acc = __hfma2(q_reg[g][3], kp[3], acc);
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
    reduce_16_subwarps_and_store<4>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv * 2, h_blk, S, s_idx, sw_id, slane);
}

__global__ __launch_bounds__(BLOCK_THREADS, 2)
void had4_g8_nospill_kernel(
    const __half* __restrict__ Q_rot,
    const uint32_t* __restrict__ K4,
    const __half* __restrict__ K_scale,
    const uint32_t* __restrict__ V4,
    const __half* __restrict__ V_scale,
    const float* __restrict__ cb4,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L, int L_stride, int S, float inv_sqrt_d
) {
    __shared__ float s_cb4[16];
    if (threadIdx.x < 16) s_cb4[threadIdx.x] = cb4[threadIdx.x];
    __syncthreads();

    int s_idx = blockIdx.x;
    int h_blk = blockIdx.y;
    int h_kv  = h_blk >> 1;
    int b     = blockIdx.z;
    int sw_id = threadIdx.x >> 4;
    int slane = threadIdx.x & 15;

    int tok_per_split = (L + S - 1) / S;
    int t_start = s_idx * tok_per_split;
    int t_end   = min(t_start + tok_per_split, L);

    __half2 q_reg[4][4];
    float m[4], ls[4], o[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int hq = (b * (H_kv * 2) + h_blk) * 4 + g;
        float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 8);
        const __half2* qp = reinterpret_cast<const __half2*>(&qv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) q_reg[g][k] = qp[k];
        m[g] = -1e30f; ls[g] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    size_t kv_off = (size_t)(b * H_kv + h_kv) * L_stride;
    const uint32_t* K4_base = K4 + kv_off * 16;
    const uint32_t* V4_base = V4 + kv_off * 16;
    const __half* Ks_base = K_scale + kv_off;
    const __half* Vs_base = V_scale + kv_off;

    for (int t = t_start + sw_id; t < t_end; t += SW16_PER_BLK) {
        uint32_t kw = K4_base[(size_t)t * 16 + slane];
        uint32_t vw = V4_base[(size_t)t * 16 + slane];
        float ks = __half2float(Ks_base[t]) * inv_sqrt_d;
        float vs = __half2float(Vs_base[t]);
        __half2 kh2[4];
        float vf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            kh2[k] = __halves2half2(__float2half(s_cb4[(kw >> (k * 8)) & 0xFu]),
                                    __float2half(s_cb4[(kw >> (k * 8 + 4)) & 0xFu]));
            vf[2 * k]     = s_cb4[(vw >> (k * 8)) & 0xFu] * vs;
            vf[2 * k + 1] = s_cb4[(vw >> (k * 8 + 4)) & 0xFu] * vs;
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            __half2 acc = __hmul2(q_reg[g][0], kh2[0]);
            acc = __hfma2(q_reg[g][1], kh2[1], acc);
            acc = __hfma2(q_reg[g][2], kh2[2], acc);
            acc = __hfma2(q_reg[g][3], kh2[3], acc);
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
    reduce_16_subwarps_and_store<4>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv * 2, h_blk, S, s_idx, sw_id, slane);
}

__global__ __launch_bounds__(BLOCK_THREADS, 2)
void bitspike_s2_g8_nospill_kernel(
    const __half* __restrict__ Q_rot,
    const uint16_t* __restrict__ K2_sm,
    const __half2* __restrict__ K_meta,
    const uint16_t* __restrict__ K_res,
    const uint32_t* __restrict__ V4,
    const __half* __restrict__ V_scale,
    const int* __restrict__ surv_ids,
    const unsigned int* __restrict__ surv_counts,
    const float* __restrict__ cb4_nested,
    const float* __restrict__ cb4_v,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int H_kv, int L_stride, int S2, float inv_sqrt_d
) {
    __shared__ float s_cb4_n[16];
    __shared__ float s_cb4_v[16];
    __shared__ __half2 s_Q[4][16][4];
    int tid = threadIdx.x;
    int s_idx = blockIdx.x;
    int h_blk = blockIdx.y;
    int h_kv  = h_blk >> 1;
    int b     = blockIdx.z;
    int bh_kv = b * H_kv + h_kv;
    int sw_id = tid >> 4;
    int slane = tid & 15;

    if (tid < 16) { s_cb4_n[tid] = cb4_nested[tid]; s_cb4_v[tid] = cb4_v[tid]; }
    if (sw_id == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int hq = (b * (H_kv * 2) + h_blk) * 4 + g;
            float4 qv = *reinterpret_cast<const float4*>(Q_rot + hq * HEAD_DIM + slane * 8);
            const __half2* qp = reinterpret_cast<const __half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_Q[g][slane][k] = qp[k];
        }
    }
    __syncthreads();

    int n_surv = (int)surv_counts[bh_kv];
    int per_split = (n_surv + S2 - 1) / S2;
    int i_start = s_idx * per_split;
    int i_end   = min(i_start + per_split, n_surv);

    float m[4], ls[4], o[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        m[g] = -1e30f; ls[g] = 0.0f;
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
            kh2[k] = __halves2half2(__float2half(s_cb4_n[c0 * 4u + r0]),
                                    __float2half(s_cb4_n[c1 * 4u + r1]));
            vf[2 * k]     = s_cb4_v[(vw >> (k * 8)) & 0xFu] * vs;
            vf[2 * k + 1] = s_cb4_v[(vw >> (k * 8 + 4)) & 0xFu] * vs;
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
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
    reduce_16_subwarps_and_store<4>(m, ls, o, partial_O, partial_m, partial_l, b, H_kv * 2, h_blk, S2, s_idx, sw_id, slane);
}

extern "C" {

#define DISPATCH_G_V4(G, KERNEL, grid, block, ...) \
    if (G == 7) { hipLaunchKernelGGL((KERNEL<7>), grid, block, 0, 0, __VA_ARGS__); } \
    else if (G == 6) { hipLaunchKernelGGL((KERNEL<6>), grid, block, 0, 0, __VA_ARGS__); } \
    else if (G == 5) { hipLaunchKernelGGL((KERNEL<5>), grid, block, 0, 0, __VA_ARGS__); } \
    else if (G == 4) { hipLaunchKernelGGL((KERNEL<4>), grid, block, 0, 0, __VA_ARGS__); } \
    else { hipLaunchKernelGGL((KERNEL<1>), grid, block, 0, 0, __VA_ARGS__); }

#define DISPATCH_G_D256(G, KERNEL, grid, block, ...) \
    if (G == 8) { hipLaunchKernelGGL((KERNEL<8>), grid, block, 0, 0, __VA_ARGS__); } \
    else if (G == 4) { hipLaunchKernelGGL((KERNEL<4>), grid, block, 0, 0, __VA_ARGS__); } \
    else if (G == 2) { hipLaunchKernelGGL((KERNEL<2>), grid, block, 0, 0, __VA_ARGS__); } \
    else { hipLaunchKernelGGL((KERNEL<1>), grid, block, 0, 0, __VA_ARGS__); }

void launch_fp16_v4(
    const void* Q, const void* K, const void* V,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    if (G == 8) {
        hipLaunchKernelGGL(fp16_g8_nospill_kernel, dim3(S, H_kv * 2, B), dim3(BLOCK_THREADS), 0, 0,
            (const __half*)Q, (const __half*)K, (const __half*)V,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L, L_stride, S, inv_sqrt_d);
    } else {
        DISPATCH_G_V4(G, fp16_v3_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
            (const __half*)Q, (const __half*)K, (const __half*)V,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L, L_stride, S, inv_sqrt_d);
    }
    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_had4_v4(
    const void* Q_rot, const void* K4, const void* K_scale,
    const void* V4, const void* V_scale, const void* cb4,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    if (G == 8) {
        hipLaunchKernelGGL(had4_g8_nospill_kernel, dim3(S, H_kv * 2, B), dim3(BLOCK_THREADS), 0, 0,
            (const __half*)Q_rot, (const uint32_t*)K4, (const __half*)K_scale,
            (const uint32_t*)V4, (const __half*)V_scale, (const float*)cb4,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L, L_stride, S, inv_sqrt_d);
    } else {
        DISPATCH_G_V4(G, had4_v3_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
            (const __half*)Q_rot, (const uint32_t*)K4, (const __half*)K_scale,
            (const uint32_t*)V4, (const __half*)V_scale, (const float*)cb4,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L, L_stride, S, inv_sqrt_d);
    }
    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_tq3_v4(
    const void* Q_rot, const void* Q_qjl,
    const void* K2, const void* K_qjl, const void* K_meta,
    const void* V3, const void* V_scale,
    const void* cb2, const void* cb3,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    if (G == 8) {
        hipLaunchKernelGGL((tq3_v3_kernel<8>), dim3(S, H_kv, B), dim3(BLOCK_THREADS), 0, 0,
            (const __half*)Q_rot, (const __half*)Q_qjl,
            (const uint16_t*)K2, (const uint8_t*)K_qjl, (const __half2*)K_meta,
            (const uint8_t*)V3, (const __half*)V_scale,
            (const float*)cb2, (const float*)cb3,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L, L_stride, S, inv_sqrt_d);
    } else {
        DISPATCH_G_V4(G, tq3_v3_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
            (const __half*)Q_rot, (const __half*)Q_qjl,
            (const uint16_t*)K2, (const uint8_t*)K_qjl, (const __half2*)K_meta,
            (const uint8_t*)V3, (const __half*)V_scale,
            (const float*)cb2, (const float*)cb3,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L, L_stride, S, inv_sqrt_d);
    }
    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_bitspike_v4(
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
    if (G == 8) {
        hipLaunchKernelGGL((bitspike_v3_stage1_kernel<8>), dim3(S1, H_kv, B), dim3(BLOCK_THREADS), 0, 0,
            (const __half*)Q_rot, (const float*)Q_norm,
            (const uint32_t*)K2_sm, (const __half2*)K_meta,
            (int*)surv_ids, (unsigned int*)surv_counts,
            H_kv, L, L_stride, S1, inv_sqrt_d, gain_s1, kappa, tau,
            sink_s, recent_w, h_c0_bits, h_c1_bits);
        hipLaunchKernelGGL(bitspike_s2_g8_nospill_kernel, dim3(S2, H_kv * 2, B), dim3(BLOCK_THREADS), 0, 0,
            (const __half*)Q_rot,
            (const uint16_t*)K2_sm, (const __half2*)K_meta,
            (const uint16_t*)K_res, (const uint32_t*)V4, (const __half*)V_scale,
            (const int*)surv_ids, (const unsigned int*)surv_counts,
            (const float*)cb4_nested, (const float*)cb4_v,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L_stride, S2, inv_sqrt_d);
    } else {
        DISPATCH_G_V4(G, bitspike_v3_stage1_kernel, dim3(S1, H_kv, B), dim3(BLOCK_THREADS),
            (const __half*)Q_rot, (const float*)Q_norm,
            (const uint32_t*)K2_sm, (const __half2*)K_meta,
            (int*)surv_ids, (unsigned int*)surv_counts,
            H_kv, L, L_stride, S1, inv_sqrt_d, gain_s1, kappa, tau,
            sink_s, recent_w, h_c0_bits, h_c1_bits);
        DISPATCH_G_V4(G, bitspike_v3_stage2_kernel, dim3(S2, H_kv, B), dim3(BLOCK_THREADS),
            (const __half*)Q_rot,
            (const uint16_t*)K2_sm, (const __half2*)K_meta,
            (const uint16_t*)K_res, (const uint32_t*)V4, (const __half*)V_scale,
            (const int*)surv_ids, (const unsigned int*)surv_counts,
            (const float*)cb4_nested, (const float*)cb4_v,
            (float*)partial_O, (float*)partial_m, (float*)partial_l,
            H_kv, L_stride, S2, inv_sqrt_d);
    }
    hipLaunchKernelGGL(splitk_reduce_v3_kernel, dim3(H_kv * G, B), dim3(128), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S2);
}

void launch_fp16_d256(
    const void* Q, const void* K, const void* V,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISPATCH_G_D256(G, fp16_d256_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q, (const __half*)K, (const __half*)V,
        (float*)partial_O, (float*)partial_m, (float*)partial_l,
        H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(splitk_reduce_d256_kernel, dim3(H_kv * G, B), dim3(256), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_had4_d256(
    const void* Q_rot, const void* K4, const void* K_scale,
    const void* V4, const void* V_scale, const void* cb4,
    void* partial_O, void* partial_m, void* partial_l, void* out_O,
    int B, int H_kv, int G, int L, int L_stride, int S, float inv_sqrt_d
) {
    DISPATCH_G_D256(G, had4_d256_kernel, dim3(S, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q_rot, (const uint32_t*)K4, (const __half*)K_scale,
        (const uint32_t*)V4, (const __half*)V_scale, (const float*)cb4,
        (float*)partial_O, (float*)partial_m, (float*)partial_l,
        H_kv, L, L_stride, S, inv_sqrt_d);
    hipLaunchKernelGGL(splitk_reduce_d256_kernel, dim3(H_kv * G, B), dim3(256), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S);
}

void launch_bitspike_d256(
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
    DISPATCH_G_D256(G, bitspike_d256_stage1_kernel, dim3(S1, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q_rot, (const float*)Q_norm,
        (const uint32_t*)K2_sm, (const __half2*)K_meta,
        (int*)surv_ids, (unsigned int*)surv_counts,
        H_kv, L, L_stride, S1, inv_sqrt_d, gain_s1, kappa, tau,
        sink_s, recent_w, h_c0_bits, h_c1_bits);
    DISPATCH_G_D256(G, bitspike_d256_stage2_kernel, dim3(S2, H_kv, B), dim3(BLOCK_THREADS),
        (const __half*)Q_rot,
        (const uint16_t*)K2_sm, (const __half2*)K_meta,
        (const uint16_t*)K_res, (const uint32_t*)V4, (const __half*)V_scale,
        (const int*)surv_ids, (const unsigned int*)surv_counts,
        (const float*)cb4_nested, (const float*)cb4_v,
        (float*)partial_O, (float*)partial_m, (float*)partial_l,
        H_kv, L_stride, S2, inv_sqrt_d);
    hipLaunchKernelGGL(splitk_reduce_d256_kernel, dim3(H_kv * G, B), dim3(256), 0, 0,
        (const float*)partial_O, (const float*)partial_m, (const float*)partial_l,
        (float*)out_O, H_kv * G, S2);
}

} // extern "C"
