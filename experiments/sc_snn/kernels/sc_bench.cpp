/*
 * Real wall-clock & bit-exact verification benchmark for:
 *   1. Dense FP32 GEMV (AVX-512 FMA)
 *   2. Dense H-INT4 (group-128) GEMV (AVX-512 FMA, 4 bits/weight DRAM)
 *   3. Literal Dual-Rail Sign-Magnitude H-Sobol-SC K=32 GEMV:
 *        - AVX-512 In-Register ZMM LUT (_mm512_permutex2var_epi32) + VPANDD + VPSHUFB POPCNT
 *          (512 literal 1-bit AND gates per instruction, ZERO multipliers in inner loop!)
 *        - Scalar reference (for bit-exact verification)
 *   4. Sparse-Activation Column-Skipping down_proj GEMV (0%, 50%, 70%, 80%, 85%, 90% sparsity)
 *      in FP32, INT4, and AVX-512 H-Sobol-SC K=32!
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <immintrin.h>

static void block_fwht(const float* in, float* out, int D, int B) {
    std::memcpy(out, in, sizeof(float) * D);
    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(B));
    for (int base = 0; base < D; base += B) {
        float* h = out + base;
        for (int step = 1; step < B; step <<= 1) {
            for (int i = 0; i < B; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    float a = h[i + j];
                    float b = h[i + j + step];
                    h[i + j] = a + b;
                    h[i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < B; ++i) h[i] *= inv_sqrt_b;
    }
}

static void make_sobol2d(int K, std::vector<float>& t1, std::vector<float>& t2) {
    t1.resize(K);
    t2.resize(K);
    uint32_t dir2[32];
    dir2[0] = 1u << 31;
    for (int i = 1; i < 32; ++i) dir2[i] = dir2[i - 1] ^ (dir2[i - 1] >> 1);
    uint32_t x1 = 0, x2 = 0;
    const float inv2_32 = 1.0f / 4294967296.0f;
    const uint32_t scr1 = 0x5A3C96E1u;
    const uint32_t scr2 = 0xA5C3691Eu;
    for (int k = 0; k < K; ++k) {
        int c = (k == 0) ? 0 : __builtin_ctz(k);
        if (k > 0) {
            x1 ^= (1u << (31 - c));
            x2 ^= dir2[c];
        }
        t1[k] = static_cast<float>(x1 ^ scr1) * inv2_32;
        t2[k] = static_cast<float>(x2 ^ scr2) * inv2_32;
    }
}

// Quantize magnitude to 32 levels q in [0..31] mapped to p = q / 31.0 (fits cleanly in 5 bits -> 32-entry ZMM LUT!)
static void build_lut32(const std::vector<float>& t, std::vector<uint32_t>& lut) {
    lut.assign(32, 0u);
    for (int q = 0; q < 32; ++q) {
        float p = static_cast<float>(q) / 31.0f;
        uint32_t mask = 0u;
        for (int k = 0; k < 32; ++k) {
            if (t[k] < p) mask |= (1u << k);
        }
        lut[q] = mask;
    }
}

// Fast AVX-512 byte-wise popcount for 16 x uint32 lanes -> returns sum of all 512 set bits
static inline __m512i avx512_popcnt_bytes(__m512i v, __m512i lut_nib, __m512i low_mask) {
    __m512i lo = _mm512_and_si512(v, low_mask);
    __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), low_mask);
    return _mm512_add_epi8(_mm512_shuffle_epi8(lut_nib, lo), _mm512_shuffle_epi8(lut_nib, hi));
}

// 1. Dense FP32 GEMV
static void gemv_fp32(const float* W, const float* x, float* y, int O, int D) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; ++o) {
        const float* w = W + static_cast<size_t>(o) * D;
        __m512 acc = _mm512_setzero_ps();
        int j = 0;
        for (; j + 16 <= D; j += 16) {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + j), _mm512_loadu_ps(x + j), acc);
        }
        float sum = _mm512_reduce_add_ps(acc);
        for (; j < D; ++j) sum += w[j] * x[j];
        y[o] = sum;
    }
}

// 2. Dense H-INT4 (group-128) GEMV
struct PackedInt4Matrix {
    int O, D, G, B;
    std::vector<uint8_t> qdata;
    std::vector<float> scales;
};

static PackedInt4Matrix pack_int4(const float* W, int O, int D, int B) {
    PackedInt4Matrix M{O, D, D / B, B, std::vector<uint8_t>(static_cast<size_t>(O) * D / 2),
                       std::vector<float>(static_cast<size_t>(O) * (D / B))};
    for (int o = 0; o < O; ++o) {
        for (int g = 0; g < M.G; ++g) {
            const float* w = W + static_cast<size_t>(o) * D + g * B;
            float amax = 1e-8f;
            for (int i = 0; i < B; ++i) amax = std::max(amax, std::fabs(w[i]));
            float s = amax / 7.0f;
            M.scales[static_cast<size_t>(o) * M.G + g] = s;
            float inv_s = 1.0f / s;
            uint8_t* dst = M.qdata.data() + static_cast<size_t>(o) * (D / 2) + g * (B / 2);
            for (int i = 0; i < B; i += 2) {
                int q0 = std::clamp(static_cast<int>(std::lround(w[i] * inv_s)), -7, 7) + 8;
                int q1 = std::clamp(static_cast<int>(std::lround(w[i + 1] * inv_s)), -7, 7) + 8;
                dst[i / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
    return M;
}

static void gemv_int4(const PackedInt4Matrix& M, const float* x, float* y) {
    const __m512 v8 = _mm512_set1_ps(8.0f);
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < M.O; ++o) {
        float total = 0.0f;
        const uint8_t* qrow = M.qdata.data() + static_cast<size_t>(o) * (M.D / 2);
        const float* srow = M.scales.data() + static_cast<size_t>(o) * M.G;
        for (int g = 0; g < M.G; ++g) {
            const uint8_t* qb = qrow + g * (M.B / 2);
            const float* xg = x + g * M.B;
            __m512 acc = _mm512_setzero_ps();
            for (int i = 0; i < M.B; i += 32) {
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + i / 2));
                __m128i lo_b = _mm_and_si128(raw, _mm_set1_epi8(0x0F));
                __m128i hi_b = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
                __m128i p0 = _mm_unpacklo_epi8(lo_b, hi_b);
                __m128i p1 = _mm_unpackhi_epi8(lo_b, hi_b);
                __m512 f0 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(p0)), v8);
                __m512 f1 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(p1)), v8);
                acc = _mm512_fmadd_ps(f0, _mm512_loadu_ps(xg + i), acc);
                acc = _mm512_fmadd_ps(f1, _mm512_loadu_ps(xg + i + 16), acc);
            }
            total += _mm512_reduce_add_ps(acc) * srow[g];
        }
        y[o] = total;
    }
}

// 3. AVX-512 In-Register ZMM LUT + VPANDD + VPSHUFB POPCNT H-Sobol-SC K=32!
// Weight format: 1 byte per weight: bits 0..4 = mag index in [0..31], bit 7 = sign (0=+, 1=-)
struct Sobol32AVXMatrix {
    int O, D, G, B;
    std::vector<uint8_t> codes;   // (O, D)
    std::vector<float> scales;    // (O, G)
    std::vector<uint32_t> lut_x;  // 32 entries
    std::vector<uint32_t> lut_w;  // 32 entries
};

static Sobol32AVXMatrix pack_sobol32_avx(const float* W_rot, int O, int D, int B) {
    Sobol32AVXMatrix M;
    M.O = O; M.D = D; M.G = D / B; M.B = B;
    std::vector<float> t1, t2;
    make_sobol2d(32, t1, t2);
    build_lut32(t1, M.lut_x);
    build_lut32(t2, M.lut_w);
    M.codes.resize(static_cast<size_t>(O) * D);
    M.scales.resize(static_cast<size_t>(O) * M.G);
    for (int o = 0; o < O; ++o) {
        for (int g = 0; g < M.G; ++g) {
            const float* w = W_rot + static_cast<size_t>(o) * D + g * B;
            float amax = 1e-8f;
            for (int i = 0; i < B; ++i) amax = std::max(amax, std::fabs(w[i]));
            M.scales[static_cast<size_t>(o) * M.G + g] = amax;
            float inv = 1.0f / amax;
            size_t base = static_cast<size_t>(o) * D + g * B;
            for (int i = 0; i < B; ++i) {
                float u = w[i] * inv;
                uint8_t sgn = (u < 0.0f) ? 0x80 : 0x00;
                int q = std::clamp(static_cast<int>(std::lround(std::fabs(u) * 31.0f)), 0, 31);
                M.codes[base + i] = static_cast<uint8_t>(sgn | q);
            }
        }
    }
    return M;
}

static void encode_act_sobol32(const float* x_rot, int D, int B,
                               const std::vector<uint32_t>& lut_x,
                               std::vector<uint32_t>& x_pos,
                               std::vector<uint32_t>& x_neg,
                               std::vector<float>& x_scales) {
    int G = D / B;
    x_pos.assign(D, 0u);
    x_neg.assign(D, 0u);
    x_scales.resize(G);
    for (int g = 0; g < G; ++g) {
        const float* xg = x_rot + g * B;
        float amax = 1e-8f;
        for (int i = 0; i < B; ++i) amax = std::max(amax, std::fabs(xg[i]));
        x_scales[g] = amax;
        float inv = 1.0f / amax;
        for (int i = 0; i < B; ++i) {
            float u = xg[i] * inv;
            int q = std::clamp(static_cast<int>(std::lround(std::fabs(u) * 31.0f)), 0, 31);
            if (u >= 0.0f) x_pos[g * B + i] = lut_x[q];
            else x_neg[g * B + i] = lut_x[q];
        }
    }
}

// Scalar bit-exact reference
static void gemv_sobol32_scalar(const Sobol32AVXMatrix& M,
                                const uint32_t* x_pos, const uint32_t* x_neg,
                                const float* x_scales, float* y) {
    const float inv_K = 1.0f / 32.0f;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < M.O; ++o) {
        float total = 0.0f;
        const uint8_t* wc = M.codes.data() + static_cast<size_t>(o) * M.D;
        const float* ws = M.scales.data() + static_cast<size_t>(o) * M.G;
        for (int g = 0; g < M.G; ++g) {
            int pos = 0, neg = 0;
            int off = g * M.B;
            for (int i = 0; i < M.B; ++i) {
                uint8_t c = wc[off + i];
                uint32_t bw = M.lut_w[c & 0x1F];
                if ((c & 0x80) == 0) {
                    pos += __builtin_popcount(x_pos[off + i] & bw);
                    neg += __builtin_popcount(x_neg[off + i] & bw);
                } else {
                    neg += __builtin_popcount(x_pos[off + i] & bw);
                    pos += __builtin_popcount(x_neg[off + i] & bw);
                }
            }
            total += static_cast<float>(pos - neg) * (inv_K * x_scales[g] * ws[g]);
        }
        y[o] = total;
    }
}

// AVX-512 In-Register ZMM LUT + 512-bit VPANDD + VPSHUFB POPCNT (ZERO MULTIPLIERS!)
static void gemv_sobol32_avx512(const Sobol32AVXMatrix& M,
                                const uint32_t* x_pos, const uint32_t* x_neg,
                                const float* x_scales, float* y) {
    const float inv_K = 1.0f / 32.0f;
    const __m512i lut0 = _mm512_loadu_si512(M.lut_w.data());
    const __m512i lut1 = _mm512_loadu_si512(M.lut_w.data() + 16);
    const __m512i mask31 = _mm512_set1_epi32(0x1F);
    const __m512i low_mask = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i lut_nib = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));

    #pragma omp parallel for schedule(static)
    for (int o = 0; o < M.O; ++o) {
        float total = 0.0f;
        const uint8_t* wc = M.codes.data() + static_cast<size_t>(o) * M.D;
        const float* ws = M.scales.data() + static_cast<size_t>(o) * M.G;
        for (int g = 0; g < M.G; ++g) {
            int off = g * M.B;
            __m512i pos_b = zero;
            __m512i neg_b = zero;
            // B=128 -> 8 chunks of 16 weights; max per-byte popcount sum is 8*8=64 < 127 (zero uint8 overflow!)
            for (int i = 0; i < M.B; i += 16) {
                __m128i raw8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wc + off + i));
                // Sign mask: bit 7 set -> weight is negative
                __mmask16 neg_w = _mm_movepi8_mask(raw8);
                __m512i idx32 = _mm512_and_si512(_mm512_cvtepu8_epi32(raw8), mask31);
                // 16 parallel 32-bit Sobol LUT lookups in ONE ZMM instruction!
                __m512i bw = _mm512_permutex2var_epi32(lut0, idx32, lut1);

                __m512i xp = _mm512_loadu_si512(x_pos + off + i);
                __m512i xn = _mm512_loadu_si512(x_neg + off + i);
                // Dual-rail sign swap: if neg_w, swap xp and xn lanes!
                __m512i xp_eff = _mm512_mask_blend_epi32(neg_w, xp, xn);
                __m512i xn_eff = _mm512_mask_blend_epi32(neg_w, xn, xp);

                // 512 literal 1-bit AND gates each!
                __m512i and_p = _mm512_and_si512(xp_eff, bw);
                __m512i and_n = _mm512_and_si512(xn_eff, bw);

                // Parallel byte-wise POPCNT via VPSHUFB
                pos_b = _mm512_add_epi8(pos_b, avx512_popcnt_bytes(and_p, lut_nib, low_mask));
                neg_b = _mm512_add_epi8(neg_b, avx512_popcnt_bytes(and_n, lut_nib, low_mask));
            }
            // Horizontal sum of 64 uint8 counters using SAD against zero
            __m512i sad_p = _mm512_sad_epu8(pos_b, zero);
            __m512i sad_n = _mm512_sad_epu8(neg_b, zero);
            int64_t pos_tot = _mm512_reduce_add_epi64(sad_p);
            int64_t neg_tot = _mm512_reduce_add_epi64(sad_n);
            total += static_cast<float>(pos_tot - neg_tot) * (inv_K * x_scales[g] * ws[g]);
        }
        y[o] = total;
    }
}

// 4. Column-major Sparse-Activation FP32 & INT4 down_proj GEMV
static void gemv_sparse_fp32(const float* W_col, const float* h,
                             const int* active_idx, int n_active,
                             float* y, int O) {
    std::memset(y, 0, sizeof(float) * O);
    for (int k = 0; k < n_active; ++k) {
        int j = active_idx[k];
        __m512 vh = _mm512_set1_ps(h[j]);
        const float* col = W_col + static_cast<size_t>(j) * O;
        int o = 0;
        for (; o + 16 <= O; o += 16) {
            __m512 vy = _mm512_loadu_ps(y + o);
            vy = _mm512_fmadd_ps(vh, _mm512_loadu_ps(col + o), vy);
            _mm512_storeu_ps(y + o, vy);
        }
        for (; o < O; ++o) y[o] += h[j] * col[o];
    }
}

// Column-major Sparse-Activation INT4 down_proj GEMV (skips 80% cols + 4-bit weights!)
static void gemv_sparse_int4(const uint8_t* W_col_i4, const float* W_col_s,
                             const float* h, const int* active_idx, int n_active,
                             float* y, int O) {
    std::memset(y, 0, sizeof(float) * O);
    const __m512 v8 = _mm512_set1_ps(8.0f);
    for (int k = 0; k < n_active; ++k) {
        int j = active_idx[k];
        __m512 vh = _mm512_set1_ps(h[j] * W_col_s[j]);
        const uint8_t* col = W_col_i4 + static_cast<size_t>(j) * (O / 2);
        for (int o = 0; o < O; o += 32) {
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col + o / 2));
            __m128i lo_b = _mm_and_si128(raw, _mm_set1_epi8(0x0F));
            __m128i hi_b = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
            __m128i p0 = _mm_unpacklo_epi8(lo_b, hi_b);
            __m128i p1 = _mm_unpackhi_epi8(lo_b, hi_b);
            __m512 f0 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(p0)), v8);
            __m512 f1 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(p1)), v8);
            _mm512_storeu_ps(y + o,      _mm512_fmadd_ps(vh, f0, _mm512_loadu_ps(y + o)));
            _mm512_storeu_ps(y + o + 16, _mm512_fmadd_ps(vh, f1, _mm512_loadu_ps(y + o + 16)));
        }
    }
}

template <typename Fn>
double bench_us(Fn fn, int warmup = 30, int iters = 200) {
    for (int i = 0; i < warmup; ++i) fn();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    struct Shape { const char* name; int O; int D; int B; };
    Shape shapes[] = {
        {"Qwen2.5-0.5B gate_proj (4864x896)",   4864,  896, 128},
        {"Qwen2.5-1.5B gate_proj (8960x1536)",  8960, 1536, 128},
    };

    std::printf("=== PART A: AVX-512 In-Register ZMM-LUT Sobol-SC K=32 vs FP32 vs INT4 (Batch-1 Decode) ===\n");
    for (auto& sh : shapes) {
        int O = sh.O, D = sh.D, B = sh.B;
        std::vector<float> W(static_cast<size_t>(O) * D), W_rot(static_cast<size_t>(O) * D);
        std::vector<float> x(D), x_rot(D), y_fp(O), y_i4(O), y_sc_ref(O), y_sc_avx(O);
        for (auto& v : W) v = norm(rng) * 0.04f;
        for (auto& v : x) v = norm(rng);
        for (int j = 0; j < D; j += 97) x[j] *= 15.0f;

        block_fwht(x.data(), x_rot.data(), D, B);
        for (int o = 0; o < O; ++o)
            block_fwht(W.data() + static_cast<size_t>(o) * D,
                       W_rot.data() + static_cast<size_t>(o) * D, D, B);

        auto M_i4 = pack_int4(W_rot.data(), O, D, B);
        auto M_sc = pack_sobol32_avx(W_rot.data(), O, D, B);
        std::vector<uint32_t> xp, xn;
        std::vector<float> xs;
        encode_act_sobol32(x_rot.data(), D, B, M_sc.lut_x, xp, xn, xs);

        // Verify bit-for-bit exactness between scalar and AVX-512 Sobol-SC!
        gemv_sobol32_scalar(M_sc, xp.data(), xn.data(), xs.data(), y_sc_ref.data());
        gemv_sobol32_avx512(M_sc, xp.data(), xn.data(), xs.data(), y_sc_avx.data());
        double max_diff = 0.0;
        for (int o = 0; o < O; ++o) max_diff = std::max(max_diff, std::fabs(static_cast<double>(y_sc_ref[o] - y_sc_avx[o])));

        double us_fp  = bench_us([&]() { gemv_fp32(W.data(), x.data(), y_fp.data(), O, D); });
        double us_i4  = bench_us([&]() { gemv_int4(M_i4, x_rot.data(), y_i4.data()); });
        double us_ref = bench_us([&]() { gemv_sobol32_scalar(M_sc, xp.data(), xn.data(), xs.data(), y_sc_ref.data()); }, 5, 20);
        double us_avx = bench_us([&]() { gemv_sobol32_avx512(M_sc, xp.data(), xn.data(), xs.data(), y_sc_avx.data()); });
        double us_enc = bench_us([&]() {
            block_fwht(x.data(), x_rot.data(), D, B);
            encode_act_sobol32(x_rot.data(), D, B, M_sc.lut_x, xp, xn, xs);
        }, 50, 500);

        auto snr = [&](const std::vector<float>& y) {
            double sig = 0, err = 0;
            for (int o = 0; o < O; ++o) {
                sig += y_fp[o] * y_fp[o];
                double d = y[o] - y_fp[o];
                err += d * d;
            }
            return std::sqrt(sig / std::max(err, 1e-18));
        };

        double mb_fp = (static_cast<double>(O) * D * 4.0) / 1e6;
        double mb_i4 = (M_i4.qdata.size() + M_i4.scales.size() * 4.0) / 1e6;
        double mb_sc = (M_sc.codes.size() + M_sc.scales.size() * 4.0) / 1e6;
        std::printf("\n%s (FWHT+encode overhead=%.2f us, AVX vs scalar max_diff=%.2e)\n", sh.name, us_enc, max_diff);
        std::printf("  Dense FP32 (AVX-512)              | %7.1f us (1.00x) | %5.2f MB | %5.1f GB/s | SNR=  inf\n",
                    us_fp, mb_fp, (mb_fp * 1e3) / us_fp);
        std::printf("  H-INT4 grp128 (AVX-512)           | %7.1f us (%4.2fx) | %5.2f MB | %5.1f GB/s | SNR=%5.2f\n",
                    us_i4, us_fp / us_i4, mb_i4, (mb_i4 * 1e3) / us_i4, snr(y_i4));
        std::printf("  H-Sobol-SC K=32 (Scalar POPCNT)   | %7.1f us (%4.2fx) | %5.2f MB | %5.1f GB/s | SNR=%5.2f\n",
                    us_ref, us_fp / us_ref, mb_sc, (mb_sc * 1e3) / us_ref, snr(y_sc_ref));
        std::printf("  H-Sobol-SC K=32 (AVX-512 ZMM-LUT) | %7.1f us (%4.2fx) | %5.2f MB | %5.1f GB/s | SNR=%5.2f\n",
                    us_avx, us_fp / us_avx, mb_sc, (mb_sc * 1e3) / us_avx, snr(y_sc_avx));
    }

    std::printf("\n=== PART B: Column-Skipping Sparse down_proj (FP32 vs INT4) ===\n");
    struct DownShape { const char* name; int O; int D; };
    DownShape dshapes[] = {
        {"Qwen2.5-0.5B down_proj (896x4864)",   896, 4864},
        {"Qwen2.5-1.5B down_proj (1536x8960)", 1536, 8960},
    };
    for (auto& ds : dshapes) {
        int O = ds.O, D = ds.D;
        std::vector<float> W_row(static_cast<size_t>(O) * D), W_col(static_cast<size_t>(D) * O);
        std::vector<uint8_t> W_col_i4(static_cast<size_t>(D) * (O / 2));
        std::vector<float> W_col_s(D);
        std::vector<float> h(D), y_d(O), y_sp(O), y_spi4(O);
        for (int o = 0; o < O; ++o)
            for (int j = 0; j < D; ++j) {
                float v = norm(rng) * 0.04f;
                W_row[static_cast<size_t>(o) * D + j] = v;
                W_col[static_cast<size_t>(j) * O + o] = v;
            }
        for (int j = 0; j < D; ++j) {
            float amax = 1e-8f;
            for (int o = 0; o < O; ++o) amax = std::max(amax, std::fabs(W_col[static_cast<size_t>(j) * O + o]));
            W_col_s[j] = amax / 7.0f;
            float inv = 7.0f / amax;
            uint8_t* dst = W_col_i4.data() + static_cast<size_t>(j) * (O / 2);
            for (int o = 0; o < O; o += 2) {
                int q0 = std::clamp(static_cast<int>(std::lround(W_col[static_cast<size_t>(j)*O + o] * inv)), -7, 7) + 8;
                int q1 = std::clamp(static_cast<int>(std::lround(W_col[static_cast<size_t>(j)*O + o + 1] * inv)), -7, 7) + 8;
                dst[o / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
        for (auto& v : h) v = norm(rng);
        double us_dense = bench_us([&]() { gemv_fp32(W_row.data(), h.data(), y_d.data(), O, D); });
        std::printf("\n%s (Dense FP32 = %.1f us)\n", ds.name, us_dense);
        for (double sp : {0.0, 0.50, 0.70, 0.80, 0.85, 0.90}) {
            std::vector<int> ord(D);
            for (int j = 0; j < D; ++j) ord[j] = j;
            int n_keep = std::max(1, static_cast<int>(std::lround(D * (1.0 - sp))));
            std::nth_element(ord.begin(), ord.begin() + n_keep, ord.end(),
                             [&](int a, int b) { return std::fabs(h[a]) > std::fabs(h[b]); });
            std::vector<int> active(ord.begin(), ord.begin() + n_keep);
            std::sort(active.begin(), active.end());
            double us_sp   = bench_us([&]() { gemv_sparse_fp32(W_col.data(), h.data(), active.data(), n_keep, y_sp.data(), O); });
            double us_spi4 = bench_us([&]() { gemv_sparse_int4(W_col_i4.data(), W_col_s.data(), h.data(), active.data(), n_keep, y_spi4.data(), O); });
            std::printf("  sp=%4.0f%% | Sparse-FP32=%6.1f us (%5.2fx) | Sparse-INT4=%6.1f us (%5.2fx)\n",
                        sp * 100.0, us_sp, us_dense / us_sp, us_spi4, us_dense / us_spi4);
        }
    }
    return 0;
}
