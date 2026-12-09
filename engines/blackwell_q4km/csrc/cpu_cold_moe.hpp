#pragma once
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

namespace q4iq {

static inline float cpu_fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline uint16_t cpu_f32_to_fp16(float f) {
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
}

static inline void cpu_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

struct CpuBlockQ4K {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct CpuBlockQ8_1 {
    uint16_t d, s;
    int8_t qs[32];
};

static inline int hsum_epi32_avx(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
    return _mm_cvtsi128_si32(lo);
}

// Exact Q4_K dot product using Intel i7-14700F AVX-VNNI (vpdpbusd) against M (1..16) Q8_1 tokens!
static inline void cpu_dot_q4k_row_multi(
    const CpuBlockQ4K* __restrict__ w,
    const CpuBlockQ8_1* const* __restrict__ xs,
    int M,
    int nb,
    float* __restrict__ out
) {
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
#if !defined(__AVXVNNI__)
    const __m256i ones16  = _mm256_set1_epi16(1);
#endif
    for (int t = 0; t < M; ++t) out[t] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d    = cpu_fp16_to_f32(w[i].d);
        const float dmin = cpu_fp16_to_f32(w[i].dmin);
        const uint8_t* sc_ptr = w[i].scales;
        const uint8_t* q = w[i].qs;

        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc0, m0, sc1, m1;
            cpu_get_scale_min_k4(chunk * 2,     sc_ptr, sc0, m0);
            cpu_get_scale_min_k4(chunk * 2 + 1, sc_ptr, sc1, m1);
            const float d_sc0 = d * (float)sc0, d_m0 = dmin * (float)m0;
            const float d_sc1 = d * (float)sc1, d_m1 = dmin * (float)m1;

            const __m256i qw = _mm256_loadu_si256((const __m256i*)(q + chunk * 32));
            const __m256i ql = _mm256_and_si256(qw, lowMask);
            const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qw, 4), lowMask);

            for (int t = 0; t < M; ++t) {
                const CpuBlockQ8_1& bx0 = xs[t][i * 8 + chunk * 2];
                const CpuBlockQ8_1& bx1 = xs[t][i * 8 + chunk * 2 + 1];
                __m256i xl = _mm256_loadu_si256((const __m256i*)bx0.qs);
                __m256i xh = _mm256_loadu_si256((const __m256i*)bx1.qs);
#if defined(__AVXVNNI__)
                __m256i s0 = _mm256_dpbusd_avx_epi32(zero, ql, xl);
                __m256i s1 = _mm256_dpbusd_avx_epi32(zero, qh, xh);
#else
                __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, xl), ones16);
                __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, xh), ones16);
#endif
                int sumi0 = hsum_epi32_avx(s0);
                int sumi1 = hsum_epi32_avx(s1);

                float xd0 = cpu_fp16_to_f32(bx0.d), xs0 = cpu_fp16_to_f32(bx0.s);
                float xd1 = cpu_fp16_to_f32(bx1.d), xs1 = cpu_fp16_to_f32(bx1.s);
                out[t] += (d_sc0 * xd0 * (float)sumi0 - d_m0 * xs0)
                        + (d_sc1 * xd1 * (float)sumi1 - d_m1 * xs1);
            }
        }
    }
}

struct ColdSlotJob {
    int tok;
    int slot;
    float weight;
};

struct ColdExpGroup {
    int exp_id;
    const uint8_t* host_base;
    int count;
    ColdSlotJob jobs[16];
};

// Single fused OpenMP parallel region for ALL cold experts in layer l!
static inline void cpu_eval_cold_q4k_layer(
    const ColdExpGroup* groups, int n_groups,
    const CpuBlockQ8_1* h_x_q8, // [B, 64]
    size_t gu_row_bytes, size_t up_off,
    size_t dn_row_bytes, size_t dn_off,
    float* h_part8, // [B * 8, 2048]
    int n_threads = 16
) {
    if (n_groups <= 0) return;
    static CpuBlockQ8_1 inter_q8[128][16][16]; // [group][M<=16][16 blocks of 32 = 512]
    static float        gu_act[128][16][512];

    const int total_gu = n_groups * 512;
    const int total_dn = n_groups * 2048;

    #pragma omp parallel num_threads(n_threads)
    {
        // 1. Gate + Up + SiLU across all cold groups in one parallel sweep
        #pragma omp for schedule(static)
        for (int idx = 0; idx < total_gu; ++idx) {
            int g = idx >> 9;
            int r = idx & 511;
            const auto& grp = groups[g];
            const int M = grp.count;
            const CpuBlockQ8_1* xs[16];
            for (int t = 0; t < M; ++t) xs[t] = h_x_q8 + grp.jobs[t].tok * 64;
            float gv[16], uv[16];
            cpu_dot_q4k_row_multi(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)r * gu_row_bytes), xs, M, 8, gv);
            cpu_dot_q4k_row_multi(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)r * gu_row_bytes), xs, M, 8, uv);
            for (int t = 0; t < M; ++t) {
                float s = gv[t] / (1.0f + expf(-gv[t]));
                gu_act[g][t][r] = s * uv[t];
            }
        }

        // 2. Parallel Q8_1 quantization of intermediate [n_groups, M, 16]
        #pragma omp for schedule(static)
        for (int g = 0; g < n_groups; ++g) {
            const int M = groups[g].count;
            for (int t = 0; t < M; ++t) {
                for (int b = 0; b < 16; ++b) {
                    const float* src = gu_act[g][t] + b * 32;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { float a = fabsf(src[j]); if (a > amax) amax = a; }
                    float d = amax / 127.0f;
                    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                    int sumq = 0;
                    for (int j = 0; j < 32; ++j) {
                        int q = (int)lrintf(src[j] * inv_d);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        inter_q8[g][t][b].qs[j] = (int8_t)q;
                        sumq += q;
                    }
                    inter_q8[g][t][b].d = cpu_f32_to_fp16(d);
                    inter_q8[g][t][b].s = cpu_f32_to_fp16((float)sumq * d);
                }
            }
        }

        // 3. Down projection across all cold groups in one parallel sweep
        #pragma omp for schedule(static)
        for (int idx = 0; idx < total_dn; ++idx) {
            int g = idx >> 11;
            int r = idx & 2047;
            const auto& grp = groups[g];
            const int M = grp.count;
            const CpuBlockQ8_1* ixs[16];
            for (int t = 0; t < M; ++t) ixs[t] = inter_q8[g][t];
            float dv[16];
            cpu_dot_q4k_row_multi(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)r * dn_row_bytes), ixs, M, 2, dv);
            for (int t = 0; t < M; ++t) {
                int out_idx = grp.jobs[t].tok * 8 + grp.jobs[t].slot;
                h_part8[(size_t)out_idx * 2048 + r] = dv[t] * grp.jobs[t].weight;
            }
        }
    }
}

} // namespace q4iq
