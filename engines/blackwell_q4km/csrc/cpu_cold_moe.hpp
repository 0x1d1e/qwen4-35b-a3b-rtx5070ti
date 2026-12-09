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

// Fast Q4_K dot product using Intel i7-14700F AVX-VNNI (vpdpbusd) with pre-unpacked float x_d/x_s!
static inline void cpu_dot_q4k_row_multi_fast(
    const CpuBlockQ4K* __restrict__ w,
    const int8_t* const* __restrict__ xqs,   // [M] -> [nb*8 * 32] contiguous int8
    const float* const* __restrict__ xds,    // [M] -> [nb*8] float d
    const float* const* __restrict__ xss,    // [M] -> [nb*8] float s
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

            const int b0 = i * 8 + chunk * 2;
            const int b1 = b0 + 1;
            for (int t = 0; t < M; ++t) {
                __m256i xl = _mm256_loadu_si256((const __m256i*)(xqs[t] + b0 * 32));
                __m256i xh = _mm256_loadu_si256((const __m256i*)(xqs[t] + b1 * 32));
#if defined(__AVXVNNI__)
                __m256i s0 = _mm256_dpbusd_avx_epi32(zero, ql, xl);
                __m256i s1 = _mm256_dpbusd_avx_epi32(zero, qh, xh);
#else
                __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, xl), ones16);
                __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, xh), ones16);
#endif
                int sumi0 = hsum_epi32_avx(s0);
                int sumi1 = hsum_epi32_avx(s1);
                out[t] += (d_sc0 * xds[t][b0] * (float)sumi0 - d_m0 * xss[t][b0])
                        + (d_sc1 * xds[t][b1] * (float)sumi1 - d_m1 * xss[t][b1]);
            }
        }
    }
}

struct ColdSlotJob {
    int tok;
    int slot;
    int packed_idx; // direct index into h_cold_packed (zero post-memcpy!)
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
    const CpuBlockQ8_1* h_x_q8, int B, // [B, 64]
    size_t gu_row_bytes, size_t up_off,
    size_t dn_row_bytes, size_t dn_off,
    float* h_cold_packed, // [n_cold, 2048]
    int n_threads = 24
) {
    if (n_groups <= 0) return;
    alignas(64) static int8_t  x_qs[16][64 * 32];
    alignas(64) static float   x_d[16][64];
    alignas(64) static float   x_s[16][64];
    alignas(64) static int8_t  inter_qs[128][16][16 * 32];
    alignas(64) static float   inter_d[128][16][16];
    alignas(64) static float   inter_s[128][16][16];
    alignas(64) static float   gu_act[128][16][512];

    // Pre-unpack input Q8_1 once per layer (16 * 64 = 1024 tiny blocks -> ~2 us!)
    for (int t = 0; t < B; ++t) {
        for (int b = 0; b < 64; ++b) {
            const auto& blk = h_x_q8[t * 64 + b];
            x_d[t][b] = cpu_fp16_to_f32(blk.d);
            x_s[t][b] = cpu_fp16_to_f32(blk.s);
            memcpy(x_qs[t] + b * 32, blk.qs, 32);
        }
    }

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
            const int8_t* xqs[16];
            const float*  xds[16];
            const float*  xss[16];
            for (int t = 0; t < M; ++t) {
                int tk = grp.jobs[t].tok;
                xqs[t] = x_qs[tk]; xds[t] = x_d[tk]; xss[t] = x_s[tk];
            }
            if (r + 1 < 512) {
                _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + (size_t)(r + 1) * gu_row_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + up_off + (size_t)(r + 1) * gu_row_bytes), _MM_HINT_T0);
            }
            float gv[16], uv[16];
            cpu_dot_q4k_row_multi_fast(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)r * gu_row_bytes), xqs, xds, xss, M, 8, gv);
            cpu_dot_q4k_row_multi_fast(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)r * gu_row_bytes), xqs, xds, xss, M, 8, uv);
            for (int t = 0; t < M; ++t) {
                float s = gv[t] / (1.0f + expf(-gv[t]));
                gu_act[g][t][r] = s * uv[t];
            }
        }

        // 2. Parallel Q8_1 quantization of intermediate [n_groups, M, 16] (direct float d/s!)
        #pragma omp for schedule(dynamic, 1)
        for (int g = 0; g < n_groups; ++g) {
            const int M = groups[g].count;
            for (int t = 0; t < M; ++t) {
                for (int b = 0; b < 16; ++b) {
                    const float* src = gu_act[g][t] + b * 32;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { float a = fabsf(src[j]); if (a > amax) amax = a; }
                    float d = amax * (1.0f / 127.0f);
                    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int sumq = 0;
                    int8_t* dst = inter_qs[g][t] + b * 32;
                    for (int j = 0; j < 32; ++j) {
                        int q = (int)lrintf(src[j] * inv_d);
                        if (q > 127) q = 127;
                        else if (q < -127) q = -127;
                        dst[j] = (int8_t)q;
                        sumq += q;
                    }
                    inter_d[g][t][b] = d;
                    inter_s[g][t][b] = (float)sumq * d;
                }
            }
        }

        // 3. Down projection directly into h_cold_packed (zero post-memcpy!)
        #pragma omp for schedule(static)
        for (int idx = 0; idx < total_dn; ++idx) {
            int g = idx >> 11;
            int r = idx & 2047;
            const auto& grp = groups[g];
            const int M = grp.count;
            const int8_t* iqs[16];
            const float*  ids[16];
            const float*  iss[16];
            for (int t = 0; t < M; ++t) {
                iqs[t] = inter_qs[g][t];
                ids[t] = inter_d[g][t];
                iss[t] = inter_s[g][t];
            }
            if (r + 2 < 2048) {
                _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + dn_off + (size_t)(r + 2) * dn_row_bytes), _MM_HINT_T0);
            }
            float dv[16];
            cpu_dot_q4k_row_multi_fast(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)r * dn_row_bytes), iqs, ids, iss, M, 2, dv);
            for (int t = 0; t < M; ++t) {
                int pi = grp.jobs[t].packed_idx;
                h_cold_packed[(size_t)pi * 2048 + r] = dv[t] * grp.jobs[t].weight;
            }
        }
    }
}

} // namespace q4iq
