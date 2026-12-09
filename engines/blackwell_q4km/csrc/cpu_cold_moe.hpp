#pragma once
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <thread>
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

// Fast Q4_K dot product using Intel i7-14700F AVX-VNNI (vpdpbusd) with pre-unpacked float x_d/x_s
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

static inline void quantize_f32_512_to_q8(
    const float* __restrict__ src512,
    int8_t* __restrict__ dst_qs,
    float* __restrict__ dst_d,
    float* __restrict__ dst_s
) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < 16; ++b) {
        const float* src = src512 + b * 32;
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 24));
        __m256 vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sumq = 0;
        int8_t* dst = dst_qs + b * 32;
        for (int j = 0; j < 32; ++j) {
            int q = (int)lrintf(src[j] * inv_d);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            dst[j] = (int8_t)q;
            sumq += q;
        }
        // Match GPU block_q8_1 FP16 (half d, s) precision so CPU/GPU expert swaps preserve parity
        float d16 = cpu_fp16_to_f32(_cvtss_sh(d, 0));
        float s16 = cpu_fp16_to_f32(_cvtss_sh((float)sumq * d16, 0));
        dst_d[b] = d16;
        dst_s[b] = s16;
    }
}

// Persistent P-Core Pinned AVX-VNNI Worker Pool (strictly <= 12 threads, zero OpenMP barriers!)
class ColdMoeWorkerPool {
public:
    static constexpr int MAX_THREADS = 12;

    // Task state shared across workers
    const ColdExpGroup* groups = nullptr;
    int n_groups = 0;
    size_t gu_row_bytes = 0, up_off = 0, dn_row_bytes = 0, dn_off = 0;
    float* h_cold_packed = nullptr;
    int mode = 0;
    void (*custom_fn)(int, void*) = nullptr;
    void* custom_ctx = nullptr;
    int n_custom_items = 0; // 0 = fused per-group (n_groups >= n_threads), 1 = row-parallel phase 1 (GU+Q8), 2 = row-parallel phase 2 (DN)

    alignas(64) int8_t  x_qs[16][64 * 32];
    alignas(64) float   x_d[16][64];
    alignas(64) float   x_s[16][64];
    alignas(64) int8_t  inter_qs[128][16][16 * 32];
    alignas(64) float   inter_d[128][16][16];
    alignas(64) float   inter_s[128][16][16];
    alignas(64) float   gu_act[128][16][512];

    alignas(64) std::atomic<uint64_t> job_gen{0};
    alignas(64) std::atomic<int> done_cnt{0};
    alignas(64) std::atomic<int> next_item{0};
    alignas(64) std::atomic<bool> shutdown_flag{false};

    int n_threads = 0;
    std::vector<std::thread> workers;

    static void pin_thread_pcore(int tid) {
        // Intel Core i7-14700F: CPUs 0..15 are 8 P-cores (2 SMT each), 16..27 are E-cores.
        // Prioritize all 8 physical P-cores first, then 4 P-core SMT siblings (strictly <=12 threads, 0 E-cores).
        static constexpr int PCORE_MAP[12] = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7};
        if (tid >= 0 && tid < 12) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(PCORE_MAP[tid], &cpuset);
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
        }
    }

    void init(int req_threads) {
        int clamped = std::max(1, std::min(MAX_THREADS, req_threads));
        if (n_threads == clamped) return;
        stop();
        n_threads = clamped;
        shutdown_flag.store(false, std::memory_order_relaxed);
        job_gen.store(0, std::memory_order_relaxed);
        pin_thread_pcore(0);
        workers.reserve(n_threads - 1);
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() {
                pin_thread_pcore(t);
                uint64_t seen_gen = 0;
                while (true) {
                    int spins = 0;
                    uint64_t g;
                    while ((g = job_gen.load(std::memory_order_acquire)) == seen_gen) {
                        if (shutdown_flag.load(std::memory_order_relaxed)) return;
                        if (spins < 6000) {
                            _mm_pause();
                            ++spins;
                        } else {
                            std::this_thread::yield();
                        }
                    }
                    if (shutdown_flag.load(std::memory_order_relaxed)) return;
                    seen_gen = g;
                    run_worker(t);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void stop() {
        if (!workers.empty()) {
            shutdown_flag.store(true, std::memory_order_release);
            job_gen.fetch_add(1, std::memory_order_release);
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
            workers.clear();
        }
        n_threads = 0;
    }

    ~ColdMoeWorkerPool() { stop(); }

    void run_worker(int tid) {
        if (mode == 0) {
            // Fused per-group execution: ZERO intra-layer barriers, 100% L1-resident intermediate!
            alignas(64) float local_gu[16][512];
            alignas(64) int8_t local_iqs[16][512];
            alignas(64) float local_id[16][16];
            alignas(64) float local_is[16][16];
            while (true) {
                int g = next_item.fetch_add(1, std::memory_order_relaxed);
                if (g >= n_groups) break;
                const auto& grp = groups[g];
                const int M = grp.count;
                const int8_t* xqs[16];
                const float*  xds[16];
                const float*  xss[16];
                for (int t = 0; t < M; ++t) {
                    int tk = grp.jobs[t].tok;
                    xqs[t] = x_qs[tk]; xds[t] = x_d[tk]; xss[t] = x_s[tk];
                }
                // 1. Gate + Up + SiLU
                for (int r = 0; r < 512; ++r) {
                    if (r + 1 < 512) {
                        _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + (size_t)(r + 1) * gu_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + up_off + (size_t)(r + 1) * gu_row_bytes), _MM_HINT_T0);
                    }
                    float gv[16], uv[16];
                    cpu_dot_q4k_row_multi_fast(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)r * gu_row_bytes), xqs, xds, xss, M, 8, gv);
                    cpu_dot_q4k_row_multi_fast(reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)r * gu_row_bytes), xqs, xds, xss, M, 8, uv);
                    for (int t = 0; t < M; ++t) {
                        float s = gv[t] / (1.0f + expf(-gv[t]));
                        local_gu[t][r] = s * uv[t];
                    }
                }
                // 2. Quantize in L1 cache
                const int8_t* iqs[16];
                const float*  ids[16];
                const float*  iss[16];
                for (int t = 0; t < M; ++t) {
                    quantize_f32_512_to_q8(local_gu[t], local_iqs[t], local_id[t], local_is[t]);
                    iqs[t] = local_iqs[t]; ids[t] = local_id[t]; iss[t] = local_is[t];
                }
                // 3. Down projection directly into h_cold_packed
                for (int r = 0; r < 2048; ++r) {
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
        } else if (mode == 3) {
            while (true) {
                int it = next_item.fetch_add(1, std::memory_order_relaxed);
                if (it >= n_custom_items) break;
                custom_fn(it, custom_ctx);
            }
        } else if (mode == 1) {
            // Row-parallel Gate+Up+SiLU (for small n_groups < n_threads)
            const int total_gu = n_groups * 512;
            const int chunk = (total_gu + n_threads - 1) / n_threads;
            const int beg = tid * chunk;
            const int end = std::min(total_gu, beg + chunk);
            for (int idx = beg; idx < end; ++idx) {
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
        } else {
            // Row-parallel Down projection
            const int total_dn = n_groups * 2048;
            const int chunk = (total_dn + n_threads - 1) / n_threads;
            const int beg = tid * chunk;
            const int end = std::min(total_dn, beg + chunk);
            for (int idx = beg; idx < end; ++idx) {
                int g = idx >> 11;
                int r = idx & 2047;
                const auto& grp = groups[g];
                const int M = grp.count;
                const int8_t* iqs[16];
                const float*  ids[16];
                const float*  iss[16];
                for (int t = 0; t < M; ++t) {
                    iqs[t] = inter_qs[g][t]; ids[t] = inter_d[g][t]; iss[t] = inter_s[g][t];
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

    void dispatch(int m) {
        mode = m;
        next_item.store(0, std::memory_order_relaxed);
        done_cnt.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);
        run_worker(0);
        const int target = n_threads - 1;
        while (done_cnt.load(std::memory_order_acquire) < target) {
            _mm_pause();
        }
    }
};

static inline ColdMoeWorkerPool& get_cold_pool() {
    static ColdMoeWorkerPool pool;
    return pool;
}

static inline void cpu_eval_cold_q4k_layer(
    const ColdExpGroup* groups, int n_groups,
    const CpuBlockQ8_1* h_x_q8, int B, // [B, 64]
    size_t gu_row_bytes, size_t up_off,
    size_t dn_row_bytes, size_t dn_off,
    float* h_cold_packed, // [n_cold, 2048]
    int n_threads = 12
) {
    if (n_groups <= 0) return;
    auto& pool = get_cold_pool();
    pool.init(n_threads);

    // Pre-unpack input Q8_1 once per layer
    for (int t = 0; t < B; ++t) {
        for (int b = 0; b < 64; ++b) {
            const auto& blk = h_x_q8[t * 64 + b];
            pool.x_d[t][b] = cpu_fp16_to_f32(blk.d);
            pool.x_s[t][b] = cpu_fp16_to_f32(blk.s);
            memcpy(pool.x_qs[t] + b * 32, blk.qs, 32);
        }
    }

    pool.groups = groups;
    pool.n_groups = n_groups;
    pool.gu_row_bytes = gu_row_bytes;
    pool.up_off = up_off;
    pool.dn_row_bytes = dn_row_bytes;
    pool.dn_off = dn_off;
    pool.h_cold_packed = h_cold_packed;

    if (n_groups >= pool.n_threads) {
        // Fused dynamic-stealing per-group path: 1 barrier total per layer, 100% L1-resident!
        pool.dispatch(0);
    } else {
        // Row-parallel fallback when n_groups < n_threads
        pool.dispatch(1);
        for (int g = 0; g < n_groups; ++g) {
            const int M = groups[g].count;
            for (int t = 0; t < M; ++t) {
                quantize_f32_512_to_q8(pool.gu_act[g][t], pool.inter_qs[g][t], pool.inter_d[g][t], pool.inter_s[g][t]);
            }
        }
        pool.dispatch(2);
    }
}

static inline void cpu_parallel_for(int n_items, int n_threads, void (*fn)(int, void*), void* ctx) {
    if (n_items <= 0) return;
    if (n_items == 1 || n_threads <= 1) {
        for (int i = 0; i < n_items; ++i) fn(i, ctx);
        return;
    }
    auto& pool = get_cold_pool();
    pool.init(n_threads);
    pool.custom_fn = fn;
    pool.custom_ctx = ctx;
    pool.n_custom_items = n_items;
    pool.dispatch(3);
}

} // namespace q4iq
