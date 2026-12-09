#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>

namespace bw_contract {

// Centralizes hardware budget invariants (single source of truth for caps & residency accounting).
struct MemoryBudgetContract {
    static constexpr int MAX_CPU_THREADS_HARD = 12;
    static constexpr int MAX_RAM_CAP_MB_HARD  = 15360;

    int vram_cap_mb   = 10850;
    int ram_cap_mb    = MAX_RAM_CAP_MB_HARD;
    int cpu_threads   = MAX_CPU_THREADS_HARD;
    int gpu_cold_pct  = 0;

    int total_experts      = 0;
    int vram_experts       = 0;
    int stage_pool_experts = 0;

    void enforce_caps() {
        if (cpu_threads > MAX_CPU_THREADS_HARD) {
            fprintf(stderr, "[contract] Clamping cpu_threads %d -> %d\n", cpu_threads, MAX_CPU_THREADS_HARD);
            cpu_threads = MAX_CPU_THREADS_HARD;
        }
        if (cpu_threads < 1) cpu_threads = 1;
        if (ram_cap_mb > MAX_RAM_CAP_MB_HARD) {
            fprintf(stderr, "[contract] Clamping ram_cap_mb %d -> %d\n", ram_cap_mb, MAX_RAM_CAP_MB_HARD);
            ram_cap_mb = MAX_RAM_CAP_MB_HARD;
        }
        if (gpu_cold_pct < 0) gpu_cold_pct = 0;
        if (gpu_cold_pct > 100) gpu_cold_pct = 100;
    }

    bool validate_residency(int observed_vram_experts, int observed_total_experts) {
        total_experts = observed_total_experts;
        vram_experts  = observed_vram_experts;
        if (vram_experts < 0 || vram_experts > total_experts) {
            fprintf(stderr, "[contract] ERROR: invalid residency vram_experts=%d total=%d\n",
                    vram_experts, total_experts);
            return false;
        }
        return true;
    }
};

// Explicit committed vs speculative verify epoch guard: rejected drafts cannot mutate committed_pos.
struct SpeculativeStateGuard {
    int  committed_pos   = 0;
    bool in_verify_epoch = false;
    int  verify_depth    = 0;

    void reset(int pos = 0) {
        committed_pos   = pos;
        in_verify_epoch = false;
        verify_depth    = 0;
    }

    void advance_committed(int delta) {
        assert(!in_verify_epoch && "Cannot advance committed state during active speculative verify epoch");
        committed_pos += delta;
    }

    void begin_verify(int cur_pos, int depth) {
        assert(!in_verify_epoch && "Nested speculative verify epoch not allowed");
        assert(cur_pos == committed_pos && "Speculative verify must start from committed_pos");
        in_verify_epoch = true;
        verify_depth    = depth;
    }

    void commit_verify(int accepted) {
        assert(in_verify_epoch && "commit_verify called outside verify epoch");
        assert(accepted >= 1 && accepted <= verify_depth && "accepted count out of bounds");
        committed_pos  += accepted;
        in_verify_epoch = false;
        verify_depth    = 0;
    }

    void abort_verify() {
        in_verify_epoch = false;
        verify_depth    = 0;
    }
};

} // namespace bw_contract
