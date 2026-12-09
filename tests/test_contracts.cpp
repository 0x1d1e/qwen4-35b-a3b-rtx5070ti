#include "../engines/blackwell_q4km/csrc/engine_contracts.hpp"
#include <cassert>
#include <cstdio>

int main() {
    // 1. MemoryBudgetContract hard cap enforcement
    bw_contract::MemoryBudgetContract mb;
    mb.cpu_threads = 28;
    mb.ram_cap_mb = 32768;
    mb.enforce_caps();
    assert(mb.cpu_threads == 12);
    assert(mb.ram_cap_mb == 15360);
    assert(mb.validate_residency(4200, 10240) == true);
    assert(mb.validate_residency(10241, 10240) == false);
    assert(mb.validate_residency(-1, 10240) == false);

    // 2. SpeculativeStateGuard committed vs draft isolation
    bw_contract::SpeculativeStateGuard sg;
    sg.reset(100);
    sg.advance_committed(5);
    assert(sg.committed_pos == 105);
    sg.begin_verify(105, 8);
    assert(sg.in_verify_epoch == true);
    sg.abort_verify();
    assert(sg.committed_pos == 105);
    assert(sg.in_verify_epoch == false);
    sg.begin_verify(105, 6);
    sg.commit_verify(4);
    assert(sg.committed_pos == 109);
    assert(sg.in_verify_epoch == false);

    printf("test_contracts.cpp: ALL PASS\n");
    return 0;
}
