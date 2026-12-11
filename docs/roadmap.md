# Open Frontiers (Post-Wave 22)

With **`zako`** unified across both **LAMQ-14.7GB (`262K/32K`)** and **Cyber Q4_K_M (`131K/16K`)**, three concrete frontiers remain:

1. **Native `zako-lamq` 1,000+ tok/s Prefill Parity with Wave 16**: Fuse `dequant_rtr_expert_bf16_kernel` directly into a Blackwell `sm_120a` WMMA/WGMMA persistent grouped MoE prefill kernel to push `zako-lamq` 2K–256K prefill from `352.4 tok/s` past `1,200+ tok/s` with zero PyTorch.
2. **DFlash2 Speculative Decoding on `zako-lamq`**: Port `zako-cyber`'s zero-diff DFlash2 `Q4_0` mega-graph drafter to `zako-lamq` to lift LAMQ decode from `87.77 tok/s` past `180+ tok/s` at `≤ 69%` NVML VRAM.
3. **Unified Paged KV & Continuous Batching on `zako-lamq`**: Port `zako-cyber`'s Wave 115 dynamic 256-tok paged KV pool and multi-B LRU CUDA graph cache to `zako-lamq` for concurrent multi-agent coding sessions.
