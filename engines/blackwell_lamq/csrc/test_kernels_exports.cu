#include "lamq_kernels_sm120.cuh"
#include "safetensors_mmap.hpp"

extern "C" {

void lamq_fwht_rht_f32(const float* x, const int8_t* signs, float* y, int rows, int N, int is_out) {
    lamq::launch_fwht_rht_f32(x, signs, y, rows, N, is_out != 0, 0);
}

void lamq_rtr_gemv_f32(const float* x_rot, const uint32_t* codes, const void* scales_fp16,
                       const float* lut, float* y, int M, int N, int bits) {
    dim3 grid((M + 3) / 4), block(128);
    if (bits == 3) {
        lamq::lamq_rtr_gemv_sm120_kernel<3><<<grid, block>>>(x_rot, codes, reinterpret_cast<const __half*>(scales_fp16), lut, y, M, N);
    } else {
        lamq::lamq_rtr_gemv_sm120_kernel<4><<<grid, block>>>(x_rot, codes, reinterpret_cast<const __half*>(scales_fp16), lut, y, M, N);
    }
}

void lamq_lm8_gemv_f32(const float* x_rot, const uint8_t* codes, const void* scales_fp16,
                       const float* lut, float* y, int M, int N) {
    dim3 grid((M + 3) / 4), block(128);
    lamq::lamq_lm8_gemv_sm120_kernel<<<grid, block>>>(x_rot, codes, reinterpret_cast<const __half*>(scales_fp16), lut, y, M, N);
}

void lamq_lm5_gemv_f32(const float* x_rot, const uint32_t* codes, const void* scales_fp16,
                       const float* lut, float* y, int M, int N) {
    dim3 grid((M + 3) / 4), block(128);
    lamq::lamq_lm5_gemv_sm120_kernel<<<grid, block>>>(x_rot, codes, reinterpret_cast<const __half*>(scales_fp16), lut, y, M, N);
}

void lamq_lm6_gemv_f32(const float* x_rot, const uint8_t* codes, const void* scales_fp16,
                       const float* lut, float* y, int M, int N) {
    dim3 grid((M + 3) / 4), block(128);
    lamq::lamq_lm6_gemv_sm120_kernel<<<grid, block>>>(x_rot, codes, reinterpret_cast<const __half*>(scales_fp16), lut, y, M, N);
}

void lamq_lm4_gemv_f32(const float* x_rot, const uint8_t* codes, const void* scales_fp16,
                       const float* lut, float* y, int M, int N) {
    dim3 grid((M + 3) / 4), block(128);
    lamq::lamq_lm4_gemv_sm120_kernel<<<grid, block>>>(x_rot, codes, reinterpret_cast<const __half*>(scales_fp16), lut, y, M, N);
}

void lamq_moe_rtr_topk_f32(
    const float* x_rot, const int32_t* eids, const int32_t* slab_of, const int32_t* loc_of,
    const uint32_t* c0, const void* s0, const float* l0, int b0,
    const uint32_t* c1, const void* s1, const float* l1, int b1,
    const uint32_t* c2, const void* s2, const float* l2, int b2,
    const uint32_t* c3, const void* s3, const float* l3, int b3,
    float* y, int M, int N, int K, int per_expert_x
) {
    lamq::HybridMoESlabDesc desc{};
    desc.codes[0] = c0; desc.scales[0] = reinterpret_cast<const __half*>(s0); desc.luts[0] = l0; desc.bits[0] = b0;
    desc.codes[1] = c1; desc.scales[1] = reinterpret_cast<const __half*>(s1); desc.luts[1] = l1; desc.bits[1] = b1;
    desc.codes[2] = c2; desc.scales[2] = reinterpret_cast<const __half*>(s2); desc.luts[2] = l2; desc.bits[2] = b2;
    desc.codes[3] = c3; desc.scales[3] = reinterpret_cast<const __half*>(s3); desc.luts[3] = l3; desc.bits[3] = b3;
    dim3 grid((M + 31) / 32, K), block(256);
    lamq::lamq_moe_rtr_topk_sm120_kernel<<<grid, block>>>(x_rot, eids, slab_of, loc_of, desc, y, M, N, K, per_expert_x != 0);
}

} // extern "C"
