NVCC := /usr/local/cuda/bin/nvcc
ARCH := -arch=sm_120a
NVCC_FLAGS := -O3 -std=c++17 $(ARCH) --use_fast_math -diag-suppress 177 -Xcompiler "-O3 -std=c++17 -march=native -pthread"

all: blackwell_lamq libblackwell_lamq.so

blackwell_lamq: csrc/blackwell_lamq.cu csrc/safetensors_mmap.hpp csrc/json_lite.hpp csrc/lamq_kernels_sm120.cuh csrc/lamq_extra_kernels_sm120.cuh csrc/lamq_fast_dense_sm120.cuh csrc/lamq_moe_ptr_sm120.cuh csrc/qwen4_ops_sm120.cuh csrc/ple_embed_cpu.hpp
	$(NVCC) $(NVCC_FLAGS) -o $@ csrc/blackwell_lamq.cu -lcublas -lpthread

libblackwell_lamq.so: csrc/test_kernels_exports.cu csrc/lamq_kernels_sm120.cuh csrc/safetensors_mmap.hpp
	$(NVCC) $(NVCC_FLAGS) --shared -Xcompiler -fPIC -o $@ csrc/test_kernels_exports.cu -lcublas -lpthread

clean:
	rm -f blackwell_lamq libblackwell_lamq.so
