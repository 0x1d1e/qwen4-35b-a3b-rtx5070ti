NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= sm_120a
CXXFLAGS_LAMQ  ?= -O3 -std=c++17 -march=native -pthread
CXXFLAGS_CYBER ?= -O3 -std=c++17 -march=native -mavx2 -mfma -mf16c -mavxvnni -pthread

.PHONY: all clean lamq cyber

all: zako zako-lamq zako-cyber

zako: csrc/zako_main.cpp
	$(CXX) -O3 -std=c++17 -o $@ $<

zako-lamq: csrc/lamq/zako_lamq.cu csrc/lamq/lamq_kernels_sm120.cuh csrc/lamq/lamq_extra_kernels_sm120.cuh csrc/lamq/lamq_fast_dense_sm120.cuh csrc/lamq/lamq_moe_ptr_sm120.cuh csrc/lamq/qwen4_ops_sm120.cuh csrc/lamq/ple_embed_cpu.hpp csrc/lamq/safetensors_mmap.hpp csrc/lamq/json_lite.hpp
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -diag-suppress 177 -Xcompiler "$(CXXFLAGS_LAMQ)" -o $@ csrc/lamq/zako_lamq.cu -lcublas -lpthread

zako-cyber: csrc/cyber/engine_iq.cu csrc/cyber/cpu_cold_moe.hpp csrc/cyber/kernels_iq_sm86.cuh csrc/cyber/kernels_iq_w4.cuh csrc/cyber/ggml_iq_common.cuh csrc/cyber/ggml_iq_tables.cuh csrc/cyber/model_format_iq.hpp
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) --use_fast_math -Xcompiler "$(CXXFLAGS_CYBER)" -o $@ csrc/cyber/engine_iq.cu -lcublas -lpthread

lamq: zako zako-lamq
cyber: zako zako-cyber

clean:
	rm -f zako zako-lamq zako-cyber
