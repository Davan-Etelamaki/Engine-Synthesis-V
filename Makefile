V ?= $(shell command -v v 2>/dev/null || echo $(HOME)/.local/bin/v)
CC ?= gcc
NVCC ?= /usr/local/cuda-13.4/bin/nvcc
CUDA_ARCH ?= sm_89
CFLAGS ?= -std=c11 -O2 -Wall -Wextra
OUT_BIN = bin/engine-synthesis

.PHONY: all build build-cuda check-c plan conformance clean

all: build

build:
	@mkdir -p bin
	$(V) -prod -o $(OUT_BIN) src/main.v

build-cuda:
	@mkdir -p bin
	$(NVCC) -O3 -std=c++20 --shared -Xcompiler -fPIC -arch=$(CUDA_ARCH) -I kernels/include \
		kernels/cuda/es_gemv.cu kernels/cuda/es_nvfp4_sealkv.cu kernels/cuda/es_gdn_staged.cu \
		kernels/cuda/es_moe_route.cu kernels/cuda/es_gr_mix.cu kernels/cuda/es_qsa_topk.cu \
		-o bin/libes_kernels.so

check-c:
	$(CC) $(CFLAGS) -fsyntax-only kernels/include/es_kernels.h
	$(CC) $(CFLAGS) -I kernels/include -fsyntax-only kernels/cuda/es_stub.c

plan:
	$(V) run src/main.v --plan

conformance:
	$(V) run src/main.v --conformance

clean:
	rm -rf bin
