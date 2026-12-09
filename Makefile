V ?= $(shell command -v v 2>/dev/null || echo $(HOME)/.local/bin/v)
CC ?= gcc
NVCC ?= /usr/local/cuda-13.4/bin/nvcc
CUDA_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_89)
CUDA_GENCODE := $(foreach arch,$(CUDA_ARCH),-gencode arch=compute_$(patsubst sm_%,%,$(arch)),code=$(arch))
CUDA_SRCS := $(sort $(wildcard kernels/cuda/*.cu))
CFLAGS ?= -std=c11 -O2 -Wall -Wextra
OUT_BIN = bin/engine-synthesis

.PHONY: all build build-cpu build-cuda build-cuda-all check-c plan conformance clean

all: build

build: build-cuda
	@mkdir -p bin
	$(V) -d cuda -prod -o $(OUT_BIN) src/main.v

build-cpu:
	@mkdir -p bin
	$(V) -prod -o $(OUT_BIN)-cpu src/main.v

build-cuda-all:
	$(MAKE) build-cuda CUDA_ARCH="sm_87 sm_89 sm_120"

build-cuda:
	@mkdir -p bin
	$(NVCC) -O3 -std=c++20 --shared -Xcompiler -fPIC $(CUDA_GENCODE) -I kernels/include \
		$(CUDA_SRCS) -o bin/libes_kernels.so

check-c:
	$(CC) $(CFLAGS) -fsyntax-only kernels/include/es_kernels.h
	$(CC) $(CFLAGS) -I kernels/include -fsyntax-only kernels/cuda/es_stub.c

plan:
	$(V) run src/main.v --plan

# Leg-printing conformance route: run the BUILT binary (interpreted `v run`
# link-fails without the full cuda link set — target defect, fixed here by
# routing through build). Runs on test venues (sm89-host/Jetson), never on prod.
conformance: build
	./bin/engine-synthesis --conformance

clean:
	rm -rf bin

test-v:
	$(V) -prod test src/truth_conformance_test.v
