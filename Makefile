V ?= $(shell command -v v 2>/dev/null || echo $(HOME)/.local/bin/v)
CC ?= gcc
CCACHE ?= $(shell command -v ccache 2>/dev/null)
LLD_FLAG := $(shell command -v ld.lld >/dev/null 2>&1 && echo -Xcompiler -fuse-ld=lld)
CC_LLD_FLAG := $(shell command -v ld.lld >/dev/null 2>&1 && echo -fuse-ld=lld)
V_PROD_CC := $(shell if command -v clang-23 >/dev/null 2>&1; then echo clang-23; elif command -v clang >/dev/null 2>&1; then echo clang; elif command -v gcc-15 >/dev/null 2>&1; then echo gcc-15; elif command -v gcc-14 >/dev/null 2>&1; then echo gcc-14; else echo gcc; fi)
export V_C_ERROR_BUG_REPORT_DISABLED := 1
NVCC_THREADS ?= 0
JOBS ?= $(shell nproc 2>/dev/null || echo 16)
ifeq ($(MAKELEVEL),0)
MAKEFLAGS += -j$(JOBS)
endif
NVCC ?= $(shell if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then echo /usr/local/cuda-13.5/bin/nvcc; elif [ -x /usr/local/cuda-13.4/bin/nvcc ]; then echo /usr/local/cuda-13.4/bin/nvcc; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else command -v nvcc; fi)
CUOBJDUMP ?= $(shell nvcc_dir=$$(dirname "$$(command -v $(NVCC) 2>/dev/null || echo $(NVCC))"); if [ -x "$$nvcc_dir/cuobjdump" ]; then echo "$$nvcc_dir/cuobjdump"; else command -v cuobjdump; fi)

SHM_WRITABLE := $(shell [ -w /dev/shm ] && echo 1)
ifeq ($(SHM_WRITABLE),1)
export TMPDIR := /dev/shm/es_nvcc_tmp_$(USER)
export CCACHE_TEMPDIR := /dev/shm/es_ccache_tmp_$(USER)
endif

CUDA_ARCH ?= $(shell \
	if [ -s .cuda_arch ]; then \
		tr '\r\n' '  ' < .cuda_arch | xargs; \
	elif [ -r /proc/device-tree/compatible ] && tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null | grep -qi 'tegra234'; then \
		echo sm_87; \
	else \
		info=$$(cat /proc/driver/nvidia/gpus/*/information 2>/dev/null); \
		if printf '%s\n' "$$info" | grep -Eq 'Blackwell|RTX PRO [0-9]+|RTX 50[0-9]{2}|B[12]00'; then \
			echo sm_120; \
		elif printf '%s\n' "$$info" | grep -Eq 'RTX 40[0-9]{2}|L40|L4|Ada'; then \
			echo sm_89; \
		elif printf '%s\n' "$$info" | grep -Eq 'H100|H200'; then \
			echo sm_90; \
		elif printf '%s\n' "$$info" | grep -Eq 'A100'; then \
			echo sm_80; \
		elif printf '%s\n' "$$info" | grep -Eq 'RTX 30[0-9]{2}|A10|A40'; then \
			echo sm_86; \
		else \
			echo sm_89; \
		fi; \
	fi)
CUDA_GENCODE := $(foreach arch,$(CUDA_ARCH),-gencode arch=compute_$(patsubst sm_%,%,$(if $(filter sm_120,$(arch)),sm_120a,$(arch))),code=$(if $(filter sm_120,$(arch)),sm_120a,$(arch)))

ORIN_EMBED_ONLY ?= 0
EMPTY :=
SPACE := $(EMPTY) $(EMPTY)
ARCH_KEY := $(subst $(SPACE),_,$(strip $(CUDA_ARCH)))$(if $(filter 1,$(ORIN_EMBED_ONLY)),_eg2,)
OBJ_DIR := build/obj/$(ARCH_KEY)
LIB_DIR := build/lib/$(ARCH_KEY)
ARCH_SO := $(LIB_DIR)/libes_kernels.so

ifeq ($(ORIN_EMBED_ONLY),1)
CUDA_SRCS := kernels/cuda/eg2/es_eg2.cu kernels/cuda/common/es_host_mem.cu
C_EXTRA_OBJS := $(patsubst kernels/cuda/%.c,$(OBJ_DIR)/%.o,$(sort $(wildcard kernels/cuda/es_llm_stub*.c))) $(OBJ_DIR)/es_turbo_stub.o $(OBJ_DIR)/es_frontier_stub.o
else
CUDA_SRCS := $(sort $(wildcard kernels/cuda/*.cu kernels/cuda/*/*.cu))
C_EXTRA_OBJS :=
endif

V_SRCS := $(shell find src -name '*.v' ! -name '*_test.v')
V_GPU_TEST_SRCS := $(sort $(shell find src -name '*_gpu_test.v' -o -name '*_gpu_integration_test.v'))
V_TEST_SRCS := $(sort $(shell find src -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v'))
V_TEST_JOBS ?= $(JOBS)
V_TEST_BATCH_SIZE ?= 4
V_TEST_FLAGS ?= -enable-globals
V_GPU_TEST_JOBS ?= 8
CUDA_TEST_JOBS ?= 8
CUDA_TEST_DIR := build/tests/$(ARCH_KEY)
CUDA_TEST_SRCS := $(sort $(shell find tests/cuda -name 'test_*.cu'))
CUDA_TEST_BINS := $(patsubst tests/cuda/%.cu,$(CUDA_TEST_DIR)/%,$(CUDA_TEST_SRCS))
CUDA_TEST_OBJS := $(patsubst tests/cuda/%.cu,$(CUDA_TEST_DIR)/%.o,$(CUDA_TEST_SRCS))
.SECONDARY: $(CUDA_TEST_OBJS)
CUDA_OBJS := $(patsubst kernels/cuda/%.cu,$(OBJ_DIR)/%.o,$(CUDA_SRCS))
CUDA_DEPS := $(CUDA_OBJS:.o=.d) $(C_EXTRA_OBJS:.o=.d)
ES_KERNEL_HDRS := kernels/include/es_kernels.h $(wildcard kernels/include/es_kernels/*.h)
CFLAGS ?= -std=c11 -O2 -Wall -Wextra
OUT_BIN = bin/engine-synthesis
DEV_BIN = bin/engine-synthesis-dev
MODEL_DIR ?=

.PHONY: all build build-dev build-prod build-cpu build-cuda build-cuda-all build-orin-eg2 esctl ws-probe vision-fixtures verify-vision check-c check-scripts check-contracts verify-v verify-fast _verify-fast-run plan conformance clean test-v test-cuda-build test-cuda test-cuda-bench test-model-gpu test-cuda-bench-gate test-all verify-mtp bench-ws bench-sm89-host bench-parity

all: build

src/server/admin_assets.v: web/admin.html web/admin.js
	./tools/admin-ui/gen_assets.sh

V_CACHE_BASE := $(if $(filter 1,$(SHM_WRITABLE)),/dev/shm,$(if $(TMPDIR),$(TMPDIR),/tmp))
V_CACHE_DIR ?= $(V_CACHE_BASE)/es_vcache_$(USER)
ENABLE_LTO ?= 0
V_PROD_OPT ?= -O1
V_PROD_INLINE_FLAG := $(if $(filter clang clang-23 aoc,$(notdir $(V_PROD_CC))),-mllvm -inline-threshold=75,)
V_PROD_WARN_FLAG := $(if $(filter clang clang-23 aoc,$(notdir $(V_PROD_CC))),-Wno-incompatible-pointer-types,)
V_PROD_ARCH_FLAG ?= $(if $(filter x86_64,$(shell uname -m)),-march=x86-64-v3 -mno-avx512f,)
LTO_FLAG := $(if $(filter 1,$(ENABLE_LTO)),-flto=auto,)
V_PROD_CHUNKS ?= 32
V_PROD_FLAGS ?= -cc $(V_PROD_CC) -no-prod-options -cflags "$(strip $(V_PROD_OPT) $(V_PROD_INLINE_FLAG) $(V_PROD_WARN_FLAG) $(V_PROD_ARCH_FLAG) $(LTO_FLAG) $(CC_LLD_FLAG))"
V_DEV_FLAGS ?= -cc tcc

bin/prod-pcc: tools/prod_pcc.v
	@mkdir -p bin "$(V_CACHE_DIR)"
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; V3CACHE="$(V_CACHE_DIR)" $(V) -prod -cc $(V_PROD_CC) -no-prod-options -cflags "$(strip $(V_PROD_OPT) $(V_PROD_WARN_FLAG) $(V_PROD_ARCH_FLAG) $(CC_LLD_FLAG))" -o "$$tmp" $< && mv -f "$$tmp" $@

$(OUT_BIN): $(V_SRCS) $(ES_KERNEL_HDRS) src/server/admin_assets.v bin/libes_kernels.so bin/prod-pcc
	@mkdir -p bin "$(V_CACHE_DIR)"
	@tmp="$@.tmp.$$$$"; cproj=$$(mktemp -d "$(V_CACHE_DIR)/cproj.XXXXXX"); trap 'rm -rf "$$tmp" "$$cproj"' EXIT; \
	V3CACHE="$(V_CACHE_DIR)" $(V) -d cuda -prod $(V_PROD_FLAGS) -generate-c-project "$$cproj" src && \
	./bin/prod-pcc --cproj "$$cproj" --out "$$tmp" --cache-dir "$(V_CACHE_DIR)/prod_pcc" --jobs "$(JOBS)" --chunks "$(V_PROD_CHUNKS)" $(if $(CCACHE),--ccache "$(CCACHE)",) --timings && \
	mv -f "$$tmp" $@

$(DEV_BIN): $(V_SRCS) $(ES_KERNEL_HDRS) src/server/admin_assets.v bin/libes_kernels.so
	@mkdir -p bin "$(V_CACHE_DIR)/dev"
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; V3CACHE="$(V_CACHE_DIR)/dev" $(V) -d cuda $(V_DEV_FLAGS) -o "$$tmp" src && mv -f "$$tmp" $@

build-prod: build

build-dev:
	@bash -euo pipefail -c ' \
		tmpd=$$(mktemp -d "$${TMPDIR:-/tmp}/es_build_dev_gate.XXXXXX"); \
		pids=(); \
		cleanup() { \
			for p in "$${pids[@]:-}"; do \
				if [ -n "$$p" ] && kill -0 "$$p" 2>/dev/null; then \
					kill -TERM "$$p" 2>/dev/null || true; \
				fi; \
			done; \
			rm -rf "$$tmpd"; \
		}; \
		trap cleanup EXIT; \
		run_job() { \
			local idx="$$1" name="$$2"; \
			shift 2; \
			printf "%s\n" "$$name" >"$$tmpd/$$idx.name"; \
			mkdir -p "$(V_CACHE_DIR)/dev_job_$$idx"; \
			( \
				set +e; \
				child_pid=""; \
				trap '\''if [ -n "$$child_pid" ]; then kill -TERM "$$child_pid" 2>/dev/null || true; fi'\'' TERM INT; \
				V3CACHE="$(V_CACHE_DIR)/dev_job_$$idx" timeout -k 5 120 "$$@" >"$$tmpd/$$idx.out" 2>"$$tmpd/$$idx.err" & \
				child_pid=$$!; \
				wait "$$child_pid"; \
				rc=$$?; \
				printf "%d\n" "$$rc" >"$$tmpd/$$idx.rc"; \
				exit "$$rc" \
			) & \
			pids[$$idx]=$$!; \
		}; \
		run_job 0 "check_compliance.sh --static-only" ./scripts/check_compliance.sh --static-only; \
		run_job 1 "check_full_coverage_gate.sh" ./scripts/check_full_coverage_gate.sh; \
		run_job 2 "check_kernel_spills.sh" ./scripts/check_kernel_spills.sh "$$3"; \
		run_job 3 "$$1" $$2 "$$1"; \
		remaining=4; \
		failed=0; \
		while [ "$$remaining" -gt 0 ]; do \
			set +e; \
			wait -n; \
			wrc=$$?; \
			set -e; \
			remaining=$$((remaining - 1)); \
			if [ "$$wrc" -ne 0 ] && [ "$$failed" -eq 0 ]; then \
				failed=1; \
				for i in 0 1 2 3; do \
					if [ -n "$${pids[$$i]:-}" ] && kill -0 "$${pids[$$i]}" 2>/dev/null; then \
						kill -TERM "$${pids[$$i]}" 2>/dev/null || true; \
					fi; \
				done; \
			fi; \
		done; \
		for i in 0 1 2 3; do \
			jname=$$(cat "$$tmpd/$$i.name" 2>/dev/null || echo "job_$$i"); \
			jrc=$$(cat "$$tmpd/$$i.rc" 2>/dev/null || echo 1); \
			if [ -s "$$tmpd/$$i.out" ]; then cat "$$tmpd/$$i.out"; fi; \
			if [ -s "$$tmpd/$$i.err" ]; then cat "$$tmpd/$$i.err" >&2; fi; \
			if [ "$$jrc" -ne 0 ]; then \
				echo "FAIL [build-dev]: $$jname (rc=$$jrc)" >&2; \
				failed=1; \
			fi; \
		done; \
		if [ "$$failed" -ne 0 ]; then exit 1; fi \
	' _ "$(DEV_BIN)" "$(MAKE)" "$(ARCH_SO)"

build:
	@bash -euo pipefail -c ' \
		tmpd=$$(mktemp -d "$${TMPDIR:-/tmp}/es_build_gate.XXXXXX"); \
		pids=(); \
		cleanup() { \
			for p in "$${pids[@]:-}"; do \
				if [ -n "$$p" ] && kill -0 "$$p" 2>/dev/null; then \
					kill -TERM "$$p" 2>/dev/null || true; \
				fi; \
			done; \
			rm -rf "$$tmpd"; \
		}; \
		trap cleanup EXIT; \
		run_job() { \
			local idx="$$1" name="$$2"; \
			shift 2; \
			printf "%s\n" "$$name" >"$$tmpd/$$idx.name"; \
			mkdir -p "$(V_CACHE_DIR)/job_$$idx"; \
			( \
				set +e; \
				child_pid=""; \
				trap '\''if [ -n "$$child_pid" ]; then kill -TERM "$$child_pid" 2>/dev/null || true; fi'\'' TERM INT; \
				V3CACHE="$(V_CACHE_DIR)/job_$$idx" timeout -k 5 120 "$$@" >"$$tmpd/$$idx.out" 2>"$$tmpd/$$idx.err" & \
				child_pid=$$!; \
				wait "$$child_pid"; \
				rc=$$?; \
				printf "%d\n" "$$rc" >"$$tmpd/$$idx.rc"; \
				exit "$$rc" \
			) & \
			pids[$$idx]=$$!; \
		}; \
		run_job 0 "check_compliance.sh" ./scripts/check_compliance.sh; \
		run_job 1 "check_full_coverage_gate.sh" ./scripts/check_full_coverage_gate.sh; \
		run_job 2 "$$1" $$2 "$$1"; \
		remaining=3; \
		failed=0; \
		while [ "$$remaining" -gt 0 ]; do \
			set +e; \
			wait -n; \
			wrc=$$?; \
			set -e; \
			remaining=$$((remaining - 1)); \
			if [ "$$wrc" -ne 0 ] && [ "$$failed" -eq 0 ]; then \
				failed=1; \
				for i in 0 1 2; do \
					if [ -n "$${pids[$$i]:-}" ] && kill -0 "$${pids[$$i]}" 2>/dev/null; then \
						kill -TERM "$${pids[$$i]}" 2>/dev/null || true; \
					fi; \
				done; \
			fi; \
		done; \
		for i in 0 1 2; do \
			jname=$$(cat "$$tmpd/$$i.name" 2>/dev/null || echo "job_$$i"); \
			jrc=$$(cat "$$tmpd/$$i.rc" 2>/dev/null || echo 1); \
			if [ -s "$$tmpd/$$i.out" ]; then cat "$$tmpd/$$i.out"; fi; \
			if [ -s "$$tmpd/$$i.err" ]; then cat "$$tmpd/$$i.err" >&2; fi; \
			if [ "$$jrc" -ne 0 ]; then \
				echo "FAIL [build]: $$jname (rc=$$jrc)" >&2; \
				failed=1; \
			fi; \
		done; \
		if [ "$$failed" -ne 0 ]; then exit 1; fi \
	' _ "$(OUT_BIN)" "$(MAKE)"

bin/esctl: tools/esctl.v
	@mkdir -p bin
	$(V) -prod -o bin/esctl tools/esctl.v

esctl: bin/esctl

bin/ws-probe: tools/ws_probe.v
	@mkdir -p bin
	$(V) -prod -o bin/ws-probe tools/ws_probe.v

ws-probe: bin/ws-probe

bin/gen-vision-fixtures: tools/gen_vision_fixtures.v
	@mkdir -p bin
	$(V) -prod -o bin/gen-vision-fixtures tools/gen_vision_fixtures.v

vision-fixtures: bin/gen-vision-fixtures

verify-vision: vision-fixtures
	./scripts/bench/validate_vision.sh

build-cpu: $(V_SRCS) $(ES_KERNEL_HDRS) src/server/admin_assets.v
	@mkdir -p bin
	$(V) -prod -o $(OUT_BIN)-cpu src

build-cuda-all:
	$(MAKE) build-cuda CUDA_ARCH="sm_87 sm_89 sm_120"

build-orin-eg2:
	$(MAKE) build ORIN_EMBED_ONLY=1 CUDA_ARCH=sm_87

$(OBJ_DIR)/%.o: kernels/cuda/%.cu
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(CCACHE) $(NVCC) -O3 -std=c++20 --threads $(NVCC_THREADS) -Xcompiler -fPIC,-pipe $(CUDA_GENCODE) -I kernels/include -I kernels/cuda -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(OBJ_DIR)/%.o: kernels/cuda/%.c
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(CCACHE) $(CC) $(CFLAGS) -fPIC -I kernels/include -I kernels/cuda -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(ARCH_SO): $(CUDA_OBJS) $(C_EXTRA_OBJS)
	@mkdir -p $(LIB_DIR) $(TMPDIR) $(CCACHE_TEMPDIR)
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; $(NVCC) --shared -Xcompiler -fPIC $(LLD_FLAG) $(CUDA_GENCODE) $(CUDA_OBJS) $(C_EXTRA_OBJS) -lcublas -o "$$tmp" && mv -f "$$tmp" $@

bin/libes_kernels.so: $(ARCH_SO)
	@mkdir -p bin
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; (ln -f $< "$$tmp" 2>/dev/null || cp -f $< "$$tmp") && mv -f "$$tmp" $@
	@if [ "$(ORIN_EMBED_ONLY)" != "1" ] && [ -d "$(OBJ_DIR)/nemochonk" ]; then \
		cuobjdump="$(CUOBJDUMP)"; \
		if [ -z "$$cuobjdump" ] || [ ! -x "$$cuobjdump" ]; then \
			echo "FAIL [nc-spill-gate]: cuobjdump not found (CUOBJDUMP=$(CUOBJDUMP))" >&2; \
			exit 1; \
		fi; \
		objs=$$(find "$(OBJ_DIR)/nemochonk" -maxdepth 1 -name '*.o' | sort); \
		if [ -z "$$objs" ]; then \
			echo "FAIL [nc-spill-gate]: no .o files in $(OBJ_DIR)/nemochonk" >&2; \
			exit 1; \
		fi; \
		tmpd=$$(mktemp -d "$${TMPDIR:-/tmp}/nc_spill_gate.XXXXXX"); \
		trap 'rm -rf "$$tmpd"' EXIT; \
		printf '%s\n' $$objs | xargs -P $(JOBS) -I{} sh -c 'out="$$1/$$(basename "$$2").out"; "$$3" --dump-resource-usage "$$2" > "$$out" || { echo "FAIL [nc-spill-gate]: cuobjdump failed on $$2" >&2; exit 255; }' _ "$$tmpd" {} "$$cuobjdump" || exit 1; \
		res=$$(awk '\
			FNR == 1 { fn = "" } \
			/Function / { fn = $$2; sub(/:$$/, "", fn) } \
			/STACK:/ { \
				s = -1; l = -1; \
				for (i = 1; i <= NF; i++) { \
					if ($$i ~ /^STACK:/) { split($$i, a, ":"); s = a[2] + 0 } \
					if ($$i ~ /^LOCAL:/) { split($$i, a, ":"); l = a[2] + 0 } \
				} \
				if (fn ~ /(es_nc_|nc_)/) { \
					count++; \
					if (s < 0 || l < 0 || s > 0 || l > 0) { \
						bad++; \
						printf "FAIL [nc-spill-gate] %s STACK:%d LOCAL:%d\n", fn, s, l > "/dev/stderr" \
					} \
				} \
			} \
			END { printf "%d %d\n", count + 0, bad + 0 }' "$$tmpd"/*.out); \
		rm -rf "$$tmpd"; \
		trap - EXIT; \
		matched=$$(echo "$$res" | awk '{print $$1}'); \
		bad=$$(echo "$$res" | awk '{print $$2}'); \
		if [ "$${matched:-0}" -eq 0 ]; then \
			echo "FAIL [nc-spill-gate]: matched 0 es_nc_/nc_ kernels in $(OBJ_DIR)/nemochonk/*.o" >&2; \
			exit 1; \
		fi; \
		if [ "$${bad:-0}" -gt 0 ]; then \
			echo "FAIL [nc-spill-gate]: $$bad/$$matched NemoChonk kernel(s) have STACK>0 or LOCAL>0" >&2; \
			exit 1; \
		fi; \
		echo "[nc-spill-gate] PASS: $$matched/$$matched NemoChonk kernels STACK:0 LOCAL:0 ($(OBJ_DIR)/nemochonk/*.o)"; \
	fi

build-cuda: bin/libes_kernels.so

-include $(CUDA_DEPS)

check-c:
	$(CC) $(CFLAGS) -I kernels/include -fsyntax-only kernels/include/es_kernels.h
	@printf '%s\n' kernels/include/es_kernels/*.h kernels/cuda/es_*stub*.c | xargs -P $(JOBS) -I{} sh -c '$(CC) $(CFLAGS) -I kernels/include -fsyntax-only "$$1" || { echo "FAIL [check-c]: $$1" >&2; exit 255; }' _ {}

plan:
	$(V) run src --plan

# Leg-printing conformance route: run the BUILT binary (interpreted `v run`
# link-fails without the full cuda link set — target defect, fixed here by
# routing through build). Runs on test venues (sm89-host/Jetson), never on prod.
conformance: build
	./bin/engine-synthesis --conformance

clean:
	rm -rf bin build

verify-v:
	bash scripts/lib/process_bench.sh --run verify_v 60 -- $(V) -path "src:@vlib:@vmodules" verify src/contracts

test-v:
	@if [ -w /dev/shm ]; then \
		vbase="/dev/shm"; \
	else \
		vbase="$${TMPDIR:-/tmp}"; \
	fi; \
	vcache="$$vbase/es_vcache_$(USER)"; \
	mkdir -p "$$vcache"; \
	d=$$(mktemp -d "$$vbase/vtest.XXXXXX"); \
	trap 'rm -rf "$$d"' EXIT; \
	bash scripts/lib/process_bench.sh --run test_v 120 -- env VTMP="$$d" V3CACHE="$$vcache" VJOBS=$(V_TEST_JOBS) VTEST_BATCH_SIZE=$(V_TEST_BATCH_SIZE) VTEST_MODULE_BATCH_SIZE=$(V_TEST_BATCH_SIZE) \
		$(V) $(V_TEST_FLAGS) -path "src:@vlib:@vmodules" test -timeout 30 $(V_TEST_SRCS)

$(CUDA_TEST_DIR)/%.o: tests/cuda/%.cu tests/cuda/common/test_common.cuh tests/cuda/common/exl3_ref.cuh tests/cuda/common/nc_proof_common.cuh $(ES_KERNEL_HDRS)
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(CCACHE) $(NVCC) -O3 -std=c++20 --threads $(NVCC_THREADS) -Xcompiler -Wall,-Wextra,-Werror,-pipe $(CUDA_GENCODE) -I kernels/include -I kernels/cuda -I tests/cuda/common -c $< -o $@

$(CUDA_TEST_DIR)/%: $(CUDA_TEST_DIR)/%.o | bin/libes_kernels.so
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; $(NVCC) $(LLD_FLAG) $(CUDA_GENCODE) $< -L bin -les_kernels -Xlinker -rpath,$(CURDIR)/bin -lcublas -lcublasLt -o "$$tmp" && mv -f "$$tmp" $@

test-cuda-build: $(CUDA_TEST_BINS)

test-cuda: test-cuda-build
	@mkdir -p "$${TMPDIR:-/tmp}"
	@bash scripts/lib/process_bench.sh --run test_cuda 120 -- bash -euo pipefail -c 'printf "%s\n" "$$@" | xargs -P $(CUDA_TEST_JOBS) -I{} sh -c '\''out=$$(mktemp "$${TMPDIR:-/tmp}/cudatest.XXXXXX"); trap "rm -f \"$$out\"" EXIT; printf "=== %s ===\n" "$$1" >"$$out"; if LD_LIBRARY_PATH=$(CURDIR)/bin "$$1" --quick >>"$$out" 2>&1; then cat "$$out"; else rc=$$?; printf "FAIL [test-cuda] %s (rc=%d)\n" "$$1" "$$rc" >>"$$out"; cat "$$out" >&2; exit 255; fi'\'' _ {}' _ $(CUDA_TEST_BINS)

test-cuda-bench: test-cuda-build
	@for t in $(CUDA_TEST_BINS); do \
		echo "=== $$t --bench ==="; \
		LD_LIBRARY_PATH=$(CURDIR)/bin "$$t" --bench || exit 1; \
	done

check-contracts:
	./scripts/check_gpu_contracts.sh && ./scripts/check_gpu_contracts.sh --self-test

check-scripts: build check-contracts
	@set -euo pipefail; \
	tmpd=$$(mktemp -d "$${TMPDIR:-/tmp}/check_scripts.XXXXXX"); \
	trap 'rm -rf "$$tmpd"' EXIT; \
	run_job() { \
		idx="$$1"; name="$$2"; shift 2; \
		( \
			set +e; \
			"$$@" >"$$tmpd/$$idx.out" 2>"$$tmpd/$$idx.err"; \
			rc=$$?; \
			printf '%d\n' "$$rc" >"$$tmpd/$$idx.rc"; \
			printf '%s\n' "$$name" >"$$tmpd/$$idx.name"; \
			exit 0 \
		) & \
		pids="$$pids $$!"; \
	}; \
	pids=""; \
	run_job 0 "bash -n" bash -n scripts/*.sh scripts/bench/*.sh scripts/e2e/*.sh scripts/gates/*.sh; \
	run_job 1 "check_zero_unwired.sh" ./scripts/check_zero_unwired.sh; \
	run_job 2 "check_zero_unwired.sh --self-test" ./scripts/check_zero_unwired.sh --self-test; \
	run_job 3 "check_public_hygiene.sh" ./scripts/check_public_hygiene.sh; \
	run_job 4 "check_public_hygiene.sh --self-test" ./scripts/check_public_hygiene.sh --self-test; \
	run_job 5 "check_symbol_coverage.sh" ./scripts/check_symbol_coverage.sh; \
	run_job 6 "check_symbol_coverage.sh --self-test" ./scripts/check_symbol_coverage.sh --self-test; \
	run_job 7 "check_no_monoliths.sh" ./scripts/check_no_monoliths.sh; \
	run_job 8 "check_no_monoliths.sh --self-test" ./scripts/check_no_monoliths.sh --self-test; \
	run_job 9 "e2e_verify.sh --self-test" ./scripts/e2e_verify.sh --self-test; \
	wait $$pids; \
	failed=0; \
	for i in 0 1 2 3 4 5 6 7 8 9; do \
		jname=$$(cat "$$tmpd/$$i.name"); \
		jrc=$$(cat "$$tmpd/$$i.rc"); \
		if [ -s "$$tmpd/$$i.out" ]; then cat "$$tmpd/$$i.out"; fi; \
		if [ -s "$$tmpd/$$i.err" ]; then cat "$$tmpd/$$i.err" >&2; fi; \
		if [ "$$jrc" -ne 0 ]; then \
			echo "FAIL [check-scripts]: $$jname (rc=$$jrc)" >&2; \
			failed=1; \
		fi; \
	done; \
	if [ "$$failed" -ne 0 ]; then exit 1; fi
	@set +e; ./bin/engine-synthesis --no-such-flag >/dev/null 2>&1; rc=$$?; set -e; if [ "$$rc" -ne 2 ]; then echo "FAIL: expected exit 2 on invalid flag, got $$rc"; exit 1; fi
	@missing=$$(awk ' \
		FNR==1 && FILENAME ~ /\.cu$$/ { in_cu=1 } \
		FNR==1 && FILENAME ~ /\.h$$/ { in_cu=0 } \
		in_cu { line=$$0; while (match(line, /es_[a-zA-Z0-9_]+/)) { tok=substr(line, RSTART, RLENGTH); refs[tok]=1; line=substr(line, RSTART+RLENGTH) }; next } \
		/^(es_status_t|void|int32_t|int64_t|size_t|uint64_t|float|int)[ \t]+es_[a-zA-Z0-9_]+\(/ { \
			for(i=1;i<=NF;i++) if($$i ~ /^es_[a-zA-Z0-9_]+\(/) { s=$$i; sub(/\(.*/, "", s); decls[s]=1 } \
		} \
		END { for (d in decls) if (!(d in refs)) print d }' $$(find tests/cuda -name 'test_*.cu' | sort) kernels/include/es_kernels/*.h | sort); \
		if [ -n "$$missing" ]; then echo "FAIL: untested es_* kernels in kernels/include/es_kernels/*.h:"; printf '%s\n' "$$missing"; exit 1; fi; echo "[check-scripts] 100% exported es_* CUDA kernel coverage verified"
	@untested_v=$$(awk ' \
		FNR==1 && FILENAME ~ /_test\.v$$/ { is_test=1 } \
		FNR==1 && FILENAME !~ /_test\.v$$/ { is_test=0; cur=FILENAME } \
		is_test { line=$$0; while (match(line, /[a-zA-Z_][a-zA-Z0-9_]*/)) { tok=substr(line, RSTART, RLENGTH); test_toks[tok]=1; line=substr(line, RSTART+RLENGTH) }; next } \
		/^(pub )?fn / { \
			s=$$0; sub(/^(pub )?fn[ \t]+/, "", s); sub(/^\([^)]*\)[ \t]*/, "", s); sub(/\(.*/, "", s); sub(/[ \t].*/, "", s); \
			if (s ~ /^[a-zA-Z_][a-zA-Z0-9_]*$$/) { has_fn[cur]=1; fns[cur]=fns[cur] " " s } \
		} \
		END { \
			for (f in has_fn) { \
				n=split(fns[f], arr, " "); hit=0; \
				for (i=1; i<=n; i++) if (arr[i] != "" && (arr[i] in test_toks)) { hit=1; break } \
				if (!hit) print f \
			} \
		}' src/*_test.v src/*/*_test.v $$(find src -name '*.v' ! -name '*_test.v' | sort) | sort); \
		if [ -n "$$untested_v" ]; then echo "FAIL: V source modules with zero test hits:"; printf '%s\n' "$$untested_v"; exit 1; fi; echo "[check-scripts] 100% V source module coverage verified"

test-model-gpu: bin/libes_kernels.so
	@if [ -w /dev/shm ]; then \
		vbase="/dev/shm"; \
	else \
		vbase="$${TMPDIR:-/tmp}"; \
	fi; \
	vcache="$$vbase/es_vcache_$(USER)"; \
	mkdir -p "$$vcache"; \
	printf '%s\n' $(V_GPU_TEST_SRCS) | xargs -P $(V_GPU_TEST_JOBS) -I{} sh -c 'd=$$(mktemp -d "$$1/vgputest.XXXXXX"); trap "rm -rf \"$$d\"" EXIT; VTMP="$$d" V3CACHE="$$2" LD_LIBRARY_PATH=$(CURDIR)/bin $(V) -path "src:@vlib:@vmodules" -d cuda -cc gcc -cflags -O0 test "$$3" || { echo "FAIL [test-model-gpu]: $$3" >&2; exit 255; }' _ "$$vbase" "$$vcache" {}

verify-fast:
	@bash scripts/lib/process_bench.sh --run verify_fast 120 -- $(MAKE) -s --no-print-directory _verify-fast-run

_verify-fast-run:
	@t0=$$(date +%s); \
	if [ -w /dev/shm ]; then \
		vbase="/dev/shm"; \
	else \
		vbase="$${TMPDIR:-/tmp}"; \
	fi; \
	logd=$$(mktemp -d "$$vbase/es_verify_fast.XXXXXX"); \
	trap 'rm -rf "$$logd"' EXIT; \
	set +e; \
	timeout 120 bash -euo pipefail -c '\
		logd="$$1"; \
		curdir="$$2"; \
		jobs="$$3"; \
		arch="$$4"; \
		arch_so="$$5"; \
		nvcc="$$6"; \
		nvcc_threads="$$7"; \
		ccache="$$8"; \
		cuda_gencode="$$9"; \
		lld_flag="$${10}"; \
		vbin="$${11}"; \
		cuda_test_dir="$${12}"; \
		v_gpu_tests="$${13}"; \
		vcache="$$14"; \
		mkdir -p "$$vcache"; \
		run_step() { \
			key="$$1"; \
			shift; \
			st=$$(date +%s); \
			set +e; \
			"$$@" >"$$logd/$$key.out" 2>"$$logd/$$key.err"; \
			rc=$$?; \
			set -e; \
			en=$$(date +%s); \
			printf "%d\n" "$$rc" >"$$logd/$$key.rc"; \
			printf "%d\n" "$$((en - st))" >"$$logd/$$key.sec"; \
		}; \
		run_cuda_chain() { \
			run_step build_cuda make -s -j"$$jobs" build-cuda CUDA_ARCH="$$arch"; \
			brc=$$(cat "$$logd/build_cuda.rc"); \
			if [ "$$brc" -ne 0 ]; then \
				printf "1\n" >"$$logd/out_bin.rc"; \
				printf "0\n" >"$$logd/out_bin.sec"; \
				printf "1\n" >"$$logd/portable_isa_zmm.rc"; \
				printf "0\n" >"$$logd/portable_isa_zmm.sec"; \
				printf "1\n" >"$$logd/spills.rc"; \
				printf "0\n" >"$$logd/spills.sec"; \
				printf "1\n" >"$$logd/diff_cuda.rc"; \
				printf "0\n" >"$$logd/diff_cuda.sec"; \
				return 0; \
			fi; \
			run_step spills bash scripts/check_kernel_spills.sh "$$arch_so" & \
			p_sp=$$!; \
			run_step diff_cuda bash -euo pipefail -c "\
				mkdir -p \"$$cuda_test_dir/diffusion\"; \
				find tests/cuda/diffusion -maxdepth 1 -name \"test_*.cu\" | sort | xargs -P \"$$jobs\" -I{} bash -euo pipefail -c '\'' \
					src=\"\$$1\"; \
					bn=\$$(basename \"\$$src\" .cu); \
					obj=\"$$cuda_test_dir/diffusion/\$$bn.o\"; \
					bin=\"$$cuda_test_dir/diffusion/\$$bn\"; \
					tmp=\"\$$bin.tmp.\$$$$\"; \
					trap \"rm -f \\\"\$$tmp\\\"\" EXIT; \
					$$ccache $$nvcc -O3 -std=c++20 --threads $$nvcc_threads -Xcompiler -Wall,-Wextra,-Werror,-pipe $$cuda_gencode -I kernels/include -I kernels/cuda -I tests/cuda/common -c \"\$$src\" -o \"\$$obj\"; \
					$$nvcc $$lld_flag $$cuda_gencode \"\$$obj\" -L bin -les_kernels -Xlinker -rpath,$$curdir/bin -lcublas -lcublasLt -o \"\$$tmp\" && mv -f \"\$$tmp\" \"\$$bin\" \
				'\'' _ {} \
			" & \
			p_df=$$!; \
			run_step out_bin make -s -j"$$jobs" bin/engine-synthesis CUDA_ARCH="$$arch"; \
			orc=$$(cat "$$logd/out_bin.rc"); \
			if [ "$$orc" -ne 0 ]; then \
				printf "1\n" >"$$logd/portable_isa_zmm.rc"; \
				printf "0\n" >"$$logd/portable_isa_zmm.sec"; \
			else \
				run_step portable_isa_zmm bash -euo pipefail -c '\'' \
					host_arch=$$(uname -m 2>/dev/null || echo unknown); \
					if [ "$$host_arch" != "x86_64" ]; then \
						echo "SKIP: arch=$$host_arch"; \
						exit 0; \
					fi; \
					bin_path="$$1/bin/engine-synthesis"; \
					if [ ! -f "$$bin_path" ]; then \
						echo "FAIL: absent:bin/engine-synthesis" >&2; \
						exit 1; \
					fi; \
					if ! command -v objdump >/dev/null 2>&1; then \
						echo "FAIL: missing:objdump" >&2; \
						exit 1; \
					fi; \
					zmm_out=$$(objdump -d "$$bin_path" 2>&1 | awk "/%zmm/{cnt++; if (cnt<=3){s=\$$0; gsub(/[ \t]+/, \" \", s); sub(/^ /, \"\", s); sample=(sample==\"\"?s:sample \" | \" s)}} END{printf \"COUNT:%d\\n\", cnt+0; if (sample!=\"\") printf \"SAMPLE:%s\\n\", substr(sample,1,140)}"); \
					zmm_cnt=$$(awk -F: "/^COUNT:/{print \$$2; exit}" <<< "$$zmm_out"); \
					zmm_cnt=$${zmm_cnt:-0}; \
					if [ "$$zmm_cnt" -gt 0 ]; then \
						zmm_sample=$$(awk "/^SAMPLE:/{print substr(\$$0,8); exit}" <<< "$$zmm_out"); \
						echo "FAIL: portable_isa_zmm count=$$zmm_cnt sample=$$zmm_sample" >&2; \
						exit 1; \
					fi; \
					echo "PASS: portable_isa_zmm count=0"; \
				'\'' _ "$$curdir"; \
			fi; \
			wait "$$p_sp" "$$p_df"; \
		}; \
		run_cuda_chain & \
		p_chain=$$!; \
		run_step compliance bash scripts/check_compliance.sh --static-only & \
		p_comp=$$!; \
		run_step test_v make -s -j"$$jobs" test-v & \
		p_tv=$$!; \
		run_step gpu_v_check bash -euo pipefail -c "\
			printf \"%s\n\" $$v_gpu_tests | xargs -P \"$$jobs\" -I{} env V3CACHE=\"$$vcache\" \"$$vbin\" -path \"src:@vlib:@vmodules\" -d cuda -check {} \
		" & \
		p_gchk=$$!; \
		wait "$$p_chain" "$$p_comp" "$$p_tv" "$$p_gchk"; \
	' _ "$$logd" "$(CURDIR)" "$(JOBS)" "$(CUDA_ARCH)" "$(ARCH_SO)" "$(NVCC)" "$(NVCC_THREADS)" "$(CCACHE)" "$(CUDA_GENCODE)" "$(LLD_FLAG)" "$(V)" "$(CUDA_TEST_DIR)" "$(V_GPU_TEST_SRCS)" "$$vbase/es_vcache_$(USER)"; \
	outer_rc=$$?; \
	set -e; \
	t1=$$(date +%s); \
	total=$$((t1 - t0)); \
	overall_rc=0; \
	if [ "$$outer_rc" -ne 0 ]; then \
		echo "FAIL [verify-fast]: outer timeout/command failed (rc=$$outer_rc)" >&2; \
		overall_rc=1; \
	fi; \
	for step in build_cuda out_bin portable_isa_zmm compliance spills test_v gpu_v_check diff_cuda; do \
		if [ -f "$$logd/$$step.rc" ]; then \
			src_rc=$$(cat "$$logd/$$step.rc"); \
			src_sec=$$(cat "$$logd/$$step.sec" 2>/dev/null || echo "?"); \
			if [ "$$src_rc" -eq 0 ]; then \
				echo "  [PASS] $$step ($${src_sec}s)"; \
			else \
				echo "  [FAIL] $$step (rc=$$src_rc, $${src_sec}s)"; \
				if [ -s "$$logd/$$step.out" ]; then tail -n 15 "$$logd/$$step.out"; fi; \
				if [ -s "$$logd/$$step.err" ]; then tail -n 15 "$$logd/$$step.err" >&2; fi; \
				overall_rc=1; \
			fi; \
		else \
			echo "  [FAIL] $$step (incomplete / timed out)"; \
			overall_rc=1; \
		fi; \
	done; \
	echo "TOTAL_ELAPSED=$${total}s"; \
	if [ "$$total" -ge 120 ]; then \
		echo "FAIL [verify-fast]: TOTAL_ELAPSED=$${total}s >= 120s ceiling" >&2; \
		exit 1; \
	fi; \
	exit "$$overall_rc"

test-cuda-bench-gate: test-cuda-build
	./scripts/bench/check_cuda_microbench.sh $(firstword $(CUDA_ARCH))

test-all: check-c check-contracts check-scripts verify-v test-v conformance test-cuda test-model-gpu test-cuda-bench-gate

verify-mtp: build
	@test -n "$(MODEL_DIR)" || { echo "ERROR: MODEL_DIR must be set to a local model directory." >&2; exit 2; }
	LD_LIBRARY_PATH=$(CURDIR)/bin ./bin/engine-synthesis --verify-mtp --model-dir "$(MODEL_DIR)"

bench-ws: build esctl
	./scripts/bench/validate_ws.sh

bench-remote-sm89:
	./scripts/bench/validate_remote_sm89.sh

bench-parity: build
	./scripts/bench/validate_parity_matrix.sh
