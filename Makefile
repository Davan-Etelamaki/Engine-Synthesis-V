ifeq ($(origin V),undefined)
V := $(shell command -v v 2>/dev/null || echo $(HOME)/.local/bin/v)
endif
CC ?= gcc
ifeq ($(origin CCACHE),undefined)
CCACHE := $(shell command -v ccache 2>/dev/null)
endif
HOST_LD := $(shell if command -v mold >/dev/null 2>&1; then echo mold; elif command -v ld.lld >/dev/null 2>&1; then echo lld; fi)
HOST_HARDEN_LDFLAGS := -Wl,-z,relro,-z,now
NVCC_HARDEN_LDFLAGS := -Xlinker -z -Xlinker relro -Xlinker -z -Xlinker now
ifeq ($(HOST_LD),mold)
LLD_FLAG := -Xcompiler -fuse-ld=mold
CC_LLD_FLAG := -fuse-ld=mold
else ifeq ($(HOST_LD),lld)
LLD_FLAG := -Xcompiler -fuse-ld=lld -Xlinker --icf=safe
CC_LLD_FLAG := -fuse-ld=lld -Wl,--icf=safe
else
LLD_FLAG :=
CC_LLD_FLAG :=
endif
ifneq (,$(filter sccache,$(notdir $(CCACHE))))
$(error sccache is rejected for NVCC builds; unset CCACHE or set CCACHE=ccache)
endif
V_PROD_CC := $(shell if command -v clang-23 >/dev/null 2>&1; then echo clang-23; elif command -v clang >/dev/null 2>&1; then echo clang; elif command -v gcc-15 >/dev/null 2>&1; then echo gcc-15; elif command -v gcc-14 >/dev/null 2>&1; then echo gcc-14; else echo gcc; fi)
export V_C_ERROR_BUG_REPORT_DISABLED := 1
NVCC_THREADS ?= 1
ifeq ($(origin JOBS),undefined)
JOBS := $(shell bash -c 'source scripts/lib/verify_cov/cpu_budget.sh && esv_make_jobs' 2>/dev/null || echo 4)
endif
ifeq ($(MAKELEVEL),0)
MAKEFLAGS += -j$(JOBS)
endif
ifeq ($(origin NVCC),undefined)
NVCC := $(shell if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then echo /usr/local/cuda-13.5/bin/nvcc; elif [ -x /usr/local/cuda-13.4/bin/nvcc ]; then echo /usr/local/cuda-13.4/bin/nvcc; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else command -v nvcc; fi)
endif
ifneq (,$(filter sccache,$(notdir $(firstword $(NVCC)))))
$(error sccache wrapper is rejected in NVCC='$(NVCC)'; set NVCC directly to nvcc)
endif
ifeq ($(origin CUOBJDUMP),undefined)
CUOBJDUMP := $(shell nvcc_dir=$$(dirname "$$(command -v $(NVCC) 2>/dev/null || echo $(NVCC))"); if [ -x "$$nvcc_dir/cuobjdump" ]; then echo "$$nvcc_dir/cuobjdump"; else command -v cuobjdump; fi)
endif

USER_ID := $(shell id -u)
TMP_WRITABLE := $(shell [ -w /tmp ] && echo 1)
ifeq ($(TMP_WRITABLE),1)
ifeq ($(strip $(TMPDIR)),)
export TMPDIR := /tmp/es_nvcc_tmp_$(USER_ID)
endif
ifeq ($(strip $(CCACHE_TEMPDIR)),)
export CCACHE_TEMPDIR := /tmp/es_ccache_tmp_$(USER_ID)
endif
_es_tmpdirs_init := $(shell mkdir -p "$(TMPDIR)" "$(CCACHE_TEMPDIR)")
endif

DETECTED_GPU_ARCH := $(shell \
	arch=""; \
	if [ -s .cuda_arch ]; then \
		arch=$$(tr '\r\n' '  ' < .cuda_arch | xargs); \
	elif [ -r /proc/device-tree/compatible ] && tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null | grep -qi 'tegra234'; then \
		arch=sm_87; \
	else \
		info=$$(cat /proc/driver/nvidia/gpus/*/information 2>/dev/null); \
		if printf '%s\n' "$$info" | grep -Eq 'Blackwell|RTX PRO [0-9]+|RTX 50[0-9]{2}|B[12]00'; then \
			arch=sm_120; \
		elif printf '%s\n' "$$info" | grep -Eq 'RTX 40[0-9]{2}|\bL40[A-Z0-9]*\b|\bL4\b|\bAda\b'; then \
			arch=sm_89; \
		elif printf '%s\n' "$$info" | grep -Eq '\bH100\b|\bH200\b'; then \
			arch=sm_90; \
		elif printf '%s\n' "$$info" | grep -Eq '\bA100\b'; then \
			arch=sm_80; \
		elif printf '%s\n' "$$info" | grep -Eq 'RTX 30[0-9]{2}|\bA10\b|\bA40\b'; then \
			arch=sm_86; \
		fi; \
		if [ -z "$$arch" ] && command -v nvidia-smi >/dev/null 2>&1; then \
			cc=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]'); \
			if [ "$$cc" = "12.0" ]; then arch=sm_120; \
			elif [ "$$cc" = "9.0" ]; then arch=sm_90; \
			elif [ "$$cc" = "8.9" ]; then arch=sm_89; \
			elif [ "$$cc" = "8.7" ]; then arch=sm_87; \
			elif [ "$$cc" = "8.6" ]; then arch=sm_86; \
			elif [ "$$cc" = "8.0" ]; then arch=sm_80; \
			fi; \
		fi; \
	fi; \
	printf '%s\n' "$$arch")
ifeq ($(origin CUDA_ARCH),undefined)
CUDA_ARCH := $(if $(DETECTED_GPU_ARCH),$(DETECTED_GPU_ARCH),sm_89)
endif
DETECTED_GPU_ARCH_NORM := $(sort $(patsubst sm_120a,sm_120,$(DETECTED_GPU_ARCH)))
CUDA_ARCH_NORM := $(sort $(patsubst sm_120a,sm_120,$(CUDA_ARCH)))
CROSS_ARCH_CLOBBER := $(if $(and $(DETECTED_GPU_ARCH_NORM),$(or $(filter-out $(DETECTED_GPU_ARCH_NORM),$(CUDA_ARCH_NORM)),$(filter-out $(CUDA_ARCH_NORM),$(DETECTED_GPU_ARCH_NORM)))),1,)
CUDA_GENCODE := $(foreach arch,$(CUDA_ARCH),-gencode arch=compute_$(patsubst sm_%,%,$(if $(filter sm_120,$(arch)),sm_120a,$(arch))),code=$(if $(filter sm_120,$(arch)),sm_120a,$(arch)))

ORIN_EMBED_ONLY ?= 0
EMPTY :=
SPACE := $(EMPTY) $(EMPTY)
ARCH_KEY := $(subst $(SPACE),_,$(strip $(CUDA_ARCH)))$(if $(filter 1,$(ORIN_EMBED_ONLY)),_eg2,)
OBJ_DIR := build/obj/$(ARCH_KEY)
LIB_DIR := build/lib/$(ARCH_KEY)
ARCH_SO := $(LIB_DIR)/libes_kernels.so

COMPILE_WEIGHTS_JSON ?= build/compile_weights.json
CUDA_PROD_DEBUG_STRIP ?= 1
CUDA_DEBUG_STRIP_FLAG := $(if $(filter 1,$(CUDA_PROD_DEBUG_STRIP)),-DES_CUDA_PROD_STRIP_DEBUG=1,)
CUDA_PORTABLE_GENCODE := $(foreach arch,$(CUDA_ARCH),-gencode arch=compute_$(patsubst sm_%,%,$(arch)),code=$(arch))
ifeq ($(ORIN_EMBED_ONLY),1)
CUDA_SRCS := kernels/cuda/eg2/es_eg2.cu kernels/cuda/common/es_host_mem.cu
CUDA_SM120A_SRCS :=
C_EXTRA_OBJS := $(patsubst kernels/cuda/stubs/llm/%.c,$(OBJ_DIR)/stubs/llm/%.o,$(sort $(wildcard kernels/cuda/stubs/llm/*.c)))
else
CUDA_SRCS := $(sort $(wildcard kernels/cuda/*.cu kernels/cuda/*/*.cu kernels/cuda/*/*/*.cu kernels/cuda/*/*/*/*.cu))
CUDA_SM120A_SRCS := $(shell bash -c 'set -o pipefail; grep -rlE "__CUDA_ARCH__[[:space:]]*>=[[:space:]]*1200|__CUDA_ARCH__[[:space:]]*==[[:space:]]*1200|tcgen05|mxf4nvf4" $(CUDA_SRCS) | LC_ALL=C sort; rc=$$?; [ "$$rc" -le 1 ] || exit "$$rc"')
ifneq ($(.SHELLSTATUS),0)
$(error CUDA_SM120A_SRCS scan failed (rc=$(.SHELLSTATUS)))
endif
C_EXTRA_OBJS :=
endif
CXX ?= g++
CUDA_INC_DIR := $(shell nvcc_bin=$$(command -v $(NVCC) 2>/dev/null || echo $(NVCC)); nvcc_bin=$$(readlink -f "$$nvcc_bin" 2>/dev/null || echo "$$nvcc_bin"); dirname "$$(dirname "$$nvcc_bin")")/include
CUDA_HOST_CPP_SRCS := kernels/cuda/common/es_stream_scratch.cpp
CUDA_HOST_CPP_OBJS := $(patsubst kernels/cuda/%.cpp,$(OBJ_DIR)/%.o,$(CUDA_HOST_CPP_SRCS))
CUDA_PORTABLE_SRCS := $(filter-out $(CUDA_SM120A_SRCS),$(CUDA_SRCS))
CUDA_SM120A_OBJS := $(patsubst kernels/cuda/%.cu,$(OBJ_DIR)/%.o,$(CUDA_SM120A_SRCS))
CUDA_PORTABLE_OBJS := $(patsubst kernels/cuda/%.cu,$(OBJ_DIR)/%.o,$(CUDA_PORTABLE_SRCS))
CUDA_SM120A_LIB := $(LIB_DIR)/libes_sm120a.a
ifneq (,$(wildcard $(COMPILE_WEIGHTS_JSON)))
CUDA_SRCS_LPT := $(shell jq -r '.weights // {} | to_entries[] | "\(.value)\t\(.key)"' "$(COMPILE_WEIGHTS_JSON)" | awk -F'\t' -v srcs="$(CUDA_SRCS)" 'BEGIN { n = split(srcs, a, " "); for (i = 1; i <= n; i++) w[a[i]] = 0 } ($$2 in w) { w[$$2] = $$1 + 0 } END { for (k in w) printf "%012d\t%s\n", w[k], k }' | LC_ALL=C sort -k1,1nr -k2,2 | awk -F'\t' '{ print $$2 }')
CUDA_OBJS := $(patsubst kernels/cuda/%.cu,$(OBJ_DIR)/%.o,$(if $(CUDA_SRCS_LPT),$(CUDA_SRCS_LPT),$(CUDA_SRCS)))
else
CUDA_OBJS := $(patsubst kernels/cuda/%.cu,$(OBJ_DIR)/%.o,$(CUDA_SRCS))
endif
CUDA_PROOF_BUNDLED ?= 1
CUDA_PROOF_MANIFEST ?= scripts/cuda_proof_manifest.txt
HOST_ARCH := $(shell uname -m)
CPU_KERNEL_SRCS := $(sort $(wildcard kernels/cpu/*.c))
CPU_KERNEL_HDRS := $(sort $(wildcard kernels/cpu/*.h))
SRC_C_HDRS := $(sort $(shell find src -type f \( -name '*.c' -o -name '*.h' \)))
REF_CUDA_HDRS := $(wildcard $(sort $(shell bash -c 'set -o pipefail; grep -rhoE "kernels/cuda/[A-Za-z0-9_./-]+\.(h|cuh)" src/ kernels/cpu/ | LC_ALL=C sort -u; rc=$$?; [ "$$rc" -le 1 ] || exit "$$rc"')))
ifneq ($(.SHELLSTATUS),0)
$(error REF_CUDA_HDRS scan failed (rc=$(.SHELLSTATUS)))
endif
CPU_AVX2_DIR := build/obj/cpu/avx2
CPU_SCALAR_DIR := build/obj/cpu/scalar
CPU_AVX2_OBJS := $(patsubst kernels/cpu/%.c,$(CPU_AVX2_DIR)/%.o,$(CPU_KERNEL_SRCS))
CPU_SCALAR_OBJS := $(patsubst kernels/cpu/%.c,$(CPU_SCALAR_DIR)/%.o,$(CPU_KERNEL_SRCS))
CPU_AVX2_ISA_FLAGS := $(if $(filter x86_64,$(HOST_ARCH)),-mavx2 -mfma -mno-avx512f,)
CPU_SCALAR_ISA_FLAGS := $(if $(filter x86_64,$(HOST_ARCH)),-mno-avx2 -mno-avx512f,)
CPU_ISA_DEPS := $(CPU_SCALAR_OBJS:.o=.d) $(if $(filter x86_64,$(HOST_ARCH)),$(CPU_AVX2_OBJS:.o=.d),)

V_SRCS := $(shell find src -name '*.v' ! -name '*_test.v')
V_GPU_TEST_SRCS := $(sort $(shell find src -name '*_gpu_test.v' -o -name '*_gpu_integration_test.v'))
V_TEST_SRCS := $(sort $(shell find src -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v'))
V_TEST_JOBS ?= $(JOBS)
V_TEST_BATCH_SIZE ?= 16
V_TEST_MODULE_BATCH_SIZE ?= 32
V_TEST_FLAGS ?= -enable-globals
V_GPU_TEST_JOBS ?= $(JOBS)
CUDA_TEST_JOBS ?= $(JOBS)
CUDA_TEST_DIR := build/tests/$(ARCH_KEY)
CUDA_TEST_SRCS := $(sort $(shell find tests/cuda -name 'test_*.cu'))
CUDA_TEST_BINS := $(patsubst tests/cuda/%.cu,$(CUDA_TEST_DIR)/%,$(CUDA_TEST_SRCS))
CUDA_TEST_OBJS := $(patsubst tests/cuda/%.cu,$(CUDA_TEST_DIR)/%.o,$(CUDA_TEST_SRCS))
CUDA_TEST_DEPS := $(CUDA_TEST_OBJS:.o=.d)
.SECONDARY: $(CUDA_TEST_OBJS)
CUDA_DEPS := $(CUDA_OBJS:.o=.d) $(CUDA_HOST_CPP_OBJS:.o=.d) $(C_EXTRA_OBJS:.o=.d) $(CPU_ISA_DEPS)
ES_KERNEL_HDRS := $(wildcard kernels/include/es_kernels/*.h) $(wildcard kernels/include/es_kernels/detail/*.h)
V_PROD_OPT ?= -O1
_FORTIFY_CHECK := $(shell $(CC) -O2 -dM -E - </dev/null 2>/dev/null | grep -q '_FORTIFY_SOURCE' && echo C_HAS || echo C_ADD)
C_FORTIFY_FLAG := $(if $(filter C_ADD,$(_FORTIFY_CHECK)),-D_FORTIFY_SOURCE=2,)
# V 0.5.3 emits fprintf/printf prototypes that break under glibc <bits/stdio2.h> _FORTIFY_SOURCE macros.
HOST_HARDEN_CFLAGS := -fstack-protector-strong
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror=switch -Werror=return-type -Wframe-larger-than=32768 -fstack-protector-strong $(C_FORTIFY_FLAG) -Wsign-compare -Wshadow
CPU_ORACLE_FLAGS ?= -fno-fast-math -ffp-contract=off
CUDA_PARITY_FLAGS ?= -ftz=false
CUDA_ARCH_DEFS := $(if $(filter sm_87,$(CUDA_ARCH)),-DES_HAS_SM87=1,) $(if $(filter sm_89,$(CUDA_ARCH)),-DES_HAS_SM89=1,) $(if $(filter sm_120 sm_120a,$(CUDA_ARCH)),-DES_HAS_SM120=1,)
CUDA_PTXAS_FLAGS ?= --ptxas-options=--verbose,--warn-on-local-memory-usage
CUDA_EXTRA_FLAGS ?= -Xfatbin=-compress-all -Xfatbin=-compress-mode=size -Xcompiler -ffile-prefix-map=$(CURDIR)=.
OUT_BIN = bin/engine-synthesis
DEV_BIN = bin/engine-synthesis-dev
MODEL_DIR ?=

.PHONY: all build build-dev build-prod build-cpu build-cpu-isa build-cuda build-cuda-portable build-cuda-sm120a-only build-cuda-all build-orin-eg2 esctl ws-probe vision-fixtures verify-vision check-c check-scripts check-contracts verify-v verify-fast _verify-fast-run plan conformance clean test-v test-asan test-cuda-build test-cuda-build-single test-cuda-bundled test-cuda test-cuda-bench test-model-gpu test-cuda-bench-gate test-all verify-mtp bench-ws bench-remote-sm89 bench-parity

all: build

src/server/admin/admin_assets.v: web/admin.html web/admin.js $(shell find web/admin -type f | LC_ALL=C sort) tools/admin-ui/gen_assets.sh
	./tools/admin-ui/gen_assets.sh

V_CACHE_BASE := $(if $(filter 1,$(TMP_WRITABLE)),/tmp,$(if $(TMPDIR),$(TMPDIR),/tmp))
V_CACHE_DIR ?= $(V_CACHE_BASE)/es_vcache_$(USER_ID)
ENABLE_LTO ?= 0
V_PROD_INLINE_FLAG := $(if $(filter clang clang-23 aoc,$(notdir $(V_PROD_CC))),-mllvm -inline-threshold=75,)
V_PROD_WARN_FLAG := $(if $(filter clang clang-23 aoc,$(notdir $(V_PROD_CC))),-Wno-incompatible-pointer-types,)
V_PROD_ARCH_FLAG ?= $(if $(filter x86_64,$(HOST_ARCH)),-march=x86-64-v3 -mno-avx512f,)
LTO_FLAG := $(if $(filter 1,$(ENABLE_LTO)),-flto=auto,)
V_PROD_CHUNKS ?= 64
V_PROD_FLAGS ?= -cc $(V_PROD_CC) -no-prod-options -cflags "$(strip $(V_PROD_OPT) $(V_PROD_INLINE_FLAG) $(V_PROD_WARN_FLAG) $(V_PROD_ARCH_FLAG) $(HOST_HARDEN_CFLAGS) $(LTO_FLAG) $(CC_LLD_FLAG) $(HOST_HARDEN_LDFLAGS))"
V_DEV_FLAGS ?= -cc tcc

V_FLAGS_STAMP := build/.vflags
V_SRCS_LIST_SHA := build/.v_srcs.sha256
V_STAMP_VAL := $(shell printf '%s\n' '$(V_PROD_OPT)' '$(V_PROD_ARCH_FLAG)' '$(V_PROD_CC)' '$(HOST_HARDEN_CFLAGS)' '$(HOST_HARDEN_LDFLAGS)' '$(HOST_LD)' '$(ENABLE_LTO)' '$(V_PROD_CHUNKS)' '$(sort $(V_SRCS))' | sha256sum | awk '{print $$1}')
V_SRCS_SHA_VAL := $(shell printf '%s\n' $(sort $(V_SRCS)) | sha256sum | awk '{print $$1}')
_es_v_stamp_init := $(shell mkdir -p build; \
	upd() { f="$$1"; v="$$2"; printf '%s\n' "$$v" > "$$f.cand"; \
		if [ ! -f "$$f" ]; then mv -Tf "$$f.cand" "$$f" && touch -d @0 "$$f"; \
		elif ! cmp -s "$$f.cand" "$$f"; then mv -Tf "$$f.cand" "$$f"; \
		else rm -f "$$f.cand"; fi; }; \
	upd "$(V_FLAGS_STAMP)" "$(V_STAMP_VAL)"; \
	upd "$(V_SRCS_LIST_SHA)" "$(V_SRCS_SHA_VAL)")

bin/prod-pcc: tools/prod_pcc/*.v $(V_FLAGS_STAMP)
	@mkdir -p bin "$(V_CACHE_DIR)" $(if $(strip $(TMPDIR)),"$(TMPDIR)",) $(if $(strip $(CCACHE_TEMPDIR)),"$(CCACHE_TEMPDIR)",)
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT INT TERM; V3CACHE="$(V_CACHE_DIR)" $(V) -prod -cc $(V_PROD_CC) -no-prod-options -cflags "$(strip $(V_PROD_OPT) $(V_PROD_WARN_FLAG) $(V_PROD_ARCH_FLAG) $(HOST_HARDEN_CFLAGS) $(CC_LLD_FLAG) $(HOST_HARDEN_LDFLAGS))" -o "$$tmp" tools/prod_pcc && mv -Tf "$$tmp" $@

$(OUT_BIN): $(V_SRCS) $(ES_KERNEL_HDRS) $(CPU_KERNEL_SRCS) $(CPU_KERNEL_HDRS) v.mod $(SRC_C_HDRS) $(REF_CUDA_HDRS) $(V_FLAGS_STAMP) src/server/admin/admin_assets.v bin/prod-pcc | bin/libes_kernels.so
	@mkdir -p bin "$(V_CACHE_DIR)" "$(V_CACHE_DIR)/cproj_cache" $(if $(strip $(TMPDIR)),"$(TMPDIR)",) $(if $(strip $(CCACHE_TEMPDIR)),"$(CCACHE_TEMPDIR)",)
	@if [ -d "$(V_CACHE_DIR)" ]; then \
		find "$(V_CACHE_DIR)" -maxdepth 1 -type d -name 'cproj.*' -mmin +60 -exec rm -rf {} + 2>/dev/null || :; \
	fi; \
	if [ -d "$(V_CACHE_DIR)/cproj_cache" ]; then \
		find "$(V_CACHE_DIR)/cproj_cache" -mindepth 1 -maxdepth 1 -type d ! -name '.tmp.*' -printf '%T@ %p\n' 2>/dev/null | LC_ALL=C sort -rn | tail -n +9 | cut -d' ' -f2- | xargs -d '\n' -r rm -rf -- 2>/dev/null || :; \
	fi; \
	if [ -d "$(V_CACHE_DIR)/prod_pcc/units" ]; then \
		_pu_cnt=$$(find "$(V_CACHE_DIR)/prod_pcc/units" -maxdepth 1 -type f 2>/dev/null | wc -l); \
		if [ "$${_pu_cnt:-0}" -gt 3000 ]; then \
			find "$(V_CACHE_DIR)/prod_pcc/units" -maxdepth 1 -type f -printf '%T@ %p\n' 2>/dev/null | LC_ALL=C sort -rn | tail -n +2001 | cut -d' ' -f2- | xargs -d '\n' -r rm -f -- 2>/dev/null || :; \
		fi; \
	fi
	@tmp="$@.tmp.$$$$"; cproj=$$(mktemp -d "$(V_CACHE_DIR)/cproj.XXXXXX"); trap 'rm -rf "$$tmp" "$$cproj"' EXIT INT TERM; \
	abs_cproj=$$(readlink -f "$$cproj"); \
	{ \
		[ -f "$(V_FLAGS_STAMP)" ] && printf '%s\n' "$(V_FLAGS_STAMP)"; \
		[ -f v.mod ] && printf '%s\n' "v.mod"; \
		[ -f kernels/include/es_kernels.h ] && printf '%s\n' "kernels/include/es_kernels.h"; \
		find src -type f \( \( -name '*.v' ! -name '*_test.v' \) -o -name '*.c' -o -name '*.h' \) || exit 1; \
		[ -d kernels/include/es_kernels ] && { find kernels/include/es_kernels -type f -name '*.h' || exit 1; }; \
		[ -d kernels/cpu ] && { find kernels/cpu -maxdepth 1 -type f \( -name '*.c' -o -name '*.h' \) || exit 1; }; \
		[ -d web ] && { find web -type f || exit 1; }; \
		for rh in $(REF_CUDA_HDRS); do [ -f "$$rh" ] && printf '%s\n' "$$rh"; done; \
	} | LC_ALL=C sort -u > "$$cproj/.key.list" && \
	{ \
		$(V) version || exit 1; \
		cat "$(V_FLAGS_STAMP)" || exit 1; \
		printf '\n'; \
		xargs -r sha256sum < "$$cproj/.key.list" || exit 1; \
	} > "$$cproj/.key.in" && \
	cproj_key=$$(sha256sum "$$cproj/.key.in" | awk '{print $$1}') && \
	[ -n "$$cproj_key" ] && \
	rm -f "$$cproj/.key.list" "$$cproj/.key.in" && \
	cproj_cached="$(V_CACHE_DIR)/cproj_cache/$$cproj_key"; \
	if [ -s "$$cproj_cached/src.c" ] && [ -s "$$cproj_cached/build_command.txt" ] && [ -s "$$cproj_cached/cproj_dir.txt" ]; then \
		orig_dir=$$(cat "$$cproj_cached/cproj_dir.txt") && \
		[ -n "$$orig_dir" ] && \
		{ ln "$$cproj_cached/src.c" "$$cproj/src.c" 2>/dev/null || cp -f "$$cproj_cached/src.c" "$$cproj/src.c"; } && \
		awk -v old="$$orig_dir" -v new="$$abs_cproj" '{ while ((p = index($$0, old)) > 0) { $$0 = substr($$0, 1, p - 1) new substr($$0, p + length(old)) } print }' "$$cproj_cached/build_command.txt" > "$$cproj/build_command.txt" && \
		echo "[cproj-cache] hit key=$$cproj_key"; \
	else \
		V3_PARALLEL_MONOMORPHIZE=1 V3CACHE="$(V_CACHE_DIR)" $(V) -path "src:tools:@vlib:@vmodules" -d cuda -prod $(V_PROD_FLAGS) -generate-c-project "$$cproj" src && \
		[ -s "$$cproj/src.c" ] && [ -s "$$cproj/build_command.txt" ] && \
		cproj_tmp="$(V_CACHE_DIR)/cproj_cache/.tmp.$$cproj_key.$$$$" && \
		mkdir -p "$$cproj_tmp" && \
		if cp -f "$$cproj/src.c" "$$cproj_tmp/src.c" && cp -f "$$cproj/build_command.txt" "$$cproj_tmp/build_command.txt" && printf '%s\n' "$$abs_cproj" > "$$cproj_tmp/cproj_dir.txt"; then \
			mv -T "$$cproj_tmp" "$$cproj_cached" 2>/dev/null || rm -rf "$$cproj_tmp"; \
		else \
			rm -rf "$$cproj_tmp"; exit 1; \
		fi; \
	fi && \
	pcc_jobs="$(JOBS)"; \
	if [ -n "$${ESV_PCC_GATE_FIFO:-}" ] && [ -p "$$ESV_PCC_GATE_FIFO" ]; then \
		_gate_sig=$$(bash -c 'if read -t 2 -r s < "$$1"; then printf "%s" "$$s"; else printf "timeout"; fi' _ "$$ESV_PCC_GATE_FIFO" || printf "fail"); \
		if [ "$$_gate_sig" = "ok" ]; then pcc_jobs="$${ESV_PCC_FULL_JOBS:-$(JOBS)}"; \
		elif [ "$$_gate_sig" != "timeout" ]; then exit 1; fi; \
	elif [ -n "$${ESV_FV_WORK_TMP:-}" ] && [ -f "$${ESV_FV_WORK_TMP}/lanes_recorded" ] && [ -f "$${ESV_FV_WORK_TMP}/lane_slots" ]; then \
		pcc_jobs=$$(bash -c 'w="$$1"; my="$$2"; base="$$3"; maxt="$$4"; ao=0; while read -r lp ls; do case "$$lp" in ""|*[!0-9]*) continue;; esac; case "$$ls" in ""|*[!0-9]*) continue;; esac; [ "$$lp" = "$$my" ] && continue; kill -0 "$$lp" 2>/dev/null && ao=$$((ao + ls)); done < "$$w/lane_slots"; av=$$((maxt - ao)); [ "$$av" -lt "$$base" ] && av="$$base"; [ "$$av" -gt "$$maxt" ] && av="$$maxt"; [ "$$av" -lt 1 ] && av=1; printf "%s" "$$av"' _ "$$ESV_FV_WORK_TMP" "$${ESV_FV_LANE_PID:-0}" "$(JOBS)" "$${ESV_FV_MAX_TOTAL:-$(JOBS)}"); \
	fi; \
	ESV_MAX_TOTAL_JOBS="$$pcc_jobs" ./bin/prod-pcc --cproj "$$cproj" --out "$$tmp" --cache-dir "$(V_CACHE_DIR)/prod_pcc" --jobs "$$pcc_jobs" --chunks "$(V_PROD_CHUNKS)" $(if $(CCACHE),--ccache "$(CCACHE)",) --timings && \
	mv -f "$$tmp" $@

$(DEV_BIN): $(V_SRCS) $(ES_KERNEL_HDRS) $(CPU_KERNEL_SRCS) $(CPU_KERNEL_HDRS) v.mod $(SRC_C_HDRS) $(REF_CUDA_HDRS) $(V_FLAGS_STAMP) src/server/admin/admin_assets.v | bin/libes_kernels.so
	@mkdir -p bin "$(V_CACHE_DIR)/dev"
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; V3CACHE="$(V_CACHE_DIR)/dev" $(V) -path "src:tools:@vlib:@vmodules" -d cuda $(V_DEV_FLAGS) -o "$$tmp" src && mv -f "$$tmp" $@

build-prod: build

build-dev:
	@bash -euo pipefail -c ' \
		source scripts/lib/verify_cov/cpu_budget.sh; \
		total_cap="$$(esv_max_cpu_jobs)"; \
		req_jobs="$(JOBS)"; \
		if [[ "$$req_jobs" =~ ^[0-9]+$$ ]] && (( req_jobs >= 1 && req_jobs < total_cap )); then total_cap="$$req_jobs"; fi; \
		max_par=4; if (( total_cap < max_par )); then max_par="$$total_cap"; fi; \
		tmpd=$$(mktemp -d "$${TMPDIR:-/tmp}/es_build_dev_gate.XXXXXX"); \
		pids=(); active=0; \
		cleanup() { \
			for p in "$${pids[@]:-}"; do \
				if [ -n "$$p" ] && kill -0 "$$p" 2>/dev/null; then \
					kill -TERM "$$p" 2>/dev/null || :; \
				fi; \
			done; \
			rm -rf "$$tmpd"; \
		}; \
		trap cleanup EXIT; \
		run_job() { \
			local idx="$$1" name="$$2"; \
			shift 2; \
			while [ "$$active" -ge "$$max_par" ]; do \
				wait -n 2>/dev/null || :; \
				active=$$((active - 1)); \
			done; \
			printf "%s\n" "$$name" >"$$tmpd/$$idx.name"; \
			mkdir -p "$(V_CACHE_DIR)/dev_job_$$idx"; \
			( \
				set +e; \
				child_pid=""; \
				trap '\''if [ -n "$$child_pid" ]; then kill -TERM "$$child_pid" 2>/dev/null || :; fi'\'' TERM INT; \
				ESV_MAX_TOTAL_JOBS=1 V3CACHE="$(V_CACHE_DIR)/dev_job_$$idx" timeout -k 5 30 "$$@" >"$$tmpd/$$idx.out" 2>"$$tmpd/$$idx.err" & \
				child_pid=$$!; \
				wait "$$child_pid"; \
				rc=$$?; \
				printf "%d\n" "$$rc" >"$$tmpd/$$idx.rc"; \
				exit "$$rc" \
			) & \
			pids[$$idx]=$$!; \
			active=$$((active + 1)); \
		}; \
		run_job 0 "check_compliance.sh --static-only" ./scripts/check_compliance.sh --static-only; \
		run_job 1 "check_full_coverage_gate.sh" ./scripts/check_full_coverage_gate.sh; \
		run_job 2 "check_kernel_spills.sh" ./scripts/check_kernel_spills.sh "$$3"; \
		run_job 3 "$$1" env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL $$2 -j1 "JOBS=1" "$$1"; \
		remaining="$$active"; \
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
						kill -TERM "$${pids[$$i]}" 2>/dev/null || :; \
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

_BUILD_MAKE_BIN := $(MAKE)
build:
	@bash -euo pipefail -c ' \
		source scripts/lib/verify_cov/cpu_budget.sh; \
		total_cap="$$(esv_max_cpu_jobs)"; \
		req_jobs="$(JOBS)"; \
		if [[ "$$req_jobs" =~ ^[0-9]+$$ ]] && (( req_jobs >= 1 && req_jobs < total_cap )); then total_cap="$$req_jobs"; fi; \
		if (( total_cap >= 6 )); then comp_j=2; cov_j=1; bin_j=$$((total_cap - 3)); \
		elif (( total_cap >= 3 )); then comp_j=1; cov_j=1; bin_j=$$((total_cap - 2)); \
		else comp_j=1; cov_j=1; bin_j=1; fi; \
		max_par=3; if (( total_cap < max_par )); then max_par="$$total_cap"; fi; \
		tmpd=$$(mktemp -d "$${TMPDIR:-/tmp}/es_build_gate.XXXXXX"); \
		mkfifo "$$tmpd/gates.fifo"; \
		exec 3<>"$$tmpd/gates.fifo"; \
		pids=(); \
		gates_left=2; \
		gate_signaled=0; \
		failed=0; \
		signal_gate() { \
			if [ "$${gate_signaled:-0}" -eq 0 ]; then \
				printf "%s\n" "$$1" >&3 2>/dev/null || :; \
				gate_signaled=1; \
			fi; \
		}; \
		handle_done() { \
			local dpid="$${1:-}" wrc="$${2:-1}"; \
			if [ "$$wrc" -ne 0 ]; then \
				if [ "$$failed" -eq 0 ]; then \
					failed=1; \
					signal_gate "fail"; \
					for i in 0 1 2; do \
						if [ -n "$${pids[$$i]:-}" ] && kill -0 "$${pids[$$i]}" 2>/dev/null; then \
							kill -TERM "$${pids[$$i]}" 2>/dev/null || :; \
						fi; \
					done; \
				fi; \
			elif [ "$$dpid" = "$${pids[0]:-}" ] || [ "$$dpid" = "$${pids[1]:-}" ]; then \
				gates_left=$$((gates_left - 1)); \
				if [ "$$gates_left" -eq 0 ]; then \
					signal_gate "ok"; \
				fi; \
			fi; \
		}; \
		cleanup() { \
			signal_gate "fail"; \
			exec 3>&- 2>/dev/null || :; \
			for p in "$${pids[@]:-}"; do \
				if [ -n "$$p" ] && kill -0 "$$p" 2>/dev/null; then \
					kill -TERM "$$p" 2>/dev/null || :; \
				fi; \
			done; \
			rm -rf "$$tmpd"; \
		}; \
		trap cleanup EXIT; \
		active=0; \
		run_job() { \
			local idx="$$1" name="$$2" jcap="$$3"; \
			shift 3; \
			while (( active >= max_par )); do \
				local done_pid=""; \
				set +e; wait -n -p done_pid; local wrc=$$?; set -e; \
				active=$$((active - 1)); \
				handle_done "$${done_pid:-}" "$$wrc"; \
			done; \
			printf "%s\n" "$$name" >"$$tmpd/$$idx.name"; \
			mkdir -p "$(V_CACHE_DIR)/job_$$idx"; \
			( \
				set +e; \
				child_pid=""; \
				trap '\''if [ -n "$$child_pid" ]; then kill -TERM "$$child_pid" 2>/dev/null || :; fi'\'' TERM INT; \
				V3CACHE="$(V_CACHE_DIR)/job_$$idx" ESV_MAX_TOTAL_JOBS="$$jcap" ESV_COV_JOBS="$$jcap" timeout -k 5 30 "$$@" 3>&- >"$$tmpd/$$idx.out" 2>"$$tmpd/$$idx.err" & \
				child_pid=$$!; \
				wait "$$child_pid"; \
				rc=$$?; \
				printf "%d\n" "$$rc" >"$$tmpd/$$idx.rc"; \
				exit "$$rc" \
			) & \
			pids[$$idx]=$$!; \
			active=$$((active + 1)); \
		}; \
		run_job 0 "check_compliance.sh" "$$comp_j" ./scripts/check_compliance.sh; \
		run_job 1 "check_full_coverage_gate.sh" "$$cov_j" ./scripts/check_full_coverage_gate.sh; \
		run_job 2 "$$1" "$$bin_j" env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL ESV_PCC_GATE_FIFO="$$tmpd/gates.fifo" ESV_PCC_FULL_JOBS="$$total_cap" $$2 -j"$$bin_j" "JOBS=$$bin_j" "$$1"; \
		remaining="$$active"; \
		while [ "$$remaining" -gt 0 ]; do \
			done_pid=""; \
			set +e; \
			wait -n -p done_pid; \
			wrc=$$?; \
			set -e; \
			remaining=$$((remaining - 1)); \
			handle_done "$${done_pid:-}" "$$wrc"; \
		done; \
		exec 3>&- 2>/dev/null || :; \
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
	' _ "$(OUT_BIN)" "$(_BUILD_MAKE_BIN)"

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

tools/image_coherence_check: tools/image_coherence_check_src/main.v tools/image_coherence_check_src/fixtures.v
	$(V) -cc gcc -O2 -o tools/image_coherence_check.tmp tools/image_coherence_check_src
	mv -f tools/image_coherence_check.tmp tools/image_coherence_check

tools/arms_grade: tools/arms_grade_src/main.v tools/arms_grade_src/helpers.v
	$(V) -cc gcc -O2 -o tools/arms_grade.tmp tools/arms_grade_src
	mv -f tools/arms_grade.tmp tools/arms_grade

verify-vision: vision-fixtures
	./scripts/bench/validate_vision.sh

build-cpu: $(V_SRCS) $(ES_KERNEL_HDRS) src/server/admin/admin_assets.v
	@mkdir -p bin
	$(V) -path "src:tools:@vlib:@vmodules" -prod -o $(OUT_BIN)-cpu src
	@if command -v readelf >/dev/null 2>&1; then \
		bad=$$(readelf -d $(OUT_BIN)-cpu | awk '/NEEDED.*(libcuda|libcudart|libcublas)/{print}'); \
		if [ -n "$$bad" ]; then \
			echo "FAIL [cpu-zero-cuda]: $(OUT_BIN)-cpu unexpectedly links CUDA libs: $$bad" >&2; \
			exit 1; \
		fi; \
	fi

# Opt-in ASan/UBSan host C oracle check (A2-B29): header syntax + real C11 driver + 1-byte overrun sabotage.
test-asan:
	@set -eu; \
	for h in kernels/include/es_kernels/*.h kernels/include/es_kernels/detail/*.h; do \
		[ -f "$$h" ] || continue; \
		$(CC) -std=c11 -O1 -g -fno-omit-frame-pointer $(CPU_ORACLE_FLAGS) -fsanitize=address,undefined -I kernels/include -fsyntax-only "$$h" || exit 1; \
	done; \
	tmp=$$(mktemp -d /tmp/es_asan_XXXXXX); trap 'rm -rf "$$tmp"' EXIT INT TERM; \
	printf '%s\n' \
		'#include "es_cpu_kernels.h"' \
		'#include "es_image_ops_cpu.h"' \
		'#include "es_preproc_kernels.h"' \
		'#include <math.h>' \
		'#include <stdint.h>' \
		'#include <stdio.h>' \
		'#include <stdlib.h>' \
		'#include <string.h>' \
		'static void* xmalloc(size_t n) {' \
		'    void* p = malloc(n > 0 ? n : 1);' \
		'    if (!p) { fprintf(stderr, "xmalloc failed\n"); exit(2); }' \
		'    return p;' \
		'}' \
		'static void check_cpu_kernels(void) {' \
		'    const int32_t out_dims[4] = {0, 1, 7, 257};' \
		'    const int32_t in_dims[4] = {0, 1, 13, 33};' \
		'    for (int i = 0; i < 4; ++i) {' \
		'        int32_t od = out_dims[i], id = in_dims[i];' \
		'        size_t wn = (size_t)(od > 0 ? od : 1) * (size_t)(id > 0 ? id : 1);' \
		'        uint16_t* w = (uint16_t*)xmalloc(wn * sizeof(uint16_t));' \
		'        float* x = (float*)xmalloc((size_t)(id > 0 ? id : 1) * sizeof(float));' \
		'        float* o = (float*)xmalloc((size_t)(od > 0 ? od : 1) * sizeof(float));' \
		'        for (size_t j = 0; j < wn; ++j) w[j] = 0x3C00u;' \
		'        for (int32_t j = 0; j < (id > 0 ? id : 1); ++j) x[j] = (float)(j % 7) * 0.25f - 0.5f;' \
		'        memset(o, 0, (size_t)(od > 0 ? od : 1) * sizeof(float));' \
		'        es_cpu_bf16_gemv(w, x, o, od, id);' \
		'        int32_t idx = es_cpu_bf16_argmax(w, x, od, id);' \
		'        if (od > 0 && id > 0 && (idx < 0 || idx >= od || !isfinite(o[0]))) exit(1);' \
		'        free(w); free(x); free(o);' \
		'    }' \
		'    const float xs[7] = {-1.0f, 0.0f, 1e-6f, 0.25f, 1.0f, 13.7f, 1e6f};' \
		'    for (int i = 0; i < 7; ++i) {' \
		'        float y = es_cpu_fast_invsqrt_f32(xs[i]);' \
		'        if (xs[i] <= 0.0f ? (y != 0.0f) : (!isfinite(y) || y <= 0.0f)) exit(1);' \
		'    }' \
		'    if (!isnan(es_cpu_fast_invsqrt_f32(NAN))) exit(1);' \
		'    if (es_cpu_fast_invsqrt_f32(INFINITY) != 0.0f) exit(1);' \
		'    float y_sub = es_cpu_fast_invsqrt_f32(1e-40f);' \
		'    if (!isfinite(y_sub) || y_sub <= 0.0f) exit(1);' \
		'}' \
		'static void check_image_ops(void) {' \
		'    const int32_t ws[5] = {0, 1, 7, 13, 33};' \
		'    const int32_t hs[5] = {0, 1, 5, 11, 3};' \
		'    float p24[24] = {0};' \
		'    float p12[12] = {0.2f, 0.5f, 0.4f, 0.5f, 3.0f, 0.5f, 0.5f, 0.2f, 0.0f, 0.8f, 0.3f, 0.6f};' \
		'    float p8[8] = {1.0f, 10.0f, 20.0f, 0.2f, 0.1f, 0.0f, 0.0f, 0.0f};' \
		'    float inv_h[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};' \
		'    float stroke[7] = {0, 1.0f, 1.0f, 0.5f, -0.5f, 3.0f, 0.8f};' \
		'    float pts[4] = {0.0f, 0.0f, 2.0f, 1.0f};' \
		'    uint8_t lut[768];' \
		'    for (int i = 0; i < 768; ++i) lut[i] = (uint8_t)(i & 255);' \
		'    for (int i = 0; i < 5; ++i) {' \
		'        int32_t w = ws[i], h = hs[i];' \
		'        size_t npix = (w > 0 && h > 0) ? (size_t)w * (size_t)h : 1u;' \
		'        uint8_t* src = (uint8_t*)xmalloc(npix * 4u);' \
		'        uint8_t* dst = (uint8_t*)xmalloc(npix * 4u);' \
		'        uint8_t* ma = (uint8_t*)xmalloc(npix);' \
		'        uint8_t* mb = (uint8_t*)xmalloc(npix);' \
		'        uint8_t* dm = (uint8_t*)xmalloc(npix);' \
		'        for (size_t k = 0; k < npix * 4u; ++k) src[k] = (uint8_t)((k * 37u + 13u) & 255u);' \
		'        for (size_t k = 0; k < npix; ++k) { ma[k] = (uint8_t)(k * 17u); mb[k] = (uint8_t)(255u - (k * 11u)); }' \
		'        int32_t zero_dim = (w == 0 || h == 0);' \
		'        if (zero_dim ? (es_img_tone_rgba_u8(src, dst, ma, w, h, p24, lut) == 0) : (es_img_tone_rgba_u8(src, dst, ma, w, h, p24, lut) != 0)) exit(1);' \
		'        for (int m = 0; m <= 3; ++m) {' \
		'            int32_t r = es_img_blur_sharpen_rgba_u8(src, dst, ma, w, h, m, 1.5f, 0.8f, 0.1f, 30.0f);' \
		'            if (zero_dim ? (r == 0) : (r != 0)) exit(1);' \
		'        }' \
		'        if (!zero_dim && es_img_blur_sharpen_rgba_u8(dst, dst, NULL, w, h, 0, 1.0f, 0.5f, 0.1f, 0.0f) != 0) exit(1);' \
		'        for (int m = 0; m <= 6; ++m) {' \
		'            int32_t r = es_img_fx_rgba_u8(src, dst, ma, w, h, m, p12, lut);' \
		'            if (zero_dim ? (r == 0) : (r != 0)) exit(1);' \
		'        }' \
		'        if (zero_dim != (es_img_warp_rgba_u8(src, dst, w, h, 0, inv_h, NULL, 0) != 0)) exit(1);' \
		'        if (zero_dim != (es_img_warp_rgba_u8(src, dst, w, h, 1, NULL, stroke, 1) != 0)) exit(1);' \
		'        for (int m = 0; m <= 8; ++m) {' \
		'            int32_t r = es_img_select_morph_u8(src, ma, mb, dm, w, h, m, p8);' \
		'            if (zero_dim ? (r == 0) : (r != 0)) exit(1);' \
		'        }' \
		'        for (int m = 0; m <= 7; ++m) {' \
		'            int32_t r = es_img_retouch_rgba_u8(src, dst, ma, w, h, m, p12, pts, 2);' \
		'            if (zero_dim ? (r == 0) : (r != 0)) exit(1);' \
		'        }' \
		'        free(src); free(dst); free(ma); free(mb); free(dm);' \
		'    }' \
		'}' \
		'static void check_preproc(void) {' \
		'    float x0[1] = {0};' \
		'    if (es_preproc_linear_f32(x0, 0, 1, x0, NULL, 1, x0) == 0) exit(1);' \
		'    if (es_preproc_conv2d_nchw_f32(x0, 0, 1, 1, x0, NULL, 1, 1, 1, 1, 0, 1, x0) == 0) exit(1);' \
		'    if (es_preproc_conv_transpose2d_nchw_f32(x0, 0, 1, 1, x0, NULL, 1, 1, 1, 1, 0, x0) == 0) exit(1);' \
		'    if (es_preproc_mhsa_f32(x0, 1, x0, 1, x0, 1, 0, 1, 1, 1, x0) == 0) exit(1);' \
		'    if (es_preproc_im2col_nhwc_f32(x0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, x0) == 0) exit(1);' \
		'    if (es_preproc_transpose_add_bias_f32(x0, 0, 1, NULL, 0, 1, x0) == 0) exit(1);' \
		'    if (es_preproc_col2im_nhwc_f32(x0, 0, 1, 1, 1, 1, 1, 1, 1, 0, NULL, x0) == 0) exit(1);' \
		'    const int32_t dims[3][3] = {{1, 1, 1}, {7, 5, 3}, {13, 11, 7}};' \
		'    for (int i = 0; i < 3; ++i) {' \
		'        int32_t r = dims[i][0], id = dims[i][1], od = dims[i][2];' \
		'        float* lx = (float*)xmalloc((size_t)r * id * sizeof(float));' \
		'        float* lw = (float*)xmalloc((size_t)od * id * sizeof(float));' \
		'        float* lb = (float*)xmalloc((size_t)od * sizeof(float));' \
		'        float* lo = (float*)xmalloc((size_t)r * od * sizeof(float));' \
		'        for (int32_t k = 0; k < r * id; ++k) lx[k] = 0.1f * (float)(k % 5);' \
		'        for (int32_t k = 0; k < od * id; ++k) lw[k] = 0.05f * (float)(k % 7);' \
		'        for (int32_t k = 0; k < od; ++k) lb[k] = 0.01f * (float)k;' \
		'        if (es_preproc_linear_f32(lx, r, id, lw, lb, od, lo) != 0) exit(1);' \
		'        if (es_preproc_linear_f32(lx, r, id, lw, NULL, od, lo) != 0) exit(1);' \
		'        free(lx); free(lw); free(lb); free(lo);' \
		'    }' \
		'    int32_t c_in = 4, h = 5, w = 7, c_out = 6, kh = 3, kw = 3, groups = 2;' \
		'    float* cx = (float*)xmalloc((size_t)c_in * h * w * sizeof(float));' \
		'    float* cw = (float*)xmalloc((size_t)c_out * (c_in / groups) * kh * kw * sizeof(float));' \
		'    float* cb = (float*)xmalloc((size_t)c_out * sizeof(float));' \
		'    float* co = (float*)xmalloc((size_t)c_out * h * w * sizeof(float));' \
		'    for (int32_t k = 0; k < c_in * h * w; ++k) cx[k] = (float)(k % 9) * 0.1f;' \
		'    for (int32_t k = 0; k < c_out * (c_in / groups) * kh * kw; ++k) cw[k] = 0.05f;' \
		'    for (int32_t k = 0; k < c_out; ++k) cb[k] = 0.02f;' \
		'    if (es_preproc_conv2d_nchw_f32(cx, c_in, h, w, cw, cb, c_out, kh, kw, 1, 1, groups, co) != 0) exit(1);' \
		'    float* dw_w = (float*)xmalloc((size_t)c_in * kh * kw * sizeof(float));' \
		'    float* dw_o = (float*)xmalloc((size_t)c_in * h * w * sizeof(float));' \
		'    for (int32_t k = 0; k < c_in * kh * kw; ++k) dw_w[k] = 0.1f;' \
		'    if (es_preproc_conv2d_nchw_f32(cx, c_in, h, w, dw_w, NULL, c_in, kh, kw, 1, 1, c_in, dw_o) != 0) exit(1);' \
		'    int32_t oh = (h - 1) * 2 - 2 + 3, ow = (w - 1) * 2 - 2 + 3;' \
		'    float* tw = (float*)xmalloc((size_t)c_in * 2 * 3 * 3 * sizeof(float));' \
		'    float* to = (float*)xmalloc((size_t)2 * oh * ow * sizeof(float));' \
		'    float tb[2] = {0.1f, -0.1f};' \
		'    for (int32_t k = 0; k < c_in * 2 * 9; ++k) tw[k] = 0.05f;' \
		'    if (es_preproc_conv_transpose2d_nchw_f32(cx, c_in, h, w, tw, tb, 2, 3, 3, 2, 1, to) != 0) exit(1);' \
		'    float* col_t = (float*)xmalloc((size_t)5 * (c_in / groups) * 9 * sizeof(float));' \
		'    if (es_preproc_im2col_nhwc_f32(cx, c_in / groups, h, w, h, w, 3, 3, 1, 1, 3, 5, col_t) != 0) exit(1);' \
		'    float* yt = (float*)xmalloc((size_t)5 * 3 * sizeof(float));' \
		'    float* yg = (float*)xmalloc((size_t)3 * 11 * sizeof(float));' \
		'    for (int32_t k = 0; k < 15; ++k) yt[k] = 0.25f;' \
		'    if (es_preproc_transpose_add_bias_f32(yt, 5, 3, cb, 3, 11, yg) != 0) exit(1);' \
		'    float* c2i = (float*)xmalloc((size_t)h * w * 2 * 9 * sizeof(float));' \
		'    for (int32_t k = 0; k < h * w * 18; ++k) c2i[k] = 0.05f;' \
		'    if (es_preproc_col2im_nhwc_f32(c2i, h, w, 2, oh, ow, 3, 3, 2, 1, tb, to) != 0) exit(1);' \
		'    float* qkv = (float*)xmalloc((size_t)5 * 12 * sizeof(float));' \
		'    float* mo = (float*)xmalloc((size_t)3 * 12 * sizeof(float));' \
		'    for (int32_t k = 0; k < 60; ++k) qkv[k] = 0.1f * (float)(k % 7);' \
		'    if (es_preproc_mhsa_f32(qkv, 12, qkv, 12, qkv, 12, 3, 5, 12, 3, mo) != 0) exit(1);' \
		'    free(cx); free(cw); free(cb); free(co); free(dw_w); free(dw_o);' \
		'    free(tw); free(to); free(col_t); free(yt); free(yg); free(c2i); free(qkv); free(mo);' \
		'}' \
		'int main(void) {' \
		'    check_cpu_kernels(); check_image_ops(); check_preproc();' \
		'    printf("[test-asan] driver OK\n");' \
		'    return 0;' \
		'}' \
		> "$$tmp/driver.c"; \
	printf '%s\n' \
		'#include <stdint.h>' \
		'#include <stdlib.h>' \
		'int main(void) {' \
		'    volatile size_t idx = 7;' \
		'    volatile uint8_t* p = (volatile uint8_t*)malloc(7);' \
		'    if (!p) return 2;' \
		'    p[idx] = 0x5Au;' \
		'    free((void*)p);' \
		'    return 0;' \
		'}' \
		> "$$tmp/sabotage.c"; \
	asan_flags="-std=c11 -O1 -g -fno-omit-frame-pointer $(CPU_ORACLE_FLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all"; \
	nice_pfx=""; if command -v nice >/dev/null 2>&1; then nice_pfx="nice -n 15"; fi; \
	if command -v ionice >/dev/null 2>&1; then nice_pfx="$$nice_pfx ionice -c 3"; fi; \
	$$nice_pfx $(CC) $$asan_flags -I kernels/include -I kernels/cpu \
		"$$tmp/driver.c" kernels/cpu/es_cpu_kernels.c kernels/cpu/es_image_ops_cpu.c kernels/cpu/es_preproc_kernels.c \
		-lm -lpthread -o "$$tmp/driver"; \
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 "$$tmp/driver"; \
	if [ -n "$(CPU_AVX2_ISA_FLAGS)" ] && [ -r /proc/cpuinfo ] && grep -qm1 -E '\bavx2\b' /proc/cpuinfo && grep -qm1 -E '\bfma\b' /proc/cpuinfo; then \
		$$nice_pfx $(CC) $$asan_flags $(CPU_AVX2_ISA_FLAGS) -I kernels/include -I kernels/cpu \
			"$$tmp/driver.c" kernels/cpu/es_cpu_kernels.c kernels/cpu/es_image_ops_cpu.c kernels/cpu/es_preproc_kernels.c \
			-lm -lpthread -o "$$tmp/driver_avx2"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 "$$tmp/driver_avx2"; \
	fi; \
	$$nice_pfx $(CC) -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address "$$tmp/sabotage.c" -o "$$tmp/sabotage"; \
	sab_rc=0; \
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:abort_on_error=0 "$$tmp/sabotage" >"$$tmp/sab.log" 2>&1 || sab_rc=$$?; \
	if [ "$$sab_rc" -eq 0 ] || ! grep -q "heap-buffer-overflow" "$$tmp/sab.log"; then \
		echo "[test-asan] FAIL: 1-byte overrun sabotage did not trigger ASan heap-buffer-overflow (rc=$$sab_rc)" >&2; \
		cat "$$tmp/sab.log" >&2; \
		exit 1; \
	fi; \
	echo "[test-asan] PASS: ASan/UBSan headers + real C11 driver (0/1/odd/non-aligned dims) + 1-byte overrun sabotage aborted (rc=$$sab_rc)"

# Exported ABI-only stub shared library for minimal relink testing (A2-B11).
bin/libes_kernels_stub.so: $(ARCH_SO)
	@mkdir -p bin build/stub
	@tmp="build/stub/es_stub.c"; tmp_so="$@.tmp.$$$$"; trap 'rm -f "$$tmp" "$$tmp_so"' EXIT; \
	printf '/* auto-generated ABI stub */\n' > "$$tmp"; \
	nm -D --defined-only --without-symbol-versions $< | awk '$$2=="T" && $$3 ~ /^es_/{printf "void %s(void) {}\n", $$3}' | sort -u >> "$$tmp"; \
	$(CC) -std=c11 -O0 -shared -fPIC $(CC_LLD_FLAG) $(HOST_HARDEN_LDFLAGS) -Wl,-soname,libes_kernels.so "$$tmp" -o "$$tmp_so" && mv -Tf "$$tmp_so" $@

build-cuda-all:
	$(MAKE) build/lib/sm_87_sm_89_sm_120/libes_kernels.so CUDA_ARCH="sm_87 sm_89 sm_120"

build-orin-eg2:
	$(MAKE) build/lib/sm_87_eg2/libes_kernels.so ORIN_EMBED_ONLY=1 CUDA_ARCH=sm_87

CUDA_HOST_CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Werror=return-type -Wframe-larger-than=32768 -fstack-protector-strong $(C_FORTIFY_FLAG) -Wsign-compare -Wshadow -fPIC -pipe
CUDA_FLAGS_STAMP := $(OBJ_DIR)/.cudaflags
C_FLAGS_STAMP := $(OBJ_DIR)/.cflags
CXX_FLAGS_STAMP := $(OBJ_DIR)/.cxxflags
LD_FLAGS_STAMP := $(OBJ_DIR)/.ldflags
CPU_AVX2_FLAGS_STAMP := $(CPU_AVX2_DIR)/.cflags
CPU_SCALAR_FLAGS_STAMP := $(CPU_SCALAR_DIR)/.cflags
CUDA_STAMP_VAL := $(NVCC) -O3 -std=c++20 -Xcompiler -fPIC,-pipe $(CUDA_ARCH_DEFS) $(CUDA_DEBUG_STRIP_FLAG) $(CUDA_EXTRA_FLAGS) $(CUDA_PTXAS_FLAGS) $(CUDA_GENCODE) -I kernels/include -I kernels/cuda
C_STAMP_VAL := $(CC) $(CFLAGS) -fPIC -I kernels/include -I kernels/cuda
CXX_STAMP_VAL := $(CXX) $(CUDA_HOST_CXXFLAGS) -I kernels/include -I kernels/cuda -I $(CUDA_INC_DIR)
LD_STAMP_VAL := $(NVCC) --shared -Xcompiler -fPIC $(LLD_FLAG) $(NVCC_HARDEN_LDFLAGS) $(CUDA_GENCODE) -lcublas
CPU_AVX2_STAMP_VAL := $(CC) $(CFLAGS) -fPIC $(CPU_AVX2_ISA_FLAGS) -I kernels/include -I kernels/cpu
CPU_SCALAR_STAMP_VAL := $(CC) $(CFLAGS) -fPIC $(CPU_SCALAR_ISA_FLAGS) -I kernels/include -I kernels/cpu
_es_stamp_init := $(shell mkdir -p "$(OBJ_DIR)" "$(CPU_AVX2_DIR)" "$(CPU_SCALAR_DIR)"; \
	upd() { f="$$1"; v="$$2"; printf '%s\n' "$$v" > "$$f.cand"; \
		if [ ! -f "$$f" ]; then mv -Tf "$$f.cand" "$$f" && touch -d @0 "$$f"; \
		elif ! cmp -s "$$f.cand" "$$f"; then mv -Tf "$$f.cand" "$$f"; \
		else rm -f "$$f.cand"; fi; }; \
	upd "$(CUDA_FLAGS_STAMP)" "$(CUDA_STAMP_VAL)"; \
	upd "$(C_FLAGS_STAMP)" "$(C_STAMP_VAL)"; \
	upd "$(CXX_FLAGS_STAMP)" "$(CXX_STAMP_VAL)"; \
	upd "$(LD_FLAGS_STAMP)" "$(LD_STAMP_VAL)"; \
	upd "$(CPU_AVX2_FLAGS_STAMP)" "$(CPU_AVX2_STAMP_VAL)"; \
	upd "$(CPU_SCALAR_FLAGS_STAMP)" "$(CPU_SCALAR_STAMP_VAL)")

# ccache 4.9.1 + nvcc 13.5 serves stale host objects on edits inside #ifndef __CUDA_ARCH__;
# invoke nvcc directly here (ccache remains active for host C/C++ rules).
$(OBJ_DIR)/%.o: kernels/cuda/%.cu $(CUDA_FLAGS_STAMP)
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	@objtmp="$@.tmp.$$$$"; dtmp="$(@:.o=.d).tmp.$$$$"; ptxtmp="$(@:.o=.ptxas).tmp.$$$$"; wtmp="$(@:.o=.compile_ms).tmp.$$$$"; trap 'rm -f "$$objtmp" "$$dtmp" "$$ptxtmp" "$$wtmp"' EXIT; \
	t0=$$(date +%s%3N); \
	rc=0; $(NVCC) -O3 -std=c++20 --threads $(NVCC_THREADS) -Xcompiler -fPIC,-pipe $(CUDA_ARCH_DEFS) $(CUDA_DEBUG_STRIP_FLAG) $(CUDA_EXTRA_FLAGS) $(CUDA_PTXAS_FLAGS) $(CUDA_GENCODE) -I kernels/include -I kernels/cuda -MD -MP -MF "$$dtmp" -MT $@ -c $< -o "$$objtmp" > "$$ptxtmp" 2>&1 || rc=$$?; \
	t1=$$(date +%s%3N); \
	cat "$$ptxtmp"; \
	if [ "$$rc" -eq 0 ]; then \
		mv -Tf "$$objtmp" "$@" && \
		mv -Tf "$$dtmp" "$(@:.o=.d)" && \
		mv -Tf "$$ptxtmp" "$(@:.o=.ptxas)" && \
		printf '%s\t%d\n' "$<" "$$((t1 - t0))" > "$$wtmp" && mv -Tf "$$wtmp" "$(@:.o=.compile_ms)" || rc=$$?; \
	fi; \
	exit "$$rc"

$(OBJ_DIR)/%.o: kernels/cuda/%.c $(C_FLAGS_STAMP)
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	@objtmp="$@.tmp.$$$$"; dtmp="$(@:.o=.d).tmp.$$$$"; trap 'rm -f "$$objtmp" "$$dtmp"' EXIT; \
	$(CCACHE) $(CC) $(CFLAGS) -fPIC -I kernels/include -I kernels/cuda -MD -MP -MF "$$dtmp" -MT $@ -c $< -o "$$objtmp" && mv -Tf "$$objtmp" "$@" && mv -Tf "$$dtmp" "$(@:.o=.d)"

$(OBJ_DIR)/%.o: kernels/cuda/%.cpp $(CXX_FLAGS_STAMP)
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	@[ -f "$(CUDA_INC_DIR)/cuda_runtime.h" ] || { echo "FAIL [cxx-cuda-inc]: missing $(CUDA_INC_DIR)/cuda_runtime.h (NVCC=$(NVCC))" >&2; exit 1; }
	@objtmp="$@.tmp.$$$$"; dtmp="$(@:.o=.d).tmp.$$$$"; trap 'rm -f "$$objtmp" "$$dtmp"' EXIT; \
	$(CCACHE) $(CXX) $(CUDA_HOST_CXXFLAGS) -I kernels/include -I kernels/cuda -I $(CUDA_INC_DIR) -MD -MP -MF "$$dtmp" -MT $@ -c $< -o "$$objtmp" && mv -Tf "$$objtmp" "$@" && mv -Tf "$$dtmp" "$(@:.o=.d)"

$(CPU_AVX2_DIR)/%.o: kernels/cpu/%.c $(CPU_AVX2_FLAGS_STAMP)
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	@objtmp="$@.tmp.$$$$"; dtmp="$(@:.o=.d).tmp.$$$$"; trap 'rm -f "$$objtmp" "$$dtmp"' EXIT; \
	$(CCACHE) $(CC) $(CFLAGS) -fPIC $(CPU_AVX2_ISA_FLAGS) -I kernels/include -I kernels/cpu -MD -MP -MF "$$dtmp" -MT $@ -c $< -o "$$objtmp" && mv -Tf "$$objtmp" "$@" && mv -Tf "$$dtmp" "$(@:.o=.d)"

$(CPU_SCALAR_DIR)/%.o: kernels/cpu/%.c $(CPU_SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	@objtmp="$@.tmp.$$$$"; dtmp="$(@:.o=.d).tmp.$$$$"; trap 'rm -f "$$objtmp" "$$dtmp"' EXIT; \
	$(CCACHE) $(CC) $(CFLAGS) -fPIC $(CPU_SCALAR_ISA_FLAGS) -I kernels/include -I kernels/cpu -MD -MP -MF "$$dtmp" -MT $@ -c $< -o "$$objtmp" && mv -Tf "$$objtmp" "$@" && mv -Tf "$$dtmp" "$(@:.o=.d)"

build-cpu-isa: $(CPU_SCALAR_OBJS) $(if $(filter x86_64,$(HOST_ARCH)),$(CPU_AVX2_OBJS),)
	@if [ "$(HOST_ARCH)" = "x86_64" ]; then \
		command -v objdump >/dev/null 2>&1 || { echo "FAIL [build-cpu-isa]: objdump not found" >&2; exit 1; }; \
		for obj in $(CPU_SCALAR_OBJS); do \
			zmm=$$(objdump -d "$$obj" | awk '/%zmm/{c++} END{print c+0}'); \
			ymm=$$(objdump -d "$$obj" | awk '/%ymm/{c++} END{print c+0}'); \
			if [ "$$zmm" -ne 0 ] || [ "$$ymm" -ne 0 ]; then \
				echo "FAIL [build-cpu-isa]: scalar TU $$obj leaked zmm=$$zmm ymm=$$ymm" >&2; exit 1; \
			fi; \
		done; \
		avx_ymm=0; \
		for obj in $(CPU_AVX2_OBJS); do \
			zmm=$$(objdump -d "$$obj" | awk '/%zmm/{c++} END{print c+0}'); \
			ymm=$$(objdump -d "$$obj" | awk '/%ymm/{c++} END{print c+0}'); \
			if [ "$$zmm" -ne 0 ]; then \
				echo "FAIL [build-cpu-isa]: avx2 TU $$obj leaked zmm=$$zmm" >&2; exit 1; \
			fi; \
			avx_ymm=$$((avx_ymm + ymm)); \
		done; \
		if [ "$$avx_ymm" -le 0 ]; then \
			echo "FAIL [build-cpu-isa]: avx2 TUs emitted 0 %ymm instructions" >&2; exit 1; \
		fi; \
		echo "PASS [build-cpu-isa]: scalar(zmm=0,ymm=0) avx2(zmm=0,ymm=$$avx_ymm) objs=$(words $(CPU_SCALAR_OBJS))+$(words $(CPU_AVX2_OBJS))"; \
	else \
		echo "PASS [build-cpu-isa]: portable arch=$(HOST_ARCH) objs=$(words $(CPU_SCALAR_OBJS))"; \
	fi

$(CUDA_SM120A_LIB): $(if $(filter sm_120 sm_120a,$(CUDA_ARCH)),$(CUDA_SM120A_OBJS),)
	@if [ -z "$(filter sm_120 sm_120a,$(CUDA_ARCH))" ]; then \
		echo "FAIL [build-cuda-sm120a-only]: CUDA_ARCH='$(CUDA_ARCH)' does not include sm_120" >&2; exit 1; \
	fi
	@mkdir -p $(LIB_DIR)
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; ar rcs "$$tmp" $(CUDA_SM120A_OBJS) && mv -Tf "$$tmp" $@

build-cuda-sm120a-only: $(CUDA_SM120A_LIB)
	@echo "PASS [build-cuda-sm120a-only]: $(words $(CUDA_SM120A_OBJS)) sm_120a TU(s) -> $(CUDA_SM120A_LIB)"

build-cuda-portable: $(CUDA_PORTABLE_OBJS)
	@echo "PASS [build-cuda-portable]: $(words $(CUDA_PORTABLE_OBJS)) portable TU(s) (proxy_gencode='$(CUDA_PORTABLE_GENCODE)')"

$(ARCH_SO): $(CUDA_OBJS) $(CUDA_HOST_CPP_OBJS) $(C_EXTRA_OBJS) $(LD_FLAGS_STAMP)
	@mkdir -p build $(LIB_DIR) $(TMPDIR) $(CCACHE_TEMPDIR)
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; \
	if command -v flock >/dev/null 2>&1; then \
		flock -w 30 build/.link_slot.lock $(NVCC) --shared -Xcompiler -fPIC $(LLD_FLAG) $(NVCC_HARDEN_LDFLAGS) $(CUDA_GENCODE) $(CUDA_OBJS) $(CUDA_HOST_CPP_OBJS) $(C_EXTRA_OBJS) -lcublas -o "$$tmp"; \
	else \
		$(NVCC) --shared -Xcompiler -fPIC $(LLD_FLAG) $(NVCC_HARDEN_LDFLAGS) $(CUDA_GENCODE) $(CUDA_OBJS) $(CUDA_HOST_CPP_OBJS) $(C_EXTRA_OBJS) -lcublas -o "$$tmp"; \
	fi && mv -Tf "$$tmp" $@
	@bash scripts/lib/verify_cov/process_bench.sh --merge-compile-weights "$(COMPILE_WEIGHTS_JSON)" "$(OBJ_DIR)"
	@if command -v objdump >/dev/null 2>&1; then \
		max_g=$$(objdump -T $@ 2>/dev/null | grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' | sort -Vu | tail -n 1); \
		if [ -n "$$max_g" ]; then \
			hi=$$(printf 'GLIBC_2.34\n%s\n' "$$max_g" | sort -Vu | tail -n 1); \
			if [ "$$hi" != "GLIBC_2.34" ]; then \
				echo "FAIL [glibc-floor]: $@ requires $$max_g > GLIBC_2.34" >&2; \
				exit 1; \
			fi; \
		fi; \
	fi

ifeq ($(CROSS_ARCH_CLOBBER),1)
ifneq (,$(filter bin/libes_kernels.so build build-prod build-cuda build-dev all bin/engine-synthesis bin/engine-synthesis-dev test-cuda test-cuda-bundled test-cuda-build test-cuda-build-single test-model-gpu conformance verify-mtp check-scripts test-all bench-ws bench-parity,$(if $(MAKECMDGOALS),$(MAKECMDGOALS),all)))
$(error Refusing to overwrite bin/libes_kernels.so with cross-arch CUDA_ARCH='$(CUDA_ARCH)' on native $(DETECTED_GPU_ARCH) host; build $(ARCH_SO) instead: make $(ARCH_SO) CUDA_ARCH='$(CUDA_ARCH)')
endif
endif

bin/libes_kernels.so: $(ARCH_SO)
	@if [ "$(CROSS_ARCH_CLOBBER)" = "1" ]; then \
		echo "FAIL [cross-arch-guard]: refusing to overwrite bin/libes_kernels.so with CUDA_ARCH='$(CUDA_ARCH)' on native $(DETECTED_GPU_ARCH) host; build $(ARCH_SO) instead (make $(ARCH_SO) CUDA_ARCH='$(CUDA_ARCH)')" >&2; \
		exit 1; \
	fi
	@mkdir -p bin
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; (ln -f $< "$$tmp" 2>/dev/null || cp -f $< "$$tmp") && mv -f "$$tmp" $@
	@if [ "$(ORIN_EMBED_ONLY)" != "1" ] && [ -d "$(OBJ_DIR)/nemochonk" ]; then \
		cuobjdump="$(CUOBJDUMP)"; \
		if [ -z "$$cuobjdump" ] || [ ! -x "$$cuobjdump" ]; then \
			echo "FAIL [nc-spill-gate]: cuobjdump not found (CUOBJDUMP=$(CUOBJDUMP))" >&2; \
			exit 1; \
		fi; \
		objs=$$(find "$(OBJ_DIR)/nemochonk" -name '*.o' | sort); \
		if [ -z "$$objs" ]; then \
			echo "FAIL [nc-spill-gate]: no .o files in $(OBJ_DIR)/nemochonk" >&2; \
			exit 1; \
		fi; \
		tmpd=$$(mktemp -d "$${TMPDIR:-/tmp}/nc_spill_gate.XXXXXX"); \
		trap 'rm -rf "$$tmpd"' EXIT; \
		printf '%s\n' $$objs | xargs -P $(JOBS) -I{} sh -c 'rel=$$(printf "%s\n" "$$2" | sed "s|^$$4/||; s|/|_|g"); out="$$1/$$rel.out"; "$$3" --dump-resource-usage "$$2" > "$$out" || { echo "FAIL [nc-spill-gate]: cuobjdump failed on $$2" >&2; exit 255; }' _ "$$tmpd" {} "$$cuobjdump" "$(OBJ_DIR)/nemochonk" || exit 1; \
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
			echo "FAIL [nc-spill-gate]: matched 0 es_nc_/nc_ kernels in $(OBJ_DIR)/nemochonk/**/*.o" >&2; \
			exit 1; \
		fi; \
		if [ "$${bad:-0}" -gt 0 ]; then \
			echo "FAIL [nc-spill-gate]: $$bad/$$matched NemoChonk kernel(s) have STACK>0 or LOCAL>0" >&2; \
			exit 1; \
		fi; \
		echo "[nc-spill-gate] PASS: $$matched/$$matched NemoChonk kernels STACK:0 LOCAL:0 ($(OBJ_DIR)/nemochonk/**/*.o)"; \
	fi

build-cuda: bin/libes_kernels.so

$(CUDA_DEPS): ;
-include $(CUDA_DEPS)
$(CUDA_TEST_DEPS): ;
-include $(CUDA_TEST_DEPS)

check-c:
	@for f in kernels/include/es_kernels/*.h kernels/include/es_kernels/detail/*.h kernels/cuda/stubs/*/*.c; do [ -f "$$f" ] && printf '%s\n' "$$f"; done | sort -u | xargs -P $(JOBS) -I{} sh -c '$(CC) $(CFLAGS) -I kernels/include -fsyntax-only "$$1" || { echo "FAIL [check-c]: $$1" >&2; exit 255; }' _ {}

plan:
	$(V) run src --plan

# Leg-printing conformance route: run the BUILT binary (interpreted `v run`
# link-fails without the full cuda link set — target defect, fixed here by
# routing through build). Runs on test venues (sm89-host/Jetson), never on prod.
conformance: bin/libes_kernels.so
	@mkdir -p bin "$(V_CACHE_DIR)/conformance"
	@tmp="bin/es-conformance.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; \
	V3CACHE="$(V_CACHE_DIR)/conformance" $(V) -d cuda $(V_DEV_FLAGS) -o "$$tmp" tools/conformance && \
	mv -f "$$tmp" bin/es-conformance
	./bin/es-conformance

clean:
	rm -rf bin build

verify-v:
	bash scripts/lib/verify_cov/process_bench.sh --run verify_v 30 -- $(V) -path "src:tools:@vlib:@vmodules" verify src/contracts

test-v:
	@vbase="$(V_CACHE_BASE)"; \
	vcache="$(V_CACHE_DIR)"; \
	mkdir -p "$$vcache"; \
	d=$$(mktemp -d "$$vbase/vtest.XXXXXX"); \
	trap 'rm -rf "$$d"' EXIT; \
	bash scripts/lib/verify_cov/process_bench.sh --run test_v 30 -- env VTMP="$$d" V3CACHE="$$vcache" VJOBS=$(V_TEST_JOBS) VTEST_BATCH_SIZE=$(V_TEST_BATCH_SIZE) VTEST_MODULE_BATCH_SIZE=$(V_TEST_MODULE_BATCH_SIZE) \
		$(V) $(V_TEST_FLAGS) -path "src:tools:@vlib:@vmodules" test -timeout 30 $(V_TEST_SRCS)

# ccache 4.9.1 + nvcc 13.5 serves stale host objects on edits inside #ifndef __CUDA_ARCH__; invoke nvcc directly.
$(CUDA_TEST_DIR)/%.o: tests/cuda/%.cu
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(NVCC) -O3 -std=c++20 --threads $(NVCC_THREADS) -Xcompiler -Wall,-Wextra,-Werror,-pipe $(CUDA_GENCODE) -I kernels/include -I kernels/cuda -I tests/cuda/common -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(CUDA_TEST_DIR)/%: $(CUDA_TEST_DIR)/%.o | bin/libes_kernels.so
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; $(NVCC) $(LLD_FLAG) $(NVCC_HARDEN_LDFLAGS) $(CUDA_GENCODE) $< -L bin -les_kernels -Xlinker -rpath,$(CURDIR)/bin -lcublas -lcublasLt -o "$$tmp" && mv -f "$$tmp" $@

test-cuda-build-single: $(CUDA_TEST_BINS)

test-cuda-bundled: bin/libes_kernels.so
	@test -x build/bin/es_test_runner || { echo "FAIL [test-cuda-bundled]: missing build/bin/es_test_runner" >&2; exit 1; }
	@test -f "$(CUDA_PROOF_MANIFEST)" || { echo "FAIL [test-cuda-bundled]: missing $(CUDA_PROOF_MANIFEST)" >&2; exit 1; }
	@bash scripts/lib/verify_cov/process_bench.sh --run test_cuda 30 -- build/bin/es_test_runner \
		--repo "$(CURDIR)" --mode cuda_proofs --list "$(CUDA_PROOF_MANIFEST)" \
		--cache-dir "$(CURDIR)/.v3cache" --local-cuda-dir "$(CURDIR)/$(LIB_DIR)" \
		--cuda-arch "$(firstword $(CUDA_ARCH))" --jobs "$(JOBS)" --run-jobs 1 --no-pass-cache

test-cuda-build: $(if $(filter 1,$(CUDA_PROOF_BUNDLED)),test-cuda-bundled,test-cuda-build-single)

test-cuda: $(if $(filter 1,$(CUDA_PROOF_BUNDLED)),test-cuda-bundled,test-cuda-build-single)
	@if [ "$(CUDA_PROOF_BUNDLED)" != "1" ]; then \
		mkdir -p "$${TMPDIR:-/tmp}"; \
		bash scripts/lib/verify_cov/process_bench.sh --run test_cuda 30 -- bash -euo pipefail -c 'printf "%s\n" "$$@" | xargs -P $(CUDA_TEST_JOBS) -I{} sh -c '\''out=$$(mktemp "$${TMPDIR:-/tmp}/cudatest.XXXXXX"); trap "rm -f \"$$out\"" EXIT; printf "=== %s ===\n" "$$1" >"$$out"; if LD_LIBRARY_PATH=$(CURDIR)/bin "$$1" --quick >>"$$out" 2>&1; then cat "$$out"; else rc=$$?; printf "FAIL [test-cuda] %s (rc=%d)\n" "$$1" "$$rc" >>"$$out"; cat "$$out" >&2; exit 255; fi'\'' _ {}' _ $(CUDA_TEST_BINS); \
	fi

test-cuda-bench: test-cuda-build-single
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
	run_job 0 "bash -n" bash -n scripts/*.sh scripts/bench/*.sh scripts/e2e/*.sh scripts/gates/*/*.sh scripts/lib/*/*.sh; \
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
		END { for (d in decls) if (!(d in refs)) print d }' $$(find tests/cuda -name 'test_*.cu' | sort) $$(find kernels/include/es_kernels -maxdepth 2 -name '*.h' | sort) | sort); \
		if [ -n "$$missing" ]; then echo "FAIL: untested es_* kernels in kernels/include/es_kernels/{,detail/}*.h:"; printf '%s\n' "$$missing"; exit 1; fi; echo "[check-scripts] 100% exported es_* CUDA kernel coverage verified"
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
	@vbase="$(V_CACHE_BASE)"; \
	vcache="$(V_CACHE_DIR)"; \
	mkdir -p "$$vcache"; \
	printf '%s\n' $(V_GPU_TEST_SRCS) | xargs -P $(V_GPU_TEST_JOBS) -I{} sh -c 'd=$$(mktemp -d "$$1/vgputest.XXXXXX"); trap "rm -rf \"$$d\"" EXIT; VTMP="$$d" V3CACHE="$$2" LD_LIBRARY_PATH=$(CURDIR)/bin $(V) -path "src:tools:@vlib:@vmodules" -d cuda -cc gcc -cflags -O0 test "$$3" || { echo "FAIL [test-model-gpu]: $$3" >&2; exit 255; }' _ "$$vbase" "$$vcache" {}

verify-fast:
	@bash scripts/lib/verify_cov/process_bench.sh --run verify_fast 30 -- $(MAKE) -s --no-print-directory _verify-fast-run

_verify-fast-run:
	@t0=$$(date +%s); \
	vbase="$(V_CACHE_BASE)"; \
	logd=$$(mktemp -d "$$vbase/es_verify_fast.XXXXXX"); \
	trap 'rm -rf "$$logd"' EXIT; \
	set +e; \
	timeout 30 bash -euo pipefail -c '\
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
			run_step build_cuda make -s -j1 build-cuda CUDA_ARCH="$$arch"; \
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
			run_step spills env ESV_MAX_TOTAL_JOBS=1 bash scripts/check_kernel_spills.sh "$$arch_so"; \
			run_step diff_cuda bash -euo pipefail -c '\'' \
				diff_bins=$$(find tests/cuda/diffusion -maxdepth 1 -name "test_*.cu" | sort | sed "s|^tests/cuda/diffusion/|$$2/diffusion/|; s|\.cu$$||" | tr "\n" " "); \
				if [ -z "$${diff_bins// /}" ]; then \
					echo "FAIL: no tests/cuda/diffusion/test_*.cu targets found" >&2; \
					exit 1; \
				fi; \
				exec make -s -j1 CUDA_ARCH="$$1" $$diff_bins \
			'\'' _ "$$arch" "$$cuda_test_dir"; \
			run_step out_bin make -s -j1 bin/engine-synthesis CUDA_ARCH="$$arch"; \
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
					so_path="$$1/bin/libes_kernels.so"; \
					if [ ! -f "$$bin_path" ]; then \
						echo "FAIL: absent:bin/engine-synthesis" >&2; \
						exit 1; \
					fi; \
					if ! command -v objdump >/dev/null 2>&1; then \
						echo "FAIL: missing:objdump" >&2; \
						exit 1; \
					fi; \
					if ! command -v readelf >/dev/null 2>&1; then \
						echo "FAIL: missing:readelf" >&2; \
						exit 1; \
					fi; \
					zmm_out=$$(objdump -d "$$bin_path" 2>&1 | awk "/%zmm/{cnt++; if (cnt<=3){s=\$$0; gsub(/[ \t]+/, \" \", s); sub(/^ /, \"\", s); sample=(sample==\"\"?s:sample \" | \" s)}} /%ymm/{ymm++} END{printf \"COUNT:%d\\nYMM:%d\\n\", cnt+0, ymm+0; if (sample!=\"\") printf \"SAMPLE:%s\\n\", substr(sample,1,140)}"); \
					zmm_cnt=$$(awk -F: "/^COUNT:/{print \$$2; exit}" <<< "$$zmm_out"); \
					ymm_cnt=$$(awk -F: "/^YMM:/{print \$$2; exit}" <<< "$$zmm_out"); \
					zmm_cnt=$${zmm_cnt:-0}; \
					ymm_cnt=$${ymm_cnt:-0}; \
					if [ "$$ymm_cnt" -le 0 ]; then \
						echo "FAIL: portable_isa_zmm positive-control AVX2 count=0 (disassembly decoded no %ymm instructions)" >&2; \
						exit 1; \
					fi; \
					if [ "$$zmm_cnt" -gt 0 ]; then \
						zmm_sample=$$(awk "/^SAMPLE:/{print substr(\$$0,8); exit}" <<< "$$zmm_out"); \
						echo "FAIL: portable_isa_zmm count=$$zmm_cnt sample=$$zmm_sample" >&2; \
						exit 1; \
					fi; \
					for elf_p in "$$bin_path" "$$so_path"; do \
						if [ ! -f "$$elf_p" ]; then \
							echo "FAIL: absent:$$elf_p for rpath check" >&2; \
							exit 1; \
						fi; \
						bad_rp=$$(readelf -d "$$elf_p" | awk -v cur="$$1" "/\\(R(UN)?PATH\\)/{if (match(\$$0, /\\[[^\\]]+\\]/)) { v=substr(\$$0, RSTART+1, RLENGTH-2); n=split(v, arr, \":\"); for (i=1; i<=n; i++) { e=arr[i]; if (e == cur || index(e, cur \"/\") == 1 || e ~ /\\/(build|tmp|home)\\// || e ~ /\\/Repos\\//) print e } }}"); \
						if [ -n "$$bad_rp" ]; then \
							echo "FAIL: portable_isa_zmm absolute build-tree RPATH/RUNPATH in $$elf_p: $$bad_rp" >&2; \
							exit 1; \
						fi; \
					done; \
					echo "PASS: portable_isa_zmm zmm=0 avx2_ymm=$$ymm_cnt rpath=clean"; \
				'\'' _ "$$curdir"; \
			fi; \
		}; \
		vf_max=$$jobs; \
		if [ "$$vf_max" -gt 6 ]; then vf_max=6; fi; \
		if [ "$$vf_max" -lt 1 ]; then vf_max=1; fi; \
		vf_active=0; \
		vf_pids=(); \
		vf_spawn() { \
			while [ "$$vf_active" -ge "$$vf_max" ]; do \
				set +e; wait -n; set -e; \
				vf_active=$$((vf_active - 1)); \
			done; \
			"$$@" & \
			vf_pids+=($$!); \
			vf_active=$$((vf_active + 1)); \
		}; \
		vf_spawn run_cuda_chain; \
		vf_spawn run_step compliance env ESV_MAX_TOTAL_JOBS=1 bash scripts/check_compliance.sh --static-only; \
		vf_spawn run_step admin_ui_rt env ESV_MAX_TOTAL_JOBS=1 bash scripts/gates/parity_runtime/admin_ui_runtime_gate.sh; \
		vf_spawn run_step tool_tests "$$vbin" test tools/cuda_inspect tools/proc_bench; \
		vf_spawn run_step test_v env V_TEST_JOBS=1 make -s -j1 test-v; \
		vf_spawn run_step gpu_v_check bash -euo pipefail -c "\
			printf \"%s\n\" $$v_gpu_tests | xargs -P 1 -I{} env V3CACHE=\"$$vcache\" \"$$vbin\" -path \"src:tools:@vlib:@vmodules\" -d cuda -check {} \
		"; \
		wait "$${vf_pids[@]}"; \
	' _ "$$logd" "$(CURDIR)" "$(JOBS)" "$(CUDA_ARCH)" "$(ARCH_SO)" "$(NVCC)" "$(NVCC_THREADS)" "$(CCACHE)" "$(CUDA_GENCODE)" "$(LLD_FLAG) $(NVCC_HARDEN_LDFLAGS)" "$(V)" "$(CUDA_TEST_DIR)" "$(V_GPU_TEST_SRCS)" "$(V_CACHE_DIR)"; \
	outer_rc=$$?; \
	set -e; \
	t1=$$(date +%s); \
	total=$$((t1 - t0)); \
	overall_rc=0; \
	if [ "$$outer_rc" -ne 0 ]; then \
		echo "FAIL [verify-fast]: outer timeout/command failed (rc=$$outer_rc)" >&2; \
		overall_rc=1; \
	fi; \
	for step in build_cuda out_bin portable_isa_zmm compliance admin_ui_rt tool_tests spills test_v gpu_v_check diff_cuda; do \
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
	if [ "$$total" -ge 30 ]; then \
		echo "FAIL [verify-fast]: TOTAL_ELAPSED=$${total}s >= 30s ceiling" >&2; \
		exit 1; \
	fi; \
	exit "$$overall_rc"

test-cuda-bench-gate: test-cuda-build-single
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
