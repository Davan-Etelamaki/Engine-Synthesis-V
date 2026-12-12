V ?= $(shell command -v v 2>/dev/null || echo $(HOME)/.local/bin/v)
CC ?= gcc
CCACHE ?= $(shell command -v ccache 2>/dev/null)
LLD_FLAG := $(shell command -v ld.lld >/dev/null 2>&1 && echo -Xcompiler -fuse-ld=lld)
NVCC_THREADS ?= 2
NVCC ?= $(shell if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then echo /usr/local/cuda-13.5/bin/nvcc; elif [ -x /usr/local/cuda-13.4/bin/nvcc ]; then echo /usr/local/cuda-13.4/bin/nvcc; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else command -v nvcc; fi)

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
C_EXTRA_OBJS := $(OBJ_DIR)/es_llm_stub.o $(OBJ_DIR)/es_turbo_stub.o $(OBJ_DIR)/es_frontier_stub.o
else
CUDA_SRCS := $(sort $(wildcard kernels/cuda/*.cu kernels/cuda/*/*.cu))
C_EXTRA_OBJS :=
endif

V_SRCS := $(shell find src -name '*.v' ! -name '*_test.v')
V_TEST_SRCS := \
	src/p0_proof_audit_test.v \
	src/substrate/substrate_telemetry_test.v \
	src/truth_conformance_test.v \
	src/cognition/response_template_test.v \
	src/cognition/cognition_regression_test.v \
	src/tokenizer/tokenizer_test.v \
	src/multimodal/vision_test.v \
	src/sched_torture_ta_test.v \
	src/draft_replay_test.v \
	src/kv_radix_pagetable_test.v \
	src/config_knobs_test.v \
	src/server_api_test.v \
	src/perf_regression_test.v \
	src/infra_runtime_test.v \
	src/server_protocol_security_test.v \
	src/server/server_internals_test.v \
	src/cognition/cognition_logic_test.v \
	src/cognition/json_fsm_adversarial_test.v \
	src/draft/suffix_tree_adversarial_test.v \
	src/kv/photon_gdn_adversarial_test.v \
	src/scheduler/admission_scheduler_adversarial_test.v \
	src/server/openai_endpoints_adversarial_test.v \
	src/server/api_full_coverage_test.v \
	src/server/server_live_loopback_test.v \
	src/cognition_tokenizer_cli_coverage_test.v \
	src/math_proofs_engine_test.v \
	src/model/mrope_vision_test.v \
	src/proof_cognition_draft_test.v \
	src/proof_kv_storage_config_test.v \
	src/proof_scheduler_server_test.v \
	src/proof_loader_vision_substrate_test.v \
	src/proof_kv_tier_composition_test.v \
	src/proof_server_composition_test.v \
	src/proof_kv_gdsf_kvlinc_test.v \
	src/proof_loop_bidir_swa_test.v \
	src/proof_sched_riccati_mtp_test.v \
	src/proof_hier_kv_recgen_test.v \
	src/model/qwen4_codec_sealkv_dispatch_test.v \
	src/model/qwen4_fused_ops_dispatch_test.v \
	src/model/qwen4_block_factor_dispatch_test.v \
	src/proof_linucb_cohort_ctrl_test.v \
	src/proof_csr_ple_value_index_test.v \
	src/proof_vmm_sparse_rejection_test.v \
	src/proof_bpe_grammar_trie_test.v \
	src/model/qwen4_mxfp4_splitd_dispatch_test.v \
	src/proof_vmm_tx_shm_trigger_test.v \
	src/proof_bpe_simd_holdback_test.v \
	src/model/qwen4_streamk_scan_dispatch_test.v \
	src/proof_ledger_parser_splade_test.v \
	src/proof_margin_qualify_telemetry_test.v \
	src/model/qwen4_givens_reservoir_dispatch_test.v \
	src/proof_dflash2_batch_spec_test.v \
	src/proof_math_full_audit_test.v \
	src/proof_live_wiring_zero_dead_code_test.v \
	src/contracts/contracts_test.v src/contracts/comptime_checks_test.v
V_TEST_JOBS ?= 16
CUDA_TEST_DIR := build/tests/$(ARCH_KEY)
CUDA_TEST_SRCS := $(sort $(wildcard tests/cuda/test_*.cu))
CUDA_TEST_BINS := $(patsubst tests/cuda/%.cu,$(CUDA_TEST_DIR)/%,$(CUDA_TEST_SRCS))
CUDA_OBJS := $(patsubst kernels/cuda/%.cu,$(OBJ_DIR)/%.o,$(CUDA_SRCS))
CUDA_DEPS := $(CUDA_OBJS:.o=.d) $(C_EXTRA_OBJS:.o=.d)
ES_KERNEL_HDRS := kernels/include/es_kernels.h $(wildcard kernels/include/es_kernels/*.h)
CFLAGS ?= -std=c11 -O2 -Wall -Wextra
OUT_BIN = bin/engine-synthesis
MODEL_DIR ?= $(HOME)/models/exl3/3.05bpw_uncensored_ng3

.PHONY: all build build-cpu build-cuda build-cuda-all build-orin-eg2 esctl ws-probe vision-fixtures verify-vision check-c check-scripts check-contracts verify-v plan conformance clean test-v test-cuda-build test-cuda test-cuda-bench test-model-gpu test-cuda-bench-gate test-all verify-mtp bench-ws bench-sm89-host bench-parity

all: build

src/server/admin_assets.v: web/admin.html web/admin.js
	./tools/admin-ui/gen_assets.sh

$(OUT_BIN): $(V_SRCS) $(ES_KERNEL_HDRS) src/server/admin_assets.v bin/libes_kernels.so
	@mkdir -p bin
	$(V) -d cuda -prod -o $(OUT_BIN) src/main.v

build:
	@if [ "$${SKIP_WIRING_GATES:-0}" != "1" ]; then \
		./scripts/check_zero_unwired.sh && ./scripts/check_gpu_contracts.sh; \
	fi
	$(MAKE) $(OUT_BIN)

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
	$(V) -prod -o $(OUT_BIN)-cpu src/main.v

build-cuda-all:
	$(MAKE) -j$(shell nproc) build-cuda CUDA_ARCH="sm_87 sm_89 sm_120"

build-orin-eg2:
	$(MAKE) -j$(shell nproc) build ORIN_EMBED_ONLY=1 CUDA_ARCH=sm_87

$(OBJ_DIR)/%.o: kernels/cuda/%.cu
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(CCACHE) $(NVCC) -O3 -std=c++20 --threads $(NVCC_THREADS) -Xcompiler -fPIC,-pipe $(CUDA_GENCODE) -I kernels/include -I kernels/cuda -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(OBJ_DIR)/%.o: kernels/cuda/%.c
	@mkdir -p $(dir $@) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(CCACHE) $(CC) $(CFLAGS) -fPIC -I kernels/include -I kernels/cuda -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(ARCH_SO): $(CUDA_OBJS) $(C_EXTRA_OBJS)
	@mkdir -p $(LIB_DIR) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(NVCC) --shared -Xcompiler -fPIC $(LLD_FLAG) $(CUDA_GENCODE) $(CUDA_OBJS) $(C_EXTRA_OBJS) -lcublas -o $@

bin/libes_kernels.so: $(ARCH_SO)
	@mkdir -p bin
	cp -f $< $@.tmp && mv -f $@.tmp $@

build-cuda: bin/libes_kernels.so

-include $(CUDA_DEPS)

check-c:
	$(CC) $(CFLAGS) -I kernels/include -fsyntax-only kernels/include/es_kernels.h
	@for h in kernels/include/es_kernels/*.h; do $(CC) $(CFLAGS) -I kernels/include -fsyntax-only "$$h" || exit 1; done
	$(CC) $(CFLAGS) -I kernels/include -fsyntax-only kernels/cuda/es_stub.c
	@if [ -f kernels/cuda/es_llm_stub.c ]; then $(CC) $(CFLAGS) -I kernels/include -fsyntax-only kernels/cuda/es_llm_stub.c; fi

plan:
	$(V) run src/main.v --plan

# Leg-printing conformance route: run the BUILT binary (interpreted `v run`
# link-fails without the full cuda link set — target defect, fixed here by
# routing through build). Runs on test venues (sm89-host/Jetson), never on prod.
conformance: build
	./bin/engine-synthesis --conformance

clean:
	rm -rf bin build

verify-v:
	$(V) -path "src:@vlib:@vmodules" verify src/contracts

test-v:
	@mkdir -p "$${TMPDIR:-/tmp}"
	@printf '%s\n' $(V_TEST_SRCS) | xargs -P $(V_TEST_JOBS) -I{} sh -c 'd=$$(mktemp -d "$${TMPDIR:-/tmp}/vtest.XXXXXX"); trap "rm -rf \"$$d\"" EXIT; VTMP="$$d" $(V) -path "src:@vlib:@vmodules" test "$$1"' _ {}

$(CUDA_TEST_DIR)/%: tests/cuda/%.cu tests/cuda/test_common.cuh tests/cuda/exl3_ref.cuh $(ES_KERNEL_HDRS) bin/libes_kernels.so
	@mkdir -p $(CUDA_TEST_DIR) $(TMPDIR) $(CCACHE_TEMPDIR)
	$(NVCC) -O3 -std=c++20 -Xcompiler -Wall,-Wextra,-Werror $(CUDA_GENCODE) -I kernels/include -I tests/cuda $< -L bin -les_kernels -Xlinker -rpath,$(CURDIR)/bin -lcublas -lcublasLt -o $@

test-cuda-build: $(CUDA_TEST_BINS)

test-cuda: test-cuda-build
	@for t in $(CUDA_TEST_BINS); do \
		echo "=== $$t ==="; \
		LD_LIBRARY_PATH=$(CURDIR)/bin "$$t" --quick || exit 1; \
	done

test-cuda-bench: test-cuda-build
	@for t in $(CUDA_TEST_BINS); do \
		echo "=== $$t --bench ==="; \
		LD_LIBRARY_PATH=$(CURDIR)/bin "$$t" --bench || exit 1; \
	done

check-contracts:
	./scripts/check_gpu_contracts.sh && ./scripts/check_gpu_contracts.sh --self-test

check-scripts: build check-contracts
	@bash -n scripts/*.sh scripts/bench/*.sh
	@./scripts/check_zero_unwired.sh
	@./scripts/check_zero_unwired.sh --self-test
	@./scripts/check_public_hygiene.sh
	@./scripts/check_public_hygiene.sh --self-test
	@./scripts/check_symbol_coverage.sh
	@./scripts/check_symbol_coverage.sh --self-test
	@./scripts/check_no_monoliths.sh
	@./scripts/check_no_monoliths.sh --self-test
	@./scripts/e2e_verify.sh --self-test
	@set +e; ./bin/engine-synthesis --no-such-flag >/dev/null 2>&1; rc=$$?; set -e; if [ "$$rc" -ne 2 ]; then echo "FAIL: expected exit 2 on invalid flag, got $$rc"; exit 1; fi
	@missing=$$(awk '/^(es_status_t|void|int32_t|int64_t|size_t|uint64_t|float|int)[ \t]+es_[a-zA-Z0-9_]+\(/ { for(i=1;i<=NF;i++) if($$i ~ /^es_[a-zA-Z0-9_]+\(/) { sub(/\(.*/, "", $$i); print $$i } }' kernels/include/es_kernels/*.h | sort -u | while read -r fn; do grep -rq "\b$${fn}\b" tests/cuda/test_*.cu || echo "$$fn"; done); if [ -n "$$missing" ]; then echo "FAIL: untested es_* kernels in kernels/include/es_kernels/*.h:"; printf '%s\n' "$$missing"; exit 1; fi; echo "[check-scripts] 100% exported es_* CUDA kernel coverage verified"
	@untested_v=$$(find src -name '*.v' ! -name '*_test.v' | sort | while read -r f; do fns=$$(grep -E '^(pub )?fn ' "$$f" | sed -E 's/.*fn (\([^)]*\) )?([a-zA-Z0-9_]+)\(.*/\2/' | sort -u); [ -z "$$fns" ] && continue; hit=0; for fn in $$fns; do if grep -rqw "$$fn" src/*_test.v src/*/*_test.v 2>/dev/null; then hit=1; break; fi; done; if [ "$$hit" -eq 0 ]; then echo "$$f"; fi; done); if [ -n "$$untested_v" ]; then echo "FAIL: V source modules with zero test hits:"; printf '%s\n' "$$untested_v"; exit 1; fi; echo "[check-scripts] 100% V source module coverage verified"

test-model-gpu: bin/libes_kernels.so
	LD_LIBRARY_PATH=$(CURDIR)/bin $(V) -path "src:@vlib:@vmodules" -d cuda -cc gcc -cflags -O0 test src/model/model_gpu_integration_test.v src/model/embedding_gemma2_gpu_test.v src/model/qwen4_mtp_ple_slot_gpu_test.v src/model/qwen4_verify_weights_ple_gpu_test.v src/model/math_proofs_model_gpu_test.v src/model/proof_model_ext_gpu_test.v src/cuda/ffi_ext_kernels_gpu_test.v src/cuda/ffi_codec_sealkv_gpu_test.v src/cuda/ffi_fused_ops_gpu_test.v src/cuda/ffi_block_factor_ops_gpu_test.v src/cuda/ffi_mxfp4_splitd_gdn_gpu_test.v src/cuda/ffi_streamk_ranked_scan_gpu_test.v src/cuda/ffi_givens_reservoir_gpu_test.v

test-cuda-bench-gate: test-cuda-build
	./scripts/bench/check_cuda_microbench.sh $(firstword $(CUDA_ARCH))

test-all: check-c check-contracts check-scripts verify-v test-v conformance test-cuda test-model-gpu test-cuda-bench-gate

verify-mtp: build
	LD_LIBRARY_PATH=$(CURDIR)/bin ./bin/engine-synthesis --verify-mtp --model-dir "$(MODEL_DIR)"

bench-ws: build esctl
	./scripts/bench/validate_ws.sh

bench-remote-sm89:
	./scripts/bench/validate_remote_sm89.sh

bench-parity: build
	./scripts/bench/validate_parity_matrix.sh
