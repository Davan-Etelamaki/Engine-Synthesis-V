#!/usr/bin/env bash
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REPORT_ONLY=0
SELF_TEST=0
LIVE_COVERAGE_URL=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --report-only)
            REPORT_ONLY=1
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --live-coverage)
            LIVE_COVERAGE_URL="${2:-}"
            if [[ -z "${LIVE_COVERAGE_URL}" ]]; then
                echo "Missing URL for --live-coverage" >&2
                exit 2
            fi
            shift 2
            ;;
        -h|--help)
            cat <<'EOF'
Usage: check_zero_unwired.sh [--report-only] [--self-test] [--live-coverage <BASE_URL>]

Checks Engine-Synthesis-V for unwired production symbols and static/live watchdogs:
  1. Every es_* export in kernels/include/es_kernels.h has a live non-test caller
     in src/ (excluding src/cuda/) or is called by another .cu kernel.
  2. Every pub fn in src/cuda/ffi*.v has a non-test caller in src/ (excluding src/cuda/).
  3. Every field of RuntimeConfig in src/config/runtime_config.v is read in non-test
     production code outside runtime_config.v / knob_descriptors.v.
  4. Static watchdogs: zero .py files, zero sleep in scripts/*.sh, no raw C.fork() in src/,
     zero cudaMallocManaged in kernels/, and ISA/CUDA-13.4 guard in es_l2_hint.cuh.
  5. Optional --live-coverage <BASE_URL>: live /debug/kernel-coverage zero-fault watchdog.
  6. Production-only reachability of model entrypoints in src/model/*.v
     (Qwen4ExpModel propose_/append_/capture_/forward_/verify_* and
      DFlashDrafter capture_/append_/forward_/propose_*): every entrypoint
     must have >= 1 non-comment call site in non-test production files.

Options:
  --report-only              Print baseline counts and offending symbols, exit 0.
  --live-coverage BASE_URL   Query live server /debug/kernel-coverage for faults/misses.
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

HEADER_FILE="${REPO_ROOT}/kernels/include/es_kernels.h"
CONFIG_FILE="${REPO_ROOT}/src/config/runtime_config.v"
CUDA_DIR="${REPO_ROOT}/kernels/cuda"
SRC_DIR="${REPO_ROOT}/src"

for req in "${HEADER_FILE}" "${CONFIG_FILE}" "${CUDA_DIR}" "${SRC_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "FATAL: required path missing: ${req}" >&2
        exit 2
    fi
done

if ! command -v rg >/dev/null 2>&1; then
    echo "FATAL: ripgrep (rg) is required" >&2
    exit 2
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

check_empty_struct_dispatch() {
    local scan_dir="$1"
    (rg -n --glob '*.v' --glob '!*_test.v' \
        '(dispatch_[a-zA-Z0-9_]+|ext_dispatch_[a-zA-Z0-9_]+|[a-zA-Z0-9_]+_step_dispatch)[[:space:]]*\([[:space:]]*[A-Z][a-zA-Z0-9_]*\{\}' \
        "${scan_dir}" || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true
}

check_host_kv_write_only() {
    local scan_dir="$1"
    local puts gets
    puts="$( (rg -n --glob '*.v' --glob '!*_test.v' --glob '!host_kv_stream.v' \
        'host_kv_pool\.put_page[[:space:]]*\(' "${scan_dir}" || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true )"
    gets="$( (rg -n --glob '*.v' --glob '!*_test.v' --glob '!host_kv_stream.v' \
        'host_kv_pool\.get_page(_tracked|_h2d_async)?[[:space:]]*\(' "${scan_dir}" || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true )"
    if [[ -n "${puts}" && -z "${gets}" ]]; then
        printf '%s\n' "${puts}"
    fi
}

extract_model_entrypoints() {
    local scan_src_dir="$1"
    local model_dir="${scan_src_dir}/model"
    if [[ ! -d "${model_dir}" ]]; then
        return 0
    fi
    (rg -n --glob '*.v' --glob '!*_test.v' \
        '^pub fn \(mut (m Qwen4ExpModel|d DFlashDrafter)\) ((propose_|append_|capture_|forward_|verify_)[a-zA-Z0-9_]+)\b' \
        "${model_dir}" || true) | awk -F: '
        {
            file = $1
            lno = $2
            rest = $0
            sub(/^[^:]+:[0-9]+:/, "", rest)
            if (rest ~ /^pub fn \(mut d DFlashDrafter\) verify_/) {
                next
            }
            sub(/^pub fn \([^)]*\)[[:space:]]+/, "", rest)
            if (match(rest, /^[a-zA-Z0-9_]+/)) {
                fn = substr(rest, RSTART, RLENGTH)
                print fn "\t" file ":" lno
            }
        }
    ' | sort -u
}

check_model_entrypoints_unwired() {
    local scan_src_dir="$1"
    local ep_file="$2"
    local fn loc hits
    while IFS=$'\t' read -r fn loc; do
        [[ -n "${fn}" ]] || continue
        hits="$( (rg -n --glob '*.v' --glob '!*_test.v' "\b${fn}[[:space:]]*\(" "${scan_src_dir}" || true) \
            | awk -v fn="${fn}" '
                {
                    line = $0
                    sub(/^[^:]+:[0-9]+:/, "", line)
                    if (line ~ /^[[:space:]]*\/\//) next
                    if (line ~ /^[[:space:]]*pub fn /) next
                    sub(/\/\/.*$/, "", line)
                    if (match(line, "(^|[^a-zA-Z0-9_])" fn "[[:space:]]*\\(")) {
                        print $0
                    }
                }
            ' || true )"
        if [[ -z "${hits}" ]]; then
            printf '%s\t%s\n' "${fn}" "${loc}"
        fi
    done < "${ep_file}"
}

check_contradictory_gates() {
    local scan_src_dir="$1"
    local qfwd="${scan_src_dir}/model/qwen4_forward.v"
    local sched="${scan_src_dir}/scheduler/scheduler.v"
    local rrun="${scan_src_dir}/server/request_runner.v"
    local oresp="${scan_src_dir}/server/openai_responses.v"
    if [[ -f "${qfwd}" ]]; then
        if grep -Eq 'm\.dflash_ready\(\)[[:space:]]*&&[[:space:]]*!batch\.staged_gdn' "${qfwd}"; then
            echo "qwen4_forward.v: append_dflash2_context_kv gated by !batch.staged_gdn without batch.is_prefill"
        fi
    fi
    if [[ -f "${sched}" ]]; then
        if grep -Eq 'if cfg\.suffix_replay_enabled[[:space:]]*&&[[:space:]]*j\.bandit\.streak[[:space:]]*>=[[:space:]]*rcfg\.gate_rounds' "${sched}"; then
            echo "scheduler.v: batch_suppress_spec wide replay deadlocked on j.bandit.streak >= rcfg.gate_rounds"
        fi
    fi
    if [[ -f "${rrun}" ]]; then
        if ! grep -q 'stream_tool_deltas:[[:space:]]*true' "${rrun}"; then
            echo "request_runner.v: stream_tool_deltas: true missing from StreamParser in streaming path"
        fi
    fi
    if [[ -f "${oresp}" ]]; then
        if ! grep -q 'repair_tool_call' "${oresp}" || ! grep -q 'normalize_tool_args_json' "${oresp}"; then
            echo "openai_responses.v: repair_tool_call or normalize_tool_args_json missing"
        fi
    fi
}

scan_repo_pub_fn_unwired() {
    local scan_src_dir="$1"
    local out_file="$2"
    local file_list="${TMP_DIR}/all_v_non_test.txt"
    find "${scan_src_dir}" -type f -name '*.v' ! -name '*_test.v' | sort > "${file_list}"
    if [[ ! -s "${file_list}" ]]; then
        : > "${out_file}"
        return 0
    fi
    # Single-pass awk: collect pub fn definitions and call-like token counts across all non-test .v files.
    xargs awk -v root="${scan_src_dir}/" '
        {
            line = $0
            sub(/\/\/.*$/, "", line)
            if (match(line, /^pub fn[[:space:]]+(\([^)]*\)[[:space:]]+)?([a-zA-Z0-9_]+)[[:space:]]*\(/)) {
                tmp = substr(line, RSTART, RLENGTH)
                sub(/^pub fn[[:space:]]+(\([^)]*\)[[:space:]]+)?/, "", tmp)
                sub(/[[:space:]]*\($/, "", tmp)
                rel = FILENAME
                sub("^" root, "", rel)
                mod = rel
                sub(/\/.*/, "", mod)
                if (tmp != "main" && tmp != "str" && tmp != "free" && tmp != "clone" && tmp != "init") {
                    ndefs++
                    def_fn[ndefs] = tmp
                    def_mod[ndefs] = mod
                    def_loc[ndefs] = rel ":" FNR
                }
            }
            s = line
            while (match(s, /[a-zA-Z0-9_]+[[:space:]]*\(/)) {
                tok = substr(s, RSTART, RLENGTH)
                sub(/[[:space:]]*\($/, "", tok)
                calls[tok]++
                s = substr(s, RSTART + RLENGTH)
            }
        }
        END {
            for (i = 1; i <= ndefs; i++) {
                fn = def_fn[i]
                if (calls[fn] <= 1) {
                    print def_mod[i] "\t" fn "\t" def_loc[i]
                }
            }
        }
    ' < "${file_list}" | sort -u > "${out_file}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    ST_DIR="${TMP_DIR}/self_test_src"
    mkdir -p "${ST_DIR}/arm1" "${ST_DIR}/arm2" "${ST_DIR}/green"

    # Sabotage Arm 1: empty-struct mode:0 no-op dispatcher call
    cat > "${ST_DIR}/arm1/bad_dispatch.v" <<'EOF'
module model
fn bad_step() {
	_ = dispatch_demo_ops(DemoOpsArgs{}, stream)
}
EOF
    ARM1_HITS="$(check_empty_struct_dispatch "${ST_DIR}/arm1")"
    if [[ -z "${ARM1_HITS}" ]]; then
        echo "SELF-TEST FAIL: empty-struct dispatch watchdog did not fire RED on sabotaged input" >&2
        exit 1
    fi

    # Sabotage Arm 2: write-only HostKvStreamPool (put_page without get_page*)
    cat > "${ST_DIR}/arm2/bad_kv.v" <<'EOF'
module kv
fn bad_cache() {
	pt.host_kv_pool.put_page(phash, 0, data) or {}
}
EOF
    ARM2_HITS="$(check_host_kv_write_only "${ST_DIR}/arm2")"
    if [[ -z "${ARM2_HITS}" ]]; then
        echo "SELF-TEST FAIL: HostKvStreamPool write-only watchdog did not fire RED on sabotaged input" >&2
        exit 1
    fi

    # Sabotage Arm 3 (Check 6): test-only wired model entrypoint (no production caller)
    mkdir -p "${ST_DIR}/arm3/src/model"
    cat > "${ST_DIR}/arm3/src/model/_sabotage_testonly_wire.v" <<'EOF'
module model
pub fn (mut m Qwen4ExpModel) propose_sabotage_unwired() {
}
EOF
    cat > "${ST_DIR}/arm3/src/_sabotage_testonly_test.v" <<'EOF'
module main
fn test_sabotage_only_caller() {
	m.propose_sabotage_unwired()
}
EOF
    ARM3_EPS="${TMP_DIR}/arm3_eps.txt"
    extract_model_entrypoints "${ST_DIR}/arm3/src" > "${ARM3_EPS}"
    if [[ ! -s "${ARM3_EPS}" ]]; then
        echo "SELF-TEST FAIL: Check 6 extractor found 0 model entrypoints on Arm 3 sabotage input" >&2
        exit 1
    fi
    ARM3_UNWIRED="$(check_model_entrypoints_unwired "${ST_DIR}/arm3/src" "${ARM3_EPS}")"
    if [[ -z "${ARM3_UNWIRED}" ]]; then
        echo "SELF-TEST FAIL: Check 6 (production-only model reachability) did not fire RED on test-only wired sabotage" >&2
        exit 1
    fi

    # Positive Control (GREEN): populated struct + read/write HostKvStreamPool + prod-wired model entrypoint
    mkdir -p "${ST_DIR}/green/src/model"
    cat > "${ST_DIR}/green/good.v" <<'EOF'
module kv
fn good_step() {
	_ = dispatch_demo_ops(DemoOpsArgs{ mode: 1 }, stream)
	pt.host_kv_pool.put_page(phash, 0, data) or {}
	_ = pt.host_kv_pool.get_page_tracked(phash, 0) or { []u8{} }
}
EOF
    cat > "${ST_DIR}/green/src/model/good_model.v" <<'EOF'
module model
pub fn (mut m Qwen4ExpModel) propose_good_wired() {
}
EOF
    cat > "${ST_DIR}/green/src/prod_caller.v" <<'EOF'
module main
fn prod_step() {
	m.propose_good_wired()
}
EOF
    GREEN1_HITS="$(check_empty_struct_dispatch "${ST_DIR}/green")"
    GREEN2_HITS="$(check_host_kv_write_only "${ST_DIR}/green")"
    GREEN3_EPS="${TMP_DIR}/green3_eps.txt"
    extract_model_entrypoints "${ST_DIR}/green/src" > "${GREEN3_EPS}"
    GREEN3_UNWIRED="$(check_model_entrypoints_unwired "${ST_DIR}/green/src" "${GREEN3_EPS}")"
    if [[ -n "${GREEN1_HITS}" || -n "${GREEN2_HITS}" || ! -s "${GREEN3_EPS}" || -n "${GREEN3_UNWIRED}" ]]; then
        echo "SELF-TEST FAIL: watchdog false-positive on clean positive control" >&2
        exit 1
    fi

    # Sabotage Arm 4 (Check 7): contradictory DFlash2/replay/tool-delta gate
    mkdir -p "${ST_DIR}/arm4/src/model" "${ST_DIR}/arm4/src/scheduler" "${ST_DIR}/arm4/src/server"
    cat > "${ST_DIR}/arm4/src/model/qwen4_forward.v" <<'EOF'
if !batch.dry_run && m.dflash_ready() && !batch.staged_gdn && bsz <= dflash_max_batch {
EOF
    cat > "${ST_DIR}/arm4/src/scheduler/scheduler.v" <<'EOF'
if cfg.suffix_replay_enabled && j.bandit.streak >= rcfg.gate_rounds {
EOF
    ARM4_HITS="$(check_contradictory_gates "${ST_DIR}/arm4/src")"
    if [[ -z "${ARM4_HITS}" ]]; then
        echo "SELF-TEST FAIL: Check 7 (contradictory gate watchdog) did not fire RED on sabotage input" >&2
        exit 1
    fi

    # Sabotage Arm 5 (Check 8): dead pub fn in module
    mkdir -p "${ST_DIR}/arm5/src/demo"
    cat > "${ST_DIR}/arm5/src/demo/dead.v" <<'EOF'
module demo
pub fn completely_unwired_dead_fn() int { return 42 }
EOF
    ARM5_OUT="${TMP_DIR}/arm5_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm5/src" "${ARM5_OUT}"
    if [[ ! -s "${ARM5_OUT}" ]]; then
        echo "SELF-TEST FAIL: Check 8 (whole-repo pub fn dead-code scanner) did not fire RED on sabotage input" >&2
        exit 1
    fi

    echo "=== check_zero_unwired.sh --self-test ==="
    echo "  [PASS] Arm 1 (empty-struct dispatch sabotage): RED fired as expected"
    echo "  [PASS] Arm 2 (HostKvStreamPool write-only sabotage): RED fired as expected"
    echo "  [PASS] Arm 3 (Check 6 test-only wired model entrypoint sabotage): RED fired as expected"
    echo "  [PASS] Arm 4 (Check 7 contradictory gate sabotage): RED fired as expected"
    echo "  [PASS] Arm 5 (Check 8 whole-repo dead pub fn sabotage): RED fired as expected"
    echo "  [PASS] Positive control (populated dispatch + read/write pool + prod-wired model): GREEN"
    echo "VERDICT: SELF-TEST GREEN"
    exit 0
fi

# ---------------------------------------------------------------------------
# 1. Extract all pub fn from src/cuda/ffi*.v (free functions & receiver methods)
# ---------------------------------------------------------------------------
FFI_PUB_FNS="${TMP_DIR}/ffi_pub_fns.txt"
awk '
    /^pub fn / {
        line = $0
        sub(/^pub fn /, "", line)
        sub(/^\([^)]*\)[ \t]+/, "", line)
        if (match(line, /^[a-zA-Z0-9_]+/)) {
            fn = substr(line, RSTART, RLENGTH)
            print fn "\t" FILENAME ":" FNR
        }
    }
' "${SRC_DIR}"/cuda/ffi*.v | sort -u > "${FFI_PUB_FNS}"

FFI_TOTAL=$(wc -l < "${FFI_PUB_FNS}" | tr -d ' ')
if [[ "${FFI_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 pub fn from src/cuda/ffi*.v (extractor broken)" >&2
    exit 2
fi

# Build set of all function-call tokens in non-test src/ excluding src/cuda/
PROD_SRC_CALLS="${TMP_DIR}/prod_src_calls.txt"
(rg --no-filename --no-line-number \
    --glob '*.v' --glob '!*_test.v' --glob '!**/cuda/**' \
    '[a-zA-Z_][a-zA-Z0-9_]*[[:space:]]*\(' "${SRC_DIR}" || true) \
    | awk '
        /^[[:space:]]*\/\// { next }
        {
            line = $0
            sub(/\/\/.*$/, "", line)
            while (match(line, /(^|[^a-zA-Z0-9_])[a-zA-Z_][a-zA-Z0-9_]*[[:space:]]*\(/)) {
                seg = substr(line, RSTART, RLENGTH)
                sub(/^[^a-zA-Z0-9_]+/, "", seg)
                sub(/[[:space:]]*\($/, "", seg)
                print seg
                line = substr(line, RSTART + RLENGTH)
            }
        }
    ' | sort -u > "${PROD_SRC_CALLS}"

# Also check C.es_* direct calls in non-test src/ excluding src/cuda/
PROD_DIRECT_C_ES="${TMP_DIR}/prod_direct_c_es.txt"
(rg --no-filename --no-line-number \
    --glob '*.v' --glob '!*_test.v' --glob '!**/cuda/**' \
    -o '\bC\.es_[a-zA-Z0-9_]+\b' "${SRC_DIR}" || true) \
    | sed 's/^C\.//' | sort -u > "${PROD_DIRECT_C_ES}"

# Determine live vs unwired FFI pub fn
FFI_LIVE_NAMES="${TMP_DIR}/ffi_live_names.txt"
FFI_UNWIRED="${TMP_DIR}/ffi_unwired.txt"
: > "${FFI_LIVE_NAMES}"
: > "${FFI_UNWIRED}"

awk -v calls_file="${PROD_SRC_CALLS}" -v live_out="${FFI_LIVE_NAMES}" -v unwired_out="${FFI_UNWIRED}" '
    BEGIN {
        while ((getline c < calls_file) > 0) {
            called[c] = 1
        }
        close(calls_file)
    }
    {
        fn = $1
        loc = $2
        if (fn in called) {
            print fn > live_out
        } else {
            print fn "\t" loc > unwired_out
        }
    }
' "${FFI_PUB_FNS}"

# Secondary pass: an FFI pub fn called by another live FFI pub fn in src/cuda/ffi*.v
# is still checked against non-test src/ excluding src/cuda/ per gate spec; we do NOT
# exempt internal-only src/cuda/ calls.

FFI_UNWIRED_COUNT=$(wc -l < "${FFI_UNWIRED}" | tr -d ' ')

# ---------------------------------------------------------------------------
# 2. Extract all es_* exports from kernels/include/es_kernels.h and es_kernels/*.h
# ---------------------------------------------------------------------------
CUDA_EXPORTS="${TMP_DIR}/cuda_exports.txt"
HEADER_FILES=("${HEADER_FILE}")
HEADER_SPLIT_DIR="$(dirname "${HEADER_FILE}")/es_kernels"
if [[ -d "${HEADER_SPLIT_DIR}" ]]; then
    for _hf in "${HEADER_SPLIT_DIR}"/*.h; do
        [[ -f "${_hf}" ]] && HEADER_FILES+=("${_hf}")
    done
fi
awk '
    /^[[:space:]]*\/\// { next }
    /^[[:space:]]*\*/ { next }
    /^[[:space:]]*\/\*/ { next }
    {
        line = $0
        sub(/\/\/.*$/, "", line)
        while (match(line, /(^|[^a-zA-Z0-9_])es_[a-z0-9_]+[[:space:]]*\(/)) {
            seg = substr(line, RSTART, RLENGTH)
            sub(/^[^a-zA-Z0-9_]+/, "", seg)
            sub(/[[:space:]]*\($/, "", seg)
            print seg
            line = substr(line, RSTART + RLENGTH)
        }
    }
' "${HEADER_FILES[@]}" | sort -u > "${CUDA_EXPORTS}"

CUDA_TOTAL=$(wc -l < "${CUDA_EXPORTS}" | tr -d ' ')
if [[ "${CUDA_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 es_* exports from ${HEADER_FILE} (extractor broken)" >&2
    exit 2
fi

# Map each C.es_* call in src/cuda/ffi*.v to its enclosing pub fn
FFI_TO_ES="${TMP_DIR}/ffi_to_es.txt"
awk '
    /^pub fn / {
        line = $0
        sub(/^pub fn /, "", line)
        sub(/^\([^)]*\)[ \t]+/, "", line)
        if (match(line, /^[a-zA-Z0-9_]+/)) {
            cur_fn = substr(line, RSTART, RLENGTH)
        } else {
            cur_fn = ""
        }
        next
    }
    /^\}/ {
        cur_fn = ""
        next
    }
    cur_fn != "" && /C\.es_[a-z0-9_]+/ {
        line = $0
        while (match(line, /C\.es_[a-z0-9_]+/)) {
            sym = substr(line, RSTART + 2, RLENGTH - 2)
            print sym "\t" cur_fn
            line = substr(line, RSTART + RLENGTH)
        }
    }
' "${SRC_DIR}"/cuda/ffi*.v | sort -u > "${FFI_TO_ES}"

# Find all es_* symbols invoked as calls inside kernels/cuda/**/*.cu (excluding definitions/comments/declarations)
CU_INTERNAL_CALLS="${TMP_DIR}/cu_internal_calls.txt"
(rg --no-filename --no-line-number --glob '*.cu' --glob '*.cuh' \
    '\bes_[a-z0-9_]+[[:space:]]*\(' "${CUDA_DIR}" || true) \
    | awk '
        /^[[:space:]]*\/\// { next }
        /^[[:space:]]*\*/ { next }
        /^[[:space:]]*\/\*/ { next }
        /^[[:space:]]*(extern[[:space:]]+"C"[[:space:]]+)?(static[[:space:]]+)?(inline[[:space:]]+)?(const[[:space:]]+)?(es_status_t|int|int32_t|int64_t|uint32_t|uint64_t|void|float|double|bool)[[:space:]]+\*?[[:space:]]*es_[a-z0-9_]+[[:space:]]*\(/ { next }
        {
            line = $0
            sub(/\/\/.*$/, "", line)
            while (match(line, /(^|[^a-zA-Z0-9_])es_[a-z0-9_]+[[:space:]]*\(/)) {
                seg = substr(line, RSTART, RLENGTH)
                sub(/^[^a-zA-Z0-9_]+/, "", seg)
                sub(/[[:space:]]*\($/, "", seg)
                print seg
                line = substr(line, RSTART + RLENGTH)
            }
        }
    ' | sort -u > "${CU_INTERNAL_CALLS}"

CUDA_UNWIRED="${TMP_DIR}/cuda_unwired.txt"
awk -v ffi_live_file="${FFI_LIVE_NAMES}" \
    -v ffi_map_file="${FFI_TO_ES}" \
    -v direct_c_file="${PROD_DIRECT_C_ES}" \
    -v cu_calls_file="${CU_INTERNAL_CALLS}" '
    BEGIN {
        while ((getline fn < ffi_live_file) > 0) {
            ffi_live[fn] = 1
        }
        close(ffi_live_file)
        while ((getline line < ffi_map_file) > 0) {
            split(line, a, "\t")
            if (a[2] in ffi_live) {
                es_via_live_ffi[a[1]] = 1
            }
        }
        close(ffi_map_file)
        while ((getline s < direct_c_file) > 0) {
            direct_c[s] = 1
        }
        close(direct_c_file)
        while ((getline s < cu_calls_file) > 0) {
            cu_called[s] = 1
        }
        close(cu_calls_file)
    }
    {
        sym = $1
        if ((sym in es_via_live_ffi) || (sym in direct_c) || (sym in cu_called)) {
            next
        }
        print sym
    }
' "${CUDA_EXPORTS}" > "${CUDA_UNWIRED}"

CUDA_UNWIRED_COUNT=$(wc -l < "${CUDA_UNWIRED}" | tr -d ' ')

# ---------------------------------------------------------------------------
# 3. Extract all fields of RuntimeConfig in src/config/runtime_config.v
# ---------------------------------------------------------------------------
CFG_FIELDS="${TMP_DIR}/cfg_fields.txt"
awk '
    /^pub struct RuntimeConfig \{/ { in_s = 1; next }
    in_s && /^\}/ { in_s = 0; exit }
    in_s && /^[ \t]+[a-z][a-z0-9_]*[ \t]+/ {
        if ($1 != "pub" && $1 != "mut:") {
            print $1
        }
    }
' "${CONFIG_FILE}" > "${CFG_FIELDS}"

CFG_TOTAL=$(wc -l < "${CFG_FIELDS}" | tr -d ' ')
if [[ "${CFG_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 RuntimeConfig fields from ${CONFIG_FILE} (extractor broken)" >&2
    exit 2
fi

# Also map fields read inside live helper pub fns of runtime_config.v
# (excluding serialization, validation, and knob-mutation boilerplate).
CFG_HELPER_READS="${TMP_DIR}/cfg_helper_reads.txt"
awk -v calls_file="${PROD_SRC_CALLS}" '
    BEGIN {
        while ((getline c < calls_file) > 0) {
            called[c] = 1
        }
        close(calls_file)
        skip["new_config_store"] = 1
        skip["knob_json_value"] = 1
        skip["knobs_json"] = 1
        skip["validate_config"] = 1
        skip["apply_knob_locked"] = 1
        skip["update_knobs"] = 1
    }
    /^pub fn / {
        line = $0
        sub(/^pub fn /, "", line)
        sub(/^\([^)]*\)[ \t]+/, "", line)
        if (match(line, /^[a-zA-Z0-9_]+/)) {
            cur_fn = substr(line, RSTART, RLENGTH)
        } else {
            cur_fn = ""
        }
        next
    }
    /^\}/ {
        cur_fn = ""
        next
    }
    cur_fn != "" && !(cur_fn in skip) && (cur_fn in called) {
        line = $0
        sub(/\/\/.*$/, "", line)
        while (match(line, /\.[a-z][a-z0-9_]*/)) {
            fld = substr(line, RSTART + 1, RLENGTH - 1)
            rest = substr(line, RSTART + RLENGTH)
            if (rest !~ /^[[:space:]]*=([^=]|$)/) {
                print fld
            }
            line = rest
        }
    }
' "${CONFIG_FILE}" | sort -u > "${CFG_HELPER_READS}"

CFG_UNWIRED="${TMP_DIR}/cfg_unwired.txt"
: > "${CFG_UNWIRED}"

while IFS= read -r fld; do
    if grep -qxF "${fld}" "${CFG_HELPER_READS}"; then
        continue
    fi
    reads=$( (rg --no-filename --no-line-number \
        --glob '*.v' --glob '!*_test.v' \
        --glob '!runtime_config.v' --glob '!knob_descriptors.v' \
        "\.${fld}\b" "${SRC_DIR}" || true) \
        | grep -Ev '^[[:space:]]*//' \
        | grep -Ev "\.${fld}[[:space:]]*=([^=]|$)" || true )
    if [[ -z "${reads}" ]]; then
        echo "${fld}" >> "${CFG_UNWIRED}"
    fi
done < "${CFG_FIELDS}"

CFG_UNWIRED_COUNT=$(wc -l < "${CFG_UNWIRED}" | tr -d ' ')

# ---------------------------------------------------------------------------
# 6. Production-Only Reachability of Model Entrypoints (Zero Test-Only Wiring)
# ---------------------------------------------------------------------------
MODEL_EPS="${TMP_DIR}/model_entrypoints.txt"
extract_model_entrypoints "${SRC_DIR}" > "${MODEL_EPS}"
MODEL_EP_TOTAL=$(wc -l < "${MODEL_EPS}" | tr -d ' ')
if [[ "${MODEL_EP_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 model entrypoints from ${SRC_DIR}/model/*.v (extractor broken)" >&2
    exit 2
fi

MODEL_EP_UNWIRED="${TMP_DIR}/model_entrypoints_unwired.txt"
check_model_entrypoints_unwired "${SRC_DIR}" "${MODEL_EPS}" > "${MODEL_EP_UNWIRED}"
MODEL_EP_UNWIRED_COUNT=$(wc -l < "${MODEL_EP_UNWIRED}" | tr -d ' ')

TOTAL_UNWIRED=$(( CUDA_UNWIRED_COUNT + FFI_UNWIRED_COUNT + CFG_UNWIRED_COUNT + MODEL_EP_UNWIRED_COUNT ))

# ---------------------------------------------------------------------------
# 4. Static Watchdogs: zero .py, zero sleep in scripts, no-fork, no managed, ISA guard
# ---------------------------------------------------------------------------
WATCHDOG_FAILS=0
WATCHDOG_REPORT="${TMP_DIR}/watchdog_report.txt"
: > "${WATCHDOG_REPORT}"

# 4a. Zero .py files in repository
PY_FILES="$(find "${REPO_ROOT}" -maxdepth 5 -name '*.py' -not -path '*/.git/*' -not -path '*/build/*' || true)"
if [[ -n "${PY_FILES}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] forbidden .py files detected:\n%s\n' "${PY_FILES}" >> "${WATCHDOG_REPORT}"
fi

# 4b. Zero sleep invocations in scripts/*.sh and scripts/bench/*.sh (excluding comments)
SLEEP_HITS="$( (rg -n '^[[:space:]]*sleep[[:space:]]|[;&|][[:space:]]*sleep[[:space:]]+[0-9]' "${REPO_ROOT}/scripts" --glob '*.sh' || true) | grep -Ev ':[0-9]+:[[:space:]]*#' || true )"
if [[ -n "${SLEEP_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] forbidden sleep command in scripts/*.sh:\n%s\n' "${SLEEP_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4c. No raw C.fork() in production src/ (CUDA context corruption hazard)
FORK_HITS="$( (rg -n '\bC\.fork\s*\(' "${SRC_DIR}" --glob '*.v' --glob '!*_test.v' || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true )"
if [[ -n "${FORK_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] raw C.fork() in production src/:\n%s\n' "${FORK_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4d. Zero cudaMallocManaged in kernels/cuda/
MANAGED_HITS="$( (rg -n '\bcudaMallocManaged\s*\(' "${CUDA_DIR}" --glob '*.cu' --glob '*.cuh' || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true )"
if [[ -n "${MANAGED_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] cudaMallocManaged found in kernels/cuda/:\n%s\n' "${MANAGED_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4e. ISA guard: es_l2_hint.cuh must guard L2::cache_hint on CUDA version / __CUDA_ARCH__
L2_HINT_FILE="${CUDA_DIR}/common/es_l2_hint.cuh"
if [[ -f "${L2_HINT_FILE}" ]]; then
    if ! grep -q '__CUDA_ARCH__' "${L2_HINT_FILE}"; then
        WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
        printf '  [FAIL] ISA guard missing __CUDA_ARCH__ in %s\n' "${L2_HINT_FILE}" >> "${WATCHDOG_REPORT}"
    fi
fi

# 4f. Zero empty-struct mode:0 no-op dispatcher calls in non-test src/
EMPTY_DISPATCH_HITS="$(check_empty_struct_dispatch "${SRC_DIR}")"
if [[ -n "${EMPTY_DISPATCH_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] empty-struct no-op dispatcher call in production src/:\n%s\n' "${EMPTY_DISPATCH_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4g. HostKvStreamPool must not be write-only (put_page without get_page*)
HOST_KV_WO_HITS="$(check_host_kv_write_only "${SRC_DIR}")"
if [[ -n "${HOST_KV_WO_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] HostKvStreamPool.put_page called without get_page* reader in production src/:\n%s\n' "${HOST_KV_WO_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4h. Optional live kernel-coverage watchdog
if [[ -n "${LIVE_COVERAGE_URL}" ]]; then
    COV_JSON="${TMP_DIR}/live_cov.json"
    COV_CODE="$(curl -sS --max-time 15 -o "${COV_JSON}" -w '%{http_code}' "${LIVE_COVERAGE_URL%/}/debug/kernel-coverage" || printf '000')"
    if [[ "${COV_CODE}" != "200" ]]; then
        WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
        printf '  [FAIL] live kernel-coverage HTTP %s from %s\n' "${COV_CODE}" "${LIVE_COVERAGE_URL}" >> "${WATCHDOG_REPORT}"
    else
        LIVE_FAULTS="$(jq -r '.faulted_jobs // 0' "${COV_JSON}" 2>/dev/null || echo -1)"
        LIVE_GMISS="$(jq -r '.graph_misses // 0' "${COV_JSON}" 2>/dev/null || echo -1)"
        if [[ "${LIVE_FAULTS}" != "0" || "${LIVE_GMISS}" != "0" ]]; then
            WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
            printf '  [FAIL] live kernel-coverage unhealthy: faulted_jobs=%s graph_misses=%s\n' "${LIVE_FAULTS}" "${LIVE_GMISS}" >> "${WATCHDOG_REPORT}"
        fi
    fi
fi

# 4i. Check 7: Contradictory gate & pipeline wiring watchdog
CONTRADICT_HITS="$(check_contradictory_gates "${SRC_DIR}")"
if [[ -n "${CONTRADICT_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] Check 7 contradictory/unwired pipeline gate:\n%s\n' "${CONTRADICT_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4j. Check 8: Whole-repo pub fn dead-code ratchet across ALL src/ modules
REPO_PUB_UNWIRED="${TMP_DIR}/repo_pub_unwired.txt"
scan_repo_pub_fn_unwired "${SRC_DIR}" "${REPO_PUB_UNWIRED}"
REPO_PUB_UNWIRED_COUNT="$(wc -l < "${REPO_PUB_UNWIRED}" | tr -d ' ')"
RATCHET_FILE="${REPO_ROOT}/scripts/wiring_ratchet.baseline"
RATCHET_BREACHES="${TMP_DIR}/ratchet_breaches.txt"
: > "${RATCHET_BREACHES}"
if [[ -f "${RATCHET_FILE}" ]]; then
    while read -r mod max_allowed; do
        [[ -n "${mod}" && "${mod:0:1}" != "#" ]] || continue
        cur_cnt="$(awk -v m="${mod}" '$1 == m { c++ } END { print c + 0 }' "${REPO_PUB_UNWIRED}")"
        if [[ "${cur_cnt}" -gt "${max_allowed}" ]]; then
            printf '  [ALARM] module src/%s unwired pub fn=%s exceeds ratchet ceiling=%s\n' "${mod}" "${cur_cnt}" "${max_allowed}" >> "${RATCHET_BREACHES}"
        fi
    done < "${RATCHET_FILE}"
fi
if [[ -s "${RATCHET_BREACHES}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    cat "${RATCHET_BREACHES}" >> "${WATCHDOG_REPORT}"
fi

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
echo "=== check_zero_unwired.sh ==="
echo "Repo: ${REPO_ROOT}"
echo "CUDA es_* exports (kernels/include/es_kernels.h): ${CUDA_UNWIRED_COUNT} unwired / ${CUDA_TOTAL} total"
echo "FFI pub fn wrappers (src/cuda/ffi*.v):            ${FFI_UNWIRED_COUNT} unwired / ${FFI_TOTAL} total"
echo "RuntimeConfig fields (src/config/runtime_config): ${CFG_UNWIRED_COUNT} unwired / ${CFG_TOTAL} total"
echo "Model entrypoints (src/model/*.v):                ${MODEL_EP_UNWIRED_COUNT} unwired / ${MODEL_EP_TOTAL} total"
echo "Whole-repo pub fn ratchet (all src/* modules):    ${REPO_PUB_UNWIRED_COUNT} unwired (ratchet enforced)"
echo "Static/Live watchdogs (no-py/no-sleep/no-fork/ISA/gates): ${WATCHDOG_FAILS} failures"
echo "TOTAL UNWIRED: ${TOTAL_UNWIRED}"

if [[ "${WATCHDOG_FAILS}" -gt 0 ]]; then
    echo ""
    echo "--- Watchdog Failures (${WATCHDOG_FAILS}) ---"
    cat "${WATCHDOG_REPORT}"
fi

if [[ "${CUDA_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired CUDA es_* exports (${CUDA_UNWIRED_COUNT}) ---"
    sed 's/^/  /' "${CUDA_UNWIRED}"
fi

if [[ "${FFI_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired FFI pub fn wrappers (${FFI_UNWIRED_COUNT}) ---"
    sed "s|${REPO_ROOT}/||g; s/^/  /" "${FFI_UNWIRED}"
fi

if [[ "${CFG_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired RuntimeConfig fields (${CFG_UNWIRED_COUNT}) ---"
    sed 's/^/  /' "${CFG_UNWIRED}"
fi

if [[ "${MODEL_EP_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired Model entrypoints (${MODEL_EP_UNWIRED_COUNT}) ---"
    sed "s|${REPO_ROOT}/||g; s/^/  /" "${MODEL_EP_UNWIRED}"
fi

if [[ "${REPORT_ONLY}" -eq 1 ]]; then
    echo ""
    echo "VERDICT: REPORT-ONLY (exit 0; ${TOTAL_UNWIRED} baseline unwired items detected)"
    exit 0
fi

if [[ "${TOTAL_UNWIRED}" -gt 0 || "${WATCHDOG_FAILS}" -gt 0 ]]; then
    echo "" >&2
    echo "============================================================" >&2
    echo "=== ALARM: UNWIRED / DEAD CODE DETECTED — BUILD BLOCKED ===" >&2
    echo "============================================================" >&2
    echo "VERDICT: RED (${TOTAL_UNWIRED} unwired items, ${WATCHDOG_FAILS} watchdog failures)" >&2
    exit 1
fi

echo ""
echo "VERDICT: GREEN (0 unwired items, 0 watchdog failures)"
exit 0
