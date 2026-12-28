#!/usr/bin/env bash
# check_full_coverage_gate.sh — Enforce zero coverage-exclusion cheating, zero bypass flags,
# execution-trace-backed canonical image ops and agent tools, zero orphaned *_test.v files,
# and kernels/cpu/*.c inventory.
# Pure Bash builtins only; zero dynamic scripting languages; zero bypass flags; supports --self-test.
set -euo pipefail

TMP_DIR=""
TRACE_FILE=""
TRACE_TOOLS_FILE=""
TRACE_ROUTES_FILE=""
BG_DIR=""
OPS_PID=""
TOOLS_PID=""
ROUTES_PID=""
LC_PID=""
wait_bg_pid() {
    local pid="$1"
    [[ -n "${pid}" ]] || return 0
    local rc=0
    if wait "${pid}"; then
        rc=0
    else
        rc=$?
    fi
    return "${rc}"
}
cleanup() {
    if [[ -n "${OPS_PID}" ]]; then
        if wait_bg_pid "${OPS_PID}"; then :; fi
        OPS_PID=""
    fi
    if [[ -n "${TOOLS_PID}" ]]; then
        if wait_bg_pid "${TOOLS_PID}"; then :; fi
        TOOLS_PID=""
    fi
    if [[ -n "${ROUTES_PID}" ]]; then
        if wait_bg_pid "${ROUTES_PID}"; then :; fi
        ROUTES_PID=""
    fi
    if [[ -n "${LC_PID}" ]]; then
        if wait_bg_pid "${LC_PID}"; then :; fi
        LC_PID=""
    fi
    if [[ -n "${BG_DIR}" && -d "${BG_DIR}" ]]; then
        rm -rf "${BG_DIR}"
        BG_DIR=""
    fi
    if [[ -n "${TRACE_FILE}" && -f "${TRACE_FILE}" ]]; then
        rm -f "${TRACE_FILE}"
        TRACE_FILE=""
    fi
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
        TMP_DIR=""
    fi
}
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
STRICT_ALL_C=1
COVERAGE_REPORT=""
PROVIDED_TRACE_FILE=""
SELF_TEST=0

usage() {
    cat <<'EOF'
Usage: check_full_coverage_gate.sh [--repo PATH] [--coverage-report PATH] [--trace-file PATH] [--strict-all-c] [--self-test]
  --repo PATH             Repository root to inspect (default: parent of scripts/)
  --coverage-report PATH  Saved output from check_line_coverage.sh containing LINE_COVERAGE/EXECUTED_LINES
  --trace-file PATH       Live ES_COV_TRACE_FILE emitted by cpu_src (skips redundant test runs; checks 1..7 stay fail-closed)
  --strict-all-c          Hard-fail if ANY kernels/cpu/*.c file is unmeasured (default: ON)
  --self-test             Run positive control + sabotage RED proofs in an isolated temp dir
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2
            ;;
        --coverage-report)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --coverage-report requires a path" >&2; exit 2; }
            COVERAGE_REPORT="$2"
            shift 2
            ;;
        --trace-file)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --trace-file requires a path" >&2; exit 2; }
            PROVIDED_TRACE_FILE="$2"
            shift 2
            ;;
        --strict-all-c)
            STRICT_ALL_C=1
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "FATAL: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Pure-Bash helpers for collection, scanning, matching, and parsing.
# shellcheck source=lib/full_coverage_helpers.sh
source "${SCRIPT_DIR}/lib/full_coverage_helpers.sh"

init_selftest_fixture() {
    local dir="$1"
    mkdir -p "${dir}/kernels/cpu" "${dir}/src/diffusion" "${dir}/src/server" "${dir}/scripts"
    cat > "${dir}/Makefile" <<'EOF'
build:
	@echo ok
EOF
    cat > "${dir}/kernels/cpu/es_image_ops_cpu.c" <<'EOF'
int es_op_noop(void) { return 0; }
EOF
    cat > "${dir}/kernels/cpu/es_cpu_kernels.c" <<'EOF'
int es_cpu_noop(void) { return 0; }
EOF
    cat > "${dir}/kernels/cpu/es_preproc_kernels.c" <<'EOF'
int es_preproc_noop(void) { return 0; }
EOF
    cat > "${dir}/src/diffusion/image_ops_schema.v" <<'EOF'
module diffusion

pub fn canonical_image_op_schemas() []ImageOpSchemaSpec {
	return [
		ImageOpSchemaSpec{
			op: 'tone.levels', family: 'tone'
		},
		ImageOpSchemaSpec{
			op: 'fx.blur', family: 'fx'
		},
	]
}
EOF
    cat > "${dir}/src/server/image_ops_all_54_test.v" <<'EOF'
module server

fn test_all_ops() {
	assert 'tone.levels'.len > 0
	assert 'fx.blur'.len > 0
}
EOF
    cat > "${dir}/src/server/image_agent_store.v" <<'EOF'
module server

const image_agent_known_tool_names = [
	'list_assets',
	'inspect_result',
]
EOF
    cat > "${dir}/src/server/image_agent_all_tools_test.v" <<'EOF'
module server

fn test_all_tools() {
	assert 'list_assets'.len > 0
	assert 'inspect_result'.len > 0
}
EOF
    cat > "${dir}/src/server/dynamic_http_routes_sweep_test.v" <<'EOF'
module server

fn test_all_routes() {
	assert '/health'.len > 0
}
EOF
    cat > "${dir}/src/server/router_dispatch.v" <<'EOF'
module server

fn (mut h Handler) handle_route(path string) {
	match path {
		/* '/v1/commented-out-single' { return } */
		/*
		'/v1/commented-out-multi' {
			return
		}
		*/
		'/health', '/ping' {
			return
		}
		else {
			if path.starts_with('/v1/models/') {
				return
			}
		}
	}
}
EOF
    cat > "${dir}/src/server/image_routes.v" <<'EOF'
module server

fn (mut h Handler) try_handle_image_route(path string) bool {
	match path {
		'/v1/images/generations' {
			return true
		}
		else {
			if path.starts_with('/v1/images/') {
				return true
			}
		}
	}
	return false
}
EOF
    cat > "${dir}/src/server/compat_routes.v" <<'EOF'
module server

fn (mut h Handler) try_handle_p3_route(path string) bool {
	match path {
		'/v1/completions' {
			return true
		}
		else {
			return false
		}
	}
}
EOF
    cat > "${dir}/src/server/runtime_integrations.v" <<'EOF'
module server

fn (mut h Handler) try_handle_runtime_integration_route(path string) bool {
	match path {
		'/v1/runtime/status' {
			return true
		}
		else {
			return false
		}
	}
}
EOF
    cat > "${dir}/scripts/check_compliance.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "ok"
EOF
    cat > "${dir}/scripts/fast_verify.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
list_tests=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) repo_root="$2"; shift 2 ;;
        --list-tests) list_tests=1; shift ;;
        *) shift ;;
    esac
done
if [[ "${list_tests}" -eq 1 ]]; then
    shopt -s globstar nullglob
    (
        cd "${repo_root}"
        for f in src/**/*_test.v; do
            [[ -f "${f}" ]] && printf '%s\n' "${f}"
        done
    )
    exit 0
fi
local -a required_tests=(
    "src/server/dynamic_http_routes_sweep_test.v"
    "src/server/image_ops_all_54_test.v"
    "src/server/image_agent_all_tools_test.v"
)
EOF
    cat > "${dir}/coverage_report.txt" <<'EOF'
LINE_COVERAGE target=kernels/cpu/es_image_ops_cpu.c tests=src/diffusion/image_ops_exec_test.v
EXECUTED_LINES: 85
TOTAL_EXECUTABLE_LINES: 100
COVERAGE_PCT: 85.00%
LINE_COVERAGE target=kernels/cpu/es_cpu_kernels.c tests=src/model/cpu_gemv_proof_test.v
EXECUTED_LINES: 36
TOTAL_EXECUTABLE_LINES: 40
COVERAGE_PCT: 90.00%
LINE_COVERAGE target=kernels/cpu/es_preproc_kernels.c tests=src/diffusion/preproc_neural_test.v
EXECUTED_LINES: 45
TOTAL_EXECUTABLE_LINES: 50
COVERAGE_PCT: 90.00%
EOF
    cat > "${dir}/scripts/check_line_coverage.sh" <<'EOF'
#!/usr/bin/env bash
echo "LINE_COVERAGE target=kernels/cpu/es_image_ops_cpu.c tests=src/diffusion/image_ops_exec_test.v"
echo "EXECUTED_LINES: 42"
EOF
    chmod +x "${dir}/scripts/check_compliance.sh" "${dir}/scripts/fast_verify.sh" "${dir}/scripts/check_line_coverage.sh"
}

run_self_test() {
    local self_bin="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_full_cov_selftest.XXXXXX")"

    local pos_dir="${TMP_DIR}/pos"
    local sab_excl_dir="${TMP_DIR}/sab_excl"
    local sab_bypass_dir="${TMP_DIR}/sab_bypass"
    local sab_op_dir="${TMP_DIR}/sab_op"
    local sab_tool_dir="${TMP_DIR}/sab_tool"
    local sab_route_dir="${TMP_DIR}/sab_route"
    local sab_c_dir="${TMP_DIR}/sab_c"
    local fake_bin="${TMP_DIR}/bin"
    mkdir -p "${fake_bin}"

    init_selftest_fixture "${pos_dir}"
    init_selftest_fixture "${sab_excl_dir}"
    init_selftest_fixture "${sab_bypass_dir}"
    init_selftest_fixture "${sab_op_dir}"
    init_selftest_fixture "${sab_tool_dir}"
    init_selftest_fixture "${sab_route_dir}"
    init_selftest_fixture "${sab_c_dir}"

    # Fake `v` test runner that emits OP_COV / TOOL_COV / ROUTE_COV lines from fixture trace files
    # so self-tests verify execution-trace enforcement rather than lexical string matching.
    cat > "${fake_bin}/v" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
target="${*: -1}"
if [[ -n "${ES_COV_TRACE_FILE:-}" ]]; then
    if [[ "${target}" == *"image_ops_all_54_test.v" ]]; then
        if [[ -f ".selftest_ops_trace" ]]; then
            cat ".selftest_ops_trace" >> "${ES_COV_TRACE_FILE}"
        else
            printf 'OP_COV tone.levels ok\nOP_COV fx.blur ok\n' >> "${ES_COV_TRACE_FILE}"
        fi
    elif [[ "${target}" == *"image_agent_all_tools_test.v" ]]; then
        if [[ -f ".selftest_tools_trace" ]]; then
            cat ".selftest_tools_trace" >> "${ES_COV_TRACE_FILE}"
        else
            printf 'TOOL_COV list_assets ok\nTOOL_COV inspect_result ok\n' >> "${ES_COV_TRACE_FILE}"
        fi
    elif [[ "${target}" == *"dynamic_http_routes_sweep_test.v" ]]; then
        if [[ -f ".selftest_routes_trace" ]]; then
            cat ".selftest_routes_trace" >> "${ES_COV_TRACE_FILE}"
        else
            printf 'ROUTE_COV /health ok\nROUTE_COV /ping ok\nROUTE_COV /v1/models/sweep-test-id ok\nROUTE_COV /v1/images/generations ok\nROUTE_COV /v1/images/sweep-test-id ok\nROUTE_COV /v1/completions ok\nROUTE_COV /v1/runtime/status ok\n' >> "${ES_COV_TRACE_FILE}"
        fi
    fi
fi
exit 0
EOF
    chmod +x "${fake_bin}/v"

    # Inject sabotage patterns without embedding literal tokens in this script body.
    local excl_tok="GCOV""_EXCL_LINE"
    local bypass_tok="SK""IP_TEST"
    printf '/* %s */\n' "${excl_tok}" >> "${sab_excl_dir}/kernels/cpu/es_image_ops_cpu.c"
    printf '%s=1\n' "${bypass_tok}" >> "${sab_bypass_dir}/scripts/fast_verify.sh"
    # Keep both op/tool names lexically present in the test files, but omit trace lines.
    printf 'OP_COV tone.levels ok\n' > "${sab_op_dir}/.selftest_ops_trace"
    printf 'TOOL_COV list_assets ok\n' > "${sab_tool_dir}/.selftest_tools_trace"
    # Omit exactly 1 route (/v1/images/sweep-test-id) from the trace.
    printf 'ROUTE_COV /health ok\nROUTE_COV /ping ok\nROUTE_COV /v1/models/sweep-test-id ok\nROUTE_COV /v1/images/generations ok\nROUTE_COV /v1/completions ok\nROUTE_COV /v1/runtime/status ok\n' > "${sab_route_dir}/.selftest_routes_trace"

    local test_path="${fake_bin}:${PATH}"

    local pos_rc=0 pos_out=""
    pos_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" 2>&1)" || pos_rc=$?
    if [[ "${pos_rc}" -ne 0 ]] || ! output_has_line_exact "${pos_out}" "VERDICT: GREEN"; then
        echo "SELF-TEST FAIL [positive]: expected exit 0 and VERDICT: GREEN (rc=${pos_rc})" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [positive]: clean fixture exited 0 (VERDICT: GREEN)"

    local s1_rc=0 s1_out=""
    s1_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_excl_dir}" --coverage-report "${sab_excl_dir}/coverage_report.txt" 2>&1)" || s1_rc=$?
    if [[ "${s1_rc}" -ne 1 ]] || ! output_contains_fixed "${s1_out}" "FAIL [check1:no-coverage-excl]"; then
        echo "SELF-TEST FAIL [sabotage:excl]: expected exit 1 with check1 failure (rc=${s1_rc})" >&2
        printf '%s\n' "${s1_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:excl]: injected exclusion marker exited 1"

    local s2_rc=0 s2_out=""
    s2_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_bypass_dir}" --coverage-report "${sab_bypass_dir}/coverage_report.txt" 2>&1)" || s2_rc=$?
    if [[ "${s2_rc}" -ne 1 ]] || ! output_contains_fixed "${s2_out}" "FAIL [check2:no-bypass-flags]"; then
        echo "SELF-TEST FAIL [sabotage:bypass]: expected exit 1 with check2 failure (rc=${s2_rc})" >&2
        printf '%s\n' "${s2_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:bypass]: injected bypass flag exited 1"

    local s3_rc=0 s3_out=""
    s3_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_op_dir}" --coverage-report "${sab_op_dir}/coverage_report.txt" 2>&1)" || s3_rc=$?
    if [[ "${s3_rc}" -ne 1 ]] || ! output_contains_fixed "${s3_out}" "FAIL [check3:all-canonical-ops]"; then
        echo "SELF-TEST FAIL [sabotage:missing-op-trace]: expected exit 1 with check3 failure (rc=${s3_rc})" >&2
        printf '%s\n' "${s3_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:missing-op-trace]: missing OP_COV trace line exited 1"

    local s3b_rc=0 s3b_out=""
    s3b_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_tool_dir}" --coverage-report "${sab_tool_dir}/coverage_report.txt" 2>&1)" || s3b_rc=$?
    if [[ "${s3b_rc}" -ne 1 ]] || ! output_contains_fixed "${s3b_out}" "FAIL [check4:all-agent-tools]"; then
        echo "SELF-TEST FAIL [sabotage:missing-tool-trace]: expected exit 1 with check4 failure (rc=${s3b_rc})" >&2
        printf '%s\n' "${s3b_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:missing-tool-trace]: missing TOOL_COV trace line exited 1"

    local s3c_rc=0 s3c_out=""
    s3c_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_route_dir}" --coverage-report "${sab_route_dir}/coverage_report.txt" 2>&1)" || s3c_rc=$?
    if [[ "${s3c_rc}" -ne 1 ]] || ! output_contains_fixed "${s3c_out}" "FAIL [check7:all-http-routes]" || ! output_contains_fixed "${s3c_out}" "/v1/images/sweep-test-id"; then
        echo "SELF-TEST FAIL [sabotage:missing-route-trace]: expected exit 1 with check7 failure naming /v1/images/sweep-test-id (rc=${s3c_rc})" >&2
        printf '%s\n' "${s3c_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:missing-route-trace]: dropping 1 route (/v1/images/sweep-test-id) exited 1 naming the missing route"

    local partial_cov="${sab_c_dir}/coverage_partial.txt"
    cat > "${partial_cov}" <<'EOF'
LINE_COVERAGE target=kernels/cpu/es_image_ops_cpu.c tests=src/diffusion/image_ops_exec_test.v
EXECUTED_LINES: 42
LINE_COVERAGE target=kernels/cpu/es_cpu_kernels.c tests=src/model/cpu_gemv_proof_test.v
EXECUTED_LINES: 18
EOF
    local s4_rc=0 s4_out=""
    s4_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_c_dir}" --coverage-report "${partial_cov}" 2>&1)" || s4_rc=$?
    if [[ "${s4_rc}" -ne 1 ]] || ! output_contains_fixed "${s4_out}" "FAIL [check6:cpu-c-inventory]"; then
        echo "SELF-TEST FAIL [sabotage:strict-all-c]: expected exit 1 with check6 failure under default STRICT_ALL_C=1 (rc=${s4_rc})" >&2
        printf '%s\n' "${s4_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:strict-all-c]: unmeasured C file failed closed under default STRICT_ALL_C=1 (exited 1)"

    local zero_cov="${sab_c_dir}/coverage_zero.txt"
    cat > "${zero_cov}" <<'EOF'
LINE_COVERAGE target=kernels/cpu/es_image_ops_cpu.c tests=src/diffusion/image_ops_exec_test.v
EXECUTED_LINES: 0
TOTAL_EXECUTABLE_LINES: 100
EOF
    local s5_rc=0 s5_out=""
    s5_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_c_dir}" --coverage-report "${zero_cov}" 2>&1)" || s5_rc=$?
    if [[ "${s5_rc}" -ne 1 ]] || ! output_contains_fixed "${s5_out}" "FAIL [check6:cpu-c-inventory]"; then
        echo "SELF-TEST FAIL [sabotage:zero-exec-lines]: expected exit 1 with check6 failure (rc=${s5_rc})" >&2
        printf '%s\n' "${s5_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:zero-exec-lines]: 0 executed lines failed closed (exited 1)"

    local zero_tot_cov="${sab_c_dir}/coverage_zero_total.txt"
    cat > "${zero_tot_cov}" <<'EOF'
LINE_COVERAGE target=kernels/cpu/es_image_ops_cpu.c tests=src/diffusion/image_ops_exec_test.v
EXECUTED_LINES: 85
TOTAL_EXECUTABLE_LINES: 0
LINE_COVERAGE target=kernels/cpu/es_cpu_kernels.c tests=src/model/cpu_gemv_proof_test.v
EXECUTED_LINES: 36
TOTAL_EXECUTABLE_LINES: 40
LINE_COVERAGE target=kernels/cpu/es_preproc_kernels.c tests=src/diffusion/preproc_neural_test.v
EXECUTED_LINES: 45
TOTAL_EXECUTABLE_LINES: 50
EOF
    local s6_rc=0 s6_out=""
    s6_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_c_dir}" --coverage-report "${zero_tot_cov}" 2>&1)" || s6_rc=$?
    if [[ "${s6_rc}" -ne 1 ]] || ! output_contains_fixed "${s6_out}" "FAIL [check6:cpu-c-inventory]"; then
        echo "SELF-TEST FAIL [sabotage:zero-total-lines]: expected exit 1 with check6 failure (rc=${s6_rc})" >&2
        printf '%s\n' "${s6_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:zero-total-lines]: TOTAL_EXECUTABLE_LINES=0 failed closed (exited 1)"

    local low_pct_cov="${sab_c_dir}/coverage_low_pct.txt"
    cat > "${low_pct_cov}" <<'EOF'
LINE_COVERAGE target=kernels/cpu/es_image_ops_cpu.c tests=src/diffusion/image_ops_exec_test.v
EXECUTED_LINES: 79
TOTAL_EXECUTABLE_LINES: 100
LINE_COVERAGE target=kernels/cpu/es_cpu_kernels.c tests=src/model/cpu_gemv_proof_test.v
EXECUTED_LINES: 36
TOTAL_EXECUTABLE_LINES: 40
LINE_COVERAGE target=kernels/cpu/es_preproc_kernels.c tests=src/diffusion/preproc_neural_test.v
EXECUTED_LINES: 45
TOTAL_EXECUTABLE_LINES: 50
EOF
    local s7_rc=0 s7_out=""
    s7_out="$(PATH="${test_path}" V="${fake_bin}/v" bash "${self_bin}" --repo "${sab_c_dir}" --coverage-report "${low_pct_cov}" 2>&1)" || s7_rc=$?
    if [[ "${s7_rc}" -ne 1 ]] || ! output_contains_fixed "${s7_out}" "FAIL [check6:cpu-c-inventory]" || ! output_contains_fixed "${s7_out}" "80.0%"; then
        echo "SELF-TEST FAIL [sabotage:low-coverage-pct]: expected exit 1 with check6 80.0% threshold failure (rc=${s7_rc})" >&2
        printf '%s\n' "${s7_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage:low-coverage-pct]: 79.00% < 80.0% failed closed (exited 1)"

    _fc_run_trace_file_selftest "${self_bin}" "${pos_dir}" "${TMP_DIR}" "${test_path}" "${fake_bin}/v" || exit 1

    echo "SELF-TEST VERDICT: GREEN"
    exit 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
fi

[[ -d "${REPO_ROOT}" ]] || { echo "FATAL: repo root not found: ${REPO_ROOT}" >&2; exit 2; }
if [[ -n "${PROVIDED_TRACE_FILE}" && ( ! -f "${PROVIDED_TRACE_FILE}" || ! -s "${PROVIDED_TRACE_FILE}" ) ]]; then
    echo "FAIL [trace-file] missing or empty --trace-file: ${PROVIDED_TRACE_FILE}" >&2
    exit 1
fi

FC_CACHE_HASH=""
FC_TREE_HASH=""
FC_OPS_HASH=""
FC_TOOLS_HASH=""
FC_ROUTES_HASH=""
_fc_self_hash=""
FC_CAP_OUT=""
FC_CAP_DIR=""
_fc_root_abs="$(cd "${REPO_ROOT}" && pwd)"
if [[ -f "${_fc_root_abs}/scripts/lib/cpu_budget.sh" ]]; then
    # shellcheck source=lib/cpu_budget.sh
    source "${_fc_root_abs}/scripts/lib/cpu_budget.sh"
fi
_fc_run_lowprio() {
    if declare -F esv_run_lowprio >/dev/null 2>&1; then
        esv_run_lowprio "$@"
    else
        nice -n 15 "$@"
    fi
}
_fc_trace_max_jobs() {
    local j=3
    if [[ -n "${ESV_COV_JOBS:-}" && "${ESV_COV_JOBS}" =~ ^[0-9]+$ && "${ESV_COV_JOBS}" -ge 1 ]]; then
        j="${ESV_COV_JOBS}"
    elif declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
        j="$(esv_max_cpu_jobs)"
    fi
    if (( j > 3 )); then j=3; fi
    if (( j < 1 )); then j=1; fi
    printf '%d\n' "${j}"
}
_fc_suite_hash_from_shared() {
    local prefix="$1"
    local shared_dig="$2"
    local kernels_dig="$3"
    shift 3
    local ef extra_dig=""
    extra_dig="$(
        for ef in "$@"; do
            [[ -f "${_fc_root_abs}/${ef}" ]] && printf '%s\0' "${ef}"
        done | gate_cache_hash_nul_stdin "${_fc_root_abs}" "${prefix}_extra"
    )" || return 1
    printf '%s:%s:%s:%s:%s\n' "${prefix}" "${_fc_trace_self_hash}" "${shared_dig}" "${kernels_dig}" "${extra_dig}" | sha256sum | awk '{print $1}'
}
_fc_v_cfg() {
    V_BIN="${V:-$(command -v v 2>/dev/null || echo "${HOME}/.local/bin/v")}"
    _fc_v_real="$(readlink -f "${V_BIN}" 2>/dev/null || printf '%s' "${V_BIN}")"
    _fc_cc_mode="gcc_o0"
    [[ -x "$(dirname "${_fc_v_real}")/thirdparty/tcc/tcc.exe" ]] && _fc_cc_mode="tcc"
    _fc_cache_base="/tmp"
    if [[ -w /dev/shm ]]; then
        _fc_cache_base="/dev/shm"
    elif [[ -n "${TMPDIR:-}" ]]; then
        _fc_cache_base="${TMPDIR}"
    fi
}
if [[ "${SELF_TEST}" -eq 0 && -f "${_fc_root_abs}/scripts/lib/gate_cache.sh" ]]; then
    # shellcheck source=lib/gate_cache.sh
    source "${_fc_root_abs}/scripts/lib/gate_cache.sh"
    if declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        _fc_v_cfg
        _fc_v_ver="$("${V_BIN}" version 2>/dev/null | head -n 1 || printf 'unknown')"
        _fc_v_sha="ABSENT"
        [[ -f "${_fc_v_real}" ]] && _fc_v_sha="$(sha256sum "${_fc_v_real}" 2>/dev/null | awk '{print $1}')"
        _fc_runner_sha="ABSENT"
        [[ -f "${_fc_root_abs}/build/bin/es_test_runner" ]] && _fc_runner_sha="$(sha256sum "${_fc_root_abs}/build/bin/es_test_runner" 2>/dev/null | awk '{print $1}')"
        _fc_trace_files_hash="$(gate_cache_hash_files "${_fc_root_abs}" \
            "scripts/check_full_coverage_gate.sh" \
            "scripts/lib/full_coverage_helpers.sh" \
            "scripts/lib/gate_cache.sh")" || _fc_trace_files_hash=""
        _fc_trace_self_hash=""
        if [[ -n "${_fc_trace_files_hash}" ]]; then
            _fc_trace_self_hash="$(printf '%s|v=%s|%s|runner=%s\n' "${_fc_trace_files_hash}" "${_fc_v_ver}" "${_fc_v_sha:-ABSENT}" "${_fc_runner_sha:-ABSENT}" | sha256sum | awk '{print $1}')" || _fc_trace_self_hash=""
        fi
        _fc_self_hash="$(gate_cache_hash_files "${_fc_root_abs}" \
            "scripts/check_full_coverage_gate.sh" \
            "scripts/lib/full_coverage_helpers.sh" \
            "scripts/lib/gate_cache.sh" \
            "scripts/check_line_coverage.sh" \
            "scripts/lib/line_coverage_helpers.sh" \
            "scripts/fast_verify.sh" \
            "Makefile")" || _fc_self_hash=""
        if [[ -n "${_fc_self_hash}" ]]; then
            _fc_kernels_dig=""
            _fc_shared_srv_dig=""
            if [[ -n "${_fc_trace_self_hash}" ]]; then
                _fc_kernels_dig="$(
                    (
                        cd "${_fc_root_abs}"
                        [[ -d kernels/cpu ]] && find kernels/cpu -type f \( -name '*.c' -o -name '*.h' \) -print0
                        [[ -d kernels/include ]] && find kernels/include -type f -name '*.h' -print0
                    ) | gate_cache_hash_nul_stdin "${_fc_root_abs}" "fc_kernels_v3"
                )" || _fc_kernels_dig=""
                _fc_shared_srv_dig="$(
                    gate_cache_emit_v_pkg_closure_nul "${_fc_root_abs}" "src/server/router_dispatch.v" \
                        | gate_cache_hash_nul_stdin "${_fc_root_abs}" "fc_shared_srv_v3"
                )" || _fc_shared_srv_dig=""
                if [[ -n "${_fc_kernels_dig}" && -n "${_fc_shared_srv_dig}" ]]; then
                    FC_OPS_HASH="$(_fc_suite_hash_from_shared "fc_ops_v3" "${_fc_shared_srv_dig}" "${_fc_kernels_dig}" \
                        "src/server/image_ops_all_54_test.v" "src/diffusion/image_ops_schema.v")" || FC_OPS_HASH=""
                    FC_TOOLS_HASH="$(_fc_suite_hash_from_shared "fc_tools_v3" "${_fc_shared_srv_dig}" "${_fc_kernels_dig}" \
                        "src/server/image_agent_all_tools_test.v" "src/server/image_agent_store.v")" || FC_TOOLS_HASH=""
                    FC_ROUTES_HASH="$(_fc_suite_hash_from_shared "fc_routes_v3" "${_fc_shared_srv_dig}" "${_fc_kernels_dig}" \
                        "src/server/dynamic_http_routes_sweep_test.v" \
                        "src/server/router_dispatch.v" "src/server/image_routes.v" "src/server/compat_routes.v" "src/server/runtime_integrations.v")" || FC_ROUTES_HASH=""
                fi
            fi
            if [[ -n "${_fc_trace_self_hash}" ]]; then
                FC_TREE_HASH="$(
                    (
                        cd "${_fc_root_abs}"
                        [[ -f v.mod ]] && printf 'v.mod\0'
                        [[ -f web/admin.html ]] && printf 'web/admin.html\0'
                        [[ -f web/admin.js ]] && printf 'web/admin.js\0'
                        [[ -d src ]] && find src -type f \( -name '*.v' -o -name '*.c' -o -name '*.h' \) -print0
                        [[ -d tools ]] && find tools -type f -name '*.v' -print0
                        [[ -d kernels ]] && find kernels -type f \( -name '*.c' -o -name '*.h' -o -name '*.cu' -o -name '*.cuh' \) -print0
                        [[ -d scripts ]] && find scripts -type f -name '*.sh' -print0
                    ) | gate_cache_hash_nul_stdin "${_fc_root_abs}" "full_coverage_tree_v4:${_fc_self_hash}:trace=${_fc_trace_self_hash}:strict=${STRICT_ALL_C}"
                )" || FC_TREE_HASH=""
            fi
            if [[ -z "${PROVIDED_TRACE_FILE}" && -n "${_fc_trace_self_hash}" && -n "${FC_TREE_HASH}" ]]; then
                _fc_cov_key=""
                if [[ -z "${COVERAGE_REPORT}" ]]; then
                    _fc_cov_key="live"
                elif [[ -f "${COVERAGE_REPORT}" && -r "${COVERAGE_REPORT}" ]]; then
                    _fc_cov_sha="$(sha256sum "${COVERAGE_REPORT}" 2>/dev/null | awk '{print $1}')" || _fc_cov_sha=""
                    [[ -n "${_fc_cov_sha}" ]] && _fc_cov_key="rep:${_fc_cov_sha}"
                fi
                if [[ -n "${_fc_cov_key}" ]]; then
                    FC_CACHE_HASH="$(printf 'fc_v3:%s:%s:%s\n' "${FC_TREE_HASH}" "${_fc_trace_self_hash}" "${_fc_cov_key}" | sha256sum | awk '{print $1}')" || FC_CACHE_HASH=""
                    if [[ -n "${FC_CACHE_HASH}" ]] && gate_cache_try_hit "${_fc_root_abs}" "full_coverage_gate" "${FC_CACHE_HASH}"; then
                        exit 0
                    fi
                fi
            fi
        fi
    fi
fi

if [[ -n "${FC_CACHE_HASH}" ]]; then
    FC_CAP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_fc_cap.XXXXXX")"
    FC_CAP_OUT="${FC_CAP_DIR}/stdout"
    exec 3>&1
    exec > "${FC_CAP_OUT}"
fi

FAILURES=0

# --- Check 1: Zero coverage exclusion cheating in kernels/ and src/ ---
EXCL_PAT='GCOV''_EXCL|LCOV''_EXCL'
excl_hits=""
excl_rc=1
excl_targets=()
[[ -d "${REPO_ROOT}/kernels" ]] && excl_targets+=("${REPO_ROOT}/kernels")
[[ -d "${REPO_ROOT}/src" ]] && excl_targets+=("${REPO_ROOT}/src")
if [[ "${#excl_targets[@]}" -gt 0 ]]; then
    excl_rc=0
    scan_paths_regex excl_targets "${EXCL_PAT}" || excl_rc=$?
    if (( ${#MATCH_LINES[@]} > 0 )); then
        excl_hits="$(printf '%s\n' "${MATCH_LINES[@]}")"
    fi
fi
if [[ "${excl_rc}" -ge 2 ]]; then
    echo "FAIL [check1:no-coverage-excl] search error (rc=${excl_rc}) scanning kernels/ and src/" >&2
    FAILURES=$((FAILURES + 1))
elif [[ "${excl_rc}" -eq 0 && -n "${excl_hits}" ]]; then
    echo "FAIL [check1:no-coverage-excl] forbidden exclusion markers found in kernels/ or src/:" >&2
    printf '%s\n' "${excl_hits}" >&2
    FAILURES=$((FAILURES + 1))
else
    echo "PASS [check1:no-coverage-excl] 0 forbidden exclusion markers in kernels/ and src/"
fi

# --- Check 2: Zero bypass flags in Makefile, all scripts/**/*.sh, and self ---
BYPASS_PAT='(^|[^A-Za-z0-9_])SK''IP_[A-Z0-9_]+'
COUNTER_PAT='\bSK''IP_CNT\b'
COUNTER_TOKEN='SK''IP_CNT'
self_path="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
bypass_files=()
[[ -f "${REPO_ROOT}/Makefile" ]] && bypass_files+=("${REPO_ROOT}/Makefile")
self_included=0
if [[ -d "${REPO_ROOT}/scripts" ]]; then
    _script_abs=()
    list_entries_ordered "${REPO_ROOT}/scripts" _script_abs f
    for _sf in "${_script_abs[@]}"; do
        _sbase="${_sf##*/}"
        [[ "${_sbase}" == *.sh ]] || continue
        rel="${_sf#"${REPO_ROOT}/"}"
        case "${rel}" in
            *_self_test.sh|*_selftest.sh) continue ;;
        esac
        bypass_files+=("${_sf}")
        [[ "${_sf}" == "${self_path}" ]] && self_included=1
    done
fi
if [[ "${self_included}" -eq 0 && -f "${self_path}" ]]; then
    bypass_files+=("${self_path}")
fi
bypass_hits=""
bypass_raw=""
bypass_rc=0
if [[ "${#bypass_files[@]}" -gt 0 ]]; then
    scan_paths_regex bypass_files "${BYPASS_PAT}" || bypass_rc=$?
    if [[ "${bypass_rc}" -eq 0 ]] && (( ${#MATCH_LINES[@]} > 0 )); then
        bypass_raw="$(printf '%s\n' "${MATCH_LINES[@]}")"
        if [[ -n "${bypass_raw}" ]]; then
            _filtered_lines=()
            _bl=""
            while IFS= read -r _bl || [[ -n "${_bl}" ]]; do
                if [[ ! "${_bl}" =~ ^[^:]+:[0-9]+:[[:space:]]*# ]]; then
                    _filtered_lines+=("${_bl}")
                fi
            done <<< "${bypass_raw}"
            if (( ${#_filtered_lines[@]} > 0 )); then
                _hit_lines=()
                for _bl in "${_filtered_lines[@]}"; do
                    _mod="$(remove_word_token "${_bl}" "${COUNTER_TOKEN}")"
                    if [[ "${_mod}" =~ ${BYPASS_PAT} ]]; then
                        _hit_lines+=("${_mod}")
                    fi
                done
                if (( ${#_hit_lines[@]} > 0 )); then
                    bypass_hits="$(printf '%s\n' "${_hit_lines[@]}")"
                fi
            fi
        fi
    fi
fi
if [[ "${bypass_rc}" -ge 2 ]]; then
    echo "FAIL [check2:no-bypass-flags] search error (rc=${bypass_rc}) scanning ${#bypass_files[@]} file(s)" >&2
    FAILURES=$((FAILURES + 1))
elif [[ -n "${bypass_hits}" ]]; then
    echo "FAIL [check2:no-bypass-flags] forbidden bypass flags found:" >&2
    printf '%s\n' "${bypass_hits}" >&2
    FAILURES=$((FAILURES + 1))
else
    echo "PASS [check2:no-bypass-flags] 0 bypass flags in ${#bypass_files[@]} checked file(s)"
fi

# --- Extract required_tests block from scripts/fast_verify.sh ---
fv_file="${REPO_ROOT}/scripts/fast_verify.sh"
fv_req_block=""
if [[ -f "${fv_file}" ]]; then
    extract_required_tests_block "${fv_file}"
    fv_req_block="${REQUIRED_TESTS_BLOCK}"
fi

_fc_v_cfg
BG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_cov_bg.XXXXXX")"
TRACE_FILE="${BG_DIR}/ops_trace"
TRACE_TOOLS_FILE="${BG_DIR}/tools_trace"
TRACE_ROUTES_FILE="${BG_DIR}/routes_trace"
: > "${TRACE_FILE}"
: > "${TRACE_TOOLS_FILE}"
: > "${TRACE_ROUTES_FILE}"
OPS_LOG="${BG_DIR}/ops_run.log"
TOOLS_LOG="${BG_DIR}/tools_run.log"
ROUTES_LOG="${BG_DIR}/routes_run.log"
LC_LOG="${BG_DIR}/lc_run.log"
OPS_PID=""
TOOLS_PID=""
ROUTES_PID=""
LC_PID=""

_fc_run_trace_test() {
    local test_rel="$1" trace_file="$2" tag="$3"
    local runner_bin="${_fc_root_abs}/build/bin/es_test_runner"
    if [[ "${SELF_TEST}" -eq 0 && -x "${runner_bin}" ]]; then
        local vcache="${V3CACHE:-${_fc_cache_base}/es_vcache_$(id -u)}/fc_${tag}"
        local tlist="${BG_DIR}/${tag}.list"
        local tlog="${BG_DIR}/runner_${tag}"
        mkdir -p "${vcache}" "${tlog}"
        printf '%s\n' "${test_rel}" > "${tlist}"
        ES_COV_TRACE_FILE="${trace_file}" _fc_run_lowprio "${runner_bin}" \
            --repo "${_fc_root_abs}" \
            --mode cpu \
            --list "${tlist}" \
            --v-bin "${V_BIN}" \
            --vcache "${vcache}" \
            --cache-dir "${_fc_root_abs}/.v3cache/test_bins" \
            --work-tmp "${tlog}" \
            --fail-fast "${BG_DIR}/ff_${tag}" \
            --jobs 1 \
            --run-jobs 1 \
            --cc-mode "${_fc_cc_mode}" \
            --timeout 30 \
            --slow-ms 5000
    else
        ( cd "${REPO_ROOT}" && ES_COV_TRACE_FILE="${trace_file}" _fc_run_lowprio "${V_BIN}" -enable-globals -path "src:@vlib:@vmodules" test -timeout 30 "${test_rel}" )
    fi
}

# Independent execution traces (canonical ops, agent tools, HTTP routes) and the
# CPU line-coverage inventory respect ESV_COV_JOBS / esv_max_cpu_jobs (<= 3).
OPS_CACHED=0
TOOLS_CACHED=0
ROUTES_CACHED=0
OPS_RAN=0
TOOLS_RAN=0
ROUTES_RAN=0
OPS_PRE_RC=0
TOOLS_PRE_RC=0
ROUTES_PRE_RC=0
if [[ -n "${PROVIDED_TRACE_FILE}" ]]; then
    if ! _fc_load_provided_trace "${PROVIDED_TRACE_FILE}" "${TRACE_FILE}" "${TRACE_TOOLS_FILE}" "${TRACE_ROUTES_FILE}"; then
        exit 1
    fi
    OPS_RAN=1; TOOLS_RAN=1; ROUTES_RAN=1
    OPS_PRE_RC=0; TOOLS_PRE_RC=0; ROUTES_PRE_RC=0
else
    if declare -F gate_cache_try_copy >/dev/null 2>&1; then
        [[ -n "${FC_OPS_HASH}" ]] && gate_cache_try_copy "${_fc_root_abs}" "fc_ops_trace" "${FC_OPS_HASH}" "${TRACE_FILE}" && OPS_CACHED=1
        [[ -n "${FC_TOOLS_HASH}" ]] && gate_cache_try_copy "${_fc_root_abs}" "fc_tools_trace" "${FC_TOOLS_HASH}" "${TRACE_TOOLS_FILE}" && TOOLS_CACHED=1
        [[ -n "${FC_ROUTES_HASH}" ]] && gate_cache_try_copy "${_fc_root_abs}" "fc_routes_trace" "${FC_ROUTES_HASH}" "${TRACE_ROUTES_FILE}" && ROUTES_CACHED=1
    fi
    OPS_RAN="${OPS_CACHED}"
    TOOLS_RAN="${TOOLS_CACHED}"
    ROUTES_RAN="${ROUTES_CACHED}"
fi

_fc_runner_bin="${_fc_root_abs}/build/bin/es_test_runner"
_fc_want_ops=0
_fc_want_tools=0
_fc_want_routes=0
if [[ "${OPS_RAN}" -eq 0 && -f "${REPO_ROOT}/src/diffusion/image_ops_schema.v" && -f "${REPO_ROOT}/src/server/image_ops_all_54_test.v" ]] \
    && { [[ -x "${V_BIN}" ]] || command -v "${V_BIN}" >/dev/null 2>&1; }; then
    _fc_want_ops=1
fi
if [[ "${TOOLS_RAN}" -eq 0 && -f "${REPO_ROOT}/src/server/image_agent_store.v" && -f "${REPO_ROOT}/src/server/image_agent_all_tools_test.v" ]] \
    && { [[ -x "${V_BIN}" ]] || command -v "${V_BIN}" >/dev/null 2>&1; }; then
    _fc_want_tools=1
fi
if [[ "${ROUTES_RAN}" -eq 0 && -f "${REPO_ROOT}/src/server/dynamic_http_routes_sweep_test.v" ]] \
    && { [[ -x "${V_BIN}" ]] || command -v "${V_BIN}" >/dev/null 2>&1; }; then
    _fc_want_routes=1
fi

if [[ -z "${PROVIDED_TRACE_FILE}" && "${SELF_TEST}" -eq 0 && -x "${_fc_runner_bin}" ]] && (( _fc_want_ops + _fc_want_tools + _fc_want_routes > 0 )); then
    _fc_missed_list="${BG_DIR}/fc_missed.list"
    _fc_combined_trace="${BG_DIR}/combined_trace"
    _fc_bundle_log="${BG_DIR}/fc_bundle.log"
    : > "${_fc_missed_list}"
    : > "${_fc_combined_trace}"
    [[ "${_fc_want_ops}" -eq 1 ]] && printf '%s\n' "src/server/image_ops_all_54_test.v" >> "${_fc_missed_list}"
    [[ "${_fc_want_tools}" -eq 1 ]] && printf '%s\n' "src/server/image_agent_all_tools_test.v" >> "${_fc_missed_list}"
    [[ "${_fc_want_routes}" -eq 1 ]] && printf '%s\n' "src/server/dynamic_http_routes_sweep_test.v" >> "${_fc_missed_list}"

    _fc_bundle_vcache="${V3CACHE:-${_fc_cache_base}/es_vcache_$(id -u)}/fc_bundle"
    mkdir -p "${_fc_bundle_vcache}" "${BG_DIR}/runner_bundle"

    _fc_bundle_rc=0
    set +e
    ES_COV_TRACE_FILE="${_fc_combined_trace}" _fc_run_lowprio "${_fc_runner_bin}" \
        --repo "${_fc_root_abs}" \
        --mode cpu \
        --list "${_fc_missed_list}" \
        --v-bin "${V_BIN}" \
        --vcache "${_fc_bundle_vcache}" \
        --cache-dir "${_fc_root_abs}/.v3cache/test_bins" \
        --work-tmp "${BG_DIR}/runner_bundle" \
        --fail-fast "${BG_DIR}/ff_bundle" \
        --jobs 1 \
        --run-jobs 1 \
        --cc-mode "${_fc_cc_mode}" \
        --timeout 30 \
        --slow-ms 5000 > "${_fc_bundle_log}" 2>&1
    _fc_bundle_rc=$?
    set -e

    if [[ "${_fc_want_ops}" -eq 1 ]]; then
        OPS_RAN=1
        OPS_PRE_RC="${_fc_bundle_rc}"
        cp -f "${_fc_bundle_log}" "${OPS_LOG}"
        if [[ "${_fc_bundle_rc}" -eq 0 ]]; then
            _fc_split_trace_prefix "${_fc_combined_trace}" "${TRACE_FILE}" '^OP_COV ' || OPS_PRE_RC=$?
        fi
    fi
    if [[ "${_fc_want_tools}" -eq 1 ]]; then
        TOOLS_RAN=1
        TOOLS_PRE_RC="${_fc_bundle_rc}"
        cp -f "${_fc_bundle_log}" "${TOOLS_LOG}"
        if [[ "${_fc_bundle_rc}" -eq 0 ]]; then
            _fc_split_trace_prefix "${_fc_combined_trace}" "${TRACE_TOOLS_FILE}" '^TOOL_COV ' || TOOLS_PRE_RC=$?
        fi
    fi
    if [[ "${_fc_want_routes}" -eq 1 ]]; then
        ROUTES_RAN=1
        ROUTES_PRE_RC="${_fc_bundle_rc}"
        cp -f "${_fc_bundle_log}" "${ROUTES_LOG}"
        if [[ "${_fc_bundle_rc}" -eq 0 ]]; then
            _fc_split_trace_prefix "${_fc_combined_trace}" "${TRACE_ROUTES_FILE}" '^ROUTE_COV ' || ROUTES_PRE_RC=$?
        fi
    fi
else
    _fc_max_jobs="$(_fc_trace_max_jobs)"
    if [[ "${_fc_max_jobs}" -gt 1 ]]; then
        _fc_bg_active=0
        if [[ "${_fc_want_ops}" -eq 1 ]]; then
            _fc_run_trace_test "src/server/image_ops_all_54_test.v" "${TRACE_FILE}" "ops" > "${OPS_LOG}" 2>&1 &
            OPS_PID=$!
            _fc_bg_active=$((_fc_bg_active + 1))
        fi
        if [[ "${_fc_want_tools}" -eq 1 ]]; then
            while (( _fc_bg_active >= _fc_max_jobs )); do
                wait -n 2>/dev/null || :
                _fc_bg_active=$((_fc_bg_active - 1))
            done
            _fc_run_trace_test "src/server/image_agent_all_tools_test.v" "${TRACE_TOOLS_FILE}" "tools" > "${TOOLS_LOG}" 2>&1 &
            TOOLS_PID=$!
            _fc_bg_active=$((_fc_bg_active + 1))
        fi
        if [[ "${_fc_want_routes}" -eq 1 ]]; then
            while (( _fc_bg_active >= _fc_max_jobs )); do
                wait -n 2>/dev/null || :
                _fc_bg_active=$((_fc_bg_active - 1))
            done
            _fc_run_trace_test "src/server/dynamic_http_routes_sweep_test.v" "${TRACE_ROUTES_FILE}" "routes" > "${ROUTES_LOG}" 2>&1 &
            ROUTES_PID=$!
            _fc_bg_active=$((_fc_bg_active + 1))
        fi
        if [[ -z "${COVERAGE_REPORT}" && -f "${REPO_ROOT}/scripts/check_line_coverage.sh" && -d "${REPO_ROOT}/kernels/cpu" ]]; then
            while (( _fc_bg_active >= _fc_max_jobs )); do
                wait -n 2>/dev/null || :
                _fc_bg_active=$((_fc_bg_active - 1))
            done
            ( _fc_run_lowprio bash "${REPO_ROOT}/scripts/check_line_coverage.sh" --target all ) > "${LC_LOG}" 2>&1 &
            LC_PID=$!
        fi
    fi
fi

# --- Check 3: Execution-trace verification of all canonical image ops ---
schema_file="${REPO_ROOT}/src/diffusion/image_ops_schema.v"
ops_test_file="${REPO_ROOT}/src/server/image_ops_all_54_test.v"
if [[ ! -f "${schema_file}" ]]; then
    echo "FAIL [check3:all-canonical-ops] missing ${schema_file}" >&2
    FAILURES=$((FAILURES + 1))
elif [[ ! -f "${ops_test_file}" ]]; then
    echo "FAIL [check3:all-canonical-ops] missing ${ops_test_file}" >&2
    FAILURES=$((FAILURES + 1))
elif [[ ! -x "${V_BIN}" ]] && ! command -v "${V_BIN}" >/dev/null 2>&1; then
    echo "FAIL [check3:all-canonical-ops] V compiler not executable: ${V_BIN}" >&2
    FAILURES=$((FAILURES + 1))
else
    canonical_ops=()
    extract_canonical_ops "${schema_file}" canonical_ops
    ops_total="${#canonical_ops[@]}"
    ops_run_rc="${OPS_PRE_RC}"
    ops_run_out=""
    ops_ran="${OPS_RAN}"
    if [[ "${OPS_RAN}" -eq 1 && "${OPS_CACHED}" -eq 0 && -f "${OPS_LOG}" ]]; then
        ops_run_out="$(cat "${OPS_LOG}")"
    fi
    if [[ -n "${OPS_PID}" ]]; then
        if wait_bg_pid "${OPS_PID}"; then
            ops_run_rc=0
        else
            ops_run_rc=$?
        fi
        OPS_PID=""
        ops_run_out="$(cat "${OPS_LOG}")"
        ops_ran=1
    fi
    if [[ "${ops_total}" -eq 0 ]]; then
        echo "FAIL [check3:all-canonical-ops] extracted 0 canonical ops from ${schema_file} (fail-closed)" >&2
        FAILURES=$((FAILURES + 1))
    else
        if [[ "${ops_ran}" -eq 0 ]]; then
            : > "${TRACE_FILE}"
            set +e
            ops_run_out="$(_fc_run_trace_test "src/server/image_ops_all_54_test.v" "${TRACE_FILE}" "ops" 2>&1)"
            ops_run_rc=$?
            set -e
        fi
        if [[ "${ops_run_rc}" -ne 0 ]]; then
            echo "FAIL [check3:all-canonical-ops] image_ops_all_54_test.v exited ${ops_run_rc}" >&2
            printf '%s\n' "${ops_run_out}" | tail -n 20 >&2
            FAILURES=$((FAILURES + 1))
        else
            missing_ops=()
            for op in "${canonical_ops[@]}"; do
                if ! file_has_exact_line "${TRACE_FILE}" "OP_COV ${op} ok"; then
                    missing_ops+=("${op}")
                fi
            done
            ops_wired=1
            if ! output_contains_fixed "${fv_req_block}" '"src/server/image_ops_all_54_test.v"'; then
                ops_wired=0
            fi
            if [[ "${#missing_ops[@]}" -gt 0 ]]; then
                echo "FAIL [check3:all-canonical-ops] missing ${#missing_ops[@]}/${ops_total} OP_COV trace line(s) from image_ops_all_54_test.v: ${missing_ops[*]}" >&2
                FAILURES=$((FAILURES + 1))
            elif [[ "${ops_wired}" -eq 0 ]]; then
                echo "FAIL [check3:all-canonical-ops] src/server/image_ops_all_54_test.v is NOT wired into fast_verify.sh required_tests" >&2
                FAILURES=$((FAILURES + 1))
            else
                echo "PASS [check3:all-canonical-ops] ${ops_total}/${ops_total} canonical ops emitted exact OP_COV <op> ok trace lines (wired in required_tests)"
            fi
        fi
    fi
fi

# --- Check 4: Execution-trace verification of all agent tools ---
agent_src_file="${REPO_ROOT}/src/server/image_agent_store.v"
agent_test_file="${REPO_ROOT}/src/server/image_agent_all_tools_test.v"
if [[ ! -f "${agent_src_file}" ]]; then
    echo "FAIL [check4:all-agent-tools] missing ${agent_src_file}" >&2
    FAILURES=$((FAILURES + 1))
elif [[ ! -f "${agent_test_file}" ]]; then
    echo "FAIL [check4:all-agent-tools] missing ${agent_test_file}" >&2
    FAILURES=$((FAILURES + 1))
elif [[ ! -x "${V_BIN}" ]] && ! command -v "${V_BIN}" >/dev/null 2>&1; then
    echo "FAIL [check4:all-agent-tools] V compiler not executable: ${V_BIN}" >&2
    FAILURES=$((FAILURES + 1))
else
    agent_tools=()
    extract_agent_tools "${agent_src_file}" agent_tools
    tools_total="${#agent_tools[@]}"
    tools_run_rc="${TOOLS_PRE_RC}"
    tools_run_out=""
    tools_ran="${TOOLS_RAN}"
    if [[ "${TOOLS_RAN}" -eq 1 && "${TOOLS_CACHED}" -eq 0 && -f "${TOOLS_LOG}" ]]; then
        tools_run_out="$(cat "${TOOLS_LOG}")"
    fi
    if [[ -n "${TOOLS_PID}" ]]; then
        if wait_bg_pid "${TOOLS_PID}"; then
            tools_run_rc=0
        else
            tools_run_rc=$?
        fi
        TOOLS_PID=""
        tools_run_out="$(cat "${TOOLS_LOG}")"
        tools_ran=1
    fi
    if [[ "${tools_total}" -eq 0 ]]; then
        echo "FAIL [check4:all-agent-tools] extracted 0 agent tools from ${agent_src_file} (fail-closed)" >&2
        FAILURES=$((FAILURES + 1))
    else
        if [[ "${tools_ran}" -eq 0 ]]; then
            : > "${TRACE_TOOLS_FILE}"
            set +e
            tools_run_out="$(_fc_run_trace_test "src/server/image_agent_all_tools_test.v" "${TRACE_TOOLS_FILE}" "tools" 2>&1)"
            tools_run_rc=$?
            set -e
        fi
        if [[ "${tools_run_rc}" -ne 0 ]]; then
            echo "FAIL [check4:all-agent-tools] image_agent_all_tools_test.v exited ${tools_run_rc}" >&2
            printf '%s\n' "${tools_run_out}" | tail -n 20 >&2
            FAILURES=$((FAILURES + 1))
        else
            missing_tools=()
            for tool in "${agent_tools[@]}"; do
                if ! file_has_exact_line "${TRACE_TOOLS_FILE}" "TOOL_COV ${tool} ok"; then
                    missing_tools+=("${tool}")
                fi
            done
            if [[ "${#missing_tools[@]}" -gt 0 ]]; then
                echo "FAIL [check4:all-agent-tools] missing ${#missing_tools[@]}/${tools_total} TOOL_COV trace line(s) from image_agent_all_tools_test.v: ${missing_tools[*]}" >&2
                FAILURES=$((FAILURES + 1))
            else
                if output_contains_fixed "${fv_req_block}" '"src/server/image_agent_all_tools_test.v"'; then
                    echo "PASS [check4:all-agent-tools] ${tools_total}/${tools_total} agent tools emitted exact TOOL_COV <tool> ok trace lines (wired in required_tests)"
                else
                    echo "FAIL [check4:all-agent-tools] src/server/image_agent_all_tools_test.v is NOT wired into fast_verify.sh required_tests" >&2
                    FAILURES=$((FAILURES + 1))
                fi
            fi
        fi
    fi
fi

# --- Check 5: Zero orphaned *_test.v files under src/ and tools/ ---
if [[ ! -f "${fv_file}" ]]; then
    echo "FAIL [check5:no-orphan-tests] missing ${fv_file}" >&2
    FAILURES=$((FAILURES + 1))
elif [[ ! -d "${REPO_ROOT}/src" ]]; then
    echo "FAIL [check5:no-orphan-tests] missing ${REPO_ROOT}/src" >&2
    FAILURES=$((FAILURES + 1))
else
    _all_src_abs=()
    list_entries_ordered "${REPO_ROOT}/src" _all_src_abs f
    all_tests=()
    for _af in "${_all_src_abs[@]}"; do
        _ab="${_af##*/}"
        if [[ "${_ab}" == *_test.v ]]; then
            all_tests+=("${_af#"${REPO_ROOT}/"}")
        fi
    done
    if [[ -d "${REPO_ROOT}/tools" ]]; then
        _all_tools_abs=()
        list_entries_ordered "${REPO_ROOT}/tools" _all_tools_abs f
        for _af in "${_all_tools_abs[@]}"; do
            _ab="${_af##*/}"
            if [[ "${_ab}" == *_test.v ]]; then
                all_tests+=("${_af#"${REPO_ROOT}/"}")
            fi
        done
    fi
    fv_collect_all_ok=0
    if fast_verify_collect_all_ok "${fv_file}" "${REPO_ROOT}" all_tests; then
        fv_collect_all_ok=1
    fi
    if [[ "${fv_collect_all_ok}" -ne 1 ]]; then
        echo "FAIL [check5:no-orphan-tests] scripts/fast_verify.sh --all --cuda --list-tests does not enumerate all ${#all_tests[@]} src+tools *_test.v file(s)" >&2
        FAILURES=$((FAILURES + 1))
    else
        echo "PASS [check5:no-orphan-tests] ${#all_tests[@]} src+tools *_test.v file(s) collected by fast_verify.sh --all --cuda (0 orphans)"
    fi
fi

# --- Check 6: kernels/cpu/*.c coverage inventory ---
cpu_dir="${REPO_ROOT}/kernels/cpu"
lc_script="${REPO_ROOT}/scripts/check_line_coverage.sh"
if [[ ! -d "${cpu_dir}" ]]; then
    echo "FAIL [check6:cpu-c-inventory] missing ${cpu_dir}" >&2
    FAILURES=$((FAILURES + 1))
else
    _cpu_abs=()
    list_entries_ordered "${REPO_ROOT}/kernels/cpu" _cpu_abs any
    cpu_c_files=()
    for _cf in "${_cpu_abs[@]}"; do
        _cb="${_cf##*/}"
        if [[ "${_cb}" == *.c ]]; then
            cpu_c_files+=("${_cf#"${REPO_ROOT}/"}")
        fi
    done
    if [[ "${#cpu_c_files[@]}" -eq 0 ]]; then
        echo "FAIL [check6:cpu-c-inventory] found 0 .c files under kernels/cpu (fail-closed)" >&2
        FAILURES=$((FAILURES + 1))
    else
        inv_source=""
        inv_ok=1
        if [[ -n "${COVERAGE_REPORT}" ]]; then
            if [[ ! -f "${COVERAGE_REPORT}" ]]; then
                echo "FAIL [check6:cpu-c-inventory] missing --coverage-report ${COVERAGE_REPORT}" >&2
                FAILURES=$((FAILURES + 1))
                inv_ok=0
            else
                inv_source="$(cat "${COVERAGE_REPORT}")"
            fi
        elif [[ -f "${lc_script}" ]]; then
            lc_rc=0
            if [[ -n "${LC_PID}" ]]; then
                if wait_bg_pid "${LC_PID}"; then
                    lc_rc=0
                else
                    lc_rc=$?
                fi
                LC_PID=""
                inv_source="$(cat "${LC_LOG}")"
            else
                set +e
                inv_source="$(bash "${lc_script}" --target all 2>&1)"
                lc_rc=$?
                set -e
            fi
            if [[ "${lc_rc}" -ne 0 ]]; then
                echo "FAIL [check6:cpu-c-inventory] check_line_coverage.sh --target all exited ${lc_rc}" >&2
                printf '%s\n' "${inv_source}" | tail -n 20 >&2
                FAILURES=$((FAILURES + 1))
                inv_ok=0
            fi
        else
            echo "FAIL [check6:cpu-c-inventory] missing --coverage-report and ${lc_script} (fail-closed)" >&2
            FAILURES=$((FAILURES + 1))
            inv_ok=0
        fi
        if [[ "${inv_ok}" -eq 1 ]]; then
            declare -A exec_lines_by_target=()
            declare -A total_lines_by_target=()
            _inv_cur=""
            _inv_cur_exec=""
            _inv_cur_tot=""
            while IFS= read -r _inv_line || [[ -n "${_inv_line}" ]]; do
                if [[ "${_inv_line}" =~ ^LINE_COVERAGE[[:space:]]+target= ]]; then
                    if [[ -n "${_inv_cur}" ]]; then
                        exec_lines_by_target["${_inv_cur}"]="${_inv_cur_exec}"
                        total_lines_by_target["${_inv_cur}"]="${_inv_cur_tot}"
                    fi
                    _inv_cur=""
                    _inv_cur_exec=""
                    _inv_cur_tot=""
                    _inv_tmp="${_inv_line##*target=}"
                    _inv_tmp="${_inv_tmp%%[[:space:]]*}"
                    _inv_cur="${_inv_tmp}"
                    continue
                fi
                if [[ -n "${_inv_cur}" && "${_inv_line}" =~ ^EXECUTED_LINES:[[:space:]]*[0-9]+ ]]; then
                    if [[ "${_inv_line}" =~ ^EXECUTED_LINES:[[:space:]]*([0-9]+) ]]; then
                        _inv_cur_exec="${BASH_REMATCH[1]}"
                    fi
                    continue
                fi
                if [[ -n "${_inv_cur}" && "${_inv_line}" =~ ^TOTAL_EXECUTABLE_LINES:[[:space:]]*[0-9]+ ]]; then
                    if [[ "${_inv_line}" =~ ^TOTAL_EXECUTABLE_LINES:[[:space:]]*([0-9]+) ]]; then
                        _inv_cur_tot="${BASH_REMATCH[1]}"
                    fi
                    continue
                fi
            done <<< "${inv_source}"
            if [[ -n "${_inv_cur}" ]]; then
                exec_lines_by_target["${_inv_cur}"]="${_inv_cur_exec}"
                total_lines_by_target["${_inv_cur}"]="${_inv_cur_tot}"
            fi
            min_cov_pct="80.0"
            measured_count=0
            unmeasured_files=()
            zero_total_files=()
            below_min_files=()
            missing_primary=0
            for rel_c in "${cpu_c_files[@]}"; do
                base_c="$(basename "${rel_c}")"
                t_exec="${exec_lines_by_target["${rel_c}"]:-}"
                t_tot="${total_lines_by_target["${rel_c}"]:-}"
                if ! [[ "${t_tot}" =~ ^[0-9]+$ ]] || [[ "${t_tot}" -eq 0 ]]; then
                    echo "  [INVENTORY] INVALID    ${rel_c} (EXECUTED_LINES=${t_exec:-missing}, TOTAL_EXECUTABLE_LINES=${t_tot:-missing})"
                    zero_total_files+=("${rel_c}")
                    if [[ "${base_c}" == "es_image_ops_cpu.c" ]]; then
                        missing_primary=1
                    fi
                elif ! [[ "${t_exec}" =~ ^[0-9]+$ ]] || [[ "${t_exec}" -le 0 ]]; then
                    echo "  [INVENTORY] UNMEASURED ${rel_c} (EXECUTED_LINES=${t_exec:-missing}, TOTAL_EXECUTABLE_LINES=${t_tot})"
                    unmeasured_files+=("${rel_c}")
                    if [[ "${base_c}" == "es_image_ops_cpu.c" ]]; then
                        missing_primary=1
                    fi
                else
                    cov_pct="$(format_pct2_ratio "${t_exec}" "${t_tot}")"
                    if decimal_lt "${cov_pct}" "${min_cov_pct}"; then
                        echo "  [INVENTORY] BELOW_MIN  ${rel_c} (EXECUTED_LINES=${t_exec}/${t_tot}, ${cov_pct}% < ${min_cov_pct}%)"
                        below_min_files+=("${rel_c}:${cov_pct}%")
                    else
                        echo "  [INVENTORY] MEASURED   ${rel_c} (EXECUTED_LINES=${t_exec}/${t_tot}, ${cov_pct}%)"
                    fi
                    measured_count=$((measured_count + 1))
                fi
            done
            if [[ "${missing_primary}" -ne 0 ]]; then
                echo "FAIL [check6:cpu-c-inventory] primary target kernels/cpu/es_image_ops_cpu.c is missing, has 0 executed lines, or has TOTAL_EXECUTABLE_LINES == 0 in coverage report" >&2
                FAILURES=$((FAILURES + 1))
            elif [[ "${#zero_total_files[@]}" -gt 0 ]]; then
                echo "FAIL [check6:cpu-c-inventory] TOTAL_EXECUTABLE_LINES == 0 or missing for: ${zero_total_files[*]}" >&2
                FAILURES=$((FAILURES + 1))
            elif [[ "${STRICT_ALL_C}" -eq 1 && "${#unmeasured_files[@]}" -gt 0 ]]; then
                echo "FAIL [check6:cpu-c-inventory] --strict-all-c: ${#unmeasured_files[@]}/${#cpu_c_files[@]} unmeasured: ${unmeasured_files[*]}" >&2
                FAILURES=$((FAILURES + 1))
            elif [[ "${#below_min_files[@]}" -gt 0 ]]; then
                echo "FAIL [check6:cpu-c-inventory] below minimum line coverage ${min_cov_pct}%: ${below_min_files[*]}" >&2
                FAILURES=$((FAILURES + 1))
            else
                echo "PASS [check6:cpu-c-inventory] ${measured_count}/${#cpu_c_files[@]} measured with EXECUTED_LINES > 0, TOTAL_EXECUTABLE_LINES > 0, and >= ${min_cov_pct}% coverage"
            fi
        fi
    fi
fi

# --- Check 7: Exact dynamic route-set execution-trace verification ---
# Route-extraction helpers (emit_route_line, extract_routes_from_file) live in full_coverage_helpers.sh.

routes_test_file="${REPO_ROOT}/src/server/dynamic_http_routes_sweep_test.v"
if [[ ! -f "${routes_test_file}" ]]; then
    echo "FAIL [check7:all-http-routes] missing ${routes_test_file}" >&2
    FAILURES=$((FAILURES + 1))
elif [[ ! -x "${V_BIN}" ]] && ! command -v "${V_BIN}" >/dev/null 2>&1; then
    echo "FAIL [check7:all-http-routes] V compiler not executable: ${V_BIN}" >&2
    FAILURES=$((FAILURES + 1))
else
    route_specs=(
        "src/server/router_dispatch.v|fn (mut h Handler) handle_route("
        "src/server/image_routes.v|fn (mut h Handler) try_handle_image_route("
        "src/server/compat_routes.v|fn (mut h Handler) try_handle_p3_route("
        "src/server/runtime_integrations.v|fn (mut h Handler) try_handle_runtime_integration_route("
    )
    expected_routes=()
    declare -A seen_routes=()
    route_extract_ok=1
    for spec in "${route_specs[@]}"; do
        rel_src="${spec%%|*}"
        fn_sig="${spec#*|}"
        abs_src="${REPO_ROOT}/${rel_src}"
        if [[ ! -f "${abs_src}" ]]; then
            echo "FAIL [check7:all-http-routes] missing route source ${abs_src}" >&2
            route_extract_ok=0
            continue
        fi
        set +e
        extracted_chunk="$(extract_routes_from_file "${abs_src}" "${fn_sig}")"
        ext_rc=$?
        set -e
        if [[ "${ext_rc}" -ne 0 ]]; then
            echo "FAIL [check7:all-http-routes] route extraction failed in ${rel_src}" >&2
            route_extract_ok=0
            continue
        fi
        while IFS= read -r rpath; do
            [[ -n "${rpath}" ]] || continue
            if [[ -z "${seen_routes["${rpath}"]+x}" ]]; then
                seen_routes["${rpath}"]=1
                expected_routes+=("${rpath}")
            fi
        done <<< "${extracted_chunk}"
    done
    routes_total="${#expected_routes[@]}"
    routes_run_rc="${ROUTES_PRE_RC}"
    routes_run_out=""
    routes_ran="${ROUTES_RAN}"
    if [[ "${ROUTES_RAN}" -eq 1 && "${ROUTES_CACHED}" -eq 0 && -f "${ROUTES_LOG}" ]]; then
        routes_run_out="$(cat "${ROUTES_LOG}")"
    fi
    if [[ -n "${ROUTES_PID}" ]]; then
        if wait_bg_pid "${ROUTES_PID}"; then
            routes_run_rc=0
        else
            routes_run_rc=$?
        fi
        ROUTES_PID=""
        routes_run_out="$(cat "${ROUTES_LOG}")"
        routes_ran=1
    fi
    if [[ "${route_extract_ok}" -ne 1 ]]; then
        FAILURES=$((FAILURES + 1))
    elif [[ "${routes_total}" -eq 0 ]]; then
        echo "FAIL [check7:all-http-routes] extracted 0 routes from dispatcher files (fail-closed)" >&2
        FAILURES=$((FAILURES + 1))
    else
        if [[ "${routes_ran}" -eq 0 ]]; then
            : > "${TRACE_ROUTES_FILE}"
            set +e
            routes_run_out="$(_fc_run_trace_test "src/server/dynamic_http_routes_sweep_test.v" "${TRACE_ROUTES_FILE}" "routes" 2>&1)"
            routes_run_rc=$?
            set -e
        fi
        if [[ "${routes_run_rc}" -ne 0 ]]; then
            echo "FAIL [check7:all-http-routes] dynamic_http_routes_sweep_test.v exited ${routes_run_rc}" >&2
            printf '%s\n' "${routes_run_out}" | tail -n 20 >&2
            FAILURES=$((FAILURES + 1))
        else
            missing_routes=()
            for rpath in "${expected_routes[@]}"; do
                if ! file_has_exact_line "${TRACE_ROUTES_FILE}" "ROUTE_COV ${rpath} ok"; then
                    missing_routes+=("${rpath}")
                fi
            done
            routes_wired=1
            if ! output_contains_fixed "${fv_req_block}" '"src/server/dynamic_http_routes_sweep_test.v"'; then
                routes_wired=0
            fi
            if [[ "${#missing_routes[@]}" -gt 0 ]]; then
                echo "FAIL [check7:all-http-routes] missing ${#missing_routes[@]}/${routes_total} ROUTE_COV trace line(s) from dynamic_http_routes_sweep_test.v: ${missing_routes[*]}" >&2
                FAILURES=$((FAILURES + 1))
            elif [[ "${routes_wired}" -eq 0 ]]; then
                echo "FAIL [check7:all-http-routes] src/server/dynamic_http_routes_sweep_test.v is NOT wired into fast_verify.sh required_tests" >&2
                FAILURES=$((FAILURES + 1))
            else
                echo "PASS [check7:all-http-routes] ${routes_total}/${routes_total} HTTP routes emitted exact ROUTE_COV <path> ok trace lines (wired in required_tests)"
            fi
        fi
    fi
fi

if [[ "${FAILURES}" -ne 0 ]]; then
    if [[ -n "${FC_CAP_OUT}" && -f "${FC_CAP_OUT}" ]]; then
        exec 1>&3 3>&-
        cat "${FC_CAP_OUT}"
        rm -rf "${FC_CAP_DIR}"
    fi
    echo "VERDICT: RED (${FAILURES} check failure(s))" >&2
    exit 1
fi
echo "VERDICT: GREEN"
if [[ -z "${PROVIDED_TRACE_FILE}" ]] && declare -F gate_cache_store >/dev/null 2>&1; then
    [[ "${OPS_CACHED:-0}" -eq 0 && -n "${FC_OPS_HASH}" && -s "${TRACE_FILE}" ]] && gate_cache_store "${_fc_root_abs}" "fc_ops_trace" "${FC_OPS_HASH}" "${TRACE_FILE}"
    [[ "${TOOLS_CACHED:-0}" -eq 0 && -n "${FC_TOOLS_HASH}" && -s "${TRACE_TOOLS_FILE}" ]] && gate_cache_store "${_fc_root_abs}" "fc_tools_trace" "${FC_TOOLS_HASH}" "${TRACE_TOOLS_FILE}"
    [[ "${ROUTES_CACHED:-0}" -eq 0 && -n "${FC_ROUTES_HASH}" && -s "${TRACE_ROUTES_FILE}" ]] && gate_cache_store "${_fc_root_abs}" "fc_routes_trace" "${FC_ROUTES_HASH}" "${TRACE_ROUTES_FILE}"
fi
if [[ -n "${FC_CAP_OUT}" && -f "${FC_CAP_OUT}" ]]; then
    exec 1>&3 3>&-
    cat "${FC_CAP_OUT}"
    [[ -n "${FC_CACHE_HASH}" ]] && gate_cache_store "${_fc_root_abs}" "full_coverage_gate" "${FC_CACHE_HASH}" "${FC_CAP_OUT}"
    rm -rf "${FC_CAP_DIR}"
fi
exit 0
