#!/usr/bin/env bash
# runtime_behavioral_gate.sh — Mandatory fail-closed runtime behavioral execution-trace gate.
# Refuses lexical-only pass: executes real behavioral oracle suites with ESV_BEHAVIORAL_RECEIPT_DIR
# and verifies post-assertion execution receipts against dynamically derived canonical source tables.
# Modular receipt verifiers:
#   - verify_image_ops_receipts         (dynamic canonical_image_op_schemas() server_exec ops)
#   - verify_agent_tools_receipts       (dynamic image_agent_known_tool_names AI Edit tools)
#   - verify_param_propagation_receipts (extensible manifest hook for Diffusion/LLM/UI param-prop)
#   - verify_knob_runtime_receipts      (extensible manifest hook for RuntimeConfig knob suites)
# Pure Bash + POSIX tools + V compiler (zero dynamic scripting interpreters, zero SKIP_* bypasses).
set -euo pipefail

trap 'rc=$?; echo "[runtime_behavioral_gate] ERROR rc=${rc} at line ${BASH_LINENO[0]}: ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
NO_CACHE=0
WORK_TMP=""

cleanup() {
    if [[ -n "${WORK_TMP}" && -d "${WORK_TMP}" ]]; then
        rm -rf "${WORK_TMP}"
        WORK_TMP=""
    fi
}
trap cleanup EXIT

if [[ -f "${SCRIPT_DIR}/../lib/gate_cache.sh" ]]; then
    # shellcheck source=../lib/gate_cache.sh
    source "${SCRIPT_DIR}/../lib/gate_cache.sh"
fi

usage() {
    cat <<'EOF'
Usage: runtime_behavioral_gate.sh [--repo <path>] [--no-cache] [--self-test]

Options:
  --repo <path>  Repository root to verify (default: repo root)
  --no-cache     Force live execution without reading gate_cache receipt
  --self-test    Run positive GREEN + sabotage RED proofs in isolated fixtures
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --no-cache)
            NO_CACHE=1
            shift ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            usage
            exit 0 ;;
        *)
            echo "FATAL: Unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

rbg_now_ms() {
    local ts
    ts="$(date +%s%N 2>/dev/null || printf '')"
    if [[ "${ts}" =~ ^[0-9]{13,}$ ]]; then
        printf '%d\n' $((ts / 1000000))
    else
        printf '%d\n' $(($(date +%s) * 1000))
    fi
}

rbg_resolve_v_bin() {
    if [[ -n "${V:-}" && -x "${V}" ]]; then
        printf '%s\n' "${V}"
        return 0
    fi
    if command -v v >/dev/null 2>&1; then
        command -v v
        return 0
    fi
    if [[ -x "${HOME}/.local/bin/v" ]]; then
        printf '%s\n' "${HOME}/.local/bin/v"
        return 0
    fi
    echo "[runtime_behavioral_gate] FATAL: V compiler not found" >&2
    return 2
}

rbg_resolve_cc_mode() {
    local v_bin="$1"
    local v_real="" v_dir=""
    v_real="$(readlink -f "${v_bin}" 2>/dev/null || printf '%s' "${v_bin}")"
    v_dir="$(dirname "${v_real}")"
    if [[ -x "${v_dir}/thirdparty/tcc/tcc.exe" ]]; then
        printf 'tcc\n'
        return 0
    fi
    printf 'gcc_o0\n'
    return 0
}

# Dynamically extract every `server_exec: true` op from canonical_image_op_schemas().
# Zero hardcoded op lists; fails closed if file missing or awk fails.
extract_canonical_server_ops() {
    local schema_file="$1"
    [[ -f "${schema_file}" ]] || { echo "[runtime_behavioral_gate] FAIL: missing ${schema_file}" >&2; return 2; }
    local raw="" rc=0
    raw="$(awk '
        /pub fn canonical_image_op_schemas\(/ { in_fn = 1; next }
        in_fn && /^}/ { in_fn = 0 }
        !in_fn { next }
        /ImageOpSchemaSpec\{/ { in_spec = 1; cur_op = ""; is_srv = 0; next }
        in_spec && /^[[:space:]]*\},?[[:space:]]*$/ {
            if (cur_op != "" && is_srv == 1) {
                print cur_op
            }
            in_spec = 0
            cur_op = ""
            is_srv = 0
            next
        }
        in_spec {
            if (match($0, /op:[[:space:]]*\x27[^\x27]+\x27/)) {
                s = substr($0, RSTART, RLENGTH)
                sub(/^op:[[:space:]]*\x27/, "", s)
                sub(/\x27$/, "", s)
                cur_op = s
            }
            if ($0 ~ /server_exec:[[:space:]]*true/) {
                is_srv = 1
            }
        }
    ' "${schema_file}")" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        echo "[runtime_behavioral_gate] FAIL: awk failed extracting server_exec ops (rc=${rc})" >&2
        return 2
    fi
    printf '%s\n' "${raw}" | LC_ALL=C sort -u | awk 'NF > 0'
}

# Dynamically extract every tool name from `const image_agent_known_tool_names = [...]`.
# Zero hardcoded tool lists; fails closed if file missing or awk fails.
extract_canonical_agent_tools() {
    local store_file="$1"
    [[ -f "${store_file}" ]] || { echo "[runtime_behavioral_gate] FAIL: missing ${store_file}" >&2; return 2; }
    local raw="" rc=0
    raw="$(awk '
        /const image_agent_known_tool_names[[:space:]]*=[[:space:]]*\[/ { in_arr = 1; next }
        in_arr && /^[[:space:]]*\]/ { in_arr = 0; next }
        !in_arr { next }
        {
            line = $0
            while (match(line, /\x27[a-zA-Z0-9_]+\x27/)) {
                tok = substr(line, RSTART + 1, RLENGTH - 2)
                print tok
                line = substr(line, RSTART + RLENGTH)
            }
        }
    ' "${store_file}")" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        echo "[runtime_behavioral_gate] FAIL: awk failed extracting agent tool names (rc=${rc})" >&2
        return 2
    fi
    printf '%s\n' "${raw}" | LC_ALL=C sort -u | awk 'NF > 0'
}

# Extract sorted unique receipt item names for a given receipt kind (image_op|agent_tool|param_prop|knob).
extract_receipt_items() {
    local receipt_dir="$1"
    local kind="$2"
    [[ -d "${receipt_dir}" ]] || return 0
    local -a rfiles=()
    local rf
    for rf in "${receipt_dir}"/*.receipt; do
        [[ -f "${rf}" ]] && rfiles+=("${rf}")
    done
    if [[ "${#rfiles[@]}" -eq 0 ]]; then
        return 0
    fi
    local raw="" rc=0
    raw="$(awk -F'|' -v k="${kind}" '
        $1 == "PASS" && $2 == k && NF >= 4 && length($3) > 0 && length($4) > 0 {
            print $3
        }
    ' "${rfiles[@]}")" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        echo "[runtime_behavioral_gate] FAIL: awk failed parsing receipts for ${kind} (rc=${rc})" >&2
        return 2
    fi
    printf '%s\n' "${raw}" | LC_ALL=C sort -u | awk 'NF > 0'
}

rbg_count_lines() {
    local text="$1"
    if [[ -z "${text}" ]]; then
        printf '0\n'
        return 0
    fi
    local n=0 line=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        [[ -n "${line}" ]] && n=$((n + 1))
    done <<< "${text}"
    printf '%d\n' "${n}"
}

# Modular verifier 1: All canonical server_exec image ops must have post-assertion receipts.
verify_image_ops_receipts() {
    local repo_root="$1"
    local receipt_dir="$2"
    local schema_file="${repo_root}/src/diffusion/image_ops_schema.v"
    local expected="" actual="" missing=""
    expected="$(extract_canonical_server_ops "${schema_file}")" || return $?
    local exp_cnt
    exp_cnt="$(rbg_count_lines "${expected}")"
    if [[ "${exp_cnt}" -le 0 ]]; then
        echo "FAIL [image_ops_receipts] extracted 0 canonical server_exec ops from ${schema_file}" >&2
        return 1
    fi
    actual="$(extract_receipt_items "${receipt_dir}" "image_op")" || return $?
    missing="$(LC_ALL=C comm -23 <(printf '%s\n' "${expected}") <(printf '%s\n' "${actual}") | awk 'NF > 0')"
    local miss_cnt
    miss_cnt="$(rbg_count_lines "${missing}")"
    local covered=$((exp_cnt - miss_cnt))
    if [[ "${miss_cnt}" -gt 0 ]]; then
        local sample
        sample="$(printf '%s\n' "${missing}" | paste -sd ',' -)"
        echo "FAIL [image_ops_receipts] covered=${covered}/${exp_cnt} server_exec ops (${miss_cnt} missing runtime receipts: ${sample})" >&2
        return 1
    fi
    echo "PASS [image_ops_receipts] covered=${covered}/${exp_cnt} server_exec ops (0 missing)"
    return 0
}

# Modular verifier 2: All canonical AI Edit tools must have post-assertion receipts.
verify_agent_tools_receipts() {
    local repo_root="$1"
    local receipt_dir="$2"
    local store_file="${repo_root}/src/server/image_agent_store.v"
    local expected="" actual="" missing=""
    expected="$(extract_canonical_agent_tools "${store_file}")" || return $?
    local exp_cnt
    exp_cnt="$(rbg_count_lines "${expected}")"
    if [[ "${exp_cnt}" -le 0 ]]; then
        echo "FAIL [agent_tools_receipts] extracted 0 canonical AI Edit tools from ${store_file}" >&2
        return 1
    fi
    actual="$(extract_receipt_items "${receipt_dir}" "agent_tool")" || return $?
    missing="$(LC_ALL=C comm -23 <(printf '%s\n' "${expected}") <(printf '%s\n' "${actual}") | awk 'NF > 0')"
    local miss_cnt
    miss_cnt="$(rbg_count_lines "${missing}")"
    local covered=$((exp_cnt - miss_cnt))
    if [[ "${miss_cnt}" -gt 0 ]]; then
        local sample
        sample="$(printf '%s\n' "${missing}" | paste -sd ',' -)"
        echo "FAIL [agent_tools_receipts] covered=${covered}/${exp_cnt} AI Edit tools (${miss_cnt} missing runtime receipts: ${sample})" >&2
        return 1
    fi
    echo "PASS [agent_tools_receipts] covered=${covered}/${exp_cnt} AI Edit tools (0 missing)"
    return 0
}

# Generic manifest-backed verifier used by modular hooks (param_prop, knob).
_verify_manifest_hook_receipts() {
    local label="$1"
    local kind="$2"
    local manifest_file="$3"
    local receipt_dir="$4"
    if [[ ! -f "${manifest_file}" ]]; then
        echo "INFO [${label}] hook ready (manifest absent: ${manifest_file##*/})"
        return 0
    fi
    local expected=""
    expected="$(awk '!/^[[:space:]]*#/ && NF > 0 { gsub(/^[[:space:]]+|[[:space:]]+$/, ""); print }' "${manifest_file}" | LC_ALL=C sort -u)"
    local exp_cnt
    exp_cnt="$(rbg_count_lines "${expected}")"
    if [[ "${exp_cnt}" -eq 0 ]]; then
        echo "INFO [${label}] hook ready (0 registered entries)"
        return 0
    fi
    local actual="" missing=""
    actual="$(extract_receipt_items "${receipt_dir}" "${kind}")" || return $?
    missing="$(LC_ALL=C comm -23 <(printf '%s\n' "${expected}") <(printf '%s\n' "${actual}") | awk 'NF > 0')"
    local miss_cnt
    miss_cnt="$(rbg_count_lines "${missing}")"
    local covered=$((exp_cnt - miss_cnt))
    if [[ "${miss_cnt}" -gt 0 ]]; then
        local sample
        sample="$(printf '%s\n' "${missing}" | paste -sd ',' -)"
        echo "FAIL [${label}] covered=${covered}/${exp_cnt} (${miss_cnt} missing runtime receipts: ${sample})" >&2
        return 1
    fi
    echo "PASS [${label}] covered=${covered}/${exp_cnt} (0 missing)"
    return 0
}

# Modular hook 3: Diffusion / LLM API / Admin UI parameter-propagation runtime receipts.
verify_param_propagation_receipts() {
    local repo_root="$1"
    local receipt_dir="$2"
    _verify_manifest_hook_receipts \
        "param_propagation_receipts" \
        "param_prop" \
        "${repo_root}/scripts/gates/param_propagation_manifest.txt" \
        "${receipt_dir}"
}

# Modular hook 4: RuntimeConfig knob runtime-effect receipts.
verify_knob_runtime_receipts() {
    local repo_root="$1"
    local receipt_dir="$2"
    _verify_manifest_hook_receipts \
        "knob_runtime_receipts" \
        "knob" \
        "${repo_root}/scripts/gates/knob_runtime_manifest.txt" \
        "${receipt_dir}"
}

rbg_run_behavioral_suites() {
    local repo_root="$1"
    local receipt_dir="$2"
    local work_dir="$3"
    local -a suites=(
        "src/diffusion/image_ops_tone_comp_oracle_test.v"
        "src/diffusion/image_ops_sel_xform_draw_oracle_test.v"
        "src/diffusion/image_ops_exec_test.v"
        "src/diffusion/diffusion_param_wiring_test.v"
        "src/diffusion/gpu_pipeline_param_wiring_test.v"
        "src/server/image_agent_all_tools_behavioral_test.v"
        "src/server/llm_param_wiring_test.v"
        "src/server/runtime_knob_wiring_test.v"
        "src/cognition/gbnf_regex_test.v"
    )
    local s
    for s in "${suites[@]}"; do
        if [[ ! -f "${repo_root}/${s}" ]]; then
            echo "FAIL [runtime_behavioral_gate] missing required behavioral suite: ${s}" >&2
            return 1
        fi
    done

    local v_bin=""
    v_bin="$(rbg_resolve_v_bin)" || return $?
    local cc_mode=""
    cc_mode="$(rbg_resolve_cc_mode "${v_bin}")"
    local jobs
    jobs="$(nproc 2>/dev/null || echo 4)"
    if [[ "${jobs}" -gt 4 ]]; then jobs=4; fi
    local cache_base="/tmp"
    if [[ -w /dev/shm ]]; then
        cache_base="/dev/shm"
    elif [[ -n "${TMPDIR:-}" ]]; then
        cache_base="${TMPDIR}"
    fi
    local vcache="${V3CACHE:-${cache_base}/es_vcache_$(id -u)}"
    mkdir -p "${vcache}" "${receipt_dir}" "${work_dir}/logs"

    local list_file="${work_dir}/suites.list"
    printf '%s\n' "${suites[@]}" > "${list_file}"
    local runner_bin="${repo_root}/build/bin/es_test_runner"
    local fail_fast="${work_dir}/fail_fast"
    local run_out="${work_dir}/suites.out"
    local rc=0

    if [[ -x "${runner_bin}" ]]; then
        set +e
        ESV_BEHAVIORAL_RECEIPT_DIR="${receipt_dir}" "${runner_bin}" \
            --repo "${repo_root}" \
            --mode cpu \
            --list "${list_file}" \
            --v-bin "${v_bin}" \
            --vcache "${vcache}" \
            --cache-dir "${repo_root}/.v3cache/test_bins" \
            --work-tmp "${work_dir}/logs" \
            --fail-fast "${fail_fast}" \
            --jobs "${jobs}" \
            --run-jobs "${jobs}" \
            --cc-mode "${cc_mode}" \
            --timeout 30 \
            --slow-ms 5000 > "${run_out}" 2>&1
        rc=$?
        set -e
    else
        local -a cc_flags=()
        if [[ "${cc_mode}" == "tcc" ]]; then
            cc_flags=(-cc tcc)
        fi
        local vtmp="${work_dir}/vtmp"
        mkdir -p "${vtmp}"
        set +e
        (
            cd "${repo_root}" &&
            ESV_BEHAVIORAL_RECEIPT_DIR="${receipt_dir}" \
            VTMP="${vtmp}" V3CACHE="${vcache}" VJOBS="${jobs}" \
            "${v_bin}" "${cc_flags[@]}" -enable-globals -path "src:@vlib:@vmodules" \
                test -timeout 30 "${suites[@]}"
        ) > "${run_out}" 2>&1
        rc=$?
        set -e
    fi

    if [[ "${rc}" -ne 0 ]]; then
        echo "FAIL [runtime_behavioral_gate] behavioral oracle test execution failed (rc=${rc})" >&2
        tail -n 40 "${run_out}" >&2
        return 1
    fi
    echo "PASS [behavioral_suites] executed ${#suites[@]} live behavioral oracle suite(s)"
    return 0
}

rbg_compute_cache_hash() {
    local repo_root="$1"
    if ! declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        return 1
    fi
    local gate_meta=""
    gate_meta="$(gate_cache_hash_files "${repo_root}" \
        "scripts/gates/runtime_behavioral_gate.sh" \
        "scripts/lib/gate_cache.sh" \
        "scripts/gates/param_propagation_manifest.txt" \
        "scripts/gates/knob_runtime_manifest.txt")" || return 1
    gate_cache_emit_v_pkg_closure_nul "${repo_root}" "src/diffusion" "src/server" "src/cognition" "src/config" | \
        gate_cache_hash_nul_stdin "${repo_root}" "runtime_behavioral_gate_v2:${gate_meta}"
}

run_gate() {
    local repo_root="$1"
    repo_root="$(cd "${repo_root}" && pwd)"
    local t0 t1 elapsed_ms
    t0="$(rbg_now_ms)"

    local cache_hash=""
    if [[ "${NO_CACHE}" -eq 0 ]]; then
        cache_hash="$(rbg_compute_cache_hash "${repo_root}" 2>/dev/null || printf '')"
        if [[ -n "${cache_hash}" ]] && gate_cache_try_hit "${repo_root}" "runtime_behavioral_gate" "${cache_hash}"; then
            return 0
        fi
    fi

    WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/runtime_behavioral_gate.XXXXXX")"
    local receipt_dir="${WORK_TMP}/receipts"
    local payload_file="${WORK_TMP}/payload.out"
    mkdir -p "${receipt_dir}"

    local failures=0
    {
        echo "=== runtime_behavioral_gate.sh ==="
        echo "Repo: ${repo_root}"
        if ! rbg_run_behavioral_suites "${repo_root}" "${receipt_dir}" "${WORK_TMP}"; then
            failures=$((failures + 1))
        else
            verify_image_ops_receipts "${repo_root}" "${receipt_dir}" || failures=$((failures + 1))
            verify_agent_tools_receipts "${repo_root}" "${receipt_dir}" || failures=$((failures + 1))
            verify_param_propagation_receipts "${repo_root}" "${receipt_dir}" || failures=$((failures + 1))
            verify_knob_runtime_receipts "${repo_root}" "${receipt_dir}" || failures=$((failures + 1))
        fi
        t1="$(rbg_now_ms)"
        elapsed_ms=$((t1 - t0))
        if [[ "${failures}" -eq 0 ]]; then
            echo "VERDICT: GREEN (runtime behavioral receipts verified in ${elapsed_ms}ms)"
        else
            echo "VERDICT: RED (${failures} failing runtime behavioral check(s) in ${elapsed_ms}ms)"
        fi
    } > "${payload_file}" 2>&1

    cat "${payload_file}"
    if [[ "${failures}" -ne 0 ]]; then
        return 1
    fi
    if [[ "${NO_CACHE}" -eq 0 && -n "${cache_hash}" ]]; then
        gate_cache_store "${repo_root}" "runtime_behavioral_gate" "${cache_hash}" "${payload_file}"
    fi
    return 0
}

run_self_test() {
    WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/runtime_behavioral_selftest.XXXXXX")"
    local fx="${WORK_TMP}/fixture"
    local r_pos="${WORK_TMP}/receipts_pos"
    local r_miss_op="${WORK_TMP}/receipts_miss_op"
    local r_miss_tool="${WORK_TMP}/receipts_miss_tool"
    local r_empty="${WORK_TMP}/receipts_empty"
    mkdir -p "${fx}/src/diffusion" "${fx}/src/server" "${fx}/scripts/gates" \
        "${r_pos}" "${r_miss_op}" "${r_miss_tool}" "${r_empty}"

    cat > "${fx}/src/diffusion/image_ops_schema.v" <<'EOF'
module diffusion

pub fn canonical_image_op_schemas() []ImageOpSchemaSpec {
	return [
		ImageOpSchemaSpec{
			op: 'tone.levels', family: 'tone'
			server_exec: true
		},
		ImageOpSchemaSpec{
			op: 'fx.blur', family: 'fx'
			server_exec: true
		},
		ImageOpSchemaSpec{
			op: 'draw.stroke', family: 'draw'
			server_exec: true
		},
		ImageOpSchemaSpec{
			op: 'style.clear', family: 'style'
			client_only: true
		},
	]
}
EOF
    cat > "${fx}/src/server/image_agent_store.v" <<'EOF'
module server

const image_agent_known_tool_names = [
	'list_assets',
	'run_deterministic_ops',
	'inspect_result',
]
EOF

    # Positive control receipts (all 3 server_exec ops + all 3 tools; client_only excluded).
    cat > "${r_pos}/ops.receipt" <<'EOF'
PASS|image_op|tone.levels|test_levels
PASS|image_op|fx.blur|test_blur
PASS|image_op|draw.stroke|test_stroke
EOF
    cat > "${r_pos}/tools.receipt" <<'EOF'
PASS|agent_tool|list_assets|test_list
PASS|agent_tool|run_deterministic_ops|test_ops
PASS|agent_tool|inspect_result|test_inspect
EOF

    # Sabotage 1: missing 1 op (fx.blur) from runtime receipt.
    cat > "${r_miss_op}/ops.receipt" <<'EOF'
PASS|image_op|tone.levels|test_levels
PASS|image_op|draw.stroke|test_stroke
EOF
    # Sabotage 2: missing 1 tool (inspect_result) from runtime receipt.
    cat > "${r_miss_tool}/tools.receipt" <<'EOF'
PASS|agent_tool|list_assets|test_list
PASS|agent_tool|run_deterministic_ops|test_ops
EOF

    local out="" rc=0
    echo "=== runtime_behavioral_gate.sh --self-test ==="

    # Positive control: ops + tools PASS
    out="$(verify_image_ops_receipts "${fx}" "${r_pos}" 2>&1)" || { echo "SELF-TEST FAIL pos_ops: ${out}" >&2; return 1; }
    [[ "${out}" == *"covered=3/3"* ]] || { echo "SELF-TEST FAIL pos_ops count mismatch: ${out}" >&2; return 1; }
    echo "  [PASS] Positive control (image_ops 3/3, client_only excluded): GREEN"

    out="$(verify_agent_tools_receipts "${fx}" "${r_pos}" 2>&1)" || { echo "SELF-TEST FAIL pos_tools: ${out}" >&2; return 1; }
    [[ "${out}" == *"covered=3/3"* ]] || { echo "SELF-TEST FAIL pos_tools count mismatch: ${out}" >&2; return 1; }
    echo "  [PASS] Positive control (agent_tools 3/3): GREEN"

    # Sabotage 1: missing 1 op MUST FAIL CLOSED
    set +e
    out="$(verify_image_ops_receipts "${fx}" "${r_miss_op}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 || "${out}" != *"fx.blur"* ]]; then
        echo "SELF-TEST FAIL sabotage_missing_op did not fail closed naming fx.blur (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "  [PASS] Sabotage 1 (missing op fx.blur from receipt): RED caught"

    # Sabotage 2: missing 1 tool MUST FAIL CLOSED
    set +e
    out="$(verify_agent_tools_receipts "${fx}" "${r_miss_tool}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 || "${out}" != *"inspect_result"* ]]; then
        echo "SELF-TEST FAIL sabotage_missing_tool did not fail closed naming inspect_result (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "  [PASS] Sabotage 2 (missing tool inspect_result from receipt): RED caught"

    # Sabotage 3: empty receipt dir (lexical-only / zero execution) MUST FAIL CLOSED
    set +e
    out="$(verify_image_ops_receipts "${fx}" "${r_empty}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL sabotage_empty_ops did not fail closed" >&2
        return 1
    fi
    set +e
    out="$(verify_agent_tools_receipts "${fx}" "${r_empty}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL sabotage_empty_tools did not fail closed" >&2
        return 1
    fi
    echo "  [PASS] Sabotage 3 (empty receipt dir / no execution): RED caught"

    # Sabotage 4 + Positive control: modular param_prop and knob hooks
    printf 'diffusion.cfg_scale\nllm.temperature\n' > "${fx}/scripts/gates/param_propagation_manifest.txt"
    printf 'runtime.max_batch_size\n' > "${fx}/scripts/gates/knob_runtime_manifest.txt"
    set +e
    out="$(verify_param_propagation_receipts "${fx}" "${r_empty}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 || "${out}" != *"diffusion.cfg_scale"* ]]; then
        echo "SELF-TEST FAIL sabotage_param_prop_hook did not fail closed (rc=${rc}): ${out}" >&2
        return 1
    fi
    set +e
    out="$(verify_knob_runtime_receipts "${fx}" "${r_empty}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 || "${out}" != *"runtime.max_batch_size"* ]]; then
        echo "SELF-TEST FAIL sabotage_knob_hook did not fail closed (rc=${rc}): ${out}" >&2
        return 1
    fi
    cat > "${r_pos}/hooks.receipt" <<'EOF'
PASS|param_prop|diffusion.cfg_scale|test_cfg_prop
PASS|param_prop|llm.temperature|test_temp_prop
PASS|knob|runtime.max_batch_size|test_knob_batch
EOF
    verify_param_propagation_receipts "${fx}" "${r_pos}" >/dev/null || { echo "SELF-TEST FAIL pos_param_prop_hook" >&2; return 1; }
    verify_knob_runtime_receipts "${fx}" "${r_pos}" >/dev/null || { echo "SELF-TEST FAIL pos_knob_hook" >&2; return 1; }
    echo "  [PASS] Sabotage 4 + Positive control (modular param_prop & knob hooks): RED caught / GREEN"

    # Real-repo dynamic single-source extraction sanity check
    local real_ops="" real_tools="" ops_n=0 tools_n=0
    real_ops="$(extract_canonical_server_ops "${DEFAULT_REPO_ROOT}/src/diffusion/image_ops_schema.v")"
    real_tools="$(extract_canonical_agent_tools "${DEFAULT_REPO_ROOT}/src/server/image_agent_store.v")"
    ops_n="$(rbg_count_lines "${real_ops}")"
    tools_n="$(rbg_count_lines "${real_tools}")"
    if [[ "${ops_n}" -lt 50 || "${tools_n}" -lt 19 ]]; then
        echo "SELF-TEST FAIL real-repo dynamic extraction too small: ops=${ops_n} tools=${tools_n}" >&2
        return 1
    fi
    echo "  [PASS] Real-repo dynamic single-source extraction: server_exec_ops=${ops_n}, agent_tools=${tools_n}"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

run_gate "${REPO_ROOT}" || exit $?
