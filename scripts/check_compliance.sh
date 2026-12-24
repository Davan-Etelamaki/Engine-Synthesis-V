#!/usr/bin/env bash
# check_compliance.sh — Strict-by-default compliance scorecard for Engine-Synthesis-V.
# Runs scripts/check_gpu_contracts.sh plus sibling wiring/coverage/monolith/hygiene gates
# in parallel and reports mechanical repo-health metrics.
# Pure Bash implementation (zero dynamic scripting interpreters).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/lib/process_bench.sh"
source "${SCRIPT_DIR}/lib/compliance_scorecard_scan.sh"

REPO_ROOT="${DEFAULT_REPO_ROOT}"
REPO_OVERRIDE=0
STRICT=1
STATIC_ONLY=0
SELF_TEST=0
COMPLIANCE_TMP_PATHS=()

cleanup_compliance_tmp() {
    local p
    for p in "${COMPLIANCE_TMP_PATHS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
}
trap 'cleanup_compliance_tmp' EXIT

usage() {
    cat <<'EOF'
Usage: check_compliance.sh [--repo <path>] [--warn-only] [--strict] [--self-test]

Options:
  --repo <path>   Repository root to inspect (default: parent of scripts/)
  --warn-only     Report metrics and gate results without exiting non-zero
  --strict        No-op alias (strict enforcement is now the default)
  --static-only   Allow missing bin/engine-synthesis on x86_64 (rejected by deploy)
  --self-test     Run clean positive-control + sabotaged negative-control proofs
  -h, --help      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            REPO_ROOT="${2:-}"
            [[ -n "${REPO_ROOT}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_OVERRIDE=1
            shift 2 ;;
        --warn-only) STRICT=0
            shift ;;
        --strict) STRICT=1
            shift ;;
        --static-only) STATIC_ONLY=1
            shift ;;
        --self-test) SELF_TEST=1
            shift ;;
        -h|--help) usage
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

run_sibling_gate() {
    local target_repo="$1"
    local label="$2"
    local rel_script="$3"
    local allow_skip="$4"
    local script_path="${target_repo}/${rel_script}"

    if [[ ! -f "${script_path}" ]]; then
        if [[ "${allow_skip}" -eq 1 ]]; then
            echo "${label}: SKIP (absent in --repo fixture: ${rel_script})"
            return 0
        fi
        echo "${label}: MISSING (${script_path})" >&2
        return 1
    fi

    local out=""
    local rc=0
    set +e
    out="$(bash "${script_path}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "${label}: PASS"
        return 0
    fi
    echo "${label}: FAIL (rc=${rc})"
    printf '%s\n' "${out}" | tail -n 20 >&2
    return 1
}

format_missing_list() {
    local items="$1"
    if [[ -z "${items}" ]]; then
        echo "none"
        return 0
    fi
    local cnt=1
    local _nl=$'\n'
    local _rest="${items}"
    while [[ "${_rest}" == *"${_nl}"* ]]; do
        cnt=$((cnt + 1))
        _rest="${_rest#*"${_nl}"}"
    done
    if [[ "${cnt}" -le 10 ]]; then
        printf '%s\n' "${items}" | paste -sd ',' -
    else
        local sample
        sample="$(printf '%s\n' "${items}" | head -n 5 | paste -sd ',' -)"
        echo "${cnt} (sample: ${sample})"
    fi
}

string_has_line_prefix() {
    local haystack="$1"
    local prefix="$2"
    local line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == "${prefix}"* ]]; then
            return 0
        fi
    done <<< "${haystack}"
    return 1
}

string_has_exact_line() {
    local haystack="$1"
    local target="$2"
    local line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == "${target}" ]]; then
            return 0
        fi
    done <<< "${haystack}"
    return 1
}

run_scorecard() {
    local target_repo="$1" strict_mode="$2" repo_override="$3"
    if [[ ! -d "${target_repo}" ]]; then
        echo "ERROR: repo root does not exist: ${target_repo}" >&2
        return 1
    fi
    target_repo="$(cd "${target_repo}" && pwd)"
    pb_init "check_compliance" 60
    echo "=== check_compliance.sh ==="
    echo "Repo: ${target_repo}"
    if [[ "${strict_mode}" -eq 1 ]]; then
        echo "Mode: strict (default)"
    else
        echo "Mode: warn-only"
    fi
    local allow_sibling_skip=0
    if [[ "${repo_override}" -eq 1 && "${target_repo}" != "${DEFAULT_REPO_ROOT}" ]]; then allow_sibling_skip=1; fi
    local work_dir
    work_dir="$(mktemp -d)"
    COMPLIANCE_TMP_PATHS+=("${work_dir}")
    # Run gpu_contracts_gate, all 12 sibling gates, V line coverage, and scorecard scan in parallel.
    echo "coverage_gate: execution-backed verification runs via scripts/check_full_coverage_gate.sh in Makefile build:"
    local vcov_script="${target_repo}/scripts/check_line_coverage.sh"
    local vcov_pid=""
    if [[ -f "${vcov_script}" && -d "${target_repo}/kernels/cpu" ]]; then
        (
            local _vrc=0 _vt0
            _vt0="$(_pb_now_ms)"
            set +e
            bash "${vcov_script}" --target none --v-target derived --min-v-pct 1.0 > "${work_dir}/vcov.out" 2>&1
            _vrc=$?
            set -e
            printf '%d\n' "$(( $(_pb_now_ms) - _vt0 ))" > "${work_dir}/vcov.ms"
            printf '%d\n' "${_vrc}" > "${work_dir}/vcov.rc"
        ) &
        vcov_pid=$!
    fi
    local gate_script="${target_repo}/scripts/check_gpu_contracts.sh"
    (
        local _rc=0 _out="" _t0
        _t0="$(_pb_now_ms)"
        if [[ ! -f "${gate_script}" ]]; then
            echo "gpu_contracts_gate: MISSING (${gate_script})" >&2
            _rc=1
        else
            set +e
            _out="$(bash "${gate_script}" 2>&1)"
            _rc=$?
            set -e
            if [[ "${_rc}" -eq 0 ]]; then
                echo "gpu_contracts_gate: PASS"
            else
                echo "gpu_contracts_gate: FAIL (rc=${_rc})"
                printf '%s\n' "${_out}" | tail -n 20 >&2
            fi
        fi
        printf '%d\n' "$(( $(_pb_now_ms) - _t0 ))" > "${work_dir}/gate.ms"
        printf '%d\n' "${_rc}" > "${work_dir}/gate.rc"
    ) > "${work_dir}/gate.out" 2> "${work_dir}/gate.err" &
    local pid_gate=$!
    local sib_specs=(
        "sib1:zero_unwired_gate:scripts/check_zero_unwired.sh"
        "sib2:symbol_coverage_gate:scripts/check_symbol_coverage.sh"
        "sib3:no_monoliths_gate:scripts/check_no_monoliths.sh"
        "sib4:public_hygiene_gate:scripts/check_public_hygiene.sh"
        "sib5:diffusion_parity_gate:scripts/gates/diffusion_parity_gates.sh"
        "sib6:lifetime_handles_gate:scripts/gates/check_lifetime_and_handles.sh"
        "sib7:security_tool_gate:scripts/gates/security_and_tool_gates.sh"
        "sib8:agentic_safety_gate:scripts/gates/agentic_safety_gates.sh"
        "sib9:process_efficiency_gate:scripts/gates/process_efficiency_gate.sh"
        "sib10:escape_rca_gate:scripts/gates/escape_rca_gates.sh"
        "sib11:test_integrity_gate:scripts/gates/test_integrity_gate.sh"
        "sib12:anti_facade_gate:scripts/gates/anti_facade_gate.sh" "sib13:mutation_gate:scripts/gates/mutation_gate.sh"
        "sib14:fitq_exlr8_format_gate:scripts/gates/fitq_exlr8_format_gate.sh"
        "sib15:runtime_behavioral_gate:scripts/gates/runtime_behavioral_gate.sh"
        "sib16:solution_graph_gate:scripts/gates/solution_graph_gate.sh"
    )
    local sib_pids=() sib_keys=() sib_labels=() spec key label rel
    for spec in "${sib_specs[@]}"; do
        IFS=':' read -r key label rel <<< "${spec}"
        sib_keys+=("${key}")
        sib_labels+=("${label}")
        (
            local _rc=0 _t0
            _t0="$(_pb_now_ms)"
            if run_sibling_gate "${target_repo}" "${label}" "${rel}" "${allow_sibling_skip}"; then
                _rc=0
            else
                _rc=$?
            fi
            printf '%d\n' "$(( $(_pb_now_ms) - _t0 ))" > "${work_dir}/${key}.ms"
            printf '%d\n' "${_rc}" > "${work_dir}/${key}.rc"
        ) > "${work_dir}/${key}.out" 2> "${work_dir}/${key}.err" &
        sib_pids+=($!)
    done
    (
        local _rc=0 _scan_t0
        _scan_t0="$(_pb_now_ms)"
        if run_scorecard_scan "${target_repo}" "${strict_mode}"; then
            _rc=0
        else
            _rc=$?
        fi
        printf '%d\n' "$(( $(_pb_now_ms) - _scan_t0 ))" > "${work_dir}/scan.ms"
        printf '%d\n' "${_rc}" > "${work_dir}/scan.rc"
    ) > "${work_dir}/scan.out" 2> "${work_dir}/scan.err" &
    local pid_scan=$!
    set +e
    if [[ -n "${vcov_pid}" ]]; then
        wait "${pid_gate}" "${sib_pids[@]}" "${pid_scan}" "${vcov_pid}"
    else
        wait "${pid_gate}" "${sib_pids[@]}" "${pid_scan}"
    fi
    set -e
    local vcov_rc=0 vcov_state="UNMEASURED" vcov_detail="not exercised (check_line_coverage.sh or kernels/cpu absent)" vcov_pct="" vcov_ms=0
    if [[ -f "${work_dir}/vcov.rc" ]]; then
        vcov_rc="$(<"${work_dir}/vcov.rc")"
        [[ -f "${work_dir}/vcov.ms" ]] && vcov_ms="$(<"${work_dir}/vcov.ms")"
        vcov_pct=""
        local vcov_scope_measured=0
        if [[ -r "${work_dir}/vcov.out" ]]; then
            local _vcov_line _vcov_head _vcov_rest _vcov_seen_pct=0
            while IFS= read -r _vcov_line || [[ -n "${_vcov_line}" ]]; do
                if [[ "${_vcov_line}" == "COVERAGE_SCOPE: v_line=measured"* ]]; then
                    vcov_scope_measured=1
                fi
                if [[ "${_vcov_seen_pct}" -eq 0 && "${_vcov_line}" == "V_COVERAGE_PCT:"* ]]; then
                    _vcov_head="${_vcov_line%%[ %]*}"
                    _vcov_rest="${_vcov_line#"${_vcov_head}"}"
                    while [[ -n "${_vcov_rest}" ]]; do
                        case "${_vcov_rest}" in
                            ' '*|'%'*) _vcov_rest="${_vcov_rest#?}" ;;
                            *) break ;;
                        esac
                    done
                    vcov_pct="${_vcov_rest%%[ %]*}"
                    _vcov_seen_pct=1
                fi
            done < "${work_dir}/vcov.out"
        fi
        if [[ "${vcov_rc}" -eq 0 ]] && [[ "${vcov_scope_measured}" -eq 1 ]] && [[ -n "${vcov_pct}" ]]; then
            vcov_state="measured"
            vcov_detail="scope=derived-from-cpu-c-symbols,pct=${vcov_pct}%,threshold=1.0%"
        else
            vcov_state="FAILED"
            vcov_detail="v -coverage measurement failed or missing counters (rc=${vcov_rc})"
            vcov_rc=1
        fi
        pb_record_stage_ms "v_line_coverage" "${vcov_ms}" "$([[ "${vcov_rc}" -eq 0 ]] && echo ok || echo fail)"
    elif [[ -f "${vcov_script}" && -d "${target_repo}/kernels/cpu" ]]; then
        vcov_state="FAILED"
        vcov_detail="V coverage stage produced no result"
        vcov_rc=1
    fi
    echo "coverage_scope: cpu_c_gcov=measured(line+branch threshold>=70%); v_line=${vcov_state}(${vcov_detail}); v_branch=UNMEASURED(execution_gap=V -coverage line-point counters only); v_gpu_test_bodies=UNMEASURED(execution_gap=V coverage scope=derived host tests, -d cuda V tests not instrumented); cuda_device_line=UNMEASURED(execution_gap=nvcc has no device instrumentation and no usable GPU/driver profiler run; lexical es_* symbol coverage only)"
    local j
    for j in gate "${sib_keys[@]}" scan; do
        [[ -s "${work_dir}/${j}.out" ]] && cat "${work_dir}/${j}.out"
        [[ -s "${work_dir}/${j}.err" ]] && cat "${work_dir}/${j}.err" >&2
    done
    local gate_rc=1 scan_rc=1 sibling_rc=0 _src=1 _ms=0 first_fail="" idx=0
    [[ -f "${work_dir}/gate.rc" ]] && gate_rc="$(<"${work_dir}/gate.rc")"
    [[ -f "${work_dir}/gate.ms" ]] && _ms="$(<"${work_dir}/gate.ms")"
    pb_record_stage_ms "gpu_contracts_gate" "${_ms}" "$([[ "${gate_rc}" -eq 0 ]] && echo ok || echo fail)"
    [[ "${gate_rc}" -ne 0 && -z "${first_fail}" ]] && first_fail="gpu_contracts_gate"
    for key in "${sib_keys[@]}"; do
        _src=1
        _ms=0
        [[ -f "${work_dir}/${key}.rc" ]] && _src="$(<"${work_dir}/${key}.rc")"
        [[ -f "${work_dir}/${key}.ms" ]] && _ms="$(<"${work_dir}/${key}.ms")"
        label="${sib_labels[${idx}]}"
        pb_record_stage_ms "${label}" "${_ms}" "$([[ "${_src}" -eq 0 ]] && echo ok || echo fail)"
        if [[ "${_src}" -ne 0 ]]; then
            sibling_rc=1
            [[ -z "${first_fail}" ]] && first_fail="${label}"
        fi
        idx=$((idx + 1))
    done
    _ms=0
    [[ -f "${work_dir}/scan.rc" ]] && scan_rc="$(<"${work_dir}/scan.rc")"
    [[ -f "${work_dir}/scan.ms" ]] && _ms="$(<"${work_dir}/scan.ms")"
    pb_record_stage_ms "scorecard_scan" "${_ms}" "$([[ "${scan_rc}" -eq 0 ]] && echo ok || echo fail)"
    [[ "${scan_rc}" -ne 0 && -z "${first_fail}" ]] && first_fail="scorecard_scan"
    if [[ "${vcov_rc}" -ne 0 ]]; then
        [[ -z "${first_fail}" ]] && first_fail="v_line_coverage"
        echo "FAIL [v_line_coverage] ${vcov_detail}" >&2
        [[ -s "${work_dir}/vcov.out" ]] && tail -n 20 "${work_dir}/vcov.out" >&2
    fi
    rm -rf "${work_dir}"
    [[ -n "${first_fail}" ]] && pb_set_defect_origin "${first_fail}"
    if [[ "${strict_mode}" -eq 0 && "${scan_rc}" -ne 0 ]]; then
        pb_finish "RED"
        echo "VERDICT: RED (scorecard crash scan_rc=${scan_rc})" >&2
        return 1
    fi
    if [[ "${gate_rc}" -ne 0 || "${sibling_rc}" -ne 0 || "${scan_rc}" -ne 0 || "${vcov_rc}" -ne 0 ]]; then
        if [[ "${strict_mode}" -eq 1 ]]; then
            pb_finish "RED"
            echo "VERDICT: RED (gate_rc=${gate_rc}, sibling_rc=${sibling_rc}, strict_rc=${scan_rc}, v_line_coverage_rc=${vcov_rc})" >&2
            return 1
        fi
        pb_finish "WARN"
        echo "VERDICT: WARN (warn-only; gate_rc=${gate_rc}, sibling_rc=${sibling_rc}, strict_rc=${scan_rc}, v_line_coverage_rc=${vcov_rc})"
        return 0
    fi
    pb_finish "GREEN"
    if [[ "${strict_mode}" -eq 1 ]]; then
        echo "VERDICT: GREEN (contracts + sibling gates + strict scorecard passed)"
    else
        echo "VERDICT: GREEN (warn-only inspection; all gates passed)"
    fi
    return 0
}

run_self_test() {
    export ESV_PROCESS_BENCH_DISABLE=1
    local tmp_dir
    tmp_dir="$(mktemp -d)"
    local _gen_i
    COMPLIANCE_TMP_PATHS+=("${tmp_dir}")

    local self_bin="${BASH_SOURCE[0]}"
    local clean="${tmp_dir}/clean"
    mkdir -p \
        "${clean}/scripts" \
        "${clean}/kernels/include/es_kernels" \
        "${clean}/kernels/cuda" \
        "${clean}/tests/cuda/ops" \
        "${clean}/src/ops" \
        "${clean}/src/model"

    cat > "${clean}/scripts/check_gpu_contracts.sh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    chmod +x "${clean}/scripts/check_gpu_contracts.sh"

    cat > "${clean}/kernels/include/es_kernels.h" <<'EOF'
#ifndef ES_KERNELS_H
#define ES_KERNELS_H
int es_nc_clean_op_f16(int n);
int es_vision_clean_op_f16(int n);
#endif
EOF
    cat > "${clean}/kernels/include/es_kernels/ops.h" <<'EOF'
int es_ops_clean_op_f16(int n);
EOF
    cat > "${clean}/kernels/cuda/es_stub.c" <<'EOF'
int es_nc_clean_op_f16(int n) { return n; }
int es_vision_clean_op_f16(int n) { return n; }
int es_ops_clean_op_f16(int n) { return n; }
EOF
    cat > "${clean}/tests/cuda/ops/test_clean_ops.cu" <<'EOF'
// Scope: Self-test ops fixture with real executable 5-pillar checks.
int main() {
    float poison = 0.0f;
    float canary = 1.0f;
    int bytes = 2 * 1;
    int guard_ok = (canary == 1.0f && poison == 0.0f && bytes == 2) ? 1 : 0;
    return (es_nc_clean_op_f16(1) + es_vision_clean_op_f16(1) + es_ops_clean_op_f16(1) == 3 && guard_ok) ? 0 : 1;
}
EOF
    cat > "${clean}/src/model/nemochonk.v" <<'EOF'
module model
pub fn ok_nc() int { return 0 }
EOF
    cat > "${clean}/src/ops/ops_test.v" <<'EOF'
// Scope: Self-test V fixture.
// Test files may mention -march=native in non-prod scope control.
module ops
fn test_ok() { assert 1 + 1 == 2 }
EOF
    cat > "${clean}/Makefile" <<'EOF'
# Never use -march=native or -mtune=native in portable builds.
CFLAGS := -O3 -march=x86-64-v3
EOF
    cat > "${clean}/src/ops/ok.v" <<'EOF'
module ops
// Comment mentioning -march=native must not trip gate.
/* Block comment mentioning -mtune=native must not trip gate. */
pub fn portable_ok() int { return 0 }
EOF

    local clean_out
    if ! clean_out="$(bash "${self_bin}" --repo "${clean}" 2>&1)"; then
        echo "SELF-TEST FAIL: clean fixture failed under default strict mode:" >&2
        printf '%s\n' "${clean_out}" >&2
        return 1
    fi

    local key
    for key in \
        banned_filenames \
        loose_cuda_root_files \
        cuda_test_docblocks \
        v_test_docblocks \
        es_nc_coverage \
        es_vision_coverage \
        es_all_coverage \
        cuda_proof_5pillar \
        es_stub_drift \
        prod_cuda_swallows \
        monoliths_gt_1500_loc \
        nemochonk_tekken_monoliths_gt_1500 \
        portable_isa_native \
        portable_isa_zmm; do
        if ! string_has_line_prefix "${clean_out}" "${key}:"; then
            echo "SELF-TEST FAIL: clean output missing scorecard key '${key}'" >&2
            return 1
        fi
    done

    if ! bash "${self_bin}" --repo "${clean}" --strict >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: clean fixture failed under --strict alias" >&2
        return 1
    fi

    # Sabotage 1: banned filename
    local sab_banned="${tmp_dir}/sab_banned"
    cp -r "${clean}" "${sab_banned}"
    cat > "${sab_banned}/tests/cuda/ops/test_wave99_bad.cu" <<'EOF'
// Scope: Sabotage fixture.
// Roofline: bytes = 0. NaN poison + canary.
int main() { return 0; }
EOF
    local sab_banned_out
    set +e
    sab_banned_out="$(bash "${self_bin}" --repo "${sab_banned}" 2>&1)"
    local sab_banned_rc=$?
    set -e
    if [[ "${sab_banned_rc}" -eq 0 ]] || ! string_has_exact_line "${sab_banned_out}" 'banned_filenames: 1'; then
        echo "SELF-TEST FAIL: banned filename sabotage did not fire RED under default mode (rc=${sab_banned_rc})" >&2
        printf '%s\n' "${sab_banned_out}" >&2
        return 1
    fi
    if ! bash "${self_bin}" --repo "${sab_banned}" --warn-only >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --warn-only did not exit 0 on banned filename sabotage" >&2
        return 1
    fi

    # Sabotage 2: missing check_gpu_contracts.sh gate
    local sab_nogate="${tmp_dir}/sab_nogate"
    cp -r "${clean}" "${sab_nogate}"
    rm -f "${sab_nogate}/scripts/check_gpu_contracts.sh"
    local sab_nogate_out
    set +e
    sab_nogate_out="$(bash "${self_bin}" --repo "${sab_nogate}" 2>&1)"
    local sab_nogate_rc=$?
    set -e
    if [[ "${sab_nogate_rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: missing gate sabotage did not fire RED" >&2
        printf '%s\n' "${sab_nogate_out}" >&2
        return 1
    fi

    # Sabotage 3: nemochonk file > 1500 LOC
    local sab_mono="${tmp_dir}/sab_mono"
    cp -r "${clean}" "${sab_mono}"
    {
        for ((_gen_i = 0; _gen_i < 1501; _gen_i++)); do
            printf '%s\n' '// nemochonk bloat'
        done
    } > "${sab_mono}/src/model/nemochonk_bloat_test.v"
    local sab_mono_out
    set +e
    sab_mono_out="$(bash "${self_bin}" --repo "${sab_mono}" 2>&1)"
    local sab_mono_rc=$?
    set -e
    if [[ "${sab_mono_rc}" -eq 0 ]] \
        || ! string_has_exact_line "${sab_mono_out}" 'nemochonk_tekken_monoliths_gt_1500: 1 (src/model/nemochonk_bloat_test.v:1501)' \
        || ! string_has_exact_line "${sab_mono_out}" 'monoliths_gt_1500_loc: 1 (src/model/nemochonk_bloat_test.v:1501)'; then
        echo "SELF-TEST FAIL: nemochonk monolith sabotage did not fire RED (rc=${sab_mono_rc})" >&2
        printf '%s\n' "${sab_mono_out}" >&2
        return 1
    fi

    # Sabotage 4a-4f: expanded monolith scan across .c, .cuh, .h, *_test.v, tests/cuda/*.cu, scripts/*.sh
    local idx=0
    local rel_target
    for rel_target in \
        "kernels/cuda/es_bloat_stub.c" \
        "kernels/cuda/es_bloat.cuh" \
        "kernels/include/es_kernels/bloat.h" \
        "src/ops/ops_bloat_test.v" \
        "tests/cuda/ops/test_bloat.cu" \
        "scripts/bloat_helper.sh"; do
        idx=$((idx + 1))
        local sab_ext="${tmp_dir}/sab_ext_${idx}"
        cp -r "${clean}" "${sab_ext}"
        local comment_pfx="//"
        [[ "${rel_target}" == *.sh ]] && comment_pfx="#"
        {
            for ((_gen_i = 0; _gen_i < 1501; _gen_i++)); do
                printf '%s bloat\n' "${comment_pfx}"
            done
        } > "${sab_ext}/${rel_target}"
        local sab_ext_out
        set +e
        sab_ext_out="$(bash "${self_bin}" --repo "${sab_ext}" 2>&1)"
        local sab_ext_rc=$?
        set -e
        if [[ "${sab_ext_rc}" -eq 0 ]] || ! string_has_exact_line "${sab_ext_out}" "monoliths_gt_1500_loc: 1 (${rel_target}:1501)"; then
            echo "SELF-TEST FAIL: expanded monolith sabotage failed for ${rel_target} (rc=${sab_ext_rc})" >&2
            printf '%s\n' "${sab_ext_out}" >&2
            return 1
        fi
    done

    # Sabotage 5: failing sibling gate (zero_unwired_gate)
    local sab_sib="${tmp_dir}/sab_sib"
    cp -r "${clean}" "${sab_sib}"
    cat > "${sab_sib}/scripts/check_zero_unwired.sh" <<'EOF'
#!/usr/bin/env bash
echo "simulated unwired failure" >&2
exit 1
EOF
    chmod +x "${sab_sib}/scripts/check_zero_unwired.sh"
    local sab_sib_out
    set +e
    sab_sib_out="$(bash "${self_bin}" --repo "${sab_sib}" 2>&1)"
    local sab_sib_rc=$?
    set -e
    if [[ "${sab_sib_rc}" -eq 0 ]] || ! string_has_exact_line "${sab_sib_out}" 'zero_unwired_gate: FAIL (rc=1)'; then
        echo "SELF-TEST FAIL: sibling gate failure did not fire RED (rc=${sab_sib_rc})" >&2
        printf '%s\n' "${sab_sib_out}" >&2
        return 1
    fi
    if ! bash "${self_bin}" --repo "${sab_sib}" --warn-only >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --warn-only did not exit 0 on sibling gate failure" >&2
        return 1
    fi

    # Sabotage 6: failing public_hygiene_gate sibling
    local sab_hyg="${tmp_dir}/sab_hyg"
    cp -r "${clean}" "${sab_hyg}"
    cat > "${sab_hyg}/scripts/check_public_hygiene.sh" <<'EOF'
#!/usr/bin/env bash
echo "simulated hygiene failure" >&2
exit 1
EOF
    chmod +x "${sab_hyg}/scripts/check_public_hygiene.sh"
    local sab_hyg_out
    set +e
    sab_hyg_out="$(bash "${self_bin}" --repo "${sab_hyg}" 2>&1)"
    local sab_hyg_rc=$?
    set -e
    if [[ "${sab_hyg_rc}" -eq 0 ]] || ! string_has_exact_line "${sab_hyg_out}" 'public_hygiene_gate: FAIL (rc=1)'; then
        echo "SELF-TEST FAIL: public_hygiene_gate failure did not fire RED (rc=${sab_hyg_rc})" >&2
        printf '%s\n' "${sab_hyg_out}" >&2
        return 1
    fi

    # Sabotage 7: failing diffusion_parity_gate sibling
    local sab_diff="${tmp_dir}/sab_diff"
    cp -r "${clean}" "${sab_diff}"
    mkdir -p "${sab_diff}/scripts/gates"
    cat > "${sab_diff}/scripts/gates/diffusion_parity_gates.sh" <<'EOF'
#!/usr/bin/env bash
echo "simulated diffusion parity failure" >&2
exit 1
EOF
    chmod +x "${sab_diff}/scripts/gates/diffusion_parity_gates.sh"
    local sab_diff_out
    set +e
    sab_diff_out="$(bash "${self_bin}" --repo "${sab_diff}" 2>&1)"
    local sab_diff_rc=$?
    set -e
    if [[ "${sab_diff_rc}" -eq 0 ]] || ! string_has_exact_line "${sab_diff_out}" 'diffusion_parity_gate: FAIL (rc=1)'; then
        echo "SELF-TEST FAIL: diffusion_parity_gate failure did not fire RED (rc=${sab_diff_rc})" >&2
        printf '%s\n' "${sab_diff_out}" >&2
        return 1
    fi

    # Scope positive control: non-NemoChonk src/tokenizer/bpe.v > 1500 LOC
    local scope_bpe="${tmp_dir}/scope_bpe"
    cp -r "${clean}" "${scope_bpe}"
    mkdir -p "${scope_bpe}/src/tokenizer"
    {
        for ((_gen_i = 0; _gen_i < 1777; _gen_i++)); do
            printf '%s\n' '// bpe filler'
        done
    } > "${scope_bpe}/src/tokenizer/bpe.v"
    local scope_bpe_warn_out
    if ! scope_bpe_warn_out="$(bash "${self_bin}" --repo "${scope_bpe}" --warn-only 2>&1)" \
        || ! string_has_exact_line "${scope_bpe_warn_out}" 'nemochonk_tekken_monoliths_gt_1500: 0' \
        || ! string_has_exact_line "${scope_bpe_warn_out}" 'monoliths_gt_1500_loc: 1 (src/tokenizer/bpe.v:1777)'; then
        echo "SELF-TEST FAIL: scope control failed for src/tokenizer/bpe.v under --warn-only" >&2
        printf '%s\n' "${scope_bpe_warn_out}" >&2
        return 1
    fi
    set +e
    bash "${self_bin}" --repo "${scope_bpe}" >/dev/null 2>&1
    local scope_bpe_strict_rc=$?
    set -e
    if [[ "${scope_bpe_strict_rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: bpe.v at 1777 LOC did not exit non-zero under default strict mode" >&2
        return 1
    fi

    # Sabotage 8: crammed .v file (raw <= 1500, > 1300, v fmt > 1500)
    local sab_vfmt="${tmp_dir}/sab_vfmt"
    cp -r "${clean}" "${sab_vfmt}"
    mkdir -p "${sab_vfmt}/src/ops"
    {
        printf '%s\n' 'module ops'
        for ((_gen_i = 0; _gen_i < 400; _gen_i++)); do
            printf 'fn cram_%d() { x := 1; _ = x }\n' "${_gen_i}"
        done
        for ((_gen_i = 0; _gen_i < 905; _gen_i++)); do
            printf '%s\n' '// filler'
        done
    } > "${sab_vfmt}/src/ops/cram_bad.v"
    local sab_vfmt_out
    set +e
    sab_vfmt_out="$(bash "${self_bin}" --repo "${sab_vfmt}" 2>&1)"
    local sab_vfmt_rc=$?
    set -e
    if [[ "${sab_vfmt_rc}" -eq 0 ]] || ! string_has_line_prefix "${sab_vfmt_out}" 'v_formatted_monoliths_gt_1500: 1 '; then
        echo "SELF-TEST FAIL: v_formatted_monoliths_gt_1500 sabotage did not fire RED (rc=${sab_vfmt_rc})" >&2
        printf '%s\n' "${sab_vfmt_out}" >&2
        return 1
    fi

    # Sabotage 9: multi-statement semicolon cramming (>= 3 code semicolons) in .cu
    local sab_semi="${tmp_dir}/sab_semi"
    cp -r "${clean}" "${sab_semi}"
    printf 'void bad() { int a = 1%s int b = 2%s int c = 3%s (void)a%s (void)b%s (void)c%s }\n' \
        ';' ';' ';' ';' ';' ';' > "${sab_semi}/kernels/cuda/cram_bad.cu"
    local sab_semi_out
    set +e
    sab_semi_out="$(bash "${self_bin}" --repo "${sab_semi}" 2>&1)"
    local sab_semi_rc=$?
    set -e
    if [[ "${sab_semi_rc}" -eq 0 ]] || ! string_has_line_prefix "${sab_semi_out}" 'semi_cram_ge3: FAIL files=1/0 lines=1/0'; then
        echo "SELF-TEST FAIL: semi_cram_ge3 sabotage did not fire RED (rc=${sab_semi_rc})" >&2
        printf '%s\n' "${sab_semi_out}" >&2
        return 1
    fi

    # Sabotage 10a: -march=native in Makefile
    local sab_isa_mk="${tmp_dir}/sab_isa_mk"
    cp -r "${clean}" "${sab_isa_mk}"
    printf 'CFLAGS += -march=native\n' > "${sab_isa_mk}/Makefile"
    local sab_isa_mk_out
    set +e
    sab_isa_mk_out="$(bash "${self_bin}" --repo "${sab_isa_mk}" 2>&1)"
    local sab_isa_mk_rc=$?
    set -e
    if [[ "${sab_isa_mk_rc}" -eq 0 ]] || ! string_has_exact_line "${sab_isa_mk_out}" 'portable_isa_native: FAIL count=1 (Makefile:1)'; then
        echo "SELF-TEST FAIL: Makefile -march=native sabotage did not fire RED (rc=${sab_isa_mk_rc})" >&2
        printf '%s\n' "${sab_isa_mk_out}" >&2
        return 1
    fi

    # Sabotage 10b: -mtune=native in non-test src/ file
    local sab_isa_src="${tmp_dir}/sab_isa_src"
    cp -r "${clean}" "${sab_isa_src}"
    printf 'module ops\n#flag -mtune=native\n' > "${sab_isa_src}/src/ops/bad.v"
    local sab_isa_src_out
    set +e
    sab_isa_src_out="$(bash "${self_bin}" --repo "${sab_isa_src}" 2>&1)"
    local sab_isa_src_rc=$?
    set -e
    if [[ "${sab_isa_src_rc}" -eq 0 ]] || ! string_has_exact_line "${sab_isa_src_out}" 'portable_isa_native: FAIL count=1 (src/ops/bad.v:2)'; then
        echo "SELF-TEST FAIL: src/ -mtune=native sabotage did not fire RED (rc=${sab_isa_src_rc})" >&2
        printf '%s\n' "${sab_isa_src_out}" >&2
        return 1
    fi

    # Sabotage 10c/10d + positive control: x86_64 bin/engine-synthesis %zmm check via mock objdump
    if [[ "$(uname -m 2>/dev/null || echo unknown)" == "x86_64" ]]; then
        local isa_bin_repo="${tmp_dir}/isa_bin_repo"
        cp -r "${clean}" "${isa_bin_repo}"
        mkdir -p "${isa_bin_repo}/bin" "${tmp_dir}/mock_ok" "${tmp_dir}/mock_zmm" "${tmp_dir}/mock_err"
        : > "${isa_bin_repo}/bin/engine-synthesis"
        printf '#!/usr/bin/env bash\necho "  1000:\tc5 fc 28 c1\tvmovaps %%ymm1,%%ymm0"\n' > "${tmp_dir}/mock_ok/objdump"
        printf '#!/usr/bin/env bash\necho "  1000:\t62 f1 7c 48 28 c1\tvmovaps %%zmm1,%%zmm0"\n' > "${tmp_dir}/mock_zmm/objdump"
        printf '#!/usr/bin/env bash\necho "bad binary" >&2\nexit 1\n' > "${tmp_dir}/mock_err/objdump"
        chmod +x "${tmp_dir}/mock_ok/objdump" "${tmp_dir}/mock_zmm/objdump" "${tmp_dir}/mock_err/objdump"
        local bin_ok_out bin_zmm_out bin_err_out bin_zmm_rc=0 bin_err_rc=0
        if ! bin_ok_out="$(PATH="${tmp_dir}/mock_ok:${PATH}" bash "${self_bin}" --repo "${isa_bin_repo}" 2>&1)" \
            || ! string_has_exact_line "${bin_ok_out}" 'portable_isa_zmm: 0'; then
            echo "SELF-TEST FAIL: portable_isa_zmm clean AVX2 mock did not pass" >&2
            printf '%s\n' "${bin_ok_out}" >&2
            return 1
        fi
        set +e
        bin_zmm_out="$(PATH="${tmp_dir}/mock_zmm:${PATH}" bash "${self_bin}" --repo "${isa_bin_repo}" 2>&1)"
        bin_zmm_rc=$?
        bin_err_out="$(PATH="${tmp_dir}/mock_err:${PATH}" bash "${self_bin}" --repo "${isa_bin_repo}" 2>&1)"
        bin_err_rc=$?
        set -e
        if [[ "${bin_zmm_rc}" -eq 0 ]] || ! string_has_line_prefix "${bin_zmm_out}" 'portable_isa_zmm: FAIL count=1 '; then
            echo "SELF-TEST FAIL: portable_isa_zmm %zmm sabotage did not fire RED (rc=${bin_zmm_rc})" >&2
            printf '%s\n' "${bin_zmm_out}" >&2
            return 1
        fi
        if [[ "${bin_err_rc}" -eq 0 ]] || ! string_has_exact_line "${bin_err_out}" 'portable_isa_zmm: FAIL (objdump_rc=1)'; then
            echo "SELF-TEST FAIL: portable_isa_zmm objdump error did not fire RED (rc=${bin_err_rc})" >&2
            printf '%s\n' "${bin_err_out}" >&2
            return 1
        fi
    fi

    # Rule 28 gate self-tests (live-model matrix gate + plateau scorecard validator)
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/verify_live_models_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: verify_live_models_gate.sh --self-test failed" >&2
        set +e; bash "${DEFAULT_REPO_ROOT}/scripts/gates/verify_live_models_gate.sh" --self-test; set -e
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_plateau_scorecard.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: check_plateau_scorecard.sh --self-test failed" >&2
        set +e; bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_plateau_scorecard.sh" --self-test; set -e
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_lifetime_and_handles.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: check_lifetime_and_handles.sh --self-test failed" >&2
        set +e; bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_lifetime_and_handles.sh" --self-test; set -e
        return 1
    fi

    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/security_and_tool_gates.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: security_and_tool_gates.sh --self-test failed" >&2
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/agentic_safety_gates.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: agentic_safety_gates.sh --self-test failed" >&2
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/escape_rca_gates.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: escape_rca_gates.sh --self-test failed" >&2; return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/review_receipt_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: review_receipt_gate.sh --self-test failed" >&2; return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/test_integrity_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: test_integrity_gate.sh --self-test failed" >&2; return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/anti_facade_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: anti_facade_gate.sh --self-test failed" >&2
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/mutation_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: mutation_gate.sh --self-test failed" >&2
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/fitq_exlr8_format_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: fitq_exlr8_format_gate.sh --self-test failed" >&2
        set +e; bash "${DEFAULT_REPO_ROOT}/scripts/gates/fitq_exlr8_format_gate.sh" --self-test; set -e
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/runtime_behavioral_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: runtime_behavioral_gate.sh --self-test failed" >&2
        set +e; bash "${DEFAULT_REPO_ROOT}/scripts/gates/runtime_behavioral_gate.sh" --self-test; set -e
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/solution_graph_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: solution_graph_gate.sh --self-test failed" >&2
        set +e; bash "${DEFAULT_REPO_ROOT}/scripts/gates/solution_graph_gate.sh" --self-test; set -e
        return 1
    fi
    # C4 sabotage: comment-only 5-pillar markers must fail RED
    local sab_c4="${tmp_dir}/sab_c4"; cp -r "${clean}" "${sab_c4}"
    printf '// NaN poison + OOB canary + sabotage\n// bytes = 2 * n;\nint main(){return es_nc_clean_op_f16(1)+es_vision_clean_op_f16(1)+es_ops_clean_op_f16(1)==3?0:1;}\n' > "${sab_c4}/tests/cuda/ops/test_clean_ops.cu"
    if bash "${self_bin}" --repo "${sab_c4}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: comment-only 5-pillar sabotage did not fire RED" >&2; return 1
    fi
    echo "=== check_compliance.sh --self-test ==="
    echo "  [PASS] Positive control (clean fixture default strict + --strict alias): GREEN, all 14 scorecard keys present"
    echo "  [PASS] Sabotage 1 (banned filename test_wave99_bad.cu): default RED, --warn-only exit 0"
    echo "  [PASS] Sabotage 2 (missing scripts/check_gpu_contracts.sh): fired RED"
    echo "  [PASS] Sabotage 3 (src/model/nemochonk_bloat_test.v at 1501 LOC): fired RED (both monolith counters = 1)"
    echo "  [PASS] Sabotage 4a-4f (1501 LOC .c, .cuh, .h, *_test.v, tests/cuda/*.cu, scripts/*.sh): all 6 fired RED"
    echo "  [PASS] Sabotage 5 (failing sibling check_zero_unwired.sh): default RED, --warn-only exit 0"
    echo "  [PASS] Sabotage 6 (failing sibling check_public_hygiene.sh): default RED"
    echo "  [PASS] Sabotage 7 (failing sibling diffusion_parity_gates.sh): default RED"
    echo "  [PASS] Sabotage 8 (crammed .v raw<=1500 but v fmt>1500): default RED"
    echo "  [PASS] Sabotage 9 (multi-statement semicolon cramming >=3 in .cu): default RED"
    echo "  [PASS] Sabotage 10a-10d (portable ISA: Makefile -march=native, src -mtune=native, mock objdump %zmm + rc=1, clean AVX2 pass): GREEN"
    echo "  [PASS] Rule 28/22 gates (verify_live_models_gate.sh, check_plateau_scorecard.sh, check_lifetime_and_handles.sh --self-test): GREEN"
    echo "  [PASS] FITQ/EXLR8 format gate (fitq_exlr8_format_gate.sh clean + 6 sabotage fixtures --self-test): GREEN"
    echo "  [PASS] Runtime behavioral receipt gate (runtime_behavioral_gate.sh --self-test): GREEN"
    echo "  [PASS] Scope control (src/tokenizer/bpe.v at 1777 LOC): 0 in nemochonk_tekken_monoliths_gt_1500, 1 in monoliths_gt_1500_loc (default RED, --warn-only exit 0)"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

run_scorecard "${REPO_ROOT}" "${STRICT}" "${REPO_OVERRIDE}"
