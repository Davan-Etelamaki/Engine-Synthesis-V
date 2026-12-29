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
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
NO_CACHE=0
WORK_TMP=""
RBG_LOCK_HELD=0
RBG_KNOB_LOCK_HELD=0

cleanup() {
    if [[ "${RBG_KNOB_LOCK_HELD:-0}" -eq 1 ]]; then
        flock -u 8 2>/dev/null || :
        exec 8>&- 2>/dev/null || :
        RBG_KNOB_LOCK_HELD=0
    fi
    if [[ "${RBG_LOCK_HELD}" -eq 1 ]]; then
        flock -u 9 2>/dev/null || :
        exec 9>&- 2>/dev/null || :
        RBG_LOCK_HELD=0
    fi
    if [[ -n "${WORK_TMP}" && -d "${WORK_TMP}" ]]; then
        rm -rf "${WORK_TMP}"
        WORK_TMP=""
    fi
}
trap cleanup EXIT

if [[ -f "${SCRIPT_DIR}/../../lib/verify_cov/cpu_budget.sh" ]]; then
    # shellcheck source=../../lib/verify_cov/cpu_budget.sh
    source "${SCRIPT_DIR}/../../lib/verify_cov/cpu_budget.sh"
fi
if [[ -f "${SCRIPT_DIR}/../../lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${SCRIPT_DIR}/../../lib/gate_helpers/gate_cache.sh"
fi

RBG_SUITES=(
    "src/diffusion/ops/image_ops_tone_comp_oracle_test.v"
    "src/diffusion/ops/image_ops_comp_oracle_test.v"
    "src/diffusion/ops/image_ops_sel_xform_draw_oracle_test.v"
    "src/diffusion/ops/image_ops_exec_test.v"
    "src/integration/diffusion_param_wiring_test.v"
    "src/diffusion/gpu_pipeline/gpu_pipeline_param_wiring_test.v"
    "src/integration/image_agent_all_tools_behavioral_test.v"
    "src/integration/llm_param_wiring_test.v"
    "src/integration/runtime_knob_wiring_test.v"
    "src/cognition/grammar/gbnf_regex_test.v"
)

rbg_resolve_jobs() {
    local j=2
    if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
        j="$(esv_max_cpu_jobs)"
    fi
    if (( j > 4 )); then j=4; fi
    if (( j < 1 )); then j=1; fi
    printf '%d\n' "${j}"
}

rbg_run_lowprio() {
    if declare -F esv_run_lowprio >/dev/null 2>&1; then
        esv_run_lowprio "$@"
    else
        nice -n 15 "$@"
    fi
}

rbg_tool_digest() {
    local p="$1" real="" dig=""
    if [[ -n "${p}" && -f "${p}" ]]; then
        real="$(readlink -f "${p}" 2>/dev/null || printf '%s' "${p}")"
        dig="$(sha256sum "${real}" 2>/dev/null)" || dig=""
        printf '%s\n' "${dig%% *}"
    else
        printf 'ABSENT\n'
    fi
}

rbg_gate_meta_hash() {
    local repo_root="$1"
    local base_hash="" v_bin="" v_dig="ABSENT" r_dig="ABSENT"
    base_hash="$(gate_cache_hash_files "${repo_root}" \
        "scripts/gates/parity_runtime/runtime_behavioral_gate.sh" \
        "scripts/lib/gate_helpers/gate_cache.sh" \
        "scripts/lib/verify_cov/cpu_budget.sh" \
        "scripts/gates/data/param_propagation_manifest.txt" \
        "scripts/gates/data/knob_runtime_manifest.txt")" || return 1
    if v_bin="$(rbg_resolve_v_bin 2>/dev/null)"; then
        v_dig="$(rbg_tool_digest "${v_bin}")"
    fi
    r_dig="$(rbg_tool_digest "${repo_root}/build/bin/es_test_runner")"
    local out=""
    out="$(printf '%s:v=%s:runner=%s\n' "${base_hash}" "${v_dig}" "${r_dig}" | sha256sum)" || return 1
    printf '%s\n' "${out%% *}"
}

rbg_knob_shared_hash() {
    local repo_root="$1" cc_mode="$2"
    if ! declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        return 1
    fi
    local base_h="" v_bin="" v_dig="ABSENT" r_dig="ABSENT" meta=""
    base_h="$(gate_cache_hash_files "${repo_root}" "scripts/gates/data/knob_runtime_manifest.txt")" || return 1
    if v_bin="$(rbg_resolve_v_bin 2>/dev/null)"; then
        v_dig="$(rbg_tool_digest "${v_bin}")"
    fi
    r_dig="$(rbg_tool_digest "${repo_root}/build/bin/es_test_runner")"
    meta="$(printf '%s:v=%s:runner=%s\n' "${base_h}" "${v_dig}" "${r_dig}" | sha256sum)" || return 1
    meta="${meta%% *}"
    gate_cache_emit_v_pkg_closure_nul "${repo_root}" "src/integration/runtime_knob_wiring_test.v" \
        | gate_cache_hash_nul_stdin "${repo_root}" "rbg_knob_shared_v1:${meta}:${cc_mode}"
}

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
    local schema_file="${repo_root}/src/diffusion/ops/image_ops_schema.v"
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
    local store_file="${repo_root}/src/server/image_agent/critic/agent_shared_types.v"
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
        echo "FAIL [${label}] manifest missing (fail-closed): ${manifest_file}" >&2
        return 1
    fi
    local expected=""
    expected="$(awk '!/^[[:space:]]*#/ && NF > 0 { gsub(/^[[:space:]]+|[[:space:]]+$/, ""); print }' "${manifest_file}" | LC_ALL=C sort -u)"
    local exp_cnt
    exp_cnt="$(rbg_count_lines "${expected}")"
    if [[ "${exp_cnt}" -eq 0 ]]; then
        echo "FAIL [${label}] manifest empty (0 registered entries, fail-closed): ${manifest_file}" >&2
        return 1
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
        "${repo_root}/scripts/gates/data/param_propagation_manifest.txt" \
        "${receipt_dir}"
}

# Modular hook 4: RuntimeConfig knob runtime-effect receipts.
verify_knob_runtime_receipts() {
    local repo_root="$1"
    local receipt_dir="$2"
    _verify_manifest_hook_receipts \
        "knob_runtime_receipts" \
        "knob" \
        "${repo_root}/scripts/gates/data/knob_runtime_manifest.txt" \
        "${receipt_dir}"
}

rbg_run_behavioral_suites() {
    local repo_root="$1"
    local receipt_dir="$2"
    local work_dir="$3"
    local s
    for s in "${RBG_SUITES[@]}"; do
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
    jobs="$(rbg_resolve_jobs)"
    local cache_base="/tmp"
    if [[ -w /dev/shm ]]; then
        cache_base="/dev/shm"
    elif [[ -n "${TMPDIR:-}" ]]; then
        cache_base="${TMPDIR}"
    fi
    local vcache="${V3CACHE:-${cache_base}/es_vcache_$(id -u)}"
    mkdir -p "${vcache}" "${receipt_dir}" "${work_dir}/logs"

    local gate_meta=""
    if [[ "${NO_CACHE}" -eq 0 ]] && declare -F gate_cache_hash_files >/dev/null 2>&1; then
        gate_meta="$(rbg_gate_meta_hash "${repo_root}" 2>/dev/null || printf '')"
    fi
    local suite_cache_root="${repo_root}/.v3cache/gate_receipts"
    local -A pkg_suites_map=()
    local -a pkg_order=()
    local pkg_dir=""
    for s in "${RBG_SUITES[@]}"; do
        pkg_dir="${s%/*}"
        if [[ -z "${pkg_suites_map[${pkg_dir}]+x}" ]]; then
            pkg_order+=("${pkg_dir}")
            pkg_suites_map["${pkg_dir}"]="${s}"
        else
            pkg_suites_map["${pkg_dir}"]+=$'\n'"${s}"
        fi
    done

    local knob_shared_h="" knob_shared_dir=""
    if [[ "${NO_CACHE}" -eq 0 && -f "${repo_root}/src/integration/runtime_knob_wiring_test.v" ]]; then
        knob_shared_h="$(rbg_knob_shared_hash "${repo_root}" "${cc_mode}" 2>/dev/null || printf '')"
        [[ -n "${knob_shared_h}" ]] && knob_shared_dir="${suite_cache_root}/rbg_knob_shared_${knob_shared_h}"
    fi

    local -a miss_pkgs=() miss_hashes=() miss_dirs=() miss_lists=() miss_counts=()
    local cache_hits=0 p_idx=0 p_hash="" p_slug="" p_cdir="" rf="" p_cnt=0
    local -a p_suites=()
    for pkg_dir in "${pkg_order[@]}"; do
        p_suites=()
        mapfile -t p_suites <<< "${pkg_suites_map[${pkg_dir}]}"
        p_cnt="${#p_suites[@]}"
        p_slug="${pkg_dir//\//_}"
        p_hash=""
        if [[ "${NO_CACHE}" -eq 0 && -n "${gate_meta}" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
            p_hash="$(gate_cache_emit_v_pkg_closure_nul "${repo_root}" "${p_suites[@]}" \
                | gate_cache_hash_nul_stdin "${repo_root}" "rbg_pkg_v1:${gate_meta}:${cc_mode}:${pkg_dir}:${p_suites[*]}" 2>/dev/null || printf '')"
        fi
        p_cdir="${suite_cache_root}/rbg_pkg_${p_slug}_${p_hash}"
        if [[ "${NO_CACHE}" -eq 0 && -n "${p_hash}" && -f "${p_cdir}/.verified" ]]; then
            for rf in "${p_cdir}"/*.receipt; do
                if [[ -f "${rf}" ]]; then
                    cp -f "${rf}" "${receipt_dir}/${p_slug}__$(basename "${rf}")"
                fi
            done
            # Ensure check_zero_unwired.sh can reuse verified src/integration knob receipts without recompiling.
            if [[ "${pkg_dir}" == "src/integration" && -n "${knob_shared_dir}" && ! -f "${knob_shared_dir}/.verified" ]]; then
                if command -v flock >/dev/null 2>&1; then
                    mkdir -p "${repo_root}/.v3cache"
                    exec 8>"${repo_root}/.v3cache/.rbg_knob_exec.lock"
                    RBG_KNOB_LOCK_HELD=1
                    if ! flock -w 30 8; then
                        echo "FAIL [runtime_behavioral_gate] timed out waiting 30s for .rbg_knob_exec.lock" >&2
                        return 1
                    fi
                fi
                if [[ ! -f "${knob_shared_dir}/.verified" ]]; then
                    local ks_tmp=""
                    ks_tmp="$(mktemp -d "${knob_shared_dir}.tmp.XXXXXX")"
                    for rf in "${p_cdir}"/*.receipt; do
                        if [[ -f "${rf}" ]]; then
                            cp -f "${rf}" "${ks_tmp}/$(basename "${rf}")"
                        fi
                    done
                    printf 'ok\n' > "${ks_tmp}/.verified"
                    rm -rf "${knob_shared_dir}"
                    mkdir -p "${suite_cache_root}"
                    mv -f "${ks_tmp}" "${knob_shared_dir}"
                    local _old_ks_hit=""
                    for _old_ks_hit in "${suite_cache_root}/rbg_knob_shared_"*; do
                        [[ -d "${_old_ks_hit}" ]] || continue
                        if [[ "${_old_ks_hit}" != "${knob_shared_dir}" && "${_old_ks_hit}" != *.tmp.* ]]; then
                            rm -rf "${_old_ks_hit}"
                        fi
                    done
                fi
                if [[ "${RBG_KNOB_LOCK_HELD:-0}" -eq 1 ]]; then
                    flock -u 8 2>/dev/null || :
                    exec 8>&- 2>/dev/null || :
                    RBG_KNOB_LOCK_HELD=0
                fi
            fi
            cache_hits=$((cache_hits + p_cnt))
        else
            local p_list="${work_dir}/pkg_${p_idx}.list"
            printf '%s\n' "${p_suites[@]}" > "${p_list}"
            miss_pkgs+=("${pkg_dir}")
            miss_hashes+=("${p_hash}")
            miss_dirs+=("${p_cdir}")
            miss_lists+=("${p_list}")
            miss_counts+=("${p_cnt}")
            p_idx=$((p_idx + 1))
        fi
    done

    local runner_bin="${repo_root}/build/bin/es_test_runner"
    local run_rc=0
    if [[ "${#miss_pkgs[@]}" -gt 0 ]]; then
        local active=0 m_idx=0 has_srv_miss=0
        for ((m_idx = 0; m_idx < ${#miss_pkgs[@]}; m_idx++)); do
            [[ "${miss_pkgs[${m_idx}]}" == "src/integration" ]] && has_srv_miss=1
        done
        if [[ "${has_srv_miss}" -eq 1 ]] && command -v flock >/dev/null 2>&1; then
            mkdir -p "${repo_root}/.v3cache"
            exec 8>"${repo_root}/.v3cache/.rbg_knob_exec.lock"
            RBG_KNOB_LOCK_HELD=1
            if ! flock -w 30 8; then
                echo "FAIL [runtime_behavioral_gate] timed out waiting 30s for .rbg_knob_exec.lock" >&2
                return 1
            fi
            # Re-check src/integration bundle receipt after acquiring FD 8 (fast_verify cpu_tests may have published it).
            if [[ "${NO_CACHE}" -eq 0 ]]; then
                local -a re_pkgs=() re_hashes=() re_dirs=() re_lists=() re_counts=()
                for ((m_idx = 0; m_idx < ${#miss_pkgs[@]}; m_idx++)); do
                    if [[ "${miss_pkgs[${m_idx}]}" == "src/integration" && -n "${miss_hashes[${m_idx}]}" && -f "${miss_dirs[${m_idx}]}/.verified" ]]; then
                        p_slug="${miss_pkgs[${m_idx}]//\//_}"
                        for rf in "${miss_dirs[${m_idx}]}"/*.receipt; do
                            if [[ -f "${rf}" ]]; then
                                cp -f "${rf}" "${receipt_dir}/${p_slug}__$(basename "${rf}")"
                            fi
                        done
                        cache_hits=$((cache_hits + miss_counts[${m_idx}]))
                    else
                        re_pkgs+=("${miss_pkgs[${m_idx}]}")
                        re_hashes+=("${miss_hashes[${m_idx}]}")
                        re_dirs+=("${miss_dirs[${m_idx}]}")
                        re_lists+=("${miss_lists[${m_idx}]}")
                        re_counts+=("${miss_counts[${m_idx}]}")
                    fi
                done
                miss_pkgs=("${re_pkgs[@]}")
                miss_hashes=("${re_hashes[@]}")
                miss_dirs=("${re_dirs[@]}")
                miss_lists=("${re_lists[@]}")
                miss_counts=("${re_counts[@]}")
            fi
        fi
        local -a pids=() pkg_rcpt_dirs=() pkg_outs=() pkg_rcs=()
        for ((m_idx = 0; m_idx < ${#miss_pkgs[@]}; m_idx++)); do
            pkg_dir="${miss_pkgs[${m_idx}]}"
            p_slug="${pkg_dir//\//_}"
            local p_rdir="${work_dir}/pkg_rcpt_${m_idx}"
            local p_out="${work_dir}/pkg_${m_idx}.out"
            local p_rc_f="${work_dir}/pkg_${m_idx}.rc"
            local p_list="${miss_lists[${m_idx}]}"
            local p_log="${work_dir}/logs/p_${m_idx}"
            mkdir -p "${p_rdir}" "${p_log}"
            pkg_rcpt_dirs+=("${p_rdir}")
            pkg_outs+=("${p_out}")
            pkg_rcs+=("${p_rc_f}")
            while (( active >= jobs )); do
                wait -n 2>/dev/null || :
                active=$((active - 1))
            done
            (
                set +e
                local _rc=0
                if [[ -x "${runner_bin}" ]]; then
                    ESV_BEHAVIORAL_RECEIPT_DIR="${p_rdir}" rbg_run_lowprio "${runner_bin}" \
                        --repo "${repo_root}" \
                        --mode cpu \
                        --list "${p_list}" \
                        --v-bin "${v_bin}" \
                        --vcache "${vcache}" \
                        --cache-dir "${repo_root}/.v3cache/test_bins" \
                        --work-tmp "${p_log}" \
                        --fail-fast "${work_dir}/fail_fast_${m_idx}" \
                        --jobs 1 \
                        --run-jobs 1 \
                        --cc-mode "${cc_mode}" \
                        --timeout 30 \
                        --slow-ms 5000 > "${p_out}" 2>&1 8>&- 9>&-
                    _rc=$?
                else
                    local -a cc_flags=() p_files=()
                    if [[ "${cc_mode}" == "tcc" ]]; then
                        cc_flags=(-cc tcc)
                    fi
                    mapfile -t p_files < "${p_list}"
                    local vtmp="${p_log}/vtmp"
                    mkdir -p "${vtmp}"
                    (
                        cd "${repo_root}" &&
                        ESV_BEHAVIORAL_RECEIPT_DIR="${p_rdir}" \
                        VTMP="${vtmp}" V3CACHE="${vcache}" VJOBS=1 \
                        rbg_run_lowprio "${v_bin}" "${cc_flags[@]}" -enable-globals -path "src:tools:@vlib:@vmodules" \
                            test -timeout 30 "${p_files[@]}"
                    ) > "${p_out}" 2>&1 8>&- 9>&-
                    _rc=$?
                fi
                printf '%d\n' "${_rc}" > "${p_rc_f}"
            ) 8>&- 9>&- &
            pids+=("$!")
            active=$((active + 1))
        done
        set +e
        wait "${pids[@]}"
        set -e
        for ((m_idx = 0; m_idx < ${#miss_pkgs[@]}; m_idx++)); do
            pkg_dir="${miss_pkgs[${m_idx}]}"
            p_slug="${pkg_dir//\//_}"
            p_hash="${miss_hashes[${m_idx}]}"
            p_cdir="${miss_dirs[${m_idx}]}"
            local _prc=1
            [[ -f "${pkg_rcs[${m_idx}]}" ]] && _prc="$(<"${pkg_rcs[${m_idx}]}")"
            if [[ "${_prc}" -ne 0 ]]; then
                echo "FAIL [runtime_behavioral_gate] package ${pkg_dir} failed (rc=${_prc})" >&2
                [[ -f "${pkg_outs[${m_idx}]}" ]] && tail -n 30 "${pkg_outs[${m_idx}]}" >&2
                run_rc=1
                continue
            fi
            for rf in "${pkg_rcpt_dirs[${m_idx}]}"/*.receipt; do
                if [[ -f "${rf}" ]]; then
                    cp -f "${rf}" "${receipt_dir}/${p_slug}__$(basename "${rf}")"
                fi
            done
            if [[ "${NO_CACHE}" -eq 0 && -n "${p_hash}" ]]; then
                mkdir -p "${suite_cache_root}"
                local st_dir=""
                st_dir="$(mktemp -d "${p_cdir}.tmp.XXXXXX")"
                for rf in "${pkg_rcpt_dirs[${m_idx}]}"/*.receipt; do
                    if [[ -f "${rf}" ]]; then
                        cp -f "${rf}" "${st_dir}/$(basename "${rf}")"
                    fi
                done
                printf 'ok\n' > "${st_dir}/.verified"
                rm -rf "${p_cdir}"
                mv -f "${st_dir}" "${p_cdir}"
                local old_dir=""
                for old_dir in "${suite_cache_root}/rbg_pkg_${p_slug}_"*; do
                    [[ -d "${old_dir}" ]] || continue
                    if [[ "${old_dir}" != "${p_cdir}" && "${old_dir}" != *.tmp.* ]]; then
                        rm -rf "${old_dir}"
                    fi
                done
                if [[ "${pkg_dir}" == "src/integration" && -n "${knob_shared_dir}" ]]; then
                    local ks_tmp2=""
                    ks_tmp2="$(mktemp -d "${knob_shared_dir}.tmp.XXXXXX")"
                    for rf in "${pkg_rcpt_dirs[${m_idx}]}"/*.receipt; do
                        if [[ -f "${rf}" ]]; then
                            cp -f "${rf}" "${ks_tmp2}/$(basename "${rf}")"
                        fi
                    done
                    printf 'ok\n' > "${ks_tmp2}/.verified"
                    rm -rf "${knob_shared_dir}"
                    mv -f "${ks_tmp2}" "${knob_shared_dir}"
                    for old_dir in "${suite_cache_root}/rbg_knob_shared_"*; do
                        [[ -d "${old_dir}" ]] || continue
                        if [[ "${old_dir}" != "${knob_shared_dir}" && "${old_dir}" != *.tmp.* ]]; then
                            rm -rf "${old_dir}"
                        fi
                    done
                fi
            fi
        done
        if [[ "${RBG_KNOB_LOCK_HELD:-0}" -eq 1 ]]; then
            flock -u 8 2>/dev/null || :
            exec 8>&- 2>/dev/null || :
            RBG_KNOB_LOCK_HELD=0
        fi
    fi

    if [[ "${run_rc}" -ne 0 ]]; then
        echo "FAIL [runtime_behavioral_gate] behavioral oracle test execution failed (rc=${run_rc})" >&2
        return 1
    fi
    echo "PASS [behavioral_suites] verified ${#RBG_SUITES[@]} live behavioral oracle suite(s) across ${#pkg_order[@]} pkg bundle(s) (ran_pkgs=${#miss_pkgs[@]}, cached_suites=${cache_hits})"
    return 0
}

rbg_compute_cache_hash() {
    local repo_root="$1"
    if ! declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        return 1
    fi
    local gate_meta=""
    gate_meta="$(rbg_gate_meta_hash "${repo_root}")" || return 1
    {
        gate_cache_emit_v_pkg_closure_nul "${repo_root}" "${RBG_SUITES[@]}"
        [[ -f "${repo_root}/src/diffusion/ops/image_ops_schema.v" ]] && printf 'src/diffusion/ops/image_ops_schema.v\0'
        [[ -f "${repo_root}/src/server/image_agent/critic/agent_shared_types.v" ]] && printf 'src/server/image_agent/critic/agent_shared_types.v\0'
    } | gate_cache_hash_nul_stdin "${repo_root}" "runtime_behavioral_gate_v6:${gate_meta}"
}

run_gate() {
    local repo_root="$1"
    repo_root="$(cd "${repo_root}" && pwd)"
    local t0 t1 elapsed_ms
    t0="$(rbg_now_ms)"

    if command -v flock >/dev/null 2>&1; then
        mkdir -p "${repo_root}/.v3cache"
        local lock_file="${repo_root}/.v3cache/.runtime_behavioral_gate.lock"
        exec 9>"${lock_file}"
        RBG_LOCK_HELD=1
        if ! flock -w 30 9; then
            echo "FAIL [runtime_behavioral_gate] timed out waiting 30s for single-flight lock ${lock_file}" >&2
            return 1
        fi
    fi

    local mf="" mline="" mcnt=0
    for mf in "scripts/gates/data/param_propagation_manifest.txt" "scripts/gates/data/knob_runtime_manifest.txt"; do
        if [[ ! -f "${repo_root}/${mf}" ]]; then
            echo "FAIL [runtime_behavioral_gate] missing required manifest: ${mf}" >&2
            return 1
        fi
        mcnt=0
        while IFS= read -r mline || [[ -n "${mline}" ]]; do
            mline="${mline%%#*}"
            mline="${mline#"${mline%%[![:space:]]*}"}"
            [[ -n "${mline}" ]] && mcnt=$((mcnt + 1))
        done < "${repo_root}/${mf}"
        if (( mcnt == 0 )); then
            echo "FAIL [runtime_behavioral_gate] empty required manifest: ${mf}" >&2
            return 1
        fi
    done

    local cache_hash=""
    if [[ "${NO_CACHE}" -eq 0 && -d "${repo_root}/.v3cache/behavioral_receipts" ]]; then
        cache_hash="$(rbg_compute_cache_hash "${repo_root}" 2>/dev/null || printf '')"
        if [[ -n "${cache_hash}" ]] && gate_cache_try_hit "${repo_root}" "runtime_behavioral_gate" "${cache_hash}"; then
            return 0
        fi
    fi

    WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/runtime_behavioral_gate.XXXXXX")"
    local receipt_dir="${WORK_TMP}/receipts"
    local persist_dir="${repo_root}/.v3cache/behavioral_receipts"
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
            # Persist verified post-assertion receipts into .v3cache/behavioral_receipts/
            # atomically so es-solution-graph consumes real runtime_verified_nodes.
            local stage_dir="${persist_dir}.tmp.$$"
            rm -rf "${stage_dir}"
            mkdir -p "${stage_dir}"
            local rf copied=0
            for rf in "${receipt_dir}"/*.receipt; do
                if [[ -f "${rf}" ]]; then
                    cp -f "${rf}" "${stage_dir}/$(basename "${rf}")"
                    copied=$((copied + 1))
                fi
            done
            rm -rf "${persist_dir}"
            mkdir -p "$(dirname "${persist_dir}")"
            mv -f "${stage_dir}" "${persist_dir}"
            echo "INFO [behavioral_receipts] persisted ${copied} receipt file(s) to .v3cache/behavioral_receipts/"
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
    mkdir -p "${fx}/src/diffusion/ops" "${fx}/src/server/image_agent/critic" "${fx}/scripts/gates/data" \
        "${r_pos}" "${r_miss_op}" "${r_miss_tool}" "${r_empty}"

    cat > "${fx}/src/diffusion/ops/image_ops_schema.v" <<'EOF'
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
    cat > "${fx}/src/server/image_agent/critic/agent_shared_types.v" <<'EOF'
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
    printf 'diffusion.cfg_scale\nllm.temperature\n' > "${fx}/scripts/gates/data/param_propagation_manifest.txt"
    printf 'runtime.max_batch_size\n' > "${fx}/scripts/gates/data/knob_runtime_manifest.txt"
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

    # Sabotage 4b: missing and empty manifests MUST FAIL CLOSED (FR-5)
    local fx_miss="${WORK_TMP}/fixture_miss_manifest"
    mkdir -p "${fx_miss}/scripts/gates/data"
    set +e
    out="$(verify_param_propagation_receipts "${fx_miss}" "${r_pos}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 || "${out}" != *"manifest missing"* ]]; then
        echo "SELF-TEST FAIL sabotage_missing_manifest did not fail closed (rc=${rc}): ${out}" >&2
        return 1
    fi
    printf '# empty manifest comment only\n' > "${fx_miss}/scripts/gates/data/knob_runtime_manifest.txt"
    set +e
    out="$(verify_knob_runtime_receipts "${fx_miss}" "${r_pos}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 || "${out}" != *"manifest empty"* ]]; then
        echo "SELF-TEST FAIL sabotage_empty_manifest did not fail closed (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "  [PASS] Sabotage 4b (missing/empty manifest fail-closed): RED caught"

    # Real-repo dynamic single-source extraction sanity check
    local real_ops="" real_tools="" ops_n=0 tools_n=0
    real_ops="$(extract_canonical_server_ops "${DEFAULT_REPO_ROOT}/src/diffusion/ops/image_ops_schema.v")"
    real_tools="$(extract_canonical_agent_tools "${DEFAULT_REPO_ROOT}/src/server/image_agent/critic/agent_shared_types.v")"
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
