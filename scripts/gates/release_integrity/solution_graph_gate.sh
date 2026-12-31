#!/usr/bin/env bash
# Fail-closed zero-ratchet whole-repo solution graph gate.
# Enforces literal 0 violations across ALL checks on --audit (errors == 0 && advisory == 0).
# Auto-rebuilds bin/es-solution-graph when stale.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
fi
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test) SELF_TEST=1; shift ;;
        --repo) REPO_ROOT="$2"; shift 2 ;;
        *) echo "ERROR: unknown arg: $1" >&2; exit 2 ;;
    esac
done

ensure_binary() {
    local root="$1"
    local bin="${root}/bin/es-solution-graph"
    local src_dir="${root}/tools/solution_graph"
    if [[ ! -d "${src_dir}" ]]; then
        bin="${DEFAULT_REPO_ROOT}/bin/es-solution-graph"
        src_dir="${DEFAULT_REPO_ROOT}/tools/solution_graph"
    fi
    local need_build=0
    if [[ ! -x "${bin}" ]]; then
        need_build=1
    else
        local f
        while IFS= read -r f; do
            [[ -n "${f}" ]] && { need_build=1; break; }
        done < <(find "${src_dir}" -type f -name '*.v' -newer "${bin}" -print)
    fi
    if [[ "${need_build}" -eq 1 ]]; then
        mkdir -p "$(dirname "${bin}")"
        v -cc gcc -O2 -o "${bin}.tmp.$$" "${src_dir}"
        mv -f "${bin}.tmp.$$" "${bin}"
    fi
    printf '%s\n' "${bin}"
}

BIN="$(ensure_binary "${REPO_ROOT}")"

if [[ "${SELF_TEST}" -eq 1 ]]; then
    "${BIN}" --self-test
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        exit "${rc}"
    fi
    "${BIN}" --arch-dag-selftest
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        exit "${rc}"
    fi
    # Verify thin-wrapper CLI fails closed with exact rc=1 and expected error codes on missing manifests.
    sg_st_tmp="$(mktemp -d "${TMPDIR:-/tmp}/es_sg_dag_st.XXXXXX")"
    trap 'rm -rf "${sg_st_tmp}"' EXIT
    mkdir -p "${sg_st_tmp}/src/config"
    printf 'module config\npub const ok = 1\n' > "${sg_st_tmp}/src/config/cfg.v"
    sg_miss_out=""
    sg_miss_rc=0
    sg_miss_out="$("${BIN}" --arch-dag --root="${sg_st_tmp}" 2>&1)" || sg_miss_rc=$?
    if [[ "${sg_miss_rc}" -ne 1 ]]; then
        echo "SELF-TEST FAIL: --arch-dag expected rc=1 on missing manifests, got rc=${sg_miss_rc}" >&2
        printf '%s\n' "${sg_miss_out}" >&2
        exit 1
    fi
    for sg_req in MANIFEST_MISSING DENYLIST_MISSING DEBT_MISSING; do
        if ! printf '%s\n' "${sg_miss_out}" | grep -q "${sg_req}"; then
            echo "SELF-TEST FAIL: --arch-dag missing expected code ${sg_req}" >&2
            printf '%s\n' "${sg_miss_out}" >&2
            exit 1
        fi
    done
    sg_empty_rc=0
    "${BIN}" --arch-dag --root="${sg_st_tmp}" --allowed-edges="" >/dev/null 2>&1 || sg_empty_rc=$?
    if [[ "${sg_empty_rc}" -ne 1 ]]; then
        echo "SELF-TEST FAIL: --arch-dag expected rc=1 on empty --allowed-edges=\"\", got rc=${sg_empty_rc}" >&2
        exit 1
    fi
    echo "PASS [wrapper] --arch-dag fails closed on missing manifests & empty flags (rc=1)"
    exit 0
fi

sg_today="$(date -u +%Y-%m-%d)"
sg_allowed_edges="${REPO_ROOT}/scripts/gates/data/allowed_edges.manifest"
sg_edge_denylist="${REPO_ROOT}/scripts/gates/data/edge_denylist.baseline"
sg_debt_register="${REPO_ROOT}/docs/architecture/debt_register.tsv"
sg_debt_meta="${REPO_ROOT}/docs/architecture/debt_register.meta.json"
sg_adr_dir="${REPO_ROOT}/docs/adr"

sg_cache_hash=""
if [[ -d "${REPO_ROOT}" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    sg_root_abs="$(cd "${REPO_ROOT}" && pwd)"
    sg_status=""
    sg_status_rc=0
    sg_status="$(git -C "${sg_root_abs}" status --porcelain -- src kernels web tools/solution_graph scripts/gates/data/allowed_edges.manifest scripts/gates/data/edge_denylist.baseline docs/architecture docs/adr 2>/dev/null)" || sg_status_rc=$?
    if [[ "${sg_status_rc}" -ne 0 ]]; then
        echo "FAIL [solution_graph_gate] git status failed (rc=${sg_status_rc}) in ${sg_root_abs}" >&2
        exit "${sg_status_rc}"
    fi
    if [[ -n "${sg_status}" ]]; then
        sg_status="$(printf '%s\n' "${sg_status}" | awk '!/\/_es_(vcov_|gpu_)?bundle_.*_test\.v$/ && !/_es_(vcov_|gpu_)?bundle_.*_test\.v$/')"
    fi
    sg_head=""
    if [[ -z "${sg_status}" ]]; then
        sg_head_rc=0
        sg_head="$(git -C "${sg_root_abs}" rev-parse HEAD 2>/dev/null)" || sg_head_rc=$?
        if [[ "${sg_head_rc}" -ne 0 ]]; then
            echo "FAIL [solution_graph_gate] git rev-parse HEAD failed (rc=${sg_head_rc}) in ${sg_root_abs}" >&2
            exit "${sg_head_rc}"
        fi
    fi
    sg_extra_hash="$(printf 'sg_v3|today=%s|head=%s|status=%s\n' "${sg_today}" "${sg_head}" "${sg_status}" | sha256sum | awk '{print $1}')"
    sg_bin_meta="$(stat -c '%Y:%s' "${BIN}" 2>/dev/null || printf '%s' "${BIN}")"
    sg_cache_hash="$(
        (
            printf '%s\0' "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/solution_graph_gate.sh"
            [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] && printf '%s\0' "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
            [[ -f "${sg_allowed_edges}" ]] && printf '%s\0' "${sg_allowed_edges}"
            [[ -f "${sg_edge_denylist}" ]] && printf '%s\0' "${sg_edge_denylist}"
            [[ -f "${sg_debt_register}" ]] && printf '%s\0' "${sg_debt_register}"
            [[ -f "${sg_debt_meta}" ]] && printf '%s\0' "${sg_debt_meta}"
            cd "${sg_root_abs}"
            local_dirs=()
            for d in src kernels web tools/solution_graph; do
                [[ -d "${d}" ]] && local_dirs+=("${d}")
            done
            if [[ "${#local_dirs[@]}" -gt 0 ]]; then
                find "${local_dirs[@]}" -type f \( -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.html' -o -name '*.js' \) -print0
            fi
            if [[ -d "docs/adr" ]]; then
                find "docs/adr" -maxdepth 1 -type f -name 'ADR-*.md' -print0
            fi
        ) | gate_cache_hash_nul_stdin "${sg_root_abs}" "solution_graph:${sg_extra_hash}:bin=${sg_bin_meta}"
    )" || sg_cache_hash=""
    if [[ -n "${sg_cache_hash}" ]] && gate_cache_try_hit "${sg_root_abs}" "solution_graph" "${sg_cache_hash}"; then
        exit 0
    fi
fi

# 0. Architectural DAG, shrink-only denylist, debt register & ADR validation (fail closed).
dag_out=""
dag_rc=0
dag_out="$("${BIN}" --arch-dag \
    --root="${REPO_ROOT}" \
    --allowed-edges="${sg_allowed_edges}" \
    --edge-denylist="${sg_edge_denylist}" \
    --debt-register="${sg_debt_register}" \
    --debt-meta="${sg_debt_meta}" \
    --adr-dir="${sg_adr_dir}" \
    --today="${sg_today}" 2>&1)" || dag_rc=$?
if [[ "${dag_rc}" -ne 0 ]]; then
    printf '%s\n' "${dag_out}" >&2
    exit "${dag_rc}"
fi
printf '%s\n' "${dag_out}"

# 1. Run whole-repo --audit and enforce literal 0 across every check (errors == 0 && advisory == 0).
audit_out=""
audit_out="$("${BIN}" --audit --root="${REPO_ROOT}")"

counts_raw=""
counts_raw="$(printf '%s\n' "${audit_out}" | awk '
    /^  \[[^]]+\] [a-z0-9_-]+: [0-9]+$/ {
        id = $2
        sub(/:$/, "", id)
        print id " " $3
    }
')"
if [[ -z "${counts_raw}" ]]; then
    echo "ERROR: es-solution-graph --audit produced no parseable counts" >&2
    printf '%s\n' "${audit_out}" >&2
    exit 2
fi

violations=0
total_findings=0
severe_blocker=0
severe_checks=""
while read -r check_id cur_cnt; do
    [[ -z "${check_id}" ]] && continue
    if (( cur_cnt > 0 )); then
        if [[ "${check_id}" == "orphan-private-fn" || "${check_id}" == "visibility-downgrade" ]]; then
            severe_blocker=1
            severe_checks="${severe_checks} ${check_id}=${cur_cnt}"
            echo "========================================================================" >&2
            echo "[P0 CRITICAL INTEGRITY VIOLATION] [CRITICAL / SEVERE BLOCKER] ${check_id}: live=${cur_cnt} (expected 0)" >&2
            echo "ACTION: REVIEW ENTIRE SUB-AGENT SESSION & UPDATE PROCESS/POLICY/VALIDATIONS/GATES" >&2
            echo "NON-PUBLIC UNWIRED/DEAD CODE OR VISIBILITY DOWNGRADE DETECTED." >&2
            echo "DIRECTIVE: This indicates hidden/obfuscated problems rather than real" >&2
            echo "resolution. Forensically inspect ALL code changed around every finding" >&2
            echo "below line-by-line before wiring, reverting, or accepting any change." >&2
            echo "========================================================================" >&2
            printf '%s\n' "${audit_out}" | awk -v cid="${check_id}" 'index($0, cid) > 0 { print "  >> " $0 }' >&2
        else
            echo "FAIL [solution-graph] ${check_id}: live=${cur_cnt} (expected 0)" >&2
        fi
        violations=$((violations + 1))
        total_findings=$((total_findings + cur_cnt))
    fi
done <<< "${counts_raw}"

if (( severe_blocker > 0 )); then
    echo "[P0 CRITICAL INTEGRITY VIOLATION] [CRITICAL / SEVERE BLOCKER] HARD FAIL (${severe_checks# }) — REVIEW ENTIRE SUB-AGENT SESSION & UPDATE PROCESS/POLICY/VALIDATIONS/GATES." >&2
    printf '%s\n' "${audit_out}" >&2
    exit 1
fi

if (( violations > 0 )); then
    echo "ERROR: ${violations} solution graph check(s) non-zero (${total_findings} total findings; zero-ratchet policy requires 0)" >&2
    printf '%s\n' "${audit_out}" >&2
    exit 1
fi

sg_out_file=""
if [[ -n "${sg_cache_hash}" ]]; then
    sg_out_file="$(mktemp "${TMPDIR:-/tmp}/es_sg_out.XXXXXX")"
    trap 'rm -f "${sg_out_file}"' EXIT
fi
# 2. Check working tree state for --git-diff vs clean HEAD~1..HEAD summary.
dirty_status=""
dirty_status="$(git -C "${REPO_ROOT}" status --porcelain)"
if [[ -n "${dirty_status}" ]]; then
    if [[ -n "${sg_out_file}" ]]; then
        "${BIN}" --diff --git-diff --root="${REPO_ROOT}" > "${sg_out_file}"
        cat "${sg_out_file}"
        gate_cache_store "${sg_root_abs}" "solution_graph" "${sg_cache_hash}" "${sg_out_file}"
    else
        "${BIN}" --diff --git-diff --root="${REPO_ROOT}"
    fi
else
    {
        last_changed=""
        last_rc=0
        last_changed="$(git -C "${REPO_ROOT}" diff --name-only HEAD~1..HEAD)" || last_rc=$?
        if [[ "${last_rc}" -eq 0 && -n "${last_changed}" ]]; then
            src_changed="$(printf '%s\n' "${last_changed}" | awk '/^src\/.*\.v$/ && !/_test\.v$/ { print }')"
            if [[ -n "${src_changed}" ]]; then
                n_changed="$(printf '%s\n' "${src_changed}" | wc -l | tr -d ' ')"
                csv_changed="$(printf '%s\n' "${src_changed}" | paste -sd, -)"
                affected_cnt=0
                affected_out="$("${BIN}" --affected-tests --files="${csv_changed}" --root="${REPO_ROOT}")"
                if [[ -n "${affected_out}" ]]; then
                    affected_cnt="$(printf '%s\n' "${affected_out}" | wc -l | tr -d ' ')"
                fi
                echo "INFO [solution-graph] clean HEAD: HEAD~1..HEAD touched ${n_changed} src file(s), ${affected_cnt} affected test(s)"
            fi
        fi
        echo "PASS [solution-graph] whole-repo audit GREEN (0 findings)"
    } > "${sg_out_file:-/dev/stdout}"
    if [[ -n "${sg_out_file}" ]]; then
        cat "${sg_out_file}"
        gate_cache_store "${sg_root_abs}" "solution_graph" "${sg_cache_hash}" "${sg_out_file}"
    fi
fi
