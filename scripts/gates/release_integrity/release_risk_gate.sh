#!/usr/bin/env bash
# release_risk_gate.sh — fail-closed pre-deploy risk-assessment gate.
# Verifies clean tracked git tree and no untracked source/script files, fresh
# GREEN verify receipt, valid review receipt (via review_receipt_gate.sh), and
# absence of rejected quick-op IDs in web/admin.js and web/admin/**/*.{js,mjs,cjs}.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ACTION="check"
PHASE="post-swap"
ALLOW_DIRTY=0
MAX_AGE_SEC=7200
RR_GATE_OVERRIDE=""
RISK_TMP_DIRS=()

cleanup_exit() {
    local rc=$? d
    for d in "${RISK_TMP_DIRS[@]}"; do
        if [[ -n "${d}" && -d "${d}" ]]; then
            rm -rf "${d}"
        fi
    done
    return "${rc}"
}
trap cleanup_exit EXIT

usage() {
    printf '%s\n' \
        "Usage:" \
        "  release_risk_gate.sh [--repo <path>] [--phase <pre-swap|post-swap>]" \
        "  release_risk_gate.sh --self-test"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2
            ;;
        --phase)
            [[ $# -ge 2 && ( "${2}" == "pre-swap" || "${2}" == "post-swap" ) ]] || { echo "FATAL: --phase requires pre-swap or post-swap" >&2; exit 2; }
            PHASE="$2"
            shift 2
            ;;
        --allow-dirty)
            ALLOW_DIRTY=1
            shift
            ;;
        --self-test)
            ACTION="self_test"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "FATAL: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${ALLOW_DIRTY}" -eq 1 && "${ACTION}" != "self_test" ]]; then
    echo "FATAL: --allow-dirty is restricted strictly to --self-test mode" >&2
    exit 2
fi

resolve_rr_gate() {
    local repo="$1"
    if [[ -n "${RR_GATE_OVERRIDE}" && -f "${RR_GATE_OVERRIDE}" ]]; then
        printf '%s\n' "${RR_GATE_OVERRIDE}"
        return 0
    fi
    if [[ -f "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" ]]; then
        printf '%s\n' "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh"
        return 0
    fi
    if [[ -f "${SCRIPT_DIR}/review_receipt_gate.sh" ]]; then
        printf '%s\n' "${SCRIPT_DIR}/review_receipt_gate.sh"
        return 0
    fi
    return 1
}

record_blocker() {
    local msg="$1"
    risk_blockers=$((risk_blockers + 1))
    echo "BLOCKER [${risk_blockers}]: ${msg}" >&2
}

sha256_file_hex() {
    local file="$1" out=""
    out="$(sha256sum -- "${file}")" || return 1
    printf '%s\n' "${out%% *}"
}

_rrisk_js_files=()

collect_admin_js_files() {
    local dir="$1" root="$2"
    local LC_ALL=C
    local -a entries=()
    local entry="" base="" base_lc="" rel=""
    rel="${dir#"${root}/"}"
    if [[ -L "${dir}" ]]; then
        record_blocker "symlink not allowed under web/admin: ${rel}"
        return 0
    fi
    [[ -d "${dir}" ]] || return 0
    if [[ ! -r "${dir}" || ! -x "${dir}" ]]; then
        record_blocker "unreadable or non-traversable directory under web/admin: ${rel}"
        return 0
    fi
    entries=("${dir}"/*)
    for entry in "${entries[@]}"; do
        base="${entry##*/}"
        rel="${entry#"${root}/"}"
        if [[ -L "${entry}" ]]; then
            record_blocker "symlink not allowed under web/admin: ${rel}"
            continue
        fi
        if [[ -d "${entry}" ]]; then
            [[ "${base}" == ".git" ]] && continue
            collect_admin_js_files "${entry}" "${root}"
            continue
        fi
        [[ -f "${entry}" ]] || continue
        base_lc="${base,,}"
        case "${base_lc}" in
            *.js|*.mjs|*.cjs) _rrisk_js_files+=("${entry}") ;;
        esac
    done
}

detect_heredoc_delim() {
    local line="$1" i=0 n=${#1} ch="" prev="" sq=0 dq=0 rest=""
    local _q_chars="'\""
    local _hd_re='^(-?)[[:space:]]*['"${_q_chars}"']?([A-Za-z_][A-Za-z0-9_]*)['"${_q_chars}"']?([[:space:]]|$|;|&&|\|\|)'
    _HD_DELIM=""
    _HD_STRIP_TABS=0
    for (( i = 0; i < n; i++ )); do
        ch="${line:i:1}"
        prev=" "
        if [[ "${i}" -gt 0 ]]; then
            prev="${line:i-1:1}"
        fi
        if [[ "${sq}" -eq 1 ]]; then
            if [[ "${ch}" == "'" ]]; then
                sq=0
            fi
            continue
        fi
        if [[ "${dq}" -eq 1 ]]; then
            if [[ "${ch}" == "\\" && $((i + 1)) -lt "${n}" ]]; then
                i=$((i + 1))
                continue
            fi
            if [[ "${ch}" == '"' ]]; then
                dq=0
            fi
            continue
        fi
        if [[ "${ch}" == "\\" && $((i + 1)) -lt "${n}" ]]; then
            i=$((i + 1))
            continue
        fi
        if [[ "${ch}" == "'" ]]; then
            sq=1
            continue
        fi
        if [[ "${ch}" == '"' ]]; then
            dq=1
            continue
        fi
        if [[ "${ch}" == "#" && ( "${prev}" == " " || "${prev}" == $'\t' || "${i}" -eq 0 ) ]]; then
            return 0
        fi
        if [[ "${ch}" == "<" && "${line:i:2}" == "<<" ]]; then
            if [[ "${line:i:3}" == "<<<" ]]; then
                i=$((i + 2))
                continue
            fi
            rest="${line:i+2}"
            if [[ "${rest}" =~ ${_hd_re} ]]; then
                if [[ "${BASH_REMATCH[1]}" == "-" ]]; then
                    _HD_STRIP_TABS=1
                fi
                _HD_DELIM="${BASH_REMATCH[2]}"
                return 0
            fi
            i=$((i + 1))
        fi
    done
    return 0
}

cmd_check() {
    local repo="$1" allow_dirty="$2" phase="${3:-post-swap}"
    local LC_ALL=C
    local repo_real=""
    if [[ "${phase}" != "pre-swap" && "${phase}" != "post-swap" ]]; then
        echo "FATAL: --phase requires pre-swap or post-swap" >&2
        return 2
    fi
    if [[ ! -d "${repo}" ]]; then
        echo "FATAL: repository directory not found: ${repo}" >&2
        echo "VERDICT: RED (risk_blockers=1 — DEPLOY BLOCKED)"
        return 1
    fi
    repo_real="$(cd "${repo}" && pwd -P)"

    if [[ "${allow_dirty}" -eq 1 ]]; then
        local tmp_base="${TMPDIR:-/tmp}"
        local tmp_real=""
        tmp_real="$(cd "${tmp_base}" 2>/dev/null && pwd -P || echo "/tmp")"
        if [[ "${repo_real}" != "${tmp_real}/"* && "${repo_real}" != /tmp/* ]]; then
            echo "FATAL: --allow-dirty is restricted to --self-test temp fixtures (refused for ${repo_real})" >&2
            echo "VERDICT: RED (risk_blockers=1 — DEPLOY BLOCKED)"
            return 1
        fi
    fi

    local risk_blockers=0
    local rr_gate=""
    if ! rr_gate="$(resolve_rr_gate "${repo_real}")"; then
        record_blocker "missing review_receipt_gate.sh helper"
    fi

    # 1. Clean tracked git tree and no untracked non-gitignored source/script files.
    # Only flat .reviews/*.{json,txt,md,jsonl} artifacts are explicitly excluded.
    if [[ "${allow_dirty}" -eq 0 ]]; then
        if ! git -C "${repo_real}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
            record_blocker "not a git work tree: ${repo_real}"
        else
            local dirty_tracked="" git_rc=0
            set +e
            dirty_tracked="$(git -C "${repo_real}" status --porcelain --untracked-files=no 2>&1)"
            git_rc=$?
            set -e
            if [[ "${git_rc}" -ne 0 ]]; then
                record_blocker "git status failed (rc=${git_rc})"
            elif [[ -n "${dirty_tracked}" ]]; then
                record_blocker "dirty tracked git files detected:"
                local dirty_line=""
                while IFS= read -r dirty_line; do
                    printf '  %s\n' "${dirty_line}" >&2
                done <<< "${dirty_tracked}"
            fi

            local ut_dir="" ut_file="" ut_rc=0 ufile="" u_lc="" base_lc=""
            local -a untracked_dirty=()
            ut_dir="$(mktemp -d "${TMPDIR:-/tmp}/rrisk_ut.XXXXXX")"
            RISK_TMP_DIRS+=("${ut_dir}")
            ut_file="${ut_dir}/untracked.z"
            set +e
            git -C "${repo_real}" ls-files --others --exclude-standard -z > "${ut_file}" 2>"${ut_dir}/err.txt"
            ut_rc=$?
            set -e
            if [[ "${ut_rc}" -ne 0 ]]; then
                record_blocker "git ls-files failed (rc=${ut_rc})"
                if [[ -s "${ut_dir}/err.txt" ]]; then
                    head -n 3 "${ut_dir}/err.txt" >&2
                fi
            else
                while IFS= read -r -d '' ufile; do
                    [[ -n "${ufile}" ]] || continue
                    u_lc="${ufile,,}"
                    base_lc="${u_lc##*/}"
                    case "${u_lc}" in
                        .reviews/*.json|.reviews/*.txt|.reviews/*.md|.reviews/*.jsonl)
                            [[ "${u_lc}" != .reviews/*/* ]] && continue
                            ;;
                    esac
                    case "${base_lc}" in
                        makefile|gnumakefile|makefile.*|*.mk|.gitignore|.gitattributes|.gitmodules|.env|.env.*|cmakelists.txt|dockerfile|dockerfile.*|v.mod|agents.md)
                            untracked_dirty+=("${ufile}")
                            continue
                            ;;
                    esac
                    case "${u_lc}" in
                        */|src/*|web/*|tools/*|scripts/*|kernels/*|tests/*|.githooks/*|.agents/*|docs/*|\
                        *.v|*.vsh|*.c|*.cc|*.cpp|*.h|*.hh|*.hpp|*.cu|*.cuh|*.s|*.asm|*.sh|*.js|*.mjs|*.cjs|*.ts|*.css|*.html|*.json|*.jsonl|*.toml|*.yaml|*.yml|*.xml|*.svg|*.sql|*.conf|*.cfg|*.ini|*.py|*.rb|*.pl|*.lua|*.md|*.baseline)
                            untracked_dirty+=("${ufile}")
                            ;;
                    esac
                done < "${ut_file}"
                if [[ "${#untracked_dirty[@]}" -gt 0 ]]; then
                    record_blocker "dirty untracked source/script files detected:"
                    for ufile in "${untracked_dirty[@]}"; do
                        printf '  ?? %s\n' "${ufile}" >&2
                    done
                fi
            fi
            rm -rf "${ut_dir}"
        fi
    fi

    # 1b. Release-critical gate scripts must be tracked in git (untracked copies are not deliverable).
    # The explicit list covers the integrity/compliance/mutation/review chain; additional gate/lib
    # scripts referenced by fast_verify/compliance/e2e are derived dynamically and must also be tracked.
    if git -C "${repo_real}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        local -a required_scripts=(
            "scripts/gates/safety/anti_facade_gate.sh"
            "scripts/gates/safety/anti_facade_scan.v"
            "scripts/gates/safety/anti_facade_scan_lex.v"
            "scripts/gates/safety/anti_facade_scan_cuda.v"
            "scripts/gates/safety/anti_facade_scan_checks.v"
            "scripts/gates/parity_runtime/test_integrity_gate.sh"
            "scripts/gates/parity_runtime/test_integrity_scan.v"
            "scripts/gates/parity_runtime/test_integrity_scan_checks.v"
            "scripts/gates/release_integrity/escape_rca_scan.v"
            "scripts/gates/parity_runtime/fitq_exlr8_format_gate.sh"
            "scripts/gates/parity_runtime/fitq_exlr8_format_gate.v"
            "scripts/gates/data/perf_baseline.json"
            "scripts/gates/release_integrity/release_risk_gate.sh"
            "scripts/gates/release_integrity/review_receipt_gate.sh"
            "scripts/gates/release_integrity/mutation_gate.sh"
            "scripts/lib/verify_cov/fast_verify_helpers.sh"
            "scripts/fast_verify.sh"
            "scripts/check_compliance.sh"
            "scripts/e2e_verify.sh"
        )
        local ref_src="" ref="" ref_line="" ref_rest="" ref_match="" ref_rc=0
        local in_self_test=0 self_test_indent="" hd_delim="" hd_strip_tabs=0 hd_cmp=""
        local _HD_DELIM="" _HD_STRIP_TABS=0
        local _q_chars="'\""
        local script_ref_re='scripts/(gates|lib)/[A-Za-z0-9_./-]+\.(sh|v|json)'
        local gate_dir_ref_re='[$][{]SCRIPT_DIR[}]/[A-Za-z0-9_.-]+\.(sh|v|json)'
        local self_test_open_re='^([[:space:]]*)(function[[:space:]]+)?run_self_test[[:space:]]*\(\)[[:space:]]*\{[[:space:]]*$'
        local self_test_close_re='^([[:space:]]*)\}[[:space:]]*$'
        local self_test_fixture_re='^[[:space:]]*cat[[:space:]]*>[[:space:]]*"[$][{](pos|neg)[}]/scripts/(gates|lib)/[A-Za-z0-9_./-]+\.(sh|v|json)"([[:space:]]*<<-?[[:space:]]*['"${_q_chars}"']?[A-Za-z_][A-Za-z0-9_]*['"${_q_chars}"']?)?[[:space:]]*$'
        for ref_src in \
            "${repo_real}/scripts/fast_verify.sh" \
            "${repo_real}/scripts/check_compliance.sh" \
            "${repo_real}/scripts/e2e_verify.sh" \
            "${repo_real}/scripts/gates/release_integrity/mutation_gate.sh" \
            "${repo_real}/scripts/gates/safety/anti_facade_gate.sh" \
            "${repo_real}/scripts/gates/release_integrity/escape_rca_gates_ext.sh" \
            "${repo_real}/scripts/gates/parity_runtime/test_integrity_gate.sh" \
            "${repo_real}/scripts/gates/parity_runtime/fitq_exlr8_format_gate.sh" \
            "${repo_real}/scripts/gates/safety/agentic_safety_gates.sh" \
            "${repo_real}/scripts/gates/safety/solution_hardening_gates.sh" \
            "${repo_real}/scripts/gates/release_integrity/process_efficiency_gate.sh"; do
            [[ -f "${ref_src}" ]] || continue
            if [[ ! -r "${ref_src}" ]]; then
                ref_rc=2
                record_blocker "grep error rc=${ref_rc} deriving release-critical scripts from ${ref_src#"${repo_real}/"}"
                continue
            fi
            in_self_test=0
            self_test_indent=""
            hd_delim=""
            hd_strip_tabs=0
            while IFS= read -r ref_line || [[ -n "${ref_line}" ]]; do
                if [[ "${in_self_test}" -eq 0 ]]; then
                    if [[ "${ref_line}" =~ ${self_test_open_re} ]]; then
                        in_self_test=1
                        self_test_indent="${BASH_REMATCH[1]}"
                        hd_delim=""
                        hd_strip_tabs=0
                    fi
                elif [[ -n "${hd_delim}" ]]; then
                    hd_cmp="${ref_line}"
                    if [[ "${hd_strip_tabs}" -eq 1 ]]; then
                        hd_cmp="${ref_line#"${ref_line%%[!$'\t']*}"}"
                    fi
                    if [[ "${hd_cmp}" == "${hd_delim}" ]]; then
                        hd_delim=""
                        hd_strip_tabs=0
                    fi
                else
                    if [[ "${ref_line}" == *"<<"* ]]; then
                        detect_heredoc_delim "${ref_line}"
                        hd_delim="${_HD_DELIM}"
                        hd_strip_tabs="${_HD_STRIP_TABS}"
                    fi
                    if [[ -z "${hd_delim}" && "${ref_line}" =~ ${self_test_close_re} && "${BASH_REMATCH[1]}" == "${self_test_indent}" ]]; then
                        in_self_test=0
                        self_test_indent=""
                    elif [[ "${ref_line}" =~ ${self_test_fixture_re} ]]; then
                        continue
                    fi
                fi
                ref_rest="${ref_line}"
                while [[ "${ref_rest}" =~ ${script_ref_re} ]]; do
                    ref_match="${BASH_REMATCH[0]}"
                    required_scripts+=("${ref_match}")
                    ref_rest="${ref_rest#*"${ref_match}"}"
                done
                ref_rest="${ref_line}"
                local ref_src_dir="${ref_src%/*}"
                local ref_src_rel="${ref_src_dir#"${repo_real}/"}"
                while [[ "${ref_rest}" =~ ${gate_dir_ref_re} ]]; do
                    ref_match="${BASH_REMATCH[0]}"
                    required_scripts+=("${ref_src_rel}/${ref_match##*/}")
                    ref_rest="${ref_rest#*"${ref_match}"}"
                done
            done < "${ref_src}"
        done
        local seen="|" script_rel="" ls_rc=0
        for script_rel in "${required_scripts[@]}"; do
            [[ "${seen}" == *"|${script_rel}|"* ]] && continue
            seen+="${script_rel}|"
            if [[ ! -f "${repo_real}/${script_rel}" ]]; then
                record_blocker "release-critical script missing on disk: ${script_rel}"
                continue
            fi
            ls_rc=0
            git -C "${repo_real}" ls-files --error-unmatch -- "${script_rel}" >/dev/null 2>&1 || ls_rc=$?
            if [[ "${ls_rc}" -ne 0 ]]; then
                record_blocker "required gate script is not tracked in git: ${script_rel}"
            fi
        done
    fi

    # Compute live source tree hash via review_receipt_gate.sh.
    local live_hash=""
    if [[ -n "${rr_gate}" ]]; then
        live_hash="$(bash "${rr_gate}" --hash --repo "${repo_real}" 2>/dev/null || echo "")"
        if [[ ! "${live_hash}" =~ ^[0-9a-f]{64}$ ]]; then
            record_blocker "failed to compute live source_tree_sha256 via ${rr_gate}"
            live_hash=""
        fi
    fi

    # 2. Fresh verify receipt (.reviews/latest_verify_receipt.json).
    local verify_receipt="${repo_real}/.reviews/latest_verify_receipt.json"
    if [[ ! -f "${verify_receipt}" ]]; then
        record_blocker "missing verify receipt: ${verify_receipt}"
    elif ! jq -e 'type == "object"' >/dev/null 2>&1 < "${verify_receipt}"; then
        record_blocker "invalid JSON in verify receipt: ${verify_receipt}"
    else
        local vr_verdict="" vr_hash=""
        vr_verdict="$(jq -r 'if (.verdict | type == "string") then .verdict else "" end' "${verify_receipt}")"
        if [[ "${vr_verdict}" != "GREEN" ]]; then
            record_blocker "verify receipt verdict is '${vr_verdict}' (expected GREEN)"
        fi
        vr_hash="$(jq -r 'if (.source_tree_sha256 | type == "string") then .source_tree_sha256 else "" end' "${verify_receipt}")"
        if [[ ! "${vr_hash}" =~ ^[0-9a-f]{64}$ ]]; then
            record_blocker "verify receipt missing/invalid source_tree_sha256"
        elif [[ -n "${live_hash}" && "${vr_hash}" != "${live_hash}" ]]; then
            record_blocker "verify receipt source_tree_sha256 mismatch (receipt=${vr_hash:0:12}, live=${live_hash:0:12})"
        fi
        if ! jq -e '.compliance_ok == true' >/dev/null 2>&1 < "${verify_receipt}"; then
            record_blocker "verify receipt compliance_ok must be true"
        fi
        if ! jq -e '.tests_ok == true' >/dev/null 2>&1 < "${verify_receipt}"; then
            record_blocker "verify receipt tests_ok must be true"
        fi
        local vr_mode=""
        vr_mode="$(jq -r 'if (.mode | type == "string") then .mode else "" end' "${verify_receipt}")"
        if [[ "${vr_mode}" != "required" ]]; then
            record_blocker "verify receipt mode is '${vr_mode}' (expected required)"
        fi
        if ! jq -e '.cuda_proofs == true' >/dev/null 2>&1 < "${verify_receipt}"; then
            record_blocker "verify receipt cuda_proofs must be true"
        fi
        if ! jq -e '(.build_rc | type == "number") and (.build_rc | floor == .) and (.build_rc == 0)' >/dev/null 2>&1 < "${verify_receipt}"; then
            record_blocker "verify receipt build_rc must be integer 0"
        else
            local vr_compact=""
            if ! vr_compact="$(tr -d '\r\n\t ' < "${verify_receipt}")" || [[ "${vr_compact}" =~ \"build_rc\":(-0|0([.eE])) ]]; then
                record_blocker "verify receipt build_rc must be integer 0"
            fi
        fi
        local vr_ts="" now_epoch="" vr_age=0
        vr_ts="$(jq -r 'if (.timestamp_epoch | type == "number" and floor == .) then (.timestamp_epoch | tostring) else "" end' "${verify_receipt}")"
        if [[ ! "${vr_ts}" =~ ^[0-9]+$ ]]; then
            record_blocker "verify receipt missing/invalid timestamp_epoch"
        else
            now_epoch="$(date +%s)"
            if [[ "${vr_ts}" -gt $((now_epoch + 60)) ]]; then
                record_blocker "verify receipt timestamp is in the future (ts=${vr_ts}, now=${now_epoch})"
            else
                vr_age=$((now_epoch - vr_ts))
                [[ "${vr_age}" -lt 0 ]] && vr_age=0
                if [[ "${vr_age}" -gt "${MAX_AGE_SEC}" ]]; then
                    record_blocker "verify receipt expired (age=${vr_age}s > max_age=${MAX_AGE_SEC}s)"
                fi
            fi
        fi
    fi

    # 3. Fresh review receipt (.reviews/latest_review_receipt.json) via review_receipt_gate.sh.
    local review_receipt="${repo_real}/.reviews/latest_review_receipt.json"
    if [[ ! -f "${review_receipt}" ]]; then
        record_blocker "missing review receipt: ${review_receipt}"
    elif [[ -n "${rr_gate}" ]]; then
        local rr_out="" rr_rc=0
        set +e
        rr_out="$(bash "${rr_gate}" --verify --phase "${phase}" --repo "${repo_real}" 2>&1)"
        rr_rc=$?
        set -e
        if [[ "${rr_rc}" -ne 0 ]]; then
            record_blocker "review_receipt_gate.sh --verify failed (phase=${phase}, rc=${rr_rc}): ${rr_out}"
        fi
    fi

    # 4. No stale/rejected op IDs in web/admin.js or web/admin/**/*.{js,mjs,cjs}.
    local -a admin_js_files=()
    if [[ -L "${repo_real}/web/admin.js" ]]; then
        record_blocker "symlink not allowed under web/admin: web/admin.js"
    elif [[ -f "${repo_real}/web/admin.js" ]]; then
        admin_js_files+=("${repo_real}/web/admin.js")
    fi
    if [[ -L "${repo_real}/web/admin" ]]; then
        record_blocker "symlink not allowed under web/admin: web/admin"
    elif [[ -d "${repo_real}/web/admin" ]]; then
        local _old_ng=0 _old_dg=0
        if shopt -q nullglob; then _old_ng=1; fi
        if shopt -q dotglob; then _old_dg=1; fi
        shopt -s nullglob dotglob
        _rrisk_js_files=()
        collect_admin_js_files "${repo_real}/web/admin" "${repo_real}"
        if [[ "${_old_ng}" -eq 0 ]]; then shopt -u nullglob; fi
        if [[ "${_old_dg}" -eq 0 ]]; then shopt -u dotglob; fi
        admin_js_files+=("${_rrisk_js_files[@]}")
    fi
    if [[ "${#admin_js_files[@]}" -gt 0 ]]; then
        local -a bad_ops=("tone.shadows_highlights" "fx.unsharp_mask" "sel.cutout")
        local -a op_hits=()
        local admin_js="" admin_js_rel="" op="" hit_line="" scan_line="" scan_no=0 hit_rc=0 idx=0
        for admin_js in "${admin_js_files[@]}"; do
            admin_js_rel="${admin_js#"${repo_real}/"}"
            if [[ ! -r "${admin_js}" ]]; then
                hit_rc=2
                record_blocker "grep error rc=${hit_rc} scanning rejected quick-ops in ${admin_js_rel}"
                continue
            fi
            op_hits=()
            for idx in "${!bad_ops[@]}"; do
                op_hits[idx]=""
            done
            scan_no=0
            while IFS= read -r scan_line || [[ -n "${scan_line}" ]]; do
                scan_no=$((scan_no + 1))
                for idx in "${!bad_ops[@]}"; do
                    op="${bad_ops[idx]}"
                    if [[ "${scan_line}" == *"${op}"* ]]; then
                        op_hits[idx]+="${scan_no}:${scan_line}"$'\n'
                    fi
                done
            done < "${admin_js}"
            for idx in "${!bad_ops[@]}"; do
                if [[ -n "${op_hits[idx]:-}" ]]; then
                    op="${bad_ops[idx]}"
                    record_blocker "rejected stale quick-op '${op}' present in ${admin_js_rel}:"
                    while IFS= read -r hit_line; do
                        printf '  %s\n' "${hit_line}" >&2
                    done <<< "${op_hits[idx]%$'\n'}"
                fi
            done
        done
    fi

    if [[ "${risk_blockers}" -gt 0 ]]; then
        echo "VERDICT: RED (risk_blockers=${risk_blockers} — DEPLOY BLOCKED)"
        return 1
    fi
    echo "VERDICT: GREEN (risk_blockers=0)"
    return 0
}

write_valid_verify_receipt() {
    local repo="$1" tree_hash="$2" verdict="${3:-GREEN}"
    local now_epoch="" now_utc="" cpu_sha="" sym_sha="" full_sha="" spill_sha=""
    now_epoch="$(date +%s)"
    now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mkdir -p "${repo}/.reviews"
    # Executed-coverage artifacts bound by review_receipt_gate.sh --verify.
    printf 'LINE_COVERAGE target=kernels/cpu/es_image_ops_cpu.c tests=fixture\nEXECUTED_LINES: 10\nTOTAL_EXECUTABLE_LINES: 10\nCOVERAGE_PCT: 100.00\n' \
        > "${repo}/.reviews/latest_cpu_line_coverage_report.txt"
    printf 'V_SYMBOL_COVERAGE: 100%% (fixture)\nCUDA_SYMBOL_COVERAGE: 100%% (fixture)\n' \
        > "${repo}/.reviews/latest_v_cuda_symbol_coverage_report.txt"
    printf 'PASS [fixture:full-coverage]\nVERDICT: GREEN\n' \
        > "${repo}/.reviews/latest_full_coverage_gate_report.txt"
    printf 'KERNEL_SPILLS: PASS (fixture) STACK:0 LOCAL:0\n' \
        > "${repo}/.reviews/latest_kernel_spills_report.txt"
    cpu_sha="$(sha256_file_hex "${repo}/.reviews/latest_cpu_line_coverage_report.txt")"
    sym_sha="$(sha256_file_hex "${repo}/.reviews/latest_v_cuda_symbol_coverage_report.txt")"
    full_sha="$(sha256_file_hex "${repo}/.reviews/latest_full_coverage_gate_report.txt")"
    spill_sha="$(sha256_file_hex "${repo}/.reviews/latest_kernel_spills_report.txt")"
    jq -n \
        --arg h "${tree_hash}" \
        --arg v "${verdict}" \
        --argjson ts "${now_epoch}" \
        --arg utc "${now_utc}" \
        --arg cpu_sha "${cpu_sha}" \
        --arg sym_sha "${sym_sha}" \
        --arg full_sha "${full_sha}" \
        --arg spill_sha "${spill_sha}" \
        '{source_tree_sha256:$h,verdict:$v,mode:"required",include_cuda:true,cuda_proofs:true,build_rc:0,full_coverage_ok:true,kernel_spills_ok:true,kernel_spills_report_sha256:$spill_sha,test_count:1,gpu_test_count:1,compliance_ok:true,tests_ok:true,cpu_line_coverage_ok:true,v_cuda_symbol_coverage_ok:true,full_coverage_gate_ok:true,cpu_line_coverage_report_sha256:$cpu_sha,v_cuda_symbol_coverage_report_sha256:$sym_sha,full_coverage_gate_report_sha256:$full_sha,timestamp_epoch:$ts,timestamp_utc:$utc}' \
        > "${repo}/.reviews/latest_verify_receipt.json"
}

write_valid_e2e_receipt() {
    local repo="$1" tree_hash="$2" verdict="${3:-GREEN}" ts_override="${4:-}"
    local ts_unix="" ts_utc="" fail_count=0
    if [[ -n "${ts_override}" ]]; then
        ts_unix="${ts_override}"
    else
        ts_unix="$(date +%s)"
    fi
    ts_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [[ "${verdict}" != "GREEN" ]]; then
        fail_count=1
    fi
    mkdir -p "${repo}/.reviews"
    jq -n \
        --arg h "${tree_hash}" \
        --arg v "${verdict}" \
        --argjson ts "${ts_unix}" \
        --arg utc "${ts_utc}" \
        --argjson fail_count "${fail_count}" \
        '{source_tree_sha256:$h,verdict:$v,script:"scripts/e2e_verify.sh",mode:"all",pass_count:15,fail_count:$fail_count,skip_count:0,timestamp_unix:$ts,timestamp_utc:$utc}' \
        > "${repo}/.reviews/latest_e2e_receipt.json"
}

assert_check_fails() {
    local label="$1" repo="$2" token="$3" out="" rc=0
    set +e
    out="$(bash "${BASH_SOURCE[0]}" --repo "${repo}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL [${label}]: expected RED exit, got rc=0: ${out}" >&2
        return 1
    fi
    if [[ "${out}" != *"${token}"* ]]; then
        echo "SELF-TEST FAIL [${label}]: missing token '${token}' in output: ${out}" >&2
        return 1
    fi
    if [[ "${out}" != *"VERDICT: RED (risk_blockers="* ]]; then
        echo "SELF-TEST FAIL [${label}]: missing RED verdict summary: ${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: rejected RED"
}

run_self_test() {
    local self_bin="${BASH_SOURCE[0]}" base_tmp="" repo="" rr_gate="" tree_hash="" out=""
    base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/rrisk_selftest.XXXXXX")"
    RISK_TMP_DIRS+=("${base_tmp}")
    repo="${base_tmp}/repo"
    rr_gate="${SCRIPT_DIR}/review_receipt_gate.sh"
    [[ -f "${rr_gate}" ]] || { echo "SELF-TEST FAIL: missing ${rr_gate}" >&2; return 1; }

    mkdir -p "${repo}/src" "${repo}/web/admin/js/studio/edit" "${repo}/.agents/rules" \
        "${repo}/scripts/gates/release_integrity" "${repo}/scripts/gates/safety" \
        "${repo}/scripts/gates/parity_runtime" "${repo}/scripts/gates/data" \
        "${repo}/scripts/lib/verify_cov" "${repo}/scripts/lib/gate_helpers"
    cp -f "${rr_gate}" "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh"
    cp -f "${SCRIPT_DIR}/../safety/anti_facade_gate.sh" "${repo}/scripts/gates/safety/anti_facade_gate.sh"
    chmod +x "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" "${repo}/scripts/gates/safety/anti_facade_gate.sh"
    local req_script="" req_asset=""
    for req_script in \
        scripts/gates/parity_runtime/test_integrity_gate.sh \
        scripts/gates/parity_runtime/fitq_exlr8_format_gate.sh \
        scripts/gates/release_integrity/release_risk_gate.sh \
        scripts/gates/release_integrity/mutation_gate.sh \
        scripts/gates/safety/anti_facade_ratchet.sh \
        scripts/lib/gate_helpers/gate_cache.sh \
        scripts/lib/gate_helpers/anti_facade_selftest.sh \
        scripts/lib/verify_cov/fast_verify_helpers.sh \
        scripts/fast_verify.sh \
        scripts/check_compliance.sh \
        scripts/e2e_verify.sh; do
        printf '#!/usr/bin/env bash\nset -euo pipefail\nexit 0\n' > "${repo}/${req_script}"
        chmod +x "${repo}/${req_script}"
    done
    for req_asset in \
        scripts/gates/safety/anti_facade_scan.v \
        scripts/gates/safety/anti_facade_scan_lex.v \
        scripts/gates/safety/anti_facade_scan_cuda.v \
        scripts/gates/safety/anti_facade_scan_checks.v \
        scripts/gates/safety/anti_facade_scan_extra_checks.v \
        scripts/gates/safety/anti_facade_scan_c15.v \
        scripts/gates/release_integrity/escape_rca_scan.v \
        scripts/gates/parity_runtime/test_integrity_scan.v \
        scripts/gates/parity_runtime/test_integrity_scan_checks.v \
        scripts/gates/parity_runtime/fitq_exlr8_format_gate.v; do
        printf 'module main\n' > "${repo}/${req_asset}"
    done
    printf '{"schema":"esv-process-efficiency-baseline","schema_version":1}\n' > "${repo}/scripts/gates/data/perf_baseline.json"
    printf 'fn main() {}\n' > "${repo}/src/main.v"
    printf '<html></html>\n' > "${repo}/web/admin.html"
    printf 'const ops = ["tone.exposure"];\n' > "${repo}/web/admin.js"
    printf 'const nestedOps = ["tone.exposure"];\n' > "${repo}/web/admin/js/studio/edit/layers.js"
    printf '# Checklist\n- 1_diff_hygiene\n- 8_release_protocol\n' > "${repo}/.agents/rules/orchestrator-review.md"
    printf '.reviews/\n.v3cache/\n' > "${repo}/.gitignore"

    git -C "${repo}" init -q
    git -C "${repo}" config user.email "selftest@example.org"
    git -C "${repo}" config user.name "Self Test"
    git -C "${repo}" add -A
    git -C "${repo}" commit -q -m "fixture"

    tree_hash="$(bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null

    # Positive control: clean repo + fresh GREEN verify + valid review + clean admin.js.
    out="$(bash "${self_bin}" --repo "${repo}" 2>&1)" \
        || { echo "SELF-TEST FAIL [positive]: expected GREEN, got: ${out}" >&2; return 1; }
    [[ "${out}" == *"VERDICT: GREEN (risk_blockers=0)"* ]] \
        || { echo "SELF-TEST FAIL [positive]: missing GREEN verdict: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-green]: VERDICT: GREEN (risk_blockers=0)"

    # Post-stamp prod-matrix e2e run writes its own receipt; the bound all-mode
    # e2e receipt and review_receipt_gate --verify must remain valid.
    printf '{"source_tree_sha256":"%s","verdict":"GREEN","script":"scripts/e2e_verify.sh","mode":"prod_matrix","pass_count":2,"fail_count":0,"skip_count":0,"timestamp_unix":%s}\n' "${tree_hash}" "$(date +%s)" \
        > "${repo}/.reviews/latest_e2e_prod_matrix_receipt.json"
    if ! out="$(bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --verify --repo "${repo}" 2>&1)"; then
        echo "SELF-TEST FAIL [positive-prod-matrix-preserves-all-e2e]: review_receipt_gate --verify failed after prod_matrix receipt: ${out}" >&2
        return 1
    fi
    rm -f "${repo}/.reviews/latest_e2e_prod_matrix_receipt.json"
    echo "SELF-TEST PASS [positive-prod-matrix-preserves-all-e2e]: distinct prod_matrix receipt did not invalidate bound all-mode receipt"

    # Sabotage: anti_facade_gate.sh present on disk but untracked must block release.
    # Tree content is unchanged (review hash covers working-tree files), so the
    # existing valid receipts remain bound while git tracks the removal.
    git -C "${repo}" rm -q --cached scripts/gates/safety/anti_facade_gate.sh
    git -C "${repo}" commit -q -m "selftest: untrack anti_facade_gate.sh (file left on disk)"
    assert_check_fails "sabotage-untracked-anti-facade-gate" "${repo}" "required gate script is not tracked in git: scripts/gates/safety/anti_facade_gate.sh"
    git -C "${repo}" add scripts/gates/safety/anti_facade_gate.sh
    git -C "${repo}" commit -q -m "selftest: restore tracked anti_facade_gate.sh"

    # Sabotage: newly release-critical gate/helper scripts present on disk but untracked must block release.
    git -C "${repo}" rm -q --cached scripts/gates/release_integrity/mutation_gate.sh
    git -C "${repo}" commit -q -m "selftest: untrack mutation_gate.sh (file left on disk)"
    assert_check_fails "sabotage-untracked-mutation-gate" "${repo}" "required gate script is not tracked in git: scripts/gates/release_integrity/mutation_gate.sh"
    git -C "${repo}" add scripts/gates/release_integrity/mutation_gate.sh
    git -C "${repo}" commit -q -m "selftest: restore tracked mutation_gate.sh"

    git -C "${repo}" rm -q --cached scripts/lib/verify_cov/fast_verify_helpers.sh
    git -C "${repo}" commit -q -m "selftest: untrack fast_verify_helpers.sh (file left on disk)"
    assert_check_fails "sabotage-untracked-fast-verify-helpers" "${repo}" "required gate script is not tracked in git: scripts/lib/verify_cov/fast_verify_helpers.sh"
    git -C "${repo}" add scripts/lib/verify_cov/fast_verify_helpers.sh
    git -C "${repo}" commit -q -m "selftest: restore tracked fast_verify_helpers.sh"

    git -C "${repo}" rm -q --cached scripts/gates/safety/anti_facade_scan.v
    git -C "${repo}" commit -q -m "selftest: untrack anti_facade_scan.v (file left on disk)"
    assert_check_fails "sabotage-untracked-anti-facade-scan-v" "${repo}" "required gate script is not tracked in git: scripts/gates/safety/anti_facade_scan.v"
    git -C "${repo}" add scripts/gates/safety/anti_facade_scan.v
    git -C "${repo}" commit -q -m "selftest: restore tracked anti_facade_scan.v"

    git -C "${repo}" rm -q --cached scripts/gates/data/perf_baseline.json
    git -C "${repo}" commit -q -m "selftest: untrack perf_baseline.json (file left on disk)"
    assert_check_fails "sabotage-untracked-perf-baseline-json" "${repo}" "required gate script is not tracked in git: scripts/gates/data/perf_baseline.json"
    git -C "${repo}" add scripts/gates/data/perf_baseline.json
    git -C "${repo}" commit -q -m "selftest: restore tracked perf_baseline.json"

    # Positive control: gitignored .v3cache/* and .reviews/*.json must not trigger untracked blocker.
    mkdir -p "${repo}/.v3cache"
    printf 'cache\n' > "${repo}/.v3cache/entry.bin"
    printf '{"ok":true}\n' > "${repo}/.reviews/extra_receipt.json"
    out="$(bash "${self_bin}" --repo "${repo}" 2>&1)" \
        || { echo "SELF-TEST FAIL [positive-ignore-v3cache-and-reviews]: expected GREEN, got: ${out}" >&2; return 1; }
    [[ "${out}" == *"VERDICT: GREEN (risk_blockers=0)"* ]] \
        || { echo "SELF-TEST FAIL [positive-ignore-v3cache-and-reviews]: missing GREEN verdict: ${out}" >&2; return 1; }
    rm -rf "${repo}/.v3cache" "${repo}/.reviews/extra_receipt.json"
    echo "SELF-TEST PASS [positive-ignore-v3cache-and-reviews]: .v3cache and .reviews ignored cleanly"

    # Sabotage: untracked non-gitignored source/script/build-hijack files must block release.
    printf 'fn rogue() {}\n' > "${repo}/src/untracked_rogue.v"
    assert_check_fails "sabotage-1b-untracked-src" "${repo}" "dirty untracked source/script files detected"
    rm -f "${repo}/src/untracked_rogue.v"

    printf '#!/usr/bin/env bash\necho rogue\n' > "${repo}/scripts/untracked_rogue.sh"
    assert_check_fails "sabotage-1c-untracked-script" "${repo}" "dirty untracked source/script files detected"
    rm -f "${repo}/scripts/untracked_rogue.sh"

    printf 'const rogue = 1;\n' > "${repo}/web/admin/js/untracked_rogue.js"
    assert_check_fails "sabotage-1d-untracked-nested-admin-js" "${repo}" "dirty untracked source/script files detected"
    rm -f "${repo}/web/admin/js/untracked_rogue.js"

    printf 'all:\n\t@true\n' > "${repo}/GNUmakefile"
    assert_check_fails "sabotage-1e-untracked-gnumakefile" "${repo}" "GNUmakefile"
    rm -f "${repo}/GNUmakefile"

    printf 'fn root_rogue() {}\n' > "${repo}/rogue.v"
    assert_check_fails "sabotage-1f-untracked-root-v" "${repo}" "rogue.v"
    rm -f "${repo}/rogue.v"

    printf 'const x = 1;\n' > "${repo}/web/admin/js/space file.js"
    assert_check_fails "sabotage-1g-untracked-space-name" "${repo}" "web/admin/js/space file.js"
    rm -f "${repo}/web/admin/js/space file.js"

    # Positive + sabotage: explicit .reviews/*.{json,txt,md,jsonl} skip holds without .gitignore,
    # while .reviews/evil.sh and unignored .v3cache/cov_wrap/evil.sh MUST still block.
    local unignored_repo="${base_tmp}/unignored_reviews_repo"
    cp -r "${repo}" "${unignored_repo}"
    : > "${unignored_repo}/.gitignore"
    git -C "${unignored_repo}" add .gitignore
    git -C "${unignored_repo}" commit -q -m "selftest: clear .gitignore"
    out="$(bash "${self_bin}" --repo "${unignored_repo}" 2>&1)" \
        || { echo "SELF-TEST FAIL [positive-explicit-skip-unignored-reviews]: expected GREEN, got: ${out}" >&2; return 1; }
    [[ "${out}" == *"VERDICT: GREEN (risk_blockers=0)"* ]] \
        || { echo "SELF-TEST FAIL [positive-explicit-skip-unignored-reviews]: missing GREEN verdict: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-explicit-skip-unignored-reviews]: explicit flat .reviews skip kept GREEN"
    printf '#!/usr/bin/env bash\nexit 0\n' > "${unignored_repo}/.reviews/evil.sh"
    assert_check_fails "sabotage-1h-untracked-reviews-evil-sh" "${unignored_repo}" ".reviews/evil.sh"
    rm -f "${unignored_repo}/.reviews/evil.sh"
    mkdir -p "${unignored_repo}/.v3cache/cov_wrap"
    printf '#!/usr/bin/env bash\nexit 0\n' > "${unignored_repo}/.v3cache/cov_wrap/evil.sh"
    assert_check_fails "sabotage-1i-unignored-v3cache-evil-sh" "${unignored_repo}" ".v3cache/cov_wrap/evil.sh"
    rm -rf "${unignored_repo}/.v3cache"

    # Sabotage 1: dirty tracked file.
    printf 'fn main() { /* dirty */ }\n' > "${repo}/src/main.v"
    assert_check_fails "sabotage-1-dirty-tracked" "${repo}" "dirty tracked git files"
    git -C "${repo}" checkout -q -- src/main.v

    # Sabotage 2: missing/stale verify receipt.
    rm -f "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-2a-missing-verify-receipt" "${repo}" "missing verify receipt"
    write_valid_verify_receipt "${repo}" "0000000000000000000000000000000000000000000000000000000000000000" "GREEN"
    assert_check_fails "sabotage-2b-stale-verify-receipt" "${repo}" "verify receipt source_tree_sha256 mismatch"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"

    # Sabotage 2c-2f: missing/stale/wrong-hash/skip-count-1 executed live e2e receipt must fail closed in post-swap.
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    rm -f "${repo}/.reviews/latest_e2e_receipt.json"
    assert_check_fails "sabotage-2c-missing-e2e-receipt" "${repo}" "missing bound e2e receipt"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN" "$(( $(date +%s) - MAX_AGE_SEC - 10 ))"
    assert_check_fails "sabotage-2d-stale-e2e-receipt" "${repo}" "e2e receipt expired"
    write_valid_e2e_receipt "${repo}" "0000000000000000000000000000000000000000000000000000000000000000" "GREEN"
    assert_check_fails "sabotage-2e-wrong-hash-e2e-receipt" "${repo}" "e2e receipt source_tree_sha256 mismatch"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.skip_count = 1' "${repo}/.reviews/latest_e2e_receipt.json" > "${repo}/.reviews/e2e.tmp"
    mv -f "${repo}/.reviews/e2e.tmp" "${repo}/.reviews/latest_e2e_receipt.json"
    assert_check_fails "sabotage-2f-skip-e2e-receipt" "${repo}" "e2e receipt skip_count must be 0"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"

    # Sabotage 3: missing/non-zero-findings review receipt.
    rm -f "${repo}/.reviews/latest_review_receipt.json"
    assert_check_fails "sabotage-3a-missing-review-receipt" "${repo}" "missing review receipt"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    jq '.findings_count = 2' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/rr.tmp"
    mv -f "${repo}/.reviews/rr.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_check_fails "sabotage-3b-nonzero-findings" "${repo}" "review_receipt_gate.sh --verify failed"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null

    # Sabotage 4: stale rejected quick-op in web/admin.js.
    # The fixture is committed first so the reviewed tree is clean when stamped
    # (stamp now refuses dirty trees); the stale quick-op must still block.
    printf 'const ops = ["tone.shadows_highlights", "fx.unsharp_mask", "sel.cutout"];\n' > "${repo}/web/admin.js"
    git -C "${repo}" add web/admin.js
    git -C "${repo}" commit -q -m "selftest: stale quick-op fixture"
    tree_hash="$(bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    assert_check_fails "sabotage-4-stale-quick-op" "${repo}" "rejected stale quick-op"
    printf 'const ops = ["tone.exposure"];\n' > "${repo}/web/admin.js"
    git -C "${repo}" add web/admin.js
    git -C "${repo}" commit -q -m "selftest: restore admin.js"
    tree_hash="$(bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null

    # Sabotage 4b: stale rejected quick-op in nested web/admin/**/*.js.
    printf 'const nestedOps = ["tone.shadows_highlights"];\n' > "${repo}/web/admin/js/studio/edit/layers.js"
    git -C "${repo}" add web/admin/js/studio/edit/layers.js
    git -C "${repo}" commit -q -m "selftest: stale quick-op in nested admin js"
    tree_hash="$(bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    assert_check_fails "sabotage-4b-stale-quick-op-nested-admin-js" "${repo}" "rejected stale quick-op 'tone.shadows_highlights' present in web/admin/js/studio/edit/layers.js"
    printf 'const nestedOps = ["fx.unsharp_mask", "sel.cutout"];' > "${repo}/web/admin/js/studio/edit/extra.mjs"
    git -C "${repo}" add web/admin/js/studio/edit/extra.mjs
    git -C "${repo}" commit -q -m "selftest: stale quick-ops without trailing newline in mjs"
    tree_hash="$(bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    assert_check_fails "sabotage-4c-stale-quick-op-nested-mjs-no-nl" "${repo}" "rejected stale quick-op 'fx.unsharp_mask' present in web/admin/js/studio/edit/extra.mjs"
    assert_check_fails "sabotage-4d-stale-quick-op-sel-cutout-mjs" "${repo}" "rejected stale quick-op 'sel.cutout' present in web/admin/js/studio/edit/extra.mjs"
    git -C "${repo}" rm -q web/admin/js/studio/edit/extra.mjs
    ln -s "layers.js" "${repo}/web/admin/js/link.js"
    assert_check_fails "sabotage-4e-symlink-web-admin-js" "${repo}" "symlink not allowed under web/admin: web/admin/js/link.js"
    rm -f "${repo}/web/admin/js/link.js"
    printf 'const nestedOps = ["tone.exposure"];\n' > "${repo}/web/admin/js/studio/edit/layers.js"
    git -C "${repo}" add web/admin/js/studio/edit/layers.js
    git -C "${repo}" commit -q -m "selftest: restore nested admin js"
    tree_hash="$(bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_valid_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null

    # Sabotage 5: non-GREEN verify receipt.
    write_valid_verify_receipt "${repo}" "${tree_hash}" "RED"
    assert_check_fails "sabotage-5-non-green-verify" "${repo}" "verify receipt verdict is 'RED'"

    # Sabotage 6: verify receipt compliance_ok=false / missing.
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.compliance_ok = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-6a-compliance-false" "${repo}" "verify receipt compliance_ok must be true"
    jq 'del(.compliance_ok)' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-6b-compliance-missing" "${repo}" "verify receipt compliance_ok must be true"

    # Sabotage 7: verify receipt tests_ok=false / missing.
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.tests_ok = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-7a-tests-false" "${repo}" "verify receipt tests_ok must be true"
    jq 'del(.tests_ok)' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-7b-tests-missing" "${repo}" "verify receipt tests_ok must be true"

    # Sabotage 8: verify receipt timestamp_epoch missing, future, and expired.
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq 'del(.timestamp_epoch)' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-8a-timestamp-missing" "${repo}" "verify receipt missing/invalid timestamp_epoch"
    local now_ts=""
    now_ts="$(date +%s)"
    jq --argjson ts "$((now_ts + 300))" '.timestamp_epoch = $ts' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-8b-timestamp-future" "${repo}" "verify receipt timestamp is in the future"
    jq --argjson ts "$((now_ts - MAX_AGE_SEC - 10))" '.timestamp_epoch = $ts' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_check_fails "sabotage-8c-timestamp-expired" "${repo}" "verify receipt expired"

    # Sabotage 9: --allow-dirty rejected outside --self-test mode.
    local ad_out="" ad_rc=0
    set +e
    ad_out="$(bash "${self_bin}" --repo "${repo}" --allow-dirty 2>&1)"
    ad_rc=$?
    set -e
    if [[ "${ad_rc}" -eq 0 ]] || [[ "${ad_out}" != *"restricted strictly to --self-test"* ]]; then
        echo "SELF-TEST FAIL [sabotage-9-allow-dirty-outside-selftest]: expected refusal (rc=${ad_rc}): ${ad_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-9-allow-dirty-outside-selftest]: rejected RED"

    # Sabotage 10 + positive pre-swap: pre-swap passes without latest_e2e_receipt.json,
    # while post-swap (default) strictly rejects it, and pre-swap rejects build_rc!=0 / mode!=required / cuda_proofs=false.
    rm -f "${repo}/.reviews/latest_e2e_receipt.json"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/release_integrity/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 0 --phase pre-swap --all-domains >/dev/null
    out="$(bash "${self_bin}" --repo "${repo}" --phase pre-swap 2>&1)" \
        || { echo "SELF-TEST FAIL [positive-pre-swap-no-e2e]: expected GREEN, got: ${out}" >&2; return 1; }
    [[ "${out}" == *"VERDICT: GREEN (risk_blockers=0)"* ]] \
        || { echo "SELF-TEST FAIL [positive-pre-swap-no-e2e]: missing GREEN verdict: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-pre-swap-no-e2e]: VERDICT: GREEN (risk_blockers=0)"
    assert_check_fails "sabotage-10a-post-swap-rejects-pre-swap" "${repo}" "receipt phase is 'pre-swap'"
    jq '.build_rc = 1' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    set +e
    ad_out="$(bash "${self_bin}" --repo "${repo}" --phase pre-swap 2>&1)"
    ad_rc=$?
    set -e
    if [[ "${ad_rc}" -eq 0 ]] || [[ "${ad_out}" != *"verify receipt build_rc must be integer 0"* ]]; then
        echo "SELF-TEST FAIL [sabotage-10b-pre-swap-build-rc-1]: expected RED (rc=${ad_rc}): ${ad_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-10b-pre-swap-build-rc-1]: rejected RED"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.mode = "changed" | .cuda_proofs = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    set +e
    ad_out="$(bash "${self_bin}" --repo "${repo}" --phase pre-swap 2>&1)"
    ad_rc=$?
    set -e
    if [[ "${ad_rc}" -eq 0 ]] || [[ "${ad_out}" != *"expected required"* ]] || [[ "${ad_out}" != *"cuda_proofs must be true"* ]]; then
        echo "SELF-TEST FAIL [sabotage-10c-pre-swap-mode-cuda-proofs]: expected RED (rc=${ad_rc}): ${ad_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-10c-pre-swap-mode-cuda-proofs]: rejected RED"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.findings_count = 1' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/rr.tmp"
    mv -f "${repo}/.reviews/rr.tmp" "${repo}/.reviews/latest_review_receipt.json"
    set +e
    ad_out="$(bash "${self_bin}" --repo "${repo}" --phase pre-swap 2>&1)"
    ad_rc=$?
    set -e
    if [[ "${ad_rc}" -eq 0 ]] || [[ "${ad_out}" != *"findings_count must be integer 0"* ]]; then
        echo "SELF-TEST FAIL [sabotage-10e-pre-swap-findings-nonzero]: expected RED (rc=${ad_rc}): ${ad_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-10e-pre-swap-findings-nonzero]: rejected RED"
    set +e
    ad_out="$(bash "${self_bin}" --repo "${repo}" --phase bogus 2>&1)"
    ad_rc=$?
    set -e
    if [[ "${ad_rc}" -ne 2 ]] || [[ "${ad_out}" != *"--phase requires pre-swap or post-swap"* ]]; then
        echo "SELF-TEST FAIL [sabotage-10d-invalid-phase]: expected rc=2 (rc=${ad_rc}): ${ad_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-10d-invalid-phase]: rejected RED"

    echo "SELF-TEST VERDICT: GREEN (5 positives + 41 sabotage RED proofs passed)"
}

case "${ACTION}" in
    check) cmd_check "${REPO_ROOT}" "${ALLOW_DIRTY}" "${PHASE}" ;;
    self_test) run_self_test ;;
    *)
        echo "FATAL: invalid action: ${ACTION}" >&2
        exit 2
        ;;
esac
