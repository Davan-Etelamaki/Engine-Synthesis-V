#!/usr/bin/env bash
# review_receipt_gate.sh — SHA256 source-tree binding review attestation gate
# binding source tree SHA256 to zero-finding review and passing local CUDA GPU test.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ACTION=""
REVIEWER=""
FINDINGS=""
CUDA_PASS=""
LIVE_BEHAVIORAL_PASS=""
PHASE="post-swap"
DOMAINS_CSV=""
ALL_DOMAINS=0
MAX_AGE_SEC=7200
CHECKLIST_REL=".agents/rules/orchestrator-review.md"
CANONICAL_DOMAINS=(
    "1_diff_hygiene"
    "2_cuda_memory"
    "3_llm_quant_loaders"
    "4_scheduler_kv_spec"
    "5_http_sse_security"
    "6_tokenizer_multimodal"
    "7_diffusion_ui"
    "8_release_protocol"
)
MANDATORY_DOMAINS=("1_diff_hygiene" "8_release_protocol")
RR_TMP_DIRS=()
RR_TMP_FILES=()

cleanup_exit() {
    local rc=$? d f
    for f in "${RR_TMP_FILES[@]}"; do
        if [[ -n "${f}" && -f "${f}" ]]; then
            rm -f "${f}"
        fi
    done
    for d in "${RR_TMP_DIRS[@]}"; do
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
        "  review_receipt_gate.sh --hash --repo <path>" \
        "  review_receipt_gate.sh --stamp --repo <path> --reviewer <id> --findings <N> --cuda-pass <0|1> --live-behavioral-pass <0|1> [--phase <pre-swap|post-swap>] (--domains <csv> | --all-domains)" \
        "  review_receipt_gate.sh --verify --repo <path> [--phase <pre-swap|post-swap>] [--max-age-sec 7200]" \
        "  review_receipt_gate.sh --self-test"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hash)
            ACTION="hash"
            shift
            ;;
        --stamp)
            ACTION="stamp"
            shift
            ;;
        --verify)
            ACTION="verify"
            shift
            ;;
        --self-test)
            ACTION="self_test"
            shift
            ;;
        --repo)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --reviewer)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --reviewer requires a non-empty id" >&2; exit 2; }
            REVIEWER="$2"
            shift 2 ;;
        --findings)
            [[ $# -ge 2 && "${2}" =~ ^[0-9]+$ ]] || { echo "FATAL: --findings requires a non-negative integer" >&2; exit 2; }
            FINDINGS="$2"
            shift 2 ;;
        --cuda-pass)
            [[ $# -ge 2 && ( "${2}" == "0" || "${2}" == "1" ) ]] || { echo "FATAL: --cuda-pass requires 0 or 1" >&2; exit 2; }
            CUDA_PASS="$2"
            shift 2 ;;
        --live-behavioral-pass)
            [[ $# -ge 2 && ( "${2}" == "0" || "${2}" == "1" ) ]] || { echo "FATAL: --live-behavioral-pass requires 0 or 1" >&2; exit 2; }
            LIVE_BEHAVIORAL_PASS="$2"
            shift 2 ;;
        --phase)
            [[ $# -ge 2 && ( "${2}" == "pre-swap" || "${2}" == "post-swap" ) ]] || { echo "FATAL: --phase requires pre-swap or post-swap" >&2; exit 2; }
            PHASE="$2"
            shift 2 ;;
        --domains)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --domains requires a non-empty comma-separated list" >&2; exit 2; }
            DOMAINS_CSV="$2"
            shift 2 ;;
        --all-domains)
            ALL_DOMAINS=1
            shift
            ;;
        --max-age-sec)
            if [[ $# -lt 2 || ! "${2}" =~ ^[1-9][0-9]*$ ]] || (( ${#2} > 4 || 10#${2} > 7200 )); then
                echo "FATAL: --max-age-sec requires an integer in 1..7200" >&2
                exit 2
            fi
            MAX_AGE_SEC="$2"
            shift 2 ;;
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

_rr_files=()

collect_repo_files() {
    local dir="$1" prefix="$2" mode="$3"
    local -a entries=()
    local entry="" base="" include=0
    if [[ -L "${dir}" ]]; then
        echo "FAIL [review_receipt] symlink directory not allowed: ${prefix%/}" >&2
        return 1
    fi
    [[ -d "${dir}" ]] || return 0
    if [[ ! -r "${dir}" || ! -x "${dir}" ]]; then
        echo "FAIL [review_receipt] unreadable or non-traversable directory: ${prefix%/}" >&2
        return 1
    fi
    entries=("${dir}"/*)
    for entry in "${entries[@]}"; do
        base="${entry##*/}"
        if [[ -L "${entry}" ]]; then
            echo "FAIL [review_receipt] symlink not allowed: ${prefix}${base}" >&2
            return 1
        fi
        if [[ -d "${entry}" ]]; then
            [[ "${base}" == ".git" ]] && continue
            [[ "${mode}" == "css_top" ]] && continue
            collect_repo_files "${entry}" "${prefix}${base}/" "${mode}" || return 1
            continue
        fi
        [[ -f "${entry}" ]] || continue
        [[ "${base}" == ".git" ]] && continue
        include=0
        case "${mode}" in
            vch)
                [[ "${base}" == *.v || "${base}" == *.c || "${base}" == *.h ]] && include=1
                ;;
            css_top)
                [[ "${base}" == *.css ]] && include=1
                ;;
            scripts_all)
                [[ "${base}" != *.tmp && "${base}" != *.log && "${base}" != *.pyc ]] && include=1
                ;;
            all_non_git)
                include=1
                ;;
            docs_all)
                [[ "${base}" != *.tmp && "${base}" != *.log ]] && include=1
                ;;
            kernels_cuda)
                [[ "${base}" == *.cu || "${base}" == *.cuh || "${base}" == *.cpp || "${base}" == *.hpp || "${base}" == *.c || "${base}" == *.h ]] && include=1
                ;;
            kernels_include)
                [[ "${base}" == *.h || "${base}" == *.cuh ]] && include=1
                ;;
            kernels_c)
                [[ "${base}" == *.c ]] && include=1
                ;;
            tests_all)
                case "${base}" in
                    *.cu|*.cuh|*.v|*.c|*.h|*.sh|*.json) include=1 ;;
                esac
                ;;
        esac
        if [[ "${include}" -eq 1 ]]; then
            _rr_files+=("${prefix}${base}")
        fi
    done
}

sort_unique_c() {
    local -n _arr_ref="$1"
    local _n="${#_arr_ref[@]}" _i=0 _j=0 _gap=1 _tmp="" _prev_idx=0
    local LC_ALL=C
    if (( _n < 2 )); then
        if (( _n == 0 )); then
            _arr_ref=()
        fi
        return 0
    fi
    local -a _a=("${_arr_ref[@]}")
    while (( _gap < _n )); do
        _gap=$((_gap * 2))
    done
    while (( _gap > 1 )); do
        _gap=$((_gap / 2))
        for (( _i = _gap; _i < _n; _i++ )); do
            _tmp="${_a[_i]}"
            _j=${_i}
            while (( _j >= _gap )); do
                _prev_idx=$((_j - _gap))
                [[ "${_tmp}" < "${_a[_prev_idx]}" ]] || break
                _a[_j]="${_a[_prev_idx]}"
                _j=${_prev_idx}
            done
            _a[_j]="${_tmp}"
        done
    done
    local -a _uniq=()
    local _have=0
    _prev=""
    for (( _i = 0; _i < _n; _i++ )); do
        if (( _have == 0 )) || [[ "${_a[_i]}" != "${_prev}" ]]; then
            _uniq+=("${_a[_i]}")
            _prev="${_a[_i]}"
            _have=1
        fi
    done
    _arr_ref=("${_uniq[@]}")
}

sha256_file_hex() {
    local file="$1" out=""
    out="$(sha256sum -- "${file}")" || return 1
    printf '%s\n' "${out%% *}"
}

compute_source_tree_hash() {
    local repo="$1" tmp_dir="" list_file="" tree_hash=""
    [[ -d "${repo}" ]] || { echo "FAIL [review_receipt] repo directory not found: ${repo}" >&2; return 1; }
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/rr_hash.XXXXXX")"
    RR_TMP_DIRS+=("${tmp_dir}")
    list_file="${tmp_dir}/files.list"
    local old_nullglob=0 old_dotglob=0
    if shopt -q nullglob; then old_nullglob=1; fi
    if shopt -q dotglob; then old_dotglob=1; fi
    shopt -s nullglob dotglob
    _rr_files=()
    collect_repo_files "${repo}/src" "src/" "vch" || return 1
    [[ -f "${repo}/web/admin.html" ]] && _rr_files+=("web/admin.html")
    [[ -f "${repo}/web/admin.js" ]] && _rr_files+=("web/admin.js")
    collect_repo_files "${repo}/web" "web/" "css_top" || return 1
    collect_repo_files "${repo}/web/admin" "web/admin/" "all_non_git" || return 1
    collect_repo_files "${repo}/tools" "tools/" "vch" || return 1
    collect_repo_files "${repo}/scripts" "scripts/" "scripts_all" || return 1
    collect_repo_files "${repo}/docs" "docs/" "docs_all" || return 1
    collect_repo_files "${repo}/.agents/rules" ".agents/rules/" "docs_all" || return 1
    if [[ -L "${repo}/.agents/hooks.json" ]]; then
        echo "FAIL [review_receipt] symlink not allowed: .agents/hooks.json" >&2
        return 1
    fi
    [[ -f "${repo}/.agents/hooks.json" ]] && _rr_files+=(".agents/hooks.json")
    collect_repo_files "${repo}/.githooks" ".githooks/" "all_non_git" || return 1
    if [[ -L "${repo}/AGENTS.md" ]]; then
        echo "FAIL [review_receipt] symlink not allowed: AGENTS.md" >&2
        return 1
    fi
    [[ -f "${repo}/AGENTS.md" ]] && _rr_files+=("AGENTS.md")
    collect_repo_files "${repo}/kernels/cuda" "kernels/cuda/" "kernels_cuda" || return 1
    collect_repo_files "${repo}/kernels/include" "kernels/include/" "kernels_include" || return 1
    collect_repo_files "${repo}/kernels" "kernels/" "kernels_c" || return 1
    collect_repo_files "${repo}/tests" "tests/" "tests_all" || return 1
    if [[ -L "${repo}/Makefile" ]]; then
        echo "FAIL [review_receipt] symlink not allowed: Makefile" >&2
        return 1
    fi
    if [[ -f "${repo}/Makefile" ]]; then
        _rr_files+=("Makefile")
    fi
    if [[ -L "${repo}/v.mod" ]]; then
        echo "FAIL [review_receipt] symlink not allowed: v.mod" >&2
        return 1
    fi
    if [[ -f "${repo}/v.mod" ]]; then
        _rr_files+=("v.mod")
    fi
    if [[ "${old_nullglob}" -eq 0 ]]; then shopt -u nullglob; fi
    if [[ "${old_dotglob}" -eq 0 ]]; then shopt -u dotglob; fi
    local -a files=("${_rr_files[@]}")
    sort_unique_c files
    [[ "${#files[@]}" -gt 0 ]] || { echo "FAIL [review_receipt] no hashable source files found in ${repo}" >&2; return 1; }
    printf '%s\n' "${files[@]}" > "${list_file}"
    local -a hashes=() entries=()
    local chunk_size=200 idx=0 raw="" line="" h=""
    while (( idx < ${#files[@]} )); do
        local -a chunk=("${files[@]:idx:chunk_size}")
        raw="$(cd "${repo}" && sha256sum -- "${chunk[@]}")"
        while IFS= read -r line; do
            h="${line:0:64}"
            hashes+=("${h}")
        done <<< "${raw}"
        idx=$((idx + chunk_size))
    done
    [[ "${#hashes[@]}" -eq "${#files[@]}" ]] || { echo "FAIL [review_receipt] sha256sum output count mismatch in ${repo}" >&2; return 1; }
    for (( idx = 0; idx < ${#files[@]}; idx++ )); do
        entries+=("${files[idx]} ${hashes[idx]}")
    done
    sort_unique_c entries
    tree_hash="$(printf '%s\n' "${entries[@]}" | sha256sum)"
    tree_hash="${tree_hash%% *}"
    rm -rf "${tmp_dir}"
    [[ "${tree_hash}" =~ ^[0-9a-f]{64}$ ]] || { echo "FAIL [review_receipt] invalid computed hash: '${tree_hash}'" >&2; return 1; }
    printf '%s\n' "${tree_hash}"
}

compute_checklist_hash() {
    local repo="$1" checklist_path="$1/${CHECKLIST_REL}" checklist_hash=""
    if [[ ! -s "${checklist_path}" ]]; then
        echo "FAIL [review_receipt] missing or empty checklist: ${checklist_path}" >&2
        return 1
    fi
    checklist_hash="$(sha256_file_hex "${checklist_path}")"
    if [[ ! "${checklist_hash}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [review_receipt] invalid checklist sha256: '${checklist_hash}'" >&2
        return 1
    fi
    printf '%s\n' "${checklist_hash}"
}

is_canonical_domain() {
    local candidate="$1" d=""
    for d in "${CANONICAL_DOMAINS[@]}"; do
        if [[ "${d}" == "${candidate}" ]]; then
            return 0
        fi
    done
    return 1
}

resolve_domains_json() {
    local domains_csv="$1" all_domains="$2"
    if [[ "${all_domains}" -eq 1 && -n "${domains_csv}" ]]; then
        echo "FATAL: specify either --domains <csv> or --all-domains, not both" >&2
        return 2
    fi
    if [[ "${all_domains}" -eq 0 && -z "${domains_csv}" ]]; then
        echo "FATAL: --stamp requires --domains <csv> or --all-domains" >&2
        return 2
    fi
    if [[ "${all_domains}" -eq 1 ]]; then
        printf '%s\n' "${CANONICAL_DOMAINS[@]}" | jq -R . | jq -cs 'sort | unique'
        return 0
    fi
    local raw_tokens=() clean_tokens=() tok="" mand="" found=0
    IFS=',' read -r -a raw_tokens <<< "${domains_csv}"
    for tok in "${raw_tokens[@]}"; do
        tok="${tok#"${tok%%[![:space:]]*}"}"
        tok="${tok%"${tok##*[![:space:]]}"}"
        if [[ -z "${tok}" ]]; then
            echo "FATAL: empty entry in --domains '${domains_csv}'" >&2
            return 2
        fi
        if ! is_canonical_domain "${tok}"; then
            echo "FATAL: unknown review domain '${tok}' (allowed: ${CANONICAL_DOMAINS[*]})" >&2
            return 2
        fi
        clean_tokens+=("${tok}")
    done
    for mand in "${MANDATORY_DOMAINS[@]}"; do
        found=0
        for tok in "${clean_tokens[@]}"; do
            if [[ "${tok}" == "${mand}" ]]; then
                found=1
                break
            fi
        done
        if [[ "${found}" -eq 0 ]]; then
            echo "FATAL: --domains must include mandatory domain '${mand}'" >&2
            return 2
        fi
    done
    printf '%s\n' "${clean_tokens[@]}" | jq -R . | jq -cs 'sort | unique'
}

is_json_exact_zero() {
    local file="$1" field="$2" compact=""
    jq -e --arg f "${field}" '(.[$f] | type == "number") and (.[$f] | floor == .) and (.[$f] == 0)' >/dev/null 2>&1 < "${file}" || return 1
    compact="$(tr -d '\r\n\t ' < "${file}")" || return 1
    if [[ "${compact}" =~ \"${field}\":(-0|0([.eE])) ]]; then
        return 1
    fi
    return 0
}

verify_bound_verify_receipt() {
    local repo="$1" max_age_sec="$2" expected_tree_hash="$3"
    local verify_path="${repo}/.reviews/latest_verify_receipt.json"
    local vr_verdict="" vr_hash="" vr_ts="" now_epoch="" vr_age=0 vr_sha=""
    if [[ ! -f "${verify_path}" ]]; then
        echo "FAIL [review_receipt] missing bound verify receipt: ${verify_path}" >&2
        return 1
    fi
    jq -e 'type == "object"' >/dev/null 2>&1 < "${verify_path}" \
        || { echo "FAIL [review_receipt] invalid JSON in verify receipt: ${verify_path}" >&2; return 1; }
    vr_verdict="$(jq -r 'if (.verdict | type == "string") then .verdict else "" end' "${verify_path}")"
    if [[ "${vr_verdict}" != "GREEN" ]]; then
        echo "FAIL [review_receipt] verify receipt verdict is '${vr_verdict}' (expected GREEN)" >&2
        return 1
    fi
    if ! jq -e '.compliance_ok == true' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt compliance_ok must be true" >&2
        return 1
    fi
    if ! jq -e '.tests_ok == true' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt tests_ok must be true" >&2
        return 1
    fi
    local vr_mode=""
    vr_mode="$(jq -r 'if (.mode | type == "string") then .mode else "" end' "${verify_path}")"
    if [[ "${vr_mode}" != "required" ]]; then
        echo "FAIL [review_receipt] verify receipt mode is '${vr_mode}' (expected required)" >&2
        return 1
    fi
    if ! jq -e '.include_cuda == true' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt include_cuda must be true" >&2
        return 1
    fi
    if ! jq -e '.cuda_proofs == true' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt cuda_proofs must be true" >&2
        return 1
    fi
    if ! is_json_exact_zero "${verify_path}" "build_rc"; then
        echo "FAIL [review_receipt] verify receipt build_rc must be integer 0" >&2
        return 1
    fi
    if ! jq -e '.full_coverage_ok == true' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt full_coverage_ok must be true" >&2
        return 1
    fi
    if ! jq -e '.kernel_spills_ok == true' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt kernel_spills_ok must be true" >&2
        return 1
    fi
    if ! jq -e '(.test_count | type == "number") and (.test_count | floor == .) and (.test_count > 0)' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt test_count must be an integer > 0" >&2
        return 1
    fi
    if ! jq -e '(.gpu_test_count | type == "number") and (.gpu_test_count | floor == .) and (.gpu_test_count > 0)' >/dev/null 2>&1 < "${verify_path}"; then
        echo "FAIL [review_receipt] verify receipt gpu_test_count must be an integer > 0" >&2
        return 1
    fi
    local cov_field="" cov_sha="" cov_art="" cov_live_sha=""
    for cov_field in cpu_line_coverage_ok v_cuda_symbol_coverage_ok full_coverage_gate_ok full_coverage_ok; do
        if ! jq -e --arg f "${cov_field}" '.[$f] == true' >/dev/null 2>&1 < "${verify_path}"; then
            echo "FAIL [review_receipt] verify receipt ${cov_field} must be true" >&2
            return 1
        fi
    done
    for cov_art in "cpu_line_coverage_report_sha256:latest_cpu_line_coverage_report.txt" "v_cuda_symbol_coverage_report_sha256:latest_v_cuda_symbol_coverage_report.txt" "full_coverage_gate_report_sha256:latest_full_coverage_gate_report.txt"; do
        cov_field="${cov_art%%:*}"
        cov_art="${cov_art#*:}"
        cov_sha="$(jq -r --arg f "${cov_field}" 'if (.[$f] | type == "string") then .[$f] else "" end' "${verify_path}")"
        if [[ ! "${cov_sha}" =~ ^[0-9a-f]{64}$ ]]; then
            echo "FAIL [review_receipt] verify receipt missing/invalid ${cov_field}" >&2
            return 1
        fi
        if [[ ! -f "${repo}/.reviews/${cov_art}" ]]; then
            echo "FAIL [review_receipt] missing executed coverage artifact: .reviews/${cov_art}" >&2
            return 1
        fi
        cov_live_sha="$(sha256_file_hex "${repo}/.reviews/${cov_art}")"
        if [[ ! "${cov_live_sha}" =~ ^[0-9a-f]{64}$ ]]; then
            echo "FAIL [review_receipt] invalid coverage artifact sha256 for ${cov_art}: '${cov_live_sha}'" >&2
            return 1
        fi
        if [[ "${cov_sha}" != "${cov_live_sha}" ]]; then
            echo "FAIL [review_receipt] coverage artifact hash mismatch for ${cov_art} (receipt=${cov_sha:0:12}, live=${cov_live_sha:0:12})" >&2
            return 1
        fi
        if [[ ! -s "${repo}/.reviews/${cov_art}" ]]; then
            echo "FAIL [review_receipt] empty coverage artifact: .reviews/${cov_art}" >&2
            return 1
        fi
    done
    local spill_sha="" spill_live_sha=""
    spill_sha="$(jq -r 'if (.kernel_spills_report_sha256 | type == "string") then .kernel_spills_report_sha256 else "" end' "${verify_path}")"
    if [[ ! "${spill_sha}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [review_receipt] verify receipt missing/invalid kernel_spills_report_sha256" >&2
        return 1
    fi
    if [[ ! -f "${repo}/.reviews/latest_kernel_spills_report.txt" ]]; then
        echo "FAIL [review_receipt] missing executed kernel spills artifact: .reviews/latest_kernel_spills_report.txt" >&2
        return 1
    fi
    if [[ ! -s "${repo}/.reviews/latest_kernel_spills_report.txt" ]]; then
        echo "FAIL [review_receipt] empty kernel spills artifact: .reviews/latest_kernel_spills_report.txt" >&2
        return 1
    fi
    spill_live_sha="$(sha256_file_hex "${repo}/.reviews/latest_kernel_spills_report.txt")"
    if [[ ! "${spill_live_sha}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [review_receipt] invalid kernel spills artifact sha256: '${spill_live_sha}'" >&2
        return 1
    fi
    if [[ "${spill_sha}" != "${spill_live_sha}" ]]; then
        echo "FAIL [review_receipt] kernel spills artifact hash mismatch for latest_kernel_spills_report.txt (receipt=${spill_sha:0:12}, live=${spill_live_sha:0:12})" >&2
        return 1
    fi
    vr_hash="$(jq -r 'if (.source_tree_sha256 | type == "string") then .source_tree_sha256 else "" end' "${verify_path}")"
    if [[ ! "${vr_hash}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [review_receipt] verify receipt missing/invalid source_tree_sha256" >&2
        return 1
    fi
    if [[ "${vr_hash}" != "${expected_tree_hash}" ]]; then
        echo "FAIL [review_receipt] verify receipt source_tree_sha256 mismatch (verify=${vr_hash:0:12}, live=${expected_tree_hash:0:12})" >&2
        return 1
    fi
    vr_ts="$(jq -r 'if (.timestamp_epoch | type == "number" and floor == .) then (.timestamp_epoch | tostring) else "" end' "${verify_path}")"
    if [[ ! "${vr_ts}" =~ ^[0-9]+$ ]]; then
        echo "FAIL [review_receipt] verify receipt missing/invalid timestamp_epoch" >&2
        return 1
    fi
    now_epoch="$(date +%s)"
    if [[ "${vr_ts}" -gt $((now_epoch + 60)) ]]; then
        echo "FAIL [review_receipt] verify receipt timestamp is in the future (ts=${vr_ts}, now=${now_epoch})" >&2
        return 1
    fi
    vr_age=$((now_epoch - vr_ts))
    [[ "${vr_age}" -lt 0 ]] && vr_age=0
    if [[ "${vr_age}" -gt "${max_age_sec}" ]]; then
        echo "FAIL [review_receipt] verify receipt expired (age=${vr_age}s > max_age=${max_age_sec}s)" >&2
        return 1
    fi
    vr_sha="$(sha256_file_hex "${verify_path}")"
    [[ "${vr_sha}" =~ ^[0-9a-f]{64}$ ]] || { echo "FAIL [review_receipt] invalid verify receipt sha256: '${vr_sha}'" >&2; return 1; }
    printf '%s\n' "${vr_sha}"
}

verify_bound_e2e_receipt() {
    local repo="$1" max_age_sec="$2" expected_tree_hash="$3"
    local e2e_path="${repo}/.reviews/latest_e2e_receipt.json"
    local er_verdict="" er_hash="" er_ts="" now_epoch="" er_age=0 er_sha=""
    if [[ ! -f "${e2e_path}" ]]; then
        echo "FAIL [review_receipt] missing bound e2e receipt: ${e2e_path}" >&2
        return 1
    fi
    jq -e 'type == "object"' >/dev/null 2>&1 < "${e2e_path}" \
        || { echo "FAIL [review_receipt] invalid JSON in e2e receipt: ${e2e_path}" >&2; return 1; }
    er_verdict="$(jq -r 'if (.verdict | type == "string") then .verdict else "" end' "${e2e_path}")"
    if [[ "${er_verdict}" != "GREEN" ]]; then
        echo "FAIL [review_receipt] e2e receipt verdict is '${er_verdict}' (expected GREEN)" >&2
        return 1
    fi
    local er_script="" er_mode=""
    er_script="$(jq -r 'if (.script | type == "string") then .script else "" end' "${e2e_path}")"
    if [[ "${er_script}" != "scripts/e2e_verify.sh" ]]; then
        echo "FAIL [review_receipt] e2e receipt script is '${er_script}' (expected scripts/e2e_verify.sh)" >&2
        return 1
    fi
    er_mode="$(jq -r 'if (.mode | type == "string") then .mode else "" end' "${e2e_path}")"
    if [[ "${er_mode}" != "all" ]]; then
        echo "FAIL [review_receipt] e2e receipt mode is '${er_mode}' (expected all: full live e2e gate run)" >&2
        return 1
    fi
    if ! jq -e '(.pass_count | type == "number") and (.pass_count | floor == .) and (.pass_count > 0)' >/dev/null 2>&1 < "${e2e_path}"; then
        echo "FAIL [review_receipt] e2e receipt pass_count must be an integer > 0 (no executed gates)" >&2
        return 1
    fi
    if ! jq -e '(.fail_count | type == "number") and (.fail_count == 0)' >/dev/null 2>&1 < "${e2e_path}"; then
        echo "FAIL [review_receipt] e2e receipt fail_count must be 0" >&2
        return 1
    fi
    if ! jq -e '(.skip_count | type == "number") and (.skip_count == 0)' >/dev/null 2>&1 < "${e2e_path}"; then
        echo "FAIL [review_receipt] e2e receipt skip_count must be 0 (skips are not passing proof)" >&2
        return 1
    fi
    er_hash="$(jq -r 'if (.source_tree_sha256 | type == "string") then .source_tree_sha256 else "" end' "${e2e_path}")"
    if [[ ! "${er_hash}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [review_receipt] e2e receipt missing/invalid source_tree_sha256" >&2
        return 1
    fi
    if [[ "${er_hash}" != "${expected_tree_hash}" ]]; then
        echo "FAIL [review_receipt] e2e receipt source_tree_sha256 mismatch (e2e=${er_hash:0:12}, live=${expected_tree_hash:0:12})" >&2
        return 1
    fi
    er_ts="$(jq -r 'if (.timestamp_unix | type == "number" and floor == .) then (.timestamp_unix | tostring) else "" end' "${e2e_path}")"
    if [[ ! "${er_ts}" =~ ^[0-9]+$ ]]; then
        echo "FAIL [review_receipt] e2e receipt missing/invalid timestamp_unix" >&2
        return 1
    fi
    now_epoch="$(date +%s)"
    if [[ "${er_ts}" -gt $((now_epoch + 60)) ]]; then
        echo "FAIL [review_receipt] e2e receipt timestamp is in the future (ts=${er_ts}, now=${now_epoch})" >&2
        return 1
    fi
    er_age=$((now_epoch - er_ts))
    [[ "${er_age}" -lt 0 ]] && er_age=0
    if [[ "${er_age}" -gt "${max_age_sec}" ]]; then
        echo "FAIL [review_receipt] e2e receipt expired (age=${er_age}s > max_age=${max_age_sec}s)" >&2
        return 1
    fi
    er_sha="$(sha256_file_hex "${e2e_path}")"
    [[ "${er_sha}" =~ ^[0-9a-f]{64}$ ]] || { echo "FAIL [review_receipt] invalid e2e receipt sha256: '${er_sha}'" >&2; return 1; }
    printf '%s\n' "${er_sha}"
}

cmd_stamp() {
    local repo="$1" reviewer="$2" findings="$3" cuda_pass="$4" domains_csv="$5" all_domains="$6" live_pass="$7" phase="${8:-post-swap}"
    [[ -n "${reviewer}" ]] || { echo "FATAL: --stamp requires --reviewer <id>" >&2; return 2; }
    [[ -n "${findings}" ]] || { echo "FATAL: --stamp requires --findings <N>" >&2; return 2; }
    [[ -n "${cuda_pass}" ]] || { echo "FATAL: --stamp requires --cuda-pass <0|1>" >&2; return 2; }
    [[ -n "${live_pass}" ]] || { echo "FATAL: --stamp requires --live-behavioral-pass <0|1>" >&2; return 2; }
    [[ "${phase}" == "pre-swap" || "${phase}" == "post-swap" ]] || { echo "FATAL: --phase requires pre-swap or post-swap" >&2; return 2; }
    [[ "${findings}" -eq 0 ]] || { echo "FAIL [review_receipt] refusing findings_count=${findings} (must be 0)" >&2; return 1; }
    [[ "${cuda_pass}" -eq 1 ]] || { echo "FAIL [review_receipt] refusing cuda-pass=${cuda_pass} (must be 1)" >&2; return 1; }
    if [[ "${phase}" == "pre-swap" ]]; then
        [[ "${live_pass}" -eq 0 ]] || { echo "FAIL [review_receipt] refusing live-behavioral-pass=${live_pass} in --phase pre-swap (run e2e_verify.sh --all after swap and stamp with --phase post-swap)" >&2; return 1; }
    else
        [[ "${live_pass}" -eq 1 ]] || { echo "FAIL [review_receipt] refusing live-behavioral-pass=${live_pass} (must be 1)" >&2; return 1; }
    fi
    if [[ -d "${repo}/.git" || -f "${repo}/.git" ]]; then
        local git_status=""
        if ! git_status="$(git -C "${repo}" status --porcelain)"; then
            echo "FAIL [review_receipt] git status failed in ${repo}" >&2
            return 1
        fi
        if [[ -n "${git_status}" ]]; then
            echo "FAIL [review_receipt] refusing to stamp dirty git working tree (commit or clean first)" >&2
            local git_line=""
            while IFS= read -r git_line; do
                printf '  %s\n' "${git_line}" >&2
            done <<< "${git_status}"
            return 1
        fi
    fi
    local domains_json="" checklist_hash="" domain_count=0 verify_receipt_sha="" e2e_receipt_sha=""
    domains_json="$(resolve_domains_json "${domains_csv}" "${all_domains}")"
    checklist_hash="$(compute_checklist_hash "${repo}")"
    domain_count="$(jq -r 'length' <<< "${domains_json}")"
    local tree_hash="" now_epoch="" now_utc="" receipt_dir="${repo}/.reviews"
    local receipt_path="${receipt_dir}/latest_review_receipt.json" tmp_path="${receipt_dir}/latest_review_receipt.json.tmp.$$"
    RR_TMP_FILES+=("${tmp_path}")
    tree_hash="$(compute_source_tree_hash "${repo}")"
    verify_receipt_sha="$(verify_bound_verify_receipt "${repo}" "${MAX_AGE_SEC}" "${tree_hash}")"
    local cuda_gpu_test_pass_json="false"
    if jq -e '.include_cuda == true and .cuda_proofs == true and .tests_ok == true and (.build_rc == 0) and (.gpu_test_count | type == "number") and (.gpu_test_count > 0)' >/dev/null 2>&1 < "${repo}/.reviews/latest_verify_receipt.json"; then
        cuda_gpu_test_pass_json="true"
    else
        echo "FAIL [review_receipt] bound verify receipt does not attest include_cuda && cuda_proofs && tests_ok && build_rc==0 && gpu_test_count>0" >&2
        return 1
    fi
    local live_behavioral_pass_json="false"
    if [[ "${phase}" == "post-swap" ]]; then
        e2e_receipt_sha="$(verify_bound_e2e_receipt "${repo}" "${MAX_AGE_SEC}" "${tree_hash}")"
        if jq -e '.verdict == "GREEN" and .mode == "all" and .script == "scripts/e2e_verify.sh" and (.pass_count | type == "number") and (.pass_count > 0) and (.fail_count == 0) and (.skip_count == 0)' >/dev/null 2>&1 < "${repo}/.reviews/latest_e2e_receipt.json"; then
            live_behavioral_pass_json="true"
        else
            echo "FAIL [review_receipt] bound e2e receipt does not attest executed GREEN live run (verdict=GREEN, mode=all, pass_count>0, fail_count=0, skip_count=0)" >&2
            return 1
        fi
    fi
    now_epoch="$(date +%s)"
    now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mkdir -p "${receipt_dir}"
    if [[ "${phase}" == "pre-swap" ]]; then
        jq -n \
            --arg phase "pre-swap" \
            --arg source_tree_sha256 "${tree_hash}" \
            --arg verify_receipt_sha256 "${verify_receipt_sha}" \
            --arg checklist_sha256 "${checklist_hash}" \
            --argjson checklist_domains_checked "${domains_json}" \
            --argjson findings_count 0 \
            --argjson cuda_gpu_test_pass "${cuda_gpu_test_pass_json}" \
            --argjson live_behavioral_pass false \
            --arg reviewer "${reviewer}" \
            --argjson timestamp_epoch "${now_epoch}" \
            --arg timestamp_utc "${now_utc}" \
            '{phase:$phase,source_tree_sha256:$source_tree_sha256,verify_receipt_sha256:$verify_receipt_sha256,checklist_sha256:$checklist_sha256,checklist_domains_checked:$checklist_domains_checked,findings_count:$findings_count,cuda_gpu_test_pass:$cuda_gpu_test_pass,live_behavioral_pass:$live_behavioral_pass,reviewer:$reviewer,timestamp_epoch:$timestamp_epoch,timestamp_utc:$timestamp_utc}' \
            > "${tmp_path}"
    else
        # live_behavioral_pass is derived strictly from the bound latest_e2e_receipt.json (never trusted from caller flag).
        jq -n \
            --arg phase "post-swap" \
            --arg source_tree_sha256 "${tree_hash}" \
            --arg verify_receipt_sha256 "${verify_receipt_sha}" \
            --arg e2e_receipt_sha256 "${e2e_receipt_sha}" \
            --arg checklist_sha256 "${checklist_hash}" \
            --argjson checklist_domains_checked "${domains_json}" \
            --argjson findings_count 0 \
            --argjson cuda_gpu_test_pass "${cuda_gpu_test_pass_json}" \
            --argjson live_behavioral_pass "${live_behavioral_pass_json}" \
            --arg reviewer "${reviewer}" \
            --argjson timestamp_epoch "${now_epoch}" \
            --arg timestamp_utc "${now_utc}" \
            '{phase:$phase,source_tree_sha256:$source_tree_sha256,verify_receipt_sha256:$verify_receipt_sha256,e2e_receipt_sha256:$e2e_receipt_sha256,checklist_sha256:$checklist_sha256,checklist_domains_checked:$checklist_domains_checked,findings_count:$findings_count,cuda_gpu_test_pass:$cuda_gpu_test_pass,live_behavioral_pass:$live_behavioral_pass,reviewer:$reviewer,timestamp_epoch:$timestamp_epoch,timestamp_utc:$timestamp_utc}' \
            > "${tmp_path}"
    fi
    chmod 644 "${tmp_path}"
    mv -f "${tmp_path}" "${receipt_path}"
    local _e2e_short="none"
    [[ -n "${e2e_receipt_sha}" ]] && _e2e_short="${e2e_receipt_sha:0:12}"
    echo "PASS [review_receipt] stamped ${receipt_path} (phase=${phase}, sha256=${tree_hash:0:12}, verify=${verify_receipt_sha:0:12}, e2e=${_e2e_short}, checklist=${checklist_hash:0:12}, domains=${domain_count}, live=${live_behavioral_pass_json}, reviewer=${reviewer}, utc=${now_utc})"
}

cmd_verify() {
    local repo="$1" max_age_sec="$2" phase="${3:-post-swap}" receipt_path="$1/.reviews/latest_review_receipt.json"
    local live_checklist_hash="" stamped_checklist_hash="" domain_count=0
    local stamped_verify_sha="" live_verify_sha="" receipt_phase=""
    [[ "${phase}" == "pre-swap" || "${phase}" == "post-swap" ]] || { echo "FATAL: --phase requires pre-swap or post-swap" >&2; return 2; }
    live_checklist_hash="$(compute_checklist_hash "${repo}")"
    [[ -f "${receipt_path}" ]] || { echo "FAIL [review_receipt] missing receipt: ${receipt_path}" >&2; return 1; }
    jq -e 'type == "object"' >/dev/null 2>&1 < "${receipt_path}" \
        || { echo "FAIL [review_receipt] invalid JSON in ${receipt_path}" >&2; return 1; }
    receipt_phase="$(jq -r 'if has("phase") then (if (.phase | type == "string") then .phase else "__INVALID__" end) else "post-swap" end' "${receipt_path}")"
    if [[ "${receipt_phase}" != "pre-swap" && "${receipt_phase}" != "post-swap" ]]; then
        echo "FAIL [review_receipt] invalid phase '${receipt_phase}' in ${receipt_path}" >&2
        return 1
    fi
    is_json_exact_zero "${receipt_path}" "findings_count" \
        || { echo "FAIL [review_receipt] findings_count must be integer 0 in ${receipt_path}" >&2; return 1; }
    jq -e '.cuda_gpu_test_pass == true' >/dev/null 2>&1 < "${receipt_path}" \
        || { echo "FAIL [review_receipt] cuda_gpu_test_pass must be true in ${receipt_path}" >&2; return 1; }
    if [[ "${phase}" == "post-swap" ]]; then
        if [[ "${receipt_phase}" == "pre-swap" ]]; then
            echo "FAIL [review_receipt] receipt phase is 'pre-swap' (expected post-swap; run e2e_verify.sh --all and re-stamp with --phase post-swap)" >&2
            return 1
        fi
        jq -e '.live_behavioral_pass == true' >/dev/null 2>&1 < "${receipt_path}" \
            || { echo "FAIL [review_receipt] live_behavioral_pass must be true in ${receipt_path}" >&2; return 1; }
    elif [[ "${receipt_phase}" == "pre-swap" ]]; then
        jq -e '.live_behavioral_pass == false and (has("e2e_receipt_sha256") | not)' >/dev/null 2>&1 < "${receipt_path}" \
            || { echo "FAIL [review_receipt] pre-swap receipt must have live_behavioral_pass=false and omit e2e_receipt_sha256" >&2; return 1; }
    else
        jq -e '.live_behavioral_pass == true' >/dev/null 2>&1 < "${receipt_path}" \
            || { echo "FAIL [review_receipt] live_behavioral_pass must be true in ${receipt_path}" >&2; return 1; }
    fi
    stamped_checklist_hash="$(jq -r 'if (.checklist_sha256 | type == "string") then .checklist_sha256 else "" end' "${receipt_path}")"
    if [[ ! "${stamped_checklist_hash}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [review_receipt] missing/invalid checklist_sha256 in ${receipt_path}" >&2
        return 1
    fi
    if [[ "${stamped_checklist_hash}" != "${live_checklist_hash}" ]]; then
        echo "FAIL [review_receipt] checklist_sha256 mismatch (receipt=${stamped_checklist_hash:0:12}, live=${live_checklist_hash:0:12})" >&2
        return 1
    fi
    local allowed_json=""
    allowed_json="$(printf '%s\n' "${CANONICAL_DOMAINS[@]}" | jq -R . | jq -cs 'sort | unique')"
    jq -e --argjson allowed "${allowed_json}" '
        (.checklist_domains_checked | type == "array")
        and (.checklist_domains_checked | all(type == "string" and length > 0 and (. as $d | $allowed | index($d) != null)))
        and ((.checklist_domains_checked | sort | unique) == $allowed)
    ' >/dev/null 2>&1 < "${receipt_path}" \
        || { echo "FAIL [review_receipt] invalid checklist_domains_checked in ${receipt_path} (must contain all 8 canonical domains)" >&2; return 1; }
    domain_count="$(jq -r '.checklist_domains_checked | length' "${receipt_path}")"
    local reviewer="" stamped_hash="" live_hash="" ts_epoch="" now_epoch="" age_sec=0
    reviewer="$(jq -r 'if (.reviewer | type == "string") then .reviewer else "" end' "${receipt_path}")"
    [[ -n "${reviewer}" ]] || { echo "FAIL [review_receipt] missing/empty reviewer in ${receipt_path}" >&2; return 1; }
    stamped_hash="$(jq -r 'if (.source_tree_sha256 | type == "string") then .source_tree_sha256 else "" end' "${receipt_path}")"
    [[ "${stamped_hash}" =~ ^[0-9a-f]{64}$ ]] || { echo "FAIL [review_receipt] invalid source_tree_sha256 in ${receipt_path}" >&2; return 1; }
    ts_epoch="$(jq -r 'if (.timestamp_epoch | type == "number" and floor == .) then (.timestamp_epoch | tostring) else "" end' "${receipt_path}")"
    [[ "${ts_epoch}" =~ ^[0-9]+$ ]] || { echo "FAIL [review_receipt] invalid timestamp_epoch in ${receipt_path}" >&2; return 1; }
    now_epoch="$(date +%s)"
    [[ "${ts_epoch}" -le $((now_epoch + 60)) ]] \
        || { echo "FAIL [review_receipt] receipt timestamp is in the future (ts=${ts_epoch}, now=${now_epoch})" >&2; return 1; }
    age_sec=$((now_epoch - ts_epoch))
    [[ "${age_sec}" -lt 0 ]] && age_sec=0
    [[ "${age_sec}" -le "${max_age_sec}" ]] \
        || { echo "FAIL [review_receipt] receipt expired (age=${age_sec}s > max_age=${max_age_sec}s)" >&2; return 1; }
    live_hash="$(compute_source_tree_hash "${repo}")"
    [[ "${stamped_hash}" == "${live_hash}" ]] \
        || { echo "FAIL [review_receipt] source_tree_sha256 mismatch (receipt=${stamped_hash:0:12}, live=${live_hash:0:12})" >&2; return 1; }
    stamped_verify_sha="$(jq -r 'if (.verify_receipt_sha256 | type == "string") then .verify_receipt_sha256 else "" end' "${receipt_path}")"
    [[ "${stamped_verify_sha}" =~ ^[0-9a-f]{64}$ ]] \
        || { echo "FAIL [review_receipt] missing/invalid verify_receipt_sha256 in ${receipt_path}" >&2; return 1; }
    live_verify_sha="$(verify_bound_verify_receipt "${repo}" "${max_age_sec}" "${live_hash}")"
    [[ "${stamped_verify_sha}" == "${live_verify_sha}" ]] \
        || { echo "FAIL [review_receipt] verify_receipt_sha256 mismatch (receipt=${stamped_verify_sha:0:12}, live=${live_verify_sha:0:12})" >&2; return 1; }
    local stamped_e2e_sha="" live_e2e_sha=""
    if [[ "${phase}" == "post-swap" || "${receipt_phase}" == "post-swap" ]]; then
        stamped_e2e_sha="$(jq -r 'if (.e2e_receipt_sha256 | type == "string") then .e2e_receipt_sha256 else "" end' "${receipt_path}")"
        [[ "${stamped_e2e_sha}" =~ ^[0-9a-f]{64}$ ]] \
            || { echo "FAIL [review_receipt] missing/invalid e2e_receipt_sha256 in ${receipt_path}" >&2; return 1; }
        live_e2e_sha="$(verify_bound_e2e_receipt "${repo}" "${max_age_sec}" "${live_hash}")"
        [[ "${stamped_e2e_sha}" == "${live_e2e_sha}" ]] \
            || { echo "FAIL [review_receipt] e2e_receipt_sha256 mismatch (receipt=${stamped_e2e_sha:0:12}, live=${live_e2e_sha:0:12})" >&2; return 1; }
    fi
    local rv_bin=""
    if [[ -x "${repo}/bin/es-receipt-verify" ]]; then
        rv_bin="${repo}/bin/es-receipt-verify"
    elif [[ -x "${SCRIPT_DIR}/../../../bin/es-receipt-verify" ]]; then
        rv_bin="${SCRIPT_DIR}/../../../bin/es-receipt-verify"
    elif [[ -f "${repo}/tools/receipt_verify/main.v" ]]; then
        echo "FAIL [review_receipt] missing required executable bin/es-receipt-verify (tools/receipt_verify/main.v exists)" >&2
        return 1
    fi
    if [[ -n "${rv_bin}" ]]; then
        local rv_out="" rv_rc=0 rv_norm=""
        rv_norm="$(mktemp "${TMPDIR:-/tmp}/es_rv_verify.XXXXXX")"
        RR_TMP_FILES+=("${rv_norm}")
        # Bridge legacy latest_verify_receipt.json "verdict" field to es-receipt-verify "status"
        # while enforcing all strict UTF-8, depth, size, bidi, and tree-digest checks fail-closed.
        jq '. + (if has("status") then {} else {status: (.verdict // "")} end)' \
            "${repo}/.reviews/latest_verify_receipt.json" > "${rv_norm}"
        set +e
        rv_out="$("${rv_bin}" --review "${receipt_path}" --verify "${rv_norm}" --expected-tree-sha "${live_hash}" --phase "${phase}" 2>&1)"
        rv_rc=$?
        set -e
        rm -f "${rv_norm}"
        if [[ "${rv_rc}" -ne 0 ]]; then
            echo "FAIL [review_receipt] es-receipt-verify rejected receipt pair (rc=${rv_rc}): ${rv_out}" >&2
            return 1
        fi
    fi
    local _live_e2e_short="none"
    [[ -n "${live_e2e_sha}" ]] && _live_e2e_short="${live_e2e_sha:0:12}"
    echo "PASS [review_receipt] verified (phase=${phase}, sha256=${live_hash:0:12}, verify=${live_verify_sha:0:12}, e2e=${_live_e2e_short}, checklist=${live_checklist_hash:0:12}, domains=${domain_count}, reviewer=${reviewer}, age=${age_sec}s)"
}

case "${ACTION}" in
    hash) compute_source_tree_hash "${REPO_ROOT}" ;;
    stamp) cmd_stamp "${REPO_ROOT}" "${REVIEWER}" "${FINDINGS}" "${CUDA_PASS}" "${DOMAINS_CSV}" "${ALL_DOMAINS}" "${LIVE_BEHAVIORAL_PASS}" "${PHASE}" ;;
    verify) cmd_verify "${REPO_ROOT}" "${MAX_AGE_SEC}" "${PHASE}" ;;
    self_test)
        selftest_path="${SCRIPT_DIR}/review_receipt_gate_selftest.sh"
        if [[ -L "${selftest_path}" ]]; then
            echo "FAIL [review_receipt] symlink not allowed: ${selftest_path}" >&2
            exit 1
        fi
        if [[ ! -f "${selftest_path}" || ! -r "${selftest_path}" ]]; then
            echo "FAIL [review_receipt] missing or unreadable self-test helper: ${selftest_path}" >&2
            exit 1
        fi
        RR_SELF_BIN="${SCRIPT_DIR}/${BASH_SOURCE[0]##*/}"
        # shellcheck source=review_receipt_gate_selftest.sh
        source "${selftest_path}"
        run_self_test
        ;;
    *)
        echo "FATAL: specify one of --hash, --stamp, --verify, or --self-test" >&2
        usage >&2
        exit 2
        ;;
esac
