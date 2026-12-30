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
    [[ -d "${dir}" ]] || return 0
    entries=("${dir}"/*)
    for entry in "${entries[@]}"; do
        base="${entry##*/}"
        if [[ -d "${entry}" && ! -L "${entry}" ]]; then
            [[ "${mode}" == "css_top" ]] && continue
            collect_repo_files "${entry}" "${prefix}${base}/" "${mode}"
            continue
        fi
        [[ -f "${entry}" && ! -L "${entry}" ]] || continue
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
            docs_all)
                [[ "${base}" != *.tmp && "${base}" != *.log ]] && include=1
                ;;
            kernels_cuda)
                [[ "${base}" == *.cu || "${base}" == *.cuh || "${base}" == *.h ]] && include=1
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
    collect_repo_files "${repo}/src" "src/" "vch"
    [[ -f "${repo}/web/admin.html" ]] && _rr_files+=("web/admin.html")
    [[ -f "${repo}/web/admin.js" ]] && _rr_files+=("web/admin.js")
    collect_repo_files "${repo}/web" "web/" "css_top"
    collect_repo_files "${repo}/tools" "tools/" "vch"
    collect_repo_files "${repo}/scripts" "scripts/" "scripts_all"
    collect_repo_files "${repo}/docs" "docs/" "docs_all"
    collect_repo_files "${repo}/.agents/rules" ".agents/rules/" "docs_all"
    [[ -f "${repo}/AGENTS.md" ]] && _rr_files+=("AGENTS.md")
    collect_repo_files "${repo}/kernels/cuda" "kernels/cuda/" "kernels_cuda"
    collect_repo_files "${repo}/kernels/include" "kernels/include/" "kernels_include"
    collect_repo_files "${repo}/kernels" "kernels/" "kernels_c"
    collect_repo_files "${repo}/tests" "tests/" "tests_all"
    if [[ -f "${repo}/Makefile" ]]; then
        _rr_files+=("Makefile")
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
    echo "PASS [review_receipt] stamped ${receipt_path} (phase=${phase}, sha256=${tree_hash:0:12}, verify=${verify_receipt_sha:0:12}, e2e=${e2e_receipt_sha:+${e2e_receipt_sha:0:12}}${e2e_receipt_sha:-none}, checklist=${checklist_hash:0:12}, domains=${domain_count}, live=${live_behavioral_pass_json}, reviewer=${reviewer}, utc=${now_utc})"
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
    echo "PASS [review_receipt] verified (phase=${phase}, sha256=${live_hash:0:12}, verify=${live_verify_sha:0:12}, e2e=${live_e2e_sha:0:12}, checklist=${live_checklist_hash:0:12}, domains=${domain_count}, reviewer=${reviewer}, age=${age_sec}s)"
}

assert_verify_fails() {
    local label="$1" repo="$2" token="$3" out="" rc=0
    set +e
    out="$(bash "${BASH_SOURCE[0]}" --verify --repo "${repo}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || [[ "${out}" != *"${token}"* ]]; then
        echo "SELF-TEST FAIL: ${label} did not fail with '${token}' (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: rejected RED"
}

assert_stamp_fails() {
    local label="$1" token="$2" out="" rc=0
    shift 2
    set +e
    out="$(bash "${BASH_SOURCE[0]}" --stamp "$@" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || [[ "${out}" != *"${token}"* ]]; then
        echo "SELF-TEST FAIL: ${label} did not fail with '${token}' (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: rejected RED"
}

write_fixture_verify_receipt() {
    local repo="$1" tree_hash="$2" verdict="${3:-GREEN}"
    local now_epoch="" now_utc="" cpu_sha="" sym_sha="" full_sha="" spill_sha=""
    now_epoch="$(date +%s)"
    now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mkdir -p "${repo}/.reviews"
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

write_fixture_e2e_receipt() {
    local repo="$1" tree_hash="$2" verdict="${3:-GREEN}" ts_override="${4:-}"
    local ts_unix=""
    if [[ -n "${ts_override}" ]]; then
        ts_unix="${ts_override}"
    else
        ts_unix="$(date +%s)"
    fi
    mkdir -p "${repo}/.reviews"
    jq -n \
        --arg h "${tree_hash}" \
        --arg v "${verdict}" \
        --argjson ts "${ts_unix}" \
        '{source_tree_sha256:$h,verdict:$v,script:"scripts/e2e_verify.sh",mode:"all",pass_count:15,fail_count:0,skip_count:0,timestamp_unix:$ts}' \
        > "${repo}/.reviews/latest_e2e_receipt.json"
}

run_self_test() {
    local self_bin="${BASH_SOURCE[0]}" base_tmp="" out="" rc=0 tree_hash=""
    base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/rr_gate_selftest.XXXXXX")"
    RR_TMP_DIRS+=("${base_tmp}")
    local repo="${base_tmp}/repo"
    mkdir -p "${repo}/src/diffusion" "${repo}/web" "${repo}/kernels/cuda" "${repo}/kernels/include" "${repo}/tests/cuda" "${repo}/scripts/bench" "${repo}/docs" "${repo}/tools" "${repo}/.agents/rules"
    printf 'fn main() {}\n' > "${repo}/src/diffusion/main.v"
    printf 'int src_stub(void) { return 0; }\n' > "${repo}/src/diffusion/stub.c"
    printf 'int src_hdr(void);\n' > "${repo}/src/diffusion/hdr.h"
    printf '<html></html>\n' > "${repo}/web/admin.html"
    printf 'function ok() { return 1; }\n' > "${repo}/web/admin.js"
    printf 'body { margin: 0; }\n' > "${repo}/web/admin.css"
    printf 'fn tool_main() {}\n' > "${repo}/tools/tool.v"
    printf '#!/usr/bin/env bash\necho ok\n' > "${repo}/scripts/helper.sh"
    printf 'legacy_item_1\n' > "${repo}/scripts/legacy.baseline"
    printf '{"floor_ms": 10}\n' > "${repo}/scripts/bench/floors.json"
    printf '# helper manifest\n' > "${repo}/scripts/manifest.txt"
    printf '# Repo Doc\n' > "${repo}/docs/spec.md"
    printf '# Agents\n' > "${repo}/AGENTS.md"
    printf '__global__ void k() {}\n' > "${repo}/kernels/cuda/k.cu"
    printf 'int k_hdr(void);\n' > "${repo}/kernels/include/k.h"
    printf 'int kernel_stub(void) { return 0; }\n' > "${repo}/kernels/cuda/es_stub.c"
    printf 'int main(void) { return 0; }\n' > "${repo}/tests/cuda/t.cu"
    printf '# Checklist\n- 1_diff_hygiene\n- 8_release_protocol\n' > "${repo}/${CHECKLIST_REL}"

    # Sabotage 0: stamping without a bound verify receipt must fail closed.
    assert_stamp_fails "sabotage-0-stamp-missing-verify-receipt" "missing bound verify receipt" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    tree_hash="$(bash "${self_bin}" --hash --repo "${repo}")"
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"

    # Pre-swap phase: allows stamping/verifying review receipt without a not-yet-executed
    # post-swap latest_e2e_receipt.json, while strictly keeping default/post-swap fail-closed.
    assert_stamp_fails "sabotage-pre-swap-live-pass-1" "refusing live-behavioral-pass=1 in --phase pre-swap" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --phase pre-swap --all-domains
    jq '.build_rc = 1' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-pre-swap-build-rc-nonzero" "verify receipt build_rc must be integer 0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 0 --phase pre-swap --all-domains
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    out="$(bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 0 --phase pre-swap --all-domains 2>&1)" \
        || { echo "SELF-TEST FAIL: positive pre-swap stamp without e2e receipt failed: ${out}" >&2; return 1; }
    out="$(bash "${self_bin}" --verify --phase pre-swap --repo "${repo}" --max-age-sec 7200 2>&1)" \
        || { echo "SELF-TEST FAIL: positive pre-swap verify without e2e receipt failed: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-pre-swap-no-e2e]: pre-swap review receipt verified GREEN without e2e receipt"
    assert_verify_fails "sabotage-post-swap-rejects-pre-swap-receipt" "${repo}" "receipt phase is 'pre-swap'"
    jq '.live_behavioral_pass = true' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/rr.tmp"
    mv -f "${repo}/.reviews/rr.tmp" "${repo}/.reviews/latest_review_receipt.json"
    set +e
    out="$(bash "${self_bin}" --verify --phase pre-swap --repo "${repo}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || [[ "${out}" != *"live_behavioral_pass=false"* ]]; then
        echo "SELF-TEST FAIL: sabotage-pre-swap-forged-live-true did not reject (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-pre-swap-forged-live-true]: rejected RED"
    set +e
    out="$(bash "${self_bin}" --verify --phase bogus --repo "${repo}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 2 ]] || [[ "${out}" != *"--phase requires pre-swap or post-swap"* ]]; then
        echo "SELF-TEST FAIL: sabotage-invalid-phase did not fail with rc=2 (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-invalid-phase]: rejected RED"

    # Explicit pre-swap edge cases: phase null/int, build_rc null/string/missing/float, findings_count float.
    local bad_f="" bad_v="" bad_tok="" bad_lbl=""
    for bad_f in \
        'build_rc=null|build_rc must be integer 0' \
        'build_rc="0"|build_rc must be integer 0' \
        'build_rc=DEL|build_rc must be integer 0' \
        'build_rc=0.0|build_rc must be integer 0' \
        'build_rc=-0|build_rc must be integer 0'; do
        bad_v="${bad_f%%|*}"; bad_tok="${bad_f#*|}"
        bad_lbl="sabotage-pre-swap-${bad_v//[^a-zA-Z0-9]/_}"
        [[ "${bad_v}" == "build_rc=-0" ]] && bad_lbl="sabotage-pre-swap-build_rc_neg0"
        write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
        if [[ "${bad_v}" == "build_rc=DEL" ]]; then
            jq 'del(.build_rc)' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
        elif [[ "${bad_v}" == "build_rc=-0" ]]; then
            sed 's/"build_rc":[[:space:]]*0/"build_rc": -0/' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
        else
            jq ".${bad_v}" "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
        fi
        mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
        assert_stamp_fails "${bad_lbl}" "${bad_tok}" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 0 --phase pre-swap --all-domains
    done
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    sed 's/"build_rc":[[:space:]]*0/"build_rc":\n0.0/' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-pre-swap-build_rc_multiline_float" "build_rc must be integer 0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 0 --phase pre-swap --all-domains
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 0 --phase pre-swap --all-domains >/dev/null
    for bad_f in 'phase=null|invalid phase' 'phase=123|invalid phase' 'findings_count=0.0|findings_count must be integer 0'; do
        bad_v="${bad_f%%|*}"; bad_tok="${bad_f#*|}"
        bad_lbl="sabotage-rr-${bad_v//[^a-zA-Z0-9]/_}"
        bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 0 --phase pre-swap --all-domains >/dev/null
        jq ".${bad_v}" "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/rr.tmp"
        mv -f "${repo}/.reviews/rr.tmp" "${repo}/.reviews/latest_review_receipt.json"
        set +e; out="$(bash "${self_bin}" --verify --phase pre-swap --repo "${repo}" 2>&1)"; rc=$?; set -e
        if [[ "${rc}" -eq 0 ]] || [[ "${out}" != *"${bad_tok}"* ]]; then
            echo "SELF-TEST FAIL: ${bad_lbl} did not reject with '${bad_tok}' (rc=${rc}): ${out}" >&2; return 1
        fi
        echo "SELF-TEST PASS [${bad_lbl}]: rejected RED"
    done
    # Sabotage 0b: stamping --live-behavioral-pass 1 without a bound e2e receipt must fail closed.
    assert_stamp_fails "sabotage-0b-stamp-missing-e2e-receipt" "missing bound e2e receipt" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "RED"
    assert_stamp_fails "sabotage-0c-stamp-e2e-verdict-red" "e2e receipt verdict is 'RED'" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "0000000000000000000000000000000000000000000000000000000000000000" "GREEN"
    assert_stamp_fails "sabotage-0d-stamp-e2e-hash-mismatch" "e2e receipt source_tree_sha256 mismatch" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "GREEN" "$(( $(date +%s) - 7205 ))"
    assert_stamp_fails "sabotage-0e-stamp-e2e-expired" "e2e receipt expired" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "GREEN"

    out="$(bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains 2>&1)" \
        || { echo "SELF-TEST FAIL: positive --all-domains stamp failed: ${out}" >&2; return 1; }
    out="$(bash "${self_bin}" --verify --repo "${repo}" --max-age-sec 7200 2>&1)" \
        || { echo "SELF-TEST FAIL: positive --all-domains verify failed: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-all-domains]: valid receipt verified GREEN"

    # A post-stamp prod-matrix e2e run writes a distinct receipt and must never
    # invalidate the bound all-mode e2e receipt.
    printf '{"source_tree_sha256":"%s","verdict":"GREEN","script":"scripts/e2e_verify.sh","mode":"prod_matrix","pass_count":2,"fail_count":0,"skip_count":0,"timestamp_unix":%s}\n' "${tree_hash}" "$(date +%s)" \
        > "${repo}/.reviews/latest_e2e_prod_matrix_receipt.json"
    out="$(bash "${self_bin}" --verify --repo "${repo}" --max-age-sec 7200 2>&1)" \
        || { echo "SELF-TEST FAIL: subset prod_matrix receipt invalidated all-mode verify: ${out}" >&2; return 1; }
    rm -f "${repo}/.reviews/latest_e2e_prod_matrix_receipt.json"
    echo "SELF-TEST PASS [positive-prod-matrix-receipt-does-not-invalidate-all]: distinct subset receipt preserved all-mode verification"

    out="$(bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --domains "1_diff_hygiene,5_http_sse_security,8_release_protocol" 2>&1)" \
        || { echo "SELF-TEST FAIL: subset --domains stamp failed: ${out}" >&2; return 1; }
    assert_verify_fails "sabotage-domain-subset" "${repo}" "all 8 canonical domains"

    rm -f "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-1-missing" "${repo}" "missing receipt"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    printf 'fn main() { println("dirty") }\n' > "${repo}/src/diffusion/main.v"
    assert_verify_fails "sabotage-2-dirty-v" "${repo}" "mismatch"
    printf 'fn main() {}\n' > "${repo}/src/diffusion/main.v"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    assert_stamp_fails "sabotage-3a-stamp-findings-1" "findings_count=1" --repo "${repo}" --reviewer "rev-1" --findings 1 --cuda-pass 1 --live-behavioral-pass 1 --all-domains
    jq '.findings_count = 1' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-3-findings-1" "${repo}" "findings_count"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    assert_stamp_fails "sabotage-4a-stamp-cuda-0" "cuda-pass=0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 0 --live-behavioral-pass 1 --all-domains
    jq '.cuda_gpu_test_pass = false' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-4-cuda-false" "${repo}" "cuda_gpu_test_pass"

    assert_stamp_fails "sabotage-5-stamp-no-domains" "requires --domains" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1
    assert_stamp_fails "sabotage-6-stamp-bad-domain" "unknown review domain" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --domains "1_diff_hygiene,bogus,8_release_protocol"
    assert_stamp_fails "sabotage-6b-stamp-missing-mandatory" "mandatory domain" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --domains "1_diff_hygiene,2_cuda_memory"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    jq 'del(.checklist_sha256)' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-7-missing-checklist-sha" "${repo}" "checklist_sha256"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    printf '# Checklist\n- modified\n' > "${repo}/${CHECKLIST_REL}"
    assert_verify_fails "sabotage-8-stale-checklist-sha" "${repo}" "checklist_sha256 mismatch"
    printf '# Checklist\n- 1_diff_hygiene\n- 8_release_protocol\n' > "${repo}/${CHECKLIST_REL}"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    jq '.checklist_domains_checked = []' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-9-empty-domains" "${repo}" "checklist_domains_checked"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    jq '.checklist_domains_checked = ["2_cuda_memory"]' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-10-missing-mandatory-domain" "${repo}" "checklist_domains_checked"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    rm -f "${repo}/${CHECKLIST_REL}"
    assert_verify_fails "sabotage-11-missing-checklist-file" "${repo}" "missing or empty checklist"

    : > "${repo}/${CHECKLIST_REL}"
    assert_verify_fails "sabotage-12-empty-checklist-file" "${repo}" "missing or empty checklist"
    printf '# Checklist\n- 1_diff_hygiene\n- 8_release_protocol\n' > "${repo}/${CHECKLIST_REL}"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    assert_stamp_fails "sabotage-13a-stamp-live-0" "live-behavioral-pass=0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 0 --all-domains
    jq '.live_behavioral_pass = false' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-13-live-false" "${repo}" "live_behavioral_pass"

    jq 'del(.live_behavioral_pass)' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-14-missing-live-field" "${repo}" "live_behavioral_pass"

    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    printf '#!/usr/bin/env bash\necho dirty\n' > "${repo}/scripts/helper.sh"
    assert_verify_fails "sabotage-15-dirty-script" "${repo}" "mismatch"
    printf '#!/usr/bin/env bash\necho ok\n' > "${repo}/scripts/helper.sh"

    printf 'int kernel_stub(void) { return 1; }\n' > "${repo}/kernels/cuda/es_stub.c"
    assert_verify_fails "sabotage-16-dirty-c-stub" "${repo}" "mismatch"
    printf 'int kernel_stub(void) { return 0; }\n' > "${repo}/kernels/cuda/es_stub.c"

    printf 'int src_stub(void) { return 1; }\n' > "${repo}/src/diffusion/stub.c"
    assert_verify_fails "sabotage-17-dirty-src-c" "${repo}" "mismatch"
    printf 'int src_stub(void) { return 0; }\n' > "${repo}/src/diffusion/stub.c"

    printf 'fn tool_main() { println("dirty") }\n' > "${repo}/tools/tool.v"
    assert_verify_fails "sabotage-18-dirty-tool-v" "${repo}" "mismatch"
    printf 'fn tool_main() {}\n' > "${repo}/tools/tool.v"

    printf 'body { margin: 1px; }\n' > "${repo}/web/admin.css"
    assert_verify_fails "sabotage-19-dirty-web-css" "${repo}" "mismatch"
    printf 'body { margin: 0; }\n' > "${repo}/web/admin.css"

    printf 'int main(void) { return 1; }\n' > "${repo}/tests/cuda/t.cu"
    assert_verify_fails "sabotage-21-dirty-test-cu" "${repo}" "mismatch"
    printf 'int main(void) { return 0; }\n' > "${repo}/tests/cuda/t.cu"

    # Sabotage newly covered hash inputs: baseline, bench floors, non-sh script, docs, AGENTS.md, src header, kernels/include.
    printf 'legacy_item_modified\n' > "${repo}/scripts/legacy.baseline"
    assert_verify_fails "sabotage-22-dirty-baseline" "${repo}" "mismatch"
    printf 'legacy_item_1\n' > "${repo}/scripts/legacy.baseline"

    printf '{"floor_ms": 999}\n' > "${repo}/scripts/bench/floors.json"
    assert_verify_fails "sabotage-23-dirty-bench-floors" "${repo}" "mismatch"
    printf '{"floor_ms": 10}\n' > "${repo}/scripts/bench/floors.json"

    printf '# modified manifest\n' > "${repo}/scripts/manifest.txt"
    assert_verify_fails "sabotage-24-dirty-nonsh-script" "${repo}" "mismatch"
    printf '# helper manifest\n' > "${repo}/scripts/manifest.txt"

    printf '# Dirty Doc\n' > "${repo}/docs/spec.md"
    assert_verify_fails "sabotage-25-dirty-docs" "${repo}" "mismatch"
    printf '# Repo Doc\n' > "${repo}/docs/spec.md"

    printf '# Dirty Agents\n' > "${repo}/AGENTS.md"
    assert_verify_fails "sabotage-26-dirty-agents-md" "${repo}" "mismatch"
    printf '# Agents\n' > "${repo}/AGENTS.md"

    printf 'int src_hdr(int x);\n' > "${repo}/src/diffusion/hdr.h"
    assert_verify_fails "sabotage-27-dirty-src-h" "${repo}" "mismatch"
    printf 'int src_hdr(void);\n' > "${repo}/src/diffusion/hdr.h"

    printf 'int k_hdr(int x);\n' > "${repo}/kernels/include/k.h"
    assert_verify_fails "sabotage-28-dirty-kernel-include-h" "${repo}" "mismatch"
    printf 'int k_hdr(void);\n' > "${repo}/kernels/include/k.h"

    # Sabotage bound verify receipt checks.
    rm -f "${repo}/.reviews/latest_verify_receipt.json"
    assert_verify_fails "sabotage-29-verify-missing-verify-receipt" "${repo}" "missing bound verify receipt"

    write_fixture_verify_receipt "${repo}" "0000000000000000000000000000000000000000000000000000000000000000" "GREEN"
    assert_verify_fails "sabotage-30-verify-stale-verify-receipt" "${repo}" "verify receipt source_tree_sha256 mismatch"
    assert_stamp_fails "sabotage-30b-stamp-stale-verify-receipt" "verify receipt source_tree_sha256 mismatch" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq 'del(.verify_receipt_sha256)' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-31-missing-verify-receipt-sha" "${repo}" "verify_receipt_sha256"

    jq '.verify_receipt_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/latest.tmp"
    mv -f "${repo}/.reviews/latest.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-32-mismatched-verify-receipt-sha" "${repo}" "verify_receipt_sha256 mismatch"

    # Sabotage forged verify receipt missing required/cuda/proofs/test_count invariants.
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.mode = "changed"' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-33-verify-mode-not-required" "verify receipt mode is 'changed' (expected required)" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.include_cuda = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-34-verify-include-cuda-false" "verify receipt include_cuda must be true" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.cuda_proofs = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-35-verify-cuda-proofs-false" "verify receipt cuda_proofs must be true" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.test_count = 0' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-36-verify-test-count-zero" "verify receipt test_count must be an integer > 0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.full_coverage_ok = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-37-verify-full-coverage-false" "verify receipt full_coverage_ok must be true" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.kernel_spills_ok = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-38-verify-kernel-spills-false" "verify receipt kernel_spills_ok must be true" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    # Sabotage 40-42: executed CUDA/coverage evidence must be real and artifact-bound.
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.gpu_test_count = 0' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-40-verify-gpu-test-count-zero" "verify receipt gpu_test_count must be an integer > 0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    printf '\n[PASS] tampered-after-the-fact\n' >> "${repo}/.reviews/latest_cpu_line_coverage_report.txt"
    assert_stamp_fails "sabotage-41-coverage-artifact-tampered" "coverage artifact hash mismatch" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    rm -f "${repo}/.reviews/latest_full_coverage_gate_report.txt"
    assert_stamp_fails "sabotage-42-full-coverage-artifact-missing" "missing executed coverage artifact" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    # Sabotage 42a-42e: kernel_spills_ok must be backed by a real executed spill report artifact.
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    rm -f "${repo}/.reviews/latest_kernel_spills_report.txt"
    assert_stamp_fails "sabotage-42a-kernel-spills-artifact-missing" "missing executed kernel spills artifact" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    printf '\n[PASS] tampered-after-the-fact\n' >> "${repo}/.reviews/latest_kernel_spills_report.txt"
    assert_stamp_fails "sabotage-42b-kernel-spills-artifact-tampered" "kernel spills artifact hash mismatch" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.kernel_spills_report_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-42c-kernel-spills-sha-mismatch" "kernel spills artifact hash mismatch" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq 'del(.kernel_spills_report_sha256)' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-42d-kernel-spills-sha-missing" "missing/invalid kernel_spills_report_sha256" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    : > "${repo}/.reviews/latest_kernel_spills_report.txt"
    assert_stamp_fails "sabotage-42e-kernel-spills-artifact-empty" "empty kernel spills artifact" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.cpu_line_coverage_ok = false' "${repo}/.reviews/latest_verify_receipt.json" > "${repo}/.reviews/vr.tmp"
    mv -f "${repo}/.reviews/vr.tmp" "${repo}/.reviews/latest_verify_receipt.json"
    assert_stamp_fails "sabotage-43-verify-cpu-line-coverage-false" "verify receipt cpu_line_coverage_ok must be true" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    # Sabotage 44-48: e2e receipt must prove a full executed live run (no skip, non-empty pass set).
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.pass_count = 0' "${repo}/.reviews/latest_e2e_receipt.json" > "${repo}/.reviews/e2e.tmp"
    mv -f "${repo}/.reviews/e2e.tmp" "${repo}/.reviews/latest_e2e_receipt.json"
    assert_stamp_fails "sabotage-44-e2e-pass-count-zero" "e2e receipt pass_count must be an integer > 0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.skip_count = 1' "${repo}/.reviews/latest_e2e_receipt.json" > "${repo}/.reviews/e2e.tmp"
    mv -f "${repo}/.reviews/e2e.tmp" "${repo}/.reviews/latest_e2e_receipt.json"
    assert_stamp_fails "sabotage-45-e2e-skip-count-one" "e2e receipt skip_count must be 0" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.mode = "prod_matrix"' "${repo}/.reviews/latest_e2e_receipt.json" > "${repo}/.reviews/e2e.tmp"
    mv -f "${repo}/.reviews/e2e.tmp" "${repo}/.reviews/latest_e2e_receipt.json"
    assert_stamp_fails "sabotage-46-e2e-mode-subset" "e2e receipt mode is 'prod_matrix' (expected all" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    jq '.script = "scripts/fake_e2e.sh"' "${repo}/.reviews/latest_e2e_receipt.json" > "${repo}/.reviews/e2e.tmp"
    mv -f "${repo}/.reviews/e2e.tmp" "${repo}/.reviews/latest_e2e_receipt.json"
    assert_stamp_fails "sabotage-47-e2e-wrong-script" "e2e receipt script is 'scripts/fake_e2e.sh'" --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_e2e_receipt "${repo}" "${tree_hash}" "GREEN"
    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    jq '.pass_count = 16' "${repo}/.reviews/latest_e2e_receipt.json" > "${repo}/.reviews/e2e.tmp"
    mv -f "${repo}/.reviews/e2e.tmp" "${repo}/.reviews/latest_e2e_receipt.json"
    assert_verify_fails "sabotage-48-post-stamp-e2e-receipt-changed" "${repo}" "e2e_receipt_sha256 mismatch"
    jq '.pass_count = 15' "${repo}/.reviews/latest_e2e_receipt.json" > "${repo}/.reviews/e2e.tmp"
    mv -f "${repo}/.reviews/e2e.tmp" "${repo}/.reviews/latest_e2e_receipt.json"

    jq 'del(.e2e_receipt_sha256)' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/rr.tmp"
    mv -f "${repo}/.reviews/rr.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_verify_fails "sabotage-49-missing-e2e-receipt-sha" "${repo}" "missing/invalid e2e_receipt_sha256"

    # Sabotage 39: stamping inside a dirty git repo must fail closed.
    local git_repo="${base_tmp}/git_repo"
    cp -r "${repo}" "${git_repo}"
    rm -rf "${git_repo}/.reviews"
    git -C "${git_repo}" init -q
    git -C "${git_repo}" config user.email "selftest@example.invalid"
    git -C "${git_repo}" config user.name "selftest"
    git -C "${git_repo}" add -A
    git -C "${git_repo}" commit -q -m "clean fixture commit"
    local git_tree_hash=""
    git_tree_hash="$(bash "${self_bin}" --hash --repo "${git_repo}")"
    write_fixture_verify_receipt "${git_repo}" "${git_tree_hash}" "GREEN"
    printf 'fn main() { println("dirty") }\n' > "${git_repo}/src/diffusion/main.v"
    assert_stamp_fails "sabotage-39-stamp-dirty-git-tree" "dirty git working tree" --repo "${git_repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains

    write_fixture_verify_receipt "${repo}" "${tree_hash}" "GREEN"

    for bad_age in 0 7201 999999; do
        set +e
        out="$(bash "${self_bin}" --verify --repo "${repo}" --max-age-sec "${bad_age}" 2>&1)"
        rc=$?
        set -e
        if [[ "${rc}" -eq 0 ]] || [[ "${out}" != *"1..7200"* ]]; then
            echo "SELF-TEST FAIL: sabotage-20-max-age-${bad_age} did not fail with '1..7200' (rc=${rc}): ${out}" >&2
            return 1
        fi
        echo "SELF-TEST PASS [sabotage-20-max-age-${bad_age}]: rejected RED"
    done

    echo "SELF-TEST VERDICT: GREEN (3 positives + 81 sabotage RED proofs passed)"
}

case "${ACTION}" in
    hash) compute_source_tree_hash "${REPO_ROOT}" ;;
    stamp) cmd_stamp "${REPO_ROOT}" "${REVIEWER}" "${FINDINGS}" "${CUDA_PASS}" "${DOMAINS_CSV}" "${ALL_DOMAINS}" "${LIVE_BEHAVIORAL_PASS}" "${PHASE}" ;;
    verify) cmd_verify "${REPO_ROOT}" "${MAX_AGE_SEC}" "${PHASE}" ;;
    self_test) run_self_test ;;
    *)
        echo "FATAL: specify one of --hash, --stamp, --verify, or --self-test" >&2
        usage >&2
        exit 2
        ;;
esac
