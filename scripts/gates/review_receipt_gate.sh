#!/usr/bin/env bash
# review_receipt_gate.sh — SHA256 source-tree binding review attestation gate
# binding source tree SHA256 to zero-finding review and passing local CUDA GPU test.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ACTION=""
REVIEWER=""
FINDINGS=""
CUDA_PASS=""
LIVE_BEHAVIORAL_PASS=""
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
        "  review_receipt_gate.sh --stamp --repo <path> --reviewer <id> --findings <N> --cuda-pass <0|1> --live-behavioral-pass <0|1> (--domains <csv> | --all-domains)" \
        "  review_receipt_gate.sh --verify --repo <path> [--max-age-sec 7200]" \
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

compute_source_tree_hash() {
    local repo="$1" tmp_dir="" list_file="" tree_hash=""
    [[ -d "${repo}" ]] || { echo "FAIL [review_receipt] repo directory not found: ${repo}" >&2; return 1; }
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/rr_hash.XXXXXX")"
    RR_TMP_DIRS+=("${tmp_dir}")
    list_file="${tmp_dir}/files.list"
    {
        [[ -d "${repo}/src" ]] && (cd "${repo}" && find src -type f \( -name '*.v' -o -name '*.c' -o -name '*.h' \))
        [[ -f "${repo}/web/admin.html" ]] && printf '%s\n' "web/admin.html"
        [[ -f "${repo}/web/admin.js" ]] && printf '%s\n' "web/admin.js"
        [[ -d "${repo}/web" ]] && (cd "${repo}" && find web -maxdepth 1 -type f -name '*.css')
        [[ -d "${repo}/tools" ]] && (cd "${repo}" && find tools -type f \( -name '*.v' -o -name '*.c' -o -name '*.h' \))
        [[ -d "${repo}/scripts" ]] && (cd "${repo}" && find scripts -type f ! -name '*.tmp' ! -name '*.log' ! -name '*.pyc')
        [[ -d "${repo}/docs" ]] && (cd "${repo}" && find docs -type f ! -name '*.tmp' ! -name '*.log')
        [[ -d "${repo}/.agents/rules" ]] && (cd "${repo}" && find .agents/rules -type f ! -name '*.tmp' ! -name '*.log')
        [[ -f "${repo}/AGENTS.md" ]] && printf '%s\n' "AGENTS.md"
        [[ -d "${repo}/kernels/cuda" ]] && (cd "${repo}" && find kernels/cuda -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' \))
        [[ -d "${repo}/kernels/include" ]] && (cd "${repo}" && find kernels/include -type f \( -name '*.h' -o -name '*.cuh' \))
        [[ -d "${repo}/kernels" ]] && (cd "${repo}" && find kernels -type f -name '*.c')
        [[ -d "${repo}/tests" ]] && (cd "${repo}" && find tests -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.sh' -o -name '*.json' \))
        if [[ -f "${repo}/Makefile" ]]; then
            printf '%s\n' "Makefile"
        fi
    } | LC_ALL=C sort -u > "${list_file}"
    [[ -s "${list_file}" ]] || { echo "FAIL [review_receipt] no hashable source files found in ${repo}" >&2; return 1; }
    tree_hash="$(
        cd "${repo}"
        xargs -d '\n' sha256sum < "${list_file}" \
            | awk '{ h = $1; sub(/^[^ ]+[ ]+/, ""); print $0 " " h }' \
            | LC_ALL=C sort \
            | sha256sum \
            | awk '{print $1}'
    )"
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
    checklist_hash="$(sha256sum "${checklist_path}" | awk '{print $1}')"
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
    vr_sha="$(sha256sum "${verify_path}" | awk '{print $1}')"
    [[ "${vr_sha}" =~ ^[0-9a-f]{64}$ ]] || { echo "FAIL [review_receipt] invalid verify receipt sha256: '${vr_sha}'" >&2; return 1; }
    printf '%s\n' "${vr_sha}"
}

cmd_stamp() {
    local repo="$1" reviewer="$2" findings="$3" cuda_pass="$4" domains_csv="$5" all_domains="$6" live_pass="$7"
    [[ -n "${reviewer}" ]] || { echo "FATAL: --stamp requires --reviewer <id>" >&2; return 2; }
    [[ -n "${findings}" ]] || { echo "FATAL: --stamp requires --findings <N>" >&2; return 2; }
    [[ -n "${cuda_pass}" ]] || { echo "FATAL: --stamp requires --cuda-pass <0|1>" >&2; return 2; }
    [[ -n "${live_pass}" ]] || { echo "FATAL: --stamp requires --live-behavioral-pass <0|1>" >&2; return 2; }
    [[ "${findings}" -eq 0 ]] || { echo "FAIL [review_receipt] refusing findings_count=${findings} (must be 0)" >&2; return 1; }
    [[ "${cuda_pass}" -eq 1 ]] || { echo "FAIL [review_receipt] refusing cuda-pass=${cuda_pass} (must be 1)" >&2; return 1; }
    [[ "${live_pass}" -eq 1 ]] || { echo "FAIL [review_receipt] refusing live-behavioral-pass=${live_pass} (must be 1)" >&2; return 1; }
    local domains_json="" checklist_hash="" domain_count=0 verify_receipt_sha=""
    domains_json="$(resolve_domains_json "${domains_csv}" "${all_domains}")"
    checklist_hash="$(compute_checklist_hash "${repo}")"
    domain_count="$(jq -r 'length' <<< "${domains_json}")"
    local tree_hash="" now_epoch="" now_utc="" receipt_dir="${repo}/.reviews"
    local receipt_path="${receipt_dir}/latest_review_receipt.json" tmp_path="${receipt_dir}/latest_review_receipt.json.tmp.$$"
    RR_TMP_FILES+=("${tmp_path}")
    tree_hash="$(compute_source_tree_hash "${repo}")"
    verify_receipt_sha="$(verify_bound_verify_receipt "${repo}" "${MAX_AGE_SEC}" "${tree_hash}")"
    now_epoch="$(date +%s)"
    now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mkdir -p "${receipt_dir}"
    jq -n \
        --arg source_tree_sha256 "${tree_hash}" \
        --arg verify_receipt_sha256 "${verify_receipt_sha}" \
        --arg checklist_sha256 "${checklist_hash}" \
        --argjson checklist_domains_checked "${domains_json}" \
        --argjson findings_count 0 \
        --argjson cuda_gpu_test_pass true \
        --argjson live_behavioral_pass true \
        --arg reviewer "${reviewer}" \
        --argjson timestamp_epoch "${now_epoch}" \
        --arg timestamp_utc "${now_utc}" \
        '{source_tree_sha256:$source_tree_sha256,verify_receipt_sha256:$verify_receipt_sha256,checklist_sha256:$checklist_sha256,checklist_domains_checked:$checklist_domains_checked,findings_count:$findings_count,cuda_gpu_test_pass:$cuda_gpu_test_pass,live_behavioral_pass:$live_behavioral_pass,reviewer:$reviewer,timestamp_epoch:$timestamp_epoch,timestamp_utc:$timestamp_utc}' \
        > "${tmp_path}"
    chmod 644 "${tmp_path}"
    mv -f "${tmp_path}" "${receipt_path}"
    echo "PASS [review_receipt] stamped ${receipt_path} (sha256=${tree_hash:0:12}, verify=${verify_receipt_sha:0:12}, checklist=${checklist_hash:0:12}, domains=${domain_count}, live=true, reviewer=${reviewer}, utc=${now_utc})"
}

cmd_verify() {
    local repo="$1" max_age_sec="$2" receipt_path="$1/.reviews/latest_review_receipt.json"
    local live_checklist_hash="" stamped_checklist_hash="" domain_count=0
    local stamped_verify_sha="" live_verify_sha=""
    live_checklist_hash="$(compute_checklist_hash "${repo}")"
    [[ -f "${receipt_path}" ]] || { echo "FAIL [review_receipt] missing receipt: ${receipt_path}" >&2; return 1; }
    jq -e 'type == "object"' >/dev/null 2>&1 < "${receipt_path}" \
        || { echo "FAIL [review_receipt] invalid JSON in ${receipt_path}" >&2; return 1; }
    jq -e '(.findings_count | type == "number") and (.findings_count == 0) and (.findings_count | floor == .)' >/dev/null 2>&1 < "${receipt_path}" \
        || { echo "FAIL [review_receipt] findings_count must be integer 0 in ${receipt_path}" >&2; return 1; }
    jq -e '.cuda_gpu_test_pass == true' >/dev/null 2>&1 < "${receipt_path}" \
        || { echo "FAIL [review_receipt] cuda_gpu_test_pass must be true in ${receipt_path}" >&2; return 1; }
    jq -e '.live_behavioral_pass == true' >/dev/null 2>&1 < "${receipt_path}" \
        || { echo "FAIL [review_receipt] live_behavioral_pass must be true in ${receipt_path}" >&2; return 1; }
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
    echo "PASS [review_receipt] verified (sha256=${live_hash:0:12}, verify=${live_verify_sha:0:12}, checklist=${live_checklist_hash:0:12}, domains=${domain_count}, reviewer=${reviewer}, age=${age_sec}s)"
}

assert_verify_fails() {
    local label="$1" repo="$2" token="$3" out="" rc=0
    set +e
    out="$(bash "${BASH_SOURCE[0]}" --verify --repo "${repo}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || ! grep -qF "${token}" <<< "${out}"; then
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
    if [[ "${rc}" -eq 0 ]] || ! grep -qF "${token}" <<< "${out}"; then
        echo "SELF-TEST FAIL: ${label} did not fail with '${token}' (rc=${rc}): ${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: rejected RED"
}

write_fixture_verify_receipt() {
    local repo="$1" tree_hash="$2" verdict="${3:-GREEN}"
    local now_epoch="" now_utc=""
    now_epoch="$(date +%s)"
    now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mkdir -p "${repo}/.reviews"
    jq -n \
        --arg h "${tree_hash}" \
        --arg v "${verdict}" \
        --argjson ts "${now_epoch}" \
        --arg utc "${now_utc}" \
        '{source_tree_sha256:$h,verdict:$v,compliance_ok:true,tests_ok:true,timestamp_epoch:$ts,timestamp_utc:$utc}' \
        > "${repo}/.reviews/latest_verify_receipt.json"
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

    out="$(bash "${self_bin}" --stamp --repo "${repo}" --reviewer "rev-1" --findings 0 --cuda-pass 1 --live-behavioral-pass 1 --all-domains 2>&1)" \
        || { echo "SELF-TEST FAIL: positive --all-domains stamp failed: ${out}" >&2; return 1; }
    out="$(bash "${self_bin}" --verify --repo "${repo}" --max-age-sec 7200 2>&1)" \
        || { echo "SELF-TEST FAIL: positive --all-domains verify failed: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-all-domains]: valid receipt verified GREEN"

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

    for bad_age in 0 7201 999999; do
        set +e
        out="$(bash "${self_bin}" --verify --repo "${repo}" --max-age-sec "${bad_age}" 2>&1)"
        rc=$?
        set -e
        if [[ "${rc}" -eq 0 ]] || ! grep -qF "1..7200" <<< "${out}"; then
            echo "SELF-TEST FAIL: sabotage-20-max-age-${bad_age} did not fail with '1..7200' (rc=${rc}): ${out}" >&2
            return 1
        fi
        echo "SELF-TEST PASS [sabotage-20-max-age-${bad_age}]: rejected RED"
    done

    echo "SELF-TEST VERDICT: GREEN (1 positive + 39 sabotage RED proofs passed)"
}

case "${ACTION}" in
    hash) compute_source_tree_hash "${REPO_ROOT}" ;;
    stamp) cmd_stamp "${REPO_ROOT}" "${REVIEWER}" "${FINDINGS}" "${CUDA_PASS}" "${DOMAINS_CSV}" "${ALL_DOMAINS}" "${LIVE_BEHAVIORAL_PASS}" ;;
    verify) cmd_verify "${REPO_ROOT}" "${MAX_AGE_SEC}" ;;
    self_test) run_self_test ;;
    *)
        echo "FATAL: specify one of --hash, --stamp, --verify, or --self-test" >&2
        usage >&2
        exit 2
        ;;
esac
