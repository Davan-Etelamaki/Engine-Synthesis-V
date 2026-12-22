#!/usr/bin/env bash
# release_risk_gate.sh — fail-closed pre-deploy risk-assessment gate.
# Verifies clean tracked git tree, fresh GREEN verify receipt, valid review
# receipt (via review_receipt_gate.sh), and absence of rejected quick-op IDs
# in web/admin.js before permitting deployment.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ACTION="check"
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
        "  release_risk_gate.sh [--repo <path>]" \
        "  release_risk_gate.sh --self-test"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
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
    if [[ -f "${repo}/scripts/gates/review_receipt_gate.sh" ]]; then
        printf '%s\n' "${repo}/scripts/gates/review_receipt_gate.sh"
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

cmd_check() {
    local repo="$1" allow_dirty="$2"
    local repo_real=""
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

    # 1. Clean tracked git tree (untracked files allowed; any tracked modification/deletion/staging blocks).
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
                printf '%s\n' "${dirty_tracked}" | sed 's/^/  /' >&2
            fi
        fi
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
        rr_out="$(bash "${rr_gate}" --verify --repo "${repo_real}" 2>&1)"
        rr_rc=$?
        set -e
        if [[ "${rr_rc}" -ne 0 ]]; then
            record_blocker "review_receipt_gate.sh --verify failed (rc=${rr_rc}): ${rr_out}"
        fi
    fi

    # 4. No stale/rejected op IDs in web/admin.js.
    local admin_js="${repo_real}/web/admin.js"
    if [[ -f "${admin_js}" ]]; then
        local bad_ops=("tone.shadows_highlights" "fx.unsharp_mask" "sel.cutout")
        local op="" hit=""
        for op in "${bad_ops[@]}"; do
            hit="$(grep -nF "${op}" "${admin_js}" 2>/dev/null || true)"
            if [[ -n "${hit}" ]]; then
                record_blocker "rejected stale quick-op '${op}' present in web/admin.js:"
                printf '%s\n' "${hit}" | sed 's/^/  /' >&2
            fi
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
    if ! grep -qF "${token}" <<< "${out}"; then
        echo "SELF-TEST FAIL [${label}]: missing token '${token}' in output: ${out}" >&2
        return 1
    fi
    if ! grep -qF "VERDICT: RED (risk_blockers=" <<< "${out}"; then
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

    mkdir -p "${repo}/src" "${repo}/web" "${repo}/.agents/rules" "${repo}/scripts/gates"
    cp -f "${rr_gate}" "${repo}/scripts/gates/review_receipt_gate.sh"
    chmod +x "${repo}/scripts/gates/review_receipt_gate.sh"
    printf 'fn main() {}\n' > "${repo}/src/main.v"
    printf '<html></html>\n' > "${repo}/web/admin.html"
    printf 'const ops = ["tone.exposure"];\n' > "${repo}/web/admin.js"
    printf '# Checklist\n- 1_diff_hygiene\n- 8_release_protocol\n' > "${repo}/.agents/rules/orchestrator-review.md"

    git -C "${repo}" init -q
    git -C "${repo}" config user.email "selftest@example.org"
    git -C "${repo}" config user.name "Self Test"
    git -C "${repo}" add -A
    git -C "${repo}" commit -q -m "fixture"

    tree_hash="$(bash "${repo}/scripts/gates/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null

    # Positive control: clean repo + fresh GREEN verify + valid review + clean admin.js.
    out="$(bash "${self_bin}" --repo "${repo}" 2>&1)" \
        || { echo "SELF-TEST FAIL [positive]: expected GREEN, got: ${out}" >&2; return 1; }
    grep -qF "VERDICT: GREEN (risk_blockers=0)" <<< "${out}" \
        || { echo "SELF-TEST FAIL [positive]: missing GREEN verdict: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-green]: VERDICT: GREEN (risk_blockers=0)"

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

    # Sabotage 3: missing/non-zero-findings review receipt.
    rm -f "${repo}/.reviews/latest_review_receipt.json"
    assert_check_fails "sabotage-3a-missing-review-receipt" "${repo}" "missing review receipt"
    bash "${repo}/scripts/gates/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    jq '.findings_count = 2' "${repo}/.reviews/latest_review_receipt.json" > "${repo}/.reviews/rr.tmp"
    mv -f "${repo}/.reviews/rr.tmp" "${repo}/.reviews/latest_review_receipt.json"
    assert_check_fails "sabotage-3b-nonzero-findings" "${repo}" "review_receipt_gate.sh --verify failed"
    bash "${repo}/scripts/gates/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null

    # Sabotage 4: stale rejected quick-op in web/admin.js.
    printf 'const ops = ["tone.shadows_highlights", "fx.unsharp_mask", "sel.cutout"];\n' > "${repo}/web/admin.js"
    tree_hash="$(bash "${repo}/scripts/gates/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/review_receipt_gate.sh" --stamp \
        --repo "${repo}" --reviewer "selftest" --findings 0 \
        --cuda-pass 1 --live-behavioral-pass 1 --all-domains >/dev/null
    assert_check_fails "sabotage-4-stale-quick-op" "${repo}" "rejected stale quick-op"
    git -C "${repo}" checkout -q -- web/admin.js
    tree_hash="$(bash "${repo}/scripts/gates/review_receipt_gate.sh" --hash --repo "${repo}")"
    write_valid_verify_receipt "${repo}" "${tree_hash}" "GREEN"
    bash "${repo}/scripts/gates/review_receipt_gate.sh" --stamp \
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
    if [[ "${ad_rc}" -eq 0 ]] || ! grep -qF "restricted strictly to --self-test" <<< "${ad_out}"; then
        echo "SELF-TEST FAIL [sabotage-9-allow-dirty-outside-selftest]: expected refusal (rc=${ad_rc}): ${ad_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-9-allow-dirty-outside-selftest]: rejected RED"

    echo "SELF-TEST VERDICT: GREEN (1 positive + 9 sabotage categories / 15 RED proofs passed)"
}

case "${ACTION}" in
    check) cmd_check "${REPO_ROOT}" "${ALLOW_DIRTY}" ;;
    self_test) run_self_test ;;
    *)
        echo "FATAL: invalid action: ${ACTION}" >&2
        exit 2
        ;;
esac
