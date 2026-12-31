#!/usr/bin/env bash
# Scope: self-test harness for review_receipt_gate.sh (positive controls and
# sabotage RED proofs). Sourced exclusively by review_receipt_gate.sh when
# invoked with --self-test. Pure bash (zero dynamic interpreters).

: "${RR_SELF_BIN:?RR_SELF_BIN must be set by review_receipt_gate.sh}"

assert_verify_fails() {
    local label="$1" repo="$2" token="$3" out="" rc=0
    set +e
    out="$(bash "${RR_SELF_BIN}" --verify --repo "${repo}" 2>&1)"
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
    out="$(bash "${RR_SELF_BIN}" --stamp "$@" 2>&1)"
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
    local self_bin="${RR_SELF_BIN}" base_tmp="" out="" rc=0 tree_hash=""
    base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/rr_gate_selftest.XXXXXX")"
    RR_TMP_DIRS+=("${base_tmp}")
    local repo="${base_tmp}/repo"
    mkdir -p "${repo}/src/diffusion" "${repo}/web/admin/assets/js" "${repo}/kernels/cuda" "${repo}/kernels/include" "${repo}/tests/cuda" "${repo}/scripts/bench" "${repo}/docs" "${repo}/tools" "${repo}/.agents/rules" "${repo}/.githooks"
    printf 'fn main() {}\n' > "${repo}/src/diffusion/main.v"
    printf 'int src_stub(void) { return 0; }\n' > "${repo}/src/diffusion/stub.c"
    printf 'int src_hdr(void);\n' > "${repo}/src/diffusion/hdr.h"
    printf '<html></html>\n' > "${repo}/web/admin.html"
    printf 'function ok() { return 1; }\n' > "${repo}/web/admin.js"
    printf 'body { margin: 0; }\n' > "${repo}/web/admin.css"
    printf 'export function nestedOk() { return 1; }\n' > "${repo}/web/admin/assets/js/app.js"
    printf 'Module { name: "fixture" }\n' > "${repo}/v.mod"
    printf '#!/usr/bin/env bash\nexit 0\n' > "${repo}/.githooks/pre-commit"
    printf '{"hooks":{}}\n' > "${repo}/.agents/hooks.json"
    printf 'fn tool_main() {}\n' > "${repo}/tools/tool.v"
    printf '#!/usr/bin/env bash\necho ok\n' > "${repo}/scripts/helper.sh"
    printf 'legacy_item_1\n' > "${repo}/scripts/legacy.baseline"
    printf '{"floor_ms": 10}\n' > "${repo}/scripts/bench/floors.json"
    printf '# helper manifest\n' > "${repo}/scripts/manifest.txt"
    printf '# Repo Doc\n' > "${repo}/docs/spec.md"
    printf '# Agents\n' > "${repo}/AGENTS.md"
    printf '__global__ void k() {}\n' > "${repo}/kernels/cuda/k.cu"
    printf 'int k_host(void) { return 0; }\n' > "${repo}/kernels/cuda/k_host.cpp"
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
        set +e
        out="$(bash "${self_bin}" --verify --phase pre-swap --repo "${repo}" 2>&1)"
        rc=$?
        set -e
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
    printf 'int k_host(void) { return 1; }\n' > "${repo}/kernels/cuda/k_host.cpp"
    assert_verify_fails "sabotage-2b-dirty-cuda-cpp" "${repo}" "mismatch"
    printf 'int k_host(void) { return 0; }\n' > "${repo}/kernels/cuda/k_host.cpp"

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

    # Sabotage newly covered hash inputs: nested web/admin/**, v.mod, .githooks/*, .agents/hooks.json.
    printf 'export function nestedOk() { return 2; }\n' > "${repo}/web/admin/assets/js/app.js"
    assert_verify_fails "sabotage-28b-dirty-web-admin-nested" "${repo}" "mismatch"
    printf 'export function nestedOk() { return 1; }\n' > "${repo}/web/admin/assets/js/app.js"

    printf 'Module { name: "tampered" }\n' > "${repo}/v.mod"
    assert_verify_fails "sabotage-28c-dirty-v-mod" "${repo}" "mismatch"
    printf 'Module { name: "fixture" }\n' > "${repo}/v.mod"

    printf '#!/usr/bin/env bash\nexit 1\n' > "${repo}/.githooks/pre-commit"
    assert_verify_fails "sabotage-28d-dirty-githook" "${repo}" "mismatch"
    printf '#!/usr/bin/env bash\nexit 0\n' > "${repo}/.githooks/pre-commit"

    printf '{"hooks":{"tampered":true}}\n' > "${repo}/.agents/hooks.json"
    assert_verify_fails "sabotage-28e-dirty-agents-hooks-json" "${repo}" "mismatch"
    printf '{"hooks":{}}\n' > "${repo}/.agents/hooks.json"

    # Positive: .git dir, .git regular gitfile, and empty dir under web/admin must not change source_tree_sha256.
    mkdir -p "${repo}/web/admin/.git" "${repo}/web/admin/empty_dir"
    printf '[core]\n' > "${repo}/web/admin/.git/config"
    printf 'gitdir: /nonexistent\n' > "${repo}/web/admin/assets/js/.git"
    out="$(bash "${self_bin}" --verify --repo "${repo}" --max-age-sec 7200 2>&1)" \
        || { echo "SELF-TEST FAIL: positive-skip-web-admin-git invalidated receipt: ${out}" >&2; return 1; }
    rm -rf "${repo}/web/admin/.git" "${repo}/web/admin/empty_dir" "${repo}/web/admin/assets/js/.git"
    echo "SELF-TEST PASS [positive-skip-web-admin-git]: skipped .git dir/gitfile and empty dir cleanly"

    # Sabotage: temp files, filenames with spaces, nested .githooks subdirs, symlinks, and unreadable dirs fail closed.
    printf 'scratch\n' > "${repo}/web/admin/assets/js/scratch.tmp"
    assert_verify_fails "sabotage-28f-web-admin-tmp-hashed" "${repo}" "mismatch"
    rm -f "${repo}/web/admin/assets/js/scratch.tmp"

    printf 'export const s = 1;\n' > "${repo}/web/admin/assets/js/space mod.js"
    local h_sp1="" h_sp2=""
    h_sp1="$(bash "${self_bin}" --hash --repo "${repo}")"
    printf 'export const s = 2;\n' > "${repo}/web/admin/assets/js/space mod.js"
    h_sp2="$(bash "${self_bin}" --hash --repo "${repo}")"
    [[ "${h_sp1}" != "${h_sp2}" ]] || { echo "SELF-TEST FAIL: space filename edit did not change hash" >&2; return 1; }
    rm -f "${repo}/web/admin/assets/js/space mod.js"
    echo "SELF-TEST PASS [sabotage-28g-dirty-space-filename]: rejected RED"

    mkdir -p "${repo}/.githooks/sub"
    printf '#!/usr/bin/env bash\nexit 0\n' > "${repo}/.githooks/sub/helper"
    h_sp1="$(bash "${self_bin}" --hash --repo "${repo}")"
    printf '#!/usr/bin/env bash\nexit 1\n' > "${repo}/.githooks/sub/helper"
    h_sp2="$(bash "${self_bin}" --hash --repo "${repo}")"
    [[ "${h_sp1}" != "${h_sp2}" ]] || { echo "SELF-TEST FAIL: nested githook edit did not change hash" >&2; return 1; }
    rm -rf "${repo}/.githooks/sub"
    echo "SELF-TEST PASS [sabotage-28h-dirty-nested-githook]: rejected RED"

    ln -s "app.js" "${repo}/web/admin/assets/js/link.js"
    assert_verify_fails "sabotage-28i-symlink-web-admin" "${repo}" "symlink not allowed: web/admin/assets/js/link.js"
    rm -f "${repo}/web/admin/assets/js/link.js"

    mv "${repo}/v.mod" "${repo}/v.mod.bak"
    ln -s "v.mod.bak" "${repo}/v.mod"
    assert_verify_fails "sabotage-28j-symlink-v-mod" "${repo}" "symlink not allowed: v.mod"
    rm -f "${repo}/v.mod" && mv "${repo}/v.mod.bak" "${repo}/v.mod"

    mkdir -p "${repo}/web/admin/unreadable"
    chmod 000 "${repo}/web/admin/unreadable"
    assert_verify_fails "sabotage-28k-unreadable-web-admin-dir" "${repo}" "unreadable or non-traversable directory"
    chmod 755 "${repo}/web/admin/unreadable" && rm -rf "${repo}/web/admin/unreadable"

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

    echo "SELF-TEST VERDICT: GREEN (4 positives + 92 sabotage RED proofs passed)"
}
