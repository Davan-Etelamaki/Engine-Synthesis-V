#!/usr/bin/env bash
# line_coverage_selftest.sh — Isolated --self-test suite for scripts/check_line_coverage.sh.
# Sourced only when --self-test is passed.
run_line_coverage_selftest() {
    local self_bin="$1"
    pos_rc=0
    sab_rc=0
    pos_out="$(bash "${self_bin}" --target "${TARGET_ARG}" --min-pct 0.1 --top 5 --emit-encounters none 2>&1)" || pos_rc=$?
    sab_rc_out="$(bash "${self_bin}" --target "${TARGET_ARG}" --min-pct 99.9 --top 5 --emit-encounters none 2>&1)" || sab_rc=$?
    if [[ "${pos_rc}" -ne 0 ]] || ! output_has_line_regex "${pos_out}" '^\[PASS\] line coverage '; then
        echo "SELF-TEST FAIL: positive control (--min-pct 0.1) failed (rc=${pos_rc})" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if ! output_has_line_regex "${pos_out}" '^BRANCH_COVERAGE: ' || ! output_has_line_regex "${pos_out}" '^BRANCH_PCT: '; then
        echo "SELF-TEST FAIL: positive control missing BRANCH_COVERAGE:/BRANCH_PCT: output" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if ! output_has_line_regex "${pos_out}" '^\[PASS\] branch coverage '; then
        echo "SELF-TEST FAIL: positive control missing [PASS] branch coverage (fail-closed branch threshold not enforced)" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if [[ "${sab_rc}" -ne 1 ]] || ! output_has_line_regex "${sab_rc_out}" '^\[FAIL\] line coverage '; then
        echo "SELF-TEST FAIL: sabotage control (--min-pct 99.9) did not exit 1 with [FAIL] (rc=${sab_rc})" >&2
        printf '%s\n' "${sab_rc_out}" >&2
        exit 1
    fi
    sab_br_rc=0
    sab_br_out="$(bash "${self_bin}" --target "${TARGET_ARG}" --min-branch-pct 99.9 --top 5 --emit-encounters none 2>&1)" || sab_br_rc=$?
    if [[ "${sab_br_rc}" -ne 1 ]] || ! output_has_line_regex "${sab_br_out}" '^\[FAIL\] branch coverage '; then
        echo "SELF-TEST FAIL: sabotage control (--min-branch-pct 99.9) did not exit 1 with [FAIL] branch coverage (rc=${sab_br_rc})" >&2
        printf '%s\n' "${sab_br_out}" >&2
        exit 1
    fi
    if ! output_has_line_regex "${pos_out}" '^COVERAGE_SCOPE: cuda_device_line=UNMEASURED '; then
        echo "SELF-TEST FAIL: positive control missing explicit CUDA execution-gap report" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi

    # Isolated sabotage repo for unlinked / missing-.gcda / failing-V-test proofs.
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_line_cov_selftest.XXXXXX")"
    st_repo="${TMP_DIR}/repo"
    st_bin="${TMP_DIR}/fake_bin"
    mkdir -p "${st_repo}/scripts/lib/verify_cov" "${st_repo}/kernels/cpu" "${st_repo}/src/diffusion" "${st_repo}/src/server" "${st_bin}"
    cp -f "${self_bin}" "${st_repo}/scripts/check_line_coverage.sh"
    cp -f "${SCRIPT_DIR}/lib/verify_cov/line_coverage_helpers.sh" "${st_repo}/scripts/lib/verify_cov/line_coverage_helpers.sh"
    cp -f "${SCRIPT_DIR}/lib/verify_cov/line_coverage_v_helpers.sh" "${st_repo}/scripts/lib/verify_cov/line_coverage_v_helpers.sh"
    cp -f "${SCRIPT_DIR}/lib/verify_cov/coverage_encounters.sh" "${st_repo}/scripts/lib/verify_cov/coverage_encounters.sh"
    chmod +x "${st_repo}/scripts/check_line_coverage.sh"
    cat > "${st_repo}/kernels/cpu/es_image_ops_cpu.c" <<'EOF'
int es_cov_st_fn(int x) {
    if (x > 0) {
        return x + 1;
    }
    return 0;
}
EOF
    for st_test in \
        "src/diffusion/image_ops_exec_test.v" \
        "src/diffusion/image_ops_edge_test.v" \
        "src/server/image_ops_test.v" \
        "src/diffusion/image_compositing_test.v" \
        "src/diffusion/image_mask_test.v" \
        "src/diffusion/image_context_crop_test.v"; do
        mkdir -p "$(dirname "${st_repo}/${st_test}")"
        : > "${st_repo}/${st_test}"
    done
    # Dynamic mapping derives test files from production C symbols (never a
    # hardcoded op/test list), so the fixture test must reference the symbol.
    printf 'module diffusion\n\nfn C.es_cov_st_fn(x int) int\n\nfn test_uses_cov() {\n\tassert C.es_cov_st_fn(1) == 2\n}\n' \
        > "${st_repo}/src/diffusion/image_ops_exec_test.v"
    cat > "${st_bin}/v" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
case "${ES_ST_FAKE_V_MODE:-}" in
    unlinked)
        exit 0
        ;;
    no_gcda)
        if [[ -n "${ES_COV_LINK_FLAG:-}" ]]; then
            : > "${ES_COV_LINK_FLAG}"
        fi
        exit 0
        ;;
    fail)
        echo "simulated v test failure" >&2
        exit 1
        ;;
    *)
        echo "invalid fake v mode: ${ES_ST_FAKE_V_MODE:-}" >&2
        exit 2
        ;;
esac
EOF
    chmod +x "${st_bin}/v"

    st_unlinked_rc=0
    st_unlinked_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=unlinked bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_unlinked_rc=$?
    if [[ "${st_unlinked_rc}" -ne 1 ]] || ! output_has_line_regex "${st_unlinked_out}" '^FATAL: missing .*gcda artifacts'; then
        echo "SELF-TEST FAIL: sabotage control (unlinked test) did not exit 1 with FATAL missing-gcda error (rc=${st_unlinked_rc})" >&2
        printf '%s\n' "${st_unlinked_out}" >&2
        exit 1
    fi

    st_nogcda_rc=0
    st_nogcda_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=no_gcda bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_nogcda_rc=$?
    if [[ "${st_nogcda_rc}" -ne 1 ]] || ! output_has_line_regex "${st_nogcda_out}" '^FATAL: missing .*gcda artifacts'; then
        echo "SELF-TEST FAIL: sabotage control (missing .gcda) did not exit 1 with FATAL missing-.gcda error (rc=${st_nogcda_rc})" >&2
        printf '%s\n' "${st_nogcda_out}" >&2
        exit 1
    fi

    st_vfail_rc=0
    st_vfail_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=fail bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_vfail_rc=$?
    if [[ "${st_vfail_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vfail_out}" '^FATAL: coverage test run failed:'; then
        echo "SELF-TEST FAIL: sabotage control (failing V test) did not exit 1 with FATAL test failure (rc=${st_vfail_rc})" >&2
        printf '%s\n' "${st_vfail_out}" >&2
        exit 1
    fi

    # Real V line coverage measurement (`v -coverage <dir>`) positive + sabotage proof.
    mkdir -p "${st_repo}/src/vtiny"
    cat > "${st_repo}/v.mod" <<'EOF'
Module {
    name: 'vtiny'
    version: '0.1.0'
}
EOF
    cat > "${st_repo}/src/vtiny/add.v" <<'EOF'
module vtiny

pub fn add(a int, b int) int {
	if a > b {
		return a
	}
	return b
}
EOF
    cat > "${st_repo}/src/vtiny/add_test.v" <<'EOF'
module vtiny

fn test_add() {
	assert add(1, 2) == 2
}
EOF
    st_vcov_rc=0
    st_vcov_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v --min-v-pct 1.0 2>&1)" || st_vcov_rc=$?
    if [[ "${st_vcov_rc}" -ne 0 ]] || ! output_has_line_regex "${st_vcov_out}" '^V_COVERAGE_PCT: ' || ! output_has_line_regex "${st_vcov_out}" '^\[PASS\] v line coverage '; then
        echo "SELF-TEST FAIL: V line coverage positive control failed (rc=${st_vcov_rc})" >&2
        printf '%s\n' "${st_vcov_out}" >&2
        exit 1
    fi
    cat > "${st_repo}/src/vtiny/bad_test.v" <<'EOF'
module vtiny

fn test_bad() {
	assert add(1, 2) == 999
}
EOF
    st_vfail2_rc=0
    st_vfail2_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/bad_test.v 2>&1)" || st_vfail2_rc=$?
    if [[ "${st_vfail2_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vfail2_out}" '^FATAL: V coverage test failed'; then
        echo "SELF-TEST FAIL: V coverage failing-test sabotage did not exit 1 with FATAL V coverage test failed (rc=${st_vfail2_rc})" >&2
        printf '%s\n' "${st_vfail2_out}" >&2
        exit 1
    fi
    st_vthresh_rc=0
    st_vthresh_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v --min-v-pct 99.9 2>&1)" || st_vthresh_rc=$?
    if [[ "${st_vthresh_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vthresh_out}" '^\[FAIL\] v line coverage '; then
        echo "SELF-TEST FAIL: V coverage threshold sabotage did not exit 1 with [FAIL] v line coverage (rc=${st_vthresh_rc})" >&2
        printf '%s\n' "${st_vthresh_out}" >&2
        exit 1
    fi
    st_vmissing_rc=0
    st_vmissing_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=unlinked bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v --emit-encounters none 2>&1)" || st_vmissing_rc=$?
    if [[ "${st_vmissing_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vmissing_out}" '^FATAL: V coverage instrumentation produced no counters/meta'; then
        echo "SELF-TEST FAIL: V coverage missing-counters sabotage did not exit 1 (rc=${st_vmissing_rc})" >&2
        printf '%s\n' "${st_vmissing_out}" >&2
        exit 1
    fi

    # Positive + incremental merge + #line mapping + sabotage proof for --emit-encounters.
    st_enc_json="${TMP_DIR}/encounters_merge.json"
    st_enc1_rc=0
    st_enc1_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v --emit-encounters "${st_enc_json}" --suite suite_alpha 2>&1)" || st_enc1_rc=$?
    if [[ "${st_enc1_rc}" -ne 0 ]] || [[ ! -f "${st_enc_json}" ]]; then
        echo "SELF-TEST FAIL: --emit-encounters run 1 failed (rc=${st_enc1_rc})" >&2
        printf '%s\n' "${st_enc1_out}" >&2
        exit 1
    fi
    if ! jq -e '
        .schema_version == 1 and
        .suite == "suite_alpha" and
        (.generated_at_ms | type == "number" and . > 0) and
        ([.files[] | select(.file == "src/vtiny/add.v")] | length == 1) and
        ([.files[] | select(.file == "src/vtiny/add.v")][0] |
            .covered_lines > 0 and
            .executable_lines >= .covered_lines and
            (.covered_line_ranges | length > 0) and
            (.uncovered_ranges | length > 0) and
            .suites == ["suite_alpha"] and
            .last_hit_ms > 0
        )
    ' "${st_enc_json}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --emit-encounters run 1 JSON schema/content invalid" >&2
        cat "${st_enc_json}" >&2
        exit 1
    fi
    st_cov1="$(jq -r '[.files[] | select(.file == "src/vtiny/add.v")][0].covered_lines' "${st_enc_json}")"
    st_hit1="$(jq -r '[.files[] | select(.file == "src/vtiny/add.v")][0].last_hit_ms' "${st_enc_json}")"

    cat > "${st_repo}/src/vtiny/add_hi_test.v" <<'EOF'
module vtiny

fn test_add_hi() {
	assert add(5, 2) == 5
}
EOF
    st_enc2_rc=0
    st_enc2_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_hi_test.v --emit-encounters "${st_enc_json}" --suite suite_beta 2>&1)" || st_enc2_rc=$?
    if [[ "${st_enc2_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL: --emit-encounters incremental merge run 2 failed (rc=${st_enc2_rc})" >&2
        printf '%s\n' "${st_enc2_out}" >&2
        exit 1
    fi
    if ! jq -e --argjson prev_cov "${st_cov1}" --argjson prev_hit "${st_hit1}" '
        .schema_version == 1 and
        .suite == "suite_beta" and
        ([.files[] | select(.file == "src/vtiny/add.v")][0] |
            .covered_lines > $prev_cov and
            .suites == ["suite_alpha", "suite_beta"] and
            .last_hit_ms >= $prev_hit
        )
    ' "${st_enc_json}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --emit-encounters incremental merge did not union covered lines/suites" >&2
        cat "${st_enc_json}" >&2
        exit 1
    fi

    # Verify #line directive mapping from generated C .gcov back to .v source paths and line numbers.
    st_gcov_fixture="${TMP_DIR}/v_gen.c.gcov"
    st_gcov_tsv="${TMP_DIR}/v_gen.tsv"
    st_gcov_json="${TMP_DIR}/v_gen_encounters.json"
    cat > "${st_gcov_fixture}" <<EOF
        -:    0:Source:${st_repo}/build/v_gen.c
        -:    1:#include <stdio.h>
        -:    2:#line 10 "${st_repo}/src/vtiny/add.v"
        3:    3:int vtiny__add(int a, int b) {
        3:    4:    if (a > b) {
branch  0 taken 0 (fallthrough)
branch  1 taken 3
    #####:    5:        return a;
        -:    6:    }
        3:    7:    return b;
        -:    8:}
        -:    9:#line 50 "/usr/include/stdio.h"
        1:   10:int ext_hdr_fn(void) { return 0; }
EOF
    extract_gcov_encounters_tsv "${st_gcov_fixture}" "build/v_gen.c" "${st_repo}" "${st_gcov_tsv}"
    merge_and_emit_coverage_encounters "${st_gcov_json}" "gcov_line_map" "$(date +%s%3N)" "${st_gcov_tsv}"
    if ! jq -e '
        .schema_version == 1 and
        (.files | length == 1) and
        .files[0].file == "src/vtiny/add.v" and
        .files[0].covered_lines == 3 and
        .files[0].executable_lines == 4 and
        .files[0].covered_line_ranges == ["10-11", "14"] and
        .files[0].uncovered_ranges == ["12"] and
        .files[0].covered_branches == 1 and
        .files[0].total_branches == 2 and
        .files[0].branch_pct == 50
    ' "${st_gcov_json}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: #line directive mapping from generated C .gcov to .v failed" >&2
        cat "${st_gcov_json}" >&2
        exit 1
    fi

    # Sabotage RED proof: corrupt existing encounters JSON must fail closed.
    st_bad_json="${TMP_DIR}/corrupt_encounters.json"
    printf '{not valid json\n' > "${st_bad_json}"
    st_bad_rc=0
    st_bad_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v --emit-encounters "${st_bad_json}" --suite suite_bad 2>&1)" || st_bad_rc=$?
    if [[ "${st_bad_rc}" -eq 0 ]] || ! output_has_line_regex "${st_bad_out}" '^FATAL: invalid or incompatible existing coverage encounters JSON:'; then
        echo "SELF-TEST FAIL: sabotage control (corrupt encounters JSON) did not fail closed (rc=${st_bad_rc})" >&2
        printf '%s\n' "${st_bad_out}" >&2
        exit 1
    fi

    # Concurrency proof: two simultaneous processes sharing GCOV_PREFIX under
    # -fprofile-update=atomic must accumulate both branches without losing counts.
    local conc_dir="${TMP_DIR}/conc_gcda"
    mkdir -p "${conc_dir}/prefix"
    cat > "${conc_dir}/branch2.c" <<'EOF'
#include <stdlib.h>
int main(int argc, char **argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0;
    int acc = 0;
    for (int i = 0; i < 50; i++) {
        if (mode == 0) {
            acc += 1;
        } else {
            acc += 2;
        }
    }
    return (acc > 0) ? 0 : 1;
}
EOF
    gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic -c "${conc_dir}/branch2.c" -o "${conc_dir}/branch2.o"
    gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic "${conc_dir}/branch2.o" -o "${conc_dir}/branch2"
    ( GCOV_PREFIX="${conc_dir}/prefix" GCOV_PREFIX_STRIP=0 "${conc_dir}/branch2" 0 ) &
    local cp1=$!
    ( GCOV_PREFIX="${conc_dir}/prefix" GCOV_PREFIX_STRIP=0 "${conc_dir}/branch2" 1 ) &
    local cp2=$!
    wait "${cp1}" "${cp2}"
    local conc_gcda=""
    conc_gcda="$(first_entry_named "${conc_dir}/prefix" "branch2.gcda")"
    if [[ -z "${conc_gcda}" || ! -f "${conc_gcda}" ]]; then
        echo "SELF-TEST FAIL: shared GCOV_PREFIX concurrency proof produced no branch2.gcda" >&2
        exit 1
    fi
    mv -f "${conc_gcda}" "${conc_dir}/branch2.gcda"
    ( cd "${conc_dir}" && gcov -b -o "${conc_dir}" "${conc_dir}/branch2.c" > "${conc_dir}/gcov.out" 2>&1 )
    if ! grep -q '50:.*acc += 1;' "${conc_dir}/branch2.c.gcov" || ! grep -q '50:.*acc += 2;' "${conc_dir}/branch2.c.gcov"; then
        echo "SELF-TEST FAIL: shared GCOV_PREFIX concurrency proof lost counts (expected 50 on both branches)" >&2
        cat "${conc_dir}/branch2.c.gcov" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [positive]: concurrent shared GCOV_PREFIX accumulated 50+50 hits under -fprofile-update=atomic"

    # Standalone multi-target ES_COV_TARGET_MAP proof (does not invoke es_test_runner or --target all).
    local mt_dir="${TMP_DIR}/mt_cov_map"
    local mt_cw_dir="${mt_dir}/cw"
    local mt_linked="${mt_dir}/linked"
    local mt_gcda="${mt_dir}/gcda"
    mkdir -p "${mt_dir}" "${mt_linked}" "${mt_gcda}"
    resolve_cov_toolchain
    ensure_cov_wrap "${mt_cw_dir}"
    local mt_wrap="${mt_cw_dir}/cov_wrap.sh"
    cat > "${mt_dir}/t_alpha.c" <<'EOF'
int alpha_fn(int x) {
    if (x == 0) {
        return 11;
    }
    return 22;
}
EOF
    cat > "${mt_dir}/t_beta.c" <<'EOF'
int beta_fn(int x) {
    if (x > 0) {
        return 33;
    }
    return 44;
}
EOF
    cat > "${mt_dir}/t_gamma.c" <<'EOF'
int gamma_fn(void) { return 55; }
EOF
    cat > "${mt_dir}/mt_main.c" <<'EOF'
int alpha_fn(int x);
int beta_fn(int x);
int main(void) {
    return (alpha_fn(0) == 11 && beta_fn(1) == 33) ? 0 : 1;
}
EOF
    gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic -c "${mt_dir}/t_alpha.c" -o "${mt_dir}/t_alpha.o"
    gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic -c "${mt_dir}/t_beta.c" -o "${mt_dir}/t_beta.o"
    gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic -c "${mt_dir}/t_gamma.c" -o "${mt_dir}/t_gamma.o"
    printf 't_alpha|%s/t_alpha.c|%s/t_alpha.o\n' "${mt_dir}" "${mt_dir}" > "${mt_dir}/tmap.txt"
    printf 't_beta|%s/t_beta.c|%s/t_beta.o\n' "${mt_dir}" "${mt_dir}" >> "${mt_dir}/tmap.txt"
    printf 't_gamma|%s/t_gamma.c|%s/t_gamma.o\n' "${mt_dir}" "${mt_dir}" >> "${mt_dir}/tmap.txt"
    ES_COV_TARGET_MAP="${mt_dir}/tmap.txt" \
    ES_COV_LINKED_DIR="${mt_linked}" \
    ES_COV_LINK_CC="${COV_LINK_CC}" \
    ES_COV_GCOV_LINK_ARG="${COV_GCOV_LINK_ARG}" \
    ES_COV_LLD_FLAG="${COV_LLD_FLAG}" \
    ES_COV_CCACHE_BIN="${COV_CCACHE_BIN}" \
        "${mt_wrap}" "${mt_dir}/mt_main.c" -x c "${mt_dir}/t_alpha.c" -x c "${mt_dir}/t_beta.c" -o "${mt_dir}/mt_bin"
    if [[ ! -f "${mt_linked}/t_alpha.linked" || ! -f "${mt_linked}/t_beta.linked" ]]; then
        echo "SELF-TEST FAIL: ES_COV_TARGET_MAP missing expected .linked marker for t_alpha/t_beta" >&2
        exit 1
    fi
    if [[ -f "${mt_linked}/t_gamma.linked" ]]; then
        echo "SELF-TEST FAIL: ES_COV_TARGET_MAP sabotage — omitted t_gamma unexpectedly produced .linked marker" >&2
        exit 1
    fi
    GCOV_PREFIX="${mt_gcda}" GCOV_PREFIX_STRIP=0 "${mt_dir}/mt_bin"
    local a_gcda="" b_gcda=""
    a_gcda="$(first_entry_named "${mt_gcda}" "t_alpha.gcda")"
    b_gcda="$(first_entry_named "${mt_gcda}" "t_beta.gcda")"
    if [[ -z "${a_gcda}" || -z "${b_gcda}" ]]; then
        echo "SELF-TEST FAIL: ES_COV_TARGET_MAP did not emit both t_alpha.gcda and t_beta.gcda" >&2
        exit 1
    fi
    mv -f "${a_gcda}" "${mt_dir}/t_alpha.gcda"
    mv -f "${b_gcda}" "${mt_dir}/t_beta.gcda"
    ( cd "${mt_dir}" && gcov -b -o "${mt_dir}" "${mt_dir}/t_alpha.c" "${mt_dir}/t_beta.c" > "${mt_dir}/gcov.out" 2>&1 )
    if ! grep -q '1:.*return 11;' "${mt_dir}/t_alpha.c.gcov" || ! grep -q '#####:.*return 22;' "${mt_dir}/t_alpha.c.gcov" \
        || ! grep -q '1:.*return 33;' "${mt_dir}/t_beta.c.gcov" || ! grep -q '#####:.*return 44;' "${mt_dir}/t_beta.c.gcov"; then
        echo "SELF-TEST FAIL: ES_COV_TARGET_MAP gcov -b hit counts mismatch" >&2
        cat "${mt_dir}/t_alpha.c.gcov" "${mt_dir}/t_beta.c.gcov" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [positive+sabotage]: ES_COV_TARGET_MAP (-x c drop, link_cc=${COV_LINK_CC}, gcov -b 1/##### counts, omitted t_gamma .linked absent)"

    echo "SELF-TEST PASS [positive]: --min-pct 0.1 exited 0 (LINE_COVERAGE + BRANCH_COVERAGE + BRANCH_PCT + [PASS] branch coverage + explicit CUDA gap report)"
    echo "SELF-TEST PASS [sabotage]: --min-pct 99.9 exited 1"
    echo "SELF-TEST PASS [sabotage]: --min-branch-pct 99.9 exited 1 ([FAIL] branch coverage)"
    echo "SELF-TEST PASS [positive]: real V -coverage line measurement exited 0 (V_COVERAGE_PCT)"
    echo "SELF-TEST PASS [positive]: --emit-encounters emitted valid JSON and incrementally merged suites/covered lines"
    echo "SELF-TEST PASS [positive]: #line directive mapping attributed generated C gcov lines/branches to .v paths"
    echo "SELF-TEST PASS [sabotage]: corrupt existing encounters JSON failed closed (exit != 0)"
    echo "SELF-TEST PASS [sabotage]: failing V coverage test exited 1"
    echo "SELF-TEST PASS [sabotage]: V coverage threshold 99.9% exited 1"
    echo "SELF-TEST PASS [sabotage]: unlinked test exited 1"
    echo "SELF-TEST PASS [sabotage]: missing .gcda exited 1"
    echo "SELF-TEST PASS [sabotage]: V coverage run without counters/meta exited 1"
    echo "SELF-TEST PASS [sabotage]: failing V test exited 1"
    echo "SELF-TEST VERDICT: GREEN"
}
