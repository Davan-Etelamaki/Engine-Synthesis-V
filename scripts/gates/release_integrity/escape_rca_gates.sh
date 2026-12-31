#!/usr/bin/env bash
# escape_rca_gates.sh — Regression gates codified from escaped production RCAs:
#   A. arena_bounded_reusable_chunks: GpuArenaBlock reusable chunks + Qwen KV not * cfg.num_layers + tests
#   B. preproc_readiness_contract: server/UI share readiness fields and universal CN exemptions (union/fun/promax)
#   C. cross_surface_enum_parity: prompt-assist plan enums match web/admin.html (no dead/unwired enums)
#   D. local_cuda_test_enforced: fast_verify.sh links local CUDA lib with -d cuda + LD_PRELOAD or fails closed
#   E. sd15_real_head_dim_gpu_parity: SD1.5 real-head-dim GPU test exists and is wired in fast_verify.sh
#   F. inpaint_full_res_target_dims: engine.v edit() resizes init_px to target stage dims before crop_box
#   G. recursive_ai_edit_pass_cap_parity: HTML/JS/server allow >=20 passes, review_edit defaults satisfied=false, no canvas auto-overwrite
#   H. prompt_assist_no_thinking_truncation: reasoning_effort="none", no response_format, fail-closed empty/length/reasoning checks
#   I. ai_edit_chat_and_textarea_contract: multi-row textarea + chat UI/JS/server feedback wiring
#   J. ai_edit_compositional_refs_contract: named refs, save/composite ops, base_image, mask/CN wiring
#   K. prompt_assist_robust_json_extract_and_retry: balanced JSON extract, sanitizer, parse_error, retry on parse failure
#   L. ref_schema_ui_exl3_and_qwen_forwarding: plan/ref schema, UI payload.strength, EXL3 mul24, Qwen ...req.base, mask_feather=0
#   M. no_f64_hash_truncation_and_no_stale_exempts: zero f64(*hash*) precision truncation in non-test src/ + zero EXEMPT_STALE markers in scripts/gates/
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATE_MAIN_SCRIPT="${BASH_SOURCE[0]}"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
GATE_TMP_DIRS=()

cleanup_exit() {
    local rc=$? d
    for d in "${GATE_TMP_DIRS[@]}"; do
        if [[ -n "${d}" && -d "${d}" ]]; then
            rm -rf "${d}"
        fi
    done
    return "${rc}"
}
trap cleanup_exit EXIT

usage() {
    printf '%s\n' \
        "Usage: escape_rca_gates.sh [--repo <path>] [--self-test]" \
        "  --repo <path>  Repository root to scan (default: parent of scripts/gates/)" \
        "  --self-test    Run 1 positive + 31 sabotage RED fixtures + Check M (1 positive + 5 sabotage RED)" \
        "  -h, --help     Show this help"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            usage
            exit 0 ;;
        *)
            echo "FATAL: unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

ensure_escape_rca_scanner() {
    if [[ -n "${ES_GATE_SCAN:-}" && -x "${ES_GATE_SCAN}" ]]; then
        return 0
    fi
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/ensure_gate_scan.sh"
}

check_m_hash_truncation_and_stale_exempts() {
    local repo="$1" hits="" rc=0
    if [[ -d "${repo}/src" ]]; then
        local -a v_files=()
        while IFS= read -r -d '' vf; do
            v_files+=("${vf}")
        done < <(find "${repo}/src" -type f -name '*.v' ! -name '*_test.v' -print0)
        if (( ${#v_files[@]} > 0 )); then
            hits="$(awk '
                FNR == 1 {
                    in_block = 0
                    depth = 0
                    start_line = 0
                    buf = ""
                    start_raw = ""
                }
                {
                    raw = $0
                    code = ""
                    n = length(raw)
                    in_s = 0; in_d = 0
                    for (i = 1; i <= n; i++) {
                        ch = substr(raw, i, 1)
                        nx = (i < n) ? substr(raw, i + 1, 1) : ""
                        if (in_block) {
                            if (ch == "*" && nx == "/") { in_block = 0; i++ }
                            continue
                        }
                        if (in_s) {
                            if (ch == "\\" && i < n) { i++; continue }
                            if (ch == "\x27") { in_s = 0; code = code "\x27" }
                            continue
                        }
                        if (in_d) {
                            if (ch == "\\" && i < n) { i++; continue }
                            if (ch == "\"") { in_d = 0; code = code "\"" }
                            continue
                        }
                        if (ch == "/" && nx == "/") break
                        if (ch == "/" && nx == "*") { in_block = 1; i++; continue }
                        if (ch == "\x27") in_s = 1
                        if (ch == "\"") in_d = 1
                        code = code ch
                    }
                    lcode = tolower(code)
                    cn = length(code)
                    for (i = 1; i <= cn; i++) {
                        ch = substr(code, i, 1)
                        if (depth == 0) {
                            if (substr(lcode, i, 4) == "f64(") {
                                prev = (i > 1) ? substr(lcode, i - 1, 1) : ""
                                if (prev == "" || prev !~ /[a-z0-9_]/) {
                                    depth = 1
                                    start_line = FNR
                                    start_raw = raw
                                    buf = ""
                                    i += 3
                                }
                            }
                        } else {
                            if (ch == "(") {
                                depth++
                                buf = buf ch
                            } else if (ch == ")") {
                                depth--
                                if (depth == 0) {
                                    if (tolower(buf) ~ /hash/) {
                                        printf "%s:%d: %s\n", FILENAME, start_line, start_raw
                                    }
                                    buf = ""
                                } else {
                                    buf = buf ch
                                }
                            } else {
                                buf = buf ch
                            }
                        }
                    }
                }
            ' "${v_files[@]}")" || {
                echo "FATAL [no_f64_hash_truncation_and_no_stale_exempts]: awk error scanning ${repo}/src" >&2
                return 2
            }
            if [[ -n "${hits}" ]]; then
                echo "FAIL [no_f64_hash_truncation_and_no_stale_exempts]: IEEE-754 f64(*hash*) truncation detected:" >&2
                printf '%s\n' "${hits}" >&2
                return 1
            fi
        fi
    fi
    local -a exempt_targets=()
    [[ -d "${repo}/scripts/gates" ]] && exempt_targets+=("${repo}/scripts/gates")
    [[ -d "${repo}/scripts/lib" ]] && exempt_targets+=("${repo}/scripts/lib")
    local ck=""
    for ck in "${repo}"/scripts/check_*.sh; do
        [[ -f "${ck}" ]] && exempt_targets+=("${ck}")
    done
    if (( ${#exempt_targets[@]} > 0 )); then
        rc=0
        hits="$(grep -rnF 'EXEMPT_STALE' "${exempt_targets[@]}")" || rc=$?
        if (( rc >= 2 )); then
            echo "FATAL [no_f64_hash_truncation_and_no_stale_exempts]: grep error rc=${rc} scanning EXEMPT_STALE" >&2
            return 2
        fi
        if (( rc == 0 )) && [[ -n "${hits}" ]]; then
            local self_path="${repo}/scripts/gates/release_integrity/escape_rca_gates.sh"
            local filtered_ex=""
            filtered_ex="$(awk -v sp="${self_path}:" 'index($0, sp) != 1 { print }' <<< "${hits}")" || {
                echo "FATAL [no_f64_hash_truncation_and_no_stale_exempts]: awk error filtering EXEMPT_STALE" >&2
                return 2
            }
            if [[ -n "${filtered_ex}" ]]; then
                echo "FAIL [no_f64_hash_truncation_and_no_stale_exempts]: EXEMPT_STALE marker detected:" >&2
                printf '%s\n' "${filtered_ex}" >&2
                return 1
            fi
        fi
    fi
    return 0
}

self_test_check_m() {
    local tmp=""
    tmp="$(mktemp -d /tmp/esv_check_m_XXXXXX)"
    GATE_TMP_DIRS+=("${tmp}")
    mkdir -p "${tmp}/src" "${tmp}/scripts/gates" "${tmp}/scripts/lib"
    cat > "${tmp}/src/clean.v" <<'EOF'
fn ok_hash(h u64) u64 { return h }
// f64(tok_hash)
const x = 1.0 // f64(u64(tok_hash))
const s1 = 'f64(tok_hash) \'still literal\' f64(u64(tok_hash))'
const s2 = "f64(tok_hash) \"still literal\" f64(u64(tok_hash))"
/* multiline block comment
   f64(u64(tok_hash))
*/
EOF
    printf '// clean gate\n' > "${tmp}/scripts/gates/clean.sh"
    check_m_hash_truncation_and_stale_exempts "${tmp}" || {
        echo "SELF-TEST FAIL: Check M clean fixture unexpectedly failed" >&2
        return 1
    }
    printf 'fn bad(tok_hash u64) f64 { return f64(tok_hash) }\n' > "${tmp}/src/bad.v"
    if check_m_hash_truncation_and_stale_exempts "${tmp}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Check M missed f64(tok_hash) sabotage" >&2
        return 1
    fi
    printf 'fn bad2(tok_hash u64) f64 { return f64(u64(tok_hash)) }\n' > "${tmp}/src/bad.v"
    if check_m_hash_truncation_and_stale_exempts "${tmp}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Check M missed nested f64(u64(tok_hash)) sabotage" >&2
        return 1
    fi
    printf 'fn bad3(TokHash u64) f64 {\n\treturn f64(\n\t\tu64(TokHash)\n\t)\n}\n' > "${tmp}/src/bad.v"
    if check_m_hash_truncation_and_stale_exempts "${tmp}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Check M missed multiline case-insensitive f64(TokHash) sabotage" >&2
        return 1
    fi
    rm -f "${tmp}/src/bad.v"
    printf '# EXEMPT_STALE legacy bypass\n' > "${tmp}/scripts/gates/bad.sh"
    if check_m_hash_truncation_and_stale_exempts "${tmp}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Check M missed EXEMPT_STALE in scripts/gates/" >&2
        return 1
    fi
    rm -f "${tmp}/scripts/gates/bad.sh"
    printf '# EXEMPT_STALE lib bypass\n' > "${tmp}/scripts/lib/bad_lib.sh"
    if check_m_hash_truncation_and_stale_exempts "${tmp}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Check M missed EXEMPT_STALE in scripts/lib/" >&2
        return 1
    fi
    echo "SELF-TEST VERDICT: Check M GREEN (1 positive + 5 sabotage RED proofs passed)"
}

run_all_checks() {
    local repo="$1" rc=0 sub_rc=0
    [[ -d "${repo}" ]] || { echo "FATAL: repo directory not found: ${repo}" >&2; return 2; }
    ensure_escape_rca_scanner || return $?
    if [[ "${repo}" == "${DEFAULT_REPO_ROOT}" ]]; then
        "${ES_GATE_SCAN}" escape-rca "${repo}" --with-ext || sub_rc=$?
    else
        "${ES_GATE_SCAN}" escape-rca "${repo}" || sub_rc=$?
    fi
    if (( sub_rc == 2 )); then
        return 2
    elif (( sub_rc != 0 )); then
        rc=1
    fi
    sub_rc=0
    check_m_hash_truncation_and_stale_exempts "${repo}" || sub_rc=$?
    if (( sub_rc == 2 )); then
        return 2
    elif (( sub_rc != 0 )); then
        rc=1
    fi
    if [[ "${repo}" == "${DEFAULT_REPO_ROOT}" ]]; then
        sub_rc=0
        bash "${SCRIPT_DIR}/escape_rca_gates_ext.sh" --gate-y-only --repo "${repo}" || sub_rc=$?
        if (( sub_rc == 2 )); then
            return 2
        elif (( sub_rc != 0 )); then
            rc=1
        fi
    fi
    return "${rc}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    ensure_escape_rca_scanner
    source "${SCRIPT_DIR}/escape_rca_gates_part2.sh"
    run_self_test
    self_test_check_m
    bash "${SCRIPT_DIR}/escape_rca_gates_ext.sh" --gate-y-only --self-test
    exit $?
fi
run_all_checks "${REPO_ROOT}" || exit $?
