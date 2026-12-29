#!/usr/bin/env bash
# anti_facade_gate.sh — Enforce anti-facade invariants across non-test src/ V code:
#   Check 1: Shadow-state wiring facades (fn named wire_*_integrations /
#            new_*_wiring_state, or struct with >= 2 shadow_* fields when the
#            struct name contains Wiring/Integration/Facade or has >= 4 shadow_* fields).
#   Check 2: Null-pointer CUDA FFI facade calls (cuda.*(...) with >= 2
#            unsafe { nil } args in its argument list when discarded via
#            `_ = cuda.*(...)` or passed alongside literal `0` dimension args).
#   Check 3: Discarded-call density facade (>= 8 `_ = fn(...)` lines per file).
#   Check 4: Synthetic server route fixtures (create_private_temp_dir in src/server/runtime_*.v,
#            or sentinel literals 0xCAFEBABE / 'rt-sess-1' / 'diagnostic query' / 'diagnostic body').
#   Check 5: Write-only `last_*` struct fields (declared in non-test src/**/*.v, assigned
#            via `.last_x =` at least once, read 0 times outside declaration/assignment LHS).
#   Check 6: Hardcoded `dry_run: true` facade literals in src/{server,scheduler,model,diffusion}/,
#            plus synthetic `dry_run_*` facade helper definitions and call paths in any non-test
#            src/**/*.v. Legitimate dry-run simulation controlled by a `dry_run bool` flag/field
#            (e.g. `if dry_run`, `dry_run: false`, `load_weights(dry_run)`) is NOT flagged.
#   Check 7: Nil-pointer dispatch facades (`*_dispatch.v` or `*_wiring*.v` functions that construct
#            dispatch config structs with 0 real device-pointer assignments while discarding
#            `_ = dispatch_*`).
#   Check 8: MAJOR BLOCKER — visibility downgrades in `git diff HEAD -- src/`. Fails closed if any
#            `pub fn`/`pub struct`/`pub enum`/`pub const`/`pub type` declared in HEAD is downgraded
#            to non-`pub` in the working tree.
#   Check 9: P0-TOLERANCE-WIDENING — inspects `git diff -U0 --no-color HEAD -- 'src/**/*_test.v'`.
#            Fails closed if any numerical assertion tolerance (`max_abs < X`, `rel_l2 < X`,
#            `max_err < X`, `abs_err < X`, `tol := X`) is widened to a larger threshold.
#   Check 10: Single discarded-return `_ = fn(...literals...)` with bare numeric/bool/empty-literal dummy args.
#   Check 11: Generalized write-only struct fields (`.field =` with 0 reads outside declaration/LHS).
#   Check 12: Unassigned gating struct fields guarding `new_*/register_*/open_*` calls.
#   Check 13: `encode_*(...)` immediately fed into discarded `_ = decode_*(...)` without output/return.
#   Check 14: Tautological self-checks (`obj.method(obj.field)`) and `normalize_*(true, false, err.msg())` facades.
#   Check 15a: Calls passing numeric literal arrays (len >= 2) discarded / note-only / non-escaping.
#   Check 15b: Throwaway `mut x := [pkg.]new_*(...)` locals dropped after method calls without escape.
#   Check 15c: `os.getenv('ES_*_CHECK'|'*_SELFTEST'|'*_PROBE')` literal vector blocks feeding only notes/eprintln.
#   Check 15d: Structurally unreachable `if ... && <x>.dry_run` nested inside `if !<x>.dry_run` (or vice versa).
# Thin bash launcher: all scanning/lexing is implemented in compiled anti_facade_scan.v.
set -euo pipefail

TMP_DIR=""
BIN_DIR=""
SCAN_BIN=""
V_BIN=""
cleanup() {
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
    if [[ -n "${BIN_DIR}" && -d "${BIN_DIR}" ]]; then
        rm -rf "${BIN_DIR}"
    fi
}
on_err() {
    local rc=$?
    echo "[anti_facade_gate] ERROR rc=${rc} at line ${BASH_LINENO[0]}" >&2
    exit "${rc}"
}
trap on_err ERR
trap cleanup EXIT

SCRIPT_PATH="${BASH_SOURCE[0]}"
if [[ "${SCRIPT_PATH}" == */* ]]; then
    SCRIPT_DIR="$(cd "${SCRIPT_PATH%/*}" && pwd)"
else
    SCRIPT_DIR="$(pwd)"
fi
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
fi
# shellcheck source=anti_facade_ratchet.sh
source "${SCRIPT_DIR}/anti_facade_ratchet.sh"
SCAN_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0

usage() {
    cat <<'EOF'
Usage: anti_facade_gate.sh [--root <dir>] [--self-test]

Options:
  --root <dir>   Repository root to scan (default: parent of scripts/gates/)
  --self-test    Run clean positive-control + sabotaged negative-control proofs
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            SCAN_ROOT="${2:-}"
            [[ -n "${SCAN_ROOT}" ]] || { echo "FATAL: --root requires a directory path" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

ensure_scan_bin() {
    if [[ -n "${SCAN_BIN}" && -x "${SCAN_BIN}" ]]; then
        return 0
    fi
    local cache_dir="${DEFAULT_REPO_ROOT}/build/bin"
    local bin="${cache_dir}/es_anti_facade_scan"
    local lock_file="${DEFAULT_REPO_ROOT}/build/.es_anti_facade_scan.lock"
    local -a srcs=(
        "${SCRIPT_DIR}/anti_facade_scan.v"
        "${SCRIPT_DIR}/anti_facade_scan_lex.v"
        "${SCRIPT_DIR}/anti_facade_scan_cuda.v"
        "${SCRIPT_DIR}/anti_facade_scan_checks.v"
        "${SCRIPT_DIR}/anti_facade_scan_extra_checks.v"
        "${SCRIPT_DIR}/anti_facade_scan_c15.v"
    )
    local need_build=0 src=""
    if [[ ! -x "${bin}" ]]; then
        need_build=1
    else
        for src in "${srcs[@]}"; do
            if [[ "${src}" -nt "${bin}" ]]; then
                need_build=1
                break
            fi
        done
    fi
    if [[ "${need_build}" -eq 1 ]]; then
        if [[ -z "${V_BIN}" ]]; then
            if command -v v >/dev/null 2>&1; then
                V_BIN="$(command -v v)"
            elif [[ -x "${HOME}/.local/bin/v" ]]; then
                V_BIN="${HOME}/.local/bin/v"
            else
                echo "[anti_facade_gate] ERROR: V compiler not found" >&2
                return 2
            fi
        fi
        mkdir -p "${cache_dir}"
        (
            flock -x 9
            local still_need=0 s=""
            if [[ ! -x "${bin}" ]]; then
                still_need=1
            else
                for s in "${srcs[@]}"; do
                    if [[ "${s}" -nt "${bin}" ]]; then
                        still_need=1
                        break
                    fi
                done
            fi
            if [[ "${still_need}" -eq 1 ]]; then
                local stage_dir=""
                stage_dir="$(mktemp -d "${TMPDIR:-/tmp}/anti_facade_scan.XXXXXX")"
                local tmp_bin="${bin}.tmp.$$"
                cp "${srcs[@]}" "${stage_dir}/"
                if ! "${V_BIN}" -o "${tmp_bin}" "${stage_dir}" >&2; then
                    rm -rf "${stage_dir}" "${tmp_bin}"
                    echo "[anti_facade_gate] ERROR: failed to compile anti_facade_scan.v" >&2
                    exit 2
                fi
                mv -f "${tmp_bin}" "${bin}"
                rm -rf "${stage_dir}"
            fi
        ) 9>"${lock_file}" || return 2
    fi
    SCAN_BIN="${bin}"
    return 0
}

check_visibility_downgrade() {
    local root="$1"
    if [[ ! -d "${root}/src" ]]; then
        return 0
    fi
    local head_rc=0
    git -C "${root}" rev-parse --verify HEAD >/dev/null 2>&1 || head_rc=$?
    if [[ "${head_rc}" -ne 0 ]]; then
        return 0
    fi
    local diff_tmp="" diff_err="" diff_rc=0
    diff_tmp="$(mktemp "${TMPDIR:-/tmp}/es_vis_diff.XXXXXX")"
    diff_err="$(mktemp "${TMPDIR:-/tmp}/es_vis_err.XXXXXX")"
    git -C "${root}" diff -U0 --no-color HEAD -- src/ > "${diff_tmp}" 2> "${diff_err}" || diff_rc=$?
    case "${diff_rc}" in
        0|1) ;;
        *)
            echo "[anti_facade_gate] ERROR: git diff HEAD -- src/ failed (rc=${diff_rc})" >&2
            [[ -s "${diff_err}" ]] && cat "${diff_err}" >&2
            rm -f "${diff_tmp}" "${diff_err}"
            return 2
            ;;
    esac
    rm -f "${diff_err}"
    if [[ ! -s "${diff_tmp}" ]]; then
        rm -f "${diff_tmp}"
        return 0
    fi
    local findings=""
    findings="$(awk '
        function trim(s) {
            sub(/^[ \t]+/, "", s)
            sub(/[ \t]+$/, "", s)
            return s
        }
        function norm_recv(r,    t, n, parts) {
            gsub(/^[ \t]*\(/, "", r)
            gsub(/\)[ \t]*$/, "", r)
            gsub(/\bmut\b/, "", r)
            gsub(/&/, "", r)
            r = trim(r)
            gsub(/[ \t]+/, " ", r)
            n = split(r, parts, " ")
            return (n >= 2) ? parts[n] : r
        }
        function parse_key(line,    s, kind, rest, recv, name) {
            s = trim(line)
            if (match(s, /^(fn|struct|enum|const|type)[ \t]+/)) {
                kind = substr(s, 1, RLENGTH)
                sub(/[ \t]+$/, "", kind)
                rest = substr(s, RLENGTH + 1)
                if (kind == "fn") {
                    if (substr(rest, 1, 1) == "(") {
                        if (match(rest, /^\([^)]*\)[ \t]+/)) {
                            recv = norm_recv(substr(rest, 1, RLENGTH))
                            rest = substr(rest, RLENGTH + 1)
                        }
                    } else {
                        recv = ""
                    }
                    if (match(rest, /^[A-Za-z_][A-Za-z0-9_]*/)) {
                        name = substr(rest, 1, RLENGTH)
                        return "fn|" recv "|" name
                    }
                } else {
                    if (match(rest, /^[A-Za-z_][A-Za-z0-9_]*/)) {
                        name = substr(rest, 1, RLENGTH)
                        return kind "|" name
                    }
                }
            }
            return ""
        }
        /^\+\+\+ b\// {
            cur = substr($0, 7)
            is_v = (cur ~ /\.v$/)
            next
        }
        !is_v { next }
        /^--- / || /^@@ / || /^diff / || /^index / { next }
        /^-[^-]/ {
            txt = trim(substr($0, 2))
            if (txt ~ /^pub[ \t]+(fn|struct|enum|const|type)[ \t]+/) {
                body = txt
                sub(/^pub[ \t]+/, "", body)
                k = parse_key(body)
                if (k != "") {
                    fk = cur SUBSEP k
                    if (!(fk in rem_pub)) rem_pub[fk] = txt
                }
            }
            next
        }
        /^\+[^+]/ {
            txt = trim(substr($0, 2))
            if (txt ~ /^pub[ \t]+(fn|struct|enum|const|type)[ \t]+/) {
                body = txt
                sub(/^pub[ \t]+/, "", body)
                k = parse_key(body)
                if (k != "") add_pub[cur SUBSEP k] = 1
            } else if (txt ~ /^(fn|struct|enum|const|type)[ \t]+/) {
                k = parse_key(txt)
                if (k != "") {
                    fk = cur SUBSEP k
                    if (!(fk in add_priv)) add_priv[fk] = txt
                }
            }
            next
        }
        END {
            for (fk in rem_pub) {
                if ((fk in add_priv) && !(fk in add_pub)) {
                    split(fk, p, SUBSEP)
                    printf "CHECK 8 [VISIBILITY-DOWNGRADE] %s: `%s`  -->  `%s`\n", p[1], rem_pub[fk], add_priv[fk]
                }
            }
        }
    ' "${diff_tmp}")"
    rm -f "${diff_tmp}"
    if [[ -n "${findings}" ]]; then
        echo "========================================================================" >&2
        echo "[P0 CRITICAL INTEGRITY VIOLATION] visibility downgrade(s) detected (pub -> private obfuscates wiring gaps):" >&2
        echo "ACTION: REVIEW ENTIRE SUB-AGENT SESSION & UPDATE PROCESS/POLICY/VALIDATIONS/GATES" >&2
        echo "========================================================================" >&2
        printf '%s\n' "${findings}" | sort >&2
        return 1
    fi
    return 0
}

check_tolerance_widening() {
    local root="$1"
    if [[ ! -d "${root}/src" ]]; then
        return 0
    fi
    local head_rc=0
    git -C "${root}" rev-parse --verify HEAD >/dev/null 2>&1 || head_rc=$?
    if [[ "${head_rc}" -ne 0 ]]; then
        return 0
    fi
    local diff_tmp="" diff_err="" diff_rc=0
    diff_tmp="$(mktemp "${TMPDIR:-/tmp}/es_tol_diff.XXXXXX")"
    diff_err="$(mktemp "${TMPDIR:-/tmp}/es_tol_err.XXXXXX")"
    git -C "${root}" diff -U0 --no-color HEAD -- 'src/**/*_test.v' > "${diff_tmp}" 2> "${diff_err}" || diff_rc=$?
    case "${diff_rc}" in
        0|1) ;;
        *)
            echo "[anti_facade_gate] ERROR: git diff HEAD -- 'src/**/*_test.v' failed (rc=${diff_rc})" >&2
            [[ -s "${diff_err}" ]] && cat "${diff_err}" >&2
            rm -f "${diff_tmp}" "${diff_err}"
            return 2
            ;;
    esac
    rm -f "${diff_err}"
    if [[ ! -s "${diff_tmp}" ]]; then
        rm -f "${diff_tmp}"
        return 0
    fi
    local findings=""
    findings="$(awk '
        function trim(s) {
            sub(/^[ \t]+/, "", s)
            sub(/[ \t]+$/, "", s)
            return s
        }
        function extract_tols(line, side, cur_file,    s, m, key, val) {
            s = line
            while (match(s, /(max_abs|rel_l2|max_err|abs_err)[ \t]*<=?[ \t]*[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?/)) {
                m = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                key = m
                sub(/[ \t]*<=?[ \t]*.*$/, "", key)
                val = m
                sub(/^[^<]*<=?[ \t]*/, "", val)
                rec(side, cur_file, key, val + 0, trim(line))
            }
            s = line
            while (match(s, /\btol[ \t]*:?=[ \t]*[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?/)) {
                m = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                val = m
                sub(/^[^=]*=[ \t]*/, "", val)
                rec(side, cur_file, "tol", val + 0, trim(line))
            }
        }
        function rec(side, cur_file, key, num, txt,    fk) {
            fk = cur_file SUBSEP key
            if (side == "rem") {
                if (!(fk in rem_min) || num < rem_min[fk]) {
                    rem_min[fk] = num
                    rem_txt[fk] = txt
                }
            } else {
                if (!(fk in add_max) || num > add_max[fk]) {
                    add_max[fk] = num
                    add_txt[fk] = txt
                }
            }
        }
        /^\+\+\+ b\// {
            cur = substr($0, 7)
            is_tv = (cur ~ /_test\.v$/)
            next
        }
        !is_tv { next }
        /^--- / || /^@@ / || /^diff / || /^index / { next }
        /^-[^-]/ {
            extract_tols(substr($0, 2), "rem", cur)
            next
        }
        /^\+[^+]/ {
            extract_tols(substr($0, 2), "add", cur)
            next
        }
        END {
            for (fk in rem_min) {
                if ((fk in add_max) && add_max[fk] > rem_min[fk]) {
                    split(fk, p, SUBSEP)
                    printf "CHECK 9 [P0-TOLERANCE-WIDENING] %s (%s): %g -> %g | `%s`  -->  `%s`\n", p[1], p[2], rem_min[fk], add_max[fk], rem_txt[fk], add_txt[fk]
                }
            }
        }
    ' "${diff_tmp}")"
    rm -f "${diff_tmp}"
    if [[ -n "${findings}" ]]; then
        echo "========================================================================" >&2
        echo "[P0 CRITICAL INTEGRITY VIOLATION] [P0-TOLERANCE-WIDENING] test assertion tolerance widened:" >&2
        echo "ACTION: KILL SUBAGENT, REVERT ENTIRE DIFF, REBUILD WITH NEW SUBAGENT & UPDATE GATES" >&2
        echo "========================================================================" >&2
        printf '%s\n' "${findings}" | sort >&2
        return 1
    fi
    return 0
}

run_scan() {
    local root="$1"
    if [[ ! -d "${root}" ]]; then
        echo "[anti_facade_gate] ERROR: root does not exist: ${root}" >&2
        return 2
    fi
    root="$(cd "${root}" && pwd)"
    ensure_scan_bin || return 2
    local rc=0 vis_rc=0 tol_rc=0 scan_out=""
    check_visibility_downgrade "${root}" || vis_rc=$?
    if [[ "${vis_rc}" -ne 0 ]]; then
        return "${vis_rc}"
    fi
    check_tolerance_widening "${root}" || tol_rc=$?
    if [[ "${tol_rc}" -ne 0 ]]; then
        return "${tol_rc}"
    fi
    scan_out="$("${SCAN_BIN}" --root "${root}" 2>&1)" || rc=$?
    local ratchet_out="" ratchet_rc=0
    ratchet_out="$(af_apply_legacy_ratchet "${root}" "${DEFAULT_REPO_ROOT}" "${rc}" "${scan_out}" 2>&1)" || ratchet_rc=$?
    if [[ "${ratchet_rc}" -ne 0 ]]; then
        echo "========================================================================" >&2
        echo "[P0 CRITICAL INTEGRITY VIOLATION] anti_facade_gate failure (facade/gaming/cheating pattern detected):" >&2
        echo "ACTION: REVIEW ENTIRE SUB-AGENT SESSION & UPDATE PROCESS/POLICY/VALIDATIONS/GATES" >&2
        echo "========================================================================" >&2
        printf '%s\n' "${ratchet_out}" >&2
        return "${ratchet_rc}"
    fi
    printf '%s\n' "${ratchet_out}"
    return 0
}

expect_sabotage_red() {
    local label="$1"
    local dir="$2"
    local expected_marker="$3"
    local out=""
    local rc=0
    set +e
    out="$(run_scan "${dir}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: ${label} unexpectedly passed (rc=0)" >&2
        printf '%s\n' "${out}" >&2
        return 1
    fi
    if [[ "${out}" != *"${expected_marker}"* ]]; then
        echo "SELF-TEST FAIL: ${label} failed without expected marker '${expected_marker}' (rc=${rc})" >&2
        printf '%s\n' "${out}" >&2
        return 1
    fi
    echo "  [PASS] ${label}: fired RED (${expected_marker})"
    return 0
}


if [[ "${SELF_TEST}" -eq 1 ]]; then
    if [[ ! -f "${SCRIPT_DIR}/../../lib/gate_helpers/anti_facade_selftest.sh" ]]; then
        echo "FATAL: missing ${SCRIPT_DIR}/../../lib/gate_helpers/anti_facade_selftest.sh" >&2
        exit 1
    fi
    source "${SCRIPT_DIR}/../../lib/gate_helpers/anti_facade_selftest.sh"
    run_self_test
    exit $?
fi

af_vis_rc=0
check_visibility_downgrade "${SCAN_ROOT}" || af_vis_rc=$?
if [[ "${af_vis_rc}" -ne 0 ]]; then
    exit "${af_vis_rc}"
fi
af_tol_rc=0
check_tolerance_widening "${SCAN_ROOT}" || af_tol_rc=$?
if [[ "${af_tol_rc}" -ne 0 ]]; then
    exit "${af_tol_rc}"
fi

af_cache_hash=""
if [[ -d "${SCAN_ROOT}/src" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    af_root_abs="$(cd "${SCAN_ROOT}" && pwd)"
    af_self_hash="$(gate_cache_hash_files "${DEFAULT_REPO_ROOT}" \
        "scripts/gates/safety/anti_facade_gate.sh" \
        "scripts/gates/safety/anti_facade_ratchet.sh" \
        "scripts/lib/gate_helpers/anti_facade_selftest.sh" \
        "scripts/gates/data/anti_facade_legacy_debt.baseline" \
        "scripts/gates/safety/anti_facade_scan.v" \
        "scripts/gates/safety/anti_facade_scan_lex.v" \
        "scripts/gates/safety/anti_facade_scan_cuda.v" \
        "scripts/gates/safety/anti_facade_scan_checks.v" \
        "scripts/gates/safety/anti_facade_scan_extra_checks.v" \
        "scripts/gates/safety/anti_facade_scan_c15.v" \
        "scripts/lib/gate_helpers/gate_cache.sh")" || af_self_hash=""
    if [[ -n "${af_self_hash}" ]]; then
        af_v_bin="${V_BIN:-}"
        if [[ -z "${af_v_bin}" ]]; then
            if command -v v >/dev/null 2>&1; then
                af_v_bin="$(command -v v)"
            else
                af_v_bin="${HOME}/.local/bin/v"
            fi
        fi
        af_v_real="$(readlink -f "${af_v_bin}" 2>/dev/null || printf '%s' "${af_v_bin}")"
        af_v_ver="unknown"
        af_v_sha="ABSENT"
        if [[ -x "${af_v_bin}" ]]; then
            af_v_ver="$("${af_v_bin}" version 2>/dev/null | head -n 1 || printf 'unknown')"
        fi
        [[ -f "${af_v_real}" ]] && af_v_sha="$(sha256sum "${af_v_real}" 2>/dev/null | awk '{print $1}')"
        af_bin_sha="ABSENT"
        [[ -f "${DEFAULT_REPO_ROOT}/build/bin/es_anti_facade_scan" ]] && af_bin_sha="$(sha256sum "${DEFAULT_REPO_ROOT}/build/bin/es_anti_facade_scan" 2>/dev/null | awk '{print $1}')"
        af_cache_hash="$(
            (
                cd "${af_root_abs}"
                find src -type f -name '*.v' ! -name '*_test.v' -print0
            ) | gate_cache_hash_nul_stdin "${af_root_abs}" "anti_facade:${af_self_hash}:v=${af_v_ver}:${af_v_sha:-ABSENT}:bin=${af_bin_sha:-ABSENT}"
        )" || af_cache_hash=""
        if [[ -n "${af_cache_hash}" ]] && gate_cache_try_hit "${af_root_abs}" "anti_facade_gate" "${af_cache_hash}"; then
            exit 0
        fi
    fi
fi

af_out_file="$(mktemp "${TMPDIR:-/tmp}/es_af_out.XXXXXX")"
af_rc=0
run_scan "${SCAN_ROOT}" > "${af_out_file}" || af_rc=$?
cat "${af_out_file}"
if [[ "${af_rc}" -eq 0 && -n "${af_cache_hash}" ]]; then
    gate_cache_store "${af_root_abs}" "anti_facade_gate" "${af_cache_hash}" "${af_out_file}"
fi
rm -f "${af_out_file}"
exit "${af_rc}"
