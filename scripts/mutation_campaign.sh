#!/usr/bin/env bash
# mutation_campaign.sh — Reusable, parallel, isolated mutation-testing runner.
# Runs single-line semantic mutants inside an isolated temporary snapshot copy
# (never mutates the live repository), writes a durable JSONL report, and
# prints a summary scorecard with top survived mutation sites.
#
# Pure bash + POSIX tools (zero dynamic scripting interpreters).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
if [[ -f "${REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh" ]]; then
    # shellcheck source=lib/verify_cov/cpu_budget.sh
    source "${REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh"
fi
if [[ ! -f "${REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh" ]]; then
    echo "FATAL: missing ${REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh" >&2
    exit 2
fi
# shellcheck source=lib/verify_cov/mutation_suite_resolve.sh
source "${REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh"

DEFAULT_DIRS="src/cognition,src/kv,src/scheduler,src/tokenizer,src/diffusion,src/server,src/loader,src/model,src/draft,src/weight_reader,src/cuda,src/multimodal"
DIRS_RAW=()
FILE_ARGS=()
GATE_MODE=0
GATE_MIN_KILLED=1
GATE_MAX_SURVIVED=0
GATE_MIN_KILL_PCT="0"
MAX_MUTANTS=100
if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
    DEFAULT_JOBS="$(esv_max_cpu_jobs)"
else
    DEFAULT_JOBS=4
fi
if [[ "${DEFAULT_JOBS}" -gt 4 ]]; then
    DEFAULT_JOBS=4
fi
if [[ "${DEFAULT_JOBS}" -lt 2 ]]; then
    DEFAULT_JOBS=2
fi
JOBS="${DEFAULT_JOBS}"
SEED=42
OUT_FILE="/tmp/esv_mutation_report.jsonl"
TIMEOUT_SEC=28
MAX_FALLBACK_TESTS=6
AFFECTED_TESTS=0
SELF_TEST=0
INTERNAL_RUN_ONE=0
INTERNAL_SNAP=""
INTERNAL_MID=""

usage() {
    cat <<'EOF'
Usage: mutation_campaign.sh [options]

Options:
  --dir <subdir>       Target subdir (repeatable or comma-separated).
                       Default: src/cognition,src/kv,src/scheduler,src/tokenizer,src/diffusion,src/server,
                                src/loader,src/model,src/draft,src/weight_reader,src/cuda,src/multimodal
  --file <rel.v>       Target a single non-test .v file under src/ (repeatable).
  --gate               Fail-closed gate mode: exit nonzero when zero mutants ran, zero were killed,
                       killed < --min-killed, survived > --max-survived, or kill rate < --min-kill-pct.
  --min-killed <N>     Gate minimum KILLED mutants (default: 1).
  --max-survived <N>   Gate maximum SURVIVED mutants (default: 0).
  --min-kill-pct <P>   Gate minimum kill rate percent over valid (non-compile-err) mutants (default: 0).
  --max-mutants <N>    Max mutants to execute (default: 100; 0 = all discovered).
  --jobs <J>           Parallel workers (default: esv_max_cpu_jobs, strictly < 50% host CPU).
  --seed <S>           Deterministic shuffle seed (default: 42).
  --out <path>         JSONL output path (default: /tmp/esv_mutation_report.jsonl).
  --timeout <sec>      Per-mutant test timeout in seconds (default: 28; +2s kill grace <= 30s).
  --affected-tests     Prefer solution_graph --affected-tests when available.
  --self-test          Run isolated smoke test proving baseline pass, killed mutant, and cleanup.
  -h, --help           Show this help message.
EOF
}

# Build a clean worker sandbox sharing read-only repo artifacts and copying only
# the target package directory (so V never resolves realpath symlinks back to
# the unmutated snapshot directory when compiling sibling test/source files).
setup_worker_sandbox() {
    local snap_root="$1"
    local worker_dir="$2"
    local rel_file="$3"
    local rel_dir
    rel_dir="$(dirname "${rel_file}")"

    rm -rf "${worker_dir}/src"
    mkdir -p "${worker_dir}/src"

    local entry name
    for entry in "${snap_root}/repo/"*; do
        [[ -e "${entry}" || -L "${entry}" ]] || continue
        name="$(basename "${entry}")"
        if [[ "${name}" == "src" ]]; then
            continue
        fi
        ln -sfn "${entry}" "${worker_dir}/${name}"
    done

    local src_entry src_name
    local pkg_name="${rel_dir#src/}"
    if [[ "${rel_dir}" == "src" ]]; then
        cp -a "${snap_root}/repo/src/." "${worker_dir}/src/"
    else
        local parent_rel="src"
        local remaining="${pkg_name}"
        local seg
        while [[ -n "${remaining}" ]]; do
            if [[ "${remaining}" == */* ]]; then
                seg="${remaining%%/*}"
                remaining="${remaining#*/}"
            else
                seg="${remaining}"
                remaining=""
            fi
            for src_entry in "${snap_root}/repo/${parent_rel}/"*; do
                [[ -e "${src_entry}" || -L "${src_entry}" ]] || continue
                src_name="$(basename "${src_entry}")"
                if [[ "${src_name}" == "${seg}" ]]; then
                    continue
                fi
                mkdir -p "${worker_dir}/${parent_rel}"
                ln -sfn "${src_entry}" "${worker_dir}/${parent_rel}/${src_name}"
            done
            parent_rel="${parent_rel}/${seg}"
        done
        mkdir -p "$(dirname "${worker_dir}/${rel_dir}")"
        cp -a "${snap_root}/repo/${rel_dir}" "${worker_dir}/${rel_dir}"
    fi
}

# Apply a single mutation (replace 1st occurrence outside strings/comments on line L).
apply_mutant_to_file() {
    local src_file="$1"
    local dst_file="$2"
    local target_line="$3"
    local kind="$4"
    local before_tok="$5"
    local after_tok="$6"

    LC_ALL=C awk -v tline="${target_line}" -v kind="${kind}" -v btok="${before_tok}" -v atok="${after_tok}" '
        function replace_outside_strings(line, needle, repl,    out, n, i, ch, nxt, in_sq, in_dq, done, nlen) {
            out = ""
            n = length(line)
            nlen = length(needle)
            in_sq = 0
            in_dq = 0
            done = 0
            i = 1
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (!in_sq && !in_dq && ch == "/" && nxt == "/") {
                    out = out substr(line, i)
                    break
                }
                if (!in_sq && ch == "\\") {
                    if (in_dq && i < n) {
                        out = out ch nxt
                        i += 2
                        continue
                    }
                }
                if (!in_dq && ch == "'"'"'") {
                    in_sq = !in_sq
                    out = out ch
                    i++
                    continue
                }
                if (!in_sq && ch == "\"") {
                    in_dq = !in_dq
                    out = out ch
                    i++
                    continue
                }
                if (!in_sq && !in_dq && !done && nlen > 0 && substr(line, i, nlen) == needle) {
                    out = out repl
                    i += nlen
                    done = 1
                    continue
                }
                out = out ch
                i++
            }
            return out
        }
        NR == tline {
            if (kind == "nan_guard_isnan" || kind == "nan_guard_isfinite" || kind == "bounds_zero" || kind == "silent_err_drop" || kind == "silent_err_flip") {
                print replace_outside_strings($0, btok, atok)
            } else {
                print replace_outside_strings($0, btok, atok)
            }
            next
        }
        { print }
    ' "${src_file}" > "${dst_file}"
}

# Check if a compiler/test log looks like a V compile error rather than a test failure.
classify_result() {
    local rc="$1"
    local log_file="$2"
    if [[ "${rc}" -eq 124 || "${rc}" -eq 137 ]]; then
        printf 'TIMEOUT'
        return 0
    fi
    if [[ "${rc}" -eq 0 ]]; then
        printf 'SURVIVED'
        return 0
    fi
    if LC_ALL=C grep -Eq '(^|[^a-zA-Z])error: |builder error:|compilation failed|cannot compile|failed to compile|expected .* but got|undefined ident|cannot assign|mismatched types|cannot use .* as|unknown method or field|unused variable' "${log_file}" 2>/dev/null; then
        # Exclude pure runtime test assertion lines that happen to say "error:"
        if ! LC_ALL=C grep -Eq 'FAIL[[:space:]]+\[|left value:|right value:|assert[[:space:]]' "${log_file}" 2>/dev/null; then
            printf 'COMPILE_ERR'
            return 0
        fi
    fi
    printf 'KILLED'
}

# Detect whether target_line lies inside a `$if cuda ? { ... }` block.
is_line_in_cuda_if_block() {
    local src_file="$1"
    local target_line="$2"
    LC_ALL=C awk -v tline="${target_line}" '
        function strip_line(raw, state,    n, i, ch, nxt, out, in_sq, in_dq, in_bc) {
            n = length(raw)
            out = ""
            in_sq = 0
            in_dq = 0
            in_bc = state[1]
            i = 1
            while (i <= n) {
                ch = substr(raw, i, 1)
                nxt = (i < n) ? substr(raw, i + 1, 1) : ""
                if (in_bc) {
                    if (ch == "*" && nxt == "/") { in_bc = 0; i += 2; continue }
                    i++; continue
                }
                if (!in_sq && !in_dq && ch == "/" && nxt == "/") break
                if (!in_sq && !in_dq && ch == "/" && nxt == "*") { in_bc = 1; i += 2; continue }
                if (in_dq && ch == "\\" && i < n) { i += 2; continue }
                if (!in_dq && ch == "'"'"'") { in_sq = !in_sq; i++; continue }
                if (!in_sq && ch == "\"") { in_dq = !in_dq; i++; continue }
                if (!in_sq && !in_dq) out = out ch
                i++
            }
            state[1] = in_bc
            return out
        }
        BEGIN { depth = 0; st[1] = 0; cuda_sp = 0; found = 0 }
        {
            clean = strip_line($0, st)
            if (NR == tline && cuda_sp > 0) {
                found = 1
                exit 0
            }
            if (clean ~ /\$if[ \t]+cuda([ \t]+\?)?[ \t]*\{/) {
                cuda_stack[++cuda_sp] = depth + 1
            }
            n = length(clean)
            for (i = 1; i <= n; i++) {
                c = substr(clean, i, 1)
                if (c == "{") {
                    depth++
                } else if (c == "}") {
                    if (cuda_sp > 0 && depth == cuda_stack[cuda_sp]) {
                        cuda_sp--
                    }
                    if (depth > 0) depth--
                }
            }
        }
        END { exit (found ? 0 : 1) }
    ' "${src_file}"
}

# Build a single JSONL line safely via jq.

run_one_mutant() {
    set +e
    trap - ERR
    local snap_root="$1"
    local mid="$2"
    local manifest="${snap_root}/selected.tsv"
    local cfg_file="${snap_root}/config.env"
    # shellcheck source=/dev/null
    source "${cfg_file}"

    local row
    row="$(LC_ALL=C awk -F '\t' -v id="${mid}" '$1 == id { print; exit }' "${manifest}")"
    if [[ -z "${row}" ]]; then
        echo "FATAL: mutant id ${mid} not found in manifest" >&2
        return 2
    fi

    local id rel_file line_num kind before_tok after_tok suite_label suite_args
    IFS=$'\t' read -r id rel_file line_num kind before_tok after_tok suite_label suite_args <<< "${row}"

    local worker_dir="${snap_root}/workers/w_${id}"
    local vtmp="${worker_dir}/.vtmp"
    local vcache="${snap_root}/.shared_vcache"
    local log_file="${worker_dir}/test.log"
    mkdir -p "${vtmp}" "${vcache}"

    setup_worker_sandbox "${snap_root}" "${worker_dir}" "${rel_file}"
    apply_mutant_to_file \
        "${snap_root}/repo/${rel_file}" \
        "${worker_dir}/${rel_file}" \
        "${line_num}" \
        "${kind}" \
        "${before_tok}" \
        "${after_tok}"

    local -a test_targets=()
    local tok
    for tok in ${suite_args}; do
        test_targets+=("${tok}")
    done

    local use_cuda=0
    local in_cuda_block=0
    if is_line_in_cuda_if_block "${snap_root}/repo/${rel_file}" "${line_num}"; then
        in_cuda_block=1
        use_cuda=1
    fi
    for tok in "${test_targets[@]}"; do
        case "${tok}" in
            *_gpu_test.v|*_gpu_integration_test.v) use_cuda=1 ;;
        esac
    done
    local cuda_preload=""
    if [[ "${in_cuda_block}" -eq 1 ]]; then
        local fdir stem gfile
        fdir="$(dirname "${rel_file}")"
        stem="$(basename "${rel_file}" .v)"
        while IFS= read -r gfile; do
            [[ -n "${gfile}" ]] || continue
            local already=0
            for tok in "${test_targets[@]}"; do
                if [[ "${tok}" == "${gfile}" ]]; then
                    already=1
                    break
                fi
            done
            if [[ "${already}" -eq 0 ]]; then
                test_targets+=("${gfile}")
            fi
        done < <(
            cd "${snap_root}/repo"
            find "${fdir}" -maxdepth 1 -type f \
                \( -name "${stem}_gpu_test.v" -o -name "${stem}_*_gpu_test.v" -o -name "${stem}_gpu_integration_test.v" \) \
                | LC_ALL=C sort
        )
        if [[ -f "${worker_dir}/build/lib/sm_120/libes_kernels.so" ]]; then
            cuda_preload="${worker_dir}/build/lib/sm_120/libes_kernels.so"
        else
            local cand
            for cand in "${worker_dir}/build/lib/"*/libes_kernels.so; do
                if [[ -f "${cand}" ]]; then
                    cuda_preload="${cand}"
                    break
                fi
            done
        fi
    fi
    local -a v_flags=(-cc tcc -enable-globals)
    if [[ "${use_cuda}" -eq 1 ]]; then
        v_flags=(-cc tcc -d cuda -enable-globals)
    fi

    local start_ns end_ns elapsed_ms rc
    start_ns="$(date +%s%N)"
    rc=0
    (
        cd "${worker_dir}"
        if [[ -n "${cuda_preload}" ]]; then
            local cuda_lib_dir
            cuda_lib_dir="$(dirname "${cuda_preload}")"
            LD_LIBRARY_PATH="${cuda_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
                LD_PRELOAD="${cuda_preload}${LD_PRELOAD:+:${LD_PRELOAD}}" \
                VTMP="${vtmp}" V3CACHE="${vcache}" timeout -k 2 "${TIMEOUT_SEC}" \
                "${V_BIN}" "${v_flags[@]}" -path "src:tools:@vlib:@vmodules" test -timeout "${TIMEOUT_SEC}" \
                "${test_targets[@]}"
        else
            VTMP="${vtmp}" V3CACHE="${vcache}" timeout -k 2 "${TIMEOUT_SEC}" \
                "${V_BIN}" "${v_flags[@]}" -path "src:tools:@vlib:@vmodules" test -timeout "${TIMEOUT_SEC}" \
                "${test_targets[@]}"
        fi
    ) > "${log_file}" 2>&1 || rc=$?
    end_ns="$(date +%s%N)"
    elapsed_ms=$(( (end_ns - start_ns) / 1000000 ))

    local status
    status="$(classify_result "${rc}" "${log_file}")"

    local out_json="${snap_root}/results/$(printf '%06d' "${id}").jsonl"
    jq -cn \
        --argjson id "${id}" \
        --arg file "${rel_file}" \
        --argjson line "${line_num}" \
        --arg kind "${kind}" \
        --arg before "${before_tok}" \
        --arg after "${after_tok}" \
        --arg status "${status}" \
        --argjson elapsed_ms "${elapsed_ms}" \
        --arg suite "${suite_label}" \
        '{id:$id,file:$file,line:$line,kind:$kind,before:$before,after:$after,status:$status,elapsed_ms:$elapsed_ms,suite:$suite}' \
        > "${out_json}"

    rm -rf "${worker_dir}"
    return 0
}

# Parse CLI args.
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            [[ -n "${2:-}" ]] || { echo "FATAL: --dir requires a path" >&2; exit 2; }
            DIRS_RAW+=("${2}")
            shift 2
            ;;
        --file)
            [[ -n "${2:-}" ]] || { echo "FATAL: --file requires a path relative to repo root" >&2; exit 2; }
            FILE_ARGS+=("${2}")
            shift 2
            ;;
        --gate)
            GATE_MODE=1
            shift
            ;;
        --min-killed)
            [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "FATAL: --min-killed requires a non-negative integer" >&2; exit 2; }
            GATE_MIN_KILLED="${2}"
            shift 2
            ;;
        --max-survived)
            [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "FATAL: --max-survived requires a non-negative integer" >&2; exit 2; }
            GATE_MAX_SURVIVED="${2}"
            shift 2
            ;;
        --min-kill-pct)
            [[ "${2:-}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "FATAL: --min-kill-pct requires a non-negative number" >&2; exit 2; }
            GATE_MIN_KILL_PCT="${2}"
            shift 2
            ;;
        --max-mutants)
            [[ -n "${2:-}" ]] || { echo "FATAL: --max-mutants requires an integer" >&2; exit 2; }
            MAX_MUTANTS="${2}"
            shift 2
            ;;
        --jobs)
            [[ -n "${2:-}" ]] || { echo "FATAL: --jobs requires an integer" >&2; exit 2; }
            JOBS="${2}"
            shift 2
            ;;
        --seed)
            [[ -n "${2:-}" ]] || { echo "FATAL: --seed requires a value" >&2; exit 2; }
            SEED="${2}"
            shift 2
            ;;
        --out)
            [[ -n "${2:-}" ]] || { echo "FATAL: --out requires a path" >&2; exit 2; }
            OUT_FILE="${2}"
            shift 2
            ;;
        --timeout)
            [[ -n "${2:-}" ]] || { echo "FATAL: --timeout requires seconds" >&2; exit 2; }
            TIMEOUT_SEC="${2}"
            shift 2
            ;;
        --affected-tests)
            AFFECTED_TESTS=1
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --_run-one)
            INTERNAL_RUN_ONE=1
            INTERNAL_SNAP="${2:-}"
            INTERNAL_MID="${3:-}"
            shift 3
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${INTERNAL_RUN_ONE}" -eq 1 ]]; then
    run_one_mutant "${INTERNAL_SNAP}" "${INTERNAL_MID}"
    exit $?
fi

# Validate numeric flags.
[[ "${MAX_MUTANTS}" =~ ^[0-9]+$ ]] || { echo "FATAL: --max-mutants must be non-negative integer" >&2; exit 2; }
[[ "${JOBS}" =~ ^[0-9]+$ && "${JOBS}" -ge 1 ]] || { echo "FATAL: --jobs must be positive integer" >&2; exit 2; }
if [[ ! "${TIMEOUT_SEC}" =~ ^[1-9][0-9]?$ ]] || (( 10#${TIMEOUT_SEC} + 2 > 30 )); then
    echo "FATAL: --timeout ${TIMEOUT_SEC} must be an integer in 1..28 seconds (+2s kill grace <= 30s)" >&2
    exit 2
fi

command -v jq >/dev/null 2>&1 || { echo "FATAL: jq is required" >&2; exit 2; }
command -v awk >/dev/null 2>&1 || { echo "FATAL: awk is required" >&2; exit 2; }
command -v timeout >/dev/null 2>&1 || { echo "FATAL: timeout is required" >&2; exit 2; }

V_BIN="$(command -v v || true)"
if [[ -z "${V_BIN}" ]]; then
    echo "FATAL: v compiler not found in PATH" >&2
    exit 2
fi

# Normalize comma-separated / repeatable --dir arguments.
TARGET_DIRS=()
if [[ "${#DIRS_RAW[@]}" -eq 0 ]]; then
    DIRS_RAW=("${DEFAULT_DIRS}")
fi
for raw in "${DIRS_RAW[@]}"; do
    IFS=',' read -r -a parts <<< "${raw}"
    for p in "${parts[@]}"; do
        p="${p#/}"
        p="${p%/}"
        [[ -n "${p}" ]] && TARGET_DIRS+=("${p}")
    done
done

SNAP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/esv_mut_$$.XXXXXX")"
cleanup() {
    if [[ -n "${SNAP_ROOT}" && -d "${SNAP_ROOT}" ]]; then
        rm -rf "${SNAP_ROOT}"
    fi
}
trap cleanup EXIT INT TERM

mkdir -p "${SNAP_ROOT}/repo" "${SNAP_ROOT}/workers" "${SNAP_ROOT}/results"

# Discover single-line semantic mutants across a list of non-test .v files.
# Output TSV: file \t line \t kind \t before \t after
discover_mutants() {
    local base_root="$1"
    shift
    local files=("$@")
    if [[ "${#files[@]}" -eq 0 ]]; then
        return 0
    fi
    (
        cd "${base_root}"
        LC_ALL=C awk '
            function strip_strings_and_comments(raw, state,    n, i, ch, nxt, out, in_sq, in_dq, in_bc) {
                n = length(raw)
                out = ""
                in_sq = 0
                in_dq = 0
                in_bc = state[1]
                i = 1
                while (i <= n) {
                    ch = substr(raw, i, 1)
                    nxt = (i < n) ? substr(raw, i + 1, 1) : ""
                    if (in_bc) {
                        if (ch == "*" && nxt == "/") {
                            in_bc = 0
                            i += 2
                            out = out "  "
                            continue
                        }
                        out = out " "
                        i++
                        continue
                    }
                    if (!in_sq && !in_dq && ch == "/" && nxt == "/") {
                        break
                    }
                    if (!in_sq && !in_dq && ch == "/" && nxt == "*") {
                        in_bc = 1
                        i += 2
                        out = out "  "
                        continue
                    }
                    if (in_dq && ch == "\\" && i < n) {
                        out = out "  "
                        i += 2
                        continue
                    }
                    if (!in_dq && ch == "'"'"'") {
                        in_sq = !in_sq
                        out = out " "
                        i++
                        continue
                    }
                    if (!in_sq && ch == "\"") {
                        in_dq = !in_dq
                        out = out " "
                        i++
                        continue
                    }
                    if (in_sq || in_dq) {
                        out = out " "
                    } else {
                        out = out ch
                    }
                    i++
                }
                state[1] = in_bc
                return out
            }
            function is_minmax_ternary_equiv(line, op,    t, pos, rest, br_open, cond, op_pos, lhs, rhs, after_open, br_close, then_v, after_close, after_else, el_close, else_v, tail) {
                t = line
                sub(/^[ \t]+/, "", t)
                sub(/[ \t]+$/, "", t)
                pos = index(t, "if ")
                if (pos == 0) return 0
                rest = substr(t, pos + 3)
                if (index(rest, " && ") > 0 || index(rest, " || ") > 0) return 0
                br_open = index(rest, "{")
                if (br_open == 0) return 0
                cond = substr(rest, 1, br_open - 1)
                sub(/^[ \t]+/, "", cond)
                sub(/[ \t]+$/, "", cond)
                op_pos = index(cond, op)
                if (op_pos == 0) return 0
                if (index(substr(cond, op_pos + length(op)), op) > 0) return 0
                lhs = substr(cond, 1, op_pos - 1)
                rhs = substr(cond, op_pos + length(op))
                sub(/[ \t]+$/, "", lhs)
                sub(/^[ \t]+/, "", rhs)
                if (lhs == "" || rhs == "") return 0
                if (index(lhs, "(") > 0 || index(rhs, "(") > 0) return 0
                after_open = substr(rest, br_open + 1)
                br_close = index(after_open, "}")
                if (br_close == 0) return 0
                then_v = substr(after_open, 1, br_close - 1)
                sub(/^[ \t]+/, "", then_v)
                sub(/[ \t]+$/, "", then_v)
                after_close = substr(after_open, br_close + 1)
                sub(/^[ \t]+/, "", after_close)
                if (substr(after_close, 1, 4) != "else") return 0
                after_else = substr(after_close, 5)
                sub(/^[ \t]+/, "", after_else)
                if (substr(after_else, 1, 1) != "{") return 0
                after_else = substr(after_else, 2)
                el_close = index(after_else, "}")
                if (el_close == 0) return 0
                else_v = substr(after_else, 1, el_close - 1)
                sub(/^[ \t]+/, "", else_v)
                sub(/[ \t]+$/, "", else_v)
                tail = substr(after_else, el_close + 1)
                sub(/^[ \t]+/, "", tail)
                if (tail != "") return 0
                if ((then_v == lhs && else_v == rhs) || (then_v == rhs && else_v == lhs)) return 1
                return 0
            }
            function trim_ws(s) {
                sub(/^[ \t]+/, "", s)
                sub(/[ \t]+$/, "", s)
                return s
            }
            function is_minmax_multiline_equiv(idx, nlines, op,    t, l2, l3, l4, l5, pos, pref, rest, cond, op_pos, lhs, rhs, then_v, else_v) {
                if (op != " > " && op != " >= " && op != " < " && op != " <= ") return 0
                if (idx + 4 > nlines) return 0
                t = trim_ws(clean_lines[idx])
                if (substr(t, length(t), 1) != "{") return 0
                pos = index(t, "if ")
                if (pos == 0) return 0
                if (pos > 1) {
                    pref = substr(t, 1, pos - 1)
                    if (pref != "} else " && pref != "return " && pref !~ /^[A-Za-z_][A-Za-z0-9_]*[ \t]*:=[ \t]*$/) return 0
                }
                rest = substr(t, pos + 3)
                if (index(rest, " && ") > 0 || index(rest, " || ") > 0) return 0
                cond = trim_ws(substr(rest, 1, length(rest) - 1))
                op_pos = index(cond, op)
                if (op_pos == 0 || index(substr(cond, op_pos + length(op)), op) > 0) return 0
                lhs = trim_ws(substr(cond, 1, op_pos - 1))
                rhs = trim_ws(substr(cond, op_pos + length(op)))
                if (lhs == "" || rhs == "") return 0
                if (index(lhs, "(") > 0 || index(rhs, "(") > 0 || index(lhs, "{") > 0 || index(rhs, "{") > 0) return 0
                then_v = trim_ws(clean_lines[idx + 1])
                l3 = trim_ws(clean_lines[idx + 2])
                else_v = trim_ws(clean_lines[idx + 3])
                l5 = trim_ws(clean_lines[idx + 4])
                if (l3 != "} else {" || l5 != "}") return 0
                if ((then_v == rhs && else_v == lhs) || (then_v == lhs && else_v == rhs)) return 1
                return 0
            }
            function emit_at(fname, lnum, kind, btok, atok) {
                # Skip anything containing tabs/newlines to preserve TSV framing.
                if (index(btok, "\t") > 0 || index(atok, "\t") > 0) return
                printf "%s\t%d\t%s\t%s\t%s\n", fname, lnum, kind, btok, atok
            }
            function flush_file(    i, raw, clean, trimmed, tok, sub_if, brace_pos, cond_part, mstr, lastc) {
                for (i = 1; i <= nlines; i++) {
                    raw = raw_lines[i]
                    clean = clean_lines[i]
                    trimmed = trim_ws(clean)
                    if (trimmed == "") continue

                    # Skip non-executable declarations and attribute lines.
                    if (trimmed ~ /^(import |module |const |struct |enum |interface |type |fn |pub fn |@\[|assert )/) continue

                    # 1. Relational flips.
                    if (index(clean, " == ") > 0) emit_at(cur_file, i, "rel_eq", " == ", " != ")
                    if (index(clean, " != ") > 0) emit_at(cur_file, i, "rel_ne", " != ", " == ")
                    if (index(clean, " >= ") > 0 && !is_minmax_ternary_equiv(clean, " >= ") && !is_minmax_multiline_equiv(i, nlines, " >= ")) emit_at(cur_file, i, "rel_ge", " >= ", " > ")
                    if (index(clean, " <= ") > 0 && !is_minmax_ternary_equiv(clean, " <= ") && !is_minmax_multiline_equiv(i, nlines, " <= ")) emit_at(cur_file, i, "rel_le", " <= ", " < ")
                    if (index(clean, " > ") > 0 && trimmed !~ /^(for |if .* chan )/ && !is_minmax_ternary_equiv(clean, " > ") && !is_minmax_multiline_equiv(i, nlines, " > ")) emit_at(cur_file, i, "rel_gt", " > ", " >= ")
                    if (index(clean, " < ") > 0 && trimmed !~ /^(for |if .* chan )/ && !is_minmax_ternary_equiv(clean, " < ") && !is_minmax_multiline_equiv(i, nlines, " < ")) emit_at(cur_file, i, "rel_lt", " < ", " <= ")

                    # 2. Logical flips.
                    if (index(clean, " && ") > 0) emit_at(cur_file, i, "log_and", " && ", " || ")
                    if (index(clean, " || ") > 0) emit_at(cur_file, i, "log_or", " || ", " && ")

                    # 3. Guard / NaN drops.
                    if (match(clean, /math\.is_nan\([^()]*\)[ \t]*\|\|/)) {
                        tok = substr(raw, RSTART, RLENGTH)
                        emit_at(cur_file, i, "nan_guard_isnan", tok, "false ||")
                    }
                    if (match(clean, /!is_finite_f64\([^()]*\)/)) {
                        tok = substr(raw, RSTART, RLENGTH)
                        emit_at(cur_file, i, "nan_guard_isfinite", tok, "false")
                    }

                    # 4. Silent-failure flips (guard lines with return error()).
                    if (index(clean, "return error(") > 0) {
                        if (match(clean, /if[ \t]+[^{;]+[{][ \t]*return error\(/)) {
                            sub_if = substr(clean, RSTART, RLENGTH)
                            brace_pos = index(sub_if, "{")
                            cond_part = substr(raw, RSTART, brace_pos - 1)
                            emit_at(cur_file, i, "silent_err_drop", cond_part, "if false ")
                        } else if (trimmed ~ /^return error\(/) {
                            emit_at(cur_file, i, "silent_err_flip", "return error(", "return // err_mut(")
                        }
                    }

                    # 5. Checksum / bounds zero checks.
                    if (match(clean, /if[ \t]+[a-zA-Z_][a-zA-Z0-9_.]*[ \t]*==[ \t]*0([^0-9]|$)/)) {
                        mstr = substr(clean, RSTART, RLENGTH)
                        lastc = substr(mstr, length(mstr), 1)
                        if (lastc !~ /[0-9]/) {
                            tok = substr(raw, RSTART, RLENGTH - 1)
                        } else {
                            tok = substr(raw, RSTART, RLENGTH)
                        }
                        emit_at(cur_file, i, "bounds_zero", tok, "if false")
                    }
                }
            }
            FNR == 1 {
                if (NR > 1) flush_file()
                cur_file = FILENAME
                nlines = 0
                st[1] = 0
                delete raw_lines
                delete clean_lines
            }
            {
                raw = $0
                sub(/\r$/, "", raw)
                nlines++
                raw_lines[nlines] = raw
                clean_lines[nlines] = strip_strings_and_comments(raw, st)
            }
            END {
                if (nlines > 0) flush_file()
            }
        ' "${files[@]}"
    )
}

# Deterministic Fisher-Yates shuffle + limit in pure awk.
select_mutants() {
    local in_tsv="$1"
    local out_tsv="$2"
    local seed_str="$3"
    local limit="$4"

    LC_ALL=C awk -F '\t' -v seed_str="${seed_str}" -v limit="${limit}" '
        function hash_seed(s,    h, i, c) {
            if (s ~ /^[0-9]+$/) {
                h = s + 0
                return (h % 2147483647)
            }
            h = 17
            for (i = 1; i <= length(s); i++) {
                c = index(" !\"#$%&'\''()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~", substr(s, i, 1))
                h = (h * 31 + c + 1) % 2147483647
            }
            return h
        }
        function lcg_next() {
            state = (state * 1103515245 + 12345) % 2147483648
            return state
        }
        {
            n++
            rows[n] = $0
        }
        END {
            if (n == 0) exit 0
            state = hash_seed(seed_str)
            # Warm up LCG once.
            lcg_next()
            for (i = n; i > 1; i--) {
                j = (lcg_next() % i) + 1
                tmp = rows[i]
                rows[i] = rows[j]
                rows[j] = tmp
            }
            take = (limit == 0 || limit > n) ? n : limit
            for (i = 1; i <= take; i++) {
                printf "%d\t%s\n", i, rows[i]
            }
        }
    ' "${in_tsv}" > "${out_tsv}"
}

apply_mutation_gate() {
    local report_file="$1"
    local discovered="$2"
    local executed="$3"
    local gate_stats
    gate_stats="$(jq -scr '
        def pct(a; b): if b == 0 then 0 else ((a * 10000 / b) | round / 100) end;
        . as $rows |
        ($rows | map(select(.status == "KILLED")) | length) as $killed |
        ($rows | map(select(.status == "SURVIVED")) | length) as $survived |
        ($rows | map(select(.status == "COMPILE_ERR")) | length) as $compile_err |
        ($rows | map(select(.status == "TIMEOUT")) | length) as $timeout |
        ($killed + $survived + $timeout) as $valid |
        [$killed, $survived, $compile_err, $timeout, $valid, pct($killed; $valid), ($rows | length)] | @tsv
    ' "${report_file}")"
    local g_killed g_survived g_compile_err g_timeout g_valid g_kill_pct g_total
    IFS=$'\t' read -r g_killed g_survived g_compile_err g_timeout g_valid g_kill_pct g_total <<< "${gate_stats}"
    local gate_fail=""
    if [[ "${discovered}" -le 0 || "${executed}" -le 0 || "${g_total}" -le 0 ]]; then
        gate_fail="zero_executed_mutants"
    elif [[ "${g_valid}" -le 0 ]]; then
        gate_fail="zero_valid_mutants(all compile_err/timeout)"
    elif [[ "${g_killed}" -lt "${GATE_MIN_KILLED}" ]]; then
        gate_fail="killed=${g_killed}<min_killed=${GATE_MIN_KILLED}"
    elif [[ "${g_survived}" -gt "${GATE_MAX_SURVIVED}" ]]; then
        gate_fail="survived=${g_survived}>max_survived=${GATE_MAX_SURVIVED}"
    elif awk -v p="${g_kill_pct}" -v m="${GATE_MIN_KILL_PCT}" 'BEGIN { exit !(p + 0 < m + 0) }'; then
        gate_fail="kill_rate=${g_kill_pct}%<min=${GATE_MIN_KILL_PCT}%"
    fi
    if [[ -n "${gate_fail}" ]]; then
        echo "[FAIL] mutation gate: ${gate_fail} (discovered=${discovered} selected=${executed} killed=${g_killed} survived=${g_survived} compile_err=${g_compile_err} timeout=${g_timeout} kill_rate=${g_kill_pct}%)" >&2
        return 1
    fi
    echo "[PASS] mutation gate: discovered=${discovered} selected=${executed} killed=${g_killed} survived=${g_survived} compile_err=${g_compile_err} timeout=${g_timeout} kill_rate=${g_kill_pct}%"
    return 0
}

print_scorecard() {
    local report_file="$1"
    local discovered="$2"
    local executed="$3"

    local stats_json
    stats_json="$(jq -sc '
        def pct(a; b): if b == 0 then 0 else ((a * 10000 / b) | round / 100) end;
        . as $rows |
        ($rows | map(select(.status == "KILLED")) | length) as $killed |
        ($rows | map(select(.status == "SURVIVED")) | length) as $survived |
        ($rows | map(select(.status == "COMPILE_ERR")) | length) as $compile_err |
        ($rows | map(select(.status == "TIMEOUT")) | length) as $timeout |
        ($killed + $survived + $timeout) as $valid |
        {
            total: ($rows | length),
            killed: $killed,
            survived: $survived,
            compile_err: $compile_err,
            timeout: $timeout,
            valid: $valid,
            kill_rate_pct: pct($killed; $valid),
            top_survived: ($rows | map(select(.status == "SURVIVED")) | .[0:10])
        }
    ' "${report_file}")"

    local total killed survived compile_err timeout valid kill_rate_pct
    IFS=$'\t' read -r total killed survived compile_err timeout valid kill_rate_pct <<< "$(
        jq -r '[.total, .killed, .survived, .compile_err, .timeout, .valid, .kill_rate_pct] | @tsv' <<< "${stats_json}"
    )"

    printf '\n=== MUTATION CAMPAIGN SCORECARD ===\n'
    printf 'discovered:    %s\n' "${discovered}"
    printf 'total:         %s (executed: %s)\n' "${total}" "${executed}"
    printf 'killed:        %s\n' "${killed}"
    printf 'survived:      %s\n' "${survived}"
    printf 'compile_err:   %s\n' "${compile_err}"
    printf 'timeout:       %s\n' "${timeout}"
    printf 'kill_rate_pct: %s%% (denominator: %s non-compile-err mutants)\n' "${kill_rate_pct}" "${valid}"
    printf 'report:        %s\n' "${report_file}"

    if [[ "${survived}" -gt 0 ]]; then
        printf '\nTop survived sites:\n'
        jq -r '.top_survived[] | "  - \(.file):\(.line) [\(.kind)] \(.before) -> \(.after) (suite: \(.suite))"' <<< "${stats_json}"
    fi
    printf '===================================\n'
}

run_self_test() {
    printf 'Running mutation_campaign.sh --self-test ...\n'
    local st_repo="${SNAP_ROOT}/repo"
    mkdir -p "${st_repo}/src/mut_smoke"
    cat > "${st_repo}/v.mod" <<'EOF'
Module {
    name: 'mut_smoke'
    version: '0.1.0'
}
EOF
    cat > "${st_repo}/src/mut_smoke/sample.v" <<'EOF'
module mut_smoke

import math

pub fn clamp_pos(x int) int {
	if x < 0 {
		return 0
	}
	if x > 10 {
		return 10
	}
	return x + 1
}

pub fn check_finite(v f64) !f64 {
	if math.is_nan(v) || !is_finite_f64(v) {
		return error('non-finite')
	}
	return v
}

pub fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}
EOF
    cat > "${st_repo}/src/mut_smoke/sample_test.v" <<'EOF'
module mut_smoke

import math

fn test_clamp_pos() {
	assert clamp_pos(-1) == 0
	assert clamp_pos(0) == 1
	assert clamp_pos(5) == 6
	assert clamp_pos(10) == 11
	assert clamp_pos(11) == 10
}

fn test_check_finite() {
	assert check_finite(1.5)! == 1.5
	mut threw_nan := false
	_ = check_finite(math.nan()) or {
		threw_nan = true
		0.0
	}
	assert threw_nan
	mut threw_inf := false
	_ = check_finite(math.inf(1)) or {
		threw_inf = true
		0.0
	}
	assert threw_inf
	assert !is_finite_f64(math.nan())
	assert !is_finite_f64(math.inf(1))
	assert is_finite_f64(2.0)
}
EOF

    cat > "${st_repo}/src/mut_smoke/other_test.v" <<'EOF'
module mut_smoke

fn test_other_unrelated() {
	assert 1 + 1 == 2
}
EOF

    # Verify stem-based suite resolution picks only sample_test.v and falls back cleanly.
    local resolved_line resolved_label resolved_args
    resolved_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/sample.v" "src/mut_smoke/other_test.v src/mut_smoke/sample_test.v" 1)"
    IFS=$'\t' read -r resolved_label resolved_args <<< "${resolved_line}"
    if [[ "${resolved_args}" != "src/mut_smoke/sample_test.v" ]]; then
        echo "SELF-TEST FAIL: expected stem match src/mut_smoke/sample_test.v, got: ${resolved_args}" >&2
        exit 1
    fi
    local fb_line fb_label fb_args
    fb_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/unmatched.v" "src/mut_smoke/other_test.v src/mut_smoke/sample_test.v" 1)"
    IFS=$'\t' read -r fb_label fb_args <<< "${fb_line}"
    if [[ "${fb_label}" != *"fallback(1/2)"* ]]; then
        echo "SELF-TEST FAIL: expected bounded fallback(1/2), got label=${fb_label} args=${fb_args}" >&2
        exit 1
    fi
    # Verify symbol-based suite resolution ranks distinct matched symbol count DESC,
    # breaking ties by byte size ascending (zero hardcoded filenames).
    printf 'module mut_smoke\n\npub fn unique_sym_probe_fn(x int) int {\n\treturn x + 1\n}\n\npub fn unique_sym_probe_two(x int) int {\n\treturn x * 2\n}\n' > "${st_repo}/src/mut_smoke/helper_mod.v"
    printf 'module mut_smoke\n\nfn test_one() {\n\tassert unique_sym_probe_fn(1) == 2\n}\n' > "${st_repo}/src/mut_smoke/a_one_sym_test.v"
    printf 'module mut_smoke\n\nfn test_sym_ref() {\n\tassert unique_sym_probe_fn(1) == 2\n\tassert unique_sym_probe_two(3) == 6\n}\n' > "${st_repo}/src/mut_smoke/z_sym_caller_test.v"
    local sym_line sym_label sym_args
    sym_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/helper_mod.v" "src/mut_smoke/a_one_sym_test.v src/mut_smoke/other_test.v src/mut_smoke/z_sym_caller_test.v" 1 "${st_repo}")"
    IFS=$'\t' read -r sym_label sym_args <<< "${sym_line}"
    if [[ "${sym_args}" != "src/mut_smoke/z_sym_caller_test.v src/mut_smoke/a_one_sym_test.v" ]]; then
        echo "SELF-TEST FAIL: expected ranked symbol matches (z_sym_caller_test.v first, then a_one_sym_test.v), got label=${sym_label} args=${sym_args}" >&2
        exit 1
    fi
    # Verify quoted route-literal matches rank ahead of unrelated tests.
    printf "module mut_smoke\n\npub fn dispatch_route(p string) bool {\n\treturn p == '/v1/probe/alpha' || p == '/v1/probe/beta'\n}\n" > "${st_repo}/src/mut_smoke/route_mod.v"
    printf "module mut_smoke\n\nfn test_route_hits() {\n\tassert '/v1/probe/alpha' != '/v1/probe/beta'\n}\n" > "${st_repo}/src/mut_smoke/z_route_caller_test.v"
    local rt_line rt_label rt_args
    rt_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/route_mod.v" "src/mut_smoke/other_test.v src/mut_smoke/z_route_caller_test.v" 1 "${st_repo}")"
    IFS=$'\t' read -r rt_label rt_args <<< "${rt_line}"
    if [[ "${rt_args}" != "src/mut_smoke/z_route_caller_test.v" ]]; then
        echo "SELF-TEST FAIL: expected route-literal match src/mut_smoke/z_route_caller_test.v, got label=${rt_label} args=${rt_args}" >&2
        exit 1
    fi
    # Verify equal-count byte-size ASC tie-break, src/model sym_cap=1, and grep rc=2 fail-closed.
    printf 'module mut_smoke\n\nfn test_tie_a() {\n\t// padding comment to make file larger\n\tassert unique_sym_probe_fn(1) == 2\n}\n' > "${st_repo}/src/mut_smoke/a_big_tie_test.v"
    printf 'module mut_smoke\n\nfn test_tie_b() {\n\tassert unique_sym_probe_fn(1) == 2\n}\n' > "${st_repo}/src/mut_smoke/z_small_tie_test.v"
    local tie_line tie_label tie_args
    tie_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/helper_mod.v" "src/mut_smoke/a_big_tie_test.v src/mut_smoke/z_small_tie_test.v" 1 "${st_repo}")"
    IFS=$'\t' read -r tie_label tie_args <<< "${tie_line}"
    if [[ "${tie_args}" != "src/mut_smoke/z_small_tie_test.v src/mut_smoke/a_big_tie_test.v" ]]; then
        echo "SELF-TEST FAIL: expected byte-size ASC tie-break (z_small_tie_test.v first), got args=${tie_args}" >&2
        exit 1
    fi
    mkdir -p "${st_repo}/src/model"
    printf 'module model\n\npub fn mdl_cap_probe(x int) int {\n\treturn x + 1\n}\n' > "${st_repo}/src/model/cap_mod.v"
    printf 'module model\n\nfn test_c1() {\n\tassert mdl_cap_probe(1) == 2\n}\n' > "${st_repo}/src/model/c1_test.v"
    printf 'module model\n\nfn test_c2() {\n\tassert mdl_cap_probe(2) == 3\n}\n' > "${st_repo}/src/model/c2_test.v"
    local mc_line mc_label mc_args
    mc_line="$(resolve_test_suite "src/model" "src/model/cap_mod.v" "src/model/c1_test.v src/model/c2_test.v" 2 "${st_repo}")"
    IFS=$'\t' read -r mc_label mc_args <<< "${mc_line}"
    if [[ "${mc_args}" != "src/model/c1_test.v" ]]; then
        echo "SELF-TEST FAIL: expected src/model sym_cap=1 (only c1_test.v), got args=${mc_args}" >&2
        exit 1
    fi
    local mg_dir="${SNAP_ROOT}/mock_grep"
    mkdir -p "${mg_dir}"
    printf '#!/usr/bin/env bash\necho "simulated grep error" >&2\nexit 2\n' > "${mg_dir}/grep"
    chmod +x "${mg_dir}/grep"
    local gr_rc=0 gr_out=""
    gr_out="$(PATH="${mg_dir}:${PATH}" resolve_test_suite "src/model" "src/model/cap_mod.v" "src/model/c1_test.v" 1 "${st_repo}" 2>&1)" || gr_rc=$?
    if [[ "${gr_rc}" -eq 0 ]] || [[ "${gr_out}" != *"grep failed (rc=2)"* ]]; then
        echo "SELF-TEST FAIL: simulated grep rc=2 did not fail closed (rc=${gr_rc}): ${gr_out}" >&2
        exit 1
    fi
    # Verify strict 5-line min/max equivalence check (positive skip + 3 sabotage emits).
    cat > "${st_repo}/src/mut_smoke/minmax_probe.v" <<'EOF'
module mut_smoke

pub fn clamp_equiv(top_n int, vocab int, c int, other int) int {
	a := if top_n > 20 {
		20
	} else if top_n > vocab {
		vocab
	} else {
		top_n
	}
	b := if top_n > vocab {
		vocab + 1
	} else {
		top_n
	}
	d := if top_n > vocab {
		vocab
	} else {
		other
	}
	e := if top_n == vocab {
		vocab
	} else {
		top_n
	}
	f := if top_n > vocab && c > 0 {
		vocab
	} else {
		top_n
	}
	return a + b + d + e + f
}
EOF
    local mm_tsv="${SNAP_ROOT}/minmax_disc.tsv"
    discover_mutants "${st_repo}" "src/mut_smoke/minmax_probe.v" > "${mm_tsv}"
    if grep -qE $'\t6\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: equivalent 5-line clamp at line 6 was not skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi
    if ! grep -qE $'\t11\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: sabotage then_v=vocab+1 (line 11) was skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi
    if ! grep -qE $'\t16\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: sabotage else_v=other (line 16) was skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi
    if ! grep -qE $'\t21\trel_eq\t' "${mm_tsv}" || ! grep -qE $'\t26\tlog_and\t' "${mm_tsv}" || ! grep -qE $'\t26\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: sabotage rel_eq (line 21) or compound log_and/rel_gt (line 26) was skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi

    # 1. Verify clean baseline passes.
    local base_rc=0
    (
        cd "${st_repo}"
        VTMP="${SNAP_ROOT}/.base_vtmp" V3CACHE="${SNAP_ROOT}/.base_vcache" \
            timeout -k 2 "${TIMEOUT_SEC}" "${V_BIN}" -cc tcc -enable-globals -path "src:tools:@vlib:@vmodules" \
            test -timeout "${TIMEOUT_SEC}" src/mut_smoke/sample_test.v
    ) > "${SNAP_ROOT}/baseline.log" 2>&1 || base_rc=$?
    if [[ "${base_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL: baseline test failed (rc=${base_rc})" >&2
        cat "${SNAP_ROOT}/baseline.log" >&2
        exit 1
    fi
    printf '  baseline: PASS\n'

    # 2. Discover and run mutants.
    local disc_tsv="${SNAP_ROOT}/discovered.tsv"
    local sel_raw="${SNAP_ROOT}/selected_raw.tsv"
    local sel_tsv="${SNAP_ROOT}/selected.tsv"
    discover_mutants "${st_repo}" "src/mut_smoke/sample.v" > "${disc_tsv}"
    local disc_count
    disc_count="$(wc -l < "${disc_tsv}" | tr -d ' ')"
    if [[ "${disc_count}" -lt 1 ]]; then
        echo "SELF-TEST FAIL: expected >= 1 discovered mutant" >&2
        exit 1
    fi

    select_mutants "${disc_tsv}" "${sel_raw}" "${SEED}" 4
    : > "${sel_tsv}"
    while IFS=$'\t' read -r mid rel_file line_num kind before_tok after_tok; do
        local st_suite_line st_slabel st_sargs
        st_suite_line="$(resolve_test_suite "src/mut_smoke" "${rel_file}" "src/mut_smoke/other_test.v src/mut_smoke/sample_test.v" 1)"
        IFS=$'\t' read -r st_slabel st_sargs <<< "${st_suite_line}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${mid}" "${rel_file}" "${line_num}" "${kind}" "${before_tok}" "${after_tok}" "${st_slabel}" "${st_sargs}" \
            >> "${sel_tsv}"
    done < "${sel_raw}"
    local sel_count
    sel_count="$(wc -l < "${sel_tsv}" | tr -d ' ')"

    {
        printf 'V_BIN=%q\n' "${V_BIN}"
        printf 'TIMEOUT_SEC=%q\n' "${TIMEOUT_SEC}"
    } > "${SNAP_ROOT}/config.env"

    cut -f1 "${sel_tsv}" | xargs -r -P "${JOBS}" -n 1 \
        bash "${SCRIPT_PATH}" --_run-one "${SNAP_ROOT}"

    local st_out="${SNAP_ROOT}/self_test_report.jsonl"
    local -a _st_res=()
    shopt -s nullglob
    _st_res=("${SNAP_ROOT}/results/"*.jsonl)
    shopt -u nullglob
    if [[ "${#_st_res[@]}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: zero mutant result files produced" >&2
        exit 1
    fi
    cat "${_st_res[@]}" > "${st_out}"
    print_scorecard "${st_out}" "${disc_count}" "${sel_count}"

    local killed_cnt
    killed_cnt="$(jq -sc 'map(select(.status == "KILLED")) | length' "${st_out}")"
    if [[ "${killed_cnt}" -lt 1 ]]; then
        echo "SELF-TEST FAIL: expected >= 1 KILLED mutant, got ${killed_cnt}" >&2
        cat "${st_out}" >&2
        exit 1
    fi

    # 3. Gate positive + sabotage proofs: killed mutant passes, survivor / compile-err /
    # timeout-only reports fail closed, and zero executed mutants fail closed.
    local gp_out="${SNAP_ROOT}/gate_pos.jsonl"
    local gs_surv="${SNAP_ROOT}/gate_surv.jsonl"
    local gs_comp="${SNAP_ROOT}/gate_comp.jsonl"
    local gs_time="${SNAP_ROOT}/gate_time.jsonl"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"KILLED",elapsed_ms:5,suite:"s"}' > "${gp_out}"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"SURVIVED",elapsed_ms:5,suite:"s"}' > "${gs_surv}"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"COMPILE_ERR",elapsed_ms:5,suite:"s"}' > "${gs_comp}"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"TIMEOUT",elapsed_ms:5,suite:"s"}' > "${gs_time}"
    local gate_saved_min_killed="${GATE_MIN_KILLED}" gate_saved_max_surv="${GATE_MAX_SURVIVED}" gate_saved_pct="${GATE_MIN_KILL_PCT}"
    GATE_MIN_KILLED=1
    GATE_MAX_SURVIVED=0
    GATE_MIN_KILL_PCT="50"
    local gate_pos_rc=0 gate_pos_out="" gate_sab_rc=0 gate_sab_out=""
    gate_pos_out="$(apply_mutation_gate "${gp_out}" 1 1 2>&1)" || gate_pos_rc=$?
    if [[ "${gate_pos_rc}" -ne 0 ]] || ! grep -q '^\[PASS\] mutation gate:' <<< "${gate_pos_out}"; then
        echo "SELF-TEST FAIL: gate positive proof (one killed mutant) failed (rc=${gate_pos_rc})" >&2
        printf '%s\n' "${gate_pos_out}" >&2
        exit 1
    fi
    for gate_sab_file in "${gs_surv}" "${gs_comp}" "${gs_time}"; do
        gate_sab_rc=0
        gate_sab_out="$(apply_mutation_gate "${gate_sab_file}" 1 1 2>&1)" || gate_sab_rc=$?
        if [[ "${gate_sab_rc}" -ne 1 ]] || ! grep -q '^\[FAIL\] mutation gate:' <<< "${gate_sab_out}"; then
            echo "SELF-TEST FAIL: gate sabotage proof failed for ${gate_sab_file##*/} (rc=${gate_sab_rc})" >&2
            printf '%s\n' "${gate_sab_out}" >&2
            exit 1
        fi
    done
    gate_sab_rc=0
    gate_sab_out="$(apply_mutation_gate "${gp_out}" 0 0 2>&1)" || gate_sab_rc=$?
    if [[ "${gate_sab_rc}" -ne 1 ]] || ! grep -q 'zero_executed_mutants' <<< "${gate_sab_out}"; then
        echo "SELF-TEST FAIL: gate sabotage proof (zero executed mutants) did not fail closed (rc=${gate_sab_rc})" >&2
        printf '%s\n' "${gate_sab_out}" >&2
        exit 1
    fi
    GATE_MIN_KILLED="${gate_saved_min_killed}"
    GATE_MAX_SURVIVED="${gate_saved_max_surv}"
    GATE_MIN_KILL_PCT="${gate_saved_pct}"

    local _to_bad="" _to_rc=0 _to_out=""
    for _to_bad in 29 31 18446744073709551616; do
        _to_rc=0
        _to_out="$(bash "${SCRIPT_PATH}" --timeout "${_to_bad}" 2>&1)" || _to_rc=$?
        if [[ "${_to_rc}" -ne 2 ]] || ! grep -q "FATAL: --timeout ${_to_bad}" <<< "${_to_out}"; then
            echo "SELF-TEST FAIL: --timeout ${_to_bad} did not fail closed with rc=2 (rc=${_to_rc}): ${_to_out}" >&2
            exit 1
        fi
    done

    printf 'SELF-TEST PASS: baseline clean, %s mutant(s) killed, gate positive (killed -> GREEN) + sabotage (survivor/compile_err/timeout/zero-exec/timeout-29-31-overflow -> RED), snapshot will be cleaned up (%s)\n' "${killed_cnt}" "${SNAP_ROOT}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit 0
fi

# Build isolated snapshot of repository src/ and symlink read-only artifacts.
cp -a "${REPO_ROOT}/src" "${SNAP_ROOT}/repo/src"
if [[ -f "${REPO_ROOT}/v.mod" ]]; then
    cp -a "${REPO_ROOT}/v.mod" "${SNAP_ROOT}/repo/v.mod"
fi
for ro_item in build bin kernels third_party tools web; do
    if [[ -e "${REPO_ROOT}/${ro_item}" ]]; then
        ln -sfn "${REPO_ROOT}/${ro_item}" "${SNAP_ROOT}/repo/${ro_item}"
    fi
done

# Collect non-test source files and map each directory to its non-GPU *_test.v files.
SRC_FILES=()
declare -A DIR_SUITE_ARGS
declare -A DIR_SUITE_LABEL

FILE_TARGETS=()
if [[ "${#FILE_ARGS[@]}" -gt 0 ]]; then
    for rawfile in "${FILE_ARGS[@]}"; do
        rel="${rawfile#./}"
        rel="${rel#/}"
        [[ -f "${SNAP_ROOT}/repo/${rel}" ]] || { echo "FATAL: --file target not found: ${rel}" >&2; exit 2; }
        case "${rel}" in
            *.v) [[ "${rel}" != *_test.v && "${rel}" != *_gpu_test.v && "${rel}" != *_gpu_integration_test.v ]] || { echo "FATAL: --file must target a non-test .v source: ${rel}" >&2; exit 2; } ;;
            *) echo "FATAL: --file must target a .v source: ${rel}" >&2; exit 2 ;;
        esac
        FILE_TARGETS+=("${rel}")
    done
    TARGET_DIRS=()
    declare -A seen_fdir=()
    for rel in "${FILE_TARGETS[@]}"; do
        fdir="$(dirname "${rel}")"
        [[ -n "${seen_fdir[${fdir}]:-}" ]] || { seen_fdir["${fdir}"]=1; TARGET_DIRS+=("${fdir}"); }
    done
fi

for dir in "${TARGET_DIRS[@]}"; do
    if [[ ! -d "${SNAP_ROOT}/repo/${dir}" ]]; then
        echo "WARN: skipping missing directory: ${dir}" >&2
        continue
    fi
    mapfile -t dir_tests < <(
        cd "${SNAP_ROOT}/repo"
        find "${dir}" -maxdepth 1 -type f -name '*_test.v' \
            ! -name '*_gpu_test.v' \
            ! -name '*_gpu_integration_test.v' | LC_ALL=C sort
    )
    if [[ "${#dir_tests[@]}" -eq 0 ]]; then
        echo "WARN: skipping directory with no non-GPU *_test.v files: ${dir}" >&2
        continue
    fi
    DIR_SUITE_ARGS["${dir}"]="${dir_tests[*]}"
    DIR_SUITE_LABEL["${dir}"]="${dir} (${#dir_tests[@]} tests)"

    if [[ "${#FILE_TARGETS[@]}" -gt 0 ]]; then
        continue
    fi
    mapfile -t dir_srcs < <(
        cd "${SNAP_ROOT}/repo"
        find "${dir}" -maxdepth 1 -type f -name '*.v' \
            ! -name '*_test.v' \
            ! -name 'admin_assets.v' | LC_ALL=C sort
    )
    for sf in "${dir_srcs[@]}"; do
        SRC_FILES+=("${sf}")
    done
done

if [[ "${#FILE_TARGETS[@]}" -gt 0 ]]; then
    SRC_FILES=("${FILE_TARGETS[@]}")
fi

if [[ "${#SRC_FILES[@]}" -eq 0 ]]; then
    echo "FATAL: no non-test .v source files found in target directories" >&2
    exit 1
fi

DISC_TSV="${SNAP_ROOT}/discovered.tsv"
discover_mutants "${SNAP_ROOT}/repo" "${SRC_FILES[@]}" > "${DISC_TSV}"
DISC_COUNT="$(wc -l < "${DISC_TSV}" | tr -d ' ')"
if [[ "${DISC_COUNT}" -eq 0 ]]; then
    echo "FATAL: zero mutation sites discovered" >&2
    exit 1
fi

SEL_RAW="${SNAP_ROOT}/selected_raw.tsv"
SEL_TSV="${SNAP_ROOT}/selected.tsv"
select_mutants "${DISC_TSV}" "${SEL_RAW}" "${SEED}" "${MAX_MUTANTS}"

: > "${SEL_TSV}"
while IFS=$'\t' read -r mid rel_file line_num kind before_tok after_tok; do
    fdir="$(dirname "${rel_file}")"
    all_dir_tests="${DIR_SUITE_ARGS[${fdir}]:-}"
    [[ -n "${all_dir_tests}" ]] || continue
    suite_line="$(resolve_test_suite "${fdir}" "${rel_file}" "${all_dir_tests}" "${MAX_FALLBACK_TESTS}" "${SNAP_ROOT}/repo")"
    IFS=$'\t' read -r slabel sargs <<< "${suite_line}"
    [[ -n "${sargs}" ]] || continue
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${mid}" "${rel_file}" "${line_num}" "${kind}" "${before_tok}" "${after_tok}" "${slabel}" "${sargs}" \
        >> "${SEL_TSV}"
done < "${SEL_RAW}"

SEL_COUNT="$(wc -l < "${SEL_TSV}" | tr -d ' ')"
printf 'mutation_campaign: discovered=%s selected=%s jobs=%s seed=%s timeout=%ss\n' \
    "${DISC_COUNT}" "${SEL_COUNT}" "${JOBS}" "${SEED}" "${TIMEOUT_SEC}"

{
    printf 'V_BIN=%q\n' "${V_BIN}"
    printf 'TIMEOUT_SEC=%q\n' "${TIMEOUT_SEC}"
} > "${SNAP_ROOT}/config.env"

cut -f1 "${SEL_TSV}" | xargs -r -P "${JOBS}" -n 1 \
    bash "${SCRIPT_PATH}" --_run-one "${SNAP_ROOT}"

mkdir -p "$(dirname "${OUT_FILE}")"
OUT_TMP="${OUT_FILE}.tmp.$$"
_res_files=()
shopt -s nullglob
_res_files=("${SNAP_ROOT}/results/"*.jsonl)
shopt -u nullglob
if [[ "${#_res_files[@]}" -eq 0 ]]; then
    echo "FAIL [mutation_campaign] zero mutant result files produced (discovered=${DISC_COUNT} selected=${SEL_COUNT} timeout=${TIMEOUT_SEC}s)" >&2
    exit 1
fi
cat "${_res_files[@]}" > "${OUT_TMP}"
mv -f "${OUT_TMP}" "${OUT_FILE}"

print_scorecard "${OUT_FILE}" "${DISC_COUNT}" "${SEL_COUNT}"

if [[ "${GATE_MODE}" -eq 1 ]]; then
    if ! apply_mutation_gate "${OUT_FILE}" "${DISC_COUNT}" "${SEL_COUNT}"; then
        exit 1
    fi
fi
