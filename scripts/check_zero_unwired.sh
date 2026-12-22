#!/usr/bin/env bash
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REPORT_ONLY=0
SELF_TEST=0
LIVE_COVERAGE_URL=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --report-only)
            REPORT_ONLY=1
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --live-coverage)
            LIVE_COVERAGE_URL="${2:-}"
            if [[ -z "${LIVE_COVERAGE_URL}" ]]; then
                echo "Missing URL for --live-coverage" >&2
                exit 2
            fi
            shift 2
            ;;
        -h|--help)
            cat <<'EOF'
Usage: check_zero_unwired.sh [--report-only] [--self-test] [--live-coverage <BASE_URL>]

Checks Engine-Synthesis-V for unwired production symbols and static/live watchdogs:
  1. Every es_* export in kernels/include/es_kernels.h has a live non-test caller
     in src/ (excluding src/cuda/) or is called by another .cu kernel.
  2. Every pub fn in src/cuda/ffi*.v has a non-test caller in src/ (excluding src/cuda/).
  3. Every field of RuntimeConfig in src/config/runtime_config.v is read in non-test
     production code outside runtime_config.v / knob_descriptors.v.
  4. Static watchdogs: zero .py files, zero sleep in scripts/*.sh, no raw C.fork() in src/,
     zero cudaMallocManaged in kernels/, and ISA/CUDA-13.4 guard in es_l2_hint.cuh.
  5. Optional --live-coverage <BASE_URL>: live /debug/kernel-coverage zero-fault watchdog.
  6. Production-only reachability of model entrypoints in src/model/*.v
     (Qwen4ExpModel propose_/append_/capture_/forward_/verify_* and
      DFlashDrafter capture_/append_/forward_/propose_*): every entrypoint
     must have >= 1 non-comment call site in non-test production files.

Options:
  --report-only              Print baseline counts and offending symbols, exit 0.
  --live-coverage BASE_URL   Query live server /debug/kernel-coverage for faults/misses.
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

HEADER_FILE="${REPO_ROOT}/kernels/include/es_kernels.h"
CONFIG_FILE="${REPO_ROOT}/src/config/runtime_config.v"
CUDA_DIR="${REPO_ROOT}/kernels/cuda"
SRC_DIR="${REPO_ROOT}/src"

for req in "${HEADER_FILE}" "${CONFIG_FILE}" "${CUDA_DIR}" "${SRC_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "FATAL: required path missing: ${req}" >&2
        exit 2
    fi
done

if ! command -v rg >/dev/null 2>&1; then
    echo "FATAL: ripgrep (rg) is required" >&2
    exit 2
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

check_empty_struct_dispatch() {
    local scan_dir="$1"
    (rg -n --glob '*.v' --glob '!*_test.v' \
        '(dispatch_[a-zA-Z0-9_]+|ext_dispatch_[a-zA-Z0-9_]+|[a-zA-Z0-9_]+_step_dispatch)[[:space:]]*\([[:space:]]*[A-Z][a-zA-Z0-9_]*\{\}' \
        "${scan_dir}" || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true
}

check_host_kv_write_only() {
    local scan_dir="$1"
    local puts gets
    puts="$( (rg -n --glob '*.v' --glob '!*_test.v' --glob '!host_kv_stream.v' \
        'host_kv_pool\.put_page[[:space:]]*\(' "${scan_dir}" || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true )"
    gets="$( (rg -n --glob '*.v' --glob '!*_test.v' --glob '!host_kv_stream.v' \
        'host_kv_pool\.get_page(_tracked|_h2d_async)?[[:space:]]*\(' "${scan_dir}" || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true )"
    if [[ -n "${puts}" && -z "${gets}" ]]; then
        printf '%s\n' "${puts}"
    fi
}

extract_model_entrypoints() {
    local scan_src_dir="$1"
    local model_dir="${scan_src_dir}/model"
    if [[ ! -d "${model_dir}" ]]; then
        return 0
    fi
    (rg -n --glob '*.v' --glob '!*_test.v' \
        '^pub fn \(mut (m Qwen4ExpModel|d DFlashDrafter)\) ((propose_|append_|capture_|forward_|verify_)[a-zA-Z0-9_]+)\b' \
        "${model_dir}" || true) | awk -F: '
        {
            file = $1
            lno = $2
            rest = $0
            sub(/^[^:]+:[0-9]+:/, "", rest)
            if (rest ~ /^pub fn \(mut d DFlashDrafter\) verify_/) {
                next
            }
            sub(/^pub fn \([^)]*\)[[:space:]]+/, "", rest)
            if (match(rest, /^[a-zA-Z0-9_]+/)) {
                fn = substr(rest, RSTART, RLENGTH)
                print fn "\t" file ":" lno
            }
        }
    ' | sort -u
}

check_model_entrypoints_unwired() {
    local scan_src_dir="$1"
    local ep_file="$2"
    local fn loc hits
    while IFS=$'\t' read -r fn loc; do
        [[ -n "${fn}" ]] || continue
        hits="$( (rg -n --glob '*.v' --glob '!*_test.v' "\b${fn}[[:space:]]*\(" "${scan_src_dir}" || true) \
            | awk -v fn="${fn}" '
                {
                    line = $0
                    sub(/^[^:]+:[0-9]+:/, "", line)
                    if (line ~ /^[[:space:]]*\/\//) next
                    if (line ~ /^[[:space:]]*pub fn /) next
                    sub(/\/\/.*$/, "", line)
                    if (match(line, "(^|[^a-zA-Z0-9_])" fn "[[:space:]]*\\(")) {
                        print $0
                    }
                }
            ' || true )"
        if [[ -z "${hits}" ]]; then
            printf '%s\t%s\n' "${fn}" "${loc}"
        fi
    done < "${ep_file}"
}

check_contradictory_gates() {
    local scan_src_dir="$1"
    local qfwd="${scan_src_dir}/model/qwen4_forward.v"
    local sched="${scan_src_dir}/scheduler/scheduler.v"
    local rrun="${scan_src_dir}/server/request_runner.v"
    local oresp="${scan_src_dir}/server/openai_responses.v"
    if [[ -f "${qfwd}" ]]; then
        if grep -Eq 'm\.dflash_ready\(\)[[:space:]]*&&[[:space:]]*!batch\.staged_gdn' "${qfwd}"; then
            echo "qwen4_forward.v: append_dflash2_context_kv gated by !batch.staged_gdn without batch.is_prefill"
        fi
    fi
    if [[ -f "${sched}" ]]; then
        if grep -Eq 'if cfg\.suffix_replay_enabled[[:space:]]*&&[[:space:]]*j\.bandit\.streak[[:space:]]*>=[[:space:]]*rcfg\.gate_rounds' "${sched}"; then
            echo "scheduler.v: batch_suppress_spec wide replay deadlocked on j.bandit.streak >= rcfg.gate_rounds"
        fi
    fi
    if [[ -f "${rrun}" ]]; then
        if ! grep -q 'stream_tool_deltas:[[:space:]]*true' "${rrun}"; then
            echo "request_runner.v: stream_tool_deltas: true missing from StreamParser in streaming path"
        fi
    fi
    if [[ -f "${oresp}" ]]; then
        if ! grep -q 'repair_tool_call' "${oresp}" || ! grep -q 'normalize_tool_args_json' "${oresp}"; then
            echo "openai_responses.v: repair_tool_call or normalize_tool_args_json missing"
        fi
    fi
}

scan_repo_pub_fn_unwired() {
    local scan_src_dir="$1"
    local out_file="$2"
    local file_list="${TMP_DIR}/all_v_non_test.txt"
    find "${scan_src_dir}" -type f -name '*.v' ! -name '*_test.v' | sort > "${file_list}"
    if [[ ! -s "${file_list}" ]]; then
        : > "${out_file}"
        return 0
    fi
    # Single-pass O(N) awk (LC_ALL=C): strips // and /* */ comments, handles V
    # backtick rune literals (`"`, `'`) before quotes, discards plain string literal
    # contents, AND preserves executable code inside ${...} string interpolation
    # blocks so error-message strings cannot mask unwired functions while real
    # calls inside interpolation or after rune literals are never dropped.
    LC_ALL=C xargs awk -v root="${scan_src_dir}/" '
        function strip_comments_and_strings(raw,    out, i, n, ch, nxt) {
            out = ""
            i = 1
            n = length(raw)
            while (i <= n) {
                ch = substr(raw, i, 1)
                nxt = (i < n) ? substr(raw, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; out = out " "; i += 2 } else { i++ }
                    continue
                }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "$" && nxt == "{") {
                        interp_sp++; interp_q[interp_sp] = "\x27"; interp_brace[interp_sp] = 1
                        in_sq = 0; out = out " "; i += 2; continue
                    }
                    if (ch == "\x27") { in_sq = 0; out = out " " }
                    i++; continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "$" && nxt == "{") {
                        interp_sp++; interp_q[interp_sp] = "\"" ; interp_brace[interp_sp] = 1
                        in_dq = 0; out = out " "; i += 2; continue
                    }
                    if (ch == "\"") { in_dq = 0; out = out " " }
                    i++; continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; out = out " "; i += 2; continue }
                # V backtick rune literals (`a`, `"`, `\x27`, `\n`, etc.) BEFORE quote handling.
                if (ch == "`") {
                    i++
                    if (i <= n) {
                        if (substr(raw, i, 1) == "\\") {
                            i += 2
                            while (i <= n && substr(raw, i, 1) != "`") i++
                        } else {
                            while (i <= n && substr(raw, i, 1) != "`") i++
                        }
                    }
                    if (i <= n && substr(raw, i, 1) == "`") i++
                    out = out " "
                    continue
                }
                if (ch == "\x27") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                if (interp_sp > 0) {
                    if (ch == "{") {
                        interp_brace[interp_sp]++
                        out = out ch
                        i++
                        continue
                    }
                    if (ch == "}") {
                        interp_brace[interp_sp]--
                        if (interp_brace[interp_sp] == 0) {
                            qch = interp_q[interp_sp]
                            interp_sp--
                            if (qch == "\x27") in_sq = 1
                            else in_dq = 1
                            out = out " "
                            i++
                            continue
                        }
                        out = out ch
                        i++
                        continue
                    }
                }
                out = out ch
                i++
            }
            return out
        }
        function extract_recv_type(sig_recv,    s, nt, toks) {
            gsub(/^\(|\)$/, "", sig_recv)
            gsub(/^[ \t]+|[ \t]+$/, "", sig_recv)
            nt = split(sig_recv, toks, /[ \t]+/)
            if (nt >= 2) {
                s = toks[nt]
                sub(/^[&*]+/, "", s)
                sub(/^.*\./, "", s)
                return s
            }
            return ""
        }
        function record_typed_var(mod, fn, vname, tname) {
            sub(/^[&*]+/, "", tname)
            sub(/^.*\./, "", tname)
            if (vname != "" && tname ~ /^[A-Z][A-Za-z0-9_]*$/) {
                var_type[mod SUBSEP fn SUBSEP vname] = tname
            }
        }
        function record_fn_ret(mod, fname, raw_line,    tail, toks, nt, rt, i, rp_pos) {
            tail = raw_line
            if (!match(tail, /\)[[:space:]]+/)) return
            sub(/\{.*/, "", tail)
            gsub(/[[:space:]]+$/, "", tail)
            rp_pos = 0
            for (i = length(tail); i >= 1; i--) {
                if (substr(tail, i, 1) == ")") { rp_pos = i; break }
            }
            if (rp_pos == 0) return
            tail = substr(tail, rp_pos + 1)
            gsub(/^[ \t!]+|[ \t]+$/, "", tail)
            if (tail == "" || tail ~ /^\(/ || tail ~ /^\[\]/) return
            sub(/^[&*?]+/, "", tail)
            nt = split(tail, toks, /[ \t]+/)
            rt = toks[1]
            sub(/^.*\./, "", rt)
            if (fname != "" && rt ~ /^[A-Z][A-Za-z0-9_]*$/) fn_ret[mod SUBSEP fname] = rt
        }
        function resolve_var_type(mod, fn, vname, rdepth,    key, call_rhs, dot_p, cmod, cfn) {
            if (rdepth > 6 || vname == "") return ""
            key = mod SUBSEP fn SUBSEP vname
            if (key in var_type) return var_type[key]
            if (key in var_ret_call) {
                call_rhs = var_ret_call[key]
                dot_p = index(call_rhs, ".")
                if (dot_p > 0) {
                    cmod = substr(call_rhs, 1, dot_p - 1); cfn = substr(call_rhs, dot_p + 1)
                    if ((cmod SUBSEP cfn) in fn_ret) return fn_ret[cmod SUBSEP cfn]
                    if ((mod SUBSEP cmod) in import_alias) {
                        cmod = import_alias[mod SUBSEP cmod]
                        if ((cmod SUBSEP cfn) in fn_ret) return fn_ret[cmod SUBSEP cfn]
                    }
                } else if ((mod SUBSEP call_rhs) in fn_ret) {
                    return fn_ret[mod SUBSEP call_rhs]
                }
            }
            if (key in var_alias) return resolve_chain_type(mod, fn, var_alias[key], rdepth + 1)
            return ""
        }
        function resolve_chain_type(mod, fn, chain, rdepth,    np, parts, cur_t, pi, fkey) {
            if (rdepth > 6 || chain == "") return ""
            np = split(chain, parts, /\./)
            if (np == 0) return ""
            cur_t = resolve_var_type(mod, fn, parts[1], rdepth + 1)
            if (cur_t == "") return ""
            for (pi = 2; pi <= np; pi++) {
                fkey = cur_t SUBSEP parts[pi]
                if (!(fkey in struct_field_type)) return ""
                cur_t = struct_field_type[fkey]
            }
            return cur_t
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0; interp_sp = 0; delete interp_q; delete interp_brace
            depth = 0; cur_fn = ""; cur_recv = ""; cur_struct = ""; cur_iface = ""
            rel = FILENAME; sub("^" root, "", rel); mod = rel
            if (index(mod, "/") > 0) sub(/\/.*/, "", mod); else mod = "__root__"
            cur_mod = mod
        }
        {
            line = strip_comments_and_strings($0)
            if (line == "") next
            # Track module imports per module so cross-module calls require import visibility.
            if (line ~ /^[ \t]*import[ \t]+[A-Za-z0-9_.]+/) {
                imp = line
                imp_alias = ""
                sub(/^[ \t]*import[ \t]+/, "", imp)
                if (match(imp, /[ \t]+as[ \t]+[A-Za-z0-9_]+/)) {
                    imp_alias = substr(imp, RSTART, RLENGTH)
                    sub(/^[ \t]+as[ \t]+/, "", imp_alias)
                    sub(/[ \t]+as[ \t]+.*/, "", imp)
                }
                sub(/[ \t]*\{.*/, "", imp)
                gsub(/[ \t]+$/, "", imp)
                imp_base = imp
                sub(/^.*\./, "", imp_base)
                mod_imports[cur_mod SUBSEP imp_base] = 1
                mod_imports[cur_mod SUBSEP imp] = 1
                if (imp_alias != "") {
                    import_alias[cur_mod SUBSEP imp_alias] = imp_base
                }
            }

                if (depth == 0 && match(line, /^(pub )?interface[[:space:]]+[A-Z][a-zA-Z0-9_]*[[:space:]]*\{/)) {
                    iname = substr(line, RSTART, RLENGTH); ipub = (iname ~ /^pub /) ? 1 : 0
                    sub(/^(pub )?interface[[:space:]]+/, "", iname); sub(/[[:space:]]*\{$/, "", iname)
                    cur_iface = cur_mod SUBSEP iname; n_ifaces++; iface_keys[n_ifaces] = cur_iface
                    iface_mod[cur_iface] = cur_mod; iface_name[cur_iface] = iname; iface_pub[cur_iface] = ipub
                } else if (depth == 1 && cur_iface != "") {
                    iline = line; gsub(/^[ \t]+|[ \t]+$/, "", iline)
                    if (match(iline, /^[a-z_][a-zA-Z0-9_]*[[:space:]]*\(/)) {
                        imeth = substr(iline, RSTART, RLENGTH); sub(/[[:space:]]*\($/, "", imeth)
                        iface_methods[cur_iface] = iface_methods[cur_iface] " " imeth
                        iface_has_m[cur_iface SUBSEP imeth] = 1
                    }
                }
                if (depth == 0 && match(line, /^(pub )?struct[[:space:]]+([A-Z][a-zA-Z0-9_]*)[[:space:]]*\{/)) {
                    sname = substr(line, RSTART, RLENGTH)
                    sub(/^(pub )?struct[[:space:]]+/, "", sname); sub(/[[:space:]]*\{$/, "", sname)
                    cur_struct = sname
                } else if (depth == 1 && cur_struct != "") {
                    sline = line; gsub(/^[ \t]+|[ \t]+$/, "", sline)
                    if (sline != "" && sline !~ /^(pub|mut|__global|__offset):/ && sline !~ /^}/) {
                        sub(/=.*/, "", sline); gsub(/[ \t]+$/, "", sline)
                        nsf = split(sline, sftoks, /[ \t]+/)
                        if (nsf >= 2 && sftoks[1] ~ /^[a-z_][a-zA-Z0-9_]*$/) {
                            sft = sftoks[2]; sub(/^[&*?]+/, "", sft); sub(/^.*\./, "", sft)
                            if (sft ~ /^[A-Z][a-zA-Z0-9_]*$/) {
                                fkey = cur_struct SUBSEP sftoks[1]
                                if (!(fkey in struct_field_type)) struct_field_type[fkey] = sft
                                else if (struct_field_type[fkey] != sft) struct_field_type[fkey] = "__AMBIG__"
                            }
                        }
                    }
                }

            is_def_line = 0
            if (depth == 0 && match(line, /^(pub )?fn[[:space:]]+(\([^)]*\)[[:space:]]+)?([a-zA-Z0-9_]+)[[:space:]]*\(/)) {
                is_def_line = 1
                sig_full = substr(line, RSTART, RLENGTH)
                is_pub = (sig_full ~ /^pub /) ? 1 : 0
                recv_raw = ""
                if (match(sig_full, /\([^)]*\)/)) {
                    # Distinguish receiver `(r Type)` before fn name from trailing `(`
                    before_open = substr(sig_full, 1, RSTART - 1)
                    if (before_open ~ /^(pub )?fn[[:space:]]+$/) {
                        recv_raw = substr(sig_full, RSTART, RLENGTH)
                    }
                }
                recv_type = (recv_raw != "") ? extract_recv_type(recv_raw) : ""
                tmp = sig_full
                sub(/^(pub )?fn[[:space:]]+(\([^)]*\)[[:space:]]+)?/, "", tmp)
                sub(/[[:space:]]*\($/, "", tmp)
                cur_fn = tmp
                cur_recv = recv_type
                if (recv_raw != "" && recv_type != "") {
                    rinner = recv_raw
                    gsub(/^\(|\)$/, "", rinner)
                    gsub(/^[ \t]+|[ \t]+$/, "", rinner)
                    nrt = split(rinner, rtoks, /[ \t]+/)
                    if (nrt >= 2) {
                        rvar = rtoks[nrt - 1]
                        if (rvar != "mut") record_typed_var(cur_mod, cur_fn, rvar, recv_type)
                    }
                }
                if (recv_raw == "") {
                    record_fn_ret(cur_mod, cur_fn, line)
                }
                # Parse parameter list types for receiver-scoped method tracking.
                plist = line
                sub(/^(pub )?fn[[:space:]]+(\([^)]*\)[[:space:]]+)?[a-zA-Z0-9_]+[[:space:]]*\(/, "", plist)
                sub(/\).*/, "", plist)
                np = split(plist, pitems, ",")
                for (pi = 1; pi <= np; pi++) {
                    pi_s = pitems[pi]
                    gsub(/^[ \t]+|[ \t]+$/, "", pi_s)
                    sub(/^mut[ \t]+/, "", pi_s)
                    npt = split(pi_s, ptoks, /[ \t]+/)
                    if (npt == 2) record_typed_var(cur_mod, cur_fn, ptoks[1], ptoks[2])
                }
                if (recv_type != "") recv_has_m[cur_mod SUBSEP recv_type SUBSEP tmp] = 1
                if (tmp !~ /^C\./ && tmp != "main" && tmp != "str" && tmp != "free" && tmp != "clone" && tmp != "init") {
                    ndefs++; def_fn[ndefs] = tmp; def_mod[ndefs] = cur_mod
                    def_recv[ndefs] = recv_type; def_pub[ndefs] = is_pub; def_loc[ndefs] = rel ":" FNR
                }
            }

            # Track simple local initializations: struct literal, fn return call, or field chain alias.
            if (depth > 0 && cur_fn != "") {
                tline = line
                gsub(/^[ \t]+/, "", tline)
                sub(/^mut[ \t]+/, "", tline)
                if (match(tline, /^[a-z_][a-zA-Z0-9_]*[ \t]*:=[ \t]*&?([a-z_][a-zA-Z0-9_]*\.)?[A-Z][a-zA-Z0-9_]*[ \t]*\{/)) {
                    mstr = substr(tline, RSTART, RLENGTH); sub(/[ \t]*\{$/, "", mstr)
                    split(mstr, mparts, ":="); lv = mparts[1]; lt = mparts[2]
                    gsub(/[ \t&]+/, "", lv); gsub(/[ \t&]+/, "", lt)
                    record_typed_var(cur_mod, cur_fn, lv, lt)
                } else if (match(tline, /^[a-z_][a-zA-Z0-9_]*[ \t]*:=[ \t]*([a-z_][a-zA-Z0-9_]*\.)?[a-z_][a-zA-Z0-9_]*[ \t]*\(/)) {
                    mstr = substr(tline, RSTART, RLENGTH); sub(/[ \t]*\($/, "", mstr)
                    split(mstr, mparts, ":="); lv = mparts[1]; rhs_c = mparts[2]
                    gsub(/[ \t]+/, "", lv); gsub(/[ \t]+/, "", rhs_c)
                    var_ret_call[cur_mod SUBSEP cur_fn SUBSEP lv] = rhs_c
                } else if (match(tline, /^[a-z_][a-zA-Z0-9_]*[ \t]*:=[ \t]*(unsafe[ \t]*\{[ \t]*)?[a-z_][a-zA-Z0-9_]*(\.[a-z_][a-zA-Z0-9_]*)+[ \t]*(\}|$)/)) {
                    mstr = substr(tline, RSTART, RLENGTH)
                    split(mstr, mparts, ":="); lv = mparts[1]; rhs_a = mparts[2]
                    gsub(/[ \t]+/, "", lv); sub(/^[ \t]*unsafe[ \t]*\{[ \t]*/, "", rhs_a)
                    sub(/[ \t]*\}$/, "", rhs_a); gsub(/[ \t]+/, "", rhs_a)
                    var_alias[cur_mod SUBSEP cur_fn SUBSEP lv] = rhs_a
                }
            }

            # Scan calls (excluding the definition header line itself and self-recursion).
            if (!is_def_line && index(line, "(") > 0) {
                nc = split(line, cparts, /\(/)
                for (ci = 1; ci < nc; ci++) {
                    cp = cparts[ci]
                    sub(/[[:space:]]+$/, "", cp)
                    if (match(cp, /[)\]}]\.[a-zA-Z0-9_]+$/)) {
                        cname = substr(cp, RSTART + 2, RLENGTH - 2)
                        if (cname == cur_fn && cur_recv != "") continue
                        lit_qt = ""
                        if (match(cp, /([a-z_][a-zA-Z0-9_]*\.)?[A-Z][a-zA-Z0-9_]*[ \t]*\{[^}]*\}\)[ \t]*\.[a-zA-Z0-9_]+$/)) {
                            lit_seg = substr(cp, RSTART, RLENGTH)
                            sub(/[ \t]*\{.*/, "", lit_seg); sub(/^.*\./, "", lit_seg)
                            lit_qt = lit_seg
                        }
                        n_mcalls++; mc_mod[n_mcalls] = cur_mod; mc_fn[n_mcalls] = cname
                        mc_qual[n_mcalls] = ""; mc_chain[n_mcalls] = ""; mc_cfn[n_mcalls] = cur_fn; mc_qtype[n_mcalls] = lit_qt
                    } else if (match(cp, /([a-zA-Z0-9_]+\.)+[a-zA-Z0-9_]+$/)) {
                        full_c = substr(cp, RSTART, RLENGTH); last_dot = 0
                        for (di = length(full_c); di >= 1; di--) {
                            if (substr(full_c, di, 1) == ".") { last_dot = di; break }
                        }
                        chain_s = substr(full_c, 1, last_dot - 1); cname = substr(full_c, last_dot + 1)
                        qual = chain_s; if (index(qual, ".") > 0) sub(/^.*\./, "", qual)
                        qtype = ((cur_mod SUBSEP cur_fn SUBSEP qual) in var_type) ? var_type[cur_mod SUBSEP cur_fn SUBSEP qual] : ""
                        if (cname == cur_fn && cur_recv != "" && qtype == cur_recv) continue
                        n_mcalls++; mc_mod[n_mcalls] = cur_mod; mc_fn[n_mcalls] = cname
                        mc_qual[n_mcalls] = qual; mc_chain[n_mcalls] = chain_s; mc_cfn[n_mcalls] = cur_fn; mc_qtype[n_mcalls] = qtype
                    } else if (match(cp, /[a-zA-Z0-9_]+$/)) {
                        cname = substr(cp, RSTART, RLENGTH)
                        if (cname == cur_fn && cur_recv == "") continue
                        n_fcalls++; fc_mod[n_fcalls] = cur_mod; fc_fn[n_fcalls] = cname
                    }
                }
            }

            # Scan non-call identifier references (function values, callbacks), excluding def header and self-refs.
            if (!is_def_line) {
                r = line
                gsub(/[^a-zA-Z0-9_]+/, " ", r)
                nr = split(r, rparts, " ")
                for (ri = 1; ri <= nr; ri++) {
                    tok = rparts[ri]
                    if (tok ~ /^[0-9]/) sub(/^[0-9]+/, "", tok)
                    if (tok == "") continue
                    if (tok == cur_fn) continue
                    mod_refs[cur_mod SUBSEP tok] = 1
                }
            }

            # Track brace depth for enclosing function scope (so self-calls are excluded).
            o_b = gsub(/\{/, "{", line)
            c_b = gsub(/\}/, "}", line)
            depth += (o_b - c_b)
            if (depth <= 0) { depth = 0; cur_fn = ""; cur_recv = ""; cur_struct = ""; cur_iface = "" }
        }
        END {
            # Index free calls by (mod, fn) and fn.
            for (ci = 1; ci <= n_fcalls; ci++) {
                f_mod = fc_mod[ci]; f_name = fc_fn[ci]
                free_mod_hit[f_mod SUBSEP f_name] = 1
                free_fn_mods[f_name] = free_fn_mods[f_name] " " f_mod
            }
            # Index dot/method calls by (fn, mod, qtype), resolving chains via struct fields & fn returns.
            for (ci = 1; ci <= n_mcalls; ci++) {
                m_mod = mc_mod[ci]; m_name = mc_fn[ci]; m_qual = mc_qual[ci]; m_qt = mc_qtype[ci]
                if (m_qt == "" && mc_chain[ci] != "") {
                    m_qt = resolve_chain_type(m_mod, mc_cfn[ci], mc_chain[ci], 0)
                    if (m_qt == "__AMBIG__") m_qt = ""
                }
                if (m_qt != "") {
                    typed_m_hit[m_qt SUBSEP m_name] = 1
                    typed_m_mod_hit[m_mod SUBSEP m_qt SUBSEP m_name] = 1
                } else {
                    # Module-qualified call mod.fn() or untyped chained receiver obj.field.fn()
                    untyped_m_mod_hit[m_mod SUBSEP m_name] = 1
                    if (m_qual != "") {
                        untyped_m_qual_hit[m_mod SUBSEP m_qual SUBSEP m_name] = 1
                    }
                    untyped_m_fn_mods[m_name] = untyped_m_fn_mods[m_name] " " m_mod
                }
            }

            for (i = 1; i <= ndefs; i++) {
                fn = def_fn[i]
                dm = def_mod[i]
                dr = def_recv[i]
                dp = def_pub[i]
                live = 0

                if (dr != "") {
                    # Receiver method: strictly require dot-call matching receiver type (never masked by bare free call or known-different receiver type!).
                    if ((dm SUBSEP dr SUBSEP fn) in typed_m_mod_hit) {
                        live = 1
                    } else if (dp && ((dr SUBSEP fn) in typed_m_hit)) {
                        live = 1
                    } else if ((dm SUBSEP fn) in untyped_m_mod_hit) {
                        live = 1
                    } else if (dp && (fn in untyped_m_fn_mods)) {
                        nm = split(untyped_m_fn_mods[fn], mlist, " ")
                        for (mi = 1; mi <= nm; mi++) {
                            cm = mlist[mi]
                            if (cm == "" || cm == dm) continue
                            if ((cm SUBSEP dm) in mod_imports) {
                                live = 1; break
                            }
                        }
                    }
                    # Also allow function-value reference in same module (or importing module for pub).
                    if (!live && ((dm SUBSEP fn) in mod_refs)) { live = 1 }
                    if (!live && n_ifaces > 0) {
                        for (ii = 1; ii <= n_ifaces; ii++) {
                            ik = iface_keys[ii]; im = iface_mod[ik]; ip = iface_pub[ik]; in_n = iface_name[ik]
                            if (!((ik SUBSEP fn) in iface_has_m)) continue
                            if (dm != im && (!ip || !((dm SUBSEP im) in mod_imports))) continue
                            nm_i = split(iface_methods[ik], im_list, " "); sat = (nm_i > 0)
                            for (mi = 1; mi <= nm_i; mi++) {
                                if (!((dm SUBSEP dr SUBSEP im_list[mi]) in recv_has_m)) { sat = 0; break }
                            }
                            if (!sat) continue
                            if (((in_n SUBSEP fn) in typed_m_hit) || ((im SUBSEP fn) in untyped_m_mod_hit)) { live = 1; break }
                            if (ip && (fn in untyped_m_fn_mods)) {
                                nm = split(untyped_m_fn_mods[fn], mlist, " ")
                                for (mi = 1; mi <= nm; mi++) {
                                    cm = mlist[mi]
                                    if (cm != "" && (cm SUBSEP im) in mod_imports) { live = 1; break }
                                }
                                if (live) break
                            }
                        }
                    }
                } else {
                    # Free function: private only visible in own module; pub visible in own module or importing modules.
                    if ((dm SUBSEP fn) in free_mod_hit) { live = 1 }
                    else if ((dm SUBSEP fn) in untyped_m_qual_hit) { live = 1 }
                    else if ((dm SUBSEP fn) in mod_refs) { live = 1 }
                    else if (dp) {
                        if (fn in free_fn_mods) {
                            nm = split(free_fn_mods[fn], mlist, " ")
                            for (mi = 1; mi <= nm; mi++) {
                                cm = mlist[mi]
                                if (cm != "" && ((cm SUBSEP dm) in mod_imports)) { live = 1; break }
                            }
                        }
                        if (!live && (fn in untyped_m_fn_mods)) {
                            nm = split(untyped_m_fn_mods[fn], mlist, " ")
                            for (mi = 1; mi <= nm; mi++) {
                                cm = mlist[mi]
                                if (cm != "" && ((cm SUBSEP dm) in mod_imports || (cm SUBSEP dm SUBSEP fn) in untyped_m_qual_hit)) { live = 1; break }
                            }
                        }
                    }
                }

                if (!live) {
                    print dm "\t" fn "\t" def_loc[i]
                }
            }
        }
    ' < "${file_list}" | sort -u > "${out_file}"
}

check_cuda_malloc_managed() {
    local scan_cuda_dir="$1"
    local cu_list=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && cu_list+=("${f}")
    done < <(find "${scan_cuda_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)
    if [[ "${#cu_list[@]}" -eq 0 ]]; then
        return 0
    fi
    # Strip // and /* */ comments and string literals across lines so multi-line or
    # comment-split `cudaMallocManaged /* ... */ (` and macro aliases cannot evade.
    awk '
        function strip_c(raw,    out, i, n, ch, nxt) {
            out = ""; i = 1; n = length(raw)
            while (i <= n) {
                ch = substr(raw, i, 1)
                nxt = (i < n) ? substr(raw, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; out = out " "; i += 2 }
                    else { i++ }
                    continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\"") { in_dq = 0; out = out " " }
                    i++; continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; out = out " "; i += 2; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch; i++
            }
            return out
        }
        FNR == 1 { in_block = 0; in_dq = 0 }
        {
            code = strip_c($0)
            if (code ~ /(^|[^A-Za-z0-9_])cudaMallocManaged([^A-Za-z0-9_]|$)/ ||
                code ~ /cuda[ \t]*##[ \t]*MallocManaged/) {
                print FILENAME ":" FNR ": " $0
            }
        }
    ' "${cu_list[@]}" || true
}

check_module_test_coverage() {
    local scan_src_dir="$1"
    local mod_dir mod test_count
    for mod_dir in "${scan_src_dir}"/*/; do
        [[ -d "${mod_dir}" ]] || continue
        mod="$(basename "${mod_dir}")"
        test_count="$(find "${mod_dir}" -maxdepth 2 -type f -name '*_test.v' | wc -l | tr -d ' ')"
        if [[ "${test_count}" -eq 0 ]]; then
            printf '  [FAIL] module src/%s has 0 *_test.v files\n' "${mod}"
        fi
    done
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    ST_DIR="${TMP_DIR}/self_test_src"
    mkdir -p "${ST_DIR}/arm1" "${ST_DIR}/arm2" "${ST_DIR}/green"

    # Sabotage Arm 1: empty-struct mode:0 no-op dispatcher call
    cat > "${ST_DIR}/arm1/bad_dispatch.v" <<'EOF'
module model
fn bad_step() {
	_ = dispatch_demo_ops(DemoOpsArgs{}, stream)
}
EOF
    ARM1_HITS="$(check_empty_struct_dispatch "${ST_DIR}/arm1")"
    if [[ -z "${ARM1_HITS}" ]]; then
        echo "SELF-TEST FAIL: empty-struct dispatch watchdog did not fire RED on sabotaged input" >&2
        exit 1
    fi

    # Sabotage Arm 2: write-only HostKvStreamPool (put_page without get_page*)
    cat > "${ST_DIR}/arm2/bad_kv.v" <<'EOF'
module kv
fn bad_cache() {
	pt.host_kv_pool.put_page(phash, 0, data) or {}
}
EOF
    ARM2_HITS="$(check_host_kv_write_only "${ST_DIR}/arm2")"
    if [[ -z "${ARM2_HITS}" ]]; then
        echo "SELF-TEST FAIL: HostKvStreamPool write-only watchdog did not fire RED on sabotaged input" >&2
        exit 1
    fi

    # Sabotage Arm 3 (Check 6): test-only wired model entrypoint (no production caller)
    mkdir -p "${ST_DIR}/arm3/src/model"
    cat > "${ST_DIR}/arm3/src/model/_sabotage_testonly_wire.v" <<'EOF'
module model
pub fn (mut m Qwen4ExpModel) propose_sabotage_unwired() {
}
EOF
    cat > "${ST_DIR}/arm3/src/_sabotage_testonly_test.v" <<'EOF'
module main
fn test_sabotage_only_caller() {
	m.propose_sabotage_unwired()
}
EOF
    ARM3_EPS="${TMP_DIR}/arm3_eps.txt"
    extract_model_entrypoints "${ST_DIR}/arm3/src" > "${ARM3_EPS}"
    if [[ ! -s "${ARM3_EPS}" ]]; then
        echo "SELF-TEST FAIL: Check 6 extractor found 0 model entrypoints on Arm 3 sabotage input" >&2
        exit 1
    fi
    ARM3_UNWIRED="$(check_model_entrypoints_unwired "${ST_DIR}/arm3/src" "${ARM3_EPS}")"
    if [[ -z "${ARM3_UNWIRED}" ]]; then
        echo "SELF-TEST FAIL: Check 6 (production-only model reachability) did not fire RED on test-only wired sabotage" >&2
        exit 1
    fi

    # Positive Control (GREEN): populated struct + read/write HostKvStreamPool + prod-wired model entrypoint
    mkdir -p "${ST_DIR}/green/src/model"
    cat > "${ST_DIR}/green/good.v" <<'EOF'
module kv
fn good_step() {
	_ = dispatch_demo_ops(DemoOpsArgs{ mode: 1 }, stream)
	pt.host_kv_pool.put_page(phash, 0, data) or {}
	_ = pt.host_kv_pool.get_page_tracked(phash, 0) or { []u8{} }
}
EOF
    cat > "${ST_DIR}/green/src/model/good_model.v" <<'EOF'
module model
pub fn (mut m Qwen4ExpModel) propose_good_wired() {
}
EOF
    cat > "${ST_DIR}/green/src/prod_caller.v" <<'EOF'
module main
fn prod_step() {
	m.propose_good_wired()
}
EOF
    GREEN1_HITS="$(check_empty_struct_dispatch "${ST_DIR}/green")"
    GREEN2_HITS="$(check_host_kv_write_only "${ST_DIR}/green")"
    GREEN3_EPS="${TMP_DIR}/green3_eps.txt"
    extract_model_entrypoints "${ST_DIR}/green/src" > "${GREEN3_EPS}"
    GREEN3_UNWIRED="$(check_model_entrypoints_unwired "${ST_DIR}/green/src" "${GREEN3_EPS}")"
    if [[ -n "${GREEN1_HITS}" || -n "${GREEN2_HITS}" || ! -s "${GREEN3_EPS}" || -n "${GREEN3_UNWIRED}" ]]; then
        echo "SELF-TEST FAIL: watchdog false-positive on clean positive control" >&2
        exit 1
    fi

    # Sabotage Arm 4 (Check 7): contradictory DFlash2/replay/tool-delta gate
    mkdir -p "${ST_DIR}/arm4/src/model" "${ST_DIR}/arm4/src/scheduler" "${ST_DIR}/arm4/src/server"
    cat > "${ST_DIR}/arm4/src/model/qwen4_forward.v" <<'EOF'
if !batch.dry_run && m.dflash_ready() && !batch.staged_gdn && bsz <= dflash_max_batch {
EOF
    cat > "${ST_DIR}/arm4/src/scheduler/scheduler.v" <<'EOF'
if cfg.suffix_replay_enabled && j.bandit.streak >= rcfg.gate_rounds {
EOF
    ARM4_HITS="$(check_contradictory_gates "${ST_DIR}/arm4/src")"
    if [[ -z "${ARM4_HITS}" ]]; then
        echo "SELF-TEST FAIL: Check 7 (contradictory gate watchdog) did not fire RED on sabotage input" >&2
        exit 1
    fi

    # Sabotage Arm 5 (Check 8): dead pub fn in module
    mkdir -p "${ST_DIR}/arm5/src/demo"
    cat > "${ST_DIR}/arm5/src/demo/dead.v" <<'EOF'
module demo
pub fn completely_unwired_dead_fn() int { return 42 }
EOF
    ARM5_OUT="${TMP_DIR}/arm5_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm5/src" "${ARM5_OUT}"
    if [[ ! -s "${ARM5_OUT}" ]]; then
        echo "SELF-TEST FAIL: Check 8 (whole-repo pub fn dead-code scanner) did not fire RED on sabotage input" >&2
        exit 1
    fi

    # Sabotage Arm 6 (Check 9): src/*/ module with 0 *_test.v files
    mkdir -p "${ST_DIR}/arm6/src/notest"
    cat > "${ST_DIR}/arm6/src/notest/foo.v" <<'EOF'
module notest
pub fn foo() int { return 1 }
EOF
    ARM6_HITS="$(check_module_test_coverage "${ST_DIR}/arm6/src")"
    if [[ -z "${ARM6_HITS}" ]]; then
        echo "SELF-TEST FAIL: Check 9 (module test coverage watchdog) did not fire RED on 0-test module" >&2
        exit 1
    fi

    # Sabotage Arm 7 (Check 8): dead private fn in module (0 non-test callers)
    mkdir -p "${ST_DIR}/arm7/src/demo"
    cat > "${ST_DIR}/arm7/src/demo/dead_priv.v" <<'EOF'
module demo
fn completely_unwired_private_fn() int { return 7 }
EOF
    ARM7_OUT="${TMP_DIR}/arm7_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm7/src" "${ARM7_OUT}"
    if [[ ! -s "${ARM7_OUT}" ]]; then
        echo "SELF-TEST FAIL: Check 8 (whole-repo fn dead-code scanner) did not fire RED on dead private fn sabotage" >&2
        exit 1
    fi

    # Sabotage Arm 8 (Check 8 anti-evasion): error-string / comment mentions must NOT mask unwired fn
    mkdir -p "${ST_DIR}/arm8/src/demo"
    cat > "${ST_DIR}/arm8/src/demo/masked_by_strings.v" <<'EOF'
module demo
pub fn store_residual_unwired() ! {
	return error("store_residual_unwired: not implemented")
}
pub fn log_only_single_quoted() string {
	/* log_only_single_quoted() */
	return 'log_only_single_quoted(): ok'
}
pub fn real_called_helper() int { return 9 }
pub fn caller() int {
	return real_called_helper()
}
EOF
    ARM8_OUT="${TMP_DIR}/arm8_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm8/src" "${ARM8_OUT}"
    if ! grep -q $'\tstore_residual_unwired\t' "${ARM8_OUT}"; then
        echo "SELF-TEST FAIL: Arm 8 double-quoted string masked unwired fn store_residual_unwired" >&2
        exit 1
    fi
    if ! grep -q $'\tlog_only_single_quoted\t' "${ARM8_OUT}"; then
        echo "SELF-TEST FAIL: Arm 8 single-quoted string/block comment masked unwired fn log_only_single_quoted" >&2
        exit 1
    fi
    if grep -q $'\treal_called_helper\t' "${ARM8_OUT}"; then
        echo "SELF-TEST FAIL: Arm 8 false-positive flagged real called fn real_called_helper" >&2
        exit 1
    fi

    # Sabotage Arm 9 (Check 8 parser accuracy): V backtick rune literals & ${...} interpolation
    mkdir -p "${ST_DIR}/arm9/src/demo"
    cat > "${ST_DIR}/arm9/src/demo/runes_and_interp.v" <<'EOF'
module demo
pub fn after_backtick_dq() int { return 1 }
pub fn after_backtick_sq() int { return 2 }
pub fn interp_sq_fn() string { return 'a' }
pub fn interp_dq_fn() string { return 'b' }
pub fn plain_str_unwired() string { return 'plain_str_unwired()' }
pub fn rune_caller(c u8) string {
	if c == `"` { _ = after_backtick_dq() }
	if c == `'` { _ = after_backtick_sq() }
	s1 := 'prefix ${interp_sq_fn()} suffix'
	s2 := "prefix ${interp_dq_fn()} suffix"
	return s1 + s2
}
EOF
    ARM9_OUT="${TMP_DIR}/arm9_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm9/src" "${ARM9_OUT}"
    for should_be_live in after_backtick_dq after_backtick_sq interp_sq_fn interp_dq_fn; do
        if grep -q $'\t'"${should_be_live}"$'\t' "${ARM9_OUT}"; then
            echo "SELF-TEST FAIL: Arm 9 false-positive flagged live fn ${should_be_live}" >&2
            cat "${ARM9_OUT}" >&2
            exit 1
        fi
    done
    if ! grep -q $'\tplain_str_unwired\t' "${ARM9_OUT}"; then
        echo "SELF-TEST FAIL: Arm 9 plain string masked unwired fn plain_str_unwired" >&2
        exit 1
    fi

    # Sabotage Arm 10 (Check 8 anti-evasion): self-recursive dead fn must NOT evade <=1
    mkdir -p "${ST_DIR}/arm10/src/demo"
    cat > "${ST_DIR}/arm10/src/demo/self_rec.v" <<'EOF'
module demo
pub fn dead_self_recursive(n int) int {
	if n <= 0 { return 0 }
	return dead_self_recursive(n - 1)
}
EOF
    ARM10_OUT="${TMP_DIR}/arm10_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm10/src" "${ARM10_OUT}"
    if ! grep -q $'\tdead_self_recursive\t' "${ARM10_OUT}"; then
        echo "SELF-TEST FAIL: Arm 10 self-recursive dead fn evaded dead-code scanner" >&2
        exit 1
    fi

    # Sabotage Arm 11 (Check 8 scoping): same-name method on unrelated receiver/module must NOT mask dead method
    mkdir -p "${ST_DIR}/arm11/src/alpha" "${ST_DIR}/arm11/src/beta"
    cat > "${ST_DIR}/arm11/src/alpha/alpha.v" <<'EOF'
module alpha
pub struct Alpha { x int }
pub fn (a Alpha) shared_reset() int { return a.x }
EOF
    cat > "${ST_DIR}/arm11/src/beta/beta.v" <<'EOF'
module beta
pub struct Beta { y int }
pub fn (b Beta) shared_reset() int { return b.y }
pub fn call_beta() int {
	b := Beta{ y: 1 }
	return b.shared_reset()
}
EOF
    ARM11_OUT="${TMP_DIR}/arm11_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm11/src" "${ARM11_OUT}"
    if ! grep -q $'^alpha\tshared_reset\t' "${ARM11_OUT}"; then
        echo "SELF-TEST FAIL: Arm 11 unrelated Beta.shared_reset masked dead Alpha.shared_reset" >&2
        cat "${ARM11_OUT}" >&2
        exit 1
    fi
    if grep -q $'^beta\tshared_reset\t' "${ARM11_OUT}"; then
        echo "SELF-TEST FAIL: Arm 11 false-positive flagged live Beta.shared_reset" >&2
        cat "${ARM11_OUT}" >&2
        exit 1
    fi

    # Sabotage Arm 12 (4d): comment-split and multi-line cudaMallocManaged
    mkdir -p "${ST_DIR}/arm12/cuda"
    cat > "${ST_DIR}/arm12/cuda/bad_managed.cu" <<'EOF'
void bad1() {
    cudaMallocManaged /* comment split */
        (&p, 16);
}
void ok_comment() {
    // cudaMallocManaged(&p, 16);
    /* cudaMallocManaged(&p, 16); */
}
EOF
    ARM12_HITS="$(check_cuda_malloc_managed "${ST_DIR}/arm12/cuda")"
    if [[ -z "${ARM12_HITS}" ]]; then
        echo "SELF-TEST FAIL: Arm 12 comment-split/multi-line cudaMallocManaged watchdog did not fire RED" >&2
        exit 1
    fi

    echo "=== check_zero_unwired.sh --self-test ==="
    echo "  [PASS] Arm 1 (empty-struct dispatch sabotage): RED fired as expected"
    echo "  [PASS] Arm 2 (HostKvStreamPool write-only sabotage): RED fired as expected"
    echo "  [PASS] Arm 3 (Check 6 test-only wired model entrypoint sabotage): RED fired as expected"
    echo "  [PASS] Arm 4 (Check 7 contradictory gate sabotage): RED fired as expected"
    echo "  [PASS] Arm 5 (Check 8 whole-repo dead pub fn sabotage): RED fired as expected"
    echo "  [PASS] Arm 6 (Check 9 0-test module sabotage): RED fired as expected"
    echo "  [PASS] Arm 7 (Check 8 whole-repo dead private fn sabotage): RED fired as expected"
    echo "  [PASS] Arm 8 (Check 8 string/comment anti-evasion): RED on masked fns, GREEN on real call"
    echo "  [PASS] Arm 9 (Check 8 backtick rune literals + \${...} interp): GREEN on live calls, RED on plain string"
    echo "  [PASS] Arm 10 (Check 8 self-recursive dead fn anti-evasion): RED fired as expected"
    echo "  [PASS] Arm 11 (Check 8 per-receiver/module method scoping): RED on dead Alpha, GREEN on live Beta"
    echo "  [PASS] Arm 12 (4d multi-line/comment-split cudaMallocManaged): RED fired as expected"
    echo "  [PASS] Positive control (populated dispatch + read/write pool + prod-wired model): GREEN"
    echo "VERDICT: SELF-TEST GREEN"
    exit 0
fi

# ---------------------------------------------------------------------------
# 1. Extract all pub fn from src/cuda/ffi*.v (free functions & receiver methods)
# ---------------------------------------------------------------------------
FFI_PUB_FNS="${TMP_DIR}/ffi_pub_fns.txt"
awk '
    /^pub fn / {
        line = $0
        sub(/^pub fn /, "", line)
        sub(/^\([^)]*\)[ \t]+/, "", line)
        if (match(line, /^[a-zA-Z0-9_]+/)) {
            fn = substr(line, RSTART, RLENGTH)
            print fn "\t" FILENAME ":" FNR
        }
    }
' "${SRC_DIR}"/cuda/ffi*.v | sort -u > "${FFI_PUB_FNS}"

FFI_TOTAL=$(wc -l < "${FFI_PUB_FNS}" | tr -d ' ')
if [[ "${FFI_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 pub fn from src/cuda/ffi*.v (extractor broken)" >&2
    exit 2
fi

# Build set of all function-call tokens in non-test src/ excluding src/cuda/
PROD_SRC_CALLS="${TMP_DIR}/prod_src_calls.txt"
(rg --no-filename --no-line-number \
    --glob '*.v' --glob '!*_test.v' --glob '!**/cuda/**' \
    '[a-zA-Z_][a-zA-Z0-9_]*[[:space:]]*\(' "${SRC_DIR}" || true) \
    | awk '
        /^[[:space:]]*\/\// { next }
        {
            line = $0
            sub(/\/\/.*$/, "", line)
            while (match(line, /(^|[^a-zA-Z0-9_])[a-zA-Z_][a-zA-Z0-9_]*[[:space:]]*\(/)) {
                seg = substr(line, RSTART, RLENGTH)
                sub(/^[^a-zA-Z0-9_]+/, "", seg)
                sub(/[[:space:]]*\($/, "", seg)
                print seg
                line = substr(line, RSTART + RLENGTH)
            }
        }
    ' | sort -u > "${PROD_SRC_CALLS}"

# Also check C.es_* direct calls in non-test src/ excluding src/cuda/
PROD_DIRECT_C_ES="${TMP_DIR}/prod_direct_c_es.txt"
(rg --no-filename --no-line-number \
    --glob '*.v' --glob '!*_test.v' --glob '!**/cuda/**' \
    -o '\bC\.es_[a-zA-Z0-9_]+\b' "${SRC_DIR}" || true) \
    | sed 's/^C\.//' | sort -u > "${PROD_DIRECT_C_ES}"

# Determine live vs unwired FFI pub fn
FFI_LIVE_NAMES="${TMP_DIR}/ffi_live_names.txt"
FFI_UNWIRED="${TMP_DIR}/ffi_unwired.txt"
: > "${FFI_LIVE_NAMES}"
: > "${FFI_UNWIRED}"

awk -v calls_file="${PROD_SRC_CALLS}" -v live_out="${FFI_LIVE_NAMES}" -v unwired_out="${FFI_UNWIRED}" '
    BEGIN {
        while ((getline c < calls_file) > 0) {
            called[c] = 1
        }
        close(calls_file)
    }
    {
        fn = $1
        loc = $2
        if (fn in called) {
            print fn > live_out
        } else {
            print fn "\t" loc > unwired_out
        }
    }
' "${FFI_PUB_FNS}"

# Secondary pass: an FFI pub fn called by another live FFI pub fn in src/cuda/ffi*.v
# is still checked against non-test src/ excluding src/cuda/ per gate spec; we do NOT
# exempt internal-only src/cuda/ calls.

FFI_UNWIRED_COUNT=$(wc -l < "${FFI_UNWIRED}" | tr -d ' ')

# ---------------------------------------------------------------------------
# 2. Extract all es_* exports from kernels/include/es_kernels.h and es_kernels/*.h
# ---------------------------------------------------------------------------
CUDA_EXPORTS="${TMP_DIR}/cuda_exports.txt"
HEADER_FILES=("${HEADER_FILE}")
HEADER_SPLIT_DIR="$(dirname "${HEADER_FILE}")/es_kernels"
if [[ -d "${HEADER_SPLIT_DIR}" ]]; then
    for _hf in "${HEADER_SPLIT_DIR}"/*.h; do
        [[ -f "${_hf}" ]] && HEADER_FILES+=("${_hf}")
    done
fi
awk '
    /^[[:space:]]*\/\// { next }
    /^[[:space:]]*\*/ { next }
    /^[[:space:]]*\/\*/ { next }
    {
        line = $0
        sub(/\/\/.*$/, "", line)
        while (match(line, /(^|[^a-zA-Z0-9_])es_[a-z0-9_]+[[:space:]]*\(/)) {
            seg = substr(line, RSTART, RLENGTH)
            sub(/^[^a-zA-Z0-9_]+/, "", seg)
            sub(/[[:space:]]*\($/, "", seg)
            print seg
            line = substr(line, RSTART + RLENGTH)
        }
    }
' "${HEADER_FILES[@]}" | sort -u > "${CUDA_EXPORTS}"

CUDA_TOTAL=$(wc -l < "${CUDA_EXPORTS}" | tr -d ' ')
if [[ "${CUDA_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 es_* exports from ${HEADER_FILE} (extractor broken)" >&2
    exit 2
fi

# Map each C.es_* call in src/cuda/ffi*.v to its enclosing pub fn
FFI_TO_ES="${TMP_DIR}/ffi_to_es.txt"
awk '
    /^pub fn / {
        line = $0
        sub(/^pub fn /, "", line)
        sub(/^\([^)]*\)[ \t]+/, "", line)
        if (match(line, /^[a-zA-Z0-9_]+/)) {
            cur_fn = substr(line, RSTART, RLENGTH)
        } else {
            cur_fn = ""
        }
        next
    }
    /^\}/ {
        cur_fn = ""
        next
    }
    cur_fn != "" && /C\.es_[a-z0-9_]+/ {
        line = $0
        while (match(line, /C\.es_[a-z0-9_]+/)) {
            sym = substr(line, RSTART + 2, RLENGTH - 2)
            print sym "\t" cur_fn
            line = substr(line, RSTART + RLENGTH)
        }
    }
' "${SRC_DIR}"/cuda/ffi*.v | sort -u > "${FFI_TO_ES}"

# Find all es_* symbols invoked as calls inside kernels/cuda/**/*.cu (excluding definitions/comments/declarations)
CU_INTERNAL_CALLS="${TMP_DIR}/cu_internal_calls.txt"
(rg --no-filename --no-line-number --glob '*.cu' --glob '*.cuh' \
    '\bes_[a-z0-9_]+[[:space:]]*\(' "${CUDA_DIR}" || true) \
    | awk '
        /^[[:space:]]*\/\// { next }
        /^[[:space:]]*\*/ { next }
        /^[[:space:]]*\/\*/ { next }
        /^[[:space:]]*(extern[[:space:]]+"C"[[:space:]]+)?(static[[:space:]]+)?(inline[[:space:]]+)?(const[[:space:]]+)?(es_status_t|int|int32_t|int64_t|uint32_t|uint64_t|void|float|double|bool)[[:space:]]+\*?[[:space:]]*es_[a-z0-9_]+[[:space:]]*\(/ { next }
        {
            line = $0
            sub(/\/\/.*$/, "", line)
            while (match(line, /(^|[^a-zA-Z0-9_])es_[a-z0-9_]+[[:space:]]*\(/)) {
                seg = substr(line, RSTART, RLENGTH)
                sub(/^[^a-zA-Z0-9_]+/, "", seg)
                sub(/[[:space:]]*\($/, "", seg)
                print seg
                line = substr(line, RSTART + RLENGTH)
            }
        }
    ' | sort -u > "${CU_INTERNAL_CALLS}"

CUDA_UNWIRED="${TMP_DIR}/cuda_unwired.txt"
awk -v ffi_live_file="${FFI_LIVE_NAMES}" \
    -v ffi_map_file="${FFI_TO_ES}" \
    -v direct_c_file="${PROD_DIRECT_C_ES}" \
    -v cu_calls_file="${CU_INTERNAL_CALLS}" '
    BEGIN {
        while ((getline fn < ffi_live_file) > 0) {
            ffi_live[fn] = 1
        }
        close(ffi_live_file)
        while ((getline line < ffi_map_file) > 0) {
            split(line, a, "\t")
            if (a[2] in ffi_live) {
                es_via_live_ffi[a[1]] = 1
            }
        }
        close(ffi_map_file)
        while ((getline s < direct_c_file) > 0) {
            direct_c[s] = 1
        }
        close(direct_c_file)
        while ((getline s < cu_calls_file) > 0) {
            cu_called[s] = 1
        }
        close(cu_calls_file)
    }
    {
        sym = $1
        if ((sym in es_via_live_ffi) || (sym in direct_c) || (sym in cu_called)) {
            next
        }
        print sym
    }
' "${CUDA_EXPORTS}" > "${CUDA_UNWIRED}"

CUDA_UNWIRED_COUNT=$(wc -l < "${CUDA_UNWIRED}" | tr -d ' ')

# ---------------------------------------------------------------------------
# 3. Extract all fields of RuntimeConfig in src/config/runtime_config.v
# ---------------------------------------------------------------------------
CFG_FIELDS="${TMP_DIR}/cfg_fields.txt"
awk '
    /^pub struct RuntimeConfig \{/ { in_s = 1; next }
    in_s && /^\}/ { in_s = 0; exit }
    in_s && /^[ \t]+[a-z][a-z0-9_]*[ \t]+/ {
        if ($1 != "pub" && $1 != "mut:") {
            print $1
        }
    }
' "${CONFIG_FILE}" > "${CFG_FIELDS}"

CFG_TOTAL=$(wc -l < "${CFG_FIELDS}" | tr -d ' ')
if [[ "${CFG_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 RuntimeConfig fields from ${CONFIG_FILE} (extractor broken)" >&2
    exit 2
fi

# Also map fields read inside live helper pub fns of runtime_config.v
# (excluding serialization, validation, and knob-mutation boilerplate).
CFG_HELPER_READS="${TMP_DIR}/cfg_helper_reads.txt"
awk -v calls_file="${PROD_SRC_CALLS}" '
    BEGIN {
        while ((getline c < calls_file) > 0) {
            called[c] = 1
        }
        close(calls_file)
        skip["new_config_store"] = 1
        skip["knob_json_value"] = 1
        skip["knobs_json"] = 1
        skip["validate_config"] = 1
        skip["apply_knob_locked"] = 1
        skip["update_knobs"] = 1
    }
    /^pub fn / {
        line = $0
        sub(/^pub fn /, "", line)
        sub(/^\([^)]*\)[ \t]+/, "", line)
        if (match(line, /^[a-zA-Z0-9_]+/)) {
            cur_fn = substr(line, RSTART, RLENGTH)
        } else {
            cur_fn = ""
        }
        next
    }
    /^\}/ {
        cur_fn = ""
        next
    }
    cur_fn != "" && !(cur_fn in skip) && (cur_fn in called) {
        line = $0
        sub(/\/\/.*$/, "", line)
        while (match(line, /\.[a-z][a-z0-9_]*/)) {
            fld = substr(line, RSTART + 1, RLENGTH - 1)
            rest = substr(line, RSTART + RLENGTH)
            if (rest !~ /^[[:space:]]*=([^=]|$)/) {
                print fld
            }
            line = rest
        }
    }
' "${CONFIG_FILE}" | sort -u > "${CFG_HELPER_READS}"

CFG_UNWIRED="${TMP_DIR}/cfg_unwired.txt"
: > "${CFG_UNWIRED}"

CFG_PENDING="${TMP_DIR}/cfg_pending.txt"
grep -vxFf "${CFG_HELPER_READS}" "${CFG_FIELDS}" > "${CFG_PENDING}" || true

if [[ -s "${CFG_PENDING}" ]]; then
    CFG_SRC_READS="${TMP_DIR}/cfg_src_reads.txt"
    (rg --no-filename --no-line-number \
        --glob '*.v' --glob '!*_test.v' \
        --glob '!runtime_config.v' --glob '!knob_descriptors.v' \
        '\.[a-z][a-z0-9_]*' "${SRC_DIR}" || true) \
        | LC_ALL=C awk -v fields_file="${CFG_PENDING}" '
            BEGIN {
                while ((getline f < fields_file) > 0) {
                    if (f != "") want[f] = 1
                }
                close(fields_file)
            }
            /^[[:space:]]*\/\// { next }
            {
                n = split($0, parts, /\./)
                for (i = 2; i <= n; i++) {
                    seg = parts[i]
                    if (match(seg, /^[a-z][a-z0-9_]*/)) {
                        fld = substr(seg, 1, RLENGTH)
                        if (fld in want) {
                            rest = substr(seg, RLENGTH + 1)
                            if (rest !~ /^[[:space:]]*=([^=]|$)/) {
                                seen[fld] = 1
                            }
                        }
                    }
                }
            }
            END {
                for (f in seen) print f
            }
        ' | sort -u > "${CFG_SRC_READS}"
    grep -vxFf "${CFG_SRC_READS}" "${CFG_PENDING}" > "${CFG_UNWIRED}" || true
fi

CFG_UNWIRED_COUNT=$(wc -l < "${CFG_UNWIRED}" | tr -d ' ')

# ---------------------------------------------------------------------------
# 6. Production-Only Reachability of Model Entrypoints (Zero Test-Only Wiring)
# ---------------------------------------------------------------------------
MODEL_EPS="${TMP_DIR}/model_entrypoints.txt"
extract_model_entrypoints "${SRC_DIR}" > "${MODEL_EPS}"
MODEL_EP_TOTAL=$(wc -l < "${MODEL_EPS}" | tr -d ' ')
if [[ "${MODEL_EP_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 model entrypoints from ${SRC_DIR}/model/*.v (extractor broken)" >&2
    exit 2
fi

MODEL_EP_UNWIRED="${TMP_DIR}/model_entrypoints_unwired.txt"
check_model_entrypoints_unwired "${SRC_DIR}" "${MODEL_EPS}" > "${MODEL_EP_UNWIRED}"
MODEL_EP_UNWIRED_COUNT=$(wc -l < "${MODEL_EP_UNWIRED}" | tr -d ' ')

TOTAL_UNWIRED=$(( CUDA_UNWIRED_COUNT + FFI_UNWIRED_COUNT + CFG_UNWIRED_COUNT + MODEL_EP_UNWIRED_COUNT ))

# ---------------------------------------------------------------------------
# 4. Static Watchdogs: zero .py, zero sleep in scripts, no-fork, no managed, ISA guard
# ---------------------------------------------------------------------------
WATCHDOG_FAILS=0
WATCHDOG_REPORT="${TMP_DIR}/watchdog_report.txt"
: > "${WATCHDOG_REPORT}"

# 4a. Zero forbidden dynamic-script files in repository (full tree depth; browser web/*.js excluded)
PY_FILES="$(find "${REPO_ROOT}" \( -name '*.py' -o -name '*.rb' -o -name '*.pl' -o -name '*.lua' -o \( -name '*.js' -not -path '*/web/*' \) \) -not -path '*/.git/*' -not -path '*/build/*' || true)"
if [[ -n "${PY_FILES}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] forbidden dynamic-script files detected:\n%s\n' "${PY_FILES}" >> "${WATCHDOG_REPORT}"
fi

# 4b. Zero sleep invocations or unbaselined inline dynamic interpreters in scripts/**/*.sh
SLEEP_HITS="$( (rg -n '^[[:space:]]*sleep[[:space:]]|([;&|]|then|do|\$\(|`)[[:space:]]*sleep[[:space:]]+[^[:space:]#]' "${REPO_ROOT}/scripts" --glob '*.sh' || true) | grep -Ev ':[0-9]+:[[:space:]]*#' || true )"
if [[ -n "${SLEEP_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] forbidden sleep command in scripts/*.sh:\n%s\n' "${SLEEP_HITS}" >> "${WATCHDOG_REPORT}"
fi
DYN_SH_HITS="$( (rg -n '\b(python3?|node|ruby|perl|lua)[[:space:]]+(-[a-zA-Z]*[ce]|-)[[:space:]]' "${REPO_ROOT}/scripts" --glob '*.sh' --glob '!*self_test*' --glob '!*selftest*' || true) | grep -Ev ':[0-9]+:[[:space:]]*#' || true )"
if [[ -n "${DYN_SH_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] forbidden inline dynamic interpreter in scripts/*.sh:\n%s\n' "${DYN_SH_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4c. No raw C.fork() in production src/ (CUDA context corruption hazard)
FORK_HITS="$( (rg -n '\bC\.fork\s*\(' "${SRC_DIR}" --glob '*.v' --glob '!*_test.v' || true) | grep -Ev ':[0-9]+:[[:space:]]*//' || true )"
if [[ -n "${FORK_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] raw C.fork() in production src/:\n%s\n' "${FORK_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4d. Zero cudaMallocManaged in kernels/cuda/ (catches multi-line & comment-split calls)
MANAGED_HITS="$(check_cuda_malloc_managed "${CUDA_DIR}")"
if [[ -n "${MANAGED_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] cudaMallocManaged found in kernels/cuda/:\n%s\n' "${MANAGED_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4e. ISA guard: es_l2_hint.cuh must guard L2::cache_hint on CUDA version / __CUDA_ARCH__
L2_HINT_FILE="${CUDA_DIR}/common/es_l2_hint.cuh"
if [[ -f "${L2_HINT_FILE}" ]]; then
    if ! grep -q '__CUDA_ARCH__' "${L2_HINT_FILE}"; then
        WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
        printf '  [FAIL] ISA guard missing __CUDA_ARCH__ in %s\n' "${L2_HINT_FILE}" >> "${WATCHDOG_REPORT}"
    fi
fi

# 4f. Zero empty-struct mode:0 no-op dispatcher calls in non-test src/
EMPTY_DISPATCH_HITS="$(check_empty_struct_dispatch "${SRC_DIR}")"
if [[ -n "${EMPTY_DISPATCH_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] empty-struct no-op dispatcher call in production src/:\n%s\n' "${EMPTY_DISPATCH_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4g. HostKvStreamPool must not be write-only (put_page without get_page*)
HOST_KV_WO_HITS="$(check_host_kv_write_only "${SRC_DIR}")"
if [[ -n "${HOST_KV_WO_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] HostKvStreamPool.put_page called without get_page* reader in production src/:\n%s\n' "${HOST_KV_WO_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4h. Optional live kernel-coverage watchdog
if [[ -n "${LIVE_COVERAGE_URL}" ]]; then
    COV_JSON="${TMP_DIR}/live_cov.json"
    COV_CODE="$(curl -sS --max-time 15 -o "${COV_JSON}" -w '%{http_code}' "${LIVE_COVERAGE_URL%/}/debug/kernel-coverage" || printf '000')"
    if [[ "${COV_CODE}" != "200" ]]; then
        WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
        printf '  [FAIL] live kernel-coverage HTTP %s from %s\n' "${COV_CODE}" "${LIVE_COVERAGE_URL}" >> "${WATCHDOG_REPORT}"
    else
        LIVE_FAULTS="$(jq -r 'if (type == "object") and has("faulted_jobs") and (.faulted_jobs | type == "number" and floor == .) then (.faulted_jobs | tostring) else -1 end' "${COV_JSON}" 2>/dev/null || echo -1)"
        LIVE_GMISS="$(jq -r 'if (type == "object") and has("graph_misses") and (.graph_misses | type == "number" and floor == .) then (.graph_misses | tostring) else -1 end' "${COV_JSON}" 2>/dev/null || echo -1)"
        if [[ "${LIVE_FAULTS}" != "0" || "${LIVE_GMISS}" != "0" ]]; then
            WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
            printf '  [FAIL] live kernel-coverage unhealthy: faulted_jobs=%s graph_misses=%s\n' "${LIVE_FAULTS}" "${LIVE_GMISS}" >> "${WATCHDOG_REPORT}"
        fi
    fi
fi

# 4i. Check 7: Contradictory gate & pipeline wiring watchdog
CONTRADICT_HITS="$(check_contradictory_gates "${SRC_DIR}")"
if [[ -n "${CONTRADICT_HITS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '  [FAIL] Check 7 contradictory/unwired pipeline gate:\n%s\n' "${CONTRADICT_HITS}" >> "${WATCHDOG_REPORT}"
fi

# 4j. Check 8: Whole-repo pub fn dead-code ratchet across ALL src/ modules
REPO_PUB_UNWIRED="${TMP_DIR}/repo_pub_unwired.txt"
scan_repo_pub_fn_unwired "${SRC_DIR}" "${REPO_PUB_UNWIRED}"
REPO_PUB_UNWIRED_COUNT="$(wc -l < "${REPO_PUB_UNWIRED}" | tr -d ' ')"
RATCHET_FILE="${REPO_ROOT}/scripts/wiring_ratchet.baseline"
RATCHET_BREACHES="${TMP_DIR}/ratchet_breaches.txt"
: > "${RATCHET_BREACHES}"
declare -A RATCHET_CEILING=()
if [[ -f "${RATCHET_FILE}" ]]; then
    while read -r mod max_allowed; do
        [[ -n "${mod}" && "${mod:0:1}" != "#" ]] || continue
        RATCHET_CEILING["${mod}"]="${max_allowed}"
    done < "${RATCHET_FILE}"
fi
for mod_dir in "${SRC_DIR}"/*/; do
    [[ -d "${mod_dir}" ]] || continue
    mod="$(basename "${mod_dir}")"
    max_allowed="${RATCHET_CEILING[${mod}]:-0}"
    cur_cnt="$(awk -v m="${mod}" '$1 == m { c++ } END { print c + 0 }' "${REPO_PUB_UNWIRED}")"
    if [[ "${cur_cnt}" -gt "${max_allowed}" ]]; then
        printf '  [ALARM] module src/%s unwired pub fn=%s exceeds ratchet ceiling=%s\n' "${mod}" "${cur_cnt}" "${max_allowed}" >> "${RATCHET_BREACHES}"
    elif [[ -n "${RATCHET_CEILING[${mod}]+x}" && "${cur_cnt}" -lt "${max_allowed}" ]]; then
        printf '  [STALE] module src/%s unwired pub fn=%s below ratchet ceiling=%s; lower scripts/wiring_ratchet.baseline\n' "${mod}" "${cur_cnt}" "${max_allowed}" >> "${RATCHET_BREACHES}"
    fi
done
if [[ -s "${RATCHET_BREACHES}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    cat "${RATCHET_BREACHES}" >> "${WATCHDOG_REPORT}"
fi

# 4k. Check 9: Every src/*/ module directory must have at least 1 *_test.v file
ZERO_TEST_MODS="$(check_module_test_coverage "${SRC_DIR}")"
if [[ -n "${ZERO_TEST_MODS}" ]]; then
    WATCHDOG_FAILS=$(( WATCHDOG_FAILS + 1 ))
    printf '%s\n' "${ZERO_TEST_MODS}" >> "${WATCHDOG_REPORT}"
fi

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
echo "=== check_zero_unwired.sh ==="
echo "Repo: ${REPO_ROOT}"
echo "CUDA es_* exports (kernels/include/es_kernels.h): ${CUDA_UNWIRED_COUNT} unwired / ${CUDA_TOTAL} total"
echo "FFI pub fn wrappers (src/cuda/ffi*.v):            ${FFI_UNWIRED_COUNT} unwired / ${FFI_TOTAL} total"
echo "RuntimeConfig fields (src/config/runtime_config): ${CFG_UNWIRED_COUNT} unwired / ${CFG_TOTAL} total"
echo "Model entrypoints (src/model/*.v):                ${MODEL_EP_UNWIRED_COUNT} unwired / ${MODEL_EP_TOTAL} total"
echo "Whole-repo pub fn ratchet (all src/* modules):    ${REPO_PUB_UNWIRED_COUNT} unwired (ratchet enforced)"
echo "Static/Live watchdogs (no-py/no-sleep/no-fork/ISA/gates): ${WATCHDOG_FAILS} failures"
echo "TOTAL UNWIRED: ${TOTAL_UNWIRED}"

if [[ "${WATCHDOG_FAILS}" -gt 0 ]]; then
    echo ""
    echo "--- Watchdog Failures (${WATCHDOG_FAILS}) ---"
    cat "${WATCHDOG_REPORT}"
fi

if [[ "${CUDA_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired CUDA es_* exports (${CUDA_UNWIRED_COUNT}) ---"
    sed 's/^/  /' "${CUDA_UNWIRED}"
fi

if [[ "${FFI_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired FFI pub fn wrappers (${FFI_UNWIRED_COUNT}) ---"
    sed "s|${REPO_ROOT}/||g; s/^/  /" "${FFI_UNWIRED}"
fi

if [[ "${CFG_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired RuntimeConfig fields (${CFG_UNWIRED_COUNT}) ---"
    sed 's/^/  /' "${CFG_UNWIRED}"
fi

if [[ "${MODEL_EP_UNWIRED_COUNT}" -gt 0 ]]; then
    echo ""
    echo "--- Unwired Model entrypoints (${MODEL_EP_UNWIRED_COUNT}) ---"
    sed "s|${REPO_ROOT}/||g; s/^/  /" "${MODEL_EP_UNWIRED}"
fi

if [[ "${REPORT_ONLY}" -eq 1 ]]; then
    echo ""
    echo "VERDICT: REPORT-ONLY (exit 0; ${TOTAL_UNWIRED} baseline unwired items detected)"
    exit 0
fi

if [[ "${TOTAL_UNWIRED}" -gt 0 || "${WATCHDOG_FAILS}" -gt 0 ]]; then
    echo "" >&2
    echo "============================================================" >&2
    echo "=== ALARM: UNWIRED / DEAD CODE DETECTED — BUILD BLOCKED ===" >&2
    echo "============================================================" >&2
    echo "VERDICT: RED (${TOTAL_UNWIRED} unwired items, ${WATCHDOG_FAILS} watchdog failures)" >&2
    exit 1
fi

echo ""
echo "VERDICT: GREEN (0 unwired items, 0 watchdog failures)"
exit 0
