#!/usr/bin/env bash
# single_compile_hook.sh — Antigravity PreToolUse hook enforcing
# SINGLE-COMPILE-NO-LOOPS: ONE compile/verify shot per (session, cmd_class, tree_fp).
# Pure Bash + jq + awk + sha256sum + git (zero dynamic interpreters; zero SKIP_* bypasses).
# Workspace PreToolUse hooks fail OPEN on non-zero exit or invalid JSON, so this script
# ALWAYS emits valid JSON on stdout and exits 0.
set -uo pipefail

declare -a _SC_TMPS=()
cleanup_sc_tmp() {
    local p=""
    for p in "${_SC_TMPS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -f "${p}"
        fi
    done
}
trap cleanup_sc_tmp EXIT

emit_allow() {
    printf '%s\n' '{"decision":"allow"}'
    exit 0
}

emit_deny() {
    local reason="$1"
    if command -v jq >/dev/null 2>&1; then
        jq -cn --arg reason "${reason}" '{"decision":"deny","reason":$reason}'
    else
        printf '{"decision":"deny","reason":"SINGLE-COMPILE-NO-LOOPS BLOCK: Compile/verify retry denied."}\n'
    fi
    exit 0
}

if ! command -v jq >/dev/null 2>&1; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: jq is required to evaluate PreToolUse policy."
fi

PAYLOAD="$(cat)"
if [[ -z "${PAYLOAD}" ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Empty PreToolUse payload (fail-closed)."
fi

jq_valid_rc=0
jq -e 'type == "object" and ([.. | strings | select(contains("\u0000"))] | length == 0)' \
    >/dev/null 2>&1 <<< "${PAYLOAD}" || jq_valid_rc=$?
if [[ "${jq_valid_rc}" -ne 0 ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Malformed PreToolUse JSON or forbidden NUL byte (fail-closed)."
fi

tc_valid_rc=0
jq -e '
  (.toolCall | type == "object") and
  (.toolCall.name | type == "string" and length > 0) and
  (if .toolCall.name == "run_command" then
    ((.toolCall.args // {}) | (type == "object") and
      ((has("CommandLine") | not) or (.CommandLine | type == "string")) and
      ((has("command") | not) or (.command | type == "string")))
   else true end)
' >/dev/null 2>&1 <<< "${PAYLOAD}" || tc_valid_rc=$?
if [[ "${tc_valid_rc}" -ne 0 ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Missing/invalid toolCall.name or non-string CommandLine (fail-closed)."
fi

B64_OUT=""
jq_unpack_rc=0
B64_OUT="$(jq -r '
  def s: if type == "string" then . else "" end;
  [
    (.conversationId | s),
    (.cwd | s),
    ((.workspacePaths[0]? // "") | s),
    (.toolCall.name | s),
    ((.toolCall.args.CommandLine // .toolCall.args.command // "") | s)
  ] | map("b64:" + @base64) | .[]
' <<< "${PAYLOAD}")" || jq_unpack_rc=$?
if [[ "${jq_unpack_rc}" -ne 0 || -z "${B64_OUT}" ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to unpack PreToolUse fields (fail-closed)."
fi

mapfile -t B64_FIELDS <<< "${B64_OUT}"
if [[ "${#B64_FIELDS[@]}" -ne 5 ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Unexpected PreToolUse field count (fail-closed)."
fi

b64_decode_into() {
    local __var="$1"
    local __enc="${2#b64:}"
    if [[ -z "${__enc}" ]]; then
        printf -v "${__var}" '%s' ""
        return 0
    fi
    local __dec="" __rc=0
    __dec="$(printf '%s' "${__enc}" | base64 -d && printf '.')" || __rc=$?
    if [[ "${__rc}" -ne 0 ]]; then
        return 1
    fi
    printf -v "${__var}" '%s' "${__dec%.}"
    return 0
}

CONVERSATION_ID=""
CWD_DIR=""
WORKSPACE_ROOT=""
TOOL_NAME=""
ARG_CMD=""

if ! b64_decode_into CONVERSATION_ID "${B64_FIELDS[0]}" \
    || ! b64_decode_into CWD_DIR "${B64_FIELDS[1]}" \
    || ! b64_decode_into WORKSPACE_ROOT "${B64_FIELDS[2]}" \
    || ! b64_decode_into TOOL_NAME "${B64_FIELDS[3]}" \
    || ! b64_decode_into ARG_CMD "${B64_FIELDS[4]}"; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to decode PreToolUse payload (fail-closed)."
fi

if [[ "${TOOL_NAME}" != "run_command" || -z "${ARG_CMD}" ]]; then
    emit_allow
fi

# Fast-path (<2ms, zero forks) only when no quotes, escapes, expansions, eval, or state-dir tokens appear.
if [[ "${ARG_CMD}" != *"'"* \
    && "${ARG_CMD}" != *'"'* \
    && "${ARG_CMD}" != *'\'* \
    && "${ARG_CMD}" != *'`'* \
    && "${ARG_CMD}" != *'$'* \
    && "${ARG_CMD}" != *eval* \
    && "${ARG_CMD}" != *esv_single_compile_budget* \
    && "${ARG_CMD}" != *ESV_SINGLE_COMPILE_STATE_DIR* ]]; then
    if [[ "${ARG_CMD}" != *fast_verify.sh* \
        && "${ARG_CMD}" != *make* \
        && "${ARG_CMD}" != *es_test_runner* \
        && "${ARG_CMD}" != "v "* \
        && "${ARG_CMD}" != *" v "* \
        && "${ARG_CMD}" != *"/v "* \
        && "${ARG_CMD}" != *$'\t'"v "* \
        && "${ARG_CMD}" != *$'\n'"v "* ]]; then
        emit_allow
    fi
fi

# Quote-aware, heredoc-aware, balanced-$()/backtick pure-awk command classifier.
classify_compile_classes() {
    local cmd="$1"
    awk '
    function base_cmd(w,    b) {
        b = w
        sub(/^.*\//, "", b)
        return b
    }
    function norm_val(v,    out) {
        out = tolower(v)
        gsub(/[^a-z0-9._-]/, "_", out)
        return out
    }
    function hex_val(h,    i, ch, pos, v) {
        v = 0
        h = tolower(h)
        for (i = 1; i <= length(h); i++) {
            ch = substr(h, i, 1)
            pos = index("0123456789abcdef", ch)
            if (pos == 0) return -1
            v = v * 16 + (pos - 1)
        }
        return v
    }
    function decode_ansi_esc(s, pos,    c, h, hv, out) {
        c = substr(s, pos, 1)
        if (c == "n") { out = "\n"; return out SUBSEP (pos + 1) }
        if (c == "t") { out = "\t"; return out SUBSEP (pos + 1) }
        if (c == "r") { out = "\r"; return out SUBSEP (pos + 1) }
        if (c == "\\" || c == "\047" || c == "\"") { return c SUBSEP (pos + 1) }
        if (c == "x") {
            h = substr(s, pos + 1, 2)
            hv = hex_val(h)
            if (length(h) == 2 && hv >= 1 && hv <= 127) {
                return sprintf("%c", hv) SUBSEP (pos + 3)
            }
        }
        return c SUBSEP (pos + 1)
    }
    function extract_cmd_subst(s, start,    i, len, pd, sq, dq, c, c2, inner) {
        len = length(s)
        pd = 1
        sq = 0
        dq = 0
        i = start
        while (i <= len) {
            c = substr(s, i, 1)
            if (sq) {
                if (c == "\047") sq = 0
                i++
                continue
            }
            if (dq) {
                if (c == "\\" && i < len) {
                    i += 2
                    continue
                }
                if (c == "\"") {
                    dq = 0
                } else if (c == "$" && i < len && substr(s, i + 1, 1) == "(") {
                    pd++
                    i += 2
                    continue
                }
                i++
                continue
            }
            if (c == "\\" && i < len) {
                i += 2
                continue
            }
            if (c == "\047") { sq = 1; i++; continue }
            if (c == "\"") { dq = 1; i++; continue }
            if (c == "$" && i < len && substr(s, i + 1, 1) == "(") {
                pd++
                i += 2
                continue
            }
            if (c == ")") {
                pd--
                if (pd == 0) {
                    inner = substr(s, start, i - start)
                    return inner SUBSEP (i + 1)
                }
            }
            i++
        }
        return substr(s, start) SUBSEP (len + 1)
    }
    function extract_backtick(s, start,    i, len, c, c2, inner) {
        len = length(s)
        inner = ""
        i = start
        while (i <= len) {
            c = substr(s, i, 1)
            if (c == "\\" && i < len) {
                c2 = substr(s, i + 1, 1)
                if (c2 == "`" || c2 == "\\" || c2 == "$") {
                    inner = inner c2
                    i += 2
                    continue
                }
            }
            if (c == "`") {
                return inner SUBSEP (i + 1)
            }
            inner = inner c
            i++
        }
        return inner SUBSEP (len + 1)
    }
    function skip_heredocs(s, pos, q_delim, q_strip, q_n,    len, line_start, nl, line, cmp, qi) {
        len = length(s)
        qi = 1
        while (qi <= q_n && pos <= len) {
            line_start = pos
            nl = index(substr(s, pos), "\n")
            if (nl == 0) {
                line = substr(s, pos)
                pos = len + 1
            } else {
                line = substr(s, pos, nl - 1)
                pos = pos + nl
            }
            sub(/\r$/, "", line)
            cmp = line
            if (q_strip[qi]) sub(/^\t+/, "", cmp)
            if (cmp == q_delim[qi]) qi++
        }
        return pos
    }
    function tokenize(s, out_tok, out_op, out_sub,    n, sn, i, len, c, c2, in_sq, in_dq, in_ansi, tok, has_tok, res, sp, inner, hd_n, hd_d, hd_st, strip, delim, qc, d2) {
        n = 0
        sn = 0
        hd_n = 0
        i = 1
        len = length(s)
        in_sq = 0
        in_dq = 0
        in_ansi = 0
        tok = ""
        has_tok = 0
        while (i <= len) {
            c = substr(s, i, 1)
            if (in_ansi) {
                if (c == "\047") {
                    in_ansi = 0
                    i++
                    continue
                }
                if (c == "\\" && i < len) {
                    res = decode_ansi_esc(s, i + 1)
                    sp = index(res, SUBSEP)
                    tok = tok substr(res, 1, sp - 1)
                    i = substr(res, sp + 1) + 0
                    continue
                }
                tok = tok c
                i++
                continue
            }
            if (in_sq) {
                if (c == "\047") {
                    in_sq = 0
                } else {
                    tok = tok c
                }
                i++
                continue
            }
            if (in_dq) {
                if (c == "\\" && i < len) {
                    c2 = substr(s, i + 1, 1)
                    if (c2 == "\"" || c2 == "\\" || c2 == "$" || c2 == "`") {
                        tok = tok c2
                        i += 2
                        continue
                    }
                }
                if (c == "$" && i < len && substr(s, i + 1, 1) == "(") {
                    res = extract_cmd_subst(s, i + 2)
                    sp = index(res, SUBSEP)
                    inner = substr(res, 1, sp - 1)
                    sn++
                    out_sub[sn] = inner
                    tok = tok "$(SUB)"
                    has_tok = 1
                    i = substr(res, sp + 1) + 0
                    continue
                }
                if (c == "`") {
                    res = extract_backtick(s, i + 1)
                    sp = index(res, SUBSEP)
                    inner = substr(res, 1, sp - 1)
                    sn++
                    out_sub[sn] = inner
                    tok = tok "`SUB`"
                    has_tok = 1
                    i = substr(res, sp + 1) + 0
                    continue
                }
                if (c == "\"") {
                    in_dq = 0
                } else {
                    tok = tok c
                }
                i++
                continue
            }
            if (c == "\\" && i < len) {
                c2 = substr(s, i + 1, 1)
                if (c2 == "\n") {
                    i += 2
                    continue
                }
                tok = tok c2
                has_tok = 1
                i += 2
                continue
            }
            if (c == "$" && i < len && substr(s, i + 1, 1) == "\047") {
                in_ansi = 1
                has_tok = 1
                i += 2
                continue
            }
            if (c == "$" && i < len && substr(s, i + 1, 1) == "(") {
                res = extract_cmd_subst(s, i + 2)
                sp = index(res, SUBSEP)
                inner = substr(res, 1, sp - 1)
                sn++
                out_sub[sn] = inner
                tok = tok "$(SUB)"
                has_tok = 1
                i = substr(res, sp + 1) + 0
                continue
            }
            if (c == "`") {
                res = extract_backtick(s, i + 1)
                sp = index(res, SUBSEP)
                inner = substr(res, 1, sp - 1)
                sn++
                out_sub[sn] = inner
                tok = tok "`SUB`"
                has_tok = 1
                i = substr(res, sp + 1) + 0
                continue
            }
            if (c == "\047") {
                in_sq = 1
                has_tok = 1
                i++
                continue
            }
            if (c == "\"") {
                in_dq = 1
                has_tok = 1
                i++
                continue
            }
            if (c == "#" && !has_tok) {
                while (i <= len && substr(s, i, 1) != "\n") i++
                continue
            }
            if (c == " " || c == "\t" || c == "\r") {
                if (has_tok) {
                    n++
                    out_tok[n] = tok
                    out_op[n] = 0
                    tok = ""
                    has_tok = 0
                }
                i++
                continue
            }
            if (c == "<" && i < len && substr(s, i + 1, 1) == "<") {
                if (has_tok && tok !~ /^[0-9]+$/) {
                    n++
                    out_tok[n] = tok
                    out_op[n] = 0
                }
                tok = ""
                has_tok = 0
                if (substr(s, i, 3) == "<<<") {
                    n++
                    out_tok[n] = "<<<"
                    out_op[n] = 3
                    i += 3
                    continue
                }
                i += 2
                strip = 0
                if (i <= len && substr(s, i, 1) == "-") {
                    strip = 1
                    i++
                }
                while (i <= len && (substr(s, i, 1) == " " || substr(s, i, 1) == "\t")) i++
                delim = ""
                while (i <= len) {
                    d2 = substr(s, i, 1)
                    if (d2 == " " || d2 == "\t" || d2 == "\r" || d2 == "\n" || d2 == ";" || d2 == "|" || d2 == "&" || d2 == "<" || d2 == ">") break
                    if (d2 == "\047" || d2 == "\"") {
                        qc = d2
                        i++
                        while (i <= len && substr(s, i, 1) != qc) {
                            delim = delim substr(s, i, 1)
                            i++
                        }
                        if (i <= len) i++
                        continue
                    }
                    if (d2 == "\\" && i < len) {
                        delim = delim substr(s, i + 1, 1)
                        i += 2
                        continue
                    }
                    delim = delim d2
                    i++
                }
                if (delim != "") {
                    hd_n++
                    hd_d[hd_n] = delim
                    hd_st[hd_n] = strip
                }
                continue
            }
            if (c == ">") {
                if (has_tok && tok !~ /^[0-9]+$/) {
                    n++
                    out_tok[n] = tok
                    out_op[n] = 0
                }
                tok = ""
                has_tok = 0
                c2 = (i < len) ? substr(s, i + 1, 1) : ""
                if (c2 == ">" || c2 == "|") {
                    n++
                    out_tok[n] = c c2
                    out_op[n] = 2
                    i += 2
                } else if (c2 == "&") {
                    n++
                    out_tok[n] = ">&"
                    out_op[n] = 3
                    i += 2
                } else {
                    n++
                    out_tok[n] = ">"
                    out_op[n] = 2
                    i++
                }
                continue
            }
            if (c == "\n" || c == ";" || c == "|" || c == "&" || c == "(" || c == ")" || c == "}") {
                if (has_tok) {
                    n++
                    out_tok[n] = tok
                    out_op[n] = 0
                    tok = ""
                    has_tok = 0
                }
                c2 = (i < len) ? substr(s, i + 1, 1) : ""
                if ((c == "|" && c2 == "|") || (c == "&" && c2 == "&")) {
                    n++
                    out_tok[n] = c c2
                    out_op[n] = 1
                    i += 2
                    continue
                }
                n++
                out_tok[n] = c
                out_op[n] = 1
                i++
                if (c == "\n" && hd_n > 0) {
                    i = skip_heredocs(s, i, hd_d, hd_st, hd_n)
                    hd_n = 0
                }
                continue
            }
            tok = tok c
            has_tok = 1
            i++
        }
        if (has_tok) {
            n++
            out_tok[n] = tok
            out_op[n] = 0
        }
        out_sub[0] = sn
        return n
    }
    function is_tamper_cmd(cmd) {
        return (cmd == "rm" || cmd == "mv" || cmd == "cp" || cmd == "ln" || cmd == "chmod" \
            || cmd == "chown" || cmd == "touch" || cmd == "truncate" || cmd == "dd" \
            || cmd == "tee" || cmd == "sed" || cmd == "awk" || cmd == "gawk" || cmd == "mawk" \
            || cmd == "find" || cmd == "mkdir" || cmd == "rmdir" || cmd == "install" || cmd == "jq" \
            || index(cmd, "py" "thon") == 1 || cmd == "pe" "rl" || cmd == "ru" "by" || cmd == "no" "de")
    }
    function is_fv_exempt(args, start, argc,    k) {
        for (k = start; k <= argc; k++) {
            if (args[k] == "-h" || args[k] == "--help" || args[k] == "--list-tests" \
                || args[k] == "--print-local-cuda-arch" || args[k] == "--self-test") {
                return 1
            }
        }
        return 0
    }
    function make_cls_suffix(ca, oe,    suf) {
        suf = ""
        if (ca != "") suf = suf ":" norm_val(ca)
        if (oe != "") suf = suf ":orin_embed_only=" norm_val(oe)
        return "make_build" suf
    }
    function check_seg(args, argc, depth,    i, j, k, cmd, a, dry, has_tgt, is_sh_syn, env_ca, env_oe, mk_ca, mk_oe, v_has_out, v_has_cuda, v_is_ro, eq_p, vn, vv, cd_dir) {
        if (argc < 1) return
        env_ca = ""
        env_oe = ""
        i = 1
        while (i <= argc) {
            if (args[i] ~ /^[A-Za-z_][A-Za-z0-9_]*=/) {
                eq_p = index(args[i], "=")
                vn = substr(args[i], 1, eq_p - 1)
                vv = substr(args[i], eq_p + 1)
                if (vn == "ESV_SINGLE_COMPILE_STATE_DIR") {
                    print "TAMPER"
                    return
                }
                if (vn == "CUDA_ARCH") env_ca = vv
                if (vn == "ORIN_EMBED_ONLY") env_oe = vv
                i++
                continue
            }
            if (args[i] == "export" || args[i] == "then" || args[i] == "else" || args[i] == "elif" || args[i] == "do" || args[i] == "!" || args[i] == "{") {
                i++
                continue
            }
            cmd = base_cmd(args[i])
            if (cmd == "time") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    i++
                }
                continue
            }
            if (cmd == "command") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    if (args[i] ~ /^-[A-Za-z]*[vV]/) return
                    i++
                }
                continue
            }
            if (cmd == "env") {
                i++
                while (i <= argc && (args[i] ~ /^-/ || args[i] ~ /^[A-Za-z_][A-Za-z0-9_]*=/)) {
                    if (args[i] == "--") { i++; break }
                    if (args[i] ~ /^[A-Za-z_][A-Za-z0-9_]*=/) {
                        eq_p = index(args[i], "=")
                        vn = substr(args[i], 1, eq_p - 1)
                        vv = substr(args[i], eq_p + 1)
                        if (vn == "ESV_SINGLE_COMPILE_STATE_DIR") {
                            print "TAMPER"
                            return
                        }
                        if (vn == "CUDA_ARCH") env_ca = vv
                        if (vn == "ORIN_EMBED_ONLY") env_oe = vv
                        i++
                        continue
                    }
                    if (depth < 4 && (args[i] == "-S" || args[i] == "--split-string") && i < argc) {
                        scan_script(args[i + 1], depth + 1)
                        i += 2
                        continue
                    }
                    if (depth < 4 && args[i] ~ /^--split-string=/) {
                        scan_script(substr(args[i], 16), depth + 1)
                        i++
                        continue
                    }
                    if (depth < 4 && args[i] ~ /^-S.+/) {
                        scan_script(substr(args[i], 3), depth + 1)
                        i++
                        continue
                    }
                    if ((args[i] == "-u" || args[i] == "-C") && i < argc) i++
                    i++
                }
                continue
            }
            if (cmd == "exec") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    if (args[i] == "-a" && i < argc) i++
                    i++
                }
                continue
            }
            if (cmd == "nohup" || cmd == "setsid" || cmd == "stdbuf" || cmd == "esv_run_lowprio") {
                i++
                while (i <= argc && (args[i] ~ /^-/ || args[i] ~ /^[A-Za-z_][A-Za-z0-9_]*=/)) {
                    if (args[i] == "--") { i++; break }
                    if ((args[i] == "-i" || args[i] == "-o" || args[i] == "-e") && i < argc) i++
                    i++
                }
                continue
            }
            if (cmd == "nice" || cmd == "ionice" || cmd == "timeout") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    if ((args[i] == "-n" || args[i] == "-c" || args[i] == "-k" || args[i] == "-s") && i < argc) i++
                    else if (cmd == "ionice" && (args[i] == "-p" || args[i] == "-P" || args[i] == "-u") && i < argc) i++
                    i++
                }
                if (cmd == "timeout" && i <= argc && args[i] ~ /^[0-9]/) i++
                continue
            }
            if (cmd == "flock") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    if (depth < 4 && (args[i] == "-c" || args[i] == "--command") && i < argc) {
                        scan_script(args[i + 1], depth + 1)
                        return
                    }
                    if ((args[i] == "-w" || args[i] == "-E") && i < argc) i++
                    i++
                }
                if (i <= argc) i++
                continue
            }
            if (cmd == "taskset") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    if ((args[i] == "-c" || args[i] == "--cpu-list" || args[i] == "-p" || args[i] == "--pid") && i < argc) i++
                    i++
                }
                if (i <= argc) i++
                continue
            }
            break
        }
        if (i > argc) return
        cmd = base_cmd(args[i])
        if (cmd == "cd" && i < argc) {
            cd_dir = args[i + 1]
            if (cd_dir == "--" && i + 1 < argc) cd_dir = args[i + 2]
            if (cd_dir != "" && cd_dir !~ /^-/) print "CD:" cd_dir
            return
        }
        if (is_tamper_cmd(cmd)) {
            for (j = i + 1; j <= argc; j++) {
                if (index(args[j], "esv_single_compile_budget") > 0) {
                    print "TAMPER"
                    return
                }
            }
        }
        if (cmd == "source" || cmd == ".") {
            if (i < argc && base_cmd(args[i + 1]) == "fast_verify.sh") {
                if (!is_fv_exempt(args, i + 2, argc)) print "fast_verify"
            }
            return
        }
        if (depth < 4 && (cmd == "bash" || cmd == "sh" || cmd == "dash" || cmd == "zsh")) {
            is_sh_syn = 0
            for (j = i + 1; j <= argc; j++) {
                a = args[j]
                if (a == "--") { j++; break }
                if (a == "-o" || a == "-O" || a == "--rcfile" || a == "--init-file") {
                    if (j < argc) j++
                    continue
                }
                if (a ~ /^--rcfile=/ || a ~ /^--init-file=/) continue
                if (a ~ /^-[A-Za-z]*c[A-Za-z]*$/) {
                    k = j + 1
                    if (k < argc && args[k] == "--") k++
                    if (k <= argc) scan_script(args[k], depth + 1)
                    return
                }
                if (a ~ /^-[A-Za-z]*n[A-Za-z]*$/) is_sh_syn = 1
                if (a !~ /^-/) {
                    if (is_sh_syn) return
                    if (base_cmd(a) == "fast_verify.sh" && !is_fv_exempt(args, j + 1, argc)) {
                        print "fast_verify"
                    }
                    return
                }
            }
            return
        }
        if (depth < 4 && cmd == "eval") {
            for (j = i + 1; j <= argc; j++) scan_script(args[j], depth + 1)
            return
        }
        if (cmd == "fast_verify.sh") {
            if (!is_fv_exempt(args, i + 1, argc)) print "fast_verify"
            return
        }
        if (cmd == "es_test_runner") {
            for (j = i + 1; j <= argc; j++) {
                if (args[j] == "-h" || args[j] == "--help") return
            }
            print "es_test_runner"
            return
        }
        if (cmd == "make" || cmd == "gmake") {
            dry = 0
            has_tgt = 0
            mk_ca = env_ca
            mk_oe = env_oe
            seen_pos = 0
            for (j = i + 1; j <= argc; j++) {
                a = args[j]
                if (a == "-n" || a == "--just-print" || a == "--dry-run" || a == "--recon" || a == "-h" || a == "--help" || a == "-v" || a == "--version" || a == "-p" || a == "--print-data-base") {
                    dry = 1
                } else if (a == "-j" || a == "-l") {
                    if (j < argc && args[j + 1] ~ /^[0-9]/) j++
                } else if (a == "-C" || a == "-f" || a == "-I" || a == "-o" || a == "-W") {
                    if (j < argc) j++
                } else if (a ~ /^[A-Za-z_][A-Za-z0-9_]*=/) {
                    eq_p = index(a, "=")
                    vn = substr(a, 1, eq_p - 1)
                    vv = substr(a, eq_p + 1)
                    if (vn == "CUDA_ARCH") mk_ca = vv
                    if (vn == "ORIN_EMBED_ONLY") mk_oe = vv
                } else if (a ~ /^-/) {
                    continue
                } else {
                    seen_pos = 1
                    if (a == "build" || a == "all" || a == "esctl" || a == "ws-probe" || a == "vision-fixtures" \
                        || a ~ /^build[-_]/ || a ~ /[-_]build$/ || a ~ /^test-/ || a ~ /^verify-/ \
                        || a ~ /^bin\// || a ~ /\/bin\//) {
                        has_tgt = 1
                    }
                }
            }
            if (!dry && (has_tgt || !seen_pos)) print make_cls_suffix(mk_ca, mk_oe)
            return
        }
        if (cmd == "v") {
            v_has_out = 0
            v_has_cuda = 0
            v_is_ro = 0
            for (j = i + 1; j <= argc; j++) {
                a = args[j]
                if (a == "-o") {
                    v_has_out = 1
                    if (j < argc) j++
                    continue
                }
                if (a == "-d") {
                    if (j < argc && args[j + 1] == "cuda") v_has_cuda = 1
                    if (j < argc) j++
                    continue
                }
                if (a == "-path" || a == "-cc" || a == "-cflags" || a == "-ldflags" || a == "-define" || a == "-b" || a == "-os" || a == "-arch") {
                    if (j < argc) j++
                    continue
                }
                if (a == "-prod") {
                    print "v_prod"
                    return
                }
                if (a == "test") {
                    print "v_test"
                    return
                }
                if (a == "version" || a == "-version" || a == "--version" || a == "help" || a == "-h" || a == "--help" || a == "fmt" || a == "doc" || a == "vet" || a == "-check" || a == "check") {
                    v_is_ro = 1
                }
            }
            if (!v_is_ro && (v_has_out || v_has_cuda)) {
                print "v_build"
            }
            return
        }
    }
    function scan_script(s, depth,    toks, ops, subs, n, sn, i, seg, segc) {
        if (depth > 4) return
        n = tokenize(s, toks, ops, subs)
        sn = subs[0] + 0
        for (i = 1; i <= sn; i++) {
            scan_script(subs[i], depth + 1)
        }
        segc = 0
        for (i = 1; i <= n; i++) {
            if (ops[i] == 1) {
                check_seg(seg, segc, depth)
                segc = 0
                continue
            }
            if (ops[i] == 2) {
                if (i < n && ops[i + 1] == 0 && index(toks[i + 1], "esv_single_compile_budget") > 0) {
                    print "TAMPER"
                    return
                }
                i++
                continue
            }
            if (ops[i] == 3) {
                i++
                continue
            }
            segc++
            seg[segc] = toks[i]
        }
        if (segc > 0) check_seg(seg, segc, depth)
    }
    BEGIN { buf = "" }
    { buf = (NR == 1 ? $0 : buf "\n" $0) }
    END { scan_script(buf, 0) }
    ' <<< "${cmd}"
}

MATCHED_RAW=""
awk_rc=0
MATCHED_RAW="$(classify_compile_classes "${ARG_CMD}")" || awk_rc=$?
if [[ "${awk_rc}" -ne 0 ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to analyze run_command safely (fail-closed)."
fi
if [[ -z "${MATCHED_RAW}" ]]; then
    emit_allow
fi

mapfile -t RAW_LINES <<< "${MATCHED_RAW}"
declare -A SEEN_IN_CMD=()
declare -a UNIQUE_CLASSES=()
CD_TARGET=""
for line in "${RAW_LINES[@]}"; do
    [[ -n "${line}" ]] || continue
    if [[ "${line}" == "TAMPER" ]]; then
        emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Tampering with or overriding single-compile budget state is forbidden."
    fi
    if [[ "${line}" == CD:* ]]; then
        CD_TARGET="${line#CD:}"
        continue
    fi
    if [[ -n "${SEEN_IN_CMD[${line}]+x}" ]]; then
        emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Duplicate '${line}' compile/verify invocation in a single command is forbidden. Use ONE shot per unchanged tree state."
    fi
    SEEN_IN_CMD["${line}"]=1
    UNIQUE_CLASSES+=("${line}")
done
if [[ "${#UNIQUE_CLASSES[@]}" -eq 0 ]]; then
    emit_allow
fi

resolve_repo_root() {
    local root="" git_rc=0 cd_abs=""
    if [[ -n "${CD_TARGET}" ]]; then
        cd_abs="${CD_TARGET}"
        if [[ "${cd_abs}" != /* && -n "${CWD_DIR}" ]]; then
            cd_abs="${CWD_DIR%/}/${cd_abs}"
        fi
        if [[ -d "${cd_abs}" ]]; then
            root="$(git -C "${cd_abs}" rev-parse --show-toplevel 2>/dev/null)" || git_rc=$?
            if [[ "${git_rc}" -eq 0 && -n "${root}" && -d "${root}" ]]; then
                printf '%s' "${root}"
                return 0
            fi
        fi
    fi
    if [[ -n "${CWD_DIR}" && -d "${CWD_DIR}" ]]; then
        git_rc=0
        root="$(git -C "${CWD_DIR}" rev-parse --show-toplevel 2>/dev/null)" || git_rc=$?
        if [[ "${git_rc}" -eq 0 && -n "${root}" && -d "${root}" ]]; then
            printf '%s' "${root}"
            return 0
        fi
    fi
    if [[ -n "${WORKSPACE_ROOT}" && -d "${WORKSPACE_ROOT}" ]]; then
        git_rc=0
        root="$(git -C "${WORKSPACE_ROOT}" rev-parse --show-toplevel 2>/dev/null)" || git_rc=$?
        if [[ "${git_rc}" -eq 0 && -n "${root}" && -d "${root}" ]]; then
            printf '%s' "${root}"
            return 0
        fi
    fi
    printf ''
    return 0
}

compute_tree_fingerprint() {
    local repo="$1"
    if [[ -z "${repo}" ]]; then
        printf 'nogit:%s\n' "${CWD_DIR:-unknown}" | sha256sum | awk '{print $1}'
        return $?
    fi
    local gd_rc=0
    git -C "${repo}" rev-parse --git-dir >/dev/null 2>&1 || gd_rc=$?
    if [[ "${gd_rc}" -ne 0 ]]; then
        return 1
    fi
    local head_sha="UNBORN" hv_rc=0
    head_sha="$(git -C "${repo}" rev-parse --verify --quiet HEAD 2>/dev/null)" || hv_rc=$?
    if [[ "${hv_rc}" -ne 0 ]]; then
        if [[ "${hv_rc}" -eq 1 ]]; then
            head_sha="UNBORN"
        else
            return 1
        fi
    fi

    local status_tmp=""
    status_tmp="$(mktemp)" || return 1
    _SC_TMPS+=("${status_tmp}")
    local st_rc=0
    git --no-optional-locks -C "${repo}" status --porcelain=v1 -uall -z > "${status_tmp}" 2>/dev/null || st_rc=$?
    if [[ "${st_rc}" -ne 0 ]]; then
        return 1
    fi

    local -a untracked_files=()
    local -a untracked_links=()
    local untracked_meta=""
    local entry="" xy="" rel=""
    while IFS= read -r -d '' entry; do
        [[ "${#entry}" -ge 4 ]] || continue
        xy="${entry:0:2}"
        rel="${entry:3}"
        if [[ "${xy}" == *R* || "${xy}" == *C* ]]; then
            if IFS= read -r -d '' _; then
                :
            fi
        fi
        case "${rel}" in
            .v3cache|.v3cache/*|.reviews|.reviews/*|build|build/*|bin|bin/*)
                continue
                ;;
        esac
        if [[ "${xy}" == "??" ]]; then
            untracked_meta+="U:${rel}"$'\n'
            if [[ -L "${repo}/${rel}" ]]; then
                untracked_links+=("${rel}")
            elif [[ -f "${repo}/${rel}" ]]; then
                untracked_files+=("${rel}")
            fi
        fi
    done < "${status_tmp}"

    local fp_out="" fp_rc=0
    fp_out="$(
        {
            printf 'sc_fp_v2\nHEAD=%s\n' "${head_sha}" || exit 1
            if [[ "${head_sha}" != "UNBORN" ]]; then
                printf 'DIFF_HEAD:\n' || exit 1
                git -C "${repo}" diff HEAD --binary --no-ext-diff --no-textconv -- . ':(exclude).v3cache' ':(exclude).reviews' ':(exclude)build' ':(exclude)bin' || exit 1
            else
                printf 'DIFF_UNSTAGED:\n' || exit 1
                git -C "${repo}" diff --binary --no-ext-diff --no-textconv -- . ':(exclude).v3cache' ':(exclude).reviews' ':(exclude)build' ':(exclude)bin' || exit 1
                printf '\nDIFF_STAGED:\n' || exit 1
                git -C "${repo}" diff --cached --binary --no-ext-diff --no-textconv -- . ':(exclude).v3cache' ':(exclude).reviews' ':(exclude)build' ':(exclude)bin' || exit 1
            fi
            printf '\nUNTRACKED:\n%s' "${untracked_meta}" || exit 1
            if (( ${#untracked_links[@]} > 0 )); then
                local ul="" ult=""
                for ul in "${untracked_links[@]}"; do
                    ult="$(readlink "${repo}/${ul}")" || exit 1
                    printf 'L:%s->%s\n' "${ul}" "${ult}" || exit 1
                done | LC_ALL=C sort || exit 1
            fi
            if (( ${#untracked_files[@]} > 0 )); then
                (
                    cd "${repo}" && printf '%s\0' "${untracked_files[@]}" | LC_ALL=C sort -zu | xargs -0 -r sha256sum --
                ) || exit 1
            fi
        } | sha256sum
    )" || fp_rc=$?
    if [[ "${fp_rc}" -ne 0 ]]; then
        return 1
    fi
    local fp_hex="${fp_out%% *}"
    if [[ ! "${fp_hex}" =~ ^[0-9a-f]{64}$ ]]; then
        return 1
    fi
    printf '%s' "${fp_hex}"
    return 0
}

if ! command -v sha256sum >/dev/null 2>&1 || ! command -v flock >/dev/null 2>&1 || ! command -v stat >/dev/null 2>&1; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: sha256sum, flock, and stat are required (fail-closed)."
fi

REPO_ROOT="$(resolve_repo_root)"
STATE_DIR="${ESV_SINGLE_COMPILE_STATE_DIR:-/tmp/esv_single_compile_budget_${UID}}"
if [[ -z "${STATE_DIR}" || -L "${STATE_DIR}" ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Invalid or symlinked state directory (fail-closed)."
fi
if [[ -n "${REPO_ROOT}" ]] && command -v realpath >/dev/null 2>&1; then
    repo_real="$(realpath -m -- "${REPO_ROOT}" 2>/dev/null)" || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to canonicalize repo root (fail-closed)."
    state_real="$(realpath -m -- "${STATE_DIR}" 2>/dev/null)" || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to canonicalize state dir (fail-closed)."
    if [[ "${state_real}" == "${repo_real}" || "${state_real}" == "${repo_real}/"* ]]; then
        emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: State directory must reside outside the git tree (fail-closed)."
    fi
fi

if [[ ! -e "${STATE_DIR}" ]]; then
    mkdir -p -m 0700 "${STATE_DIR}" 2>/dev/null || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Unable to create state dir (fail-closed)."
fi
if [[ -L "${STATE_DIR}" || ! -d "${STATE_DIR}" ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: State directory is invalid (fail-closed)."
fi
sd_meta=""
sd_meta="$(stat -c '%u:%a' "${STATE_DIR}" 2>/dev/null)" || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Unable to stat state dir (fail-closed)."
sd_uid="${sd_meta%%:*}"
sd_mode="${sd_meta##*:}"
if [[ "${sd_uid}" != "${UID}" || ! "${sd_mode}" =~ ^[0-7]{3,4}$ ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: State directory ownership or mode invalid (fail-closed)."
fi
if (( (8#${sd_mode} & 0077) != 0 )); then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: State directory must not be group/other accessible (mode=${sd_mode}, fail-closed)."
fi

TREE_FP=""
fp_rc=0
TREE_FP="$(compute_tree_fingerprint "${REPO_ROOT}")" || fp_rc=$?
if [[ "${fp_rc}" -ne 0 || ! "${TREE_FP}" =~ ^[0-9a-f]{64}$ ]]; then
    emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to compute git tree fingerprint (fail-closed)."
fi

SESSION_SCOPE="${CONVERSATION_ID:-anon}:${REPO_ROOT:-${CWD_DIR:-unknown}}"
TS_UTC="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

exec 9>"${STATE_DIR}/.lock" || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Unable to open budget lock (fail-closed)."
flock -w 2 9 || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Unable to acquire budget lock (fail-closed)."

declare -a SLOT_FILES=()
for cls in "${UNIQUE_CLASSES[@]}"; do
    key_raw="$(printf 'sc_slot_v1\n%s\n%s\n' "${SESSION_SCOPE}" "${cls}" | sha256sum)" || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Slot hash failed (fail-closed)."
    key_hex="${key_raw%% *}"
    if [[ ! "${key_hex}" =~ ^[0-9a-f]{64}$ ]]; then
        emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Invalid slot hash (fail-closed)."
    fi
    slot_file="${STATE_DIR}/slot_${key_hex}.json"
    if [[ -L "${slot_file}" ]]; then
        emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Symlinked budget slot detected (fail-closed)."
    fi
    if [[ -f "${slot_file}" ]]; then
        prev_fp=""
        pf_rc=0
        prev_fp="$(jq -r 'if (type == "object" and (.tree_fp | type == "string")) then .tree_fp else "" end' "${slot_file}" 2>/dev/null)" || pf_rc=$?
        if [[ "${pf_rc}" -ne 0 || ! "${prev_fp}" =~ ^[0-9a-f]{64}$ ]]; then
            emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Corrupt budget slot schema for '${cls}' (fail-closed)."
        fi
        if [[ "${prev_fp}" == "${TREE_FP}" ]]; then
            emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Compile/verify '${cls}' already ran once on unchanged tree state (${TREE_FP:0:12}). Diagnose read-only and apply a real root-cause fix before compiling again."
        fi
    fi
    SLOT_FILES+=("${slot_file}")
done

# Stage ALL multi-class temp files before committing any slot file.
declare -a TMP_SLOTS=()
idx=0
for cls in "${UNIQUE_CLASSES[@]}"; do
    slot_file="${SLOT_FILES[${idx}]}"
    tmp_slot="${slot_file}.tmp.$$.${idx}"
    _SC_TMPS+=("${tmp_slot}")
    jq -cn \
        --arg ts "${TS_UTC}" \
        --arg cid "${CONVERSATION_ID}" \
        --arg cls "${cls}" \
        --arg fp "${TREE_FP}" \
        --arg repo "${REPO_ROOT}" \
        '{ts:$ts,conversation_id:$cid,cmd_class:$cls,tree_fp:$fp,repo_root:$repo}' > "${tmp_slot}" \
        || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to write budget slot temp file (fail-closed)."
    TMP_SLOTS+=("${tmp_slot}")
    idx=$((idx + 1))
done

idx=0
for cls in "${UNIQUE_CLASSES[@]}"; do
    mv -f "${TMP_SLOTS[${idx}]}" "${SLOT_FILES[${idx}]}" \
        || emit_deny "SINGLE-COMPILE-NO-LOOPS BLOCK: Failed to commit budget slot atomically (fail-closed)."
    idx=$((idx + 1))
done
_SC_TMPS=()

emit_allow
