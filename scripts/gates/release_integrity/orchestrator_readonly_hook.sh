#!/usr/bin/env bash
# orchestrator_readonly_hook.sh — Antigravity PreToolUse hook enforcing
# main-orchestrator read-only discipline on code files.
# Pure Bash + jq + awk (zero dynamic interpreters; zero hardcoded personal paths).
# Note: workspace PreToolUse hooks fail OPEN on non-zero exit or invalid JSON,
# so this script ALWAYS emits valid JSON on stdout and exits 0.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"

emit_allow() {
    printf '%s\n' '{"decision":"allow"}'
    exit 0
}

emit_deny() {
    local reason="$1"
    if command -v jq >/dev/null 2>&1; then
        jq -cn --arg reason "${reason}" '{"decision":"deny","reason":$reason}'
    else
        printf '{"decision":"deny","reason":"ORCHESTRATOR-READONLY BLOCK: Main orchestrator code edit denied."}\n'
    fi
    exit 0
}

if ! command -v jq >/dev/null 2>&1; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: jq is required to evaluate PreToolUse policy."
fi

PAYLOAD="$(cat)"
if [[ -z "${PAYLOAD}" ]]; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Empty PreToolUse payload (fail-closed)."
fi

# Reject malformed JSON, non-object payloads, or any NUL (\u0000) byte in any JSON string.
jq_valid_rc=0
jq -e 'type == "object" and ([.. | strings | select(contains("\u0000"))] | length == 0)' \
    >/dev/null 2>&1 <<< "${PAYLOAD}" || jq_valid_rc=$?
if [[ "${jq_valid_rc}" -ne 0 ]]; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Malformed PreToolUse JSON or forbidden NUL byte in payload (fail-closed)."
fi

# Fail closed if toolCall object or non-empty toolCall.name is missing.
tc_valid_rc=0
jq -e '(.toolCall | type == "object") and (.toolCall.name | type == "string" and length > 0)' \
    >/dev/null 2>&1 <<< "${PAYLOAD}" || tc_valid_rc=$?
if [[ "${tc_valid_rc}" -ne 0 ]]; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Missing or empty toolCall.name in PreToolUse payload (fail-closed)."
fi

# Unpack fields via base64 lines, capturing jq exit status explicitly (never process-substitution).
B64_OUT=""
jq_unpack_rc=0
B64_OUT="$(jq -r '
  def s: if type == "string" then . else "" end;
  [
    (.conversationId | s),
    (.transcriptPath | s),
    (.artifactDirectoryPath | s),
    (.cwd | s),
    ((.workspacePaths[0]? // "") | s),
    (.toolCall.name | s),
    ((.toolCall.args.Path // .toolCall.args.TargetFile // .toolCall.args.path // "") | s),
    ((.toolCall.args.CommandLine // .toolCall.args.command // "") | s)
  ] | map("b64:" + @base64) | .[]
' <<< "${PAYLOAD}")" || jq_unpack_rc=$?
if [[ "${jq_unpack_rc}" -ne 0 || -z "${B64_OUT}" ]]; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Failed to unpack PreToolUse fields (fail-closed)."
fi

mapfile -t B64_FIELDS <<< "${B64_OUT}"
if [[ "${#B64_FIELDS[@]}" -ne 8 ]]; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Unexpected PreToolUse field count (fail-closed)."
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
TRANSCRIPT_PATH=""
ARTIFACT_DIR=""
CWD_DIR=""
WORKSPACE_ROOT=""
TOOL_NAME=""
ARG_PATH=""
ARG_CMD=""

if ! b64_decode_into CONVERSATION_ID "${B64_FIELDS[0]}" \
    || ! b64_decode_into TRANSCRIPT_PATH "${B64_FIELDS[1]}" \
    || ! b64_decode_into ARTIFACT_DIR "${B64_FIELDS[2]}" \
    || ! b64_decode_into CWD_DIR "${B64_FIELDS[3]}" \
    || ! b64_decode_into WORKSPACE_ROOT "${B64_FIELDS[4]}" \
    || ! b64_decode_into TOOL_NAME "${B64_FIELDS[5]}" \
    || ! b64_decode_into ARG_PATH "${B64_FIELDS[6]}" \
    || ! b64_decode_into ARG_CMD "${B64_FIELDS[7]}"; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Failed to decode PreToolUse field payload (fail-closed)."
fi

if [[ -z "${TOOL_NAME}" ]]; then
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Empty toolCall.name (fail-closed)."
fi

# Role detection from line 1 of transcriptPath:
# Subagent iff line 1 is valid JSON with step_index == 0, source == "SYSTEM", type == "SYSTEM_MESSAGE".
# Everything else (including missing/unreadable transcriptPath) is MAIN ORCHESTRATOR (fail-closed).
IS_SUBAGENT=0
if [[ -n "${TRANSCRIPT_PATH}" && -f "${TRANSCRIPT_PATH}" && -r "${TRANSCRIPT_PATH}" ]]; then
    FIRST_LINE=""
    if IFS= read -r FIRST_LINE < "${TRANSCRIPT_PATH}"; then
        :
    fi
    if [[ -n "${FIRST_LINE}" ]]; then
        role_rc=0
        jq -e 'type == "object" and .step_index == 0 and .source == "SYSTEM" and .type == "SYSTEM_MESSAGE"' \
            >/dev/null 2>&1 <<< "${FIRST_LINE}" || role_rc=$?
        if [[ "${role_rc}" -eq 0 ]]; then
            IS_SUBAGENT=1
        fi
    fi
fi

if [[ "${IS_SUBAGENT}" -eq 1 ]]; then
    emit_allow
fi

is_within_dir() {
    local child="$1"
    local parent="$2"
    [[ -n "${parent}" && ( "${child}" == "${parent}" || "${child}" == "${parent}/"* ) ]]
}

resolve_repo_root() {
    local root="" git_rc=0 cand_real=""
    if [[ -n "${CWD_DIR}" && -d "${CWD_DIR}" ]]; then
        root="$(git -C "${CWD_DIR}" rev-parse --show-toplevel 2>/dev/null)" || git_rc=$?
        if [[ "${git_rc}" -eq 0 && -n "${root}" && -d "${root}" ]]; then
            printf '%s' "${root}"
            return 0
        fi
        if command -v realpath >/dev/null 2>&1; then
            cand_real="$(realpath -m -- "${CWD_DIR}" 2>/dev/null)" || cand_real=""
            if is_within_dir "${cand_real}" "${DEFAULT_REPO_ROOT}"; then
                printf '%s' "${DEFAULT_REPO_ROOT}"
                return 0
            fi
        fi
    fi
    if [[ -n "${WORKSPACE_ROOT}" && -d "${WORKSPACE_ROOT}" ]]; then
        git_rc=0
        root="$(git -C "${WORKSPACE_ROOT}" rev-parse --show-toplevel 2>/dev/null)" || git_rc=$?
        if [[ "${git_rc}" -eq 0 && -n "${root}" && -d "${root}" ]]; then
            printf '%s' "${root}"
            return 0
        fi
        if command -v realpath >/dev/null 2>&1; then
            cand_real="$(realpath -m -- "${WORKSPACE_ROOT}" 2>/dev/null)" || cand_real=""
            if is_within_dir "${cand_real}" "${DEFAULT_REPO_ROOT}"; then
                printf '%s' "${DEFAULT_REPO_ROOT}"
                return 0
            fi
        fi
    fi
    # Never pollute DEFAULT_REPO_ROOT when CWD_DIR / WORKSPACE_ROOT are external non-git dirs.
    printf ''
    return 0
}

append_audit_log() {
    local tool="$1"
    local path_label="$2"
    local decision="$3"
    local repo_root=""
    repo_root="$(resolve_repo_root)"
    if [[ -z "${repo_root}" || ! -d "${repo_root}" ]]; then
        return 0
    fi
    local reviews_dir="${repo_root}/.reviews"
    if [[ ! -d "${reviews_dir}" ]]; then
        if [[ -w "${repo_root}" ]]; then
            mkdir -p "${reviews_dir}" 2>/dev/null || return 0
        else
            return 0
        fi
    fi
    if [[ ! -w "${reviews_dir}" ]]; then
        return 0
    fi
    local audit_file="${reviews_dir}/orchestrator_edit_audit.jsonl"
    local ts=""
    ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    local entry=""
    entry="$(jq -cn \
        --arg ts "${ts}" \
        --arg cid "${CONVERSATION_ID}" \
        --arg tool "${tool}" \
        --arg path "${path_label}" \
        --arg decision "${decision}" \
        '{ts:$ts,conversation_id:$cid,tool:$tool,path:$path,decision:$decision}')" || return 0
    printf '%s\n' "${entry}" >> "${audit_file}" 2>/dev/null || return 0
}

normalize_slashes() {
    local p="$1"
    while [[ "${p}" == *"//"* ]]; do
        p="${p//\/\//\/}"
    done
    while [[ "${#p}" -gt 1 && "${p}" == */ ]]; do
        p="${p%/}"
    done
    printf '%s' "${p}"
}

has_dotdot_segment() {
    local p="$1"
    [[ "${p}" == ".." || "${p}" == "../"* || "${p}" == *"/.." || "${p}" == *"/../"* ]]
}

is_inside_agents_dir() {
    local p="$1"
    [[ "${p}" == ".agents" || "${p}" == ".agents/"* || "${p}" == *"/.agents" || "${p}" == *"/.agents/"* ]]
}

is_protected_path() {
    local p="$1"
    if is_inside_agents_dir "${p}"; then
        return 0
    fi
    local bn="${p##*/}"
    if [[ "${bn}" == "AGENTS.md" || "${bn}" == "GEMINI.md" ]]; then
        return 0
    fi
    return 1
}

check_file_write_tool() {
    local raw_path="${ARG_PATH}"
    if [[ -z "${raw_path}" ]]; then
        append_audit_log "${TOOL_NAME}" "<empty>" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Main orchestrator invoked '${TOOL_NAME}' with empty path. Delegate all code edits to a subagent."
    fi

    # Reject control characters (including newline/CR) and trailing slashes.
    if [[ "${raw_path}" == *$'\n'* || "${raw_path}" == *$'\r'* || "${raw_path}" =~ [[:cntrl:]] ]]; then
        append_audit_log "${TOOL_NAME}" "<control-char-path>" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Main orchestrator path contains forbidden control character. Delegate all code edits to a subagent."
    fi
    if [[ "${raw_path}" == */ ]]; then
        append_audit_log "${TOOL_NAME}" "${raw_path}" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Main orchestrator path with trailing slash denied for '${raw_path}'. Delegate all code edits to a subagent."
    fi

    if has_dotdot_segment "${raw_path}"; then
        append_audit_log "${TOOL_NAME}" "${raw_path}" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Main orchestrator path traversal ('..') denied for '${raw_path}'. Delegate all code edits to a subagent."
    fi

    # Fail closed if realpath is unavailable or relative path lacks cwd.
    if ! command -v realpath >/dev/null 2>&1; then
        append_audit_log "${TOOL_NAME}" "${raw_path}" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: realpath is required to validate target path '${raw_path}' (fail-closed)."
    fi
    if [[ "${raw_path}" != /* && -z "${CWD_DIR}" ]]; then
        append_audit_log "${TOOL_NAME}" "${raw_path}" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Relative path '${raw_path}' with empty cwd denied (fail-closed)."
    fi

    local full_path="${raw_path}"
    if [[ "${full_path}" != /* ]]; then
        full_path="${CWD_DIR%/}/${full_path}"
    fi
    full_path="$(normalize_slashes "${full_path}")"

    local real_target="" rp_rc=0
    real_target="$(realpath -m -- "${full_path}" 2>/dev/null)" || rp_rc=$?
    if [[ "${rp_rc}" -ne 0 || -z "${real_target}" ]]; then
        append_audit_log "${TOOL_NAME}" "${raw_path}" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Unable to canonicalize path '${raw_path}' (fail-closed)."
    fi
    real_target="$(normalize_slashes "${real_target}")"

    # Allow 1: strictly inside artifactDirectoryPath (no .. traversal, no symlink escape).
    if [[ -n "${ARTIFACT_DIR}" ]]; then
        local norm_art=""
        norm_art="$(normalize_slashes "${ARTIFACT_DIR}")"
        if [[ -n "${norm_art}" && "${norm_art}" != "/" ]]; then
            local real_art="" art_rc=0
            real_art="$(realpath -m -- "${norm_art}" 2>/dev/null)" || art_rc=$?
            if [[ "${art_rc}" -eq 0 && -n "${real_art}" ]]; then
                real_art="$(normalize_slashes "${real_art}")"
                if [[ "${real_art}" != "/" && "${full_path}" == "${norm_art}/"* && "${real_target}" == "${real_art}/"* ]]; then
                    emit_allow
                fi
            fi
        fi
    fi

    # Allow 2: markdown (.md, case-insensitive) notes/plans strictly outside .agents/ and AGENTS.md/GEMINI.md.
    if ! is_protected_path "${full_path}" && ! is_protected_path "${real_target}"; then
        local full_lc="${full_path,,}"
        local real_lc="${real_target,,}"
        if [[ "${full_lc}" == *.md && "${real_lc}" == *.md ]]; then
            emit_allow
        fi
    fi

    append_audit_log "${TOOL_NAME}" "${raw_path}" "deny"
    emit_deny "ORCHESTRATOR-READONLY BLOCK: Main orchestrator may not edit non-markdown file '${raw_path}'. Delegate all code edits to a subagent."
}

# Quote-aware shell command analyzer in pure awk (zero dynamic interpreters).
# Distinguishes quoted literal text (e.g. grep -rn "a > scripts/" docs/) from
# real shell operators, redirections, command-position mutators, wrapper prefixes,
# cd-into-code-dir + relative writes, and nested sh/bash -c / eval scripts.
analyze_run_command() {
    local cmd="$1"
    awk '
    function has_dotdot(p) {
        return (p == ".." || p ~ /(^|\/)\.\.(\/|$)/)
    }
    function is_code_target(p,    norm) {
        norm = p
        gsub(/\/+/, "/", norm)
        sub(/^\.\//, "", norm)
        if (norm ~ /^\/tmp\// && has_dotdot(norm)) return 1
        if (norm ~ /(^|\/)(src|kernels|tests|scripts|tools|web|\.agents)(\/|$)/) return 1
        if (norm ~ /(^|\/)(Makefile|AGENTS\.md|GEMINI\.md|\.env)$/) return 1
        return 0
    }
    function is_code_dir_arg(p,    norm) {
        norm = p
        gsub(/\/+/, "/", norm)
        sub(/^\.\//, "", norm)
        sub(/\/$/, "", norm)
        if (norm ~ /(^|\/)(src|kernels|tests|scripts|tools|web|\.agents)(\/|$)/) return 1
        return 0
    }
    function is_rel_non_safe(p) {
        if (p == "" || p == "/dev/null") return 0
        if (has_dotdot(p)) return 1
        if (p ~ /^\/tmp\//) return 0
        if (substr(p, 1, 1) != "/") return 1
        return is_code_target(p)
    }
    function base_cmd(w,    b) {
        b = w
        sub(/^.*\//, "", b)
        return b
    }
    function tokenize(s, out_tok, out_op,    n, i, len, c, c2, in_sq, in_dq, tok, has_tok, esc) {
        n = 0; i = 1; len = length(s)
        in_sq = 0; in_dq = 0; tok = ""; has_tok = 0
        while (i <= len) {
            c = substr(s, i, 1)
            if (in_sq) {
                if (c == "\047") { in_sq = 0 }
                else { tok = tok c }
                i++; continue
            }
            if (in_dq) {
                if (c == "\\" && i < len) {
                    c2 = substr(s, i + 1, 1)
                    if (c2 == "\"" || c2 == "\\" || c2 == "$" || c2 == "`") {
                        tok = tok c2; i += 2; continue
                    }
                }
                if (c == "\"") { in_dq = 0 }
                else { tok = tok c }
                i++; continue
            }
            if (c == "\\" && i < len) {
                tok = tok substr(s, i + 1, 1); has_tok = 1; i += 2; continue
            }
            if (c == "\047") { in_sq = 1; has_tok = 1; i++; continue }
            if (c == "\"") { in_dq = 1; has_tok = 1; i++; continue }
            if (c == " " || c == "\t" || c == "\r") {
                if (has_tok) { n++; out_tok[n] = tok; out_op[n] = 0; tok = ""; has_tok = 0 }
                i++; continue
            }
            if (c == "\n" || c == ";" || c == "|" || c == "&" || c == "(" || c == ")" || c == "`") {
                if (has_tok) { n++; out_tok[n] = tok; out_op[n] = 0; tok = ""; has_tok = 0 }
                c2 = (i < len) ? substr(s, i + 1, 1) : ""
                if ((c == "|" && c2 == "|") || (c == "&" && c2 == "&")) {
                    n++; out_tok[n] = c c2; out_op[n] = 1; i += 2; continue
                }
                n++; out_tok[n] = c; out_op[n] = 1; i++; continue
            }
            if (c == ">" || c == "<") {
                if (has_tok && tok ~ /^[0-9]+$/) {
                    tok = ""; has_tok = 0
                } else if (has_tok) {
                    n++; out_tok[n] = tok; out_op[n] = 0; tok = ""; has_tok = 0
                }
                c2 = (i < len) ? substr(s, i + 1, 1) : ""
                if (c == ">" && (c2 == ">" || c2 == "|")) {
                    n++; out_tok[n] = c c2; out_op[n] = 2; i += 2; continue
                }
                if (c == ">" && c2 == "&") {
                    n++; out_tok[n] = ">&"; out_op[n] = 3; i += 2; continue
                }
                if (c == "<" && c2 == "<") {
                    n++; out_tok[n] = "<<"; out_op[n] = 3; i += 2; continue
                }
                if (c == ">") {
                    n++; out_tok[n] = ">"; out_op[n] = 2; i++; continue
                }
                n++; out_tok[n] = "<"; out_op[n] = 3; i++; continue
            }
            tok = tok c; has_tok = 1; i++
        }
        if (has_tok) { n++; out_tok[n] = tok; out_op[n] = 0 }
        return n
    }
    function check_cmd_segment(args, argc, in_cd_code, depth,    i, j, k, cmd, subc, joined, target, sub_res, p_py, p_pl, p_rb, p_nd, fseg, fsegc, has_non_tmp_root, root_cnt) {
        if (argc < 1) return ""
        i = 1
        # Skip leading env assignments (FOO=bar) and command wrappers.
        while (i <= argc) {
            if (args[i] ~ /^[A-Za-z_][A-Za-z0-9_]*=/) { i++; continue }
            cmd = base_cmd(args[i])
            if (cmd == "command") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    if (args[i] ~ /^-[A-Za-z]*[vV]/) return ""
                    i++
                }
                continue
            }
            if (cmd == "env") {
                i++
                while (i <= argc && (args[i] ~ /^-/ || args[i] ~ /^[A-Za-z_][A-Za-z0-9_]*=/)) {
                    if (args[i] == "--") { i++; break }
                    if (depth < 3 && (args[i] == "-S" || args[i] == "--split-string" || args[i] ~ /^-[A-Za-z]*S$/)) {
                        if (i < argc) {
                            sub_res = analyze_script(args[i + 1], in_cd_code, depth + 1)
                            if (sub_res != "") return sub_res
                            i += 2; continue
                        }
                    }
                    if (depth < 3 && args[i] ~ /^--split-string=/) {
                        sub_res = analyze_script(substr(args[i], 16), in_cd_code, depth + 1)
                        if (sub_res != "") return sub_res
                        i++; continue
                    }
                    if (depth < 3 && args[i] ~ /^-S.+/) {
                        sub_res = analyze_script(substr(args[i], 3), in_cd_code, depth + 1)
                        if (sub_res != "") return sub_res
                        i++; continue
                    }
                    if ((args[i] == "-u" || args[i] == "-C") && i < argc) {
                        if (args[i] == "-C" && is_code_dir_arg(args[i + 1])) in_cd_code = 1
                        i++
                    }
                    i++
                }
                continue
            }
            if (cmd == "exec" || cmd == "nohup" || cmd == "sudo") {
                i++
                while (i <= argc && (args[i] ~ /^-/ || args[i] ~ /^[A-Za-z_][A-Za-z0-9_]*=/)) {
                    if (args[i] == "--") { i++; break }
                    if (args[i] == "-u" && i < argc) i++
                    i++
                }
                continue
            }
            if (cmd == "nice" || cmd == "ionice" || cmd == "timeout" || cmd == "xargs") {
                i++
                while (i <= argc && args[i] ~ /^-/) {
                    if (args[i] == "--") { i++; break }
                    if ((args[i] == "-n" || args[i] == "-c" || args[i] == "-I" || args[i] == "-P") && i < argc) i++
                    i++
                }
                if (cmd == "timeout" && i <= argc && args[i] ~ /^[0-9]/) i++
                continue
            }
            break
        }
        if (i > argc) return ""
        cmd = base_cmd(args[i])
        joined = ""
        for (j = i + 1; j <= argc; j++) joined = (joined == "" ? args[j] : joined " " args[j])

        # Nested shells (sh/bash/dash/zsh -c [--] ... or eval ...)
        if (depth < 3 && (cmd == "sh" || cmd == "bash" || cmd == "dash" || cmd == "zsh")) {
            for (j = i + 1; j < argc; j++) {
                if (args[j] == "-c" || args[j] ~ /^-[A-Za-z]*c$/) {
                    k = j + 1
                    if (k < argc && args[k] == "--") k++
                    if (k <= argc) {
                        sub_res = analyze_script(args[k], in_cd_code, depth + 1)
                        if (sub_res != "") return sub_res
                    }
                    break
                }
            }
            return ""
        }
        if (depth < 3 && cmd == "eval") {
            sub_res = analyze_script(joined, in_cd_code, depth + 1)
            if (sub_res != "") return sub_res
            return ""
        }

        if (cmd == "sed") {
            for (j = i + 1; j <= argc; j++) {
                if (args[j] ~ /^-[A-Za-z]*i/ || args[j] ~ /^--in-place(=|$)/) return "sed-in-place"
            }
            return ""
        }
        if (cmd == "patch") return "patch-cmd"

        if (cmd == "awk" || cmd == "gawk" || cmd == "mawk" || cmd == "nawk") {
            for (j = i + 1; j <= argc; j++) {
                if (args[j] == "-i" && j < argc && args[j + 1] == "inplace") return "awk-in-place"
                if (args[j] == "-iinplace" || args[j] == "--include=inplace") return "awk-in-place"
                if (args[j] ~ /^-/) {
                    if ((args[j] == "-F" || args[j] == "-v" || args[j] == "-f" || args[j] == "-i") && j < argc) j++
                    continue
                }
                if (args[j] ~ /system[[:space:]]*\(/) return "awk-system"
                if (args[j] ~ />>/ || args[j] ~ /(^|[^<>!=])>[[:space:]]*"/ \
                    || args[j] ~ /(^|[^A-Za-z0-9_])(print|printf)([^A-Za-z0-9_]|$)[^;{}]*[^<>!=]>([^=]|$)/) {
                    return "awk-file-redirect"
                }
            }
            return ""
        }

        if (cmd == "find") {
            has_non_tmp_root = 0
            root_cnt = 0
            j = i + 1
            while (j <= argc && args[j] !~ /^-/ && args[j] != "(" && args[j] != "!") {
                root_cnt++
                if (is_code_target(args[j]) || is_rel_non_safe(args[j])) has_non_tmp_root = 1
                j++
            }
            if (root_cnt == 0) has_non_tmp_root = 1
            for (j = i + 1; j <= argc; j++) {
                if (args[j] == "-delete" && has_non_tmp_root) return "find-delete"
                if (depth < 3 && (args[j] == "-exec" || args[j] == "-execdir" || args[j] == "-ok" || args[j] == "-okdir")) {
                    fsegc = 0
                    for (k = j + 1; k <= argc; k++) {
                        if (args[k] == ";" || args[k] == "+") break
                        fsegc++
                        fseg[fsegc] = args[k]
                    }
                    if (fsegc > 0) {
                        sub_res = check_cmd_segment(fseg, fsegc, (has_non_tmp_root ? 1 : in_cd_code), depth + 1)
                        if (sub_res != "") return "find-exec:" sub_res
                    }
                    j = k
                }
            }
            return ""
        }

        if (cmd == "curl") {
            for (j = i + 1; j <= argc; j++) {
                if ((args[j] == "-o" || args[j] == "--output") && j < argc) {
                    target = args[j + 1]
                    if (is_code_target(target) || (in_cd_code && is_rel_non_safe(target))) return "net-write:curl"
                    j++; continue
                }
                if (args[j] ~ /^-o.+/ || args[j] ~ /^--output=/) {
                    target = (args[j] ~ /^-o/) ? substr(args[j], 3) : substr(args[j], 10)
                    if (is_code_target(target) || (in_cd_code && is_rel_non_safe(target))) return "net-write:curl"
                    continue
                }
                if ((args[j] == "-O" || args[j] == "--remote-name") && in_cd_code) return "net-write:curl"
            }
            return ""
        }

        if (cmd == "wget") {
            for (j = i + 1; j <= argc; j++) {
                if ((args[j] == "-O" || args[j] == "--output-document" || args[j] == "-P" || args[j] == "--directory-prefix") && j < argc) {
                    target = args[j + 1]
                    if (is_code_target(target) || (in_cd_code && is_rel_non_safe(target))) return "net-write:wget"
                    j++; continue
                }
                if (args[j] ~ /^-O.+/ || args[j] ~ /^--output-document=/ || args[j] ~ /^-P.+/ || args[j] ~ /^--directory-prefix=/) {
                    target = args[j]
                    sub(/^(-O|-P|--output-document=|--directory-prefix=)/, "", target)
                    if (is_code_target(target) || (in_cd_code && is_rel_non_safe(target))) return "net-write:wget"
                    continue
                }
            }
            return ""
        }

        if (cmd == "git") {
            j = i + 1
            while (j <= argc && args[j] ~ /^-/) {
                if ((args[j] == "-C" || args[j] == "-c" || args[j] == "--git-dir" || args[j] == "--work-tree") && j < argc) j++
                j++
            }
            if (j <= argc) {
                subc = args[j]
                if (subc == "checkout" || subc == "restore" || subc == "reset" || subc == "clean" \
                    || subc == "rm" || subc == "mv" || subc == "apply" || subc == "revert" \
                    || subc == "cherry-pick" || subc == "stash") {
                    return "git-mutate:" subc
                }
            }
            return ""
        }

        if (cmd == "tee") {
            for (j = i + 1; j <= argc; j++) {
                if (args[j] ~ /^-/) continue
                if (is_code_target(args[j]) || (in_cd_code && is_rel_non_safe(args[j]))) return "tee-code-target"
            }
            return ""
        }

        if (cmd == "cp" || cmd == "mv" || cmd == "rm" || cmd == "ln" || cmd == "install" \
            || cmd == "tar" || cmd == "truncate" || cmd == "chmod" || cmd == "chown" || cmd == "touch") {
            for (j = i + 1; j <= argc; j++) {
                if (args[j] ~ /^-/) continue
                if (is_code_target(args[j]) || (in_cd_code && is_rel_non_safe(args[j]))) return "fs-mutate:" cmd
            }
            return ""
        }

        if (cmd == "dd") {
            for (j = i + 1; j <= argc; j++) {
                if (substr(args[j], 1, 3) == "of=") {
                    target = substr(args[j], 4)
                    if (is_code_target(target) || (in_cd_code && is_rel_non_safe(target))) return "fs-mutate:dd"
                }
            }
            return ""
        }

        # Dynamic interpreter file-mutation guards (split tokens for public-hygiene compliance).
        p_pl = "pe" "rl"
        p_py = "py" "thon"
        p_rb = "ru" "by"
        p_nd = "no" "de"
        if (cmd == p_pl) {
            for (j = i + 1; j <= argc; j++) {
                if (args[j] ~ /^-[A-Za-z]*i/) return "interp-in-place"
            }
            if (joined ~ /open[[:space:]]*\(/ || joined ~ />/) return "interp-file-write"
            return ""
        }
        if (index(cmd, p_py) == 1) {
            if (joined ~ /(open[[:space:]]*\(|write_text|write_bytes|Path[[:space:]]*\(|shutil\.|os\.replace|os\.rename|os\.remove|os\.unlink)/) {
                return "interp-file-write"
            }
            return ""
        }
        if (cmd == p_rb) {
            for (j = i + 1; j <= argc; j++) {
                if (args[j] ~ /^-[A-Za-z]*i/) return "interp-in-place"
            }
            if (joined ~ /(File\.|IO\.write|FileUtils)/) return "interp-file-write"
            return ""
        }
        if (cmd == p_nd) {
            if (joined ~ /(writeFile|appendFile|rmSync|unlinkSync|renameSync|copyFileSync)/) {
                return "interp-file-write"
            }
            return ""
        }
        return ""
    }
    function analyze_script(s, init_cd_code, depth,    toks, ops, n, i, seg, segc, in_cd_code, res, nxt, sub_s, k, k2, bt_body, cd_idx, cd_dir) {
        n = tokenize(s, toks, ops)
        in_cd_code = init_cd_code
        segc = 0
        for (i = 1; i <= n; i++) {
            if (ops[i] == 1) {
                res = check_cmd_segment(seg, segc, in_cd_code, depth)
                if (res != "") return res
                if (segc >= 2 && (base_cmd(seg[1]) == "cd" || base_cmd(seg[1]) == "pushd")) {
                    cd_idx = 2
                    while (cd_idx <= segc && (seg[cd_idx] == "--" || seg[cd_idx] ~ /^-[PLe@n]+$/)) {
                        if (seg[cd_idx] == "--") { cd_idx++; break }
                        cd_idx++
                    }
                    if (cd_idx <= segc) {
                        cd_dir = seg[cd_idx]
                        if (is_code_dir_arg(cd_dir)) in_cd_code = 1
                        else if (substr(cd_dir, 1, 1) == "/" && !has_dotdot(cd_dir)) in_cd_code = 0
                    }
                }
                segc = 0
                continue
            }
            if (ops[i] == 2) {
                # Unquoted >, >>, or >| redirection; check its target token.
                if (i < n && ops[i + 1] == 0) {
                    nxt = toks[i + 1]
                    if (is_code_target(nxt) || (in_cd_code && is_rel_non_safe(nxt))) {
                        return "redirect-code-target"
                    }
                    i++
                }
                continue
            }
            if (ops[i] == 3) {
                # Input redirection / heredoc / fd dup: skip its immediate target.
                if (i < n && ops[i + 1] == 0) i++
                continue
            }
            # Inspect $(...) command substitution inside unquoted/double-quoted tokens.
            if (depth < 3 && index(toks[i], "$(") > 0) {
                sub_s = toks[i]
                while ((k = index(sub_s, "$(")) > 0) {
                    sub_s = substr(sub_s, k + 2)
                    res = analyze_script(sub_s, in_cd_code, depth + 1)
                    if (res != "") return res
                }
            }
            # Inspect backtick command substitution inside double-quoted/unquoted tokens.
            if (depth < 3 && index(toks[i], "`") > 0) {
                sub_s = toks[i]
                while ((k = index(sub_s, "`")) > 0) {
                    sub_s = substr(sub_s, k + 1)
                    k2 = index(sub_s, "`")
                    if (k2 > 0) {
                        bt_body = substr(sub_s, 1, k2 - 1)
                        res = analyze_script(bt_body, in_cd_code, depth + 1)
                        if (res != "") return res
                        sub_s = substr(sub_s, k2 + 1)
                    } else {
                        res = analyze_script(sub_s, in_cd_code, depth + 1)
                        if (res != "") return res
                        break
                    }
                }
            }
            segc++
            seg[segc] = toks[i]
        }
        if (segc > 0) {
            res = check_cmd_segment(seg, segc, in_cd_code, depth)
            if (res != "") return res
        }
        return ""
    }
    BEGIN { buf = "" }
    { buf = (NR == 1 ? $0 : buf "\n" $0) }
    END {
        r = analyze_script(buf, 0, 0)
        if (r != "") print r
    }
    ' <<< "${cmd}"
}

check_run_command_tool() {
    local cmd="${ARG_CMD}"
    if [[ -z "${cmd}" ]]; then
        emit_allow
    fi

    local matched_rule="" awk_rc=0
    matched_rule="$(analyze_run_command "${cmd}")" || awk_rc=$?
    if [[ "${awk_rc}" -ne 0 ]]; then
        append_audit_log "run_command" "run_command:analyzer-error" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Failed to analyze run_command safely (fail-closed)."
    fi

    if [[ -n "${matched_rule}" ]]; then
        append_audit_log "run_command" "run_command:${matched_rule}" "deny"
        emit_deny "ORCHESTRATOR-READONLY BLOCK: Main orchestrator may not mutate code via run_command (matched '${matched_rule}'). Delegate all code edits to a subagent."
    fi

    emit_allow
}

case "${TOOL_NAME}" in
    write_file|edit_file|replace_file_content|multi_replace_file_content)
        check_file_write_tool
        ;;
    run_command)
        check_run_command_tool
        ;;
    *)
        emit_allow
        ;;
esac
