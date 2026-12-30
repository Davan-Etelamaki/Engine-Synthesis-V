#!/usr/bin/env bash
# orchestrator_readonly_gate.sh — Compliance gate enforcing two-layer main-orchestrator
# read-only discipline:
#   Check 1 (Hook integrity): .agents/hooks.json valid, orchestrator-readonly enabled,
#           PreToolUse matches all 5 tools (write_file, edit_file, replace_file_content,
#           multi_replace_file_content, run_command), type=="command", timeout>0, no
#           wrapper args/metacharacters, and canonical target equals the exact hook script.
#   Check 2 (Dirty-tree transcript provenance): fail closed RED if any currently-dirty
#           code or .agents/ file (including untracked subdirs via -uall) was edited by a
#           MAIN ORCHESTRATOR (USER_EXPLICIT) since HEAD (or in --transcript) without a
#           strictly later subagent write (millisecond precision, fail-closed on missing/
#           unparseable timestamps, exact single-quoted denial matching).
#   Check 3 (--self-test): positive GREEN + sabotage RED proofs for hook and gate.
# Pure Bash + jq + git (zero dynamic interpreters; zero swallowed errors).
set -euo pipefail

GATE_TMP_PATHS=()
cleanup_gate_tmp() {
    local p=""
    for p in "${GATE_TMP_PATHS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
}
on_gate_err() {
    local rc=$?
    echo "ERROR: ${BASH_SOURCE[0]}:${BASH_LINENO[0]}: unexpected failure (rc=${rc}): ${BASH_COMMAND}" >&2
    exit "${rc}"
}
trap on_gate_err ERR
trap cleanup_gate_tmp EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
BRAIN_DIR="${ANTIGRAVITY_BRAIN_DIR:-${HOME}/.gemini/antigravity/brain}"
SELF_TEST=0
EXPLICIT_TRANSCRIPTS=()

usage() {
    cat <<'EOF'
Usage: orchestrator_readonly_gate.sh [options]

Options:
  --repo <path>         Repository root to inspect (default: parent of scripts/)
  --transcript <path>   Explicit transcript.jsonl override (may be repeated)
  --brain-dir <path>    Brain directory override (default: $ANTIGRAVITY_BRAIN_DIR or ~/.gemini/antigravity/brain)
  --self-test           Run positive GREEN + sabotage RED proofs
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --transcript)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --transcript requires a path" >&2; exit 2; }
            EXPLICIT_TRANSCRIPTS+=("$2")
            shift 2 ;;
        --brain-dir)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --brain-dir requires a path" >&2; exit 2; }
            BRAIN_DIR="$2"
            shift 2 ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            usage
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

check_hook_integrity() {
    local repo="$1"
    local repo_abs=""
    repo_abs="$(cd "${repo}" && pwd -P)"
    local hooks_json="${repo_abs}/.agents/hooks.json"
    local hooks_dir="${repo_abs}/.agents"

    if ! command -v jq >/dev/null 2>&1; then
        echo "FAIL [orchestrator_readonly_gate:hook] jq is required" >&2
        return 1
    fi
    if ! command -v realpath >/dev/null 2>&1; then
        echo "FAIL [orchestrator_readonly_gate:hook] realpath is required" >&2
        return 1
    fi
    if [[ ! -f "${hooks_json}" ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] missing ${hooks_json}" >&2
        return 1
    fi
    local jq_rc=0
    jq empty "${hooks_json}" 2>/dev/null || jq_rc=$?
    if [[ "${jq_rc}" -ne 0 ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] invalid JSON in ${hooks_json}" >&2
        return 1
    fi

    local obj_rc=0
    jq -e '."orchestrator-readonly" | type == "object"' "${hooks_json}" >/dev/null 2>&1 || obj_rc=$?
    if [[ "${obj_rc}" -ne 0 ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] missing top-level \"orchestrator-readonly\" object in ${hooks_json}" >&2
        return 1
    fi

    local en_rc=0
    jq -e '."orchestrator-readonly".enabled == true' "${hooks_json}" >/dev/null 2>&1 || en_rc=$?
    if [[ "${en_rc}" -ne 0 ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] \"orchestrator-readonly\".enabled must be boolean true" >&2
        return 1
    fi

    # Require PreToolUse coverage of ALL 5 tools, type=="command", timeout>0, and clean command strings.
    local m_rc=0
    jq -e '
      def matches_tool($tool):
        (.matcher // "") as $m |
        ($m == "*" or $m == "" or ($tool | test("^(" + $m + ")$")));
      def valid_handler:
        (.type == "command") and
        (.timeout | type == "number" and . > 0) and
        (.command | type == "string" and length > 0) and
        ((.command | test("[ \t\r\n;|&$`<>()\u0027\"\\\\*?\\[\\]{}!]")) | not);
      (."orchestrator-readonly".PreToolUse | type == "array" and length > 0) and
      (all(."orchestrator-readonly".PreToolUse[]; ((.hooks | type == "array" and length > 0) and all(.hooks[]; valid_handler)))) and
      (any(."orchestrator-readonly".PreToolUse[]; matches_tool("write_file"))) and
      (any(."orchestrator-readonly".PreToolUse[]; matches_tool("edit_file"))) and
      (any(."orchestrator-readonly".PreToolUse[]; matches_tool("replace_file_content"))) and
      (any(."orchestrator-readonly".PreToolUse[]; matches_tool("multi_replace_file_content"))) and
      (any(."orchestrator-readonly".PreToolUse[]; matches_tool("run_command")))
    ' "${hooks_json}" >/dev/null 2>&1 || m_rc=$?
    if [[ "${m_rc}" -ne 0 ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] PreToolUse must cover write_file, edit_file, replace_file_content, multi_replace_file_content, and run_command with type==\"command\", timeout>0, and single-path commands" >&2
        return 1
    fi

    local expected_hook="${repo_abs}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    if [[ -L "${expected_hook}" ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] hook script must not be a symlink: ${expected_hook}" >&2
        return 1
    fi

    local cmds="" cmd_rc=0
    cmds="$(jq -r '."orchestrator-readonly".PreToolUse[] | .hooks[] | .command' "${hooks_json}")" || cmd_rc=$?
    if [[ "${cmd_rc}" -ne 0 || -z "${cmds}" ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] no hook command configured under orchestrator-readonly.PreToolUse" >&2
        return 1
    fi

    local cmd_line="" resolved="" canon="" can_rc=0 seen_cmd=0
    while IFS= read -r cmd_line || [[ -n "${cmd_line}" ]]; do
        [[ -n "${cmd_line}" ]] || continue
        seen_cmd=$((seen_cmd + 1))
        if [[ "${cmd_line}" == /home/* || "${cmd_line}" == /Users/* ]]; then
            echo "FAIL [orchestrator_readonly_gate:hook] hardcoded personal path in hook command: ${cmd_line}" >&2
            return 1
        fi
        if [[ "${cmd_line}" == /* ]]; then
            resolved="${cmd_line}"
        else
            resolved="${hooks_dir}/${cmd_line}"
        fi
        if [[ -L "${resolved}" ]]; then
            echo "FAIL [orchestrator_readonly_gate:hook] hook command target must not be a symlink: ${resolved}" >&2
            return 1
        fi
        can_rc=0
        canon="$(realpath -m -- "${resolved}" 2>/dev/null)" || can_rc=$?
        if [[ "${can_rc}" -ne 0 || "${canon}" != "${expected_hook}" || -L "${canon}" ]]; then
            echo "FAIL [orchestrator_readonly_gate:hook] hook command '${cmd_line}' resolves to '${canon}', expected '${expected_hook}'" >&2
            return 1
        fi
        if [[ ! -f "${canon}" ]]; then
            echo "FAIL [orchestrator_readonly_gate:hook] hook script does not exist: ${canon}" >&2
            return 1
        fi
        if [[ ! -x "${canon}" ]]; then
            echo "FAIL [orchestrator_readonly_gate:hook] hook script is not executable: ${canon}" >&2
            return 1
        fi
    done <<< "${cmds}"

    if [[ "${seen_cmd}" -eq 0 ]]; then
        echo "FAIL [orchestrator_readonly_gate:hook] empty hook command list" >&2
        return 1
    fi
    return 0
}

report_audit_telemetry() {
    local repo="$1"
    local audit_file="${repo}/.reviews/orchestrator_edit_audit.jsonl"
    if [[ ! -f "${audit_file}" || ! -s "${audit_file}" ]]; then
        return 0
    fi
    local deny_cnt=0 rc=0
    deny_cnt="$(jq -R 'try (fromjson | select(.decision == "deny") | 1) catch empty' "${audit_file}" | jq -s 'length')" || rc=$?
    if [[ "${rc}" -eq 0 && "${deny_cnt}" =~ ^[0-9]+$ && "${deny_cnt}" -gt 0 ]]; then
        echo "[WARN] [orchestrator_readonly_gate:telemetry] ${deny_cnt} denied main-orchestrator edit attempt(s) logged in .reviews/orchestrator_edit_audit.jsonl"
    fi
    return 0
}

check_dirty_provenance() {
    local repo="$1"
    local brain_dir="$2"
    shift 2
    local -a explicit_tfs=("$@")

    local repo_abs=""
    repo_abs="$(cd "${repo}" && pwd -P)"

    local git_dir_rc=0
    git -C "${repo_abs}" rev-parse --git-dir >/dev/null 2>&1 || git_dir_rc=$?
    if [[ "${git_dir_rc}" -ne 0 ]]; then
        echo "FAIL [orchestrator_readonly_gate:provenance] ${repo_abs} is not a git repository" >&2
        return 1
    fi

    report_audit_telemetry "${repo_abs}"

    # Collect dirty/untracked non-markdown (and ALL .agents/*) files via porcelain -z -uall.
    local status_tmp=""
    status_tmp="$(mktemp)"
    GATE_TMP_PATHS+=("${status_tmp}")
    local st_rc=0
    git -C "${repo_abs}" status --porcelain -z -uall > "${status_tmp}" 2>/dev/null || st_rc=$?
    if [[ "${st_rc}" -ne 0 ]]; then
        echo "FAIL [orchestrator_readonly_gate:provenance] git status failed (rc=${st_rc})" >&2
        return 1
    fi

    local -A dirty_files=()
    local dirty_count=0
    local entry="" xy="" rel="" rel_lc=""
    while IFS= read -r -d '' entry; do
        [[ "${#entry}" -ge 4 ]] || continue
        xy="${entry:0:2}"
        rel="${entry:3}"
        if [[ "${xy}" == *R* || "${xy}" == *C* ]]; then
            if IFS= read -r -d '' _; then
                :
            fi
        fi
        rel="${rel#./}"
        [[ -n "${rel}" ]] || continue
        if [[ "${rel}" == ".reviews" || "${rel}" == ".reviews/"* ]]; then
            continue
        fi
        rel_lc="${rel,,}"
        local rel_bn="${rel##*/}"
        # Skip *.md ONLY when outside .agents/ and not AGENTS.md/GEMINI.md (Layer 1 & Layer 2 parity).
        if [[ "${rel_lc}" == *.md && "${rel}" != ".agents/"* && "${rel}" != *"/.agents/"* \
            && "${rel_bn}" != "AGENTS.md" && "${rel_bn}" != "GEMINI.md" ]]; then
            continue
        fi
        dirty_files["${rel}"]=1
        dirty_count=$((dirty_count + 1))
    done < "${status_tmp}"

    if [[ "${dirty_count}" -eq 0 ]]; then
        echo "PASS [orchestrator_readonly_gate] hook=ok dirty_code_files=0"
        return 0
    fi

    local head_ts=0 log_rc=0 head_out=""
    head_out="$(git -C "${repo_abs}" log -1 --format=%ct 2>/dev/null)" || log_rc=$?
    if [[ "${log_rc}" -eq 0 && "${head_out}" =~ ^[0-9]+$ ]]; then
        head_ts="${head_out}"
    fi
    local head_ms=$((head_ts * 1000))

    local explicit_mode=0
    local -a candidate_tfs=()
    if [[ "${#explicit_tfs[@]}" -gt 0 ]]; then
        explicit_mode=1
        local tf=""
        for tf in "${explicit_tfs[@]}"; do
            if [[ ! -f "${tf}" || ! -r "${tf}" ]]; then
                echo "FAIL [orchestrator_readonly_gate:provenance] explicit transcript unreadable: ${tf}" >&2
                return 1
            fi
            candidate_tfs+=("${tf}")
        done
    elif [[ -d "${brain_dir}" ]]; then
        local -a all_tfs=()
        local _prev_nullglob=0
        shopt -q nullglob && _prev_nullglob=1
        shopt -s nullglob
        all_tfs=("${brain_dir}"/*/.system_generated/logs/transcript.jsonl)
        if [[ "${_prev_nullglob}" -eq 0 ]]; then
            shopt -u nullglob
        fi
        if [[ "${#all_tfs[@]}" -gt 0 ]]; then
            local stat_out="" stat_rc=0
            stat_out="$(printf '%s\0' "${all_tfs[@]}" | xargs -0 stat -c $'%Y\t%n' 2>/dev/null)" || stat_rc=$?
            if [[ "${stat_rc}" -eq 0 ]]; then
                local mtime="" tf=""
                while IFS=$'\t' read -r mtime tf; do
                    if [[ "${mtime}" =~ ^[0-9]+$ && "${mtime}" -ge "${head_ts}" && -f "${tf}" ]]; then
                        candidate_tfs+=("${tf}")
                    fi
                done <<< "${stat_out}"
            else
                # Fail-closed per-file stat fallback: tolerate vanished ENOENT only, fail on real stat errors.
                local tf="" mtime="" s_rc=0
                for tf in "${all_tfs[@]}"; do
                    [[ -e "${tf}" ]] || continue
                    s_rc=0
                    mtime="$(stat -c %Y "${tf}" 2>/dev/null)" || s_rc=$?
                    if [[ "${s_rc}" -ne 0 || ! "${mtime}" =~ ^[0-9]+$ ]]; then
                        echo "FAIL [orchestrator_readonly_gate:provenance] stat failed (rc=${s_rc}) on ${tf}" >&2
                        return 2
                    fi
                    if [[ "${mtime}" -ge "${head_ts}" ]]; then
                        candidate_tfs+=("${tf}")
                    fi
                done
            fi
        fi
    fi

    local -a main_tfs=()
    local -a sub_tfs=()
    if [[ "${#candidate_tfs[@]}" -gt 0 ]]; then
        local tf="" first_line="" cls_tmp=""
        cls_tmp="$(mktemp)"
        GATE_TMP_PATHS+=("${cls_tmp}")
        for tf in "${candidate_tfs[@]}"; do
            first_line=""
            if IFS= read -r first_line < "${tf}"; then
                :
            fi
            [[ -n "${first_line}" ]] && printf '%s\t%s\n' "${tf}" "${first_line}" >> "${cls_tmp}"
        done
        local cls_out="" cls_rc=0
        cls_out="$(jq -R -r '
          (index("\t")) as $i | select($i != null) |
          .[0:$i] as $tf | (.[($i + 1):] | try fromjson catch null) as $obj |
          select(($obj | type) == "object" and $obj.step_index == 0) |
          if ($obj.source == "USER_EXPLICIT" and $obj.type == "USER_INPUT") then "main\t\($tf)"
          elif ($obj.source == "SYSTEM" and $obj.type == "SYSTEM_MESSAGE") then "subagent\t\($tf)"
          else empty end
        ' "${cls_tmp}")" || cls_rc=$?
        if [[ "${cls_rc}" -ne 0 ]]; then
            echo "FAIL [orchestrator_readonly_gate:provenance] transcript header classification failed (rc=${cls_rc})" >&2
            return 2
        fi
        local cls_role="" cls_tf=""
        while IFS=$'\t' read -r cls_role cls_tf; do
            [[ -n "${cls_tf}" ]] || continue
            if [[ "${cls_role}" == "main" ]]; then
                main_tfs+=("${cls_tf}")
            elif [[ "${cls_role}" == "subagent" ]]; then
                sub_tfs+=("${cls_tf}")
            fi
        done <<< "${cls_out}"
    fi

    local -A main_max_ms=()
    local -A main_conv=()
    local -A main_iso=()
    local -A main_tool=()
    local -A sub_max_ms=()

    _scan_transcript_role() {
        local role="$1"
        local tf="$2"
        local conv_id=""
        local g_rc=0
        grep -a -qE '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"' "${tf}" || g_rc=$?
        if [[ "${g_rc}" -eq 1 ]]; then
            return 0
        elif [[ "${g_rc}" -ge 2 ]]; then
            echo "FAIL [orchestrator_readonly_gate:provenance] grep failed (rc=${g_rc}) on ${tf}" >&2
            return 2
        fi

        if [[ "${tf}" == */.system_generated/logs/transcript.jsonl ]]; then
            conv_id="${tf%/.system_generated/logs/transcript.jsonl}"
            conv_id="${conv_id##*/}"
        else
            conv_id="$(basename "${tf}")"
        fi

        local filtered="" f_rc=0
        filtered="$(grep -a -E '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"|ORCHESTRATOR-READONLY BLOCK:' "${tf}")" || f_rc=$?
        if [[ "${f_rc}" -ge 2 ]]; then
            echo "FAIL [orchestrator_readonly_gate:provenance] grep extract failed (rc=${f_rc}) on ${tf}" >&2
            return 2
        fi
        [[ -n "${filtered}" ]] || return 0

        local calls_out="" jq_rc=0
        calls_out="$(jq -R -s -r '
          def unq:
            if type == "string" then
              if (startswith("\"") and endswith("\"")) then (try fromjson catch .) else . end
            else "" end;
          def to_epoch_ms:
            if type == "number" then
              if . < 100000000000 then ((. * 1000) | floor) else floor end
            elif type == "string" and length > 0 then
              first(
                (capture("^(?<base>[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\\.(?<frac>[0-9]+))?Z$") |
                try (
                  ((.base + "Z") | fromdateiso8601) as $sec |
                  (((.frac // "000") + "000")[0:3] | tonumber) as $ms |
                  ($sec * 1000 + $ms)
                ) catch -1),
                -1
              )
            else -1 end;
          (split("\n") | map(select(length > 0) | try fromjson catch empty)) as $rows |
          (reduce ($rows[] | select((.status // "") != "DONE" and ((.content // "") | contains("ORCHESTRATOR-READONLY BLOCK:")))) as $d
            ({}; .[($d.step_index | tostring)] = ($d.content // ""))) as $denied |
          $rows[] |
          select((.tool_calls | type) == "array") |
          (.step_index // -1) as $si |
          (.created_at // "") as $ca |
          ($ca | to_epoch_ms) as $ep_ms |
          .tool_calls | to_entries[] |
          .key as $idx |
          .value |
          select(.name == "edit_file" or .name == "write_file" or .name == "replace_file_content" or .name == "multi_replace_file_content") |
          ((.args.Path // .args.TargetFile // .args.path // "") | unq) as $p |
          select(($p | length) > 0) |
          (if $si >= 0 then ($denied[(($si + 1 + $idx) | tostring)] // "") else "" end) as $dmsg |
          select(($dmsg | length) == 0 or (($dmsg | contains("\u0027" + $p + "\u0027")) | not)) |
          "\($ep_ms)\u001f\($ca)\u001f\(.name)\u001f\($p)"
        ' <<< "${filtered}")" || jq_rc=$?
        if [[ "${jq_rc}" -ne 0 ]]; then
            echo "FAIL [orchestrator_readonly_gate:provenance] jq parse failed (rc=${jq_rc}) on ${tf}" >&2
            return 2
        fi
        [[ -n "${calls_out}" ]] || return 0

        local ep_ms="" iso="" tname="" tpath="" full_p="" canon_p="" rp_rc=0 rel_target=""
        while IFS=$'\x1f' read -r ep_ms iso tname tpath; do
            [[ -n "${tpath}" ]] || continue
            if [[ ! "${ep_ms}" =~ ^-?[0-9]+$ ]]; then
                ep_ms=-1
            fi
            if [[ "${ep_ms}" -lt 0 ]]; then
                if [[ "${role}" == "main" ]]; then
                    # Fail-closed on missing/unparseable timestamp in main orchestrator transcript.
                    ep_ms=9999999999999
                    iso="missing/unparseable"
                else
                    # Never credit an unparseable subagent timestamp as overriding a main edit.
                    continue
                fi
            elif [[ "${explicit_mode}" -eq 0 && "${ep_ms}" -lt "${head_ms}" ]]; then
                continue
            fi

            if [[ "${tpath}" == /* ]]; then
                full_p="${tpath}"
            else
                full_p="${repo_abs}/${tpath}"
            fi
            rp_rc=0
            canon_p="$(realpath -m -- "${full_p}" 2>/dev/null)" || rp_rc=$?
            if [[ "${rp_rc}" -ne 0 || "${canon_p}" != "${repo_abs}/"* ]]; then
                continue
            fi
            rel_target="${canon_p#"${repo_abs}/"}"
            [[ -n "${dirty_files[${rel_target}]+x}" ]] || continue

            if [[ "${role}" == "main" ]]; then
                local prev_m="${main_max_ms[${rel_target}]:--1}"
                if (( ep_ms >= prev_m )); then
                    main_max_ms["${rel_target}"]="${ep_ms}"
                    main_conv["${rel_target}"]="${conv_id}"
                    main_iso["${rel_target}"]="${iso:-ms:${ep_ms}}"
                    main_tool["${rel_target}"]="${tname}"
                fi
            else
                local prev_s="${sub_max_ms[${rel_target}]:--1}"
                if (( ep_ms >= prev_s )); then
                    sub_max_ms["${rel_target}"]="${ep_ms}"
                fi
            fi
        done <<< "${calls_out}"
        return 0
    }

    local tf=""
    for tf in "${main_tfs[@]}"; do
        _scan_transcript_role "main" "${tf}" || return $?
    done

    # Scan subagent transcripts when any main edit hit a dirty file (use basename pre-filter
    # to handle JSON-escaped slashes \/ and relative paths cleanly without brittle full-path grep).
    if [[ "${#main_max_ms[@]}" -gt 0 && "${#sub_tfs[@]}" -gt 0 ]]; then
        local -a subs_to_scan=()
        if [[ "${#sub_tfs[@]}" -le 5 ]]; then
            subs_to_scan=("${sub_tfs[@]}")
        else
            local safe_basenames=1 k="" bn=""
            local pat_tmp=""
            pat_tmp="$(mktemp)"
            GATE_TMP_PATHS+=("${pat_tmp}")
            for k in "${!main_max_ms[@]}"; do
                bn="$(basename "${k}")"
                if [[ "${bn}" =~ ^[A-Za-z0-9._-]+$ ]]; then
                    printf '%s\n' "${bn}" >> "${pat_tmp}"
                else
                    safe_basenames=0
                    break
                fi
            done
            if [[ "${safe_basenames}" -eq 1 && -s "${pat_tmp}" ]]; then
                local matched_subs="" ms_rc=0
                matched_subs="$(grep -l -F -f "${pat_tmp}" -- "${sub_tfs[@]}")" || ms_rc=$?
                if [[ "${ms_rc}" -ge 2 ]]; then
                    echo "FAIL [orchestrator_readonly_gate:provenance] subagent grep filter failed (rc=${ms_rc})" >&2
                    return 2
                fi
                while IFS= read -r tf; do
                    [[ -n "${tf}" ]] && subs_to_scan+=("${tf}")
                done <<< "${matched_subs}"
            else
                subs_to_scan=("${sub_tfs[@]}")
            fi
        fi
        for tf in "${subs_to_scan[@]}"; do
            _scan_transcript_role "subagent" "${tf}" || return $?
        done
    fi

    local violations=0 rel_k=""
    while IFS= read -r rel_k; do
        [[ -n "${rel_k}" ]] || continue
        if [[ -n "${main_max_ms[${rel_k}]+x}" ]]; then
            local m_ms="${main_max_ms[${rel_k}]}"
            local s_ms="${sub_max_ms[${rel_k}]:--1}"
            if (( s_ms <= m_ms )); then
                echo "FAIL [orchestrator_readonly_gate:provenance] dirty file '${rel_k}' was edited by MAIN ORCHESTRATOR (conv=${main_conv[${rel_k}]} tool=${main_tool[${rel_k}]} at=${main_iso[${rel_k}]}) with no subsequent subagent write" >&2
                violations=$((violations + 1))
            fi
        fi
    done < <(printf '%s\n' "${!dirty_files[@]}" | LC_ALL=C sort)

    if [[ "${violations}" -gt 0 ]]; then
        echo "VERDICT: RED (${violations} dirty file(s) edited by main orchestrator)" >&2
        return 1
    fi

    echo "PASS [orchestrator_readonly_gate] hook=ok dirty_code_files=${dirty_count} transcripts_scanned=${#candidate_tfs[@]} violations=0"
    return 0
}

run_gate() {
    local repo="$1"
    local brain_dir="$2"
    shift 2
    local -a explicit_tfs=("$@")

    if [[ ! -d "${repo}" ]]; then
        echo "FAIL [orchestrator_readonly_gate] repo directory does not exist: ${repo}" >&2
        return 1
    fi
    if ! check_hook_integrity "${repo}"; then
        echo "VERDICT: RED (hook integrity failed)" >&2
        return 1
    fi
    if ! check_dirty_provenance "${repo}" "${brain_dir}" "${explicit_tfs[@]}"; then
        return 1
    fi
    return 0
}

run_self_test() {
    local tmp_dir=""
    tmp_dir="$(mktemp -d)"
    GATE_TMP_PATHS+=("${tmp_dir}")

    local hook_bin="${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    local gate_bin="${BASH_SOURCE[0]}"
    if [[ ! -x "${hook_bin}" ]]; then
        echo "SELF-TEST FAIL: hook script missing or not executable: ${hook_bin}" >&2
        return 1
    fi

    local repo="${tmp_dir}/repo"
    local repo_link="${tmp_dir}/repo_symlink"
    local art_dir="${tmp_dir}/artifacts"
    local ext_dir="${tmp_dir}/external_nongit"
    local brain="${tmp_dir}/brain"
    mkdir -p "${repo}/.agents/rules" "${repo}/scripts/gates/release_integrity" "${repo}/src" "${repo}/docs" \
        "${art_dir}" "${ext_dir}" "${brain}/main-conv/.system_generated/logs" "${brain}/sub-conv/.system_generated/logs"
    ln -s "${repo}" "${repo_link}"

    cp "${DEFAULT_REPO_ROOT}/.agents/hooks.json" "${repo}/.agents/hooks.json"
    cp "${hook_bin}" "${repo}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    chmod +x "${repo}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"

    printf 'module main\npub fn base() int { return 1 }\n' > "${repo}/src/foo.v"
    printf '# Notes\n' > "${repo}/docs/notes.md"
    printf '# Rules\n' > "${repo}/.agents/rules/x.md"
    printf '# Agents\n' > "${repo}/AGENTS.md"
    git -C "${repo}" init -q
    git -C "${repo}" config user.name "Test Bot"
    git -C "${repo}" config user.email "test@example.org"
    git -C "${repo}" add .agents/hooks.json .agents/rules/x.md AGENTS.md scripts/gates/release_integrity/orchestrator_readonly_hook.sh src/foo.v docs/notes.md
    git -C "${repo}" commit -q -m "init fixture"

    local head_ts now_ts base_iso
    head_ts="$(git -C "${repo}" log -1 --format=%ct)"
    now_ts=$((head_ts + 10))
    base_iso="$(date -u -d "@${now_ts}" +"%Y-%m-%dT%H:%M:%S")"
    local future_iso="${base_iso}Z"
    local ms100_iso="${base_iso}.100Z"
    local ms900_iso="${base_iso}.900Z"

    local sub_tf="${brain}/sub-conv/.system_generated/logs/transcript.jsonl"
    local main_tf="${brain}/main-conv/.system_generated/logs/transcript.jsonl"
    printf '{"step_index":0,"source":"SYSTEM","type":"SYSTEM_MESSAGE","status":"DONE","created_at":"%s"}\n' "${future_iso}" > "${sub_tf}"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${future_iso}" > "${main_tf}"

    local out="" dec=""

    # --- POSITIVE GREEN HOOK TESTS ---
    # GREEN 1: Hook allows subagent edit_file on src/foo.v.
    out="$(jq -cn --arg cid "sub-conv" --arg tf "${sub_tf}" --arg art "${art_dir}" --arg cwd "${repo}" --arg p "${repo}/src/foo.v" \
        '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"edit_file",args:{Path:$p}}}' \
        | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "allow" ]] || { echo "SELF-TEST FAIL: GREEN 1 subagent edit_file: ${out}" >&2; return 1; }

    # GREEN 2: Hook allows main write_file on docs/notes.md and inside artifactDirectoryPath.
    out="$(jq -cn --arg cid "main-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg cwd "${repo}" --arg p "${repo}/docs/notes.md" \
        '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"write_file",args:{Path:$p}}}' \
        | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "allow" ]] || { echo "SELF-TEST FAIL: GREEN 2a docs/notes.md: ${out}" >&2; return 1; }

    out="$(jq -cn --arg cid "main-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg cwd "${repo}" --arg p "${art_dir}/report.txt" \
        '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"write_file",args:{Path:$p}}}' \
        | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "allow" ]] || { echo "SELF-TEST FAIL: GREEN 2b artifactDirectoryPath: ${out}" >&2; return 1; }

    # GREEN 3: Hook allows main read-only run_command (including quoted > / => / -> / tee literals).
    local ok_cmd=""
    for ok_cmd in \
        'git status --porcelain' \
        'git diff -- src/foo.v' \
        'grep -rn "a > scripts/" docs/' \
        'grep -rn "=> src/" docs/' \
        'grep -n "-> src/" docs/arch.md' \
        'echo "use tee src/foo"' \
        'command -v sed -i' \
        'awk '\''NR > 1 {print $1}'\'' docs/notes.md' \
        'bash scripts/fast_verify.sh --required --build'; do
        out="$(jq -cn --arg cid "main-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg cwd "${repo}" --arg cmd "${ok_cmd}" \
            '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"run_command",args:{CommandLine:$cmd}}}' \
            | bash "${hook_bin}")"
        [[ "$(jq -r '.decision // ""' <<< "${out}")" == "allow" ]] || { echo "SELF-TEST FAIL: GREEN 3 read-only cmd (${ok_cmd}): ${out}" >&2; return 1; }
    done

    # GREEN 4: Gate passes on valid hooks.json + subagent-only dirty src/foo.v.
    printf 'module main\npub fn base() int { return 2 }\n' > "${repo}/src/foo.v"
    jq -cn --arg ca "${ms100_iso}" --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${sub_tf}"
    if ! bash "${gate_bin}" --repo "${repo}" --brain-dir "${brain}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: GREEN 4 gate failed on clean/subagent-only dirty repo" >&2
        return 1
    fi

    # GREEN 5: Exact single-quoted denial in main transcript does not falsely trip provenance.
    local denied_tf="${tmp_dir}/denied_main.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${future_iso}" > "${denied_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${denied_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg c "ORCHESTRATOR-READONLY BLOCK: Main orchestrator may not edit non-markdown file '${repo}/src/foo.v'." \
        '{step_index:2,source:"MODEL",type:"GENERIC",status:"ERROR",created_at:$ca,content:$c}' >> "${denied_tf}"
    if ! bash "${gate_bin}" --repo "${repo}" --transcript "${denied_tf}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: GREEN 5 exact hook-denied attempt falsely tripped provenance" >&2
        return 1
    fi

    # GREEN 6: Same-second millisecond ordering (main .100Z followed by subagent .900Z -> PASS).
    local ms_main_ok="${tmp_dir}/ms_main_ok.jsonl"
    local ms_sub_ok="${tmp_dir}/ms_sub_ok.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${ms100_iso}" > "${ms_main_ok}"
    jq -cn --arg ca "${ms100_iso}" --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${ms_main_ok}"
    printf '{"step_index":0,"source":"SYSTEM","type":"SYSTEM_MESSAGE","status":"DONE","created_at":"%s"}\n' "${ms900_iso}" > "${ms_sub_ok}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${ms_sub_ok}"
    if ! bash "${gate_bin}" --repo "${repo}" --transcript "${ms_main_ok}" --transcript "${ms_sub_ok}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: GREEN 6 same-second subagent .900Z after main .100Z did not pass" >&2
        return 1
    fi

    # GREEN 7: External non-git CWD does not pollute DEFAULT_REPO_ROOT/.reviews/orchestrator_edit_audit.jsonl.
    local pre_audit_lines=0 post_audit_lines=0
    local def_audit="${DEFAULT_REPO_ROOT}/.reviews/orchestrator_edit_audit.jsonl"
    [[ -f "${def_audit}" ]] && pre_audit_lines="$(wc -l < "${def_audit}")"
    out="$(jq -cn --arg cid "ext-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg cwd "${ext_dir}" --arg p "${ext_dir}/x.v" \
        '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"edit_file",args:{Path:$p}}}' \
        | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: GREEN 7 external deny check failed: ${out}" >&2; return 1; }
    [[ -f "${def_audit}" ]] && post_audit_lines="$(wc -l < "${def_audit}")"
    [[ "${pre_audit_lines}" -eq "${post_audit_lines}" ]] || { echo "SELF-TEST FAIL: GREEN 7 external cwd polluted DEFAULT_REPO_ROOT audit log" >&2; return 1; }

    # --- SABOTAGE RED HOOK TESTS ---
    # RED 1: NUL-byte (\u0000) JSON injection must be denied fail-closed.
    out="$(printf '{"conversationId":"c1\\u0000%s","transcriptPath":"%s","artifactDirectoryPath":"%s","cwd":"%s","toolCall":{"name":"edit_file","args":{"Path":"%s/src/foo.v"}}}\n' \
        "${sub_tf}" "${main_tf}" "${art_dir}" "${repo}" "${repo}" | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: RED 1 NUL injection not denied: ${out}" >&2; return 1; }

    # RED 2: Missing/null toolCall or empty toolCall.name must be denied fail-closed.
    local bad_json=""
    for bad_json in \
        "{\"conversationId\":\"c1\",\"transcriptPath\":\"${main_tf}\",\"cwd\":\"${repo}\"}" \
        "{\"conversationId\":\"c1\",\"transcriptPath\":\"${main_tf}\",\"cwd\":\"${repo}\",\"toolCall\":null}" \
        "{\"conversationId\":\"c1\",\"transcriptPath\":\"${main_tf}\",\"cwd\":\"${repo}\",\"toolCall\":{\"name\":\"\"}}"; do
        out="$(printf '%s\n' "${bad_json}" | bash "${hook_bin}")"
        [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: RED 2 missing/empty toolCall not denied: ${out}" >&2; return 1; }
    done

    # RED 3: Main edit_file on src/foo.v denied + audit entry written.
    rm -f "${repo}/.reviews/orchestrator_edit_audit.jsonl"
    out="$(jq -cn --arg cid "main-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg cwd "${repo}" --arg p "${repo}/src/foo.v" \
        '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"edit_file",args:{Path:$p}}}' \
        | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: RED 3 main edit_file src/foo.v: ${out}" >&2; return 1; }
    if [[ ! -s "${repo}/.reviews/orchestrator_edit_audit.jsonl" ]] || \
        ! jq -e '.conversation_id == "main-conv" and .tool == "edit_file" and .decision == "deny"' \
            "${repo}/.reviews/orchestrator_edit_audit.jsonl" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: RED 3 missing/invalid audit entry" >&2
        return 1
    fi

    # RED 4: Main write_file blocked on code, .agents/hooks.json, .agents/rules/x.md, .., trailing /, newline, empty cwd.
    local bad_p="" nl_path=""
    nl_path="$(printf '%s/src/foo.v\nbar.md' "${repo}")"
    for bad_p in "${repo}/scripts/x.sh" "${repo}/.agents/hooks.json" "${repo}/.agents/rules/x.md" \
        "${repo}/AGENTS.md" "${repo}/GEMINI.md" "${art_dir}/../repo/src/foo.v" "${repo}/docs/a.md/" "${nl_path}"; do
        out="$(jq -cn --arg cid "main-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg cwd "${repo}" --arg p "${bad_p}" \
            '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"write_file",args:{Path:$p}}}' \
            | bash "${hook_bin}")"
        [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: RED 4 bad path (${bad_p}) not denied: ${out}" >&2; return 1; }
    done
    out="$(jq -cn --arg cid "main-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg p "docs/notes.md" \
        '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:"",toolCall:{name:"write_file",args:{Path:$p}}}' \
        | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: RED 4b relative path with empty cwd not denied: ${out}" >&2; return 1; }

    # RED 5: Main run_command mutation bypasses all blocked.
    local py_cmd="" bad_cmd=""
    py_cmd="$(printf '%s3 -c "from pathlib import Path; Path(\x27src/foo.v\x27).write_text(\x27x\x27)"' "py""thon")"
    for bad_cmd in \
        "sed -i 's/1/2/' src/foo.v" \
        "sed -i'' 's/1/2/' src/foo.v" \
        "/usr/bin/sed -i.bak 's/1/2/' src/foo.v" \
        'echo bad > "src/foo.v"' \
        'echo bad >| src/foo.v' \
        'echo "`rm src/foo.v`"' \
        'cat x | tee src/foo.v' \
        'cp /tmp/x src/foo.v' \
        'mv /tmp/x scripts/x.sh' \
        'rm src/foo.v' \
        'git checkout -- src/foo.v' \
        'git apply fix.patch' \
        'cd src && echo x > foo.v' \
        'cd -P src && echo x > foo.v' \
        'pushd src && echo x > foo.v' \
        'cd src && echo x > /tmp/../foo.v' \
        'bash -c "sed -i '\''s/1/2/'\'' src/foo.v"' \
        'bash -c -- "sed -i '\''s/1/2/'\'' src/foo.v"' \
        'env -S "sed -i '\''s/1/2/'\'' src/foo.v"' \
        'gawk -i inplace '\''{sub(/1/,"2")}1'\'' src/foo.v' \
        'awk '\''BEGIN{print "x" > "src/foo.v"}'\''' \
        'find src -name "*.v" -delete' \
        'find src -name "*.v" -exec rm {} \;' \
        'curl -s https://example.org -o src/foo.v' \
        "${py_cmd}"; do
        out="$(jq -cn --arg cid "main-conv" --arg tf "${main_tf}" --arg art "${art_dir}" --arg cwd "${repo}" --arg cmd "${bad_cmd}" \
            '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"run_command",args:{CommandLine:$cmd}}}' \
            | bash "${hook_bin}")"
        [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: RED 5 run_command (${bad_cmd}) not denied: ${out}" >&2; return 1; }
    done

    # RED 6: Missing/unreadable transcriptPath fails closed.
    out="$(jq -cn --arg cid "unknown-conv" --arg tf "${tmp_dir}/nonexistent.jsonl" --arg art "${art_dir}" --arg cwd "${repo}" --arg p "${repo}/src/foo.v" \
        '{conversationId:$cid,transcriptPath:$tf,artifactDirectoryPath:$art,cwd:$cwd,toolCall:{name:"edit_file",args:{Path:$p}}}' \
        | bash "${hook_bin}")"
    [[ "$(jq -r '.decision // ""' <<< "${out}")" == "deny" ]] || { echo "SELF-TEST FAIL: RED 6 missing transcript not denied: ${out}" >&2; return 1; }

    # --- SABOTAGE RED GATE TESTS ---
    local sab_out="" sab_rc=0

    # RED 7a: Missing .agents/hooks.json (must fail specifically with orchestrator_readonly_gate:hook).
    local sab_missing="${tmp_dir}/sab_missing"
    cp -r "${repo}" "${sab_missing}"
    rm -f "${sab_missing}/.agents/hooks.json"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${sab_missing}" --brain-dir "${brain}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"orchestrator_readonly_gate:hook"* ]]; then
        echo "SELF-TEST FAIL: RED 7a missing hooks.json wrong failure: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 7b: enabled: false.
    local sab_disabled="${tmp_dir}/sab_disabled"
    cp -r "${repo}" "${sab_disabled}"
    jq '."orchestrator-readonly".enabled = false' "${repo}/.agents/hooks.json" > "${sab_disabled}/.agents/hooks.json"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${sab_disabled}" --brain-dir "${brain}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"orchestrator_readonly_gate:hook"* ]]; then
        echo "SELF-TEST FAIL: RED 7b disabled hooks.json wrong failure: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 7c: Sabotaged command pointing to /bin/true.
    local sab_true="${tmp_dir}/sab_true"
    cp -r "${repo}" "${sab_true}"
    jq '."orchestrator-readonly".PreToolUse[].hooks[].command = "/bin/true"' "${repo}/.agents/hooks.json" > "${sab_true}/.agents/hooks.json"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${sab_true}" --brain-dir "${brain}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"orchestrator_readonly_gate:hook"* ]]; then
        echo "SELF-TEST FAIL: RED 7c /bin/true hook sabotage not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 7d: Narrowed matcher dropping run_command.
    local sab_narrow="${tmp_dir}/sab_narrow"
    cp -r "${repo}" "${sab_narrow}"
    jq '."orchestrator-readonly".PreToolUse = [."orchestrator-readonly".PreToolUse[0]]' "${repo}/.agents/hooks.json" > "${sab_narrow}/.agents/hooks.json"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${sab_narrow}" --brain-dir "${brain}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"orchestrator_readonly_gate:hook"* ]]; then
        echo "SELF-TEST FAIL: RED 7d narrowed matcher not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 7e: String "false" for enabled must fail closed RED.
    local sab_strfalse="${tmp_dir}/sab_strfalse"
    cp -r "${repo}" "${sab_strfalse}"
    jq '."orchestrator-readonly".enabled = "false"' "${repo}/.agents/hooks.json" > "${sab_strfalse}/.agents/hooks.json"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${sab_strfalse}" --brain-dir "${brain}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"orchestrator_readonly_gate:hook"* ]]; then
        echo "SELF-TEST FAIL: RED 7e string enabled=\"false\" not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 7f: Symlinked hook script pointing to /bin/true must fail closed RED.
    local sab_symlink_hook="${tmp_dir}/sab_symlink_hook"
    cp -r "${repo}" "${sab_symlink_hook}"
    rm -f "${sab_symlink_hook}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    ln -s /bin/true "${sab_symlink_hook}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${sab_symlink_hook}" --brain-dir "${brain}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"orchestrator_readonly_gate:hook"* ]]; then
        echo "SELF-TEST FAIL: RED 7f symlinked hook script not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 8: Same-second millisecond ordering (subagent .100Z, main .900Z -> FAIL RED).
    local ms_main_bad="${tmp_dir}/ms_main_bad.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${ms900_iso}" > "${ms_main_bad}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${ms_main_bad}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --transcript "${sub_tf}" --transcript "${ms_main_bad}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"src/foo.v"* ]]; then
        echo "SELF-TEST FAIL: RED 8 same-second main .900Z after sub .100Z not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 9: Substring denial ('.../src/foo.v2') must NOT suppress main edit of '.../src/foo.v'.
    local substr_tf="${tmp_dir}/substr_deny.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${ms900_iso}" > "${substr_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${substr_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg c "ORCHESTRATOR-READONLY BLOCK: Main orchestrator may not edit non-markdown file '${repo}/src/foo.v2'." \
        '{step_index:2,source:"MODEL",type:"GENERIC",status:"ERROR",created_at:$ca,content:$c}' >> "${substr_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --transcript "${substr_tf}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"src/foo.v"* ]]; then
        echo "SELF-TEST FAIL: RED 9 substring denial falsely suppressed src/foo.v: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 10a/10b: Missing or invalid created_at in main transcript fails closed RED.
    local badts_tf="${tmp_dir}/badts_main.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${future_iso}" > "${badts_tf}"
    jq -cn --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:"not-a-timestamp",tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${badts_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --transcript "${badts_tf}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"src/foo.v"* ]]; then
        echo "SELF-TEST FAIL: RED 10a invalid created_at did not fail closed: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi
    local emptyts_tf="${tmp_dir}/emptyts_main.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${future_iso}" > "${emptyts_tf}"
    jq -cn --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${emptyts_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --transcript "${emptyts_tf}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"src/foo.v"* ]]; then
        echo "SELF-TEST FAIL: RED 10b missing created_at did not fail closed: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 11: Symlinked --repo + unnormalized transcript path (src/../src/foo.v) caught RED.
    local unnorm_tf="${tmp_dir}/unnorm_main.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${ms900_iso}" > "${unnorm_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo_link}/src/../src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${unnorm_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo_link}" --transcript "${unnorm_tf}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"src/foo.v"* ]]; then
        echo "SELF-TEST FAIL: RED 11 symlink repo / unnormalized path not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    # RED 12: Untracked file in new subdirectory (src/newdir/evil.v) caught via -uall.
    mkdir -p "${repo}/src/newdir"
    printf 'module newdir\n' > "${repo}/src/newdir/evil.v"
    local newdir_tf="${tmp_dir}/newdir_main.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${ms900_iso}" > "${newdir_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo}/src/newdir/evil.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"write_file",args:{Path:$p}}]}' >> "${newdir_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --transcript "${newdir_tf}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"src/newdir/evil.v"* ]]; then
        echo "SELF-TEST FAIL: RED 12 untracked subdir src/newdir/evil.v not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi
    rm -rf "${repo}/src/newdir"

    # RED 13a/13b: Dirty .agents/rules/x.md and AGENTS.md edited by main orchestrator caught RED (Layer 1/2 parity).
    printf '# Weakened rule\n' > "${repo}/.agents/rules/x.md"
    local agents_md_tf="${tmp_dir}/agents_md_main.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${ms900_iso}" > "${agents_md_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo}/.agents/rules/x.md" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${agents_md_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --transcript "${agents_md_tf}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *".agents/rules/x.md"* ]]; then
        echo "SELF-TEST FAIL: RED 13a .agents/rules/x.md main edit not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi
    git -C "${repo}" checkout -q -- .agents/rules/x.md

    printf '# Weakened agents\n' > "${repo}/AGENTS.md"
    local root_agents_tf="${tmp_dir}/root_agents_main.jsonl"
    printf '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"%s"}\n' "${ms900_iso}" > "${root_agents_tf}"
    jq -cn --arg ca "${ms900_iso}" --arg p "${repo}/AGENTS.md" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${root_agents_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --transcript "${root_agents_tf}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"AGENTS.md"* ]]; then
        echo "SELF-TEST FAIL: RED 13b AGENTS.md main edit not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi
    git -C "${repo}" checkout -q -- AGENTS.md

    # RED 14: Brain-dir scan catches main edit since HEAD (reports file + conv_id + timestamp).
    local later_iso=""
    later_iso="$(date -u -d "@$((now_ts + 20))" +"%Y-%m-%dT%H:%M:%SZ")"
    jq -cn --arg ca "${later_iso}" --arg p "${repo}/src/foo.v" \
        '{step_index:1,source:"MODEL",type:"PLANNER_RESPONSE",status:"DONE",created_at:$ca,tool_calls:[{name:"edit_file",args:{Path:$p}}]}' >> "${main_tf}"
    set +e; sab_out="$(bash "${gate_bin}" --repo "${repo}" --brain-dir "${brain}" 2>&1)"; sab_rc=$?; set -e
    if [[ "${sab_rc}" -eq 0 || "${sab_out}" != *"src/foo.v"* || "${sab_out}" != *"main-conv"* ]]; then
        echo "SELF-TEST FAIL: RED 14 brain-dir main edit not caught: rc=${sab_rc} out=${sab_out}" >&2; return 1
    fi

    echo "=== orchestrator_readonly_gate.sh --self-test ==="
    echo "  [PASS] Positive GREEN 1-3: hook allows subagent edits, main docs/*.md + artifacts, and read-only run_command (incl. quoted > / => / -> / tee)"
    echo "  [PASS] Positive GREEN 4-7: gate passes on subagent-only dirty repo, exact single-quoted denial, same-second ms ordering, and non-polluting external cwd"
    echo "  [PASS] Sabotage RED 1-2: hook denies NUL-byte JSON injection and missing/null/empty toolCall"
    echo "  [PASS] Sabotage RED 3-4: hook denies main code/.agents/rules/traversal/trailing-slash/newline/empty-cwd writes + writes audit JSONL"
    echo "  [PASS] Sabotage RED 5-6: hook denies sed -i'', /usr/bin/sed, >|, backticks, tee, cp/mv/rm, git checkout/apply, cd -P/pushd+/tmp/.., bash -c --, env -S, awk/find/curl, interp, missing transcript"
    echo "  [PASS] Sabotage RED 7a-7f: gate fails [orchestrator_readonly_gate:hook] on missing, disabled, string-false, /bin/true, symlinked hook, and narrowed hooks.json"
    echo "  [PASS] Sabotage RED 8-14: gate catches ms-ordering, substring-denial, invalid/missing created_at, symlink repo + unnormalized path, -uall newdir, .agents/rules/*.md & AGENTS.md, brain-dir main edit"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    st_rc=0
    run_self_test || st_rc=$?
    trap - ERR
    exit "${st_rc}"
fi

org_cache_hash=""
org_repo_abs=""
if [[ "${#EXPLICIT_TRANSCRIPTS[@]}" -eq 0 && -d "${REPO_ROOT}" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/impure_ffi_gate.sh" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
    # shellcheck source=../../lib/gate_helpers/impure_ffi_gate.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/impure_ffi_gate.sh"
    if declare -F gate_cache_try_hit >/dev/null 2>&1 && declare -F compliance_emit_transcript_fingerprint >/dev/null 2>&1; then
        org_repo_abs="$(cd "${REPO_ROOT}" && pwd -P)"
        org_head="$(git -C "${org_repo_abs}" rev-parse HEAD 2>/dev/null)" || org_head=""
        if [[ -n "${org_head}" ]]; then
            org_cache_hash="$(
                {
                    printf 'org_v3\nHEAD=%s\n' "${org_head}" || exit 1
                    git -C "${org_repo_abs}" status --porcelain=v1 -uall | LC_ALL=C sort || exit 1
                    for _of in \
                        ".agents/hooks.json" \
                        ".reviews/orchestrator_edit_audit.jsonl" \
                        "scripts/gates/release_integrity/orchestrator_readonly_hook.sh" \
                        "scripts/gates/release_integrity/orchestrator_readonly_gate.sh" \
                        "scripts/lib/gate_helpers/impure_ffi_gate.sh"; do
                        if [[ -L "${org_repo_abs}/${_of}" ]]; then
                            _oft="$(readlink "${org_repo_abs}/${_of}")" || exit 1
                            printf 'F:%s=L:%s\n' "${_of}" "${_oft}" || exit 1
                        elif [[ -f "${org_repo_abs}/${_of}" ]]; then
                            stat -c "F:${_of}=%F:%a:%s:%Y" "${org_repo_abs}/${_of}" || exit 1
                            sha256sum "${org_repo_abs}/${_of}" || exit 1
                        else
                            printf 'F:%s=ABSENT\n' "${_of}" || exit 1
                        fi
                    done
                    compliance_emit_transcript_fingerprint "${org_repo_abs}" "${BRAIN_DIR}" || exit 1
                } | sha256sum | awk '{print $1}'
            )" || org_cache_hash=""
            if [[ "${org_cache_hash}" =~ ^[0-9a-f]{64}$ ]] && gate_cache_try_hit "${org_repo_abs}" "orchestrator_readonly_gate" "${org_cache_hash}"; then
                trap - ERR
                exit 0
            fi
        fi
    fi
fi

gate_rc=0
if [[ "${org_cache_hash}" =~ ^[0-9a-f]{64}$ && -n "${org_repo_abs}" ]]; then
    org_out="$(mktemp "${TMPDIR:-/tmp}/es_org_out.XXXXXX")"
    GATE_TMP_PATHS+=("${org_out}")
    run_gate "${REPO_ROOT}" "${BRAIN_DIR}" "${EXPLICIT_TRANSCRIPTS[@]}" > "${org_out}" || gate_rc=$?
    cat "${org_out}"
    if [[ "${gate_rc}" -eq 0 && -s "${org_out}" ]]; then
        gate_cache_store "${org_repo_abs}" "orchestrator_readonly_gate" "${org_cache_hash}" "${org_out}"
    fi
else
    run_gate "${REPO_ROOT}" "${BRAIN_DIR}" "${EXPLICIT_TRANSCRIPTS[@]}" || gate_rc=$?
fi
trap - ERR
exit "${gate_rc}"
