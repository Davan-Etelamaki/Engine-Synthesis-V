# impure_ffi_gate.sh — Extracted impure FFI/asm gate and selftests
# sourced by scripts/lib/gate_helpers/compliance_scorecard_scan.sh.
set -o pipefail

run_impure_ffi_gate() {
    local target_repo="$1"
    local src_dir="${target_repo}/src"
    if [[ ! -d "${src_dir}" ]]; then
        echo "impure_ffi_gate: FAIL (missing ${src_dir})" >&2
        return 1
    fi
    local v_bin=""
    if [[ -n "${V:-}" ]]; then
        if [[ "${V}" != */* ]]; then
            if ! v_bin="$(command -v "${V}" 2>/dev/null)" || [[ -z "${v_bin}" || ! -f "${v_bin}" || ! -x "${v_bin}" ]]; then
                echo "impure_ffi_gate: FAIL (v compiler not found: ${V})" >&2
                return 1
            fi
        elif [[ -x "${V}" ]]; then
            v_bin="${V}"
        fi
    fi
    if [[ -z "${v_bin}" ]]; then
        if command -v v >/dev/null 2>&1; then
            v_bin="$(command -v v)"
        elif [[ -x "${HOME}/.local/bin/v" ]]; then
            v_bin="${HOME}/.local/bin/v"
        else
            echo "impure_ffi_gate: FAIL (v compiler not found)" >&2
            return 1
        fi
    fi
    if [[ "${v_bin}" != */* || ! -f "${v_bin}" || ! -x "${v_bin}" ]]; then
        echo "impure_ffi_gate: FAIL (v compiler not executable: ${v_bin})" >&2
        return 1
    fi
    local list_tmp="" out_tmp="" ur_rc=0 fcount=0
    list_tmp="$(mktemp)"
    out_tmp="$(mktemp)"
    find "${src_dir}" -type f -name '*.v' \
        ! -name '*_test.v' \
        ! -path "${src_dir}/cuda/*.c.v" \
        ! -path "${src_dir}/sys/*.c.v" \
        -print0 | LC_ALL=C sort -z > "${list_tmp}"
    fcount="$(tr -cd '\0' < "${list_tmp}" | wc -c)"
    if [[ "${fcount}" -eq 0 ]]; then
        rm -f "${list_tmp}" "${out_tmp}"
        echo "impure_ffi_gate: PASS (0 plain non-test .v files outside src/cuda/*.c.v and src/sys/*.c.v)"
        return 0
    fi
    local imp_cache_hash="" imp_fn_dig="" v_real="" v_dir="" v_dig="" v_ver="" ur_tool_dig="none" _ur_sha=""
    if [[ "${SELF_TEST:-0}" -eq 0 && "${target_repo}" == "${DEFAULT_REPO_ROOT:-}" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        if imp_fn_dig="$(declare -f run_impure_ffi_gate | sha256sum)"; then
            imp_fn_dig="${imp_fn_dig%% *}"
        else
            imp_fn_dig=""
        fi
        if ! v_real="$(readlink -f "${v_bin}" 2>/dev/null)" || [[ -z "${v_real}" ]]; then
            v_real="${v_bin}"
        fi
        if v_dig="$(sha256sum "${v_real}")"; then
            v_dig="${v_dig%% *}"
        else
            v_dig=""
        fi
        v_dir="$(dirname "${v_real}")"
        if [[ -x "${v_dir}/cmd/tools/vunsafe-report" ]]; then
            if _ur_sha="$(sha256sum "${v_dir}/cmd/tools/vunsafe-report")"; then
                ur_tool_dig="${_ur_sha%% *}"
            else
                v_dig=""
            fi
        fi
        if [[ -f "${v_dir}/cmd/tools/vunsafe-report.v" ]]; then
            if _ur_sha="$(sha256sum "${v_dir}/cmd/tools/vunsafe-report.v")"; then
                ur_tool_dig="${ur_tool_dig}:${_ur_sha%% *}"
            else
                v_dig=""
            fi
        fi
        if [[ -n "${imp_fn_dig}" && -n "${v_dig}" ]]; then
            if ! v_ver="$("${v_bin}" version 2>/dev/null | head -n 1)"; then
                v_ver=""
            fi
        fi
        if [[ -n "${imp_fn_dig}" && -n "${v_dig}" && -n "${v_ver}" ]]; then
            if imp_cache_hash="$(gate_cache_hash_nul_stdin "${target_repo}" "impure_ffi_gate:${imp_fn_dig}:${v_real}:${v_dig}:${ur_tool_dig}:${v_ver}" < "${list_tmp}")"; then
                if [[ -n "${imp_cache_hash}" ]] && gate_cache_try_hit "${target_repo}" "impure_ffi_gate" "${imp_cache_hash}"; then
                    rm -f "${list_tmp}" "${out_tmp}"
                    return 0
                fi
            else
                imp_cache_hash=""
            fi
        fi
    fi
    set +e
    xargs -0 -r -n 128 "${v_bin}" unsafe-report -d ffi,asm < "${list_tmp}" > "${out_tmp}" 2>&1
    ur_rc=$?
    set -e
    if [[ "${ur_rc}" -ne 0 ]]; then
        echo "impure_ffi_gate: FAIL (v unsafe-report -d ffi,asm rc=${ur_rc}, scanned=${fcount})" >&2
        tail -n 30 "${out_tmp}" >&2
        rm -f "${list_tmp}" "${out_tmp}"
        return 1
    fi
    # v unsafe-report counts C. call sites, not bare extern `fn C.*` declarations;
    # reject bare declarations outside src/{cuda,sys}/*.c.v fail-closed as well.
    local decl_hits="" decl_rc=0
    set +e
    decl_hits="$(xargs -0 -r sh -c '
        grep -HnE "^[[:space:]]*(pub[[:space:]]+)?fn[[:space:]]+C\.[A-Za-z_]" "$@"
        rc=$?
        if [ "$rc" -le 1 ]; then exit 0; fi
        exit 2
    ' _ < "${list_tmp}" 2>&1)"
    decl_rc=$?
    set -e
    if [[ "${decl_rc}" -ne 0 ]]; then
        echo "impure_ffi_gate: FAIL (grep error rc=${decl_rc} scanning for fn C. declarations)" >&2
        printf '%s\n' "${decl_hits}" >&2
        rm -f "${list_tmp}" "${out_tmp}"
        return 1
    fi
    if [[ -n "${decl_hits}" ]]; then
        echo "impure_ffi_gate: FAIL (extern fn C. declaration outside src/cuda/*.c.v and src/sys/*.c.v):" >&2
        awk 'NR <= 30 { print }' <<< "${decl_hits}" >&2
        rm -f "${list_tmp}" "${out_tmp}"
        return 1
    fi
    printf 'impure_ffi_gate: PASS (scanned=%s, ffi=0, asm=0 outside src/cuda/*.c.v and src/sys/*.c.v)\n' "${fcount}" > "${out_tmp}"
    cat "${out_tmp}"
    if [[ -n "${imp_cache_hash}" ]]; then
        gate_cache_store "${target_repo}" "impure_ffi_gate" "${imp_cache_hash}" "${out_tmp}"
    fi
    rm -f "${list_tmp}" "${out_tmp}"
    return 0
}

run_zero_compiler_warnings_selftest() {
    local tmp_dir="$1"
    local zw_fix="${tmp_dir}/zw_fix"
    mkdir -p "${zw_fix}/src" "${zw_fix}/bin"
    printf 'module main\n' > "${zw_fix}/src/ok.v"
    cat > "${zw_fix}/bin/mock_v_ok" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    cat > "${zw_fix}/bin/mock_v_warn" <<'EOF'
#!/usr/bin/env bash
echo "src/ok.v:1:1: warning: unused variable 'x'" >&2
exit 0
EOF
    cat > "${zw_fix}/bin/mock_v_notice" <<'EOF'
#!/usr/bin/env bash
echo "src/ok.v:1:1: notice: deprecated syntax" >&2
exit 0
EOF
    chmod +x "${zw_fix}/bin/mock_v_ok" "${zw_fix}/bin/mock_v_warn" "${zw_fix}/bin/mock_v_notice"
    if ! V="${zw_fix}/bin/mock_v_ok" run_zero_compiler_warnings_gate "${zw_fix}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: zero_compiler_warnings_gate positive control failed" >&2
        return 1
    fi
    if V="${zw_fix}/bin/mock_v_warn" run_zero_compiler_warnings_gate "${zw_fix}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: zero_compiler_warnings_gate did not fail RED on warning:" >&2
        return 1
    fi
    if V="${zw_fix}/bin/mock_v_notice" run_zero_compiler_warnings_gate "${zw_fix}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: zero_compiler_warnings_gate did not fail RED on notice:" >&2
        return 1
    fi
    return 0
}

run_impure_ffi_selftest() {
    local tmp_dir="$1"
    local imp_ok="${tmp_dir}/imp_ok" imp_ffi="${tmp_dir}/imp_ffi" imp_asm="${tmp_dir}/imp_asm"
    mkdir -p "${imp_ok}/src/ops" "${imp_ok}/src/cuda" "${imp_ok}/src/sys"
    printf 'module ops\npub fn pure_add(a int, b int) int { return a + b }\n' > "${imp_ok}/src/ops/pure.v"
    printf 'module cuda\nfn C.es_ok()\npub fn call_ok() { C.es_ok() }\n' > "${imp_ok}/src/cuda/hal.c.v"
    printf 'module sys\nfn C.open(p &char, f int) int\n' > "${imp_ok}/src/sys/io.c.v"
    if ! run_impure_ffi_gate "${imp_ok}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: impure_ffi_gate rejected clean plain .v + src/{cuda,sys}/*.c.v fixture" >&2
        return 1
    fi
    cp -r "${imp_ok}" "${imp_ffi}"
    printf 'module ops\nfn C.malloc(n int) voidptr\n' > "${imp_ffi}/src/ops/leak.v"
    if run_impure_ffi_gate "${imp_ffi}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: impure_ffi_gate did not fail RED on C. FFI in plain src/ops/leak.v" >&2
        return 1
    fi
    cp -r "${imp_ok}" "${imp_asm}"
    printf 'module ops\npub fn bad_asm() { asm amd64 { nop } }\n' > "${imp_asm}/src/ops/asm_leak.v"
    if run_impure_ffi_gate "${imp_asm}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: impure_ffi_gate did not fail RED on asm in plain src/ops/asm_leak.v" >&2
        return 1
    fi
    return 0
}

compliance_top_cache_check_jsonl_live() {
    local target_repo="$1"
    local log_path="${ESV_PROCESS_BENCH_LOG:-${target_repo}/build/process_benchmarks.jsonl}"
    local peg_script="${target_repo}/scripts/gates/release_integrity/process_efficiency_gate.sh"
    [[ -f "${peg_script}" ]] || return 1
    local peg_rc=0
    bash "${peg_script}" --repo "${target_repo}" --log "${log_path}" --fail-on-over-budget >/dev/null 2>&1 || peg_rc=$?
    [[ "${peg_rc}" -eq 0 ]]
}

_compliance_scan_transcript_set() {
    local repo_real="$1" repo_abs="$2" tag="$3" head_ms="$4" line_pat_file="${5:-}"
    shift 5
    local -a tfs=("$@")
    if (( ${#tfs[@]} == 0 )); then
        return 0
    fi
    local _jq_tmp="" _rg_rc=0 _jq_rc=0
    _jq_tmp="$(mktemp "${TMPDIR:-/tmp}/es_cc_trjq.XXXXXX")" || return 1
    local _jq_prog='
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
      def has_ctrl($p):
        ($p | contains("\t") or contains("\r") or contains("\n") or contains("\u0000") or contains("\u001f"));
      def is_rel_or_in_repo($p):
        ($p | length) == 0 or
        has_ctrl($p) or
        (($p | startswith("/")) | not) or
        ($p == $repo) or ($p | startswith($repo + "/")) or
        ($p == $repo_raw) or ($p | startswith($repo_raw + "/")) or
        ($p | test("(^|/)\\.\\.($|/)"));
      select(length > 0) |
      ((index(":{")) // (index(":"))) as $c |
      if $c == null then "KEEP\t\t*\tRAW:" + (. | tojson)
      else
        .[0:$c] as $tf | .[($c + 1):] as $line |
        ($line | try fromjson catch null) as $obj |
        if ($obj | type) != "object" then
          "KEEP\t\($tf)\t*\tRAW:" + ($line | tojson)
        else
          ((($obj.content // "") | type) == "string" and (($obj.content // "") | contains("ORCHESTRATOR-READONLY BLOCK:"))) as $is_blk |
          (if ($obj.tool_calls | type) == "array" then
            [ $obj.tool_calls | to_entries[]
              | select(.value.name == "edit_file" or .value.name == "write_file" or .value.name == "replace_file_content" or .value.name == "multi_replace_file_content")
              | {i: .key, n: .value.name, p: ((.value.args.Path // .value.args.TargetFile // .value.args.path // "") | unq)}
            ]
          else [] end) as $tcs |
          (($obj.created_at // "") | to_epoch_ms) as $ep_ms |
          if ($is_blk | not) and ($tcs | length) == 0 then empty
          elif ($is_blk | not) and $ep_ms >= 0 and $ep_ms < $hms then empty
          elif ($is_blk | not) and $ep_ms < 0 and $tag == "sub" then empty
          else
            ({si: ($obj.step_index // -1), ca: ($obj.created_at // ""), st: ($obj.status // ""), blk: (if $is_blk then ($obj.content // "") else "" end), tc: $tcs} | tojson) as $meta |
            if $is_blk and ($tcs | length) == 0 then
              "KEEP\t\($tf)\t\t\($meta)"
            elif $is_blk or any($tcs[]; is_rel_or_in_repo(.p)) then
              (if any($tcs[]; has_ctrl(.p)) then "*" else ([$tcs[].p] | join("\u001f")) end) as $pf |
              "KEEP\t\($tf)\t\($pf)\t\($meta)"
            else
              "EXT\t\($tf)\t\([$tcs[].p] | join("\u001f"))\t\($meta)"
            end
          end
        end
      end
    '
    local _prev_e=0
    local -a _ps=()
    [[ $- == *e* ]] && _prev_e=1
    set +e
    if command -v rg >/dev/null 2>&1; then
        if [[ -n "${line_pat_file}" && -s "${line_pat_file}" ]]; then
            rg --no-ignore -a -N --with-filename -e '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"|ORCHESTRATOR-READONLY BLOCK:' "${tfs[@]}" \
                | rg --no-ignore -a -N -F -f "${line_pat_file}" \
                | jq -R -r --arg repo "${repo_real}" --arg repo_raw "${repo_abs}" --arg tag "${tag}" --argjson hms "${head_ms}" "${_jq_prog}" > "${_jq_tmp}"
            _ps=("${PIPESTATUS[@]}")
            _rg_rc="${_ps[0]:-2}"
            local _rg2_rc="${_ps[1]:-2}"
            _jq_rc="${_ps[2]:-1}"
            if (( _rg2_rc >= 2 )); then _rg_rc=2; fi
        else
            rg --no-ignore -a -N --with-filename -e '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"|ORCHESTRATOR-READONLY BLOCK:' "${tfs[@]}" \
                | jq -R -r --arg repo "${repo_real}" --arg repo_raw "${repo_abs}" --arg tag "${tag}" --argjson hms "${head_ms}" "${_jq_prog}" > "${_jq_tmp}"
            _ps=("${PIPESTATUS[@]}")
            _rg_rc="${_ps[0]:-2}"
            _jq_rc="${_ps[1]:-1}"
        fi
    else
        if [[ -n "${line_pat_file}" && -s "${line_pat_file}" ]]; then
            grep -a -H -E '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"|ORCHESTRATOR-READONLY BLOCK:' "${tfs[@]}" \
                | grep -a -F -f "${line_pat_file}" \
                | jq -R -r --arg repo "${repo_real}" --arg repo_raw "${repo_abs}" --arg tag "${tag}" --argjson hms "${head_ms}" "${_jq_prog}" > "${_jq_tmp}"
            _ps=("${PIPESTATUS[@]}")
            _rg_rc="${_ps[0]:-2}"
            local _rg2_rc="${_ps[1]:-2}"
            _jq_rc="${_ps[2]:-1}"
            if (( _rg2_rc >= 2 )); then _rg_rc=2; fi
        else
            grep -a -H -E '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"|ORCHESTRATOR-READONLY BLOCK:' "${tfs[@]}" \
                | jq -R -r --arg repo "${repo_real}" --arg repo_raw "${repo_abs}" --arg tag "${tag}" --argjson hms "${head_ms}" "${_jq_prog}" > "${_jq_tmp}"
            _ps=("${PIPESTATUS[@]}")
            _rg_rc="${_ps[0]:-2}"
            _jq_rc="${_ps[1]:-1}"
        fi
    fi
    (( _prev_e )) && set -e
    if (( _rg_rc >= 2 || _jq_rc != 0 )); then
        rm -f "${_jq_tmp}"
        return 1
    fi
    if [[ ! -s "${_jq_tmp}" ]]; then
        rm -f "${_jq_tmp}"
        return 0
    fi
    local -A _ext_path_in_repo=()
    local -A _ext_path_canon=()
    local -a _ext_records=()
    local -a _ext_unique_paths=()
    local _row="" _kind="" _rest="" _tf_k="" _pfield="" _ln="" _ep="" _bn=""
    while IFS= read -r _row; do
        [[ -n "${_row}" ]] || continue
        _kind="${_row%%$'\t'*}"
        _rest="${_row#*$'\t'}"
        if [[ "${_kind}" == "KEEP" ]]; then
            _tf_k="${_rest%%$'\t'*}"
            _rest="${_rest#*$'\t'}"
            _pfield="${_rest%%$'\t'*}"
            _ln="${_rest#*$'\t'}"
            [[ -n "${_tf_k}" ]] && _TR_REL_TFS_MAP["${_tf_k}"]=1
            _TR_KEPT_LINES+=("${tag}:${_tf_k}:${_ln}")
            if [[ "${tag}" == "main" && -n "${_pfield}" ]]; then
                if [[ "${_pfield}" == "*" ]]; then
                    _TR_SUB_FULL_SCAN=1
                else
                    local _old_ifs="${IFS}"
                    local -a _kp_arr=()
                    IFS=$'\x1f' read -r -a _kp_arr <<< "${_pfield}"
                    IFS="${_old_ifs}"
                    for _ep in "${_kp_arr[@]}"; do
                        local _ep_full="${_ep}"
                        if [[ -n "${_ep}" && "${_ep}" != /* ]]; then
                            _ep_full="${repo_real}/${_ep}"
                        fi
                        if [[ -z "${_ep}" || "${_ep}" == *".."* || -L "${_ep_full}" ]]; then
                            _TR_SUB_FULL_SCAN=1
                        else
                            _bn="${_ep##*/}"
                            if [[ "${_bn}" =~ ^[A-Za-z0-9._-]+$ ]]; then
                                _TR_MAIN_BASENAMES["${_bn}"]=1
                            else
                                _TR_SUB_FULL_SCAN=1
                            fi
                        fi
                    done
                fi
            fi
        elif [[ "${_kind}" == "EXT" ]]; then
            _tf_k="${_rest%%$'\t'*}"
            _rest="${_rest#*$'\t'}"
            _pfield="${_rest%%$'\t'*}"
            _ln="${_rest#*$'\t'}"
            _ext_records+=("${_tf_k}"$'\t'"${_pfield}"$'\t'"${_ln}")
            local _old_ifs="${IFS}"
            local -a _ep_arr=()
            IFS=$'\x1f' read -r -a _ep_arr <<< "${_pfield}"
            IFS="${_old_ifs}"
            for _ep in "${_ep_arr[@]}"; do
                [[ -n "${_ep}" ]] || continue
                if [[ -z "${_ext_path_in_repo["${_ep}"]+x}" ]]; then
                    _ext_path_in_repo["${_ep}"]=0
                    _ext_unique_paths+=("${_ep}")
                fi
            done
        fi
    done < "${_jq_tmp}"
    rm -f "${_jq_tmp}"
    if (( ${#_ext_unique_paths[@]} > 0 )); then
        local _rp_out="" _rp_i=0 _rp_line=""
        _rp_out="$(printf '%s\0' "${_ext_unique_paths[@]}" | xargs -0 realpath -m --)" || return 1
        while IFS= read -r _rp_line; do
            if (( _rp_i >= ${#_ext_unique_paths[@]} )); then return 1; fi
            _ep="${_ext_unique_paths[${_rp_i}]}"
            if [[ "${_rp_line}" == "${repo_real}" || "${_rp_line}" == "${repo_real}/"* ]]; then
                _ext_path_in_repo["${_ep}"]=1
                _ext_path_canon["${_ep}"]="${_rp_line}"
            fi
            _rp_i=$((_rp_i + 1))
        done <<< "${_rp_out}"
        if (( _rp_i != ${#_ext_unique_paths[@]} )); then return 1; fi
        local _erec="" _keep_ext=0 _cp=""
        for _erec in "${_ext_records[@]}"; do
            _tf_k="${_erec%%$'\t'*}"
            _rest="${_erec#*$'\t'}"
            _pfield="${_rest%%$'\t'*}"
            _ln="${_rest#*$'\t'}"
            _keep_ext=0
            local _old_ifs="${IFS}"
            local -a _ep_arr=()
            IFS=$'\x1f' read -r -a _ep_arr <<< "${_pfield}"
            IFS="${_old_ifs}"
            for _ep in "${_ep_arr[@]}"; do
                if [[ "${_ext_path_in_repo["${_ep}"]:-0}" -eq 1 ]]; then
                    _keep_ext=1
                    if [[ "${tag}" == "main" ]]; then
                        _cp="${_ext_path_canon["${_ep}"]:-}"
                        _bn="${_cp##*/}"
                        if [[ "${_bn}" =~ ^[A-Za-z0-9._-]+$ ]]; then
                            _TR_MAIN_BASENAMES["${_bn}"]=1
                        else
                            _TR_SUB_FULL_SCAN=1
                        fi
                    fi
                fi
            done
            if [[ "${_keep_ext}" -eq 1 ]]; then
                [[ -n "${_tf_k}" ]] && _TR_REL_TFS_MAP["${_tf_k}"]=1
                _TR_KEPT_LINES+=("${tag}:${_tf_k}:${_ln}")
            fi
        done
    fi
    return 0
}

compliance_emit_transcript_fingerprint() {
    local repo_abs="$1" brain_dir="$2"
    local repo_real=""
    repo_real="$(cd "${repo_abs}" && pwd -P)" || return 1
    printf 'BRAIN_DIR=%s\n' "${brain_dir}"
    if [[ ! -d "${brain_dir}" ]]; then
        printf 'TR_CNT=0\n'
        return 0
    fi
    local head_ts=0
    head_ts="$(git -C "${repo_real}" log -1 --format=%ct)" || return 1
    [[ "${head_ts}" =~ ^[0-9]+$ ]] || return 1
    local _prev_ng=0
    shopt -q nullglob && _prev_ng=1
    shopt -s nullglob
    local -a _all_tfs=("${brain_dir}"/*/.system_generated/logs/transcript.jsonl)
    (( _prev_ng )) || shopt -u nullglob
    if (( ${#_all_tfs[@]} == 0 )); then
        printf 'TR_CNT=0\n'
        return 0
    fi
    local -a _rec_tfs=()
    local stat_out="" stat_rc=0 mtime="" tf=""
    stat_out="$(printf '%s\0' "${_all_tfs[@]}" | xargs -0 stat -c $'%Y\t%n' 2>/dev/null)" || stat_rc=$?
    if [[ "${stat_rc}" -eq 0 ]]; then
        while IFS=$'\t' read -r mtime tf; do
            if [[ "${mtime}" =~ ^[0-9]+$ && "${mtime}" -ge "${head_ts}" && -f "${tf}" ]]; then
                _rec_tfs+=("${tf}")
            fi
        done <<< "${stat_out}"
    else
        local s_rc=0
        for tf in "${_all_tfs[@]}"; do
            [[ -e "${tf}" ]] || continue
            s_rc=0
            mtime="$(stat -c %Y "${tf}" 2>/dev/null)" || s_rc=$?
            if [[ "${s_rc}" -ne 0 || ! "${mtime}" =~ ^[0-9]+$ ]]; then
                return 1
            fi
            if (( mtime >= head_ts )); then
                _rec_tfs+=("${tf}")
            fi
        done
    fi
    if (( ${#_rec_tfs[@]} == 0 )); then
        printf 'TR_CNT=0\n'
        return 0
    fi
    mapfile -t _rec_tfs < <(printf '%s\n' "${_rec_tfs[@]}" | LC_ALL=C sort) || return 1
    if ! command -v jq >/dev/null 2>&1; then
        local _rg_out="" _rg_rc=0
        if command -v rg >/dev/null 2>&1; then
            _rg_out="$(rg --no-ignore -a -N --with-filename -e '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"|ORCHESTRATOR-READONLY BLOCK:' "${_rec_tfs[@]}")" || _rg_rc=$?
        else
            _rg_out="$(grep -a -H -E '"(edit_file|write_file|replace_file_content|multi_replace_file_content)"|ORCHESTRATOR-READONLY BLOCK:' "${_rec_tfs[@]}")" || _rg_rc=$?
        fi
        [[ "${_rg_rc}" -lt 2 ]] || return 1
        printf 'TR_CNT=%d\n' "${#_rec_tfs[@]}"
        local _tf_h="" _fl=""
        for _tf_h in "${_rec_tfs[@]}"; do
            _fl=""
            if ! IFS= read -r _fl < "${_tf_h}"; then
                [[ -z "${_fl}" && -s "${_tf_h}" ]] && return 1
            fi
            printf 'TR0:%s:%s\n' "${_tf_h}" "${_fl}"
        done
        printf '%s\n' "${_rg_out}" | LC_ALL=C sort | sha256sum || return 1
        return 0
    fi
    # Step 1: Classify line-1 headers mirroring orchestrator_readonly_gate.sh.
    # orchestrator_readonly_gate.sh ONLY scans subagent transcripts when at least one
    # main orchestrator transcript edited a repo file; skipping subagent bodies when
    # main/unknown transcripts have 0 repo edits avoids parsing multi-MB subagent logs
    # while remaining 100% sound (any unknown/unparseable header is kept fail-closed).
    local _hdr_tmp="" _tf_h="" _fl=""
    _hdr_tmp="$(mktemp "${TMPDIR:-/tmp}/es_cc_trhdr.XXXXXX")" || return 1
    local -A _first_line_map=()
    for _tf_h in "${_rec_tfs[@]}"; do
        _fl=""
        if ! IFS= read -r _fl < "${_tf_h}"; then
            if [[ -z "${_fl}" && -s "${_tf_h}" ]]; then
                rm -f "${_hdr_tmp}"
                return 1
            fi
        fi
        _first_line_map["${_tf_h}"]="${_fl}"
        printf '%s\t%s\n' "${_tf_h}" "${_fl}" >> "${_hdr_tmp}"
    done
    local _cls_out="" _cls_rc=0
    _cls_out="$(jq -R -r '
      (index("\t")) as $i |
      if $i == null then "unk\t" + .
      else
        .[0:$i] as $tf | (.[($i + 1):] | try fromjson catch null) as $obj |
        if ($obj | type) == "object" and $obj.step_index == 0 and $obj.source == "SYSTEM" and $obj.type == "SYSTEM_MESSAGE" then
          "sub\t\($tf)"
        elif ($obj | type) == "object" and $obj.step_index == 0 and $obj.source == "USER_EXPLICIT" and $obj.type == "USER_INPUT" then
          "main\t\($tf)"
        else
          "unk\t\($tf)"
        end
      end
    ' "${_hdr_tmp}")" || _cls_rc=$?
    rm -f "${_hdr_tmp}"
    if [[ "${_cls_rc}" -ne 0 ]]; then
        return 1
    fi
    local -a _main_tfs=() _sub_tfs=()
    local _crow="" _crole="" _ctf=""
    while IFS= read -r _crow; do
        [[ -n "${_crow}" ]] || continue
        _crole="${_crow%%$'\t'*}"
        _ctf="${_crow#*$'\t'}"
        [[ -n "${_ctf}" ]] || continue
        if [[ "${_crole}" == "sub" ]]; then
            _sub_tfs+=("${_ctf}")
        else
            _main_tfs+=("${_ctf}")
        fi
    done <<< "${_cls_out}"
    local -A _TR_REL_TFS_MAP=()
    local -A _TR_MAIN_BASENAMES=()
    local -a _TR_KEPT_LINES=()
    local _TR_SUB_FULL_SCAN=0
    local head_ms=$((head_ts * 1000))
    if (( ${#_main_tfs[@]} > 0 )); then
        _compliance_scan_transcript_set "${repo_real}" "${repo_abs}" "main" "${head_ms}" "" "${_main_tfs[@]}" || return 1
    fi
    # Mirror orchestrator_readonly_gate.sh:502-538: only scan subagent transcripts that
    # could override a post-HEAD main edit (pre-filtered by edited basenames; fail-closed
    # full subagent scan if any main path was unparseable/relative/unsafe).
    if (( ${#_sub_tfs[@]} > 0 )) && (( _TR_SUB_FULL_SCAN == 1 || ${#_TR_MAIN_BASENAMES[@]} > 0 )); then
        local -a _subs_to_scan=()
        local _pat_tmp=""
        if (( _TR_SUB_FULL_SCAN == 1 )); then
            _subs_to_scan=("${_sub_tfs[@]}")
        else
            _pat_tmp="$(mktemp "${TMPDIR:-/tmp}/es_cc_trpat.XXXXXX")" || return 1
            printf '%s\n' "${!_TR_MAIN_BASENAMES[@]}" > "${_pat_tmp}"
            if (( ${#_sub_tfs[@]} <= 5 )); then
                _subs_to_scan=("${_sub_tfs[@]}")
            else
                local _ms_out="" _ms_rc=0 _mtf=""
                if command -v rg >/dev/null 2>&1; then
                    _ms_out="$(rg --no-ignore -a -l -F -f "${_pat_tmp}" -- "${_sub_tfs[@]}")" || _ms_rc=$?
                else
                    _ms_out="$(grep -a -l -F -f "${_pat_tmp}" -- "${_sub_tfs[@]}")" || _ms_rc=$?
                fi
                if (( _ms_rc >= 2 )); then
                    rm -f "${_pat_tmp}"
                    return 1
                fi
                while IFS= read -r _mtf; do
                    [[ -n "${_mtf}" ]] && _subs_to_scan+=("${_mtf}")
                done <<< "${_ms_out}"
            fi
        fi
        local _sub_scan_rc=0
        if (( ${#_subs_to_scan[@]} > 0 )); then
            _compliance_scan_transcript_set "${repo_real}" "${repo_abs}" "sub" "${head_ms}" "${_pat_tmp}" "${_subs_to_scan[@]}" || _sub_scan_rc=$?
        fi
        [[ -n "${_pat_tmp}" ]] && rm -f "${_pat_tmp}"
        if (( _sub_scan_rc != 0 )); then
            return 1
        fi
    fi
    if (( ${#_TR_KEPT_LINES[@]} == 0 )); then
        printf 'TR_CNT=0\n'
        return 0
    fi
    local -a _rel_tfs=()
    if (( ${#_TR_REL_TFS_MAP[@]} > 0 )); then
        mapfile -t _rel_tfs < <(printf '%s\n' "${!_TR_REL_TFS_MAP[@]}" | LC_ALL=C sort) || return 1
    fi
    printf 'TR_CNT=%d\n' "${#_rel_tfs[@]}"
    for _tf_h in "${_rel_tfs[@]}"; do
        printf 'TR0:%s:%s\n' "${_tf_h}" "${_first_line_map["${_tf_h}"]:-}"
    done
    printf '%s\n' "${_TR_KEPT_LINES[@]}" | LC_ALL=C sort | sha256sum || return 1
}

compliance_top_cache_compute_hash() {
    local target_repo="$1"
    command -v git >/dev/null 2>&1 || return 1
    command -v sha256sum >/dev/null 2>&1 || return 1
    local head_sha=""
    head_sha="$(git -C "${target_repo}" rev-parse HEAD)" || return 1
    [[ -n "${head_sha}" ]] || return 1

    local v_bin="" v_ver="unknown" v_real="" v_dig="ABSENT" _d=""
    if [[ -n "${V:-}" && -x "${V}" ]]; then
        v_bin="${V}"
    elif command -v v >/dev/null 2>&1; then
        v_bin="$(command -v v)"
    elif [[ -x "${HOME}/.local/bin/v" ]]; then
        v_bin="${HOME}/.local/bin/v"
    fi
    if [[ -n "${v_bin}" ]]; then
        v_ver="$("${v_bin}" version | head -n 1)" || return 1
        v_real="$(readlink -f "${v_bin}")" || return 1
        if [[ -f "${v_real}" ]]; then
            _d="$(sha256sum "${v_real}")" || return 1
            v_dig="${_d%% *}"
        fi
    fi

    local objd_bin="" objd_real="" objd_dig="ABSENT"
    if objd_bin="$(command -v objdump 2>/dev/null)"; then
        objd_real="$(readlink -f "${objd_bin}")" || return 1
        if [[ -f "${objd_real}" ]]; then
            _d="$(sha256sum "${objd_real}")" || return 1
            objd_dig="${objd_real}:${_d%% *}"
        fi
    fi

    local brain_dir="${ANTIGRAVITY_BRAIN_DIR:-${HOME}/.gemini/antigravity/brain}"
    local status_nul_file=""
    status_nul_file="$(mktemp "${TMPDIR:-/tmp}/es_cc_stat.XXXXXX")" || return 1
    if ! git -C "${target_repo}" status --porcelain=v1 -uall -z > "${status_nul_file}"; then
        rm -f "${status_nul_file}"
        return 1
    fi
    local entry="" xy="" rel="" _old_rel=""
    local -a dirty_files=() dirty_links=()
    while IFS= read -r -d '' entry; do
        [[ "${#entry}" -ge 4 ]] || continue
        xy="${entry:0:2}"
        rel="${entry:3}"
        if [[ "${xy:0:1}" == "R" || "${xy:0:1}" == "C" || "${xy:1:1}" == "R" || "${xy:1:1}" == "C" ]]; then
            IFS= read -r -d '' _old_rel || _old_rel=""
        fi
        case "${rel}" in
            .v3cache/*|.reviews/*|build/*|bin/*|.git/*) continue ;;
        esac
        if [[ -L "${target_repo}/${rel}" ]]; then
            dirty_links+=("${rel}")
        fi
        if [[ -f "${target_repo}/${rel}" ]]; then
            dirty_files+=("${rel}")
        fi
    done < "${status_nul_file}"
    rm -f "${status_nul_file}"

    local hash_out=""
    hash_out="$(
        {
            printf 'cc_top_v2\nHEAD=%s\nv=%s:%s\nobjdump=%s\nPATH=%s\nBENCH_LOG=%s\n' \
                "${head_sha}" "${v_ver}" "${v_dig}" "${objd_dig}" "${PATH:-}" "${ESV_PROCESS_BENCH_LOG:-}" || exit 1
            git -C "${target_repo}" status --porcelain=v1 -uall | LC_ALL=C sort || exit 1
            if (( ${#dirty_links[@]} > 0 )); then
                local dl="" _dl_t=""
                for dl in "${dirty_links[@]}"; do
                    _dl_t="$(readlink "${target_repo}/${dl}")" || exit 1
                    printf 'LINK:%s->%s\n' "${dl}" "${_dl_t}" || exit 1
                done | LC_ALL=C sort || exit 1
            fi
            if (( ${#dirty_files[@]} > 0 )); then
                (
                    cd "${target_repo}" && printf '%s\0' "${dirty_files[@]}" | LC_ALL=C sort -zu | xargs -0 -r sha256sum
                ) || exit 1
            fi
            local mf="" mf_abs="" mf_stat="" bin_sub="bin"
            for mf in \
                ".agents/hooks.json" \
                ".reviews/orchestrator_edit_audit.jsonl" \
                "scripts/gates/release_integrity/orchestrator_readonly_hook.sh" \
                "scripts/gates/release_integrity/orchestrator_readonly_gate.sh" \
                "scripts/gates/release_integrity/single_compile_hook.sh" \
                "scripts/gates/release_integrity/single_compile_budget_gate.sh" \
                "scripts/gates/data/perf_baseline.json" \
                "scripts/lib/gate_helpers/impure_ffi_gate.sh" \
                "${bin_sub}/engine-synthesis" \
                "build/bin/es_test_runner"; do
                mf_abs="${target_repo}/${mf}"
                if [[ -L "${mf_abs}" ]]; then
                    local _mf_t=""
                    _mf_t="$(readlink "${mf_abs}")" || exit 1
                    printf 'META:%s=L:%s\n' "${mf}" "${_mf_t}" || exit 1
                elif [[ -f "${mf_abs}" ]]; then
                    mf_stat="$(stat -c '%F:%a:%s:%Y' "${mf_abs}")" || exit 1
                    _d="$(sha256sum "${mf_abs}")" || exit 1
                    printf 'META:%s=%s:%s\n' "${mf}" "${mf_stat}" "${_d%% *}" || exit 1
                else
                    printf 'META:%s=ABSENT\n' "${mf}" || exit 1
                fi
            done
            local _gem_abs="${GEMINI_MD_PATH:-${HOME}/.gemini/config/GEMINI.md}"
            if [[ -L "${_gem_abs}" ]]; then
                local _gem_t=""
                _gem_t="$(readlink "${_gem_abs}")" || exit 1
                printf 'META:GEMINI_MD=L:%s\n' "${_gem_t}" || exit 1
            elif [[ -f "${_gem_abs}" ]]; then
                mf_stat="$(stat -c '%F:%a:%s:%Y' "${_gem_abs}")" || exit 1
                _d="$(sha256sum "${_gem_abs}")" || exit 1
                printf 'META:GEMINI_MD=%s:%s\n' "${mf_stat}" "${_d%% *}" || exit 1
            else
                printf 'META:GEMINI_MD=ABSENT\n' || exit 1
            fi
            if [[ -d "${target_repo}/build/lib" ]]; then
                find "${target_repo}/build/lib" -maxdepth 2 -type f -name 'libes_kernels.so' -print0 \
                    | LC_ALL=C sort -z | xargs -0 -r sha256sum || exit 1
            fi
            compliance_emit_transcript_fingerprint "${target_repo}" "${brain_dir}" || exit 1
        } | sha256sum | awk '{print $1}'
    )" || return 1
    [[ "${hash_out}" =~ ^[0-9a-f]{64}$ ]] || return 1
    printf '%s\n' "${hash_out}"
}

compliance_emit_err_file() {
    local src="$1" cap="${2:-}"
    [[ -s "${src}" ]] || return 0
    cat "${src}" >&2
    if [[ -n "${cap}" ]]; then
        cat "${src}" >> "${cap}"
    fi
}

compliance_top_cache_store() {
    local target_repo="$1" hash_val="$2" cap_file="$3" err_file="${4:-}"
    [[ -n "${hash_val}" && -s "${cap_file}" ]] || return 0
    local sym_cov_file="${target_repo}/.v3cache/latest_compliance_symbol_cov.out"
    [[ -s "${sym_cov_file}" ]] || return 0
    gate_cache_store "${target_repo}" "compliance_top_symcov" "${hash_val}" "${sym_cov_file}" || return 0
    if [[ -n "${err_file}" && -f "${err_file}" ]]; then
        gate_cache_store "${target_repo}" "compliance_top_stderr" "${hash_val}" "${err_file}" || return 0
    fi
    gate_cache_store "${target_repo}" "compliance_top" "${hash_val}" "${cap_file}" || return 0
}

compliance_top_cache_try_replay() {
    local target_repo="$1" hash_val="$2"
    [[ -n "${hash_val}" ]] || return 1
    local sym_cov_file="${target_repo}/.v3cache/latest_compliance_symbol_cov.out"
    local sym_tmp="${sym_cov_file}.replay.tmp.$$"
    mkdir -p "${target_repo}/.v3cache" || return 1
    if ! gate_cache_try_copy "${target_repo}" "compliance_top_symcov" "${hash_val}" "${sym_tmp}"; then
        rm -f "${sym_tmp}"
        return 1
    fi
    if [[ ! -s "${sym_tmp}" ]]; then
        rm -f "${sym_tmp}"
        return 1
    fi
    if ! compliance_top_cache_check_jsonl_live "${target_repo}"; then
        rm -f "${sym_tmp}"
        return 1
    fi
    local replay_out="" replay_err=""
    replay_out="$(mktemp "${TMPDIR:-/tmp}/es_cc_rep.XXXXXX")" || { rm -f "${sym_tmp}"; return 1; }
    replay_err="$(mktemp "${TMPDIR:-/tmp}/es_cc_err.XXXXXX")" || { rm -f "${sym_tmp}" "${replay_out}"; return 1; }
    if ! gate_cache_try_copy "${target_repo}" "compliance_top" "${hash_val}" "${replay_out}"; then
        rm -f "${sym_tmp}" "${replay_out}" "${replay_err}"
        return 1
    fi
    if ! gate_cache_try_copy "${target_repo}" "compliance_top_stderr" "${hash_val}" "${replay_err}"; then
        rm -f "${sym_tmp}" "${replay_out}" "${replay_err}"
        return 1
    fi
    mv -Tf "${sym_tmp}" "${sym_cov_file}" || { rm -f "${sym_tmp}" "${replay_out}" "${replay_err}"; return 1; }
    cat "${replay_out}"
    if [[ -s "${replay_err}" ]]; then
        cat "${replay_err}" >&2
    fi
    rm -f "${replay_out}" "${replay_err}"
    local elapsed_ms=$(( $(_pb_now_ms) - _PB_START_MS ))
    (( elapsed_ms < 0 )) && elapsed_ms=0
    echo "[compliance_top:cached] replayed verified strict scorecard (${elapsed_ms}ms; live process_efficiency_gate=PASS; no synthetic benchmark row appended)"
    echo "VERDICT: GREEN (contracts + sibling gates + strict scorecard passed)"
    return 0
}

compliance_restore_cap_if_active() {
    if [[ "${CC_CAP_ACTIVE:-0}" -eq 1 ]]; then
        CC_CAP_ACTIVE=0
        exec 1>&3 3>&- 2>/dev/null || :
        if [[ -n "${CC_CAP_FILE:-}" && -f "${CC_CAP_FILE}" ]]; then
            cat "${CC_CAP_FILE}"
        fi
    fi
}

compliance_refresh_sc_budget() {
    local base_j="$1" active_j="$2"
    [[ -n "${ESV_FV_WORK_TMP:-}" ]] || return 1
    local hard_sc=6 cap_sc="" floor_sc="${base_j}" av_sc=""
    hard_sc="$(ESV_MAX_TOTAL_JOBS="" esv_max_cpu_jobs)"
    if (( hard_sc > 6 )); then hard_sc=6; fi
    cap_sc="${ESV_FV_MAX_TOTAL:-${hard_sc}}"
    [[ "${cap_sc}" =~ ^[1-9][0-9]*$ ]] || cap_sc="${hard_sc}"
    if (( cap_sc > hard_sc )); then cap_sc="${hard_sc}"; fi
    if (( active_j > floor_sc )); then floor_sc="${active_j}"; fi
    av_sc="$(esv_claim_lane_slots "${ESV_FV_WORK_TMP}" "${ESV_FV_LANE_PID:-0}" "${floor_sc}" "${cap_sc}" "${cap_sc}")"
    [[ "${av_sc}" =~ ^[1-9][0-9]*$ ]] || return 1
    printf '%d\n' "${av_sc}"
}
