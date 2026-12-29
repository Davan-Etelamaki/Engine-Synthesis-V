# zero_unwired_helpers.sh — Shared scanning, sorting, and V-type helpers for check_zero_unwired.sh.
# Sourced by scripts/check_zero_unwired.sh.
# Explicit rc handling for rg: 0=match, 1=no match (expected), >=2=fail closed.
set -o pipefail
rg_checked() {
    local rc=0
    rg "$@" || rc=$?
    if [[ "${rc}" -ge 2 ]]; then
        echo "FATAL: rg failed rc=${rc}: $*" >&2
        exit 2
    fi
}
# Pure Bash line filter supporting -Ev / -E pattern.
zw_filter_lines() {
    local inv=0 pattern="" line rc=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -Ev) inv=1; pattern="$2"; shift 2 ;;
            -E) pattern="$2"; shift 2 ;;
            -v) inv=1; shift ;;
            *) pattern="$1"; shift ;;
        esac
    done
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ $pattern ]]; then
            if (( inv )); then
                continue
            else
                printf '%s\n' "$line"
            fi
        elif (( inv )); then printf '%s\n' "$line"; fi
    done
    return 0
}
# Trim leading/trailing space and tab into _zw_trimmed.
zw_trim_blank() {
    local s="$1" lead trail
    lead="${s%%[![:blank:]]*}"; s="${s#"$lead"}"
    trail="${s##*[![:blank:]]}"; _zw_trimmed="${s%"$trail"}"
}
zw_count_char() { local t="${1//"$2"/}"; _zw_char_count=$(( ${#1} - ${#t} )); }
# Recursive regular-file collector; skip is a space-padded list of directory basenames.
zw_find_rec() {
    local dir="$1" maxd="$2" depth="$3" skip="$4"; shift 4
    local -a pats=("$@") ents=()
    local e b p
    shopt -s nullglob dotglob
    ents=("$dir"/*)
    for e in "${ents[@]}"; do
        if [[ -d "$e" ]]; then
            if [[ ! -L "$e" ]]; then
                b="${e##*/}"
                if [[ -n "$skip" && "$skip " == *"$b "* ]]; then continue; fi
                if [[ "$maxd" -lt 0 || $((depth + 1)) -lt "$maxd" ]]; then
                    zw_find_rec "$e" "$maxd" $((depth + 1)) "$skip" "${pats[@]}"
                fi
            fi
        elif [[ -f "$e" && ! -L "$e" ]]; then
            b="${e##*/}"
            for p in "${pats[@]}"; do
                if [[ "$b" == $p ]]; then
                    printf '%s\n' "$e"
                    break
                fi
            done
        fi
    done
}
zw_sort_array() {
    local -n _zw_sa="$1"
    local n=${#_zw_sa[@]} width i left mid right j k _zw_out
    [[ "$n" -gt 1 ]] || return 0
    local -a _zw_sb=()
    for ((i = 0; i < n; i++)); do _zw_sb[i]="${_zw_sa[i]}"; done
    for ((width = 1; width < n; width *= 2)); do
        for ((left = 0; left < n; left += 2 * width)); do
            mid=$((left + width)); (( mid > n )) && mid=$n
            right=$((left + 2 * width)); (( right > n )) && right=$n
            j=$left; k=$mid; _zw_out=$left
            while (( j < mid && k < right )); do
                if [[ "${_zw_sa[j]}" > "${_zw_sa[k]}" ]]; then
                    _zw_sb[_zw_out]="${_zw_sa[k]}"; k=$((k + 1))
                else
                    _zw_sb[_zw_out]="${_zw_sa[j]}"; j=$((j + 1))
                fi
                _zw_out=$((_zw_out + 1))
            done
            while (( j < mid )); do
                _zw_sb[_zw_out]="${_zw_sa[j]}"
                j=$((j + 1))
                _zw_out=$((_zw_out + 1))
            done
            while (( k < right )); do
                _zw_sb[_zw_out]="${_zw_sa[k]}"
                k=$((k + 1))
                _zw_out=$((_zw_out + 1))
            done
        done
        for ((i = 0; i < n; i++)); do _zw_sa[i]="${_zw_sb[i]}"; done
    done
}
zw_collect_sorted() {
    local d="$1" m="$2" s="$3"; shift 3
    local -a _a=(); local _l
    while IFS= read -r _l; do [[ -n "$_l" ]] && _a+=("$_l"); done < <(zw_find_rec "$d" "$m" 0 "$s" "$@")
    zw_sort_array _a
    ZW_FILES=("${_a[@]}")
}
zw_sort_unique_to_file() {
    local out="$1" line
    local -A _seen=(); local -a _a=()
    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ -n "$line" ]] || continue
        if [[ -z "${_seen[$line]+x}" ]]; then
            _seen["$line"]=1
            _a+=("$line")
        fi
    done
    zw_sort_array _a
    : > "$out"
    for line in "${_a[@]}"; do printf '%s\n' "$line" >> "$out"; done
}
zw_line_count() {
    local file="$1" line n=0
    while IFS= read -r line || [[ -n "$line" ]]; do
        n=$((n + 1))
    done < "$file"
    _zw_count="$n"
}
zw_file_re() {
    local file="$1" re="$2" line
    [[ -r "$file" ]] || return 2
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ $re ]]; then return 0; fi
    done < "$file"
    return 1
}
zw_file_span() {
    local file="$1" needle="$2" line
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" == *"$needle"* ]]; then
            return 0
        fi
    done < "$file"
    return 1
}
zw_file_line_prefix() {
    local file="$1" prefix="$2" line
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" == "$prefix"* ]]; then return 0; fi
    done < "$file"
    return 1
}
zw_print_indented_stripped() {
    local file="$1" strip="$2" line
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ -n "$strip" ]]; then line="${line//"$strip"/}"; fi
        printf '  %s\n' "$line"
    done < "$file"
}
check_empty_struct_dispatch() {
    local scan_dir="$1"
    (rg_checked -n --glob '*.v' --glob '!*_test.v' \
        '(dispatch_[a-zA-Z0-9_]+|ext_dispatch_[a-zA-Z0-9_]+|[a-zA-Z0-9_]+_step_dispatch)[[:space:]]*\([[:space:]]*[A-Z][a-zA-Z0-9_]*\{\}' \
        "${scan_dir}") | zw_filter_lines -Ev ':[0-9]+:[[:space:]]*//'
}
check_host_kv_write_only() {
    local scan_dir="$1"
    local puts gets
    puts="$( (rg_checked -n --glob '*.v' --glob '!*_test.v' --glob '!host_kv_stream.v' \
        'host_kv_pool\.put_page[[:space:]]*\(' "${scan_dir}") | zw_filter_lines -Ev ':[0-9]+:[[:space:]]*//' )"
    gets="$( (rg_checked -n --glob '*.v' --glob '!*_test.v' --glob '!host_kv_stream.v' \
        'host_kv_pool\.get_page(_tracked|_h2d_async)?[[:space:]]*\(' "${scan_dir}") | zw_filter_lines -Ev ':[0-9]+:[[:space:]]*//' )"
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
    local raw line rest file lno fn entry
    local -A seen=()
    local -a out=()
    raw="$(rg_checked -n --glob '*.v' --glob '!*_test.v' \
        '^pub fn \(mut (m Qwen4ExpModel|d DFlashDrafter)\) ((propose_|append_|capture_|forward_|verify_)[a-zA-Z0-9_]+)\b' \
        "${model_dir}")"
    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ -n "$line" ]] || continue
        if [[ "$line" =~ ^([^:]+):([0-9]+):(.*)$ ]]; then
            file="${BASH_REMATCH[1]}"; lno="${BASH_REMATCH[2]}"; rest="${BASH_REMATCH[3]}"
        else
            continue
        fi
        [[ "$rest" == "pub fn (mut d DFlashDrafter) verify_"* ]] && continue
        if [[ "$rest" =~ $ZW_RE_RECVN ]]; then rest="${rest:${#BASH_REMATCH[0]}}"; fi
        if [[ "$rest" =~ ^[a-zA-Z0-9_]+ ]]; then
            fn="${BASH_REMATCH[0]}"
            entry="${fn}"$'\t'"${file}:${lno}"
            if [[ -z "${seen[$entry]+x}" ]]; then
                seen["$entry"]=1
                out+=("$entry")
            fi
        fi
    done <<< "$raw"
    zw_sort_array out
    for entry in "${out[@]}"; do printf '%s\n' "$entry"; done
}
check_model_entrypoints_unwired() {
    local scan_src_dir="$1"
    local ep_file="$2"
    local fn loc raw line rest hits
    while IFS=$'\t' read -r fn loc; do
        [[ -n "${fn}" ]] || continue
        raw="$(rg_checked -n --glob '*.v' --glob '!*_test.v' "\b${fn}[[:space:]]*\(" "${scan_src_dir}")"
        hits=""
        while IFS= read -r line || [[ -n "$line" ]]; do
            [[ -n "$line" ]] || continue
            rest="$line"
            if [[ "$rest" =~ ^[^:]+:[0-9]+:(.*)$ ]]; then rest="${BASH_REMATCH[1]}"; fi
            if [[ "$rest" =~ ^[[:space:]]*// ]]; then continue; fi
            if [[ "$rest" =~ $ZW_RE_PUBFN ]]; then continue; fi
            if [[ "$rest" == *"//"* ]]; then rest="${rest%%"//"*}"; fi
            if [[ "$rest" =~ (^|[^a-zA-Z0-9_])${fn}[[:space:]]*\( ]]; then
                hits="$line"
                break
            fi
        done <<< "$raw"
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
    local rc=0
    if [[ -f "${qfwd}" ]]; then
        rc=0; zw_file_re "${qfwd}" 'm\.dflash_ready\(\)[[:space:]]*&&[[:space:]]*!batch\.staged_gdn' || rc=$?
        if [[ "${rc}" -ge 2 ]]; then echo "FATAL: cannot read ${qfwd}" >&2; exit 2; fi
        if [[ "${rc}" -eq 0 ]]; then
            echo "qwen4_forward.v: append_dflash2_context_kv gated by !batch.staged_gdn without batch.is_prefill"
        fi
    fi
    if [[ -f "${sched}" ]]; then
        rc=0; zw_file_re "${sched}" 'if cfg\.suffix_replay_enabled[[:space:]]*&&[[:space:]]*j\.bandit\.streak[[:space:]]*>=[[:space:]]*rcfg\.gate_rounds' || rc=$?
        if [[ "${rc}" -ge 2 ]]; then echo "FATAL: cannot read ${sched}" >&2; exit 2; fi
        if [[ "${rc}" -eq 0 ]]; then
            echo "scheduler.v: batch_suppress_spec wide replay deadlocked on j.bandit.streak >= rcfg.gate_rounds"
        fi
    fi
    if [[ -f "${rrun}" ]]; then
        rc=0; zw_file_re "${rrun}" 'stream_tool_deltas:[[:space:]]*true' || rc=$?
        if [[ "${rc}" -ge 2 ]]; then echo "FATAL: cannot read ${rrun}" >&2; exit 2; fi
        if [[ "${rc}" -ne 0 ]]; then
            echo "request_runner.v: stream_tool_deltas: true missing from StreamParser in streaming path"
        fi
    fi
    if [[ -f "${oresp}" ]]; then
        rc=0; zw_file_re "${oresp}" 'repair_tool_call' || rc=$?
        if [[ "${rc}" -ge 2 ]]; then echo "FATAL: cannot read ${oresp}" >&2; exit 2; fi
        local rc2=0
        zw_file_re "${oresp}" 'normalize_tool_args_json' || rc2=$?
        if [[ "${rc2}" -ge 2 ]]; then echo "FATAL: cannot read ${oresp}" >&2; exit 2; fi
        if [[ "${rc}" -ne 0 || "${rc2}" -ne 0 ]]; then
            echo "openai_responses.v: repair_tool_call or normalize_tool_args_json missing"
        fi
    fi
}
# --- Pure Bash port of the single-pass V source scanner (LC_ALL=C): strips // and /* */ comments, handles V backtick rune literals (`"`, `'`) before quotes, discards plain string literal contents, and preserves executable code inside ${...} string interpolation blocks ---
_zw_strip() {
    local raw="$1"; local out="" i=0 n=${#raw} ch nxt qch rem pre best pos qc qpush
    local bt='`' sq="'" dq='"' bs='\' dl='$' lb='{' rb='}'
    while (( i < n )); do
        rem="${raw:i}"; best=-1
        if (( in_block )); then
            if [[ "$rem" == *"*/"* ]]; then pre="${rem%%"*/"*}"; out+=" "; i=$((i + ${#pre} + 2)); in_block=0; else i=$n; fi
            continue
        fi
        if (( in_sq )) || (( in_dq )); then
            qc="$sq"; qpush="'"; if (( in_dq )); then qc="$dq"; qpush='"'; fi
            if [[ "$rem" == *"$bs"* ]]; then pre="${rem%%"$bs"*}"; best=${#pre}; fi
            if [[ "$rem" == *"$dl"* ]]; then pre="${rem%%"$dl"*}"; pos=${#pre}; if (( best < 0 || pos < best )); then best=$pos; fi; fi
            if [[ "$rem" == *"$qc"* ]]; then pre="${rem%%"$qc"*}"; pos=${#pre}; if (( best < 0 || pos < best )); then best=$pos; fi; fi
            if (( best < 0 )); then i=$n; continue; fi
            i=$((i + best)); ch="${raw:i:1}"
            if [[ "$ch" == "$bs" ]]; then i=$((i + 2)); continue; fi
            if [[ "$ch" == "$dl" ]] && (( i + 1 < n )) && [[ "${raw:i+1:1}" == "$lb" ]]; then
                interp_sp=$((interp_sp + 1)); interp_q[interp_sp]="$qpush"; interp_brace[interp_sp]=1
                if (( in_sq )); then in_sq=0; else in_dq=0; fi
                out+=" "; i=$((i + 2)); continue
            fi
            if [[ "$ch" == "$qc" ]]; then if (( in_sq )); then in_sq=0; else in_dq=0; fi; out+=" "; fi
            i=$((i + 1)); continue
        fi
        if [[ "$rem" == *"/"* ]]; then pre="${rem%%"/"*}"; best=${#pre}; fi
        if [[ "$rem" == *"$bt"* ]]; then pre="${rem%%"$bt"*}"; pos=${#pre}; if (( best < 0 || pos < best )); then best=$pos; fi; fi
        if [[ "$rem" == *"$sq"* ]]; then pre="${rem%%"$sq"*}"; pos=${#pre}; if (( best < 0 || pos < best )); then best=$pos; fi; fi
        if [[ "$rem" == *"$dq"* ]]; then pre="${rem%%"$dq"*}"; pos=${#pre}; if (( best < 0 || pos < best )); then best=$pos; fi; fi
        if (( interp_sp > 0 )); then
            if [[ "$rem" == *"$lb"* ]]; then pre="${rem%%"$lb"*}"; pos=${#pre}; if (( best < 0 || pos < best )); then best=$pos; fi; fi
            if [[ "$rem" == *"$rb"* ]]; then pre="${rem%%"$rb"*}"; pos=${#pre}; if (( best < 0 || pos < best )); then best=$pos; fi; fi
        fi
        if (( best < 0 )); then out+="$rem"; i=$n; continue; fi
        if (( best > 0 )); then out+="${rem:0:best}"; i=$((i + best)); fi
        ch="${raw:i:1}"; nxt=""; (( i + 1 < n )) && nxt="${raw:i+1:1}"
        if [[ "$ch" == "/" ]]; then
            if [[ "$nxt" == "/" ]]; then break; fi
            if [[ "$nxt" == "*" ]]; then in_block=1; out+=" "; i=$((i + 2)); continue; fi
            out+="/"; i=$((i + 1)); continue
        fi
        if [[ "$ch" == "$bt" ]]; then
            i=$((i + 1))
            if (( i < n )); then
                if [[ "${raw:i:1}" == "$bs" ]]; then i=$((i + 2)); fi
                while (( i < n )) && [[ "${raw:i:1}" != "$bt" ]]; do i=$((i + 1)); done
            fi
            if (( i < n )) && [[ "${raw:i:1}" == "$bt" ]]; then i=$((i + 1)); fi
            out+=" "; continue
        fi
        if [[ "$ch" == "$sq" ]]; then in_sq=1; i=$((i + 1)); continue; fi
        if [[ "$ch" == "$dq" ]]; then in_dq=1; i=$((i + 1)); continue; fi
        if (( interp_sp > 0 )) && [[ "$ch" == "$lb" ]]; then
            interp_brace[interp_sp]=$((interp_brace[interp_sp] + 1)); out+="$ch"; i=$((i + 1)); continue
        fi
        if (( interp_sp > 0 )) && [[ "$ch" == "$rb" ]]; then
            interp_brace[interp_sp]=$((interp_brace[interp_sp] - 1))
            if (( interp_brace[interp_sp] == 0 )); then
                qch="${interp_q[$interp_sp]}"; interp_sp=$((interp_sp - 1))
                if [[ "$qch" == "'" ]]; then in_sq=1; else in_dq=1; fi
                out+=" "; i=$((i + 1)); continue
            fi
            out+="$ch"; i=$((i + 1)); continue
        fi
        out+="$ch"; i=$((i + 1))
    done
    _zw_strip_out="$out"
}
_zw_extract_recv_type() {
    local s="$1" tok
    local -a toks=()
    while [[ "$s" == "("* ]]; do s="${s:1}"; done
    while [[ "$s" == *")" ]]; do s="${s%?}"; done
    zw_trim_blank "$s"; s="$_zw_trimmed"
    IFS=$' \t' read -r -a toks <<< "$s"
    if (( ${#toks[@]} >= 2 )); then
        tok="${toks[${#toks[@]}-1]}"
        while [[ "$tok" == "&"* || "$tok" == "*"* ]]; do tok="${tok:1}"; done
        tok="${tok##*.}"
        _zw_ret="$tok"
    else
        _zw_ret=""
    fi
}
_zw_record_typed_var() {
    local mod="$1" fn="$2" vname="$3" tname="$4"
    while [[ "$tname" == "&"* || "$tname" == "*"* ]]; do tname="${tname:1}"; done
    tname="${tname##*.}"
    if [[ -n "$vname" && "$tname" =~ ^[A-Z][A-Za-z0-9_]*$ ]]; then
        var_type["${mod}${sep}${fn}${sep}${vname}"]="$tname"
    fi
}
_zw_record_fn_ret() {
    local mod="$1" fname="$2" tail="$3"
    local i idx=-1 rt ws
    [[ "$tail" =~ \)[[:space:]]+ ]] || return 0
    if [[ "$tail" == *"{"* ]]; then tail="${tail%%"{"*}"; fi
    ws="${tail##*[![:space:]]}"; tail="${tail%"$ws"}"
    for ((i = ${#tail} - 1; i >= 0; i--)); do
        if [[ "${tail:i:1}" == ")" ]]; then idx=$i; break; fi
    done
    if (( idx < 0 )); then return 0; fi
    tail="${tail:idx+1}"
    while [[ "$tail" == " "* || "$tail" == $'\t'* || "$tail" == "!"* ]]; do tail="${tail:1}"; done
    while [[ "$tail" == *" " || "$tail" == *$'\t' ]]; do tail="${tail%?}"; done
    if [[ -z "$tail" || "$tail" == "("* || "$tail" == "[]"* ]]; then return 0; fi
    while [[ "$tail" == "&"* || "$tail" == "*"* || "$tail" == "?"* ]]; do tail="${tail:1}"; done
    rt="${tail%%[[:blank:]]*}"; rt="${rt##*.}"
    if [[ -n "$fname" && "$rt" =~ ^[A-Z][A-Za-z0-9_]*$ ]]; then
        fn_ret["${mod}${sep}${fname}"]="$rt"
    fi
}
_zw_resolve_chain_type() {
    local mod="$1" fn="$2" chain="$3" rdepth="$4"
    local -a parts=()
    local np pi cur_t fkey
    _zw_ret=""
    if (( rdepth > 6 )) || [[ -z "$chain" ]]; then return 0; fi
    IFS='.' read -r -a parts <<< "$chain"
    np=${#parts[@]}
    if (( np == 0 )); then return 0; fi
    _zw_resolve_var_type "$mod" "$fn" "${parts[0]}" $((rdepth + 1))
    cur_t="$_zw_ret"
    if [[ -z "$cur_t" ]]; then return 0; fi
    for ((pi = 1; pi < np; pi++)); do
        fkey="${cur_t}${sep}${parts[pi]}"
        if [[ -z "${struct_field_type[$fkey]+x}" ]]; then _zw_ret=""; return 0; fi
        cur_t="${struct_field_type[$fkey]}"
    done
    _zw_ret="$cur_t"
    return 0
}
_zw_resolve_var_type() {
    local mod="$1" fn="$2" vname="$3" rdepth="$4"
    local key call_rhs cmod cfn
    _zw_ret=""
    if (( rdepth > 6 )) || [[ -z "$vname" ]]; then return 0; fi
    key="${mod}${sep}${fn}${sep}${vname}"
    if [[ -n "${var_type[$key]+x}" ]]; then _zw_ret="${var_type[$key]}"; return 0; fi
    if [[ -n "${var_ret_call[$key]+x}" ]]; then
        call_rhs="${var_ret_call[$key]}"
        if [[ "$call_rhs" == *.* ]]; then
            cmod="${call_rhs%%.*}"; cfn="${call_rhs#*.}"
            if [[ -n "${fn_ret["${cmod}${sep}${cfn}"]+x}" ]]; then _zw_ret="${fn_ret["${cmod}${sep}${cfn}"]}"; return 0; fi
            if [[ -n "${import_alias["${mod}${sep}${cmod}"]+x}" ]]; then
                cmod="${import_alias["${mod}${sep}${cmod}"]}"
                if [[ -n "${fn_ret["${cmod}${sep}${cfn}"]+x}" ]]; then _zw_ret="${fn_ret["${cmod}${sep}${cfn}"]}"; return 0; fi
            fi
        else
            if [[ -n "${fn_ret["${mod}${sep}${call_rhs}"]+x}" ]]; then _zw_ret="${fn_ret["${mod}${sep}${call_rhs}"]}"; return 0; fi
        fi
    fi
    if [[ -n "${var_alias[$key]+x}" ]]; then
        _zw_resolve_chain_type "$mod" "$fn" "${var_alias[$key]}" $((rdepth + 1))
        return 0
    fi
    return 0
}
