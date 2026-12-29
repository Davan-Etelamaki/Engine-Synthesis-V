#!/usr/bin/env bash
# Scope: Pure-bash strict JSON parser and performance-baseline helpers
# for scripts/gates/release_integrity/process_efficiency_gate.sh (sourced library).
# ---------------------------------------------------------------------------
# Gate-performance baseline (native pure-Bash implementation, no external text
# utilities or scripting interpreters).  Descriptor schema version 1.
#
# Every metric value is converted to fixed-point integer milli-milliseconds
# (x1000) and every relative_pct to fixed-point micro-percent (x1000000), so
# comparisons use exact integer arithmetic:
#   regression iff latest > baseline*(1 + relative_pct/100) AND
#                  (latest - baseline) > absolute_floor_ms
# Baselines are the median of the last <=window (max 20) GREEN/ok samples that
# precede the latest GREEN/ok sample; at least min_baseline_samples (>=3)
# baseline samples are mandatory.
# ---------------------------------------------------------------------------

set -o pipefail
declare -gA _PJ_VAL=() _PJ_KIND=() _PJ_KEYS=()
declare -g _PJ_S="" _PJ_N=0 _PJ_I=0 _PJ_STR="" _PJ_NUM=""
declare -gA _PEG_PROC_METRICS=() _PEG_REL=() _PEG_ABS=() _PEG_BASE=() _PEG_REL_RAW=() _PEG_ABS_RAW=() _PEG_OPT_PROC=()
declare -ga _PEG_PROCS=()
declare -g _PEG_MIN_SAMPLES=0 _PEG_WINDOW=20 _PEG_FIXED=0 _PEG_MEDIAN=0
declare -gA _PEG_SAMPLE=() _PEG_SAMPLE_N=() _PEG_RING=() _PEG_RING_N=() _PEG_MISSING_LATEST=()
declare -gA _PEG_NEW_BASE=()
declare -g _PEG_TOTAL_VIOLATIONS=0
declare -g _PEG_STAGES="" _PEG_STAGE_STATUS="" _PEG_STAGE_MS=""
declare -g _PEG_MS="" _PEG_PCT=""

_peg_fail() {
    printf 'FAIL [process-efficiency:baseline] %s\n' "$1" >&2
    return 1
}

# --- minimal strict JSON parser (descriptor only; log rows use field regexes) ---
_pj_skip_ws() {
    local c
    while (( _PJ_I < _PJ_N )); do
        c="${_PJ_S:${_PJ_I}:1}"
        case "${c}" in
            ' '|$'\t'|$'\n'|$'\r') _PJ_I=$(( _PJ_I + 1 )) ;;
            *) break ;;
        esac
    done
}

_pj_parse_string() {
    local c hex
    if [[ "${_PJ_S:${_PJ_I}:1}" != '"' ]]; then return 1; fi
    _PJ_I=$(( _PJ_I + 1 ))
    _PJ_STR=""
    while (( _PJ_I < _PJ_N )); do
        c="${_PJ_S:${_PJ_I}:1}"
        if [[ "${c}" == '"' ]]; then
            _PJ_I=$(( _PJ_I + 1 ))
            return 0
        fi
        if [[ "${c}" == $'\n' || "${c}" == $'\r' || "${c}" == $'\t' ]]; then
            return 1
        fi
        if [[ "${c}" == '\' ]]; then
            _PJ_I=$(( _PJ_I + 1 ))
            (( _PJ_I < _PJ_N )) || return 1
            c="${_PJ_S:${_PJ_I}:1}"
            case "${c}" in
                '"') _PJ_STR+='"' ;;
                '\') _PJ_STR+='\' ;;
                '/') _PJ_STR+='/' ;;
                b) _PJ_STR+=$'\b' ;;
                f) _PJ_STR+=$'\f' ;;
                n) _PJ_STR+=$'\n' ;;
                r) _PJ_STR+=$'\r' ;;
                t) _PJ_STR+=$'\t' ;;
                u)
                    (( _PJ_I + 4 < _PJ_N )) || return 1
                    hex="${_PJ_S:$(( _PJ_I + 1 )):4}"
                    [[ "${hex}" =~ ^[0-9a-fA-F]{4}$ ]] || return 1
                    printf -v c "\\u${hex}"
                    _PJ_STR+="${c}"
                    _PJ_I=$(( _PJ_I + 4 ))
                    ;;
                *) return 1 ;;
            esac
            _PJ_I=$(( _PJ_I + 1 ))
        else
            _PJ_STR+="${c}"
            _PJ_I=$(( _PJ_I + 1 ))
        fi
    done
    return 1
}

_pj_parse_number() {
    local rest="${_PJ_S:${_PJ_I}}"
    local re='^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?'
    [[ "${rest}" =~ ${re} ]] || return 1
    local m="${BASH_REMATCH[0]}"
    _PJ_I=$(( _PJ_I + ${#m} ))
    _PJ_NUM="${m}"
    return 0
}

_pj_parse_array() {
    local path="$1" idx=0 child
    _PJ_KIND["${path}"]="a"
    _PJ_I=$(( _PJ_I + 1 ))
    _pj_skip_ws
    if [[ "${_PJ_S:${_PJ_I}:1}" == ']' ]]; then
        _PJ_I=$(( _PJ_I + 1 ))
        return 0
    fi
    while :; do
        _pj_skip_ws
        child="${path}/${idx}"
        _pj_parse_value "${child}" || return 1
        idx=$(( idx + 1 ))
        _pj_skip_ws
        case "${_PJ_S:${_PJ_I}:1}" in
            ',') _PJ_I=$(( _PJ_I + 1 )) ;;
            ']') _PJ_I=$(( _PJ_I + 1 )); return 0 ;;
            *) return 1 ;;
        esac
    done
}

_pj_parse_object() {
    local path="$1" key child
    _PJ_KIND["${path}"]="o"
    _PJ_I=$(( _PJ_I + 1 ))
    _pj_skip_ws
    if [[ "${_PJ_S:${_PJ_I}:1}" == '}' ]]; then
        _PJ_I=$(( _PJ_I + 1 ))
        return 0
    fi
    while :; do
        _pj_skip_ws
        [[ "${_PJ_S:${_PJ_I}:1}" == '"' ]] || return 1
        _pj_parse_string || return 1
        key="${_PJ_STR}"
        [[ "${key}" != *"/"* ]] || return 1
        _pj_skip_ws
        [[ "${_PJ_S:${_PJ_I}:1}" == ':' ]] || return 1
        _PJ_I=$(( _PJ_I + 1 ))
        if [[ "${path}" == "/" ]]; then
            child="/${key}"
        else
            child="${path}/${key}"
        fi
        [[ -z "${_PJ_KIND[${child}]+x}" ]] || return 1
        _PJ_KEYS["${path}"]+="${key}"$'\n'
        _pj_parse_value "${child}" || return 1
        _pj_skip_ws
        case "${_PJ_S:${_PJ_I}:1}" in
            ',') _PJ_I=$(( _PJ_I + 1 )) ;;
            '}') _PJ_I=$(( _PJ_I + 1 )); return 0 ;;
            *) return 1 ;;
        esac
    done
}

_pj_parse_value() {
    local path="$1" c
    _pj_skip_ws
    (( _PJ_I < _PJ_N )) || return 1
    c="${_PJ_S:${_PJ_I}:1}"
    case "${c}" in
        '{') _pj_parse_object "${path}" || return 1 ;;
        '[') _pj_parse_array "${path}" || return 1 ;;
        '"')
            _pj_parse_string || return 1
            _PJ_KIND["${path}"]="s"
            _PJ_VAL["${path}"]="${_PJ_STR}"
            ;;
        't')
            [[ "${_PJ_S:${_PJ_I}:4}" == "true" ]] || return 1
            _PJ_I=$(( _PJ_I + 4 ))
            _PJ_KIND["${path}"]="b"
            _PJ_VAL["${path}"]="true"
            ;;
        'f')
            [[ "${_PJ_S:${_PJ_I}:5}" == "false" ]] || return 1
            _PJ_I=$(( _PJ_I + 5 ))
            _PJ_KIND["${path}"]="b"
            _PJ_VAL["${path}"]="false"
            ;;
        'n')
            [[ "${_PJ_S:${_PJ_I}:4}" == "null" ]] || return 1
            _PJ_I=$(( _PJ_I + 4 ))
            _PJ_KIND["${path}"]="z"
            _PJ_VAL["${path}"]=""
            ;;
        *)
            if [[ "${c}" != '-' && "${c}" != [0-9] ]]; then return 1; fi
            _pj_parse_number || return 1
            _PJ_KIND["${path}"]="n"
            _PJ_VAL["${path}"]="${_PJ_NUM}"
            ;;
    esac
    return 0
}

_peg_parse_json_file() {
    local file="$1" content
    [[ -f "${file}" && -r "${file}" ]] || return 1
    content="$(<"${file}")"
    _PJ_VAL=()
    _PJ_KIND=()
    _PJ_KEYS=()
    _PJ_S="${content}"
    _PJ_N="${#content}"
    _PJ_I=0
    _pj_parse_value "/" || return 1
    _pj_skip_ws
    (( _PJ_I == _PJ_N )) || return 1
    return 0
}

_peg_to_fixed() {
    local v="$1" digits="$2"
    [[ "${v}" =~ ^-?(0|[1-9][0-9]*)(\.[0-9]+)?$ ]] || return 1
    local sign="" int="" frac="" p=1 i
    if [[ "${v}" == -* ]]; then
        sign="-"
        v="${v#-}"
    fi
    if [[ "${v}" == *.* ]]; then
        int="${v%%.*}"
        frac="${v#*.}"
    else
        int="${v}"
    fi
    while (( ${#frac} < digits )); do frac+="0"; done
    frac="${frac:0:${digits}}"
    for (( i = 0; i < digits; i++ )); do p=$(( p * 10 )); done
    local out=$(( int * p ))
    if [[ -n "${frac}" ]]; then out=$(( out + 10#${frac} )); fi
    if [[ "${sign}" == "-" ]]; then out=$(( -out )); fi
    _PEG_FIXED="${out}"
    return 0
}

_peg_fmt_ms() {
    local v="$1" sign=""
    if (( v < 0 )); then
        sign="-"
        v=$(( -v ))
    fi
    local whole=$(( v / 1000 )) frac=$(( v % 1000 ))
    if (( frac == 0 )); then
        printf -v _PEG_MS '%s%d' "${sign}" "${whole}"
    else
        local f=""
        printf -v f '%03d' "${frac}"
        while [[ "${f}" == *0 && ${#f} -gt 1 ]]; do f="${f%0}"; done
        printf -v _PEG_MS '%s%d.%s' "${sign}" "${whole}" "${f}"
    fi
}

_peg_pct_str() {
    local delta="$1" base="$2" sign="+"
    if (( base <= 0 )); then
        _PEG_PCT="n/a"
        return 0
    fi
    local v=$(( delta * 1000 / base ))
    if (( v < 0 )); then
        sign="-"
        v=$(( -v ))
    fi
    printf -v _PEG_PCT '%s%d.%d%%' "${sign}" "$(( v / 10 ))" "$(( v % 10 ))"
}

_peg_median() {
    local n=$#
    (( n > 0 )) || return 1
    local -a a=("$@")
    local i j key
    for (( i = 1; i < n; i++ )); do
        key="${a[i]}"
        j=$(( i - 1 ))
        while (( j >= 0 )) && (( a[j] > key )); do
            a[j + 1]="${a[j]}"
            j=$(( j - 1 ))
        done
        a[j + 1]="${key}"
    done
    if (( n % 2 == 1 )); then
        _PEG_MEDIAN="${a[n / 2]}"
    else
        _PEG_MEDIAN=$(( (a[n / 2 - 1] + a[n / 2]) / 2 ))
    fi
    return 0
}

_peg_load_baseline() {
    local file="$1" p proc mpath cpath metric proc_list metric_list p_list
    _PJ_VAL=()
    _PJ_KIND=()
    _PJ_KEYS=()
    _PEG_PROCS=()
    _PEG_PROC_METRICS=()
    _PEG_REL=()
    _PEG_ABS=()
    _PEG_BASE=()
    _PEG_REL_RAW=()
    _PEG_ABS_RAW=()
    _PEG_OPT_PROC=()
    _PEG_MIN_SAMPLES=0
    _PEG_WINDOW=20
    _peg_parse_json_file "${file}" || { _peg_fail "malformed JSON: ${file}"; return 1; }

    local k_schema="/schema" k_version="/schema_version" k_min="/min_baseline_samples" k_window="/window" k_procs="/processes"
    if [[ "${_PJ_KIND[${k_schema}]-}" != "s" || "${_PJ_VAL[${k_schema}]-}" != "esv-process-efficiency-baseline" ]]; then
        _peg_fail "schema must be esv-process-efficiency-baseline"
        return 1
    fi
    if [[ "${_PJ_KIND[${k_version}]-}" != "n" || "${_PJ_VAL[${k_version}]-}" != "1" ]]; then
        _peg_fail "unsupported schema_version (expected 1)"
        return 1
    fi
    if [[ "${_PJ_KIND[${k_min}]-}" != "n" || ! "${_PJ_VAL[${k_min}]-}" =~ ^[0-9]+$ ]]; then
        _peg_fail "min_baseline_samples must be an integer"
        return 1
    fi
    _PEG_MIN_SAMPLES=$(( 10#${_PJ_VAL[${k_min}]} ))
    if (( _PEG_MIN_SAMPLES < 3 || _PEG_MIN_SAMPLES > 20 )); then
        _peg_fail "min_baseline_samples must be 3..20"
        return 1
    fi
    _PEG_WINDOW=20
    if [[ -n "${_PJ_KIND[${k_window}]+x}" ]]; then
        if [[ "${_PJ_KIND[${k_window}]}" != "n" || ! "${_PJ_VAL[${k_window}]}" =~ ^[0-9]+$ ]]; then
            _peg_fail "window must be an integer"
            return 1
        fi
        _PEG_WINDOW=$(( 10#${_PJ_VAL[${k_window}]} ))
        if (( _PEG_WINDOW < _PEG_MIN_SAMPLES || _PEG_WINDOW > 20 )); then
            _peg_fail "window must be between min_baseline_samples and 20"
            return 1
        fi
    fi
    if [[ "${_PJ_KIND[${k_procs}]-}" != "o" ]]; then
        _peg_fail "processes must be an object"
        return 1
    fi

    local -A allowed=()
    allowed["/"]=1
    allowed["/schema"]=1
    allowed["/schema_version"]=1
    allowed["/min_baseline_samples"]=1
    allowed["/processes"]=1
    if [[ -n "${_PJ_KIND[${k_window}]+x}" ]]; then allowed["/window"]=1; fi

    proc_list="${_PJ_KEYS[${k_procs}]-}"
    while IFS= read -r proc; do
        [[ -n "${proc}" ]] || continue
        [[ "${proc}" =~ ^[A-Za-z0-9_-]+$ ]] || { _peg_fail "invalid process name: ${proc}"; return 1; }
        p="/processes/${proc}"
        if [[ "${_PJ_KIND[${p}]-}" != "o" ]]; then
            _peg_fail "process ${proc} must be an object"
            return 1
        fi
        _PEG_PROCS+=("${proc}")
        _PEG_OPT_PROC["${proc}"]=1
        allowed["${p}"]=1
        mpath="${p}/metrics"
        if [[ "${_PJ_KIND[${mpath}]-}" != "o" ]]; then
            _peg_fail "process ${proc} metrics must be an object"
            return 1
        fi
        allowed["${mpath}"]=1
        metric_list="${_PJ_KEYS[${mpath}]-}"
        local mcount=0
        while IFS= read -r metric; do
            [[ -n "${metric}" ]] || continue
            [[ "${metric}" =~ ^(total_ms|stage\.[A-Za-z0-9_-]+)$ ]] || { _peg_fail "invalid metric name: ${proc}/${metric}"; return 1; }
            cpath="${mpath}/${metric}"
            if [[ "${_PJ_KIND[${cpath}]-}" != "o" ]]; then
                _peg_fail "metric ${proc}/${metric} must be an object"
                return 1
            fi
            allowed["${cpath}"]=1
            _PEG_PROC_METRICS["${proc}"]+="${metric}"$'\n'
            local rel_path="${cpath}/relative_pct" abs_path="${cpath}/absolute_floor_ms" base_path="${cpath}/baseline_ms" raw
            if [[ "${_PJ_KIND[${rel_path}]-}" != "n" ]]; then
                _peg_fail "missing relative_pct for ${proc}/${metric}"
                return 1
            fi
            raw="${_PJ_VAL[${rel_path}]}"
            _peg_to_fixed "${raw}" 6 || { _peg_fail "invalid relative_pct for ${proc}/${metric}"; return 1; }
            if (( _PEG_FIXED < 0 )); then
                _peg_fail "negative relative_pct for ${proc}/${metric}"
                return 1
            fi
            _PEG_REL["${proc}|${metric}"]="${_PEG_FIXED}"
            _PEG_REL_RAW["${proc}|${metric}"]="${raw}"
            allowed["${rel_path}"]=1
            if [[ "${_PJ_KIND[${abs_path}]-}" != "n" ]]; then
                _peg_fail "missing absolute_floor_ms for ${proc}/${metric}"
                return 1
            fi
            raw="${_PJ_VAL[${abs_path}]}"
            _peg_to_fixed "${raw}" 3 || { _peg_fail "invalid absolute_floor_ms for ${proc}/${metric}"; return 1; }
            if (( _PEG_FIXED < 0 )); then
                _peg_fail "negative absolute_floor_ms for ${proc}/${metric}"
                return 1
            fi
            _PEG_ABS["${proc}|${metric}"]="${_PEG_FIXED}"
            _PEG_ABS_RAW["${proc}|${metric}"]="${raw}"
            allowed["${abs_path}"]=1
            if [[ -n "${_PJ_KIND[${base_path}]+x}" ]]; then
                if [[ "${_PJ_KIND[${base_path}]}" != "n" ]]; then
                    _peg_fail "baseline_ms must be numeric for ${proc}/${metric}"
                    return 1
                fi
                raw="${_PJ_VAL[${base_path}]}"
                _peg_to_fixed "${raw}" 3 || { _peg_fail "invalid baseline_ms for ${proc}/${metric}"; return 1; }
                if (( _PEG_FIXED < 0 )); then
                    _peg_fail "negative baseline_ms for ${proc}/${metric}"
                    return 1
                fi
                _PEG_BASE["${proc}|${metric}"]="${_PEG_FIXED}"
                allowed["${base_path}"]=1
            fi
            mcount=$(( mcount + 1 ))
        done <<< "${metric_list}"
        if (( mcount == 0 )); then _peg_fail "process ${proc} has no metrics"; return 1; fi
    done <<< "${proc_list}"
    if (( ${#_PEG_PROCS[@]} == 0 )); then
        _peg_fail "processes must not be empty"
        return 1
    fi

    for p in "${!_PJ_KIND[@]}"; do
        if [[ -z "${allowed[${p}]+x}" ]]; then
            _peg_fail "unknown field in descriptor: ${p}"
            return 1
        fi
    done
    return 0
}

_peg_stages_body() {
    local line="$1" re='"stages"[[:space:]]*:[[:space:]]*\{' rest depth=1 i=0 len c in_str=0
    [[ "${line}" =~ ${re} ]] || return 1
    local m="${BASH_REMATCH[0]}"
    rest="${line#*"${m}"}"
    len="${#rest}"
    while (( i < len )); do
        c="${rest:${i}:1}"
        if (( in_str )); then
            if [[ "${c}" == '\' ]]; then
                i=$(( i + 2 ))
                continue
            fi
            if [[ "${c}" == '"' ]]; then in_str=0; fi
            i=$(( i + 1 ))
            continue
        fi
        case "${c}" in
            '"') in_str=1 ;;
            '{') depth=$(( depth + 1 )) ;;
            '}')
                depth=$(( depth - 1 ))
                if (( depth == 0 )); then
                    _PEG_STAGES="${rest:0:${i}}"
                    return 0
                fi
                ;;
        esac
        i=$(( i + 1 ))
    done
    return 1
}

_peg_stage_lookup() {
    local body="$1" stage="$2" rest inner re
    local re_status='"status"[[:space:]]*:[[:space:]]*"([^"]*)"'
    local re_ms='"ms"[[:space:]]*:[[:space:]]*(-?(0|[1-9][0-9]*)(\.[0-9]+)?)'
    re="\"${stage}\"[[:space:]]*:[[:space:]]*\\{"
    [[ "${body}" =~ ${re} ]] || return 1
    local m="${BASH_REMATCH[0]}"
    rest="${body#*"${m}"}"
    [[ "${rest}" == *'}'* ]] || return 1
    inner="${rest%%\}*}"
    _PEG_STAGE_STATUS=""
    _PEG_STAGE_MS=""
    [[ "${inner}" =~ ${re_status} ]] || return 1
    _PEG_STAGE_STATUS="${BASH_REMATCH[1]}"
    [[ "${inner}" =~ ${re_ms} ]] || return 1
    _PEG_STAGE_MS="${BASH_REMATCH[1]}"
    return 0
}

_peg_append_sample() {
    local proc="$1"
    local metric="$2"
    local value="$3"
    local key n
    key="${proc}|${metric}"
    n="${_PEG_SAMPLE_N[${key}]:-0}"
    _PEG_SAMPLE["${key}|${n}"]="${value}"
    _PEG_SAMPLE_N["${key}"]=$(( n + 1 ))
}

_peg_is_self_gate_only_red() {
    local line="$1"
    local re_origin='"defect_origin"[[:space:]]*:[[:space:]]*"process_efficiency_gate"'
    [[ "${line}" =~ ${re_origin} ]] || return 1
    _peg_stages_body "${line}" || return 1
    local stripped="${_PEG_STAGES}"
    local re_self='"process_efficiency_gate"[[:space:]]*:[[:space:]]*\{[^}]*\}'
    if [[ "${stripped}" =~ ${re_self} ]]; then
        stripped="${stripped/"${BASH_REMATCH[0]}"/}"
    fi
    local rem="${stripped}" re_st='"status"[[:space:]]*:[[:space:]]*"([^"]*)"'
    while [[ "${rem}" =~ ${re_st} ]]; do
        if [[ "${BASH_REMATCH[1]}" != "ok" && "${BASH_REMATCH[1]}" != "skip" ]]; then
            return 1
        fi
        rem="${rem#*"${BASH_REMATCH[0]}"}"
    done
    return 0
}

_peg_collect_evidence() {
    local log_path="$1" p metric ringlen
    _PEG_RING=()
    _PEG_RING_N=()
    _PEG_SAMPLE=()
    _PEG_SAMPLE_N=()
    _PEG_MISSING_LATEST=()
    ringlen=$(( _PEG_WINDOW + 1 ))

    local procs_json="[" metrics_json="{" p_sep=""
    for p in "${_PEG_PROCS[@]}"; do
        _PEG_RING_N["${p}"]=0
        procs_json+="${p_sep}\"${p}\""
        p_sep=","
        local mlist="${_PEG_PROC_METRICS[${p}]-}" m_arr="[" m_sep=""
        while IFS= read -r metric; do
            [[ -n "${metric}" ]] || continue
            _PEG_SAMPLE_N["${p}|${metric}"]=0
            if [[ "${metric}" == stage.* ]]; then
                m_arr+="${m_sep}\"${metric#stage.}\""
                m_sep=","
            fi
        done <<< "${mlist}"
        m_arr+="]"
        metrics_json+="$([[ "${metrics_json}" == "{" ]] || printf ',')\"${p}\":${m_arr}"
    done
    procs_json+="]"
    metrics_json+="}"

    local jq_out="" jq_rc=0
    jq_out="$(jq -R -s -r \
        --argjson procs "${procs_json}" \
        --argjson metrics "${metrics_json}" \
        --argjson ringlen "${ringlen}" '
        def is_self_gate_only_red:
            (.defect_origin // "") == "process_efficiency_gate"
            and ((.stages | type) == "object")
            and ([.stages | to_entries[] | select(.key != "process_efficiency_gate" and (.value.status // "") != "ok" and (.value.status // "") != "skip")] | length == 0);
        ($procs | map({(.): true}) | add // {}) as $opt
        | (split("\n") | to_entries | reduce .[] as $e (
            { err: null, rows: {} };
            if .err != null then .
            else
                ($e.key + 1) as $ln
                | ($e.value | gsub("^[ \t\r]+|[ \t\r]+$"; "")) as $raw
                | if ($raw | length) == 0 then .
                  else
                    (try ($raw | fromjson) catch null) as $obj
                    | if ($obj | type) != "object" or ($obj.process | type) != "string" then
                        .err = "malformed log line \($ln): missing process"
                      elif ($opt[$obj.process] // false) | not then
                        .
                      elif ($obj.verdict | type) != "string" then
                        .err = "malformed log line \($ln): missing verdict"
                      elif ($obj.verdict == "GREEN" or $obj.verdict == "ok" or ($obj | is_self_gate_only_red)) | not then
                        .
                      else
                        ($obj.process) as $p
                        | ((.rows[$p] // []) + [$obj]) as $arr
                        | .rows[$p] = (if ($arr | length) > $ringlen then $arr[-$ringlen:] else $arr end)
                      end
                  end
            end
        )) as $st
        | if $st.err != null then
            "ERR\t\($st.err)"
          else
            [
              $procs[] as $p
              | ($st.rows[$p] // []) as $rlist
              | if ($rlist | length) == 0 then
                  "ERR\tno GREEN/ok evidence rows for opted-in process \($p)"
                else
                  ($rlist | length) as $rcnt
                  | ($rlist | to_entries[]) as $re
                  | ($re.key == ($rcnt - 1)) as $is_last
                  | ($re.value) as $row
                  | if ($row.total_ms | type) != "number" then
                      "ERR\tmalformed/missing total_ms for process \($p)"
                    elif ($row.stages | type) != "object" then
                      "ERR\tmalformed/missing stages object for process \($p)"
                    else
                      "S\t\($p)\ttotal_ms\t\($row.total_ms)",
                      (($metrics[$p] // [])[] as $sn |
                        ($row.stages[$sn]) as $so |
                        if ($so | type) == "object" and ($so.status // "") == "ok" then
                          if ($so.ms | type) == "number" then
                            "S\t\($p)\tstage.\($sn)\t\($so.ms)"
                          else
                            "ERR\tinvalid stage ms for \($p)/stage.\($sn)"
                          end
                        elif $is_last and ((($row.skipped_stages // []) | type) != "array" or (($row.skipped_stages // []) | index($sn)) == null) then
                          "M\t\($p)\tstage.\($sn)"
                        else
                          empty
                        end)
                    end
                end
            ]
            | .[]
          end
    ' "${log_path}")" || jq_rc=$?
    if (( jq_rc != 0 )); then
        _peg_fail "jq failed collecting evidence from ${log_path} (rc=${jq_rc})"
        return 1
    fi

    local tag a b c
    while IFS=$'\t' read -r tag a b c; do
        [[ -n "${tag}" ]] || continue
        case "${tag}" in
            ERR)
                _peg_fail "${a}"
                return 1
                ;;
            S)
                if [[ "${b}" == "total_ms" ]]; then
                    _peg_to_fixed "${c}" 3 || { _peg_fail "invalid total_ms for process ${a}"; return 1; }
                else
                    _peg_to_fixed "${c}" 3 || { _peg_fail "invalid stage ms for ${a}/${b}"; return 1; }
                fi
                _peg_append_sample "${a}" "${b}" "${_PEG_FIXED}"
                ;;
            M)
                _PEG_MISSING_LATEST["${a}|${b}"]=1
                ;;
        esac
    done <<< "${jq_out}"
    return 0
}

_peg_check_samples() {
    local proc metric key n latest base rel abs delta lhs rhs bfmt afmt status disp
    _PEG_TOTAL_VIOLATIONS=0
    for proc in "${_PEG_PROCS[@]}"; do
        local mlist="${_PEG_PROC_METRICS[${proc}]-}" vcount=0 vjson="" mchecked=0
        local -a metrics=()
        while IFS= read -r metric; do
            [[ -n "${metric}" ]] || continue
            metrics+=("${metric}")
        done <<< "${mlist}"
        mchecked=${#metrics[@]}
        for metric in "${metrics[@]}"; do
            key="${proc}|${metric}"
            local ov_key="${proc}:${metric}" has_ov=0
            if declare -p _PEG_STAGE_OVERRIDES >/dev/null 2>&1; then
                if [[ "${metric}" == "total_ms" && -n "${_PEG_STAGE_OVERRIDES[${proc}:total]+x}" && -n "${_PEG_STAGE_OVERRIDES[${proc}:total_ms]+x}" && "${_PEG_STAGE_OVERRIDES[${proc}:total]}" != "${_PEG_STAGE_OVERRIDES[${proc}:total_ms]}" ]]; then
                    _peg_fail "conflicting override values for ${proc}:total and ${proc}:total_ms"
                    return 2
                fi
                if [[ -n "${_PEG_STAGE_OVERRIDES[${ov_key}]+x}" ]]; then
                    has_ov=1
                elif [[ "${metric}" == "total_ms" && -n "${_PEG_STAGE_OVERRIDES[${proc}:total]+x}" ]]; then
                    ov_key="${proc}:total"
                    has_ov=1
                fi
            fi
            if (( has_ov == 0 )) && [[ -n "${_PEG_MISSING_LATEST[${key}]+x}" ]]; then
                _peg_fail "missing latest GREEN/ok stage evidence for ${proc}/${metric}"
                return 1
            fi
            n="${_PEG_SAMPLE_N[${key}]:-0}"
            if (( n < 1 )); then
                _peg_fail "no GREEN/ok samples for ${proc}/${metric}"
                return 1
            fi
            local sidx="${key}|$(( n - 1 ))"
            if (( has_ov == 1 )); then
                _peg_to_fixed "${_PEG_STAGE_OVERRIDES[${ov_key}]}" 3 || { _peg_fail "invalid override ms for ${ov_key}"; return 1; }
                latest="${_PEG_FIXED}"
            else
                latest="${_PEG_SAMPLE[${sidx}]}"
            fi
            local count=$(( n - 1 ))
            if (( count > _PEG_WINDOW )); then count="${_PEG_WINDOW}"; fi
            if (( count < _PEG_MIN_SAMPLES )); then
                _peg_fail "insufficient baseline samples for ${proc}/${metric}: have ${count}, need >= ${_PEG_MIN_SAMPLES}"
                return 1
            fi
            if [[ -n "${_PEG_BASE[${key}]+x}" ]]; then
                base="${_PEG_BASE[${key}]}"
            else
                local start=$(( n - 1 - count )) j pidx
                local -a pvals=()
                for (( j = start; j < n - 1; j++ )); do
                    pidx="${key}|${j}"
                    pvals+=("${_PEG_SAMPLE[${pidx}]}")
                done
                _peg_median "${pvals[@]}" || { _peg_fail "median failed for ${proc}/${metric}"; return 1; }
                base="${_PEG_MEDIAN}"
            fi
            rel="${_PEG_REL[${key}]}"
            abs="${_PEG_ABS[${key}]}"
            lhs=$(( latest * 100000000 ))
            rhs=$(( base * (100000000 + rel) ))
            delta=$(( latest - base ))
            local viol=0
            if (( lhs > rhs && delta > abs )); then viol=1; fi
            _peg_fmt_ms "${base}"
            bfmt="${_PEG_MS}"
            _peg_fmt_ms "${latest}"
            afmt="${_PEG_MS}"
            _peg_pct_str "${delta}" "${base}"
            status="OK"
            if (( viol == 1 )); then status="REGRESSION"; fi
            if [[ "${metric}" == stage.* ]]; then disp="${metric#stage.}"; else disp="total"; fi
            printf 'stage %s/%s %sms→%sms (%s) relative_pct<=%s floor_ms=%s status=%s\n' \
                "${proc}" "${disp}" "${bfmt}" "${afmt}" "${_PEG_PCT}" \
                "${_PEG_REL_RAW[${key}]}" "${_PEG_ABS_RAW[${key}]}" "${status}"
            if (( viol == 1 )); then
                local obj="{\"metric\":\"${metric}\",\"before_ms\":${bfmt},\"after_ms\":${afmt},\"relative_pct\":${_PEG_REL_RAW[${key}]},\"absolute_floor_ms\":${_PEG_ABS_RAW[${key}]}}"
                if (( vcount > 0 )); then vjson+=","; fi
                vjson+="${obj}"
                vcount=$(( vcount + 1 ))
            fi
        done
        local pverdict="OK"
        if (( vcount > 0 )); then pverdict="RED"; fi
        printf 'PERF_BASELINE_SUMMARY {"schema":"esv-process-efficiency-baseline","schema_version":1,"process":"%s","verdict":"%s","metrics_checked":%d,"violations":%d,"violations_detail":[%s],"min_baseline_samples":%d,"window":%d}\n' \
            "${proc}" "${pverdict}" "${mchecked}" "${vcount}" "${vjson}" "${_PEG_MIN_SAMPLES}" "${_PEG_WINDOW}"
        _PEG_TOTAL_VIOLATIONS=$(( _PEG_TOTAL_VIOLATIONS + vcount ))
    done
    return 0
}

_peg_compute_save_baselines() {
    local proc metric key n count start j idx
    _PEG_NEW_BASE=()
    for proc in "${_PEG_PROCS[@]}"; do
        local mlist="${_PEG_PROC_METRICS[${proc}]-}"
        local -a metrics=()
        while IFS= read -r metric; do
            [[ -n "${metric}" ]] || continue
            metrics+=("${metric}")
        done <<< "${mlist}"
        for metric in "${metrics[@]}"; do
            key="${proc}|${metric}"
            if [[ -n "${_PEG_MISSING_LATEST[${key}]+x}" ]]; then
                _peg_fail "missing latest GREEN/ok stage evidence for ${proc}/${metric}"
                return 1
            fi
            n="${_PEG_SAMPLE_N[${key}]:-0}"
            count="${n}"
            if (( count > _PEG_WINDOW )); then count="${_PEG_WINDOW}"; fi
            if (( count < _PEG_MIN_SAMPLES )); then
                _peg_fail "insufficient GREEN/ok samples for ${proc}/${metric}: have ${count}, need >= ${_PEG_MIN_SAMPLES}"
                return 1
            fi
            start=$(( n - count ))
            local -a vals=()
            for (( j = start; j < n; j++ )); do
                idx="${key}|${j}"
                vals+=("${_PEG_SAMPLE[${idx}]}")
            done
            _peg_median "${vals[@]}" || { _peg_fail "median failed for ${proc}/${metric}"; return 1; }
            _PEG_NEW_BASE["${key}"]="${_PEG_MEDIAN}"
        done
    done
    return 0
}

_peg_write_descriptor() {
    local file="$1" out="" proc metric rel_path abs_path key pi=0 mi mc np=${#_PEG_PROCS[@]}
    out+=$'{\n  "schema": "esv-process-efficiency-baseline",\n'
    out+=$'  "schema_version": 1,\n'
    out+="  \"min_baseline_samples\": ${_PEG_MIN_SAMPLES},\n"
    out+="  \"window\": ${_PEG_WINDOW},\n"
    out+=$'  "processes": {'
    for proc in "${_PEG_PROCS[@]}"; do
        out+=$'\n    "'
        out+="${proc}"
        out+=$'": {\n      "metrics": {'
        local -a metrics=()
        while IFS= read -r metric; do
            [[ -n "${metric}" ]] || continue
            metrics+=("${metric}")
        done <<< "${_PEG_PROC_METRICS[${proc}]-}"
        mi=0
        mc=${#metrics[@]}
        for metric in "${metrics[@]}"; do
            key="${proc}|${metric}"
            rel_path="/processes/${proc}/metrics/${metric}/relative_pct"
            abs_path="/processes/${proc}/metrics/${metric}/absolute_floor_ms"
            _peg_fmt_ms "${_PEG_NEW_BASE[${key}]}"
            out+=$'\n        "'
            out+="${metric}"
            out+=$'": {\n          "relative_pct": '
            out+="${_PJ_VAL[${rel_path}]}"
            out+=$',\n          "absolute_floor_ms": '
            out+="${_PJ_VAL[${abs_path}]}"
            out+=$',\n          "baseline_ms": '
            out+="${_PEG_MS}"
            out+=$'\n        }'
            mi=$(( mi + 1 ))
            if (( mi < mc )); then out+=","; fi
        done
        out+=$'\n      }\n    }'
        pi=$(( pi + 1 ))
        if (( pi < np )); then out+=","; fi
    done
    out+=$'\n  }\n}'
    local tmp="${file}.tmp.$$"
    if ! printf '%s\n' "${out}" > "${tmp}"; then
        rm -f "${tmp}"
        return 1
    fi
    if ! mv -f "${tmp}" "${file}"; then
        rm -f "${tmp}"
        return 1
    fi
    return 0
}

# --- Statistical IQR outlier + pooled-variance Student's t 95% CI engine ---
# Uses compiled bin/es-proc-bench when available, or pure awk fallback with
# identical math (linear-interpolation quartiles, Tukey 1.5*IQR fences,
# Bessel sample std_dev, pooled-variance t_table95 + 1.96 fallback).
declare -g _PEG_STAT_OUT=""

_peg_stat_diff_awk() {
    local thresh="$1" base_csv="$2" cand_csv="$3"
    awk -v thresh="${thresh}" -v base_csv="${base_csv}" -v cand_csv="${cand_csv}" '
    function sort_arr(a, n,    i, j, key) {
        for (i = 2; i <= n; i++) {
            key = a[i]
            j = i - 1
            while (j >= 1 && a[j] > key) {
                a[j + 1] = a[j]
                j--
            }
            a[j + 1] = key
        }
    }
    function quantile(a, n, p,    pos, lo, hi, frac) {
        if (n <= 0) return 0.0
        if (n == 1) return a[1]
        pos = p * (n - 1)
        lo = int(pos)
        hi = (pos == lo) ? lo : lo + 1
        if (lo < 0) return a[1]
        if (hi >= n) return a[n]
        if (lo == hi) return a[lo + 1]
        frac = pos - lo
        return a[lo + 1] + frac * (a[hi + 1] - a[lo + 1])
    }
    function t_crit95(df,    t) {
        if (df <= 1) return 12.7062
        t[1]=12.7062; t[2]=4.3027; t[3]=3.1824; t[4]=2.7764; t[5]=2.5706
        t[6]=2.4469; t[7]=2.3646; t[8]=2.3060; t[9]=2.2622; t[10]=2.2281
        t[11]=2.2010; t[12]=2.1788; t[13]=2.1604; t[14]=2.1448; t[15]=2.1314
        t[16]=2.1199; t[17]=2.1098; t[18]=2.1009; t[19]=2.0930; t[20]=2.0860
        t[21]=2.0796; t[22]=2.0739; t[23]=2.0687; t[24]=2.0639; t[25]=2.0595
        t[26]=2.0555; t[27]=2.0518; t[28]=2.0484; t[29]=2.0452; t[30]=2.0423
        if (df <= 30) return t[df]
        if (df <= 40) return 2.0423 + ((df - 30) / 10.0) * (2.0211 - 2.0423)
        if (df <= 60) return 2.0211 + ((df - 40) / 20.0) * (2.0003 - 2.0211)
        if (df <= 80) return 2.0003 + ((df - 60) / 20.0) * (1.9901 - 2.0003)
        if (df <= 100) return 1.9901 + ((df - 80) / 20.0) * (1.9840 - 1.9901)
        if (df <= 120) return 1.9840 + ((df - 100) / 20.0) * (1.9799 - 1.9840)
        return 1.96
    }
    BEGIN {
        n1 = split(base_csv, b, ",")
        n2 = split(cand_csv, c, ",")
        for (i = 1; i <= n1; i++) b[i] += 0.0
        for (i = 1; i <= n2; i++) c[i] += 0.0
        sort_arr(b, n1)
        sort_arr(c, n2)

        s1 = 0.0; for (i = 1; i <= n1; i++) s1 += b[i]
        m1 = (n1 > 0) ? s1 / n1 : 0.0
        v1 = 0.0; for (i = 1; i <= n1; i++) v1 += (b[i] - m1) * (b[i] - m1)
        sd1 = (n1 >= 2) ? sqrt(v1 / (n1 - 1)) : 0.0

        s2 = 0.0; for (i = 1; i <= n2; i++) s2 += c[i]
        m2 = (n2 > 0) ? s2 / n2 : 0.0
        v2 = 0.0; for (i = 1; i <= n2; i++) v2 += (c[i] - m2) * (c[i] - m2)
        sd2 = (n2 >= 2) ? sqrt(v2 / (n2 - 1)) : 0.0

        q1 = quantile(b, n1, 0.25)
        med = quantile(b, n1, 0.50)
        q3 = quantile(b, n1, 0.75)
        iqr = q3 - q1
        lf = q1 - 1.5 * iqr
        uf = q3 + 1.5 * iqr
        oc = 0
        for (i = 1; i <= n1; i++) {
            if (b[i] < lf || b[i] > uf) oc++
        }
        opct = (n1 > 0) ? (oc * 100.0 / n1) : 0.0
        owarn = (opct >= 10.0) ? 1 : 0

        diff_abs = m2 - m1
        diff_pct = (m1 != 0.0) ? (diff_abs / m1) * 100.0 : 0.0
        df = n1 + n2 - 2
        if (n1 >= 1 && n2 >= 1 && df >= 1) {
            sp2 = ((n1 - 1) * sd1 * sd1 + (n2 - 1) * sd2 * sd2) / df
            pstd = (sp2 > 0.0) ? sqrt(sp2) : 0.0
            se = pstd * sqrt((1.0 / n1) + (1.0 / n2))
            tc = t_crit95(df)
            margin = tc * se
            ci_lo_pct = (m1 != 0.0) ? ((diff_abs - margin) / m1) * 100.0 : 0.0
            ci_hi_pct = (m1 != 0.0) ? ((diff_abs + margin) / m1) * 100.0 : 0.0
        } else {
            tc = 0.0
            ci_lo_pct = diff_pct
            ci_hi_pct = diff_pct
        }
        ath = (thresh < 0) ? -thresh : thresh
        is_reg = (m1 > 0.0 && diff_pct >= ath && ci_lo_pct >= ath && ci_hi_pct > 0.0) ? 1 : 0
        is_imp = (m1 > 0.0 && diff_pct <= -ath && ci_hi_pct <= -ath && ci_lo_pct < 0.0) ? 1 : 0
        printf "%d\t%.3f\t%.3f\t%.3f\t%d\t%.1f\t%d\t%.3f\t%.2f\t%.2f\t%.2f\t%d\t%d\t%d\n", \
            n1, m1, med, iqr, oc, opct, owarn, m2, diff_pct, ci_lo_pct, ci_hi_pct, df, is_reg, is_imp
    }'
}

_peg_stat_diff_series() {
    local thresh="$1" base_csv="$2" cand_csv="$3" engine="${4:-auto}"
    local bench_bin="${DEFAULT_REPO_ROOT}/bin/es-proc-bench"
    _PEG_STAT_OUT=""
    if [[ "${engine}" != "awk" && -x "${bench_bin}" ]]; then
        local btmp ctmp raw_json
        btmp="$(mktemp "${TMPDIR:-/tmp}/es_peg_b.XXXXXX")"
        ctmp="$(mktemp "${TMPDIR:-/tmp}/es_peg_c.XXXXXX")"
        printf '{"samples":[%s]}\n' "${base_csv}" > "${btmp}"
        printf '{"samples":[%s]}\n' "${cand_csv}" > "${ctmp}"
        local pb_err=""
        pb_err="$(mktemp "${TMPDIR:-/tmp}/es_peg_err.XXXXXX")"
        if raw_json="$("${bench_bin}" --stat-diff "${btmp}" "${ctmp}" --threshold-pct "${thresh}" --json 2>"${pb_err}")"; then
            rm -f "${btmp}" "${ctmp}" "${pb_err}"
            _PEG_STAT_OUT="$(jq -r '
                [
                    .baseline.count,
                    (.baseline.mean * 1000 | round / 1000),
                    (.baseline.median * 1000 | round / 1000),
                    (.baseline.iqr * 1000 | round / 1000),
                    .baseline.outlier_count,
                    (.baseline.outlier_pct * 10 | round / 10),
                    (if .baseline.outlier_warning then 1 else 0 end),
                    (.candidate.mean * 1000 | round / 1000),
                    (.diff.diff_pct * 100 | round / 100),
                    (.diff.ci_low_pct * 100 | round / 100),
                    (.diff.ci_high_pct * 100 | round / 100),
                    .diff.df,
                    (if .diff.is_regression then 1 else 0 end),
                    (if .diff.is_improvement then 1 else 0 end)
                ] | @tsv
            ' <<< "${raw_json}")" || return 1
            return 0
        fi
        printf 'WARN [process-efficiency:es-proc-bench] --stat-diff failed (%s); falling back to awk\n' "$(head -n 1 "${pb_err}")" >&2
        rm -f "${btmp}" "${ctmp}" "${pb_err}"
    fi
    _PEG_STAT_OUT="$(_peg_stat_diff_awk "${thresh}" "${base_csv}" "${cand_csv}")" || return 1
    return 0
}

_peg_stat_check_log() {
    local log_path="$1" reg_mode="${2:-0}" thresh="${3:-25.0}" engine="${4:-auto}"
    local series_tsv proc base_csv cand_val slowest_stage reg_count=0
    series_tsv="$(jq -sr '
        map(select(.verdict == "GREEN" or .verdict == "ok"))
        | group_by(.process)[]
        | select(length >= 4)
        | [
            .[0].process,
            (.[:-1] | map(.total_ms | tostring) | join(",")),
            (.[-1].total_ms | tostring),
            (.[-1].slowest_stage // "none")
        ] | @tsv
    ' "${log_path}")" || return 1

    if [[ -z "${series_tsv}" ]]; then
        return 0
    fi

    local n1 m1 med iqr oc opct owarn m2 dp cl ch df is_reg is_imp
    while IFS=$'\t' read -r proc base_csv cand_val slowest_stage; do
        [[ -n "${proc}" ]] || continue
        _peg_stat_diff_series "${thresh}" "${base_csv}" "${cand_val}" "${engine}" || return 1
        IFS=$'\t' read -r n1 m1 med iqr oc opct owarn m2 dp cl ch df is_reg is_imp <<< "${_PEG_STAT_OUT}"
        if (( owarn == 1 )); then
            printf 'WARN [process-efficiency:iqr-outliers] process=%s n=%s median_ms=%s iqr_ms=%s outliers=%s/%s (%s%%)\n' \
                "${proc}" "${n1}" "${med}" "${iqr}" "${oc}" "${n1}" "${opct}"
        else
            printf '[INFO] IQR_STATS process=%s n=%s median_ms=%s iqr_ms=%s outliers=%s/%s (%s%%)\n' \
                "${proc}" "${n1}" "${med}" "${iqr}" "${oc}" "${n1}" "${opct}"
        fi
        if (( reg_mode == 1 && is_reg == 1 )); then
            reg_count=$((reg_count + 1))
            printf 'FAIL [process-efficiency:stat-regression] process=%s baseline_mean_ms=%s latest_ms=%s diff_pct=%s%% ci95=[%s%%,%s%%] df=%s slowest_stage=%s\n' \
                "${proc}" "${m1}" "${m2}" "${dp}" "${cl}" "${ch}" "${df}" "${slowest_stage}" >&2
        fi
    done <<< "${series_tsv}"
    (( reg_count == 0 ))
}
