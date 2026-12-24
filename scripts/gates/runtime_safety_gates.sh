# Scope: Whole-repo runtime safety, lifetime, oracle, and swallow gates (Gates 17-24).
# Uses shrink-only scripts/legacy_gpu_debt.baseline for non-nemochonk/non-gemv legacy debt.
# Pure Bash builtins implementation (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.
_ES_RE_SEMI=';[[:blank:]]*$'
_ES_RE_NCUDA='!=[[:blank:]]*cudaSuccess'
_ES_RE_PARENS='^\([^()]*\)[[:blank:]]*'
_ES_RE_RECV='^\([^)]*\)[[:blank:]]*'
_ES_RE_PIN='(\.|->|\[)'

# Trim leading/trailing space and tab into _es_trimmed (and _ES_TRIMMED for hygiene_layout_gates.sh).
_es_trim() {
    local s="$1" lead trail
    lead="${s%%[![:blank:]]*}"
    s="${s#"$lead"}"
    trail="${s##*[![:blank:]]}"
    _es_trimmed="${s%"$trail"}"
    _ES_TRIMMED="${_es_trimmed}"
}

# Count occurrences of single character $2 in string $1 into _es_count.
_es_count() {
    local t="${1//"$2"/}"
    _es_count=$(( ${#1} - ${#t} ))
}

# Strip C comments from one line, updating block-comment state _es_cb; result _es_clean.
_es_strip_c_comments() {
    local raw="$1" out="" rest="$1" ps pl pre
    while [[ -n "$rest" ]]; do
        if (( _es_cb )); then
            if [[ "$rest" == *"*/"* ]]; then
                rest="${rest#*"*/"}"
                _es_cb=0
            else
                rest=""
                break
            fi
        else
            ps=-1; pl=-1
            if [[ "$rest" == *"/*"* ]]; then pre="${rest%%"/*"*}"; ps=${#pre}; fi
            if [[ "$rest" == *"//"* ]]; then pre="${rest%%"//"*}"; pl=${#pre}; fi
            if (( pl >= 0 && (ps < 0 || pl < ps) )); then
                out+="${rest:0:pl}"; rest=""
            elif (( ps >= 0 )); then
                out+="${rest:0:ps}"; rest="${rest:ps+2}"; _es_cb=1
            else
                out+="$rest"; rest=""
            fi
        fi
    done
    _es_clean="$out"
}

# Replace every regex match $2 in string $1 with literal $3; result _es_blank_out.
_es_blank_matches() {
    local s="$1" re="$2" repl="$3" out="" m prefix
    while [[ "$s" =~ $re ]]; do
        m="${BASH_REMATCH[0]}"
        prefix="${s%%"$m"*}"
        out+="$prefix$repl"
        s="${s:${#prefix}+${#m}}"
    done
    out+="$s"
    _es_blank_out="$out"
}

_es_files_rec() {
    local dir="$1" maxdepth="$2" depth="$3"; shift 3
    local -a pats=("$@") ents=() files=()
    local e b p
    shopt -s nullglob dotglob
    ents=("$dir"/*)
    for e in "${ents[@]}"; do
        if [[ -d "$e" ]]; then
            if [[ ! -L "$e" ]] && { [[ "$maxdepth" -lt 0 ]] || [[ $((depth + 1)) -lt "$maxdepth" ]]; }; then
                _es_files_rec "$e" "$maxdepth" $((depth + 1)) "${pats[@]}"
            fi
        elif [[ -f "$e" && ! -L "$e" ]]; then
            b="${e##*/}"
            for p in "${pats[@]}"; do
                if [[ "$b" == $p ]]; then printf '%s\n' "$e"; break; fi
            done
        fi
    done
}

_es_sort_array() {
    local -n _es_sa="$1"
    local n=${#_es_sa[@]} width i left mid right j k out
    [[ "$n" -gt 1 ]] || return 0
    local -a _es_sb=()
    for ((i = 0; i < n; i++)); do _es_sb[i]="${_es_sa[i]}"; done
    for ((width = 1; width < n; width *= 2)); do
        for ((left = 0; left < n; left += 2 * width)); do
            mid=$((left + width)); (( mid > n )) && mid=$n
            right=$((left + 2 * width)); (( right > n )) && right=$n
            j=$left; k=$mid; out=$left
            while (( j < mid && k < right )); do
                if [[ "${_es_sa[j]}" > "${_es_sa[k]}" ]]; then
                    _es_sb[out]="${_es_sa[k]}"; k=$((k + 1))
                else
                    _es_sb[out]="${_es_sa[j]}"; j=$((j + 1))
                fi
                out=$((out + 1))
            done
            while (( j < mid )); do _es_sb[out]="${_es_sa[j]}"; j=$((j + 1)); out=$((out + 1)); done
            while (( k < right )); do _es_sb[out]="${_es_sa[k]}"; k=$((k + 1)); out=$((out + 1)); done
        done
        for ((i = 0; i < n; i++)); do _es_sa[i]="${_es_sb[i]}"; done
    done
}

_es_collect_sorted_files() {
    local -n _es_csf="$1"
    local d="$2" m="$3"; shift 3
    _es_csf=()
    [[ -d "$d" ]] || return 0
    local -a find_args=("$d")
    if [[ "$m" -ge 0 ]]; then
        find_args+=(-maxdepth "$m")
    fi
    find_args+=(-type f)
    if [[ $# -gt 0 ]]; then
        find_args+=(\()
        local first=1 p
        for p in "$@"; do
            if (( ! first )); then find_args+=(-o); fi
            find_args+=(-name "$p")
            first=0
        done
        find_args+=(\))
    fi
    local l
    while IFS= read -r l; do
        [[ -n "$l" ]] && _es_csf+=("$l")
    done < <(find "${find_args[@]}" | LC_ALL=C sort)
}

# Pre-filter file list with ripgrep (rc=0 match, rc=1 no match, rc>=2 fail-closed).
_es_rg_prefilter() {
    local pcre=0
    if [[ "${1:-}" == "-P" ]]; then
        pcre=1
        shift
    fi
    local pat="$1"
    local -n _es_rg_out="$2"
    shift 2
    _es_rg_out=()
    [[ "$#" -gt 0 ]] || return 0
    if ! command -v rg >/dev/null 2>&1; then
        _es_rg_out=("$@")
        return 0
    fi
    local rc=0 raw=""
    if (( pcre )); then
        raw="$(rg -P -l --no-messages -e "${pat}" -- "$@")" || rc=$?
    else
        raw="$(rg -l --no-messages -e "${pat}" -- "$@")" || rc=$?
    fi
    if (( rc >= 2 )); then
        echo "FATAL: rg pre-filter failed rc=${rc}" >&2
        return 2
    fi
    if (( rc == 0 )) && [[ -n "${raw}" ]]; then
        local line
        while IFS= read -r line; do
            [[ -n "${line}" ]] && _es_rg_out+=("${line}")
        done <<< "${raw}"
        _es_sort_array _es_rg_out
    fi
    return 0
}

# Run a stateless per-file scanner in parallel chunks across available CPUs.
_es_parallel_scan() {
    local fn="$1" root="$2"
    shift 2
    local -a files=("$@")
    local n="${#files[@]}"
    (( n == 0 )) && return 0
    local jobs
    jobs="$(nproc 2>/dev/null || echo 8)"
    (( jobs > n )) && jobs=$n
    if (( jobs <= 1 || n <= 4 )); then
        "${fn}" "${root}" "${files[@]}"
        return $?
    fi
    local tmpd
    tmpd="$(mktemp -d)"
    local chunk=$(( (n + jobs - 1) / jobs ))
    local -a pids=() parts=() rcs=()
    local i=0 j=0 end
    while (( i < n )); do
        end=$((i + chunk))
        (( end > n )) && end=$n
        parts+=("${tmpd}/out.${j}")
        rcs+=("${tmpd}/rc.${j}")
        (
            set +e
            "${fn}" "${root}" "${files[@]:i:end-i}" >"${tmpd}/out.${j}"
            printf '%d\n' "$?" >"${tmpd}/rc.${j}"
            exit 0
        ) &
        pids+=($!)
        j=$((j + 1))
        i=$end
    done
    local pid rc=0 k crc
    for pid in "${pids[@]}"; do wait "${pid}"; done
    for ((k = 0; k < j; k++)); do
        [[ -s "${parts[k]}" ]] && cat "${parts[k]}"
        crc="$(cat "${rcs[k]}" 2>/dev/null || echo 1)"
        if (( crc != 0 && rc == 0 )); then rc="${crc}"; fi
    done
    rm -rf "${tmpd}"
    return "${rc}"
}

# Remove trailing CR from $1 into _es_nocr.
_es_nocr() { _es_nocr_val="${1%$'\r'}"; }

# Legacy debt baseline check.
# Input: stdin lines of "<prefix>:<relpath>:<symbol>\t<human detail>"
es_check_legacy_debt_baseline() {
    local root="$1"
    local prefix="$2"
    local label="$3"
    local baseline_file="${root}/scripts/legacy_gpu_debt.baseline"
    local tmp_hits
    tmp_hits="$(mktemp)"
    es_gates_register_tmp "${tmp_hits}"
    cat > "${tmp_hits}"

    if [[ ! -f "${baseline_file}" ]]; then
        if [[ -s "${tmp_hits}" ]]; then
            echo "  [FAIL] ${label}:" >&2
            local line detail rest
            while IFS= read -r line || [[ -n "$line" ]]; do
                if [[ "$line" == *$'\t'* ]]; then
                    rest="${line#*$'\t'}"
                    detail="${rest%%$'\t'*}"
                else
                    detail=""
                fi
                printf '    %s\n' "${detail}" >&2
            done < "${tmp_hits}"
            rm -f "${tmp_hits}"
            return 1
        fi
        rm -f "${tmp_hits}"
        return 0
    fi

    if [[ ! -r "${baseline_file}" || ! -r "${tmp_hits}" ]]; then
        echo "  [FAIL] ${label}:" >&2
        printf '%s\n' "    cannot read baseline or scan results" >&2
        rm -f "${tmp_hits}"
        return 1
    fi

    local pfx="${prefix}:"
    local bad=0 eval_out="" line key base_line rest detail b
    local -A base=()
    local -A seen=()

    while IFS= read -r line || [[ -n "$line" ]]; do
        _es_nocr "$line"; line="${_es_nocr_val}"
        line="${line%%#*}"
        _es_trim "$line"; line="${_es_trimmed}"
        [[ -z "$line" ]] && continue
        if [[ "${line:0:${#pfx}}" != "${pfx}" ]]; then continue; fi
        if [[ "$line" == *":kernels/cuda/nemochonk/"* ||
              "$line" == *":kernels/cuda/gemv/"* ||
              "$line" =~ :src/model/nemochonk[^:]*\.v: ]]; then
            eval_out+="    FORBIDDEN baseline debt in guarded scope: ${line}"$'\n'
            bad=$((bad + 1))
            continue
        fi
        base["$line"]=1
    done < "${baseline_file}"

    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" == *$'\t'* ]]; then
            key="${line%%$'\t'*}"
            rest="${line#*$'\t'}"
            detail="${rest%%$'\t'*}"
        else
            key="$line"
            detail=""
        fi
        seen["$key"]=1
        if [[ -z "${base[$key]+x}" ]]; then
            eval_out+="    ${detail} [key=${key}]"$'\n'
            bad=$((bad + 1))
        fi
    done < "${tmp_hits}"

    for b in "${!base[@]}"; do
        if [[ -z "${seen[$b]+x}" ]]; then
            eval_out+="    STALE baseline entry (violation fixed; shrink legacy_gpu_debt.baseline): ${b}"$'\n'
            bad=$((bad + 1))
        fi
    done

    if (( bad > 0 )); then
        echo "  [FAIL] ${label}:" >&2
        printf '%s\n' "${eval_out%$'\n'}" >&2
        rm -f "${tmp_hits}"
        return 1
    fi

    rm -f "${tmp_hits}"
    return 0
}

# Gate 17 scanner: prints gate17 hit lines.
_es_gate17_scan() {
    local root="$1"; shift
    local -A allow=()
    local asym
    for asym in g_had_x_scratch g_exl3_splitk_buf g_exl3_splitk_done g_mma_splitk_buf \
        g_mma_splitk_done g_fp8_scale_buf g_wide_splitk_buf g_wide_splitk_done \
        g_nc_splitk_buf g_nc_splitk_done g_nc_gemm_row_exp g_lm_argmax_val \
        g_lm_argmax_idx g_dense_splitk_f32; do
        allow["$asym"]=1
    done
    local -a allow_list=(g_had_x_scratch g_exl3_splitk_buf g_exl3_splitk_done g_mma_splitk_buf \
        g_mma_splitk_done g_fp8_scale_buf g_wide_splitk_buf g_wide_splitk_done \
        g_nc_splitk_buf g_nc_splitk_done g_nc_gemm_row_exp g_lm_argmax_val \
        g_lm_argmax_idx g_dense_splitk_f32)
    local f rel raw clean tmp decl sym cand
    local FNR
    local re_ws='(^|[^A-Za-z0-9_])ws_ptrs[[:blank:]]*\[[[:blank:]]*16[[:blank:]]*\][[:blank:]]*(=|;|,)'
    local re_dev='^[[:blank:]]*(static[[:blank:]]+)?__device__[[:blank:]]+'
    local re_const='(^|[^A-Za-z0-9_])__constant__([^A-Za-z0-9_]|$)'
    local re_constexpr='(^|[^A-Za-z0-9_])constexpr([^A-Za-z0-9_]|$)'
    local re_constkw='(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)'
    local re_extern='^[[:blank:]]*extern[[:blank:]]+'
    local re_funclike='\([[:blank:]]*[^)]*\)[[:blank:]]*(\{|;|const|noexcept)'
    local re_decl='^[A-Za-z_][A-Za-z0-9_:*<>[:blank:]]*[[:blank:]]+[A-Za-z_][A-Za-z0-9_]*[[:blank:]]*(\[|=|;)'
    local re_cgsa='cudaGetSymbolAddress[[:blank:]]*\('
    local i cut ch c idx last
    for f in "$@"; do
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _es_cb=0; FNR=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            if [[ "$clean" =~ $re_ws ]]; then
                printf 'gate17:%s:ws_ptrs\t%s:%d: per-device-only ws_ptrs[16] (must be stream-keyed [16][MAX_STREAMS])\n' "$rel" "$rel" "$FNR"
            fi
            if [[ "$clean" =~ $re_dev ]] &&
               [[ ! "$clean" =~ __forceinline__ ]] &&
               [[ ! "$clean" =~ __inline__ ]] &&
               [[ ! "$clean" =~ $re_const ]] &&
               [[ ! "$clean" =~ $re_constexpr ]] &&
               [[ ! "$clean" =~ $re_constkw ]] &&
               [[ ! "$clean" =~ $re_extern ]] &&
               [[ ! "$clean" =~ $re_funclike ]]; then
                tmp="$clean"
                if [[ "$tmp" =~ $re_dev ]]; then tmp="${tmp:${#BASH_REMATCH[0]}}"; fi
                if [[ "$tmp" =~ $re_decl ]]; then
                    decl="$tmp"
                    cut=-1
                    for ((i = 0; i < ${#decl}; i++)); do
                        ch="${decl:i:1}"
                        if [[ "$ch" == "=" || "$ch" == ";" ]]; then cut=$i; break; fi
                    done
                    if (( cut >= 0 )); then
                        while (( cut > 0 )); do
                            ch="${decl:cut-1:1}"
                            if [[ "$ch" == " " || "$ch" == $'\t' ]]; then cut=$((cut - 1)); else break; fi
                        done
                        decl="${decl:0:cut}"
                    fi
                    for ((i = 0; i < ${#decl}; i++)); do
                        if [[ "${decl:i:1}" == "[" ]]; then decl="${decl:0:i}"; break; fi
                    done
                    if [[ -z "$decl" ]]; then
                        sym=""
                    else
                        last="${decl: -1}"
                        if [[ "$last" == " " || "$last" == $'\t' || "$last" == "*" || "$last" == "&" ]]; then
                            sym=""
                        else
                            idx=-1
                            for ((i = 0; i < ${#decl}; i++)); do
                                ch="${decl:i:1}"
                                if [[ "$ch" == " " || "$ch" == $'\t' || "$ch" == "*" || "$ch" == "&" ]]; then idx=$i; fi
                            done
                            sym="${decl:idx+1}"
                        fi
                    fi
                    if [[ -n "$sym" && -z "${allow[$sym]+x}" ]]; then
                        printf 'gate17:%s:%s\t%s:%d: un-keyed mutable __device__ global %s\n' "$rel" "$sym" "$rel" "$FNR" "$sym"
                    fi
                fi
            else
                for asym in "${allow_list[@]}"; do
                    cand="(^|[^A-Za-z0-9_])${asym}([^A-Za-z0-9_]|$)"
                    if [[ "$clean" =~ $cand && ! "$clean" =~ $re_cgsa ]]; then
                        printf 'gate17:%s:%s\t%s:%d: direct access to backing symbol %s outside cudaGetSymbolAddress\n' "$rel" "$asym" "$rel" "$FNR" "$asym"
                    fi
                done
            fi
        done < "$f"
    done
}

# Gate 17: Whole-repo multi-stream CUDA __device__ globals & ws_ptrs isolation
check_gate_17_stream_isolated_device_globals() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 17: missing ${kernels_dir}" >&2
        return 1
    fi

    local -a files=()
    _es_collect_sorted_files files "${kernels_dir}" -1 '*.cu' '*.cuh'

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 17: scanned 0 files under kernels/cuda/" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter -P 'ws_ptrs|^[ \t]*(static[ \t]+)?__device__[ \t]+(?!(?:__forceinline__|__inline__|__constant__|const\b|constexpr\b))|g_had_x_scratch|g_exl3_splitk_buf|g_exl3_splitk_done|g_mma_splitk_buf|g_mma_splitk_done|g_fp8_scale_buf|g_wide_splitk_buf|g_wide_splitk_done|g_nc_splitk_buf|g_nc_splitk_done|g_nc_gemm_row_exp|g_lm_argmax_val|g_lm_argmax_idx|g_dense_splitk_f32' cand_files "${files[@]}" || return 1

    local hits=""
    hits="$(_es_parallel_scan _es_gate17_scan "${root}" "${cand_files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate17" \
        "Gate 17: un-keyed mutable __device__ globals / per-device-only ws_ptrs[16]"
}

# Gate 18 scanner: prints violation lines and returns 1 if any.
_es_gate18_scan() {
    local root="$1"; shift
    local f rel raw clean
    local FNR depth=0 tf_line=0 tf_depth=0 fails=0 opens closes new_depth
    local re_tf='__threadfence[[:blank:]]*\([[:blank:]]*\)'
    local re_tfb='__threadfence_block[[:blank:]]*\('
    local re_atom='atom\.[A-Za-z0-9_.]*\.gpu([^A-Za-z0-9_]|$)'
    local re_nc='(^|[^A-Za-z0-9_])nc_atom_add_acq_rel_gpu[[:blank:]]*\('
    local re_wide='(^|[^A-Za-z0-9_])wide_atom_add_acq_rel_gpu[[:blank:]]*\('
    local re_mma='(^|[^A-Za-z0-9_])es_mma_atom_add_acq_rel_gpu[[:blank:]]*\('
    local lbrace='{' rbrace='}'
    for f in "$@"; do
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _es_cb=0; FNR=0; depth=0; tf_line=0; tf_depth=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            if (( tf_line > 0 && (FNR - tf_line) > 40 )); then tf_line=0; fi
            if [[ "$clean" =~ $re_tf ]]; then tf_line=0; fi
            if [[ "$clean" =~ $re_tfb ]]; then tf_line=$FNR; tf_depth=$depth; fi
            if (( tf_line > 0 )) && { [[ "$clean" =~ $re_atom ]] || [[ "$clean" =~ $re_nc ]] || [[ "$clean" =~ $re_wide ]] || [[ "$clean" =~ $re_mma ]]; }; then
                printf '    %s:%d: __threadfence_block() at line %d precedes GPU-scope atomic (use __threadfence())\n' "$rel" "$FNR" "$tf_line"
                fails=$((fails + 1))
                tf_line=0
            fi
            _es_count "$clean" "$lbrace"; opens=$_es_count
            _es_count "$clean" "$rbrace"; closes=$_es_count
            new_depth=$((depth + opens - closes))
            (( new_depth < 0 )) && new_depth=0
            if (( tf_line > 0 && new_depth < tf_depth )); then tf_line=0; fi
            depth=$new_depth
        done < "$f"
    done
    (( fails > 0 )) && return 1
    return 0
}

# Gate 18: Whole-repo GPU-scope __threadfence() before GPU-scope atomics (0 debt)
check_gate_18_gpu_fence_before_gpu_atomic() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 18: missing ${kernels_dir}" >&2
        return 1
    fi

    local -a files=()
    _es_collect_sorted_files files "${kernels_dir}" -1 '*.cu' '*.cuh'

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 18: scanned 0 files under ${kernels_dir}" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter '__threadfence_block' cand_files "${files[@]}" || return 1

    local bad=""
    if ! bad="$(_es_parallel_scan _es_gate18_scan "${root}" "${cand_files[@]}")"; then
        echo "  [FAIL] Gate 18: __threadfence_block() precedes GPU-scope atomic:" >&2
        printf '%s\n' "${bad}" >&2
        return 1
    fi
    return 0
}

# Gate 19 target checker helper state and callbacks.
_g19_finish_target() {
    if [[ "${_g19_cur}" == "bin/libes_kernels.so" ]]; then
        _g19_seen_so=1
        if [[ ! "${_g19_body}" =~ xargs[[:blank:]]+-P ]]; then
            printf '    Makefile: bin/libes_kernels.so (nc-spill-gate) missing xargs -P\n'
            _g19_fails=$((_g19_fails + 1))
        fi
        if [[ ! "${_g19_body}" =~ \.tmp ]] || [[ ! "${_g19_body}" =~ mv[[:blank:]]+-f ]]; then
            printf '    Makefile: bin/libes_kernels.so missing atomic .tmp + mv -f link\n'
            _g19_fails=$((_g19_fails + 1))
        fi
    elif [[ "${_g19_cur}" == '$(OUT_BIN)' || "${_g19_cur}" == "bin/engine-synthesis" ]]; then
        _g19_seen_bin=1
        if [[ ! "${_g19_body}" =~ \.tmp ]] || [[ ! "${_g19_body}" =~ mv[[:blank:]]+-f ]]; then
            printf '    Makefile: bin/engine-synthesis ($(OUT_BIN)) missing atomic .tmp + mv -f link\n'
            _g19_fails=$((_g19_fails + 1))
        fi
    elif [[ "${_g19_cur}" == "check-c" ]]; then
        _g19_seen_cc=1
        if [[ ! "${_g19_body}" =~ xargs[[:blank:]]+-P ]]; then
            printf '    Makefile: check-c missing xargs -P\n'
            _g19_fails=$((_g19_fails + 1))
        fi
    elif [[ "${_g19_cur}" == "test-cuda" ]]; then
        _g19_seen_tc=1
        if [[ ! "${_g19_body}" =~ xargs[[:blank:]]+-P ]]; then
            printf '    Makefile: test-cuda missing xargs -P\n'
            _g19_fails=$((_g19_fails + 1))
        fi
    elif [[ "${_g19_cur}" == "test-model-gpu" ]]; then
        _g19_seen_tmg=1
        if [[ ! "${_g19_body}" =~ xargs[[:blank:]]+-P ]]; then
            printf '    Makefile: test-model-gpu missing xargs -P\n'
            _g19_fails=$((_g19_fails + 1))
        fi
    fi
}

_g19_target_checks() {
    local mk="$1" line
    local re_target='^[A-Za-z0-9_.$()/-]+:([^=]|$)'
    _g19_cur=""; _g19_body=""; _g19_seen_so=0; _g19_seen_bin=0; _g19_seen_cc=0; _g19_seen_tc=0; _g19_seen_tmg=0; _g19_fails=0
    if [[ ! -r "$mk" ]]; then
        printf '    Makefile: cannot read %s\n' "$mk"
        return 1
    fi
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        if [[ "$line" =~ $re_target ]]; then
            _g19_finish_target
            _g19_cur="$line"
            _g19_cur="${_g19_cur%%:*}"
            _g19_body=""
        elif [[ -n "$_g19_cur" && "$line" == $'\t'* ]]; then
            _g19_body+=$'\n'"$line"
        elif [[ -n "$_g19_cur" && ! "$line" =~ ^[[:blank:]]*$ && "$line" != \#* ]]; then
            _g19_finish_target
            _g19_cur=""
            _g19_body=""
        fi
    done < "$mk"
    _g19_finish_target
    if (( _g19_seen_so == 0 )); then printf '    Makefile: missing target bin/libes_kernels.so\n'; _g19_fails=$((_g19_fails + 1)); fi
    if (( _g19_seen_bin == 0 )); then printf '    Makefile: missing target $(OUT_BIN) / bin/engine-synthesis\n'; _g19_fails=$((_g19_fails + 1)); fi
    if (( _g19_seen_cc == 0 )); then printf '    Makefile: missing target check-c\n'; _g19_fails=$((_g19_fails + 1)); fi
    if (( _g19_seen_tc == 0 )); then printf '    Makefile: missing target test-cuda\n'; _g19_fails=$((_g19_fails + 1)); fi
    if (( _g19_seen_tmg == 0 )); then printf '    Makefile: missing target test-model-gpu\n'; _g19_fails=$((_g19_fails + 1)); fi
    (( _g19_fails > 0 )) && return 1
    return 0
}

# Gate 19: Parallel/atomic/zero-bypass Makefile
check_gate_19_makefile_parallel_atomic() {
    local root="$1"
    local mk="${root}/Makefile"
    if [[ ! -f "${mk}" ]]; then
        echo "  [FAIL] Gate 19: missing ${mk}" >&2
        return 1
    fi
    if [[ ! -r "${mk}" ]]; then
        echo "  [FAIL] Gate 19: cannot read ${mk}" >&2
        return 1
    fi

    local errs="" line
    local has_makeflags=0
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ ^[[:space:]]*MAKEFLAGS[[:space:]]*\+=[[:space:]]*-j ]]; then
            has_makeflags=1
            break
        fi
    done < "${mk}"
    if (( has_makeflags == 0 )); then
        errs+="    Makefile: missing MAKEFLAGS += -j parallel default"$'\n'
    fi

    local re_bypass2='(^|[^A-Za-z0-9_])[A-Z0-9_]*SKIP_[A-Z0-9_]*'
    local re_skipcnt='SKIP_CNT([^A-Za-z0-9_]|$)'
    local lineno=0 bh
    while IFS= read -r line || [[ -n "$line" ]]; do
        lineno=$((lineno + 1))
        if [[ "$line" =~ ^[[:space:]]*[^#] ]] && [[ "$line" =~ $re_bypass2 ]] && [[ ! "$line" =~ $re_skipcnt ]]; then
            errs+="    Makefile:${lineno}:${line}: forbidden gate bypass flag"$'\n'
        fi
    done < "${mk}"

    if [[ -d "${root}/scripts" ]]; then
        if command -v rg >/dev/null 2>&1; then
            local rg_rc=0 rg_hits=""
            rg_hits="$(rg -n --glob '*.sh' --glob '!*self_test*' --glob '!*selftest*' --glob '!runtime_safety_gates.sh' \
                '(^|[^A-Za-z0-9_])[A-Z0-9_]*SKIP_[A-Z0-9_]*' "${root}/scripts")" || rg_rc=$?
            if (( rg_rc >= 2 )); then
                errs+="    scripts/: rg bypass scan failed (rc=${rg_rc})"$'\n'
            elif (( rg_rc == 0 )) && [[ -n "${rg_hits}" ]]; then
                local rline rrel rrest rln rtxt
                while IFS= read -r rline || [[ -n "${rline}" ]]; do
                    [[ -n "${rline}" ]] || continue
                    rrel="${rline%%:*}"
                    rrest="${rline#*:}"
                    rln="${rrest%%:*}"
                    rtxt="${rrest#*:}"
                    rrel="${rrel#"$root"/}"
                    if [[ "${rtxt}" =~ ^[[:space:]]*[^#] ]] && [[ ! "${rtxt}" =~ $re_skipcnt ]]; then
                        errs+="    ${rrel}:${rln}:${rtxt}: forbidden SKIP_* bypass flag in script"$'\n'
                    fi
                done <<< "${rg_hits}"
            fi
        else
            local -a sh_files=()
            _es_collect_sorted_files sh_files "${root}/scripts" -1 '*.sh'
            local f rel
            for f in "${sh_files[@]}"; do
                rel="${f#"$root"/}"
                case "${f##*/}" in
                    *self_test*|*selftest*|runtime_safety_gates.sh) continue ;;
                esac
                if [[ ! -r "$f" ]]; then continue; fi
                lineno=0
                while IFS= read -r line || [[ -n "$line" ]]; do
                    lineno=$((lineno + 1))
                    if [[ "$line" =~ ^[[:space:]]*[^#] ]] && [[ "$line" =~ $re_bypass2 ]] && [[ ! "$line" =~ $re_skipcnt ]]; then
                        errs+="    ${rel}:${lineno}:${line}: forbidden SKIP_* bypass flag in script"$'\n'
                    fi
                done < "$f"
            done
        fi
    fi

    local target_checks=""
    if ! target_checks="$(_g19_target_checks "${mk}")"; then
        errs+="${target_checks}"$'\n'
    fi

    if [[ -n "${errs}" ]]; then
        echo "  [FAIL] Gate 19: Makefile serial, non-atomic, or bypass regression:" >&2
        printf '%s' "${errs}" >&2
        return 1
    fi
    return 0
}

# Gate 20 state and helpers.
declare -A _g20_local_ptrs=() _g20_static_ptrs=()
_g20_reset_fn() {
    _g20_in_fn=0; _g20_fn_has_malloc=0; _g20_fn_has_pinned=0; _g20_fn_has_retired=0; _g20_fn_name=""
    _g20_n_frees=0; _g20_free_line=(); _g20_free_arg=(); _g20_free_persistent=()
    _g20_local_ptrs=(); _g20_static_ptrs=(); _g20_err_sp=0; _g20_in_err_if=0; _g20_in_err_single=0
    _g20_err_stack=()
}

_g20_is_persistent() {
    local a="$1"
    _es_trim "$a"; a="${_es_trimmed}"
    while [[ "$a" =~ $_ES_RE_PARENS ]]; do a="${a:${#BASH_REMATCH[0]}}"; done
    if [[ "$a" =~ $_ES_RE_PIN ]]; then return 0; fi
    if [[ -n "$a" && -n "${_g20_static_ptrs[$a]+x}" ]]; then return 0; fi
    if [[ -n "$a" && -n "${_g20_local_ptrs[$a]+x}" ]]; then return 1; fi
    return 0
}

_g20_finish_fn() {
    local nm i arg
    if (( _g20_fn_has_malloc && _g20_n_frees > 0 )); then
        nm="${_g20_fn_name:-<fn>}"
        for ((i = 1; i <= _g20_n_frees; i++)); do
            arg="${_g20_free_arg[i]}"
            if [[ "${_g20_free_persistent[i]}" == "1" ]] || _g20_is_persistent "$arg"; then
                if ! (( _g20_fn_has_pinned && _g20_fn_has_retired )); then
                    printf 'gate20:%s:%s\t%s:%d: cudaFree(%s) in resizable scratch function %s without pinned_by_graph/retired protection\n' \
                        "${_g20_rel}" "$nm" "${_g20_rel}" "${_g20_free_line[i]}" "$arg" "$nm"
                fi
            fi
        done
    fi
    _g20_reset_fn
}

_g20_record_ptr_decls() {
    local stmt="$1" is_stat=0 rest tok m
    local re_skip='^[[:blank:]]*(if|for|while|switch|return|else|case|sizeof|alignof)([^A-Za-z0-9_]|$)'
    local re_static='(^|[^A-Za-z0-9_])static([^A-Za-z0-9_]|$)'
    local re_ptr='\*[[:blank:]]*[A-Za-z_][A-Za-z0-9_]*'
    local re_decl1='^[[:blank:]]*(static[[:blank:]]+|const[[:blank:]]+|volatile[[:blank:]]+|unsigned[[:blank:]]+|signed[[:blank:]]+|struct[[:blank:]]+)*[A-Za-z_][A-Za-z0-9_:<>]*[[:blank:]]*[*]+[[:blank:]]*[A-Za-z_]'
    local re_decl2='^[[:blank:]]*(static[[:blank:]]+|const[[:blank:]]+|volatile[[:blank:]]+|unsigned[[:blank:]]+|signed[[:blank:]]+|struct[[:blank:]]+)*[A-Za-z_][A-Za-z0-9_:<>]*[[:blank:]]+[*][[:blank:]]*[A-Za-z_]'
    [[ "$stmt" =~ $re_skip ]] && return 0
    [[ "$stmt" =~ $re_static ]] && is_stat=1
    [[ "$stmt" =~ $re_ptr ]] || return 0
    if [[ "$stmt" =~ cudaFree[[:blank:]]*\( ]] || [[ "$stmt" =~ cudaMalloc[[:blank:]]*\( ]]; then return 0; fi
    if ! [[ "$stmt" =~ $re_decl1 ]] && ! [[ "$stmt" =~ $re_decl2 ]]; then return 0; fi
    rest="$stmt"
    while [[ "$rest" =~ $re_ptr ]]; do
        m="${BASH_REMATCH[0]}"
        tok="${m:1}"
        while [[ "$tok" == " "* || "$tok" == $'\t'* ]]; do tok="${tok:1}"; done
        if [[ -n "$tok" && "$tok" != "const" && "$tok" != "volatile" && "$tok" != "restrict" ]]; then
            if (( is_stat )); then _g20_static_ptrs["$tok"]=1; else _g20_local_ptrs["$tok"]=1; fi
        fi
        rest="${rest#*"$m"}"
    done
}

# Gate 20 scanner: prints gate20 hit lines.
_es_gate20_scan() {
    local root="$1"; shift
    local f rel raw clean code tmp_sig
    local FNR depth=0 prev_sig="" opens closes new_depth
    local re_ns='^[[:blank:]]*namespace([^A-Za-z0-9_]|$)'
    local re_hash='^[[:blank:]]*#'
    local re_struct='^[[:blank:]]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)'
    local re_dq='"([^"\\]|\\.)*"'
    local re_pinned1='pinned_by_graph'
    local re_pinned2='(^|[^A-Za-z0-9_])pinned([^A-Za-z0-9_]|$)'
    local re_if1='if[[:blank:]]*\([^;]*(cudaMalloc|cudaDeviceSynchronize|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[^;]*!=[[:blank:]]*cudaSuccess'
    local re_if2='if[[:blank:]]*\([^;]*(^|[^A-Za-z0-9_])err[[:blank:]]*!=[[:blank:]]*cudaSuccess'
    local re_if3='if[[:blank:]]*\([^;]*(cudaMalloc|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[[:blank:]]*\('
    local re_if3b='\)[[:blank:]]*\{'
    local re_cudafree='cudaFree[[:blank:]]*\([^)]*\)'
    local lbrace='{' rbrace='}'
    _g20_reset_fn
    for f in "$@"; do
        if (( _g20_in_fn )); then _g20_finish_fn; fi
        _es_cb=0; depth=0; prev_sig=""; _g20_reset_fn
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _g20_rel="$rel"; FNR=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            _es_blank_matches "$clean" "$re_dq" '""'; code="$_es_blank_out"
            if (( depth == 0 )); then
                if [[ "$code" =~ $re_hash || "$code" =~ $re_ns ]]; then
                    :
                elif [[ "$code" == *"("* && ! "$code" =~ $_ES_RE_SEMI ]]; then
                    tmp_sig="$code"
                    if [[ "$tmp_sig" == *"{"* ]]; then tmp_sig="${tmp_sig%%"{"*}"; fi
                    if [[ "$tmp_sig" =~ [A-Za-z_][A-Za-z0-9_]*[[:blank:]]*\( ]]; then
                        prev_sig="${BASH_REMATCH[0]}"
                        prev_sig="${prev_sig%(*}"
                        while [[ "$prev_sig" == *" " || "$prev_sig" == *$'\t' ]]; do prev_sig="${prev_sig%?}"; done
                    fi
                fi
            fi
            _es_count "$code" "$lbrace"; opens=$_es_count
            _es_count "$code" "$rbrace"; closes=$_es_count
            new_depth=$((depth + opens - closes))
            if (( depth == 0 && opens > 0 )) && [[ -n "$prev_sig" ]] && [[ ! "$code" =~ $re_struct ]]; then
                _g20_reset_fn; _g20_in_fn=1; _g20_fn_name="$prev_sig"; prev_sig=""
            fi
            if (( _g20_in_fn )); then
                if [[ "$code" =~ cudaMalloc[[:blank:]]*\( ]]; then _g20_fn_has_malloc=1; fi
                if [[ "$code" =~ $re_pinned1 || "$code" =~ $re_pinned2 ]]; then _g20_fn_has_pinned=1; fi
                if [[ "$code" =~ retired || "$code" =~ Retired ]]; then _g20_fn_has_retired=1; fi
                if [[ "$code" =~ $re_if1 || "$code" =~ $re_if2 ]]; then
                    if (( opens > 0 )); then
                        _g20_err_sp=$((_g20_err_sp + 1)); _g20_err_stack[_g20_err_sp]=$((depth + 1))
                    else
                        _g20_in_err_single=1
                    fi
                elif [[ "$code" =~ $re_if3 ]] && [[ ! "$code" =~ $re_if3b ]]; then
                    _g20_in_err_if=1
                elif (( _g20_in_err_if )); then
                    if [[ "$code" =~ $_ES_RE_NCUDA ]]; then _g20_in_err_if=2; fi
                    if (( opens > 0 )); then
                        if (( _g20_in_err_if == 2 )); then
                            _g20_err_sp=$((_g20_err_sp + 1)); _g20_err_stack[_g20_err_sp]=$((depth + 1))
                        fi
                        _g20_in_err_if=0
                    elif [[ "$code" =~ $_ES_RE_SEMI ]]; then
                        _g20_in_err_if=0
                    fi
                fi
                _g20_record_ptr_decls "$code"
                if [[ "$code" =~ cudaFree[[:blank:]]*\( ]]; then
                    local in_err=0 rest arg call
                    if (( _g20_err_sp > 0 || _g20_in_err_single )); then in_err=1; fi
                    rest="$code"
                    while [[ "$rest" =~ $re_cudafree ]]; do
                        call="${BASH_REMATCH[0]}"
                        arg="$call"
                        if [[ "$arg" =~ ^cudaFree[[:blank:]]*\( ]]; then arg="${arg:${#BASH_REMATCH[0]}}"; fi
                        if [[ "$arg" == *")" ]]; then arg="${arg%?}"; fi
                        _es_trim "$arg"; arg="${_es_trimmed}"
                        if (( ! in_err )); then
                            _g20_n_frees=$((_g20_n_frees + 1))
                            _g20_free_line[_g20_n_frees]="$FNR"
                            _g20_free_arg[_g20_n_frees]="$arg"
                            if _g20_is_persistent "$arg"; then _g20_free_persistent[_g20_n_frees]=1; else _g20_free_persistent[_g20_n_frees]=0; fi
                        fi
                        rest="${rest#*"$call"}"
                    done
                fi
                if (( _g20_in_err_single )) && [[ "$code" =~ $_ES_RE_SEMI ]] && (( opens == 0 )); then _g20_in_err_single=0; fi
                while (( _g20_err_sp > 0 && new_depth < _g20_err_stack[_g20_err_sp] )); do _g20_err_sp=$((_g20_err_sp - 1)); done
            fi
            depth=$new_depth
            if (( depth <= 0 )); then depth=0; if (( _g20_in_fn )); then _g20_finish_fn; fi; fi
        done < "$f"
    done
    if (( _g20_in_fn )); then _g20_finish_fn; fi
}

# Gate 20: Whole-repo resizable CUDA scratch graph-lifetime retire
check_gate_20_cuda_scratch_graph_retire() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 20: missing ${kernels_dir}" >&2
        return 1
    fi

    local -a files=()
    _es_collect_sorted_files files "${kernels_dir}" -1 '*.cu'

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 20: scanned 0 .cu files under kernels/cuda/" >&2
        return 1
    fi

    local -a cand1=() cand_files=()
    _es_rg_prefilter 'cudaFree[[:space:]]*\(' cand1 "${files[@]}" || return 1
    _es_rg_prefilter 'cudaMalloc[[:space:]]*\(' cand_files "${cand1[@]}" || return 1

    local hits=""
    hits="$(_es_parallel_scan _es_gate20_scan "${root}" "${cand_files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate20" \
        "Gate 20: un-pinned cudaFree() in resizable CUDA scratch function"
}

# Gate 21 scanner.
_es_gate21_is_excluded_fn() {
    local name="$1"
    [[ "$name" == free_nemochonk* ]] && return 0
    [[ "$name" == free_nc_* ]] && return 0
    case "$name" in nc_free_dev|nc_free_ptr_table_ref|nc_grow_dsa_buffer) return 0 ;; esac
    return 1
}

_es_gate21_scan() {
    local root="$1"; shift
    local f rel raw clean code sig
    local FNR depth=0 fn_name="" fn_has_invalidate=0 err_sp=0 nm
    local opens closes new_depth
    local re_fn='^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+'
    local re_dq='"([^"\\]|\\.)*"'
    local re_sq="'([^'\\\\]|\\\\.)*'"
    local re_or='(^|[^A-Za-z0-9_])or[[:blank:]]*\{'
    local re_rc_if='if[[:blank:]]+rc[[:blank:]]*!=[[:blank:]]*0[[:blank:]]*\{'
    local lbrace='{' rbrace='}'
    local -a err_stack=()
    for f in "$@"; do
        _es_cb=0; FNR=0; depth=0; fn_name=""; fn_has_invalidate=0; err_sp=0; err_stack=()
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            code="$clean"
            _es_blank_matches "$code" "$re_sq" "''"; code="$_es_blank_out"
            _es_blank_matches "$code" "$re_dq" '""'; code="$_es_blank_out"
            if (( depth == 0 )) && [[ "$code" =~ $re_fn ]]; then
                if [[ "$code" =~ ^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+ ]]; then
                    sig="${code:${#BASH_REMATCH[0]}}"
                else
                    sig="$code"
                fi
                if [[ "$sig" =~ $_ES_RE_RECV ]]; then sig="${sig:${#BASH_REMATCH[0]}}"; fi
                if [[ "$sig" == *"("* ]]; then sig="${sig%%"("*}"; fi
                _es_trim "$sig"; fn_name="${_es_trimmed}"
                fn_has_invalidate=0; err_sp=0
            fi
            _es_count "$code" "$lbrace"; opens=$_es_count
            _es_count "$code" "$rbrace"; closes=$_es_count
            new_depth=$((depth + opens - closes))
            if [[ "$code" =~ $re_or || "$code" =~ $re_rc_if ]]; then
                err_sp=$((err_sp + 1)); err_stack[err_sp]=$((depth + 1))
            fi
            if [[ "$code" =~ invalidate_captured || "$code" =~ invalidate_nc_graphs_before_free ]]; then fn_has_invalidate=1; fi
            if [[ "$code" =~ cuda\.free_device[[:blank:]]*\( ]]; then
                nm="${fn_name:-<fn>}"
                if ! _es_gate21_is_excluded_fn "$fn_name" && (( err_sp == 0 && ! fn_has_invalidate )); then
                    printf 'gate21:%s:%s\t%s:%d: cuda.free_device() in %s without preceding invalidate_captured/invalidate_nc_graphs_before_free\n' "$rel" "$nm" "$rel" "$FNR" "$nm"
                fi
            fi
            while (( err_sp > 0 && new_depth < err_stack[err_sp] )); do err_sp=$((err_sp - 1)); done
            depth=$new_depth
            if (( depth <= 0 )); then depth=0; fn_name=""; fn_has_invalidate=0; err_sp=0; fi
        done < "$f"
    done
}

# Gate 21: Whole-repo V cuda.free_device() graph invalidation
check_gate_21_v_free_device_graph_invalidate() {
    local root="$1"
    local model_dir="${root}/src/model"
    if [[ ! -d "${model_dir}" ]]; then
        echo "  [FAIL] Gate 21: missing ${model_dir}" >&2
        return 1
    fi

    local -a all_files=() files=()
    _es_collect_sorted_files all_files "${model_dir}" 1 '*.v'
    local f
    for f in "${all_files[@]}"; do
        [[ "${f##*/}" == *_test.v ]] && continue
        files+=("$f")
    done

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 21: scanned 0 prod src/model/*.v files" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter 'cuda\.free_device[[:space:]]*\(' cand_files "${files[@]}" || return 1

    local hits=""
    hits="$(_es_parallel_scan _es_gate21_scan "${root}" "${cand_files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate21" \
        "Gate 21: un-invalidated cuda.free_device() in src/model/*.v"
}

# Gate 22 scanner.
_es_gate22_scan() {
    local root="$1"; shift
    local f rel raw c trimmed
    local n_lines=0 n_circ=0 fails=0
    local -a lines=() circ_ln=() circ_txt=()
    local i j lo hi has_ref
    local re_circ='(^|[^A-Za-z0-9_])assert[[:blank:]]+.*after[A-Za-z0-9_]*[[:blank:]]*==[[:blank:]]*.*before[A-Za-z0-9_]*'
    local re_assert='(assert|EXPECT|CHECK)'
    local re_ref='(ref|oracle|seq|v_last|vssm|verify_|rel_l2|max_err|!=)'
    local cur_rel=""
    _es_gate22_flush() {
        local i j lo hi has_ref
        for ((i = 1; i <= n_circ; i++)); do
            lo=$((circ_ln[i] - 20)); (( lo < 1 )) && lo=1
            hi=$((circ_ln[i] + 20)); (( hi > n_lines )) && hi=$n_lines
            has_ref=0
            for ((j = lo; j <= hi; j++)); do
                (( j == circ_ln[i] )) && continue
                if [[ "${lines[j]}" =~ $re_assert && "${lines[j]}" =~ $re_ref ]]; then has_ref=1; break; fi
            done
            if (( ! has_ref )); then
                printf '    %s:%d: circular assert without independent reference oracle nearby: %s\n' "$cur_rel" "${circ_ln[i]}" "${circ_txt[i]}"
                fails=$((fails + 1))
            fi
        done
        n_lines=0; n_circ=0; lines=(); circ_ln=(); circ_txt=()
    }
    for f in "$@"; do
        if [[ -n "$cur_rel" ]]; then _es_gate22_flush; fi
        cur_rel="$f"
        if [[ "$cur_rel" == "$root/"* ]]; then cur_rel="${cur_rel#"$root"/}"; fi
        _es_cb=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; c="$_es_clean"
            n_lines=$((n_lines + 1))
            lines[n_lines]="$c"
            if [[ "$c" =~ $re_circ ]]; then
                _es_trim "$raw"; trimmed="${_es_trimmed}"
                n_circ=$((n_circ + 1))
                circ_ln[n_circ]=$n_lines
                circ_txt[n_circ]="$trimmed"
            fi
        done < "$f"
    done
    if [[ -n "$cur_rel" ]]; then _es_gate22_flush; fi
    (( fails > 0 )) && return 1
    return 0
}

_es_file_has_re() {
    local file="$1" re="$2" line
    [[ -r "$file" ]] || return 2
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ $re ]]; then return 0; fi
    done < "$file"
    return 1
}

_es_file_has_re_ci() {
    local file="$1" re="$2" line
    [[ -r "$file" ]] || return 2
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line,,}"
        if [[ "$line" =~ $re ]]; then return 0; fi
    done < "$file"
    return 1
}

# Gate 22: Independent oracle / anti-circular-test guard
check_gate_22_independent_oracle() {
    local root="$1"
    local errs=""
    local -a test_files=() src_files=() cu_files=()
    local f
    if [[ -d "${root}/src" ]]; then
        _es_collect_sorted_files src_files "${root}/src" -1 '*_gpu_test.v'
        test_files+=("${src_files[@]}")
    fi
    if [[ -d "${root}/tests/cuda" ]]; then
        _es_collect_sorted_files cu_files "${root}/tests/cuda" -1 '*.cu'
        test_files+=("${cu_files[@]}")
    fi

    if [[ "${#test_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 22: scanned 0 GPU test files under src/ and tests/cuda/" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter 'assert[[:space:]]+.*after[A-Za-z0-9_]*[[:space:]]*==[[:space:]]*.*before' cand_files "${test_files[@]}" || return 1

    local circ=""
    if ! circ="$(_es_parallel_scan _es_gate22_scan "${root}" "${cand_files[@]}")"; then
        errs+="${circ}"$'\n'
    fi

    local mtp_t="${root}/src/model/nemochonk_mtp_lifecycle_gpu_test.v"
    if [[ ! -f "${mtp_t}" ]]; then
        errs+="    missing ${mtp_t}"$'\n'
    else
        if ! _es_file_has_re_ci "${mtp_t}" 'sequential.*(reference|oracle)|independent.*oracle' ||
           ! _es_file_has_re "${mtp_t}" 'assert[[:space:]]+.*(v_last_h|vssm_last|!=|seq_|ref_)'; then
            errs+="    src/model/nemochonk_mtp_lifecycle_gpu_test.v: missing live-state vs sequential-reference oracle assertions"$'\n'
        fi
    fi

    local gdp_t="${root}/src/cuda/ffi_nemochonk_gdp_dsa_batched_gpu_test.v"
    if [[ ! -f "${gdp_t}" ]]; then
        errs+="    missing ${gdp_t}"$'\n'
    else
        if ! _es_file_has_re "${gdp_t}" 'cpu_ref|nc_gd_rel_l2_f32|rel_l2' ||
           ! _es_file_has_re "${gdp_t}" 'assert[[:space:]]+.*(ref|rel_l2)'; then
            errs+="    src/cuda/ffi_nemochonk_gdp_dsa_batched_gpu_test.v: missing live-state vs CPU/reference oracle assertions"$'\n'
        fi
    fi

    if [[ -n "${errs}" ]]; then
        echo "  [FAIL] Gate 22: independent oracle / anti-circular-test violation:" >&2
        printf '%s' "${errs}" >&2
        return 1
    fi
    return 0
}

# Gate 23 state and helpers.
_g23_reset_fn() {
    _g23_in_fn=0; _g23_fn_name=""; _g23_n_stat=0; _g23_n_matmul=0; _g23_n_locks=0
    _g23_stat_line=(); _g23_stat_sym=(); _g23_matmul_locked=()
    _g23_lock_depth=(); _g23_lock_unlocked=()
}

_g23_is_any_locked() {
    local k
    for ((k = 1; k <= _g23_n_locks; k++)); do
        if (( _g23_lock_depth[k] > 0 && ! _g23_lock_unlocked[k] )); then return 0; fi
    done
    return 1
}

_g23_finish_fn() {
    local i j any_unlk nm
    if (( _g23_n_stat > 0 && _g23_n_matmul > 0 )); then
        any_unlk=0
        for ((j = 1; j <= _g23_n_matmul; j++)); do
            if (( ! _g23_matmul_locked[j] )); then any_unlk=1; break; fi
        done
        if (( any_unlk )); then
            for ((i = 1; i <= _g23_n_stat; i++)); do
                nm="${_g23_fn_name:-<fn>}"
                printf 'gate23:%s:%s\t%s:%d: mutable static %s used in %s with matmul/cublas call outside stream-keyed slot or mutex lock\n' \
                    "${_g23_rel}" "${_g23_stat_sym[i]}" "${_g23_rel}" "${_g23_stat_line[i]}" "${_g23_stat_sym[i]}" "$nm"
            done
        fi
    fi
    _g23_reset_fn
}

# Gate 23 scanner.
_es_gate23_scan() {
    local root="$1"; shift
    local f rel raw clean code tmp_sig
    local FNR depth=0 prev_sig="" opens closes new_depth sym k
    local re_ns='^[[:blank:]]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)'
    local re_dq='"([^"\\]|\\.)*"'
    local re_lockguard='std::(lock_guard|unique_lock)[[:blank:]]*<[^>]*>[[:blank:]]*[A-Za-z_][A-Za-z0-9_]*'
    local re_unlock='\.unlock[[:blank:]]*\([[:blank:]]*\)'
    local re_lock='\.lock[[:blank:]]*\([[:blank:]]*\)'
    local re_static='(^|[^A-Za-z0-9_])static[[:blank:]]+'
    local re_const='(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)'
    local re_constexpr='(^|[^A-Za-z0-9_])constexpr([^A-Za-z0-9_]|$)'
    local re_2d='\[[^]]+\][[:blank:]]*\[[^]]+\]'
    local re_handles='(cublasHandle_t|cublasLtHandle_t|cublasLtMatmulDesc_t|cublasLtMatrixLayout_t|cublasLtMatmulPreference_t|cublasLtMatmulAlgo_t|cublasLtMatmulHeuristicResult_t|cudnnHandle_t)'
    local re_cache='[A-Za-z0-9_]*(PlanCache|LtCache|AlgoCache|DescCache)[A-Za-z0-9_]*[[:blank:]]+[A-Za-z_][A-Za-z0-9_]*[[:blank:]]*\['
    local re_matmul='(api\.matmul|cublasLtMatmul|cublasGemmEx|cublasSgemm|cublasHgemm|cublasGemmStridedBatchedEx)[[:blank:]]*\('
    local lbrace='{' rbrace='}'
    _g23_reset_fn
    for f in "$@"; do
        if (( _g23_in_fn )); then _g23_finish_fn; fi
        _es_cb=0; depth=0; prev_sig=""; _g23_reset_fn
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _g23_rel="$rel"; FNR=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            _es_blank_matches "$clean" "$re_dq" '""'; code="$_es_blank_out"
            if (( depth == 0 )) && [[ "$code" == *"("* && ! "$code" =~ $_ES_RE_SEMI ]]; then
                tmp_sig="$code"
                if [[ "$tmp_sig" == *"{"* ]]; then tmp_sig="${tmp_sig%%"{"*}"; fi
                if [[ "$tmp_sig" =~ [A-Za-z_][A-Za-z0-9_]*[[:blank:]]*\( ]]; then
                    prev_sig="${BASH_REMATCH[0]}"
                    prev_sig="${prev_sig%(*}"
                    while [[ "$prev_sig" == *" " || "$prev_sig" == *$'\t' ]]; do prev_sig="${prev_sig%?}"; done
                fi
            fi
            _es_count "$code" "$lbrace"; opens=$_es_count
            _es_count "$code" "$rbrace"; closes=$_es_count
            new_depth=$((depth + opens - closes))
            if (( depth == 0 && opens > 0 )) && [[ -n "$prev_sig" ]] && [[ ! "$code" =~ $re_ns ]]; then
                _g23_reset_fn; _g23_in_fn=1; _g23_fn_name="$prev_sig"; prev_sig=""
            fi
            if (( _g23_in_fn )); then
                if [[ "$code" =~ $re_lockguard ]]; then
                    _g23_n_locks=$((_g23_n_locks + 1))
                    _g23_lock_depth[_g23_n_locks]=$depth
                    _g23_lock_unlocked[_g23_n_locks]=0
                fi
                if [[ "$code" =~ $re_unlock ]]; then
                    for ((k = _g23_n_locks; k >= 1; k--)); do
                        if (( _g23_lock_depth[k] > 0 )); then _g23_lock_unlocked[k]=1; break; fi
                    done
                fi
                if [[ "$code" =~ $re_lock ]]; then
                    for ((k = _g23_n_locks; k >= 1; k--)); do
                        if (( _g23_lock_depth[k] > 0 )); then _g23_lock_unlocked[k]=0; break; fi
                    done
                fi
                if [[ "$code" =~ $re_static && ! "$code" =~ $re_const && ! "$code" =~ $re_constexpr && ! "$code" =~ $re_2d ]] &&
                   { [[ "$code" =~ $re_handles ]] || [[ "$code" =~ $re_cache ]]; }; then
                    tmp_sig="$code"
                    sym=""
                    # strip from first '=' or ';' (removing preceding blanks), then from first '['
                    local cut ch i
                    cut=-1
                    for ((i = 0; i < ${#tmp_sig}; i++)); do
                        ch="${tmp_sig:i:1}"
                        if [[ "$ch" == "=" || "$ch" == ";" ]]; then cut=$i; break; fi
                    done
                    if (( cut >= 0 )); then
                        while (( cut > 0 )); do
                            ch="${tmp_sig:cut-1:1}"
                            if [[ "$ch" == " " || "$ch" == $'\t' ]]; then cut=$((cut - 1)); else break; fi
                        done
                        tmp_sig="${tmp_sig:0:cut}"
                    fi
                    for ((i = 0; i < ${#tmp_sig}; i++)); do
                        if [[ "${tmp_sig:i:1}" == "[" ]]; then tmp_sig="${tmp_sig:0:i}"; break; fi
                    done
                    if [[ -z "$tmp_sig" ]]; then
                        sym=""
                    else
                        local last="${tmp_sig: -1}"
                        if [[ "$last" == " " || "$last" == $'\t' || "$last" == "*" || "$last" == "&" ]]; then
                            sym=""
                        else
                            local idx=-1
                            for ((i = 0; i < ${#tmp_sig}; i++)); do
                                ch="${tmp_sig:i:1}"
                                if [[ "$ch" == " " || "$ch" == $'\t' || "$ch" == "*" || "$ch" == "&" ]]; then idx=$i; fi
                            done
                            sym="${tmp_sig:idx+1}"
                        fi
                    fi
                    if [[ -n "$sym" ]]; then
                        _g23_n_stat=$((_g23_n_stat + 1))
                        _g23_stat_line[_g23_n_stat]=$FNR
                        _g23_stat_sym[_g23_n_stat]="$sym"
                    fi
                fi
                if [[ "$code" =~ $re_matmul ]]; then
                    _g23_n_matmul=$((_g23_n_matmul + 1))
                    if _g23_is_any_locked; then _g23_matmul_locked[_g23_n_matmul]=1; else _g23_matmul_locked[_g23_n_matmul]=0; fi
                fi
                for ((k = 1; k <= _g23_n_locks; k++)); do
                    if (( _g23_lock_depth[k] > 0 && new_depth < _g23_lock_depth[k] )); then _g23_lock_depth[k]=0; fi
                done
            fi
            depth=$new_depth
            if (( depth <= 0 )); then depth=0; if (( _g23_in_fn )); then _g23_finish_fn; fi; fi
        done < "$f"
    done
    if (( _g23_in_fn )); then _g23_finish_fn; fi
}

# Gate 23: Host-side per-device-only mutable static CUDA/cuBLAS/cuBLASLt handle/desc/plan cache guard
check_gate_23_host_static_handle_desc_guard() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 23: missing ${kernels_dir}" >&2
        return 1
    fi

    local -a files=()
    _es_collect_sorted_files files "${kernels_dir}" -1 '*.cu'

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 23: scanned 0 .cu files under kernels/cuda/" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter 'cublasHandle_t|cublasLtHandle_t|cublasLtMatmulDesc_t|cublasLtMatrixLayout_t|cublasLtMatmulPreference_t|cublasLtMatmulAlgo_t|cublasLtMatmulHeuristicResult_t|cudnnHandle_t|PlanCache|LtCache|AlgoCache|DescCache' cand_files "${files[@]}" || return 1

    local hits=""
    hits="$(_es_parallel_scan _es_gate23_scan "${root}" "${cand_files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate23" \
        "Gate 23: host static per-device-only CUDA/cuBLAS handle/descriptor/plan cache unguarded during matmul"
}

# Gate 24a scanner.
_es_gate24a_scan() {
    local root="$1"; shift
    local f rel raw c trimmed fails=0 FNR=0
    local re_swallow='(propose_|commit_|forward_|verify_)[A-Za-z0-9_]*\(.*(^|[^A-Za-z0-9_])or[[:blank:]]*\{[[:blank:]]*(\[\][A-Za-z0-9_]+\{\}|nil|false|0)?[[:blank:]]*\}'
    local re_loop='(^[[:blank:]]*|\{[[:blank:]]*|;[[:blank:]]*)(_[[:blank:]]*=[[:blank:]]*)?[A-Za-z0-9_.]*loop_guard\.push_text_and_check[[:blank:]]*\('
    for f in "$@"; do
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _es_cb=0; FNR=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; c="$_es_clean"
            [[ "$c" =~ ^[[:blank:]]*$ ]] && continue
            if [[ "$c" =~ $re_swallow ]]; then
                _es_trim "$raw"; trimmed="${_es_trimmed}"
                printf '    %s:%d: silent error swallow on critical call: %s\n' "$rel" "$FNR" "$trimmed"
                fails=$((fails + 1))
            fi
            if [[ "$c" =~ $re_loop ]]; then
                _es_trim "$raw"; trimmed="${_es_trimmed}"
                printf '    %s:%d: discarded loop_guard.push_text_and_check() result: %s\n' "$rel" "$FNR" "$trimmed"
                fails=$((fails + 1))
            fi
        done < "$f"
    done
    (( fails > 0 )) && return 1
    return 0
}

# Gate 24b scanner.
_es_gate24b_scan() {
    local root="$1"; shift
    local f rel raw c prev="" has_xml=0 has_br_open=0 has_br_close=0 fails=0
    for f in "$@"; do
        if [[ -n "$prev" ]] && (( has_xml && ! (has_br_open && has_br_close) )); then
            rel="$prev"
            if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
            printf '    %s: references <think>/</think> without handling both [THINK] and [/THINK]\n' "$rel"
            fails=$((fails + 1))
        fi
        prev="$f"; _es_cb=0; has_xml=0; has_br_open=0; has_br_close=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; c="$_es_clean"
            if [[ "$c" == *"<think>"* || "$c" == *"</think>"* ]]; then has_xml=1; fi
            if [[ "$c" == *"[THINK]"* ]]; then has_br_open=1; fi
            if [[ "$c" == *"[/THINK]"* ]]; then has_br_close=1; fi
        done < "$f"
    done
    if [[ -n "$prev" ]] && (( has_xml && ! (has_br_open && has_br_close) )); then
        rel="$prev"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        printf '    %s: references <think>/</think> without handling both [THINK] and [/THINK]\n' "$rel"
        fails=$((fails + 1))
    fi
    (( fails > 0 )) && return 1
    return 0
}

# Gate 24: Zero silent model/server swallows & canonical thinking-tag dialect guard
check_gate_24_no_swallows_and_think_dialect() {
    local root="$1"
    local errs=""

    local -a sw_files=() th_files=() d_files=()
    local d f
    for d in "${root}/src/model" "${root}/src/server"; do
        [[ -d "$d" ]] || continue
        _es_collect_sorted_files d_files "$d" 1 '*.v'
        for f in "${d_files[@]}"; do
            [[ "${f##*/}" == *_test.v ]] && continue
            sw_files+=("$f")
        done
    done
    if [[ "${#sw_files[@]}" -gt 0 ]]; then
        local -a sw_cands=()
        _es_rg_prefilter 'propose_|commit_|forward_|verify_|loop_guard\.push_text_and_check' sw_cands "${sw_files[@]}" || return 1
        local sw_hits=""
        if ! sw_hits="$(_es_parallel_scan _es_gate24a_scan "${root}" "${sw_cands[@]}")"; then
            errs+="${sw_hits}"$'\n'
        fi
    fi

    for d in "${root}/src/server" "${root}/src/cognition"; do
        [[ -d "$d" ]] || continue
        th_files=()
        _es_collect_sorted_files d_files "$d" 1 '*.v'
        for f in "${d_files[@]}"; do
            [[ "${f##*/}" == *_test.v ]] && continue
            th_files+=("$f")
        done
        if [[ "${#th_files[@]}" -gt 0 ]]; then
            local -a th_cands=()
            _es_rg_prefilter '<think>|</think>' th_cands "${th_files[@]}" || return 1
            local th_hits=""
            if ! th_hits="$(_es_parallel_scan _es_gate24b_scan "${root}" "${th_cands[@]}")"; then
                errs+="${th_hits}"$'\n'
            fi
        fi
    done

    if [[ -n "${errs}" ]]; then
        echo "  [FAIL] Gate 24: silent swallow or single-dialect thinking-tag violation:" >&2
        printf '%s' "${errs}" >&2
        return 1
    fi
    return 0
}

run_runtime_safety_gates() {
    local root="$1"
    local fails=0
    local rt_tmp
    rt_tmp="$(mktemp -d)"
    es_gates_register_tmp "${rt_tmp}"

    local -a g_fns=(
        check_gate_17_stream_isolated_device_globals
        check_gate_18_gpu_fence_before_gpu_atomic
        check_gate_19_makefile_parallel_atomic
        check_gate_20_cuda_scratch_graph_retire
        check_gate_21_v_free_device_graph_invalidate
        check_gate_22_independent_oracle
        check_gate_23_host_static_handle_desc_guard
        check_gate_24_no_swallows_and_think_dialect
    )
    local -a g_msgs=(
        "  [PASS] Gate 17: Whole-repo multi-stream CUDA __device__ globals & ws_ptrs isolation"
        "  [PASS] Gate 18: Whole-repo GPU-scope __threadfence() before GPU-scope atomics"
        "  [PASS] Gate 19: Parallel/atomic/zero-bypass Makefile (MAKEFLAGS -j, xargs -P, .tmp+mv)"
        "  [PASS] Gate 20: Whole-repo resizable CUDA scratch pins & retires graph-captured pointers"
        "  [PASS] Gate 21: Whole-repo V cuda.free_device() guarded by graph invalidation"
        "  [PASS] Gate 22: Independent oracle & anti-circular-test guard"
        "  [PASS] Gate 23: Host static per-device CUDA/cuBLAS handle/desc/plan cache guard"
        "  [PASS] Gate 24: Zero silent swallows & canonical [THINK]/<think> dialect guard"
    )
    local -a pids=()
    local i
    for ((i = 0; i < ${#g_fns[@]}; i++)); do
        (
            set +e
            "${g_fns[i]}" "${root}" >"${rt_tmp}/${i}.out" 2>"${rt_tmp}/${i}.err"
            printf '%d\n' "$?" >"${rt_tmp}/${i}.rc"
            exit 0
        ) &
        pids+=($!)
    done
    local pid
    for pid in "${pids[@]}"; do wait "${pid}"; done

    local grc
    for ((i = 0; i < ${#g_fns[@]}; i++)); do
        [[ -s "${rt_tmp}/${i}.out" ]] && cat "${rt_tmp}/${i}.out"
        [[ -s "${rt_tmp}/${i}.err" ]] && cat "${rt_tmp}/${i}.err" >&2
        grc="$(cat "${rt_tmp}/${i}.rc" 2>/dev/null || echo 1)"
        if [[ "${grc}" -eq 0 ]]; then
            echo "${g_msgs[i]}"
        else
            fails=$((fails + 1))
        fi
    done

    rm -rf "${rt_tmp}"
    return "${fails}"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" && "${1:-}" == "--self-test" ]]; then
    _rt_gate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck source=/dev/null
    source "${_rt_gate_dir}/common.sh"
    # shellcheck source=/dev/null
    source "${_rt_gate_dir}/runtime_safety_self_test.sh"
    _rt_rc=0
    run_runtime_safety_self_tests || _rt_rc=$?
    es_gates_cleanup_tmp
    exit "${_rt_rc}"
fi
