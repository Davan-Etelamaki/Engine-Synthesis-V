# runtime_safety_helpers.sh — Shared helpers and Gates 17-19 for runtime_safety_gates.sh.
# Sourced by scripts/gates/parity_runtime/runtime_safety_gates.sh.
# Scope: Whole-repo runtime safety, lifetime, oracle, and swallow gates (Gates 17-24).
# Hard-zero compliance (zero legacy baseline grandfathering).
# Pure Bash builtins implementation (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.
set -o pipefail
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
            if [[ "$rest" == *"/*"* ]]; then
                pre="${rest%%"/*"*}"
                ps=${#pre}
            fi
            if [[ "$rest" == *"//"* ]]; then
                pre="${rest%%"//"*}"
                pl=${#pre}
            fi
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
                if [[ "$b" == $p ]]; then
                    printf '%s\n' "$e"
                    break
                fi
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
            while (( j < mid )); do
                _es_sb[out]="${_es_sa[j]}"
                j=$((j + 1))
                out=$((out + 1))
            done
            while (( k < right )); do
                _es_sb[out]="${_es_sa[k]}"
                k=$((k + 1))
                out=$((out + 1))
            done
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
    if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
        jobs="$(esv_max_cpu_jobs)"
    else
        jobs=4
    fi
    (( jobs > 4 )) && jobs=4
    (( jobs < 1 )) && jobs=1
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

# Hard-zero compliance check (legacy baseline files are removed and forbidden).
# Input: stdin lines of "<prefix>:<relpath>:<symbol>\t<human detail>"
es_check_legacy_debt_baseline() {
    local root="$1"
    local prefix="$2"
    local label="$3"
    local tmp_hits
    tmp_hits="$(mktemp)"
    es_gates_register_tmp "${tmp_hits}"
    cat > "${tmp_hits}"

    if [[ -s "${tmp_hits}" ]]; then
        echo "  [FAIL] ${label} (hard-zero; legacy baseline grandfathering forbidden):" >&2
        local line detail rest
        while IFS= read -r line || [[ -n "$line" ]]; do
            if [[ "$line" == *$'\t'* ]]; then
                rest="${line#*$'\t'}"
                detail="${rest%%$'\t'*}"
            else
                detail="${line}"
            fi
            printf '    %s\n' "${detail}" >&2
        done < "${tmp_hits}"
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
            rg_hits="$(rg -n --glob '*.sh' --glob '!*self_test*' --glob '!*selftest*' --glob '!runtime_safety_gates.sh' --glob '!runtime_safety_helpers.sh' \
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
                    *self_test*|*selftest*|runtime_safety_gates.sh|runtime_safety_helpers.sh) continue ;;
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
