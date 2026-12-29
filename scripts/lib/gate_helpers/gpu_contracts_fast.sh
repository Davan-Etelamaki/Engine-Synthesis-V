# Scope: Fast LC_ALL=C awk (mawk) implementations of static GPU contract scanners
# for scripts/check_gpu_contracts.sh (Gates 5-7, 12, 17, 20, 21, 23, 24, 26a-d).
# Preserves exact check semantics, diagnostics, and fail-closed error handling while
# eliminating per-character Bash loops and per-file fork storms. Zero dynamic
# scripting interpreters; pure Bash + POSIX find/grep/awk (+ rg when available).

set -o pipefail
_GCF_AWK_COMMON='
function trim_ws(s) {
    sub(/^[ \t]+/, "", s)
    sub(/[ \t]+$/, "", s)
    return s
}
function count_ch(s, ch,    t, c) {
    t = s
    if (ch == "{") return gsub(/\{/, "{", t)
    if (ch == "}") return gsub(/\}/, "}", t)
    if (ch == "(") return gsub(/\(/, "(", t)
    if (ch == ")") return gsub(/\)/, ")", t)
    c = 0
    while (index(t, ch) > 0) {
        t = substr(t, index(t, ch) + length(ch))
        c++
    }
    return c
}
function rel_path(root, p) {
    if (index(p, root "/") == 1) return substr(p, length(root) + 2)
    return p
}
function strip_code(line, mode,    out, rest, ps, pl, p, seg, nxt, ch) {
    if (mode == 0) {
        out = ""
        rest = line
        while (length(rest) > 0) {
            if (in_block) {
                p = index(rest, "*/")
                if (p == 0) return out
                rest = substr(rest, p + 2)
                in_block = 0
                continue
            }
            ps = index(rest, "/*")
            pl = index(rest, "//")
            if (pl > 0 && (ps == 0 || pl < ps)) return out substr(rest, 1, pl - 1)
            if (ps > 0) {
                out = out substr(rest, 1, ps - 1)
                rest = substr(rest, ps + 2)
                in_block = 1
                continue
            }
            return out rest
        }
        return out
    }
    if (!in_block && !in_sq && !in_dq && index(line, "/") == 0 && index(line, "\x27") == 0 && index(line, "\"") == 0) {
        return line
    }
    out = ""
    rest = line
    while (length(rest) > 0) {
        if (in_block) {
            p = index(rest, "*/")
            if (p == 0) return out
            rest = substr(rest, p + 2)
            in_block = 0
            continue
        }
        if (in_sq) {
            if (match(rest, /^([^\x27\\]|\\.)*\x27/)) {
                if (mode == 1) out = out substr(rest, 1, RLENGTH)
                rest = substr(rest, RLENGTH + 1)
                in_sq = 0
                continue
            }
            if (mode == 1) out = out rest
            return out
        }
        if (in_dq) {
            if (match(rest, /^([^"\\]|\\.)*"/)) {
                if (mode == 1) out = out substr(rest, 1, RLENGTH)
                rest = substr(rest, RLENGTH + 1)
                in_dq = 0
                continue
            }
            if (mode == 1) out = out rest
            return out
        }
        if (!match(rest, /[\/\x27"]/)) return out rest
        p = RSTART
        ch = substr(rest, p, 1)
        if (p > 1) out = out substr(rest, 1, p - 1)
        if (ch == "/") {
            nxt = (p < length(rest)) ? substr(rest, p + 1, 1) : ""
            if (nxt == "/") return out
            if (nxt == "*") {
                in_block = 1
                rest = substr(rest, p + 2)
            } else {
                out = out "/"
                rest = substr(rest, p + 1)
            }
            continue
        }
        if (ch == "\x27") {
            in_sq = 1
            if (mode == 1) out = out ch
            rest = substr(rest, p + 1)
            continue
        }
        in_dq = 1
        if (mode == 1) out = out ch
        rest = substr(rest, p + 1)
    }
    return out
}
function blank_dq(s,    out, rest) {
    if (index(s, "\"") == 0) return s
    out = ""
    rest = s
    while (match(rest, /"([^"\\]|\\.)*"/)) {
        if (RSTART > 1) out = out substr(rest, 1, RSTART - 1)
        out = out "\"\""
        rest = substr(rest, RSTART + RLENGTH)
    }
    return out rest
}
function blank_sq(s,    out, rest) {
    if (index(s, "\x27") == 0) return s
    out = ""
    rest = s
    while (match(rest, /\x27([^\x27\\]|\\.)*\x27/)) {
        if (RSTART > 1) out = out substr(rest, 1, RSTART - 1)
        out = out "\x27\x27"
        rest = substr(rest, RSTART + RLENGTH)
    }
    return out rest
}
'

_gcf_require_readable() {
    local f
    for f in "$@"; do
        if [[ ! -r "${f}" ]]; then
            printf '    %s:0: [unreadable input]\n' "${f}"
            return 1
        fi
    done
    return 0
}

# Gate 5: single-awk PDL wait completeness across all candidate .cu files.
gcf_check_gate_5_pdl_wait_completeness() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 5: missing ${kernels_dir}" >&2
        return 1
    fi
    local -a cu_files=()
    local f=""
    if command -v rg >/dev/null 2>&1; then
        local rg_rc=0 rg_raw=""
        rg_raw="$(rg -l --fixed-strings --glob '*.cu' 'launch_kernel_pdl(' "${kernels_dir}" | LC_ALL=C sort)" || rg_rc=$?
        if (( rg_rc >= 2 )); then
            echo "  [FAIL] Gate 5: rg error rc=${rg_rc} scanning ${kernels_dir}" >&2
            return 1
        fi
        if [[ -z "${rg_raw}" ]]; then
            if ! find "${kernels_dir}" -type f -name '*.cu' -print -quit | grep -q .; then
                echo "  [FAIL] Gate 5: no .cu files found under ${kernels_dir}" >&2
                return 1
            fi
            return 0
        fi
        while IFS= read -r f; do [[ -n "${f}" ]] && cu_files+=("${f}"); done <<< "${rg_raw}"
    else
        local -a all_cu=()
        while IFS= read -r f; do [[ -n "${f}" ]] && all_cu+=("${f}"); done < <(find "${kernels_dir}" -type f -name '*.cu' | LC_ALL=C sort)
        if [[ "${#all_cu[@]}" -eq 0 ]]; then
            echo "  [FAIL] Gate 5: no .cu files found under ${kernels_dir}" >&2
            return 1
        fi
        local grc=0 graw=""
        graw="$(LC_ALL=C grep -lF 'launch_kernel_pdl(' "${all_cu[@]}")" || grc=$?
        if (( grc >= 2 )); then
            echo "  [FAIL] Gate 5: grep error rc=${grc} scanning ${kernels_dir}" >&2
            return 1
        fi
        [[ "${grc}" -eq 0 ]] || return 0
        while IFS= read -r f; do [[ -n "${f}" ]] && cu_files+=("${f}"); done <<< "${graw}"
    fi
    [[ "${#cu_files[@]}" -gt 0 ]] || return 0
    local viol="" rc=0
    viol="$(LC_ALL=C awk "${_GCF_AWK_COMMON}"'
        function flush_file(    in_gh, in_kb, ck, cdl, depth, i, s, seg, k, ch, pos, rest, j, kname) {
            if (cur_file == "" || nlines == 0) return
            in_gh = 0; in_kb = 0; ck = ""; cdl = 0; depth = 0
            delete def_line; delete has_wait
            for (i = 1; i <= nlines; i++) {
                s = lines[i]
                if (!in_kb) {
                    if (s ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                        in_gh = 1; ck = ""; cdl = i
                    }
                    if (in_gh) {
                        if (ck == "" && match(s, /(^|[^A-Za-z0-9_])void[ \t]+[A-Za-z_][A-Za-z0-9_]*/)) {
                            seg = substr(s, RSTART, RLENGTH)
                            sub(/^.*void[ \t]+/, "", seg)
                            ck = seg
                        }
                        if (index(s, ";") > 0 && index(s, "{") == 0) {
                            in_gh = 0; ck = ""; continue
                        }
                        if (index(s, "{") > 0) {
                            if (ck != "") {
                                in_kb = 1; in_gh = 0
                                if (!(ck in def_line)) { def_line[ck] = cdl; has_wait[ck] = 0 }
                                depth = 0
                            } else {
                                in_gh = 0
                            }
                        }
                    }
                }
                if (in_kb) {
                    if (s ~ /(^|[^A-Za-z0-9_])(es_pdl_wait|cudaGridDependencySynchronize)([^A-Za-z0-9_]|$)/) {
                        has_wait[ck] = 1
                    }
                    for (k = 1; k <= length(s); k++) {
                        ch = substr(s, k, 1)
                        if (ch == "{") depth++
                        else if (ch == "}") {
                            depth--
                            if (depth == 0) { in_kb = 0; ck = ""; break }
                        }
                    }
                }
            }
            for (i = 1; i <= nlines; i++) {
                s = lines[i]
                pos = index(s, "launch_kernel_pdl(")
                if (pos == 0) continue
                if (s ~ /(^|[^A-Za-z0-9_])cudaError_t[ \t]+launch_kernel_pdl\(/) continue
                rest = substr(s, pos + 18)
                j = i
                while (rest ~ /^[ \t]*$/ && j < nlines) { j++; rest = lines[j] }
                sub(/^[ \t]+/, "", rest)
                sub(/^&[ \t]*/, "", rest)
                if (match(rest, /^[A-Za-z_][A-Za-z0-9_:]*/)) {
                    kname = substr(rest, RSTART, RLENGTH)
                    sub(/^.*::/, "", kname)
                    if ((kname in def_line) && !has_wait[kname]) {
                        printf "    %s:%d: PDL-launched kernel '\''%s'\'' (defined at line %d) omits es_pdl_wait / cudaGridDependencySynchronize\n", cur_file, i, kname, def_line[kname]
                        fails++
                    }
                }
            }
        }
        FNR == 1 { flush_file(); cur_file = FILENAME; in_block = 0; nlines = 0; delete lines }
        {
            raw = $0; sub(/\r$/, "", raw)
            lines[++nlines] = strip_code(raw, 0)
        }
        END { flush_file(); if (fails > 0) exit 1 }
    ' "${cu_files[@]}" 2>&1)" || rc=$?
    if (( rc >= 2 )); then
        echo "  [FAIL] Gate 5: awk error rc=${rc}" >&2
        return 1
    fi
    if [[ "${rc}" -ne 0 ]]; then
        printf '  [FAIL] Gate 5 (Static PDL wait completeness):\n%s\n' "${viol}" >&2
        return 1
    fi
    return 0
}

# Gate 6: single-awk PDL trigger safety across all candidate .cu/.cuh files.
gcf_check_gate_6_pdl_trigger_safety() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 6: missing ${kernels_dir}" >&2
        return 1
    fi
    local -a cu_files=()
    local f=""
    if command -v rg >/dev/null 2>&1; then
        local rg_rc=0 rg_raw=""
        rg_raw="$(rg -l --glob '*.cu' --glob '*.cuh' -e 'cudaTriggerProgrammaticLaunchCompletion|es_pdl_trigger' "${kernels_dir}" | LC_ALL=C sort)" || rg_rc=$?
        if (( rg_rc >= 2 )); then
            echo "  [FAIL] Gate 6: rg error rc=${rg_rc} scanning ${kernels_dir}" >&2
            return 1
        fi
        if [[ -z "${rg_raw}" ]]; then
            if ! find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) -print -quit | grep -q .; then
                echo "  [FAIL] Gate 6: no .cu/.cuh files found under ${kernels_dir}" >&2
                return 1
            fi
            return 0
        fi
        while IFS= read -r f; do
            [[ -n "${f}" ]] || continue
            [[ "${f}" == */es_pdl.cuh || "${f}" == */gdn_common.cuh || "${f}" == */gr_mix_common.cuh || "${f}" == */sealkv_common.cuh ]] && continue
            cu_files+=("${f}")
        done <<< "${rg_raw}"
    else
        local -a all_cu=()
        while IFS= read -r f; do [[ -n "${f}" ]] && all_cu+=("${f}"); done < <(find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) | LC_ALL=C sort)
        if [[ "${#all_cu[@]}" -eq 0 ]]; then
            echo "  [FAIL] Gate 6: no .cu/.cuh files found under ${kernels_dir}" >&2
            return 1
        fi
        local grc=0 graw=""
        graw="$(LC_ALL=C grep -lE 'cudaTriggerProgrammaticLaunchCompletion|es_pdl_trigger' "${all_cu[@]}")" || grc=$?
        if (( grc >= 2 )); then
            echo "  [FAIL] Gate 6: grep error rc=${grc} scanning ${kernels_dir}" >&2
            return 1
        fi
        [[ "${grc}" -eq 0 ]] || return 0
        while IFS= read -r f; do
            [[ -n "${f}" ]] || continue
            [[ "${f}" == */es_pdl.cuh || "${f}" == */gdn_common.cuh || "${f}" == */gr_mix_common.cuh || "${f}" == */sealkv_common.cuh ]] && continue
            cu_files+=("${f}")
        done <<< "${graw}"
    fi
    [[ "${#cu_files[@]}" -gt 0 ]] || return 0
    local viol="" rc=0
    viol="$(LC_ALL=C awk "${_GCF_AWK_COMMON}"'
        function flush_file(    fn_kind, pending_kind, depth, i, s, j, guarded, prev_sync, early_ret, ns, n_open, n_close) {
            if (cur_file == "" || nlines == 0) return
            fn_kind = ""; pending_kind = ""; depth = 0
            for (i = 1; i <= nlines; i++) {
                s = lines[i]
                if (depth == 0) {
                    if (s ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) pending_kind = "global"
                    else if (s ~ /(^|[^A-Za-z0-9_])__device__([^A-Za-z0-9_]|$)/) pending_kind = "device"
                }
                if (s ~ /(^|[^A-Za-z0-9_])cudaTriggerProgrammaticLaunchCompletion[ \t]*\(/) {
                    guarded = 0
                    if (s ~ /(threadIdx\.x[ \t]*==[ \t]*0|lane[ \t]*==[ \t]*0)/) guarded = 1
                    for (j = i - 1; j >= 1 && j >= i - 3; j--) {
                        if (lines[j] ~ /(threadIdx\.x[ \t]*==[ \t]*0|lane[ \t]*==[ \t]*0)/) guarded = 1
                    }
                    prev_sync = 0
                    for (j = i - 1; j >= 1 && j >= i - 6; j--) {
                        if (lines[j] ~ /__syncthreads[ \t]*\(/) prev_sync = 1
                    }
                    early_ret = 0
                    for (j = i + 1; j <= nlines && j <= i + 4; j++) {
                        ns = trim_ws(lines[j])
                        if (ns == "" || ns ~ /^#/) continue
                        if (ns ~ /^return[ \t]*;/) { early_ret = 1; break }
                        if (ns !~ /^\}/) break
                    }
                    if (!guarded) {
                        printf "    %s:%d: unguarded cudaTriggerProgrammaticLaunchCompletion() (missing threadIdx.x == 0 / lane == 0 guard)\n", cur_file, i
                        fails++
                    }
                    if (!prev_sync && !early_ret) {
                        printf "    %s:%d: cudaTriggerProgrammaticLaunchCompletion() missing preceding __syncthreads()\n", cur_file, i
                        fails++
                    }
                }
                if (s ~ /(^|[^A-Za-z0-9_])(es_pdl_trigger(_block|_warp)?|cudaTriggerProgrammaticLaunchCompletion)[ \t]*\(/) {
                    if (fn_kind == "device") {
                        printf "    %s:%d: PDL trigger inside __device__ helper (must only trigger at end of __global__ kernel)\n", cur_file, i
                        fails++
                    }
                    for (j = i + 1; j <= nlines && j <= i + 12; j++) {
                        ns = trim_ws(lines[j])
                        if (ns == "" || ns ~ /^#/) continue
                        if (ns ~ /^\}/ || ns ~ /^return[ \t]*;/) break
                        printf "    %s:%d: statement after PDL trigger at line %d: %s\n", cur_file, i, j, ns
                        fails++
                        break
                    }
                }
                n_open = count_ch(s, "{")
                n_close = count_ch(s, "}")
                if (depth == 0 && n_open > 0 && pending_kind != "") {
                    fn_kind = pending_kind; pending_kind = ""
                } else if (depth == 0 && s ~ /;[ \t]*$/) {
                    pending_kind = ""
                }
                depth += n_open - n_close
                if (depth <= 0) { depth = 0; fn_kind = "" }
            }
        }
        FNR == 1 { flush_file(); cur_file = FILENAME; in_block = 0; nlines = 0; delete lines }
        {
            raw = $0; sub(/\r$/, "", raw)
            lines[++nlines] = strip_code(raw, 0)
        }
        END { flush_file(); if (fails > 0) exit 1 }
    ' "${cu_files[@]}" 2>&1)" || rc=$?
    if (( rc >= 2 )); then
        echo "  [FAIL] Gate 6: awk error rc=${rc}" >&2
        return 1
    fi
    if [[ "${rc}" -ne 0 ]]; then
        printf '  [FAIL] Gate 6 (Static PDL trigger safety):\n%s\n' "${viol}" >&2
        return 1
    fi
    return 0
}

# Gate 7: single-grep PDL mutable-buffer __ldg() coherency check.
gcf_check_gate_7_pdl_mutable_ldg() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 7: missing ${kernels_dir}" >&2
        return 1
    fi
    local -a pdl_files=()
    local f="" pdl_raw="" pdl_rc=0
    pdl_raw="$(LC_ALL=C grep -rl --include='*.cu' 'launch_kernel_pdl' "${kernels_dir}" | LC_ALL=C sort)" || pdl_rc=$?
    if (( pdl_rc >= 2 )); then
        echo "  [FAIL] Gate 7: grep error rc=${pdl_rc} scanning PDL files" >&2
        return 1
    fi
    if [[ -n "${pdl_raw}" ]]; then
        while IFS= read -r f; do [[ -n "${f}" ]] && pdl_files+=("${f}"); done <<< "${pdl_raw}"
    fi
    if [[ -f "${kernels_dir}/gemv/gemv_wide_common.cuh" ]]; then
        pdl_files+=("${kernels_dir}/gemv/gemv_wide_common.cuh")
    fi
    [[ "${#pdl_files[@]}" -gt 0 ]] || return 0
    local pat='__ldg[[:space:]]*\([^;)]*\b(h4|hr|h_ptr|x_k0|x0|x1|xp|X_orig|row|a_proj|b_proj|z_head|keep_a|keep_b|in_f16|gate_row|d_slots|d_expert_ids|d_weights|prev_post_f32|g_bf_norm_s_f16|sub_ptr|vp|ip|v_tail|i_tail|x4|s4|post_w)\b'
    local hits="" hrc=0
    hits="$(LC_ALL=C grep -HnE "${pat}" "${pdl_files[@]}")" || hrc=$?
    if (( hrc >= 2 )); then
        echo "  [FAIL] Gate 7: grep error rc=${hrc} scanning __ldg() hits" >&2
        return 1
    fi
    if (( hrc == 0 )) && [[ -n "${hits}" ]]; then
        local filtered="" frc=0
        filtered="$(printf '%s\n' "${hits}" | LC_ALL=C grep -vE '^[^:]+:[0-9]+:[[:space:]]*//' | head -n 20)" || frc=$?
        if (( frc >= 2 )); then
            echo "  [FAIL] Gate 7: grep error rc=${frc} filtering comments" >&2
            return 1
        fi
        if [[ -n "${filtered}" ]]; then
            echo "  [FAIL] Gate 7: non-coherent __ldg() on mutable activation/scratch buffer in PDL file:" >&2
            printf '%s\n' "${filtered}" >&2
            return 1
        fi
    fi
    return 0
}

# Gate 12: single-awk nil no-op & validate_nemochonk_weights check.
gcf_check_gate_12_no_silent_nil_noop_and_weight_validation() {
    local nc_file="$1"
    if [[ ! -f "${nc_file}" ]]; then
        echo "  [FAIL] Gate 12: missing ${nc_file}" >&2
        return 1
    fi
    local out="" rc=0
    out="$(LC_ALL=C awk -v fname="${nc_file}" '
        {
            raw = $0; sub(/\r$/, "", raw)
            s = raw; sub(/\/\/.*$/, "", s)
            if (s ~ /^[ \t]*$/) next
            if (!in_proj && s ~ /^(pub[ \t]+)?fn[ \t]+(\([^)]*\)[ \t]+)?nc_linear_proj\(/) { in_proj = 1; seen_proj = 1 }
            if (!in_load && s ~ /^(pub[ \t]+)?fn[ \t]+(\([^)]*\)[ \t]+)?load_nemochonk_weights\(/) { in_load = 1; seen_load = 1 }
            if (s ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+(\([^)]*\)[ \t]+)?validate_nemochonk_weights[ \t]*\(/) has_def = 1
            if (in_proj) {
                if (!in_nil_if && s ~ /lin\.w[ \t]*==[ \t]*unsafe[ \t]*\{[ \t]*nil[ \t]*\}/) {
                    in_nil_if = 1; ndepth = 0
                    tmp = s; gsub(/unsafe[ \t]*\{[ \t]*nil[ \t]*\}/, "", tmp)
                    if (tmp ~ /return[ \t]+0([^0-9]|$)/) nil_noop = 1
                    ndepth += gsub(/\{/, "{", tmp) - gsub(/\}/, "}", tmp)
                    if (ndepth <= 0) in_nil_if = 0
                } else if (in_nil_if) {
                    if (s ~ /return[ \t]+0([^0-9]|$)/) nil_noop = 1
                    ndepth += gsub(/\{/, "{", s) - gsub(/\}/, "}", s)
                    if (ndepth <= 0) in_nil_if = 0
                }
                if (raw ~ /^\}/) { in_proj = 0; in_nil_if = 0 }
            }
            if (in_load) {
                if (s ~ /(^|[^A-Za-z0-9_])validate_nemochonk_weights([^A-Za-z0-9_]|$)/) load_calls = 1
                if (raw ~ /^\}/) in_load = 0
            }
        }
        END {
            bad = 0
            if (!seen_proj) { printf "  [FAIL] Gate 12: missing nc_linear_proj in %s\n", fname; bad = 1 }
            else if (nil_noop) { print "  [FAIL] Gate 12: nc_linear_proj silently returns 0 when lin.w == unsafe { nil }"; bad = 1 }
            if (!has_def) { printf "  [FAIL] Gate 12: validate_nemochonk_weights is not defined in %s\n", fname; bad = 1 }
            if (!seen_load || !load_calls) { print "  [FAIL] Gate 12: load_nemochonk_weights does not call validate_nemochonk_weights"; bad = 1 }
            if (bad) exit 1
        }
    ' "${nc_file}")" || rc=$?
    if (( rc != 0 )); then
        [[ -n "${out}" ]] && printf '%s\n' "${out}" >&2
        return 1
    fi
    return 0
}

# Gate 17 fast scanner (exact parity with _es_gate17_scan).
gcf_scan_gate17() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        BEGIN {
            alist = "g_had_x_scratch g_exl3_splitk_buf g_exl3_splitk_done g_mma_splitk_buf " \
                "g_mma_splitk_done g_fp8_scale_buf g_wide_splitk_buf g_wide_splitk_done " \
                "g_nc_splitk_buf g_nc_splitk_done g_nc_gemm_row_exp g_lm_argmax_val " \
                "g_lm_argmax_idx g_dense_splitk_f32"
            na = split(alist, aarr, " ")
            for (k = 1; k <= na; k++) allow[aarr[k]] = 1
        }
        FNR == 1 { rel = rel_path(root, FILENAME); in_block = 0 }
        {
            raw = $0; sub(/\r$/, "", raw)
            clean = strip_code(raw, 0)
            if (clean ~ /^[ \t]*$/) next
            if (clean ~ /(^|[^A-Za-z0-9_])ws_ptrs[ \t]*\[[ \t]*16[ \t]*\][ \t]*(=|;|,)/) {
                printf "gate17:%s:ws_ptrs\t%s:%d: per-device-only ws_ptrs[16] (must be stream-keyed [16][MAX_STREAMS])\n", rel, rel, FNR
            }
            if (match(clean, /^[ \t]*(static[ \t]+)?__device__[ \t]+/) &&
                clean !~ /__forceinline__/ && clean !~ /__inline__/ &&
                clean !~ /(^|[^A-Za-z0-9_])__constant__([^A-Za-z0-9_]|$)/ &&
                clean !~ /(^|[^A-Za-z0-9_])constexpr([^A-Za-z0-9_]|$)/ &&
                clean !~ /(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)/ &&
                clean !~ /^[ \t]*extern[ \t]+/ &&
                clean !~ /\([ \t]*[^)]*\)[ \t]*(\{|;|const|noexcept)/) {
                tmp = substr(clean, RLENGTH + 1)
                if (tmp ~ /^[A-Za-z_][A-Za-z0-9_:*<> \t]*[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*(\[|=|;)/) {
                    decl = tmp
                    cut = 0
                    for (i = 1; i <= length(decl); i++) {
                        ch = substr(decl, i, 1)
                        if (ch == "=" || ch == ";") { cut = i; break }
                    }
                    if (cut > 0) {
                        decl = substr(decl, 1, cut - 1)
                        sub(/[ \t]+$/, "", decl)
                    }
                    bi = index(decl, "[")
                    if (bi > 0) decl = substr(decl, 1, bi - 1)
                    if (decl == "" || decl ~ /[ \t*&]$/) {
                        sym = ""
                    } else {
                        sym = decl
                        sub(/^.*[ \t*&]/, "", sym)
                    }
                    if (sym != "" && !(sym in allow)) {
                        printf "gate17:%s:%s\t%s:%d: un-keyed mutable __device__ global %s\n", rel, sym, rel, FNR, sym
                    }
                }
            } else {
                for (k = 1; k <= na; k++) {
                    asym = aarr[k]
                    if (index(clean, asym) > 0 && clean ~ ("(^|[^A-Za-z0-9_])" asym "([^A-Za-z0-9_]|$)") && clean !~ /cudaGetSymbolAddress[ \t]*\(/) {
                        printf "gate17:%s:%s\t%s:%d: direct access to backing symbol %s outside cudaGetSymbolAddress\n", rel, asym, rel, FNR, asym
                    }
                }
            }
        }
    ' "$@"
}

# Gate 20 fast scanner (exact parity with _es_gate20_scan).
gcf_scan_gate20() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        function reset_fn() {
            in_fn = 0; has_malloc = 0; has_pinned = 0; has_retired = 0; fn_name = ""
            n_frees = 0; delete free_line; delete free_arg; delete free_pers
            delete local_ptrs; delete static_ptrs
            err_sp = 0; in_err_if = 0; in_err_single = 0; delete err_stack
        }
        function is_persistent(a,    p) {
            a = trim_ws(a)
            while (match(a, /^\([^()]*\)[ \t]*/)) a = substr(a, RLENGTH + 1)
            if (a ~ /(\.|->|\[)/) return 1
            if (a != "" && (a in static_ptrs)) return 1
            if (a != "" && (a in local_ptrs)) return 0
            return 1
        }
        function finish_fn(    i, nm, arg) {
            if (has_malloc && n_frees > 0) {
                nm = (fn_name != "") ? fn_name : "<fn>"
                for (i = 1; i <= n_frees; i++) {
                    arg = free_arg[i]
                    if (free_pers[i] || is_persistent(arg)) {
                        if (!(has_pinned && has_retired)) {
                            printf "gate20:%s:%s\t%s:%d: cudaFree(%s) in resizable scratch function %s without pinned_by_graph/retired protection\n", rel, nm, rel, free_line[i], arg, nm
                        }
                    }
                }
            }
            reset_fn()
        }
        function record_ptr_decls(stmt,    is_stat, rest, tok) {
            if (stmt ~ /^[ \t]*(if|for|while|switch|return|else|case|sizeof|alignof)([^A-Za-z0-9_]|$)/) return
            is_stat = (stmt ~ /(^|[^A-Za-z0-9_])static([^A-Za-z0-9_]|$)/) ? 1 : 0
            if (stmt !~ /\*[ \t]*[A-Za-z_][A-Za-z0-9_]*/) return
            if (stmt ~ /cudaFree[ \t]*\(/ || stmt ~ /cudaMalloc[ \t]*\(/) return
            if (stmt !~ /^[ \t]*(static[ \t]+|const[ \t]+|volatile[ \t]+|unsigned[ \t]+|signed[ \t]+|struct[ \t]+)*[A-Za-z_][A-Za-z0-9_:<>]*[ \t]*\*+[ \t]*[A-Za-z_]/ &&
                stmt !~ /^[ \t]*(static[ \t]+|const[ \t]+|volatile[ \t]+|unsigned[ \t]+|signed[ \t]+|struct[ \t]+)*[A-Za-z_][A-Za-z0-9_:<>]*[ \t]+\*[ \t]*[A-Za-z_]/) return
            rest = stmt
            while (match(rest, /\*[ \t]*[A-Za-z_][A-Za-z0-9_]*/)) {
                tok = substr(rest, RSTART + 1, RLENGTH - 1)
                sub(/^[ \t]+/, "", tok)
                if (tok != "" && tok != "const" && tok != "volatile" && tok != "restrict") {
                    if (is_stat) static_ptrs[tok] = 1
                    else local_ptrs[tok] = 1
                }
                rest = substr(rest, RSTART + RLENGTH)
            }
        }
        FNR == 1 {
            if (in_fn) finish_fn()
            in_block = 0; depth = 0; prev_sig = ""; reset_fn()
            rel = rel_path(root, FILENAME)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            clean = strip_code(raw, 0)
            if (clean ~ /^[ \t]*$/) next
            code = blank_dq(clean)
            if (depth == 0) {
                if (code ~ /^[ \t]*#/ || code ~ /^[ \t]*namespace([^A-Za-z0-9_]|$)/) {
                } else if (index(code, "(") > 0 && code !~ /;[ \t]*$/) {
                    tmp_sig = code
                    bi = index(tmp_sig, "{")
                    if (bi > 0) tmp_sig = substr(tmp_sig, 1, bi - 1)
                    if (match(tmp_sig, /[A-Za-z_][A-Za-z0-9_]*[ \t]*\(/)) {
                        prev_sig = substr(tmp_sig, RSTART, RLENGTH)
                        sub(/[ \t]*\($/, "", prev_sig)
                    }
                }
            }
            opens = count_ch(code, "{")
            closes = count_ch(code, "}")
            new_depth = depth + opens - closes
            if (depth == 0 && opens > 0 && prev_sig != "" && code !~ /^[ \t]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)/) {
                reset_fn(); in_fn = 1; fn_name = prev_sig; prev_sig = ""
            }
            if (in_fn) {
                if (code ~ /cudaMalloc[ \t]*\(/) has_malloc = 1
                if (code ~ /pinned_by_graph/ || code ~ /(^|[^A-Za-z0-9_])pinned([^A-Za-z0-9_]|$)/) has_pinned = 1
                if (code ~ /retired/ || code ~ /Retired/) has_retired = 1
                if (code ~ /if[ \t]*\([^;]*(cudaMalloc|cudaDeviceSynchronize|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[^;]*!=[ \t]*cudaSuccess/ ||
                    code ~ /if[ \t]*\([^;]*(^|[^A-Za-z0-9_])err[ \t]*!=[ \t]*cudaSuccess/) {
                    if (opens > 0) { err_sp++; err_stack[err_sp] = depth + 1 }
                    else in_err_single = 1
                } else if (code ~ /if[ \t]*\([^;]*(cudaMalloc|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[ \t]*\(/ && code !~ /\)[ \t]*\{/) {
                    in_err_if = 1
                } else if (in_err_if) {
                    if (code ~ /!=[ \t]*cudaSuccess/) in_err_if = 2
                    if (opens > 0) {
                        if (in_err_if == 2) { err_sp++; err_stack[err_sp] = depth + 1 }
                        in_err_if = 0
                    } else if (code ~ /;[ \t]*$/) {
                        in_err_if = 0
                    }
                }
                record_ptr_decls(code)
                if (code ~ /cudaFree[ \t]*\(/) {
                    in_err = (err_sp > 0 || in_err_single) ? 1 : 0
                    rest = code
                    while (match(rest, /cudaFree[ \t]*\([^)]*\)/)) {
                        arg = substr(rest, RSTART, RLENGTH)
                        rest = substr(rest, RSTART + RLENGTH)
                        sub(/^cudaFree[ \t]*\(/, "", arg)
                        sub(/\)$/, "", arg)
                        arg = trim_ws(arg)
                        if (!in_err) {
                            n_frees++
                            free_line[n_frees] = FNR
                            free_arg[n_frees] = arg
                            free_pers[n_frees] = is_persistent(arg)
                        }
                    }
                }
                if (in_err_single && code ~ /;[ \t]*$/ && opens == 0) in_err_single = 0
                while (err_sp > 0 && new_depth < err_stack[err_sp]) err_sp--
            }
            depth = new_depth
            if (depth <= 0) {
                depth = 0
                if (in_fn) finish_fn()
            }
        }
        END { if (in_fn) finish_fn() }
    ' "$@"
}

# Gate 21 fast scanner (exact parity with _es_gate21_scan).
gcf_scan_gate21() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        function is_excl(nm) {
            if (index(nm, "free_nemochonk") == 1 || index(nm, "free_nc_") == 1) return 1
            return (nm == "nc_free_dev" || nm == "nc_free_ptr_table_ref" || nm == "nc_grow_dsa_buffer") ? 1 : 0
        }
        FNR == 1 {
            rel = rel_path(root, FILENAME)
            in_block = 0; depth = 0; fn_name = ""; fn_inv = 0; fn_sc = 0
            err_sp = 0; defer_sp = 0
            delete err_stack; delete defer_stack; delete defer_sync
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            clean = strip_code(raw, 0)
            if (clean ~ /^[ \t]*$/) next
            code = blank_dq(blank_sq(clean))
            if (depth == 0 && match(code, /^[ \t]*(pub[ \t]+)?fn[ \t]+/)) {
                sig = substr(code, RLENGTH + 1)
                sub(/^\([^)]*\)[ \t]*/, "", sig)
                bi = index(sig, "(")
                if (bi > 0) sig = substr(sig, 1, bi - 1)
                fn_name = trim_ws(sig); fn_inv = 0; fn_sc = 0
                err_sp = 0; defer_sp = 0
                delete err_stack; delete defer_stack; delete defer_sync
            }
            opens = count_ch(code, "{")
            closes = count_ch(code, "}")
            new_depth = depth + opens - closes
            if (code ~ /(^|[^A-Za-z0-9_])or[ \t]*\{/ || code ~ /if[ \t]+rc[ \t]*!=[ \t]*0[ \t]*\{/) {
                err_sp++; err_stack[err_sp] = depth + 1
            }
            has_defer_open = 0
            if (code ~ /(^|[^A-Za-z0-9_])defer[ \t]*\{/) {
                has_defer_open = 1
                defer_sp++
                defer_stack[defer_sp] = depth + 1
                defer_sync[defer_sp] = 0
            }
            if (err_sp == 0 && defer_sp == 0 && code ~ /cuda\.stream_create(_non_blocking)?[ \t]*\(/) {
                fn_sc = 1
            }
            if (code ~ /invalidate_captured/ || code ~ /invalidate_nc_graphs_before_free/) fn_inv = 1
            d_eff = has_defer_open ? (depth + 1) : depth
            has_sync = (code ~ /cuda\.stream_synchronize[ \t]*\(/) ? 1 : 0
            has_free = (code ~ /cuda\.free_device[ \t]*\(/) ? 1 : 0
            if (has_sync && defer_sp > 0 && err_sp == 0 && d_eff == defer_stack[defer_sp] && (!has_defer_open || opens == 1)) {
                if (!has_free || code ~ /cuda\.stream_synchronize[ \t]*\(.*cuda\.free_device[ \t]*\(/) {
                    defer_sync[defer_sp] = 1
                }
            }
            if (has_free) {
                nm = (fn_name != "") ? fn_name : "<fn>"
                private_ok = (rel == "src/model/qwen4/infra/kernel_selftest_cli.v" && index(fn_name, "kst_") == 1 && fn_sc && defer_sp > 0 && defer_sync[defer_sp]) ? 1 : 0
                if (!is_excl(fn_name) && err_sp == 0 && !fn_inv && !private_ok) {
                    printf "gate21:%s:%s\t%s:%d: cuda.free_device() in %s without preceding invalidate_captured/invalidate_nc_graphs_before_free\n", rel, nm, rel, FNR, nm
                }
            }
            if (has_sync && has_free && defer_sp > 0 && err_sp == 0 && d_eff == defer_stack[defer_sp] && (!has_defer_open || opens == 1)) {
                defer_sync[defer_sp] = 1
            }
            while (err_sp > 0 && new_depth < err_stack[err_sp]) err_sp--
            while (defer_sp > 0 && new_depth < defer_stack[defer_sp]) defer_sp--
            depth = new_depth
            if (depth <= 0) {
                depth = 0; fn_name = ""; fn_inv = 0; fn_sc = 0
                err_sp = 0; defer_sp = 0
                delete err_stack; delete defer_stack; delete defer_sync
            }
        }
    ' "$@"
}

# Gate 23 fast scanner (exact parity with _es_gate23_scan).
gcf_scan_gate23() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        function reset_fn() {
            in_fn = 0; fn_name = ""; n_stat = 0; n_mm = 0; n_locks = 0
            delete stat_ln; delete stat_sym; delete mm_locked; delete lock_d; delete lock_u
        }
        function any_locked(    k) {
            for (k = 1; k <= n_locks; k++) if (lock_d[k] > 0 && !lock_u[k]) return 1
            return 0
        }
        function finish_fn(    i, j, unlk, nm) {
            if (n_stat > 0 && n_mm > 0) {
                unlk = 0
                for (j = 1; j <= n_mm; j++) if (!mm_locked[j]) { unlk = 1; break }
                if (unlk) {
                    nm = (fn_name != "") ? fn_name : "<fn>"
                    for (i = 1; i <= n_stat; i++) {
                        printf "gate23:%s:%s\t%s:%d: mutable static %s used in %s with matmul/cublas call outside stream-keyed slot or mutex lock\n", rel, stat_sym[i], rel, stat_ln[i], stat_sym[i], nm
                    }
                }
            }
            reset_fn()
        }
        FNR == 1 {
            if (in_fn) finish_fn()
            in_block = 0; depth = 0; prev_sig = ""; reset_fn()
            rel = rel_path(root, FILENAME)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            clean = strip_code(raw, 0)
            if (clean ~ /^[ \t]*$/) next
            code = blank_dq(clean)
            if (depth == 0 && index(code, "(") > 0 && code !~ /;[ \t]*$/) {
                tmp_sig = code; bi = index(tmp_sig, "{")
                if (bi > 0) tmp_sig = substr(tmp_sig, 1, bi - 1)
                if (match(tmp_sig, /[A-Za-z_][A-Za-z0-9_]*[ \t]*\(/)) {
                    prev_sig = substr(tmp_sig, RSTART, RLENGTH)
                    sub(/[ \t]*\($/, "", prev_sig)
                }
            }
            opens = count_ch(code, "{")
            closes = count_ch(code, "}")
            new_depth = depth + opens - closes
            if (depth == 0 && opens > 0 && prev_sig != "" && code !~ /^[ \t]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)/) {
                reset_fn(); in_fn = 1; fn_name = prev_sig; prev_sig = ""
            }
            if (in_fn) {
                if (code ~ /std::(lock_guard|unique_lock)[ \t]*<[^>]*>[ \t]*[A-Za-z_][A-Za-z0-9_]*/) {
                    n_locks++; lock_d[n_locks] = depth; lock_u[n_locks] = 0
                }
                if (code ~ /\.unlock[ \t]*\([ \t]*\)/) {
                    for (k = n_locks; k >= 1; k--) if (lock_d[k] > 0) { lock_u[k] = 1; break }
                }
                if (code ~ /\.lock[ \t]*\([ \t]*\)/) {
                    for (k = n_locks; k >= 1; k--) if (lock_d[k] > 0) { lock_u[k] = 0; break }
                }
                if (code ~ /(^|[^A-Za-z0-9_])static[ \t]+/ &&
                    code !~ /(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)/ &&
                    code !~ /(^|[^A-Za-z0-9_])constexpr([^A-Za-z0-9_]|$)/ &&
                    code !~ /\[[^\]]+\][ \t]*\[[^\]]+\]/ &&
                    (code ~ /(cublasHandle_t|cublasLtHandle_t|cublasLtMatmulDesc_t|cublasLtMatrixLayout_t|cublasLtMatmulPreference_t|cublasLtMatmulAlgo_t|cublasLtMatmulHeuristicResult_t|cudnnHandle_t)/ ||
                     code ~ /[A-Za-z0-9_]*(PlanCache|LtCache|AlgoCache|DescCache)[A-Za-z0-9_]*[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*\[/)) {
                    tmp_s = code; cut = 0
                    for (i = 1; i <= length(tmp_s); i++) {
                        ch = substr(tmp_s, i, 1)
                        if (ch == "=" || ch == ";") { cut = i; break }
                    }
                    if (cut > 0) { tmp_s = substr(tmp_s, 1, cut - 1); sub(/[ \t]+$/, "", tmp_s) }
                    bi = index(tmp_s, "["); if (bi > 0) tmp_s = substr(tmp_s, 1, bi - 1)
                    if (tmp_s != "" && tmp_s !~ /[ \t*&]$/) {
                        sym = tmp_s; sub(/^.*[ \t*&]/, "", sym)
                        if (sym != "") { n_stat++; stat_ln[n_stat] = FNR; stat_sym[n_stat] = sym }
                    }
                }
                if (code ~ /(api\.matmul|cublasLtMatmul|cublasGemmEx|cublasSgemm|cublasHgemm|cublasGemmStridedBatchedEx)[ \t]*\(/) {
                    n_mm++; mm_locked[n_mm] = any_locked()
                }
                for (k = 1; k <= n_locks; k++) if (lock_d[k] > 0 && new_depth < lock_d[k]) lock_d[k] = 0
            }
            depth = new_depth
            if (depth <= 0) { depth = 0; if (in_fn) finish_fn() }
        }
        END { if (in_fn) finish_fn() }
    ' "$@"
}

# Gate 24a/24b fast scanners (exact parity with _es_gate24a_scan / _es_gate24b_scan).
gcf_scan_gate24a() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        FNR == 1 { rel = rel_path(root, FILENAME); in_block = 0 }
        {
            raw = $0; sub(/\r$/, "", raw)
            c = strip_code(raw, 0)
            if (c ~ /^[ \t]*$/) next
            if (c ~ /(propose_|commit_|forward_|verify_)[A-Za-z0-9_]*\(.*(^|[^A-Za-z0-9_])or[ \t]*\{[ \t]*(\[\][A-Za-z0-9_]+\{\}|nil|false|0)?[ \t]*\}/) {
                printf "    %s:%d: silent error swallow on critical call: %s\n", rel, FNR, trim_ws(raw)
                fails++
            }
            if (c ~ /(^[ \t]*|\{[ \t]*|;[ \t]*)(_[ \t]*=[ \t]*)?[A-Za-z0-9_.]*loop_guard\.push_text_and_check[ \t]*\(/) {
                printf "    %s:%d: discarded loop_guard.push_text_and_check() result: %s\n", rel, FNR, trim_ws(raw)
                fails++
            }
        }
        END { if (fails > 0) exit 1 }
    ' "$@"
}

gcf_scan_gate24b() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        function flush_file() {
            if (prev != "" && has_xml && !(has_bo && has_bc)) {
                printf "    %s: references <think>/</think> without handling both [THINK] and [/THINK]\n", rel_path(root, prev)
                fails++
            }
        }
        FNR == 1 { flush_file(); prev = FILENAME; in_block = 0; has_xml = 0; has_bo = 0; has_bc = 0 }
        {
            raw = $0; sub(/\r$/, "", raw)
            c = strip_code(raw, 0)
            if (index(c, "<think>") > 0 || index(c, "</think>") > 0) has_xml = 1
            if (index(c, "[THINK]") > 0) has_bo = 1
            if (index(c, "[/THINK]") > 0) has_bc = 1
        }
        END { flush_file(); if (fails > 0) exit 1 }
    ' "$@"
}


# shellcheck source=scripts/lib/gate_helpers/gpu_contracts_fast_g26.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_contracts_fast_g26.sh"
