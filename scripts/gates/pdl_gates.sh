# Scope: Static Programmatic Dependent Launch (PDL) safety gates (Gates 5-7).
# Covers PDL wait completeness, trigger safety, and mutable-buffer __ldg() coherency.
# Sourced by scripts/check_gpu_contracts.sh.

# Gate 5: Static PDL Wait Completeness
set -o pipefail
check_gate_5_pdl_wait_completeness() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 5: missing ${kernels_dir}" >&2
        return 1
    fi

    local cu_files=""
    if command -v rg >/dev/null 2>&1; then
        local rg_rc=0
        cu_files="$(rg -l --fixed-strings --glob '*.cu' 'launch_kernel_pdl(' "${kernels_dir}" | LC_ALL=C sort)" || rg_rc=$?
        if (( rg_rc >= 2 )); then
            echo "  [FAIL] Gate 5: rg error rc=${rg_rc} scanning ${kernels_dir}" >&2
            return 1
        fi
        if [[ -z "${cu_files}" ]]; then
            # Still fail closed if 0 .cu files exist at all under kernels_dir.
            if ! find "${kernels_dir}" -type f -name '*.cu' -print -quit | grep -q .; then
                echo "  [FAIL] Gate 5: no .cu files found under ${kernels_dir}" >&2
                return 1
            fi
            return 0
        fi
    else
        cu_files="$(find "${kernels_dir}" -type f -name '*.cu' | sort)"
        if [[ -z "${cu_files}" ]]; then
            echo "  [FAIL] Gate 5: no .cu files found under ${kernels_dir}" >&2
            return 1
        fi
    fi

    local violations=""
    local cu_file file_violations
    while IFS= read -r cu_file; do
        [[ -n "${cu_file}" ]] || continue
        if ! command -v rg >/dev/null 2>&1; then
            grep -q 'launch_kernel_pdl(' "${cu_file}" || continue
        fi
        file_violations="$(awk -v fname="${cu_file}" '
            {
                raw = $0
                sub(/\r$/, "", raw)
                # Strip /* ... */ block comments and // line comments
                out = ""
                n = length(raw)
                i = 1
                while (i <= n) {
                    if (in_block_comment) {
                        if (substr(raw, i, 2) == "*/") {
                            in_block_comment = 0
                            i += 2
                            continue
                        }
                        i++
                    } else {
                        c2 = substr(raw, i, 2)
                        if (c2 == "//") {
                            break
                        } else if (c2 == "/*") {
                            in_block_comment = 1
                            i += 2
                            continue
                        }
                        out = out substr(raw, i, 1)
                        i++
                    }
                }
                lines[NR] = out
            }
            END {
                # Pass 1: locate __global__ void <kernel_name> definitions and check their bodies
                in_global_hdr = 0
                in_kernel_body = 0
                cur_kernel = ""
                cur_def_line = 0
                depth = 0
                for (i = 1; i <= NR; i++) {
                    s = lines[i]
                    if (!in_kernel_body) {
                        if (s ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                            in_global_hdr = 1
                            cur_kernel = ""
                            cur_def_line = i
                        }
                        if (in_global_hdr) {
                            if (cur_kernel == "" && match(s, /(^|[^A-Za-z0-9_])void[[:space:]]+[A-Za-z_][A-Za-z0-9_]*/)) {
                                seg = substr(s, RSTART, RLENGTH)
                                sub(/^.*void[[:space:]]+/, "", seg)
                                cur_kernel = seg
                            }
                            if (index(s, ";") > 0 && index(s, "{") == 0) {
                                # Forward declaration, not a definition
                                in_global_hdr = 0
                                cur_kernel = ""
                                continue
                            }
                            if (index(s, "{") > 0) {
                                if (cur_kernel != "") {
                                    in_kernel_body = 1
                                    in_global_hdr = 0
                                    if (!(cur_kernel in def_line)) {
                                        def_line[cur_kernel] = cur_def_line
                                        has_wait[cur_kernel] = 0
                                    }
                                    depth = 0
                                } else {
                                    in_global_hdr = 0
                                }
                            }
                        }
                    }
                    if (in_kernel_body) {
                        if (s ~ /(^|[^A-Za-z0-9_])(es_pdl_wait|cudaGridDependencySynchronize)([^A-Za-z0-9_]|$)/) {
                            has_wait[cur_kernel] = 1
                        }
                        for (k = 1; k <= length(s); k++) {
                            ch = substr(s, k, 1)
                            if (ch == "{") {
                                depth++
                            } else if (ch == "}") {
                                depth--
                                if (depth == 0) {
                                    in_kernel_body = 0
                                    cur_kernel = ""
                                    break
                                }
                            }
                        }
                    }
                }

                # Pass 2: scan launch_kernel_pdl( calls and extract first argument (kernel name)
                for (i = 1; i <= NR; i++) {
                    s = lines[i]
                    pos = index(s, "launch_kernel_pdl(")
                    if (pos == 0) continue
                    # Skip function definition itself (e.g. inline cudaError_t launch_kernel_pdl()
                    if (s ~ /(^|[^A-Za-z0-9_])cudaError_t[[:space:]]+launch_kernel_pdl\(/) continue

                    rest = substr(s, pos + length("launch_kernel_pdl("))
                    j = i
                    while (rest ~ /^[[:space:]]*$/ && j < NR) {
                        j++
                        rest = lines[j]
                    }
                    sub(/^[[:space:]]+/, "", rest)
                    sub(/^&[[:space:]]*/, "", rest)
                    # Extract qualified identifier before <, ,, ), or whitespace
                    if (match(rest, /^[A-Za-z_][A-Za-z0-9_:]*/)) {
                        kname = substr(rest, RSTART, RLENGTH)
                        sub(/^.*::/, "", kname)
                        if (kname in def_line && !has_wait[kname]) {
                            printf "%s:%d: PDL-launched kernel '\''%s'\'' (defined at line %d) omits es_pdl_wait / cudaGridDependencySynchronize\n", fname, i, kname, def_line[kname]
                        }
                    }
                }
            }
        ' "${cu_file}")"
        if [[ -n "${file_violations}" ]]; then
            if [[ -n "${violations}" ]]; then
                violations="${violations}"$'\n'"${file_violations}"
            else
                violations="${file_violations}"
            fi
        fi
    done <<< "${cu_files}"

    if [[ -n "${violations}" ]]; then
        printf '  [FAIL] Gate 5 (Static PDL wait completeness):\n' >&2
        printf '%s\n' "${violations}" | sed 's/^/    /' >&2
        return 1
    fi
    return 0
}

# Gate 6: Static PDL Trigger Safety
check_gate_6_pdl_trigger_safety() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 6: missing ${kernels_dir}" >&2
        return 1
    fi

    local cu_files=""
    if command -v rg >/dev/null 2>&1; then
        local rg_rc=0
        cu_files="$(rg -l --glob '*.cu' --glob '*.cuh' -e 'cudaTriggerProgrammaticLaunchCompletion|es_pdl_trigger' "${kernels_dir}" | LC_ALL=C sort)" || rg_rc=$?
        if (( rg_rc >= 2 )); then
            echo "  [FAIL] Gate 6: rg error rc=${rg_rc} scanning ${kernels_dir}" >&2
            return 1
        fi
        if [[ -z "${cu_files}" ]]; then
            if ! find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) -print -quit | grep -q .; then
                echo "  [FAIL] Gate 6: no .cu/.cuh files found under ${kernels_dir}" >&2
                return 1
            fi
            return 0
        fi
    else
        cu_files="$(find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)"
        if [[ -z "${cu_files}" ]]; then
            echo "  [FAIL] Gate 6: no .cu/.cuh files found under ${kernels_dir}" >&2
            return 1
        fi
    fi

    local violations=""
    local cu_file file_violations
    while IFS= read -r cu_file; do
        [[ -n "${cu_file}" ]] || continue
        [[ "${cu_file}" == */es_pdl.cuh || "${cu_file}" == */gdn_common.cuh || "${cu_file}" == */gr_mix_common.cuh || "${cu_file}" == */sealkv_common.cuh ]] && continue
        if ! command -v rg >/dev/null 2>&1; then
            grep -qE 'cudaTriggerProgrammaticLaunchCompletion|es_pdl_trigger' "${cu_file}" || continue
        fi
        file_violations="$(awk -v fname="${cu_file}" '
            {
                raw = $0
                sub(/\r$/, "", raw)
                out = ""
                n = length(raw)
                i = 1
                while (i <= n) {
                    if (in_block_comment) {
                        if (substr(raw, i, 2) == "*/") {
                            in_block_comment = 0
                            i += 2
                            continue
                        }
                        i++
                    } else {
                        c2 = substr(raw, i, 2)
                        if (c2 == "//") {
                            break
                        } else if (c2 == "/*") {
                            in_block_comment = 1
                            i += 2
                            continue
                        }
                        out = out substr(raw, i, 1)
                        i++
                    }
                }
                lines[NR] = out
            }
            END {
                fn_kind = ""
                pending_kind = ""
                depth = 0
                for (i = 1; i <= NR; i++) {
                    s = lines[i]
                    if (depth == 0) {
                        if (s ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                            pending_kind = "global"
                        } else if (s ~ /(^|[^A-Za-z0-9_])__device__([^A-Za-z0-9_]|$)/) {
                            pending_kind = "device"
                        }
                    }
                    if (s ~ /(^|[^A-Za-z0-9_])cudaTriggerProgrammaticLaunchCompletion[[:space:]]*\(/) {
                        guarded = 0
                        if (s ~ /(threadIdx\.x[[:space:]]*==[[:space:]]*0|lane[[:space:]]*==[[:space:]]*0)/) guarded = 1
                        for (j = i - 1; j >= 1 && j >= i - 3; j--) {
                            if (lines[j] ~ /(threadIdx\.x[[:space:]]*==[[:space:]]*0|lane[[:space:]]*==[[:space:]]*0)/) guarded = 1
                        }
                        prev_sync = 0
                        for (j = i - 1; j >= 1 && j >= i - 6; j--) {
                            if (lines[j] ~ /__syncthreads[[:space:]]*\(/) prev_sync = 1
                        }
                        early_ret = 0
                        for (j = i + 1; j <= NR && j <= i + 4; j++) {
                            ns = lines[j]
                            gsub(/^[[:space:]]+|[[:space:]]+$/, "", ns)
                            if (ns == "" || ns ~ /^#/) continue
                            if (ns ~ /^return[[:space:]]*;/) {
                                early_ret = 1
                                break
                            }
                            if (ns !~ /^\}/) break
                        }
                        if (!guarded) {
                            printf "%s:%d: unguarded cudaTriggerProgrammaticLaunchCompletion() (missing threadIdx.x == 0 / lane == 0 guard)\n", fname, i
                        }
                        if (!prev_sync && !early_ret) {
                            printf "%s:%d: cudaTriggerProgrammaticLaunchCompletion() missing preceding __syncthreads()\n", fname, i
                        }
                    }
                    if (s ~ /(^|[^A-Za-z0-9_])(es_pdl_trigger(_block|_warp)?|cudaTriggerProgrammaticLaunchCompletion)[[:space:]]*\(/) {
                        if (fn_kind == "device") {
                            printf "%s:%d: PDL trigger inside __device__ helper (must only trigger at end of __global__ kernel)\n", fname, i
                        }
                        for (j = i + 1; j <= NR && j <= i + 12; j++) {
                            ns = lines[j]
                            gsub(/^[[:space:]]+|[[:space:]]+$/, "", ns)
                            if (ns == "" || ns ~ /^#/) continue
                            if (ns ~ /^\}/ || ns ~ /^return[[:space:]]*;/) break
                            printf "%s:%d: statement after PDL trigger at line %d: %s\n", fname, i, j, ns
                            break
                        }
                    }
                    # Track brace depth to distinguish __device__ vs __global__ function bodies
                    n_open = gsub(/\{/, "{", s)
                    n_close = gsub(/\}/, "}", s)
                    if (depth == 0 && n_open > 0 && pending_kind != "") {
                        fn_kind = pending_kind
                        pending_kind = ""
                    } else if (depth == 0 && s ~ /;[[:space:]]*$/) {
                        pending_kind = ""
                    }
                    depth += n_open - n_close
                    if (depth <= 0) {
                        depth = 0
                        fn_kind = ""
                    }
                }
            }
        ' "${cu_file}")"
        if [[ -n "${file_violations}" ]]; then
            if [[ -n "${violations}" ]]; then
                violations="${violations}"$'\n'"${file_violations}"
            else
                violations="${file_violations}"
            fi
        fi
    done <<< "${cu_files}"

    if [[ -n "${violations}" ]]; then
        printf '  [FAIL] Gate 6 (Static PDL trigger safety):\n' >&2
        printf '%s\n' "${violations}" | sed 's/^/    /' >&2
        return 1
    fi
    return 0
}

# Gate 7: Static PDL Mutable-Buffer __ldg() Coherency Check
# Under sm_120a PDL, __ldg() (ld.global.nc, non-coherent texture cache) must
# never read mutable activation/scratch buffers written by an earlier kernel.
check_gate_7_pdl_mutable_ldg() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 7: missing ${kernels_dir}" >&2
        return 1
    fi
    local pdl_files
    local pdl_rc=0
    pdl_files="$(grep -rl "launch_kernel_pdl" "${kernels_dir}" --include='*.cu' 2>/dev/null | sort)" || pdl_rc=$?
    if [[ "${pdl_rc}" -ge 2 ]]; then echo "  [FAIL] Gate 7: grep error rc=${pdl_rc} scanning PDL files" >&2; return 1; fi
    if [[ -f "${kernels_dir}/gemv/gemv_wide_common.cuh" ]]; then
        pdl_files="$(printf '%s\n%s\n' "${pdl_files}" "${kernels_dir}/gemv/gemv_wide_common.cuh" | sed '/^$/d' | sort -u)"
    fi
    if [[ -z "${pdl_files}" ]]; then
        return 0
    fi
    local pat='__ldg[[:space:]]*\([^;)]*\b(h4|hr|h_ptr|x_k0|x0|x1|xp|X_orig|row|a_proj|b_proj|z_head|keep_a|keep_b|in_f16|gate_row|d_slots|d_expert_ids|d_weights|prev_post_f32|g_bf_norm_s_f16|sub_ptr|vp|ip|v_tail|i_tail|x4|s4|post_w)\b'
    local hits=""
    local f
    while IFS= read -r f; do
        [[ -n "${f}" && -f "${f}" ]] || continue
        local fh
        local fh_rc=0
        fh="$(grep -nE "${pat}" "${f}" | grep -v '^[0-9]*:[[:space:]]*//')" || fh_rc=$?
        if [[ "${fh_rc}" -ge 2 ]]; then echo "  [FAIL] Gate 7: grep error rc=${fh_rc} scanning ${f}" >&2; return 1; fi
        if [[ -n "${fh}" ]]; then
            hits+="${f}:${fh}"$'\n'
        fi
    done <<< "${pdl_files}"
    if [[ -n "${hits}" ]]; then
        echo "  [FAIL] Gate 7: non-coherent __ldg() on mutable activation/scratch buffer in PDL file:" >&2
        printf '%s' "${hits}" | head -n 20 >&2
        return 1
    fi
    return 0
}
