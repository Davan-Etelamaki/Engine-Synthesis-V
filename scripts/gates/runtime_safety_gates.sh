# Scope: Whole-repo runtime safety, lifetime, oracle, and swallow gates (Gates 17-24).
# Uses shrink-only scripts/legacy_gpu_debt.baseline for non-nemochonk/non-gemv legacy debt.
# Pure bash/awk implementation (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.

# Enforce shrink-only legacy baseline for a gate prefix (e.g. gate17, gate20, gate21, gate23).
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
            awk -F'\t' '{ print "    " $2 }' "${tmp_hits}" >&2
            rm -f "${tmp_hits}"
            return 1
        fi
        rm -f "${tmp_hits}"
        return 0
    fi

    local eval_out=""
    eval_out="$(awk -F'\t' -v pfx="${prefix}:" '
        FILENAME == ARGV[1] {
            line = $0
            sub(/\r$/, "", line)
            sub(/#.*$/, "", line)
            gsub(/^[ \t]+|[ \t]+$/, "", line)
            if (line == "" || index(line, pfx) != 1) next
            # Forbid any debt in nemochonk/ or gemv/ or nemochonk*.v
            if (line ~ /:kernels\/cuda\/nemochonk\// ||
                line ~ /:kernels\/cuda\/gemv\// ||
                line ~ /:src\/model\/nemochonk[^:]*\.v:/) {
                printf "    FORBIDDEN baseline debt in guarded scope: %s\n", line
                bad++
                next
            }
            base[line] = 1
            next
        }
        {
            key = $1
            detail = $2
            seen[key] = 1
            if (!(key in base)) {
                printf "    %s [key=%s]\n", detail, key
                bad++
            }
        }
        END {
            for (b in base) {
                if (!(b in seen)) {
                    printf "    STALE baseline entry (violation fixed; shrink legacy_gpu_debt.baseline): %s\n", b
                    bad++
                }
            }
            if (bad > 0) exit 1
        }
    ' "${baseline_file}" "${tmp_hits}" 2>&1)" || {
        echo "  [FAIL] ${label}:" >&2
        printf '%s\n' "${eval_out}" >&2
        rm -f "${tmp_hits}"
        return 1
    }

    rm -f "${tmp_hits}"
    return 0
}

# Gate 17: Whole-repo multi-stream CUDA __device__ globals & ws_ptrs isolation
check_gate_17_stream_isolated_device_globals() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 17: missing ${kernels_dir}" >&2
        return 1
    fi

    local files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && files+=("${f}")
    done < <(find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 17: scanned 0 files under kernels/cuda/" >&2
        return 1
    fi

    local hits=""
    hits="$(awk -v root="${root}" '
        BEGIN {
            allow["g_had_x_scratch"] = 1
            allow["g_exl3_splitk_buf"] = 1
            allow["g_exl3_splitk_done"] = 1
            allow["g_mma_splitk_buf"] = 1
            allow["g_mma_splitk_done"] = 1
            allow["g_fp8_scale_buf"] = 1
            allow["g_wide_splitk_buf"] = 1
            allow["g_wide_splitk_done"] = 1
            allow["g_nc_splitk_buf"] = 1
            allow["g_nc_splitk_done"] = 1
            allow["g_nc_gemm_row_exp"] = 1
            allow["g_lm_argmax_val"] = 1
            allow["g_lm_argmax_idx"] = 1
            allow["g_dense_splitk_f32"] = 1
            in_block = 0
        }
        FNR == 1 {
            in_block = 0
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            clean = ""
            rest = raw
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/")
                    if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2)
                    in_block = 0
                } else {
                    ps = index(rest, "/*")
                    pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) {
                        clean = clean substr(rest, 1, pl - 1)
                        rest = ""
                    } else if (ps > 0) {
                        clean = clean substr(rest, 1, ps - 1)
                        rest = substr(rest, ps + 2)
                        in_block = 1
                    } else {
                        clean = clean rest
                        rest = ""
                    }
                }
            }
            if (clean ~ /^[ \t]*$/) next

            if (clean ~ /(^|[^A-Za-z0-9_])ws_ptrs[ \t]*\[[ \t]*16[ \t]*\][ \t]*(=|;|,)/) {
                printf "gate17:%s:ws_ptrs\t%s:%d: per-device-only ws_ptrs[16] (must be stream-keyed [16][MAX_STREAMS])\n", rel, rel, FNR
            }

            if (clean ~ /^[ \t]*(static[ \t]+)?__device__[ \t]+/ &&
                clean !~ /__forceinline__/ &&
                clean !~ /__inline__/ &&
                clean !~ /(^|[^A-Za-z0-9_])__constant__([^A-Za-z0-9_]|$)/ &&
                clean !~ /(^|[^A-Za-z0-9_])constexpr([^A-Za-z0-9_]|$)/ &&
                clean !~ /(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)/ &&
                clean !~ /^[ \t]*extern[ \t]+/ &&
                clean !~ /\([ \t]*[^)]*\)[ \t]*(\{|;|const|noexcept)/) {
                tmp = clean
                sub(/^[ \t]*(static[ \t]+)?__device__[ \t]+/, "", tmp)
                if (tmp ~ /^[A-Za-z_][A-Za-z0-9_:*<> \t]*[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*(\[|=|;)/) {
                    decl = tmp
                    sub(/[ \t]*(=|;).*$/, "", decl)
                    sub(/\[.*$/, "", decl)
                    n = split(decl, toks, /[ \t*&]+/)
                    sym = toks[n]
                    if (sym != "" && !(sym in allow)) {
                        printf "gate17:%s:%s\t%s:%d: un-keyed mutable __device__ global %s\n", rel, sym, rel, FNR, sym
                    }
                }
            } else {
                for (asym in allow) {
                    pat = "(^|[^A-Za-z0-9_])" asym "([^A-Za-z0-9_]|$)"
                    if (clean ~ pat && clean !~ /cudaGetSymbolAddress[ \t]*\(/) {
                        printf "gate17:%s:%s\t%s:%d: direct access to backing symbol %s outside cudaGetSymbolAddress\n", rel, asym, rel, FNR, asym
                    }
                }
            }
        }
    ' "${files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate17" \
        "Gate 17: un-keyed mutable __device__ globals / per-device-only ws_ptrs[16]"
}

# Gate 18: Whole-repo GPU-scope __threadfence() before GPU-scope atomics (0 debt)
check_gate_18_gpu_fence_before_gpu_atomic() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 18: missing ${kernels_dir}" >&2
        return 1
    fi

    local files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && files+=("${f}")
    done < <(find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 18: scanned 0 files under ${kernels_dir}" >&2
        return 1
    fi

    local bad=""
    bad="$(awk -v root="${root}" '
        BEGIN { in_block = 0; depth = 0; tf_line = 0; tf_depth = 0; fails = 0 }
        FNR == 1 {
            in_block = 0; depth = 0; tf_line = 0; tf_depth = 0
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            clean = ""; rest = raw
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2); in_block = 0
                } else {
                    ps = index(rest, "/*"); pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) { clean = clean substr(rest, 1, pl - 1); rest = "" }
                    else if (ps > 0) { clean = clean substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                    else { clean = clean rest; rest = "" }
                }
            }
            if (clean ~ /^[ \t]*$/) next
            if (tf_line > 0 && (FNR - tf_line) > 40) tf_line = 0
            if (clean ~ /__threadfence[ \t]*\([ \t]*\)/) tf_line = 0
            if (clean ~ /__threadfence_block[ \t]*\(/) { tf_line = FNR; tf_depth = depth }
            if (tf_line > 0 &&
                (clean ~ /atom\.[A-Za-z0-9_.]*\.gpu([^A-Za-z0-9_]|$)/ ||
                 clean ~ /(^|[^A-Za-z0-9_])nc_atom_add_acq_rel_gpu[ \t]*\(/ ||
                 clean ~ /(^|[^A-Za-z0-9_])wide_atom_add_acq_rel_gpu[ \t]*\(/ ||
                 clean ~ /(^|[^A-Za-z0-9_])es_mma_atom_add_acq_rel_gpu[ \t]*\(/)) {
                printf "    %s:%d: __threadfence_block() at line %d precedes GPU-scope atomic (use __threadfence())\n", rel, FNR, tf_line
                fails++
                tf_line = 0
            }
            opens = gsub(/\{/, "{", clean)
            closes = gsub(/\}/, "}", clean)
            depth += (opens - closes)
            if (depth < 0) depth = 0
            if (tf_line > 0 && depth < tf_depth) tf_line = 0
        }
        END { if (fails > 0) exit 1 }
    ' "${files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 18: __threadfence_block() precedes GPU-scope atomic:" >&2
        printf '%s\n' "${bad}" >&2
        return 1
    }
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

    local errs=""
    if ! grep -Eq '^[[:space:]]*MAKEFLAGS[[:space:]]*\+=[[:space:]]*-j' "${mk}"; then
        errs+="    Makefile: missing MAKEFLAGS += -j parallel default"$'\n'
    fi
    local bypass_hits=""
    bypass_hits="$(grep -nE '^[[:space:]]*[^#].*\b[A-Z0-9_]*SKIP_[A-Z0-9_]*' "${mk}" | grep -vE 'SKIP_CNT\b' || true)"
    if [[ -n "${bypass_hits}" ]]; then
        while IFS= read -r bh; do
            errs+="    Makefile:${bh}: forbidden gate bypass flag"$'\n'
        done <<< "${bypass_hits}"
    fi
    if [[ -d "${root}/scripts" ]]; then
        local sh_bypass=""
        sh_bypass="$(grep -rnE --include='*.sh' --exclude='*self_test*' --exclude='*selftest*' --exclude='runtime_safety_gates.sh' \
            '^[[:space:]]*[^#].*\b[A-Z0-9_]*SKIP_[A-Z0-9_]*' "${root}/scripts" 2>/dev/null \
            | grep -vE 'SKIP_CNT\b' || true)"
        if [[ -n "${sh_bypass}" ]]; then
            while IFS= read -r sbh; do
                errs+="    ${sbh#"${root}/"}: forbidden SKIP_* bypass flag in script"$'\n'
            done <<< "${sh_bypass}"
        fi
    fi

    local target_checks=""
    target_checks="$(awk '
        function finish_target() {
            if (cur == "bin/libes_kernels.so") {
                seen_so = 1
                if (body !~ /xargs[ \t]+-P/) { print "    Makefile: bin/libes_kernels.so (nc-spill-gate) missing xargs -P"; fails++ }
                if (body !~ /\.tmp/ || body !~ /mv[ \t]+-f/) { print "    Makefile: bin/libes_kernels.so missing atomic .tmp + mv -f link"; fails++ }
            } else if (cur == "$(OUT_BIN)" || cur == "bin/engine-synthesis") {
                seen_bin = 1
                if (body !~ /\.tmp/ || body !~ /mv[ \t]+-f/) { print "    Makefile: bin/engine-synthesis ($(OUT_BIN)) missing atomic .tmp + mv -f link"; fails++ }
            } else if (cur == "check-c") {
                seen_cc = 1
                if (body !~ /xargs[ \t]+-P/) { print "    Makefile: check-c missing xargs -P"; fails++ }
            } else if (cur == "test-cuda") {
                seen_tc = 1
                if (body !~ /xargs[ \t]+-P/) { print "    Makefile: test-cuda missing xargs -P"; fails++ }
            } else if (cur == "test-model-gpu") {
                seen_tmg = 1
                if (body !~ /xargs[ \t]+-P/) { print "    Makefile: test-model-gpu missing xargs -P"; fails++ }
            }
        }
        {
            sub(/\r$/, "")
            if ($0 ~ /^[A-Za-z0-9_.$()\/-]+:([^=]|$)/) {
                finish_target(); cur = $0; sub(/:.*/, "", cur); body = ""
            } else if (cur != "" && $0 ~ /^\t/) {
                body = body "\n" $0
            } else if (cur != "" && $0 !~ /^[ \t]*$/ && $0 !~ /^#/) {
                finish_target(); cur = ""; body = ""
            }
        }
        END {
            finish_target()
            if (!seen_so)  { print "    Makefile: missing target bin/libes_kernels.so"; fails++ }
            if (!seen_bin) { print "    Makefile: missing target $(OUT_BIN) / bin/engine-synthesis"; fails++ }
            if (!seen_cc)  { print "    Makefile: missing target check-c"; fails++ }
            if (!seen_tc)  { print "    Makefile: missing target test-cuda"; fails++ }
            if (!seen_tmg) { print "    Makefile: missing target test-model-gpu"; fails++ }
            if (fails > 0) exit 1
        }
    ' "${mk}" 2>&1)" || errs+="${target_checks}"$'\n'

    if [[ -n "${errs}" ]]; then
        echo "  [FAIL] Gate 19: Makefile serial, non-atomic, or bypass regression:" >&2
        printf '%s' "${errs}" >&2
        return 1
    fi
    return 0
}

# Gate 20: Whole-repo resizable CUDA scratch graph-lifetime retire
check_gate_20_cuda_scratch_graph_retire() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 20: missing ${kernels_dir}" >&2
        return 1
    fi

    local files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && files+=("${f}")
    done < <(find "${kernels_dir}" -type f -name '*.cu' | sort)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 20: scanned 0 .cu files under kernels/cuda/" >&2
        return 1
    fi

    local hits=""
    hits="$(awk -v root="${root}" '
        function reset_fn() {
            in_fn = 0; fn_has_malloc = 0; fn_has_pinned = 0; fn_has_retired = 0; fn_name = ""
            n_frees = 0; delete free_line; delete free_arg; delete free_persistent
            delete local_ptrs; delete static_ptrs; err_sp = 0; in_err_if = 0; in_err_single = 0
        }
        function is_persistent_arg(arg,    a) {
            a = arg; gsub(/^[ \t]+|[ \t]+$/, "", a)
            while (a ~ /^\([^()]*\)[ \t]*/) sub(/^\([^()]*\)[ \t]*/, "", a)
            if (a ~ /(\.|->|\[)/) return 1
            if (a in static_ptrs) return 1
            if (a in local_ptrs) return 0
            return 1
        }
        function finish_fn(    i, arg, nm) {
            if (fn_has_malloc && n_frees > 0) {
                nm = (fn_name != "" ? fn_name : "<fn>")
                for (i = 1; i <= n_frees; i++) {
                    arg = free_arg[i]
                    if (free_persistent[i] || is_persistent_arg(arg)) {
                        if (!(fn_has_pinned && fn_has_retired)) {
                            printf "gate20:%s:%s\t%s:%d: cudaFree(%s) in resizable scratch function %s without pinned_by_graph/retired protection\n", rel, nm, rel, free_line[i], arg, nm
                        }
                    }
                }
            }
            reset_fn()
        }
        function strip_comments(line,    out, rest, ps, pl, p) {
            out = ""; rest = line
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2); in_block = 0
                } else {
                    ps = index(rest, "/*"); pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                    else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                    else { out = out rest; rest = "" }
                }
            }
            return out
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
                tok = substr(rest, RSTART + 1, RLENGTH - 1); gsub(/^[ \t]+/, "", tok)
                if (tok != "" && tok != "const" && tok != "volatile" && tok != "restrict") {
                    if (is_stat) static_ptrs[tok] = 1
                    else local_ptrs[tok] = 1
                }
                rest = substr(rest, RSTART + RLENGTH)
            }
        }
        BEGIN { in_block = 0; depth = 0; prev_sig = ""; reset_fn() }
        FNR == 1 {
            if (in_fn) finish_fn()
            in_block = 0; depth = 0; prev_sig = ""; reset_fn()
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw); clean = strip_comments(raw)
            if (clean ~ /^[ \t]*$/) next
            code = clean; gsub(/"([^"\\]|\\.)*"/, "\"\"", code)
            if (depth == 0) {
                if (code ~ /^[ \t]*#/ || code ~ /^[ \t]*namespace([^A-Za-z0-9_]|$)/) {}
                else if (code ~ /\(/ && code !~ /;[ \t]*$/) {
                    tmp_sig = code; sub(/\{.*$/, "", tmp_sig)
                    if (match(tmp_sig, /[A-Za-z_][A-Za-z0-9_]*[ \t]*\(/)) {
                        prev_sig = substr(tmp_sig, RSTART, RLENGTH); sub(/[ \t]*\($/, "", prev_sig)
                    }
                }
            }
            opens = gsub(/\{/, "{", code); closes = gsub(/\}/, "}", code); new_depth = depth + opens - closes
            if (depth == 0 && opens > 0 && prev_sig != "" && code !~ /^[ \t]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)/) {
                reset_fn(); in_fn = 1; fn_name = prev_sig; prev_sig = ""
            }
            if (in_fn) {
                if (code ~ /cudaMalloc[ \t]*\(/) fn_has_malloc = 1
                if (code ~ /pinned_by_graph/ || code ~ /(^|[^A-Za-z0-9_])pinned([^A-Za-z0-9_]|$)/) fn_has_pinned = 1
                if (code ~ /retired/ || code ~ /Retired/) fn_has_retired = 1
                if (code ~ /if[ \t]*\([^;]*(cudaMalloc|cudaDeviceSynchronize|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[^;]*!=[ \t]*cudaSuccess/ ||
                    code ~ /if[ \t]*\([^;]*(^|[^A-Za-z0-9_])err[ \t]*!=[ \t]*cudaSuccess/) {
                    if (opens > 0) { err_sp++; err_stack[err_sp] = depth + 1 } else { in_err_single = 1 }
                } else if (code ~ /if[ \t]*\([^;]*(cudaMalloc|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[ \t]*\(/ && code !~ /\)[ \t]*\{/) {
                    in_err_if = 1
                } else if (in_err_if) {
                    if (code ~ /!=[ \t]*cudaSuccess/) in_err_if = 2
                    if (opens > 0) { if (in_err_if == 2) { err_sp++; err_stack[err_sp] = depth + 1 }; in_err_if = 0 }
                    else if (code ~ /;[ \t]*$/) in_err_if = 0
                }
                record_ptr_decls(code)
                if (code ~ /cudaFree[ \t]*\(/) {
                    in_err = (err_sp > 0 || in_err_single) ? 1 : 0; rest = code
                    while (match(rest, /cudaFree[ \t]*\([^)]*\)/)) {
                        call = substr(rest, RSTART, RLENGTH); arg = call
                        sub(/^cudaFree[ \t]*\(/, "", arg); sub(/\)$/, "", arg); gsub(/^[ \t]+|[ \t]+$/, "", arg)
                        if (!in_err) {
                            n_frees++; free_line[n_frees] = FNR; free_arg[n_frees] = arg
                            free_persistent[n_frees] = is_persistent_arg(arg)
                        }
                        rest = substr(rest, RSTART + RLENGTH)
                    }
                }
                if (in_err_single && code ~ /;[ \t]*$/ && opens == 0) in_err_single = 0
                while (err_sp > 0 && new_depth < err_stack[err_sp]) err_sp--
            }
            depth = new_depth
            if (depth <= 0) { depth = 0; if (in_fn) finish_fn() }
        }
        END { if (in_fn) finish_fn() }
    ' "${files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate20" \
        "Gate 20: un-pinned cudaFree() in resizable CUDA scratch function"
}

# Gate 21: Whole-repo V cuda.free_device() graph invalidation
check_gate_21_v_free_device_graph_invalidate() {
    local root="$1"
    local model_dir="${root}/src/model"
    if [[ ! -d "${model_dir}" ]]; then
        echo "  [FAIL] Gate 21: missing ${model_dir}" >&2
        return 1
    fi

    local files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && files+=("${f}")
    done < <(find "${model_dir}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' | sort)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 21: scanned 0 prod src/model/*.v files" >&2
        return 1
    fi

    local hits=""
    hits="$(awk -v root="${root}" '
        function is_excluded_fn(name) {
            if (name ~ /^free_nemochonk/) return 1
            if (name ~ /^free_nc_/) return 1
            if (name == "nc_free_dev") return 1
            if (name == "nc_free_ptr_table_ref") return 1
            if (name == "nc_grow_dsa_buffer") return 1
            return 0
        }
        function strip_comments(line,    out, rest, ps, pl, p) {
            out = ""; rest = line
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2); in_block = 0
                } else {
                    ps = index(rest, "/*"); pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                    else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                    else { out = out rest; rest = "" }
                }
            }
            return out
        }
        BEGIN { in_block = 0; depth = 0; fn_name = ""; fn_has_invalidate = 0; err_sp = 0 }
        FNR == 1 {
            in_block = 0; depth = 0; fn_name = ""; fn_has_invalidate = 0; err_sp = 0
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw); clean = strip_comments(raw)
            if (clean ~ /^[ \t]*$/) next
            code = clean
            gsub(/\x27([^\x27\\]|\\.)*\x27/, "\x27\x27", code)
            gsub(/"([^"\\]|\\.)*"/, "\"\"", code)
            if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                sig = code; sub(/^[ \t]*(pub[ \t]+)?fn[ \t]+/, "", sig)
                sub(/^\([^)]*\)[ \t]*/, "", sig); sub(/\(.*/, "", sig); gsub(/^[ \t]+|[ \t]+$/, "", sig)
                fn_name = sig; fn_has_invalidate = 0; err_sp = 0
            }
            opens = gsub(/\{/, "{", code); closes = gsub(/\}/, "}", code); new_depth = depth + opens - closes
            if (code ~ /(^|[^A-Za-z0-9_])or[ \t]*\{/ || code ~ /if[ \t]+rc[ \t]*!=[ \t]*0[ \t]*\{/) {
                err_sp++; err_stack[err_sp] = depth + 1
            }
            if (code ~ /invalidate_captured/ || code ~ /invalidate_nc_graphs_before_free/) fn_has_invalidate = 1
            if (code ~ /cuda\.free_device[ \t]*\(/) {
                nm = (fn_name != "" ? fn_name : "<fn>")
                if (!is_excluded_fn(fn_name) && err_sp == 0 && !fn_has_invalidate) {
                    printf "gate21:%s:%s\t%s:%d: cuda.free_device() in %s without preceding invalidate_captured/invalidate_nc_graphs_before_free\n", rel, nm, rel, FNR, nm
                }
            }
            while (err_sp > 0 && new_depth < err_stack[err_sp]) err_sp--
            depth = new_depth
            if (depth <= 0) { depth = 0; fn_name = ""; fn_has_invalidate = 0; err_sp = 0 }
        }
    ' "${files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate21" \
        "Gate 21: un-invalidated cuda.free_device() in src/model/*.v"
}

# Gate 22: Independent oracle / anti-circular-test guard
check_gate_22_independent_oracle() {
    local root="$1"
    local errs=""
    local test_files=()
    local f
    if [[ -d "${root}/src" ]]; then
        while IFS= read -r f; do
            [[ -n "${f}" ]] && test_files+=("${f}")
        done < <(find "${root}/src" -type f -name '*_gpu_test.v' | sort)
    fi
    if [[ -d "${root}/tests/cuda" ]]; then
        while IFS= read -r f; do
            [[ -n "${f}" ]] && test_files+=("${f}")
        done < <(find "${root}/tests/cuda" -type f -name '*.cu' | sort)
    fi

    if [[ "${#test_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 22: scanned 0 GPU test files under src/ and tests/cuda/" >&2
        return 1
    fi

    local circ=""
    circ="$(awk -v root="${root}" '
        function strip_comments(line,    out, rest, ps, pl, p) {
            out = ""; rest = line
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2); in_block = 0
                } else {
                    ps = index(rest, "/*"); pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                    else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                    else { out = out rest; rest = "" }
                }
            }
            return out
        }
        function flush_file(    i, j, lo, hi, has_ref) {
            for (i = 1; i <= n_circ; i++) {
                lo = circ_ln[i] - 20; if (lo < 1) lo = 1
                hi = circ_ln[i] + 20; if (hi > n_lines) hi = n_lines
                has_ref = 0
                for (j = lo; j <= hi; j++) {
                    if (j == circ_ln[i]) continue
                    if (lines[j] ~ /(assert|EXPECT|CHECK)/ &&
                        lines[j] ~ /(ref|oracle|seq|v_last|vssm|verify_|rel_l2|max_err|!=)/) {
                        has_ref = 1
                        break
                    }
                }
                if (!has_ref) {
                    printf "    %s:%d: circular assert without independent reference oracle nearby: %s\n", cur_rel, circ_ln[i], circ_txt[i]
                    fails++
                }
            }
            n_lines = 0; n_circ = 0; delete lines; delete circ_ln; delete circ_txt
        }
        FNR == 1 {
            if (cur_rel != "") flush_file()
            cur_rel = FILENAME
            if (index(cur_rel, root "/") == 1) cur_rel = substr(cur_rel, length(root) + 2)
            in_block = 0
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            c = strip_comments(raw)
            n_lines++
            lines[n_lines] = c
            if (c ~ /(^|[^A-Za-z0-9_])assert[ \t]+.*after[A-Za-z0-9_]*[ \t]*==[ \t]*.*before[A-Za-z0-9_]*/) {
                trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                n_circ++
                circ_ln[n_circ] = n_lines
                circ_txt[n_circ] = trimmed
            }
        }
        END {
            if (cur_rel != "") flush_file()
            if (fails > 0) exit 1
        }
    ' "${test_files[@]}" 2>&1)" || errs+="${circ}"$'\n'

    # Verify required oracle anchors in nemochonk_mtp_lifecycle_gpu_test.v & ffi_nemochonk_gdp_dsa_batched_gpu_test.v
    local mtp_t="${root}/src/model/nemochonk_mtp_lifecycle_gpu_test.v"
    if [[ ! -f "${mtp_t}" ]]; then
        errs+="    missing ${mtp_t}"$'\n'
    else
        if ! grep -qiE 'sequential.*(reference|oracle)|independent.*oracle' "${mtp_t}" \
            || ! grep -qE 'assert[[:space:]]+.*(v_last_h|vssm_last|!=|seq_|ref_)' "${mtp_t}"; then
            errs+="    src/model/nemochonk_mtp_lifecycle_gpu_test.v: missing live-state vs sequential-reference oracle assertions"$'\n'
        fi
    fi

    local gdp_t="${root}/src/cuda/ffi_nemochonk_gdp_dsa_batched_gpu_test.v"
    if [[ ! -f "${gdp_t}" ]]; then
        errs+="    missing ${gdp_t}"$'\n'
    else
        if ! grep -qE 'cpu_ref|nc_gd_rel_l2_f32|rel_l2' "${gdp_t}" \
            || ! grep -qE 'assert[[:space:]]+.*(ref|rel_l2)' "${gdp_t}"; then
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

# Gate 23: Host-side per-device-only mutable static CUDA/cuBLAS/cuBLASLt handle/desc/plan cache guard
check_gate_23_host_static_handle_desc_guard() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 23: missing ${kernels_dir}" >&2
        return 1
    fi

    local files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && files+=("${f}")
    done < <(find "${kernels_dir}" -type f -name '*.cu' | sort)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 23: scanned 0 .cu files under kernels/cuda/" >&2
        return 1
    fi

    local hits=""
    hits="$(awk -v root="${root}" '
        function strip_comments(line,    out, rest, ps, pl, p) {
            out = ""; rest = line
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2); in_block = 0
                } else {
                    ps = index(rest, "/*"); pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                    else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                    else { out = out rest; rest = "" }
                }
            }
            return out
        }
        function reset_fn() {
            in_fn = 0; fn_name = ""; n_stat = 0; n_matmul = 0; n_locks = 0
            delete stat_line; delete stat_sym; delete matmul_ln; delete matmul_locked
            delete lock_kind; delete lock_depth; delete lock_unlocked
        }
        function is_any_locked(    k) {
            for (k = 1; k <= n_locks; k++) {
                if (lock_depth[k] > 0 && !lock_unlocked[k]) return 1
            }
            return 0
        }
        function finish_fn(    i, j, any_unlk) {
            if (n_stat > 0 && n_matmul > 0) {
                any_unlk = 0
                for (j = 1; j <= n_matmul; j++) {
                    if (!matmul_locked[j]) { any_unlk = 1; break }
                }
                if (any_unlk) {
                    for (i = 1; i <= n_stat; i++) {
                        printf "gate23:%s:%s\t%s:%d: mutable static %s used in %s with matmul/cublas call outside stream-keyed slot or mutex lock\n", rel, stat_sym[i], rel, stat_line[i], stat_sym[i], (fn_name != "" ? fn_name : "<fn>")
                    }
                }
            }
            reset_fn()
        }
        BEGIN { in_block = 0; depth = 0; prev_sig = ""; reset_fn() }
        FNR == 1 {
            if (in_fn) finish_fn()
            in_block = 0; depth = 0; prev_sig = ""; reset_fn()
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw); clean = strip_comments(raw)
            if (clean ~ /^[ \t]*$/) next
            code = clean; gsub(/"([^"\\]|\\.)*"/, "\"\"", code)
            if (depth == 0) {
                if (code ~ /\(/ && code !~ /;[ \t]*$/) {
                    tmp = code; sub(/\{.*$/, "", tmp)
                    if (match(tmp, /[A-Za-z_][A-Za-z0-9_]*[ \t]*\(/)) {
                        prev_sig = substr(tmp, RSTART, RLENGTH); sub(/[ \t]*\($/, "", prev_sig)
                    }
                }
                # File-scope mutable static handles/caches without mutex/stream key
                if (code ~ /^[ \t]*static[ \t]+(cublasHandle_t|cublasLtHandle_t|cublasLtMatmulDesc_t|cublasLtMatrixLayout_t|cublasLtMatmulPreference_t|cublasLtMatmulAlgo_t|cublasLtMatmulHeuristicResult_t|cudnnHandle_t)[ \t]+/ &&
                    code !~ /\[[ \t]*[0-9]+[ \t]*\][ \t]*\[/) {
                    file_has_mu = (file_mu_seen) ? 1 : 0
                    tmp = code; sub(/[ \t]*(=|;).*$/, "", tmp); sub(/\[.*$/, "", tmp)
                    k = split(tmp, toks, /[ \t*&]+/); sym = toks[k]
                    file_stat_n++
                    file_stat_sym[file_stat_n] = sym
                    file_stat_ln[file_stat_n] = FNR
                }
                if (code ~ /std::mutex/) file_mu_seen = 1
            }

            opens = gsub(/\{/, "{", code); closes = gsub(/\}/, "}", code); new_depth = depth + opens - closes
            if (depth == 0 && opens > 0 && prev_sig != "" && code !~ /^[ \t]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)/) {
                reset_fn(); in_fn = 1; fn_name = prev_sig; prev_sig = ""
            }
            if (in_fn) {
                # Track lock_guard / unique_lock scopes
                if (code ~ /std::lock_guard[ \t]*<[^>]*>[ \t]*[A-Za-z_][A-Za-z0-9_]*/ ||
                    code ~ /std::unique_lock[ \t]*<[^>]*>[ \t]*[A-Za-z_][A-Za-z0-9_]*/) {
                    n_locks++
                    lock_depth[n_locks] = depth
                    lock_unlocked[n_locks] = 0
                }
                if (code ~ /\.unlock[ \t]*\([ \t]*\)/) {
                    for (k = n_locks; k >= 1; k--) {
                        if (lock_depth[k] > 0) { lock_unlocked[k] = 1; break }
                    }
                }
                if (code ~ /\.lock[ \t]*\([ \t]*\)/) {
                    for (k = n_locks; k >= 1; k--) {
                        if (lock_depth[k] > 0) { lock_unlocked[k] = 0; break }
                    }
                }
                # Detect per-device-only mutable static handle/desc/plan cache (skip 2D [dev][stream] arrays and const)
                if (code ~ /(^|[^A-Za-z0-9_])static[ \t]+/ &&
                    code !~ /(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)/ &&
                    code !~ /(^|[^A-Za-z0-9_])constexpr([^A-Za-z0-9_]|$)/ &&
                    code !~ /\[[^]]+\][ \t]*\[[^]]+\]/ &&
                    (code ~ /(cublasHandle_t|cublasLtHandle_t|cublasLtMatmulDesc_t|cublasLtMatrixLayout_t|cublasLtMatmulPreference_t|cublasLtMatmulAlgo_t|cublasLtMatmulHeuristicResult_t|cudnnHandle_t)/ ||
                     code ~ /[A-Za-z0-9_]*(PlanCache|LtCache|AlgoCache|DescCache)[A-Za-z0-9_]*[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*\[/)) {
                    tmp = code; sub(/[ \t]*(=|;).*$/, "", tmp); sub(/\[.*$/, "", tmp)
                    k = split(tmp, toks, /[ \t*&]+/); sym = toks[k]
                    if (sym != "") {
                        n_stat++
                        stat_line[n_stat] = FNR
                        stat_sym[n_stat] = sym
                    }
                }
                # Detect matmul / cublas GEMM invocations
                if (code ~ /(api\.matmul|cublasLtMatmul|cublasGemmEx|cublasSgemm|cublasHgemm|cublasGemmStridedBatchedEx)[ \t]*\(/) {
                    n_matmul++
                    matmul_ln[n_matmul] = FNR
                    matmul_locked[n_matmul] = is_any_locked()
                }
                # Expire locks leaving their brace scope
                for (k = 1; k <= n_locks; k++) {
                    if (lock_depth[k] > 0 && new_depth < lock_depth[k]) lock_depth[k] = 0
                }
            }
            depth = new_depth
            if (depth <= 0) { depth = 0; if (in_fn) finish_fn() }
        }
        END { if (in_fn) finish_fn() }
    ' "${files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate23" \
        "Gate 23: host static per-device-only CUDA/cuBLAS handle/descriptor/plan cache unguarded during matmul"
}

# Gate 24: Zero silent model/server swallows & canonical thinking-tag dialect guard
check_gate_24_no_swallows_and_think_dialect() {
    local root="$1"
    local errs=""

    # 24a: Silent error swallowing on propose_*/commit_*/forward_*/verify_* and discarded loop_guard.push_text_and_check(
    local sw_files=()
    local f d
    for d in "${root}/src/model" "${root}/src/server"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r f; do
            [[ -n "${f}" ]] && sw_files+=("${f}")
        done < <(find "${d}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' | sort)
    done
    if [[ "${#sw_files[@]}" -gt 0 ]]; then
        local sw_hits=""
        sw_hits="$(awk -v root="${root}" '
            function strip_comments(line,    out, rest, ps, pl, p) {
                out = ""; rest = line
                while (length(rest) > 0) {
                    if (in_block) {
                        p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                        rest = substr(rest, p + 2); in_block = 0
                    } else {
                        ps = index(rest, "/*"); pl = index(rest, "//")
                        if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                        else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                        else { out = out rest; rest = "" }
                    }
                }
                return out
            }
            FNR == 1 {
                in_block = 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                raw = $0; sub(/\r$/, "", raw); c = strip_comments(raw)
                if (c ~ /^[ \t]*$/) next
                # Silent or { } / or { []int{} } / or { 0 } / or { false } / or { nil } on critical calls
                if (c ~ /(propose_|commit_|forward_|verify_)[A-Za-z0-9_]*\(.*(^|[^A-Za-z0-9_])or[ \t]*\{[ \t]*(\[\][A-Za-z0-9_]+\{\}|nil|false|0)?[ \t]*\}/) {
                    trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    printf "    %s:%d: silent error swallow on critical call: %s\n", rel, FNR, trimmed
                    fails++
                }
                # Discarded loop_guard.push_text_and_check( call
                if (c ~ /(^[ \t]*|\{[ \t]*|;[ \t]*)(_[ \t]*=[ \t]*)?[A-Za-z0-9_.]*loop_guard\.push_text_and_check[ \t]*\(/) {
                    trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    printf "    %s:%d: discarded loop_guard.push_text_and_check() result: %s\n", rel, FNR, trimmed
                    fails++
                }
            }
            END { if (fails > 0) exit 1 }
        ' "${sw_files[@]}" 2>&1)" || errs+="${sw_hits}"$'\n'
    fi

    # 24b: Canonical thinking-tag dialect guard in src/server/*.v & src/cognition/*.v
    local th_files=()
    for d in "${root}/src/server" "${root}/src/cognition"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r f; do
            [[ -n "${f}" ]] && th_files+=("${f}")
        done < <(find "${d}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' | sort)
    done
    if [[ "${#th_files[@]}" -gt 0 ]]; then
        local th_hits=""
        th_hits="$(awk -v root="${root}" '
            function strip_comments(line,    out, rest, ps, pl, p) {
                out = ""; rest = line
                while (length(rest) > 0) {
                    if (in_block) {
                        p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                        rest = substr(rest, p + 2); in_block = 0
                    } else {
                        ps = index(rest, "/*"); pl = index(rest, "//")
                        if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                        else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                        else { out = out rest; rest = "" }
                    }
                }
                return out
            }
            function flush_file() {
                if (prev != "" && has_xml && !(has_br_open && has_br_close)) {
                    rel = prev
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                    printf "    %s: references <think>/</think> without handling both [THINK] and [/THINK]\n", rel
                    fails++
                }
            }
            FNR == 1 { flush_file(); prev = FILENAME; in_block = 0; has_xml = 0; has_br_open = 0; has_br_close = 0 }
            {
                raw = $0; sub(/\r$/, "", raw); c = strip_comments(raw)
                if (c ~ /<think>/ || c ~ /<\/think>/) has_xml = 1
                if (c ~ /\[THINK\]/) has_br_open = 1
                if (c ~ /\[\/THINK\]/) has_br_close = 1
            }
            END { flush_file(); if (fails > 0) exit 1 }
        ' "${th_files[@]}" 2>&1)" || errs+="${th_hits}"$'\n'
    fi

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

    if check_gate_17_stream_isolated_device_globals "${root}"; then
        echo "  [PASS] Gate 17: Whole-repo multi-stream CUDA __device__ globals & ws_ptrs isolation"
    else
        fails=$((fails + 1))
    fi

    if check_gate_18_gpu_fence_before_gpu_atomic "${root}"; then
        echo "  [PASS] Gate 18: Whole-repo GPU-scope __threadfence() before GPU-scope atomics"
    else
        fails=$((fails + 1))
    fi

    if check_gate_19_makefile_parallel_atomic "${root}"; then
        echo "  [PASS] Gate 19: Parallel/atomic/zero-bypass Makefile (MAKEFLAGS -j, xargs -P, .tmp+mv)"
    else
        fails=$((fails + 1))
    fi

    if check_gate_20_cuda_scratch_graph_retire "${root}"; then
        echo "  [PASS] Gate 20: Whole-repo resizable CUDA scratch pins & retires graph-captured pointers"
    else
        fails=$((fails + 1))
    fi

    if check_gate_21_v_free_device_graph_invalidate "${root}"; then
        echo "  [PASS] Gate 21: Whole-repo V cuda.free_device() guarded by graph invalidation"
    else
        fails=$((fails + 1))
    fi

    if check_gate_22_independent_oracle "${root}"; then
        echo "  [PASS] Gate 22: Independent oracle & anti-circular-test guard"
    else
        fails=$((fails + 1))
    fi

    if check_gate_23_host_static_handle_desc_guard "${root}"; then
        echo "  [PASS] Gate 23: Host static per-device CUDA/cuBLAS handle/desc/plan cache guard"
    else
        fails=$((fails + 1))
    fi

    if check_gate_24_no_swallows_and_think_dialect "${root}"; then
        echo "  [PASS] Gate 24: Zero silent swallows & canonical [THINK]/<think> dialect guard"
    else
        fails=$((fails + 1))
    fi

    return "${fails}"
}
