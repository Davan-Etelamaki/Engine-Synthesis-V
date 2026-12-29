#!/usr/bin/env bash
# Gate 26 fast scanners (26a, 26b, 26c, 26d) sourced by scripts/lib/gate_helpers/gpu_contracts_fast.sh.
# Uses _GCF_AWK_COMMON and _gcf_require_readable defined by gpu_contracts_fast.sh.

# Gate 26a fast scanner (exact parity with _g26_scan_26a).
set -o pipefail
gcf_scan_26a() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        function flush_occ() {
            if (cur_rel != "" && need_occ[cur_rel] && !has_occ[cur_rel]) {
                printf "    %s:%d: [missing cudaOccupancyMaxActiveBlocksPerMultiprocessor before grid barrier/launcher] %s\n", cur_rel, need_occ_ln[cur_rel], need_occ_sym[cur_rel]
                fails++
            }
        }
        FNR == 1 {
            flush_occ()
            in_block = 0; sp = 0; brace_depth = 0; in_global = 0
            g_pending = 0; g_paren = 0; launch_bf_pending = 0
            delete pp_cond; delete in_pos; delete pp_is_890; delete pp_has_else
            delete pp_else_exec; delete pp_has_global; delete pp_in_global; delete pp_if_ln
            cur_rel = rel_path(root, FILENAME)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = trim_ws(raw)
            code = strip_code(raw, 0)
            if (code ~ /^[ \t]*$/) next
            if (code ~ /^[ \t]*#[ \t]*if([^A-Za-z0-9_]|$)/) {
                sp++
                cond = code; sub(/^[ \t]*#[ \t]*if[ \t]*/, "", cond)
                pp_cond[sp] = cond; in_pos[sp] = 1
                pp_is_890[sp] = (cond ~ /__CUDA_ARCH__[ \t]*>=[ \t]*890([^0-9]|$)/ && cond !~ /![ \t]*\(.*__CUDA_ARCH__/) ? 1 : 0
                pp_has_else[sp] = 0; pp_else_exec[sp] = 0
                pp_has_global[sp] = 0; pp_in_global[sp] = in_global; pp_if_ln[sp] = FNR
                next
            }
            if (code ~ /^[ \t]*#[ \t]*(ifdef|ifndef)([^A-Za-z0-9_]|$)/) {
                sp++
                pp_cond[sp] = code; in_pos[sp] = 1; pp_is_890[sp] = 0
                pp_has_else[sp] = 0; pp_else_exec[sp] = 0
                pp_has_global[sp] = 0; pp_in_global[sp] = in_global; pp_if_ln[sp] = FNR
                next
            }
            if (code ~ /^[ \t]*#[ \t]*elif([^A-Za-z0-9_]|$)/) {
                if (sp > 0) {
                    cond = code; sub(/^[ \t]*#[ \t]*elif[ \t]*/, "", cond)
                    pp_cond[sp] = cond; in_pos[sp] = 1; pp_has_else[sp] = 1; pp_else_exec[sp] = 1
                }
                next
            }
            if (code ~ /^[ \t]*#[ \t]*else([^A-Za-z0-9_]|$)/) {
                if (sp > 0) { in_pos[sp] = 0; pp_has_else[sp] = 1 }
                next
            }
            if (code ~ /^[ \t]*#[ \t]*endif([^A-Za-z0-9_]|$)/) {
                if (sp > 0) {
                    if (pp_is_890[sp]) {
                        if (pp_has_global[sp] && !pp_has_else[sp]) {
                            printf "    %s:%d: [__CUDA_ARCH__ >= 890 wraps __global__ kernel with no #else fallback]\n", cur_rel, pp_if_ln[sp]
                            fails++
                        } else if (pp_in_global[sp] && !pp_has_else[sp]) {
                            printf "    %s:%d: [__CUDA_ARCH__ >= 890 inside __global__ kernel body has no #else fallback]\n", cur_rel, pp_if_ln[sp]
                            fails++
                        } else if ((pp_in_global[sp] || pp_has_global[sp]) && pp_has_else[sp] && !pp_else_exec[sp]) {
                            printf "    %s:%d: [__CUDA_ARCH__ >= 890 #else fallback branch is empty]\n", cur_rel, pp_if_ln[sp]
                            fails++
                        }
                    }
                    sp--
                }
                next
            }
            if (code ~ /^[ \t]*#/) next
            for (k = 1; k <= sp; k++) {
                if (pp_has_else[k] && !in_pos[k]) pp_else_exec[k] = 1
            }
            if (code ~ /(kind::mxf4|kind::mxf8f6f4|cvt\.rn\.f16x2\.e2m1x2)/) {
                has_guard = 0
                for (k = 1; k <= sp; k++) {
                    if (in_pos[k]) {
                        pc = pp_cond[k]
                        if (pc !~ /![ \t]*\(.*__CUDA_ARCH__/ &&
                            pc ~ /__CUDA_ARCH__[ \t]*>=[ \t]*1[0-9][0-9][0-9]/ &&
                            pc ~ /defined[ \t]*\([ \t]*__CUDA_ARCH_FAMILY_SPECIFIC__[ \t]*\)/) {
                            has_guard = 1; break
                        }
                    }
                }
                if (!has_guard) {
                    bad_reason = "missing defined(__CUDA_ARCH_FAMILY_SPECIFIC__) guard"
                    for (k = 1; k <= sp; k++) {
                        if (in_pos[k]) {
                            pc = pp_cond[k]
                            if (pc !~ /![ \t]*\(.*__CUDA_ARCH__/ &&
                                pc ~ /__CUDA_ARCH__[ \t]*>=[ \t]*(1000|1200)([^0-9]|$)/ &&
                                pc !~ /defined[ \t]*\([ \t]*__CUDA_ARCH_FAMILY_SPECIFIC__[ \t]*\)/) {
                                bad_reason = "guarded by __CUDA_ARCH__ >= 1000|1200 without defined(__CUDA_ARCH_FAMILY_SPECIFIC__)"
                                break
                            }
                        }
                    }
                    printf "    %s:%d: [Blackwell PTX %s] %s\n", cur_rel, FNR, bad_reason, trimmed
                    fails++
                }
            }
            if (code ~ /(^|[^A-Za-z0-9_])cudaOccupancyMaxActiveBlocksPerMultiprocessor([^A-Za-z0-9_]|$)/) has_occ[cur_rel] = 1
            if (!need_occ[cur_rel] && code ~ /(^|[^A-Za-z0-9_])self_rearming_grid_barrier[ \t]*\(/) {
                need_occ[cur_rel] = 1; need_occ_ln[cur_rel] = FNR; need_occ_sym[cur_rel] = "self_rearming_grid_barrier"
            }
            if (code ~ /(^|[^A-Za-z0-9_])cudaError_t[ \t]+launch_bf_int4_batch_fast[ \t]*\(/) {
                launch_bf_pending = 1; launch_bf_ln = FNR
            }
            if (launch_bf_pending) {
                if (index(code, "{") > 0) {
                    if (!need_occ[cur_rel]) {
                        need_occ[cur_rel] = 1; need_occ_ln[cur_rel] = launch_bf_ln; need_occ_sym[cur_rel] = "launch_bf_int4_batch_fast"
                    }
                    launch_bf_pending = 0
                } else if (index(code, ";") > 0) {
                    launch_bf_pending = 0
                }
            }
            if (brace_depth == 0 && code ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                g_pending = 1; g_paren = 0
                for (k = 1; k <= sp; k++) if (in_pos[k] && pp_is_890[k]) pp_has_global[k] = 1
            }
            if (g_pending) {
                g_paren += count_ch(code, "(") - count_ch(code, ")")
                if (g_paren <= 0) {
                    if (index(code, "{") > 0) { in_global = 1; g_pending = 0 }
                    else if (index(code, ";") > 0) { g_pending = 0 }
                }
            }
            brace_depth += count_ch(code, "{") - count_ch(code, "}")
            if (brace_depth <= 0) { brace_depth = 0; in_global = 0 }
        }
        END { flush_occ(); if (fails > 0) exit 1 }
    ' "$@"
}

# Gate 26b fast scanners (exact parity with _g26_scan_26b_{server,tokenizer,safetensors}).
gcf_scan_26b_server() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        FNR == 1 { rel = rel_path(root, FILENAME); in_block = 0; in_sq = 0; in_dq = 0 }
        {
            raw = $0; sub(/\r$/, "", raw)
            code = strip_code(raw, 1)
            if (code ~ /^[ \t]*$/) next
            if (code ~ /(^|[^A-Za-z0-9_])reset_for_test[ \t]*\(/ &&
                code !~ /^[ \t]*(pub[ \t]+)?fn[ \t]+(\([^)]*\)[ \t]+)?reset_for_test[ \t]*\(/) {
                printf "    %s:%d: [forbidden reset_for_test( call in live server route] %s\n", rel, FNR, trim_ws(raw)
                fails++
            }
            if (code ~ /(^|[^A-Za-z0-9_])is_localhost_name([^A-Za-z0-9_]|$)/) {
                printf "    %s:%d: [forbidden is_localhost_name loopback SSRF bypass] %s\n", rel, FNR, trim_ws(raw)
                fails++
            }
        }
        END { if (fails > 0) exit 1 }
    ' "$@"
}

gcf_scan_26b_tokenizer() {
    local root="$1" fpath="$2"
    _gcf_require_readable "${fpath}" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        FNR == 1 { rel = rel_path(root, FILENAME); in_block = 0 }
        {
            raw = $0; sub(/\r$/, "", raw)
            code = strip_code(raw, 0)
            if (code ~ /^[ \t]*$/) next
            if (code ~ /allow_special[ \t]*:[ \t]*true/ && index(code, "${") > 0) {
                printf "    %s:%d: [special-token injection: allow_special: true with interpolation] %s\n", rel, FNR, trim_ws(raw)
                fails++
            }
            if (code ~ /push_segment[ \t]*\([^)]*,[ \t]*true[ \t]*\)/ && index(code, "${") > 0) {
                printf "    %s:%d: [special-token injection: push_segment(..., true) with interpolation] %s\n", rel, FNR, trim_ws(raw)
                fails++
            }
        }
        END { if (fails > 0) exit 1 }
    ' "${fpath}"
}

gcf_scan_26b_safetensors() {
    local root="$1" fpath="$2"
    _gcf_require_readable "${fpath}" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        function check_fn() {
            if (join_ln > 0) {
                if (fn_body !~ /os\.real_path[ \t]*\(/ || fn_body !~ /\.starts_with[ \t]*\(/ || index(fn_body, "..") == 0) {
                    printf "    %s:%d: [unvalidated os.join_path(base_dir, shard_rel) missing canonical real_path/starts_with/.. check]\n", rel, join_ln
                    fails++
                }
                join_ln = 0; fn_body = ""
            }
        }
        FNR == 1 { rel = rel_path(root, FILENAME); in_block = 0; in_sq = 0; in_dq = 0; depth = 0; join_ln = 0; fn_body = "" }
        {
            raw = $0; sub(/\r$/, "", raw)
            code = strip_code(raw, 1)
            if (code ~ /^[ \t]*$/) next
            if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) check_fn()
            fn_body = fn_body "\n" code
            if (code ~ /os\.join_path[ \t]*\([ \t]*base_dir[ \t]*,[ \t]*shard_rel[ \t]*\)/) join_ln = FNR
            depth += count_ch(code, "{") - count_ch(code, "}")
            if (depth <= 0) { depth = 0; check_fn() }
        }
        END { check_fn(); if (fails > 0) exit 1 }
    ' "${fpath}"
}

# Gate 26c fast scanners (exact parity with _g26_scan_26c_{step,loop,media}).
gcf_scan_26c_step() {
    local root="$1" fpath="$2"
    _gcf_require_readable "${fpath}" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        FNR == 1 {
            rel = rel_path(root, FILENAME); in_block = 0; in_sq = 0; in_dq = 0; depth = 0
            in_bi = 0; bi_d = 0; in_be = 0; be_d = 0; be_ln = 0; be_body = ""
            in_bg = 0; bg_d = 0; bg_body = ""; bg_ok = 0; prev = ""; prev2 = ""; n_dry = 0
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = trim_ws(raw)
            code = strip_code(raw, 1)
            if (code ~ /^[ \t]*$/) next
            if (code ~ /if[ \t]+batch_outs[ \t]*:=[ \t]*batch_fn[ \t]*\(/) { in_bi = 1; bi_d = depth }
            if (in_bi && depth == bi_d + 1 && code ~ /\}[ \t]*else[ \t]*\{/) {
                in_bi = 0; in_be = 1; be_d = bi_d; be_ln = FNR; be_body = ""
            }
            if (in_be) {
                be_body = be_body "\n" code
                if (code ~ /dry_run_verify[ \t]*\(/) {
                    printf "    %s:%d: [dry_run_verify( inside forward_batch_fn error-fallback path] %s\n", rel, FNR, trimmed
                    fails++
                }
            }
            if (code ~ /else[ \t]+if[ \t]+s\.forward_batch_fn[ \t]*!=[ \t]*none[ \t]*\{/) {
                in_bg = 1; bg_d = depth; bg_body = ""; bg_ok = 0
            } else if (in_bg) {
                bg_body = bg_body "\n" code
            }
            if (code ~ /dry_run_verify[ \t]*\(/) {
                n_dry++
                dry_ln[n_dry] = FNR; dry_txt[n_dry] = trimmed
                dry_prev[n_dry] = prev; dry_prev2[n_dry] = prev2
                dry_bf_ok[n_dry] = bg_ok; bg_ok = 0
            }
            depth += count_ch(code, "{") - count_ch(code, "}")
            if (in_be && depth <= be_d) {
                if (be_body !~ /batch_faulted[ \t]*=[ \t]*true/) {
                    printf "    %s:%d: [forward_batch_fn error branch does not set batch_faulted = true; live requests can fall through to dry_run_verify()]\n", rel, be_ln
                    fails++
                }
                in_be = 0
            }
            if (in_bg && code ~ /\}[ \t]*else[ \t]*\{/) {
                if (bg_body ~ /(fault_job|continue|return)/) bg_ok = 1
                in_bg = 0
            } else if (in_bg && depth < bg_d) {
                in_bg = 0
            }
            prev2 = prev; prev = code
            if (depth <= 0) depth = 0
        }
        END {
            for (i = 1; i <= n_dry; i++) {
                ctx = dry_prev2[i] "\n" dry_prev[i]
                if (!dry_bf_ok[i] && ctx !~ /forward_batch_fn[ \t]*==[ \t]*none/ && ctx ~ /else[ \t]*\{/) {
                    printf "    %s:%d: [dry_run_verify( reached without forward_batch_fn == none guard] %s\n", rel, dry_ln[i], dry_txt[i]
                    fails++
                }
            }
            if (fails > 0) exit 1
        }
    ' "${fpath}"
}

gcf_scan_26c_loop() {
    local root="$1" fpath="$2"
    _gcf_require_readable "${fpath}" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        FNR == 1 { rel = rel_path(root, FILENAME); in_block = 0 }
        {
            raw = $0; sub(/\r$/, "", raw)
            code = strip_code(raw, 0)
            if (code ~ /^[ \t]*$/) next
            if (code ~ /step_batch_with_cfg[ \t]*\(.*or[ \t]*\{[ \t]*(\[\][ \t]*StepOutput[ \t]*\{[ \t]*\})?[ \t]*\}/) {
                printf "    %s:%d: [swallowed step_batch_with_cfg error] %s\n", rel, FNR, trim_ws(raw)
                fails++
            }
        }
        END { if (fails > 0) exit 1 }
    ' "${fpath}"
}

gcf_scan_26c_media() {
    local root="$1" fpath="$2"
    _gcf_require_readable "${fpath}" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        FNR == 1 { rel = rel_path(root, FILENAME); in_block = 0; depth = 0; fn_name = "" }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = trim_ws(raw)
            code = strip_code(raw, 0)
            if (code ~ /^[ \t]*$/) next
            if (depth == 0 && match(code, /^[ \t]*(pub[ \t]+)?fn[ \t]+/)) {
                sig = substr(code, RLENGTH + 1)
                sub(/^\([^)]*\)[ \t]*/, "", sig)
                bi = index(sig, "(")
                if (bi > 0) sig = substr(sig, 1, bi - 1)
                fn_name = trim_ws(sig)
            }
            if (index(code, "\x27[audio:") > 0) {
                printf "    %s:%d: [placeholder audio ASR transcript stub] %s\n", rel, FNR, trimmed
                fails++
            }
            if (fn_name == "synthesize_tts_lfm3_wav" && code ~ /math\.sin[ \t]*\([ \t]*2\.0[ \t]*\*[ \t]*math\.pi/) {
                printf "    %s:%d: [sine-wave beep TTS stub in synthesize_tts_lfm3_wav] %s\n", rel, FNR, trimmed
                fails++
            }
            if (fn_name == "dit_text_encode" && code ~ /sha256\.sum256[ \t]*\(/) {
                printf "    %s:%d: [toy SHA-256 text-encoder diffusion stub] %s\n", rel, FNR, trimmed
                fails++
            }
            if (fn_name == "run_qwen_image_diffusion" && code ~ /(dit_text_encode|dit_splitmix64|math\.tanh)[ \t]*\(/) {
                printf "    %s:%d: [toy SHA-256/splitmix64/tanh diffusion stub] %s\n", rel, FNR, trimmed
                fails++
            }
            depth += count_ch(code, "{") - count_ch(code, "}")
            if (depth <= 0) { depth = 0; fn_name = "" }
        }
        END { if (fails > 0) exit 1 }
    ' "${fpath}"
}

# Gate 26d CUDA fast scanner (exact parity with _g26_scan_26d_cuda).
gcf_scan_26d_cuda() {
    local root="$1" sync_spec="$2" launch_spec="$3"
    shift 3
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" -v sync_spec="${sync_spec}" -v launch_spec="${launch_spec}" "${_GCF_AWK_COMMON}"'
        function load_base(spec, dst,    parts, n, i, p, k, v) {
            if (spec == "") return
            n = split(spec, parts, ",")
            for (i = 1; i <= n; i++) {
                p = index(parts[i], "=")
                if (p > 0) {
                    k = substr(parts[i], 1, p - 1)
                    v = substr(parts[i], p + 1)
                    if (k != "") dst[k] = (v ~ /^[0-9]+$/) ? (v + 0) : 0
                }
            }
        }
        function is_one_dim(s) {
            s = trim_ws(s)
            return (s ~ /^(1u?|dim3[ \t]*\([ \t]*1u?([ \t]*,[ \t]*1u?){0,2}[ \t]*\))$/) ? 1 : 0
        }
        function launch_bad(cfg,    pd, cur, ch, i, n, na, args) {
            pd = 0; cur = ""; na = 0; n = length(cfg)
            for (i = 1; i <= n; i++) {
                ch = substr(cfg, i, 1)
                if (ch == "(") { pd++; cur = cur ch }
                else if (ch == ")") { pd--; cur = cur ch }
                else if (ch == "," && pd == 0) { args[++na] = cur; cur = "" }
                else cur = cur ch
            }
            args[++na] = cur
            return (na >= 2 && is_one_dim(args[2])) ? 1 : 0
        }
        BEGIN {
            load_base(sync_spec, s_allow)
            load_base(launch_spec, l_allow)
        }
        FNR == 1 {
            in_block = 0; depth = 0; loop_sp = 0; in_l = 0; lbuf = ""; lln = 0; lraw = ""
            delete loop_depth; delete loop_line
            rel = rel_path(root, FILENAME)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = trim_ws(raw)
            code = strip_code(raw, 0)
            if (code ~ /^[ \t]*$/) next
            if (code ~ /(^|[^A-Za-z0-9_])(for|while)[ \t]*\(/) {
                loop_sp++; loop_depth[loop_sp] = depth; loop_line[loop_sp] = FNR
            }
            if (loop_sp > 0 && code ~ /(^|[^A-Za-z0-9_])cudaStreamSynchronize[ \t]*\(/) {
                scnt[rel]++
                ssamp[rel] = ssamp[rel] sprintf("    %s:%d (loop at line %d): %s\n", rel, FNR, loop_line[loop_sp], trimmed)
            }
            scan = code
            while (length(scan) > 0) {
                if (in_l) {
                    p = index(scan, ">>>")
                    if (p > 0) {
                        lbuf = lbuf " " substr(scan, 1, p - 1)
                        if (launch_bad(lbuf)) {
                            lcnt[rel]++
                            lsamp[rel] = lsamp[rel] sprintf("    %s:%d: %s\n", rel, lln, lraw)
                        }
                        in_l = 0; lbuf = ""; scan = substr(scan, p + 3)
                    } else {
                        lbuf = lbuf " " scan; break
                    }
                } else {
                    p = index(scan, "<<<")
                    if (p > 0) {
                        rest = substr(scan, p + 3)
                        q = index(rest, ">>>")
                        if (q > 0) {
                            cfg = substr(rest, 1, q - 1)
                            if (launch_bad(cfg)) {
                                lcnt[rel]++
                                lsamp[rel] = lsamp[rel] sprintf("    %s:%d: %s\n", rel, FNR, trimmed)
                            }
                            scan = substr(rest, q + 3)
                        } else {
                            in_l = 1; lbuf = rest; lln = FNR; lraw = trimmed; break
                        }
                    } else {
                        break
                    }
                }
            }
            depth += count_ch(code, "{") - count_ch(code, "}")
            while (loop_sp > 0 && depth <= loop_depth[loop_sp]) loop_sp--
            if (depth <= 0) depth = 0
        }
        END {
            for (r in scnt) {
                lim = (r in s_allow) ? s_allow[r] : 0
                if (scnt[r] > lim) {
                    printf "    [26d-1 ratchet breach] %s: %d > baseline %d\n%s", r, scnt[r], lim, ssamp[r]
                    fails++
                }
            }
            for (r in lcnt) {
                lim = (r in l_allow) ? l_allow[r] : 0
                if (lcnt[r] > lim) {
                    printf "    [26d-2 ratchet breach] %s: %d > baseline %d\n%s", r, lcnt[r], lim, lsamp[r]
                    fails++
                }
            }
            if (fails > 0) exit 1
        }
    ' "$@"
}

# Gate 26d server fast scanner (exact parity with _g26_scan_26d_server).
gcf_scan_26d_server() {
    local root="$1"; shift
    [[ "$#" -gt 0 ]] || return 0
    _gcf_require_readable "$@" || return 1
    LC_ALL=C awk -v root="${root}" "${_GCF_AWK_COMMON}"'
        BEGIN {
            re_rb_io = "(C\\.fsync([^A-Za-z0-9_]|$)|put_page[ \t]*\\()"
            re_bounded = "(batch_cap|max_parallel|max_concurrency|max_workers|conn_sem|worker_sem|sem[ \t]*<-[ \t]*true)"
            re_fn_tight = "(batch_cap|max_parallel|max_concurrency|max_workers|chunk_size)"
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0; in_rb = 0; rb_pd = 0; rb_st = 0
            depth = 0; for_sp = 0; fn_ctx = ""
            delete for_depth; delete for_line; delete for_hdr; delete for_ctx
            rel = rel_path(root, FILENAME)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = trim_ws(raw)
            code = strip_code(raw, 2)
            if (code ~ /^[ \t]*$/) next
            if (!in_rb) {
                if (match(code, /(^|[^A-Za-z0-9_])(run_barrier|run_serialized)[ \t]*\(/)) {
                    sub_c = substr(code, RSTART + RLENGTH - 1)
                    in_rb = 1; rb_pd = 0; rb_st = 0
                    for (ci = 1; ci <= length(sub_c); ci++) {
                        ch = substr(sub_c, ci, 1)
                        if (ch == "(") { rb_pd++; rb_st = 1 }
                        else if (ch == ")" && rb_st) {
                            rb_pd--
                            if (rb_pd == 0) {
                                if (sub_c ~ re_rb_io) {
                                    printf "    %s:%d: [26d-3 blocking disk I/O in run_barrier/run_serialized] %s\n", rel, FNR, trimmed
                                    fails++
                                }
                                in_rb = 0; break
                            }
                        }
                    }
                }
            } else {
                if (code ~ re_rb_io) {
                    printf "    %s:%d: [26d-3 blocking disk I/O in run_barrier/run_serialized] %s\n", rel, FNR, trimmed
                    fails++
                }
                for (ci = 1; ci <= length(code); ci++) {
                    ch = substr(code, ci, 1)
                    if (ch == "(") rb_pd++
                    else if (ch == ")") {
                        rb_pd--
                        if (rb_pd <= 0) { in_rb = 0; break }
                    }
                }
            }
            if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) fn_ctx = ""
            for (k = 1; k <= for_sp; k++) for_ctx[k] = for_ctx[k] " " code
            if (code ~ /(^|[^A-Za-z0-9_])for[ \t]+/ || code ~ /(^|[^A-Za-z0-9_])for[ \t]*\{/) {
                for_sp++
                for_depth[for_sp] = depth; for_line[for_sp] = FNR
                for_hdr[for_sp] = code; for_ctx[for_sp] = code
            }
            if (for_sp > 0 && code ~ /(^|[^A-Za-z0-9_])spawn[ \t]+/) {
                bounded = (fn_ctx ~ re_bounded) ? 1 : 0
                for (k = 1; k <= for_sp && !bounded; k++) {
                    if (for_ctx[k] ~ re_bounded) bounded = 1
                    else if (index(for_hdr[k], "end_idx") > 0 && fn_ctx ~ re_fn_tight) bounded = 1
                }
                if (!bounded) {
                    printf "    %s:%d (for loop at line %d): [26d-4 unbounded spawn] %s\n", rel, FNR, for_line[for_sp], trimmed
                    fails++
                }
            }
            fn_ctx = fn_ctx " " code
            depth += count_ch(code, "{") - count_ch(code, "}")
            while (for_sp > 0 && depth <= for_depth[for_sp]) {
                delete for_depth[for_sp]; delete for_line[for_sp]; delete for_hdr[for_sp]; delete for_ctx[for_sp]
                for_sp--
            }
            if (depth <= 0) { depth = 0; fn_ctx = "" }
        }
        END { if (fails > 0) exit 1 }
    ' "$@"
}
