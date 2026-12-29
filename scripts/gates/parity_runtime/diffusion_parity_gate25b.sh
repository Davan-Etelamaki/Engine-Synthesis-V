#!/usr/bin/env bash
# Scope: Gate 25b — Mandatory per-architecture/component GPU-vs-CPU numerical
# differential parity test verification and self-test suite.
# Sourced by scripts/gates/parity_runtime/diffusion_parity_gates.sh (pure bash/awk/grep).

set -o pipefail
check_gate_25b_diffusion_gpu_cpu_parity() {
    local root="$1"
    local diff_dir="${root}/src/diffusion"
    if [[ ! -d "${diff_dir}" ]]; then
        echo "  [FAIL] Gate 25b: missing ${diff_dir}" >&2
        return 1
    fi

    local test_files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && test_files+=("${f}")
    done < <(find "${diff_dir}" -type f -name '*_gpu_test.v' | sort)

    if [[ "${#test_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 25b: scanned 0 src/diffusion/*_gpu_test.v files" >&2
        return 1
    fi

    local report=""
    report="$(awk -v root="${root}" '
        function strip_comments_and_strs(line,    raw_out, ns_out, i, n, ch, nxt) {
            raw_out = ""
            ns_out = ""
            i = 1
            n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") {
                        in_block = 0
                        i += 2
                    } else {
                        i++
                    }
                    continue
                }
                if (in_sq) {
                    raw_out = raw_out ch
                    if (ch == "\\" && i < n) { raw_out = raw_out nxt; i += 2; continue }
                    if (ch == "\x27") { in_sq = 0; ns_out = ns_out "\x27\x27" }
                    i++; continue
                }
                if (in_dq) {
                    raw_out = raw_out ch
                    if (ch == "\\" && i < n) { raw_out = raw_out nxt; i += 2; continue }
                    if (ch == "\"") { in_dq = 0; ns_out = ns_out "\"\"" }
                    i++; continue
                }
                if (ch == "/" && nxt == "/") {
                    break
                }
                if (ch == "/" && nxt == "*") {
                    in_block = 1
                    i += 2
                    continue
                }
                if (ch == "\x27") {
                    in_sq = 1
                    raw_out = raw_out ch
                    i++
                    continue
                }
                if (ch == "\"") {
                    in_dq = 1
                    raw_out = raw_out ch
                    i++
                    continue
                }
                raw_out = raw_out ch
                ns_out = ns_out ch
                i++
            }
            cur_raw = raw_out
            cur_nostr = ns_out
        }
        function trim_ws(s) {
            gsub(/^[ \t]+|[ \t]+$/, "", s)
            return s
        }
        function strip_outer_parens(s,    pd, i, ch, ok_wrap) {
            s = trim_ws(s)
            while (length(s) >= 2 && substr(s, 1, 1) == "(" && substr(s, length(s), 1) == ")") {
                pd = 0; ok_wrap = 1
                for (i = 1; i < length(s); i++) {
                    ch = substr(s, i, 1)
                    if (ch == "(") pd++
                    else if (ch == ")") { pd--; if (pd == 0) { ok_wrap = 0; break } }
                }
                if (!ok_wrap) break
                s = trim_ws(substr(s, 2, length(s) - 2))
            }
            return s
        }
        function parse_num_lit(s,    inner) {
            s = strip_outer_parens(s)
            if (match(s, /^(f32|f64)[ \t]*\(/)) {
                if (substr(s, length(s), 1) == ")") {
                    inner = substr(s, RLENGTH + 1, length(s) - RLENGTH - 1)
                    s = strip_outer_parens(inner)
                }
            }
            if (s ~ /^\+?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/) return s + 0
            return ""
        }
        function is_const_only_expr(s,    t) {
            t = s
            gsub(/\b(f32|f64|int|i32|i64|u32|u64|usize|isize|true|false)\b/, "", t)
            gsub(/[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?/, "", t)
            gsub(/[ \t()+\-*\/,]/, "", t)
            return (t == "") ? 1 : 0
        }
        function parse_fn_params(sig_line, fid,    pstart, inner, pd, i, ch, cur, np, pt, pname) {
            sub(/^[ \t]*(pub[ \t]+)?fn[ \t]+/, "", sig_line)
            sub(/^\([^)]*\)[ \t]*/, "", sig_line)
            pstart = index(sig_line, "(")
            if (pstart == 0) return
            inner = substr(sig_line, pstart + 1)
            pd = 0; cur = ""; np = 0
            for (i = 1; i <= length(inner); i++) {
                ch = substr(inner, i, 1)
                if (ch == "(" || ch == "[" || ch == "{") { pd++; cur = cur ch }
                else if (ch == ")" || ch == "]" || ch == "}") {
                    if (pd == 0) {
                        pt = trim_ws(cur)
                        if (pt != "") {
                            np++
                            pname = pt
                            sub(/[ \t].*/, "", pname)
                            if (pname ~ /^[A-Za-z_][A-Za-z0-9_]*$/) {
                                fn_param_idx[fid SUBSEP pname] = np
                            }
                        }
                        break
                    }
                    pd--; cur = cur ch
                } else if (ch == "," && pd == 0) {
                    pt = trim_ws(cur)
                    if (pt != "") {
                        np++
                        pname = pt
                        sub(/[ \t].*/, "", pname)
                        if (pname ~ /^[A-Za-z_][A-Za-z0-9_]*$/) {
                            fn_param_idx[fid SUBSEP pname] = np
                        }
                    }
                    cur = ""
                } else {
                    cur = cur ch
                }
            }
        }
        function extract_call_args_ok(ns, callee, req_str, fpath,    flat, pat, scan, inner, pd, n_args, cur, i, ch, args, nreq, reqs, ri, parts, pidx, plim, av, nv, all_ok) {
            flat = ns
            gsub(/[\r\n]+/, " ", flat)
            pat = "(^|[^A-Za-z0-9_.])" callee "[ \t]*\\("
            scan = flat
            nreq = split(req_str, reqs, "|")
            while (match(scan, pat)) {
                inner = substr(scan, RSTART + RLENGTH)
                pd = 0; n_args = 0; cur = ""
                delete args
                for (i = 1; i <= length(inner); i++) {
                    ch = substr(inner, i, 1)
                    if (ch == "(" || ch == "[" || ch == "{") { pd++; cur = cur ch }
                    else if (ch == ")" || ch == "]" || ch == "}") {
                        if (pd == 0) {
                            args[++n_args] = trim_ws(cur)
                            break
                        }
                        pd--; cur = cur ch
                    } else if (ch == "," && pd == 0) {
                        args[++n_args] = trim_ws(cur)
                        cur = ""
                    } else {
                        cur = cur ch
                    }
                }
                all_ok = 1
                for (ri = 1; ri <= nreq; ri++) {
                    if (reqs[ri] == "") continue
                    split(reqs[ri], parts, ":")
                    pidx = parts[1] + 0
                    plim = parts[2] + 0
                    if (pidx < 1 || pidx > n_args) { all_ok = 0; break }
                    av = trim_ws(args[pidx])
                    nv = parse_num_lit(av)
                    if (nv == "" && (fpath SUBSEP av) in file_const) nv = file_const[fpath SUBSEP av]
                    if (nv == "" || nv < 0 || nv > plim) { all_ok = 0; break }
                }
                if (all_ok) return 1
                scan = substr(inner, 1)
            }
            return 0
        }
        function collect_call_blob(ns,    body, flat, scan, blob, inner, pd, i, ch, cname) {
            # Strip the leading `fn ...(...)` signature line so parameter lists cannot masquerade as calls.
            body = ns
            sub(/^[ \t\r\n]*(pub[ \t]+)?fn[ \t]+[^\n]*/, "", body)
            flat = body
            gsub(/[\r\n]+/, " ", flat)
            scan = flat
            blob = ""
            while (match(scan, /[A-Za-z_][A-Za-z0-9_]*[ \t]*\(/)) {
                cname = substr(scan, RSTART, RLENGTH)
                sub(/[ \t]*\($/, "", cname)
                inner = substr(scan, RSTART + RLENGTH)
                pd = 0
                for (i = 1; i <= length(inner); i++) {
                    ch = substr(inner, i, 1)
                    if (ch == "(") pd++
                    else if (ch == ")") {
                        if (pd == 0) {
                            blob = blob " " cname " " substr(inner, 1, i - 1)
                            break
                        }
                        pd--
                    }
                }
                scan = inner
            }
            return tolower(blob)
        }
        function close_fn() {
            if (cur_fid > 0) {
                fn_raw[cur_fid] = buf_raw
                fn_nostr[cur_fid] = buf_nostr
                cur_fid = 0
                buf_raw = ""
                buf_nostr = ""
            }
        }
        BEGIN {
            req_list = "qwen_image_21 qwen_image_v1 flux3_klein flux1 flux2 sd35 sdxl sd15 vae_qwen21 vae_kl text_encoder_qwen text_encoder_clip_t5 controlnet"
            n_req = split(req_list, req, " ")
            n_fns = 0
            cur_fid = 0
            depth = 0
        }
        FNR == 1 {
            close_fn()
            in_block = 0
            in_sq = 0
            in_dq = 0
            depth = 0
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            line = $0
            sub(/\r$/, "", line)
            strip_comments_and_strs(line)
            if (cur_nostr ~ /^[ \t]*$/) next

            if (depth == 0 && cur_nostr ~ /^[ \t]*(pub[ \t]+)?const[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*=[^=]/) {
                c_ln = cur_nostr
                sub(/^[ \t]*(pub[ \t]+)?const[ \t]+/, "", c_ln)
                c_eq = index(c_ln, "=")
                c_name = trim_ws(substr(c_ln, 1, c_eq - 1))
                c_val = parse_num_lit(substr(c_ln, c_eq + 1))
                if (c_name != "" && c_val != "") file_const[rel SUBSEP c_name] = c_val
            }

            if (depth == 0 && cur_nostr ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                sig = cur_nostr
                sub(/^[ \t]*(pub[ \t]+)?fn[ \t]+/, "", sig)
                sub(/^\([^)]*\)[ \t]*/, "", sig)
                sub(/\(.*/, "", sig)
                gsub(/^[ \t]+|[ \t]+$/, "", sig)
                if (sig != "") {
                    n_fns++
                    cur_fid = n_fns
                    fn_file[cur_fid] = rel
                    fn_name[cur_fid] = sig
                    fn_is_test[cur_fid] = (sig ~ /^test_/) ? 1 : 0
                    parse_fn_params(cur_nostr, cur_fid)
                    buf_raw = ""
                    buf_nostr = ""
                }
            }

            if (cur_fid > 0) {
                buf_raw = buf_raw "\n" cur_raw
                buf_nostr = buf_nostr "\n" cur_nostr
            }

            opens = gsub(/\{/, "{", cur_nostr)
            closes = gsub(/\}/, "}", cur_nostr)
            depth += (opens - closes)
            if (depth <= 0) {
                depth = 0
                close_fn()
            }
        }
        END {
            close_fn()

            # Verify each function BOTH computes a real diff-derived metric variable
            # (exact rel_l2 / max_abs / max_err / l2_err, or tuple from *_rel_l2_and_max*)
            # AND asserts that metric on the LHS of < or <= against a bounded numeric
            # literal/const (<= 0.02 for rel_l2/l2_err, <= 0.25 for max_abs/max_err), or
            # for non-test helpers against a parameter verified at every caller site.
            for (i = 1; i <= n_fns; i++) {
                ns = fn_nostr[i]
                f = fn_file[i]
                n_ev = 0
                delete ev
                delete is_ev
                delete ev_lim
                delete diff_vars
                delete local_const
                n_lines = split(ns, flines, "\n")
                for (li = 1; li <= n_lines; li++) {
                    ln = flines[li]
                    gsub(/^[ \t]+|[ \t]+$/, "", ln)
                    if (ln == "" || ln ~ /^assert([^A-Za-z0-9_]|$)/) continue

                    # Strip leading `mut ` for assignment parsing.
                    aln = ln
                    if (aln ~ /^mut[ \t]+/) sub(/^mut[ \t]+/, "", aln)

                    # Match `var1[, var2...] := expr` or `var1 = expr` (not ==, !=, <=, >=).
                    if (match(aln, /^[A-Za-z_][A-Za-z0-9_]*([ \t]*,[ \t]*[A-Za-z_][A-Za-z0-9_]*)*[ \t]*(:=|=)[^=]/)) {
                        op_pos = index(aln, ":=")
                        if (op_pos > 0) {
                            lhs = substr(aln, 1, op_pos - 1)
                            rhs = substr(aln, op_pos + 2)
                        } else {
                            op_pos = index(aln, "=")
                            lhs = substr(aln, 1, op_pos - 1)
                            rhs = substr(aln, op_pos + 1)
                        }
                        lhs = trim_ws(lhs)
                        rhs = trim_ws(rhs)

                        # Track local numeric constant bindings (e.g. `tol := 0.02`).
                        cnum = parse_num_lit(rhs)
                        if (cnum != "" && lhs ~ /^[A-Za-z_][A-Za-z0-9_]*$/) {
                            local_const[lhs] = cnum
                        } else if (lhs ~ /^[A-Za-z_][A-Za-z0-9_]*$/) {
                            delete local_const[lhs]
                        }

                        # Reject pure constant-only expressions (e.g. `0.0`, `0.0 + 0.0`, `f64(0.0)`).
                        if (is_const_only_expr(rhs)) continue

                        rhs_is_tuple_metric = (rhs ~ /[A-Za-z_][A-Za-z0-9_]*(_rel_l2_and_max_abs|_rel_l2_and_max)[ \t]*\(/) ? 1 : 0
                        rhs_has_diff_call = (rhs_is_tuple_metric || rhs ~ /(math\.sqrt|math\.abs)[ \t]*\(/ || rhs ~ /[A-Za-z_][A-Za-z0-9_]*(_diff|_err|_rel_l2|_l2_err|_max_abs|_max_err)[ \t]*\(/ || rhs ~ /^(rel_l2|l2_err|max_abs|max_err)[ \t]*\(/) ? 1 : 0
                        rhs_uses_diff_var = 0
                        for (dv in diff_vars) {
                            if (rhs ~ ("(^|[^A-Za-z0-9_])" dv "([^A-Za-z0-9_]|$)")) {
                                rhs_uses_diff_var = 1
                                break
                            }
                        }

                        nlhs = split(lhs, lvars, ",")
                        for (lv = 1; lv <= nlhs; lv++) {
                            vn = trim_ws(lvars[lv])
                            if (vn == "" || vn == "_") continue
                            if (rhs_has_diff_call) diff_vars[vn] = 1
                            lhs_exact_rel = (vn ~ /^(rel_l2|l2_err)$/) ? 1 : 0
                            lhs_exact_max = (vn ~ /^(max_abs|max_err)$/) ? 1 : 0
                            if ((lhs_exact_rel || lhs_exact_max) && (rhs_has_diff_call || rhs_uses_diff_var)) {
                                if (!(vn in is_ev)) {
                                    is_ev[vn] = 1
                                    ev[++n_ev] = vn
                                }
                                ev_lim[vn] = lhs_exact_rel ? 0.02 : 0.25
                            } else if (rhs_is_tuple_metric && (lv == 1 || lv == 2)) {
                                if (!(vn in is_ev)) {
                                    is_ev[vn] = 1
                                    ev[++n_ev] = vn
                                }
                                ev_lim[vn] = (lv == 1) ? 0.02 : 0.25
                            }
                        }
                    }
                }

                bound_ok = 0
                param_reqs = ""
                if (n_ev > 0) {
                    for (li = 1; li <= n_lines; li++) {
                        ln = flines[li]
                        gsub(/^[ \t]+|[ \t]+$/, "", ln)
                        if (ln !~ /^assert[ \t]+/) continue
                        cond = ln
                        sub(/^assert[ \t]+/, "", cond)
                        # Keep only the boolean condition before any top-level message comma.
                        pd = 0
                        cut = length(cond)
                        for (ci = 1; ci <= length(cond); ci++) {
                            ch = substr(cond, ci, 1)
                            if (ch == "(" || ch == "[" || ch == "{") pd++
                            else if (ch == ")" || ch == "]" || ch == "}") { if (pd > 0) pd-- }
                            else if (ch == "," && pd == 0) { cut = ci - 1; break }
                        }
                        cond = substr(cond, 1, cut)
                        # Split compound boolean clauses (&& / ||) so each bound check binds its own variable.
                        tmp_cond = cond
                        gsub(/&&|\|\|/, "\n", tmp_cond)
                        n_cl = split(tmp_cond, clauses, "\n")
                        for (cli = 1; cli <= n_cl; cli++) {
                            cl = trim_ws(clauses[cli])
                            # Require metric identifier strictly on LHS of < or <= (reject inverted `0.0 <= rel_l2`).
                            if (!match(cl, /^[A-Za-z_][A-Za-z0-9_]*[ \t]*(<=|<)[ \t]*[^=<>]+$/)) continue
                            lhs_tok = cl
                            sub(/[ \t]*(<=|<).*$/, "", lhs_tok)
                            lhs_tok = trim_ws(lhs_tok)
                            if (!(lhs_tok in is_ev)) continue
                            rhs_tok = cl
                            sub(/^[A-Za-z_][A-Za-z0-9_]*[ \t]*(<=|<)[ \t]*/, "", rhs_tok)
                            rhs_tok = trim_ws(rhs_tok)
                            lim = ev_lim[lhs_tok]
                            rnum = parse_num_lit(rhs_tok)
                            if (rnum == "" && (rhs_tok in local_const)) rnum = local_const[rhs_tok]
                            if (rnum == "" && ((f SUBSEP rhs_tok) in file_const)) rnum = file_const[f SUBSEP rhs_tok]
                            if (rnum != "") {
                                if (rnum >= 0 && rnum <= lim) bound_ok = 1
                            } else if (!fn_is_test[i] && ((i SUBSEP rhs_tok) in fn_param_idx)) {
                                # Non-test helper asserts metric < param; callers must pass a bounded literal/const.
                                pidx = fn_param_idx[i SUBSEP rhs_tok]
                                req_item = pidx ":" lim
                                if (index("|" param_reqs "|", "|" req_item "|") == 0) {
                                    param_reqs = (param_reqs == "") ? req_item : (param_reqs "|" req_item)
                                }
                                bound_ok = 1
                            }
                        }
                    }
                }

                if (bound_ok) {
                    fn_parity[i] = 1
                    fn_param_reqs[i] = param_reqs
                    helper_parity[fn_file[i] SUBSEP fn_name[i]] = 1
                }
            }

            # Propagate parity through same-file helper calls (fixed-point).
            # If helper asserts against a parameter, require the caller to pass a bounded literal/const.
            changed = 1
            while (changed) {
                changed = 0
                for (i = 1; i <= n_fns; i++) {
                    if (fn_parity[i]) continue
                    ns = fn_nostr[i]
                    f = fn_file[i]
                    for (j = 1; j <= n_fns; j++) {
                        if (j == i || fn_file[j] != f || !fn_parity[j] || fn_is_test[j]) continue
                        hn = fn_name[j]
                        if (ns ~ ("(^|[^A-Za-z0-9_])" hn "[ \t]*\\(")) {
                            if (fn_param_reqs[j] != "") {
                                if (!extract_call_args_ok(ns, hn, fn_param_reqs[j], f)) continue
                            }
                            fn_parity[i] = 1
                            fn_param_reqs[i] = ""
                            helper_parity[f SUBSEP fn_name[i]] = 1
                            changed = 1
                            break
                        }
                    }
                }
            }

            # Check every required target has at least one test_ function with bound parity.
            # Anchor target matching to fn_name[i] or a call expression inside fn_nostr[i]
            # (reject bare variable/parameter mentions and comments).
            for (i = 1; i <= n_fns; i++) {
                if (!fn_is_test[i] || !fn_parity[i]) continue
                anchor_blob = tolower(fn_name[i]) " " collect_call_blob(fn_nostr[i])
                for (r = 1; r <= n_req; r++) {
                    tgt = req[r]
                    if (!covered[tgt] && anchor_blob ~ ("(^|[^a-z0-9])" tgt "([^a-z0-9]|$)")) {
                        covered[tgt] = 1
                        witness[tgt] = fn_file[i] ":" fn_name[i]
                    }
                }
            }

            missing = 0
            for (r = 1; r <= n_req; r++) {
                tgt = req[r]
                if (!covered[tgt]) {
                    printf "    missing GPU-vs-CPU parity test (computed rel_l2/max_abs bound-asserted): %s\n", tgt
                    missing++
                }
            }
            if (missing > 0) exit 1
        }
    ' "${test_files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 25b: missing per-architecture/component GPU-vs-CPU numerical differential parity tests:" >&2
        printf '%s\n' "${report}" >&2
        return 1
    }

    return 0
}

run_gate_25b_self_test() {
    local td="$1"
    # 8. Gate 25b anti-evasion: string-literal token soup must NOT satisfy 13 parity targets
    local sab25b="${td}/sab_25b_soup"
    mkdir -p "${sab25b}/src/diffusion"
    cat > "${sab25b}/src/diffusion/fake_gpu_test.v" <<'EOF'
module diffusion
fn test_fake_token_soup() {
	_ = 'qwen_image_21 qwen_image_v1 flux3_klein flux1 flux2 sd35 sdxl sd15 vae_qwen21 vae_kl text_encoder_qwen text_encoder_clip_t5 controlnet'
	rel_l2 := 0.0
	assert rel_l2 < 0.1
}
EOF
    if check_gate_25b_diffusion_gpu_cpu_parity "${sab25b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25b string-literal token soup) did not fire RED" >&2; return 1
    fi
    # 8b. Gate 25b anti-evasion: computing rel_l2 without asserting THAT variable must fail RED
    local sab25b_co="${td}/sab_25b_cooccur"
    mkdir -p "${sab25b_co}/src/diffusion"
    cat > "${sab25b_co}/src/diffusion/cooccur_gpu_test.v" <<'EOF'
module diffusion
fn compute_err(a []f32, b []f32) f64 { return 0.0 }
fn test_qwen_image_21_fake_cooccur(qwen_image_21 bool) {
	rel_l2 := compute_err([]f32{}, []f32{})
	_ = rel_l2
	other_ok := 0.01
	assert other_ok < 0.1
}
EOF
    if check_gate_25b_diffusion_gpu_cpu_parity "${sab25b_co}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25b unbound rel_l2 co-occurrence) did not fire RED" >&2; return 1
    fi
    # 8c. Gate 25b anti-evasion: constant literal rel_l2 := 0.0 asserted must fail RED
    local sab25b_lit="${td}/sab_25b_lit"
    mkdir -p "${sab25b_lit}/src/diffusion"
    cat > "${sab25b_lit}/src/diffusion/lit_gpu_test.v" <<'EOF'
module diffusion
fn test_qwen_image_21_const_lit(qwen_image_21 bool) {
	rel_l2 := 0.0
	assert rel_l2 < 0.1
}
EOF
    if check_gate_25b_diffusion_gpu_cpu_parity "${sab25b_lit}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25b constant rel_l2 := 0.0) did not fire RED" >&2; return 1
    fi
    # 8c-2. Gate 25b tightened: positive control covering all 13 targets with bounded real metrics
    local pos25b="${td}/pos_25b"
    mkdir -p "${pos25b}/src/diffusion"
    cat > "${pos25b}/src/diffusion/valid_gpu_test.v" <<'EOF'
module diffusion
fn compute_rel_l2_and_max_abs(a []f32, b []f32) (f64, f64) { return 0.0, 0.0 }
fn test_all_valid_parity_qwen_image_21_qwen_image_v1_flux3_klein_flux1_flux2_sd35_sdxl_sd15_vae_qwen21_vae_kl_text_encoder_qwen_text_encoder_clip_t5_controlnet() {
	rel_l2, max_abs := compute_rel_l2_and_max_abs([]f32{}, []f32{})
	assert rel_l2 <= 0.02
	assert max_abs < 0.25
}
EOF
    if ! check_gate_25b_diffusion_gpu_cpu_parity "${pos25b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 25b positive control failed" >&2; return 1
    fi
    echo "  [PASS] Gate 25b positive control (13/13 anchored targets, bounded rel_l2<=0.02 & max_abs<0.25): GREEN"

    # 8c-3. Gate 25b tightened sabotages: unbounded tol, inverted bound, unknown var, over-broad metric, const expr, tautology, bare target mention
    local sab25b_t="${td}/sab_25b_tight"
    mkdir -p "${sab25b_t}/src/diffusion"
    local tcase
    for tcase in unbounded inverted unknown_var broad_lhs const_expr tautology bare_mention helper_unbounded; do
        case "${tcase}" in
            unbounded)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn compute_err(a []f32, b []f32) f64 { return 0.0 }
fn test_qwen_image_21_unbounded() {
	rel_l2 := compute_err([]f32{}, []f32{})
	assert rel_l2 < 100.0
}
EOF
                ;;
            inverted)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn compute_err(a []f32, b []f32) f64 { return 0.0 }
fn test_qwen_image_21_inverted() {
	rel_l2 := compute_err([]f32{}, []f32{})
	assert 0.0 <= rel_l2
}
EOF
                ;;
            unknown_var)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn compute_err(a []f32, b []f32) f64 { return 0.0 }
fn test_qwen_image_21_unknown_var(unknown_var f64) {
	rel_l2 := compute_err([]f32{}, []f32{})
	assert rel_l2 < unknown_var
}
EOF
                ;;
            broad_lhs)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn test_qwen_image_21_broad_lhs(x f64) {
	max_items := x
	assert max_items < 0.02
}
EOF
                ;;
            const_expr)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn test_qwen_image_21_const_expr() {
	rel_l2 := 0.0 + 0.0
	assert rel_l2 < 0.02
}
EOF
                ;;
            tautology)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn test_qwen_image_21_tautology(x f64) {
	rel_l2 := 1.0 * x
	assert rel_l2 < 0.02
}
EOF
                ;;
            bare_mention)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn compute_rel_l2_and_max_abs(a []f32, b []f32) (f64, f64) { return 0.0, 0.0 }
fn test_fake_name(qwen_image_21 bool) {
	_ = qwen_image_21
	rel_l2, max_abs := compute_rel_l2_and_max_abs([]f32{}, []f32{})
	assert rel_l2 < 0.02
	assert max_abs < 0.05
}
EOF
                ;;
            helper_unbounded)
                cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn check_parity(got []f32, ref []f32, max_rel_l2 f64, max_abs_lim f64) {
	ad := math.abs(0.0)
	max_abs = ad
	rel_l2 := math.sqrt(ad)
	assert rel_l2 < max_rel_l2
	assert max_abs < max_abs_lim
}
fn test_qwen_image_21_helper_unbounded() {
	check_parity([]f32{}, []f32{}, 100.0, 0.05)
}
EOF
                ;;
        esac
        local tout=""
        if tout="$(check_gate_25b_diffusion_gpu_cpu_parity "${sab25b_t}" 2>&1)"; then
            echo "SELF-TEST FAIL: sabotage (Gate 25b ${tcase}) did not fire RED" >&2; return 1
        fi
        if ! printf '%s\n' "${tout}" | grep -qE 'missing GPU-vs-CPU parity test.*: qwen_image_21$'; then
            echo "SELF-TEST FAIL: sabotage (Gate 25b ${tcase}) falsely marked qwen_image_21 covered" >&2
            printf '%s\n' "${tout}" >&2
            return 1
        fi
    done
    # Also verify Gate 25b rejects unbounded max_abs (> 0.25) specifically for qwen_image_21.
    cat > "${sab25b_t}/src/diffusion/t_gpu_test.v" <<'EOF'
module diffusion
fn compute_err(a []f32, b []f32) f64 { return 0.0 }
fn test_qwen_image_21_max_abs_unbounded() {
	max_abs := compute_err([]f32{}, []f32{})
	assert max_abs < 0.5
}
EOF
    local tout_ma=""
    if tout_ma="$(check_gate_25b_diffusion_gpu_cpu_parity "${sab25b_t}" 2>&1)"; then
        echo "SELF-TEST FAIL: sabotage (Gate 25b max_abs_unbounded) did not fire RED" >&2; return 1
    fi
    if ! printf '%s\n' "${tout_ma}" | grep -qE 'missing GPU-vs-CPU parity test.*: qwen_image_21$'; then
        echo "SELF-TEST FAIL: sabotage (Gate 25b max_abs_unbounded) falsely marked qwen_image_21 covered" >&2
        return 1
    fi
    echo "  [PASS] Sabotage (Gate 25b token soup + unbound + const + unbounded/max_abs_unbounded/inverted/unknown/broad/const_expr/tautology/bare_mention/helper_unbounded): RED"
}
