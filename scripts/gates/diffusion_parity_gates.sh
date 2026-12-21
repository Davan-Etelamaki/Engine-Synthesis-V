#!/usr/bin/env bash
# Scope: Gate 25 — Zero fabricated/shortcut diffusion GPU pipelines (25a),
# mandatory per-architecture GPU-vs-CPU numerical differential parity tests (25b),
# class-wide anti-deception shortcut bans (25c), runtime wiring invariants (25d),
# and raw struct-pointer equality / SHA-1-only git-SHA regex bans (25e).
# Works both sourced by scripts/check_gpu_contracts.sh and executed standalone
# (by scripts/check_compliance.sh or CLI with --repo <path>).
# Pure bash/awk/grep implementation (zero dynamic scripting interpreters).

check_gate_25a_no_fake_diffusion_gpu() {
    local root="$1"
    local diff_dir="${root}/src/diffusion"
    if [[ ! -d "${diff_dir}" ]]; then
        echo "  [FAIL] Gate 25a: missing ${diff_dir}" >&2
        return 1
    fi

    local files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && files+=("${f}")
    done < <(find "${diff_dir}" -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | sort)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 25a: scanned 0 non-test src/diffusion/*.v files" >&2
        return 1
    fi

    local hits=""
    hits="$(awk -v root="${root}" '
        function strip_comments(line,    out, i, n, ch, nxt) {
            out = ""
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
                    out = out ch
                    if (ch == "\\" && i < n) { out = out nxt; i += 2; continue }
                    if (ch == "\x27") in_sq = 0
                    i++; continue
                }
                if (in_dq) {
                    out = out ch
                    if (ch == "\\" && i < n) { out = out nxt; i += 2; continue }
                    if (ch == "\"") in_dq = 0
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
                if (ch == "\x27") in_sq = 1
                else if (ch == "\"") in_dq = 1
                out = out ch
                i++
            }
            return out
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = raw
            gsub(/^[ \t]+|[ \t]+$/, "", trimmed)

            # Check comment-admitted synthetic fallback weights on raw line.
            if (tolower(raw) ~ /arbitrary synthetic weights/) {
                printf "    %s:%d: %s\n", rel, FNR, trimmed
                fails++
                next
            }

            code = strip_comments(raw)
            if (code ~ /^[ \t]*$/) next

            reason = ""
            if (code ~ /(make_bf16_const|make_bf16_vec)/) {
                reason = "synthetic BF16 weight fabricator"
            } else if (code ~ /center_w[ \t]*:=/) {
                reason = "hardcoded center_w weight fabricator"
            } else if (code ~ /h_(shift|scale|gate)[ \t]*:=.*make_bf16/) {
                reason = "synthetic modulation tensor (h_shift/h_scale/h_gate)"
            } else if (code ~ /(^|[^A-Za-z0-9_])seq_len[ \t]*:=[ \t]*4([^A-Za-z0-9_]|$)/) {
                reason = "hardcoded dummy seq_len := 4 shortcut"
            } else if (code ~ /(^|[^A-Za-z0-9_])num_heads[ \t]*:=[ \t]*2([^A-Za-z0-9_]|$)/) {
                reason = "hardcoded dummy num_heads := 2 shortcut"
            } else if (code ~ /(pick_dit_exl3_layer|pick_dit_dense_layer|find_vae_gamma|find_vae_conv|pack_latent_to_tokens|unpack_tokens_to_latent)/) {
                reason = "single-layer role-picking or latent-packing shortcut"
            }
            if (reason != "") {
                printf "    %s:%d: [%s] %s\n", rel, FNR, reason, trimmed
                fails++
            }
        }
        END { if (fails > 0) exit 1 }
    ' "${files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 25a: fabricated weights / dummy shortcuts in prod src/diffusion/*.v:" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    }

    return 0
}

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
    done < <(find "${diff_dir}" -maxdepth 1 -type f -name '*_gpu_test.v' | sort)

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
                if (ch == "\x27") { in_sq = 1; raw_out = raw_out ch; i++; continue }
                if (ch == "\"") { in_dq = 1; raw_out = raw_out ch; i++; continue }
                raw_out = raw_out ch
                ns_out = ns_out ch
                i++
            }
            cur_raw = raw_out
            cur_nostr = ns_out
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
            in_block = 0; in_sq = 0; in_dq = 0; depth = 0
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            line = $0
            sub(/\r$/, "", line)
            strip_comments_and_strs(line)
            if (cur_nostr ~ /^[ \t]*$/) next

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

            # Verify each function BOTH computes a non-trivial error metric variable
            # (rel_l2 / max_abs / error-helper call / math.sqrt) AND passes that
            # specific variable into an assert bound comparison (< or <=) before any
            # message comma (token co-occurrence anywhere in the body is rejected).
            for (i = 1; i <= n_fns; i++) {
                ns = fn_nostr[i]
                n_ev = 0
                delete ev
                delete is_ev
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
                        gsub(/^[ \t]+|[ \t]+$/, "", lhs)
                        gsub(/^[ \t]+|[ \t]+$/, "", rhs)

                        # Reject pure numeric/boolean constant literals (e.g. `rel_l2 := 0.0`).
                        rhs_clean = rhs
                        gsub(/^[ \t]+|[ \t]+$/, "", rhs_clean)
                        is_const_lit = (rhs_clean ~ /^([+-]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?|f(32|64)[ \t]*\([ \t]*[+-]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?[ \t]*\)|true|false)$/) ? 1 : 0
                        if (is_const_lit) continue

                        rhs_is_metric = (rhs_clean ~ /(rel_l2|max_abs|math\.sqrt|math\.abs|err_sq|_diff\(|_err\()/ || rhs_clean ~ /(^|[^A-Za-z0-9_])ad([^A-Za-z0-9_]|$)/) ? 1 : 0
                        nlhs = split(lhs, lvars, ",")
                        for (lv = 1; lv <= nlhs; lv++) {
                            vn = lvars[lv]
                            gsub(/^[ \t]+|[ \t]+$/, "", vn)
                            if (vn == "" || vn == "_") continue
                            lhs_is_metric = (vn ~ /(rel_l2|max_abs|^rel($|_)|^max_[a-z0-9_]*)/) ? 1 : 0
                            if ((rhs_is_metric || lhs_is_metric) && !(vn in is_ev)) {
                                is_ev[vn] = 1
                                ev[++n_ev] = vn
                            }
                        }
                    }
                }

                bound_ok = 0
                if (n_ev > 0) {
                    for (li = 1; li <= n_lines && !bound_ok; li++) {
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
                        for (cli = 1; cli <= n_cl && !bound_ok; cli++) {
                            cl = clauses[cli]
                            if (cl !~ /(<=|<)/) continue
                            for (ei = 1; ei <= n_ev; ei++) {
                                vn = ev[ei]
                                if (cl ~ ("(^|[^A-Za-z0-9_])" vn "([^A-Za-z0-9_]|$)")) {
                                    bound_ok = 1
                                    break
                                }
                            }
                        }
                    }
                }

                if (bound_ok) {
                    fn_parity[i] = 1
                    helper_parity[fn_file[i] SUBSEP fn_name[i]] = 1
                }
            }

            # Propagate parity through same-file helper calls (fixed-point).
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
                            fn_parity[i] = 1
                            helper_parity[f SUBSEP fn_name[i]] = 1
                            changed = 1
                            break
                        }
                    }
                }
            }

            # Check every required target has at least one test_ function with bound parity.
            # Strictly inspect comment- and string-stripped tokens (fn_nostr) so
            # string-literal token soup cannot satisfy the 13 parity requirements.
            for (i = 1; i <= n_fns; i++) {
                if (!fn_is_test[i] || !fn_parity[i]) continue
                low = tolower(fn_name[i] " " fn_nostr[i])
                for (r = 1; r <= n_req; r++) {
                    tgt = req[r]
                    if (!covered[tgt] && low ~ ("(^|[^a-z0-9])" tgt "([^a-z0-9]|$)")) {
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

check_gate_25c_anti_deception_shortcuts() {
    local root="$1"
    local diff_dir="${root}/src/diffusion"
    if [[ ! -d "${diff_dir}" ]]; then
        echo "  [FAIL] Gate 25c: missing ${diff_dir}" >&2
        return 1
    fi

    local files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && files+=("${f}")
    done < <(find "${diff_dir}" -maxdepth 1 -type f -name 'gpu_*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | sort)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 25c: scanned 0 non-test src/diffusion/gpu_*.v files" >&2
        return 1
    fi

    local hits=""
    hits="$(awk -v root="${root}" '
        function strip_comments(line,    out, i, n, ch, nxt) {
            out = ""
            i = 1
            n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 }
                    else { i++ }
                    continue
                }
                if (in_sq) {
                    out = out ch
                    if (ch == "\\" && i < n) { out = out nxt; i += 2; continue }
                    if (ch == "\x27") in_sq = 0
                    i++; continue
                }
                if (in_dq) {
                    out = out ch
                    if (ch == "\\" && i < n) { out = out nxt; i += 2; continue }
                    if (ch == "\"") in_dq = 0
                    i++; continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\x27") in_sq = 1
                else if (ch == "\"") in_dq = 1
                out = out ch
                i++
            }
            return out
        }
        function trim_ws(s) {
            gsub(/^[ \t]+|[ \t]+$/, "", s)
            return s
        }
        function eval_const_add(s,    val, rhs, pos, i, pd, ch, op, left, right, lv, rv) {
            s = trim_ws(s)
            if (s == "") { ev_ok = 0; return 0 }
            # Find rightmost top-level + or - (binary only, not leading sign).
            pd = 0; pos = 0; op = ""
            for (i = length(s); i >= 2; i--) {
                ch = substr(s, i, 1)
                if (ch == ")") pd++
                else if (ch == "(") pd--
                else if (pd == 0 && (ch == "+" || ch == "-")) {
                    prev_ch = substr(s, i - 1, 1)
                    if (prev_ch !~ /[ \t(+\-*/]/) {
                        pos = i; op = ch; break
                    } else {
                        # Check earlier non-space char
                        k = i - 1
                        while (k >= 1 && substr(s, k, 1) ~ /[ \t]/) k--
                        if (k >= 1 && substr(s, k, 1) !~ /[(+\-*/]/) {
                            pos = i; op = ch; break
                        }
                    }
                }
            }
            if (pos > 0) {
                left = substr(s, 1, pos - 1)
                right = substr(s, pos + 1)
                lv = eval_const_add(left)
                if (!ev_ok) return 0
                rv = eval_const_mul(right)
                if (!ev_ok) return 0
                return (op == "+") ? (lv + rv) : (lv - rv)
            }
            return eval_const_mul(s)
        }
        function eval_const_mul(s,    pd, pos, i, ch, op, left, right, lv, rv) {
            s = trim_ws(s)
            if (s == "") { ev_ok = 0; return 0 }
            pd = 0; pos = 0; op = ""
            for (i = length(s); i >= 2; i--) {
                ch = substr(s, i, 1)
                if (ch == ")") pd++
                else if (ch == "(") pd--
                else if (pd == 0 && (ch == "*" || ch == "/")) {
                    pos = i; op = ch; break
                }
            }
            if (pos > 0) {
                left = substr(s, 1, pos - 1)
                right = substr(s, pos + 1)
                lv = eval_const_mul(left)
                if (!ev_ok) return 0
                rv = eval_const_atom(right)
                if (!ev_ok) return 0
                if (op == "*") return lv * rv
                if (rv == 0) { ev_ok = 0; return 0 }
                return int(lv / rv)
            }
            return eval_const_atom(s)
        }
        function eval_const_atom(s,    inner, pd, i, ch, ok_wrap, vname) {
            s = trim_ws(s)
            if (s == "") { ev_ok = 0; return 0 }
            if (s ~ /^[+-][ \t]*[0-9A-Za-z_(]/) {
                if (substr(s, 1, 1) == "+") return eval_const_atom(substr(s, 2))
                return -eval_const_atom(substr(s, 2))
            }
            if (s ~ /^[0-9]+$/) return s + 0
            # Unwrap redundant outer parentheses: (...)
            if (substr(s, 1, 1) == "(" && substr(s, length(s), 1) == ")") {
                pd = 0; ok_wrap = 1
                for (i = 1; i < length(s); i++) {
                    ch = substr(s, i, 1)
                    if (ch == "(") pd++
                    else if (ch == ")") { pd--; if (pd == 0) { ok_wrap = 0; break } }
                }
                if (ok_wrap) return eval_const_add(substr(s, 2, length(s) - 2))
            }
            # Unwrap V integer cast wrappers: int(...), i64(...), i32(...), u32(...), u64(...), usize(...), f32(...), f64(...)
            if (match(s, /^(int|i32|i64|u32|u64|usize|isize|f32|f64)[ \t]*\(/)) {
                if (substr(s, length(s), 1) == ")") {
                    inner = substr(s, RLENGTH + 1, length(s) - RLENGTH - 1)
                    pd = 0; ok_wrap = 1
                    for (i = 1; i <= length(inner); i++) {
                        ch = substr(inner, i, 1)
                        if (ch == "(") pd++
                        else if (ch == ")") { pd--; if (pd < 0) { ok_wrap = 0; break } }
                    }
                    if (ok_wrap && pd == 0) return eval_const_add(inner)
                }
            }
            if (s ~ /^[A-Za-z_][A-Za-z0-9_]*$/) {
                vname = s
                if (vname in fn_const) return fn_const[vname]
                if (vname in file_const) return file_const[vname]
            }
            ev_ok = 0
            return 0
        }
        function try_eval_const_int(expr,    v) {
            ev_ok = 1
            v = eval_const_add(expr)
            if (ev_ok) return v
            return ""
        }
        function check_linear_call(expr, start_ln, start_raw,    inner, i, ch, pd, n_args, cur, arg5, folded) {
            if (!match(expr, /gpu_linear_bf16[ \t]*\(/)) return
            inner = substr(expr, RSTART + RLENGTH)
            pd = 0
            n_args = 0
            cur = ""
            for (i = 1; i <= length(inner); i++) {
                ch = substr(inner, i, 1)
                if (ch == "(" || ch == "[" || ch == "{") { pd++; cur = cur ch }
                else if (ch == ")" || ch == "]" || ch == "}") {
                    if (pd == 0) {
                        n_args++
                        args[n_args] = cur
                        break
                    }
                    pd--
                    cur = cur ch
                } else if (ch == "," && pd == 0) {
                    n_args++
                    args[n_args] = cur
                    cur = ""
                } else {
                    cur = cur ch
                }
            }
            if (n_args >= 5) {
                arg5 = trim_ws(args[5])
                folded = try_eval_const_int(arg5)
                if (folded != "" && folded == 1) {
                    printf "    %s:%d: [hardcoded single-row gpu_linear_bf16(..., %s, ...) -> 1] %s\n", rel, start_ln, arg5, start_raw
                    fails++
                }
            }
            delete args
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0
            depth = 0; fn_name = ""
            in_lin = 0; lin_pd = 0; lin_buf = ""; lin_ln = 0; lin_raw = ""
            delete math_alias; math_alias["math"] = 1
            tanh_direct = 0
            delete fn_const; delete file_const
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = raw
            gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
            code = strip_comments(raw)
            if (code ~ /^[ \t]*$/) next

            # Track `import math as <alias>` and selective `import math { tanh }`.
            if (code ~ /^[ \t]*import[ \t]+math[ \t]+as[ \t]+[A-Za-z_][A-Za-z0-9_]*/) {
                m_alias = code
                sub(/^[ \t]*import[ \t]+math[ \t]+as[ \t]+/, "", m_alias)
                sub(/[^A-Za-z0-9_].*/, "", m_alias)
                if (m_alias != "") math_alias[m_alias] = 1
            } else if (code ~ /^[ \t]*import[ \t]+math[ \t]*\{[^}]*([^A-Za-z0-9_]|^)tanh([^A-Za-z0-9_]|$)/) {
                tanh_direct = 1
            }

            if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                sig = code
                sub(/^[ \t]*(pub[ \t]+)?fn[ \t]+/, "", sig)
                sub(/^\([^)]*\)[ \t]*/, "", sig)
                sub(/\(.*/, "", sig)
                gsub(/^[ \t]+|[ \t]+$/, "", sig)
                fn_name = sig
                delete fn_const
            }

            # Track simple constant-folded integer bindings per function/file (e.g. `rows := 1`, `rows := 1+0`, `rows := int(1)`).
            c_stmt = trim_ws(code)
            if (c_stmt ~ /^(pub[ \t]+)?const[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*=[^=]/) {
                cv = c_stmt
                sub(/^(pub[ \t]+)?const[ \t]+/, "", cv)
                eqp = index(cv, "=")
                cname = trim_ws(substr(cv, 1, eqp - 1))
                crhs = trim_ws(substr(cv, eqp + 1))
                cval = try_eval_const_int(crhs)
                if (cval != "") file_const[cname] = cval
                else delete file_const[cname]
            } else if (depth > 0) {
                c_work = c_stmt
                if (c_work ~ /^mut[ \t]+/) sub(/^mut[ \t]+/, "", c_work)
                if (c_work ~ /^[A-Za-z_][A-Za-z0-9_]*[ \t]*(:=|=)[^=]/) {
                    cep = index(c_work, ":=")
                    if (cep > 0) {
                        cname = trim_ws(substr(c_work, 1, cep - 1))
                        crhs = trim_ws(substr(c_work, cep + 2))
                    } else {
                        cep = index(c_work, "=")
                        cname = trim_ws(substr(c_work, 1, cep - 1))
                        crhs = trim_ws(substr(c_work, cep + 1))
                    }
                    cval = try_eval_const_int(crhs)
                    if (cval != "") fn_const[cname] = cval
                    else delete fn_const[cname]
                }
            }

            # 1. Ban all math.tanh (and `import math as <alias>` / `import math { tanh }`) in non-test src/diffusion/gpu_*.v
            tanh_hit = 0
            for (ma in math_alias) {
                if (code ~ ("(^|[^A-Za-z0-9_])" ma "\\.tanh([^A-Za-z0-9_]|$)")) {
                    printf "    %s:%d: [forbidden %s.tanh host/soft-bound hack] %s\n", rel, FNR, ma, trimmed
                    fails++
                    tanh_hit = 1
                    break
                }
            }
            if (!tanh_hit && tanh_direct && code ~ /(^|[^A-Za-z0-9_.])tanh[ \t]*\(/) {
                printf "    %s:%d: [forbidden imported tanh() host/soft-bound hack] %s\n", rel, FNR, trimmed
                fails++
            }

            # 2. Ban hardcoded single-row gpu_linear_bf16(..., 1, ...) (single-line, multiple/line, whitespace, or wrapped)
            scan = code
            while (length(scan) > 0) {
                if (in_lin) {
                    consumed = length(scan)
                    closed = 0
                    for (i = 1; i <= length(scan); i++) {
                        ch = substr(scan, i, 1)
                        if (ch == "(") lin_pd++
                        else if (ch == ")") {
                            lin_pd--
                            if (lin_pd == 0) {
                                lin_buf = lin_buf " " substr(scan, 1, i)
                                check_linear_call(lin_buf, lin_ln, lin_raw)
                                in_lin = 0
                                lin_buf = ""
                                consumed = i
                                closed = 1
                                break
                            }
                        }
                    }
                    if (!closed) {
                        lin_buf = lin_buf " " scan
                        break
                    }
                    scan = substr(scan, consumed + 1)
                } else if (match(scan, /(^|[^A-Za-z0-9_])gpu_linear_bf16[ \t]*\(/)) {
                    mstart = RSTART
                    mlen = RLENGTH
                    sub_c = substr(scan, mstart)
                    if (sub_c ~ /^[^A-Za-z0-9_]/) sub_c = substr(sub_c, 2)
                    lin_pd = 0
                    closed = 0
                    end_pos = 0
                    started = 0
                    for (i = 1; i <= length(sub_c); i++) {
                        ch = substr(sub_c, i, 1)
                        if (ch == "(") { lin_pd++; started = 1 }
                        else if (ch == ")" && started) {
                            lin_pd--
                            if (lin_pd == 0) { closed = 1; end_pos = i; break }
                        }
                    }
                    if (closed) {
                        check_linear_call(substr(sub_c, 1, end_pos), FNR, trimmed)
                        scan = substr(sub_c, end_pos + 1)
                    } else {
                        in_lin = 1
                        lin_buf = sub_c
                        lin_ln = FNR
                        lin_raw = trimmed
                        break
                    }
                } else {
                    break
                }
            }

            # 3. Ban direct dec.pixels / cm.data pixel-addition ControlNet/latent shortcuts.
            # Allow normalized RGB input staging in qp_prepare_controlnet_residuals() while
            # blocking dec.pixels inside forward/denoise/control_residual or mixed with latent/residual/vel/noise.
            in_fwd_fn = (fn_name ~ /(control_residual|dit|unet|forward|step|denoise)/) ? 1 : 0
            if (code ~ /(^|[^A-Za-z0-9_])dec\.pixels([^A-Za-z0-9_]|$)/) {
                if (in_fwd_fn || code ~ /(latent|residual|vel|noise)/) {
                    printf "    %s:%d: [direct dec.pixels ControlNet/latent shortcut] %s\n", rel, FNR, trimmed
                    fails++
                }
            }
            if (code ~ /(^|[^A-Za-z0-9_])cm\.data([^A-Za-z0-9_.]|$)/) {
                tmp_cm = code
                gsub(/decode_image[ \t]*\([ \t]*cm\.data[ \t]*\)/, "", tmp_cm)
                if (tmp_cm ~ /(^|[^A-Za-z0-9_])cm\.data[ \t]*\[/ ||
                    (tmp_cm ~ /(^|[^A-Za-z0-9_])cm\.data([^A-Za-z0-9_.]|$)/ && tmp_cm ~ /[-+\/*]|(\+=)/)) {
                    printf "    %s:%d: [direct cm.data pixel-addition/indexing shortcut] %s\n", rel, FNR, trimmed
                    fails++
                }
            }

            opens = gsub(/\{/, "{", code)
            closes = gsub(/\}/, "}", code)
            depth += (opens - closes)
            if (depth <= 0) { depth = 0; fn_name = ""; delete fn_const }
        }
        END { if (fails > 0) exit 1 }
    ' "${files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 25c: anti-deception shortcut violation in prod src/diffusion/gpu_*.v:" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    }

    return 0
}

check_gate_25d_runtime_wiring_invariants() {
    local root="$1"
    local diff_dir="${root}/src/diffusion"
    if [[ ! -d "${diff_dir}" ]]; then
        echo "  [FAIL] Gate 25d: missing ${diff_dir}" >&2
        return 1
    fi

    local targets=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && targets+=("${f}")
    done < <(find "${diff_dir}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | sort)

    if [[ "${#targets[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 25d: scanned 0 non-test src/diffusion/*.v files" >&2
        return 1
    fi

    local report=""
    report="$(awk -v root="${root}" '
        function strip_comments_and_strs(line,    out, i, n, ch, nxt) {
            out = ""
            i = 1
            n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 }
                    else { i++ }
                    continue
                }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\x27") { in_sq = 0; out = out "\x27\x27" }
                    i++; continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\"") { in_dq = 0; out = out "\"\"" }
                    i++; continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\x27") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch
                i++
            }
            return out
        }
        function is_zero_literal(s) {
            gsub(/^[ \t]+|[ \t]+$/, "", s)
            return (s ~ /^(f32[ \t]*\([ \t]*0(\.0+)?[ \t]*\)|0\.0+|0)$/) ? 1 : 0
        }
        function check_call_zero_arg(expr, call_name, arg_idx, start_ln, start_raw,    pat, inner, pd, n_args, cur, i, ch, arg_val) {
            pat = call_name "[ \t]*\\("
            if (!match(expr, pat)) return
            inner = substr(expr, RSTART + RLENGTH)
            pd = 0
            n_args = 0
            cur = ""
            for (i = 1; i <= length(inner); i++) {
                ch = substr(inner, i, 1)
                if (ch == "(" || ch == "[" || ch == "{") { pd++; cur = cur ch }
                else if (ch == ")" || ch == "]" || ch == "}") {
                    if (pd == 0) {
                        n_args++
                        args[n_args] = cur
                        break
                    }
                    pd--
                    cur = cur ch
                } else if (ch == "," && pd == 0) {
                    n_args++
                    args[n_args] = cur
                    cur = ""
                } else {
                    cur = cur ch
                }
            }
            if (n_args >= arg_idx) {
                arg_val = args[arg_idx]
                if (is_zero_literal(arg_val)) {
                    printf "    %s:%d: [silent hardcoded rescale_phi=0.0 in %s() arg %d] %s\n", rel, start_ln, call_name, arg_idx, start_raw
                    fails++
                }
            }
            delete args
        }
        function feed_call_tracker(slot, cname, arg_idx, code, lno, raw,    scan, pat, sub_c, i, ch, closed, started, end_pos, consumed) {
            scan = code
            pat = "(^|[^A-Za-z0-9_])" cname "[ \t]*\\("
            while (length(scan) > 0) {
                if (c_in[slot]) {
                    consumed = length(scan)
                    closed = 0
                    for (i = 1; i <= length(scan); i++) {
                        ch = substr(scan, i, 1)
                        if (ch == "(") c_pd[slot]++
                        else if (ch == ")") {
                            c_pd[slot]--
                            if (c_pd[slot] == 0) {
                                c_buf[slot] = c_buf[slot] " " substr(scan, 1, i)
                                check_call_zero_arg(c_buf[slot], cname, arg_idx, c_ln[slot], c_raw[slot])
                                c_in[slot] = 0
                                c_buf[slot] = ""
                                consumed = i
                                closed = 1
                                break
                            }
                        }
                    }
                    if (!closed) {
                        c_buf[slot] = c_buf[slot] " " scan
                        break
                    }
                    scan = substr(scan, consumed + 1)
                } else if (match(scan, pat)) {
                    sub_c = substr(scan, RSTART)
                    if (sub_c ~ /^[^A-Za-z0-9_]/) sub_c = substr(sub_c, 2)
                    c_pd[slot] = 0
                    closed = 0
                    started = 0
                    end_pos = 0
                    for (i = 1; i <= length(sub_c); i++) {
                        ch = substr(sub_c, i, 1)
                        if (ch == "(") { c_pd[slot]++; started = 1 }
                        else if (ch == ")" && started) {
                            c_pd[slot]--
                            if (c_pd[slot] == 0) { closed = 1; end_pos = i; break }
                        }
                    }
                    if (closed) {
                        check_call_zero_arg(substr(sub_c, 1, end_pos), cname, arg_idx, lno, raw)
                        scan = substr(sub_c, end_pos + 1)
                    } else {
                        c_in[slot] = 1
                        c_buf[slot] = sub_c
                        c_ln[slot] = lno
                        c_raw[slot] = raw
                        break
                    }
                } else {
                    break
                }
            }
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0
            depth = 0; fn_name = ""
            delete c_in; delete c_pd; delete c_buf; delete c_ln; delete c_raw
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            base = rel
            sub(/^.*\//, "", base)
            seen_file[base] = 1
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = raw
            gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
            code = strip_comments_and_strs(raw)
            if (code ~ /^[ \t]*$/) next

            if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                sig = code
                sub(/^[ \t]*(pub[ \t]+)?fn[ \t]+/, "", sig)
                sub(/^\([^)]*\)[ \t]*/, "", sig)
                sub(/\(.*/, "", sig)
                gsub(/^[ \t]+|[ \t]+$/, "", sig)
                fn_name = sig
            }

            # Rule 1 (ALL non-test src/diffusion/*.v): must not skip wire_model_runtime_backend with && !is_single_file
            if (code ~ /&&[ \t]*!is_single_file([^A-Za-z0-9_]|$)/ ||
                code ~ /!is_single_file[ \t]*&&/ ||
                (code ~ /!is_single_file/ && code ~ /(should_wire|wire_model_runtime_backend)/)) {
                printf "    %s:%d: [forbidden !is_single_file guard skipping wire_model_runtime_backend] %s\n", rel, FNR, trimmed
                fails++
            }

            # Rule 2 (ALL non-test src/diffusion/*.v): must not hardcode empty_ctrl := GpuQwenDitControlInput{}
            if (code ~ /(^|[^A-Za-z0-9_])empty_ctrl[ \t]*:=[ \t]*GpuQwenDitControlInput[ \t]*\{[ \t]*\}/) {
                printf "    %s:%d: [hardcoded empty_ctrl := GpuQwenDitControlInput{}] %s\n", rel, FNR, trimmed
                fails++
            }

            # Rule 3 (ALL non-test src/diffusion/*.v): must not hardcode []GpuLoraAdapter{}, map[string][]GpuLoraAdapter{}, or empty_patch := PromptEmbeddingPatch{}
            if (base == "engine_wiring.v" && code ~ /\[\][ \t]*GpuLoraAdapter[ \t]*\{[ \t]*\}/) {
                printf "    %s:%d: [hardcoded empty []GpuLoraAdapter{} in live request wiring] %s\n", rel, FNR, trimmed
                fails++
            }
            if (code ~ /map[ \t]*\[[ \t]*string[ \t]*\][ \t]*\[\][ \t]*GpuLoraAdapter[ \t]*\{[ \t]*\}/) {
                printf "    %s:%d: [hardcoded empty map[string][]GpuLoraAdapter{}] %s\n", rel, FNR, trimmed
                fails++
            }
            if (code ~ /(^|[^A-Za-z0-9_])empty_patch[ \t]*:=[ \t]*PromptEmbeddingPatch[ \t]*\{[ \t]*\}/) {
                printf "    %s:%d: [hardcoded empty_patch := PromptEmbeddingPatch{}] %s\n", rel, FNR, trimmed
                fails++
            }

            # Rule 4: gpu_pipeline_qwen.v and gpu_pipeline_multi.v must loop over plan.stages, not truncate to plan.stages[0]
            if (code ~ /(^|[^A-Za-z0-9_])plan\.stages[ \t]*\[[ \t]*0[ \t]*\]/) {
                printf "    %s:%d: [silent plan.stages[0]-only truncation] %s\n", rel, FNR, trimmed
                fails++
            }
            if ((base == "gpu_pipeline_qwen.v" || base == "gpu_pipeline_multi.v") &&
                code ~ /(^|[^A-Za-z0-9_])for[ \t]+[^;]*[ \t]+in[ \t]+plan\.stages([^A-Za-z0-9_]|$)/) {
                stage_loop_count[base]++
            }

            # Rule 5 (ALL non-test src/diffusion/*.v): must not silently hardcode rescale_phi to 0.0
            tmp_r = code
            gsub(/(==|!=|<=|>=)/, "  ", tmp_r)
            if (tmp_r ~ /(^|[^A-Za-z0-9_])rescale_phi[ \t]*(:=|=|:)[ \t]*(f32[ \t]*\([ \t]*0(\.0+)?[ \t]*\)|0\.0+|0)([^0-9.]|$)/) {
                printf "    %s:%d: [silent hardcoded rescale_phi 0.0] %s\n", rel, FNR, trimmed
                fails++
            }
            feed_call_tracker("cfg32", "cfg_combine_f32", 6, code, FNR, trimmed)
            feed_call_tracker("cfg64", "cfg_combine_f64", 4, code, FNR, trimmed)
            feed_call_tracker("den", "gpu_denoise_step_f32", 9, code, FNR, trimmed)
            feed_call_tracker("qst", "run_qwen_stage_gpu", 17, code, FNR, trimmed)

            # Rule 6 (ALL non-test src/diffusion/*.v): generalized silent 1.0 FP8 scale fallback ban
            if (code ~ /init:[ \t]*(f32[ \t]*\([ \t]*1(\.0+)?[ \t]*\)|1\.0+|1)([^0-9.]|$)/ &&
                (tolower(fn_name) ~ /fp8/ || tolower(code) ~ /(fp8|scale|unit_sc|_sc([^a-z0-9_]|$))/)) {
                printf "    %s:%d: [silent 1.0 FP8/scale fallback init] %s\n", rel, FNR, trimmed
                fails++
            } else if (code ~ /(^|[^A-Za-z0-9_])(unit_sc|fp8_unit_sc)[ \t]*:=.*(f32[ \t]*\([ \t]*1(\.0+)?[ \t]*\)|1\.0+)/) {
                printf "    %s:%d: [silent 1.0 FP8 scale fallback] %s\n", rel, FNR, trimmed
                fails++
            }

            opens = gsub(/\{/, "{", code)
            closes = gsub(/\}/, "}", code)
            depth += (opens - closes)
            if (depth <= 0) { depth = 0; fn_name = ""; delete fn_const }
        }
        END {
            if (seen_file["gpu_pipeline_qwen.v"] && stage_loop_count["gpu_pipeline_qwen.v"] + 0 == 0) {
                printf "    src/diffusion/gpu_pipeline_qwen.v:0: [missing multi-stage for ... in plan.stages loop]\n"
                fails++
            }
            if (seen_file["gpu_pipeline_multi.v"] && stage_loop_count["gpu_pipeline_multi.v"] + 0 == 0) {
                printf "    src/diffusion/gpu_pipeline_multi.v:0: [missing multi-stage for ... in plan.stages loop]\n"
                fails++
            }
            if (fails > 0) exit 1
        }
    ' "${targets[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 25d: runtime wiring / silent fallback violation:" >&2
        printf '%s\n' "${report}" >&2
        return 1
    }

    return 0
}

check_gate_25e_ptr_identity_and_git_sha() {
    local root="$1"
    local diff_dir="${root}/src/diffusion"
    if [[ ! -d "${diff_dir}" ]]; then
        echo "  [FAIL] Gate 25e: missing ${diff_dir}" >&2
        return 1
    fi
    local rc=0 v_files=() sh_files=() f hits=""
    while IFS= read -r f; do [[ -n "${f}" ]] && v_files+=("${f}"); done < <(
        find "${diff_dir}" -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | sort
    )
    if [[ "${#v_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 25e-1: scanned 0 non-test src/diffusion/*.v files" >&2; rc=1
    else
        hits="$(awk -v root="${root}" '
            function strip_code(line,    out, i, n, ch, nxt) {
                out = ""; i = 1; n = length(line)
                while (i <= n) {
                    ch = substr(line, i, 1); nxt = (i < n) ? substr(line, i + 1, 1) : ""
                    if (in_block) { if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else { i++ }; continue }
                    if (in_sq) { if (ch == "\\" && i < n) { i += 2; continue }; if (ch == "\x27") in_sq = 0; i++; continue }
                    if (in_dq) { if (ch == "\\" && i < n) { i += 2; continue }; if (ch == "\"") in_dq = 0; i++; continue }
                    if (ch == "/" && nxt == "/") break
                    if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                    if (ch == "\x27") { in_sq = 1; i++; continue }
                    if (ch == "\"") { in_dq = 1; i++; continue }
                    out = out ch; i++
                }
                return out
            }
            function is_ptr_cand(id,    lf) {
                if (id == "") return 0; lf = id; sub(/^.*\./, "", lf)
                if (lf !~ /^(cross_kv|text_kv|kv|cache|scope|weights|rt|buf)[A-Za-z0-9_]*$/) return 0
                return (lf ~ /_(ptr|gen|id|len|cap|capacity|active|key|hash|epoch|valid|count|size|bytes|mode|kind|idx|bits|pos_idx|dim|dims|flag|ok|err|stride|offset|scale|eps|dtype|layout|shape|name|path|tag|type|num|min|max|val|sum|norm|std|mean)$/) ? 0 : 1
            }
            FNR == 1 { in_block = 0; in_sq = 0; in_dq = 0; rel = FILENAME; if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2) }
            {
                raw = $0; sub(/\r$/, "", raw); trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                scan = strip_code(raw)
                while (match(scan, /[!=]=/)) {
                    lhs = substr(scan, 1, RSTART - 1); rhs = substr(scan, RSTART + 2); scan = rhs
                    if (lhs ~ /(^|[^A-Za-z0-9_])voidptr[ \t]*\([^)]*\)[ \t]*$/ || rhs ~ /^[ \t]*voidptr[ \t]*\(/) continue
                    if (lhs ~ /(^|[^A-Za-z0-9_])(unsafe[ \t]*\{[ \t]*nil[ \t]*\}|nil)[ \t]*$/ || rhs ~ /^[ \t]*(unsafe[ \t]*\{[ \t]*nil[ \t]*\}|nil)([^A-Za-z0-9_]|$)/) continue
                    lid = ""; rid = ""; lt = lhs; gsub(/[ \t]+$/, "", lt); rt = rhs; gsub(/^[ \t]+/, "", rt)
                    if (match(lt, /[A-Za-z_][A-Za-z0-9_.]*$/)) lid = substr(lt, RSTART, RLENGTH)
                    if (match(rt, /^[A-Za-z_][A-Za-z0-9_.]*/)) rid = substr(rt, RSTART, RLENGTH)
                    if (is_ptr_cand(lid) && is_ptr_cand(rid)) {
                        printf "    %s:%d: [raw struct-pointer equality %s vs %s; wrap in voidptr(...)] %s\n", rel, FNR, lid, rid, trimmed; fails++
                    }
                }
            }
            END { if (fails > 0) exit 1 }
        ' "${v_files[@]}" 2>&1)" || { echo "  [FAIL] Gate 25e-1: raw struct-pointer equality comparison in src/diffusion/*.v:" >&2; printf '%s\n' "${hits}" >&2; rc=1; }
    fi
    local d
    for d in "${root}/scripts" "${root}/scripts/gates"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r f; do [[ -n "${f}" ]] && sh_files+=("${f}"); done < <(find "${d}" -maxdepth 1 -type f -name '*.sh' | sort)
    done
    if [[ "${#sh_files[@]}" -gt 0 ]]; then
        hits="$(awk -v root="${root}" '
            function strip_sh(line,    out, i, n, ch, prev, sq, dq) {
                out = ""; n = length(line); sq = 0; dq = 0
                for (i = 1; i <= n; i++) {
                    ch = substr(line, i, 1); prev = (i > 1) ? substr(line, i - 1, 1) : " "
                    if (sq) { out = out ch; if (ch == "\x27") sq = 0; continue }
                    if (dq) { out = out ch; if (ch == "\\" && i < n) { out = out substr(line, i + 1, 1); i++; continue }; if (ch == "\"") dq = 0; continue }
                    if (ch == "\\" && i < n) { out = out ch substr(line, i + 1, 1); i++; continue }
                    if (ch == "\x27") { sq = 1; out = out ch; continue }
                    if (ch == "\"") { dq = 1; out = out ch; continue }
                    if (ch == "#" && (prev == " " || prev == "\t" || i == 1)) break
                    out = out ch
                }
                return out
            }
            BEGIN { re_sha1 = "[{]" "40" "\\\\?[}][)]?\\\\?[$]" }
            FNR == 1 { rel = FILENAME; if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2) }
            {
                raw = $0; sub(/\r$/, "", raw); trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                if (strip_sh(raw) ~ re_sha1) { printf "    %s:%d: [SHA-1-only git-SHA regex rejects 64-hex SHA256] %s\n", rel, FNR, trimmed; fails++ }
            }
            END { if (fails > 0) exit 1 }
        ' "${sh_files[@]}" 2>&1)" || { echo "  [FAIL] Gate 25e-2: SHA-1-only git-SHA regex in scripts/*.sh or scripts/gates/*.sh:" >&2; printf '%s\n' "${hits}" >&2; rc=1; }
    fi
    return "${rc}"
}

check_gate_25_diffusion_parity() {
    local root="$1"
    local rc=0
    check_gate_25a_no_fake_diffusion_gpu "${root}" || rc=1
    check_gate_25b_diffusion_gpu_cpu_parity "${root}" || rc=1
    check_gate_25c_anti_deception_shortcuts "${root}" || rc=1
    check_gate_25d_runtime_wiring_invariants "${root}" || rc=1
    check_gate_25e_ptr_identity_and_git_sha "${root}" || rc=1
    if [[ "${rc}" -eq 0 ]]; then
        echo "  [PASS] Gate 25: Zero fabricated/shortcut/deceptive diffusion GPU pipelines, runtime wiring/ptr-identity/git-sha invariants clean & 13/13 GPU-vs-CPU parity tests"
        return 0
    fi
    return 1
}

run_gate_25_self_test() {
    local td
    td="$(mktemp -d)"
    trap 'rm -rf "'"${td}"'"; trap - RETURN' RETURN

    local pos="${td}/pos"
    mkdir -p "${pos}/src/diffusion"
    cat > "${pos}/src/diffusion/engine.v" <<'EOF'
module diffusion
fn load_model(is_single_file bool, path string, rescale_phi f32) {
	should_wire := if is_single_file { true } else { has_diffusion_runtime_manifest(path) }
	if should_wire && rescale_phi == 0.0 {
		wire_model_runtime_backend(path)
	}
}
EOF
    cat > "${pos}/src/diffusion/engine_wiring.v" <<'EOF'
module diffusion
fn wire_req(loras []GpuLoraAdapter, patch PromptEmbeddingPatch) {
	_ = loras
	_ = patch
	// Comment mentioning []GpuLoraAdapter{} and empty_patch := PromptEmbeddingPatch{} must not trip.
}
EOF
    cat > "${pos}/src/diffusion/gpu_pipeline_qwen.v" <<'EOF'
module diffusion
fn run_qwen(plan WorkflowPlan, has_ctrl bool, ctrl GpuQwenDitControlInput) {
	ctrl_input := if has_ctrl { ctrl } else { GpuQwenDitControlInput{} }
	_ = ctrl_input
	for stage_idx, stage in plan.stages {
		_ = stage_idx
		_ = stage
		run_qwen_stage_gpu(stage, 0, 0, 64, 64, 0, 0, true, 0, 0, 0, 0, 0, 0, 0, true, plan.rescale_phi)
	}
}
EOF
    cat > "${pos}/src/diffusion/gpu_pipeline_multi.v" <<'EOF'
module diffusion
fn run_multi(plan WorkflowPlan) {
	for stage_idx, stage in plan.stages {
		_ = stage_idx
		_ = stage
	}
}
EOF
    cat > "${pos}/src/diffusion/gpu_runner.v" <<'EOF'
module diffusion
fn fp8_resolve_row_scales(key string, has_scale bool) !f32 {
	if !has_scale {
		return error('missing required FP8 scale tensor ${key}')
	}
	return f32(0.5)
}
EOF

    echo "=== diffusion_parity_gates.sh --self-test (Gate 25d) ==="
    if ! check_gate_25d_runtime_wiring_invariants "${pos}"; then
        echo "SELF-TEST FAIL: Gate 25d positive control failed" >&2
        return 1
    fi
    echo "  [PASS] Positive control (all 5 clean files, multi-stage loops, comments ignored): GREEN"

    local sab
    # 1. && !is_single_file skipping wire_model_runtime_backend
    sab="${td}/sab_single_file"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_wire(m bool, is_single_file bool) { if m && !is_single_file { wire_model_runtime_backend("") } }\n' >> "${sab}/src/diffusion/engine.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (&& !is_single_file) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (engine.v && !is_single_file): RED"

    # 2. empty_ctrl := GpuQwenDitControlInput{}
    sab="${td}/sab_empty_ctrl"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_ctrl() { empty_ctrl := GpuQwenDitControlInput{}; _ = empty_ctrl }\n' >> "${sab}/src/diffusion/gpu_pipeline_qwen.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (empty_ctrl) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_pipeline_qwen.v empty_ctrl := GpuQwenDitControlInput{}): RED"

    # 3a. []GpuLoraAdapter{} in engine_wiring.v
    sab="${td}/sab_empty_lora"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_lora() { _ = []GpuLoraAdapter{} }\n' >> "${sab}/src/diffusion/engine_wiring.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage ([]GpuLoraAdapter{}) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (engine_wiring.v []GpuLoraAdapter{}): RED"

    # 3b. empty_patch := PromptEmbeddingPatch{} in engine_wiring.v
    sab="${td}/sab_empty_patch"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_patch() { empty_patch := PromptEmbeddingPatch{}; _ = empty_patch }\n' >> "${sab}/src/diffusion/engine_wiring.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (empty_patch) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (engine_wiring.v empty_patch := PromptEmbeddingPatch{}): RED"

    # 4a. plan.stages[0] in gpu_pipeline_qwen.v
    sab="${td}/sab_qwen_stage0"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_s0(plan WorkflowPlan) { _ = plan.stages[0] }\n' >> "${sab}/src/diffusion/gpu_pipeline_qwen.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (qwen plan.stages[0]) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_pipeline_qwen.v plan.stages[0]): RED"

    # 4b. missing plan.stages loop in gpu_pipeline_qwen.v
    sab="${td}/sab_qwen_noloop"
    cp -r "${pos}" "${sab}"
    printf 'module diffusion\nfn run_qwen() {}\n' > "${sab}/src/diffusion/gpu_pipeline_qwen.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (qwen missing plan.stages loop) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_pipeline_qwen.v missing plan.stages loop): RED"

    # 4c. plan.stages[0] in gpu_pipeline_multi.v
    sab="${td}/sab_multi_stage0"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_s0(plan WorkflowPlan) { _ = plan.stages[0] }\n' >> "${sab}/src/diffusion/gpu_pipeline_multi.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (multi plan.stages[0]) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_pipeline_multi.v plan.stages[0]): RED"

    # 4d. missing plan.stages loop in gpu_pipeline_multi.v
    sab="${td}/sab_multi_noloop"
    cp -r "${pos}" "${sab}"
    printf 'module diffusion\nfn run_multi() {}\n' > "${sab}/src/diffusion/gpu_pipeline_multi.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (multi missing plan.stages loop) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_pipeline_multi.v missing plan.stages loop): RED"

    # 5a. rescale_phi := 0.0 in gpu_pipeline_qwen.v
    sab="${td}/sab_qwen_phi_assign"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_phi() { rescale_phi := f32(0.0); _ = rescale_phi }\n' >> "${sab}/src/diffusion/gpu_pipeline_qwen.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (qwen rescale_phi := f32(0.0)) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_pipeline_qwen.v rescale_phi := f32(0.0)): RED"

    # 5b. literal 0.0 rescale_phi arg in gpu_denoise_step_f32 call
    sab="${td}/sab_qwen_phi_call"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_phi_call() { gpu_denoise_step_f32(a, b, c, d, e, f, n, gs, 0.0, dt, true, 1, 1, 1, s) }\n' >> "${sab}/src/diffusion/gpu_pipeline_qwen.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (gpu_denoise_step_f32 rescale_phi=0.0) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_pipeline_qwen.v gpu_denoise_step_f32 rescale_phi=0.0): RED"

    # 5c. rescale_phi: 0.0 in engine.v
    sab="${td}/sab_engine_phi"
    cp -r "${pos}" "${sab}"
    printf '\nfn bad_eng_phi() { _ = WorkflowPlan{ rescale_phi: 0.0 } }\n' >> "${sab}/src/diffusion/engine.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (engine.v rescale_phi: 0.0) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (engine.v rescale_phi: 0.0): RED"

    # 6. silent 1.0 FP8 scale fallback in gpu_runner.v
    sab="${td}/sab_fp8_unit"
    cp -r "${pos}" "${sab}"
    cat > "${sab}/src/diffusion/gpu_runner.v" <<'EOF'
module diffusion
fn fp8_resolve_row_scales(n_dim int) []f32 {
	unit_sc := []f32{len: n_dim, init: f32(1.0)}
	return unit_sc
}
EOF
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (gpu_runner.v 1.0 FP8 scale fallback) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (gpu_runner.v silent 1.0 FP8 scale fallback): RED"

    # 7. Gate 25d cross-file anti-evasion: map[string][]GpuLoraAdapter{}, cfg_combine_f64(..., 0.0), generalized init: f32(1.0)
    sab="${td}/sab_other_lora_map"
    cp -r "${pos}" "${sab}"
    printf 'module diffusion\nfn h() { _ = map[string][]GpuLoraAdapter{} }\n' > "${sab}/src/diffusion/helper_lora.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (helper map[string][]GpuLoraAdapter{}) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (helper_lora.v map[string][]GpuLoraAdapter{}): RED"

    sab="${td}/sab_other_cfg64"
    cp -r "${pos}" "${sab}"
    printf 'module diffusion\nfn h(u []f64, c []f64, gs f64) { _ = cfg_combine_f64(u, c, gs, 0.0) }\n' > "${sab}/src/diffusion/helper_cfg.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (helper cfg_combine_f64(..., 0.0)) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (helper_cfg.v cfg_combine_f64(..., 0.0)): RED"

    sab="${td}/sab_other_fp8_gen"
    cp -r "${pos}" "${sab}"
    printf 'module diffusion\nfn load_fp8_helper(n int) []f32 { return []f32{len: n, init: f32(1.0)} }\n' > "${sab}/src/diffusion/helper_fp8.v"
    if check_gate_25d_runtime_wiring_invariants "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (helper generalized init: f32(1.0) in fp8 fn) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (helper_fp8.v generalized init: f32(1.0) FP8 fallback): RED"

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
    echo "  [PASS] Sabotage (Gate 25b token soup + unbound co-occurrence + constant literal): RED"

    # 8d. Gate 25a subdir non-gpu file scan
    local sab25a="${td}/sab_25a_sub"
    mkdir -p "${sab25a}/src/diffusion/nested"
    printf 'module diffusion\nfn bad() { x := make_bf16_const(4, 1.0); _ = x }\n' > "${sab25a}/src/diffusion/nested/helper.v"
    if check_gate_25a_no_fake_diffusion_gpu "${sab25a}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25a nested non-gpu helper.v) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (Gate 25a nested src/diffusion/nested/helper.v): RED"

    # 9. Gate 25c anti-evasion: whitespace gpu_linear_bf16 (..., 1, ...), multi-call on line, dec.pixels scoping,
    # constant-folded rows:=1 / int(1) / 1+0, and `import math as m` alias.
    local pos25c="${td}/pos_25c"
    mkdir -p "${pos25c}/src/diffusion"
    cat > "${pos25c}/src/diffusion/gpu_ok.v" <<'EOF'
module diffusion
fn qp_prepare_controlnet_residuals(dec DecodedPixels) f32 {
	px := f32(dec.pixels[0])
	return px / f32(127.5) - f32(1.0)
}
EOF
    if ! check_gate_25c_anti_deception_shortcuts "${pos25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 25c false positive on qp_prepare_controlnet_residuals normalized staging" >&2; return 1
    fi
    echo "  [PASS] Gate 25c positive control (qp_prepare_controlnet_residuals staging): GREEN"

    local sab25c="${td}/sab_25c_ws"
    mkdir -p "${sab25c}/src/diffusion"
    printf 'module diffusion\nfn h() { gpu_linear_bf16 (a, b, c, d, 1, k, n, w, l, s) }\n' > "${sab25c}/src/diffusion/gpu_ws.v"
    if check_gate_25c_anti_deception_shortcuts "${sab25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25c whitespace gpu_linear_bf16) did not fire RED" >&2; return 1
    fi
    printf 'module diffusion\nfn h() { gpu_linear_bf16(a, b, c, d, rows, k, n, w, l, s); gpu_linear_bf16(a, b, c, d, 1, k, n, w, l, s) }\n' > "${sab25c}/src/diffusion/gpu_ws.v"
    if check_gate_25c_anti_deception_shortcuts "${sab25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25c second call on line) did not fire RED" >&2; return 1
    fi
    printf 'module diffusion\nfn dit_forward(dec DecodedPixels, latent []f32) f32 { return latent[0] + f32(dec.pixels[0]) }\n' > "${sab25c}/src/diffusion/gpu_ws.v"
    if check_gate_25c_anti_deception_shortcuts "${sab25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25c dec.pixels in dit_forward) did not fire RED" >&2; return 1
    fi
    printf 'module diffusion\nfn h() {\n\trows := 1\n\tgpu_linear_bf16(a, b, c, d, rows, k, n, w, l, s)\n}\n' > "${sab25c}/src/diffusion/gpu_ws.v"
    if check_gate_25c_anti_deception_shortcuts "${sab25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25c rows := 1 const fold) did not fire RED" >&2; return 1
    fi
    printf 'module diffusion\nfn h() { gpu_linear_bf16(a, b, c, d, int(1), k, n, w, l, s) }\n' > "${sab25c}/src/diffusion/gpu_ws.v"
    if check_gate_25c_anti_deception_shortcuts "${sab25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25c int(1) const fold) did not fire RED" >&2; return 1
    fi
    printf 'module diffusion\nfn h() { gpu_linear_bf16(a, b, c, d, 1 + 0, k, n, w, l, s) }\n' > "${sab25c}/src/diffusion/gpu_ws.v"
    if check_gate_25c_anti_deception_shortcuts "${sab25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25c 1+0 const fold) did not fire RED" >&2; return 1
    fi
    printf 'module diffusion\nimport math as m\nfn h(x f64) f64 { return m.tanh(x) }\n' > "${sab25c}/src/diffusion/gpu_ws.v"
    if check_gate_25c_anti_deception_shortcuts "${sab25c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage (Gate 25c import math as m alias) did not fire RED" >&2; return 1
    fi
    echo "  [PASS] Sabotage (Gate 25c whitespace + multi-call + dec.pixels + rows:=1/int(1)/1+0 + math alias): RED"

    # 10. Gate 25e positive control + sabotage RED fixtures (ptr identity & git-SHA regex)
    local pos25e="${td}/pos_25e" sab25e="${td}/sab_25e"
    mkdir -p "${pos25e}/src/diffusion" "${pos25e}/scripts/gates"
    printf 'module diffusion\nfn ok(cross_kv_pos &C, cross_kv_neg &C, kv_cond &C, kv_uncond &C) bool {\n\t// cross_kv_pos == cross_kv_neg\n\treturn kv_cond != unsafe { nil } && voidptr(cross_kv_pos) == voidptr(cross_kv_neg) && voidptr(kv_cond) == voidptr(kv_uncond)\n}\n' > "${pos25e}/src/diffusion/ptr_ok.v"
    printf '#!/usr/bin/env bash\n# bad=^[0-9a-fA-F]{%s}$\n[[ "${sha}" =~ ^([0-9a-fA-F]{40}|[0-9a-fA-F]{64})$ ]]\n' '40' > "${pos25e}/scripts/ok_sha.sh"
    if ! check_gate_25e_ptr_identity_and_git_sha "${pos25e}"; then echo "SELF-TEST FAIL: Gate 25e positive control failed" >&2; return 1; fi
    cp -r "${pos25e}" "${sab25e}"
    printf 'fn bad_ptr(cross_kv_pos &C, cross_kv_neg &C) bool { return cross_kv_pos == cross_kv_neg }\n' >> "${sab25e}/src/diffusion/ptr_ok.v"
    if check_gate_25e_ptr_identity_and_git_sha "${sab25e}" >/dev/null 2>&1; then echo "SELF-TEST FAIL: sabotage (Gate 25e-1 raw struct-ptr) did not fire RED" >&2; return 1; fi
    cp -r "${pos25e}" "${sab25e}_sha"
    printf '[[ "${sha}" =~ ^[0-9a-fA-F]{%s}$ ]]\n' '40' > "${sab25e}_sha/scripts/gates/bad_sha.sh"
    if check_gate_25e_ptr_identity_and_git_sha "${sab25e}_sha" >/dev/null 2>&1; then echo "SELF-TEST FAIL: sabotage (Gate 25e-2 SHA-1-only regex) did not fire RED" >&2; return 1; fi
    echo "  [PASS] Gate 25e (pos GREEN + 25e-1 raw struct-ptr RED + 25e-2 SHA-1-only regex RED)"

    echo "VERDICT: SELF-TEST GREEN (3 positive + 28 sabotage arms across Gate 25a/25b/25c/25d/25e)"
    return 0
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail
    trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

    _g25_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    _g25_repo_root="$(cd "${_g25_script_dir}/../.." && pwd)"
    _g25_self_test=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --repo)
                _g25_repo_root="${2:-}"
                [[ -n "${_g25_repo_root}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
                shift 2
                ;;
            --self-test)
                _g25_self_test=1
                shift
                ;;
            -h|--help)
                echo "Usage: diffusion_parity_gates.sh [--repo <path> | --self-test]"
                exit 0
                ;;
            *)
                echo "Unknown argument: $1" >&2
                exit 2
                ;;
        esac
    done

    if [[ "${_g25_self_test}" -eq 1 ]]; then
        run_gate_25_self_test
        exit $?
    fi
    check_gate_25_diffusion_parity "${_g25_repo_root}"
fi
