# mutation_discover.sh — Semantic mutant discovery for mutation_campaign.sh.
# Pure bash + POSIX awk (zero dynamic scripting interpreters).
#
# Tracks persistent multi-line V strings, raw strings, backtick runes,
# nested `${...}` interpolations, nested `/* ... */` block comments, and
# function/closure void-Result (`!`) scopes so `silent_err_flip` is emitted
# only where bare `return` is valid in V.
#
# Selective 4-operator impact ranking (`--operators selective4` / `--impact-rank`):
#   1. ERR_GUARD (rank 100): silent_err_drop, silent_err_flip, nan_guard_*, bounds_zero
#   2. ROR       (rank  80): rel_eq, rel_ne, rel_ge, rel_le, rel_gt, rel_lt
#   3. LCR       (rank  60): log_and, log_or
#   4. AOR       (rank  40): arith_add, arith_sub (guarded numeric-literal operands only)
#
# Equivalent-mutant triage notes (diagnostic only; NEVER auto-suppresses survivors):
#   - minmax_equiv: redundant >=/> or <=/< boundary in clamp/min/max selection
#   - boundary_idempotent: off-by-one >= vs > when integer step skips equality
#   - redundant_guard: duplicate check dominated by caller precondition
#   - dead_branch_or_noop: mutation inside unreachable defensive branch
set -o pipefail

# Discover single-line semantic mutants across a list of non-test .v files.
# Output TSV: file \t line \t kind \t before \t after
discover_mutants() {
    local base_root="$1"
    shift
    local files=("$@")
    if [[ "${#files[@]}" -eq 0 ]]; then
        return 0
    fi
    (
        cd "${base_root}"
        LC_ALL=C awk '
            function trim_ws(s) {
                sub(/^[ \t]+/, "", s)
                sub(/[ \t]+$/, "", s)
                return s
            }

            function skip_ws(s, pos,    n) {
                n = length(s)
                while (pos <= n && substr(s, pos, 1) ~ /[ \t\r\n]/) {
                    pos++
                }
                return pos
            }

            function skip_ident(s, pos,    n) {
                n = length(s)
                if (pos > n || substr(s, pos, 1) !~ /[A-Za-z_]/) {
                    return 0
                }
                pos++
                while (pos <= n && substr(s, pos, 1) ~ /[A-Za-z0-9_]/) {
                    pos++
                }
                return pos
            }

            function skip_balanced(s, pos, open_ch, close_ch,    n, depth, ch) {
                n = length(s)
                if (pos < 1 || pos > n || substr(s, pos, 1) != open_ch) {
                    return 0
                }
                depth = 0
                while (pos <= n) {
                    ch = substr(s, pos, 1)
                    if (ch == open_ch) {
                        depth++
                    } else if (ch == close_ch) {
                        depth--
                        if (depth == 0) {
                            return pos + 1
                        }
                    }
                    pos++
                }
                return 0
            }

            function strip_strings_and_comments(raw, state,    n, i, ch, nxt, prev_ch, out, bc, qch, is_raw, isp) {
                n = length(raw)
                out = ""
                bc = state["bc"] + 0
                qch = state["qch"]
                is_raw = state["raw"] + 0
                isp = state["isp"] + 0
                i = 1
                while (i <= n) {
                    ch = substr(raw, i, 1)
                    nxt = (i < n) ? substr(raw, i + 1, 1) : ""

                    if (bc > 0) {
                        if (ch == "/" && nxt == "*") {
                            bc++
                            out = out "  "
                            i += 2
                            continue
                        }
                        if (ch == "*" && nxt == "/") {
                            bc--
                            out = out "  "
                            i += 2
                            continue
                        }
                        out = out " "
                        i++
                        continue
                    }

                    if (qch != "") {
                        if (is_raw) {
                            if (ch == qch) {
                                qch = ""
                                is_raw = 0
                            }
                            out = out " "
                            i++
                            continue
                        }
                        if (ch == "\\" && i < n) {
                            out = out "  "
                            i += 2
                            continue
                        }
                        if (ch == "$" && nxt == "{") {
                            isp++
                            state["iq", isp] = qch
                            state["ib", isp] = 1
                            qch = ""
                            is_raw = 0
                            out = out "  "
                            i += 2
                            continue
                        }
                        if (ch == qch) {
                            qch = ""
                            is_raw = 0
                        }
                        out = out " "
                        i++
                        continue
                    }

                    if (ch == "/" && nxt == "/") {
                        break
                    }
                    if (ch == "/" && nxt == "*") {
                        bc = 1
                        out = out "  "
                        i += 2
                        continue
                    }
                    if (ch == "`") {
                        out = out " "
                        i++
                        while (i <= n) {
                            ch = substr(raw, i, 1)
                            if (ch == "\\" && i < n) {
                                out = out "  "
                                i += 2
                                continue
                            }
                            if (ch == "`") {
                                out = out " "
                                i++
                                break
                            }
                            out = out " "
                            i++
                        }
                        continue
                    }
                    if (ch == "r" && (nxt == "'"'"'" || nxt == "\"")) {
                        prev_ch = (i > 1) ? substr(raw, i - 1, 1) : ""
                        if (prev_ch == "" || prev_ch !~ /[A-Za-z0-9_]/) {
                            qch = nxt
                            is_raw = 1
                            out = out "  "
                            i += 2
                            continue
                        }
                    }
                    if (ch == "'"'"'" || ch == "\"") {
                        qch = ch
                        is_raw = 0
                        out = out " "
                        i++
                        continue
                    }

                    if (isp > 0) {
                        if (ch == "{") {
                            state["ib", isp]++
                        } else if (ch == "}") {
                            state["ib", isp]--
                            if (state["ib", isp] == 0) {
                                qch = state["iq", isp]
                                is_raw = 0
                                isp--
                            }
                        }
                        out = out " "
                        i++
                        continue
                    }

                    out = out ch
                    i++
                }
                state["bc"] = bc
                state["qch"] = qch
                state["raw"] = is_raw
                state["isp"] = isp
                return out
            }

            function has_closure_prefix_text(text, in_delim,    last_ch) {
                if (text == "") {
                    return 0
                }
                if (text ~ /(^|[^=!<>])=$/) {
                    return 1
                }
                last_ch = substr(text, length(text), 1)
                if (last_ch == "(" || last_ch == "[" || last_ch == ":") {
                    return 1
                }
                if (last_ch == "," && in_delim) {
                    return 1
                }
                if (length(text) >= 2 && substr(text, length(text) - 1, 2) == "<<") {
                    return 1
                }
                if (text ~ /(^|[^A-Za-z0-9_])(return|spawn|go)$/) {
                    return 1
                }
                return 0
            }

            function is_closure_prefix(clean, p, prev_tail, in_delim,    before) {
                before = trim_ws(substr(clean, 1, p - 1))
                if (before == "") {
                    return has_closure_prefix_text(prev_tail, in_delim)
                }
                return has_closure_prefix_text(before, in_delim)
            }

            function is_void_result_sig(sig,    s, pos, n, p2, p3, mname, ret) {
                s = trim_ws(sig)
                if (substr(s, 1, 4) == "pub ") {
                    s = trim_ws(substr(s, 5))
                }
                if (substr(s, 1, 2) != "fn") {
                    return 0
                }
                if (length(s) < 3 || substr(s, 3, 1) !~ /[ \t(\[]/) {
                    return 0
                }
                pos = skip_ws(s, 3)
                n = length(s)
                if (pos > n) {
                    return 0
                }
                if (substr(s, pos, 1) == "[") {
                    pos = skip_balanced(s, pos, "[", "]")
                    if (pos == 0) {
                        return 0
                    }
                    pos = skip_ws(s, pos)
                }
                if (pos > n) {
                    return 0
                }
                if (substr(s, pos, 1) == "(") {
                    pos = skip_balanced(s, pos, "(", ")")
                    if (pos == 0) {
                        return 0
                    }
                    pos = skip_ws(s, pos)
                    p2 = skip_ident(s, pos)
                    if (p2 > 0) {
                        mname = substr(s, pos, p2 - pos)
                        if (mname != "fn") {
                            p3 = skip_ws(s, p2)
                            if (p3 <= n && substr(s, p3, 1) == "[") {
                                p3 = skip_balanced(s, p3, "[", "]")
                                if (p3 > 0) {
                                    p3 = skip_ws(s, p3)
                                }
                            }
                            if (p3 > 0 && p3 <= n && substr(s, p3, 1) == "(") {
                                pos = skip_balanced(s, p3, "(", ")")
                                if (pos == 0) {
                                    return 0
                                }
                            }
                        }
                    }
                } else if (substr(s, pos, 1) ~ /[A-Za-z_]/) {
                    if (substr(s, pos) ~ /^(C|JS|WASM)\./) {
                        return 0
                    }
                    pos = skip_ident(s, pos)
                    if (pos == 0) {
                        return 0
                    }
                    pos = skip_ws(s, pos)
                    if (pos <= n && substr(s, pos, 1) == "[") {
                        pos = skip_balanced(s, pos, "[", "]")
                        if (pos == 0) {
                            return 0
                        }
                        pos = skip_ws(s, pos)
                    }
                    if (pos <= n && substr(s, pos, 1) == ".") {
                        pos = skip_ws(s, pos + 1)
                        pos = skip_ident(s, pos)
                        if (pos == 0) {
                            return 0
                        }
                        pos = skip_ws(s, pos)
                        if (pos <= n && substr(s, pos, 1) == "[") {
                            pos = skip_balanced(s, pos, "[", "]")
                            if (pos == 0) {
                                return 0
                            }
                            pos = skip_ws(s, pos)
                        }
                    }
                    if (pos > n || substr(s, pos, 1) != "(") {
                        return 0
                    }
                    pos = skip_balanced(s, pos, "(", ")")
                    if (pos == 0) {
                        return 0
                    }
                } else {
                    return 0
                }
                ret = trim_ws(substr(s, pos))
                sub(/[ \t]*\{.*$/, "", ret)
                sub(/[ \t]+(requires|ensures)[ \t].*$/, "", ret)
                ret = trim_ws(ret)
                return (ret == "!") ? 1 : 0
            }

            function is_minmax_ternary_equiv(line, op,    t, pos, rest, br_open, cond, op_pos, lhs, rhs, after_open, br_close, then_v, after_close, after_else, el_close, else_v, tail) {
                t = trim_ws(line)
                pos = index(t, "if ")
                if (pos == 0) {
                    return 0
                }
                rest = substr(t, pos + 3)
                if (index(rest, " && ") > 0 || index(rest, " || ") > 0) {
                    return 0
                }
                br_open = index(rest, "{")
                if (br_open == 0) {
                    return 0
                }
                cond = trim_ws(substr(rest, 1, br_open - 1))
                op_pos = index(cond, op)
                if (op_pos == 0) {
                    return 0
                }
                if (index(substr(cond, op_pos + length(op)), op) > 0) {
                    return 0
                }
                lhs = trim_ws(substr(cond, 1, op_pos - 1))
                rhs = trim_ws(substr(cond, op_pos + length(op)))
                if (lhs == "" || rhs == "") {
                    return 0
                }
                if (index(lhs, "(") > 0 || index(rhs, "(") > 0) {
                    return 0
                }
                after_open = substr(rest, br_open + 1)
                br_close = index(after_open, "}")
                if (br_close == 0) {
                    return 0
                }
                then_v = trim_ws(substr(after_open, 1, br_close - 1))
                after_close = trim_ws(substr(after_open, br_close + 1))
                if (substr(after_close, 1, 4) != "else") {
                    return 0
                }
                after_else = trim_ws(substr(after_close, 5))
                if (substr(after_else, 1, 1) != "{") {
                    return 0
                }
                after_else = substr(after_else, 2)
                el_close = index(after_else, "}")
                if (el_close == 0) {
                    return 0
                }
                else_v = trim_ws(substr(after_else, 1, el_close - 1))
                tail = trim_ws(substr(after_else, el_close + 1))
                if (tail != "") {
                    return 0
                }
                if ((then_v == lhs && else_v == rhs) || (then_v == rhs && else_v == lhs)) {
                    return 1
                }
                return 0
            }

            function is_minmax_multiline_equiv(idx, nlines, op,    t, l3, l5, pos, pref, rest, cond, op_pos, lhs, rhs, then_v, else_v) {
                if (op != " > " && op != " >= " && op != " < " && op != " <= ") {
                    return 0
                }
                if (idx + 4 > nlines) {
                    return 0
                }
                t = trim_ws(clean_lines[idx])
                if (substr(t, length(t), 1) != "{") {
                    return 0
                }
                pos = index(t, "if ")
                if (pos == 0) {
                    return 0
                }
                if (pos > 1) {
                    pref = substr(t, 1, pos - 1)
                    if (pref != "} else " && pref != "return " && pref !~ /^[A-Za-z_][A-Za-z0-9_]*[ \t]*:=[ \t]*$/) {
                        return 0
                    }
                }
                rest = substr(t, pos + 3)
                if (index(rest, " && ") > 0 || index(rest, " || ") > 0) {
                    return 0
                }
                cond = trim_ws(substr(rest, 1, length(rest) - 1))
                op_pos = index(cond, op)
                if (op_pos == 0 || index(substr(cond, op_pos + length(op)), op) > 0) {
                    return 0
                }
                lhs = trim_ws(substr(cond, 1, op_pos - 1))
                rhs = trim_ws(substr(cond, op_pos + length(op)))
                if (lhs == "" || rhs == "") {
                    return 0
                }
                if (index(lhs, "(") > 0 || index(rhs, "(") > 0 || index(lhs, "{") > 0 || index(rhs, "{") > 0) {
                    return 0
                }
                then_v = trim_ws(clean_lines[idx + 1])
                l3 = trim_ws(clean_lines[idx + 2])
                else_v = trim_ws(clean_lines[idx + 3])
                l5 = trim_ws(clean_lines[idx + 4])
                if (l3 != "} else {" || l5 != "}") {
                    return 0
                }
                if ((then_v == rhs && else_v == lhs) || (then_v == lhs && else_v == rhs)) {
                    return 1
                }
                return 0
            }

            function is_cuda_required_cond(cond,    s, s_no_cmp, prev, ms, me, sub_or) {
                s = cond
                if (match(s, /(^|[^A-Za-z0-9_])[0-9]+/)) {
                    s_no_cmp = s
                    gsub(/[=!<>]=?[ \t]*[0-9]+/, " == x", s_no_cmp)
                    if (s_no_cmp ~ /(^|[^A-Za-z0-9_])[0-9]+/) return 0
                }
                gsub(/[A-Za-z0-9_]+cuda[ \t]*\?/, "1", s)
                gsub(/cuda[ \t]*\?/, "0", s)
                gsub(/[A-Za-z_][A-Za-z0-9_]*([ \t]*\?|[ \t]*[=!<>]=?[ \t]*[A-Za-z0-9_]+)?/, "1", s)
                gsub(/[ \t]+/, "", s)
                if (s ~ /[^012&|!()]/) return 0
                while (s != prev) {
                    prev = s
                    if (s ~ /![012]/) {
                        gsub(/!0/, "2", s)
                        gsub(/!2/, "0", s)
                        gsub(/!1/, "1", s)
                    } else if (match(s, /\([012]\)/)) {
                        s = substr(s, 1, RSTART - 1) substr(s, RSTART + 1, 1) substr(s, RSTART + 3)
                    } else if (s ~ /[012]&&[012]/) {
                        gsub(/0&&[012]|[012]&&0/, "0", s)
                        gsub(/2&&2/, "2", s)
                        gsub(/1&&[12]|2&&1/, "1", s)
                    } else if (match(s, /(^|[|(])[012]\|\|[012]($|[|)])/)) {
                        ms = RSTART + (substr(s, RSTART, 1) ~ /[|(]/ ? 1 : 0)
                        me = RSTART + RLENGTH - (substr(s, RSTART + RLENGTH - 1, 1) ~ /[|)]/ ? 1 : 0)
                        sub_or = substr(s, ms, me - ms)
                        sub_or = (sub_or ~ /2/) ? "2" : ((sub_or == "0||0") ? "0" : "1")
                        s = substr(s, 1, ms - 1) sub_or substr(s, me)
                    }
                }
                return (s == "0") ? 1 : 0
            }
            function spaces_str(len,    r) {
                r = ""
                while (length(r) < len) r = r " "
                return r
            }
            function mask_slice(s, st, en) {
                if (en < st) return s
                return substr(s, 1, st - 1) spaces_str(en - st + 1) substr(s, en + 1)
            }
            function find_ct_if_off(seg,    off) {
                if (!match(seg, /(^|[ \t:=,(\[;])\$if([ \t]+|$)/)) return 0
                off = RSTART
                if (substr(seg, RSTART, 1) != "$") off++
                return off
            }

            function count_log_ops(s,    n, tmp) {
                tmp = s
                n = 0
                n += gsub(/&&/, "XX", tmp)
                n += gsub(/\|\|/, "XX", tmp)
                return n
            }

            function is_single_log_op_line(idx, nlines, cur_clean,    tc, k, pt, nt) {
                if (count_log_ops(cur_clean) != 1) {
                    return 0
                }
                tc = trim_ws(cur_clean)
                if (tc ~ /^(&&|\|\|)/ || tc ~ /(&&|\|\|)$/) {
                    return 0
                }
                for (k = idx - 1; k >= 1; k--) {
                    pt = trim_ws(clean_lines[k])
                    if (pt != "") {
                        if (pt ~ /(&&|\|\|)$/) {
                            return 0
                        }
                        break
                    }
                }
                for (k = idx + 1; k <= nlines; k++) {
                    nt = trim_ws(clean_lines[k])
                    if (nt != "") {
                        if (nt ~ /^(&&|\|\|)/) {
                            return 0
                        }
                        break
                    }
                }
                return 1
            }

            function emit_at(fname, lnum, kind, btok, atok) {
                # Skip anything containing tabs/newlines to preserve TSV framing.
                if (index(btok, "\t") > 0 || index(atok, "\t") > 0) {
                    return
                }
                printf "%s\t%d\t%s\t%s\t%s\n", fname, lnum, kind, btok, atok
            }

            function flush_file(    i, raw, clean, clean_emit, trimmed, trimmed_emit, tok, sub_if, brace_pos, cond_part, mstr, lastc, brace_depth, fn_sp, fn_depth, fn_is_void, pending_fn, pending_is_closure, pending_sig, sig_paren, sig_brack, prev_tail, in_void_result_fn, in_type_decl, type_paren, type_brack, in_extern_decl, extern_paren, expr_paren, expr_brack, saved_ep, saved_eb, in_delim, n, p, ch, prev_ok, next_ch, next_ok, before_fn, cuda_sp, cuda_depth, seg_start, pending_ct, ct_buf, seg, hdr_off, ct_cond, tail_seg, full_m, b_aor, a_aor, p1) {
                brace_depth = 0
                fn_sp = 0
                pending_fn = 0
                pending_is_closure = 0
                pending_sig = ""
                sig_paren = 0
                sig_brack = 0
                prev_tail = ""
                in_type_decl = 0
                type_paren = 0
                type_brack = 0
                in_extern_decl = 0
                extern_paren = 0
                expr_paren = 0
                expr_brack = 0
                cuda_sp = 0
                pending_ct = 0
                ct_buf = ""
                delete cuda_depth
                delete saved_ep
                delete saved_eb

                for (i = 1; i <= nlines; i++) {
                    raw = raw_lines[i]
                    clean = clean_lines[i]
                    trimmed = trim_ws(clean)
                    in_void_result_fn = (fn_sp > 0 && fn_is_void[fn_sp] == 1) ? 1 : 0
                    seg_start = 1
                    clean_emit = ""

                    if (in_type_decl && brace_depth == 0 && trimmed != "") {
                        if (type_paren == 0 && type_brack == 0 && trimmed !~ /^\|/ && prev_tail !~ /(=|\|)$/) {
                            in_type_decl = 0
                        }
                    }
                    if (brace_depth == 0 && !in_type_decl && !in_extern_decl && !pending_fn) {
                        if (trimmed ~ /^(pub[ \t]+)?type[ \t]/) {
                            in_type_decl = 1
                            type_paren = 0
                            type_brack = 0
                        } else if (trimmed ~ /^(pub[ \t]+)?fn[ \t]+(C|JS|WASM)\./) {
                            in_extern_decl = 1
                            extern_paren = 0
                        }
                    }

                    n = length(clean)
                    p = 1
                    while (p <= n) {
                        ch = substr(clean, p, 1)
                        clean_emit = clean_emit ((cuda_sp > 0) ? " " : ch)
                        if (in_type_decl) {
                            if (ch == "(") {
                                type_paren++
                            } else if (ch == ")" && type_paren > 0) {
                                type_paren--
                            } else if (ch == "[") {
                                type_brack++
                            } else if (ch == "]" && type_brack > 0) {
                                type_brack--
                            } else if (ch == "{") {
                                saved_ep[brace_depth] = expr_paren
                                saved_eb[brace_depth] = expr_brack
                                brace_depth++
                                expr_paren = 0
                                expr_brack = 0
                            } else if (ch == "}") {
                                if (fn_sp > 0 && brace_depth == fn_depth[fn_sp]) {
                                    fn_sp--
                                }
                                if (cuda_sp > 0 && brace_depth == cuda_depth[cuda_sp]) cuda_sp--
                                if (brace_depth > 0) {
                                    brace_depth--
                                    expr_paren = saved_ep[brace_depth] + 0
                                    expr_brack = saved_eb[brace_depth] + 0
                                }
                            }
                            p++
                            continue
                        }
                        if (in_extern_decl) {
                            if (ch == "(") {
                                extern_paren++
                            } else if (ch == ")" && extern_paren > 0) {
                                extern_paren--
                            } else if (ch == "{") {
                                saved_ep[brace_depth] = expr_paren
                                saved_eb[brace_depth] = expr_brack
                                brace_depth++
                                expr_paren = 0
                                expr_brack = 0
                            } else if (ch == "}") {
                                if (fn_sp > 0 && brace_depth == fn_depth[fn_sp]) {
                                    fn_sp--
                                }
                                if (cuda_sp > 0 && brace_depth == cuda_depth[cuda_sp]) cuda_sp--
                                if (brace_depth > 0) {
                                    brace_depth--
                                    expr_paren = saved_ep[brace_depth] + 0
                                    expr_brack = saved_eb[brace_depth] + 0
                                }
                            }
                            p++
                            continue
                        }
                        if (pending_fn) {
                            if (ch == "(") {
                                sig_paren++
                                pending_sig = pending_sig ch
                            } else if (ch == ")") {
                                if (sig_paren > 0) {
                                    sig_paren--
                                    pending_sig = pending_sig ch
                                } else if (pending_is_closure && sig_brack == 0) {
                                    pending_fn = 0
                                    pending_is_closure = 0
                                    pending_sig = ""
                                    if (expr_paren > 0) {
                                        expr_paren--
                                    }
                                }
                            } else if (ch == "[") {
                                sig_brack++
                                pending_sig = pending_sig ch
                            } else if (ch == "]") {
                                if (sig_brack > 0) {
                                    sig_brack--
                                    pending_sig = pending_sig ch
                                } else if (pending_is_closure && sig_paren == 0) {
                                    pending_fn = 0
                                    pending_is_closure = 0
                                    pending_sig = ""
                                    if (expr_brack > 0) {
                                        expr_brack--
                                    }
                                }
                            } else if (ch == "{" && sig_paren == 0 && sig_brack == 0) {
                                saved_ep[brace_depth] = expr_paren
                                saved_eb[brace_depth] = expr_brack
                                brace_depth++
                                expr_paren = 0
                                expr_brack = 0
                                fn_sp++
                                fn_depth[fn_sp] = brace_depth
                                fn_is_void[fn_sp] = is_void_result_sig(pending_sig)
                                pending_fn = 0
                                pending_is_closure = 0
                                pending_sig = ""
                            } else if (ch == "{") {
                                saved_ep[brace_depth] = expr_paren
                                saved_eb[brace_depth] = expr_brack
                                brace_depth++
                                expr_paren = 0
                                expr_brack = 0
                                pending_sig = pending_sig ch
                            } else if (ch == "}") {
                                if (fn_sp > 0 && brace_depth == fn_depth[fn_sp]) {
                                    fn_sp--
                                }
                                if (cuda_sp > 0 && brace_depth == cuda_depth[cuda_sp]) cuda_sp--
                                if (brace_depth > 0) {
                                    brace_depth--
                                    expr_paren = saved_ep[brace_depth] + 0
                                    expr_brack = saved_eb[brace_depth] + 0
                                }
                                if (pending_is_closure && sig_paren == 0 && sig_brack == 0) {
                                    pending_fn = 0
                                    pending_is_closure = 0
                                    pending_sig = ""
                                }
                            } else if (pending_is_closure && sig_paren == 0 && sig_brack == 0 && (ch == "," || ch == ";")) {
                                pending_fn = 0
                                pending_is_closure = 0
                                pending_sig = ""
                            } else {
                                pending_sig = pending_sig ch
                            }
                            p++
                            continue
                        }

                        if (ch == "(") {
                            expr_paren++
                            p++
                            continue
                        }
                        if (ch == ")") {
                            if (expr_paren > 0) {
                                expr_paren--
                            }
                            p++
                            continue
                        }
                        if (ch == "[") {
                            expr_brack++
                            p++
                            continue
                        }
                        if (ch == "]") {
                            if (expr_brack > 0) {
                                expr_brack--
                            }
                            p++
                            continue
                        }
                        if (ch == ";") {
                            pending_ct = 0
                            ct_buf = ""
                            seg_start = p + 1
                            p++
                            continue
                        }
                        if (ch == "{") {
                            saved_ep[brace_depth] = expr_paren
                            saved_eb[brace_depth] = expr_brack
                            brace_depth++
                            seg = substr(clean, seg_start, p - seg_start)
                            if (pending_ct == 1) {
                                ct_cond = trim_ws(ct_buf " " seg)
                                if (is_cuda_required_cond(ct_cond)) {
                                    cuda_sp++
                                    cuda_depth[cuda_sp] = brace_depth
                                }
                                clean_emit = mask_slice(clean_emit, seg_start, p)
                            } else {
                                hdr_off = find_ct_if_off(seg)
                                if (hdr_off > 0) {
                                    ct_cond = trim_ws(substr(seg, hdr_off + 3))
                                    if (is_cuda_required_cond(ct_cond)) {
                                        cuda_sp++
                                        cuda_depth[cuda_sp] = brace_depth
                                    }
                                    clean_emit = mask_slice(clean_emit, seg_start + hdr_off - 1, p)
                                }
                            }
                            pending_ct = 0
                            ct_buf = ""
                            seg_start = p + 1
                            expr_paren = 0
                            expr_brack = 0
                            p++
                            continue
                        }
                        if (ch == "}") {
                            if (fn_sp > 0 && brace_depth == fn_depth[fn_sp]) {
                                fn_sp--
                            }
                            if (cuda_sp > 0 && brace_depth == cuda_depth[cuda_sp]) cuda_sp--
                            pending_ct = 0
                            ct_buf = ""
                            seg_start = p + 1
                            if (brace_depth > 0) {
                                brace_depth--
                                expr_paren = saved_ep[brace_depth] + 0
                                expr_brack = saved_eb[brace_depth] + 0
                            }
                            p++
                            continue
                        }
                        if (ch == "f" && p + 1 <= n && substr(clean, p + 1, 1) == "n") {
                            prev_ok = (p == 1 || substr(clean, p - 1, 1) !~ /[A-Za-z0-9_]/) ? 1 : 0
                            next_ch = (p + 2 <= n) ? substr(clean, p + 2, 1) : ""
                            next_ok = (next_ch != "" && next_ch ~ /[ \t(\[]/) ? 1 : 0
                            if (prev_ok && next_ok) {
                                before_fn = trim_ws(substr(clean, 1, p - 1))
                                in_delim = (expr_paren > 0 || expr_brack > 0) ? 1 : 0
                                if (brace_depth == 0 && (before_fn == "" || before_fn == "pub") && !is_closure_prefix(clean, p, prev_tail, in_delim)) {
                                    pending_fn = 1
                                    pending_is_closure = 0
                                    pending_sig = "fn"
                                    sig_paren = 0
                                    sig_brack = 0
                                    p += 2
                                    continue
                                } else if (is_closure_prefix(clean, p, prev_tail, in_delim)) {
                                    pending_fn = 1
                                    pending_is_closure = 1
                                    pending_sig = "fn"
                                    sig_paren = 0
                                    sig_brack = 0
                                    p += 2
                                    continue
                                }
                            }
                        }
                        p++
                    }

                    if (in_extern_decl && extern_paren == 0) {
                        in_extern_decl = 0
                    }
                    if (pending_fn) {
                        pending_sig = pending_sig " "
                    }
                    if (trimmed != "") {
                        prev_tail = trimmed
                    }
                    if (!in_type_decl && !in_extern_decl && !pending_fn) {
                        tail_seg = trim_ws(substr(clean, seg_start))
                        if (tail_seg != "") {
                            if (pending_ct == 1) {
                                ct_buf = trim_ws(ct_buf " " tail_seg)
                                clean_emit = mask_slice(clean_emit, seg_start, n)
                            } else {
                                hdr_off = find_ct_if_off(substr(clean, seg_start))
                                if (hdr_off > 0) {
                                    pending_ct = 1
                                    ct_buf = trim_ws(substr(clean, seg_start + hdr_off + 2))
                                    clean_emit = mask_slice(clean_emit, seg_start + hdr_off - 1, n)
                                }
                            }
                        }
                    }

                    trimmed_emit = trim_ws(clean_emit)
                    if (trimmed_emit == "") {
                        continue
                    }

                    # Skip non-executable declarations, comptime conditionals, and attribute lines.
                    if (trimmed_emit ~ /^(import |module |const |struct |enum |interface |type |fn |pub fn |@\[|assert |\$if |\}[ \t]*\$else[ \t]+\$if )/) {
                        continue
                    }

                    # 1. Relational flips.
                    if (index(clean_emit, " == ") > 0) {
                        emit_at(cur_file, i, "rel_eq", " == ", " != ")
                    }
                    if (index(clean_emit, " != ") > 0) {
                        emit_at(cur_file, i, "rel_ne", " != ", " == ")
                    }
                    if (index(clean_emit, " >= ") > 0 && !is_minmax_ternary_equiv(clean_emit, " >= ") && !is_minmax_multiline_equiv(i, nlines, " >= ")) {
                        emit_at(cur_file, i, "rel_ge", " >= ", " > ")
                    }
                    if (index(clean_emit, " <= ") > 0 && !is_minmax_ternary_equiv(clean_emit, " <= ") && !is_minmax_multiline_equiv(i, nlines, " <= ")) {
                        emit_at(cur_file, i, "rel_le", " <= ", " < ")
                    }
                    if (index(clean_emit, " > ") > 0 && trimmed_emit !~ /^(for |if .* chan )/ && !is_minmax_ternary_equiv(clean_emit, " > ") && !is_minmax_multiline_equiv(i, nlines, " > ")) {
                        emit_at(cur_file, i, "rel_gt", " > ", " >= ")
                    }
                    if (index(clean_emit, " < ") > 0 && trimmed_emit !~ /^(for |if .* chan )/ && !is_minmax_ternary_equiv(clean_emit, " < ") && !is_minmax_multiline_equiv(i, nlines, " < ")) {
                        emit_at(cur_file, i, "rel_lt", " < ", " <= ")
                    }

                    # 2. Logical flips (only standalone single-operator expressions).
                    if (is_single_log_op_line(i, nlines, clean_emit)) {
                        if (index(clean_emit, " && ") > 0) {
                            emit_at(cur_file, i, "log_and", " && ", " || ")
                        }
                        if (index(clean_emit, " || ") > 0) {
                            emit_at(cur_file, i, "log_or", " || ", " && ")
                        }
                    }

                    # 3. Guard / NaN drops.
                    if (match(clean_emit, /math\.is_nan\([^()]*\)[ \t]*\|\|/)) {
                        tok = substr(raw, RSTART, RLENGTH)
                        emit_at(cur_file, i, "nan_guard_isnan", tok, "false ||")
                    }
                    if (match(clean_emit, /!is_finite_f64\([^()]*\)/)) {
                        tok = substr(raw, RSTART, RLENGTH)
                        emit_at(cur_file, i, "nan_guard_isfinite", tok, "false")
                    }

                    # 4. Silent-failure flips (guard lines with return error()).
                    if (index(clean_emit, "return error(") > 0) {
                        if (match(clean_emit, /if[ \t]+[^{;]+[{][ \t]*return error\(/)) {
                            sub_if = substr(clean_emit, RSTART, RLENGTH)
                            brace_pos = index(sub_if, "{")
                            cond_part = substr(raw, RSTART, brace_pos - 1)
                            emit_at(cur_file, i, "silent_err_drop", cond_part, "if false ")
                        } else if (trimmed_emit ~ /^return error\(/ && in_void_result_fn && !ends_in_str[i]) {
                            emit_at(cur_file, i, "silent_err_flip", "return error(", "return // err_mut(")
                        }
                    }

                    # 5. Checksum / bounds zero checks.
                    if (match(clean_emit, /if[ \t]+[a-zA-Z_][a-zA-Z0-9_.]*[ \t]*==[ \t]*0([^0-9]|$)/)) {
                        mstr = substr(clean_emit, RSTART, RLENGTH)
                        lastc = substr(mstr, length(mstr), 1)
                        if (lastc !~ /[0-9]/) {
                            tok = substr(raw, RSTART, RLENGTH - 1)
                        } else {
                            tok = substr(raw, RSTART, RLENGTH)
                        }
                        emit_at(cur_file, i, "bounds_zero", tok, "if false")
                    }

                    # 6. Conservative numeric-literal arithmetic flips (AOR; independent add/sub,
                    #    anchored operand context so `a + b + 1` mutates `+ 1`, never `a + b`).
                    if (index(raw, "\"") == 0 && index(raw, "'"'"'") == 0 && index(clean_emit, "++") == 0 && index(clean_emit, "--") == 0 && trimmed_emit !~ /^(for |const |return[ \t]*$)/) {
                        if (trimmed_emit !~ /\+=/ && match(clean_emit, /[A-Za-z0-9_)][ \t]+\+[ \t]+[0-9]+(\.[0-9]+)?([^A-Za-z0-9_.]|$)/)) {
                            full_m = substr(clean_emit, RSTART, RLENGTH)
                            if (match(full_m, /[ \t]+\+[ \t]+[0-9]+(\.[0-9]+)?([^A-Za-z0-9_.]|$)/)) {
                                b_aor = substr(full_m, RSTART, RLENGTH)
                                a_aor = b_aor
                                sub(/\+/, "-", a_aor)
                                p1 = index(clean_emit, b_aor)
                                if (p1 > 0 && substr(clean_emit, p1 + length(b_aor), 1) !~ /[0-9.]/) {
                                    emit_at(cur_file, i, "arith_add", b_aor, a_aor)
                                }
                            }
                        }
                        if (trimmed_emit !~ /-=/ && match(clean_emit, /[A-Za-z0-9_)][ \t]+-[ \t]+[0-9]+(\.[0-9]+)?([^A-Za-z0-9_.]|$)/)) {
                            full_m = substr(clean_emit, RSTART, RLENGTH)
                            if (match(full_m, /[ \t]+-[ \t]+[0-9]+(\.[0-9]+)?([^A-Za-z0-9_.]|$)/)) {
                                b_aor = substr(full_m, RSTART, RLENGTH)
                                a_aor = b_aor
                                sub(/-/, "+", a_aor)
                                p1 = index(clean_emit, b_aor)
                                if (p1 > 0 && substr(clean_emit, p1 + length(b_aor), 1) !~ /[0-9.]/) {
                                    emit_at(cur_file, i, "arith_sub", b_aor, a_aor)
                                }
                            }
                        }
                    }
                }
            }

            FNR == 1 {
                if (NR > 1) {
                    flush_file()
                }
                cur_file = FILENAME
                nlines = 0
                delete st
                st["bc"] = 0
                st["qch"] = ""
                st["raw"] = 0
                st["isp"] = 0
                delete raw_lines
                delete clean_lines
                delete ends_in_str
            }

            {
                raw = $0
                sub(/\r$/, "", raw)
                nlines++
                raw_lines[nlines] = raw
                clean_lines[nlines] = strip_strings_and_comments(raw, st)
                ends_in_str[nlines] = (st["qch"] != "" || st["isp"] > 0) ? 1 : 0
            }

            END {
                if (nlines > 0) {
                    flush_file()
                }
            }
        ' "${files[@]}"
    )
}

# Filter discovered mutants TSV to covered lines only (supports LCOV SF:/DA: or TSV file\tline).
# Fails closed when coverage file is missing/unreadable or produces zero covered lines.
filter_mutants_by_coverage() {
    local cov_file="$1"
    local repo_root="$2"
    local in_tsv="$3"
    local out_tsv="$4"
    if [[ ! -r "${cov_file}" ]]; then
        echo "FATAL: coverage file not readable: ${cov_file}" >&2
        return 1
    fi
    LC_ALL=C awk -F '\t' -v root="${repo_root}" '
        function norm_path(p) {
            sub(/^\.\//, "", p)
            if (index(p, root "/") == 1) p = substr(p, length(root) + 2)
            return p
        }
        NR == FNR {
            line = $0
            sub(/\r$/, "", line)
            if (substr(line, 1, 3) == "SF:") {
                sf = norm_path(substr(line, 4))
                next
            }
            if (substr(line, 1, 3) == "DA:") {
                rest = substr(line, 4)
                cpos = index(rest, ",")
                if (cpos > 1) {
                    ln = substr(rest, 1, cpos - 1) + 0
                    hits = substr(rest, cpos + 1) + 0
                    if (sf != "" && hits > 0) {
                        cov[sf SUBSEP ln] = 1
                        ncov++
                    }
                }
                next
            }
            if (line == "end_of_record") {
                sf = ""
                next
            }
            if (NF >= 2 && $2 ~ /^[0-9]+$/) {
                if (NF >= 3) {
                    if ($3 !~ /^[0-9]+$/) {
                        print "FATAL: non-numeric TSV coverage hit count on line " FNR > "/dev/stderr"
                        fatal_rc = 2
                        exit 2
                    }
                    if (($3 + 0) <= 0) next
                }
                cov[norm_path($1) SUBSEP ($2 + 0)] = 1
                ncov++
            }
            next
        }
        {
            if (ncov == 0) {
                print "FATAL: coverage file yielded 0 covered lines" > "/dev/stderr"
                fatal_rc = 2
                exit 2
            }
            if ((norm_path($1) SUBSEP ($2 + 0)) in cov) {
                print
                kept++
            }
        }
        END {
            if (fatal_rc) exit fatal_rc
            if (ncov == 0) {
                print "FATAL: coverage file yielded 0 covered lines" > "/dev/stderr"
                exit 2
            }
            if (kept == 0) {
                print "FATAL: coverage filter matched 0 discovered mutants" > "/dev/stderr"
                exit 1
            }
        }
    ' "${cov_file}" "${in_tsv}" > "${out_tsv}"
}

# Rank/filter mutants by selective 4-operator family (ERR_GUARD, ROR, LCR, AOR)
# with deterministic seeded tie-breaking within each impact rank.
select_mutants_ranked() {
    local in_tsv="$1"
    local out_tsv="$2"
    local seed_str="$3"
    local limit="$4"
    local op_mode="$5"      # all | selective4
    local impact_rank="$6"  # 0 | 1

    LC_ALL=C awk -F '\t' -v seed_str="${seed_str}" -v limit="${limit}" -v op_mode="${op_mode}" -v impact_rank="${impact_rank}" '
        function hash_seed(s,    h, i, c) {
            if (s ~ /^[0-9]+$/) {
                h = ((s + 0) % 2147483647)
                return (h < 1) ? 1 : h
            }
            h = 17
            for (i = 1; i <= length(s); i++) {
                c = index(" !\"#$%&'\''()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~", substr(s, i, 1))
                h = (h * 31 + c + 1) % 2147483647
            }
            return (h < 1) ? 1 : h
        }
        # IEEE-53-bit-safe Park-Miller LCG (max product 48271 * 2147483646 < 2^47).
        function lcg_next() {
            state = (state * 48271) % 2147483647
            return state
        }
        function op_family_rank(kind) {
            if (kind == "silent_err_drop" || kind == "silent_err_flip" || kind == "nan_guard_isnan" || kind == "nan_guard_isfinite" || kind == "bounds_zero") return 100
            if (kind == "rel_eq" || kind == "rel_ne" || kind == "rel_ge" || kind == "rel_le" || kind == "rel_gt" || kind == "rel_lt") return 80
            if (kind == "log_and" || kind == "log_or") return 60
            if (kind == "arith_add" || kind == "arith_sub") return 40
            return 0
        }
        {
            rk = op_family_rank($3)
            if (op_mode == "selective4" && rk == 0) {
                print "FATAL: unknown mutant kind under selective4: " $3 > "/dev/stderr"
                fatal_rc = 2
                exit 2
            }
            n++
            rows[n] = $0
            ranks[n] = rk
        }
        END {
            if (fatal_rc) exit fatal_rc
            if (n == 0) exit 0
            state = hash_seed(seed_str)
            lcg_next()
            for (i = n; i > 1; i--) {
                j = (lcg_next() % i) + 1
                tmp = rows[i]; rows[i] = rows[j]; rows[j] = tmp
                tr = ranks[i]; ranks[i] = ranks[j]; ranks[j] = tr
            }
            out_n = 0
            if (impact_rank == 1) {
                order[1] = 100; order[2] = 80; order[3] = 60; order[4] = 40; order[5] = 0
                for (oi = 1; oi <= 5; oi++) {
                    for (i = 1; i <= n; i++) {
                        if (ranks[i] == order[oi]) {
                            out_n++
                            ord_rows[out_n] = rows[i]
                        }
                    }
                }
            } else {
                for (i = 1; i <= n; i++) ord_rows[i] = rows[i]
                out_n = n
            }
            take = (limit == 0 || limit > out_n) ? out_n : limit
            for (i = 1; i <= take; i++) {
                printf "%d\t%s\n", i, ord_rows[i]
            }
        }
    ' "${in_tsv}" > "${out_tsv}"
}

# Print diagnostic equivalent-mutant triage hints for a survivor (never suppresses failure).
equiv_triage_note() {
    local kind="$1"
    case "${kind}" in
        rel_ge|rel_le|rel_gt|rel_lt)
            printf 'check boundary_idempotent / minmax_equiv before adding equality test' ;;
        bounds_zero|nan_guard_isnan|nan_guard_isfinite)
            printf 'check redundant_guard (caller precondition) or add direct 0/NaN/Inf test' ;;
        log_and|log_or)
            printf 'check short-circuit duplicate or add asymmetric truth-table test' ;;
        silent_err_drop|silent_err_flip)
            printf 'check dead_branch_or_noop or add failing-input error-propagation test' ;;
        arith_add|arith_sub)
            printf 'check zero-multiplier/dead-value expression or add non-degenerate input test' ;;
        *)
            printf 'inspect site manually (do not suppress without proof of equivalence)' ;;
    esac
}

# Emit SHA256 hex digest of `git diff -U0 HEAD -- <rel_file>` (or NOHEAD when not a git repo
# or HEAD does not exist). Fails closed on git diff rc>=2 or sha256sum errors.
prefer_diff_target_sha() {
    local repo_root="$1"
    local rel_file="$2"
    local head_rc=0
    git -C "${repo_root}" rev-parse --verify HEAD >/dev/null 2>&1 || head_rc=$?
    if [[ "${head_rc}" -ne 0 ]]; then
        printf 'NOHEAD\n'
        return 0
    fi
    (
        set -euo pipefail
        local diff_file="" err_file=""
        trap 'rm -f -- ${diff_file:+"${diff_file}"} ${err_file:+"${err_file}"}' EXIT
        diff_file="$(mktemp "${TMPDIR:-/tmp}/esv_pdiff_sha.XXXXXX")"
        err_file="$(mktemp "${TMPDIR:-/tmp}/esv_pdiff_sha_err.XXXXXX")"
        local diff_rc=0
        git -C "${repo_root}" -c core.quotepath=false diff --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ -U0 HEAD -- "${rel_file}" > "${diff_file}" 2> "${err_file}" || diff_rc=$?
        case "${diff_rc}" in
            0|1) ;;
            *)
                echo "FATAL: git diff failed (rc=${diff_rc}) in ${repo_root}" >&2
                [[ -s "${err_file}" ]] && cat "${err_file}" >&2
                exit "${diff_rc}"
                ;;
        esac
        sha256sum < "${diff_file}" | awk '{print $1}'
    )
}

# Restrict discovered mutants TSV to lines touched in `git diff -U0 HEAD`.
# Falls back to copying in_tsv unchanged when not a git repo, no HEAD, clean tree,
# untracked-only files, or zero discovered mutants intersect touched lines.
# Fails closed on git diff rc>=2 or awk errors.
prefer_diff_mutants() {
    local repo_root="$1"
    local in_tsv="$2"
    local out_tsv="$3"
    if [[ ! -s "${in_tsv}" ]]; then
        cp -f "${in_tsv}" "${out_tsv}"
        return 0
    fi
    local head_rc=0
    git -C "${repo_root}" rev-parse --verify HEAD >/dev/null 2>&1 || head_rc=$?
    if [[ "${head_rc}" -ne 0 ]]; then
        cp -f "${in_tsv}" "${out_tsv}"
        return 0
    fi
    local -a files=()
    mapfile -t files < <(LC_ALL=C awk -F '\t' '$1 != "" { if (!seen[$1]++) print $1 }' "${in_tsv}")
    if [[ "${#files[@]}" -eq 0 ]]; then
        cp -f "${in_tsv}" "${out_tsv}"
        return 0
    fi
    (
        set -euo pipefail
        local diff_file="" err_file="" matched_tsv=""
        trap 'rm -f -- ${diff_file:+"${diff_file}"} ${err_file:+"${err_file}"} ${matched_tsv:+"${matched_tsv}"}' EXIT
        diff_file="$(mktemp "${TMPDIR:-/tmp}/esv_pdiff.XXXXXX")"
        err_file="$(mktemp "${TMPDIR:-/tmp}/esv_pdiff_err.XXXXXX")"
        matched_tsv="$(mktemp "${TMPDIR:-/tmp}/esv_pdiff_out.XXXXXX")"
        local diff_rc=0
        git -C "${repo_root}" -c core.quotepath=false diff --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ -U0 HEAD -- "${files[@]}" > "${diff_file}" 2> "${err_file}" || diff_rc=$?
        case "${diff_rc}" in
            0|1) ;;
            *)
                echo "FATAL: git diff failed (rc=${diff_rc}) in ${repo_root}" >&2
                [[ -s "${err_file}" ]] && cat "${err_file}" >&2
                exit "${diff_rc}"
                ;;
        esac
        if [[ ! -s "${diff_file}" ]]; then
            cp -f "${in_tsv}" "${out_tsv}"
            exit 0
        fi
        LC_ALL=C awk -F '\t' '
            function norm_path(p) {
                sub(/^\.\//, "", p)
                return p
            }
            function parse_count(rng,    cpos) {
                cpos = index(rng, ",")
                return (cpos > 0) ? (substr(rng, cpos + 1) + 0) : 1
            }
            function parse_start(rng,    cpos) {
                cpos = index(rng, ",")
                return (cpos > 0) ? (substr(rng, 1, cpos - 1) + 0) : (rng + 0)
            }
            FNR == 1 { fidx++ }
            fidx == 1 {
                line = $0
                sub(/\r$/, "", line)
                if (rem_old > 0 || rem_new > 0) {
                    ch = substr(line, 1, 1)
                    if (ch == "-" && rem_old > 0) rem_old--
                    else if (ch == "+" && rem_new > 0) rem_new--
                    next
                }
                if (substr(line, 1, 11) == "diff --git ") {
                    cur_file = ""
                    next
                }
                if (line == "+++ /dev/null") {
                    cur_file = ""
                    next
                }
                if (substr(line, 1, 6) == "+++ b/") {
                    f = substr(line, 7)
                    sub(/\t.*$/, "", f)
                    cur_file = norm_path(f)
                    next
                }
                if (cur_file != "" && match(line, /^@@ -[0-9]+(,[0-9]+)? \+[0-9]+(,[0-9]+)? @@/)) {
                    hdr = substr(line, 4, RLENGTH - 6)
                    sp = index(hdr, " ")
                    old_rng = substr(hdr, 2, sp - 2)
                    new_rng = substr(hdr, sp + 2)
                    rem_old = parse_count(old_rng)
                    rem_new = parse_count(new_rng)
                    start_ln = parse_start(new_rng)
                    if (rem_new > 0 && start_ln > 0) {
                        for (ln = start_ln; ln < start_ln + rem_new; ln++) {
                            touched[cur_file SUBSEP ln] = 1
                        }
                    }
                }
                next
            }
            {
                if ((norm_path($1) SUBSEP ($2 + 0)) in touched) {
                    print
                }
            }
        ' "${diff_file}" "${in_tsv}" > "${matched_tsv}"
        if [[ -s "${matched_tsv}" ]]; then
            mv -f "${matched_tsv}" "${out_tsv}"
        else
            cp -f "${in_tsv}" "${out_tsv}"
        fi
    )
}

# Check whether a module yields >= 1 discovered CPU-mode mutant.
# Returns 0 if >= 1 mutant, 1 if 0 mutants (warns), 2 on discover_mutants error.
has_cpu_mutants() {
    local root="$1"
    local path="$2"
    local dm_out="" dm_rc=0
    dm_out="$(discover_mutants "${root}" "${path}")" || dm_rc=$?
    if [[ "${dm_rc}" -ne 0 ]]; then
        echo "FAIL [mutation_gate] discover_mutants failed (rc=${dm_rc}) for ${path}" >&2
        return 2
    fi
    if [[ -z "${dm_out}" ]]; then
        echo "WARN [mutation_gate] 0 discovered CPU-mode mutants (skipping): ${path}" >&2
        return 1
    fi
    return 0
}
