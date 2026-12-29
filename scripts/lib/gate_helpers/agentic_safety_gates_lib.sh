#!/usr/bin/env bash
# Scope: Shared rg pre-filter + awk scanning helpers and Checks 1..4 for
# scripts/gates/safety/agentic_safety_gates.sh (sourced library).

set -o pipefail
_ASG_WS=$' \t'

_asg_rg_filter_files() {
    local pattern="$1"
    shift
    _ASG_RG_FILES=()
    [[ "$#" -eq 0 ]] && return 0
    if command -v rg >/dev/null 2>&1; then
        local out="" rc=0
        out="$(rg -l --no-ignore -e "${pattern}" -- "$@")" || rc=$?
        if (( rc >= 2 )); then
            echo "ERROR: rg pre-filter failed (rc=${rc}) for pattern: ${pattern}" >&2
            return 2
        fi
        if (( rc == 0 )) && [[ -n "${out}" ]]; then
            mapfile -t _ASG_RG_FILES <<< "${out}"
        fi
        return 0
    fi
    _ASG_RG_FILES=("$@")
    return 0
}

_asg_collect_order_cu() {
    local dir="$1"
    local outvar="$2"
    local -n _asg_cu_out="$outvar"
    _asg_cu_out=()
    [[ -d "${dir}" ]] || return 0
    local found=""
    found="$(find "${dir}" -type f -name '*.cu' | LC_ALL=C sort)"
    if [[ -n "${found}" ]]; then
        mapfile -t _asg_cu_out <<< "${found}"
    fi
}

_asg_order_paths() {
    local -a src=("$@")
    local n=${#src[@]}
    if (( n <= 1 )); then
        _ASG_ORDERED=("${src[@]}")
        return 0
    fi
    local sorted=""
    sorted="$(printf '%s\n' "${src[@]}" | LC_ALL=C sort)"
    mapfile -t _ASG_ORDERED <<< "${sorted}"
}

_asg_check1_pass1() {
    local -a files=("$@")
    _asg_rg_filter_files '^[ \t]*(pub[ \t]+)?struct[ \t]+[A-Z]' "${files[@]}" || return $?
    [[ "${#_ASG_RG_FILES[@]}" -eq 0 ]] && return 0
    LC_ALL=C awk '
        function strip_code(line,    out, i, n, ch, nxt) {
            if (!in_block && !in_sq && !in_dq) {
                if (index(line, "/") == 0 && index(line, "\047") == 0 && index(line, "\"") == 0) {
                    return line
                }
            }
            out = ""
            n = length(line)
            i = 1
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else { i++ }
                    continue
                }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\047") in_sq = 0
                    i++
                    continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\"") in_dq = 0
                    i++
                    continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\047") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch
                i++
            }
            return out
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0; in_struct = 0
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            c = strip_code(raw)
            if (c ~ /^[ \t]*(pub[ \t]+)?struct[ \t]+[A-Z][A-Za-z0-9_]*/) {
                tmp = c
                sub(/^[ \t]*(pub[ \t]+)?struct[ \t]+/, "", tmp)
                sub(/[^A-Za-z0-9_].*$/, "", tmp)
                if (tmp != "" && !(tmp in seen_s)) {
                    seen_s[tmp] = 1
                    printf "S:%s\n", tmp
                }
                if (index(c, "{") > 0 && index(c, "}") == 0) {
                    in_struct = 1
                } else {
                    in_struct = 0
                }
            } else if (in_struct == 1) {
                if (c ~ /^[ \t]*\}/) {
                    in_struct = 0
                } else if (c ~ /^[ \t]*[a-z_][A-Za-z0-9_]*[ \t]+(\?)?&[A-Z][A-Za-z0-9_]*([ \t]*$|[ \t]*=)/) {
                    tmp = c
                    sub(/^[ \t]+/, "", tmp)
                    nparts = split(tmp, parts, /[ \t]+/)
                    fnm = parts[1]
                    fty = (nparts >= 2) ? parts[2] : ""
                    sub(/^\?/, "", fty)
                    sub(/^&/, "", fty)
                    if (fnm != "" && fty != "") {
                        k = "F:" fnm ":" fty
                        if (!(k in seen_f)) {
                            seen_f[k] = 1
                            print k
                        }
                    }
                }
            }
        }
    ' "${_ASG_RG_FILES[@]}"
}

_asg_check1_scan() {
    local root="$1"
    local tmp_syms="$2"
    shift 2
    local -a v_files=("$@")
    _ASG_HITS_TEXT=""
    _ASG_FAIL_COUNT=0
    _asg_rg_filter_files '[!=]=' "${v_files[@]}" || return $?
    [[ "${#_ASG_RG_FILES[@]}" -eq 0 ]] && return 0

    local hits=""
    hits="$(LC_ALL=C awk -v root="${root}/" -v syms_file="${tmp_syms}" '
        function trim(s) {
            sub(/^[ \t]+/, "", s)
            sub(/[ \t]+$/, "", s)
            return s
        }
        function ltrim(s) { sub(/^[ \t]+/, "", s); return s }
        function rtrim(s) { sub(/[ \t]+$/, "", s); return s }
        function brace_delta(s,    s1, s2) {
            s1 = s; s2 = s
            return gsub(/\{/, "", s1) - gsub(/\}/, "", s2)
        }
        function strip_code(line,    out, i, n, ch, nxt) {
            if (!in_block && !in_sq && !in_dq) {
                if (index(line, "/") == 0 && index(line, "\047") == 0 && index(line, "\"") == 0) {
                    return line
                }
            }
            out = ""
            n = length(line)
            i = 1
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else { i++ }
                    continue
                }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\047") in_sq = 0
                    i++
                    continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\"") in_dq = 0
                    i++
                    continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\047") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch
                i++
            }
            return out
        }
        function is_name_ptr_cand(id,    lf) {
            if (id == "") return 0
            lf = id
            sub(/^.*\./, "", lf)
            if (lf !~ /^(cross_kv|text_kv|kv|cache|scope|weights|rt|buf)[A-Za-z0-9_]*$/) return 0
            if (lf ~ /_(ptr|gen|id|len|cap|capacity|active|key|hash|epoch|valid|count|size|bytes|mode|kind|idx|bits|pos_idx|dim|dims|flag|ok|err|stride|offset|scale|eps|dtype|layout|shape|name|path|tag|type|num|min|max|val|sum|norm|std|mean|codec|group)$/) return 0
            return 1
        }
        function parse_fn_ptrs(sig_in,    s, tok, nparts, parts, a1, a2, fty) {
            split("", fn_ptrs)
            s = sig_in
            while (match(s, /(mut[ \t]+)?[a-z_][A-Za-z0-9_]*[ \t]+(\?&|&)[A-Z][A-Za-z0-9_]*/)) {
                tok = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/^mut[ \t]+/, "", tok)
                nparts = split(tok, parts, /[ \t]+/)
                a1 = parts[1]
                fty = (nparts >= 2) ? parts[2] : ""
                sub(/^\?/, "", fty)
                sub(/^&/, "", fty)
                if (a1 != "" && fty != "" && (fty in structs)) {
                    fn_ptrs[a1] = fty
                }
            }
            s = sig_in
            while (match(s, /mut[ \t]+[a-z_][A-Za-z0-9_]*[ \t]+[A-Z][A-Za-z0-9_]*/)) {
                tok = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/^mut[ \t]+/, "", tok)
                nparts = split(tok, parts, /[ \t]+/)
                a1 = parts[1]
                a2 = (nparts >= 2) ? parts[2] : ""
                if (a1 != "" && a2 != "" && (a2 in structs)) {
                    fn_ptrs[a1] = a2
                }
            }
        }
        FILENAME == syms_file {
            if (substr($0, 1, 2) == "S:") {
                structs[substr($0, 3)] = 1
            } else if (substr($0, 1, 2) == "F:") {
                rest = substr($0, 3)
                ci = index(rest, ":")
                if (ci > 0) {
                    fnm = substr(rest, 1, ci - 1)
                    fty = substr(rest, ci + 1)
                    ptr_field_cnt[fnm]++
                    ptr_field_type[fnm] = fty
                }
            }
            next
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0
            in_fn = 0; in_sig = 0; sig = ""; fn_depth = 0
            split("", fn_ptrs)
            rel = FILENAME
            if (index(rel, root) == 1) rel = substr(rel, length(root) + 1)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = trim(raw)
            c = strip_code(raw)
            if (!in_fn && !in_sig && c ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                in_sig = 1
                sig = c
            } else if (in_sig) {
                sig = sig " " c
            }
            if (in_sig) {
                if (index(c, "{") > 0) {
                    parse_fn_ptrs(sig)
                    in_sig = 0
                    in_fn = 1
                    fn_depth = brace_delta(c)
                    if (fn_depth <= 0) {
                        in_fn = 0
                        split("", fn_ptrs)
                    }
                }
                next
            }
            if (in_fn) {
                scan = c
                while (match(scan, /[!=]=/)) {
                    lhs = substr(scan, 1, RSTART - 1)
                    rhs = substr(scan, RSTART + RLENGTH)
                    scan = rhs
                    if (lhs ~ /(^|[^A-Za-z0-9_])voidptr[ \t]*\([^)]*\)[ \t]*$/ || rhs ~ /^[ \t]*voidptr[ \t]*\(/) continue
                    if (lhs ~ /(^|[^A-Za-z0-9_])(unsafe[ \t]*\{[ \t]*nil[ \t]*\}|nil|none)[ \t]*$/ || rhs ~ /^[ \t]*(unsafe[ \t]*\{[ \t]*nil[ \t]*\}|nil|none)([^A-Za-z0-9_]|$)/) continue
                    lt = rtrim(lhs)
                    rt = ltrim(rhs)
                    lid = ""; rid = ""
                    if (match(lt, /[A-Za-z_][A-Za-z0-9_.]*$/)) lid = substr(lt, RSTART, RLENGTH)
                    if (match(rt, /^[A-Za-z_][A-Za-z0-9_.]*/)) rid = substr(rt, RSTART, RLENGTH)
                    l_base = lid; sub(/\..*$/, "", l_base)
                    l_leaf = lid; sub(/^.*\./, "", l_leaf)
                    r_base = rid; sub(/\..*$/, "", r_base)
                    r_leaf = rid; sub(/^.*\./, "", r_leaf)
                    l_typed = 0
                    if (lid == l_base && (l_base in fn_ptrs)) {
                        l_typed = 1
                    } else if (index(lid, ".") > 0 && (l_leaf in ptr_field_cnt)) {
                        ptype = ptr_field_type[l_leaf]
                        if (ptype != "" && (ptype in structs)) l_typed = 1
                    }
                    r_typed = 0
                    if (rid == r_base && (r_base in fn_ptrs)) {
                        r_typed = 1
                    } else if (index(rid, ".") > 0 && (r_leaf in ptr_field_cnt)) {
                        ptype = ptr_field_type[r_leaf]
                        if (ptype != "" && (ptype in structs)) r_typed = 1
                    }
                    if ((l_typed && r_typed) || (is_name_ptr_cand(lid) && is_name_ptr_cand(rid))) {
                        printf "  %s:%d: [%s vs %s; wrap in voidptr(...)] %s\n", rel, FNR, lid, rid, trimmed
                    }
                }
                fn_depth += brace_delta(c)
                if (fn_depth <= 0) {
                    in_fn = 0
                    split("", fn_ptrs)
                }
            }
        }
    ' "${tmp_syms}" "${_ASG_RG_FILES[@]}")"
    if [[ -n "${hits}" ]]; then
        _ASG_HITS_TEXT="${hits}"
        local -a _lines=()
        mapfile -t _lines <<< "${hits}"
        _ASG_FAIL_COUNT="${#_lines[@]}"
        return 1
    fi
    return 0
}

check_1_raw_struct_ptr_eq() {
    local root="$1"
    shift
    local v_files=("$@")
    if [[ "${#v_files[@]}" -eq 0 ]]; then
        echo "raw_struct_ptr_eq: FAIL (0 non-test src/**/*.v files scanned)" >&2
        return 1
    fi
    local tmp_syms
    tmp_syms="$(mktemp)"
    asg_register_tmp "${tmp_syms}"

    _asg_check1_pass1 "${v_files[@]}" > "${tmp_syms}" || {
        rm -f "${tmp_syms}"
        return 1
    }
    local rc=0
    set +e
    _asg_check1_scan "${root}" "${tmp_syms}" "${v_files[@]}"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        local cnt="${_ASG_FAIL_COUNT}"
        echo "raw_struct_ptr_eq: FAIL count=${cnt}" >&2
        printf '%s\n' "${_ASG_HITS_TEXT}" >&2
        return 1
    fi
    echo "raw_struct_ptr_eq: 0"
    return 0
}

_asg_check2_scan() {
    local root="$1"
    shift
    local -a v_files=("$@")
    _ASG_HITS_TEXT=""
    _ASG_FAIL_COUNT=0
    _asg_rg_filter_files '(^|[^A-Za-z0-9_])(uint|u32|int|i32)[ \t]*\(' "${v_files[@]}" || return $?
    [[ "${#_ASG_RG_FILES[@]}" -eq 0 ]] && return 0

    local hits=""
    hits="$(LC_ALL=C awk -v root="${root}/" '
        function trim(s) {
            sub(/^[ \t]+/, "", s)
            sub(/[ \t]+$/, "", s)
            return s
        }
        function strip_code(line,    out, i, n, ch, nxt) {
            if (!in_block && !in_sq && !in_dq) {
                if (index(line, "/") == 0 && index(line, "\047") == 0 && index(line, "\"") == 0) {
                    return line
                }
            }
            out = ""
            n = length(line)
            i = 1
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else { i++ }
                    continue
                }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\047") in_sq = 0
                    i++
                    continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\"") in_dq = 0
                    i++
                    continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\047") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch
                i++
            }
            return out
        }
        function extract_arg(s, p0,    i, n, d, ch) {
            n = length(s)
            d = 0
            for (i = p0; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "(") {
                    d++
                } else if (ch == ")") {
                    d--
                    if (d == 0) return substr(s, p0 + 1, i - p0 - 1)
                }
            }
            return substr(s, p0 + 1)
        }
        function unwrap_int_cast(t,    p, n, d, i, ch, balanced) {
            t = trim(t)
            while (match(t, /^(u64|i64|usize|isize|uintptr|voidptr)[ \t]*\(/)) {
                p = RLENGTH
                n = length(t)
                d = 0
                balanced = 0
                for (i = p; i <= n; i++) {
                    ch = substr(t, i, 1)
                    if (ch == "(") d++
                    else if (ch == ")") {
                        d--
                        if (d == 0) {
                            if (i == n) balanced = 1
                            break
                        }
                    }
                }
                if (!balanced) break
                t = trim(substr(t, p + 1, n - p - 1))
            }
            return t
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0
            rel = FILENAME
            if (index(rel, root) == 1) rel = substr(rel, length(root) + 1)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = trim(raw)
            c = strip_code(raw)
            rem = c
            while (match(rem, /(^|[^A-Za-z0-9_])(uint|u32|int|i32)[ \t]*\(/)) {
                start0 = RSTART
                mlen = RLENGTH
                pre_str = substr(rem, 1, start0 - 1)
                first_ch = substr(rem, start0, 1)
                paren0 = start0 + mlen - 1
                arg = extract_arg(rem, paren0)
                rem = substr(rem, start0 + mlen)
                if (first_ch == "&" || pre_str ~ /&[ \t]*$/) continue
                t = unwrap_int_cast(arg)
                if (t !~ /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/) continue
                leaf = t
                sub(/^.*\./, "", leaf)
                if (leaf ~ /^d_(len|count|cnt|cap|capacity|size|bytes|idx|index|dim|dims|model|head|heads|ff|inner|state|conv|k|v|out_dim|in_dim|vocab|layers|stride|strides|offset|off|pos|val|num|min|max|mode|kind|flag|flags|id|ids|ver|version|gen|epoch|rank|step|steps|depth|width|height|rows|cols|tile|chunk|block|page|pages|shift|mask|align|pad|gap|span|end|start|begin|first|last|old|new|hit|hits|miss|misses|free|used|avail|total|bits|rate|score|prob|loss|eps|scale|norm|sum|mean|std|temp|seed|ratio|freq|code|port|ok|err|valid|ready|dirty|done|active|enabled|disabled)$/) continue
                if (leaf ~ /^(d_[A-Za-z0-9_]+|[A-Za-z0-9_]*_ptr|[A-Za-z0-9_]*_mat|dev_ptr)$/) {
                    printf "  %s:%d: [64-bit pointer truncation on %s] %s\n", rel, FNR, t, trimmed
                }
            }
        }
    ' "${_ASG_RG_FILES[@]}")"
    if [[ -n "${hits}" ]]; then
        _ASG_HITS_TEXT="${hits}"
        local -a _lines=()
        mapfile -t _lines <<< "${hits}"
        _ASG_FAIL_COUNT="${#_lines[@]}"
        return 1
    fi
    return 0
}

check_2_gpu_ptr_truncation() {
    local root="$1"
    shift
    local v_files=("$@")
    if [[ "${#v_files[@]}" -eq 0 ]]; then
        echo "gpu_ptr_truncation: FAIL (0 non-test src/**/*.v files scanned)" >&2
        return 1
    fi
    local rc=0
    set +e
    _asg_check2_scan "${root}" "${v_files[@]}"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        local cnt="${_ASG_FAIL_COUNT}"
        echo "gpu_ptr_truncation: FAIL count=${cnt}" >&2
        printf '%s\n' "${_ASG_HITS_TEXT}" >&2
        return 1
    fi
    echo "gpu_ptr_truncation: 0"
    return 0
}

_asg_check3_scan() {
    local root="$1"
    shift
    local -a v_files=("$@")
    _ASG_HITS_TEXT=""
    _ASG_FAIL_COUNT=0
    _asg_rg_filter_files '(^|[^A-Za-z0-9_])mut[ \t]+[A-Za-z_]' "${v_files[@]}" || return $?
    [[ "${#_ASG_RG_FILES[@]}" -eq 0 ]] && return 0

    local hits=""
    hits="$(LC_ALL=C awk -v root="${root}/" '
        function trim(s) {
            sub(/^[ \t]+/, "", s)
            sub(/[ \t]+$/, "", s)
            return s
        }
        function brace_delta(s,    s1, s2) {
            s1 = s; s2 = s
            return gsub(/\{/, "", s1) - gsub(/\}/, "", s2)
        }
        function strip_code(line,    out, i, n, ch, nxt) {
            if (!in_block && !in_sq && !in_dq) {
                if (index(line, "/") == 0 && index(line, "\047") == 0 && index(line, "\"") == 0) {
                    return line
                }
            }
            out = ""
            n = length(line)
            i = 1
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else { i++ }
                    continue
                }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\047") in_sq = 0
                    i++
                    continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\"") in_dq = 0
                    i++
                    continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\047") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch
                i++
            }
            return out
        }
        function parse_mut_params(sig_in,    s, part, name, typ) {
            split("", mut_params)
            n_mut = 0
            s = sig_in
            while (match(s, /mut[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]+[^,)]+/)) {
                part = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/^mut[ \t]+/, "", part)
                if (match(part, /^[A-Za-z_][A-Za-z0-9_]*/)) {
                    name = substr(part, 1, RLENGTH)
                    typ = trim(substr(part, RLENGTH + 1))
                    if (typ ~ /^(int|i8|i16|i32|i64|u8|u16|u32|u64|usize|isize|f32|f64|bool|string|rune|byte|char|voidptr|&\?|\[\]|map\[)/) continue
                    mut_params[name] = typ
                    n_mut++
                }
            }
        }
        function scan_stmts_line(line, rel, nr, trimmed,    nseg, segs, i, st, eq_i, kv1, kv2) {
            if (n_mut < 2) return
            nseg = split(line, segs, /[;{}]/)
            for (i = 1; i <= nseg; i++) {
                st = trim(segs[i])
                if (st ~ /^[A-Za-z_][A-Za-z0-9_]*[ \t]*=[ \t]*[A-Za-z_][A-Za-z0-9_]*$/) {
                    eq_i = index(st, "=")
                    kv1 = trim(substr(st, 1, eq_i - 1))
                    kv2 = trim(substr(st, eq_i + 1))
                    if ((kv1 in mut_params) && (kv2 in mut_params)) {
                        printf "  %s:%d: [mut struct param reassignment %s (%s) = %s (%s)] %s\n", rel, nr, kv1, mut_params[kv1], kv2, mut_params[kv2], trimmed
                    }
                }
            }
        }
        FNR == 1 {
            in_block = 0; in_sq = 0; in_dq = 0
            in_fn = 0; in_sig = 0; depth = 0; sig = ""; n_mut = 0
            split("", mut_params)
            rel = FILENAME
            if (index(rel, root) == 1) rel = substr(rel, length(root) + 1)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = trim(raw)
            c = strip_code(raw)
            if (!in_fn && !in_sig && c ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                in_sig = 1
                sig = c
            } else if (in_sig) {
                sig = sig " " c
            }
            if (in_sig) {
                if (index(c, "{") > 0) {
                    parse_mut_params(sig)
                    in_sig = 0
                    in_fn = 1
                    depth = brace_delta(c)
                    body_tail = c
                    sub(/^[^{]*\{/, "", body_tail)
                    if (body_tail != "") {
                        scan_stmts_line(body_tail, rel, FNR, trimmed)
                    }
                    if (depth <= 0) {
                        in_fn = 0; n_mut = 0; split("", mut_params)
                    }
                }
                next
            }
            if (in_fn) {
                scan_stmts_line(c, rel, FNR, trimmed)
                depth += brace_delta(c)
                if (depth <= 0) {
                    in_fn = 0; n_mut = 0; split("", mut_params)
                }
            }
        }
    ' "${_ASG_RG_FILES[@]}")"
    if [[ -n "${hits}" ]]; then
        _ASG_HITS_TEXT="${hits}"
        local -a _lines=()
        mapfile -t _lines <<< "${hits}"
        _ASG_FAIL_COUNT="${#_lines[@]}"
        return 1
    fi
    return 0
}

check_3_v_mut_param_reassign() {
    local root="$1"
    shift
    local v_files=("$@")
    if [[ "${#v_files[@]}" -eq 0 ]]; then
        echo "v_mut_param_reassign: FAIL (0 non-test src/**/*.v files scanned)" >&2
        return 1
    fi
    local rc=0
    set +e
    _asg_check3_scan "${root}" "${v_files[@]}"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        local cnt="${_ASG_FAIL_COUNT}"
        echo "v_mut_param_reassign: FAIL count=${cnt}" >&2
        printf '%s\n' "${_ASG_HITS_TEXT}" >&2
        return 1
    fi
    echo "v_mut_param_reassign: 0"
    return 0
}

_asg_check4_scan() {
    local root="$1"
    shift
    local -a cu_files=("$@")
    _ASG_RAW_HITS=""
    _asg_rg_filter_files '(^|[^A-Za-z0-9_])atomicAdd[ \t]*\(' "${cu_files[@]}" || return $?
    [[ "${#_ASG_RG_FILES[@]}" -eq 0 ]] && return 0

    _ASG_RAW_HITS="$(LC_ALL=C awk -v root="${root}/" '
        function trim(s) {
            sub(/^[ \t]+/, "", s)
            sub(/[ \t]+$/, "", s)
            return s
        }
        function brace_delta(s,    s1, s2) {
            s1 = s; s2 = s
            return gsub(/\{/, "", s1) - gsub(/\}/, "", s2)
        }
        function strip_code(line,    out, i, n, ch, nxt) {
            if (!in_block && !in_sq && !in_dq) {
                if (index(line, "/") == 0 && index(line, "\047") == 0 && index(line, "\"") == 0) {
                    return line
                }
            }
            out = ""
            n = length(line)
            i = 1
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else { i++ }
                    continue
                }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\047") in_sq = 0
                    i++
                    continue
                }
                if (in_dq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\"") in_dq = 0
                    i++
                    continue
                }
                if (ch == "/" && nxt == "/") break
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\047") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch
                i++
            }
            return out
        }
        function norm_target(t) {
            t = trim(t)
            while (t ~ /^(reinterpret_cast|static_cast|const_cast)<[^>]*>[ \t]*\(/) {
                sub(/^(reinterpret_cast|static_cast|const_cast)<[^>]*>[ \t]*\(/, "", t)
                t = trim(t)
                if (substr(t, length(t), 1) == ")") t = substr(t, 1, length(t) - 1)
                t = trim(t)
            }
            while (t ~ /^\([^()]*\*[ \t]*\)[ \t]*/) {
                sub(/^\([^()]*\*[ \t]*\)[ \t]*/, "", t)
                t = trim(t)
            }
            sub(/^&[ \t]*/, "", t)
            return t
        }
        function base_var(t) {
            t = trim(t)
            sub(/\[.*$/, "", t)
            if (match(t, /^[A-Za-z_][A-Za-z0-9_]*((->|\.)[A-Za-z_][A-Za-z0-9_]*)*/)) {
                return substr(t, RSTART, RLENGTH)
            }
            return ""
        }
        function flush_kernel(    i, tname) {
            if (k_natomic == 0 || k_nassign == 0) return
            for (i = 1; i <= k_nassign; i++) {
                tname = assign_base[i]
                if (tname != "" && (tname in atomic_bases)) {
                    printf "%s:%d:%s\n", rel, assign_line[i], tname
                }
            }
        }
        function reset_kernel() {
            split("", atomic_bases)
            split("", assign_base)
            split("", assign_line)
            k_natomic = 0
            k_nassign = 0
        }
        FNR == 1 {
            if (in_k) flush_kernel()
            reset_kernel()
            in_block = 0; in_sq = 0; in_dq = 0
            in_k = 0; k_pending = 0; depth = 0
            rel = FILENAME
            if (index(rel, root) == 1) rel = substr(rel, length(root) + 1)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            c = strip_code(raw)
            if (!in_k && !k_pending && c ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                k_pending = 1
            }
            if (k_pending) {
                if (index(c, ";") > 0 && index(c, "{") == 0) {
                    k_pending = 0
                    next
                }
                if (index(c, "{") > 0) {
                    in_k = 1
                    k_pending = 0
                    depth = brace_delta(c)
                    if (depth <= 0) {
                        flush_kernel(); reset_kernel(); in_k = 0
                    }
                }
                next
            }
            if (in_k) {
                s = c
                while (match(s, /(^|[^A-Za-z0-9_])atomicAdd[ \t]*\(/)) {
                    s = substr(s, RSTART + RLENGTH)
                    p = 0; arg1 = ""; nS = length(s)
                    for (ii = 1; ii <= nS; ii++) {
                        ch = substr(s, ii, 1)
                        if (ch == "(") p++
                        else if (ch == ")") { if (p == 0) break; p-- }
                        else if (ch == "," && p == 0) break
                        arg1 = arg1 ch
                    }
                    bv = base_var(norm_target(arg1))
                    if (bv != "") {
                        if (!(bv in atomic_bases)) atomic_bases[bv] = FNR
                        k_natomic++
                    }
                }
                rem = c
                while (match(rem, /[^=!<>+*\/%&|^-]=[^=]/)) {
                    lhs = substr(rem, 1, RSTART)
                    rem = substr(rem, RSTART + 2)
                    sub(/^.*[;{}]/, "", lhs)
                    if (lhs ~ /(^|[^A-Za-z0-9_])for[ \t]*\(/) continue
                    lhs = trim(lhs)
                    is_deref = 0
                    if (substr(lhs, 1, 1) == "*") {
                        is_deref = 1
                        sub(/^\*[ \t]*/, "", lhs)
                    }
                    lt = lhs
                    gsub(/\[[^]]*\]/, "", lt)
                    if (lt ~ /[ \t]/) continue
                    bv = base_var(lhs)
                    if (bv != "") {
                        if (is_deref || index(lhs, "[") > 0 || index(lhs, "->") > 0 || index(lhs, ".") > 0 || lhs ~ /^[A-Za-z_][A-Za-z0-9_]*$/) {
                            k_nassign++
                            assign_base[k_nassign] = bv
                            assign_line[k_nassign] = FNR
                        }
                    }
                }
                depth += brace_delta(c)
                if (depth <= 0) {
                    flush_kernel(); reset_kernel(); in_k = 0
                }
            }
        }
        END {
            if (in_k) flush_kernel()
        }
    ' "${_ASG_RG_FILES[@]}")"
    return 0
}

_asg_colon_split() {
    local s="$1"
    _ASG_PARTS=()
    while [[ "${s}" == *:* ]]; do
        _ASG_PARTS+=("${s%%:*}")
        s="${s#*:}"
    done
    _ASG_PARTS+=("${s}")
}

_asg_ratchet_compute() {
    local raw_hits="$1"
    shift
    local -a ratchet_entries=("$@")
    local LC_ALL=C
    local -A bl=()
    local -A cur=()
    local -A samples=()
    local line k i n cnt key
    for line in "${ratchet_entries[@]}"; do
        [[ -z "${line}" ]] && continue
        _asg_colon_split "${line}"
        n=${#_ASG_PARTS[@]}
        if (( n >= 3 )); then
            cnt="${_ASG_PARTS[$((n - 1))]}"
            local re_int='^[0-9]+$'
            if [[ "${cnt}" =~ ${re_int} ]]; then
                cnt=$((10#${cnt}))
            else
                cnt=0
            fi
            key="${_ASG_PARTS[0]}"
            for (( i = 1; i < n - 1; i++ )); do
                key+=":${_ASG_PARTS[i]}"
            done
            bl["${key}"]="${cnt}"
        fi
    done
    while IFS= read -r line || [[ -n "${line}" ]]; do
        [[ -z "${line}" ]] && continue
        _asg_colon_split "${line}"
        n=${#_ASG_PARTS[@]}
        if (( n < 3 )); then continue; fi
        local rel="${_ASG_PARTS[0]}"
        local ln="${_ASG_PARTS[1]}"
        local var="${_ASG_PARTS[2]}"
        key="${rel}:${var}"
        cur["${key}"]=$(( ${cur["${key}"]:-0} + 1 ))
        if [[ -z "${samples[${key}]:-}" ]]; then
            samples["${key}"]="${rel}:${ln}"
        else
            samples["${key}"]+=",${ln}"
        fi
    done <<< "${raw_hits}"

    local fails=0 new_cnt=0 stale_cnt=0 legacy_tot=0
    for k in "${!cur[@]}"; do
        legacy_tot=$((legacy_tot + cur["${k}"]))
        if [[ -z "${bl[${k}]+_}" ]]; then
            printf 'NEW:  %s (count=%d, lines=%s)\n' "${k}" "${cur[${k}]}" "${samples[${k}]}"
            fails=$((fails + 1))
            new_cnt=$((new_cnt + 1))
        elif (( cur[${k}] > bl[${k}] )); then
            printf 'GROW: %s (count=%d > baseline=%d, lines=%s)\n' "${k}" "${cur[${k}]}" "${bl[${k}]}" "${samples[${k}]}"
            fails=$((fails + 1))
            new_cnt=$((new_cnt + 1))
        fi
    done
    for k in "${!bl[@]}"; do
        cnt=0
        if [[ -n "${cur[${k}]+_}" ]]; then cnt="${cur[${k}]}"; fi
        if (( cnt < bl[${k}] )); then
            printf 'STALE: %s (count=%d < baseline=%d; shrink ratchet)\n' "${k}" "${cnt}" "${bl[${k}]}"
            fails=$((fails + 1))
            stale_cnt=$((stale_cnt + 1))
        fi
    done
    printf 'SUMMARY:total=%d:new_or_grow=%d:stale=%d\n' "${legacy_tot}" "${new_cnt}" "${stale_cnt}"
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

evaluate_check4_ratchet() {
    local raw_hits="$1"
    shift
    local -a ratchet_entries=("$@")
    local out="" rc=0
    local had_e=0
    [[ $- == *e* ]] && had_e=1
    set +e
    out="$(_asg_ratchet_compute "${raw_hits}" "${ratchet_entries[@]}")"
    rc=$?
    [[ "${had_e}" -eq 1 ]] && set -e
    if [[ "${rc}" -ne 0 ]]; then
        echo "cuda_nonatomic_atomic_assign: FAIL" >&2
        local line
        while IFS= read -r line || [[ -n "${line}" ]]; do
            if [[ "${line}" != SUMMARY:* ]]; then
                printf '%s\n' "${line}" >&2
            fi
        done <<< "${out}"
        return 1
    fi
    local summary="" line last_summary=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == SUMMARY:* ]]; then
            last_summary="${line}"
        fi
    done <<< "${out}"
    if [[ -n "${last_summary}" ]]; then
        summary="${last_summary}"
    else
        summary='SUMMARY:total=0:new_or_grow=0:stale=0'
    fi
    local rest="${summary#SUMMARY:}"
    local first="${rest%%:*}"
    local total="${first#total=}"
    local re_int='^[0-9]+$'
    if [[ ! "${total}" =~ ${re_int} ]]; then total=0; fi
    if [[ "${total}" -gt 0 ]]; then
        echo "cuda_nonatomic_atomic_assign: PASS (legacy_ratcheted=${total}, new=0, stale=0)"
    else
        echo "cuda_nonatomic_atomic_assign: 0"
    fi
    return 0
}

check_4_cuda_nonatomic_atomic_assign() {
    local root="$1"
    local use_ratchet="$2"
    local cu_dir="${root}/kernels/cuda"
    if [[ ! -d "${cu_dir}" ]]; then
        echo "cuda_nonatomic_atomic_assign: FAIL (missing ${cu_dir})" >&2
        return 1
    fi
    local -a cu_files=()
    _asg_collect_order_cu "${cu_dir}" cu_files
    if [[ "${#cu_files[@]}" -eq 0 ]]; then
        echo "cuda_nonatomic_atomic_assign: FAIL (0 kernels/cuda/**/*.cu files scanned)" >&2
        return 1
    fi
    local rc=0
    set +e
    _asg_check4_scan "${root}" "${cu_files[@]}"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        return 1
    fi
    local raw_hits="${_ASG_RAW_HITS}"
    if [[ "${use_ratchet}" -eq 1 ]]; then
        evaluate_check4_ratchet "${raw_hits}" "${CHECK4_LEGACY_RATCHET[@]}"
    else
        evaluate_check4_ratchet "${raw_hits}"
    fi
}
