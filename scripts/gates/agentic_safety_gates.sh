#!/usr/bin/env bash
# Scope: Whole-repo static agentic-safety gate suite (pure bash/awk/POSIX tools;
# zero dynamic scripting interpreters, zero SKIP_* bypasses).
# - Check 1 (raw_struct_ptr_eq): forbids raw struct-pointer == / != comparisons
#   across non-test src/**/*.v (must wrap in voidptr(...)). Two-pass type-aware
#   struct/field/param scan plus Gate-25e pointer-candidate name fallback.
# - Check 2 (gpu_ptr_truncation): forbids uint(/u32(/int(/i32( truncating 64-bit
#   GPU/device pointer identifiers (d_*/*_ptr/*_mat/dev_ptr), including nested
#   integer/voidptr casts, across non-test src/**/*.v.
# - Check 3 (v_mut_param_reassign): forbids assigning one mut struct parameter
#   directly to another mut struct parameter in the same V function body.
# - Check 4 (cuda_nonatomic_atomic_assign): forbids plain non-atomic assignments
#   to an atomicAdd target within the same __global__ kernel across
#   kernels/cuda/**/*.cu (shrink-only embedded ratchet for legacy sites).
# - Check 5 (admin_assets_sync): verifies decoded base64 constants in
#   src/server/admin_assets.v match web/admin.html and web/admin.js byte-for-byte.
# - Check 6 (admin_ui_contract): verifies web/admin.html has 0 duplicate IDs,
#   balanced <details> tags, required Image Studio IDs, and web/admin.js enforces
#   the fail-closed ControlNet arch-compatibility contract.
# - Check 7 (no_prod_parallel_server): forbids scripts/release*.sh and
#   scripts/deploy*.sh from spawning --serve-image/--serve-multimodal or using
#   DEFAULT_STAGING_PORT=8890 or --staging-port (zero parallel server on prod).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ASG_TMP_PATHS=()
asg_register_tmp() {
    [[ -n "${1:-}" ]] && ASG_TMP_PATHS+=("$1")
}
asg_cleanup_tmp() {
    local rc=$?
    local p
    for p in "${ASG_TMP_PATHS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
    return "${rc}"
}
trap 'asg_cleanup_tmp' EXIT

usage() {
    cat <<'EOF'
Usage: agentic_safety_gates.sh [--repo <path> | --self-test]

Options:
  --repo <path>   Repository root to scan (default: parent of scripts/gates/)
  --self-test     Run positive and sabotage RED proofs for all 7 checks
  -h, --help      Show this help
EOF
}

# Shrink-only embedded legacy ratchet for Check 4 (relpath:var:count).
# Entries may only shrink or be removed when the underlying kernel is fixed.
CHECK4_LEGACY_RATCHET=(
    "kernels/cuda/common/es_split_vocab_sampler.cu:sh_cnt:1"
    "kernels/cuda/common/es_split_vocab_sampler.cu:sh_exp:1"
    "kernels/cuda/gdn/gdn_euler_tree_telemetry.cu:sh_bkt_beta:1"
    "kernels/cuda/gdn/gdn_euler_tree_telemetry.cu:sh_bkt_cnt:1"
    "kernels/cuda/gdn/gdn_euler_tree_telemetry.cu:sh_bkt_g:1"
    "kernels/cuda/gdn/gdn_lossless_codec.cu:S->hist:2"
    "kernels/cuda/gemv/gemv_dense_bf16_fused.cu:tickets:1"
    "kernels/cuda/gemv/gemv_lm_head_screen.cu:sh_cnt:1"
    "kernels/cuda/gemv/gemv_mtp_shortlist.cu:sh_hist:1"
    "kernels/cuda/gemv/gemv_mtp_shortlist.cu:sh_out_cnt:2"
    "kernels/cuda/kv/kv_cumulant_bias_trie.cu:s_valid_count:1"
    "kernels/cuda/kv/qsa_fused_prepare.cu:sh_h:1"
    "kernels/cuda/moe/moe_exl3_dn_decode.cu:done_counters:1"
    "kernels/cuda/moe/moe_exl3_grouped_expdec.cu:s_counts:1"
    "kernels/cuda/moe/moe_exl3_gu_decode.cu:g_moe_gu_splitk_done:1"
    "kernels/cuda/moe/moe_prefill_cublas.cu:dp:4"
    "kernels/cuda/moe/moe_route_decode_gemv.cu:ws->done:1"
    "kernels/cuda/moe/moe_route_tf_v2.cu:g_tf_route_done:1"
    "kernels/cuda/moe/moe_route_topk.cu:sh_score:1"
    "kernels/cuda/moe/moe_routing_fused.cu:sh_counts:1"
    "kernels/cuda/nemochonk/nc_dsa_indexer_fp8.cu:sh_nonfin:1"
    "kernels/cuda/nemochonk/nc_gemv_4b6b_ext.cu:surv_buf:1"
    "kernels/cuda/nemochonk/nc_moe_mxfp4_decode.cu:out_sum_f32:1"
    "kernels/cuda/nemochonk/nc_moe_mxfp4_fp4tc.cu:out_sum_f32:2"
    "kernels/cuda/nemochonk/nc_moe_mxfp4_wmma.cu:out_sum_f32:2"
    "kernels/cuda/nemochonk/nc_moe_mxfp4_wmma_m64.cu:out_sum_f32:1"
    "kernels/cuda/ops/sample.cu:sh_cnt:5"
    "kernels/cuda/ops/sample.cu:sh_mass:1"
    "kernels/cuda/ops/sample_penalties_filters.cu:cnts:1"
    "kernels/cuda/ops/sample_penalties_filters.cu:sh_cnt:1"
    "kernels/cuda/ops/sample_spec_gumbel.cu:sh_hist:2"
    "kernels/cuda/ops/sample_spec_gumbel.cu:ws->cand_cnt:1"
    "kernels/cuda/ops/sample_spec_gumbel.cu:ws->hist:1"
    "kernels/cuda/ops/sample_spec_gumbel.cu:ws->topk_done:2"
)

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

    # Pass 1: collect struct declarations and pointer-to-struct fields.
    awk '
        function strip_code(line,    out, i, n, ch, nxt) {
            out = ""; i = 1; n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1); nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) { if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else i++; continue }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\x27") in_sq = 0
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
                if (ch == "\x27") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch; i++
            }
            return out
        }
        FNR == 1 {
            in_block = 0
            in_sq = 0
            in_dq = 0
            in_struct = 0
        }
        {
            raw = $0; sub(/\r$/, "", raw); c = strip_code(raw)
            if (c ~ /^[ \t]*(pub[ \t]+)?struct[ \t]+[A-Z][A-Za-z0-9_]*/) {
                tmp = c; sub(/^[ \t]*(pub[ \t]+)?struct[ \t]+/, "", tmp)
                sub(/[^A-Za-z0-9_].*$/, "", tmp)
                if (tmp != "" && !(tmp in seen_s)) { seen_s[tmp] = 1; print "S:" tmp }
                in_struct = (index(c, "{") > 0 && index(c, "}") == 0) ? 1 : 0
            } else if (in_struct) {
                if (c ~ /^[ \t]*\}/) { in_struct = 0 }
                else if (c ~ /^[ \t]*[a-z_][A-Za-z0-9_]*[ \t]+(\?)?&[A-Z][A-Za-z0-9_]*([ \t]*$|[ \t]*=)/) {
                    t = c; gsub(/^[ \t]+/, "", t)
                    split(t, a, /[ \t]+/)
                    fnm = a[1]
                    fty = a[2]
                    sub(/^\?&?/, "", fty)
                    sub(/^&/, "", fty)
                    if (fnm != "" && fty != "") {
                        k = "F:" fnm ":" fty
                        if (!(k in seen_f)) { seen_f[k] = 1; print k }
                    }
                }
            }
        }
    ' "${v_files[@]}" > "${tmp_syms}"

    # Pass 2: flag raw == / != between two struct-pointer operands (unless voidptr(...) or nil/none).
    local hits=""
    local rc=0
    set +e
    hits="$(awk -v root="${root}" '
        function strip_code(line,    out, i, n, ch, nxt) {
            out = ""; i = 1; n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1); nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) { if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else i++; continue }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\x27") in_sq = 0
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
                if (ch == "\x27") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch; i++
            }
            return out
        }
        function is_name_ptr_cand(id,    lf) {
            if (id == "") return 0
            lf = id; sub(/^.*\./, "", lf)
            if (lf !~ /^(cross_kv|text_kv|kv|cache|scope|weights|rt|buf)[A-Za-z0-9_]*$/) return 0
            return (lf ~ /_(ptr|gen|id|len|cap|capacity|active|key|hash|epoch|valid|count|size|bytes|mode|kind|idx|bits|pos_idx|dim|dims|flag|ok|err|stride|offset|scale|eps|dtype|layout|shape|name|path|tag|type|num|min|max|val|sum|norm|std|mean|codec)$/) ? 0 : 1
        }
        function count_braces(s,    i, n, ch, d) {
            d = 0; n = length(s)
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "{") d++
                else if (ch == "}") d--
            }
            return d
        }
        function parse_fn_ptrs(sig,    s, tok, a, fty) {
            delete fn_ptrs
            s = sig
            while (match(s, /(mut[ \t]+)?([a-z_][A-Za-z0-9_]*)[ \t]+(\?&|&)([A-Z][A-Za-z0-9_]*)/)) {
                tok = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH)
                sub(/^mut[ \t]+/, "", tok)
                split(tok, a, /[ \t]+/)
                fty = a[2]; sub(/^(\?&|&)/, "", fty)
                if (a[1] != "" && (fty in structs)) fn_ptrs[a[1]] = fty
            }
            s = sig
            while (match(s, /mut[ \t]+([a-z_][A-Za-z0-9_]*)[ \t]+([A-Z][A-Za-z0-9_]*)/)) {
                tok = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH)
                sub(/^mut[ \t]+/, "", tok)
                split(tok, a, /[ \t]+/)
                if (a[1] != "" && (a[2] in structs)) fn_ptrs[a[1]] = a[2]
            }
        }
        NR == FNR {
            if ($0 ~ /^S:/) { structs[substr($0, 3)] = 1 }
            else if ($0 ~ /^F:/) {
                split($0, p, ":")
                ptr_field_cnt[p[2]]++
                ptr_field_type[p[2]] = p[3]
            }
            next
        }
        {
            if (FNR == 1) {
                in_block = 0
                in_sq = 0
                in_dq = 0
                in_fn = 0
                in_sig = 0
                sig = ""
                fn_depth = 0
                delete fn_ptrs
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = raw
            gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
            c = strip_code(raw)
            if (!in_fn && !in_sig && c ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                in_sig = 1; sig = c
            } else if (in_sig) {
                sig = sig " " c
            }
            if (in_sig) {
                if (index(c, "{") > 0) {
                    parse_fn_ptrs(sig)
                    in_sig = 0; in_fn = 1; fn_depth = count_braces(c)
                    if (fn_depth <= 0) { in_fn = 0; delete fn_ptrs }
                }
                next
            }
            if (in_fn) {
                scan = c
                while (match(scan, /[!=]=/)) {
                    lhs = substr(scan, 1, RSTART - 1); rhs = substr(scan, RSTART + 2); scan = rhs
                    if (lhs ~ /(^|[^A-Za-z0-9_])voidptr[ \t]*\([^)]*\)[ \t]*$/ || rhs ~ /^[ \t]*voidptr[ \t]*\(/) continue
                    if (lhs ~ /(^|[^A-Za-z0-9_])(unsafe[ \t]*\{[ \t]*nil[ \t]*\}|nil|none)[ \t]*$/ || rhs ~ /^[ \t]*(unsafe[ \t]*\{[ \t]*nil[ \t]*\}|nil|none)([^A-Za-z0-9_]|$)/) continue
                    lid = ""
                    rid = ""
                    lt = lhs
                    gsub(/[ \t]+$/, "", lt)
                    rt = rhs
                    gsub(/^[ \t]+/, "", rt)
                    if (match(lt, /[A-Za-z_][A-Za-z0-9_.]*$/)) lid = substr(lt, RSTART, RLENGTH)
                    if (match(rt, /^[A-Za-z_][A-Za-z0-9_.]*/)) rid = substr(rt, RSTART, RLENGTH)
                    l_base = lid
                    sub(/\..*$/, "", l_base)
                    l_leaf = lid
                    sub(/^.*\./, "", l_leaf)
                    r_base = rid
                    sub(/\..*$/, "", r_base)
                    r_leaf = rid
                    sub(/^.*\./, "", r_leaf)
                    l_typed = ((lid == l_base && (l_base in fn_ptrs)) || (lid ~ /\./ && (l_leaf in ptr_field_cnt) && (ptr_field_type[l_leaf] in structs)))
                    r_typed = ((rid == r_base && (r_base in fn_ptrs)) || (rid ~ /\./ && (r_leaf in ptr_field_cnt) && (ptr_field_type[r_leaf] in structs)))
                    if ((l_typed && r_typed) || (is_name_ptr_cand(lid) && is_name_ptr_cand(rid))) {
                        printf "  %s:%d: [%s vs %s; wrap in voidptr(...)] %s\n", rel, FNR, lid, rid, trimmed
                        fails++
                    }
                }
                fn_depth += count_braces(c)
                if (fn_depth <= 0) { in_fn = 0; delete fn_ptrs }
            }
        }
        END { if (fails > 0) exit 1 }
    ' "${tmp_syms}" "${v_files[@]}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        local cnt
        cnt="$(printf '%s\n' "${hits}" | wc -l | tr -d ' ')"
        echo "raw_struct_ptr_eq: FAIL count=${cnt}" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    fi
    echo "raw_struct_ptr_eq: 0"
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
    local hits=""
    local rc=0
    set +e
    hits="$(awk -v root="${root}" '
        function strip_code(line,    out, i, n, ch, nxt) {
            out = ""; i = 1; n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1); nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) { if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else i++; continue }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\x27") in_sq = 0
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
                if (ch == "\x27") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch; i++
            }
            return out
        }
        function extract_arg(s, start_paren,    i, n, d, ch) {
            n = length(s); d = 0
            for (i = start_paren; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "(") d++
                else if (ch == ")") { d--; if (d == 0) return substr(s, start_paren + 1, i - start_paren - 1) }
            }
            return substr(s, start_paren + 1)
        }
        function unwrap_int_cast(expr,    t, p, i, n, d, ch, balanced) {
            t = expr; gsub(/^[ \t]+|[ \t]+$/, "", t)
            while (match(t, /^(u64|i64|usize|isize|uintptr|voidptr)[ \t]*\(/)) {
                p = RLENGTH
                n = length(t); d = 0; balanced = 0
                for (i = p; i <= n; i++) {
                    ch = substr(t, i, 1)
                    if (ch == "(") d++
                    else if (ch == ")") { d--; if (d == 0) { if (i == n) balanced = 1; break } }
                }
                if (!balanced) break
                t = substr(t, p + 1, n - p - 1)
                gsub(/^[ \t]+|[ \t]+$/, "", t)
            }
            return t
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
            c = strip_code(raw)
            rem = c
            while (match(rem, /(^|[^A-Za-z0-9_])(uint|u32|int|i32)[ \t]*\(/)) {
                mstart = RSTART; mlen = RLENGTH
                pre_str = substr(rem, 1, mstart - 1)
                first_ch = substr(rem, mstart, 1)
                paren_pos = mstart + mlen - 1
                arg = extract_arg(rem, paren_pos)
                rem = substr(rem, paren_pos + 1)
                if (first_ch == "&" || pre_str ~ /&[ \t]*$/) continue
                t = unwrap_int_cast(arg)
                if (t !~ /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/) continue
                leaf = t; sub(/^.*\./, "", leaf)
                if (leaf ~ /^d_(len|count|cnt|cap|capacity|size|bytes|idx|index|dim|dims|model|head|heads|ff|inner|state|conv|k|v|out_dim|in_dim|vocab|layers|stride|strides|offset|off|pos|val|num|min|max|mode|kind|flag|flags|id|ids|ver|version|gen|epoch|rank|step|steps|depth|width|height|rows|cols|tile|chunk|block|page|pages|shift|mask|align|pad|gap|span|end|start|begin|first|last|old|new|hit|hits|miss|misses|free|used|avail|total|bits|rate|score|prob|loss|eps|scale|norm|sum|mean|std|temp|seed|ratio|freq|code|port|ok|err|valid|ready|dirty|done|active|enabled|disabled)$/) continue
                if (leaf ~ /^(d_[A-Za-z0-9_]+|[A-Za-z0-9_]*_ptr|[A-Za-z0-9_]*_mat|dev_ptr)$/) {
                    printf "  %s:%d: [64-bit pointer truncation on %s] %s\n", rel, FNR, t, trimmed
                    fails++
                }
            }
        }
        END { if (fails > 0) exit 1 }
    ' "${v_files[@]}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        local cnt
        cnt="$(printf '%s\n' "${hits}" | wc -l | tr -d ' ')"
        echo "gpu_ptr_truncation: FAIL count=${cnt}" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    fi
    echo "gpu_ptr_truncation: 0"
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
    local hits=""
    local rc=0
    set +e
    hits="$(awk -v root="${root}" '
        function strip_code(line,    out, i, n, ch, nxt) {
            out = ""; i = 1; n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1); nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) { if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else i++; continue }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\x27") in_sq = 0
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
                if (ch == "\x27") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch; i++
            }
            return out
        }
        function count_braces(s,    i, n, ch, d) {
            d = 0; n = length(s)
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "{") d++
                else if (ch == "}") d--
            }
            return d
        }
        function parse_mut_params(sig,    s, part, name, typ) {
            delete mut_params; n_mut = 0
            s = sig
            while (match(s, /mut[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]+[^,)]+/)) {
                part = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH)
                sub(/^mut[ \t]+/, "", part)
                if (match(part, /^[A-Za-z_][A-Za-z0-9_]*/)) {
                    name = substr(part, RSTART, RLENGTH)
                    typ = substr(part, RSTART + RLENGTH)
                    gsub(/^[ \t]+|[ \t]+$/, "", typ)
                    if (typ ~ /^(int|i8|i16|i32|i64|u8|u16|u32|u64|usize|isize|f32|f64|bool|string|rune|byte|char|voidptr|&\?|\[\]|map\[)/) continue
                    mut_params[name] = typ
                    n_mut++
                }
            }
        }
        function scan_stmts(line,    ns, stmts, i, st, kv) {
            if (n_mut < 2) return
            ns = split(line, stmts, /[;{}]/)
            for (i = 1; i <= ns; i++) {
                st = stmts[i]; gsub(/^[ \t]+|[ \t]+$/, "", st)
                if (st ~ /^[A-Za-z_][A-Za-z0-9_]*[ \t]*=[ \t]*[A-Za-z_][A-Za-z0-9_]*$/) {
                    split(st, kv, /[ \t]*=[ \t]*/)
                    if ((kv[1] in mut_params) && (kv[2] in mut_params)) {
                        printf "  %s:%d: [mut struct param reassignment %s (%s) = %s (%s)] %s\n", rel, FNR, kv[1], mut_params[kv[1]], kv[2], mut_params[kv[2]], trimmed
                        fails++
                    }
                }
            }
        }
        FNR == 1 {
            in_block = 0
            in_sq = 0
            in_dq = 0
            in_fn = 0
            in_sig = 0
            sig = ""
            depth = 0
            n_mut = 0
            delete mut_params
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            trimmed = raw
            gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
            c = strip_code(raw)
            if (!in_fn && !in_sig && c ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                in_sig = 1; sig = c
            } else if (in_sig) {
                sig = sig " " c
            }
            if (in_sig) {
                if (index(c, "{") > 0) {
                    parse_mut_params(sig)
                    in_sig = 0; in_fn = 1; depth = count_braces(c)
                    body_tail = c; sub(/^[^{]*\{/, "", body_tail)
                    if (body_tail != "") scan_stmts(body_tail)
                    if (depth <= 0) { in_fn = 0; n_mut = 0; delete mut_params }
                }
                next
            }
            if (in_fn) {
                scan_stmts(c)
                depth += count_braces(c)
                if (depth <= 0) { in_fn = 0; n_mut = 0; delete mut_params }
            }
        }
        END { if (fails > 0) exit 1 }
    ' "${v_files[@]}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        local cnt
        cnt="$(printf '%s\n' "${hits}" | wc -l | tr -d ' ')"
        echo "v_mut_param_reassign: FAIL count=${cnt}" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    fi
    echo "v_mut_param_reassign: 0"
    return 0
}

evaluate_check4_ratchet() {
    local raw_hits="$1"
    shift
    local -a ratchet_entries=("$@")

    local tmp_hits tmp_bl
    tmp_hits="$(mktemp)"
    tmp_bl="$(mktemp)"
    asg_register_tmp "${tmp_hits}"
    asg_register_tmp "${tmp_bl}"
    printf '%s\n' "${raw_hits}" > "${tmp_hits}"
    if [[ "${#ratchet_entries[@]}" -gt 0 ]]; then
        printf '%s\n' "${ratchet_entries[@]}" > "${tmp_bl}"
    fi

    local out="" rc=0 had_e=0
    [[ $- == *e* ]] && had_e=1
    set +e
    out="$(awk -v bl_file="${tmp_bl}" '
        FILENAME == bl_file {
            if ($0 == "") next
            n = split($0, p, ":")
            if (n >= 3) {
                cnt = p[n] + 0
                key = p[1]
                for (i = 2; i < n; i++) key = key ":" p[i]
                bl[key] = cnt
            }
            next
        }
        {
            if ($0 == "") next
            # Format: rel:line:var:trimmed
            n = split($0, p, ":")
            if (n < 3) next
            rel = p[1]; ln = p[2]; var = p[3]
            key = rel ":" var
            cur[key]++
            if (samples[key] == "") samples[key] = rel ":" ln
            else samples[key] = samples[key] "," ln
        }
        END {
            fails = 0
            new_cnt = 0
            stale_cnt = 0
            legacy_tot = 0
            for (k in cur) {
                legacy_tot += cur[k]
                if (!(k in bl)) {
                    printf "NEW:  %s (count=%d, lines=%s)\n", k, cur[k], samples[k]
                    fails++; new_cnt++
                } else if (cur[k] > bl[k]) {
                    printf "GROW: %s (count=%d > baseline=%d, lines=%s)\n", k, cur[k], bl[k], samples[k]
                    fails++; new_cnt++
                }
            }
            for (k in bl) {
                c = (k in cur) ? cur[k] : 0
                if (c < bl[k]) {
                    printf "STALE: %s (count=%d < baseline=%d; shrink ratchet)\n", k, c, bl[k]
                    fails++; stale_cnt++
                }
            }
            printf "SUMMARY:total=%d:new_or_grow=%d:stale=%d\n", legacy_tot, new_cnt, stale_cnt
            if (fails > 0) exit 1
        }
    ' "${tmp_bl}" "${tmp_hits}" 2>&1)"
    rc=$?
    [[ "${had_e}" -eq 1 ]] && set -e
    if [[ "${rc}" -ne 0 ]]; then
        echo "cuda_nonatomic_atomic_assign: FAIL" >&2
        grep -v '^SUMMARY:' <<< "${out}" >&2 || true
        return 1
    fi
    local summary
    summary="$(grep '^SUMMARY:' <<< "${out}" | tail -n 1 || echo 'SUMMARY:total=0:new_or_grow=0:stale=0')"
    local total
    total="$(awk -F: '{print $2}' <<< "${summary}" | cut -d= -f2)"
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
    local cu_files=() f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && cu_files+=("${f}")
    done < <(find "${cu_dir}" -type f -name '*.cu' | sort)
    if [[ "${#cu_files[@]}" -eq 0 ]]; then
        echo "cuda_nonatomic_atomic_assign: FAIL (0 kernels/cuda/**/*.cu files scanned)" >&2
        return 1
    fi
    local raw_hits
    raw_hits="$(awk -v root="${root}" '
        function strip_code(line,    out, i, n, ch, nxt) {
            out = ""; i = 1; n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1); nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) { if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else i++; continue }
                if (in_sq) {
                    if (ch == "\\" && i < n) { i += 2; continue }
                    if (ch == "\x27") in_sq = 0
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
                if (ch == "\x27") { in_sq = 1; i++; continue }
                if (ch == "\"") { in_dq = 1; i++; continue }
                out = out ch; i++
            }
            return out
        }
        function count_braces(s,    i, n, ch, d) {
            d = 0; n = length(s)
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "{") d++
                else if (ch == "}") d--
            }
            return d
        }
        function norm_target(expr,    t) {
            t = expr; gsub(/^[ \t]+|[ \t]+$/, "", t)
            while (t ~ /^(reinterpret_cast|static_cast|const_cast)<[^>]*>[ \t]*\(/) {
                sub(/^(reinterpret_cast|static_cast|const_cast)<[^>]*>[ \t]*\(/, "", t)
                sub(/\)[ \t]*$/, "", t); gsub(/^[ \t]+|[ \t]+$/, "", t)
            }
            while (t ~ /^\([^()]*\*[ \t]*\)[ \t]*/) {
                sub(/^\([^()]*\*[ \t]*\)[ \t]*/, "", t); gsub(/^[ \t]+|[ \t]+$/, "", t)
            }
            if (t ~ /^&/) sub(/^&[ \t]*/, "", t)
            return t
        }
        function base_var(expr,    t) {
            t = expr; gsub(/^[ \t]+|[ \t]+$/, "", t)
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
            delete atomic_bases; delete assign_base; delete assign_line
            k_natomic = 0; k_nassign = 0
        }
        FNR == 1 {
            if (in_k) flush_kernel()
            reset_kernel()
            in_block = 0
            in_sq = 0
            in_dq = 0
            in_k = 0
            k_pending = 0
            depth = 0
            hdr = ""
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw); c = strip_code(raw)
            if (!in_k && !k_pending && c ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                k_pending = 1; hdr = c
            } else if (k_pending) {
                hdr = hdr " " c
            }
            if (k_pending) {
                if (index(c, ";") > 0 && index(c, "{") == 0) { k_pending = 0; hdr = ""; next }
                if (index(c, "{") > 0) {
                    in_k = 1; k_pending = 0; depth = count_braces(c)
                    if (depth <= 0) { flush_kernel(); reset_kernel(); in_k = 0 }
                }
                next
            }
            if (in_k) {
                s = c
                while (match(s, /(^|[^A-Za-z0-9_])atomicAdd[ \t]*\(/)) {
                    s = substr(s, RSTART + RLENGTH)
                    p = 0; arg1 = ""
                    for (ii = 1; ii <= length(s); ii++) {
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
                while (match(rem, /[^=!<>+\-*/%&|^]=[^=]/)) {
                    lhs = substr(rem, 1, RSTART)
                    rem = substr(rem, RSTART + 2)
                    sub(/^.*[;{}]/, "", lhs)
                    if (lhs ~ /(^|[^A-Za-z0-9_])for[ \t]*\(/) continue
                    gsub(/^[ \t]+|[ \t]+$/, "", lhs)
                    is_deref = 0
                    if (lhs ~ /^\*/) { is_deref = 1; sub(/^\*[ \t]*/, "", lhs) }
                    lt = lhs; gsub(/\[[^\]]*\]/, "", lt)
                    if (lt ~ /[ \t]/) continue
                    bv = base_var(lhs)
                    if (bv != "" && (is_deref || index(lhs, "[") > 0 || index(lhs, "->") > 0 || index(lhs, ".") > 0 || lhs ~ /^[A-Za-z_][A-Za-z0-9_]*$/)) {
                        k_nassign++; assign_base[k_nassign] = bv; assign_line[k_nassign] = FNR
                    }
                }
                depth += count_braces(c)
                if (depth <= 0) { flush_kernel(); reset_kernel(); in_k = 0 }
            }
        }
        END { if (in_k) flush_kernel() }
    ' "${cu_files[@]}")"

    if [[ "${use_ratchet}" -eq 1 ]]; then
        evaluate_check4_ratchet "${raw_hits}" "${CHECK4_LEGACY_RATCHET[@]}"
    else
        evaluate_check4_ratchet "${raw_hits}"
    fi
}

check_5_admin_assets_sync() {
    local root="$1"
    local assets="${root}/src/server/admin_assets.v"
    local html="${root}/web/admin.html"
    local js="${root}/web/admin.js"
    local missing=0
    local p
    for p in "${assets}" "${html}" "${js}"; do
        if [[ ! -f "${p}" ]]; then
            echo "admin_assets_sync: FAIL (missing ${p#"${root}/"})" >&2
            missing=1
        fi
    done
    [[ "${missing}" -eq 0 ]] || return 1

    local html_b64 js_b64
    html_b64="$(awk -F"'" '/^const admin_html_b64 = / { print $2; exit }' "${assets}")"
    js_b64="$(awk -F"'" '/^const admin_js_b64 = / { print $2; exit }' "${assets}")"
    if [[ -z "${html_b64}" || -z "${js_b64}" ]]; then
        echo "admin_assets_sync: FAIL (missing admin_html_b64 or admin_js_b64 constant)" >&2
        return 1
    fi

    local html_src_sha js_src_sha html_dec_sha js_dec_sha
    html_src_sha="$(sha256sum "${html}" | awk '{print $1}')"
    js_src_sha="$(sha256sum "${js}" | awk '{print $1}')"
    if ! html_dec_sha="$(printf '%s' "${html_b64}" | base64 -d | sha256sum | awk '{print $1}')"; then
        echo "admin_assets_sync: FAIL (invalid base64 in admin_html_b64)" >&2
        return 1
    fi
    if ! js_dec_sha="$(printf '%s' "${js_b64}" | base64 -d | sha256sum | awk '{print $1}')"; then
        echo "admin_assets_sync: FAIL (invalid base64 in admin_js_b64)" >&2
        return 1
    fi

    local fail=0
    if [[ "${html_src_sha}" != "${html_dec_sha}" ]]; then
        echo "admin_assets_sync: FAIL (web/admin.html sha256=${html_src_sha} != admin_html_b64 decoded=${html_dec_sha})" >&2
        fail=1
    fi
    if [[ "${js_src_sha}" != "${js_dec_sha}" ]]; then
        echo "admin_assets_sync: FAIL (web/admin.js sha256=${js_src_sha} != admin_js_b64 decoded=${js_dec_sha})" >&2
        fail=1
    fi
    [[ "${fail}" -eq 0 ]] || return 1
    echo "admin_assets_sync: PASS (html=${html_src_sha:0:12}, js=${js_src_sha:0:12})"
    return 0
}

check_6_admin_ui_contract() {
    local root="$1"
    local html="${root}/web/admin.html"
    local js="${root}/web/admin.js"
    local fail=0

    if [[ -f "${html}" ]]; then
        local html_out="" html_rc=0
        set +e
        html_out="$(awk '
            BEGIN {
                req[1] = "img_ai_edit_run_btn"
                req[2] = "img_drawer_gen_settings"
                req[3] = "img_drawer_prompt_tools"
                req[4] = "img_drawer_canvas_tools"
                req[5] = "img_canvas_toggle_btn"
                n_req = 5
            }
            {
                line = $0
                sub(/\r$/, "", line)
                s = line
                while (match(s, /(^|[^A-Za-z0-9_-])id="[^"]+"/)) {
                    m = substr(s, RSTART, RLENGTH)
                    s = substr(s, RSTART + RLENGTH)
                    sub(/^[^i]*id="/, "", m)
                    sub(/"$/, "", m)
                    id_cnt[m]++
                    if (id_cnt[m] == 2) {
                        printf "  web/admin.html:%d: duplicate id=\"%s\"\n", NR, m
                        dups++
                    }
                }
                s = line
                while (match(s, /<details([ \t>]|$)/)) {
                    open_d++
                    s = substr(s, RSTART + RLENGTH)
                }
                s = line
                while (match(s, /<\/details[ \t]*>/)) {
                    close_d++
                    s = substr(s, RSTART + RLENGTH)
                }
            }
            END {
                errs = dups + 0
                if (open_d + 0 != close_d + 0) {
                    printf "  web/admin.html: unbalanced <details> open=%d close=%d\n", open_d + 0, close_d + 0
                    errs++
                }
                for (i = 1; i <= n_req; i++) {
                    k = req[i]
                    if ((k in id_cnt) == 0) {
                        printf "  web/admin.html: missing required Image Studio id=\"%s\"\n", k
                        errs++
                    }
                }
                if (errs > 0) exit 1
            }
        ' "${html}" 2>&1)"
        html_rc=$?
        set -e
        if [[ "${html_rc}" -ne 0 ]]; then
            echo "admin_ui_contract: FAIL (web/admin.html)" >&2
            printf '%s\n' "${html_out}" >&2
            fail=1
        fi
    fi

    if [[ -f "${js}" ]]; then
        local js_out="" js_rc=0
        set +e
        js_out="$(awk '
            function brace_delta(s,    i, n, ch, d) {
                d = 0; n = length(s)
                for (i = 1; i <= n; i++) {
                    ch = substr(s, i, 1)
                    if (ch == "{") d++
                    else if (ch == "}") d--
                }
                return d
            }
            {
                c = $0; sub(/\r$/, "", c); sub(/\/\/.*$/, "", c)
                if (c ~ /^[ \t]*(async[ \t]+)?function[ \t]+imgStudio[A-Za-z0-9_]+[ \t]*\(/) {
                    fn = c; sub(/^[ \t]*(async[ \t]+)?function[ \t]+/, "", fn); sub(/[ \t]*\(.*$/, "", fn)
                    has_fn[fn] = 1
                    if (fn == "imgStudioPickBestCnForPreproc" || fn == "imgStudioCollectCns" || fn == "imgStudioApplyEditPlan" || fn == "imgStudioRunAutoAiEdit") {
                        cur_fn = fn; fn_depth = brace_delta(c)
                        if (fn_depth <= 0) cur_fn = ""
                        next
                    }
                }
                if (cur_fn != "") {
                    if (cur_fn == "imgStudioPickBestCnForPreproc") {
                        if (c ~ /if[ \t]*\([ \t]*compat\.length[ \t]*===[ \t]*0[ \t]*\)/) { pick_zero = 1; pick_win = 3 }
                        else if (pick_win > 0) {
                            if (c ~ /return[ \t]+(\x27\x27|"")[ \t]*;/) { pick_ret_empty = 1; pick_win = 0 }
                            else if (c !~ /^[ \t]*$/) pick_win--
                        }
                        if (c ~ /imgStudioCns\[0\]/) pick_raw_fb = 1
                    } else if (cur_fn == "imgStudioCollectCns" && c ~ /imgStudioCnIsCompat[ \t]*\(/) {
                        collect_compat = 1
                    } else if ((cur_fn == "imgStudioApplyEditPlan" || cur_fn == "imgStudioRunAutoAiEdit") && c ~ /imgStudioReconcileCnUnitsForArch[ \t]*\(/) {
                        called_reconcile[cur_fn] = 1
                    }
                    fn_depth += brace_delta(c)
                    if (fn_depth <= 0) cur_fn = ""
                }
                if (c ~ /getElementById[ \t]*\([ \t]*(\x27img_model\x27|"img_model")[ \t]*\)/) {
                    saw_model = 1; model_win = 15
                } else if (model_win > 0) {
                    if (!in_mchg && c ~ /addEventListener[ \t]*\([ \t]*(\x27change\x27|"change")/) {
                        in_mchg = 1; mchg_depth = brace_delta(c); model_win = 0
                        if (mchg_depth <= 0) in_mchg = 0
                        next
                    }
                    model_win--
                }
                if (in_mchg) {
                    if (c ~ /imgStudioReconcileCnUnitsForArch[ \t]*\(/) called_reconcile["img_model_change"] = 1
                    mchg_depth += brace_delta(c)
                    if (mchg_depth <= 0) in_mchg = 0
                }
            }
            END {
                e = 0
                if (!has_fn["imgStudioCnIsCompat"]) { print "  web/admin.js: missing function imgStudioCnIsCompat"; e++ }
                if (!has_fn["imgStudioReconcileCnUnitsForArch"]) { print "  web/admin.js: missing function imgStudioReconcileCnUnitsForArch"; e++ }
                if (!has_fn["imgStudioPickBestCnForPreproc"]) { print "  web/admin.js: missing function imgStudioPickBestCnForPreproc"; e++ }
                else {
                    if (!pick_zero || !pick_ret_empty) { print "  web/admin.js: imgStudioPickBestCnForPreproc must return empty string when compat.length === 0"; e++ }
                    if (pick_raw_fb) { print "  web/admin.js: imgStudioPickBestCnForPreproc must not fall back to imgStudioCns[0]"; e++ }
                }
                if (!has_fn["imgStudioCollectCns"] || !collect_compat) { print "  web/admin.js: imgStudioCollectCns must filter with imgStudioCnIsCompat"; e++ }
                if (!has_fn["imgStudioApplyEditPlan"] || !called_reconcile["imgStudioApplyEditPlan"]) { print "  web/admin.js: imgStudioApplyEditPlan must call imgStudioReconcileCnUnitsForArch"; e++ }
                if (!has_fn["imgStudioRunAutoAiEdit"] || !called_reconcile["imgStudioRunAutoAiEdit"]) { print "  web/admin.js: imgStudioRunAutoAiEdit must call imgStudioReconcileCnUnitsForArch"; e++ }
                if (!saw_model || !called_reconcile["img_model_change"]) { print "  web/admin.js: #img_model change handler must call imgStudioReconcileCnUnitsForArch"; e++ }
                if (e > 0) exit 1
            }
        ' "${js}" 2>&1)"
        js_rc=$?
        set -e
        if [[ "${js_rc}" -ne 0 ]]; then
            echo "admin_ui_contract: FAIL (web/admin.js)" >&2
            printf '%s\n' "${js_out}" >&2
            fail=1
        fi
    fi

    if [[ "${fail}" -ne 0 ]]; then
        return 1
    fi
    echo "admin_ui_contract: PASS (html_ids_and_details=ok, cn_arch_contract=ok)"
    return 0
}

check_7_no_prod_parallel_server() {
    local root="$1"
    local -a rel_scripts=()
    local f
    for f in "${root}/scripts"/release*.sh "${root}/scripts"/deploy*.sh; do
        [[ -f "${f}" ]] && rel_scripts+=("${f}")
    done
    if [[ "${#rel_scripts[@]}" -eq 0 ]]; then
        echo "no_prod_parallel_server: PASS (no scripts/release*.sh or scripts/deploy*.sh present)"
        return 0
    fi
    local hits="" rc=0
    set +e
    hits="$(awk -v root="${root}" '
        {
            line = $0
            sub(/\r$/, "", line)
            if (line ~ /^[ \t]*#/) next
            if (line ~ /--serve-image/ || line ~ /--serve-multimodal/ || line ~ /DEFAULT_STAGING_PORT=8890/ || line ~ /--staging-port/) {
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                printf "  %s:%d: %s\n", rel, FNR, line
                bad++
            }
        }
        END { if (bad > 0) exit 1 }
    ' "${rel_scripts[@]}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        echo "no_prod_parallel_server: FAIL (forbidden parallel staging server in release/deploy script)" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    fi
    echo "no_prod_parallel_server: 0"
    return 0
}

scan_repo() {
    local repo_root="$1"
    if [[ ! -d "${repo_root}" ]]; then
        echo "ERROR: repo root not found: ${repo_root}" >&2
        return 1
    fi
    repo_root="$(cd "${repo_root}" && pwd)"
    local use_ratchet=0
    [[ "${repo_root}" == "${DEFAULT_REPO_ROOT}" ]] && use_ratchet=1

    local src_dir="${repo_root}/src"
    if [[ ! -d "${src_dir}" ]]; then
        echo "ERROR: missing required directory ${src_dir}" >&2
        return 1
    fi
    local v_files=() f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && v_files+=("${f}")
    done < <(find "${src_dir}" -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | sort)

    local work_dir="" i=0
    work_dir="$(mktemp -d "${TMPDIR:-/tmp}/asg_par.XXXXXX")"
    asg_register_tmp "${work_dir}"
    local -a pids=()
    local -a labels=(
        "c1"
        "c2"
        "c3"
        "c4"
        "c5"
        "c6"
        "c7"
    )
    ( set +e; check_1_raw_struct_ptr_eq "${repo_root}" "${v_files[@]}" >"${work_dir}/c1.out" 2>"${work_dir}/c1.err"; echo "$?" >"${work_dir}/c1.rc" ) &
    pids+=($!)
    ( set +e; check_2_gpu_ptr_truncation "${repo_root}" "${v_files[@]}" >"${work_dir}/c2.out" 2>"${work_dir}/c2.err"; echo "$?" >"${work_dir}/c2.rc" ) &
    pids+=($!)
    ( set +e; check_3_v_mut_param_reassign "${repo_root}" "${v_files[@]}" >"${work_dir}/c3.out" 2>"${work_dir}/c3.err"; echo "$?" >"${work_dir}/c3.rc" ) &
    pids+=($!)
    ( set +e; check_4_cuda_nonatomic_atomic_assign "${repo_root}" "${use_ratchet}" >"${work_dir}/c4.out" 2>"${work_dir}/c4.err"; echo "$?" >"${work_dir}/c4.rc" ) &
    pids+=($!)
    ( set +e; check_5_admin_assets_sync "${repo_root}" >"${work_dir}/c5.out" 2>"${work_dir}/c5.err"; echo "$?" >"${work_dir}/c5.rc" ) &
    pids+=($!)
    ( set +e; check_6_admin_ui_contract "${repo_root}" >"${work_dir}/c6.out" 2>"${work_dir}/c6.err"; echo "$?" >"${work_dir}/c6.rc" ) &
    pids+=($!)
    ( set +e; check_7_no_prod_parallel_server "${repo_root}" >"${work_dir}/c7.out" 2>"${work_dir}/c7.err"; echo "$?" >"${work_dir}/c7.rc" ) &
    pids+=($!)
    set +e
    wait "${pids[@]}"
    set -e
    local fail=0 key="" crc=1
    for key in "${labels[@]}"; do
        [[ -s "${work_dir}/${key}.out" ]] && cat "${work_dir}/${key}.out"
        [[ -s "${work_dir}/${key}.err" ]] && cat "${work_dir}/${key}.err" >&2
        crc="$(cat "${work_dir}/${key}.rc" 2>/dev/null || echo 1)"
        if [[ "${crc}" -ne 0 ]]; then
            fail=1
        fi
    done
    rm -rf "${work_dir}"

    if [[ "${fail}" -ne 0 ]]; then
        echo "VERDICT: RED (agentic_safety_gates)" >&2
        return 1
    fi
    echo "VERDICT: GREEN (agentic_safety_gates)"
    return 0
}

sync_fixture_admin_assets() {
    local dir="$1"
    {
        printf "module server\n\nimport encoding.base64\n\n"
        printf "const admin_html_b64 = '%s'\n\n" "$(base64 -w0 "${dir}/web/admin.html")"
        printf "const admin_js_b64 = '%s'\n\n" "$(base64 -w0 "${dir}/web/admin.js")"
        printf "pub fn admin_html() string { return base64.decode_str(admin_html_b64) }\n"
        printf "pub fn admin_js() string { return base64.decode_str(admin_js_b64) }\n"
    } > "${dir}/src/server/admin_assets.v"
}

make_clean_fixture() {
    local dir="$1"
    mkdir -p "${dir}/src/server" "${dir}/src/ops" "${dir}/kernels/cuda/ops" "${dir}/web" "${dir}/scripts"
    cat > "${dir}/src/ops/clean.v" <<'EOF'
module ops

pub struct BufferBox {
	id int
pub mut:
	d_nonfinite voidptr
	d_len       int
	other       &BufferBox = unsafe { nil }
}

pub fn check_ptrs(a &BufferBox, b &BufferBox) bool {
	if a == unsafe { nil } || b == unsafe { nil } {
		return false
	}
	return voidptr(a) == voidptr(b)
}

pub fn check_ints(mut a BufferBox, mut b BufferBox, desc_ptr &BufferBox) int {
	p := unsafe { &int(a.d_nonfinite) }
	_ = p
	_ = desc_ptr
	return int(a.d_len) + b.id
}
EOF
    cat > "${dir}/kernels/cuda/ops/clean_atomic.cu" <<'EOF'
__global__ void clean_atomic_add_kernel(int* out_sum, int n) {
    int tid = threadIdx.x;
    if (tid < n) {
        atomicAdd(&out_sum[0], 1);
    }
}
EOF
    cat > "${dir}/web/admin.html" <<'EOF'
<!doctype html><html><body>
<button id="img_canvas_toggle_btn" type="button">Show Canvas</button>
<button id="img_ai_edit_run_btn" type="button">AI Edit</button>
<details id="img_drawer_prompt_tools"><summary>Prompt</summary></details>
<details id="img_drawer_gen_settings"><summary>Gen</summary></details>
<details id="img_drawer_canvas_tools"><summary>Canvas</summary></details>
</body></html>
EOF
    cat > "${dir}/web/admin.js" <<'EOF'
"use strict";
function imgStudioCnIsCompat(cnArch, activeArch) { return cnArch === activeArch ? 'compatible' : 'incompatible'; }
function imgStudioPickBestCnForPreproc(preproc, activeArch) {
    const compat = imgStudioCns.filter((c) => imgStudioCnIsCompat(c.arch, activeArch) === 'compatible');
    if (compat.length === 0)
        return '';
    return compat[0].name;
}
function imgStudioReconcileCnUnitsForArch(activeArch) { return activeArch; }
function imgStudioCollectCns() {
    if (imgStudioCnIsCompat('sd15', 'qwen_image_21') === 'incompatible') return;
}
function imgStudioApplyEditPlan() {
    imgStudioReconcileCnUnitsForArch('qwen_image_21');
}
async function imgStudioRunAutoAiEdit() {
    imgStudioReconcileCnUnitsForArch('qwen_image_21');
}
const modelSel = document.getElementById('img_model');
if (modelSel) {
    modelSel.addEventListener('change', () => {
        imgStudioReconcileCnUnitsForArch(modelSel.value);
    });
}
EOF
    cat > "${dir}/scripts/release.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "atomic swap only"
EOF
    sync_fixture_admin_assets "${dir}"
}

run_self_test() {
    local tmp_dir
    tmp_dir="$(mktemp -d)"
    asg_register_tmp "${tmp_dir}"

    local self_bin="${BASH_SOURCE[0]}"
    local pos_cnt=0 sab_cnt=0

    # Positive control: clean fixture passes all 7 checks.
    local clean="${tmp_dir}/clean"
    make_clean_fixture "${clean}"
    local clean_out=""
    if ! clean_out="$(bash "${self_bin}" --repo "${clean}" 2>&1)"; then
        echo "SELF-TEST FAIL: clean fixture failed:" >&2
        printf '%s\n' "${clean_out}" >&2
        return 1
    fi
    pos_cnt=$((pos_cnt + 7))

    # Positive control: Check 4 ratchet exact-match passes; growth & stale fail RED.
    local r_ok=0 r_grow_rc=0 r_stale_rc=0
    evaluate_check4_ratchet "kernels/cuda/a.cu:10:x" "kernels/cuda/a.cu:x:1" >/dev/null 2>&1 && r_ok=1
    [[ "${r_ok}" -eq 1 ]] || { echo "SELF-TEST FAIL: check4 ratchet exact-match failed" >&2; return 1; }
    pos_cnt=$((pos_cnt + 1))

    if evaluate_check4_ratchet $'kernels/cuda/a.cu:10:x\nkernels/cuda/a.cu:12:x' "kernels/cuda/a.cu:x:1" >/dev/null 2>&1; then
        r_grow_rc=0
    else
        r_grow_rc=$?
    fi
    if evaluate_check4_ratchet "" "kernels/cuda/a.cu:x:1" >/dev/null 2>&1; then
        r_stale_rc=0
    else
        r_stale_rc=$?
    fi
    [[ "${r_grow_rc}" -ne 0 ]] || { echo "SELF-TEST FAIL: check4 ratchet growth did not fire RED" >&2; return 1; }
    [[ "${r_stale_rc}" -ne 0 ]] || { echo "SELF-TEST FAIL: check4 ratchet stale entry did not fire RED" >&2; return 1; }
    sab_cnt=$((sab_cnt + 2))

    # Sabotage 1: raw struct-pointer == comparison (typed &BufferBox params)
    local s1="${tmp_dir}/sab1_ptr_eq"
    make_clean_fixture "${s1}"
    cat >> "${s1}/src/ops/clean.v" <<'EOF'

pub fn bad_ptr_eq(a &BufferBox, b &BufferBox) bool {
	return a == b
}
EOF
    local s1_out="" s1_rc=0
    set +e
    s1_out="$(bash "${self_bin}" --repo "${s1}" 2>&1)"
    s1_rc=$?
    set -e
    if [[ "${s1_rc}" -eq 0 ]] || ! grep -q '^raw_struct_ptr_eq: FAIL count=1$' <<< "${s1_out}"; then
        echo "SELF-TEST FAIL: sabotage 1 (raw struct-pointer ==) did not fire RED (rc=${s1_rc})" >&2
        printf '%s\n' "${s1_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 2a & 2b: direct and nested 64-bit GPU pointer truncation
    local s2="${tmp_dir}/sab2_ptr_trunc"
    make_clean_fixture "${s2}"
    cat >> "${s2}/src/ops/clean.v" <<'EOF'

pub fn bad_trunc(d_weights voidptr, dev_ptr voidptr) int {
	return int(d_weights) + int(u64(dev_ptr))
}
EOF
    local s2_out="" s2_rc=0
    set +e
    s2_out="$(bash "${self_bin}" --repo "${s2}" 2>&1)"
    s2_rc=$?
    set -e
    if [[ "${s2_rc}" -eq 0 ]] || ! grep -q '^gpu_ptr_truncation: FAIL count=2$' <<< "${s2_out}"; then
        echo "SELF-TEST FAIL: sabotage 2 (gpu ptr truncation) did not fire RED (rc=${s2_rc})" >&2
        printf '%s\n' "${s2_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 3: V mut_param = mut_param struct reassignment
    local s3="${tmp_dir}/sab3_mut_reassign"
    make_clean_fixture "${s3}"
    cat >> "${s3}/src/ops/clean.v" <<'EOF'

pub fn bad_reassign(mut dst BufferBox, mut src BufferBox) {
	dst = src
}
EOF
    local s3_out="" s3_rc=0
    set +e
    s3_out="$(bash "${self_bin}" --repo "${s3}" 2>&1)"
    s3_rc=$?
    set -e
    if [[ "${s3_rc}" -eq 0 ]] || ! grep -q '^v_mut_param_reassign: FAIL count=1$' <<< "${s3_out}"; then
        echo "SELF-TEST FAIL: sabotage 3 (mut struct param reassignment) did not fire RED (rc=${s3_rc})" >&2
        printf '%s\n' "${s3_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 4: CUDA non-atomic plain assignment to atomicAdd target
    local s4="${tmp_dir}/sab4_cuda_atomic"
    make_clean_fixture "${s4}"
    cat > "${s4}/kernels/cuda/ops/bad_atomic.cu" <<'EOF'
__global__ void bad_race_kernel(double* d_pair, int bad) {
    if (bad) {
        d_pair[0] = 0.0;
    } else {
        atomicAdd(&d_pair[0], 1.0);
    }
}
EOF
    local s4_out="" s4_rc=0
    set +e
    s4_out="$(bash "${self_bin}" --repo "${s4}" 2>&1)"
    s4_rc=$?
    set -e
    if [[ "${s4_rc}" -eq 0 ]] || ! grep -q '^cuda_nonatomic_atomic_assign: FAIL$' <<< "${s4_out}"; then
        echo "SELF-TEST FAIL: sabotage 4 (CUDA non-atomic write to atomicAdd target) did not fire RED (rc=${s4_rc})" >&2
        printf '%s\n' "${s4_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 5a & 5b: admin.html drift and admin.js drift
    local s5a="${tmp_dir}/sab5a_html_drift"
    make_clean_fixture "${s5a}"
    printf '<!-- drifted -->\n' >> "${s5a}/web/admin.html"
    local s5a_out="" s5a_rc=0
    set +e
    s5a_out="$(bash "${self_bin}" --repo "${s5a}" 2>&1)"
    s5a_rc=$?
    set -e
    if [[ "${s5a_rc}" -eq 0 ]] || ! grep -q 'web/admin.html sha256=' <<< "${s5a_out}"; then
        echo "SELF-TEST FAIL: sabotage 5a (admin.html drift) did not fire RED (rc=${s5a_rc})" >&2
        printf '%s\n' "${s5a_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    local s5b="${tmp_dir}/sab5b_js_drift"
    make_clean_fixture "${s5b}"
    printf '// drifted\n' >> "${s5b}/web/admin.js"
    local s5b_out="" s5b_rc=0
    set +e
    s5b_out="$(bash "${self_bin}" --repo "${s5b}" 2>&1)"
    s5b_rc=$?
    set -e
    if [[ "${s5b_rc}" -eq 0 ]] || ! grep -q 'web/admin.js sha256=' <<< "${s5b_out}"; then
        echo "SELF-TEST FAIL: sabotage 5b (admin.js drift) did not fire RED (rc=${s5b_rc})" >&2
        printf '%s\n' "${s5b_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Helper: assert a sabotaged fixture fails RED and matches the expected pattern.
    assert_sabotage_red() {
        local label="$1" dir="$2" pattern="$3" out="" rc=0
        set +e
        out="$(bash "${self_bin}" --repo "${dir}" 2>&1)"
        rc=$?
        set -e
        if [[ "${rc}" -eq 0 ]] || ! grep -q "${pattern}" <<< "${out}"; then
            echo "SELF-TEST FAIL: ${label} did not fire RED (rc=${rc})" >&2
            printf '%s\n' "${out}" >&2
            return 1
        fi
        sab_cnt=$((sab_cnt + 1))
    }

    # Sabotage 6a: duplicate HTML ID
    local s6a="${tmp_dir}/sab6a_dup_id"
    make_clean_fixture "${s6a}"
    printf '<div id="img_canvas_toggle_btn"></div>\n' >> "${s6a}/web/admin.html"
    sync_fixture_admin_assets "${s6a}"
    assert_sabotage_red "sabotage 6a (duplicate HTML ID)" "${s6a}" 'duplicate id="img_canvas_toggle_btn"'

    # Sabotage 6b: missing required Image Studio ID
    local s6b="${tmp_dir}/sab6b_missing_id"
    make_clean_fixture "${s6b}"
    grep -v 'img_drawer_canvas_tools' "${s6b}/web/admin.html" > "${s6b}/web/admin.html.tmp"
    mv "${s6b}/web/admin.html.tmp" "${s6b}/web/admin.html"
    sync_fixture_admin_assets "${s6b}"
    assert_sabotage_red "sabotage 6b (missing required Image Studio ID)" "${s6b}" 'missing required Image Studio id="img_drawer_canvas_tools"'

    # Sabotage 6c: missing imgStudioReconcileCnUnitsForArch
    local s6c="${tmp_dir}/sab6c_no_reconcile"
    make_clean_fixture "${s6c}"
    grep -v 'imgStudioReconcileCnUnitsForArch' "${s6c}/web/admin.js" > "${s6c}/web/admin.js.tmp"
    mv "${s6c}/web/admin.js.tmp" "${s6c}/web/admin.js"
    sync_fixture_admin_assets "${s6c}"
    assert_sabotage_red "sabotage 6c (missing imgStudioReconcileCnUnitsForArch)" "${s6c}" 'missing function imgStudioReconcileCnUnitsForArch'

    # Sabotage 6d: missing imgStudioCnIsCompat in imgStudioCollectCns
    local s6d="${tmp_dir}/sab6d_no_compat"
    make_clean_fixture "${s6d}"
    awk '!/imgStudioCnIsCompat/' "${s6d}/web/admin.js" > "${s6d}/web/admin.js.tmp"
    mv "${s6d}/web/admin.js.tmp" "${s6d}/web/admin.js"
    sync_fixture_admin_assets "${s6d}"
    assert_sabotage_red "sabotage 6d (missing imgStudioCnIsCompat)" "${s6d}" 'imgStudioCollectCns must filter with imgStudioCnIsCompat'

    # Sabotage 7a & 7b: forbidden parallel staging server flags in scripts/release.sh
    local s7a="${tmp_dir}/sab7a_serve_image"
    make_clean_fixture "${s7a}"
    printf 'nohup ./bin/engine-synthesis --serve-image &\n' >> "${s7a}/scripts/release.sh"
    assert_sabotage_red "sabotage 7a (--serve-image in release.sh)" "${s7a}" '^no_prod_parallel_server: FAIL'

    local s7b="${tmp_dir}/sab7b_staging_port"
    make_clean_fixture "${s7b}"
    printf 'DEFAULT_STAGING_PORT=8890\n' >> "${s7b}/scripts/release.sh"
    assert_sabotage_red "sabotage 7b (DEFAULT_STAGING_PORT=8890 in release.sh)" "${s7b}" '^no_prod_parallel_server: FAIL'

    echo "=== agentic_safety_gates.sh --self-test ==="
    echo "  positive_arms_passed: ${pos_cnt}"
    echo "  sabotage_arms_passed: ${sab_cnt}"
    echo "  [PASS] Positive controls (clean fixture all 7 checks + ratchet exact match)"
    echo "  [PASS] Sabotage 1 (raw struct-pointer ==): RED"
    echo "  [PASS] Sabotage 2 (direct + nested 64-bit GPU ptr truncation): RED"
    echo "  [PASS] Sabotage 3 (V mut_param = mut_param struct reassignment): RED"
    echo "  [PASS] Sabotage 4 (CUDA non-atomic write to atomicAdd target + ratchet grow/stale): RED"
    echo "  [PASS] Sabotage 5 (admin.html + admin.js base64 drift): RED"
    echo "  [PASS] Sabotage 6 (dup HTML ID + missing ID + missing reconcile/compat): RED"
    echo "  [PASS] Sabotage 7 (--serve-image + DEFAULT_STAGING_PORT=8890 in release.sh): RED"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

MODE="scan"
TARGET_REPO="${DEFAULT_REPO_ROOT}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            TARGET_REPO="${2:-}"
            [[ -n "${TARGET_REPO}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            MODE="self-test"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${MODE}" == "self-test" ]]; then
    run_self_test || exit $?
    exit 0
fi
scan_repo "${TARGET_REPO}" || exit $?
