#!/usr/bin/env bash
# Scope: Gate 26 — Solution hardening gates covering CUDA ISA & occupancy safety (26a),
# security/auth/SSRF/injection/path-traversal guards (26b), zero synthetic fallback /
# swallowed step errors / prod media stubs (26c), and REV-PERF-1..3 perf/concurrency
# guards (26d: loop stream sync, <<<...,1>>> launches, barrier disk I/O, unbounded spawn).
# Works both sourced by scripts/check_gpu_contracts.sh and executed standalone
# with --repo <dir> or --self-test. Pure bash/awk (zero dynamic interpreters).

_G26_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared comment/string stripper: mode=0 comments only, 1 keep strings, 2 drop strings.
_G26_AWK_STRIP='
function strip_code(line, mode,    out, i, n, ch, nxt) {
    out = ""
    i = 1
    n = length(line)
    while (i <= n) {
        ch = substr(line, i, 1)
        nxt = (i < n) ? substr(line, i + 1, 1) : ""
        if (in_block) {
            if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else { i++ }
            continue
        }
        if (mode > 0 && in_sq) {
            if (mode == 1) out = out ch
            if (ch == "\\" && i < n) { if (mode == 1) out = out nxt; i += 2; continue }
            if (ch == "\x27") in_sq = 0
            i++
            continue
        }
        if (mode > 0 && in_dq) {
            if (mode == 1) out = out ch
            if (ch == "\\" && i < n) { if (mode == 1) out = out nxt; i += 2; continue }
            if (ch == "\"") in_dq = 0
            i++
            continue
        }
        if (ch == "/" && nxt == "/") break
        if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
        if (mode > 0 && ch == "\x27") {
            in_sq = 1
            if (mode == 1) out = out ch
            i++
            continue
        }
        if (mode > 0 && ch == "\"") {
            in_dq = 1
            if (mode == 1) out = out ch
            i++
            continue
        }
        out = out ch
        i++
    }
    return out
}
'

_g26_collect_files() {
    local dir="$1"
    shift
    local out_name="$1"
    shift
    local -n out_arr="${out_name}"
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && out_arr+=("${f}")
    done < <(find "${dir}" "$@" | sort)
}

check_gate_26a_cuda_isa_and_safety() {
    local root="$1"
    local cuda_dir="${root}/kernels/cuda"
    if [[ ! -d "${cuda_dir}" ]]; then
        echo "  [FAIL] Gate 26a: missing ${cuda_dir}" >&2
        return 1
    fi
    local files=()
    _g26_collect_files "${cuda_dir}" files -type f \( -name '*.cu' -o -name '*.cuh' \)
    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26a: scanned 0 CUDA files under ${cuda_dir}" >&2
        return 1
    fi

    local hits=""
    hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
        function is_blackwell_guard(cond,    has_arch, has_fam) {
            if (cond ~ /![ \t]*\(.*__CUDA_ARCH__/) return 0
            has_arch = (cond ~ /__CUDA_ARCH__[ \t]*>=[ \t]*1[0-9][0-9][0-9]/) ? 1 : 0
            has_fam = (cond ~ /defined[ \t]*\([ \t]*__CUDA_ARCH_FAMILY_SPECIFIC__[ \t]*\)/) ? 1 : 0
            return (has_arch && has_fam) ? 1 : 0
        }
        function is_bad_arch_guard(cond) {
            if (cond ~ /![ \t]*\(.*__CUDA_ARCH__/) return 0
            if (cond ~ /__CUDA_ARCH__[ \t]*>=[ \t]*(1000|1200)([^0-9]|$)/ &&
                cond !~ /defined[ \t]*\([ \t]*__CUDA_ARCH_FAMILY_SPECIFIC__[ \t]*\)/) return 1
            return 0
        }
        function has_active_blackwell_guard(    k) {
            for (k = 1; k <= sp; k++) {
                if (in_pos[k] && is_blackwell_guard(pp_cond[k])) return 1
            }
            return 0
        }
        function check_file_end() {
            if (cur_rel == "") return
            if (need_occ[cur_rel] && !has_occ[cur_rel]) {
                printf "    %s:%d: [missing cudaOccupancyMaxActiveBlocksPerMultiprocessor before grid barrier/launcher] %s\n", cur_rel, need_occ_ln[cur_rel], need_occ_sym[cur_rel]
                fails++
            }
        }
        FNR == 1 {
            check_file_end()
            in_block = 0; sp = 0
            brace_depth = 0; paren_depth = 0
            in_global = 0; g_pending = 0
            g_paren = 0; launch_bf_pending = 0
            cur_rel = FILENAME
            if (index(cur_rel, root "/") == 1) cur_rel = substr(cur_rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
            code = strip_code(raw, 0)
            if (code ~ /^[ \t]*$/) next

            # Track preprocessor #if/#ifdef/#ifndef/#elif/#else/#endif stack.
            if (code ~ /^[ \t]*#[ \t]*if([^A-Za-z0-9_]|$)/) {
                sp++
                cond = code; sub(/^[ \t]*#[ \t]*if[ \t]*/, "", cond)
                pp_cond[sp] = cond; in_pos[sp] = 1
                pp_is_890[sp] = (cond ~ /__CUDA_ARCH__[ \t]*>=[ \t]*890([^0-9]|$)/ && cond !~ /![ \t]*\(.*__CUDA_ARCH__/) ? 1 : 0
                pp_has_else[sp] = 0; pp_else_exec[sp] = 0
                pp_has_global[sp] = 0; pp_in_global[sp] = in_global
                pp_if_ln[sp] = FNR
                next
            }
            if (code ~ /^[ \t]*#[ \t]*(ifdef|ifndef)([^A-Za-z0-9_]|$)/) {
                sp++
                pp_cond[sp] = code; in_pos[sp] = 1
                pp_is_890[sp] = 0; pp_has_else[sp] = 0
                pp_else_exec[sp] = 0; pp_has_global[sp] = 0
                pp_in_global[sp] = in_global; pp_if_ln[sp] = FNR
                next
            }
            if (code ~ /^[ \t]*#[ \t]*elif([^A-Za-z0-9_]|$)/) {
                if (sp > 0) {
                    cond = code; sub(/^[ \t]*#[ \t]*elif[ \t]*/, "", cond)
                    pp_cond[sp] = cond; in_pos[sp] = 1
                    pp_has_else[sp] = 1; pp_else_exec[sp] = 1
                }
                next
            }
            if (code ~ /^[ \t]*#[ \t]*else([^A-Za-z0-9_]|$)/) {
                if (sp > 0) {
                    in_pos[sp] = 0
                    pp_has_else[sp] = 1
                }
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

            if (code ~ /(kind::mxf4|kind::mxf8f6f4|cvt\.rn\.f16x2\.e2m1x2)/ && !has_active_blackwell_guard()) {
                bad_reason = "missing defined(__CUDA_ARCH_FAMILY_SPECIFIC__) guard"
                for (k = 1; k <= sp; k++) {
                    if (in_pos[k] && is_bad_arch_guard(pp_cond[k])) {
                        bad_reason = "guarded by __CUDA_ARCH__ >= 1000|1200 without defined(__CUDA_ARCH_FAMILY_SPECIFIC__)"
                        break
                    }
                }
                printf "    %s:%d: [Blackwell PTX %s] %s\n", cur_rel, FNR, bad_reason, trimmed
                fails++
            }

            if (code ~ /(^|[^A-Za-z0-9_])cudaOccupancyMaxActiveBlocksPerMultiprocessor([^A-Za-z0-9_]|$)/) {
                has_occ[cur_rel] = 1
            }
            if (code ~ /(^|[^A-Za-z0-9_])self_rearming_grid_barrier[ \t]*\(/ && !need_occ[cur_rel]) {
                need_occ[cur_rel] = 1
                need_occ_ln[cur_rel] = FNR
                need_occ_sym[cur_rel] = "self_rearming_grid_barrier"
            }
            if (code ~ /(^|[^A-Za-z0-9_])cudaError_t[ \t]+launch_bf_int4_batch_fast[ \t]*\(/) {
                launch_bf_pending = 1
                launch_bf_ln = FNR
            }
            if (launch_bf_pending) {
                if (code ~ /\{/) {
                    if (!need_occ[cur_rel]) {
                        need_occ[cur_rel] = 1
                        need_occ_ln[cur_rel] = launch_bf_ln
                        need_occ_sym[cur_rel] = "launch_bf_int4_batch_fast"
                    }
                    launch_bf_pending = 0
                } else if (code ~ /;/) {
                    launch_bf_pending = 0
                }
            }

            if (brace_depth == 0 && code ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                g_pending = 1
                g_paren = 0
                for (k = 1; k <= sp; k++) {
                    if (in_pos[k] && pp_is_890[k]) pp_has_global[k] = 1
                }
            }
            tmp_g = code
            if (g_pending) {
                o_p = gsub(/\(/, "(", tmp_g)
                c_p = gsub(/\)/, ")", tmp_g)
                g_paren += (o_p - c_p)
                if (g_paren <= 0 && tmp_g ~ /\{/) {
                    in_global = 1
                    g_pending = 0
                } else if (g_paren <= 0 && tmp_g ~ /;/) {
                    g_pending = 0
                }
            }

            o_b = gsub(/\{/, "{", code); c_b = gsub(/\}/, "}", code)
            brace_depth += (o_b - c_b)
            if (brace_depth <= 0) { brace_depth = 0; in_global = 0 }
        }
        END {
            check_file_end()
            if (fails > 0) exit 1
        }
    ' "${files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 26a: CUDA ISA / arch-fallback / occupancy safety violation:" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    }

    return 0
}

check_gate_26b_security_and_parsers() {
    local root="$1"
    local rc=0

    # 26b-1/2: Forbid reset_for_test( calls and is_localhost_name SSRF bypass in live src/server/*.v.
    local srv_dir="${root}/src/server"
    if [[ ! -d "${srv_dir}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${srv_dir}" >&2
        rc=1
    else
        local srv_files=()
        _g26_collect_files "${srv_dir}" srv_files -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v'
        if [[ "${#srv_files[@]}" -eq 0 ]]; then
            echo "  [FAIL] Gate 26b: scanned 0 non-test src/server/*.v files" >&2
            rc=1
        else
            local srv_hits=""
            srv_hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
                FNR == 1 {
                    in_block = 0; in_sq = 0
                    in_dq = 0; rel = FILENAME
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                }
                {
                    raw = $0; sub(/\r$/, "", raw)
                    trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    code = strip_code(raw, 1)
                    if (code ~ /^[ \t]*$/) next
                    if (code ~ /(^|[^A-Za-z0-9_])reset_for_test[ \t]*\(/ &&
                        code !~ /^[ \t]*(pub[ \t]+)?fn[ \t]+(\([^)]*\)[ \t]+)?reset_for_test[ \t]*\(/) {
                        printf "    %s:%d: [forbidden reset_for_test( call in live server route] %s\n", rel, FNR, trimmed
                        fails++
                    }
                    if (code ~ /(^|[^A-Za-z0-9_])is_localhost_name([^A-Za-z0-9_]|$)/) {
                        printf "    %s:%d: [forbidden is_localhost_name loopback SSRF bypass] %s\n", rel, FNR, trimmed
                        fails++
                    }
                }
                END { if (fails > 0) exit 1 }
            ' "${srv_files[@]}" 2>&1)" || {
                echo "  [FAIL] Gate 26b (server auth/SSRF):" >&2
                printf '%s\n' "${srv_hits}" >&2
                rc=1
            }
        fi
    fi

    # 26b-3: Forbid allow_special: true or push_segment(..., true) with ${ interpolation.
    local bpe_chat="${root}/src/tokenizer/bpe_chat.v"
    if [[ ! -f "${bpe_chat}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${bpe_chat}" >&2
        rc=1
    else
        local tok_hits=""
        tok_hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
            FNR == 1 {
                in_block = 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                raw = $0; sub(/\r$/, "", raw)
                trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                code = strip_code(raw, 0)
                if (code ~ /^[ \t]*$/) next
                if (code ~ /allow_special[ \t]*:[ \t]*true/ && code ~ /\$\{/) {
                    printf "    %s:%d: [special-token injection: allow_special: true with interpolation] %s\n", rel, FNR, trimmed
                    fails++
                }
                if (code ~ /push_segment[ \t]*\([^)]*,[ \t]*true[ \t]*\)/ && code ~ /\$\{/) {
                    printf "    %s:%d: [special-token injection: push_segment(..., true) with interpolation] %s\n", rel, FNR, trimmed
                    fails++
                }
            }
            END { if (fails > 0) exit 1 }
        ' "${bpe_chat}" 2>&1)" || {
            echo "  [FAIL] Gate 26b (special-token injection):" >&2
            printf '%s\n' "${tok_hits}" >&2
            rc=1
        }
    fi

    # 26b-4: Require canonical path-inside-root validation around os.join_path(base_dir, shard_rel).
    local st_file="${root}/src/weight_reader/safetensors.v"
    if [[ ! -f "${st_file}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${st_file}" >&2
        rc=1
    else
        local st_hits=""
        st_hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
            function check_fn() {
                if (join_ln > 0 && (fn_body !~ /os\.real_path[ \t]*\(/ || fn_body !~ /\.starts_with[ \t]*\(/ || fn_body !~ /\.\./)) {
                    printf "    %s:%d: [unvalidated os.join_path(base_dir, shard_rel) missing canonical real_path/starts_with/.. check]\n", rel, join_ln
                    fails++
                }
                join_ln = 0
                fn_body = ""
            }
            FNR == 1 {
                in_block = 0; in_sq = 0
                in_dq = 0; depth = 0
                join_ln = 0; fn_body = ""
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                raw = $0; sub(/\r$/, "", raw)
                code = strip_code(raw, 1)
                if (code ~ /^[ \t]*$/) next
                if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) check_fn()
                fn_body = fn_body "\n" code
                if (code ~ /os\.join_path[ \t]*\([ \t]*base_dir[ \t]*,[ \t]*shard_rel[ \t]*\)/) join_ln = FNR
                o = gsub(/\{/, "{", code); c = gsub(/\}/, "}", code)
                depth += (o - c)
                if (depth <= 0) { depth = 0; check_fn() }
            }
            END {
                check_fn()
                if (fails > 0) exit 1
            }
        ' "${st_file}" 2>&1)" || {
            echo "  [FAIL] Gate 26b (shard path traversal):" >&2
            printf '%s\n' "${st_hits}" >&2
            rc=1
        }
    fi

    return "${rc}"
}

check_gate_26c_no_synthetic_fallback_or_stubs() {
    local root="$1"
    local rc=0

    # 26c-1: Forbid dry_run_verify( inside live forward_batch_fn error-fallback path.
    local step_file="${root}/src/scheduler/scheduler_step.v"
    if [[ ! -f "${step_file}" ]]; then
        echo "  [FAIL] Gate 26c: missing ${step_file}" >&2
        rc=1
    else
        local step_hits=""
        step_hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
            FNR == 1 {
                in_block = 0; in_sq = 0
                in_dq = 0; depth = 0
                in_batch_if = 0; batch_if_depth = 0
                in_batch_else = 0; batch_else_depth = 0
                batch_else_ln = 0; batch_else_body = ""
                in_bf_guard = 0; bf_guard_depth = 0
                bf_guard_body = ""; bf_guard_ok = 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                raw = $0; sub(/\r$/, "", raw)
                trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                code = strip_code(raw, 1)
                if (code ~ /^[ \t]*$/) next

                if (code ~ /if[ \t]+batch_outs[ \t]*:=[ \t]*batch_fn[ \t]*\(/) {
                    in_batch_if = 1
                    batch_if_depth = depth
                }
                if (in_batch_if && depth == batch_if_depth + 1 && code ~ /\}[ \t]*else[ \t]*\{/) {
                    in_batch_if = 0
                    in_batch_else = 1
                    batch_else_depth = batch_if_depth
                    batch_else_ln = FNR
                    batch_else_body = ""
                }
                if (in_batch_else) {
                    batch_else_body = batch_else_body "\n" code
                    if (code ~ /dry_run_verify[ \t]*\(/) {
                        printf "    %s:%d: [dry_run_verify( inside forward_batch_fn error-fallback path] %s\n", rel, FNR, trimmed
                        fails++
                    }
                }
                if (code ~ /else[ \t]+if[ \t]+s\.forward_batch_fn[ \t]*!=[ \t]*none[ \t]*\{/) {
                    in_bf_guard = 1
                    bf_guard_depth = depth
                    bf_guard_body = ""
                    bf_guard_ok = 0
                } else if (in_bf_guard) {
                    bf_guard_body = bf_guard_body "\n" code
                }
                if (code ~ /dry_run_verify[ \t]*\(/) {
                    dry_ln[++n_dry] = FNR
                    dry_txt[n_dry] = trimmed
                    dry_prev[n_dry] = prev_code
                    dry_prev2[n_dry] = prev2_code
                    dry_bf_ok[n_dry] = bf_guard_ok
                    bf_guard_ok = 0
                }

                o = gsub(/\{/, "{", code)
                c = gsub(/\}/, "}", code)
                depth += (o - c)
                if (in_batch_else && depth <= batch_else_depth) {
                    if (batch_else_body !~ /batch_faulted[ \t]*=[ \t]*true/) {
                        printf "    %s:%d: [forward_batch_fn error branch does not set batch_faulted = true; live requests can fall through to dry_run_verify()]\n", rel, batch_else_ln
                        fails++
                    }
                    in_batch_else = 0
                }
                if (in_bf_guard && code ~ /\}[ \t]*else[ \t]*\{/) {
                    if (bf_guard_body ~ /(fault_job|continue|return)/) bf_guard_ok = 1
                    in_bf_guard = 0
                } else if (in_bf_guard && depth < bf_guard_depth) {
                    in_bf_guard = 0
                }
                prev2_code = prev_code; prev_code = code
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
        ' "${step_file}" 2>&1)" || {
            echo "  [FAIL] Gate 26c (scheduler dry_run_verify fallback):" >&2
            printf '%s\n' "${step_hits}" >&2
            rc=1
        }
    fi

    # 26c-2: Forbid swallowed step_batch_with_cfg errors in src/scheduler/owner_loop.v.
    local loop_file="${root}/src/scheduler/owner_loop.v"
    if [[ ! -f "${loop_file}" ]]; then
        echo "  [FAIL] Gate 26c: missing ${loop_file}" >&2
        rc=1
    else
        local loop_hits=""
        loop_hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
            FNR == 1 {
                in_block = 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                raw = $0; sub(/\r$/, "", raw)
                trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                code = strip_code(raw, 0)
                if (code ~ /^[ \t]*$/) next
                if (code ~ /step_batch_with_cfg[ \t]*\(.*or[ \t]*\{[ \t]*(\[\][ \t]*StepOutput[ \t]*\{[ \t]*\})?[ \t]*\}/) {
                    printf "    %s:%d: [swallowed step_batch_with_cfg error] %s\n", rel, FNR, trimmed
                    fails++
                }
            }
            END { if (fails > 0) exit 1 }
        ' "${loop_file}" 2>&1)" || {
            echo "  [FAIL] Gate 26c (owner_loop swallowed step error):" >&2
            printf '%s\n' "${loop_hits}" >&2
            rc=1
        }
    fi

    # 26c-3: Forbid placeholder audio/TTS/SHA-256 diffusion stubs in vision_media_ext.v.
    local media_file="${root}/src/multimodal/vision_media_ext.v"
    if [[ ! -f "${media_file}" ]]; then
        echo "  [FAIL] Gate 26c: missing ${media_file}" >&2
        rc=1
    else
        local media_hits=""
        media_hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
            FNR == 1 {
                in_block = 0; depth = 0
                fn_name = ""; rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                raw = $0; sub(/\r$/, "", raw)
                trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                code = strip_code(raw, 0)
                if (code ~ /^[ \t]*$/) next
                if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) {
                    sig = code
                    sub(/^[ \t]*(pub[ \t]+)?fn[ \t]+/, "", sig)
                    sub(/^\([^)]*\)[ \t]*/, "", sig)
                    sub(/\(.*/, "", sig)
                    gsub(/^[ \t]+|[ \t]+$/, "", sig)
                    fn_name = sig
                }
                if (code ~ /\x27\[audio:/) {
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
                o = gsub(/\{/, "{", code); c = gsub(/\}/, "}", code)
                depth += (o - c)
                if (depth <= 0) { depth = 0; fn_name = "" }
            }
            END { if (fails > 0) exit 1 }
        ' "${media_file}" 2>&1)" || {
            echo "  [FAIL] Gate 26c (multimodal media stubs):" >&2
            printf '%s\n' "${media_hits}" >&2
            rc=1
        }
    fi

    return "${rc}"
}

check_gate_26d_perf_and_concurrency() {
    local root="$1"
    local strict_zero="${2:-0}"
    local rc=0

    local cuda_dir="${root}/kernels/cuda"
    local srv_dir="${root}/src/server"
    [[ -d "${cuda_dir}" ]] || { echo "  [FAIL] Gate 26d: missing ${cuda_dir}" >&2; return 1; }
    [[ -d "${srv_dir}" ]] || { echo "  [FAIL] Gate 26d: missing ${srv_dir}" >&2; return 1; }

    local cu_files=()
    _g26_collect_files "${cuda_dir}" cu_files -type f \( -name '*.cu' -o -name '*.cuh' \)
    if [[ "${#cu_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26d: scanned 0 CUDA files under ${cuda_dir}" >&2
        return 1
    fi

    # 26d-1/2: Shrink-only legacy baselines for loop sync & <<<...,1>>> launches.
    local sync_base=""
    local launch_base=""
    if [[ "${strict_zero}" -eq 0 ]]; then
        local sync_entries=(
            "kernels/cuda/diffusion/conv_vae.cu=2"
            "kernels/cuda/diffusion/graph_ops.cu=1"
            "kernels/cuda/kv/qsa_fused_prepare.cu=1"
        )
        local launch_entries=(
            "kernels/cuda/common/es_graph_switch_dma.cu=1"
            "kernels/cuda/ops/ops_fused_norm_lora_gumbel.cu=1"
            "kernels/cuda/gr_mix/gr_mix_fp16_prefill.cu=4"
            "kernels/cuda/gemv/gemv_had128_exl3_unembed.cu=2"
            "kernels/cuda/moe/moe_routing_fused.cu=1"
            "kernels/cuda/gdn/gdn_reap_quant_audit.cu=1"
        )
        sync_base="$(IFS=,; echo "${sync_entries[*]}")"
        launch_base="$(IFS=,; echo "${launch_entries[*]}")"
    fi
    local cuda_hits=""
    cuda_hits="$(awk -v root="${root}" -v sync_spec="${sync_base}" -v lch_spec="${launch_base}" "${_G26_AWK_STRIP}"'
        function load_base(spec, arr,    nb, bi, kv) {
            nb = split(spec, bp, ",")
            for (bi = 1; bi <= nb; bi++) {
                if (bp[bi] == "") continue
                split(bp[bi], kv, "=")
                if (kv[1] != "") arr[kv[1]] = kv[2] + 0
            }
        }
        function is_one_dim(s) {
            gsub(/^[ \t]+|[ \t]+$/, "", s)
            return (s ~ /^(1u?|dim3[ \t]*\([ \t]*1u?([ \t]*,[ \t]*1u?){0,2}[ \t]*\))$/) ? 1 : 0
        }
        function check_launch(cfg, lno, raw_ln,    pd, i, ch, cur, na, args) {
            pd = 0
            cur = ""
            na = 0
            for (i = 1; i <= length(cfg); i++) {
                ch = substr(cfg, i, 1)
                if (ch == "(") { pd++; cur = cur ch }
                else if (ch == ")") { pd--; cur = cur ch }
                else if (ch == "," && pd == 0) { args[++na] = cur; cur = "" }
                else cur = cur ch
            }
            args[++na] = cur
            if (na >= 2 && is_one_dim(args[2])) {
                lcnt[rel]++
                lsamp[rel] = lsamp[rel] sprintf("    %s:%d: %s\n", rel, lno, raw_ln)
            }
        }
        BEGIN {
            load_base(sync_spec, s_allow)
            load_base(lch_spec, l_allow)
        }
        FNR == 1 {
            in_block = 0; depth = 0
            loop_sp = 0; in_l = 0
            lbuf = ""; lln = 0
            lraw = ""
            delete loop_depth; delete loop_line
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
            code = strip_code(raw, 0)
            if (code ~ /^[ \t]*$/) next
            if (code ~ /(^|[^A-Za-z0-9_])(for|while)[ \t]*\(/) {
                loop_sp++
                loop_depth[loop_sp] = depth
                loop_line[loop_sp] = FNR
            }
            if (loop_sp > 0 && code ~ /(^|[^A-Za-z0-9_])cudaStreamSynchronize[ \t]*\(/) {
                scnt[rel]++
                ssamp[rel] = ssamp[rel] sprintf("    %s:%d (loop at line %d): %s\n", rel, FNR, loop_line[loop_sp], trimmed)
            }
            scan = code
            while (length(scan) > 0) {
                if (in_l) {
                    ep = index(scan, ">>>")
                    if (ep > 0) {
                        lbuf = lbuf " " substr(scan, 1, ep - 1)
                        check_launch(lbuf, lln, lraw)
                        in_l = 0
                        lbuf = ""
                        scan = substr(scan, ep + 3)
                    } else {
                        lbuf = lbuf " " scan
                        break
                    }
                } else {
                    sp = index(scan, "<<<")
                    if (sp > 0) {
                        rest = substr(scan, sp + 3)
                        ep = index(rest, ">>>")
                        if (ep > 0) {
                            check_launch(substr(rest, 1, ep - 1), FNR, trimmed)
                            scan = substr(rest, ep + 3)
                        } else {
                            in_l = 1
                            lbuf = rest
                            lln = FNR
                            lraw = trimmed
                            break
                        }
                    } else {
                        break
                    }
                }
            }
            o = gsub(/\{/, "{", code); c = gsub(/\}/, "}", code)
            depth += (o - c)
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
    ' "${cu_files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 26d-1/2 (loop cudaStreamSynchronize / <<<...,1>>> launch):" >&2
        printf '%s\n' "${cuda_hits}" >&2
        rc=1
    }

    # 26d-3 (C.fsync / put_page in run_barrier) & 26d-4 (unbounded spawn in for).
    local srv_files=()
    _g26_collect_files "${srv_dir}" srv_files -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v'
    if [[ "${#srv_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26d: scanned 0 non-test src/server/*.v files" >&2
        return 1
    fi

    local srv_perf_hits=""
    srv_perf_hits="$(awk -v root="${root}" "${_G26_AWK_STRIP}"'
        FNR == 1 {
            in_block = 0; in_sq = 0
            in_dq = 0; in_rb = 0
            rb_pd = 0; rb_st = 0
            depth = 0; for_sp = 0
            fn_ctx = ""
            delete for_depth; delete for_line
            delete for_hdr; delete for_ctx
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0; sub(/\r$/, "", raw)
            trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
            code = strip_code(raw, 2)
            if (code ~ /^[ \t]*$/) next
            if (!in_rb && match(code, /(^|[^A-Za-z0-9_])(run_barrier|run_serialized)[ \t]*\(/)) {
                in_rb = 1
                rb_pd = 0
                rb_st = 0
                sub_c = substr(code, RSTART + RLENGTH - 1)
                for (i = 1; i <= length(sub_c); i++) {
                    ch = substr(sub_c, i, 1)
                    if (ch == "(") { rb_pd++; rb_st = 1 }
                    else if (ch == ")" && rb_st) {
                        rb_pd--
                        if (rb_pd == 0) {
                            if (sub_c ~ /(C\.fsync([^A-Za-z0-9_]|$)|put_page[ \t]*\()/) {
                                printf "    %s:%d: [26d-3 blocking disk I/O in run_barrier/run_serialized] %s\n", rel, FNR, trimmed
                                fails++
                            }
                            in_rb = 0
                            break
                        }
                    }
                }
            } else if (in_rb) {
                if (code ~ /(^|[^A-Za-z0-9_])(C\.fsync([^A-Za-z0-9_]|$)|put_page[ \t]*\()/) {
                    printf "    %s:%d: [26d-3 blocking disk I/O in run_barrier/run_serialized] %s\n", rel, FNR, trimmed
                    fails++
                }
                for (i = 1; i <= length(code); i++) {
                    ch = substr(code, i, 1)
                    if (ch == "(") rb_pd++
                    else if (ch == ")") { rb_pd--; if (rb_pd <= 0) { in_rb = 0; break } }
                }
            }
            if (depth == 0 && code ~ /^[ \t]*(pub[ \t]+)?fn[ \t]+/) fn_ctx = ""
            if (for_sp > 0) for_ctx[for_sp] = for_ctx[for_sp] " " code
            if (code ~ /(^|[^A-Za-z0-9_])for[ \t]+/ || code ~ /(^|[^A-Za-z0-9_])for[ \t]*\{/) {
                for_sp++
                for_depth[for_sp] = depth
                for_line[for_sp] = FNR
                for_hdr[for_sp] = code
                for_ctx[for_sp] = code
            }
            if (for_sp > 0 && code ~ /(^|[^A-Za-z0-9_])spawn[ \t]+/) {
                bounded = (fn_ctx ~ /(batch_cap|max_parallel|max_concurrency|max_workers|conn_sem|worker_sem|sem[ \t]*<-[ \t]*true)/) ? 1 : 0
                for (k = 1; k <= for_sp && !bounded; k++) {
                    if (for_ctx[k] ~ /(batch_cap|max_parallel|max_concurrency|max_workers|conn_sem|worker_sem|sem[ \t]*<-[ \t]*true)/ ||
                        (for_hdr[k] ~ /end_idx/ && fn_ctx ~ /(batch_cap|max_parallel|max_concurrency|max_workers|chunk_size)/)) {
                        bounded = 1
                    }
                }
                if (!bounded) {
                    printf "    %s:%d (for loop at line %d): [26d-4 unbounded spawn] %s\n", rel, FNR, for_line[for_sp], trimmed
                    fails++
                }
            }
            fn_ctx = fn_ctx " " code
            o = gsub(/\{/, "{", code); c = gsub(/\}/, "}", code)
            depth += (o - c)
            while (for_sp > 0 && depth <= for_depth[for_sp]) {
                delete for_depth[for_sp]; delete for_line[for_sp]
                delete for_hdr[for_sp]; delete for_ctx[for_sp]
                for_sp--
            }
            if (depth <= 0) { depth = 0; fn_ctx = "" }
        }
        END { if (fails > 0) exit 1 }
    ' "${srv_files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 26d-3/4 (run_barrier disk I/O / unbounded spawn in loop):" >&2
        printf '%s\n' "${srv_perf_hits}" >&2
        rc=1
    }

    return "${rc}"
}

check_gate_26_solution_hardening() {
    local root="$1"
    local rc=0
    check_gate_26a_cuda_isa_and_safety "${root}" || rc=1
    check_gate_26b_security_and_parsers "${root}" || rc=1
    check_gate_26c_no_synthetic_fallback_or_stubs "${root}" || rc=1
    check_gate_26d_perf_and_concurrency "${root}" || rc=1
    if [[ "${rc}" -eq 0 ]]; then
        echo "  [PASS] Gate 26: Solution hardening (CUDA ISA/occupancy, security/SSRF/injection/traversal, no synthetic fallback/swallowed errors/media stubs, REV-PERF-1..3 perf/concurrency)"
        return 0
    fi
    return 1
}

# shellcheck source=solution_hardening_selftest.sh
source "${_G26_DIR}/solution_hardening_selftest.sh"

# Dual-mode entrypoint: run standalone only when executed directly.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail
    trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

    _g26_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    _g26_repo_root="$(cd "${_g26_script_dir}/../.." && pwd)"
    _g26_self_test=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --self-test)
                _g26_self_test=1
                shift
                ;;
            --repo)
                _g26_repo_root="${2:-}"
                if [[ -z "${_g26_repo_root}" ]]; then
                    echo "FATAL: --repo requires a path" >&2
                    exit 2
                fi
                shift 2
                ;;
            -h|--help)
                echo "Usage: solution_hardening_gates.sh [--repo <path> | --self-test]"
                exit 0
                ;;
            *)
                echo "Unknown argument: $1" >&2
                exit 2
                ;;
        esac
    done

    if [[ "${_g26_self_test}" -eq 1 ]]; then
        run_solution_hardening_self_tests
        exit $?
    fi
    check_gate_26_solution_hardening "${_g26_repo_root}"
fi
