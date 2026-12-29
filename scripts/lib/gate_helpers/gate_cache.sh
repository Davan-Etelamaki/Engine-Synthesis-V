# Scope: Strict content-hashed receipt caching for compliance gates.
# Receipts live in <repo>/.v3cache/gate_receipts/<gate>_<sha256>.ok.
# Any 1-byte edit to the gate script, its helper libraries, or any inspected
# file changes <sha256> and forces full live execution. Failures are never cached.
# Pure Bash + POSIX tools (zero dynamic interpreters, zero SKIP_* bypasses).

set -o pipefail
_GC_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${_GC_LIB_DIR}/../verify_cov/cpu_budget.sh" ]]; then
    # shellcheck source=../verify_cov/cpu_budget.sh
    source "${_GC_LIB_DIR}/../verify_cov/cpu_budget.sh"
fi

# Compute a deterministic SHA-256 digest from:
#   $1 = repo root (all relative paths on stdin are resolved from here)
#   $2 = extra key metadata (gate name, CLI flags, script hashes, etc.)
#   stdin = NUL-delimited list of file paths (relative to repo root or absolute)
# Outputs 64-char hex SHA-256 on stdout. Fails closed on any hash/sort error.
gate_cache_hash_nul_stdin() {
    local repo_root="$1"
    local extra_key="$2"
    local jobs=4
    if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
        jobs="$(esv_max_cpu_jobs)"
    else
        jobs="${ESV_MAX_TOTAL_JOBS:-4}"
    fi
    if [[ ! "${jobs}" =~ ^[0-9]+$ || "${jobs}" -lt 1 ]]; then jobs=4; fi
    if (( jobs > 4 )); then jobs=4; fi
    local file_hashes=""
    local filtered_paths=""
    local -a keep_paths=()
    local _gc_p="" _gc_bn=""
    while IFS= read -r -d '' _gc_p || [[ -n "${_gc_p}" ]]; do
        [[ -n "${_gc_p}" ]] || continue
        _gc_bn="${_gc_p##*/}"
        case "${_gc_bn}" in
            _es_bundle_*_test.v|_es_vcov_bundle_*_test.v|_es_gpu_bundle_*_test.v)
                continue
                ;;
        esac
        keep_paths+=("${_gc_p}")
    done
    if [[ "${#keep_paths[@]}" -gt 0 ]]; then
        file_hashes="$(
            cd "${repo_root}" &&
            printf '%s\0' "${keep_paths[@]}" |
            LC_ALL=C sort -zu |
            xargs -0 -r -P "${jobs}" -n 64 sha256sum |
            LC_ALL=C sort
        )" || return 1
    fi
    local digest=""
    digest="$(
        {
            printf 'KEY:%s\n' "${extra_key}"
            printf '%s\n' "${file_hashes}"
        } | sha256sum
    )" || return 1
    printf '%s\n' "${digest%% *}"
}

# Hash an explicit list of files (existing files only; missing paths recorded as ABSENT:<path>).
#   $1 = repo root
#   $@ = file paths (relative to repo root or absolute)
gate_cache_hash_files() {
    local repo_root="$1"
    shift
    local -a existing=()
    local -a missing=()
    local p full
    for p in "$@"; do
        [[ -n "${p}" ]] || continue
        if [[ "${p}" == /* ]]; then
            full="${p}"
        else
            full="${repo_root}/${p}"
        fi
        if [[ -f "${full}" ]]; then
            existing+=("${p}")
        else
            missing+=("${p}")
        fi
    done
    local h_exist=""
    if [[ "${#existing[@]}" -gt 0 ]]; then
        h_exist="$(
            cd "${repo_root}" &&
            sha256sum "${existing[@]}"
        )" || return 1
    fi
    local digest=""
    digest="$(
        {
            [[ -n "${h_exist}" ]] && printf '%s\n' "${h_exist}"
            if [[ "${#missing[@]}" -gt 0 ]]; then
                printf 'ABSENT:%s\n' "${missing[@]}"
            fi
        } | sha256sum
    )" || return 1
    printf '%s\n' "${digest%% *}"
}

# Resolve the receipt path for (<repo_root>, <gate_key>, <hash>).
gate_cache_receipt_path() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    printf '%s/.v3cache/gate_receipts/%s_%s.ok\n' "${repo_root}" "${gate_key}" "${hash}"
}

# Check for a valid cached PASS receipt. If found, replays cached stdout and returns 0.
# Otherwise returns 1.
gate_cache_try_hit() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    [[ -n "${repo_root}" && -n "${gate_key}" && "${#hash}" -eq 64 ]] || return 1
    local receipt
    receipt="$(gate_cache_receipt_path "${repo_root}" "${gate_key}" "${hash}")"
    [[ -f "${receipt}" && -r "${receipt}" ]] || return 1
    local first_line=""
    IFS= read -r first_line < "${receipt}" || return 1
    [[ "${first_line}" == "# GATE_CACHE_V1 ${hash}" ]] || return 1
    tail -n +2 "${receipt}"
    return 0
}

# Check for a valid cached PASS receipt and copy its payload (lines 2..EOF) to <dest_file>.
gate_cache_try_copy() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    local dest_file="$4"
    [[ -n "${repo_root}" && -n "${gate_key}" && "${#hash}" -eq 64 && -n "${dest_file}" ]] || return 1
    local receipt
    receipt="$(gate_cache_receipt_path "${repo_root}" "${gate_key}" "${hash}")"
    [[ -f "${receipt}" && -r "${receipt}" ]] || return 1
    local first_line=""
    IFS= read -r first_line < "${receipt}" || return 1
    [[ "${first_line}" == "# GATE_CACHE_V1 ${hash}" ]] || return 1
    tail -n +2 "${receipt}" > "${dest_file}" || return 1
    return 0
}

# Atomically store a PASS receipt containing <payload_file> and prune old receipts for <gate_key>.
gate_cache_store() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    local payload_file="$4"
    [[ -n "${repo_root}" && -n "${gate_key}" && "${#hash}" -eq 64 ]] || return 0
    local cache_root="${repo_root}/.v3cache"
    local cache_dir="${cache_root}/gate_receipts"
    mkdir -p "${cache_dir}" 2>/dev/null || return 0
    local cache_tag="${cache_root}/CACHEDIR.TAG"
    if [[ ! -f "${cache_tag}" ]]; then
        local tag_tmp=""
        if tag_tmp="$(mktemp "${cache_tag}.tmp.XXXXXX" 2>/dev/null)"; then
            {
                printf 'Signature: 8a477f597d28d172789f06886806bc55\n'
                printf '# This file is a cache directory tag.\n'
                printf '# It holds regenerable gate receipt cache artifacts.\n'
            } > "${tag_tmp}" 2>/dev/null && mv -Tf "${tag_tmp}" "${cache_tag}" 2>/dev/null || rm -f "${tag_tmp}"
        fi
    fi
    local receipt="${cache_dir}/${gate_key}_${hash}.ok"
    local tmp_file=""
    tmp_file="$(mktemp "${receipt}.tmp.XXXXXX" 2>/dev/null)" || return 0
    {
        printf '# GATE_CACHE_V1 %s\n' "${hash}"
        if [[ -n "${payload_file}" && -f "${payload_file}" ]]; then
            cat "${payload_file}"
        fi
    } > "${tmp_file}" 2>/dev/null || { rm -f "${tmp_file}"; return 0; }
    mv -Tf "${tmp_file}" "${receipt}" 2>/dev/null || { rm -f "${tmp_file}"; return 0; }

    # Prune old receipts for this gate_key (keep newest 16).
    local -a old_receipts=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && old_receipts+=("${f}")
    done < <(ls -1t "${cache_dir}/${gate_key}_"*.ok 2>/dev/null || printf '')
    if [[ "${#old_receipts[@]}" -gt 16 ]]; then
        local idx
        for ((idx = 16; idx < ${#old_receipts[@]}; idx++)); do
            rm -f "${old_receipts[${idx}]}" 2>/dev/null
        done
    fi
    return 0
}

_GC_NORM_OUT=""
_GC_RES_OUT=""
_GC_DIR_OUT=""

# Pure-Bash dirname without subshell forks. Sets _GC_DIR_OUT.
_gc_dirname() {
    local p="$1"
    if [[ "${p}" == */* ]]; then
        _GC_DIR_OUT="${p%/*}"
        [[ -z "${_GC_DIR_OUT}" ]] && _GC_DIR_OUT="/"
    else
        _GC_DIR_OUT="."
    fi
}

# Normalize a repo-relative path (collapsing ./ and foo/.. segments without spawning subshells).
# Sets _GC_NORM_OUT.
_gc_norm_rel_path() {
    local raw="$1"
    raw="${raw#./}"
    local -a parts=() out=()
    local IFS='/'
    read -r -a parts <<< "${raw}"
    local seg
    for seg in "${parts[@]}"; do
        case "${seg}" in
            ''|'.') continue ;;
            '..')
                if (( ${#out[@]} > 0 )); then
                    unset 'out[${#out[@]}-1]'
                    out=("${out[@]}")
                fi
                ;;
            *) out+=("${seg}") ;;
        esac
    done
    local joined=""
    for seg in "${out[@]}"; do
        if [[ -z "${joined}" ]]; then
            joined="${seg}"
        else
            joined="${joined}/${seg}"
        fi
    done
    _GC_NORM_OUT="${joined}"
}

# Resolve a C/V include token against base_dir, kernels/include, kernels/cpu, and repo_root.
# Sets _GC_RES_OUT and returns 0 on hit, 1 on miss.
_gc_resolve_c_include() {
    local repo_root="$1" base_dir="$2" inc="$3"
    local cand norm
    local -a search_dirs=("${base_dir}" "${repo_root}/kernels/include" "${repo_root}/kernels/cpu" "${repo_root}")
    local d
    for d in "${search_dirs[@]}"; do
        cand="${d}/${inc}"
        if [[ -f "${cand}" ]]; then
            norm="${cand#"${repo_root}/"}"
            if [[ "${norm}" != /* ]]; then
                _gc_norm_rel_path "${norm}"
                _GC_RES_OUT="${_GC_NORM_OUT}"
                return 0
            fi
        fi
    done
    _GC_RES_OUT=""
    return 1
}

# Follow transitive #include "..." / repo #include <...> starting from the given
# repo-relative C/H files, emitting all reachable repo-relative paths NUL-delimited.
# Batches awk once per BFS wave (no per-file awk fork).
gate_cache_emit_c_include_closure_nul() {
    local repo_root="$1"
    shift
    local -A c_visited=()
    local -a c_queue=()
    local item norm
    for item in "$@"; do
        [[ -n "${item}" ]] || continue
        _gc_norm_rel_path "${item#"${repo_root}/"}"
        norm="${_GC_NORM_OUT}"
        if [[ -f "${repo_root}/${norm}" && -z "${c_visited[${norm}]+x}" ]]; then
            c_visited["${norm}"]=1
            c_queue+=("${norm}")
        fi
    done
    local wave_start=0 wave_end=0 i cur full cur_dir inc_lines rfile inc resolved
    local -a wave_files=()
    while (( wave_start < ${#c_queue[@]} )); do
        wave_end="${#c_queue[@]}"
        wave_files=()
        for ((i = wave_start; i < wave_end; i++)); do
            cur="${c_queue[${i}]}"
            printf '%s\0' "${cur}"
            wave_files+=("${repo_root}/${cur}")
        done
        wave_start="${wave_end}"
        if (( ${#wave_files[@]} == 0 )); then
            break
        fi
        inc_lines="$(awk '
            /^[[:space:]]*#[[:space:]]*include[[:space:]]*["<][^">]+[">]/ {
                s = $0
                sub(/^[[:space:]]*#[[:space:]]*include[[:space:]]*["<]/, "", s)
                sub(/[">].*$/, "", s)
                print FILENAME "\t" s
            }
        ' "${wave_files[@]}")" || return 1
        while IFS=$'\t' read -r rfile inc; do
            [[ -n "${rfile}" && -n "${inc}" ]] || continue
            _gc_dirname "${rfile}"
            cur_dir="${_GC_DIR_OUT}"
            if _gc_resolve_c_include "${repo_root}" "${cur_dir}" "${inc}"; then
                resolved="${_GC_RES_OUT}"
                if [[ -n "${resolved}" && -z "${c_visited[${resolved}]+x}" ]]; then
                    c_visited["${resolved}"]=1
                    c_queue+=("${resolved}")
                fi
            fi
        done <<< "${inc_lines}"
    done
    return 0
}

# Compute transitive local V module directories under <repo_root>/src/ imported by
# a starting list of V directories/files. Emits NUL-delimited repo-relative paths of
# all *.v files in those packages (plus v.mod and only referenced C/H files) to stdout.
gate_cache_emit_v_pkg_closure_nul() {
    local repo_root="$1"
    shift
    local -A visited=() seed_files=() seed_dirs=()
    local -a queue=()
    local item dir rel
    for item in "$@"; do
        [[ -n "${item}" ]] || continue
        if [[ -d "${repo_root}/${item}" ]]; then
            dir="${item%/}"
            dir="${dir#./}"
            seed_dirs["${dir}"]=1
        else
            rel="${item#./}"
            seed_files["${rel}"]=1
            _gc_dirname "${rel}"
            dir="${_GC_DIR_OUT}"
        fi
        if [[ -d "${repo_root}/${dir}" && -z "${visited[${dir}]+x}" ]]; then
            visited["${dir}"]=1
            queue+=("${dir}")
        fi
    done

    local -a c_seeds=()
    local fallback_kernels_cpu=0 fallback_kernels_inc=0
    local q_idx=0 cur imp_list imp sub
    while [[ "${q_idx}" -lt "${#queue[@]}" ]]; do
        cur="${queue[${q_idx}]}"
        q_idx=$((q_idx + 1))
        local -a vfiles=()
        local vf vrel
        for vf in "${repo_root}/${cur}"/*.v; do
            [[ -f "${vf}" ]] || continue
            if [[ "${vf}" == *_test.v ]]; then
                vrel="${vf#"${repo_root}/"}"
                if [[ -z "${seed_dirs[${cur}]+x}" && -z "${seed_files[${vrel}]+x}" ]]; then
                    continue
                fi
            fi
            vfiles+=("${vf}")
        done
        if [[ "${#vfiles[@]}" -gt 0 ]]; then
            imp_list="$(awk '
                /^[[:space:]]*import[[:space:]]+[a-zA-Z_][a-zA-Z0-9_.]*/ {
                    s = $0
                    sub(/^[[:space:]]*import[[:space:]]+/, "", s)
                    sub(/[[:space:]].*$/, "", s)
                    gsub(/\./, "/", s)
                    print s
                }
            ' "${vfiles[@]}")" || return 1
            while IFS= read -r imp; do
                [[ -n "${imp}" ]] || continue
                sub="src/${imp}"
                if [[ -d "${repo_root}/${sub}" && -z "${visited[${sub}]+x}" ]]; then
                    visited["${sub}"]=1
                    queue+=("${sub}")
                fi
            done <<< "${imp_list}"

            local ref_lines rline rkind rval rdir rresolved gmatch matched_any
            ref_lines="$(awk '
                /^[[:space:]]*#include[[:space:]]*["<][^">]+[">]/ {
                    s = $0
                    sub(/^[[:space:]]*#include[[:space:]]*["<]/, "", s)
                    sub(/[">].*$/, "", s)
                    print "INC\t" FILENAME "\t" s
                }
                /^[[:space:]]*#flag[[:space:]]+/ {
                    s = $0
                    sub(/^[[:space:]]*#flag[[:space:]]+/, "", s)
                    print "FLAG\t" FILENAME "\t" s
                }
            ' "${vfiles[@]}")" || return 1
            while IFS=$'\t' read -r rkind rfile rval; do
                [[ -n "${rkind}" ]] || continue
                _gc_dirname "${rfile}"
                rdir="${_GC_DIR_OUT}"
                if [[ "${rkind}" == "INC" ]]; then
                    rval="${rval//@VMODROOT/${repo_root}}"
                    if [[ "${rval}" == "${repo_root}/"* ]]; then
                        rval="${rval#"${repo_root}/"}"
                        if [[ -f "${repo_root}/${rval}" ]]; then
                            c_seeds+=("${rval}")
                        fi
                    elif _gc_resolve_c_include "${repo_root}" "${rdir}" "${rval}"; then
                        c_seeds+=("${_GC_RES_OUT}")
                    fi
                elif [[ "${rkind}" == "FLAG" ]]; then
                    local tok clean_tok
                    for tok in ${rval}; do
                        case "${tok}" in
                            -I*)
                                clean_tok="${tok#-I}"
                                clean_tok="${clean_tok//@VMODROOT/${repo_root}}"
                                ;;
                            *kernels/*.c|*kernels/*.h|*kernels/*/*.c|*kernels/*/*.h|@VMODROOT/*.c|@VMODROOT/*.h)
                                clean_tok="${tok//@VMODROOT/${repo_root}}"
                                if [[ "${clean_tok}" == *"*"* || "${clean_tok}" == *"?"* ]]; then
                                    matched_any=0
                                    for gmatch in ${clean_tok}; do
                                        if [[ -f "${gmatch}" ]]; then
                                            c_seeds+=("${gmatch#"${repo_root}/"}")
                                            matched_any=1
                                        fi
                                    done
                                    if [[ "${matched_any}" -eq 0 ]]; then
                                        fallback_kernels_cpu=1
                                        fallback_kernels_inc=1
                                    fi
                                elif [[ -f "${clean_tok}" ]]; then
                                    c_seeds+=("${clean_tok#"${repo_root}/"}")
                                elif [[ -f "${repo_root}/${clean_tok}" ]]; then
                                    c_seeds+=("${clean_tok}")
                                else
                                    case "${clean_tok}" in
                                        *kernels/cpu*) fallback_kernels_cpu=1 ;;
                                        *kernels/include*) fallback_kernels_inc=1 ;;
                                    esac
                                fi
                                ;;
                        esac
                    done
                fi
            done <<< "${ref_lines}"
        fi
    done

    [[ -f "${repo_root}/v.mod" ]] && printf 'v.mod\0'
    local has_server=0
    local f
    for dir in "${queue[@]}"; do
        if [[ "${dir}" == "src/server" || "${dir}" == src/server/* ]]; then
            has_server=1
        fi
        for vf in "${repo_root}/${dir}"/*.v "${repo_root}/${dir}"/*.c "${repo_root}/${dir}"/*.h; do
            [[ -f "${vf}" ]] || continue
            vrel="${vf#"${repo_root}/"}"
            if [[ "${vf}" == *_test.v && -z "${seed_dirs[${dir}]+x}" && -z "${seed_files[${vrel}]+x}" ]]; then
                continue
            fi
            printf '%s\0' "${vrel}"
        done
        if [[ -d "${repo_root}/${dir}" ]]; then
            local gc_vec_tmp=""
            gc_vec_tmp="$(mktemp "${TMPDIR:-/tmp}/es_gc_vec.XXXXXX")" || return 1
            if ! find "${repo_root}/${dir}" -mindepth 2 -type f -path '*vectors*' -print0 > "${gc_vec_tmp}"; then
                rm -f "${gc_vec_tmp}"
                return 1
            fi
            while IFS= read -r -d '' f; do
                printf '%s\0' "${f#"${repo_root}/"}"
            done < "${gc_vec_tmp}"
            rm -f "${gc_vec_tmp}"
        fi
    done
    if [[ "${#c_seeds[@]}" -gt 0 ]]; then
        gate_cache_emit_c_include_closure_nul "${repo_root}" "${c_seeds[@]}" || return 1
    fi
    if [[ "${fallback_kernels_cpu}" -eq 1 && -d "${repo_root}/kernels/cpu" ]]; then
        for vf in "${repo_root}/kernels/cpu"/*.c "${repo_root}/kernels/cpu"/*.h; do
            [[ -f "${vf}" ]] && printf '%s\0' "${vf#"${repo_root}/"}"
        done
    fi
    if [[ "${fallback_kernels_inc}" -eq 1 && -d "${repo_root}/kernels/include" ]]; then
        local gc_inc_tmp=""
        gc_inc_tmp="$(mktemp "${TMPDIR:-/tmp}/es_gc_inc.XXXXXX")" || return 1
        if ! find "${repo_root}/kernels/include" -type f -name '*.h' -print0 > "${gc_inc_tmp}"; then
            rm -f "${gc_inc_tmp}"
            return 1
        fi
        while IFS= read -r -d '' f; do
            printf '%s\0' "${f#"${repo_root}/"}"
        done < "${gc_inc_tmp}"
        rm -f "${gc_inc_tmp}"
    fi
    if [[ "${has_server}" -eq 1 ]]; then
        for vf in "${repo_root}/web/admin.html" "${repo_root}/web/admin.js"; do
            [[ -f "${vf}" ]] && printf '%s\0' "${vf#"${repo_root}/"}"
        done
        local web_sub="" gc_web_tmp=""
        for web_sub in partials css js; do
            if [[ -d "${repo_root}/web/admin/${web_sub}" ]]; then
                gc_web_tmp="$(mktemp "${TMPDIR:-/tmp}/es_gc_web.XXXXXX")" || return 1
                if ! find "${repo_root}/web/admin/${web_sub}" -type f -print0 | LC_ALL=C sort -z > "${gc_web_tmp}"; then
                    rm -f "${gc_web_tmp}"
                    return 1
                fi
                while IFS= read -r -d '' f; do
                    printf '%s\0' "${f#"${repo_root}/"}"
                done < "${gc_web_tmp}"
                rm -f "${gc_web_tmp}"
            fi
        done
    fi
    return 0
}

# Emit NUL-delimited canonical file paths for the recursive shell `source`/`.` (and
# literal `bash`/`sh <script>`) dependency closure starting from root script(s).
# Handles literal `for var in w1 w2 ...; do` loops and common directory variables
# (SCRIPT_DIR, REPO_ROOT, GATES_DIR, LIB_DIR, etc.). Fails closed if any dynamic or
# unresolvable `source`/`.` expression is encountered by warning on stderr and emitting
# the full scripts/ tree (never silently dropping a dependency).
gate_cache_emit_sh_source_closure_nul() {
    local repo_root="$1"
    shift
    repo_root="${repo_root%/}"
    local -A sh_visited=()
    local -a sh_queue=()
    local -a out_paths=()
    local fallback_full_scripts=0 fallback_reason=""
    local item norm full

    for item in "$@"; do
        [[ -n "${item}" ]] || continue
        if [[ "${item}" == "${repo_root}/"* ]]; then
            _gc_norm_rel_path "${item#"${repo_root}/"}"
            norm="${_GC_NORM_OUT}"
            full="${repo_root}/${norm}"
        elif [[ "${item}" == /* ]]; then
            norm="${item}"
            full="${item}"
        else
            _gc_norm_rel_path "${item}"
            norm="${_GC_NORM_OUT}"
            full="${repo_root}/${norm}"
        fi
        if [[ -f "${full}" && -z "${sh_visited[${norm}]+x}" ]]; then
            sh_visited["${norm}"]=1
            sh_queue+=("${norm}")
        fi
    done

    local q_idx=0 cur cur_full cur_dir refs rline rkind rval rtarget rfull rnorm
    while (( q_idx < ${#sh_queue[@]} )); do
        cur="${sh_queue[${q_idx}]}"
        q_idx=$((q_idx + 1))
        out_paths+=("${cur}")
        if [[ "${cur}" == /* ]]; then
            cur_full="${cur}"
        else
            cur_full="${repo_root}/${cur}"
        fi
        _gc_dirname "${cur_full}"
        cur_dir="${_GC_DIR_OUT}"

        refs="$(awk -v cur_dir="${cur_dir}" -v repo_root="${repo_root}" '
            function trim(s) {
                sub(/^[[:space:]]+/, "", s)
                sub(/[[:space:]]+$/, "", s)
                return s
            }
            function strip_quotes(s) {
                if (length(s) >= 2) {
                    f = substr(s, 1, 1); l = substr(s, length(s), 1)
                    if ((f == "\"" && l == "\"") || (f == "\x27" && l == "\x27")) {
                        return substr(s, 2, length(s) - 2)
                    }
                }
                return s
            }
            function expand_known(s,    k, v, out, changed, iter) {
                out = strip_quotes(s)
                for (iter = 0; iter < 6; iter++) {
                    changed = 0
                    for (k in vars) {
                        v = vars[k]
                        p1 = "${" k "}"
                        p2 = "$" k
                        if (index(out, p1) > 0) {
                            while ((pos = index(out, p1)) > 0) {
                                out = substr(out, 1, pos - 1) v substr(out, pos + length(p1))
                            }
                            changed = 1
                        }
                        if (match(out, "\\$" k "([^A-Za-z0-9_]|$)")) {
                            while (match(out, "\\$" k "([^A-Za-z0-9_]|$)")) {
                                pre = substr(out, 1, RSTART - 1)
                                tail = substr(out, RSTART + length(k) + 1)
                                out = pre v tail
                            }
                            changed = 1
                        }
                    }
                    if (!changed) break
                }
                return out
            }
            function is_static_path(s) {
                if (s == "" || s == "/dev/null") return 0
                if (index(s, "$") > 0 || index(s, "`") > 0 || index(s, "*") > 0 || index(s, "?") > 0) return 0
                return 1
            }
            function handle_target(kind, raw,    tok, found_loop, lv, n, i, w, cand) {
                tok = strip_quotes(raw)
                if (tok == "" || tok == "/dev/null") return
                found_loop = ""
                for (lv in loop_vars) {
                    if (index(tok, "${" lv "}") > 0 || match(tok, "\\$" lv "([^A-Za-z0-9_]|$)")) {
                        found_loop = lv
                        break
                    }
                }
                if (found_loop != "") {
                    n = split(loop_vars[found_loop], ws, "\034")
                    for (i = 1; i <= n; i++) {
                        w = ws[i]
                        if (w == "") continue
                        cand = tok
                        while ((pos = index(cand, "${" found_loop "}")) > 0) {
                            cand = substr(cand, 1, pos - 1) w substr(cand, pos + length(found_loop) + 3)
                        }
                        while (match(cand, "\\$" found_loop "([^A-Za-z0-9_]|$)")) {
                            cand = substr(cand, 1, RSTART - 1) w substr(cand, RSTART + length(found_loop) + 1)
                        }
                        cand = expand_known(cand)
                        if (is_static_path(cand)) {
                            print kind "\t" cand
                        } else if (kind == "SRC") {
                            print "DYN\t" raw
                        }
                    }
                    return
                }
                cand = expand_known(tok)
                if (is_static_path(cand)) {
                    print kind "\t" cand
                } else if (kind == "SRC") {
                    if (index(cand, "$") > 0 || index(cand, "`") > 0 || index(cand, "*") > 0 || index(cand, "?") > 0) {
                        print "DYN\t" raw
                    }
                }
            }
            function scan_line(line,    s, seg_n, segs, si, seg, nt, toks, ti, cmd, t, arg) {
                s = trim(line)
                if (s == "" || substr(s, 1, 1) == "#") return
                # Handle simple literal `for var in w1 w2 ...; do`.
                if (match(s, /^for[[:space:]]+[A-Za-z_][A-Za-z0-9_]*[[:space:]]+in[[:space:]]+/)) {
                    rest = substr(s, RLENGTH + 1)
                    if (sub(/;[[:space:]]*do([[:space:]].*)?$/, "", rest)) {
                        var_part = s
                        sub(/^for[[:space:]]+/, "", var_part)
                        sub(/[[:space:]]+in[[:space:]].*$/, "", var_part)
                        nw = split(trim(rest), warr, /[[:space:]]+/)
                        ok = (nw > 0)
                        joined = ""
                        for (wi = 1; wi <= nw; wi++) {
                            wt = strip_quotes(warr[wi])
                            if (index(wt, "$") > 0 || index(wt, "`") > 0 || index(wt, "*") > 0 || index(wt, "?") > 0 || index(wt, "(") > 0 || index(wt, ")") > 0) {
                                ok = 0; break
                            }
                            joined = (joined == "" ? wt : joined "\034" wt)
                        }
                        if (ok) {
                            loop_vars[var_part] = joined
                        } else {
                            delete loop_vars[var_part]
                        }
                    }
                    return
                }
                if (match(s, /^unset[[:space:]]+/)) {
                    return
                }
                if (match(s, /^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/)) {
                    eq = index(s, "=")
                    vname = substr(s, 1, eq - 1)
                    vrhs = trim(substr(s, eq + 1))
                    if (index(vrhs, "BASH_SOURCE") > 0 && index(vrhs, "dirname") > 0) {
                        vars[vname] = cur_dir
                        return
                    }
                    unq_rhs = strip_quotes(vrhs)
                    if (match(unq_rhs, /^\$\(cd[[:space:]]+["\x27]?[^"'\'';&)]+["\x27]?[[:space:]]+&&[[:space:]]+pwd\)$/)) {
                        inner = unq_rhs
                        sub(/^\$\(cd[[:space:]]+/, "", inner)
                        sub(/[[:space:]]+&&[[:space:]]+pwd\)$/, "", inner)
                        val = expand_known(inner)
                        if (is_static_path(val)) {
                            vars[vname] = val
                        }
                        return
                    }
                    if (vrhs !~ /[ \t;|&\x28\x29`]/ && vrhs !~ /\$\(/) {
                        val = expand_known(vrhs)
                        if (is_static_path(val)) {
                            vars[vname] = val
                        }
                    }
                }
                # Normalize inline `$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)` to cur_dir before splitting tokens.
                tmp = s
                while ((pos = index(tmp, "$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)") ) > 0) {
                    tmp = substr(tmp, 1, pos - 1) cur_dir substr(tmp, pos + length("$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)"))
                }
                # Check source / . / bash <script> tokens after command boundaries.
                while (match(tmp, /(^|[;&|{(][[:space:]]*|(^|[;&|{[[:space:]])(then|do|else|elif)[[:space:]]+|![[:space:]]+)(source|\.|bash|sh)[[:space:]]+/)) {
                    m_txt = substr(tmp, RSTART, RLENGTH)
                    tmp = substr(tmp, RSTART + RLENGTH)
                    cmd = trim(m_txt)
                    if (match(cmd, /(source|\.|bash|sh)$/)) {
                        cmd = substr(cmd, RSTART, RLENGTH)
                    } else {
                        continue
                    }
                    # Skip bash/sh flags before script path.
                    if (cmd == "bash" || cmd == "sh") {
                        while (match(tmp, /^-[A-Za-z-]+[[:space:]]+/)) {
                            fl = trim(substr(tmp, 1, RLENGTH))
                            tmp = substr(tmp, RLENGTH + 1)
                            if (fl == "-c" || fl == "-n" || fl == "-s") { tmp = ""; break }
                        }
                        if (tmp == "") break
                    }
                    if (match(tmp, /^"[^"]*"/)) {
                        arg = substr(tmp, 1, RLENGTH)
                        tmp = substr(tmp, RLENGTH + 1)
                    } else if (match(tmp, /^\x27[^\x27]*\x27/)) {
                        arg = substr(tmp, 1, RLENGTH)
                        tmp = substr(tmp, RLENGTH + 1)
                    } else if (match(tmp, /^[^ \t;&|<>)]+/)) {
                        arg = substr(tmp, 1, RLENGTH)
                        tmp = substr(tmp, RLENGTH + 1)
                    } else {
                        continue
                    }
                    if (cmd == "source" || cmd == ".") {
                        handle_target("SRC", arg)
                    } else if (arg ~ /\.sh["\x27]?$/) {
                        handle_target("BIN", arg)
                    }
                }
            }
            BEGIN {
                vars["SCRIPT_DIR"] = cur_dir
                vars["REPO_ROOT"] = repo_root
                vars["DEFAULT_REPO_ROOT"] = repo_root
                vars["GATES_DIR"] = repo_root "/scripts/gates"
                vars["LIB_DIR"] = repo_root "/scripts/lib"
                vars["_GC_LIB_DIR"] = repo_root "/scripts/lib"
                in_heredoc = 0
                hd_end = ""
                acc = ""
            }
            {
                raw = $0
                if (in_heredoc) {
                    tline = raw
                    sub(/^[[:space:]]+/, "", tline)
                    if (raw == hd_end || tline == hd_end) {
                        in_heredoc = 0
                        hd_end = ""
                    }
                    next
                }
                if (acc != "") {
                    acc = acc " " trim(raw)
                } else {
                    acc = raw
                }
                if (acc ~ /\\[[:space:]]*$/) {
                    sub(/\\[[:space:]]*$/, "", acc)
                    next
                }
                full_line = acc
                acc = ""
                if (full_line !~ /^[[:space:]]*#/ && match(full_line, /(^|[^<])<<-?[[:space:]]*["\x27]?[A-Za-z_][A-Za-z0-9_]*["\x27]?([[:space:]]|$)/)) {
                    hd_tok = substr(full_line, RSTART, RLENGTH)
                    hd_pre = substr(full_line, 1, RSTART - 1)
                    # Ignore << inside single/double-quoted strings (e.g. regex literals / herestrings).
                    sq_cnt = gsub(/\x27/, "\x27", hd_pre)
                    dq_cnt = gsub(/"/, "\"", hd_pre)
                    if (index(hd_tok, "<<<") == 0 && (sq_cnt % 2) == 0 && (dq_cnt % 2) == 0) {
                        sub(/^[^<]*<<-?[[:space:]]*/, "", hd_tok)
                        hd_end = strip_quotes(trim(hd_tok))
                        if (hd_end != "") in_heredoc = 1
                    }
                }
                scan_line(full_line)
            }
            END {
                if (acc != "") scan_line(acc)
            }
        ' "${cur_full}")" || {
            fallback_full_scripts=1
            fallback_reason="awk parse failed on ${cur}"
            break
        }

        while IFS=$'\t' read -r rkind rval; do
            [[ -n "${rkind}" ]] || continue
            if [[ "${rkind}" == "DYN" ]]; then
                fallback_full_scripts=1
                fallback_reason="unresolvable dynamic source in ${cur}: ${rval}"
                break
            fi
            if [[ "${rval}" == /* ]]; then
                rtarget="${rval}"
            elif [[ -f "${cur_dir}/${rval}" ]]; then
                rtarget="${cur_dir}/${rval}"
            else
                rtarget="${repo_root}/${rval}"
            fi
            if [[ "${rtarget}" == "${repo_root}/"* ]]; then
                _gc_norm_rel_path "${rtarget#"${repo_root}/"}"
                rnorm="${_GC_NORM_OUT}"
                rfull="${repo_root}/${rnorm}"
            else
                rnorm="${rtarget}"
                rfull="${rtarget}"
            fi
            if [[ -f "${rfull}" && -z "${sh_visited[${rnorm}]+x}" ]]; then
                sh_visited["${rnorm}"]=1
                sh_queue+=("${rnorm}")
            fi
        done <<< "${refs}"
        if [[ "${fallback_full_scripts}" -eq 1 ]]; then
            break
        fi
    done

    if [[ "${fallback_full_scripts}" -eq 1 ]]; then
        echo "[gate_cache] WARN: ${fallback_reason}; falling back to full scripts/ tree" >&2
        if [[ -d "${repo_root}/scripts" ]]; then
            (
                cd "${repo_root}" &&
                find scripts -type f \( -name '*.sh' -o -name '*.v' -o -name '*.txt' -o -name '*.json' \) -print0
            ) | LC_ALL=C sort -zu
        fi
        return 0
    fi
    if [[ "${#out_paths[@]}" -gt 0 ]]; then
        printf '%s\0' "${out_paths[@]}" | LC_ALL=C sort -zu
    fi
    return 0
}

# Emit a conservative API-signature SHA-256 for a V file from .v3cache/solution_graph.json
# when the cached entry matches the file's live content SHA-256 (early cutoff).
# Falls back to full live content SHA-256 whenever missing, stale, or invalid.
gate_cache_emit_api_sig_hash() {
    local repo_root="$1"
    local rel_path="$2"
    local abs_path="${repo_root}/${rel_path}"
    [[ -f "${abs_path}" ]] || return 1
    local live_sha=""
    live_sha="$(sha256sum "${abs_path}")" || return 1
    live_sha="${live_sha%% *}"
    [[ "${live_sha}" =~ ^[0-9a-f]{64}$ ]] || return 1
    local graph_path="${repo_root}/.v3cache/solution_graph.json"
    if [[ "${rel_path}" == *.v && -f "${graph_path}" ]] && command -v jq >/dev/null 2>&1; then
        local cached_pair="" cached_sha="" api_sig="" jq_rc=0
        set +e
        cached_pair="$(jq -r --arg p "${rel_path}" '
            (.files[$p] // empty) |
            if (type == "object" and .parse_ok == true and (.sha256 | type == "string") and (.api_sig_sha256 | type == "string"))
            then "\(.sha256) \(.api_sig_sha256)"
            else "" end
        ' "${graph_path}" 2>/dev/null)"
        jq_rc=$?
        set -e
        if [[ "${jq_rc}" -eq 0 && -n "${cached_pair}" ]]; then
            read -r cached_sha api_sig <<< "${cached_pair}"
            if [[ "${cached_sha}" == "${live_sha}" && "${api_sig}" =~ ^[0-9a-f]{64}$ ]]; then
                printf 'api:%s\n' "${api_sig}"
                return 0
            fi
        fi
    fi
    printf 'raw:%s\n' "${live_sha}"
    return 0
}
