# mutation_baseline.sh — Worker sandbox, mutant application, classification,
# CUDA block/preload detection, and unmutated baseline suite execution for
# mutation_campaign.sh. Pure bash + POSIX awk (zero dynamic interpreters).
set -o pipefail

# Build a clean worker sandbox sharing read-only repo artifacts and copying only
# the target package directory (so V never resolves realpath symlinks back to
# the unmutated snapshot directory when compiling sibling test/source files).
setup_worker_sandbox() {
    local snap_root="$1"
    local worker_dir="$2"
    local rel_file="$3"
    local rel_dir
    rel_dir="$(dirname "${rel_file}")"

    rm -rf "${worker_dir}/src"
    mkdir -p "${worker_dir}/src"

    local entry name
    for entry in "${snap_root}/repo/"*; do
        [[ -e "${entry}" || -L "${entry}" ]] || continue
        name="$(basename "${entry}")"
        if [[ "${name}" == "src" ]]; then
            continue
        fi
        ln -sfn "${entry}" "${worker_dir}/${name}"
    done

    local src_entry src_name
    local pkg_name="${rel_dir#src/}"
    if [[ "${rel_dir}" == "src" ]]; then
        cp -a "${snap_root}/repo/src/." "${worker_dir}/src/"
    else
        local parent_rel="src"
        local remaining="${pkg_name}"
        local seg
        while [[ -n "${remaining}" ]]; do
            if [[ "${remaining}" == */* ]]; then
                seg="${remaining%%/*}"
                remaining="${remaining#*/}"
            else
                seg="${remaining}"
                remaining=""
            fi
            for src_entry in "${snap_root}/repo/${parent_rel}/"*; do
                [[ -e "${src_entry}" || -L "${src_entry}" ]] || continue
                src_name="$(basename "${src_entry}")"
                if [[ "${src_name}" == "${seg}" ]]; then
                    continue
                fi
                mkdir -p "${worker_dir}/${parent_rel}"
                ln -sfn "${src_entry}" "${worker_dir}/${parent_rel}/${src_name}"
            done
            parent_rel="${parent_rel}/${seg}"
        done
        mkdir -p "$(dirname "${worker_dir}/${rel_dir}")"
        cp -a "${snap_root}/repo/${rel_dir}" "${worker_dir}/${rel_dir}"
    fi
}

# Apply a single mutation (replace 1st occurrence outside strings/comments on line L).
apply_mutant_to_file() {
    local src_file="$1"
    local dst_file="$2"
    local target_line="$3"
    local kind="$4"
    local before_tok="$5"
    local after_tok="$6"

    LC_ALL=C awk -v tline="${target_line}" -v kind="${kind}" -v btok="${before_tok}" -v atok="${after_tok}" '
        function replace_outside_strings(line, needle, repl,    out, n, i, ch, nxt, in_sq, in_dq, done, nlen) {
            out = ""
            n = length(line)
            nlen = length(needle)
            in_sq = 0
            in_dq = 0
            done = 0
            i = 1
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (!in_sq && !in_dq && ch == "/" && nxt == "/") {
                    out = out substr(line, i)
                    break
                }
                if (!in_sq && ch == "\\") {
                    if (in_dq && i < n) {
                        out = out ch nxt
                        i += 2
                        continue
                    }
                }
                if (!in_dq && ch == "'"'"'") {
                    in_sq = !in_sq
                    out = out ch
                    i++
                    continue
                }
                if (!in_sq && ch == "\"") {
                    in_dq = !in_dq
                    out = out ch
                    i++
                    continue
                }
                if (!in_sq && !in_dq && !done && nlen > 0 && substr(line, i, nlen) == needle) {
                    out = out repl
                    i += nlen
                    done = 1
                    continue
                }
                out = out ch
                i++
            }
            return out
        }
        NR == tline {
            print replace_outside_strings($0, btok, atok)
            next
        }
        { print }
    ' "${src_file}" > "${dst_file}"
}

# Check if a compiler/test log looks like a V compile error rather than a test failure.
classify_result() {
    local rc="$1"
    local log_file="$2"
    if [[ "${rc}" -eq 124 || "${rc}" -eq 137 ]]; then
        printf 'TIMEOUT'
        return 0
    fi
    if [[ "${rc}" -eq 0 ]]; then
        printf 'SURVIVED'
        return 0
    fi
    if LC_ALL=C grep -Eq '(^|[^a-zA-Z])error: |builder error:|compilation failed|cannot compile|failed to compile|expected .* but got|undefined ident|cannot assign|mismatched types|cannot use .* as|unknown method or field|unused variable' "${log_file}" 2>/dev/null; then
        if ! LC_ALL=C grep -Eq 'FAIL[[:space:]]+\[|left value:|right value:|assert[[:space:]]' "${log_file}" 2>/dev/null; then
            printf 'COMPILE_ERR'
            return 0
        fi
    fi
    printf 'KILLED'
}

# Detect whether target_line lies inside a `$if cuda ? { ... }` block.
is_line_in_cuda_if_block() {
    local src_file="$1"
    local target_line="$2"
    LC_ALL=C awk -v tline="${target_line}" '
        function strip_line(raw, state,    n, i, ch, nxt, out, in_sq, in_dq, in_bc) {
            n = length(raw)
            out = ""
            in_sq = 0
            in_dq = 0
            in_bc = state[1]
            i = 1
            while (i <= n) {
                ch = substr(raw, i, 1)
                nxt = (i < n) ? substr(raw, i + 1, 1) : ""
                if (in_bc) {
                    if (ch == "*" && nxt == "/") { in_bc = 0; i += 2; continue }
                    i++
                    continue
                }
                if (!in_sq && !in_dq && ch == "/" && nxt == "/") break
                if (!in_sq && !in_dq && ch == "/" && nxt == "*") { in_bc = 1; i += 2; continue }
                if (in_dq && ch == "\\" && i < n) { i += 2; continue }
                if (!in_dq && ch == "'"'"'") { in_sq = !in_sq; i++; continue }
                if (!in_sq && ch == "\"") { in_dq = !in_dq; i++; continue }
                if (!in_sq && !in_dq) out = out ch
                i++
            }
            state[1] = in_bc
            return out
        }
        BEGIN { depth = 0; st[1] = 0; cuda_sp = 0; found = 0 }
        {
            clean = strip_line($0, st)
            if (NR == tline && cuda_sp > 0) {
                found = 1
                exit 0
            }
            if (clean ~ /\$if[ \t]+cuda([ \t]+\?)?[ \t]*\{/) {
                cuda_stack[++cuda_sp] = depth + 1
            }
            n = length(clean)
            for (i = 1; i <= n; i++) {
                c = substr(clean, i, 1)
                if (c == "{") {
                    depth++
                } else if (c == "}") {
                    if (cuda_sp > 0 && depth == cuda_stack[cuda_sp]) {
                        cuda_sp--
                    }
                    if (depth > 0) depth--
                }
            }
        }
        END { exit (found ? 0 : 1) }
    ' "${src_file}"
}

# Detect host CUDA library matching local GPU compute_cap before wildcard fallback.
detect_cuda_preload() {
    local repo_dir="$1"
    local host_cc=""
    local host_arch=""
    local cand=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        host_cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]')" || host_cc=""
        if [[ "${host_cc}" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
            host_arch="sm_${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
            if [[ -f "${repo_dir}/build/lib/${host_arch}/libes_kernels.so" ]]; then
                printf '%s\n' "${repo_dir}/build/lib/${host_arch}/libes_kernels.so"
                return 0
            fi
        fi
    fi
    for cand in "${repo_dir}/build/lib/"*/libes_kernels.so; do
        if [[ -f "${cand}" ]]; then
            printf '%s\n' "${cand}"
            return 0
        fi
    done
    return 0
}

# Run each unique baseline suite once on the unmutated snapshot before executing mutants.
run_baseline_suites() {
    local snap_root="$1"
    local sel_tsv="$2"
    local v_bin="$3"
    local timeout_sec="$4"
    local base_vtmp="${snap_root}/.base_vtmp"
    local base_vcache="${snap_root}/.shared_vcache"
    mkdir -p "${base_vtmp}" "${base_vcache}"
    local cuda_preload=""
    cuda_preload="$(detect_cuda_preload "${snap_root}/repo")"
    local -A seen_suite=()
    local mid rel_file line_num kind btok atok slabel sargs tok fdir stem gfile already
    local -a test_targets=()
    while IFS=$'\t' read -r mid rel_file line_num kind btok atok slabel sargs; do
        [[ -n "${sargs}" ]] || continue
        test_targets=()
        for tok in ${sargs}; do
            test_targets+=("${tok}")
        done
        local use_cuda=0
        local in_cuda=0
        if is_line_in_cuda_if_block "${snap_root}/repo/${rel_file}" "${line_num}"; then
            in_cuda=1
            use_cuda=1
        fi
        for tok in "${test_targets[@]}"; do
            case "${tok}" in
                *_gpu_test.v|*_gpu_integration_test.v) use_cuda=1 ;;
            esac
        done
        if [[ "${in_cuda}" -eq 1 ]]; then
            fdir="$(dirname "${rel_file}")"
            stem="$(basename "${rel_file}" .v)"
            while IFS= read -r gfile; do
                [[ -n "${gfile}" ]] || continue
                already=0
                for tok in "${test_targets[@]}"; do
                    if [[ "${tok}" == "${gfile}" ]]; then
                        already=1
                        break
                    fi
                done
                if [[ "${already}" -eq 0 ]]; then
                    test_targets+=("${gfile}")
                fi
            done < <(
                cd "${snap_root}/repo"
                find "${fdir}" -maxdepth 1 -type f \
                    \( -name "${stem}_gpu_test.v" -o -name "${stem}_*_gpu_test.v" -o -name "${stem}_gpu_integration_test.v" \) \
                    | LC_ALL=C sort
            )
        fi
        local skey="${use_cuda}:${test_targets[*]}"
        [[ -n "${seen_suite[${skey}]:-}" ]] && continue
        seen_suite["${skey}"]=1
        local -a v_flags=(-cc tcc -enable-globals)
        if [[ "${use_cuda}" -eq 1 ]]; then
            v_flags=(-cc tcc -d cuda -enable-globals)
        fi
        local blog="${snap_root}/baseline_${mid}.log"
        local brc=0
        (
            cd "${snap_root}/repo"
            if [[ "${use_cuda}" -eq 1 && -n "${cuda_preload}" ]]; then
                local libd
                libd="$(dirname "${cuda_preload}")"
                LD_LIBRARY_PATH="${libd}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
                    LD_PRELOAD="${cuda_preload}${LD_PRELOAD:+:${LD_PRELOAD}}" \
                    VTMP="${base_vtmp}" V3CACHE="${base_vcache}" timeout -k 2 "${timeout_sec}" \
                    "${v_bin}" "${v_flags[@]}" -path "src:tools:@vlib:@vmodules" test -timeout "${timeout_sec}" "${test_targets[@]}"
            else
                VTMP="${base_vtmp}" V3CACHE="${base_vcache}" timeout -k 2 "${timeout_sec}" \
                    "${v_bin}" "${v_flags[@]}" -path "src:tools:@vlib:@vmodules" test -timeout "${timeout_sec}" "${test_targets[@]}"
            fi
        ) > "${blog}" 2>&1 || brc=$?
        if [[ "${brc}" -ne 0 ]]; then
            echo "FAIL [mutation_campaign] baseline suite failed before mutation (rc=${brc}, suite=${slabel}): ${test_targets[*]}" >&2
            if [[ -s "${blog}" ]]; then
                tail -n 20 "${blog}" >&2
            fi
            return 1
        fi
    done < "${sel_tsv}"
    return 0
}
