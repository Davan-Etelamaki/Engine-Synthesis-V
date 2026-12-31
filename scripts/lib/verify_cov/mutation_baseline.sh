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

# Resolve canonical baseline suite target list and CUDA mode for a mutant row.
# Prints: "<use_cuda>\t<space-separated test_targets>".
resolve_baseline_suite_plan() {
    local repo_dir="$1"
    local rel_file="$2"
    local line_num="$3"
    local sargs="$4"
    local tok fdir stem gfile already
    local -a test_targets=()
    for tok in ${sargs}; do
        test_targets+=("${tok}")
    done
    local use_cuda=0
    local in_cuda=0
    if is_line_in_cuda_if_block "${repo_dir}/${rel_file}" "${line_num}"; then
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
            cd "${repo_dir}"
            find "${fdir}" -maxdepth 1 -type f \
                \( -name "${stem}_gpu_test.v" -o -name "${stem}_*_gpu_test.v" -o -name "${stem}_gpu_integration_test.v" \) \
                | LC_ALL=C sort
        )
    fi
    printf '%s\t%s\n' "${use_cuda}" "${test_targets[*]}"
}

# Run each unique baseline suite once on the unmutated snapshot before executing mutants.
# Optional 5th arg seen_file persists canonical "<use_cuda>:<targets>" keys across waves.
run_baseline_suites() {
    local snap_root="$1"
    local sel_tsv="$2"
    local v_bin="$3"
    local timeout_sec="$4"
    local seen_file="${5:-}"
    local base_vtmp="${snap_root}/.base_vtmp"
    local base_vcache="${snap_root}/.shared_vcache"
    mkdir -p "${base_vtmp}" "${base_vcache}"
    if [[ -n "${seen_file}" ]]; then
        touch "${seen_file}"
    fi
    local cuda_preload=""
    cuda_preload="$(detect_cuda_preload "${snap_root}/repo")"
    local -A seen_suite=()
    local mid rel_file line_num kind btok atok slabel sargs plan_line use_cuda plan_targets tok
    local -a test_targets=()
    while IFS=$'\t' read -r mid rel_file line_num kind btok atok slabel sargs; do
        [[ -n "${sargs}" ]] || continue
        plan_line="$(resolve_baseline_suite_plan "${snap_root}/repo" "${rel_file}" "${line_num}" "${sargs}")"
        IFS=$'\t' read -r use_cuda plan_targets <<< "${plan_line}"
        test_targets=()
        for tok in ${plan_targets}; do
            test_targets+=("${tok}")
        done
        local skey="${use_cuda}:${test_targets[*]}"
        [[ -n "${seen_suite[${skey}]:-}" ]] && continue
        if [[ -n "${seen_file}" ]]; then
            local g_rc=0
            grep -Fqx -- "${skey}" "${seen_file}" || g_rc=$?
            if [[ "${g_rc}" -eq 0 ]]; then
                seen_suite["${skey}"]=1
                continue
            elif [[ "${g_rc}" -ge 2 ]]; then
                echo "FAIL [mutation_campaign] baseline seen-file grep failed (rc=${g_rc}): ${seen_file}" >&2
                return 1
            fi
        fi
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
        if [[ -n "${seen_file}" ]]; then
            printf '%s\n' "${skey}" >> "${seen_file}"
        fi
    done < "${sel_tsv}"
    return 0
}

# Self-test for prefer_diff_mutants and prefer_diff_target_sha covering positive filtering,
# clean/comment/delete-only/non-git/no-HEAD fallbacks, space-containing filenames,
# header-like content lines, target-sha HEAD-move sensitivity, temp cleanup, and git rc>=2.
run_prefer_diff_selftest() {
    local st_dir="${1:-}"
    local own_tmp=0
    if [[ -z "${st_dir}" ]]; then
        st_dir="$(mktemp -d "${TMPDIR:-/tmp}/esv_pdiff_st.XXXXXX")"
        own_tmp=1
    else
        mkdir -p "${st_dir}"
    fi
    (
        set -euo pipefail
        if [[ "${own_tmp}" -eq 1 ]]; then
            trap 'rm -rf "${st_dir}"' EXIT
        fi
        local leak_tmp="${st_dir}/tmpleak"
        mkdir -p "${leak_tmp}"
        export TMPDIR="${leak_tmp}"

        local repo="${st_dir}/repo"
        mkdir -p "${repo}/src/pdiff"
        cat > "${repo}/src/pdiff/a.v" <<'EOF'
module pdiff
pub fn calc(x int) int {
	if x > 0 { return 1 }
	return 0
}
pub fn tail(y int) bool {
	// pad
	return y < 10
}
EOF
        git -C "${repo}" init -q
        git -C "${repo}" config user.email "selftest@example.invalid"
        git -C "${repo}" config user.name "selftest"
        git -C "${repo}" add src/pdiff/a.v
        git -C "${repo}" commit -q -m "baseline"

        local base_tsv="${st_dir}/base.tsv"
        local out_tsv="${st_dir}/out.tsv"
        discover_mutants "${repo}" "src/pdiff/a.v" > "${base_tsv}"
        if ! awk -F '\t' '$2 == 3 { l3 = 1 } $2 == 8 { l8 = 1 } END { exit !(l3 && l8) }' "${base_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: baseline missing expected L3/L8 mutants" >&2
            cat "${base_tsv}" >&2
            exit 1
        fi
        local base_cnt
        base_cnt="$(wc -l < "${base_tsv}" | tr -d ' ')"

        # 0. Non-git directory and no-HEAD repo fallbacks preserve all discovered mutants.
        local nongit="${st_dir}/nongit" nohead="${st_dir}/nohead"
        mkdir -p "${nongit}/src/pdiff" "${nohead}/src/pdiff"
        cp -f "${repo}/src/pdiff/a.v" "${nongit}/src/pdiff/a.v"
        cp -f "${repo}/src/pdiff/a.v" "${nohead}/src/pdiff/a.v"
        git -C "${nohead}" init -q
        prefer_diff_mutants "${nongit}" "${base_tsv}" "${out_tsv}"
        if ! cmp -s "${base_tsv}" "${out_tsv}" || [[ "$(prefer_diff_target_sha "${nongit}" "src/pdiff/a.v")" != "NOHEAD" ]]; then
            echo "SELF-TEST FAIL [prefer_diff]: non-git fallback failed" >&2
            exit 1
        fi
        prefer_diff_mutants "${nohead}" "${base_tsv}" "${out_tsv}"
        if ! cmp -s "${base_tsv}" "${out_tsv}" || [[ "$(prefer_diff_target_sha "${nohead}" "src/pdiff/a.v")" != "NOHEAD" ]]; then
            echo "SELF-TEST FAIL [prefer_diff]: no-HEAD fallback failed" >&2
            exit 1
        fi

        # 1. Clean tree fallback preserves all discovered mutants (both L3 and L8).
        prefer_diff_mutants "${repo}" "${base_tsv}" "${out_tsv}"
        if ! cmp -s "${base_tsv}" "${out_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: clean tree did not preserve all mutants" >&2
            exit 1
        fi

        # 2. Positive: modify L8 only -> output contains ONLY L8 mutant(s) (zero L3 rows).
        sed -i 's/y < 10/y < 20/' "${repo}/src/pdiff/a.v"
        discover_mutants "${repo}" "src/pdiff/a.v" > "${st_dir}/l8.tsv"
        prefer_diff_mutants "${repo}" "${st_dir}/l8.tsv" "${out_tsv}"
        if [[ ! -s "${out_tsv}" ]] || ! awk -F '\t' '$2 != 8 { bad = 1 } END { exit bad + 0 }' "${out_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: L8-only diff leaked non-L8 mutant(s)" >&2
            cat "${out_tsv}" >&2
            exit 1
        fi

        # 3. Sabotage: column-2 guard must catch L3 leaking into L8-only output.
        if awk -F '\t' '$2 != 8 { bad = 1 } END { exit bad + 0 }' "${base_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: column-2 leak check failed to catch L3 row" >&2
            exit 1
        fi

        # 4. Comment-only diff fallback preserves all discovered mutants.
        git -C "${repo}" checkout -q -- src/pdiff/a.v
        printf '// comment only\n' >> "${repo}/src/pdiff/a.v"
        discover_mutants "${repo}" "src/pdiff/a.v" > "${st_dir}/cmt.tsv"
        prefer_diff_mutants "${repo}" "${st_dir}/cmt.tsv" "${out_tsv}"
        if [[ "$(wc -l < "${out_tsv}" | tr -d ' ')" -ne "${base_cnt}" ]] || ! cmp -s "${st_dir}/cmt.tsv" "${out_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: comment-only diff did not preserve all mutants" >&2
            exit 1
        fi

        # 5. Deletion-only hunk (count=0, e.g. @@ -4 +3,0 @@) paired with a.v:8 edit must emit ONLY a.v:8.
        git -C "${repo}" checkout -q -- src/pdiff/a.v
        cat > "${repo}/src/pdiff/del.v" <<'EOF'
module pdiff
pub fn del_probe(a int, b int) bool {
	x := a == 1
	y := b == 2
	return x && y
}
EOF
        git -C "${repo}" add src/pdiff/del.v
        git -C "${repo}" commit -q -m "add del probe"
        sed -i '4d' "${repo}/src/pdiff/del.v"
        sed -i 's/y < 10/y < 20/' "${repo}/src/pdiff/a.v"
        discover_mutants "${repo}" "src/pdiff/a.v" "src/pdiff/del.v" > "${st_dir}/del.tsv"
        prefer_diff_mutants "${repo}" "${st_dir}/del.tsv" "${out_tsv}"
        if [[ ! -s "${out_tsv}" ]] || ! awk -F '\t' '$1 != "src/pdiff/a.v" || $2 != 8 { bad = 1 } END { exit bad + 0 }' "${out_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: count=0 deletion hunk leaked non-a.v:8 mutant(s)" >&2
            cat "${out_tsv}" >&2
            exit 1
        fi
        git -C "${repo}" checkout -q -- src/pdiff/a.v src/pdiff/del.v

        # 6. Sabotage: added literal `++ b/src/pdiff/a.v` (diff line `+++ b/src/pdiff/a.v`) must not hijack cur_file.
        cat > "${repo}/src/pdiff/hdr.v" <<'EOF'
module pdiff
pub fn hdr_probe(x int) bool {
	_ = '
placeholder
'
	// spacer
	// pad
	return x > 1
}
EOF
        git -C "${repo}" add src/pdiff/hdr.v
        git -C "${repo}" commit -q -m "add hdr probe"
        sed -i 's/^placeholder$/++ b\/src\/pdiff\/a.v/; s/x > 1/x > 2/' "${repo}/src/pdiff/hdr.v"
        discover_mutants "${repo}" "src/pdiff/a.v" "src/pdiff/hdr.v" > "${st_dir}/hdr_all.tsv"
        prefer_diff_mutants "${repo}" "${st_dir}/hdr_all.tsv" "${out_tsv}"
        if [[ ! -s "${out_tsv}" ]] || ! awk -F '\t' '$1 != "src/pdiff/hdr.v" || $2 != 8 { bad = 1 } END { exit bad + 0 }' "${out_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: diff header-like content line corrupted cur_file" >&2
            cat "${out_tsv}" >&2
            exit 1
        fi
        git -C "${repo}" checkout -q -- src/pdiff/hdr.v

        # 7. Space-containing filename filtered cleanly alongside another file.
        cat > "${repo}/src/pdiff/with space.v" <<'EOF'
module pdiff
pub fn sp_probe(z int) int {
	if z > 0 { return 1 }
	return 0
}
EOF
        git -C "${repo}" add "src/pdiff/with space.v"
        git -C "${repo}" commit -q -m "add space probe"
        sed -i 's/z > 0/z > 5/' "${repo}/src/pdiff/with space.v"
        discover_mutants "${repo}" "src/pdiff/a.v" "src/pdiff/with space.v" > "${st_dir}/sp_all.tsv"
        prefer_diff_mutants "${repo}" "${st_dir}/sp_all.tsv" "${out_tsv}"
        if [[ ! -s "${out_tsv}" ]] || ! awk -F '\t' '$1 != "src/pdiff/with space.v" || $2 != 3 { bad = 1 } END { exit bad + 0 }' "${out_tsv}"; then
            echo "SELF-TEST FAIL [prefer_diff]: space-containing filename filtering failed" >&2
            cat "${out_tsv}" >&2
            exit 1
        fi
        git -C "${repo}" checkout -q -- "src/pdiff/with space.v"

        # 8. Target diff SHA changes when HEAD moves while working-tree file bytes stay identical.
        sed -i 's/y < 10/y < 20/' "${repo}/src/pdiff/a.v"
        local sha1 sha2 sha3
        sha1="$(prefer_diff_target_sha "${repo}" "src/pdiff/a.v")"
        git -C "${repo}" add src/pdiff/a.v
        git -C "${repo}" commit -q -m "advance HEAD"
        sha2="$(prefer_diff_target_sha "${repo}" "src/pdiff/a.v")"
        git -C "${repo}" reset -q --soft HEAD~1
        sha3="$(prefer_diff_target_sha "${repo}" "src/pdiff/a.v")"
        if [[ ! "${sha1}" =~ ^[0-9a-f]{64}$ || ! "${sha2}" =~ ^[0-9a-f]{64}$ || "${sha1}" == "${sha2}" || "${sha1}" != "${sha3}" ]]; then
            echo "SELF-TEST FAIL [prefer_diff]: target sha HEAD-move sensitivity failed (sha1=${sha1} sha2=${sha2} sha3=${sha3})" >&2
            exit 1
        fi

        # 9. Sabotage: git diff rc=2 must fail closed for both helpers and leak zero temp files.
        local real_git mock_git git_err_rc=0 git_err_out=""
        real_git="$(command -v git)"
        mock_git="${st_dir}/mock_git"
        mkdir -p "${mock_git}"
        cat > "${mock_git}/git" <<MOCK
#!/usr/bin/env bash
for a in "\$@"; do
    if [[ "\${a}" == "diff" ]]; then
        echo "simulated git diff failure" >&2
        exit 2
    fi
done
exec "${real_git}" "\$@"
MOCK
        chmod +x "${mock_git}/git"
        PATH="${mock_git}:${PATH}" prefer_diff_mutants "${repo}" "${st_dir}/l8.tsv" "${out_tsv}" 2>"${st_dir}/git_err.log" || git_err_rc=$?
        git_err_out="$(cat "${st_dir}/git_err.log")"
        if [[ "${git_err_rc}" -eq 0 ]] || [[ "${git_err_out}" != *"git diff failed (rc=2)"* ]]; then
            echo "SELF-TEST FAIL [prefer_diff]: prefer_diff_mutants git diff rc=2 did not fail closed (rc=${git_err_rc}): ${git_err_out}" >&2
            exit 1
        fi
        git_err_rc=0
        PATH="${mock_git}:${PATH}" prefer_diff_target_sha "${repo}" "src/pdiff/a.v" >"${st_dir}/sha_err.out" 2>"${st_dir}/sha_err.log" || git_err_rc=$?
        git_err_out="$(cat "${st_dir}/sha_err.log")"
        if [[ "${git_err_rc}" -eq 0 ]] || [[ "${git_err_out}" != *"git diff failed (rc=2)"* ]]; then
            echo "SELF-TEST FAIL [prefer_diff]: prefer_diff_target_sha git diff rc=2 did not fail closed (rc=${git_err_rc}): ${git_err_out}" >&2
            exit 1
        fi
        local leaked
        leaked="$(find "${leak_tmp}" -maxdepth 1 -name 'esv_pdiff*' | LC_ALL=C sort)"
        if [[ -n "${leaked}" ]]; then
            echo "SELF-TEST FAIL [prefer_diff]: leaked temp files in TMPDIR: ${leaked}" >&2
            exit 1
        fi
    )
    printf '  prefer_diff_mutants: PASS\n'
}

# Self-test: skip $if ... cuda ? segments (incl. multi-line, [$if, inner $else, single-line),
# keep post-}/$else/!cuda/OR branches, test is_cuda_required_cond edge cases, fallback skipping,
# and fail-closed discover_mutants errors in choose_targets.
run_cuda_comptime_selftest() {
    local st_pfx="$1" out ct_repo="${st_pfx}/ct_sel" sel
    cat > "${st_pfx}/src/pkg/cuda_ct.v" <<'EOF'
fn mixed_ct(a bool, b bool) bool {
	$if cuda ? {
		s := ' }'
		_ = s
		if a && b { return true }
		$if linux {
			return false
		} $else { if a == b { return true } }
	} $else {
		if a == b { return true }
	}
	$if test && cuda ? {
		for i := 0; i < 3; i++ { if i == 1 { return true } }
	}
	$if !cuda ? {
		if a != b { return true }
	}
	$if a || cuda ? {
		if a && b { return true }
	}
	if a > b { $if cuda ? { if a == b { return true } } }
	_ = [$if cuda ? { a == b } $else { a != b }]
	return $if cuda ? { a == b } $else { a != b }
	$if cuda ? { if a != b { return true } } x := a == b
	$if cuda ?
	{
		if a == b { return true }
	}
	$if test &&
		cuda ? // comment
	{
		if a != b { return true }
	}
	$if cuda ? {
		return true
	} x := a != b
	_ = x
	return a > b
}
EOF
    out="$(discover_mutants "${st_pfx}" "src/pkg/cuda_ct.v")"
    # Must emit ZERO mutants on skipped lines: 3..8, 13, 27, 32, 34-35 (and zero rel_eq on 21..23).
    if ! printf '%s\n' "${out}" | awk -F'\t' '
        ($2>=3 && $2<=8) || $2==13 || $2==27 || $2==32 || $2==34 { bad=1 }
        ($2==21 || $2==22 || $2==23) && $3=="rel_eq" { bad=1 }
        $2==24 && $3=="rel_ne" { bad=1 }
        END { exit bad+0 }'; then
        echo "SELF-TEST FAIL [cuda-comptime]: leaked skipped mutant: ${out}" >&2
        return 1
    fi
    if ! printf '%s\n' "${out}" | awk -F'\t' '
        $2==10 && $3=="rel_eq" { f10=1 }
        $2==16 && $3=="rel_ne" { f16=1 }
        $2==19 && $3=="log_and" { f19=1 }
        $2==21 && $3=="rel_gt" { f21=1 }
        $2==22 && $3=="rel_ne" { f22=1 }
        $2==23 && $3=="rel_ne" { f23=1 }
        $2==24 && $3=="rel_eq" { f24=1 }
        $2==36 && $3=="rel_ne" { f36=1 }
        $2==38 && $3=="rel_gt" { f38=1 }
        END { exit !(f10 && f16 && f19 && f21 && f22 && f23 && f24 && f36 && f38) }'; then
        echo "SELF-TEST FAIL [cuda-comptime]: missing expected mutant: ${out}" >&2
        return 1
    fi

    # Verify is_cuda_required_cond edge/negative cases (incl. bare digits & identifier prefixes).
    cat > "${st_pfx}/src/pkg/cuda_edges.v" <<'EOF'
fn edges(a bool, b bool) bool {
	$if my_cuda ? {
		if a == b { return true }
	}
	$if cuda_foo ? {
		if a != b { return true }
	}
	$if a || (b && cuda ?) {
		if a && b { return true }
	}
	$if !(cuda ?) {
		if a || b { return true }
	}
	$if !!cuda ? {
		if a > b { return true }
	}
	$if !(a || !cuda ?) {
		if a < b { return true }
	}
	$if 0 {
		if a >= b { return true }
	}
	$if (0) {
		if a <= b { return true }
	}
	$if 0 && 1 || 0 {
		if a == b { return true }
	}
	$if (1)&&(0) {
		if a != b { return true }
	}
	return false
}
EOF
    out="$(discover_mutants "${st_pfx}" "src/pkg/cuda_edges.v")"
    if ! printf '%s\n' "${out}" | awk -F'\t' '
        $2==15 || $2==18 { bad=1 }
        $2==3 { f3=1 } $2==6 { f6=1 } $2==9 { f9=1 } $2==12 { f12=1 }
        $2==21 { f21=1 } $2==24 { f24=1 } $2==27 { f27=1 } $2==30 { f30=1 }
        END { exit (bad || !(f3 && f6 && f9 && f12 && f21 && f24 && f27 && f30)) }'; then
        echo "SELF-TEST FAIL [cuda-comptime-edges]: unexpected mutants: ${out}" >&2
        return 1
    fi

    # Verify sibling selection skips CUDA-only file, and all-touched-CUDA-only fallback skips 0-mutant files.
    mkdir -p "${ct_repo}/src/pkg" "${ct_repo}/src/aaa"
    printf 'fn c_only(x int) bool {\n\t$if test && cuda ? {\n\t\treturn x > 0\n\t}\n\treturn false\n}\n' > "${ct_repo}/src/pkg/cuda_only.v"
    printf 'fn c_cpu(x int) bool {\n\treturn x > 0\n}\n' > "${ct_repo}/src/pkg/cpu_ok.v"
    printf 'fn test_ok() { assert c_cpu(1) }\n' > "${ct_repo}/src/pkg/cpu_ok_test.v"
    printf 'module aaa\n// zero mutants here\n' > "${ct_repo}/src/aaa/a_empty.v"
    printf 'module aaa\nfn test_e() { assert true }\n' > "${ct_repo}/src/aaa/a_empty_test.v"
    printf 'module aaa\nfn z_real(x int) bool {\n\treturn x > 0\n}\n' > "${ct_repo}/src/aaa/z_real.v"
    printf 'module aaa\nfn test_z() { assert z_real(1) }\n' > "${ct_repo}/src/aaa/z_real_test.v"
    git -C "${ct_repo}" init -q
    git -C "${ct_repo}" add -A
    git -C "${ct_repo}" -c user.email=selftest@example.invalid -c user.name=selftest commit -q -m "ct base"
    printf '// touch\n' >> "${ct_repo}/src/pkg/cuda_only.v"
    printf '// touch\n' >> "${ct_repo}/src/pkg/cpu_ok.v"
    sel="$(choose_targets "${ct_repo}")"
    if [[ "${sel}" != "src/pkg/cpu_ok.v" ]]; then
        echo "SELF-TEST FAIL [cuda-comptime-select]: expected src/pkg/cpu_ok.v, got: ${sel}" >&2
        return 1
    fi
    git -C "${ct_repo}" checkout -q -- src/pkg/cpu_ok.v
    sel="$(choose_targets "${ct_repo}" 2>"${st_pfx}/ct_fb.err")"
    if ! printf '%s\n' "${sel}" | grep -qx 'src/aaa/z_real.v' || printf '%s\n' "${sel}" | grep -qx 'src/aaa/a_empty.v' || ! grep -q '0 discovered CPU-mode mutants (skipping): src/aaa/a_empty.v' "${st_pfx}/ct_fb.err"; then
        echo "SELF-TEST FAIL [cuda-comptime-fallback]: expected fallback to skip a_empty.v and pick z_real.v, got: ${sel}" >&2
        cat "${st_pfx}/ct_fb.err" >&2
        return 1
    fi
    # Verify discover_mutants non-zero rc fails closed in choose_targets with stderr diagnostic.
    local dm_rc=0 dm_err=""
    dm_err="$(
        discover_mutants() { echo "simulated discover error" >&2; return 2; }
        choose_targets "${ct_repo}" 2>&1
    )" || dm_rc=$?
    if [[ "${dm_rc}" -eq 0 ]] || ! grep -q 'discover_mutants failed (rc=2)' <<< "${dm_err}"; then
        echo "SELF-TEST FAIL [cuda-comptime-dm-rc]: expected fail-closed rc!=0 with diagnostic (rc=${dm_rc}): ${dm_err}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [cuda-comptime]: column-masked \$if cuda ?, multiline/[\$if, edges/bare-digits, fallback 0-mutant skip, and discover_mutants rc=2 fail-closed verified"
}
