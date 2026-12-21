# Scope: Source hygiene, layout, docblock, and monolith ratchet gates (Gates 14-16).
# Covers zero stub markers, repo layout/domain naming/docblocks, full-stack proofs, and <= 1500 LOC ratchet.
# Pure bash/awk implementation (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.

# Gate 14: Zero Stub / Placeholder Markers in Production Source
check_gate_14_zero_stubs() {
    local root="$1"
    local files=()
    local d f
    for d in "${root}/kernels/cuda" "${root}/src"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r f; do
            [[ -n "${f}" ]] && files+=("${f}")
        done < <(find "${d}" -type d \( -name tests -o -name third_party -o -name vendor -o -name .git \) -prune -o \
            -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) \
            ! -name '*_test.v' ! -name '*_test.cu' ! -name '*_test.cuh' ! -name 'test_*' -print | sort)
    done

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 14 (Zero stubs/placeholders): 0 production files scanned under ${root}" >&2
        return 1
    fi

    local out=""
    out="$(awk -v root="${root}" -v total="${#files[@]}" '
        function strip_line_comments_strings(raw,    n, i, ch, nxt, out) {
            n = length(raw)
            out = ""
            i = 1
            while (i <= n) {
                ch = substr(raw, i, 1)
                nxt = (i < n) ? substr(raw, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 }
                    else { i++ }
                } else if (in_str != "") {
                    out = out ch
                    if (ch == "\\" && i < n) {
                        out = out nxt
                        i += 2
                    } else {
                        if (ch == in_str) in_str = ""
                        i++
                    }
                } else {
                    if (ch == "/" && nxt == "/") {
                        break
                    } else if (ch == "/" && nxt == "*") {
                        in_block = 1
                        i += 2
                    } else if (ch == "\x27" || ch == "\"") {
                        in_str = ch
                        out = out ch
                        i++
                    } else {
                        out = out ch
                        i++
                    }
                }
            }
            return out
        }
        function match_word_cs(s, pat) {
            if (match(s, "(^|[^A-Za-z0-9_])(" pat ")([^A-Za-z0-9_]|$)")) {
                tok = substr(s, RSTART, RLENGTH)
                sub(/^[^A-Za-z0-9_]+/, "", tok)
                sub(/[^A-Za-z0-9_]+$/, "", tok)
                return tok
            }
            return ""
        }
        function match_word_ci(s, pat,    ls) {
            ls = tolower(s)
            if (match(ls, "(^|[^a-z0-9_])(" pat ")([^a-z0-9_]|$)")) {
                tok = substr(s, RSTART, RLENGTH)
                sub(/^[^A-Za-z0-9_]+/, "", tok)
                sub(/[^A-Za-z0-9_]+$/, "", tok)
                return tok
            }
            return ""
        }
        FNR == 1 {
            in_block = 0
            in_str = ""
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            code = strip_line_comments_strings(raw)
            m = match_word_cs(raw, "TODO|FIXME|HACK|STUB|NotImplementedException")
            if (m == "") m = match_word_ci(raw, "todo|fixme|hack|not[ _-]+implemented")
            if (m != "") {
                hits++
                if (hits <= 40) {
                    trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    msg[hits] = sprintf("    - %s:%d: banned stub marker '\''%s'\'': %s", rel, FNR, m, trimmed)
                }
                next
            }
            mc = match_word_ci(code, "unimplemented")
            if (mc != "") {
                hits++
                if (hits <= 40) {
                    trimmed = raw; gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    msg[hits] = sprintf("    - %s:%d: banned code marker '\''%s'\'': %s", rel, FNR, mc, trimmed)
                }
            }
        }
        END {
            if (hits > 0) {
                printf "  [FAIL] Gate 14 (Zero stubs/placeholders: %d hit(s) in %d files):\n", hits, total
                lim = (hits > 40) ? 40 : hits
                for (i = 1; i <= lim; i++) print msg[i]
                if (hits > 40) printf "    ... (%d more)\n", hits - 40
                exit 1
            }
        }
    ' "${files[@]}" 2>&1)" || {
        printf '%s\n' "${out}" >&2
        return 1
    }
    return 0
}

# Gate 15: Repository Layout, Domain Naming & Header Docblocks
check_gate_15_repo_layout_naming_docblocks() {
    local root="$1"
    local total_scanned=0
    local cu_scanned=0
    local v_test_scanned=0
    local ffi_scanned=0
    local violations=()

    local d p bn rel
    for d in "${root}/src" "${root}/tests"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            total_scanned=$((total_scanned + 1))
            bn="${p##*/}"
            rel="${p#"${root}/"}"
            case "${bn}" in
                *wave[0-9]*) violations+=("banned filename pattern '*wave[0-9]*': ${rel}") ;;
                *wave_nc*) violations+=("banned filename pattern '*wave_nc*': ${rel}") ;;
                *wave_e[0-9]*) violations+=("banned filename pattern '*wave_e[0-9]*': ${rel}") ;;
                *proof_audit*) violations+=("banned filename pattern '*proof_audit*': ${rel}") ;;
                *_audit_proofs*) violations+=("banned filename pattern '*_audit_proofs*': ${rel}") ;;
                *_full_coverage*) violations+=("banned filename pattern '*_full_coverage*': ${rel}") ;;
                test_hotpath_*_coverage*) violations+=("banned filename pattern 'test_hotpath_*_coverage*': ${rel}") ;;
            esac
        done < <(find "${d}" -type f | sort)
    done

    if [[ "${total_scanned}" -eq 0 ]]; then
        echo "  [FAIL] Gate 15 (Layout/naming/docblocks): 0 files scanned under src/ and tests/ in ${root}" >&2
        return 1
    fi

    local tests_cuda="${root}/tests/cuda"
    local doc_check_files=()
    if [[ ! -d "${tests_cuda}" ]]; then
        violations+=("missing tests/cuda directory")
    else
        for p in "${tests_cuda}"/*; do
            [[ -f "${p}" ]] || continue
            bn="${p##*/}"
            if [[ ( "${bn}" == test_*.cu ) || ( "${bn}" == *.cuh ) ]]; then
                violations+=("loose file at tests/cuda/ root (move into domain subfolder): tests/cuda/${bn}")
            fi
        done

        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            rel="${p#"${tests_cuda}/"}"
            cu_scanned=$((cu_scanned + 1))
            local top_dir="${rel%%/*}"
            if [[ "${rel}" != */* ]]; then
                violations+=("tests/cuda file outside allowed domain subfolder: tests/cuda/${rel}")
            else
                case "${top_dir}" in
                    common|nemochonk|vision|gdn|kv|moe|gemv|draft|ops|diffusion) ;;
                    *) violations+=("tests/cuda file outside allowed domain subfolder: tests/cuda/${rel}") ;;
                esac
            fi
            doc_check_files+=("${p}")
        done < <(find "${tests_cuda}" -type f -name '*.cu' | sort)
    fi

    if [[ "${cu_scanned}" -eq 0 ]]; then
        echo "  [FAIL] Gate 15 (Layout/naming/docblocks): 0 .cu files scanned under ${tests_cuda}" >&2
        return 1
    fi

    if [[ -d "${root}/src" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            rel="${p#"${root}/"}"
            bn="${p##*/}"
            v_test_scanned=$((v_test_scanned + 1))
            if [[ "${rel}" == src/cuda/ffi_*_gpu_test.v ]]; then
                ffi_scanned=$((ffi_scanned + 1))
            fi
            doc_check_files+=("${p}")
        done < <(find "${root}/src" -type f -name '*_test.v' | sort)
    fi

    if [[ "${#doc_check_files[@]}" -gt 0 ]]; then
        local doc_missing=""
        doc_missing="$(awk -v root="${root}" '
            function check_prev() {
                if (prev != "" && !ok) {
                    rel = prev
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                    print rel
                }
            }
            FNR == 1 {
                check_prev()
                prev = FILENAME
                ok = 0
            }
            FNR <= 5 && $0 ~ /^[ \t]*(\/\/|\/\*)/ { ok = 1 }
            END { check_prev() }
        ' "${doc_check_files[@]}")"
        if [[ -n "${doc_missing}" ]]; then
            local mrel
            while IFS= read -r mrel; do
                [[ -n "${mrel}" ]] && violations+=("missing header docblock (// or /* in top 5 lines): ${mrel}")
            done <<< "${doc_missing}"
        fi
    fi

    if [[ "${#violations[@]}" -gt 0 ]]; then
        echo "  [FAIL] Gate 15 (Repo layout, naming & docblocks: ${#violations[@]} violation(s); scanned total=${total_scanned}, cu=${cu_scanned}, v_test=${v_test_scanned}, ffi=${ffi_scanned}):" >&2
        local i lim="${#violations[@]}"
        [[ "${lim}" -gt 40 ]] && lim=40
        for ((i = 0; i < lim; i++)); do
            echo "    - ${violations[${i}]}" >&2
        done
        if [[ "${#violations[@]}" -gt 40 ]]; then
            echo "    ... ($(( ${#violations[@]} - 40 )) more)" >&2
        fi
        return 1
    fi
    return 0
}

# Helper: extract a Makefile variable (with backslash continuations, stripping comments)
_es_parse_make_var() {
    local mk="$1"
    local var="$2"
    awk -v var="${var}" '
        BEGIN { in_var = 0 }
        {
            line = $0
            sub(/\r$/, "", line)
            sub(/#.*$/, "", line)
            if (!in_var) {
                if (line ~ "^[ \t]*" var "[ \t]*[:+]?=") {
                    sub(/^[^=]*=/, "", line)
                    trimmed = line; sub(/[ \t]+$/, "", trimmed)
                    cont = (trimmed ~ /\\$/) ? 1 : 0
                    sub(/\\$/, "", trimmed); gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    if (trimmed != "") printf "%s ", trimmed
                    in_var = cont
                }
            } else {
                trimmed = line; sub(/[ \t]+$/, "", trimmed)
                cont = (trimmed ~ /\\$/) ? 1 : 0
                sub(/\\$/, "", trimmed); gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                if (trimmed != "") printf "%s ", trimmed
                if (!cont) in_var = 0
            }
        }
        END { print "" }
    ' "${mk}"
}

_es_expand_make_var() {
    local root="$1"
    local var="$2"
    timeout 15 make -r -R -p -n -C "${root}" </dev/null 2>/dev/null \
        | awk -v var="${var}" '
            $0 ~ "^" var "[ \t]*:?=[ \t]*" {
                sub("^" var "[ \t]*:?=[ \t]*", "")
                print
            }
        ' | tail -n 1 || true
}

_es_strip_v_comments() {
    local file="$1"
    awk '
        {
            sub(/\r$/, "")
            rest = $0
            out = ""
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/")
                    if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2)
                    in_block = 0
                } else {
                    ps = index(rest, "/*")
                    pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) {
                        out = out substr(rest, 1, pl - 1)
                        rest = ""
                    } else if (ps > 0) {
                        out = out substr(rest, 1, ps - 1)
                        rest = substr(rest, ps + 2)
                        in_block = 1
                    } else {
                        out = out rest
                        rest = ""
                    }
                }
            }
            print out
        }
    ' "${file}"
}

_es_has_token() {
    local haystack="$1"
    local needle="$2"
    awk -v h="${haystack}" -v n="${needle}" 'BEGIN {
        k = split(h, a, /[ \t]+/)
        for (i = 1; i <= k; i++) if (a[i] == n) exit 0
        exit 1
    }'
}

# Gate 16: Full-Stack Proofs & Zero-New-Monolith Ratchet (> 1500 LOC)
check_gate_16_fullstack_proofs_and_monolith_ratchet() {
    local root="$1"
    local errors=()
    local mk="${root}/Makefile"
    local v_test_raw="" v_gpu_raw="" tmg_raw=""

    if [[ ! -f "${mk}" ]]; then
        errors+=("missing Makefile")
    else
        v_test_raw="$(_es_parse_make_var "${mk}" "V_TEST_SRCS")"
        v_gpu_raw="$(_es_parse_make_var "${mk}" "V_GPU_TEST_SRCS")"
        tmg_raw="$(awk '
            /^test-model-gpu[ \t]*:/ { in_tmg = 1; sub(/#.*$/, ""); printf "%s ", $0; next }
            in_tmg {
                if ($0 ~ /^\t/ || $0 ~ /^[ \t]*$/) { sub(/#.*$/, ""); printf "%s ", $0 }
                else exit
            }
            END { print "" }
        ' "${mk}")"
    fi

    # 16a. Tokenizer differential test wiring & assertions
    local tk_rel="src/tokenizer/tekken_encode_test.v"
    local tk_path="${root}/${tk_rel}"
    if [[ ! -f "${tk_path}" ]]; then
        errors+=("missing required full-stack test: ${tk_rel}")
    else
        local tk_code
        tk_code="$(_es_strip_v_comments "${tk_path}")"
        if ! grep -qE '0x[0-9a-fA-F]{4,}' <<< "${tk_code}"; then
            errors+=("${tk_rel} missing hex test literal assertion (0x...)")
        fi
        if ! ( grep -qF 'hello' <<< "${tk_code}" && grep -qF 'verbatim' <<< "${tk_code}" && grep -qF 'string' <<< "${tk_code}" ); then
            errors+=("${tk_rel} missing ordinary-word assertions (hello, verbatim, string)")
        fi
        if ! grep -qF 'allow_special' <<< "${tk_code}"; then
            errors+=("${tk_rel} missing allow_special assertion")
        fi
    fi

    if [[ -f "${mk}" ]]; then
        local tk_wired=0
        if _es_has_token "${v_test_raw}" "${tk_rel}"; then
            tk_wired=1
        elif [[ "${v_test_raw}" == *'$(shell'* || "${v_test_raw}" == *'$(wildcard'* || "${v_test_raw}" == *'$(sort'* ]]; then
            local expanded_vt
            expanded_vt="$(_es_expand_make_var "${root}" "V_TEST_SRCS")"
            if _es_has_token "${expanded_vt}" "${tk_rel}"; then
                tk_wired=1
            fi
        fi
        if [[ "${tk_wired}" -eq 0 ]]; then
            errors+=("${tk_rel} not listed or auto-discovered in Makefile V_TEST_SRCS")
        fi
    fi

    # 16b. MTP lifecycle GPU test wiring & transition assertions
    local mtp_rel="src/model/nemochonk_mtp_lifecycle_gpu_test.v"
    local mtp_path="${root}/${mtp_rel}"
    if [[ ! -f "${mtp_path}" ]]; then
        errors+=("missing required full-stack test: ${mtp_rel}")
    else
        local mtp_code
        mtp_code="$(_es_strip_v_comments "${mtp_path}")"
        if ! grep -qF 'pending_mtp' <<< "${mtp_code}"; then
            errors+=("${mtp_rel} missing pending_mtp lifecycle assertion")
        fi
        if ! ( grep -qiF 'hole' "${mtp_path}" && grep -qF 'mtp_dsa_kv_lens' <<< "${mtp_code}" ); then
            errors+=("${mtp_rel} missing hole-jump guard assertion (hole + mtp_dsa_kv_lens)")
        fi
        if ! ( grep -qiF 'replay' "${mtp_path}" && grep -qF 'keep_end' "${mtp_path}" ); then
            errors+=("${mtp_rel} missing fallback/partial replay assertion (replay + keep_end)")
        fi
    fi

    if [[ -f "${mk}" ]]; then
        local mtp_wired=0
        if _es_has_token "${tmg_raw}" "${mtp_rel}"; then
            mtp_wired=1
        elif _es_has_token "${tmg_raw}" '$(V_GPU_TEST_SRCS)' || _es_has_token "${tmg_raw}" '${V_GPU_TEST_SRCS}'; then
            if _es_has_token "${v_gpu_raw}" "${mtp_rel}"; then
                mtp_wired=1
            elif [[ "${v_gpu_raw}" == *'$(shell'* || "${v_gpu_raw}" == *'$(wildcard'* || "${v_gpu_raw}" == *'$(sort'* ]]; then
                local expanded_vg
                expanded_vg="$(_es_expand_make_var "${root}" "V_GPU_TEST_SRCS")"
                if _es_has_token "${expanded_vg}" "${mtp_rel}"; then
                    mtp_wired=1
                fi
            fi
        fi
        if [[ "${mtp_wired}" -eq 0 ]]; then
            errors+=("${mtp_rel} not wired or auto-discovered into Makefile test-model-gpu target")
        fi
    fi

    # 16c. Zero-new-monolith ratchet (> 1500 LOC) scoped strictly to the 4 globs
    local scanned=()
    local seen="|"
    local p rp
    shopt -s nullglob
    for p in \
        "${root}"/kernels/cuda/nemochonk/* \
        "${root}"/src/model/nemochonk* \
        "${root}"/src/tokenizer/tekken* \
        "${root}"/tests/cuda/nemochonk/*; do
        [[ -f "${p}" ]] || continue
        rp="$(readlink -f "${p}" 2>/dev/null || echo "${p}")"
        [[ "${seen}" == *"|${rp}|"* ]] && continue
        seen+="${rp}|"
        scanned+=("${p}")
    done
    shopt -u nullglob

    if [[ "${#scanned[@]}" -eq 0 ]]; then
        errors+=("monolith ratchet scanned 0 files across guarded nemochonk/tekken globs")
    else
        local loc rel
        for p in "${scanned[@]}"; do
            loc="$(awk 'END { print NR }' "${p}")"
            if [[ "${loc}" -gt 1500 ]]; then
                rel="${p#"${root}/"}"
                errors+=("monolith > 1500 LOC: ${rel} (${loc} lines)")
            fi
        done
    fi

    if [[ "${#errors[@]}" -gt 0 ]]; then
        echo "  [FAIL] Gate 16 (Full-stack proofs & monolith ratchet: ${#errors[@]} violation(s); scanned=${#scanned[@]}):" >&2
        local i lim="${#errors[@]}"
        [[ "${lim}" -gt 40 ]] && lim=40
        for ((i = 0; i < lim; i++)); do
            echo "    - ${errors[${i}]}" >&2
        done
        return 1
    fi
    return 0
}
