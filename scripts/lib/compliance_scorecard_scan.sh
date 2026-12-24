# Scope: run_scorecard_scan extracted from scripts/check_compliance.sh to keep the
#        compliance driver under the 1500-LOC monolith limit. Sourced with
#        SCRIPT_DIR/DEFAULT_REPO_ROOT/STATIC_ONLY/COMPLIANCE_TMP_PATHS already defined.
if [[ -n "${SCRIPT_DIR:-}" && -f "${SCRIPT_DIR}/lib/gate_cache.sh" ]]; then
    # shellcheck source=gate_cache.sh
    source "${SCRIPT_DIR}/lib/gate_cache.sh"
fi

run_scorecard_scan() {
    local root="$1"
    local strict_mode="$2"
    local sc_cache_hash=""
    if [[ "${SELF_TEST:-0}" -eq 0 && "${root}" == "${DEFAULT_REPO_ROOT:-}" && -f "${root}/scripts/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        local sc_self_hash=""
        local sc_bin_rel="bin/engine-synthesis"
        sc_self_hash="$(gate_cache_hash_files "${root}" \
            "scripts/lib/compliance_scorecard_scan.sh" \
            "scripts/lib/gate_cache.sh" \
            "scripts/semi_cram_ratchet.baseline" \
            "Makefile" \
            "${sc_bin_rel}")" || sc_self_hash=""
        if [[ -n "${sc_self_hash}" ]]; then
            sc_cache_hash="$(
                (
                    cd "${root}"
                    local -a sdirs=()
                    [[ -d src ]] && sdirs+=(src)
                    [[ -d tests ]] && sdirs+=(tests)
                    [[ -d scripts ]] && sdirs+=(scripts)
                    [[ -d kernels ]] && sdirs+=(kernels)
                    if [[ "${#sdirs[@]}" -gt 0 ]]; then
                        find "${sdirs[@]}" -type f \( -name '*.v' -o -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.sh' \) -print0
                    fi
                ) | gate_cache_hash_nul_stdin "${root}" "scorecard_scan:${sc_self_hash}:strict=${strict_mode}:static=${STATIC_ONLY:-0}"
            )" || sc_cache_hash=""
            if [[ -n "${sc_cache_hash}" ]] && gate_cache_try_hit "${root}" "scorecard_scan" "${sc_cache_hash}"; then
                return 0
            fi
        fi
    fi
    local sc_out=""
    sc_out="$(mktemp "${TMPDIR:-/tmp}/es_scorecard_out.XXXXXX")"
    local sc_rc=0
    _run_scorecard_scan_uncached "${root}" "${strict_mode}" > "${sc_out}" || sc_rc=$?
    cat "${sc_out}"
    if [[ "${sc_rc}" -eq 0 && -n "${sc_cache_hash}" ]]; then
        gate_cache_store "${root}" "scorecard_scan" "${sc_cache_hash}" "${sc_out}"
    fi
    rm -f "${sc_out}"
    return "${sc_rc}"
}

_run_scorecard_scan_uncached() {
    local root="$1"
    local strict_mode="$2"

    local zmm_status="SKIP" zmm_cnt=0 zmm_note="" zmm_sample=""
    local zmm_out="" zmm_rc=0 zmm_pid="" zmm_tmp=""
    local host_arch
    host_arch="$(uname -m 2>/dev/null || echo unknown)"
    local bin_path="${root}/bin/engine-synthesis"
    if [[ "${host_arch}" != "x86_64" ]]; then
        zmm_note="arch=${host_arch}"
    elif [[ ! -f "${bin_path}" ]]; then
        if [[ "${STATIC_ONLY}" -eq 1 || "${root}" != "${DEFAULT_REPO_ROOT}" ]]; then
            zmm_status="SKIP"
            zmm_note="absent:${bin_path#"${root}/"}"
        else
            zmm_status="FAIL"
            zmm_note="absent:${bin_path#"${root}/"}"
        fi
    elif ! command -v objdump >/dev/null 2>&1; then
        zmm_status="FAIL"
        zmm_note="missing:objdump"
    else
        zmm_tmp="$(mktemp -d)"
        (
            set +e
            set -o pipefail
            objdump -d "${bin_path}" 2>&1 | awk '
                /%zmm/ {
                    cnt++
                    if (cnt <= 3) {
                        s = $0
                        gsub(/[ \t]+/, " ", s)
                        sub(/^ /, "", s)
                        sample = (sample == "") ? s : sample " | " s
                    }
                }
                END {
                    printf "COUNT:%d\n", cnt + 0
                    if (sample != "") printf "SAMPLE:%s\n", substr(sample, 1, 140)
                }
            ' > "${zmm_tmp}/out"
            printf '%d\n' "$?" > "${zmm_tmp}/rc"
        ) &
        zmm_pid=$!
    fi

    local strip_comments_awk='
        function strip_comments(line,    out, rest, ps, pl, p) {
            out = ""; rest = line
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2); in_block = 0
                } else {
                    ps = index(rest, "/*"); pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                    else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_block = 1 }
                    else { out = out rest; rest = "" }
                }
            }
            return out
        }
    '

    # 1. Banned filenames under src/, tests/, scripts/, and kernels/
    local banned_cnt=0
    local p bn rel
    local d
    for d in "${root}/src" "${root}/tests" "${root}/scripts" "${root}/kernels"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            [[ "${p}" == "${root}/scripts/check_full_coverage_gate.sh" ]] && continue
            bn="${p##*/}"
            case "${bn}" in
                *wave[0-9]*|*wave_nc*|*wave_e[0-9]*|*wave_[a-z]*|*proof_audit*|*_audit_proofs*|*_full_coverage*|test_hotpath_*_coverage*)
                    banned_cnt=$((banned_cnt + 1))
                    ;;
            esac
        done < <(find "${d}" -type f | sort)
    done

    # 2. Loose root files under tests/cuda/
    local loose_root_cnt=0
    local tests_cuda="${root}/tests/cuda"
    if [[ -d "${tests_cuda}" ]]; then
        for p in "${tests_cuda}"/*; do
            [[ -f "${p}" ]] || continue
            bn="${p##*/}"
            if [[ ( "${bn}" == test_*.cu ) || ( "${bn}" == *.cuh ) ]]; then
                loose_root_cnt=$((loose_root_cnt + 1))
            fi
        done
    fi

    # 3. CUDA test docblocks & 5-pillar markers
    local cu_test_files=()
    local cu_doc_files=()
    if [[ -d "${tests_cuda}" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            if [[ "${p}" == *.cu ]]; then
                cu_test_files+=("${p}")
                cu_doc_files+=("${p}")
            elif [[ "${p}" == *.cuh ]]; then
                cu_doc_files+=("${p}")
            fi
        done < <(find "${tests_cuda}" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)
    fi

    local cu_doc_tot="${#cu_doc_files[@]}"
    local cu_doc_ok=0
    if [[ "${cu_doc_tot}" -gt 0 ]]; then
        cu_doc_ok="$(awk '
            function flush() { if (prev != "" && ok) cnt++ }
            FNR == 1 { flush(); prev = FILENAME; ok = 0 }
            FNR <= 5 && $0 ~ /^[ \t]*(\/\/|\/\*)[ \t]*[A-Za-z0-9].*[A-Za-z0-9][^\n]{5,}/ { ok = 1 }
            END { flush(); print cnt + 0 }
        ' "${cu_doc_files[@]}")"
    fi

    # 4. V test docblocks
    local v_test_files=()
    if [[ -d "${root}/src" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] && v_test_files+=("${p}")
        done < <(find "${root}/src" -type f -name '*_test.v' | sort)
    fi
    local v_doc_tot="${#v_test_files[@]}"
    local v_doc_ok=0
    if [[ "${v_doc_tot}" -gt 0 ]]; then
        v_doc_ok="$(awk '
            function flush() { if (prev != "" && ok) cnt++ }
            FNR == 1 { flush(); prev = FILENAME; ok = 0 }
            FNR <= 5 && $0 ~ /^[ \t]*(\/\/|\/\*)[ \t]*[A-Za-z0-9].*[A-Za-z0-9][^\n]{5,}/ { ok = 1 }
            END { flush(); print cnt + 0 }
        ' "${v_test_files[@]}")"
    fi

    # 5. Header es_* declarations vs CUDA test calls & stub definitions
    local header_files=()
    [[ -f "${root}/kernels/include/es_kernels.h" ]] && header_files+=("${root}/kernels/include/es_kernels.h")
    shopt -s nullglob
    for p in "${root}"/kernels/include/es_kernels/*.h; do
        [[ -f "${p}" ]] && header_files+=("${p}")
    done
    local stub_files=()
    for p in "${root}"/kernels/cuda/es_*stub*.c; do
        [[ -f "${p}" ]] && stub_files+=("${p}")
    done
    shopt -u nullglob

    local es_decls=""
    if [[ "${#header_files[@]}" -gt 0 ]]; then
        es_decls="$(awk "${strip_comments_awk}"'
            FNR == 1 { in_block = 0 }
            {
                sub(/\r$/, "")
                c = strip_comments($0)
                if (c ~ /^[ \t]*(ES_API[ \t]+)?(extern[ \t]+)?(const[ \t]+)?(unsigned[ \t]+|signed[ \t]+)?[A-Za-z_][A-Za-z0-9_* \t]*(^|[^A-Za-z0-9_])es_[A-Za-z0-9_]+[ \t]*\(/ ||
                    c ~ /^[ \t]*(ES_API[ \t]+)?(extern[ \t]+)?(const[ \t]+)?(unsigned[ \t]+|signed[ \t]+)?[A-Za-z_][A-Za-z0-9_* \t]+es_[A-Za-z0-9_]+[ \t]*\(/) {
                    if (match(c, /(^|[^A-Za-z0-9_])es_[A-Za-z0-9_]+[ \t]*\(/)) {
                        nm = substr(c, RSTART, RLENGTH)
                        sub(/^[^e]*/, "", nm)
                        sub(/[ \t]*\($/, "", nm)
                        if (nm != "es_status_t" && nm != "es_stream_t" && nm != "") print nm
                    }
                }
            }
        ' "${header_files[@]}" | sort -u)"
    fi

    local cu_n="${#cu_test_files[@]}"
    local poison_ok=0 roofline_ok=0 sabotage_ok=0
    local cu_calls=""
    if [[ "${cu_n}" -gt 0 ]]; then
        local pillar_out
        pillar_out="$(awk "${strip_comments_awk}"'
            function flush_file() {
                if (prev != "") {
                    if (hp) poison_ok++
                    if (hr) roof_ok++
                    if (hs) sab_ok++
                }
            }
            FNR == 1 {
                flush_file()
                prev = FILENAME
                in_block = 0
                hp = 0
                hr = 0
                hs = 0
            }
            {
                raw = $0; sub(/\r$/, "", raw)
                c = strip_comments(raw); lc = tolower(c)
                if (!hp && (lc ~ /poison|0x7fc[0-9a-f]*|0xdeadbeef|qnan|snan|sentinel/ || lc ~ /(^|[^a-z0-9_])nan([^a-z0-9_]|$)/)) hp = 1
                if (!hr && (lc ~ /roofline|gb\/s|tb\/s|flop|bandwidth|bytes_moved/ || lc ~ /(^|[^a-z0-9_])hbm([^a-z0-9_]|$)/ || lc ~ /bytes[ \t]*=/ || lc ~ /stack[ \t]*==[ \t]*0/)) hr = 1
                if (!hs && (lc ~ /sabotage|negative[ _-]control|canary|canaries|guard_ok|poison_landed/ || lc ~ /(^|[^a-z0-9_])oob([^a-z0-9_]|$)/)) hs = 1
                while (match(c, /(^|[^A-Za-z0-9_])es_[A-Za-z0-9_]+[ \t]*\(/)) {
                    nm = substr(c, RSTART, RLENGTH)
                    c = substr(c, RSTART + RLENGTH)
                    sub(/^[^e]*/, "", nm)
                    sub(/[ \t]*\($/, "", nm)
                    if (nm != "" && !(nm in seen_call)) {
                        seen_call[nm] = 1
                        print "CALL:" nm
                    }
                }
            }
            END {
                flush_file()
                printf "PILLARS:%d:%d:%d\n", poison_ok + 0, roof_ok + 0, sab_ok + 0
            }
        ' "${cu_test_files[@]}")"
        local cu_calls_rc=0
        set +e
        cu_calls="$(grep '^CALL:' <<< "${pillar_out}" | sed 's/^CALL://' | sort -u)"
        cu_calls_rc=$?
        set -e
        if [[ "${cu_calls_rc}" -ge 2 ]]; then
            echo "ERROR: grep parsing CALL lines failed (rc=${cu_calls_rc})" >&2
            return 1
        fi
        local p_line
        p_line="$(grep '^PILLARS:' <<< "${pillar_out}" | tail -n 1 || echo 'PILLARS:0:0:0')"
        IFS=':' read -r _ poison_ok roofline_ok sabotage_ok <<< "${p_line}"
    fi

    local es_all_cnt=0 es_nc_cnt=0 es_vis_cnt=0
    local es_all_missing="" es_nc_missing="" es_vis_missing=""
    local es_all_miss_cnt=0 es_nc_miss_cnt=0 es_vis_miss_cnt=0
    if [[ -n "${es_decls}" ]]; then
        es_all_cnt="$(printf '%s\n' "${es_decls}" | wc -l | tr -d ' ')"
        es_all_missing="$(comm -23 <(printf '%s\n' "${es_decls}") <(printf '%s\n' "${cu_calls}"))"
        [[ -n "${es_all_missing}" ]] && es_all_miss_cnt="$(printf '%s\n' "${es_all_missing}" | wc -l | tr -d ' ')"

        local es_nc_decls es_vis_decls
        local es_nc_rc=0
        set +e
        es_nc_decls="$(grep '^es_nc_' <<< "${es_decls}")"
        es_nc_rc=$?
        set -e
        if [[ "${es_nc_rc}" -ge 2 ]]; then
            echo "ERROR: grep parsing es_nc declarations failed (rc=${es_nc_rc})" >&2
            return 1
        fi
        if [[ -n "${es_nc_decls}" ]]; then
            es_nc_cnt="$(printf '%s\n' "${es_nc_decls}" | wc -l | tr -d ' ')"
            es_nc_missing="$(comm -23 <(printf '%s\n' "${es_nc_decls}") <(printf '%s\n' "${cu_calls}"))"
            [[ -n "${es_nc_missing}" ]] && es_nc_miss_cnt="$(printf '%s\n' "${es_nc_missing}" | wc -l | tr -d ' ')"
        fi
        local es_vis_rc=0
        set +e
        es_vis_decls="$(grep '^es_vision_' <<< "${es_decls}")"
        es_vis_rc=$?
        set -e
        if [[ "${es_vis_rc}" -ge 2 ]]; then
            echo "ERROR: grep parsing es_vision declarations failed (rc=${es_vis_rc})" >&2
            return 1
        fi
        if [[ -n "${es_vis_decls}" ]]; then
            es_vis_cnt="$(printf '%s\n' "${es_vis_decls}" | wc -l | tr -d ' ')"
            es_vis_missing="$(comm -23 <(printf '%s\n' "${es_vis_decls}") <(printf '%s\n' "${cu_calls}"))"
            [[ -n "${es_vis_missing}" ]] && es_vis_miss_cnt="$(printf '%s\n' "${es_vis_missing}" | wc -l | tr -d ' ')"
        fi
    fi

    # 6. Stub drift (header es_* decls missing from kernels/cuda/es_*stub*.c)
    local stub_defs=""
    if [[ "${#stub_files[@]}" -gt 0 ]]; then
        stub_defs="$(awk "${strip_comments_awk}"'
            FNR == 1 { in_block = 0 }
            {
                sub(/\r$/, "")
                c = strip_comments($0)
                if (c ~ /^[ \t]*(ES_API[ \t]+)?(extern[ \t]+)?(const[ \t]+)?(unsigned[ \t]+|signed[ \t]+)?[A-Za-z_][A-Za-z0-9_* \t]+es_[A-Za-z0-9_]+[ \t]*\(/) {
                    if (match(c, /(^|[^A-Za-z0-9_])es_[A-Za-z0-9_]+[ \t]*\(/)) {
                        nm = substr(c, RSTART, RLENGTH)
                        sub(/^[^e]*/, "", nm)
                        sub(/[ \t]*\($/, "", nm)
                        if (nm != "") print nm
                    }
                }
            }
        ' "${stub_files[@]}" | sort -u)"
    fi
    local stub_miss_cnt=0
    if [[ -n "${es_decls}" ]]; then
        local stub_missing
        stub_missing="$(comm -23 <(printf '%s\n' "${es_decls}") <(printf '%s\n' "${stub_defs}"))"
        [[ -n "${stub_missing}" ]] && stub_miss_cnt="$(printf '%s\n' "${stub_missing}" | wc -l | tr -d ' ')"
    fi

    # 7. Production CUDA swallows
    local swallow_nc=0 swallow_total=0
    local v_prod_files=()
    if [[ -d "${root}/src" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] && v_prod_files+=("${p}")
        done < <(find "${root}/src" -type f -name '*.v' ! -name '*_test.v' | sort)
    fi
    if [[ "${#v_prod_files[@]}" -gt 0 ]]; then
        local sw_line
        sw_line="$(awk -v root="${root}" "${strip_comments_awk}"'
            FNR == 1 {
                in_block = 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                is_nc = (rel == "src/model/nemochonk.v" || (rel ~ /^src\/model\/nemochonk_.*\.v$/ && rel !~ /_test\.v$/)) ? 1 : 0
            }
            {
                sub(/\r$/, "")
                c = strip_comments($0)
                while (match(c, /(^|[^A-Za-z0-9_])_[ \t]*=[ \t]*cuda\./)) {
                    sw_tot++
                    if (is_nc) sw_nc++
                    c = substr(c, RSTART + RLENGTH)
                }
            }
            END { printf "%d:%d\n", sw_nc + 0, sw_tot + 0 }
        ' "${v_prod_files[@]}")"
        IFS=':' read -r swallow_nc swallow_total <<< "${sw_line}"
    fi

    # 8. Monoliths > 1500 LOC (repo-wide code/test/script files)
    local mono_files=()
    for d in "${root}/src" "${root}/kernels" "${root}/tests" "${root}/scripts"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r p; do
            [[ -n "${p}" ]] && mono_files+=("${p}")
        done < <(find "${d}" -type f \( -name '*.v' -o -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.sh' \) | sort)
    done
    local monolith_hits=()
    if [[ "${#mono_files[@]}" -gt 0 ]]; then
        local mh
        while IFS= read -r mh; do
            [[ -n "${mh}" ]] && monolith_hits+=("${mh}")
        done < <(awk -v root="${root}" '
            function flush() {
                if (prev != "" && lc > 1500) {
                    rel = prev
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                    printf "%s:%d\n", rel, lc
                }
            }
            FNR == 1 { flush(); prev = FILENAME; lc = 0 }
            { lc++ }
            END { flush() }
        ' "${mono_files[@]}")
    fi
    local monoliths="${#monolith_hits[@]}"

    # 9. NemoChonk / Tekken zero-new-monolith ratchet (> 1500 LOC)
    local nc_tk_files=()
    local nc_tk_seen="|"
    local rp
    shopt -s nullglob
    for p in \
        "${root}"/kernels/cuda/nemochonk/* \
        "${root}"/src/model/nemochonk* \
        "${root}"/src/tokenizer/tekken* \
        "${root}"/tests/cuda/nemochonk/*; do
        [[ -f "${p}" ]] || continue
        rp="$(readlink -f "${p}" 2>/dev/null || echo "${p}")"
        [[ "${nc_tk_seen}" == *"|${rp}|"* ]] && continue
        nc_tk_seen+="${rp}|"
        nc_tk_files+=("${p}")
    done
    shopt -u nullglob
    local nc_tk_hits=()
    if [[ "${#nc_tk_files[@]}" -gt 0 ]]; then
        local nmh
        while IFS= read -r nmh; do
            [[ -n "${nmh}" ]] && nc_tk_hits+=("${nmh}")
        done < <(awk -v root="${root}" '
            function flush() {
                if (prev != "" && lc > 1500) {
                    rel = prev
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                    printf "%s:%d\n", rel, lc
                }
            }
            FNR == 1 { flush(); prev = FILENAME; lc = 0 }
            { lc++ }
            END { flush() }
        ' "${nc_tk_files[@]}")
    fi
    local nc_tk_cnt="${#nc_tk_hits[@]}"

    # 9b. Anti-cramming guard: formatted .v LOC > 1500 for files with raw wc -l > 1300
    local vfmt_hits=()
    local vfmt_err=0
    local vfmt_cand=()
    if [[ -d "${root}/src" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] && vfmt_cand+=("${p}")
        done < <(find "${root}/src" -type f -name '*.v' | sort)
    fi
    local v_large_files=()
    if [[ "${#vfmt_cand[@]}" -gt 0 ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] && v_large_files+=("${p}")
        done < <(awk '
            FNR == 1 {
                if (prev != "" && lc > 1300) print prev "\t" lc
                prev = FILENAME
                lc = 0
            }
            { lc++ }
            END {
                if (prev != "" && lc > 1300) print prev "\t" lc
            }
        ' "${vfmt_cand[@]}")
    fi
    if [[ "${#v_large_files[@]}" -gt 0 ]]; then
        if ! command -v v >/dev/null 2>&1; then
            echo "ERROR: v compiler required for formatted LOC anti-cramming guard" >&2
            vfmt_err=1
        else
            local vfmt_jobs
            vfmt_jobs="$(nproc 2>/dev/null || echo 16)"
            local vfmt_tmp
            vfmt_tmp="$(mktemp -d)"
            local vfmt_xargs_rc=0
            set +e
            printf '%s\n' "${v_large_files[@]}" | xargs -d '\n' -P "${vfmt_jobs}" -I{} bash -c '
                set -uo pipefail
                root="$1"
                out_dir="$2"
                entry="$3"
                fpath="${entry%%	*}"
                raw_lc="${entry##*	}"
                frel="${fpath}"
                if [[ "${frel}" == "${root}/"* ]]; then
                    frel="${frel#"${root}/"}"
                fi
                if ! fmt_lc="$(v fmt "${fpath}" | wc -l | tr -d " ")"; then
                    err_file="$(mktemp "${out_dir}/err.XXXXXX")"
                    printf "ERROR: v fmt failed on %s during anti-cramming check\n" "${frel}" > "${err_file}"
                    exit 0
                fi
                if [[ "${fmt_lc}" -gt 1500 ]]; then
                    hit_file="$(mktemp "${out_dir}/hit.XXXXXX")"
                    printf "%s:%s->%s\n" "${frel}" "${raw_lc}" "${fmt_lc}" > "${hit_file}"
                fi
            ' _ "${root}" "${vfmt_tmp}" {}
            vfmt_xargs_rc=$?
            set -e
            if [[ "${vfmt_xargs_rc}" -ne 0 ]]; then
                echo "ERROR: parallel v fmt xargs failed (rc=${vfmt_xargs_rc})" >&2
                vfmt_err=1
            fi
            shopt -s nullglob
            local err_files=("${vfmt_tmp}"/err.*)
            local hit_files=("${vfmt_tmp}"/hit.*)
            shopt -u nullglob
            if [[ "${#err_files[@]}" -gt 0 ]]; then
                cat "${err_files[@]}" >&2
                vfmt_err=1
            fi
            if [[ "${#hit_files[@]}" -gt 0 ]]; then
                local hit_line
                while IFS= read -r hit_line; do
                    [[ -n "${hit_line}" ]] && vfmt_hits+=("${hit_line}")
                done < <(cat "${hit_files[@]}" | sort)
            fi
            rm -rf "${vfmt_tmp}"
        fi
    fi
    local vfmt_fail_cnt="${#vfmt_hits[@]}"

    # 9c. Anti-cramming guard: lines with >= 3 code semicolons outside for(...) / strings / comments (.cu/.cuh/.sh)
    local semi_files=()
    for d in "${root}/src" "${root}/kernels" "${root}/tests" "${root}/scripts"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r p; do
            [[ -n "${p}" ]] && semi_files+=("${p}")
        done < <(find "${d}" -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.sh' \) | sort)
    done
    local semi_file_cnt=0
    local semi_line_cnt=0
    local semi_report=""
    if [[ "${#semi_files[@]}" -gt 0 ]]; then
        local semi_out
        semi_out="$(awk -v root="${root}" '
            function count_c_semis(line,    i, n, ch, nxt, semis, in_sq, in_dq, in_for_hdr, for_pd, word, last_kw) {
                n = length(line)
                semis = 0
                in_sq = 0
                in_dq = 0
                in_for_hdr = 0
                for_pd = 0
                word = ""
                last_kw = ""
                i = 1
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
                        if (ch == "\\" && i < n) {
                            i += 2
                            continue
                        }
                        if (ch == "\x27") in_sq = 0
                        i++
                        continue
                    }
                    if (in_dq) {
                        if (ch == "\\" && i < n) {
                            i += 2
                            continue
                        }
                        if (ch == "\"") in_dq = 0
                        i++
                        continue
                    }
                    if (ch == "/" && nxt == "/") break
                    if (ch == "/" && nxt == "*") {
                        in_block = 1
                        i += 2
                        continue
                    }
                    if (ch == "\x27") {
                        in_sq = 1
                        i++
                        continue
                    }
                    if (ch == "\"") {
                        in_dq = 1
                        i++
                        continue
                    }
                    if (ch ~ /[A-Za-z0-9_]/) {
                        word = word ch
                    } else {
                        if (word != "") {
                            last_kw = word
                            word = ""
                        }
                        if (ch == "(") {
                            if (last_kw == "for") {
                                in_for_hdr = 1
                                for_pd = 1
                            } else if (in_for_hdr) {
                                for_pd++
                            }
                            last_kw = ""
                        } else if (ch == ")") {
                            if (in_for_hdr) {
                                for_pd--
                                if (for_pd <= 0) in_for_hdr = 0
                            }
                            last_kw = ""
                        } else if (ch == ";") {
                            if (!in_for_hdr) semis++
                        } else if (ch !~ /[ \t]/) {
                            last_kw = ""
                        }
                    }
                    i++
                }
                return semis
            }
            function push_heredoc(delim, strip) {
                sh_hd_n++
                sh_hd_q[sh_hd_n] = delim
                sh_hd_strip_q[sh_hd_n] = strip
                if (!sh_hd_active) {
                    sh_hd_qpos = sh_hd_n
                    sh_hd_delim = delim
                    sh_hd_strip = strip
                    sh_hd_active = 1
                }
            }
            function count_sh_semis(line,    i, n, ch, nxt, semis, word, last_kw, prev_ch, j, dc, qc, c2, delim, strip, k, nch) {
                n = length(line)
                semis = 0
                word = ""
                last_kw = ""
                i = 1
                while (i <= n) {
                    ch = substr(line, i, 1)
                    nxt = (i < n) ? substr(line, i + 1, 1) : ""
                    if (sh_sq) {
                        if (ch == "\x27") sh_sq = 0
                        i++
                        continue
                    }
                    if (sh_dq) {
                        if (ch == "\\" && i < n) {
                            i += 2
                            continue
                        }
                        if (ch == "\"") sh_dq = 0
                        i++
                        continue
                    }
                    if (ch == "#") {
                        prev_ch = (i > 1) ? substr(line, i - 1, 1) : " "
                        if (word == "" && prev_ch ~ /[ \t;()&|]/) break
                    }
                    if (ch == "\x27") {
                        sh_sq = 1
                        i++
                        continue
                    }
                    if (ch == "\"") {
                        sh_dq = 1
                        i++
                        continue
                    }
                    if (ch == "\\" && i < n) {
                        i += 2
                        continue
                    }
                    if (ch == "<" && nxt == "<") {
                        # Heredoc start (but not here-string <<< and not arithmetic shift
                        # whose right operand starts with a digit/$(/command).
                        if (substr(line, i, 3) != "<<<") {
                            j = i + 2
                            strip = 0
                            if (substr(line, j, 1) == "-") {
                                strip = 1
                                j++
                            }
                            while (j <= n && substr(line, j, 1) ~ /[ \t]/) j++
                            dc = substr(line, j, 1)
                            if (dc == "\x27" || dc == "\"") {
                                qc = dc
                                j++
                                delim = ""
                                while (j <= n) {
                                    c2 = substr(line, j, 1)
                                    if (c2 == qc) break
                                    delim = delim c2
                                    j++
                                }
                                if (substr(line, j, 1) == qc && delim != "") {
                                    push_heredoc(delim, strip)
                                    i = j + 1
                                    continue
                                }
                            } else if (dc == "\\") {
                                j++
                                delim = substr(line, j, 1)
                                if (delim != "") {
                                    push_heredoc(delim, strip)
                                    i = j + 1
                                    continue
                                }
                            } else if (dc ~ /[A-Za-z_]/) {
                                delim = ""
                                while (j <= n && substr(line, j, 1) ~ /[A-Za-z0-9_]/) {
                                    delim = delim substr(line, j, 1)
                                    j++
                                }
                                if (delim != "") {
                                    push_heredoc(delim, strip)
                                    i = j
                                    continue
                                }
                            }
                        }
                    }
                    if (ch ~ /[A-Za-z0-9_]/) {
                        word = word ch
                    } else {
                        if (word != "") {
                            last_kw = word
                            word = ""
                        }
                        if (ch == "(") {
                            if (last_kw == "for") {
                                sh_in_for = 1
                                sh_for_pd = 1
                            } else if (sh_in_for) {
                                sh_for_pd++
                            }
                            last_kw = ""
                        } else if (ch == ")") {
                            if (sh_in_for) {
                                sh_for_pd--
                                if (sh_for_pd <= 0) sh_in_for = 0
                            }
                            last_kw = ""
                        } else if (ch == ";") {
                            if (nxt == ";" || nxt == "&") {
                                # case arm terminator: ;; / ;& / ;;&
                                i += 2
                                last_kw = ""
                                continue
                            }
                            if (!sh_in_for) semis++
                            last_kw = ""
                        } else if (ch !~ /[ \t]/) {
                            last_kw = ""
                        }
                    }
                    i++
                }
                return semis
            }
            BEGIN {
                sh_hd_n = 0
                sh_hd_qpos = 0
                sh_hd_active = 0
                sh_hd_delim = ""
                sh_hd_strip = 0
            }
            FNR == 1 {
                in_block = 0
                is_sh = (FILENAME ~ /\.sh$/) ? 1 : 0
                sh_sq = 0
                sh_dq = 0
                sh_in_for = 0
                sh_for_pd = 0
                sh_hd_n = 0
                sh_hd_qpos = 0
                sh_hd_active = 0
                sh_hd_delim = ""
                sh_hd_strip = 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                raw = $0
                sub(/\r$/, "", raw)
                if (is_sh) {
                    # Shell heredoc body: content is not shell statements (often
                    # generated fixtures / embedded programs), so skip until the
                    # delimiter line matches exactly (leading tabs allowed for <<-).
                    if (sh_hd_active) {
                        cmp = raw
                        if (sh_hd_strip) sub(/^\t+/, "", cmp)
                        if (cmp == sh_hd_delim) {
                            if (sh_hd_qpos < sh_hd_n) {
                                sh_hd_qpos++
                                sh_hd_delim = sh_hd_q[sh_hd_qpos]
                                sh_hd_strip = sh_hd_strip_q[sh_hd_qpos]
                            } else {
                                sh_hd_active = 0
                            }
                        }
                        next
                    }
                    if (count_sh_semis(raw) >= 3) {
                        hits[rel]++
                        tot++
                    }
                    next
                }
                if (in_block) {
                    if (index($0, "*/") == 0) next
                } else if (index($0, "/*") == 0) {
                    p = index($0, ";")
                    if (p == 0) next
                    rest = substr($0, p + 1)
                    p = index(rest, ";")
                    if (p == 0 || index(substr(rest, p + 1), ";") == 0) next
                }
                if (count_c_semis(raw) >= 3) {
                    hits[rel]++
                    tot++
                }
            }
            END {
                nfiles = 0
                for (r in hits) {
                    nfiles++
                    printf "FILE:%s:%d\n", r, hits[r]
                }
                printf "TOTAL:%d:%d\n", nfiles, tot + 0
            }
        ' "${semi_files[@]}")"
        local semi_tot_line
        semi_tot_line="$(grep '^TOTAL:' <<< "${semi_out}" | tail -n 1 || echo 'TOTAL:0:0')"
        IFS=':' read -r _ semi_file_cnt semi_line_cnt <<< "${semi_tot_line}"
        local semi_report_rc=0
        set +e
        semi_report="$(grep '^FILE:' <<< "${semi_out}" | sed 's/^FILE://' | sort)"
        semi_report_rc=$?
        set -e
        if [[ "${semi_report_rc}" -ge 2 ]]; then
            echo "ERROR: grep parsing semicolon report failed (rc=${semi_report_rc})" >&2
            return 1
        fi
    fi
    local semi_max_files=0 semi_max_lines=0
    local semi_bl="${root}/scripts/semi_cram_ratchet.baseline"
    if [[ -f "${semi_bl}" ]]; then
        semi_max_files="$(awk -F= '/^max_files=/{print $2; exit}' "${semi_bl}")"
        semi_max_lines="$(awk -F= '/^max_lines=/{print $2; exit}' "${semi_bl}")"
        semi_max_files="${semi_max_files:-0}"; semi_max_lines="${semi_max_lines:-0}"
    fi

    # 9d. Portable ISA gate (Rule 35): zero -march=native/-mtune=native in Makefile & non-test src/,
    # and zero %zmm (AVX-512) instructions in built x86_64 bin/engine-synthesis.
    local isa_files=()
    local isa_makefile="${root}/Makefile"
    [[ -f "${isa_makefile}" ]] && isa_files+=("${isa_makefile}")
    if [[ -d "${root}/src" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] && isa_files+=("${p}")
        done < <(find "${root}/src" -type f \
            \( -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cu' -o -name '*.cuh' \) \
            ! -name '*_test.*' | sort)
    fi
    local isa_native_cnt=0
    local isa_native_hits=""
    if [[ "${#isa_files[@]}" -gt 0 ]]; then
        local isa_out
        isa_out="$(awk -v root="${root}" -v mk="${isa_makefile}" '
            function strip_make(line,    i, n, ch, in_sq, in_dq, out) {
                n = length(line)
                in_sq = 0
                in_dq = 0
                out = ""
                for (i = 1; i <= n; i++) {
                    ch = substr(line, i, 1)
                    if (in_sq) { out = out ch; if (ch == "\x27") in_sq = 0; continue }
                    if (in_dq) {
                        out = out ch
                        if (ch == "\\" && i < n) { i++; out = out substr(line, i, 1); continue }
                        if (ch == "\"") in_dq = 0
                        continue
                    }
                    if (ch == "\\" && i < n) { out = out ch substr(line, i + 1, 1); i++; continue }
                    if (ch == "#") break
                    if (ch == "\x27") in_sq = 1
                    else if (ch == "\"") in_dq = 1
                    out = out ch
                }
                return out
            }
            function strip_cv(line,    i, n, ch, nxt, in_q, out) {
                n = length(line)
                in_q = ""
                out = ""
                i = 1
                while (i <= n) {
                    ch = substr(line, i, 1)
                    nxt = (i < n) ? substr(line, i + 1, 1) : ""
                    if (in_block) {
                        if (ch == "*" && nxt == "/") { in_block = 0; i += 2 } else i++
                        continue
                    }
                    if (in_q != "") {
                        out = out ch
                        if (ch == "\\" && i < n) {
                            i++
                            out = out substr(line, i, 1)
                            i++
                            continue
                        }
                        if (ch == in_q) in_q = ""
                        i++; continue
                    }
                    if (ch == "/" && nxt == "/") break
                    if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                    if (ch == "\x27" || ch == "\"") in_q = ch
                    out = out ch; i++
                }
                return out
            }
            FNR == 1 {
                in_block = 0
                is_mk = (FILENAME == mk) ? 1 : 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                if (is_mk) {
                    if (index($0, "=native") == 0) next
                } else if (in_block) {
                    if (index($0, "*/") == 0) next
                } else if (index($0, "/*") == 0 && index($0, "=native") == 0) {
                    next
                }
                raw = $0; sub(/\r$/, "", raw)
                c = is_mk ? strip_make(raw) : strip_cv(raw)
                if (c ~ /(^|[^A-Za-z0-9_])-(march|mtune)=native([^A-Za-z0-9_-]|$)/) {
                    printf "HIT:%s:%d\n", rel, FNR
                    cnt++
                }
            }
            END { printf "TOTAL:%d\n", cnt + 0 }
        ' "${isa_files[@]}")"
        isa_native_cnt="$(awk -F: '/^TOTAL:/ { print $2; exit }' <<< "${isa_out}")"
        isa_native_cnt="${isa_native_cnt:-0}"
        local isa_native_rc=0
        set +e
        isa_native_hits="$(grep '^HIT:' <<< "${isa_out}" | sed 's/^HIT://' | sort)"
        isa_native_rc=$?
        set -e
        if [[ "${isa_native_rc}" -ge 2 ]]; then
            echo "ERROR: grep parsing portable ISA hits failed (rc=${isa_native_rc})" >&2
            return 1
        fi
    fi

    if [[ -n "${zmm_pid}" ]]; then
        set +e
        wait "${zmm_pid}"
        set -e
        if [[ -f "${zmm_tmp}/rc" ]]; then
            zmm_rc="$(<"${zmm_tmp}/rc")"
        else
            zmm_rc=1
        fi
        [[ -f "${zmm_tmp}/out" ]] && zmm_out="$(<"${zmm_tmp}/out")"
        rm -rf "${zmm_tmp}"
        if [[ "${zmm_rc}" -ne 0 ]]; then
            zmm_status="FAIL"
            zmm_note="objdump_rc=${zmm_rc}"
        else
            zmm_cnt="$(awk -F: '/^COUNT:/ { print $2; exit }' <<< "${zmm_out}")"
            zmm_cnt="${zmm_cnt:-0}"
            if [[ "${zmm_cnt}" -gt 0 ]]; then
                zmm_status="FAIL"
                zmm_sample="$(awk '/^SAMPLE:/ { print substr($0, 8); exit }' <<< "${zmm_out}")"
            else
                zmm_status="PASS"
            fi
        fi
    fi

    echo "banned_filenames: ${banned_cnt}"
    echo "loose_cuda_root_files: ${loose_root_cnt}"
    echo "cuda_test_docblocks: ${cu_doc_ok}/${cu_doc_tot}"
    echo "v_test_docblocks: ${v_doc_ok}/${v_doc_tot}"
    echo "es_nc_coverage: $((es_nc_cnt - es_nc_miss_cnt))/${es_nc_cnt} (missing=$(format_missing_list "${es_nc_missing}"))"
    echo "es_vision_coverage: $((es_vis_cnt - es_vis_miss_cnt))/${es_vis_cnt} (missing=$(format_missing_list "${es_vis_missing}"))"
    echo "es_all_coverage: $((es_all_cnt - es_all_miss_cnt))/${es_all_cnt} (missing=$(format_missing_list "${es_all_missing}"))"
    echo "cuda_proof_5pillar: poison=${poison_ok}/${cu_n} roofline=${roofline_ok}/${cu_n} sabotage=${sabotage_ok}/${cu_n}"
    echo "es_stub_drift: ${stub_miss_cnt}/${es_all_cnt}"
    echo "prod_cuda_swallows: nemochonk=${swallow_nc} repo_total=${swallow_total}"
    if [[ "${monoliths}" -gt 0 ]]; then
        echo "monoliths_gt_1500_loc: ${monoliths} ($(IFS=,; echo "${monolith_hits[*]}"))"
    else
        echo "monoliths_gt_1500_loc: 0"
    fi
    if [[ "${nc_tk_cnt}" -gt 0 ]]; then
        echo "nemochonk_tekken_monoliths_gt_1500: ${nc_tk_cnt} ($(IFS=,; echo "${nc_tk_hits[*]}"))"
    else
        echo "nemochonk_tekken_monoliths_gt_1500: 0"
    fi
    if [[ "${vfmt_fail_cnt}" -gt 0 || "${vfmt_err}" -ne 0 ]]; then
        echo "v_formatted_monoliths_gt_1500: ${vfmt_fail_cnt} (err=${vfmt_err}, hits=$(IFS=,; echo "${vfmt_hits[*]}"))"
    else
        echo "v_formatted_monoliths_gt_1500: 0"
    fi
    if [[ "${semi_line_cnt}" -gt "${semi_max_lines}" || "${semi_file_cnt}" -gt "${semi_max_files}" ]]; then
        echo "semi_cram_ge3: FAIL files=${semi_file_cnt}/${semi_max_files} lines=${semi_line_cnt}/${semi_max_lines} ($(format_missing_list "${semi_report}"))"
    elif [[ "${semi_line_cnt}" -gt 0 ]]; then
        echo "semi_cram_ge3: files=${semi_file_cnt}/${semi_max_files} lines=${semi_line_cnt}/${semi_max_lines} (legacy_ratchet=$(format_missing_list "${semi_report}"))"
    else
        echo "semi_cram_ge3: 0"
    fi
    if [[ "${isa_native_cnt}" -gt 0 ]]; then
        echo "portable_isa_native: FAIL count=${isa_native_cnt} ($(format_missing_list "${isa_native_hits}"))"
    else
        echo "portable_isa_native: 0"
    fi
    if [[ "${zmm_status}" == "FAIL" ]]; then
        if [[ "${zmm_cnt}" -gt 0 ]]; then
            echo "portable_isa_zmm: FAIL count=${zmm_cnt} (sample=${zmm_sample})"
        else
            echo "portable_isa_zmm: FAIL (${zmm_note})"
        fi
    elif [[ "${zmm_status}" == "SKIP" ]]; then
        echo "portable_isa_zmm: SKIP (${zmm_note})"
    else
        echo "portable_isa_zmm: 0"
    fi

    if [[ "${strict_mode}" -eq 1 ]]; then
        local failures=()
        [[ "${banned_cnt}" -gt 0 ]] && failures+=("banned_filenames=${banned_cnt}")
        [[ "${loose_root_cnt}" -gt 0 ]] && failures+=("loose_cuda_root_files=${loose_root_cnt}")
        [[ "${cu_doc_tot}" -eq 0 || "${cu_doc_ok}" -ne "${cu_doc_tot}" ]] && failures+=("cuda_test_docblocks=${cu_doc_ok}/${cu_doc_tot}")
        [[ "${v_doc_tot}" -eq 0 || "${v_doc_ok}" -ne "${v_doc_tot}" ]] && failures+=("v_test_docblocks=${v_doc_ok}/${v_doc_tot}")
        [[ "${es_all_cnt}" -eq 0 || "${es_all_miss_cnt}" -gt 0 ]] && failures+=("es_all_coverage=$((es_all_cnt - es_all_miss_cnt))/${es_all_cnt}")
        [[ "${cu_n}" -eq 0 || "${poison_ok}" -ne "${cu_n}" || "${roofline_ok}" -ne "${cu_n}" || "${sabotage_ok}" -ne "${cu_n}" ]] && failures+=("cuda_proof_5pillar=poison:${poison_ok}/${cu_n},roofline:${roofline_ok}/${cu_n},sabotage:${sabotage_ok}/${cu_n}")
        [[ "${stub_miss_cnt}" -gt 0 ]] && failures+=("es_stub_drift=${stub_miss_cnt}/${es_all_cnt}")
        [[ "${swallow_nc}" -ne 0 || "${swallow_total}" -ne 0 ]] && failures+=("prod_cuda_swallows=nemochonk:${swallow_nc},repo_total:${swallow_total}")
        [[ "${monoliths}" -ne 0 ]] && failures+=("monoliths_gt_1500_loc=${monoliths}")
        [[ "${nc_tk_cnt}" -ne 0 ]] && failures+=("nemochonk_tekken_monoliths_gt_1500=${nc_tk_cnt}")
        [[ "${vfmt_fail_cnt}" -ne 0 || "${vfmt_err}" -ne 0 ]] && failures+=("v_formatted_monoliths_gt_1500=${vfmt_fail_cnt}(err=${vfmt_err})")
        [[ "${semi_line_cnt}" -gt "${semi_max_lines}" || "${semi_file_cnt}" -gt "${semi_max_files}" ]] && failures+=("semi_cram_ge3=files:${semi_file_cnt}/${semi_max_files},lines:${semi_line_cnt}/${semi_max_lines}")
        [[ "${isa_native_cnt}" -gt 0 ]] && failures+=("portable_isa_native=${isa_native_cnt}")
        [[ "${zmm_status}" == "FAIL" ]] && failures+=("portable_isa_zmm=${zmm_cnt:-fail}(${zmm_note:-zmm})")
        if [[ "${#failures[@]}" -gt 0 ]]; then
            local fstr=""
            local i
            for ((i = 0; i < ${#failures[@]}; i++)); do
                [[ "${i}" -gt 0 ]] && fstr+="; "
                fstr+="${failures[${i}]}"
            done
            echo "STRICT_FAILURES: ${fstr}" >&2
            return 1
        fi
    fi
    return 0
}

