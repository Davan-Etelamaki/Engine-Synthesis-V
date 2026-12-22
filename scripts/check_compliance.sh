#!/usr/bin/env bash
# check_compliance.sh — Strict-by-default compliance scorecard for Engine-Synthesis-V.
# Runs scripts/check_gpu_contracts.sh plus sibling wiring/coverage/monolith/hygiene gates
# in parallel and reports mechanical repo-health metrics.
# Pure bash/awk/grep implementation (zero dynamic scripting interpreters).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/lib/process_bench.sh"

REPO_ROOT="${DEFAULT_REPO_ROOT}"
REPO_OVERRIDE=0
STRICT=1
STATIC_ONLY=0
SELF_TEST=0
COMPLIANCE_TMP_PATHS=()

cleanup_compliance_tmp() {
    local p
    for p in "${COMPLIANCE_TMP_PATHS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
}
trap 'cleanup_compliance_tmp' EXIT

usage() {
    cat <<'EOF'
Usage: check_compliance.sh [--repo <path>] [--warn-only] [--strict] [--self-test]

Options:
  --repo <path>   Repository root to inspect (default: parent of scripts/)
  --warn-only     Report metrics and gate results without exiting non-zero
  --strict        No-op alias (strict enforcement is now the default)
  --static-only   Allow missing bin/engine-synthesis on x86_64 (rejected by deploy)
  --self-test     Run clean positive-control + sabotaged negative-control proofs
  -h, --help      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            REPO_ROOT="${2:-}"
            [[ -n "${REPO_ROOT}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_OVERRIDE=1
            shift 2 ;;
        --warn-only) STRICT=0
            shift ;;
        --strict) STRICT=1
            shift ;;
        --static-only) STATIC_ONLY=1
            shift ;;
        --self-test) SELF_TEST=1
            shift ;;
        -h|--help) usage
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

run_sibling_gate() {
    local target_repo="$1"
    local label="$2"
    local rel_script="$3"
    local allow_skip="$4"
    local script_path="${target_repo}/${rel_script}"

    if [[ ! -f "${script_path}" ]]; then
        if [[ "${allow_skip}" -eq 1 ]]; then
            echo "${label}: SKIP (absent in --repo fixture: ${rel_script})"
            return 0
        fi
        echo "${label}: MISSING (${script_path})" >&2
        return 1
    fi

    local out=""
    local rc=0
    set +e
    out="$(bash "${script_path}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "${label}: PASS"
        return 0
    fi
    echo "${label}: FAIL (rc=${rc})"
    printf '%s\n' "${out}" | tail -n 20 >&2
    return 1
}

format_missing_list() {
    local items="$1"
    if [[ -z "${items}" ]]; then
        echo "none"
        return 0
    fi
    local cnt
    cnt="$(printf '%s\n' "${items}" | wc -l | tr -d ' ')"
    if [[ "${cnt}" -le 10 ]]; then
        printf '%s\n' "${items}" | paste -sd ',' -
    else
        local sample
        sample="$(printf '%s\n' "${items}" | head -n 5 | paste -sd ',' -)"
        echo "${cnt} (sample: ${sample})"
    fi
}

run_scorecard_scan() {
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
            zmm_status="SKIP"; zmm_note="absent:bin/engine-synthesis"
        else
            zmm_status="FAIL"; zmm_note="absent:bin/engine-synthesis"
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
        cu_calls="$(grep '^CALL:' <<< "${pillar_out}" | sed 's/^CALL://' | sort -u || true)"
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
        es_nc_decls="$(grep '^es_nc_' <<< "${es_decls}" || true)"
        if [[ -n "${es_nc_decls}" ]]; then
            es_nc_cnt="$(printf '%s\n' "${es_nc_decls}" | wc -l | tr -d ' ')"
            es_nc_missing="$(comm -23 <(printf '%s\n' "${es_nc_decls}") <(printf '%s\n' "${cu_calls}"))"
            [[ -n "${es_nc_missing}" ]] && es_nc_miss_cnt="$(printf '%s\n' "${es_nc_missing}" | wc -l | tr -d ' ')"
        fi
        es_vis_decls="$(grep '^es_vision_' <<< "${es_decls}" || true)"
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
            function count_code_semis(line, is_sh,    i, n, ch, nxt, semis, in_sq, in_dq, in_for_hdr, for_pd, word, last_kw, prev_ch) {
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
                    if (is_sh && ch == "#") {
                        prev_ch = (i > 1) ? substr(line, i - 1, 1) : " "
                        if (word == "" && prev_ch ~ /[ \t;()&|]/) break
                    }
                    if (!is_sh && ch == "/" && nxt == "/") break
                    if (!is_sh && ch == "/" && nxt == "*") {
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
            FNR == 1 {
                in_block = 0
                is_sh = (FILENAME ~ /\.sh$/) ? 1 : 0
                rel = FILENAME
                if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            }
            {
                if (in_block) {
                    if (index($0, "*/") == 0) next
                } else if (is_sh || index($0, "/*") == 0) {
                    p = index($0, ";")
                    if (p == 0) next
                    rest = substr($0, p + 1)
                    p = index(rest, ";")
                    if (p == 0 || index(substr(rest, p + 1), ";") == 0) next
                }
                raw = $0
                sub(/\r$/, "", raw)
                if (count_code_semis(raw, is_sh) >= 3) {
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
        semi_report="$(grep '^FILE:' <<< "${semi_out}" | sed 's/^FILE://' | sort || true)"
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
        isa_native_hits="$(grep '^HIT:' <<< "${isa_out}" | sed 's/^HIT://' | sort || true)"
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

run_scorecard() {
    local target_repo="$1" strict_mode="$2" repo_override="$3"
    if [[ ! -d "${target_repo}" ]]; then
        echo "ERROR: repo root does not exist: ${target_repo}" >&2
        return 1
    fi
    target_repo="$(cd "${target_repo}" && pwd)"
    pb_init "check_compliance" 60
    echo "=== check_compliance.sh ==="
    echo "Repo: ${target_repo}"
    if [[ "${strict_mode}" -eq 1 ]]; then
        echo "Mode: strict (default)"
    else
        echo "Mode: warn-only"
    fi
    local allow_sibling_skip=0
    if [[ "${repo_override}" -eq 1 && "${target_repo}" != "${DEFAULT_REPO_ROOT}" ]]; then allow_sibling_skip=1; fi
    local work_dir
    work_dir="$(mktemp -d)"
    COMPLIANCE_TMP_PATHS+=("${work_dir}")
    # Run gpu_contracts_gate, all 11 sibling gates, and scorecard scan in parallel.
    echo "coverage_gate: execution-backed verification runs via scripts/check_full_coverage_gate.sh in Makefile build:"
    local gate_script="${target_repo}/scripts/check_gpu_contracts.sh"
    (
        local _rc=0 _out="" _t0
        _t0="$(_pb_now_ms)"
        if [[ ! -f "${gate_script}" ]]; then
            echo "gpu_contracts_gate: MISSING (${gate_script})" >&2
            _rc=1
        else
            set +e
            _out="$(bash "${gate_script}" 2>&1)"
            _rc=$?
            set -e
            if [[ "${_rc}" -eq 0 ]]; then
                echo "gpu_contracts_gate: PASS"
            else
                echo "gpu_contracts_gate: FAIL (rc=${_rc})"
                printf '%s\n' "${_out}" | tail -n 20 >&2
            fi
        fi
        printf '%d\n' "$(( $(_pb_now_ms) - _t0 ))" > "${work_dir}/gate.ms"
        printf '%d\n' "${_rc}" > "${work_dir}/gate.rc"
    ) > "${work_dir}/gate.out" 2> "${work_dir}/gate.err" &
    local pid_gate=$!
    local sib_specs=(
        "sib1:zero_unwired_gate:scripts/check_zero_unwired.sh"
        "sib2:symbol_coverage_gate:scripts/check_symbol_coverage.sh"
        "sib3:no_monoliths_gate:scripts/check_no_monoliths.sh"
        "sib4:public_hygiene_gate:scripts/check_public_hygiene.sh"
        "sib5:diffusion_parity_gate:scripts/gates/diffusion_parity_gates.sh"
        "sib6:lifetime_handles_gate:scripts/gates/check_lifetime_and_handles.sh"
        "sib7:security_tool_gate:scripts/gates/security_and_tool_gates.sh"
        "sib8:agentic_safety_gate:scripts/gates/agentic_safety_gates.sh"
        "sib9:process_efficiency_gate:scripts/gates/process_efficiency_gate.sh"
        "sib10:escape_rca_gate:scripts/gates/escape_rca_gates.sh"
        "sib11:test_integrity_gate:scripts/gates/test_integrity_gate.sh"
    )
    local sib_pids=() sib_keys=() sib_labels=() spec key label rel
    for spec in "${sib_specs[@]}"; do
        IFS=':' read -r key label rel <<< "${spec}"
        sib_keys+=("${key}")
        sib_labels+=("${label}")
        (
            local _rc=0 _t0
            _t0="$(_pb_now_ms)"
            if run_sibling_gate "${target_repo}" "${label}" "${rel}" "${allow_sibling_skip}"; then
                _rc=0
            else
                _rc=$?
            fi
            printf '%d\n' "$(( $(_pb_now_ms) - _t0 ))" > "${work_dir}/${key}.ms"
            printf '%d\n' "${_rc}" > "${work_dir}/${key}.rc"
        ) > "${work_dir}/${key}.out" 2> "${work_dir}/${key}.err" &
        sib_pids+=($!)
    done
    (
        local _rc=0 _scan_t0
        _scan_t0="$(_pb_now_ms)"
        if run_scorecard_scan "${target_repo}" "${strict_mode}"; then
            _rc=0
        else
            _rc=$?
        fi
        printf '%d\n' "$(( $(_pb_now_ms) - _scan_t0 ))" > "${work_dir}/scan.ms"
        printf '%d\n' "${_rc}" > "${work_dir}/scan.rc"
    ) > "${work_dir}/scan.out" 2> "${work_dir}/scan.err" &
    local pid_scan=$!
    set +e
    wait "${pid_gate}" "${sib_pids[@]}" "${pid_scan}"
    set -e
    local j
    for j in gate "${sib_keys[@]}" scan; do
        [[ -s "${work_dir}/${j}.out" ]] && cat "${work_dir}/${j}.out"
        [[ -s "${work_dir}/${j}.err" ]] && cat "${work_dir}/${j}.err" >&2
    done
    local gate_rc=1 scan_rc=1 sibling_rc=0 _src=1 _ms=0 first_fail="" idx=0
    [[ -f "${work_dir}/gate.rc" ]] && gate_rc="$(<"${work_dir}/gate.rc")"
    [[ -f "${work_dir}/gate.ms" ]] && _ms="$(<"${work_dir}/gate.ms")"
    pb_record_stage_ms "gpu_contracts_gate" "${_ms}" "$([[ "${gate_rc}" -eq 0 ]] && echo ok || echo fail)"
    [[ "${gate_rc}" -ne 0 && -z "${first_fail}" ]] && first_fail="gpu_contracts_gate"
    for key in "${sib_keys[@]}"; do
        _src=1
        _ms=0
        [[ -f "${work_dir}/${key}.rc" ]] && _src="$(<"${work_dir}/${key}.rc")"
        [[ -f "${work_dir}/${key}.ms" ]] && _ms="$(<"${work_dir}/${key}.ms")"
        label="${sib_labels[${idx}]}"
        pb_record_stage_ms "${label}" "${_ms}" "$([[ "${_src}" -eq 0 ]] && echo ok || echo fail)"
        if [[ "${_src}" -ne 0 ]]; then
            sibling_rc=1
            [[ -z "${first_fail}" ]] && first_fail="${label}"
        fi
        idx=$((idx + 1))
    done
    _ms=0
    [[ -f "${work_dir}/scan.rc" ]] && scan_rc="$(<"${work_dir}/scan.rc")"
    [[ -f "${work_dir}/scan.ms" ]] && _ms="$(<"${work_dir}/scan.ms")"
    pb_record_stage_ms "scorecard_scan" "${_ms}" "$([[ "${scan_rc}" -eq 0 ]] && echo ok || echo fail)"
    [[ "${scan_rc}" -ne 0 && -z "${first_fail}" ]] && first_fail="scorecard_scan"
    rm -rf "${work_dir}"
    [[ -n "${first_fail}" ]] && pb_set_defect_origin "${first_fail}"
    if [[ "${strict_mode}" -eq 0 && "${scan_rc}" -ne 0 ]]; then
        pb_finish "RED"
        echo "VERDICT: RED (scorecard crash scan_rc=${scan_rc})" >&2
        return 1
    fi
    if [[ "${gate_rc}" -ne 0 || "${sibling_rc}" -ne 0 || "${scan_rc}" -ne 0 ]]; then
        if [[ "${strict_mode}" -eq 1 ]]; then
            pb_finish "RED"
            echo "VERDICT: RED (gate_rc=${gate_rc}, sibling_rc=${sibling_rc}, strict_rc=${scan_rc})" >&2
            return 1
        fi
        pb_finish "WARN"
        echo "VERDICT: WARN (warn-only; gate_rc=${gate_rc}, sibling_rc=${sibling_rc}, strict_rc=${scan_rc})"
        return 0
    fi
    pb_finish "GREEN"
    if [[ "${strict_mode}" -eq 1 ]]; then
        echo "VERDICT: GREEN (contracts + sibling gates + strict scorecard passed)"
    else
        echo "VERDICT: GREEN (warn-only inspection; all gates passed)"
    fi
    return 0
}

run_self_test() {
    export ESV_PROCESS_BENCH_DISABLE=1
    local tmp_dir
    tmp_dir="$(mktemp -d)"
    COMPLIANCE_TMP_PATHS+=("${tmp_dir}")

    local self_bin="${BASH_SOURCE[0]}"
    local clean="${tmp_dir}/clean"
    mkdir -p \
        "${clean}/scripts" \
        "${clean}/kernels/include/es_kernels" \
        "${clean}/kernels/cuda" \
        "${clean}/tests/cuda/ops" \
        "${clean}/src/ops" \
        "${clean}/src/model"

    cat > "${clean}/scripts/check_gpu_contracts.sh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    chmod +x "${clean}/scripts/check_gpu_contracts.sh"

    cat > "${clean}/kernels/include/es_kernels.h" <<'EOF'
#ifndef ES_KERNELS_H
#define ES_KERNELS_H
int es_nc_clean_op_f16(int n);
int es_vision_clean_op_f16(int n);
#endif
EOF
    cat > "${clean}/kernels/include/es_kernels/ops.h" <<'EOF'
int es_ops_clean_op_f16(int n);
EOF
    cat > "${clean}/kernels/cuda/es_stub.c" <<'EOF'
int es_nc_clean_op_f16(int n) { return n; }
int es_vision_clean_op_f16(int n) { return n; }
int es_ops_clean_op_f16(int n) { return n; }
EOF
    cat > "${clean}/tests/cuda/ops/test_clean_ops.cu" <<'EOF'
// Scope: Self-test ops fixture with real executable 5-pillar checks.
int main() {
    float poison = 0.0f;
    float canary = 1.0f;
    int bytes = 2 * 1;
    int guard_ok = (canary == 1.0f && poison == 0.0f && bytes == 2) ? 1 : 0;
    return (es_nc_clean_op_f16(1) + es_vision_clean_op_f16(1) + es_ops_clean_op_f16(1) == 3 && guard_ok) ? 0 : 1;
}
EOF
    cat > "${clean}/src/model/nemochonk.v" <<'EOF'
module model
pub fn ok_nc() int { return 0 }
EOF
    cat > "${clean}/src/ops/ops_test.v" <<'EOF'
// Scope: Self-test V fixture.
// Test files may mention -march=native in non-prod scope control.
module ops
fn test_ok() { assert 1 + 1 == 2 }
EOF
    cat > "${clean}/Makefile" <<'EOF'
# Never use -march=native or -mtune=native in portable builds.
CFLAGS := -O3 -march=x86-64-v3
EOF
    cat > "${clean}/src/ops/ok.v" <<'EOF'
module ops
// Comment mentioning -march=native must not trip gate.
/* Block comment mentioning -mtune=native must not trip gate. */
pub fn portable_ok() int { return 0 }
EOF

    local clean_out
    if ! clean_out="$(bash "${self_bin}" --repo "${clean}" 2>&1)"; then
        echo "SELF-TEST FAIL: clean fixture failed under default strict mode:" >&2
        printf '%s\n' "${clean_out}" >&2
        return 1
    fi

    local key
    for key in \
        banned_filenames \
        loose_cuda_root_files \
        cuda_test_docblocks \
        v_test_docblocks \
        es_nc_coverage \
        es_vision_coverage \
        es_all_coverage \
        cuda_proof_5pillar \
        es_stub_drift \
        prod_cuda_swallows \
        monoliths_gt_1500_loc \
        nemochonk_tekken_monoliths_gt_1500 \
        portable_isa_native \
        portable_isa_zmm; do
        if ! grep -q "^${key}:" <<< "${clean_out}"; then
            echo "SELF-TEST FAIL: clean output missing scorecard key '${key}'" >&2
            return 1
        fi
    done

    if ! bash "${self_bin}" --repo "${clean}" --strict >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: clean fixture failed under --strict alias" >&2
        return 1
    fi

    # Sabotage 1: banned filename
    local sab_banned="${tmp_dir}/sab_banned"
    cp -r "${clean}" "${sab_banned}"
    cat > "${sab_banned}/tests/cuda/ops/test_wave99_bad.cu" <<'EOF'
// Scope: Sabotage fixture.
// Roofline: bytes = 0. NaN poison + canary.
int main() { return 0; }
EOF
    local sab_banned_out
    set +e
    sab_banned_out="$(bash "${self_bin}" --repo "${sab_banned}" 2>&1)"
    local sab_banned_rc=$?
    set -e
    if [[ "${sab_banned_rc}" -eq 0 ]] || ! grep -q '^banned_filenames: 1$' <<< "${sab_banned_out}"; then
        echo "SELF-TEST FAIL: banned filename sabotage did not fire RED under default mode (rc=${sab_banned_rc})" >&2
        printf '%s\n' "${sab_banned_out}" >&2
        return 1
    fi
    if ! bash "${self_bin}" --repo "${sab_banned}" --warn-only >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --warn-only did not exit 0 on banned filename sabotage" >&2
        return 1
    fi

    # Sabotage 2: missing check_gpu_contracts.sh gate
    local sab_nogate="${tmp_dir}/sab_nogate"
    cp -r "${clean}" "${sab_nogate}"
    rm -f "${sab_nogate}/scripts/check_gpu_contracts.sh"
    local sab_nogate_out
    set +e
    sab_nogate_out="$(bash "${self_bin}" --repo "${sab_nogate}" 2>&1)"
    local sab_nogate_rc=$?
    set -e
    if [[ "${sab_nogate_rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: missing gate sabotage did not fire RED" >&2
        printf '%s\n' "${sab_nogate_out}" >&2
        return 1
    fi

    # Sabotage 3: nemochonk file > 1500 LOC
    local sab_mono="${tmp_dir}/sab_mono"
    cp -r "${clean}" "${sab_mono}"
    awk 'BEGIN { for (i = 0; i < 1501; i++) print "// nemochonk bloat" }' > "${sab_mono}/src/model/nemochonk_bloat_test.v"
    local sab_mono_out
    set +e
    sab_mono_out="$(bash "${self_bin}" --repo "${sab_mono}" 2>&1)"
    local sab_mono_rc=$?
    set -e
    if [[ "${sab_mono_rc}" -eq 0 ]] \
        || ! grep -q '^nemochonk_tekken_monoliths_gt_1500: 1 (src/model/nemochonk_bloat_test.v:1501)$' <<< "${sab_mono_out}" \
        || ! grep -q '^monoliths_gt_1500_loc: 1 (src/model/nemochonk_bloat_test.v:1501)$' <<< "${sab_mono_out}"; then
        echo "SELF-TEST FAIL: nemochonk monolith sabotage did not fire RED (rc=${sab_mono_rc})" >&2
        printf '%s\n' "${sab_mono_out}" >&2
        return 1
    fi

    # Sabotage 4a-4f: expanded monolith scan across .c, .cuh, .h, *_test.v, tests/cuda/*.cu, scripts/*.sh
    local idx=0
    local rel_target
    for rel_target in \
        "kernels/cuda/es_bloat_stub.c" \
        "kernels/cuda/es_bloat.cuh" \
        "kernels/include/es_kernels/bloat.h" \
        "src/ops/ops_bloat_test.v" \
        "tests/cuda/ops/test_bloat.cu" \
        "scripts/bloat_helper.sh"; do
        idx=$((idx + 1))
        local sab_ext="${tmp_dir}/sab_ext_${idx}"
        cp -r "${clean}" "${sab_ext}"
        local comment_pfx="//"
        [[ "${rel_target}" == *.sh ]] && comment_pfx="#"
        awk -v pfx="${comment_pfx}" 'BEGIN { for (i = 0; i < 1501; i++) print pfx " bloat" }' > "${sab_ext}/${rel_target}"
        local sab_ext_out
        set +e
        sab_ext_out="$(bash "${self_bin}" --repo "${sab_ext}" 2>&1)"
        local sab_ext_rc=$?
        set -e
        if [[ "${sab_ext_rc}" -eq 0 ]] || ! grep -q "^monoliths_gt_1500_loc: 1 (${rel_target}:1501)$" <<< "${sab_ext_out}"; then
            echo "SELF-TEST FAIL: expanded monolith sabotage failed for ${rel_target} (rc=${sab_ext_rc})" >&2
            printf '%s\n' "${sab_ext_out}" >&2
            return 1
        fi
    done

    # Sabotage 5: failing sibling gate (zero_unwired_gate)
    local sab_sib="${tmp_dir}/sab_sib"
    cp -r "${clean}" "${sab_sib}"
    cat > "${sab_sib}/scripts/check_zero_unwired.sh" <<'EOF'
#!/usr/bin/env bash
echo "simulated unwired failure" >&2
exit 1
EOF
    chmod +x "${sab_sib}/scripts/check_zero_unwired.sh"
    local sab_sib_out
    set +e
    sab_sib_out="$(bash "${self_bin}" --repo "${sab_sib}" 2>&1)"
    local sab_sib_rc=$?
    set -e
    if [[ "${sab_sib_rc}" -eq 0 ]] || ! grep -q '^zero_unwired_gate: FAIL (rc=1)$' <<< "${sab_sib_out}"; then
        echo "SELF-TEST FAIL: sibling gate failure did not fire RED (rc=${sab_sib_rc})" >&2
        printf '%s\n' "${sab_sib_out}" >&2
        return 1
    fi
    if ! bash "${self_bin}" --repo "${sab_sib}" --warn-only >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --warn-only did not exit 0 on sibling gate failure" >&2
        return 1
    fi

    # Sabotage 6: failing public_hygiene_gate sibling
    local sab_hyg="${tmp_dir}/sab_hyg"
    cp -r "${clean}" "${sab_hyg}"
    cat > "${sab_hyg}/scripts/check_public_hygiene.sh" <<'EOF'
#!/usr/bin/env bash
echo "simulated hygiene failure" >&2
exit 1
EOF
    chmod +x "${sab_hyg}/scripts/check_public_hygiene.sh"
    local sab_hyg_out
    set +e
    sab_hyg_out="$(bash "${self_bin}" --repo "${sab_hyg}" 2>&1)"
    local sab_hyg_rc=$?
    set -e
    if [[ "${sab_hyg_rc}" -eq 0 ]] || ! grep -q '^public_hygiene_gate: FAIL (rc=1)$' <<< "${sab_hyg_out}"; then
        echo "SELF-TEST FAIL: public_hygiene_gate failure did not fire RED (rc=${sab_hyg_rc})" >&2
        printf '%s\n' "${sab_hyg_out}" >&2
        return 1
    fi

    # Sabotage 7: failing diffusion_parity_gate sibling
    local sab_diff="${tmp_dir}/sab_diff"
    cp -r "${clean}" "${sab_diff}"
    mkdir -p "${sab_diff}/scripts/gates"
    cat > "${sab_diff}/scripts/gates/diffusion_parity_gates.sh" <<'EOF'
#!/usr/bin/env bash
echo "simulated diffusion parity failure" >&2
exit 1
EOF
    chmod +x "${sab_diff}/scripts/gates/diffusion_parity_gates.sh"
    local sab_diff_out
    set +e
    sab_diff_out="$(bash "${self_bin}" --repo "${sab_diff}" 2>&1)"
    local sab_diff_rc=$?
    set -e
    if [[ "${sab_diff_rc}" -eq 0 ]] || ! grep -q '^diffusion_parity_gate: FAIL (rc=1)$' <<< "${sab_diff_out}"; then
        echo "SELF-TEST FAIL: diffusion_parity_gate failure did not fire RED (rc=${sab_diff_rc})" >&2
        printf '%s\n' "${sab_diff_out}" >&2
        return 1
    fi

    # Scope positive control: non-NemoChonk src/tokenizer/bpe.v > 1500 LOC
    local scope_bpe="${tmp_dir}/scope_bpe"
    cp -r "${clean}" "${scope_bpe}"
    mkdir -p "${scope_bpe}/src/tokenizer"
    awk 'BEGIN { for (i = 0; i < 1777; i++) print "// bpe filler" }' > "${scope_bpe}/src/tokenizer/bpe.v"
    local scope_bpe_warn_out
    if ! scope_bpe_warn_out="$(bash "${self_bin}" --repo "${scope_bpe}" --warn-only 2>&1)" \
        || ! grep -q '^nemochonk_tekken_monoliths_gt_1500: 0$' <<< "${scope_bpe_warn_out}" \
        || ! grep -q '^monoliths_gt_1500_loc: 1 (src/tokenizer/bpe.v:1777)$' <<< "${scope_bpe_warn_out}"; then
        echo "SELF-TEST FAIL: scope control failed for src/tokenizer/bpe.v under --warn-only" >&2
        printf '%s\n' "${scope_bpe_warn_out}" >&2
        return 1
    fi
    set +e
    bash "${self_bin}" --repo "${scope_bpe}" >/dev/null 2>&1
    local scope_bpe_strict_rc=$?
    set -e
    if [[ "${scope_bpe_strict_rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: bpe.v at 1777 LOC did not exit non-zero under default strict mode" >&2
        return 1
    fi

    # Sabotage 8: crammed .v file (raw <= 1500, > 1300, v fmt > 1500)
    local sab_vfmt="${tmp_dir}/sab_vfmt"
    cp -r "${clean}" "${sab_vfmt}"
    mkdir -p "${sab_vfmt}/src/ops"
    awk 'BEGIN {
        print "module ops"
        for (i = 0; i < 400; i++) printf "fn cram_%d() { x := 1; _ = x }\n", i
        for (i = 0; i < 905; i++) print "// filler"
    }' > "${sab_vfmt}/src/ops/cram_bad.v"
    local sab_vfmt_out
    set +e
    sab_vfmt_out="$(bash "${self_bin}" --repo "${sab_vfmt}" 2>&1)"
    local sab_vfmt_rc=$?
    set -e
    if [[ "${sab_vfmt_rc}" -eq 0 ]] || ! grep -q '^v_formatted_monoliths_gt_1500: 1 ' <<< "${sab_vfmt_out}"; then
        echo "SELF-TEST FAIL: v_formatted_monoliths_gt_1500 sabotage did not fire RED (rc=${sab_vfmt_rc})" >&2
        printf '%s\n' "${sab_vfmt_out}" >&2
        return 1
    fi

    # Sabotage 9: multi-statement semicolon cramming (>= 3 code semicolons) in .cu
    local sab_semi="${tmp_dir}/sab_semi"
    cp -r "${clean}" "${sab_semi}"
    printf 'void bad() { int a = 1%s int b = 2%s int c = 3%s (void)a%s (void)b%s (void)c%s }\n' \
        ';' ';' ';' ';' ';' ';' > "${sab_semi}/kernels/cuda/cram_bad.cu"
    local sab_semi_out
    set +e
    sab_semi_out="$(bash "${self_bin}" --repo "${sab_semi}" 2>&1)"
    local sab_semi_rc=$?
    set -e
    if [[ "${sab_semi_rc}" -eq 0 ]] || ! grep -q '^semi_cram_ge3: FAIL files=1/0 lines=1/0' <<< "${sab_semi_out}"; then
        echo "SELF-TEST FAIL: semi_cram_ge3 sabotage did not fire RED (rc=${sab_semi_rc})" >&2
        printf '%s\n' "${sab_semi_out}" >&2
        return 1
    fi

    # Sabotage 10a: -march=native in Makefile
    local sab_isa_mk="${tmp_dir}/sab_isa_mk"
    cp -r "${clean}" "${sab_isa_mk}"
    printf 'CFLAGS += -march=native\n' > "${sab_isa_mk}/Makefile"
    local sab_isa_mk_out
    set +e
    sab_isa_mk_out="$(bash "${self_bin}" --repo "${sab_isa_mk}" 2>&1)"
    local sab_isa_mk_rc=$?
    set -e
    if [[ "${sab_isa_mk_rc}" -eq 0 ]] || ! grep -q '^portable_isa_native: FAIL count=1 (Makefile:1)$' <<< "${sab_isa_mk_out}"; then
        echo "SELF-TEST FAIL: Makefile -march=native sabotage did not fire RED (rc=${sab_isa_mk_rc})" >&2
        printf '%s\n' "${sab_isa_mk_out}" >&2
        return 1
    fi

    # Sabotage 10b: -mtune=native in non-test src/ file
    local sab_isa_src="${tmp_dir}/sab_isa_src"
    cp -r "${clean}" "${sab_isa_src}"
    printf 'module ops\n#flag -mtune=native\n' > "${sab_isa_src}/src/ops/bad.v"
    local sab_isa_src_out
    set +e
    sab_isa_src_out="$(bash "${self_bin}" --repo "${sab_isa_src}" 2>&1)"
    local sab_isa_src_rc=$?
    set -e
    if [[ "${sab_isa_src_rc}" -eq 0 ]] || ! grep -q '^portable_isa_native: FAIL count=1 (src/ops/bad.v:2)$' <<< "${sab_isa_src_out}"; then
        echo "SELF-TEST FAIL: src/ -mtune=native sabotage did not fire RED (rc=${sab_isa_src_rc})" >&2
        printf '%s\n' "${sab_isa_src_out}" >&2
        return 1
    fi

    # Sabotage 10c/10d + positive control: x86_64 bin/engine-synthesis %zmm check via mock objdump
    if [[ "$(uname -m 2>/dev/null || echo unknown)" == "x86_64" ]]; then
        local isa_bin_repo="${tmp_dir}/isa_bin_repo"
        cp -r "${clean}" "${isa_bin_repo}"
        mkdir -p "${isa_bin_repo}/bin" "${tmp_dir}/mock_ok" "${tmp_dir}/mock_zmm" "${tmp_dir}/mock_err"
        : > "${isa_bin_repo}/bin/engine-synthesis"
        printf '#!/usr/bin/env bash\necho "  1000:\tc5 fc 28 c1\tvmovaps %%ymm1,%%ymm0"\n' > "${tmp_dir}/mock_ok/objdump"
        printf '#!/usr/bin/env bash\necho "  1000:\t62 f1 7c 48 28 c1\tvmovaps %%zmm1,%%zmm0"\n' > "${tmp_dir}/mock_zmm/objdump"
        printf '#!/usr/bin/env bash\necho "bad binary" >&2\nexit 1\n' > "${tmp_dir}/mock_err/objdump"
        chmod +x "${tmp_dir}/mock_ok/objdump" "${tmp_dir}/mock_zmm/objdump" "${tmp_dir}/mock_err/objdump"
        local bin_ok_out bin_zmm_out bin_err_out bin_zmm_rc=0 bin_err_rc=0
        if ! bin_ok_out="$(PATH="${tmp_dir}/mock_ok:${PATH}" bash "${self_bin}" --repo "${isa_bin_repo}" 2>&1)" \
            || ! grep -q '^portable_isa_zmm: 0$' <<< "${bin_ok_out}"; then
            echo "SELF-TEST FAIL: portable_isa_zmm clean AVX2 mock did not pass" >&2
            printf '%s\n' "${bin_ok_out}" >&2
            return 1
        fi
        set +e
        bin_zmm_out="$(PATH="${tmp_dir}/mock_zmm:${PATH}" bash "${self_bin}" --repo "${isa_bin_repo}" 2>&1)"
        bin_zmm_rc=$?
        bin_err_out="$(PATH="${tmp_dir}/mock_err:${PATH}" bash "${self_bin}" --repo "${isa_bin_repo}" 2>&1)"
        bin_err_rc=$?
        set -e
        if [[ "${bin_zmm_rc}" -eq 0 ]] || ! grep -q '^portable_isa_zmm: FAIL count=1 ' <<< "${bin_zmm_out}"; then
            echo "SELF-TEST FAIL: portable_isa_zmm %zmm sabotage did not fire RED (rc=${bin_zmm_rc})" >&2
            printf '%s\n' "${bin_zmm_out}" >&2
            return 1
        fi
        if [[ "${bin_err_rc}" -eq 0 ]] || ! grep -q '^portable_isa_zmm: FAIL (objdump_rc=1)$' <<< "${bin_err_out}"; then
            echo "SELF-TEST FAIL: portable_isa_zmm objdump error did not fire RED (rc=${bin_err_rc})" >&2
            printf '%s\n' "${bin_err_out}" >&2
            return 1
        fi
    fi

    # Rule 28 gate self-tests (live-model matrix gate + plateau scorecard validator)
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/verify_live_models_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: verify_live_models_gate.sh --self-test failed" >&2
        bash "${DEFAULT_REPO_ROOT}/scripts/gates/verify_live_models_gate.sh" --self-test || true
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_plateau_scorecard.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: check_plateau_scorecard.sh --self-test failed" >&2
        bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_plateau_scorecard.sh" --self-test || true
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_lifetime_and_handles.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: check_lifetime_and_handles.sh --self-test failed" >&2
        bash "${DEFAULT_REPO_ROOT}/scripts/gates/check_lifetime_and_handles.sh" --self-test || true
        return 1
    fi

    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/security_and_tool_gates.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: security_and_tool_gates.sh --self-test failed" >&2
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/agentic_safety_gates.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: agentic_safety_gates.sh --self-test failed" >&2
        return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/escape_rca_gates.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: escape_rca_gates.sh --self-test failed" >&2; return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/review_receipt_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: review_receipt_gate.sh --self-test failed" >&2; return 1
    fi
    if ! bash "${DEFAULT_REPO_ROOT}/scripts/gates/test_integrity_gate.sh" --self-test >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: test_integrity_gate.sh --self-test failed" >&2; return 1
    fi
    # C4 sabotage: comment-only 5-pillar markers must fail RED
    local sab_c4="${tmp_dir}/sab_c4"; cp -r "${clean}" "${sab_c4}"
    printf '// NaN poison + OOB canary + sabotage\n// bytes = 2 * n;\nint main(){return es_nc_clean_op_f16(1)+es_vision_clean_op_f16(1)+es_ops_clean_op_f16(1)==3?0:1;}\n' > "${sab_c4}/tests/cuda/ops/test_clean_ops.cu"
    if bash "${self_bin}" --repo "${sab_c4}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: comment-only 5-pillar sabotage did not fire RED" >&2; return 1
    fi
    echo "=== check_compliance.sh --self-test ==="
    echo "  [PASS] Positive control (clean fixture default strict + --strict alias): GREEN, all 14 scorecard keys present"
    echo "  [PASS] Sabotage 1 (banned filename test_wave99_bad.cu): default RED, --warn-only exit 0"
    echo "  [PASS] Sabotage 2 (missing scripts/check_gpu_contracts.sh): fired RED"
    echo "  [PASS] Sabotage 3 (src/model/nemochonk_bloat_test.v at 1501 LOC): fired RED (both monolith counters = 1)"
    echo "  [PASS] Sabotage 4a-4f (1501 LOC .c, .cuh, .h, *_test.v, tests/cuda/*.cu, scripts/*.sh): all 6 fired RED"
    echo "  [PASS] Sabotage 5 (failing sibling check_zero_unwired.sh): default RED, --warn-only exit 0"
    echo "  [PASS] Sabotage 6 (failing sibling check_public_hygiene.sh): default RED"
    echo "  [PASS] Sabotage 7 (failing sibling diffusion_parity_gates.sh): default RED"
    echo "  [PASS] Sabotage 8 (crammed .v raw<=1500 but v fmt>1500): default RED"
    echo "  [PASS] Sabotage 9 (multi-statement semicolon cramming >=3 in .cu): default RED"
    echo "  [PASS] Sabotage 10a-10d (portable ISA: Makefile -march=native, src -mtune=native, mock objdump %zmm + rc=1, clean AVX2 pass): GREEN"
    echo "  [PASS] Rule 28/22 gates (verify_live_models_gate.sh, check_plateau_scorecard.sh, check_lifetime_and_handles.sh --self-test): GREEN"
    echo "  [PASS] Scope control (src/tokenizer/bpe.v at 1777 LOC): 0 in nemochonk_tekken_monoliths_gt_1500, 1 in monoliths_gt_1500_loc (default RED, --warn-only exit 0)"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

run_scorecard "${REPO_ROOT}" "${STRICT}" "${REPO_OVERRIDE}"
