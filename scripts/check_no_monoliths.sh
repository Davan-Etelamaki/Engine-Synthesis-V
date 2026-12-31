#!/usr/bin/env bash
set -euo pipefail
trap 'echo "[check_no_monoliths] ERR at ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${SCRIPT_DIR}/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=lib/gate_helpers/gate_cache.sh
    source "${SCRIPT_DIR}/lib/gate_helpers/gate_cache.sh"
fi
BASELINE_FILE=""
NS_BASELINE_FILE=""
TODAY_OVERRIDE=""

UMBRELLA_MAX=100
SPLIT_HDR_MAX=950
RATCHET_LIMIT=1500
NS_MAX_FILES=16
NS_MAX_LOC=12000
NS_TOOL_VERSION="check_no_monoliths_ns_v1"

usage() {
    cat <<'EOF'
Usage: check_no_monoliths.sh [--root <dir>] [--baseline <file>] [--ns-baseline <file>] [--today YYYY-MM-DD] [--self-test]
Enforces:
  1. kernels/include/es_kernels.h <= 100 lines if present (retired umbrella allowed)
  2. Every kernels/include/es_kernels/*.h <= 950 lines
  3. Zero direct `#include "es_kernels.h"` in kernels/cuda/**/*.cu or *.cuh
  4. Exact line-count ratchet <= 1500 raw lines across src, tools, web, kernels,
     tests/cuda, scripts, Makefile, and v.mod (skipping fixtures and non-code ELFs)
  5. Statement-expanded effective line count <= 1500 for non-stub .cu/.cuh/.c/.h/.sh
  6. Flat-directory namespace ratchet via es_gate_scan namespace-size
EOF
}

strip_trailing_slashes() {
    local p="$1"
    while [[ "${p}" != "/" && "${p}" == */ ]]; do
        p="${p%/}"
    done
    printf '%s\n' "${p}"
}

has_source_ext() {
    local base="${1##*/}"
    case "${base}" in
        Makefile|v.mod|*.v|*.cu|*.cuh|*.c|*.h|*.cpp|*.hpp|*.cc|*.hh|*.sh|*.bash|*.js|*.mjs|*.cjs|*.ts|*.mts|*.cts|*.tsx|*.jsx|*.html|*.htm|*.css|*.scss|*.svg|*.sql|*.yaml|*.yml|*.toml)
            return 0
            ;;
    esac
    return 1
}

is_skippable_elf() {
    local f="$1"
    if has_source_ext "${f}"; then
        return 1
    fi
    local magic=""
    magic=$(head -c 4 "${f}" 2>/dev/null | od -An -tx1 | tr -d ' \n')
    [[ "${magic}" == "7f454c46" ]]
}

# Unified NUL-delimited path emitter covering Check 4 + Check 6 roots and extensions.
emit_all_monolith_paths_nul() {
    local root="$1"
    local -a ns_args=(
        -name '*.v' -o -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h'
        -o -name '*.cpp' -o -name '*.hpp' -o -name '*.cc' -o -name '*.hh'
        -o -name '*.sh' -o -name '*.bash' -o -name '*.js' -o -name '*.mjs' -o -name '*.cjs'
        -o -name '*.ts' -o -name '*.mts' -o -name '*.cts' -o -name '*.tsx' -o -name '*.jsx'
        -o -name '*.html' -o -name '*.htm' -o -name '*.css' -o -name '*.scss' -o -name '*.svg'
        -o -name '*.sql' -o -name '*.yaml' -o -name '*.yml' -o -name '*.toml'
        -o -name 'Makefile' -o -name 'v.mod'
    )
    (
        cd "${root}"
        if [[ -d src ]]; then
            find src \( -name .git -o -path src/loader/exlr8_vectors -o -path src/loader/fitq_vectors \) -prune -o \
                -type f ! -name '.*' ! -path 'src/server/admin/admin_assets.v' ! -name '_es_*bundle*_test.v' \
                \( "${ns_args[@]}" \) -print0
        fi
        if [[ -d kernels ]]; then
            find kernels -name .git -prune -o -type f ! -name '.*' \( "${ns_args[@]}" \) -print0
        fi
        if [[ -d scripts ]]; then
            find scripts -name .git -prune -o -type f ! -name '.*' \( "${ns_args[@]}" \) -print0
        fi
        if [[ -d tools ]]; then
            find tools \( -name .git -o -path tools/goldens \) -prune -o -type f ! -name '.*' -print0
        fi
        if [[ -d web ]]; then
            find web -name .git -prune -o -type f ! -name '.*' -print0
        fi
        if [[ -d tests/cuda ]]; then
            find tests/cuda -type f ! -name '.*' \( -name '*.cu' -o -name '*.cuh' \) -print0
        fi
        [[ -f scripts/gates/data/namespace_size.baseline ]] && printf 'scripts/gates/data/namespace_size.baseline\0'
        [[ -f Makefile ]] && printf 'Makefile\0'
        [[ -f v.mod ]] && printf 'v.mod\0'
    )
}

compute_ns_baseline_digest() {
    local file="$1"
    local sha_line=""
    sha_line=$(awk '{ sub(/\r$/, ""); if ($0 ~ /^[ \t]*$/) next; if ($0 ~ /^#[ \t]*entries_sha256:/) next; print }' "${file}" | sha256sum)
    printf '%s\n' "${sha_line%% *}"
}

ensure_ns_scanner() {
    if [[ -n "${ES_GATE_SCAN:-}" && -x "${ES_GATE_SCAN}" ]]; then
        return 0
    fi
    # shellcheck source=lib/gate_helpers/ensure_gate_scan.sh
    source "${SCRIPT_DIR}/lib/gate_helpers/ensure_gate_scan.sh"
}

run_check() {
    local root
    root="$(strip_trailing_slashes "$1")"
    local baseline="$2"
    local ns_baseline="$3"
    local today="$4"
    local fail=0
    local work_tmp=""
    work_tmp="$(mktemp -d "${TMPDIR:-/tmp}/es_nm_work.XXXXXX")"

    # 1. Umbrella header size check (optional once umbrella is retired; <= 100L if present)
    local umbrella="${root}/kernels/include/es_kernels.h"
    local umbrella_lines="retired"
    if [[ -f "${umbrella}" ]]; then
        umbrella_lines=$(wc -l < "${umbrella}" | tr -d ' ')
        if [[ "${umbrella_lines}" -gt "${UMBRELLA_MAX}" ]]; then
            echo "FAIL: umbrella header kernels/include/es_kernels.h has ${umbrella_lines} lines (max ${UMBRELLA_MAX})" >&2
            fail=1
        fi
    fi

    # 2. Split subsystem header size check (positive control: >= 1 header)
    local hdr_dir="${root}/kernels/include/es_kernels"
    local hdr_count=0
    if [[ ! -d "${hdr_dir}" ]]; then
        echo "FAIL: missing split header directory ${hdr_dir}" >&2
        rm -rf "${work_tmp}"
        return 1
    fi
    local h
    for h in "${hdr_dir}"/*.h; do
        [[ -f "${h}" ]] || continue
        hdr_count=$((hdr_count + 1))
        local h_lines
        h_lines=$(wc -l < "${h}" | tr -d ' ')
        if [[ "${h_lines}" -gt "${SPLIT_HDR_MAX}" ]]; then
            echo "FAIL: split header ${h#"${root}/"} has ${h_lines} lines (max ${SPLIT_HDR_MAX})" >&2
            fail=1
        fi
    done
    if [[ "${hdr_count}" -eq 0 ]]; then
        echo "FAIL: zero headers found in ${hdr_dir} (positive control failed)" >&2
        fail=1
    fi

    # 3. Direct #include "es_kernels.h" forbidden in kernels/cuda/**/*.{cu,cuh}
    if [[ -d "${root}/kernels/cuda" ]]; then
        local bad_incs="" grep_rc=0
        bad_incs=$(grep -rnE --include='*.cu' --include='*.cuh' '^[[:space:]]*#[[:space:]]*include[[:space:]]+"es_kernels\.h"' "${root}/kernels/cuda" 2>/dev/null) || grep_rc=$?
        if [[ "${grep_rc}" -ge 2 ]]; then
            echo "FAIL: grep error rc=${grep_rc} scanning kernels/cuda for direct es_kernels.h includes" >&2
            rm -rf "${work_tmp}"
            return 1
        fi
        if [[ -n "${bad_incs}" ]]; then
            echo "FAIL: direct #include \"es_kernels.h\" found in kernels/cuda/:" >&2
            printf '%s\n' "${bad_incs}" >&2
            fail=1
        fi
    fi

    # 4. File raw-line ratchet <= 1500 across src, tools, web, kernels, tests/cuda, scripts, Makefile, v.mod
    local bl_count=0
    declare -A max_lines_map=()
    if [[ -n "${baseline}" ]]; then
        if [[ ! -f "${baseline}" ]]; then
            echo "FAIL: missing file baseline ${baseline}" >&2
            rm -rf "${work_tmp}"
            return 1
        fi
        local bl_lines bl_path
        while read -r bl_lines bl_path; do
            [[ -z "${bl_lines}" || "${bl_lines}" == \#* ]] && continue
            max_lines_map["${bl_path}"]="${bl_lines}"
            bl_count=$((bl_count + 1))
        done < "${baseline}"
    else
        # Tightened legacy code-file ceilings (ADR-0002: tools/admin-ui/admin.ts retired).
        max_lines_map["web/admin.js"]=1500
        max_lines_map["web/admin.html"]=1500
        bl_count=2
    fi

    local list_file="${work_tmp}/scan.list"
    local wc_file="${work_tmp}/wc.tsv"
    local eff_file="${work_tmp}/eff.tsv"
    local -a scan_files=() eff_files=()
    local f=""
    {
        if [[ -d "${root}/src" ]]; then
            find "${root}/src" \( -name .git -o -path "${root}/src/loader/exlr8_vectors" -o -path "${root}/src/loader/fitq_vectors" \) -prune -o \
                -type f ! -name '.*' \( -name '*.v' -o -name '*.h' -o -name '*.c' -o -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.hpp' \) \
                ! -path '*/src/server/admin/admin_assets.v' ! -name '_es_*bundle*_test.v' -print
        fi
        if [[ -d "${root}/tools" ]]; then
            find "${root}/tools" \( -name .git -o -path "${root}/tools/goldens" \) -prune -o -type f ! -name '.*' \
                ! -name '*.bin' ! -name '*.png' ! -name '*.jpg' ! -name '*.jpeg' ! -name '*.webp' ! -name '*.gif' \
                ! -name '*.wav' ! -name '*.mp3' ! -name '*.gguf' ! -name '*.safetensors' ! -name '*.onnx' \
                ! -name '*.so' ! -name '*.a' ! -name '*.o' -print
        fi
        if [[ -d "${root}/web" ]]; then
            find "${root}/web" -name .git -prune -o -type f ! -name '.*' \
                ! -name '*.bin' ! -name '*.png' ! -name '*.jpg' ! -name '*.jpeg' ! -name '*.webp' ! -name '*.gif' \
                ! -name '*.woff' ! -name '*.woff2' ! -name '*.ico' ! -name '*.wasm' -print
        fi
        if [[ -d "${root}/kernels" ]]; then
            find "${root}/kernels" -name .git -prune -o -type f ! -name '.*' \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) -print
        fi
        if [[ -d "${root}/tests/cuda" ]]; then
            find "${root}/tests/cuda" -type f ! -name '.*' \( -name '*.cu' -o -name '*.cuh' \) -print
        fi
        if [[ -d "${root}/scripts" ]]; then
            find "${root}/scripts" -name .git -prune -o -type f ! -name '.*' \( -name '*.sh' -o -name '*.v' \) -print
        fi
        [[ -f "${root}/Makefile" ]] && printf '%s\n' "${root}/Makefile"
        [[ -f "${root}/v.mod" ]] && printf '%s\n' "${root}/v.mod"
    } | LC_ALL=C sort > "${list_file}"

    while IFS= read -r f; do
        [[ -n "${f}" ]] || continue
        scan_files+=("${f}")
        case "${f}" in
            "${root}/src/"*.h|"${root}/src/"*.c|"${root}/src/"*.cu|"${root}/src/"*.cuh) eff_files+=("${f}") ;;
            "${root}/kernels/"*) case "${f}" in *stub*.c) ;; *) eff_files+=("${f}") ;; esac ;;
            "${root}/tests/cuda/"*) eff_files+=("${f}") ;;
            "${root}/scripts/"*.sh) eff_files+=("${f}") ;;
        esac
    done < "${list_file}"

    if [[ "${#scan_files[@]}" -gt 0 ]]; then
        printf '%s\0' "${scan_files[@]}" | xargs -0 -r wc -l | awk 'NF >= 2 { n = $1; p = $0; sub(/^[ \t]*[0-9]+[ \t]+/, "", p); if (p == "total") next; print n "\t" p }' > "${wc_file}"
        local line_wc="" n rel allowed
        while IFS= read -r line_wc; do
            [[ -n "${line_wc}" ]] || continue
            n="${line_wc%%$'\t'*}"
            f="${line_wc#*$'\t'}"
            [[ -n "${f}" ]] || continue
            if [[ "${n}" -gt "${RATCHET_LIMIT}" ]]; then
                if is_skippable_elf "${f}"; then
                    continue
                fi
                rel="${f#"${root}/"}"
                if [[ -n "${max_lines_map[${rel}]+x}" ]]; then
                    allowed="${max_lines_map[${rel}]}"
                    if [[ "${n}" -gt "${allowed}" ]]; then
                        echo "FAIL: ratcheted monolith ${rel} grew from ${allowed} to ${n} lines (+$((n - allowed)))" >&2
                        fail=1
                    fi
                else
                    echo "FAIL: new monolith ${rel} has ${n} lines (limit ${RATCHET_LIMIT}, not in baseline)" >&2
                    fail=1
                fi
            fi
        done < "${wc_file}"
    fi

    # 5. Effective statement-expanded line count <= 1500 for non-stub .cu/.cuh/.c/.h/.sh
    if [[ "${#eff_files[@]}" -gt 0 ]]; then
        awk -v root="${root}" -v limit="${RATCHET_LIMIT}" '
            function flush_eff() {
                if (prev != "" && eff_lc > limit) {
                    rel = prev
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                    printf "%s\t%d\t%d\n", rel, raw_lc, eff_lc
                }
            }
            FNR == 1 { flush_eff(); prev = FILENAME; raw_lc = 0; eff_lc = 0; is_sh = (FILENAME ~ /\.sh$/); in_blk = 0 }
            {
                raw_lc++; eff_lc++; line = $0
                if (is_sh) {
                    if (line ~ /^[ \t]*#/) next
                    gsub(/"(\\.|[^"\\])*"/, "\"\"", line)
                    gsub(/\047[^\047]*\047/, "\047\047", line)
                    sub(/[ \t]+#.*$/, "", line)
                } else {
                    if (in_blk) {
                        bp = index(line, "*/")
                        if (bp == 0) next
                        line = substr(line, bp + 2); in_blk = 0
                    }
                    sub(/\/\/.*$/, "", line)
                    while ((bs = index(line, "/*")) > 0) {
                        be = index(substr(line, bs + 2), "*/")
                        if (be == 0) { line = substr(line, 1, bs - 1); in_blk = 1; break }
                        line = substr(line, 1, bs - 1) substr(line, bs + be + 3)
                    }
                    gsub(/"(\\.|[^"\\])*"/, "\"\"", line)
                    if (line ~ /^[ \t]*for[ \t]*\(/) next
                }
                extra = 0; s = line
                if (is_sh) { extra += gsub(/;/, ";", s); extra += gsub(/&&/, "&&", s); extra += gsub(/\|\|/, "||", s) }
                else { extra += gsub(/;/, ";", s) }
                if (extra >= 2) eff_lc += (extra - 1)
            }
            END { flush_eff() }
        ' "${eff_files[@]}" > "${eff_file}"
        local line_eff="" eff_rel eff_raw eff_tot eff_rest
        while IFS= read -r line_eff; do
            [[ -n "${line_eff}" ]] || continue
            eff_rel="${line_eff%%$'\t'*}"
            eff_rest="${line_eff#*$'\t'}"
            eff_raw="${eff_rest%%$'\t'*}"
            eff_tot="${eff_rest#*$'\t'}"
            [[ -n "${eff_rel}" ]] || continue
            if [[ -n "${max_lines_map[${eff_rel}]+x}" ]]; then
                continue
            fi
            echo "FAIL: statement-crammed file ${eff_rel} has raw=${eff_raw} effective=${eff_tot} statements (limit ${RATCHET_LIMIT})" >&2
            fail=1
        done < "${eff_file}"
    fi

    # 6. Flat-directory namespace ratchet (MOD-NS-01) via typed tools/gate_scan binary
    ensure_ns_scanner
    local ns_out=""
    if ! ns_out="$("${ES_GATE_SCAN}" namespace-size "${root}" --ns-baseline "${ns_baseline}" --today "${today}")"; then
        fail=1
    fi

    rm -rf "${work_tmp}"
    if [[ "${fail}" -ne 0 ]]; then
        return 1
    fi
    echo "[check_no_monoliths] GREEN (umbrella=${umbrella_lines}L, split_hdrs=${hdr_count}, ratcheted=${bl_count}, direct_includes=0, ${ns_out})"
    return 0
}

write_ns_baseline_fixture() {
    local out_file="$1" s_dirs="$2" s_files="$3" body_file="$4"
    local m_files="${5:-${NS_MAX_FILES}}" t_ver="${6:-${NS_TOOL_VERSION}}" m_loc="${7:-${NS_MAX_LOC}}"
    local raw_tmp="${out_file}.raw"
    {
        printf '# baseline_id: SELF-TEST-NS-BASELINE\n# snapshot_state: PRE_COMMIT_DIRTY_TREE\n'
        printf '# commit_sha: 0000000000000000000000000000000000000000\n# generated_at_utc: 2026-12-28T00:00:00Z\n'
        printf '# tool_version: %s\n# rule_set_version: 1.0.0\n' "${t_ver}"
        printf '# max_files: %s\n# max_loc: %s\n' "${m_files}" "${m_loc}"
        printf '# scanned_dirs: %s\n# scanned_files: %s\n' "${s_dirs}" "${s_files}"
        printf '# path\tprod_files\tprod_loc\towner\ttarget_phase\ttarget_date\tcommit_sha\ttool_version\n'
        cat "${body_file}"
    } > "${raw_tmp}"
    local sha=""
    sha="$(compute_ns_baseline_digest "${raw_tmp}")"
    { printf '# entries_sha256: %s\n' "${sha}"; cat "${raw_tmp}"; } > "${out_file}"
    rm -f "${raw_tmp}"
}

expect_red() {
    local label="$1"
    shift
    if run_check "$@" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: ${label} should be RED" >&2
        return 1
    fi
    ST_RED_COUNT=$((ST_RED_COUNT + 1))
}

run_self_test() {
    ensure_ns_scanner
    ST_RED_COUNT=0
    local tmp="" st_rc=0
    tmp=$(mktemp -d)
    _run_self_test_body "${tmp}" || st_rc=$?
    rm -rf "${tmp}"
    return "${st_rc}"
}

_run_self_test_body() {
    local tmp="$1"
    local td="2026-12-28" bl="${tmp}/baseline" ns="${tmp}/ns_baseline" body="${tmp}/ns_body"
    mkdir -p "${tmp}/kernels/include/es_kernels" "${tmp}/kernels/cuda/ops" "${tmp}/src/over" "${tmp}/web" "${tmp}/tools/goldens"
    printf '#ifndef ES_KERNELS_H\n#define ES_KERNELS_H\n#include "es_kernels/types.h"\n#endif\n' > "${tmp}/kernels/include/es_kernels.h"
    printf '#ifndef ES_KERNELS_TYPES_H\n#define ES_KERNELS_TYPES_H\ntypedef void* es_stream_t;\n#endif\n' > "${tmp}/kernels/include/es_kernels/types.h"
    printf '#include "es_kernels/types.h"\n' > "${tmp}/kernels/cuda/ops/sample.cu"
    seq 1 1505 | sed 's/^/\/\/ line /' > "${tmp}/src/big.v"
    local i=1
    while [[ "${i}" -le 17 ]]; do
        printf 'module over\npub fn f%d() int { return %d }\n' "${i}" "${i}" > "${tmp}/src/over/f${i}.v"
        i=$((i + 1))
    done
    printf '// small web file\n' > "${tmp}/web/app.js"
    seq 1 1600 | sed 's/^/golden /' > "${tmp}/tools/goldens/fixture.txt"
    { printf '\x7fELF'; seq 1 1600; } > "${tmp}/tools/sample_elf"
    printf '1505 src/big.v\n' > "${bl}"
    printf 'src/over\t17\t34\tArch-Owner\tPHASE-3\t2027-02-21\t0000000000000000000000000000000000000000\t%s\n' "${NS_TOOL_VERSION}" > "${body}"
    write_ns_baseline_fixture "${ns}" 6 22 "${body}"
    # GREEN arms: standard, trailing-slash --root, shrink 17->16, retired umbrella
    run_check "${tmp}" "${bl}" "${ns}" "${td}" >/dev/null
    run_check "${tmp}///" "${bl}" "${ns}" "${td}" >/dev/null
    rm -f "${tmp}/src/over/f17.v"
    run_check "${tmp}" "${bl}" "${ns}" "${td}" >/dev/null
    printf 'module over\npub fn f17() int { return 17 }\n' > "${tmp}/src/over/f17.v"
    rm -f "${tmp}/kernels/include/es_kernels.h"
    run_check "${tmp}" "${bl}" "${ns}" "${td}" >/dev/null
    printf '#ifndef ES_KERNELS_H\n#define ES_KERNELS_H\n#include "es_kernels/types.h"\n#endif\n' > "${tmp}/kernels/include/es_kernels.h"
    # RED arms (Checks 1-5)
    seq 1 101 | sed 's/^/\/\/ line /' > "${tmp}/kernels/include/es_kernels.h"
    expect_red "umbrella 101L" "${tmp}" "${bl}" "${ns}" "${td}"
    printf '#ifndef ES_KERNELS_H\n#define ES_KERNELS_H\n#include "es_kernels/types.h"\n#endif\n' > "${tmp}/kernels/include/es_kernels.h"
    printf '#include "es_kernels.h"\n' > "${tmp}/kernels/cuda/ops/sample.cu"
    expect_red "direct es_kernels.h include" "${tmp}" "${bl}" "${ns}" "${td}"
    printf '#include "es_kernels/types.h"\n' > "${tmp}/kernels/cuda/ops/sample.cu"
    echo "// extra" >> "${tmp}/src/big.v"
    expect_red "ratcheted file growth (+1L)" "${tmp}" "${bl}" "${ns}" "${td}"
    sed -i '$d' "${tmp}/src/big.v"
    seq 1 951 | sed 's/^/\/\/ line /' > "${tmp}/kernels/include/es_kernels/types.h"
    expect_red "split header 951L" "${tmp}" "${bl}" "${ns}" "${td}"
    printf '#ifndef ES_KERNELS_TYPES_H\n#define ES_KERNELS_TYPES_H\ntypedef void* es_stream_t;\n#endif\n' > "${tmp}/kernels/include/es_kernels/types.h"
    seq 1 1501 | sed 's/^/\/\/ line /' > "${tmp}/src/new_big.v"
    expect_red "new src monolith (1501L)" "${tmp}" "${bl}" "${ns}" "${td}"
    rm -f "${tmp}/src/new_big.v"
    seq 1 1501 | sed 's/^/\/\/ line /' > "${tmp}/tools/big_tool.v"
    expect_red "tools monolith (1501L)" "${tmp}" "${bl}" "${ns}" "${td}"
    rm -f "${tmp}/tools/big_tool.v"
    seq 1 800 | sed 's/^/a = 1; b = 2;/' > "${tmp}/kernels/cuda/ops/crammed.cu"
    expect_red "statement-crammed .cu" "${tmp}" "${bl}" "${ns}" "${td}"
    rm -f "${tmp}/kernels/cuda/ops/crammed.cu"
    seq 1 1501 | sed 's/^/\/\/ js /' > "${tmp}/web/new_big.js"
    expect_red "new web/new_big.js (1501L)" "${tmp}" "${bl}" "${ns}" "${td}"
    rm -f "${tmp}/web/new_big.js"
    { printf '\x7fELF'; seq 1 1600; } > "${tmp}/tools/disguised.sh"
    expect_red "disguised ELF with .sh extension" "${tmp}" "${bl}" "${ns}" "${td}"
    rm -f "${tmp}/tools/disguised.sh"
    seq 1 1501 | sed 's/^/\/\/ js /' > "${tmp}/web/admin.js"
    expect_red "web/admin.js growth (1501L)" "${tmp}" "" "${ns}" "${td}"
    rm -f "${tmp}/web/admin.js"
    # RED arms (Check 6)
    mkdir -p "${tmp}/src/unlisted_big"
    i=1
    while [[ "${i}" -le 17 ]]; do
        printf 'module unlisted_big\npub fn g%d() int { return %d }\n' "${i}" "${i}" > "${tmp}/src/unlisted_big/g${i}.v"
        i=$((i + 1))
    done
    expect_red "unlisted oversized dir (17 files)" "${tmp}" "${bl}" "${ns}" "${td}"
    rm -rf "${tmp}/src/unlisted_big"
    printf 'module over\npub fn f18() int { return 18 }\n' > "${tmp}/src/over/f18.v"
    expect_red "baseline file-count growth (17->18)" "${tmp}" "${bl}" "${ns}" "${td}"
    rm -f "${tmp}/src/over/f18.v"
    seq 1 10 | sed 's/^/\/\/ pad /' >> "${tmp}/src/over/f1.v"
    expect_red "baseline prod_loc growth (34->44)" "${tmp}" "${bl}" "${ns}" "${td}"
    printf 'module over\npub fn f1() int { return 1 }\n' > "${tmp}/src/over/f1.v"
    : > "${tmp}/ns_empty"
    write_ns_baseline_fixture "${tmp}/ns_removed" 6 22 "${tmp}/ns_empty"
    expect_red "removed entry still over ceiling" "${tmp}" "${bl}" "${tmp}/ns_removed" "${td}"
    write_ns_baseline_fixture "${tmp}/ns_denom_files" 6 100 "${body}"
    expect_red "denominator drop scanned_files" "${tmp}" "${bl}" "${tmp}/ns_denom_files" "${td}"
    write_ns_baseline_fixture "${tmp}/ns_denom_dirs" 20 22 "${body}"
    expect_red "denominator drop scanned_dirs" "${tmp}" "${bl}" "${tmp}/ns_denom_dirs" "${td}"
    write_ns_baseline_fixture "${tmp}/ns_ceiling" 6 22 "${body}" 17
    expect_red "CEILING_TAMPER max_files=17" "${tmp}" "${bl}" "${tmp}/ns_ceiling" "${td}"
    write_ns_baseline_fixture "${tmp}/ns_maxloc" 6 22 "${body}" "${NS_MAX_FILES}" "${NS_TOOL_VERSION}" 12001
    expect_red "CEILING_TAMPER max_loc=12001" "${tmp}" "${bl}" "${tmp}/ns_maxloc" "${td}"
    write_ns_baseline_fixture "${tmp}/ns_toolver" 6 22 "${body}" "${NS_MAX_FILES}" "check_no_monoliths_ns_v0"
    expect_red "tool_version mismatch" "${tmp}" "${bl}" "${tmp}/ns_toolver" "${td}"
    printf 'src/over\t\t34\tArch-Owner\tPHASE-3\t2027-02-21\t0000000000000000000000000000000000000000\t%s\n' "${NS_TOOL_VERSION}" > "${tmp}/ns_empty_col"
    write_ns_baseline_fixture "${tmp}/ns_empty_tsv" 6 22 "${tmp}/ns_empty_col"
    expect_red "empty TSV field" "${tmp}" "${bl}" "${tmp}/ns_empty_tsv" "${td}"
    cat "${body}" "${body}" > "${tmp}/ns_dup_body"
    write_ns_baseline_fixture "${tmp}/ns_dup_row" 6 22 "${tmp}/ns_dup_body"
    expect_red "duplicate baseline row" "${tmp}" "${bl}" "${tmp}/ns_dup_row" "${td}"
    sed '2i # max_files: 16' "${ns}" > "${tmp}/ns_dup_hdr.raw"
    printf '# entries_sha256: %s\n' "$(compute_ns_baseline_digest "${tmp}/ns_dup_hdr.raw")" > "${tmp}/ns_dup_hdr"
    grep -v '^# entries_sha256:' "${tmp}/ns_dup_hdr.raw" >> "${tmp}/ns_dup_hdr"
    expect_red "duplicate header key" "${tmp}" "${bl}" "${tmp}/ns_dup_hdr" "${td}"
    cp "${ns}" "${tmp}/ns_row_tamper"
    sed -i 's/\t17\t/\t99\t/' "${tmp}/ns_row_tamper"
    expect_red "row entries_sha256 tamper" "${tmp}" "${bl}" "${tmp}/ns_row_tamper" "${td}"
    cp "${ns}" "${tmp}/ns_hdr_tamper"
    sed -i 's/^# scanned_dirs: 6$/# scanned_dirs: 5/' "${tmp}/ns_hdr_tamper"
    expect_red "header scanned_dirs digest tamper" "${tmp}" "${bl}" "${tmp}/ns_hdr_tamper" "${td}"
    expect_red "overdue target_date (STALE_BASELINE)" "${tmp}" "${bl}" "${ns}" "2027-02-22"
    expect_red "invalid --today 2026-99-99" "${tmp}" "${bl}" "${ns}" "2026-99-99"
    expect_red "impossible date 2026-02-29" "${tmp}" "${bl}" "${ns}" "2026-02-29"
    expect_red "missing namespace baseline" "${tmp}" "${bl}" "${tmp}/does_not_exist.baseline" "${td}"
    echo "[check_no_monoliths] SELF-TEST GREEN (4 GREEN + ${ST_RED_COUNT} RED arms verified)"
    return 0
}

SELF_TEST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root) REPO_ROOT="$2"; shift 2 ;;
        --baseline) BASELINE_FILE="$2"; shift 2 ;;
        --ns-baseline) NS_BASELINE_FILE="$2"; shift 2 ;;
        --today) TODAY_OVERRIDE="$2"; shift 2 ;;
        --self-test) SELF_TEST=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done
REPO_ROOT="$(strip_trailing_slashes "${REPO_ROOT}")"

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
else
    nm_today="${TODAY_OVERRIDE:-$(date -u +%Y-%m-%d)}"
    nm_ns_baseline="${NS_BASELINE_FILE:-${REPO_ROOT}/scripts/gates/data/namespace_size.baseline}"
    nm_cache_hash=""
    if [[ -z "${BASELINE_FILE}" && -z "${NS_BASELINE_FILE}" && -z "${TODAY_OVERRIDE}" && -d "${REPO_ROOT}" && -f "${SCRIPT_DIR}/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        nm_root_abs="$(cd "${REPO_ROOT}" && pwd)"
        nm_self_hash="$(gate_cache_hash_files "${SCRIPT_DIR}" "check_no_monoliths.sh" "lib/gate_helpers/gate_cache.sh" "lib/gate_helpers/ensure_gate_scan.sh" "lib/verify_cov/cpu_budget.sh")" || nm_self_hash=""
        if [[ -n "${nm_self_hash}" ]]; then
            nm_cache_hash="$(emit_all_monolith_paths_nul "${nm_root_abs}" | gate_cache_hash_nul_stdin "${nm_root_abs}" "no_monoliths_v3:${nm_self_hash}:today=${nm_today}")" || nm_cache_hash=""
            if [[ -n "${nm_cache_hash}" ]] && gate_cache_try_hit "${nm_root_abs}" "no_monoliths_gate" "${nm_cache_hash}"; then
                exit 0
            fi
        fi
    fi
    nm_out="$(mktemp "${TMPDIR:-/tmp}/es_nm_out.XXXXXX")"
    nm_rc=0
    run_check "${REPO_ROOT}" "${BASELINE_FILE}" "${nm_ns_baseline}" "${nm_today}" > "${nm_out}" || nm_rc=$?
    cat "${nm_out}"
    if [[ "${nm_rc}" -eq 0 && -n "${nm_cache_hash}" ]]; then
        gate_cache_store "${nm_root_abs}" "no_monoliths_gate" "${nm_cache_hash}" "${nm_out}"
    fi
    rm -f "${nm_out}"
    exit "${nm_rc}"
fi
