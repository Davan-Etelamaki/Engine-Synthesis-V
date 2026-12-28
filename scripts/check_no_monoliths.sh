#!/usr/bin/env bash
set -euo pipefail
trap 'echo "[check_no_monoliths] ERR at ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${SCRIPT_DIR}/lib/gate_cache.sh" ]]; then
    # shellcheck source=lib/gate_cache.sh
    source "${SCRIPT_DIR}/lib/gate_cache.sh"
fi
BASELINE_FILE=""

UMBRELLA_MAX=100
SPLIT_HDR_MAX=950
RATCHET_LIMIT=1500

usage() {
    cat <<'EOF'
Usage: check_no_monoliths.sh [--root <dir>] [--baseline <file>] [--self-test]
Enforces:
  1. kernels/include/es_kernels.h <= 100 lines (umbrella header only)
  2. Every kernels/include/es_kernels/*.h <= 950 lines
  3. Zero direct `#include "es_kernels.h"` in kernels/cuda/**/*.cu or *.cuh
  4. Exact line-count ratchet across src/**/*.v, tools/**/*.v, kernels/**/*.{cu,cuh,c,h},
     tests/cuda/**/*.{cu,cuh}, scripts/**/*.sh <= 1500 lines
  5. Statement-expanded effective line count <= 1500 for non-stub .cu/.cuh/.c/.h/.sh
EOF
}

run_check() {
    local root="$1"
    local baseline="$2"
    local fail=0

    # 1. Umbrella header size check
    local umbrella="${root}/kernels/include/es_kernels.h"
    if [[ ! -f "${umbrella}" ]]; then
        echo "FAIL: missing umbrella header ${umbrella}" >&2
        return 1
    fi
    local umbrella_lines
    umbrella_lines=$(wc -l < "${umbrella}" | tr -d ' ')
    if [[ "${umbrella_lines}" -gt "${UMBRELLA_MAX}" ]]; then
        echo "FAIL: umbrella header kernels/include/es_kernels.h has ${umbrella_lines} lines (max ${UMBRELLA_MAX})" >&2
        fail=1
    fi

    # 2. Split subsystem header size check (positive control: >= 1 header)
    local hdr_dir="${root}/kernels/include/es_kernels"
    local hdr_count=0
    if [[ ! -d "${hdr_dir}" ]]; then
        echo "FAIL: missing split header directory ${hdr_dir}" >&2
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
            return 1
        fi
        if [[ -n "${bad_incs}" ]]; then
            echo "FAIL: direct #include \"es_kernels.h\" found in kernels/cuda/:" >&2
            printf '%s\n' "${bad_incs}" >&2
            fail=1
        fi
    fi

    # 4. Hard zero monolith limit for non-test src/**/*.v and kernels/cuda/**/*.cu > 1500 lines
    local bl_count=0
    declare -A max_lines_map=()
    if [[ -n "${baseline}" && -f "${baseline}" ]]; then
        local bl_lines bl_path
        while read -r bl_lines bl_path; do
            [[ -z "${bl_lines}" || "${bl_lines}" == \#* ]] && continue
            max_lines_map["${bl_path}"]="${bl_lines}"
            bl_count=$((bl_count + 1))
        done < "${baseline}"
    fi

    local scan_files=()
    local eff_files=()
    if [[ -d "${root}/src" ]]; then
        while IFS= read -r f; do
            scan_files+=("${f}")
        done < <(find "${root}/src" -type f -name '*.v' ! -path '*/src/server/admin_assets.v' ! -name '_es_*bundle*_test.v' | sort)
    fi
    if [[ -d "${root}/tools" ]]; then
        while IFS= read -r f; do
            scan_files+=("${f}")
        done < <(find "${root}/tools" -type f -name '*.v' | sort)
    fi
    if [[ -d "${root}/kernels" ]]; then
        while IFS= read -r f; do
            scan_files+=("${f}")
            case "${f}" in
                *stub*.c) ;;
                *) eff_files+=("${f}") ;;
            esac
        done < <(find "${root}/kernels" -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' \) | sort)
    fi
    if [[ -d "${root}/tests/cuda" ]]; then
        while IFS= read -r f; do
            scan_files+=("${f}")
            eff_files+=("${f}")
        done < <(find "${root}/tests/cuda" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)
    fi
    if [[ -d "${root}/scripts" ]]; then
        while IFS= read -r f; do
            scan_files+=("${f}")
            eff_files+=("${f}")
        done < <(find "${root}/scripts" -type f -name '*.sh' | sort)
    fi

    if [[ "${#scan_files[@]}" -gt 0 ]]; then
        local loc_line n rel allowed
        while IFS=$'\t' read -r n f; do
            [[ -n "${f}" ]] || continue
            rel="${f#"${root}/"}"
            if [[ "${n}" -gt "${RATCHET_LIMIT}" ]]; then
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
        done < <(wc -l "${scan_files[@]}" | awk 'NF >= 2 && $2 != "total" { n = $1; $1 = ""; sub(/^[ \t]+/, ""); print n "\t" $0 }')
    fi

    # 5. Effective statement-expanded line count <= 1500 for non-stub .cu/.cuh/.c/.h/.sh
    if [[ "${#eff_files[@]}" -gt 0 ]]; then
        local eff_rel eff_raw eff_tot
        while IFS=$'\t' read -r eff_rel eff_raw eff_tot; do
            [[ -n "${eff_rel}" ]] || continue
            if [[ -n "${max_lines_map[${eff_rel}]+x}" ]]; then
                continue
            fi
            echo "FAIL: statement-crammed file ${eff_rel} has raw=${eff_raw} effective=${eff_tot} statements (limit ${RATCHET_LIMIT})" >&2
            fail=1
        done < <(awk -v root="${root}" -v limit="${RATCHET_LIMIT}" '
            function flush_eff() {
                if (prev != "" && eff_lc > limit) {
                    rel = prev
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                    printf "%s\t%d\t%d\n", rel, raw_lc, eff_lc
                }
            }
            FNR == 1 {
                flush_eff()
                prev = FILENAME
                raw_lc = 0
                eff_lc = 0
                is_sh = (FILENAME ~ /\.sh$/)
                in_blk = 0
            }
            {
                raw_lc++
                eff_lc++
                line = $0
                if (is_sh) {
                    if (line ~ /^[ \t]*#/) next
                    # Strip quoted strings conservatively
                    gsub(/"(\\.|[^"\\])*"/, "\"\"", line)
                    gsub(/\047[^\047]*\047/, "\047\047", line)
                    sub(/[ \t]+#.*$/, "", line)
                } else {
                    if (in_blk) {
                        bp = index(line, "*/")
                        if (bp == 0) next
                        line = substr(line, bp + 2)
                        in_blk = 0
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
                extra = 0
                s = line
                if (is_sh) {
                    extra += gsub(/;/, ";", s)
                    extra += gsub(/&&/, "&&", s)
                    extra += gsub(/\|\|/, "||", s)
                } else {
                    extra += gsub(/;/, ";", s)
                }
                if (extra >= 2) {
                    eff_lc += (extra - 1)
                }
            }
            END { flush_eff() }
        ' "${eff_files[@]}")
    fi

    if [[ "${fail}" -ne 0 ]]; then
        return 1
    fi
    echo "[check_no_monoliths] GREEN (umbrella=${umbrella_lines}L, split_hdrs=${hdr_count}, ratcheted=${bl_count}, direct_includes=0)"
    return 0
}

run_self_test() {
    local tmp
    tmp=$(mktemp -d)
    trap 'rm -rf "${tmp}"' RETURN

    mkdir -p "${tmp}/kernels/include/es_kernels" "${tmp}/kernels/cuda/ops" "${tmp}/src"

    # Build a valid baseline fixture
    cat > "${tmp}/kernels/include/es_kernels.h" <<'EOF'
#ifndef ES_KERNELS_H
#define ES_KERNELS_H
#include "es_kernels/types.h"
#endif
EOF
    cat > "${tmp}/kernels/include/es_kernels/types.h" <<'EOF'
#ifndef ES_KERNELS_TYPES_H
#define ES_KERNELS_TYPES_H
typedef void* es_stream_t;
#endif
EOF
    cat > "${tmp}/kernels/cuda/ops/sample.cu" <<'EOF'
#include "es_kernels/types.h"
EOF
    # Create a 1505-line ratcheted file in src/
    seq 1 1505 | sed 's/^/\/\/ line /' > "${tmp}/src/big.v"
    cat > "${tmp}/baseline" <<'EOF'
1505 src/big.v
EOF

    # GREEN arm
    if ! run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: valid fixture should be GREEN" >&2
        return 1
    fi

    # RED arm (a): oversized umbrella header (101 lines)
    seq 1 101 | sed 's/^/\/\/ line /' > "${tmp}/kernels/include/es_kernels.h"
    if run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: oversized umbrella header (101L) should be RED" >&2
        return 1
    fi
    cat > "${tmp}/kernels/include/es_kernels.h" <<'EOF'
#ifndef ES_KERNELS_H
#define ES_KERNELS_H
#include "es_kernels/types.h"
#endif
EOF

    # RED arm (b): direct #include "es_kernels.h" in a .cu
    cat > "${tmp}/kernels/cuda/ops/sample.cu" <<'EOF'
#include "es_kernels.h"
EOF
    if run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: direct #include \"es_kernels.h\" in .cu should be RED" >&2
        return 1
    fi
    cat > "${tmp}/kernels/cuda/ops/sample.cu" <<'EOF'
#include "es_kernels/types.h"
EOF

    # RED arm (c): growing a ratcheted file by +1 line (1505 -> 1506)
    echo "// extra line" >> "${tmp}/src/big.v"
    if run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: ratcheted file growth (+1L) should be RED" >&2
        return 1
    fi
    sed -i '$d' "${tmp}/src/big.v"

    # RED arm (d): oversized split header (951 lines)
    seq 1 951 | sed 's/^/\/\/ line /' > "${tmp}/kernels/include/es_kernels/types.h"
    if run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: oversized split header (951L) should be RED" >&2
        return 1
    fi
    cat > "${tmp}/kernels/include/es_kernels/types.h" <<'EOF'
#ifndef ES_KERNELS_TYPES_H
#define ES_KERNELS_TYPES_H
typedef void* es_stream_t;
#endif
EOF

    # RED arm (e): new unratcheted monolith (>1500 lines)
    seq 1 1501 | sed 's/^/\/\/ line /' > "${tmp}/src/new_big.v"
    if run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: new unratcheted file (1501L) should be RED" >&2
        return 1
    fi
    rm -f "${tmp}/src/new_big.v"

    # RED arm (f): tools/*.v monolith (>1500 lines)
    mkdir -p "${tmp}/tools"
    seq 1 1501 | sed 's/^/\/\/ line /' > "${tmp}/tools/big_tool.v"
    if run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: tools/big_tool.v (1501L) should be RED" >&2
        return 1
    fi
    rm -f "${tmp}/tools/big_tool.v"

    # RED arm (g): statement-crammed .cu (raw=800, effective=1600 > 1500)
    seq 1 800 | sed 's/^/a = 1; b = 2;/' > "${tmp}/kernels/cuda/ops/crammed.cu"
    if run_check "${tmp}" "${tmp}/baseline" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: statement-crammed .cu (raw=800 eff=1600) should be RED" >&2
        return 1
    fi
    rm -f "${tmp}/kernels/cuda/ops/crammed.cu"

    echo "[check_no_monoliths] SELF-TEST GREEN (1 GREEN + 7 RED arms verified)"
    return 0
}

SELF_TEST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            REPO_ROOT="$2"
            shift 2
            ;;
        --baseline)
            BASELINE_FILE="$2"
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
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

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
else
    nm_cache_hash=""
    if [[ -d "${REPO_ROOT}" && -f "${SCRIPT_DIR}/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        nm_root_abs="$(cd "${REPO_ROOT}" && pwd)"
        nm_self_hash="$(gate_cache_hash_files "${SCRIPT_DIR}" "check_no_monoliths.sh" "lib/gate_cache.sh")" || nm_self_hash=""
        if [[ -n "${nm_self_hash}" ]]; then
            nm_cache_hash="$(
                (
                    cd "${nm_root_abs}"
                    [[ -f kernels/include/es_kernels.h ]] && printf 'kernels/include/es_kernels.h\0'
                    [[ -d kernels/include/es_kernels ]] && find kernels/include/es_kernels -maxdepth 1 -type f -name '*.h' -print0
                    [[ -d kernels/cuda ]] && find kernels/cuda -type f \( -name '*.cu' -o -name '*.cuh' \) -print0
                    [[ -d kernels ]] && find kernels -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' \) -print0
                    [[ -d src ]] && find src -type f -name '*.v' ! -path '*/src/server/admin_assets.v' ! -name '_es_*bundle*_test.v' -print0
                    [[ -d tools ]] && find tools -type f -name '*.v' -print0
                    [[ -d tests/cuda ]] && find tests/cuda -type f \( -name '*.cu' -o -name '*.cuh' \) -print0
                    [[ -d scripts ]] && find scripts -type f -name '*.sh' -print0
                ) | gate_cache_hash_nul_stdin "${nm_root_abs}" "no_monoliths:${nm_self_hash}"
            )" || nm_cache_hash=""
            if [[ -n "${nm_cache_hash}" ]] && gate_cache_try_hit "${nm_root_abs}" "no_monoliths_gate" "${nm_cache_hash}"; then
                exit 0
            fi
        fi
    fi
    nm_out="$(mktemp "${TMPDIR:-/tmp}/es_nm_out.XXXXXX")"
    nm_rc=0
    run_check "${REPO_ROOT}" "${BASELINE_FILE}" > "${nm_out}" || nm_rc=$?
    cat "${nm_out}"
    if [[ "${nm_rc}" -eq 0 && -n "${nm_cache_hash}" ]]; then
        gate_cache_store "${nm_root_abs}" "no_monoliths_gate" "${nm_cache_hash}" "${nm_out}"
    fi
    rm -f "${nm_out}"
    exit "${nm_rc}"
fi
