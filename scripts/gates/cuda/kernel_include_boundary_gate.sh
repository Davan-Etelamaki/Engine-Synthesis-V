#!/usr/bin/env bash
# kernel_include_boundary_gate.sh — A2-B6 / A3-#103 BFS transitive #include
# boundary gate banning umbrella es_kernels.h and host/server/engine headers
# from leaking into kernels/cuda/**/*.{cu,cuh}, plus include-guard parity on
# split public headers under kernels/include/es_kernels/*.h.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            echo "Usage: kernel_include_boundary_gate.sh [--repo <path>] [--self-test]"
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            exit 2 ;;
    esac
done

check_boundaries() {
    local root="$1"
    local failed=0
    local cu_dir="${root}/kernels/cuda"
    local inc_dir="${root}/kernels/include"
    local split_dir="${inc_dir}/es_kernels"

    # 1. Public split header include-guard check (A3-#103 forward/header parity).
    if [[ -d "${split_dir}" ]]; then
        local h="" h_cnt=0
        while IFS= read -r -d '' h; do
            h_cnt=$((h_cnt + 1))
            if ! LC_ALL=C grep -qE '^[[:space:]]*#[[:space:]]*pragma[[:space:]]+once([[:space:]]|$)' "${h}"; then
                if ! ( LC_ALL=C grep -qE '^[[:space:]]*#[[:space:]]*ifndef[[:space:]]+[A-Za-z_][A-Za-z0-9_]*' "${h}" \
                    && LC_ALL=C grep -qE '^[[:space:]]*#[[:space:]]*define[[:space:]]+[A-Za-z_][A-Za-z0-9_]*' "${h}" ); then
                    echo "FAIL [kernel_include_boundary:guard] missing include guard: ${h#"${root}/"}" >&2
                    failed=1
                fi
            fi
        done < <(find "${split_dir}" -type f -name '*.h' -print0 | LC_ALL=C sort -z)
        if [[ "${h_cnt}" -eq 0 ]]; then
            echo "FAIL [kernel_include_boundary:guard] zero split headers found in ${split_dir}" >&2
            failed=1
        fi
    fi

    # 2. BFS transitive #include boundary scan for kernels/cuda/**/*.{cu,cuh}.
    if [[ ! -d "${cu_dir}" ]]; then
        echo "FAIL [kernel_include_boundary] missing ${cu_dir}" >&2
        return 1
    fi
    local -a seeds=()
    local f=""
    while IFS= read -r -d '' f; do
        seeds+=("${f#"${root}/"}")
    done < <(find "${cu_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) -print0 | LC_ALL=C sort -z)
    if [[ "${#seeds[@]}" -eq 0 ]]; then
        echo "FAIL [kernel_include_boundary] zero .cu/.cuh files in ${cu_dir}" >&2
        return 1
    fi

    local -a scan_c_files=()
    while IFS= read -r -d '' f; do
        scan_c_files+=("${f}")
    done < <(find "${cu_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) -print0 | LC_ALL=C sort -z)
    if [[ -d "${inc_dir}" ]]; then
        while IFS= read -r -d '' f; do
            scan_c_files+=("${f}")
        done < <(find "${inc_dir}" -type f -name '*.h' -print0 | LC_ALL=C sort -z)
    fi
    local edge_out=""
    edge_out="$(awk -v root="${root}" '
        /^[[:space:]]*#[[:space:]]*include[[:space:]]*["<][^">]+[">]/ {
            raw = $0
            sub(/^[[:space:]]*#[[:space:]]*include[[:space:]]*/, "", raw)
            delim = substr(raw, 1, 1)
            inc = substr(raw, 2)
            sub(/[">].*$/, "", inc)
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
            print rel "\t" delim "\t" inc
        }
    ' "${scan_c_files[@]}")"

    local -A banned_inc=(
        ["es_kernels.h"]=1
        ["es_cpu_kernels.h"]=1
        ["es_image_ops_cpu.h"]=1
        ["es_preproc_kernels.h"]=1
        ["netdb.h"]=1
        ["sys/socket.h"]=1
        ["netinet/in.h"]=1
        ["arpa/inet.h"]=1
        ["curl/curl.h"]=1
        ["openssl/ssl.h"]=1
    )

    local -A adj=()
    local src="" delim="" inc="" base="" cur_dir="" cand="" resolved=""
    while IFS=$'\t' read -r src delim inc; do
        [[ -n "${src}" && -n "${inc}" ]] || continue
        base="${inc##*/}"
        if [[ -n "${banned_inc[${inc}]+x}" || -n "${banned_inc[${base}]+x}" || "${inc}" == *"/src/server/"* || "${inc}" == src/server/* ]]; then
            echo "FAIL [kernel_include_boundary:direct] ${src} includes forbidden header '${inc}'" >&2
            failed=1
            continue
        fi
        resolved=""
        cur_dir="${src%/*}"
        for cand in "${cur_dir}/${inc}" "kernels/include/${inc}" "kernels/cuda/${inc}"; do
            if [[ -f "${root}/${cand}" ]]; then
                resolved="${cand}"
                break
            fi
        done
        if [[ -n "${resolved}" ]]; then
            if [[ -n "${adj[${src}]+x}" ]]; then
                adj["${src}"]+=$'\n'"${resolved}"
            else
                adj["${src}"]="${resolved}"
            fi
        fi
    done <<< "${edge_out}"

    # Verify transitive closure from each .cu/.cuh cannot reach a banned header
    # even when the edge lives inside an intermediate .cuh/.h header.
    local -A bad_hdr=()
    while IFS=$'\t' read -r src delim inc; do
        [[ -n "${src}" && -n "${inc}" ]] || continue
        base="${inc##*/}"
        if [[ -n "${banned_inc[${inc}]+x}" || -n "${banned_inc[${base}]+x}" || "${inc}" == *"/src/server/"* || "${inc}" == src/server/* ]]; then
            bad_hdr["${src}"]="${inc}"
        fi
    done <<< "${edge_out}"

    local s=""
    for s in "${seeds[@]}"; do
        local -A vis=()
        local -a q=("${s}")
        vis["${s}"]=1
        local qi=0 cur="" nxt=""
        while (( qi < ${#q[@]} )); do
            cur="${q[${qi}]}"
            qi=$((qi + 1))
            if [[ -n "${bad_hdr[${cur}]+x}" && "${cur}" != "${s}" ]]; then
                echo "FAIL [kernel_include_boundary:transitive] ${s} -> ${cur} -> '${bad_hdr[${cur}]}'" >&2
                failed=1
                break
            fi
            if [[ -n "${adj[${cur}]+x}" ]]; then
                while IFS= read -r nxt; do
                    [[ -n "${nxt}" && -z "${vis[${nxt}]+x}" ]] || continue
                    vis["${nxt}"]=1
                    q+=("${nxt}")
                done <<< "${adj[${cur}]}"
            fi
        done
    done

    if [[ "${failed}" -ne 0 ]]; then
        echo "VERDICT: RED" >&2
        return 1
    fi
    echo "PASS [kernel_include_boundary] scanned_cu_cuh=${#seeds[@]} direct=0 transitive=0 guards=ok"
    return 0
}

_TMP_CLEAN_DIR=""
trap 'if [[ -n "${_TMP_CLEAN_DIR}" && -d "${_TMP_CLEAN_DIR}" ]]; then rm -rf "${_TMP_CLEAN_DIR}"; fi' EXIT

run_self_test() {
    _TMP_CLEAN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_kern_inc_st.XXXXXX")"
    local td="${_TMP_CLEAN_DIR}"

    local pos="${td}/pos"
    mkdir -p "${pos}/kernels/cuda/op" "${pos}/kernels/include/es_kernels"
    printf '#pragma once\nint ok_decl(void);\n' > "${pos}/kernels/include/es_kernels/op.h"
    printf '#pragma once\n#include "es_kernels/op.h"\n' > "${pos}/kernels/cuda/op/helper.cuh"
    printf '#include "helper.cuh"\n__global__ void k(void) {}\n' > "${pos}/kernels/cuda/op/k.cu"
    check_boundaries "${pos}" >/dev/null || { echo "SELF-TEST FAIL: positive control rejected" >&2; exit 1; }
    echo "SELF-TEST PASS [positive]: clean DAG GREEN"

    # Sabotage 1: direct umbrella include in .cu.
    local sab1="${td}/sab1"
    cp -r "${pos}" "${sab1}"
    printf '#include "es_kernels.h"\n__global__ void k(void) {}\n' > "${sab1}/kernels/cuda/op/k.cu"
    if check_boundaries "${sab1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: direct es_kernels.h sabotage was not rejected" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-direct-umbrella]: rejected RED"

    # Sabotage 2: transitive host/server header via intermediate .cuh.
    local sab2="${td}/sab2"
    cp -r "${pos}" "${sab2}"
    printf '#pragma once\n#include <sys/socket.h>\n' > "${sab2}/kernels/include/es_kernels/net_leak.h"
    printf '#pragma once\n#include "es_kernels/net_leak.h"\n' > "${sab2}/kernels/cuda/op/helper.cuh"
    if check_boundaries "${sab2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: transitive sys/socket.h sabotage was not rejected" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-transitive-host]: rejected RED"

    # Sabotage 3: missing include guard in split public header.
    local sab3="${td}/sab3"
    cp -r "${pos}" "${sab3}"
    printf 'int unguarded_decl(void);\n' > "${sab3}/kernels/include/es_kernels/bad.h"
    if check_boundaries "${sab3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: missing include guard sabotage was not rejected" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-missing-guard]: rejected RED"
    echo "VERDICT: SELF-TEST GREEN"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit 0
fi
check_boundaries "${REPO_ROOT}"
