#!/usr/bin/env bash
# test_manifest_partition_gate.sh — A2-T16 unified exact-partition sorted
# manifest gate validating scripts/cuda_proof_manifest.txt and disjoint
# CPU/GPU/integration partitions across src/**/*_test.v (no traversal, dupes,
# unsorted entries, unknown categories, orphans, or stale entries).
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
            echo "Usage: test_manifest_partition_gate.sh [--repo <path>] [--self-test]"
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            exit 2 ;;
    esac
done

check_partitions() {
    local root="$1"
    local failed=0
    local manifest="${root}/scripts/cuda_proof_manifest.txt"
    [[ -f "${manifest}" ]] || { echo "FAIL [test_manifest_partition] missing ${manifest}" >&2; return 1; }
    [[ -d "${root}/tests/cuda" ]] || { echo "FAIL [test_manifest_partition] missing ${root}/tests/cuda" >&2; return 1; }

    local -a man_entries=() disk_cu=()
    local line="" prev="" have_prev=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        if [[ -z "${line}" || "${line}" =~ ^[[:space:]]*# ]]; then
            continue
        fi
        if [[ "${line}" == /* || "${line}" == *".."* || "${line}" != tests/cuda/*.cu ]]; then
            echo "FAIL [test_manifest_partition:path] invalid/traversal manifest entry: '${line}'" >&2
            failed=1
            continue
        fi
        if [[ "${have_prev}" -eq 1 ]]; then
            if [[ "${line}" == "${prev}" ]]; then
                echo "FAIL [test_manifest_partition:dupe] duplicate manifest entry: '${line}'" >&2
                failed=1
                continue
            fi
            if [[ "$(LC_ALL=C printf '%s\n%s\n' "${prev}" "${line}" | LC_ALL=C sort | head -n 1)" != "${prev}" ]]; then
                echo "FAIL [test_manifest_partition:unsorted] manifest out of sorted order: '${prev}' before '${line}'" >&2
                failed=1
            fi
        fi
        man_entries+=("${line}")
        prev="${line}"
        have_prev=1
    done < "${manifest}"

    local f=""
    while IFS= read -r -d '' f; do
        disk_cu+=("${f#"${root}/"}")
    done < <(find "${root}/tests/cuda" -type f -name 'test_*.cu' -print0 | LC_ALL=C sort -z)

    local -A man_set=() disk_set=()
    for line in "${man_entries[@]}"; do man_set["${line}"]=1; done
    for line in "${disk_cu[@]}"; do disk_set["${line}"]=1; done
    for line in "${disk_cu[@]}"; do
        if [[ -z "${man_set[${line}]+x}" ]]; then
            echo "FAIL [test_manifest_partition:orphan] missing from cuda_proof_manifest.txt: '${line}'" >&2
            failed=1
        fi
    done
    for line in "${man_entries[@]}"; do
        if [[ -z "${disk_set[${line}]+x}" ]]; then
            echo "FAIL [test_manifest_partition:stale] absent on disk: '${line}'" >&2
            failed=1
        fi
    done

    # Verify exact disjoint partition across src/**/*_test.v (cpu | gpu | integration).
    local cpu_cnt=0 gpu_cnt=0 integ_cnt=0
    if [[ -d "${root}/src" ]]; then
        local rel=""
        while IFS= read -r -d '' f; do
            rel="${f#"${root}/"}"
            if [[ "${rel}" == *_es_*bundle*_test.v ]]; then
                continue
            fi
            if [[ "${rel}" == *".."* ]]; then
                echo "FAIL [test_manifest_partition:path] traversal test path: '${rel}'" >&2
                failed=1
                continue
            fi
            if [[ "${rel}" == *_gpu_integration_test.v ]]; then
                integ_cnt=$((integ_cnt + 1))
            elif [[ "${rel}" == *_gpu_test.v ]]; then
                gpu_cnt=$((gpu_cnt + 1))
            elif [[ "${rel}" == *_test.v ]]; then
                cpu_cnt=$((cpu_cnt + 1))
            else
                echo "FAIL [test_manifest_partition:unknown] unclassified test file: '${rel}'" >&2
                failed=1
            fi
        done < <(find "${root}/src" -type f -name '*_test.v' -print0 | LC_ALL=C sort -z)
    fi

    if [[ "${failed}" -ne 0 ]]; then
        echo "VERDICT: RED" >&2
        return 1
    fi
    echo "PASS [test_manifest_partition] cuda_proofs=${#man_entries[@]} cpu=${cpu_cnt} gpu=${gpu_cnt} integration=${integ_cnt}"
    return 0
}

_TMP_CLEAN_DIR=""
trap 'if [[ -n "${_TMP_CLEAN_DIR}" && -d "${_TMP_CLEAN_DIR}" ]]; then rm -rf "${_TMP_CLEAN_DIR}"; fi' EXIT

run_self_test() {
    _TMP_CLEAN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_tmpart_st.XXXXXX")"
    local td="${_TMP_CLEAN_DIR}"

    local pos="${td}/pos"
    mkdir -p "${pos}/scripts" "${pos}/tests/cuda/op" "${pos}/src/mod"
    printf 'int main(){return 0;}\n' > "${pos}/tests/cuda/op/test_a.cu"
    printf 'int main(){return 0;}\n' > "${pos}/tests/cuda/op/test_b.cu"
    printf 'tests/cuda/op/test_a.cu\ntests/cuda/op/test_b.cu\n' > "${pos}/scripts/cuda_proof_manifest.txt"
    printf 'module mod\nfn test_ok(){}\n' > "${pos}/src/mod/a_test.v"
    printf 'module mod\nfn test_g(){}\n' > "${pos}/src/mod/a_gpu_test.v"
    printf 'module mod\nfn test_gi(){}\n' > "${pos}/src/mod/a_gpu_integration_test.v"
    check_partitions "${pos}" >/dev/null || { echo "SELF-TEST FAIL: positive control failed" >&2; exit 1; }
    echo "SELF-TEST PASS [positive]: exact sorted partition GREEN"

    # Sabotage 1: traversal path.
    local sab1="${td}/sab1"
    cp -r "${pos}" "${sab1}"
    printf 'tests/cuda/op/../test_a.cu\ntests/cuda/op/test_b.cu\n' > "${sab1}/scripts/cuda_proof_manifest.txt"
    if check_partitions "${sab1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: traversal sabotage not rejected" >&2; exit 1
    fi
    echo "SELF-TEST PASS [sabotage-traversal]: rejected RED"

    # Sabotage 2: duplicate entry.
    local sab2="${td}/sab2"
    cp -r "${pos}" "${sab2}"
    printf 'tests/cuda/op/test_a.cu\ntests/cuda/op/test_a.cu\ntests/cuda/op/test_b.cu\n' > "${sab2}/scripts/cuda_proof_manifest.txt"
    if check_partitions "${sab2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: duplicate sabotage not rejected" >&2; exit 1
    fi
    echo "SELF-TEST PASS [sabotage-dupe]: rejected RED"

    # Sabotage 3: unsorted entries.
    local sab3="${td}/sab3"
    cp -r "${pos}" "${sab3}"
    printf 'tests/cuda/op/test_b.cu\ntests/cuda/op/test_a.cu\n' > "${sab3}/scripts/cuda_proof_manifest.txt"
    if check_partitions "${sab3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: unsorted sabotage not rejected" >&2; exit 1
    fi
    echo "SELF-TEST PASS [sabotage-unsorted]: rejected RED"

    # Sabotage 4: orphaned test_c.cu on disk.
    local sab4="${td}/sab4"
    cp -r "${pos}" "${sab4}"
    printf 'int main(){return 0;}\n' > "${sab4}/tests/cuda/op/test_c.cu"
    if check_partitions "${sab4}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: orphan sabotage not rejected" >&2; exit 1
    fi
    echo "SELF-TEST PASS [sabotage-orphan]: rejected RED"
    echo "VERDICT: SELF-TEST GREEN"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit 0
fi
check_partitions "${REPO_ROOT}"
