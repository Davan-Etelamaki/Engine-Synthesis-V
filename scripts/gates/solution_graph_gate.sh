#!/usr/bin/env bash
# Fail-closed gate running bin/es-solution-graph --diff --git-diff (auto-rebuilds only when stale).
# Enforces all error-severity AST/CFG/flow/memory checks on dirty diffs, including:
#   unbounded-struct-collection, goroutine-spawn-in-hot-path,
#   unpaired-native-alloc, unbounded-cache-zero-limit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test) SELF_TEST=1; shift ;;
        --repo) REPO_ROOT="$2"; shift 2 ;;
        *) echo "ERROR: unknown arg: $1" >&2; exit 2 ;;
    esac
done

ensure_binary() {
    local root="$1"
    local bin="${root}/bin/es-solution-graph"
    local src_dir="${root}/tools/solution_graph"
    if [[ ! -d "${src_dir}" ]]; then
        bin="${DEFAULT_REPO_ROOT}/bin/es-solution-graph"
        src_dir="${DEFAULT_REPO_ROOT}/tools/solution_graph"
    fi
    local need_build=0
    if [[ ! -x "${bin}" ]]; then
        need_build=1
    else
        local f
        for f in "${src_dir}"/*.v; do
            [[ -f "${f}" ]] || continue
            if [[ "${f}" -nt "${bin}" ]]; then
                need_build=1
                break
            fi
        done
    fi
    if [[ "${need_build}" -eq 1 ]]; then
        mkdir -p "$(dirname "${bin}")"
        v -cc gcc -O2 -o "${bin}.tmp.$$" "${src_dir}"
        mv -f "${bin}.tmp.$$" "${bin}"
    fi
    printf '%s\n' "${bin}"
}

BIN="$(ensure_binary "${REPO_ROOT}")"

if [[ "${SELF_TEST}" -eq 1 ]]; then
    "${BIN}" --self-test
    exit $?
fi

"${BIN}" --diff --git-diff --root="${REPO_ROOT}"
