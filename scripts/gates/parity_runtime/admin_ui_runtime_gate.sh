#!/usr/bin/env bash
# admin_ui_runtime_gate.sh — Full-file JS syntax check + UI action dispatcher/DOM check +
# real recursive DOM/SVG VM harness + bidi/zero-width spoof scan + static WCAG 2.2 checks.
# Delegates execution to compiled bin/es-ui-gate (tools/ui_gate/*.v), auto-building if stale,
# and caches PASS results by content hash via scripts/lib/gate_helpers/gate_cache.sh (< 50ms warm).
set -euo pipefail
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
BIN="${DEFAULT_REPO_ROOT}/bin/es-ui-gate"
SRC_DIR="${DEFAULT_REPO_ROOT}/tools/ui_gate"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
fi

REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
ORIG_ARGS=("$@")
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
            break ;;
        *)
            shift ;;
    esac
done

ensure_binary() {
    local need_build=0
    if [[ ! -x "${BIN}" ]]; then
        need_build=1
    else
        local f
        for f in "${SRC_DIR}"/*.v; do
            [[ -f "${f}" ]] || continue
            if [[ "${f}" -nt "${BIN}" ]]; then
                need_build=1
                break
            fi
        done
    fi
    if [[ "${need_build}" -eq 1 ]]; then
        mkdir -p "$(dirname "${BIN}")"
        local tmp_bin="${BIN}.tmp.$$"
        trap 'rm -f "${tmp_bin}"' RETURN
        v -cc gcc -O2 -o "${tmp_bin}" "${SRC_DIR}"
        mv -Tf "${tmp_bin}" "${BIN}"
    fi
}

ensure_binary

if [[ "${SELF_TEST}" -eq 1 ]]; then
    exec "${BIN}" "${ORIG_ARGS[@]}"
fi

ui_cache_hash=""
if [[ -d "${REPO_ROOT}" && ( -f "${REPO_ROOT}/web/admin.js" || -d "${REPO_ROOT}/web/admin/js" ) ]] && declare -F gate_cache_hash_files >/dev/null 2>&1; then
    ui_root_abs="$(cd "${REPO_ROOT}" && pwd)"
    if ! ui_bin_meta="$(stat -c '%Y:%s' "${BIN}")"; then
        echo "FAIL [admin_ui_runtime_gate]: failed to stat ${BIN}" >&2
        exit 1
    fi
    ui_files=("scripts/gates/parity_runtime/admin_ui_runtime_gate.sh")
    [[ -f "${ui_root_abs}/web/admin.js" ]] && ui_files+=("web/admin.js")
    for ui_v in "${SRC_DIR}"/*.v; do
        [[ -f "${ui_v}" ]] || continue
        case "${ui_v}" in
            *_test.v) continue ;;
        esac
        ui_files+=("tools/ui_gate/$(basename "${ui_v}")")
    done
    [[ -f "${ui_root_abs}/web/admin.html" ]] && ui_files+=("web/admin.html")
    for ui_sub in partials css js; do
        if [[ -d "${ui_root_abs}/web/admin/${ui_sub}" ]]; then
            ui_sub_found=""
            if ! ui_sub_found="$(cd "${ui_root_abs}" && find "web/admin/${ui_sub}" -type f | LC_ALL=C sort)"; then
                echo "FAIL [admin_ui_runtime_gate]: failed to scan web/admin/${ui_sub}" >&2
                exit 1
            fi
            if [[ -n "${ui_sub_found}" ]]; then
                while IFS= read -r ui_sub_f; do
                    [[ -n "${ui_sub_f}" ]] && ui_files+=("${ui_sub_f}")
                done <<< "${ui_sub_found}"
            fi
        fi
    done
    ui_raw_hash=""
    if ui_raw_hash="$(gate_cache_hash_files "${ui_root_abs}" "${ui_files[@]}")"; then
        ui_cache_hash="$(printf 'admin_ui_rt_v3:%s:%s\n' "${ui_bin_meta}" "${ui_raw_hash}" | sha256sum | awk '{print $1}')"
        if [[ -n "${ui_cache_hash}" ]] && gate_cache_try_hit "${ui_root_abs}" "admin_ui_runtime_gate" "${ui_cache_hash}"; then
            exit 0
        fi
    fi
fi

ui_out="$(mktemp "${TMPDIR:-/tmp}/es_ui_gate.XXXXXX")"
trap 'rm -f "${ui_out}"' EXIT
if "${BIN}" "${ORIG_ARGS[@]}" > "${ui_out}" 2>&1; then
    cat "${ui_out}"
    if [[ -n "${ui_cache_hash}" ]]; then
        gate_cache_store "${ui_root_abs}" "admin_ui_runtime_gate" "${ui_cache_hash}" "${ui_out}"
    fi
    exit 0
else
    rc=$?
    cat "${ui_out}" >&2
    exit "${rc}"
fi
