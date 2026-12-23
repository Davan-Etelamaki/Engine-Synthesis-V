#!/usr/bin/env bash
# ensure_gate_scan.sh — Build/refresh build/bin/es_gate_scan on demand with flock protection.
# Can be sourced (exports ES_GATE_SCAN) or executed directly (prints binary path).
set -euo pipefail

_ensure_gate_scan_main() {
    local script_dir repo_root bin_dir bin_path lock_file src_dir need_build=0 f tmp_bin
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    repo_root="$(cd "${script_dir}/../.." && pwd)"
    bin_dir="${repo_root}/build/bin"
    bin_path="${bin_dir}/es_gate_scan"
    lock_file="${repo_root}/build/.es_gate_scan.lock"
    src_dir="${repo_root}/tools/gate_scan"

    if [[ ! -d "${src_dir}" ]]; then
        echo "FATAL: missing gate_scan source dir: ${src_dir}" >&2
        return 2
    fi

    _needs_rebuild() {
        if [[ ! -x "${bin_path}" ]]; then
            return 0
        fi
        local vf
        for vf in "${src_dir}"/*.v; do
            [[ -f "${vf}" ]] || continue
            if [[ "${vf}" -nt "${bin_path}" ]]; then
                return 0
            fi
        done
        return 1
    }

    if _needs_rebuild; then
        mkdir -p "${bin_dir}"
        (
            flock -x 9
            if _needs_rebuild; then
                tmp_bin="${bin_path}.tmp.$$"
                if command -v gcc >/dev/null 2>&1; then
                    v_flags=(-cc gcc -cflags -O2)
                else
                    v_flags=()
                fi
                if ! v "${v_flags[@]}" -o "${tmp_bin}" "${src_dir}" >/dev/null 2>&1; then
                    rm -f "${tmp_bin}"
                    v "${v_flags[@]}" -o "${tmp_bin}" "${src_dir}" >&2
                    rm -f "${tmp_bin}"
                    exit 1
                fi
                chmod +x "${tmp_bin}"
                mv -f "${tmp_bin}" "${bin_path}"
            fi
        ) 9>"${lock_file}"
    fi

    ES_GATE_SCAN="${bin_path}"
    export ES_GATE_SCAN
}

_ensure_gate_scan_main
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf '%s\n' "${ES_GATE_SCAN}"
fi
