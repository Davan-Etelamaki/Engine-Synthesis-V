#!/usr/bin/env bash
# static_tools_gate.sh — Wires standalone built tools (es-gate-scan clean checks,
# unused-ignore, scan-all advisory summary, tools/mem_torture) and gate_cache
# api_sig_sha256 early-cutoff self-test into compliance with zero legacy suppression.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../lib/cpu_budget.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/cpu_budget.sh"
# shellcheck source=../lib/gate_cache.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh"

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
            echo "Usage: static_tools_gate.sh [--repo <path>] [--self-test]"
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            exit 2 ;;
    esac
done

ensure_mem_torture_bin() {
    local root="$1"
    local src="${root}/tools/mem_torture/main.v"
    local cache_dir="${root}/.v3cache/gate_tools"
    local bin="${cache_dir}/es_mem_torture"
    local stamp="${cache_dir}/es_mem_torture.sha256"
    [[ -f "${src}" ]] || { echo "FATAL: missing ${src}" >&2; return 1; }
    mkdir -p "${cache_dir}"
    local -a mt_inputs=("${src}")
    local extra=""
    for extra in "${root}/tools/mem_torture/fault_inject.h" "${root}/tools/mem_torture/fault_inject.c"; do
        if [[ -f "${extra}" ]]; then
            mt_inputs+=("${extra}")
        fi
    done
    local cur_sha=""
    cur_sha="$(sha256sum "${mt_inputs[@]}" | sha256sum)"
    cur_sha="${cur_sha%% *}"
    if [[ -x "${bin}" && -f "${stamp}" && "$(<"${stamp}")" == "${cur_sha}" ]]; then
        printf '%s\n' "${bin}"
        return 0
    fi
    local v_bin="" cc_bin="gcc" tmp_bin="" tmp_stamp=""
    v_bin="$(command -v v 2>/dev/null || echo "${HOME}/.local/bin/v")"
    [[ -x "${v_bin}" ]] || { echo "FATAL: v compiler not found" >&2; return 1; }
    if command -v clang-23 >/dev/null 2>&1; then
        cc_bin="clang-23"
    elif command -v clang >/dev/null 2>&1; then
        cc_bin="clang"
    fi
    tmp_bin="$(mktemp "${cache_dir}/es_mem_torture.tmp.XXXXXX")"
    tmp_stamp="$(mktemp "${cache_dir}/es_mem_torture.sha.XXXXXX")"
    esv_run_lowprio timeout --foreground -k 5 30 env V3CACHE="${V3CACHE:-/dev/shm/es_vcache_$(id -u)}" \
        "${v_bin}" -cc "${cc_bin}" -enable-globals -o "${tmp_bin}" "${src}" >/dev/null
    chmod 755 "${tmp_bin}"
    mv -Tf "${tmp_bin}" "${bin}"
    printf '%s\n' "${cur_sha}" > "${tmp_stamp}"
    mv -Tf "${tmp_stamp}" "${stamp}"
    printf '%s\n' "${bin}"
}

run_checks() {
    local root="$1"
    local gs_bin="${root}/bin/es-gate-scan"
    if [[ ! -x "${gs_bin}" && -x "${DEFAULT_REPO_ROOT}/bin/es-gate-scan" ]]; then
        gs_bin="${DEFAULT_REPO_ROOT}/bin/es-gate-scan"
    fi
    [[ -x "${gs_bin}" ]] || { echo "FAIL [static_tools_gate]: missing executable bin/es-gate-scan" >&2; return 1; }

    local failed=0 out="" rc=0
    set +e
    out="$(esv_run_lowprio timeout --foreground -k 5 30 "${gs_bin}" check-placeholders "${root}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        echo "FAIL [static_tools_gate:check-placeholders] (rc=${rc})" >&2
        printf '%s\n' "${out}" | head -n 20 >&2
        failed=1
    else
        printf '%s\n' "${out}" | tail -n 1
    fi

    set +e
    out="$(esv_run_lowprio timeout --foreground -k 5 30 "${gs_bin}" check-egress-allowlist "${root}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
        echo "FAIL [static_tools_gate:check-egress-allowlist] (rc=${rc})" >&2
        printf '%s\n' "${out}" | head -n 20 >&2
        failed=1
    else
        printf '%s\n' "${out}" | tail -n 1
    fi

    local scan_json="" ui_cnt=0 pol_cnt=0 saf_cnt=0
    set +e
    scan_json="$(esv_run_lowprio timeout --foreground -k 5 30 "${gs_bin}" scan-all "${root}" --profile-json 2>&1)"
    rc=$?
    set -e
    if [[ -z "${scan_json}" ]] || ! printf '%s' "${scan_json}" | jq -e 'type == "object" and has("unused_ignore_count")' >/dev/null 2>&1; then
        echo "FAIL [static_tools_gate:scan-all] invalid JSON output (rc=${rc})" >&2
        printf '%s\n' "${scan_json}" | head -n 10 >&2
        failed=1
    else
        ui_cnt="$(printf '%s' "${scan_json}" | jq -r '.unused_ignore_count')"
        pol_cnt="$(printf '%s' "${scan_json}" | jq -r '[.checkers[] | select(.id == "policy-lint") | .findings_raw][0] // 0')"
        saf_cnt="$(printf '%s' "${scan_json}" | jq -r '[.checkers[] | select(.id == "safety-lint") | .findings_raw][0] // 0')"
        if [[ "${ui_cnt}" -ne 0 ]]; then
            echo "FAIL [static_tools_gate:unused-ignore] unused_ignore_count=${ui_cnt} (expected 0)" >&2
            failed=1
        else
            echo "[PASS] unused-ignore (0 findings)"
        fi
        # Report legacy advisory counts transparently without masking or suppressing them.
        echo "[INFO] scan-all advisory baseline counts: policy-lint=${pol_cnt} safety-lint=${saf_cnt}"
    fi

    if [[ -f "${root}/tools/mem_torture/main.v" ]]; then
        local mt_bin=""
        mt_bin="$(ensure_mem_torture_bin "${root}")"
        set +e
        out="$(esv_run_lowprio timeout --foreground -k 5 30 "${mt_bin}" 2>&1)"
        rc=$?
        set -e
        if [[ "${rc}" -ne 0 ]]; then
            echo "FAIL [static_tools_gate:mem_torture] (rc=${rc})" >&2
            printf '%s\n' "${out}" >&2
            failed=1
        else
            echo "[PASS] mem_torture (rc=0)"
        fi
    fi

    if [[ "${failed}" -ne 0 ]]; then
        echo "VERDICT: RED" >&2
        return 1
    fi
    echo "VERDICT: GREEN"
    return 0
}

_TMP_CLEAN_DIR=""
trap 'if [[ -n "${_TMP_CLEAN_DIR}" && -d "${_TMP_CLEAN_DIR}" ]]; then rm -rf "${_TMP_CLEAN_DIR}"; fi' EXIT

run_self_test() {
    _TMP_CLEAN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_static_tools_st.XXXXXX")"
    local td="${_TMP_CLEAN_DIR}"
    local pos="${td}/pos" sab_ph="${td}/sab_ph" sab_eg="${td}/sab_eg"
    mkdir -p "${pos}/src/mod" "${pos}/.v3cache" "${sab_ph}/src/mod" "${sab_eg}/src/mod"
    printf 'module mod\npub fn ok() int { return 42 }\n' > "${pos}/src/mod/a.v"
    local sha_a=""
    sha_a="$(sha256sum "${pos}/src/mod/a.v")"
    sha_a="${sha_a%% *}"
    local fake_api="1111111111111111111111111111111111111111111111111111111111111111"
    printf '{"files":{"src/mod/a.v":{"parse_ok":true,"sha256":"%s","api_sig_sha256":"%s"}}}\n' \
        "${sha_a}" "${fake_api}" > "${pos}/.v3cache/solution_graph.json"

    # A2-G7 api_sig_sha256 positive + stale-fallback sabotage proofs.
    local api_got="" raw_got=""
    api_got="$(gate_cache_emit_api_sig_hash "${pos}" "src/mod/a.v")"
    if [[ "${api_got}" != "api:${fake_api}" ]]; then
        echo "SELF-TEST FAIL: expected api:${fake_api}, got ${api_got}" >&2
        exit 1
    fi
    printf 'module mod\npub fn ok() int { return 43 }\n' > "${pos}/src/mod/a.v"
    raw_got="$(gate_cache_emit_api_sig_hash "${pos}" "src/mod/a.v")"
    if [[ "${raw_got}" != raw:* ]]; then
        echo "SELF-TEST FAIL: stale graph entry did not fall back to raw SHA-256 (got ${raw_got})" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [api_sig_sha256]: fresh hit + stale raw fallback"

    # Positive control on clean repo fixture.
    printf 'module mod\npub fn ok() int { return 42 }\n' > "${pos}/src/mod/a.v"
    run_checks "${pos}" >/dev/null || { echo "SELF-TEST FAIL: positive control failed" >&2; exit 1; }
    echo "SELF-TEST PASS [positive]: clean fixture GREEN"

    # Sabotage 1: placeholder marker must fail check-placeholders RED.
    local ph_tok="REPLACE""_ME"
    printf 'module mod\npub fn bad() {\n\t// %s\n\treturn\n}\n' "${ph_tok}" > "${sab_ph}/src/mod/b.v"
    local ph_rc=0 ph_out=""
    set +e
    ph_out="$(run_checks "${sab_ph}" 2>&1)"
    ph_rc=$?
    set -e
    if [[ "${ph_rc}" -eq 0 ]]; then
        printf '%s\n' "${ph_out}" >&2
        echo "SELF-TEST FAIL: placeholder sabotage did not fail RED" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-placeholder]: rejected RED"

    # Sabotage 2: wildcard egress/allowlist must fail check-egress-allowlist RED.
    local eg_key="allowed""_hosts"
    printf 'module mod\npub const %s = ["*"]\n' "${eg_key}" > "${sab_eg}/src/mod/c.v"
    local eg_rc=0 eg_out=""
    set +e
    eg_out="$(run_checks "${sab_eg}" 2>&1)"
    eg_rc=$?
    set -e
    if [[ "${eg_rc}" -eq 0 ]]; then
        printf '%s\n' "${eg_out}" >&2
        echo "SELF-TEST FAIL: egress sabotage did not fail RED" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-egress]: rejected RED"
    echo "VERDICT: SELF-TEST GREEN"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit 0
fi
run_checks "${REPO_ROOT}"
