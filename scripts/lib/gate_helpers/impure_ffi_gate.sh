# impure_ffi_gate.sh — Extracted impure FFI/asm gate and selftests
# sourced by scripts/lib/gate_helpers/compliance_scorecard_scan.sh.

run_impure_ffi_gate() {
    local target_repo="$1"
    local src_dir="${target_repo}/src"
    if [[ ! -d "${src_dir}" ]]; then
        echo "impure_ffi_gate: FAIL (missing ${src_dir})" >&2
        return 1
    fi
    local v_bin=""
    if [[ -n "${V:-}" ]]; then
        if [[ "${V}" != */* ]]; then
            if ! v_bin="$(command -v "${V}" 2>/dev/null)" || [[ -z "${v_bin}" || ! -f "${v_bin}" || ! -x "${v_bin}" ]]; then
                echo "impure_ffi_gate: FAIL (v compiler not found: ${V})" >&2
                return 1
            fi
        elif [[ -x "${V}" ]]; then
            v_bin="${V}"
        fi
    fi
    if [[ -z "${v_bin}" ]]; then
        if command -v v >/dev/null 2>&1; then
            v_bin="$(command -v v)"
        elif [[ -x "${HOME}/.local/bin/v" ]]; then
            v_bin="${HOME}/.local/bin/v"
        else
            echo "impure_ffi_gate: FAIL (v compiler not found)" >&2
            return 1
        fi
    fi
    if [[ "${v_bin}" != */* || ! -f "${v_bin}" || ! -x "${v_bin}" ]]; then
        echo "impure_ffi_gate: FAIL (v compiler not executable: ${v_bin})" >&2
        return 1
    fi
    local list_tmp="" out_tmp="" ur_rc=0 fcount=0
    list_tmp="$(mktemp)"
    out_tmp="$(mktemp)"
    find "${src_dir}" -type f -name '*.v' \
        ! -name '*_test.v' \
        ! -path "${src_dir}/cuda/*.c.v" \
        ! -path "${src_dir}/sys/*.c.v" \
        -print0 | LC_ALL=C sort -z > "${list_tmp}"
    fcount="$(tr -cd '\0' < "${list_tmp}" | wc -c)"
    if [[ "${fcount}" -eq 0 ]]; then
        rm -f "${list_tmp}" "${out_tmp}"
        echo "impure_ffi_gate: PASS (0 plain non-test .v files outside src/cuda/*.c.v and src/sys/*.c.v)"
        return 0
    fi
    local imp_cache_hash="" imp_fn_dig="" v_real="" v_dir="" v_dig="" v_ver="" ur_tool_dig="none" _ur_sha=""
    if [[ "${SELF_TEST:-0}" -eq 0 && "${target_repo}" == "${DEFAULT_REPO_ROOT:-}" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        if imp_fn_dig="$(declare -f run_impure_ffi_gate | sha256sum)"; then
            imp_fn_dig="${imp_fn_dig%% *}"
        else
            imp_fn_dig=""
        fi
        if ! v_real="$(readlink -f "${v_bin}" 2>/dev/null)" || [[ -z "${v_real}" ]]; then
            v_real="${v_bin}"
        fi
        if v_dig="$(sha256sum "${v_real}")"; then
            v_dig="${v_dig%% *}"
        else
            v_dig=""
        fi
        v_dir="$(dirname "${v_real}")"
        if [[ -x "${v_dir}/cmd/tools/vunsafe-report" ]]; then
            if _ur_sha="$(sha256sum "${v_dir}/cmd/tools/vunsafe-report")"; then
                ur_tool_dig="${_ur_sha%% *}"
            else
                v_dig=""
            fi
        fi
        if [[ -f "${v_dir}/cmd/tools/vunsafe-report.v" ]]; then
            if _ur_sha="$(sha256sum "${v_dir}/cmd/tools/vunsafe-report.v")"; then
                ur_tool_dig="${ur_tool_dig}:${_ur_sha%% *}"
            else
                v_dig=""
            fi
        fi
        if [[ -n "${imp_fn_dig}" && -n "${v_dig}" ]]; then
            if ! v_ver="$("${v_bin}" version 2>/dev/null | head -n 1)"; then
                v_ver=""
            fi
        fi
        if [[ -n "${imp_fn_dig}" && -n "${v_dig}" && -n "${v_ver}" ]]; then
            if imp_cache_hash="$(gate_cache_hash_nul_stdin "${target_repo}" "impure_ffi_gate:${imp_fn_dig}:${v_real}:${v_dig}:${ur_tool_dig}:${v_ver}" < "${list_tmp}")"; then
                if [[ -n "${imp_cache_hash}" ]] && gate_cache_try_hit "${target_repo}" "impure_ffi_gate" "${imp_cache_hash}"; then
                    rm -f "${list_tmp}" "${out_tmp}"
                    return 0
                fi
            else
                imp_cache_hash=""
            fi
        fi
    fi
    set +e
    xargs -0 -r -n 128 "${v_bin}" unsafe-report -d ffi,asm < "${list_tmp}" > "${out_tmp}" 2>&1
    ur_rc=$?
    set -e
    if [[ "${ur_rc}" -ne 0 ]]; then
        echo "impure_ffi_gate: FAIL (v unsafe-report -d ffi,asm rc=${ur_rc}, scanned=${fcount})" >&2
        tail -n 30 "${out_tmp}" >&2
        rm -f "${list_tmp}" "${out_tmp}"
        return 1
    fi
    # v unsafe-report counts C. call sites, not bare extern `fn C.*` declarations;
    # reject bare declarations outside src/{cuda,sys}/*.c.v fail-closed as well.
    local decl_hits="" decl_rc=0
    set +e
    decl_hits="$(xargs -0 -r sh -c '
        grep -HnE "^[[:space:]]*(pub[[:space:]]+)?fn[[:space:]]+C\.[A-Za-z_]" "$@"
        rc=$?
        if [ "$rc" -le 1 ]; then exit 0; fi
        exit 2
    ' _ < "${list_tmp}" 2>&1)"
    decl_rc=$?
    set -e
    if [[ "${decl_rc}" -ne 0 ]]; then
        echo "impure_ffi_gate: FAIL (grep error rc=${decl_rc} scanning for fn C. declarations)" >&2
        printf '%s\n' "${decl_hits}" >&2
        rm -f "${list_tmp}" "${out_tmp}"
        return 1
    fi
    if [[ -n "${decl_hits}" ]]; then
        echo "impure_ffi_gate: FAIL (extern fn C. declaration outside src/cuda/*.c.v and src/sys/*.c.v):" >&2
        printf '%s\n' "${decl_hits}" | head -n 30 >&2
        rm -f "${list_tmp}" "${out_tmp}"
        return 1
    fi
    printf 'impure_ffi_gate: PASS (scanned=%s, ffi=0, asm=0 outside src/cuda/*.c.v and src/sys/*.c.v)\n' "${fcount}" > "${out_tmp}"
    cat "${out_tmp}"
    if [[ -n "${imp_cache_hash}" ]]; then
        gate_cache_store "${target_repo}" "impure_ffi_gate" "${imp_cache_hash}" "${out_tmp}"
    fi
    rm -f "${list_tmp}" "${out_tmp}"
    return 0
}

run_zero_compiler_warnings_selftest() {
    local tmp_dir="$1"
    local zw_fix="${tmp_dir}/zw_fix"
    mkdir -p "${zw_fix}/src" "${zw_fix}/bin"
    printf 'module main\n' > "${zw_fix}/src/ok.v"
    cat > "${zw_fix}/bin/mock_v_ok" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    cat > "${zw_fix}/bin/mock_v_warn" <<'EOF'
#!/usr/bin/env bash
echo "src/ok.v:1:1: warning: unused variable 'x'" >&2
exit 0
EOF
    cat > "${zw_fix}/bin/mock_v_notice" <<'EOF'
#!/usr/bin/env bash
echo "src/ok.v:1:1: notice: deprecated syntax" >&2
exit 0
EOF
    chmod +x "${zw_fix}/bin/mock_v_ok" "${zw_fix}/bin/mock_v_warn" "${zw_fix}/bin/mock_v_notice"
    if ! V="${zw_fix}/bin/mock_v_ok" run_zero_compiler_warnings_gate "${zw_fix}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: zero_compiler_warnings_gate positive control failed" >&2
        return 1
    fi
    if V="${zw_fix}/bin/mock_v_warn" run_zero_compiler_warnings_gate "${zw_fix}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: zero_compiler_warnings_gate did not fail RED on warning:" >&2
        return 1
    fi
    if V="${zw_fix}/bin/mock_v_notice" run_zero_compiler_warnings_gate "${zw_fix}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: zero_compiler_warnings_gate did not fail RED on notice:" >&2
        return 1
    fi
    return 0
}

run_impure_ffi_selftest() {
    local tmp_dir="$1"
    local imp_ok="${tmp_dir}/imp_ok" imp_ffi="${tmp_dir}/imp_ffi" imp_asm="${tmp_dir}/imp_asm"
    mkdir -p "${imp_ok}/src/ops" "${imp_ok}/src/cuda" "${imp_ok}/src/sys"
    printf 'module ops\npub fn pure_add(a int, b int) int { return a + b }\n' > "${imp_ok}/src/ops/pure.v"
    printf 'module cuda\nfn C.es_ok()\npub fn call_ok() { C.es_ok() }\n' > "${imp_ok}/src/cuda/hal.c.v"
    printf 'module sys\nfn C.open(p &char, f int) int\n' > "${imp_ok}/src/sys/io.c.v"
    if ! run_impure_ffi_gate "${imp_ok}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: impure_ffi_gate rejected clean plain .v + src/{cuda,sys}/*.c.v fixture" >&2
        return 1
    fi
    cp -r "${imp_ok}" "${imp_ffi}"
    printf 'module ops\nfn C.malloc(n int) voidptr\n' > "${imp_ffi}/src/ops/leak.v"
    if run_impure_ffi_gate "${imp_ffi}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: impure_ffi_gate did not fail RED on C. FFI in plain src/ops/leak.v" >&2
        return 1
    fi
    cp -r "${imp_ok}" "${imp_asm}"
    printf 'module ops\npub fn bad_asm() { asm amd64 { nop } }\n' > "${imp_asm}/src/ops/asm_leak.v"
    if run_impure_ffi_gate "${imp_asm}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: impure_ffi_gate did not fail RED on asm in plain src/ops/asm_leak.v" >&2
        return 1
    fi
    return 0
}
