#!/usr/bin/env bash
# security_and_tool_gates.sh — Rule 34 regression gates & tool-binary freshness gate.
# Pure bash/awk/grep (zero dynamic scripting interpreters, zero sleep).
# Checks:
#   1. Tool binary freshness: compiled binaries in tools/ must not be older than tools/*.v.
#   2. Adapter path confinement: parse_one_adapter_spec must invoke validate_adapter_rel_path
#      (or canonical confinement helper) before returning caller-supplied path.
#   3. TLS verification: any SSLConnectConfig{ in src/server/ must set validate: true.
#   4. Inpaint crop stride alignment: compute_inpaint_crop_box must delegate to
#      compute_inpaint_crop_box_aligned with stride > 0 (or enforce alignment explicitly).
#   5. Admin-UI ADR-0002 retirement guard: tools/admin-ui/admin.ts must stay removed and
#      tools/admin-ui/build.sh must fail closed pointing to gen_assets.sh (no tsc rebuild).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
SELF_TEST_TMP=""
trap '[[ -n "${SELF_TEST_TMP}" && -e "${SELF_TEST_TMP}" ]] && rm -rf "${SELF_TEST_TMP}"' EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            REPO_ROOT="${2:-}"
            [[ -n "${REPO_ROOT}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            echo "Usage: security_and_tool_gates.sh [--repo <path>] [--self-test]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

strip_v_comments() {
    awk '{
        line = $0
        sub(/\r$/, "", line)
        n = length(line)
        out = ""
        for (i = 1; i <= n; i++) {
            c = substr(line, i, 1)
            nc = (i < n) ? substr(line, i + 1, 1) : ""
            if (in_block) {
                if (c == "*" && nc == "/") { in_block = 0; i++ }
                continue
            }
            if (in_sq) {
                out = out c
                if (c == "\\" && i < n) { i++; out = out nc } else if (c == "\047") { in_sq = 0 }
                continue
            }
            if (in_dq) {
                out = out c
                if (c == "\\" && i < n) { i++; out = out nc } else if (c == "\"") { in_dq = 0 }
                continue
            }
            if (in_bt) {
                out = out c
                if (c == "\\" && i < n) { i++; out = out nc } else if (c == "`") { in_bt = 0 }
                continue
            }
            if (c == "/" && nc == "/") break
            if (c == "/" && nc == "*") { in_block = 1; i++; continue }
            if (c == "\047") in_sq = 1
            if (c == "\"") in_dq = 1
            if (c == "`") in_bt = 1
            out = out c
        }
        print out
    }' "$1"
}

strip_sh_comments() {
    awk '{
        line = $0
        sub(/\r$/, "", line)
        if (line ~ /^[ \t]*#/) next
        if (line ~ /[ \t]#/) sub(/[ \t]#.*$/, "", line)
        print line
    }' "$1"
}

check_repo() {
    local root="$1"
    local errs=""

    # 1. Compiled tool binary freshness (M6) — covers tools/*.v and split tools/*_src/*.v
    if [[ -d "${root}/tools" ]]; then
        local src bin src_dir
        while IFS= read -r src; do
            [[ -n "${src}" ]] || continue
            bin="${src%.v}"
            if [[ -f "${bin}" && "${src}" -nt "${bin}" ]]; then
                errs+="    stale tool binary: ${bin#"${root}/"} is older than ${src#"${root}/"}"$'\n'
            fi
        done < <(find "${root}/tools" -maxdepth 1 -type f -name '*.v' | sort)
        while IFS= read -r src_dir; do
            [[ -n "${src_dir}" ]] || continue
            bin="${src_dir%_src}"
            if [[ -f "${bin}" ]]; then
                while IFS= read -r src; do
                    [[ -n "${src}" ]] || continue
                    if [[ "${src}" -nt "${bin}" ]]; then
                        errs+="    stale split tool binary: ${bin#"${root}/"} is older than ${src#"${root}/"}"$'\n'
                    fi
                done < <(find "${src_dir}" -type f -name '*.v' | sort)
            fi
        done < <(find "${root}/tools" -maxdepth 1 -type d -name '*_src' | sort)
    fi

    # 2. Adapter path confinement in parse_one_adapter_spec (Rule 34a)
    if [[ -d "${root}/src/server" ]]; then
        local spec_hits
        local spec_rc=0
        spec_hits="$(grep -rlE 'fn parse_one_adapter_spec\(' "${root}/src/server" --include='*.v' --exclude='*_test.v' 2>/dev/null)" || spec_rc=$?
        if [[ "${spec_rc}" -ge 2 ]]; then errs+="    grep error rc=${spec_rc} scanning parse_one_adapter_spec"$'\n'; fi
        if [[ -n "${spec_hits}" ]]; then
            local sf
            while IFS= read -r sf; do
                [[ -n "${sf}" ]] || continue
                if ! strip_v_comments "${sf}" | awk '
                    /fn parse_one_adapter_spec\(/ { in_fn = 1; found = 1; body = "" }
                    in_fn {
                        body = body "\n" $0
                        if ($0 ~ /^}/) {
                            in_fn = 0
                            if (body !~ /validate_adapter_rel_path\(/ && body !~ /realpath\(/ && body !~ /canonical/) {
                                bad = 1
                            }
                        }
                    }
                    END { exit (found && bad) ? 1 : 0 }
                '; then
                    errs+="    ${sf#"${root}/"}: parse_one_adapter_spec missing path confinement check"$'\n'
                fi
            done <<< "${spec_hits}"
        fi
    fi

    # 3. SSLConnectConfig must explicitly set validate: true across src/ and tools/ (Rule 34b)
    local ssl_dirs=()
    [[ -d "${root}/src" ]] && ssl_dirs+=("${root}/src")
    [[ -d "${root}/tools" ]] && ssl_dirs+=("${root}/tools")
    if [[ "${#ssl_dirs[@]}" -gt 0 ]]; then
        local ssl_hits
        local ssl_rc=0
        ssl_hits="$(grep -rlE 'SSLConnectConfig[[:space:]]*\{' "${ssl_dirs[@]}" --include='*.v' --exclude='*_test.v' 2>/dev/null)" || ssl_rc=$?
        if [[ "${ssl_rc}" -ge 2 ]]; then errs+="    grep error rc=${ssl_rc} scanning SSLConnectConfig"$'\n'; fi
        if [[ -n "${ssl_hits}" ]]; then
            local ssl_f
            while IFS= read -r ssl_f; do
                [[ -n "${ssl_f}" ]] || continue
                if ! strip_v_comments "${ssl_f}" | awk '
                    function check_buf() {
                        if (buf !~ /validate[ \t]*:[ \t]*true/ || buf ~ /validate[ \t]*:[ \t]*false/) {
                            printf "%d\n", start_ln
                            bad = 1
                        }
                    }
                    /SSLConnectConfig[ \t]*\{/ {
                        in_cfg = 1; start_ln = FNR; buf = $0
                        depth = gsub(/\{/, "{", $0) - gsub(/\}/, "}", $0)
                        if (depth <= 0) { check_buf(); in_cfg = 0 }
                        next
                    }
                    in_cfg {
                        buf = buf " " $0
                        depth += gsub(/\{/, "{", $0) - gsub(/\}/, "}", $0)
                        if (depth <= 0) { check_buf(); in_cfg = 0 }
                    }
                    END { exit bad ? 1 : 0 }
                ' >/dev/null; then
                    errs+="    ${ssl_f#"${root}/"}: SSLConnectConfig missing validate: true"$'\n'
                fi
            done <<< "${ssl_hits}"
        fi
    fi

    # 4. compute_inpaint_crop_box stride alignment (Rule 34c)
    local mask_file="${root}/src/diffusion/image_mask.v"
    if [[ -f "${mask_file}" ]]; then
        if strip_v_comments "${mask_file}" | grep -qE 'pub fn compute_inpaint_crop_box\('; then
            if ! strip_v_comments "${mask_file}" | awk '
                /pub fn compute_inpaint_crop_box\(/ { in_fn = 1; found = 1; body = "" }
                in_fn {
                    body = body "\n" $0
                    if ($0 ~ /^}/) {
                        in_fn = 0
                        if (body !~ /compute_inpaint_crop_box_aligned\(/ && body !~ /stride/) {
                            bad = 1
                        }
                    }
                }
                END { exit (found && bad) ? 1 : 0 }
            '; then
                errs+="    src/diffusion/image_mask.v: compute_inpaint_crop_box missing stride alignment"$'\n'
            fi
        fi
    fi

    # 5. ADR-0002 retirement guard (no admin.ts or dangling symlink; build.sh fails closed to gen_assets.sh)
    if [[ -e "${root}/tools/admin-ui/admin.ts" || -L "${root}/tools/admin-ui/admin.ts" ]]; then
        errs+="    tools/admin-ui/admin.ts: retired per ADR-0002 and must not exist"$'\n'
    fi
    local admin_build="${root}/tools/admin-ui/build.sh"
    if [[ -f "${admin_build}" ]]; then
        local admin_build_code=""
        admin_build_code="$(strip_sh_comments "${admin_build}")"
        if printf '%s\n' "${admin_build_code}" | grep -qE '(^|[^A-Za-z0-9_])(tsc|force-stale-admin-ts)([^A-Za-z0-9_]|$)'; then
            errs+="    tools/admin-ui/build.sh: must not invoke tsc or reference retired admin-ts flag"$'\n'
        fi
        if ! printf '%s\n' "${admin_build_code}" | grep -q 'gen_assets.sh' || ! printf '%s\n' "${admin_build_code}" | grep -qE 'exit[[:space:]]+1'; then
            errs+="    tools/admin-ui/build.sh: must fail closed (exit 1) and direct callers to gen_assets.sh"$'\n'
        fi
    fi

    if [[ -n "${errs}" ]]; then
        echo "security_and_tool_gates: FAIL" >&2
        printf '%s' "${errs}" >&2
        return 1
    fi
    echo "security_and_tool_gates: PASS"
    return 0
}

run_self_test() {
    local td
    td="$(mktemp -d)"
    SELF_TEST_TMP="${td}"

    local pos="${td}/pos"
    mkdir -p "${pos}/tools/admin-ui" "${pos}/src/server" "${pos}/src/diffusion"
    printf 'fn main() {}\n' > "${pos}/tools/demo.v"
    printf 'bin' > "${pos}/tools/demo"
    touch -d '+2 seconds' "${pos}/tools/demo"
    cat > "${pos}/src/server/api.v" <<'EOF'
module server
fn parse_one_adapter_spec(item string, kind string) !string {
    validate_adapter_rel_path(item, kind)!
    return item
}
fn tls_ok() {
    _ = SSLConnectConfig{
        validate: true
    }
}
EOF
    cat > "${pos}/src/diffusion/image_mask.v" <<'EOF'
module diffusion
pub fn compute_inpaint_crop_box(mask int, pad int, w int, h int) !int {
    return compute_inpaint_crop_box_aligned(mask, pad, w, h, 8)
}
EOF
    cat > "${pos}/tools/admin-ui/build.sh" <<'EOF'
#!/usr/bin/env bash
echo "Use gen_assets.sh" >&2
exit 1
EOF

    check_repo "${pos}" >/dev/null || { echo "SELF-TEST FAIL: positive control failed" >&2; return 1; }

    # Sabotage 1: stale tool binary
    local s1="${td}/s1"; cp -r "${pos}" "${s1}"
    touch -d '+10 seconds' "${s1}/tools/demo.v"
    if check_repo "${s1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: stale tool binary sabotage did not fire RED" >&2; return 1
    fi

    # Sabotage 2: unconfined parse_one_adapter_spec
    local s2="${td}/s2"; cp -r "${pos}" "${s2}"
    sed -i '/validate_adapter_rel_path/d' "${s2}/src/server/api.v"
    if check_repo "${s2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: unconfined adapter path sabotage did not fire RED" >&2; return 1
    fi

    # Sabotage 3: SSLConnectConfig without validate: true
    local s3="${td}/s3"; cp -r "${pos}" "${s3}"
    sed -i 's/validate: true/validate: false/' "${s3}/src/server/api.v"
    if check_repo "${s3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: SSLConnectConfig validate:false sabotage did not fire RED" >&2; return 1
    fi

    # Sabotage 4: compute_inpaint_crop_box without stride alignment
    local s4="${td}/s4"; cp -r "${pos}" "${s4}"
    cat > "${s4}/src/diffusion/image_mask.v" <<'EOF'
module diffusion
pub fn compute_inpaint_crop_box(mask int, pad int, w int, h int) !int {
    return w
}
EOF
    if check_repo "${s4}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: unaligned compute_inpaint_crop_box sabotage did not fire RED" >&2; return 1
    fi

    # Sabotage 5: unguarded tools/admin-ui/build.sh and re-introduced admin.ts
    local s5="${td}/s5"; cp -r "${pos}" "${s5}"
    printf '#!/usr/bin/env bash\nnpx tsc admin.ts\n' > "${s5}/tools/admin-ui/build.sh"
    if check_repo "${s5}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: unguarded admin-ui/build.sh sabotage did not fire RED" >&2; return 1
    fi
    local s5b="${td}/s5b"; cp -r "${pos}" "${s5b}"
    printf '// legacy\n' > "${s5b}/tools/admin-ui/admin.ts"
    if check_repo "${s5b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: re-introduced admin.ts sabotage did not fire RED" >&2; return 1
    fi
    local s5c="${td}/s5c"; cp -r "${pos}" "${s5c}"
    ln -s /nonexistent_adr0002_target "${s5c}/tools/admin-ui/admin.ts"
    if check_repo "${s5c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: dangling admin.ts symlink sabotage did not fire RED" >&2; return 1
    fi

    # Sabotage 1b: stale split tool binary (tools/*_src/*.v)
    local s1b="${td}/s1b"; cp -r "${pos}" "${s1b}"
    mkdir -p "${s1b}/tools/split_demo_src"
    printf 'fn main() {}\n' > "${s1b}/tools/split_demo_src/main.v"
    printf 'bin' > "${s1b}/tools/split_demo"
    touch -d '-10 seconds' "${s1b}/tools/split_demo"
    touch -d '+10 seconds' "${s1b}/tools/split_demo_src/main.v"
    if check_repo "${s1b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: stale split tool binary sabotage did not fire RED" >&2; return 1
    fi
    touch -d '+20 seconds' "${s1b}/tools/split_demo"
    if ! check_repo "${s1b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: fresh split tool binary positive control failed" >&2; return 1
    fi

    echo "VERDICT: SELF-TEST GREEN (2 positives + 8 sabotages = RED)"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

check_repo "${REPO_ROOT}"
