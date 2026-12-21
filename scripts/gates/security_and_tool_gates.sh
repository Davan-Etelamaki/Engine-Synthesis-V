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
#   5. Admin-UI stale-source guard: tools/admin-ui/build.sh must refuse overwriting web/admin.js
#      without explicit --force-stale-admin-ts.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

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

check_repo() {
    local root="$1"
    local errs=""

    # 1. Compiled tool binary freshness (M6)
    if [[ -d "${root}/tools" ]]; then
        local src bin
        while IFS= read -r src; do
            [[ -n "${src}" ]] || continue
            bin="${src%.v}"
            if [[ -f "${bin}" && "${src}" -nt "${bin}" ]]; then
                errs+="    stale tool binary: ${bin#"${root}/"} is older than ${src#"${root}/"}"$'\n'
            fi
        done < <(find "${root}/tools" -maxdepth 1 -type f -name '*.v' | sort)
    fi

    # 2. Adapter path confinement in parse_one_adapter_spec (Rule 34a)
    if [[ -d "${root}/src/server" ]]; then
        local spec_hits
        spec_hits="$(grep -rlE 'fn parse_one_adapter_spec\(' "${root}/src/server" --include='*.v' --exclude='*_test.v' 2>/dev/null || true)"
        if [[ -n "${spec_hits}" ]]; then
            local sf
            while IFS= read -r sf; do
                [[ -n "${sf}" ]] || continue
                if ! awk '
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
                ' "${sf}"; then
                    errs+="    ${sf#"${root}/"}: parse_one_adapter_spec missing path confinement check"$'\n'
                fi
            done <<< "${spec_hits}"
        fi
    fi

    # 3. SSLConnectConfig must explicitly set validate: true (Rule 34b)
    if [[ -d "${root}/src/server" ]]; then
        local ssl_hits
        ssl_hits="$(grep -rlE 'SSLConnectConfig[[:space:]]*\{' "${root}/src/server" --include='*.v' --exclude='*_test.v' 2>/dev/null || true)"
        if [[ -n "${ssl_hits}" ]]; then
            local ssl_f
            while IFS= read -r ssl_f; do
                [[ -n "${ssl_f}" ]] || continue
                if ! awk '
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
                ' "${ssl_f}" >/dev/null; then
                    errs+="    ${ssl_f#"${root}/"}: SSLConnectConfig missing validate: true"$'\n'
                fi
            done <<< "${ssl_hits}"
        fi
    fi

    # 4. compute_inpaint_crop_box stride alignment (Rule 34c)
    local mask_file="${root}/src/diffusion/image_mask.v"
    if [[ -f "${mask_file}" ]]; then
        if grep -qE 'pub fn compute_inpaint_crop_box\(' "${mask_file}"; then
            if ! awk '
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
            ' "${mask_file}"; then
                errs+="    src/diffusion/image_mask.v: compute_inpaint_crop_box missing stride alignment"$'\n'
            fi
        fi
    fi

    # 5. tools/admin-ui/build.sh stale-source guard
    local admin_build="${root}/tools/admin-ui/build.sh"
    if [[ -f "${admin_build}" ]]; then
        if ! grep -q -- '--force-stale-admin-ts' "${admin_build}"; then
            errs+="    tools/admin-ui/build.sh: missing stale-source guard (--force-stale-admin-ts)"$'\n'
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
if [[ "${1:-}" != "--force-stale-admin-ts" ]]; then exit 1; fi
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

    # Sabotage 5: unguarded tools/admin-ui/build.sh
    local s5="${td}/s5"; cp -r "${pos}" "${s5}"
    printf '#!/usr/bin/env bash\necho overwrite\n' > "${s5}/tools/admin-ui/build.sh"
    if check_repo "${s5}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: unguarded admin-ui/build.sh sabotage did not fire RED" >&2; return 1
    fi

    echo "VERDICT: SELF-TEST GREEN (1 positive + 5 sabotages = RED)"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

check_repo "${REPO_ROOT}"
