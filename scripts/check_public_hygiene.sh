#!/usr/bin/env bash
# check_public_hygiene.sh — Generic public-repository leak guard.
# Scans git-tracked text files for hardcoded local home/workspace paths,
# private LAN/CGNAT IPs, Tailscale domains, SSH key filenames, and personal emails.
# Contains ZERO personal/local identifiers; uses purely generic RFC/OS patterns.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SELF_TEST=0
for arg in "$@"; do
    case "${arg}" in
        --self-test) SELF_TEST=1 ;;
        -h|--help)
            echo "Usage: check_public_hygiene.sh [--self-test]"
            exit 0
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done

# Generic patterns that must never appear in a public repository:
#  1. Absolute user home directories (/home/<user>/ or /Users/<user>/)
#  2. Local workspace roots (/data/Repos/)
#  3. Private SSH key filenames (~/.ssh/id_*)
#  4. Tailscale MagicDNS hostnames (*.ts.net)
#  5. RFC 6598 CGNAT / Tailscale overlay IPs (100.64.0.0/10)
#  6. RFC 1918 192.168.x.x LAN IPs (outside explicit SSRF validator & SSRF tests)
#  7. Consumer / internal-local email domains
PAT_HOME_DIR='(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/)'
PAT_WORKSPACE='/data/Repos/'
PAT_SSH_KEY='\.ssh/id_(rsa|ed25519|ecdsa)'
PAT_TAILSCALE='[a-zA-Z0-9-]+\.ts\.net\b'
PAT_CGNAT='\b100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+\b'
PAT_LAN192='\b192\.168\.[0-9]+\.[0-9]+\b'
PAT_EMAIL='[a-zA-Z0-9._%+-]+@(gmail|yahoo|outlook|hotmail)\.com|[a-zA-Z0-9._%+-]+@(team|engine|engine-synthesis|engine-synthesis-v)\.local'

scan_file_list() {
    local root="$1"
    shift
    local files=("$@")
    local hits=0
    local f
    for f in "${files[@]}"; do
        [[ -f "${root}/${f}" ]] || continue
        # Skip binary files
        if ! grep -Iq . "${root}/${f}" 2>/dev/null; then
            continue
        fi
        # Skip this guard script's own regex definitions
        if [[ "${f}" == "scripts/check_public_hygiene.sh" ]]; then
            continue
        fi
        local m=""
        m="$(grep -nE "${PAT_HOME_DIR}|${PAT_WORKSPACE}|${PAT_SSH_KEY}|${PAT_TAILSCALE}|${PAT_EMAIL}" "${root}/${f}" 2>/dev/null || true)"
        if [[ -n "${m}" ]]; then
            printf 'FAIL [public-hygiene] %s:\n%s\n' "${f}" "${m}" >&2
            hits=$((hits + 1))
        fi
        # Allow RFC1918/CGNAT test vectors ONLY in the SSRF validator & its unit tests
        if [[ "${f}" != "src/multimodal/vision.v" && "${f}" != "src/multimodal/vision_test.v" ]]; then
            local ipm=""
            ipm="$(grep -nE "${PAT_CGNAT}|${PAT_LAN192}" "${root}/${f}" 2>/dev/null || true)"
            if [[ -n "${ipm}" ]]; then
                printf 'FAIL [public-hygiene:ip] %s:\n%s\n' "${f}" "${ipm}" >&2
                hits=$((hits + 1))
            fi
        fi
    done
    return "${hits}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    printf 'url = "https://example.org/admin"\n' > "${TMP_DIR}/clean.txt"
    printf 'path = "/home/alice/models/foo"\n' > "${TMP_DIR}/bad_home.txt"
    printf 'host = "http://192.168.42.99:8888"\n' > "${TMP_DIR}/bad_ip.txt"
    printf 'email = "alice@gmail.com"\n' > "${TMP_DIR}/bad_email.txt"

    if ! scan_file_list "${TMP_DIR}" "clean.txt" 2>/dev/null; then
        echo "FAIL: self-test clean arm unexpectedly failed" >&2
        exit 1
    fi
    for bad in bad_home.txt bad_ip.txt bad_email.txt; do
        if scan_file_list "${TMP_DIR}" "${bad}" 2>/dev/null; then
            echo "FAIL: self-test RED sabotage arm did not catch ${bad}" >&2
            exit 1
        fi
    done
    echo "[PASS] check_public_hygiene.sh --self-test (1 GREEN + 3 RED sabotage arms)"
    exit 0
fi

mapfile -t TRACKED_FILES < <(git -C "${REPO_ROOT}" ls-files)
if [[ "${#TRACKED_FILES[@]}" -eq 0 ]]; then
    echo "FATAL: git ls-files returned 0 files" >&2
    exit 2
fi

if ! scan_file_list "${REPO_ROOT}" "${TRACKED_FILES[@]}"; then
    echo "VERDICT: RED (public-repo hygiene violations found)" >&2
    exit 1
fi
echo "[PASS] check_public_hygiene.sh (0 violations across ${#TRACKED_FILES[@]} tracked files)"
