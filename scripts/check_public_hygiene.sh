#!/usr/bin/env bash
# check_public_hygiene.sh — Generic public-repository leak & zero-dynamic-script guard.
# Delegates scanning to the mmap-backed build/bin/es_gate_scan binary (public-hygiene).
# Preserves --repo <path>, --files <file1> ..., and --self-test (4 GREEN + 24 RED arms).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"

SELF_TEST=0
EXPLICIT_FILES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test) SELF_TEST=1; shift ;;
        --repo)
            REPO_ROOT="${2:-}"
            [[ -n "${REPO_ROOT}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            shift 2
            ;;
        --files)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                EXPLICIT_FILES+=("$1")
                shift
            done
            ;;
        -h|--help)
            echo "Usage: check_public_hygiene.sh [--repo <path>] [--files <file1> ...] [--self-test]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Ensure mmap-backed es_gate_scan binary is built and up to date.
# shellcheck source=lib/gate_helpers/ensure_gate_scan.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/ensure_gate_scan.sh"

scan_file_list() {
    local root="$1"
    shift
    "${ES_GATE_SCAN}" public-hygiene "${root}" --files "$@"
}

list_repo_files() {
    local root="$1"
    git -C "${root}" ls-files -co --exclude-standard
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    TMP_DIR="$(mktemp -d)"
    TMP_GIT="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}" "${TMP_GIT}"' EXIT
    mkdir -p "${TMP_DIR}/web/admin/js/core" "${TMP_DIR}/scripts/bench"
    printf 'url = "https://example.org/admin"\n' > "${TMP_DIR}/clean.txt"
    printf '// allowed browser UI asset\n' > "${TMP_DIR}/web/admin.js"
    printf '// allowed modular browser UI asset\n' > "${TMP_DIR}/web/admin/js/core/boot.js"
    printf '// forbidden sibling web JS asset\n' > "${TMP_DIR}/web/other.js"
    printf '// forbidden traversal JS asset\n' > "${TMP_DIR}/web/admin/evil.js"
    printf '#!/usr/bin/env bash\n# comment mentioning %s -c\necho "pure bash"\n' "python3" > "${TMP_DIR}/scripts/clean.sh"
    printf 'path = "/home/alice/models/foo"\n' > "${TMP_DIR}/bad_home.txt"
    printf 'host = "http://192.168.42.99:8888"\n' > "${TMP_DIR}/bad_ip.txt"
    printf 'email = "alice@gmail.com"\n' > "${TMP_DIR}/bad_email.txt"
    printf 'model = "~/models/exl3/sample"\n' > "${TMP_DIR}/bad_model.txt"
    printf 'host = "%s%s"\n' "dot" "26" > "${TMP_DIR}/bad_host.txt"
    printf 'script = "%s%s%s"\n' "release_" "dot" "26" > "${TMP_DIR}/bad_host_under.txt"
    printf 'mnt = "%s%s"\n' "/mnt/" "windows/models" > "${TMP_DIR}/bad_mount.txt"
    bad_host_fn="scripts/release_$(printf '%s%s' 'dot' '26').sh"
    printf '#!/usr/bin/env bash\necho ok\n' > "${TMP_DIR}/${bad_host_fn}"
    printf 'print("nope")\n' > "${TMP_DIR}/bad_script.py"
    printf 'puts "nope"\n' > "${TMP_DIR}/helper.rb"
    printf 'console.log("nope");\n' > "${TMP_DIR}/scripts/foo.js"
    printf 'ref = "%s%s"\n' "/data/reference-" "repos/sample" > "${TMP_DIR}/bad_ref_repo.txt"
    printf 'audit = "%s%s"\n' "/tmp/audit" "50/report.md" > "${TMP_DIR}/bad_tmp_audit.txt"
    printf '#!/usr/bin/env bash\n%s -c "print(1)"\n' "python3" > "${TMP_DIR}/scripts/bad_py3.sh"
    printf '#!/usr/bin/env bash\n%s -c "print(1)"\n' "python" > "${TMP_DIR}/scripts/bad_py.sh"
    printf '#!/usr/bin/env bash\n%s -e "console.log(1)"\n' "node" > "${TMP_DIR}/scripts/bad_node.sh"
    printf '#!/usr/bin/env bash\n%s -e "print 1"\n' "perl" > "${TMP_DIR}/scripts/bad_perl.sh"
    printf '#!/usr/bin/env bash\n%s -e "puts 1"\n' "ruby" > "${TMP_DIR}/scripts/bad_ruby.sh"
    printf '#!/usr/bin/env bash\n%s -c "print(1)"\n' "python3" > "${TMP_DIR}/scripts/bench/legacy_allowed.sh"

    if ! scan_file_list "${TMP_DIR}" "clean.txt" "web/admin.js" "web/admin/js/core/boot.js" "scripts/clean.sh" >/dev/null 2>&1; then
        echo "FAIL: self-test GREEN arm (clean.txt + web/admin.js + web/admin/js/core/boot.js + scripts/clean.sh) unexpectedly failed" >&2
        exit 1
    fi
    for bad in \
        bad_home.txt bad_ip.txt bad_email.txt bad_model.txt bad_host.txt \
        bad_host_under.txt bad_mount.txt "${bad_host_fn}" \
        bad_script.py helper.rb scripts/foo.js web/other.js "web/admin/js/../evil.js" bad_ref_repo.txt bad_tmp_audit.txt \
        scripts/bad_py3.sh scripts/bad_py.sh scripts/bad_node.sh scripts/bad_perl.sh scripts/bad_ruby.sh; do
        if scan_file_list "${TMP_DIR}" "${bad}" >/dev/null 2>&1; then
            echo "FAIL: self-test RED sabotage arm did not catch ${bad}" >&2
            exit 1
        fi
    done

    # Hard-zero enforcement: inline interpreters always fail RED (no legacy baseline grandfathering).
    printf 'scripts/bench/legacy_allowed.sh:1\n' > "${TMP_DIR}/scripts/legacy_inline_interp.fixture"
    if scan_file_list "${TMP_DIR}" "scripts/bench/legacy_allowed.sh" >/dev/null 2>&1; then
        echo "FAIL: self-test RED arm did not catch inline-interpreter hit (no grandfathering allowed)" >&2
        exit 1
    fi
    rm -f "${TMP_DIR}/scripts/legacy_inline_interp.fixture"
    if ! scan_file_list "${TMP_DIR}" "scripts/clean.sh" >/dev/null 2>&1; then
        echo "FAIL: self-test GREEN arm (scripts/clean.sh) unexpectedly failed" >&2
        exit 1
    fi

    # Verify untracked non-ignored files are included by list_repo_files
    git -C "${TMP_GIT}" init -q
    printf 'clean\n' > "${TMP_GIT}/tracked.txt"
    git -C "${TMP_GIT}" add tracked.txt
    printf 'secret = "/home/bob/private"\n' > "${TMP_GIT}/untracked_leak.txt"
    mapfile -t TMP_FILES < <(list_repo_files "${TMP_GIT}")
    if scan_file_list "${TMP_GIT}" "${TMP_FILES[@]}" >/dev/null 2>&1; then
        echo "FAIL: self-test RED sabotage arm did not catch untracked file leak" >&2
        exit 1
    fi

    echo "[PASS] check_public_hygiene.sh --self-test (4 GREEN + 24 RED sabotage arms)"
    exit 0
fi

if [[ "${#EXPLICIT_FILES[@]}" -gt 0 ]]; then
    exec "${ES_GATE_SCAN}" public-hygiene "${REPO_ROOT}" --files "${EXPLICIT_FILES[@]}"
fi
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" && -d "${REPO_ROOT}/.git" ]]; then
    # shellcheck source=lib/gate_helpers/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
    PH_ROOT_ABS="$(cd "${REPO_ROOT}" && pwd)"
    PH_SELF_HASH="$(gate_cache_hash_files "${DEFAULT_REPO_ROOT}" \
        "scripts/check_public_hygiene.sh" \
        "scripts/lib/gate_helpers/ensure_gate_scan.sh" \
        "scripts/lib/gate_helpers/gate_cache.sh" \
        "${ES_GATE_SCAN}")" || PH_SELF_HASH=""
    if [[ -n "${PH_SELF_HASH}" ]]; then
        PH_LS_TMP="$(mktemp "${TMPDIR:-/tmp}/es_ph_ls.XXXXXX")"
        PH_EXIST_TMP="$(mktemp "${TMPDIR:-/tmp}/es_ph_exist.XXXXXX")"
        PH_ABSENT_TMP="$(mktemp "${TMPDIR:-/tmp}/es_ph_absent.XXXXXX")"
        if ! git -C "${PH_ROOT_ABS}" ls-files -co --exclude-standard -z > "${PH_LS_TMP}"; then
            echo "FATAL [public-hygiene]: git ls-files failed in ${PH_ROOT_ABS}" >&2
            rm -f "${PH_LS_TMP}" "${PH_EXIST_TMP}" "${PH_ABSENT_TMP}"
            exit 2
        fi
        while IFS= read -r -d '' _ph_p || [[ -n "${_ph_p}" ]]; do
            [[ -n "${_ph_p}" ]] || continue
            if [[ -f "${PH_ROOT_ABS}/${_ph_p}" ]]; then
                printf '%s\0' "${_ph_p}" >> "${PH_EXIST_TMP}"
            else
                printf 'ABSENT:%s\n' "${_ph_p}" >> "${PH_ABSENT_TMP}"
            fi
        done < "${PH_LS_TMP}"
        rm -f "${PH_LS_TMP}"
        PH_ABSENT_HASH="$(sha256sum "${PH_ABSENT_TMP}")" || PH_ABSENT_HASH=""
        PH_ABSENT_HASH="${PH_ABSENT_HASH%% *}"
        PH_CACHE_HASH="$(gate_cache_hash_nul_stdin "${PH_ROOT_ABS}" "public_hygiene:${PH_SELF_HASH}:${PH_ABSENT_HASH}" < "${PH_EXIST_TMP}")" || PH_CACHE_HASH=""
        rm -f "${PH_EXIST_TMP}" "${PH_ABSENT_TMP}"
        if [[ -n "${PH_CACHE_HASH}" ]] && gate_cache_try_hit "${PH_ROOT_ABS}" "public_hygiene_gate" "${PH_CACHE_HASH}"; then
            exit 0
        fi
    fi
    PH_OUT="$(mktemp "${TMPDIR:-/tmp}/es_ph_out.XXXXXX")"
    PH_RC=0
    "${ES_GATE_SCAN}" public-hygiene "${REPO_ROOT}" > "${PH_OUT}" || PH_RC=$?
    cat "${PH_OUT}"
    if [[ "${PH_RC}" -eq 0 && -n "${PH_CACHE_HASH:-}" ]]; then
        gate_cache_store "${PH_ROOT_ABS}" "public_hygiene_gate" "${PH_CACHE_HASH}" "${PH_OUT}"
    fi
    rm -f "${PH_OUT}"
    exit "${PH_RC}"
fi
exec "${ES_GATE_SCAN}" public-hygiene "${REPO_ROOT}"
