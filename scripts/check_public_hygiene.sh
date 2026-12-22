#!/usr/bin/env bash
# check_public_hygiene.sh — Generic public-repository leak & zero-dynamic-script guard.
# Scans ALL tracked, staged, and untracked non-ignored files in parallel batches for
# dynamic scripting languages (Python/Ruby/Perl/Lua/PHP/ESM/JS outside web/admin.js),
# inline dynamic-interpreter calls in scripts/**/*.sh (shrink-only legacy_py_debt.baseline),
# hardcoded local home/workspace/model paths, internal host aliases, private LAN/CGNAT IPs,
# Tailscale domains, SSH key filenames, and personal emails.
# Contains ZERO personal identifiers; uses generic RFC/OS/repo-hygiene patterns.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"

SELF_TEST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test) SELF_TEST=1; shift ;;
        --repo)
            REPO_ROOT="${2:-}"
            [[ -n "${REPO_ROOT}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            shift 2
            ;;
        -h|--help)
            echo "Usage: check_public_hygiene.sh [--repo <path>] [--self-test]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Generic patterns that must never appear in a public repository:
PAT_HOME_DIR='(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/)'
PAT_WORKSPACE='/data/Repos/'
PAT_REF_PATHS='(/data/reference-repos|/tmp/audit50)'
PAT_LOCAL_MODEL='(models/exl3/|3\.05bpw|NemoChonk-Nano-EXL3|qwen3-0\.6b-testbed)'
PAT_INTERNAL_HOST='(^|[^a-zA-Z0-9])dot26([^a-zA-Z0-9]|$)'
PAT_LOCAL_MOUNT='/mnt/windows'
PAT_SSH_KEY='\.ssh/id_(rsa|ed25519|ecdsa)'
PAT_TAILSCALE='[a-zA-Z0-9-]+\.ts\.net\b'
PAT_CGNAT='\b100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+\b'
PAT_LAN192='\b192\.168\.[0-9]+\.[0-9]+\b'
PAT_EMAIL='[a-zA-Z0-9._%+-]+@(gmail|yahoo|outlook|hotmail)\.com|[a-zA-Z0-9._%+-]+@(team|engine|engine-synthesis|engine-synthesis-v)\.local'

PAT_MAIN="${PAT_HOME_DIR}|${PAT_WORKSPACE}|${PAT_REF_PATHS}|${PAT_LOCAL_MODEL}|${PAT_INTERNAL_HOST}|${PAT_LOCAL_MOUNT}|${PAT_SSH_KEY}|${PAT_TAILSCALE}|${PAT_EMAIL}"
PAT_IP="${PAT_CGNAT}|${PAT_LAN192}"
PAT_DYNAMIC_SCRIPT='\.(py|pyw|rb|pl|pm|lua|php|mjs|cjs)$'
PAT_JS='\.js$'
PAT_INLINE_INTERP='(^|[;&|`($[:space:]"'"'"'])(python3([[:space:]]|$)|python[[:space:]]|node[[:space:]]|perl[[:space:]]|ruby[[:space:]])'

JOBS="$(nproc 2>/dev/null || echo 4)"
if [[ "${JOBS}" -lt 1 ]]; then JOBS=1; fi

check_no_inline_python() {
    local root="$1"
    shift
    local files=("$@")
    local baseline_file="${root}/scripts/legacy_py_debt.baseline"
    local tmp_hits
    tmp_hits="$(mktemp)"
    local sh_files=()
    local f
    for f in "${files[@]}"; do
        [[ "${f}" == scripts/*.sh ]] || continue
        [[ "${f}" == "scripts/check_public_hygiene.sh" ]] && continue
        [[ -f "${root}/${f}" ]] || continue
        sh_files+=("${f}")
    done

    if [[ "${#sh_files[@]}" -eq 0 ]]; then
        rm -f "${tmp_hits}"
        return 0
    fi

    # Scan all shell scripts in one awk pass (skipping comment lines and echo/skip/printf-only prose).
    local awk_rc=0
    (
        cd "${root}"
        LC_ALL=C awk -v pat="${PAT_INLINE_INTERP}" '
            {
                sub(/\r$/, "")
                if ($0 ~ /^[ \t]*#/) next
                line = $0
                # Strip inline shell comments introduced by whitespace + #
                if (line ~ /[ \t]#/) {
                    sub(/[ \t]#.*$/, "", line)
                }
                if (line ~ /^[ \t]*(echo|printf|skip)[ \t]+"[^"`$]*"[ \t]*$/) next
                if (line ~ pat) {
                    printf "%s\t%d\t%s\n", FILENAME, FNR, $0
                }
            }
        ' "${sh_files[@]}"
    ) > "${tmp_hits}" || awk_rc=$?
    if [[ "${awk_rc}" -ne 0 ]]; then
        printf 'FAIL [public-hygiene:no-inline-python] awk scan failed (rc=%d)\n' "${awk_rc}" >&2
        rm -f "${tmp_hits}"
        return 1
    fi

    local rc=0
    if [[ -f "${baseline_file}" ]]; then
        local eval_out=""
        eval_out="$(awk '
            FILENAME == ARGV[1] {
                sub(/\r$/, "")
                sub(/#.*$/, "")
                gsub(/^[ \t]+|[ \t]+$/, "")
                if ($0 != "") base[$0] = 1
                next
            }
            {
                file = $1
                seen[file] = 1
                if (!(file in base)) {
                    printf "FAIL [public-hygiene:no-inline-python] %s:%s: %s\n", $1, $2, $3
                    bad++
                }
            }
            END {
                for (b in base) {
                    if (!(b in seen)) {
                        printf "FAIL [public-hygiene:no-inline-python-stale] %s is clean; remove from scripts/legacy_py_debt.baseline\n", b
                        bad++
                    }
                }
                if (bad > 0) exit 1
            }
        ' "${baseline_file}" "${tmp_hits}" 2>&1)" || {
            printf '%s\n' "${eval_out}" >&2
            rc=1
        }
    else
        if [[ -s "${tmp_hits}" ]]; then
            awk -F'\t' '{ printf "FAIL [public-hygiene:no-inline-python] %s:%s: %s\n", $1, $2, $3 }' "${tmp_hits}" >&2
            rc=1
        fi
    fi

    rm -f "${tmp_hits}"
    return "${rc}"
}

scan_file_list() {
    local root="$1"
    shift
    local files=("$@")
    local hits=0
    local text_files=()
    local ip_files=()
    local f

    for f in "${files[@]}"; do
        [[ -f "${root}/${f}" ]] || continue
        if [[ "${f}" =~ ${PAT_INTERNAL_HOST} ]]; then
            printf 'FAIL [public-hygiene:internal-host-filename] forbidden internal host in filename: %s\n' "${f}" >&2
            hits=$((hits + 1))
            continue
        fi
        if [[ "${f}" =~ ${PAT_DYNAMIC_SCRIPT} ]]; then
            printf 'FAIL [public-hygiene:dynamic-script] forbidden script file: %s\n' "${f}" >&2
            hits=$((hits + 1))
            continue
        fi
        if [[ "${f}" =~ ${PAT_JS} && "${f}" != "web/admin.js" ]]; then
            printf 'FAIL [public-hygiene:js-outside-web] forbidden JS asset outside web/admin.js: %s\n' "${f}" >&2
            hits=$((hits + 1))
            continue
        fi
        if [[ "${f}" == "scripts/check_public_hygiene.sh" ]]; then
            continue
        fi
        text_files+=("${f}")
        if [[ "${f}" != "src/multimodal/vision.v" && "${f}" != "src/multimodal/vision_test.v" ]]; then
            ip_files+=("${f}")
        fi
    done

    local tmpd
    tmpd="$(mktemp -d)"

    # Vectorized parallel grep -rnIE (skips binary files natively without per-file fork).
    if [[ "${#text_files[@]}" -gt 0 ]]; then
        local main_rc=0
        (
            cd "${root}"
            printf '%s\0' "${text_files[@]}" \
                | LC_ALL=C xargs -0 -r -n 128 -P "${JOBS}" bash -c '
                    pat="$1"; shift
                    grep -HnIE "${pat}" "$@"
                    rc=$?
                    if [[ "${rc}" -le 1 ]]; then exit 0; fi
                    exit "${rc}"
                ' _ "${PAT_MAIN}"
        ) > "${tmpd}/main.hits" || main_rc=$?
        if [[ "${main_rc}" -ne 0 ]]; then
            printf 'FAIL [public-hygiene:grep] PAT_MAIN scan failed (rc=%d)\n' "${main_rc}" >&2
            hits=$((hits + 1))
        fi
        if [[ -s "${tmpd}/main.hits" ]]; then
            awk '{ printf "FAIL [public-hygiene] %s\n", $0 }' "${tmpd}/main.hits" >&2
            hits=$((hits + 1))
        fi
    fi

    if [[ "${#ip_files[@]}" -gt 0 ]]; then
        local ip_rc=0
        (
            cd "${root}"
            printf '%s\0' "${ip_files[@]}" \
                | LC_ALL=C xargs -0 -r -n 128 -P "${JOBS}" bash -c '
                    pat="$1"; shift
                    grep -HnIE "${pat}" "$@"
                    rc=$?
                    if [[ "${rc}" -le 1 ]]; then exit 0; fi
                    exit "${rc}"
                ' _ "${PAT_IP}"
        ) > "${tmpd}/ip.hits" || ip_rc=$?
        if [[ "${ip_rc}" -ne 0 ]]; then
            printf 'FAIL [public-hygiene:grep] PAT_IP scan failed (rc=%d)\n' "${ip_rc}" >&2
            hits=$((hits + 1))
        fi
        if [[ -s "${tmpd}/ip.hits" ]]; then
            awk '{ printf "FAIL [public-hygiene:ip] %s\n", $0 }' "${tmpd}/ip.hits" >&2
            hits=$((hits + 1))
        fi
    fi

    rm -rf "${tmpd}"

    if ! check_no_inline_python "${root}" "${files[@]}"; then
        hits=$((hits + 1))
    fi

    if [[ "${hits}" -gt 0 ]]; then
        return 1
    fi
    return 0
}

list_repo_files() {
    local root="$1"
    git -C "${root}" ls-files -co --exclude-standard
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    TMP_DIR="$(mktemp -d)"
    TMP_GIT="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}" "${TMP_GIT}"' EXIT
    mkdir -p "${TMP_DIR}/web" "${TMP_DIR}/scripts/bench"
    printf 'url = "https://example.org/admin"\n' > "${TMP_DIR}/clean.txt"
    printf '// allowed browser UI asset\n' > "${TMP_DIR}/web/admin.js"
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

    if ! scan_file_list "${TMP_DIR}" "clean.txt" "web/admin.js" "scripts/clean.sh" 2>/dev/null; then
        echo "FAIL: self-test GREEN arm (clean.txt + web/admin.js + scripts/clean.sh) unexpectedly failed" >&2
        exit 1
    fi
    for bad in \
        bad_home.txt bad_ip.txt bad_email.txt bad_model.txt bad_host.txt \
        bad_host_under.txt bad_mount.txt "${bad_host_fn}" \
        bad_script.py helper.rb scripts/foo.js bad_ref_repo.txt bad_tmp_audit.txt \
        scripts/bad_py3.sh scripts/bad_py.sh scripts/bad_node.sh scripts/bad_perl.sh scripts/bad_ruby.sh; do
        if scan_file_list "${TMP_DIR}" "${bad}" 2>/dev/null; then
            echo "FAIL: self-test RED sabotage arm did not catch ${bad}" >&2
            exit 1
        fi
    done

    # Positive control: baseline-listed legacy file passes; stale entry fails RED (shrink-only).
    printf 'scripts/bench/legacy_allowed.sh\n' > "${TMP_DIR}/scripts/legacy_py_debt.baseline"
    if ! scan_file_list "${TMP_DIR}" "scripts/bench/legacy_allowed.sh" 2>/dev/null; then
        echo "FAIL: self-test GREEN baseline arm (legacy_allowed.sh) unexpectedly failed" >&2
        exit 1
    fi
    if scan_file_list "${TMP_DIR}" "scripts/clean.sh" 2>/dev/null; then
        echo "FAIL: self-test RED shrink-only arm did not catch stale legacy_py_debt.baseline entry" >&2
        exit 1
    fi
    rm -f "${TMP_DIR}/scripts/legacy_py_debt.baseline"

    # Verify untracked non-ignored files are included by list_repo_files
    git -C "${TMP_GIT}" init -q
    printf 'clean\n' > "${TMP_GIT}/tracked.txt"
    git -C "${TMP_GIT}" add tracked.txt
    printf 'secret = "/home/bob/private"\n' > "${TMP_GIT}/untracked_leak.txt"
    mapfile -t TMP_FILES < <(list_repo_files "${TMP_GIT}")
    if scan_file_list "${TMP_GIT}" "${TMP_FILES[@]}" 2>/dev/null; then
        echo "FAIL: self-test RED sabotage arm did not catch untracked file leak" >&2
        exit 1
    fi

    echo "[PASS] check_public_hygiene.sh --self-test (3 GREEN + 20 RED sabotage arms)"
    exit 0
fi

mapfile -t SCANNED_FILES < <(list_repo_files "${REPO_ROOT}")
if [[ "${#SCANNED_FILES[@]}" -eq 0 ]]; then
    echo "FATAL: git ls-files -co --exclude-standard returned 0 files" >&2
    exit 2
fi

if ! scan_file_list "${REPO_ROOT}" "${SCANNED_FILES[@]}"; then
    echo "VERDICT: RED (public-repo hygiene violations found)" >&2
    exit 1
fi
echo "[PASS] check_public_hygiene.sh (0 violations across ${#SCANNED_FILES[@]} tracked+untracked files)"
