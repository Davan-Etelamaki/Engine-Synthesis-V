# anti_facade_ratchet.sh — Shrink-only legacy debt ratchet for CHECK 11 & CHECK 12 ONLY.
# Never baselines Checks 1-10, 13, or 14. Sourced by scripts/gates/safety/anti_facade_gate.sh.

set -o pipefail
af_apply_legacy_ratchet() {
    local root="$1"
    local default_root="$2"
    local scan_rc="$3"
    local scan_out="$4"
    local baseline="${root}/scripts/gates/data/anti_facade_legacy_debt.baseline"
    local has_baseline=0

    if [[ -f "${baseline}" ]]; then
        has_baseline=1
    elif [[ "${root}" == "${default_root}" ]]; then
        echo "[anti_facade_gate] ERROR: missing required baseline ${baseline}" >&2
        return 1
    fi

    local rtmp=""
    rtmp="$(mktemp -d "${TMPDIR:-/tmp}/es_af_ratchet.XXXXXX")"
    local base_keys="${rtmp}/base.keys"
    local live_keys="${rtmp}/live.keys"
    local live_lines="${rtmp}/live.lines"
    local nonbase_out="${rtmp}/nonbase.out"
    local bad_out="${rtmp}/bad.out"
    : > "${base_keys}"
    : > "${live_keys}"
    : > "${live_lines}"
    : > "${nonbase_out}"
    : > "${bad_out}"

    if [[ "${has_baseline}" -eq 1 ]]; then
        if ! awk '
            /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
            /^CHECK 11\|[^|[:space:]]+\.[^|[:space:]]+$/ { print; next }
            /^CHECK 12\|[^|[:space:]:]+:[^|[:space:]:]+$/ { print; next }
            { print "MALFORMED_BASELINE_LINE:" NR ":" $0 > "/dev/stderr"; exit 2 }
        ' "${baseline}" | LC_ALL=C sort -u > "${base_keys}"; then
            rm -rf "${rtmp}"
            return 1
        fi
    fi

    local parse_rc=0
    printf '%s\n' "${scan_out}" | awk \
        -v live_keys="${live_keys}" \
        -v live_lines="${live_lines}" \
        -v nonbase_out="${nonbase_out}" \
        -v bad_out="${bad_out}" '
        /^\[FAIL\] CHECK / {
            sec = $0
            if (sec ~ /^\[FAIL\] CHECK 11 /) {
                mode = "c11"
            } else if (sec ~ /^\[FAIL\] CHECK 12 /) {
                mode = "c12"
            } else {
                mode = "other"
                print sec >> nonbase_out
            }
            next
        }
        /^VERDICT:/ { mode = ""; next }
        mode == "other" && $0 != "" {
            print >> nonbase_out
            next
        }
        mode == "c11" && $0 != "" {
            rest = $0
            sub(/^.*: write-only struct field /, "", rest)
            sub(/ \(.*$/, "", rest)
            if (rest == "" || rest == $0) {
                print "PARSE_ERROR_C11: " $0 >> bad_out
                next
            }
            k = "CHECK 11|" rest
            print k >> live_keys
            print k "\t" $0 >> live_lines
            next
        }
        mode == "c12" && $0 != "" {
            pos = index($0, ":")
            p1 = index($0, "`.")
            if (pos <= 1 || p1 <= 0) {
                print "PARSE_ERROR_C12: " $0 >> bad_out
                next
            }
            rel = substr($0, 1, pos - 1)
            sub1 = substr($0, p1 + 2)
            p2 = index(sub1, "`")
            if (p2 <= 1) {
                print "PARSE_ERROR_C12_END: " $0 >> bad_out
                next
            }
            fld = substr(sub1, 1, p2 - 1)
            k = "CHECK 12|" rel ":" fld
            print k >> live_keys
            print k "\t" $0 >> live_lines
            next
        }
    ' || parse_rc=$?

    if [[ "${parse_rc}" -ne 0 || -s "${bad_out}" ]]; then
        cat "${bad_out}" >&2
        rm -rf "${rtmp}"
        return 1
    fi

    local live_sorted="${rtmp}/live.sorted"
    LC_ALL=C sort -u "${live_keys}" > "${live_sorted}"

    local new_keys="${rtmp}/new.keys"
    local stale_keys="${rtmp}/stale.keys"
    LC_ALL=C comm -23 "${live_sorted}" "${base_keys}" > "${new_keys}"
    LC_ALL=C comm -13 "${live_sorted}" "${base_keys}" > "${stale_keys}"

    local c11_base=0 c12_base=0 grc=0
    set +e
    c11_base="$(grep -c '^CHECK 11|' "${base_keys}")"
    grc=$?
    set -e
    if [[ "${grc}" -eq 1 ]]; then
        c11_base=0
    elif [[ "${grc}" -ne 0 ]]; then
        rm -rf "${rtmp}"
        echo "[anti_facade_gate] ERROR: grep failed on ${base_keys} (rc=${grc})" >&2
        return "${grc}"
    fi
    set +e
    c12_base="$(grep -c '^CHECK 12|' "${base_keys}")"
    grc=$?
    set -e
    if [[ "${grc}" -eq 1 ]]; then
        c12_base=0
    elif [[ "${grc}" -ne 0 ]]; then
        rm -rf "${rtmp}"
        echo "[anti_facade_gate] ERROR: grep failed on ${base_keys} (rc=${grc})" >&2
        return "${grc}"
    fi

    local failed=0
    if [[ -s "${nonbase_out}" ]]; then
        cat "${nonbase_out}" >&2
        failed=1
    fi
    if [[ -s "${new_keys}" ]]; then
        echo "[FAIL] NEW unbaselined CHECK 11/12 violation(s) (NOT in anti_facade_legacy_debt.baseline):" >&2
        awk -F'\t' '
            NR == FNR { bad[$0] = 1; next }
            ($1 in bad) { print "  [NEW] " $1 " :: " $2 }
        ' "${new_keys}" "${live_lines}" >&2
        failed=1
    fi
    if [[ -s "${stale_keys}" ]]; then
        echo "[FAIL] STALE CHECK 11/12 baseline entry(s) fixed in live tree (shrink anti_facade_legacy_debt.baseline):" >&2
        sed 's/^/  [STALE-BASELINE] /' "${stale_keys}" >&2
        failed=1
    fi
    if [[ "${scan_rc}" -ne 0 && "${failed}" -eq 0 && ! -s "${live_sorted}" ]]; then
        printf '%s\n' "${scan_out}" >&2
        rm -rf "${rtmp}"
        return "${scan_rc}"
    fi

    rm -rf "${rtmp}"
    if [[ "${failed}" -ne 0 ]]; then
        return 1
    fi
    printf '%s\n' "${scan_out}" | awk '
        /^\[FAIL\] CHECK / || /^VERDICT:/ || /write-only struct field / || /unassigned gating field / { next }
        { print }
    '
    if [[ "${has_baseline}" -eq 1 ]]; then
        echo "legacy_debt_baseline: PASS (exact match: CHECK 11=${c11_base}, CHECK 12=${c12_base}; 0 new, 0 stale)"
    fi
    echo "VERDICT: GREEN"
    return 0
}
