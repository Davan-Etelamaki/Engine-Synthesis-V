# Scope: NemoChonk anti-deception and wiring gates (Gates 11-13).
# Covers no silent CUDA swallows, no silent nil no-ops, weight validation, and idx_topk_buf consumption.
# Sourced by scripts/check_gpu_contracts.sh; uses extract_v_fn_body from common.sh.

# Gate 11: No Silent CUDA / Linear Projection Error Swallowing in NemoChonk model files
set -o pipefail
check_gate_11_no_silent_cuda_swallow() {
    local nc_file="$1"
    if [[ ! -f "${nc_file}" ]]; then
        echo "  [FAIL] Gate 11: missing ${nc_file}" >&2
        return 1
    fi
    local violations
    violations="$(awk '
        {
            raw = $0
            sub(/\r$/, "", raw)
            sub(/\/\/.*$/, "", raw)
            if (raw ~ /_ =[[:space:]]*cuda\./ || raw ~ /_ =[[:space:]]*nc_linear_proj/) {
                printf "line %d: silent error swallow: %s\n", NR, raw
            }
        }
    ' "${nc_file}")"
    if [[ -n "${violations}" ]]; then
        printf '  [FAIL] Gate 11 (No silent CUDA/linear_proj error swallowing) in %s:\n' "${nc_file}" >&2
        printf '%s\n' "${violations}" | head -n 20 | sed 's/^/    /' >&2
        return 1
    fi
    return 0
}

# Gate 12: No Silent Nil No-Op in nc_linear_proj & Required Weight Validation
check_gate_12_no_silent_nil_noop_and_weight_validation() {
    local nc_file="$1"
    if [[ ! -f "${nc_file}" ]]; then
        echo "  [FAIL] Gate 12: missing ${nc_file}" >&2
        return 1
    fi
    local rc=0
    local proj_body load_body
    proj_body="$(extract_v_fn_body "${nc_file}" "nc_linear_proj")"
    load_body="$(extract_v_fn_body "${nc_file}" "load_nemochonk_weights")"

    if [[ -z "${proj_body}" ]]; then
        echo "  [FAIL] Gate 12: missing nc_linear_proj in ${nc_file}" >&2
        rc=1
    else
        local nil_noop
        nil_noop="$(printf '%s\n' "${proj_body}" | awk '
            {
                s = $0
                sub(/^[0-9]+:/, "", s)
                if (!in_nil_if && s ~ /lin\.w[[:space:]]*==[[:space:]]*unsafe[[:space:]]*\{[[:space:]]*nil[[:space:]]*\}/) {
                    in_nil_if = 1
                    depth = 0
                    # Remove unsafe { nil } before counting braces on this line
                    tmp = s
                    gsub(/unsafe[[:space:]]*\{[[:space:]]*nil[[:space:]]*\}/, "", tmp)
                    if (tmp ~ /return[[:space:]]+0([^0-9]|$)/) {
                        found = 1
                    }
                    n_open = gsub(/\{/, "{", tmp)
                    n_close = gsub(/\}/, "}", tmp)
                    depth += n_open - n_close
                    if (depth <= 0) {
                        in_nil_if = 0
                    }
                    next
                }
                if (in_nil_if) {
                    if (s ~ /return[[:space:]]+0([^0-9]|$)/) {
                        found = 1
                    }
                    n_open = gsub(/\{/, "{", s)
                    n_close = gsub(/\}/, "}", s)
                    depth += n_open - n_close
                    if (depth <= 0) {
                        in_nil_if = 0
                    }
                }
            }
            END { print (found ? "1" : "0") }
        ')"
        if [[ "${nil_noop}" == "1" ]]; then
            echo "  [FAIL] Gate 12: nc_linear_proj silently returns 0 when lin.w == unsafe { nil }" >&2
            rc=1
        fi
    fi

    local has_def
    has_def="$(awk '
        {
            raw = $0
            sub(/\r$/, "", raw)
            sub(/\/\/.*$/, "", raw)
            if (raw ~ /^[[:space:]]*(pub[[:space:]]+)?fn[[:space:]]+(\([^)]*\)[[:space:]]+)?validate_nemochonk_weights[[:space:]]*\(/) {
                ok = 1
            }
        }
        END { print (ok ? "1" : "0") }
    ' "${nc_file}")"
    if [[ "${has_def}" != "1" ]]; then
        echo "  [FAIL] Gate 12: validate_nemochonk_weights is not defined in ${nc_file}" >&2
        rc=1
    fi

    if [[ -z "${load_body}" ]] || ! printf '%s\n' "${load_body}" | grep -q '\bvalidate_nemochonk_weights\b'; then
        echo "  [FAIL] Gate 12: load_nemochonk_weights does not call validate_nemochonk_weights" >&2
        rc=1
    fi

    return "${rc}"
}

# Gate 13: Real Config Assertions & DSA Top-K Output Consumption
check_gate_13_real_config_and_output_consumption() {
    local nc_file="$1"
    local cfg_test_file="$2"
    local rc=0

    if [[ ! -f "${nc_file}" ]]; then
        echo "  [FAIL] Gate 13: missing ${nc_file}" >&2
        rc=1
    else
        local distinct_calls
        distinct_calls="$(awk '
            {
                raw = $0
                sub(/\r$/, "", raw)
                sub(/\/\/.*$/, "", raw)
                lines[NR] = raw
            }
            END {
                for (i = 1; i <= NR; i++) {
                    s = lines[i]
                    pos = 1
                    while (match(substr(s, pos), /cuda\.[A-Za-z_][A-Za-z0-9_]*[[:space:]]*\(/)) {
                        mstart = pos + RSTART - 1
                        mlen = RLENGTH
                        seg = substr(s, mstart, mlen)
                        sub(/^cuda\./, "", seg)
                        sub(/[[:space:]]*\($/, "", seg)
                        fn_name = seg

                        span = ""
                        depth = 0
                        started = 0
                        for (j = i; j <= NR; j++) {
                            cur = (j == i) ? substr(lines[j], mstart) : lines[j]
                            for (k = 1; k <= length(cur); k++) {
                                ch = substr(cur, k, 1)
                                span = span ch
                                if (ch == "(") {
                                    depth++
                                    started = 1
                                } else if (ch == ")") {
                                    depth--
                                    if (started && depth == 0) {
                                        break
                                    }
                                }
                            }
                            if (started && depth == 0) {
                                break
                            }
                            span = span " "
                        }
                        if (span ~ /(^|[^A-Za-z0-9_])idx_topk_buf([^A-Za-z0-9_]|$)/) {
                            seen[fn_name] = 1
                        }
                        pos = mstart + mlen
                    }
                }
                cnt = 0
                for (k in seen) {
                    cnt++
                }
                print cnt
            }
        ' "${nc_file}")"
        if [[ "${distinct_calls}" -lt 2 ]]; then
            echo "  [FAIL] Gate 13: idx_topk_buf in ${nc_file} is passed to only ${distinct_calls} distinct cuda.* call(s) (expected >= 2: indexer + attention)" >&2
            rc=1
        fi
    fi

    if [[ ! -f "${cfg_test_file}" ]]; then
        echo "  [FAIL] Gate 13: missing ${cfg_test_file}" >&2
        rc=1
    else
        local stripped
        stripped="$(awk '{ sub(/\r$/, ""); sub(/\/\/.*$/, ""); if ($0 !~ /^[[:space:]]*$/) print }' "${cfg_test_file}")"
        local tok
        for tok in mistral5_params int8_w32; do
            if ! grep -q "\b${tok}\b" <<< "${stripped}"; then
                echo "  [FAIL] Gate 13: ${cfg_test_file} missing required test assertion for '${tok}'" >&2
                rc=1
            fi
        done
    fi

    return "${rc}"
}
