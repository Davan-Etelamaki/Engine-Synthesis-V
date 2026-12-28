# Scope: DFlash2 GPU contract gates (Gates 1-4).
# Covers BF16/FP16 FFI dtype isolation, weight bindings, buffer invariants, and E2E proof.
# Sourced by scripts/check_gpu_contracts.sh; uses extract_v_fn_body from common.sh.

# Gate 1: BF16/FP16 FFI Dtype Isolation
set -o pipefail
check_gate_1_dtype_isolation() {
    local drafter_file="$1"
    if [[ ! -f "${drafter_file}" ]]; then
        echo "  [FAIL] Gate 1: missing ${drafter_file}" >&2
        return 1
    fi
    local violations
    violations="$(awk '
        {
            raw = $0
            sub(/\/\/.*$/, "", raw)
            lines[NR] = raw
        }
        END {
            # Direct FP16-only ops on non-comment lines
            for (i = 1; i <= NR; i++) {
                if (lines[i] ~ /cuda\.(swiglu_f16|residual_add_f16|embed_lookup_f16)[[:space:]]*\(/) {
                    printf "line %d: forbidden FP16-only op: %s\n", i, lines[i]
                }
            }
            # Multi-line call span check for cuda.gemv_dense( and cuda.rmsnorm_f16(
            for (i = 1; i <= NR; i++) {
                if (lines[i] ~ /cuda\.(gemv_dense|rmsnorm_f16)[[:space:]]*\(/) {
                    kind = (lines[i] ~ /cuda\.gemv_dense[[:space:]]*\(/) ? "gemv_dense" : "rmsnorm_f16"
                    start_line = i
                    span = ""
                    depth = 0
                    started = 0
                    for (j = i; j <= NR; j++) {
                        s = lines[j]
                        if (j == i) {
                            idx = index(s, "cuda." kind)
                            s = substr(s, idx)
                        }
                        for (k = 1; k <= length(s); k++) {
                            ch = substr(s, k, 1)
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
                    if (kind == "gemv_dense") {
                        if (span ~ /,[[:space:]]*0[[:space:]]*,/) {
                            printf "line %d: cuda.gemv_dense uses FP16 dtype flag (, 0,): %s\n", start_line, span
                        }
                    } else if (kind == "rmsnorm_f16") {
                        if (span !~ /,[[:space:]]*2[[:space:]]*,/) {
                            printf "line %d: cuda.rmsnorm_f16 omits BF16 unit_offset=2 (, 2,): %s\n", start_line, span
                        }
                    }
                }
            }
        }
    ' "${drafter_file}")"

    if [[ -n "${violations}" ]]; then
        printf '  [FAIL] Gate 1 (BF16/FP16 FFI dtype isolation) in %s:\n' "${drafter_file}" >&2
        printf '%s\n' "${violations}" | sed 's/^/    /' >&2
        return 1
    fi
    return 0
}

# Gate 2: Checkpoint Weight-Binding Completeness
check_gate_2_weight_binding() {
    local drafter_file="$1"
    if [[ ! -f "${drafter_file}" ]]; then
        echo "  [FAIL] Gate 2: missing ${drafter_file}" >&2
        return 1
    fi
    local rc=0
    local load_body bind_body backbone_body
    load_body="$(extract_v_fn_body "${drafter_file}" "load_gpu_weights")"
    bind_body="$(extract_v_fn_body "${drafter_file}" "bind_layer_weights")"
    backbone_body="$(extract_v_fn_body "${drafter_file}" "run_backbone_gpu")"

    if [[ -z "${load_body}" ]] || ! printf '%s\n' "${load_body}" | grep -q '\bvalidate_manifest_bindings\b'; then
        echo "  [FAIL] Gate 2: load_gpu_weights missing validate_manifest_bindings call" >&2
        rc=1
    fi

    local sym
    for sym in attn_conv_base_w attn_conv_proj_w mlp_conv_base_w mlp_conv_proj_w; do
        if [[ -z "${bind_body}" ]] || ! printf '%s\n' "${bind_body}" | grep -q "\b${sym}\b"; then
            echo "  [FAIL] Gate 2: bind_layer_weights missing weight binding for ${sym}" >&2
            rc=1
        fi
        if [[ -z "${backbone_body}" ]] || ! printf '%s\n' "${backbone_body}" | grep -q "\b${sym}\b"; then
            echo "  [FAIL] Gate 2: run_backbone_gpu does not execute ${sym}" >&2
            rc=1
        fi
    done

    return "${rc}"
}

# Gate 3: Buffer-Capacity & Bidirectional Conv Size Invariants
check_gate_3_buffer_invariants() {
    local drafter_file="$1"
    if [[ ! -f "${drafter_file}" ]]; then
        echo "  [FAIL] Gate 3: missing ${drafter_file}" >&2
        return 1
    fi
    local rc=0
    local tap_body append_body alloc_body
    tap_body="$(extract_v_fn_body "${drafter_file}" "capture_target_tap")"
    append_body="$(extract_v_fn_body "${drafter_file}" "append_context_kv")"
    alloc_body="$(extract_v_fn_body "${drafter_file}" "ensure_runtime_buffers")"

    if [[ -z "${tap_body}" ]] || ! printf '%s\n' "${tap_body}" | grep -q '\btap_cap_rows\b'; then
        echo "  [FAIL] Gate 3: capture_target_tap missing tap_cap_rows clamping" >&2
        rc=1
    fi
    if [[ -z "${append_body}" ]] || ! printf '%s\n' "${append_body}" | grep -q '\btap_cap_rows\b'; then
        echo "  [FAIL] Gate 3: append_context_kv missing tap_cap_rows clamping" >&2
        rc=1
    fi

    local conv_alloc_ok
    conv_alloc_ok="$(printf '%s\n' "${alloc_body}" | awk '
        /conv_dyn_buf[[:space:]]*=/ {
            if ($0 ~ /\*[[:space:]]*2[[:space:]]*\*[[:space:]]*2/ || $0 ~ /dflash_conv_dyn_dim/) {
                ok = 1
            }
        }
        END { print (ok ? "1" : "0") }
    ')"
    if [[ "${conv_alloc_ok}" != "1" ]]; then
        echo "  [FAIL] Gate 3: conv_dyn_buf allocation missing bidirectional (* 2 * 2 or dflash_conv_dyn_dim) factor" >&2
        rc=1
    fi

    return "${rc}"
}

# Gate 4: End-to-End GPU Proof Existence & Reference Check
check_gate_4_e2e_gpu_proof() {
    local cu_file="$1"
    if [[ ! -f "${cu_file}" ]]; then
        echo "  [FAIL] Gate 4: missing ${cu_file}" >&2
        return 1
    fi
    local stripped
    stripped="$(awk '{ sub(/\/\/.*$/, ""); if ($0 !~ /^[[:space:]]*$/) print }' "${cu_file}")"
    local rc=0
    local tok
    for tok in rel_l2 es_dflash2_embed_block_bf16 es_dflash2_swiglu_bf16 es_dflash2_residual_add_bf16; do
        if ! grep -q "\b${tok}\b" <<< "${stripped}"; then
            echo "  [FAIL] Gate 4: ${cu_file} missing required check token '${tok}'" >&2
            rc=1
        fi
    done
    if ! grep -qi 'canary' <<< "${stripped}"; then
        echo "  [FAIL] Gate 4: ${cu_file} missing canary OOB check" >&2
        rc=1
    fi
    return "${rc}"
}
