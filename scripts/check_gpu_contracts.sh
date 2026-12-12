#!/usr/bin/env bash
# check_gpu_contracts.sh — Static GPU contract verifier for DFlash2 drafter & E2E CUDA proof.
# Pure bash + awk + grep (ZERO .py files, ZERO sleep).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SELF_TEST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: check_gpu_contracts.sh [--self-test]

Static GPU contract gates for Engine-Synthesis-V DFlash2 drafter:
  Gate 1: BF16/FP16 FFI dtype isolation in src/model/dflash_drafter.v
          (forbids cuda.swiglu_f16, cuda.residual_add_f16, cuda.embed_lookup_f16,
           cuda.gemv_dense(..., 0, ...), and cuda.rmsnorm_f16 without unit_offset=2).
  Gate 2: Checkpoint weight-binding completeness
          (validate_manifest_bindings in load_gpu_weights; attn_conv_base_w /
           attn_conv_proj_w / mlp_conv_base_w / mlp_conv_proj_w bound & run in
           run_backbone_gpu).
  Gate 3: Buffer-capacity & bidirectional conv size invariants
          (tap_cap_rows clamping in capture_target_tap & append_context_kv;
           conv_dyn_buf allocation includes * 2 * 2 or dflash_conv_dyn_dim).
  Gate 4: End-to-end GPU proof existence & reference check
          (tests/cuda/test_dflash2_e2e_gpu.cu exists and verifies rel_l2,
           es_dflash2_embed_block_bf16, es_dflash2_swiglu_bf16,
           es_dflash2_residual_add_bf16, and canary OOB check).

Options:
  --self-test   Run positive-control + 3 sabotaged negative-control proofs in a temp dir.
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Extract a top-level V function body (non-comment code with inline comments stripped)
extract_v_fn_body() {
    local file="$1"
    local fn_name="$2"
    awk -v target="${fn_name}" '
        $0 ~ "^(pub[[:space:]]+)?fn[[:space:]]+(\\([^)]*\\)[[:space:]]+)?" target "\\(" {
            in_fn = 1
        }
        in_fn {
            line = $0
            sub(/\/\/.*$/, "", line)
            if (line !~ /^[[:space:]]*$/) {
                print NR ":" line
            }
            if ($0 ~ /^\}/) {
                in_fn = 0
            }
        }
    ' "${file}"
}

# Gate 1: BF16/FP16 FFI Dtype Isolation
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

run_all_gates() {
    local root="$1"
    local drafter="${root}/src/model/dflash_drafter.v"
    local cu_test="${root}/tests/cuda/test_dflash2_e2e_gpu.cu"
    local fails=0

    if check_gate_1_dtype_isolation "${drafter}"; then
        echo "  [PASS] Gate 1: BF16/FP16 FFI dtype isolation"
    else
        fails=$((fails + 1))
    fi

    if check_gate_2_weight_binding "${drafter}"; then
        echo "  [PASS] Gate 2: Checkpoint weight-binding completeness"
    else
        fails=$((fails + 1))
    fi

    if check_gate_3_buffer_invariants "${drafter}"; then
        echo "  [PASS] Gate 3: Buffer-capacity & bidirectional conv size invariants"
    else
        fails=$((fails + 1))
    fi

    if check_gate_4_e2e_gpu_proof "${cu_test}"; then
        echo "  [PASS] Gate 4: End-to-end GPU proof existence & reference check"
    else
        fails=$((fails + 1))
    fi

    return "${fails}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}"' EXIT

    # Build clean positive-control fixture in temp dir
    GREEN_ROOT="${TMP_DIR}/green"
    mkdir -p "${GREEN_ROOT}/src/model" "${GREEN_ROOT}/tests/cuda"
    cat > "${GREEN_ROOT}/src/model/dflash_drafter.v" <<'EOF'
module model
pub fn (mut d DFlashDrafter) load_gpu_weights(dry_run bool) ! {
	d.bind_layer_weights()
	d.validate_manifest_bindings()!
}
fn (mut d DFlashDrafter) bind_layer_weights() {
	_ = DFlashLayerWeights{
		attn_conv_base_w: d.lookup_weight(['a'])
		attn_conv_proj_w: d.lookup_weight(['b'])
		mlp_conv_base_w:  d.lookup_weight(['c'])
		mlp_conv_proj_w:  d.lookup_weight(['d'])
	}
}
pub fn (mut d DFlashDrafter) ensure_runtime_buffers(max_slots int, max_bsz int) ! {
	d.conv_dyn_buf = cuda.malloc_device(tot_rows * conv_groups * conv_k * 2 * 2)!
	d.tap_cap_rows = int(tot_rows)
}
pub fn (mut d DFlashDrafter) capture_target_tap() !bool {
	cap := if d.tap_cap_rows > 0 { d.tap_cap_rows } else { 64 }
	_ = cap
	return true
}
pub fn (mut d DFlashDrafter) append_context_kv() ! {
	cap := if d.tap_cap_rows > 0 { d.tap_cap_rows } else { 64 }
	_ = cap
}
fn (mut d DFlashDrafter) run_backbone_gpu(bsz int, lm_head_w voidptr, stream cuda.Stream) ! {
	_ = cuda.rmsnorm_f16(d.x_buf, d.norm_w, unsafe { nil }, d.x_norm_buf, 8, 2048, 1e-6, 0, 2, stream)
	_ = cuda.gemv_dense(d.x_norm_buf, lw.attn_conv_proj_w, d.conv_dyn_buf, 8, 2048, 512, 1, stream)
	_ = cuda.dflash2_dynamic_conv_bf16(d.x_norm_buf, lw.attn_conv_base_w, d.conv_dyn_buf, d.conv_out_buf, bsz, 8, 2048, 16, 2, stream)
	_ = cuda.gemv_dense(d.x_norm_buf, lw.mlp_conv_proj_w, d.conv_dyn_buf, 8, 2048, 512, 1, stream)
	_ = cuda.dflash2_dynamic_conv_bf16(d.x_norm_buf, lw.mlp_conv_base_w, d.conv_dyn_buf, d.conv_out_buf, bsz, 8, 2048, 16, 2, stream)
	_ = cuda.dflash2_swiglu_bf16(d.mlp_gate_buf, d.mlp_up_buf, d.mlp_gate_buf, 8, 6144, stream)
	_ = cuda.dflash2_residual_add_bf16(d.x_buf, d.mlp_out_buf, d.x_buf, 8, 2048, stream)
}
EOF
    cat > "${GREEN_ROOT}/tests/cuda/test_dflash2_e2e_gpu.cu" <<'EOF'
int main() {
    float rel_l2 = 0.0f;
    es_dflash2_embed_block_bf16();
    es_dflash2_swiglu_bf16();
    es_dflash2_residual_add_bf16();
    uint32_t canary_guard = 0xDEADBEEFu;
    return (rel_l2 < 1e-2f && canary_guard == 0xDEADBEEFu) ? 0 : 1;
}
EOF

    if ! run_all_gates "${GREEN_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: positive-control fixture failed unexpectedly" >&2
        run_all_gates "${GREEN_ROOT}" || true
        exit 1
    fi

    # Copy relevant repo file (if present) or clean fixture into sabotage roots
    SRC_DRAFTER="${REPO_ROOT}/src/model/dflash_drafter.v"
    BASE_DRAFTER="${GREEN_ROOT}/src/model/dflash_drafter.v"
    if [[ -f "${SRC_DRAFTER}" ]]; then
        cp "${SRC_DRAFTER}" "${TMP_DIR}/repo_dflash_drafter.v"
    else
        cp "${BASE_DRAFTER}" "${TMP_DIR}/repo_dflash_drafter.v"
    fi

    # Sabotage 1: inject cuda.swiglu_f16 into dflash_drafter.v -> Gate 1 must trip RED
    SAB1="${TMP_DIR}/sab1_dflash_drafter.v"
    cp "${TMP_DIR}/repo_dflash_drafter.v" "${SAB1}"
    printf '\nfn _sabotage_fp16() { _ = cuda.swiglu_f16(a, b, c, 1, 1, stream) }\n' >> "${SAB1}"
    if check_gate_1_dtype_isolation "${SAB1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 1 (cuda.swiglu_f16 injection) did not trip Gate 1 RED" >&2
        exit 1
    fi

    # Sabotage 2: strip validate_manifest_bindings from dflash_drafter.v -> Gate 2 must trip RED
    SAB2="${TMP_DIR}/sab2_dflash_drafter.v"
    grep -v 'validate_manifest_bindings' "${TMP_DIR}/repo_dflash_drafter.v" > "${SAB2}" || true
    if check_gate_2_weight_binding "${SAB2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 2 (strip validate_manifest_bindings) did not trip Gate 2 RED" >&2
        exit 1
    fi

    # Sabotage 3: strip tap_cap_rows from dflash_drafter.v -> Gate 3 must trip RED
    SAB3="${TMP_DIR}/sab3_dflash_drafter.v"
    grep -v 'tap_cap_rows' "${TMP_DIR}/repo_dflash_drafter.v" > "${SAB3}" || true
    if check_gate_3_buffer_invariants "${SAB3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 3 (strip tap_cap_rows) did not trip Gate 3 RED" >&2
        exit 1
    fi

    echo "=== check_gpu_contracts.sh --self-test ==="
    echo "  [PASS] Positive control (clean BF16 + bindings + invariants + E2E proof): GREEN"
    echo "  [PASS] Sabotage 1 (inject cuda.swiglu_f16): Gate 1 fired RED as expected"
    echo "  [PASS] Sabotage 2 (strip validate_manifest_bindings): Gate 2 fired RED as expected"
    echo "  [PASS] Sabotage 3 (strip tap_cap_rows): Gate 3 fired RED as expected"
    echo "VERDICT: SELF-TEST GREEN"
    exit 0
fi

echo "=== check_gpu_contracts.sh ==="
echo "Repo: ${REPO_ROOT}"
if run_all_gates "${REPO_ROOT}"; then
    echo "VERDICT: GREEN (all 4 GPU contract gates passed)"
    exit 0
else
    echo "VERDICT: RED (GPU contract violations detected)" >&2
    exit 1
fi
