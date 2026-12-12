#!/usr/bin/env bash
# check_kernel_spills.sh — Static CUDA binary gate for register spills and PDL prefetching.
# Inspects build/lib/*/libes_kernels.so with cuobjdump:
#   1. Reports any kernel with STACK > 0.
#   2. Enforces STACK == 0 across hot decode/verify/prefill/MoE/EXL3/GDN/KV/HC/DFlash2 kernels.
#   3. Verifies pre-ACQBULK LDG > 0 on sm_120a PDL kernels (gemv_exl3_wide, moe_exl3_gu_decode, moe_exl3_dn_decode).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

find_cuobjdump() {
    if command -v cuobjdump >/dev/null 2>&1; then
        command -v cuobjdump
        return 0
    fi
    local p
    for p in /usr/local/cuda-13.5/bin/cuobjdump /usr/local/cuda-13.4/bin/cuobjdump /usr/local/cuda/bin/cuobjdump; do
        if [[ -x "${p}" ]]; then
            echo "${p}"
            return 0
        fi
    done
    return 1
}

HOT_KERNEL_REGEX='(exl3_|moe_|had128|gdn_|kv_|sealkv|hc_|dflash|decode|verify|prefill|lmhead_|rmsnorm)'
PROBE_EXCLUDE_REGEX='es_zero_stack_spill_probe_kernel'

check_resource_stream() {
    local label="$1"
    local fail_hot=0
    local total_spills=0
    local line fn stack demangled

    while IFS=$'\t' read -r fn stack; do
        [[ -n "${fn}" ]] || continue
        if command -v c++filt >/dev/null 2>&1; then
            demangled="$(c++filt "${fn}")"
        else
            demangled="${fn}"
        fi
        if [[ "${demangled}" =~ ${PROBE_EXCLUDE_REGEX} ]]; then
            continue
        fi
        total_spills=$((total_spills + 1))
        if [[ "${demangled}" =~ ${HOT_KERNEL_REGEX} ]]; then
            printf 'FAIL [hot-spill] %s: %s STACK:%s\n' "${label}" "${demangled}" "${stack}" >&2
            fail_hot=$((fail_hot + 1))
        else
            printf 'WARN [cold-spill] %s: %s STACK:%s\n' "${label}" "${demangled}" "${stack}" >&2
        fi
    done < <(awk '
        /Function / {
            fn = $2
            sub(/:$/, "", fn)
        }
        /STACK:/ {
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^STACK:/) {
                    split($i, a, ":")
                    if (a[2] + 0 > 0) {
                        print fn "\t" a[2]
                    }
                }
            }
        }
    ')

    if [[ "${fail_hot}" -gt 0 ]]; then
        echo "FAIL [${label}]: ${fail_hot} hot kernel(s) with STACK > 0 (total spills: ${total_spills})" >&2
        return 1
    fi
    echo "[PASS] ${label}: 0 hot kernel stack spills (total non-hot spills: ${total_spills})"
    return 0
}

check_pdl_sass_stream() {
    local label="$1"
    local target_regex="$2"
    local res=""
    res="$(awk -v pat="${target_regex}" '
        /Function :/ {
            if (in_fn && seen_acq) {
                matched++
                if (pre_ldg == 0) {
                    print "FAIL\t" cur_fn "\tpre_acqbulk_ldg=0"
                    fails++
                }
            }
            cur_fn = $3
            in_fn = (cur_fn ~ pat) ? 1 : 0
            seen_acq = 0
            pre_ldg = 0
            next
        }
        in_fn && !seen_acq {
            if ($0 ~ /ACQBULK/) {
                seen_acq = 1
            } else if ($0 ~ /LDG(\.| )/) {
                pre_ldg++
            }
        }
        END {
            if (in_fn && seen_acq) {
                matched++
                if (pre_ldg == 0) {
                    print "FAIL\t" cur_fn "\tpre_acqbulk_ldg=0"
                    fails++
                }
            }
            print "SUMMARY\t" matched + 0 "\t" fails + 0
        }
    ')"

    local summary_line matched fails
    summary_line="$(printf '%s\n' "${res}" | awk -F'\t' '$1 == "SUMMARY" {print $0}' | tail -n 1)"
    matched="$(printf '%s' "${summary_line}" | awk -F'\t' '{print $2}')"
    fails="$(printf '%s' "${summary_line}" | awk -F'\t' '{print $3}')"

    if [[ "${matched}" -eq 0 ]]; then
        echo "FAIL [${label}]: no sm_120a ACQBULK functions matched /${target_regex}/" >&2
        return 1
    fi
    if [[ "${fails}" -gt 0 ]]; then
        printf '%s\n' "${res}" | awk -F'\t' '$1 == "FAIL" {print "FAIL [pdl-prefetch] " $2 " (" $3 ")"}' >&2
        return 1
    fi
    echo "[PASS] ${label}: ${matched} sm_120a PDL kernel instance(s) verified pre-ACQBULK LDG > 0"
    return 0
}

SELF_TEST=0
TARGETS=()
for arg in "$@"; do
    case "${arg}" in
        --self-test) SELF_TEST=1 ;;
        -h|--help)
            echo "Usage: check_kernel_spills.sh [--self-test] [path/to/libes_kernels.so ...]"
            exit 0
            ;;
        *) TARGETS+=("${arg}") ;;
    esac
done

if [[ "${SELF_TEST}" -eq 1 ]]; then
    clean_res=$'Function _Z20moe_exl3_down_accumv:\n  REG:64 STACK:0 SHARED:1024\n'
    bad_res=$'Function _Z20moe_exl3_down_accumv:\n  REG:64 STACK:16 SHARED:1024\n'
    clean_sass=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    bad_sass=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ MOV R4, RZ ;\n        /*0080*/ ACQBULK ;\n'

    printf '%s' "${clean_res}" | check_resource_stream "self-test-clean" >/dev/null
    if printf '%s' "${bad_res}" | check_resource_stream "self-test-spill" >/dev/null 2>&1; then
        echo "FAIL: self-test RED spill sabotage arm did not trigger" >&2
        exit 1
    fi
    printf '%s' "${clean_sass}" | check_pdl_sass_stream "self-test-pdl-clean" "moe_exl3_down_accum_kernel" >/dev/null
    if printf '%s' "${bad_sass}" | check_pdl_sass_stream "self-test-pdl-bad" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL sabotage arm did not trigger" >&2
        exit 1
    fi
    echo "[PASS] check_kernel_spills.sh --self-test (2 GREEN + 2 RED sabotage arms)"
    exit 0
fi

CUOBJDUMP="$(find_cuobjdump)" || {
    echo "FATAL: cuobjdump not found in PATH or standard CUDA install directories" >&2
    exit 2
}

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
    shopt -s nullglob
    TARGETS=("${REPO_ROOT}"/build/lib/*/libes_kernels.so)
    shopt -u nullglob
fi

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
    echo "FATAL: no build/lib/*/libes_kernels.so artifacts found" >&2
    exit 2
fi

overall_rc=0
for bin in "${TARGETS[@]}"; do
    if [[ ! -f "${bin}" ]]; then
        echo "FAIL: target artifact not found: ${bin}" >&2
        overall_rc=1
        continue
    fi
    rel="${bin#"${REPO_ROOT}/"}"
    if ! "${CUOBJDUMP}" --dump-resource-usage "${bin}" | check_resource_stream "${rel}"; then
        overall_rc=1
    fi
    # Check pre-ACQBULK LDG > 0 on sm_120a PDL kernels if this binary contains sm_120a code
    if "${CUOBJDUMP}" --list-elf "${bin}" 2>/dev/null | grep -q 'sm_120a'; then
        for pdl_pair in \
            "gemv_exl3_wide:exl3_gemv_fast_wide" \
            "moe_exl3_gu_decode:moe_exl3_gate_up_(splitk|swiglu)_kernel" \
            "moe_exl3_dn_decode:moe_exl3_down_accum_kernel"; do
            pdl_name="${pdl_pair%%:*}"
            pdl_pat="${pdl_pair#*:}"
            if ! "${CUOBJDUMP}" --dump-sass -arch sm_120a "${bin}" | check_pdl_sass_stream "${rel}:${pdl_name}" "${pdl_pat}"; then
                overall_rc=1
            fi
        done
    fi
done

exit "${overall_rc}"
