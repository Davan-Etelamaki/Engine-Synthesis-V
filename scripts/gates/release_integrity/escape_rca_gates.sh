#!/usr/bin/env bash
# escape_rca_gates.sh — Regression gates codified from escaped production RCAs:
#   A. arena_bounded_reusable_chunks: GpuArenaBlock reusable chunks + Qwen KV not * cfg.num_layers + tests
#   B. preproc_readiness_contract: server/UI share readiness fields and universal CN exemptions (union/fun/promax)
#   C. cross_surface_enum_parity: prompt-assist plan enums match web/admin.html (no dead/unwired enums)
#   D. local_cuda_test_enforced: fast_verify.sh links local CUDA lib with -d cuda + LD_PRELOAD or fails closed
#   E. sd15_real_head_dim_gpu_parity: SD1.5 real-head-dim GPU test exists and is wired in fast_verify.sh
#   F. inpaint_full_res_target_dims: engine.v edit() resizes init_px to target stage dims before crop_box
#   G. recursive_ai_edit_pass_cap_parity: HTML/JS/server allow >=20 passes, review_edit defaults satisfied=false, no canvas auto-overwrite
#   H. prompt_assist_no_thinking_truncation: reasoning_effort="none", no response_format, fail-closed empty/length/reasoning checks
#   I. ai_edit_chat_and_textarea_contract: multi-row textarea + chat UI/JS/server feedback wiring
#   J. ai_edit_compositional_refs_contract: named refs, save/composite ops, base_image, mask/CN wiring
#   K. prompt_assist_robust_json_extract_and_retry: balanced JSON extract, sanitizer, parse_error, retry on parse failure
#   L. ref_schema_ui_exl3_and_qwen_forwarding: plan/ref schema, UI payload.strength, EXL3 mul24, Qwen ...req.base, mask_feather=0
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATE_MAIN_SCRIPT="${BASH_SOURCE[0]}"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
GATE_TMP_DIRS=()

cleanup_exit() {
    local rc=$? d
    for d in "${GATE_TMP_DIRS[@]}"; do
        if [[ -n "${d}" && -d "${d}" ]]; then
            rm -rf "${d}"
        fi
    done
    return "${rc}"
}
trap cleanup_exit EXIT

usage() {
    printf '%s\n' \
        "Usage: escape_rca_gates.sh [--repo <path>] [--self-test]" \
        "  --repo <path>  Repository root to scan (default: parent of scripts/gates/)" \
        "  --self-test    Run 1 clean positive fixture + 31 sabotage RED fixtures" \
        "  -h, --help     Show this help"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            usage
            exit 0 ;;
        *)
            echo "FATAL: unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

ensure_escape_rca_scanner() {
    if [[ -n "${ES_GATE_SCAN:-}" && -x "${ES_GATE_SCAN}" ]]; then
        return 0
    fi
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/ensure_gate_scan.sh"
}

run_all_checks() {
    local repo="$1"
    [[ -d "${repo}" ]] || { echo "FATAL: repo directory not found: ${repo}" >&2; return 2; }
    ensure_escape_rca_scanner
    if [[ "${repo}" == "${DEFAULT_REPO_ROOT}" ]]; then
        "${ES_GATE_SCAN}" escape-rca "${repo}" --with-ext
    else
        "${ES_GATE_SCAN}" escape-rca "${repo}"
    fi
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    ensure_escape_rca_scanner
    source "${SCRIPT_DIR}/escape_rca_gates_part2.sh"
    run_self_test
    exit $?
fi
run_all_checks "${REPO_ROOT}" || exit $?
