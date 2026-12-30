#!/usr/bin/env bash
# 16-Gate Live Release E2E Verifier + --prod-matrix + overlap_check + repeat_check for Engine-Synthesis-V.
# Pure bash + curl + jq + awk (ZERO .py files, ZERO sleep).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

BASE_URL="${BASE_URL:-http://127.0.0.1:8888}"
if [[ -n "${MODEL_NAME:-}" ]]; then
	MODEL_EXPLICIT=1
else
	MODEL_EXPLICIT=0
	MODEL_NAME="engine-synthesis"
fi
API_KEY="${API_KEY:-${ESV_API_KEY:-}}"
CURL_TIMEOUT="${CURL_TIMEOUT:-120}"
MODE="all"
OVERLAP_LANES="${OVERLAP_LANES:-2}"
REPEAT_RUNS="${REPEAT_RUNS:-3}"
MAX_LOGPROB_DELTA="${MAX_LOGPROB_DELTA:-0.02}"
EXPECT_DFLASH=0

usage() {
	cat <<'EOF'
Usage: e2e_verify.sh [OPTIONS]

Pure bash 16-gate release verifier, --prod-matrix gate, overlap_check, and repeat_check oracles.

Options:
  --url URL            Server base URL (default: http://127.0.0.1:8888)
  --model NAME         Served model name (default: engine-synthesis)
  --api-key KEY        Optional Bearer token
  --all                Run all 16 gates (default)
  --prod-matrix        Run Gate 1 (/health) + Gate 16 (decisions repeat & shared-prefix) + Gate 15 (prefix/stream/bsz=2 coherence + zero-alarm/Xid)
  --overlap-check      Run concurrent overlap NLL/output corruption oracle only
  --repeat-check       Run greedy repeatability / determinism oracle only
  --expect-dflash      After decode probes, query /metrics and assert es_dflash_drafts_total > 0 and es_faulted_jobs_total == 0
  --self-test          Run offline positive + sabotaged negative-control proofs (no server required)
  --dry-run            Print gate plan and exit 0
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--url) BASE_URL="$2"; shift 2 ;;
		--model) MODEL_NAME="$2"; MODEL_EXPLICIT=1; shift 2 ;;
		--api-key) API_KEY="$2"; shift 2 ;;
		--all) MODE="all"; shift ;;
		--prod-matrix) MODE="prod_matrix"; shift ;;
		--overlap-check) MODE="overlap"; shift ;;
		--repeat-check) MODE="repeat"; shift ;;
		--expect-dflash) EXPECT_DFLASH=1; shift ;;
		--self-test) MODE="self_test"; shift ;;
		--dry-run) MODE="dry_run"; shift ;;
		-h|--help) usage; exit 0 ;;
		*) echo "Unknown option: $1" >&2; exit 2 ;;
	esac
done

BASE_URL="${BASE_URL%/}"
PASS_CNT=0
FAIL_CNT=0
SKIP_CNT=0

AUTH_ARGS=()
if [[ -n "$API_KEY" ]]; then
	AUTH_ARGS=(-H "Authorization: Bearer ${API_KEY}")
fi

pass() {
	PASS_CNT=$((PASS_CNT + 1))
	printf '[PASS] %s\n' "$1"
}

fail() {
	FAIL_CNT=$((FAIL_CNT + 1))
	printf '[FAIL] %s\n' "$1" >&2
}

skip() {
	SKIP_CNT=$((SKIP_CNT + 1))
	printf '[SKIP] %s\n' "$1"
}

E2E_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${E2E_SCRIPT_DIR}/.." && pwd)"

# Receipt file for each e2e mode. ONLY full mode ("all") is the hash-bound live
# behavioral receipt consumed by review_receipt_gate.sh; subset modes (e.g.
# optional --prod-matrix override in promote_prod.sh) MUST write distinct
# receipts so they can never delete or overwrite the bound all-mode receipt.
e2e_receipt_filename_for_mode() {
	local mode="$1"
	case "${mode}" in
		all) printf 'latest_e2e_receipt.json\n' ;;
		prod_matrix) printf 'latest_e2e_prod_matrix_receipt.json\n' ;;
		overlap) printf 'latest_e2e_overlap_receipt.json\n' ;;
		repeat) printf 'latest_e2e_repeat_receipt.json\n' ;;
		*) return 1 ;;
	esac
}

write_e2e_receipt() {
	local repo_root="$1" mode="$2" verdict="$3" pass_count="$4" skip_count="$5" fail_count="$6" tree_hash_override="${7:-}"
	local receipt_name="" receipt_path="" tmp_path="" hash_script="" tree_hash="" now_unix="" now_utc=""
	if ! receipt_name="$(e2e_receipt_filename_for_mode "${mode}")"; then
		echo "[e2e_verify] FAIL: unsupported mode '${mode}' for e2e receipt emission" >&2
		return 1
	fi
	if [[ -n "${tree_hash_override}" ]]; then
		tree_hash="${tree_hash_override}"
	else
		hash_script="${E2E_SCRIPT_DIR}/gates/release_integrity/review_receipt_gate.sh"
		if [[ ! -f "${hash_script}" ]]; then
			echo "[e2e_verify] FAIL: missing ${hash_script}; cannot emit hash-bound e2e receipt" >&2
			return 1
		fi
		if ! tree_hash="$(bash "${hash_script}" --hash --repo "${repo_root}")"; then
			echo "[e2e_verify] FAIL: review_receipt_gate.sh --hash failed; refusing to emit unbound e2e receipt" >&2
			return 1
		fi
	fi
	if [[ ! "${tree_hash}" =~ ^[0-9a-f]{64}$ ]]; then
		echo "[e2e_verify] FAIL: invalid source tree hash '${tree_hash}'" >&2
		return 1
	fi
	now_unix="$(date +%s)"
	now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	mkdir -p "${repo_root}/.reviews"
	receipt_path="${repo_root}/.reviews/${receipt_name}"
	tmp_path="${receipt_path}.tmp.$$"
	if ! jq -n \
		--arg source_tree_sha256 "${tree_hash}" \
		--arg script "scripts/e2e_verify.sh" \
		--arg mode "${mode}" \
		--arg verdict "${verdict}" \
		--argjson pass_count "${pass_count}" \
		--argjson fail_count "${fail_count}" \
		--argjson skip_count "${skip_count}" \
		--argjson timestamp_unix "${now_unix}" \
		--arg timestamp_utc "${now_utc}" \
		'{source_tree_sha256:$source_tree_sha256,script:$script,mode:$mode,verdict:$verdict,pass_count:$pass_count,fail_count:$fail_count,skip_count:$skip_count,timestamp_unix:$timestamp_unix,timestamp_utc:$timestamp_utc}' \
		> "${tmp_path}"; then
		rm -f "${tmp_path}"
		echo "[e2e_verify] FAIL: jq failed writing ${receipt_path}" >&2
		return 1
	fi
	chmod 644 "${tmp_path}"
	mv -f "${tmp_path}" "${receipt_path}"
	printf '[e2e_verify] wrote %s (verdict=%s mode=%s pass=%d skip=%d fail=%d sha256=%s)\n' \
		"${receipt_path}" "${verdict}" "${mode}" "${pass_count}" "${skip_count}" "${fail_count}" "${tree_hash:0:12}"
}

# shellcheck source=scripts/e2e/checks.sh
source "${E2E_SCRIPT_DIR}/e2e/checks.sh"
# shellcheck source=scripts/e2e/self_test.sh
source "${E2E_SCRIPT_DIR}/e2e/self_test.sh"
# shellcheck source=scripts/e2e/gates.sh
source "${E2E_SCRIPT_DIR}/e2e/gates.sh"
# shellcheck source=scripts/e2e/decisions_gate.sh
source "${E2E_SCRIPT_DIR}/e2e/decisions_gate.sh"
if [[ "$MODE" == "dry_run" ]]; then
	echo "[e2e_verify] dry-run plan for ${BASE_URL} (model=${MODEL_NAME}):"
	echo "  Gate 1: /health + /v1/models readiness"
	echo "  Gate 2: temp=0 cold-vs-warm (cached-vs-cold) bit-exactness"
	echo "  Gate 3: repeat_check (${REPEAT_RUNS}x greedy determinism)"
	echo "  Gate 4: overlap_check (${OVERLAP_LANES}-lane concurrent NLL/text corruption oracle)"
	echo "  Gate 5: tool-order canonicalization & prefix-cache invariance"
	echo "  Gate 6: 265K overflow cliff graceful handling + /debug/kernel-coverage zero-fault"
	echo "  Gate 7: full max_batch concurrency saturation (100% 200, 0 faults, 0 alarms)"
	echo "  Gate 8: plain (draft_mode=off) vs active spec mode greedy parity (>=64 tok, 0 quality loss)"
	echo "  Gate 9: homogeneous batch scaling (>= 1.5x) + heterogeneous mixed-sampler integrity"
	echo "  Gate 10: real functional integrations (tools, JSON schema, 2-turn KV/GDN recall, SSE stream)"
	echo "  Gate 11: DFlash2 health & accept (128-tok code gen, accept_rate>=0.40, lm32k=0, ngram=0, faults=0)"
	echo "  Gate 12: DFlash temp>0 Leviathan + penalties + longctx staged verify (0 faults, 0 alarms)"
	echo "  Gate 13: >10K-token multi-chunk prefill exact recall (Chunk 1 path + Chunk 2 checkpoint, 0 faults, 0 alarms)"
	echo "  Gate 14: pf_8k hex checksum + word needle exact recall & per-source MTP draft delta telemetry (prose + code/replay, non-zero denominator)"
	echo "  Gate 16: /v1/decisions repeat stability (1 cold + 2 warm <= 1e-4) + shared-prefix choice/score cached_tokens > 0"
	echo "  Gate 15: prod-matrix coherence (2-turn >=600-tok prefix, /v1/responses thinking SSE, bsz=2, vision if advertised) + zero desync/alarms/faults/eager_fallback/Xid"
	if (( EXPECT_DFLASH == 1 )); then
		echo "  Gate --expect-dflash: /metrics asserts es_dflash_drafts_total > 0 and es_faulted_jobs_total == 0"
	fi
	exit 0
fi

if [[ "$MODE" == "self_test" ]]; then
	st_rc=0
	run_self_test || st_rc=$?
	run_decisions_self_test || st_rc=$?
	exit "$st_rc"
fi

# A real run starts by invalidating any stale receipt FOR ITS OWN MODE ONLY; a crash
# or abort must never leave a prior GREEN receipt for this mode behind. Subset modes
# (e.g. optional --prod-matrix override) use distinct receipt files and must not
# delete the hash-bound all-mode receipt consumed by review_receipt_gate.sh.
E2E_RECEIPT_NAME="$(e2e_receipt_filename_for_mode "$MODE")" || {
	echo "[e2e_verify] FAIL: unsupported mode '${MODE}' for receipt emission" >&2
	exit 1
}
rm -f "${REPO_ROOT}/.reviews/${E2E_RECEIPT_NAME}"

TMP_DIR="$(mktemp -d /tmp/esv_e2e_verify_XXXXXX)"
SAVED_DRAFT_MODE=""
cleanup_e2e() {
	if [[ -n "${SAVED_DRAFT_MODE:-}" ]]; then
		local restore_body="${TMP_DIR}/restore_draft_mode.json"
		if jq -n --arg dm "$SAVED_DRAFT_MODE" '{draft_mode:$dm}' > "$restore_body" 2>/dev/null; then
			curl -sS --max-time 15 -o /dev/null \
				-H 'Content-Type: application/json' "${AUTH_ARGS[@]}" \
				-X POST --data-binary "@${restore_body}" "${BASE_URL}/admin/knobs" >/dev/null 2>&1 || true
		fi
		SAVED_DRAFT_MODE=""
	fi
	rm -rf "$TMP_DIR"
}
trap cleanup_e2e EXIT

case "$MODE" in
	overlap)
		gate_4_overlap_check
		;;
	repeat)
		gate_3_repeat_check
		;;
	prod_matrix)
		gate_1_health
		gate_decisions_repeat
		gate_15_prod_matrix_coherence_and_alarms
		;;
	all)
		gate_1_health
		gate_2_cold_vs_warm
		gate_3_repeat_check
		gate_4_overlap_check
		gate_5_tool_order_cache
		gate_6_overflow_and_coverage
		gate_7_batch_saturation
		gate_8_plain_vs_dflash_parity
		gate_9_scaling_and_mixed_samplers
		gate_10_functional_integrations
		gate_11_dflash_health_and_accept
		gate_12_dflash_temp_leviathan_longctx
		gate_13_multi_chunk_prefill_exact_recall
		gate_14_pf8k_hex_word_and_mtp_telemetry
		gate_decisions_repeat
		gate_15_prod_matrix_coherence_and_alarms
		;;
esac

if (( EXPECT_DFLASH == 1 )); then
	gate_dflash_metrics
fi

printf '=== e2e_verify.sh Summary: PASS=%d SKIP=%d FAIL=%d ===\n' "$PASS_CNT" "$SKIP_CNT" "$FAIL_CNT"

E2E_VERDICT="GREEN"
if (( FAIL_CNT > 0 || SKIP_CNT > 0 )); then
	E2E_VERDICT="RED"
fi
if ! write_e2e_receipt "${REPO_ROOT}" "${MODE}" "${E2E_VERDICT}" "${PASS_CNT}" "${SKIP_CNT}" "${FAIL_CNT}"; then
	exit 1
fi
if (( FAIL_CNT > 0 || SKIP_CNT > 0 )); then
	exit 1
fi
