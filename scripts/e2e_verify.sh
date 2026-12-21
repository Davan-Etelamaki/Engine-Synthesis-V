#!/usr/bin/env bash
# 15-Gate Live Release E2E Verifier + --prod-matrix + overlap_check + repeat_check for Engine-Synthesis-V.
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
API_KEY="${API_KEY:-}"
CURL_TIMEOUT="${CURL_TIMEOUT:-120}"
MODE="all"
OVERLAP_LANES="${OVERLAP_LANES:-2}"
REPEAT_RUNS="${REPEAT_RUNS:-3}"
MAX_LOGPROB_DELTA="${MAX_LOGPROB_DELTA:-0.02}"
EXPECT_DFLASH=0

usage() {
	cat <<'EOF'
Usage: e2e_verify.sh [OPTIONS]

Pure bash 15-gate release verifier, --prod-matrix gate, overlap_check, and repeat_check oracles.

Options:
  --url URL            Server base URL (default: http://127.0.0.1:8888)
  --model NAME         Served model name (default: engine-synthesis)
  --api-key KEY        Optional Bearer token
  --all                Run all 15 gates (default)
  --prod-matrix        Run Gate 1 (/health) + Gate 15 (prefix/stream/bsz=2 coherence + zero-alarm/Xid)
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
# shellcheck source=scripts/e2e/checks.sh
source "${E2E_SCRIPT_DIR}/e2e/checks.sh"
# shellcheck source=scripts/e2e/self_test.sh
source "${E2E_SCRIPT_DIR}/e2e/self_test.sh"
# shellcheck source=scripts/e2e/gates.sh
source "${E2E_SCRIPT_DIR}/e2e/gates.sh"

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
	echo "  Gate 15: prod-matrix coherence (2-turn >=600-tok prefix, /v1/responses thinking SSE, bsz=2, vision if advertised) + zero desync/alarms/faults/eager_fallback/Xid"
	if (( EXPECT_DFLASH == 1 )); then
		echo "  Gate --expect-dflash: /metrics asserts es_dflash_drafts_total > 0 and es_faulted_jobs_total == 0"
	fi
	exit 0
fi

if [[ "$MODE" == "self_test" ]]; then
	run_self_test
	exit $?
fi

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
		gate_15_prod_matrix_coherence_and_alarms
		;;
esac

if (( EXPECT_DFLASH == 1 )); then
	gate_dflash_metrics
fi

printf '=== e2e_verify.sh Summary: PASS=%d SKIP=%d FAIL=%d ===\n' "$PASS_CNT" "$SKIP_CNT" "$FAIL_CNT"
if (( FAIL_CNT > 0 || SKIP_CNT > 0 )); then
	exit 1
fi
