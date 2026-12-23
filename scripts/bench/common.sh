#!/usr/bin/env bash
# common.sh — Shared helpers for engine-synthesis-v live validation & benchmarking.
# Pure bash + curl + jq + awk (event-driven waits, /proc GPU info).
set -euo pipefail
trap 'echo "[bench:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ESV_ROOT="${ESV_ROOT:-$(cd "${COMMON_DIR}/../.." && pwd)}"
ESV_HOST="${ESV_HOST:-127.0.0.1}"
ESV_PORT="${ESV_PORT:-8891}"
ESV_BASE_URL="http://${ESV_HOST}:${ESV_PORT}"
ESV_API_KEY="${ESV_API_KEY:-}"
ESV_BOOT_TIMEOUT="${ESV_BOOT_TIMEOUT:-120}"
ESV_PID=""
ESV_LOG=""
ESV_BOOT_MS="0"

curl_clean() {
  if [[ -n "${ESV_API_KEY}" ]]; then
    env -u LD_LIBRARY_PATH -u LD_PRELOAD curl -sS -H "Authorization: Bearer ${ESV_API_KEY}" "$@"
  else
    env -u LD_LIBRARY_PATH -u LD_PRELOAD curl -sS "$@"
  fi
}

detect_gpu_info() {
  local info_file model_name="unknown" arch="unknown"
  if [[ -r /proc/device-tree/compatible ]] && tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null | grep -qi 'tegra234'; then
    model_name="Jetson AGX Orin"
    arch="sm_87"
    printf '%s|%s\n' "$model_name" "$arch"
    return
  fi
  for info_file in /proc/driver/nvidia/gpus/*/information; do
    if [[ -r "$info_file" ]]; then
      model_name="$(awk -F':[[:space:]]*' '/^Model:/{print $2; exit}' "$info_file" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
      break
    fi
  done
  case "$model_name" in
    *Blackwell*|*"RTX PRO 6000"*|*"RTX 50"*) arch="sm_120" ;;
    *"RTX 4090"*|*"RTX 4080"*|*"Ada"*|*"L40"*|*"L4"*) arch="sm_89" ;;
    *"H100"*|*"H200"*)                       arch="sm_90" ;;
    *"A100"*)                                arch="sm_80" ;;
    *"Orin"*|*"Tegra"*)                      arch="sm_87" ;;
    *"RTX 3090"*|*"A10"*|*"A40"*|*"A6000"*)  arch="sm_86" ;;
  esac
  printf '%s|%s\n' "$model_name" "$arch"
}

get_sha12() {
  if [[ -n "${ESV_SHA12_OVERRIDE:-}" ]]; then
    printf '%s\n' "${ESV_SHA12_OVERRIDE}"
    return
  fi
  git -C "${ESV_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || printf 'unknown\n'
}

stop_engine() {
  if [[ -n "${ESV_PID}" ]] && kill -0 "${ESV_PID}" 2>/dev/null; then
    kill -TERM "${ESV_PID}" 2>/dev/null || true
    timeout 10 tail --pid="${ESV_PID}" -f /dev/null 2>/dev/null || true
    if kill -0 "${ESV_PID}" 2>/dev/null; then
      kill -KILL "${ESV_PID}" 2>/dev/null || true
    fi
    wait "${ESV_PID}" 2>/dev/null || true
  fi
  ESV_PID=""
}

start_engine() {
  local model_dir="$1" served_name="$2" batch="$3" seq="$4" total_kv="$5" cache_mode="$6" log_file="$7"
  shift 7
  local bin="${ESV_ROOT}/bin/engine-synthesis"
  [[ -x "$bin" ]] || { echo "[bench] ERROR: missing executable $bin" >&2; return 1; }
  [[ -f "${model_dir}/config.json" ]] || { echo "[bench] ERROR: missing ${model_dir}/config.json" >&2; return 1; }
  if command -v ss >/dev/null 2>&1 && ss -ltn "sport = :${ESV_PORT}" 2>/dev/null | grep -q LISTEN; then
    echo "[bench] ERROR: port ${ESV_PORT} already in use" >&2
    return 1
  fi
  : >"$log_file"
  ESV_LOG="$log_file"
  local extra_kv=()
  if [[ "${total_kv}" =~ ^[0-9]+$ ]] && (( total_kv > 0 )); then
    extra_kv=(--total-kv-tokens "${total_kv}")
  fi
  local t0_ns t1_ns
  t0_ns="$(date +%s%N)"
  LD_LIBRARY_PATH="${ESV_ROOT}/bin" \
    "$bin" --serve \
    --model-dir "$model_dir" \
    --served-name "$served_name" \
    --host "${ESV_HOST}" --port "${ESV_PORT}" \
    --max-batch-size "$batch" \
    --max-seq-len "$seq" \
    "${extra_kv[@]}" \
    --cache-mode "$cache_mode" \
    "$@" >"$log_file" 2>&1 &
  ESV_PID=$!
  trap stop_engine EXIT
  trap 'stop_engine; exit 130' INT
  trap 'stop_engine; exit 143' TERM

  if ! timeout "${ESV_BOOT_TIMEOUT}" bash -c '
    tail --pid="$1" -n +1 -f "$2" 2>/dev/null | grep -m1 -E "\[engine-synthesis\] HTTP server listening on"
  ' _ "${ESV_PID}" "$log_file" >/dev/null; then
    echo "[bench] ERROR: engine failed to become ready within ${ESV_BOOT_TIMEOUT}s (log: ${log_file})" >&2
    tail -n 30 "$log_file" >&2 || true
    stop_engine
    return 1
  fi
  t1_ns="$(date +%s%N)"
  ESV_BOOT_MS="$(awk -v a="$t0_ns" -v b="$t1_ns" 'BEGIN{printf "%.2f", (b - a)/1e6}')"
}

set_knobs() {
  local json_body="$1"
  curl_clean -f -X POST -H 'Content-Type: application/json' -d "$json_body" "${ESV_BASE_URL}/admin/knobs" >/dev/null
}

get_benchmark() {
  curl_clean -f "${ESV_BASE_URL}/admin/benchmark"
}

run_sse_bench() {
  local payload="$1"
  local tmp_stream
  tmp_stream="$(mktemp /tmp/esv_sse_XXXXXX.tsv)"
  trap 'rm -f "${tmp_stream:-}"' RETURN
  local t0_s t1_s
  t0_s="${EPOCHREALTIME}"
  curl_clean -f -N --no-buffer -X POST \
    -H 'Content-Type: application/json' \
    -d "$payload" \
    "${ESV_BASE_URL}/v1/chat/completions" | \
    while IFS= read -r line; do
      line="${line%$'\r'}"
      case "$line" in
        data:*)
          local data_part="${line#data:}"
          data_part="${data_part# }"
          printf '%s\t%s\n' "${EPOCHREALTIME}" "${data_part}"
          ;;
      esac
    done >"$tmp_stream"
  t1_s="${EPOCHREALTIME}"

  local timing_json text_out usage_json
  timing_json="$(awk -F'\t' -v t0="$t0_s" -v t1="$t1_s" '
    function sort_arr(a, n,    i, j, key) {
      for (i = 2; i <= n; i++) {
        key = a[i]; j = i - 1
        while (j >= 1 && a[j] > key) { a[j+1] = a[j]; j-- }
        a[j+1] = key
      }
    }
    $2 == "[DONE]" { next }
    {
      ts = $1 + 0
      # Count chunks carrying non-empty delta text/reasoning/tool_calls (skip empty/null/role-only/finish/usage)
      if ($2 ~ /"delta":\{/ && ($2 ~ /"content":"[^"]+"/ || $2 ~ /"reasoning_content":"[^"]+"/ || $2 ~ /"tool_calls":\[/)) {
        chunks++
        if (first_ts == 0) { first_ts = ts }
        else { itls[++ni] = (ts - prev_ts) * 1000.0 }
        prev_ts = ts
      }
    }
    END {
      total_ms = (t1 - t0) * 1000.0
      ttft_ms = (first_ts > 0) ? (first_ts - t0) * 1000.0 : total_ms
      p50 = 0; p95 = 0
      if (ni > 0) {
        sort_arr(itls, ni)
        i50 = int((ni * 50 + 99) / 100); if (i50 < 1) i50 = 1
        i95 = int((ni * 95 + 99) / 100); if (i95 < 1) i95 = 1
        p50 = itls[i50]; p95 = itls[i95]
      }
      printf "{\"ttft_ms\":%.3f,\"total_ms\":%.3f,\"itl_p50_ms\":%.3f,\"itl_p95_ms\":%.3f,\"chunks\":%d}\n",
        ttft_ms, total_ms, p50, p95, chunks + 0
    }
  ' "$tmp_stream")"

  text_out="$(awk -F'\t' '$2 != "[DONE]" && $2 ~ /^\{/ { print $2 }' "$tmp_stream" | \
    jq -rs '[.[] | .choices[]?.delta? | (.content // "") + (.reasoning_content // "")] | join("")')"

  usage_json="$(awk -F'\t' '$2 != "[DONE]" && $2 ~ /"usage":/ { last = $2 } END { if (last != "") print last; else print "{}" }' "$tmp_stream" | \
    jq -c '{
      prompt_tokens: (.usage.prompt_tokens // 0),
      completion_tokens: (.usage.completion_tokens // 0),
      accepted_prediction_tokens: (.usage.accepted_prediction_tokens // 0),
      rejected_prediction_tokens: (.usage.rejected_prediction_tokens // 0)
    }')"
  rm -f "$tmp_stream"

  jq -nc \
    --argjson t "$timing_json" \
    --argjson u "$usage_json" \
    --arg text "$text_out" '
    ($u.accepted_prediction_tokens + $u.rejected_prediction_tokens) as $prop |
    (if $prop > 0 then (($u.accepted_prediction_tokens * 100.0) / $prop) else 0.0 end) as $acc_pct |
    ($t.total_ms - $t.ttft_ms) as $dec_ms |
    (if ($u.completion_tokens > 1 and $dec_ms > 0) then (($u.completion_tokens - 1) * 1000.0 / $dec_ms)
     elif ($u.completion_tokens > 0 and $t.total_ms > 0) then ($u.completion_tokens * 1000.0 / $t.total_ms)
     else 0.0 end) as $dec_tps |
    (if ($u.completion_tokens > 0 and $t.total_ms > 0) then ($u.completion_tokens * 1000.0 / $t.total_ms) else 0.0 end) as $e2e_tps |
    $t + $u + {
      proposed_prediction_tokens: $prop,
      accept_pct: (($acc_pct * 100 | round) / 100),
      decode_tps: (($dec_tps * 100 | round) / 100),
      e2e_tps: (($e2e_tps * 100 | round) / 100),
      text: $text
    }'
}

parse_esv_profile() {
  local log_file="$1" bench_json="${2:-}"
  local line=""
  if [[ -r "$log_file" ]]; then
    local grep_rc=0
    line="$(grep -E '\[ESV_PROFILE\]' "$log_file" | tail -n 1)" || grep_rc=$?
    if [[ "${grep_rc}" -ge 2 ]]; then
      echo "ERROR: grep failed rc=${grep_rc} reading ${log_file}" >&2
      return 1
    fi
  fi
  if [[ -n "$line" ]]; then
    awk -v s="$line" 'BEGIN {
      keys[1]="total"; keys[2]="ple"; keys[3]="gr_mix"; keys[4]="gdn_proj"; keys[5]="gdn_recur"
      keys[6]="qsa_proj"; keys[7]="qsa_attn"; keys[8]="moe_route"; keys[9]="moe_experts"
      keys[10]="shared_expert"; keys[11]="lm_head_sample"
      printf "{"
      for (i = 1; i <= 11; i++) {
        k = keys[i]; val = 0.0
        if (match(s, k "=[0-9]+(\\.[0-9]+)?")) {
          tok = substr(s, RSTART + length(k) + 1, RLENGTH - length(k) - 1)
          val = tok + 0.0
        }
        printf "%s\"%s_ms\":%.3f", (i > 1 ? "," : ""), k, val
      }
      printf "}\n"
    }'
  elif [[ -n "$bench_json" ]]; then
    printf '%s\n' "$bench_json" | jq -c '(.stages // {}) + {total_ms: ([.stages // {} | to_entries[].value] | add // 0)}'
  else
    printf '{}\n'
  fi
}

build_report_json() {
  local host="$1" arch="$2" gpu="$3" regime="$4" model="$5" gates_json="$6" metrics_json="$7"
  local ts sha12
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  sha12="$(get_sha12)"
  jq -n \
    --arg ts "$ts" \
    --arg sha12 "$sha12" \
    --arg host "$host" \
    --arg arch "$arch" \
    --arg gpu "$gpu" \
    --arg regime "$regime" \
    --arg model "$model" \
    --argjson gates "$gates_json" \
    --argjson metrics "$metrics_json" '{
      schema_version: 1,
      timestamp: $ts,
      sha12: $sha12,
      host: $host,
      arch: $arch,
      gpu: $gpu,
      regime: $regime,
      model: $model,
      gates: $gates,
      metrics: $metrics
    }'
}
