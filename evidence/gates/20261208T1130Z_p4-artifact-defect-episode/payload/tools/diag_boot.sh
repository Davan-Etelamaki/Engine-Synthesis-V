#!/usr/bin/env bash
# LA boot-discriminator: landing/comparator x graphs/eager, minimal gen. Teardown per leg.
set -u
MOD=$HOME/models/exl3/qwen3-0.6b-testbed
DIAG=$HOME/.scratch_la/p4_out/diag_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$DIAG"
say(){ echo "$@" | tee -a "$DIAG/result.txt"; }

boot(){ # boot TAG BIN LIBDIR EXTRAENVS...
  local TAG=$1 BIN=$2 LIB=$3; shift 3
  ss -ltn "sport = :18891" | grep -q LISTEN && { say "$TAG PREEXISTING-LISTENER-ABORT"; return 1; }
  setsid env EXL3_MODEL_PATH=$MOD EXL3_PORT=18891 EXL3_HOST=127.0.0.1 EXL3_MAX_SEQ=16384 "$@" LD_LIBRARY_PATH=$LIB "$BIN" > "$DIAG/$TAG.boot.log" 2>&1 &
  local BG=$! READY=0
  for i in $(seq 1 60); do sleep 1; curl -sf --max-time 2 http://127.0.0.1:18891/v1/models > "$DIAG/$TAG.models" 2>/dev/null && { READY=1; break; }; kill -0 $BG 2>/dev/null || break; done
  if [ "$READY" != 1 ]; then say "$TAG BOOT-FAIL"; tail -3 "$DIAG/$TAG.boot.log" | tee -a "$DIAG/result.txt"; kill -9 -- -$BG 2>/dev/null; return 1; fi
  local M=$(jq -r '.data[0].id' "$DIAG/$TAG.models")
  R=$(curl -s --max-time 30 http://127.0.0.1:18891/v1/completions -H 'content-type: application/json' -d "{\"model\":\"$M\",\"prompt\":\"Say OK.\",\"max_tokens\":8,\"temperature\":0}")
  echo "$R" > "$DIAG/$TAG.gen"
  FR=$(echo "$R" | jq -r '.choices[0].finish_reason // "FAULT"')
  say "$TAG finish=$FR :: $(echo "$R" | jq -r '.choices[0].text // .' | head -c 120) :: $(grep -c 'fault' "$DIAG/$TAG.boot.log") fault-lines"
  kill -- -$BG 2>/dev/null; sleep 2; kill -9 -- -$BG 2>/dev/null
  ss -ltn "sport = :18891" | grep -q LISTEN && say "$TAG TEARDOWN-RESIDUE"
}

L=$HOME/.scratch_la/p4_bin/engine-synthesis
P=/tmp/bin_preserved_20261208/engine-synthesis
boot landing-graphs "$L" "$HOME/.scratch_la/p4_bin"
boot landing-eager  "$L" "$HOME/.scratch_la/p4_bin" EXL3_GRAPH_BUCKETS=0
boot prefix-graphs  "$P" /tmp/bin_preserved_20261208
boot prefix-eager   "$P" /tmp/bin_preserved_20261208 EXL3_GRAPH_BUCKETS=0
say DIAG_DONE; grep -h 'finish=' "$DIAG/result.txt"
