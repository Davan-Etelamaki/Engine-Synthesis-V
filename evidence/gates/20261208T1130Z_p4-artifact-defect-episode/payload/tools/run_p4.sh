#!/usr/bin/env bash
# run_p4.sh — LA P4 numerics + SSE + determinism leg (bash/jq/awk/curl only; NO python).
# PM boot law: port-free gate, listener/ancestry-verified ready responder, immediate
# teardown after every leg, FAIL LOUD on zero-work. Trial-gated: one clean real gen
# before corpus traffic. Content gate: non-empty text + positive ctok (no phantom green).
# Usage: run_p4.sh LABEL BIN_DIR PORT
set -u
LABEL=${1:?label}; BINDIR=${2:?bin dir}; PORT=${3:-18891}
MOD=$HOME/models/exl3/qwen3-0.6b-testbed
PR=$HOME/.scratch_la/p4_prompts
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$HOME/.scratch_la/p4_out/${LABEL}_${STAMP}
mkdir -p "$OUT" || exit 1
BIN_SHA=$(sha256sum "$BINDIR/engine-synthesis" | awk '{print $1}')
LIB_SHA=$(sha256sum "$BINDIR/libes_kernels.so" | awk '{print $1}')

fail(){ echo "FAIL_LOUD:$*" | tee -a "$OUT/summary.txt"; exit 1; }
ready(){ curl -sS --max-time 2 "http://127.0.0.1:$PORT/v1/models" -o "$OUT/models.json" 2>/dev/null; }
bgid(){ ss -ltnp "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }
# gen TAG PROMPT_FILE MAXTOK -> writes $OUT/TAG.json
gen(){ local tag=$1 pf=$2 mt=$3 M
  M=$(jq -r '.data[0].id' "$OUT/models.json") || fail "no served model"
  jq -cn --arg m "$M" --arg p "$(cat "$pf")" --argjson t "$mt" \
     '{model:$m, prompt:$p, max_tokens:$t, temperature:0, stream:false}' \
  | curl -sS --max-time 600 "http://127.0.0.1:$PORT/v1/completions" \
      -H 'content-type: application/json' -d @- -o "$OUT/$tag.json" || return 1
  [ -s "$OUT/$tag.json" ] || return 1; }
# ok TAG -> prints "ptok ctok finish txtbytes textsha" or BAD (valid json, non-empty text, ctok>0)
ok(){ jq -e '.choices[0]' "$OUT/$1.json" >/dev/null 2>&1 || { echo BAD; return; }
  local cc fr tb th
  cc=$(jq -r '.usage.completion_tokens // -1' "$OUT/$1.json")
  fr=$(jq -r '.choices[0].finish_reason // "?"' "$OUT/$1.json")
  tb=$(wc -c < <(jq -r '.choices[0].text // ""' "$OUT/$1.json"))
  th=$(sha256sum < <(jq -r '.choices[0].text // ""' "$OUT/$1.json") | cut -c1-16)
  if [ "$cc" -gt 0 ] && [ "$tb" -gt 0 ] && [ "$fr" != "null" ]; then
    echo "$(jq -r '.usage.prompt_tokens // -1' "$OUT/$1.json") $cc $fr $tb $th"
  else echo BAD; fi; }

ss -ltn "sport = :$PORT" | grep -q LISTEN && fail "port-$PORT-not-free"
[ -d "$PR" ] || fail "missing $PR"
setsid env EXL3_MODEL_PATH="$MOD" EXL3_PORT="$PORT" EXL3_HOST=127.0.0.1 EXL3_MAX_SEQ=16384 \
  LD_LIBRARY_PATH="$BINDIR" "$BINDIR/engine-synthesis" > "$OUT/boot.log" 2>&1 &
BG=$!
READY=0
for i in $(seq 1 90); do
  sleep 1
  if ready; then READY=1; break; fi
  kill -0 $BG 2>/dev/null || { tail -5 "$OUT/boot.log" >> "$OUT/summary.txt"; fail "boot-died"; }
done
[ "$READY" = 1 ] || fail "ready-poll-timeout"
LP=$(bgid)
case "$(ps -o sess= -p "${LP:-0}" 2>/dev/null | tr -d ' ')" in
  "$BG"|"$BG"*) ;;
  *) ps -o pid=,ppid=,sess= -p "${LP:-0}" | grep -qw "$BG" || { echo "listener=${LP:-none} bg=$BG" >> "$OUT/summary.txt"; fail "listener-not-descendant"; } ;;
esac
MODEL=$(jq -r '.data[0].id // empty' "$OUT/models.json"); [ -n "$MODEL" ] || fail "no-served-id"

# ---- trial gate: one clean real gen before saturation-style traffic
gen trial "$PR/p110.txt" 8 || fail "trial-gen-io"
TSTAT=$(ok trial); [ "$TSTAT" != BAD ] || fail "trial-gate-zero-work"
echo "TRIAL_OK $TSTAT" >> "$OUT/summary.txt"

# ---- P4 corpus (short prompts, greedy, deterministic expected) x64
for f in p110 p120 p125 p127 p128 p129 p130 p131 p140 p160 p250 p255 p257 p384; do
  gen "$f" "$PR/$f.txt" 64
  printf '%s\t%s\n' "$f" "$(ok "$f")" >> "$OUT/corpus.tsv"
done

# ---- determinism: re-run 3 prompts twice; text hashes must equal
DET=$OUT/det.tsv
for f in p127 p129 p255; do
  gen "${f}_r2" "$PR/$f.txt" 64
  gen "${f}_r3" "$PR/$f.txt" 64
  h1=$(sha256sum < <(jq -r '.choices[0].text // ""' "$OUT/${f}_r2.json") | cut -c1-16)
  h2=$(sha256sum < <(jq -r '.choices[0].text // ""' "$OUT/${f}_r3.json") | cut -c1-16)
  printf '%s\t%s\t%s\t%s\n' "$f" "$h1" "$h2" "$([ "$h1" = "$h2" ] && echo STABLE || echo UNSTABLE)" >> "$DET"
done

# ---- SSE stream probe (Mode S-4): chunks + wall span
FSTART=$(date +%s.%N)
curl -sS -N --max-time 300 "http://127.0.0.1:$PORT/v1/completions" -H 'content-type: application/json' \
  -d "$(jq -cn --arg m "$MODEL" --arg p "$(cat "$PR/p140.txt")" '{model:$m,prompt:$p,max_tokens:128,temperature:0,stream:true}')" \
  > "$OUT/stream.sse" 2>"$OUT/stream.err"
FEND=$(date +%s.%N)
CH=$(grep -c '^data:' "$OUT/stream.sse")
echo "STREAM chunks=$CH span=$(awk -v a=$FSTART -v b=$FEND 'BEGIN{printf "%.3f", b-a}')s bytes=$(wc -c < "$OUT/stream.sse")" >> "$OUT/summary.txt"

# ---- teardown (always) + anomaly grep (live-law: scan the log we wrote)
kill -- -$BG 2>/dev/null; sleep 2; kill -9 -- -$BG 2>/dev/null || true
ss -ltn "sport = :{PORT}" 2>/dev/null | grep -q LISTEN && echo "TEARDOWN_WARN: port busy" >> "$OUT/summary.txt"
if grep -nE '\bnan\b|NaN|illegal memory|out of memory|cudaError|finished=fault|sealkv frontier mirror failed' "$OUT/boot.log"; then
  echo "ANOMALY_LINES_PRESENT" >> "$OUT/summary.txt"
else
  echo "ANOMALY_GREP_CLEAN" >> "$OUT/summary.txt"
fi
{ echo "MODEL=$MODEL"; echo "bin=$BIN_SHA"; echo "lib=$LIB_SHA"; } >> "$OUT/summary.txt"
echo "P4_LEG_DONE $LABEL $OUT"
