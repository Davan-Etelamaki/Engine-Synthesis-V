#!/usr/bin/env bash
# PASS-3: remaining PARITY-MATRIX-20261209 §F items — served-id sweep, edge-key strictness,
# admin/settings GETs, /v1/responses minimal, embeddings-with-dimensions precedence, F-7 greedy battery.
set -u
B=http://localhost:8888
OUT=/tmp/r5_inc/inc_20261208T234922Z
SUM="$OUT/summary.csv"
P2M=3.05bpw_uncensored_ng3

say(){ printf '%s,%s,%s,%s,"%s"\n' "$@" >> "$SUM"; }
psum(){ tr -d '\n\r' < "$1" 2>/dev/null | cut -c1-300; }

req(){ local nm=$1 path=$2 body=$3
  local h="$OUT/$nm.p3.head" b="$OUT/$nm.p3.body"
  local code
  code=$(curl -sS -m 120 -X POST -H 'Content-Type: application/json' -D "$h" -o "$b" -w '%{http_code}' "$B$path" -d "$body" 2>"$OUT/$nm.p3.err") || code=ERR
  say "$nm" POST "$path" "$code" "$(psum "$b")"
}
getx(){ local n=$1
  local o="${n//\//_}"
  local code
  code=$(curl -sS -m 20 -D "$OUT/$o.p3.head" -o "$OUT/$o.p3.body" -w '%{http_code}' "$B$n" 2>"$OUT/$o.p3.err") || code=ERR
  say "GET$n-p3" GET "$n" "$code" "$(psum "$OUT/$o.p3.body")"
}

# ---- F-2: minimal chat per served id (temp0, tiny) ----
for ID in $(jq -r '.data[].id' "$OUT/_v1_models.body" 2>/dev/null); do
  safe=${ID//[^A-Za-z0-9._-]/_}
  req "id_sweep_$safe" /v1/chat/completions "{\"model\":\"$ID\",\"messages\":[{\"role\":\"user\",\"content\":\"say ok\"}],\"max_tokens\":4,\"temperature\":0}"
  sleep 1
done

# ---- F-3: per-edge-key strictness (single key each) ----
for K in '"n":2' '"logit_bias":{"42":1.0}' '"response_format":{"type":"text"}' '"add_generation_prompt":false' '"return_full_text":true' '"mirostat":2'; do
  k=$(printf '%s' "$K" | tr -d '"{}:,' | tr ' ' _)
  req "edge_$k" /v1/chat/completions "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,$K}"
  sleep 1
done

# ---- F-5 admin/settings dumps + /v1/model ----
for G in /v1/model /v1/admin/settings /v1/admin/available; do getx "$G"; done

# ---- F-2: /v1/responses minimal ----
req responses_min /v1/responses '{"model":"'"$P2M"'","input":"say ok"}'

# ---- embeddings precedence with dimensions (Researcher schema) ----
req emb_dims768 /v1/embeddings '{"model":"'"$P2M"'","input":"hi","dimensions":768}'

# ---- F-7: greedy parity battery (5 prompts, temp0, seed7, non-stream, named model) ----
P1='Write about France.'
P2P='Write the first 128 tokens of the Fibonacci sequence one per line.'
P3='What is the capital of Japan? Answer in one word.'
P4='Explain photosynthesis in 3 sentences.'
P5='List the first 10 prime numbers, one per line.'
i=0
for PR in "$P1" "$P2P" "$P3" "$P4" "$P5"; do
  i=$((i+1))
  PAY=$(mktemp)
  jq -nc --arg m "$P2M" --arg p "$PR" '{model:$m,messages:[{role:"user",content:$p}],max_tokens:320,temperature:0,seed:7}' > "$PAY"
  req "greedy_$i" /v1/chat/completions "@$PAY"
  cp "$OUT/greedy_$i.p3.body" "$OUT/greedy_$i.p3.body.req.json"; cp "$PAY" "$OUT/greedy_$i.p3.req.json"
  rm -f "$PAY"
  sleep 2
done
echo PASS3_DONE