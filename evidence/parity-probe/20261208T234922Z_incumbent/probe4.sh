#!/usr/bin/env bash
# PASS-4: corrected served-id sweep (right filename) + vision image fixture (PM 09:02+08 ruling).
set -u
B=http://localhost:8888
OUT=/tmp/r5_inc/inc_20261208T234922Z
SUM="$OUT/summary.csv"

say(){ printf '%s,%s,%s,%s,"%s"\n' "$@" >> "$SUM"; }
psum(){ tr -d '\n\r' < "$1" 2>/dev/null | cut -c1-300; }
req(){ local nm=$1 path=$2 body=$3
  local code
  code=$(curl -sS -m 180 -X POST -H 'Content-Type: application/json' -D "$OUT/$nm.p4.head" -o "$OUT/$nm.p4.body" -w '%{http_code}' "$B$path" -d "$body" 2>"$OUT/$nm.p4.err") || code=ERR
  say "$nm" POST "$path" "$code" "$(psum "$OUT/$nm.p4.body")"
}

# ---- F-2 served-id sweep (all ids from live /v1/models) ----
for ID in $(jq -r '.data[].id' "$OUT/v1_models.body"); do
  safe=${ID//[!A-Za-z0-9._-]/_}
  PAY=$(mktemp)
  jq -nc --arg m "$ID" '{model:$m,messages:[{role:"user",content:"say ok"}],max_tokens:4,temperature:0}' > "$PAY"
  req "id_sweep_$safe" /v1/chat/completions "@$PAY"
  cp "$PAY" "$OUT/id_sweep_$safe.p4.req.json"; rm -f "$PAY"
  sleep 1
done

# ---- F-4 vision fixture: 32x32 deterministic PNG -> data URI, two candidate ids ----
convert -size 32x32 gradient:red-blue -bordercolor black -border 2 "$OUT/vision_fixture.png" 2>"$OUT/vision_fix.gen.err" || echo "GEN-FAIL" >> "$SUM"
FB64=$(base64 -w0 "$OUT/vision_fixture.png")
for VM in workstation hf/Qwen3.5-0.8B-exl3-4.00bpw; do
  safe=${VM//[!A-Za-z0-9._-]/_}
  PAY=$(mktemp)
  jq -nc --arg m "$VM" --arg u "data:image/png;base64,$FB64" '{model:$m,messages:[{role:"user",content:[{type:"text",text:"What colors are in this image? Answer in one word."},{type:"image_url",image_url:{url:$u}}]}],max_tokens:32,temperature:0}' > "$PAY"
  req "vision_$safe" /v1/chat/completions "@$PAY"
  cp "$PAY" "$OUT/vision_$safe.p4.req.json"; rm -f "$PAY"
  sleep 1
done
echo PASS4_DONE