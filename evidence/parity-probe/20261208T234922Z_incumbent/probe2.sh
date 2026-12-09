#!/usr/bin/env bash
BASE=http://127.0.0.1:8888
OUT=/tmp/r5_inc/inc_20261208T234922Z
SUM="$OUT/summary.csv"
M="3.05bpw_uncensored_ng3"
say(){ printf '%s,%s,%s,%s,"%s"\n' "$1" "$2" "$3" "$4" "$5" >> "$SUM"; }
POSTX(){
  local ep=$1 pay=$2 nm=$3 sc
  sc=$(curl -sS -m 90 -D "$OUT/$nm.head" -o "$OUT/$nm.body" -H "Content-Type: application/json" -d "$pay" -w '%{http_code}' "$BASE$ep" 2>"$OUT/$nm.err")
  say "$nm" POST "$ep" "${sc:-ERR}" "$(head -c 100 "$OUT/$nm.err" 2>/dev/null | tr '\n' ' ')"
}
GETX(){
  local p=$1 n sc
  n=$(printf '%s' "$p" | tr '/' '_')
  sc=$(curl -sS -m 20 -D "$OUT/$n.p2.head" -o "$OUT/$n.p2.body" -w '%{http_code}' "$BASE$p" 2>/dev/null)
  say "GET$p-p2" GET "$p" "${sc:-ERR}" ""
}
SSEX(){
  local ep=$1 pay=$2 nm=$3 rc nfr
  curl -sS -N -m 120 -D "$OUT/$nm.head" -H "Content-Type: application/json" -d "$pay" "$BASE$ep" 2>"$OUT/$nm.err" | perl -MTime::HiRes -ne 'BEGIN { $t = Time::HiRes::time(); } printf "[%.3f] %s", Time::HiRes::time() - $t, $_;' > "$OUT/$nm.sse"
  rc=$?
  nfr=$(grep -c 'data:' "$OUT/$nm.sse")
  say "$nm" POST "$ep" "stream" "rc=$rc frames=$nfr"
}
# named-model generatives
POSTX /v1/chat/completions '{"model":"'$M'","messages":[{"role":"user","content":"Reply with one word: pong"}],"max_tokens":8,"temperature":0}' named_chat_plain
SSEX /v1/chat/completions '{"model":"'$M'","messages":[{"role":"user","content":"Say hello."}],"max_tokens":6,"temperature":0,"stream":true}' named_chat_stream
POSTX /v1/chat/completions '{"model":"'$M'","messages":[{"role":"user","content":"What is the weather in Paris?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required","max_tokens":48,"temperature":0}' named_chat_tools_req
POSTX /v1/completions '{"model":"'$M'","prompt":"The capital of France is","max_tokens":8,"temperature":0}' named_compl_plain
SSEX /v1/completions '{"model":"'$M'","prompt":"Count to five.","max_tokens":6,"temperature":0,"stream":true}' named_compl_stream
# overlong via file
perl -e 'print "alpha bravo charlie delta " x 40000' > /tmp/r5_inc/big.txt
jq -Rs --arg m "$M" '{model:$m,messages:[{role:"user",content:.}],max_tokens:4,temperature:0}' /tmp/r5_inc/big.txt > /tmp/r5_inc/big_pay.json
POSTX /v1/chat/completions @/tmp/r5_inc/big_pay.json named_overlong_640k
# GETs for effective config/state
GETX /props
GETX /v1/sampling/override/list
GETX /v1/model/draft/list
GETX /v1/status
GETX /v1/model/list
GETX /.well-known/serviceinfo
GETX /v1/templates
# openapi skeleton extraction
for r in $(jq -r '.paths["/v1/chat/completions"].post.requestBody.content["application/json"].schema."$ref" // empty, (.paths["/v1/completions"].post.requestBody.content["application/json"].schema."$ref" // empty)' "$OUT/openapi.json.body" | sed 's|#/components/schemas/||' | sort -u); do
  jq --arg r "$r" '.components.schemas[$r] // {}' "$OUT/openapi.json.body" > "$OUT/openapi_schema_$r.json"
  say "schema_$r" INTERNAL openapi 200 "extracted"
done
jq -r '.components.schemas | keys[]' "$OUT/openapi.json.body" > "$OUT/openapi_schema_names.txt"
echo PASS2_DONE
