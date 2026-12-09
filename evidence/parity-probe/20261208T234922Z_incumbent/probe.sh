#!/usr/bin/env bash
BASE=${BASE:-http://127.0.0.1:8888}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=/tmp/r5_inc/inc_$STAMP
mkdir -p "$OUT" || exit 1
SUM="$OUT/summary.csv"
echo 'probe,method,path,status,note' > "$SUM"
say(){ printf '%s,%s,%s,%s,"%s"\n' "$1" "$2" "$3" "$4" "$5" >> "$SUM"; }
sl(){ printf '%s\n' "$1" | tr '/' '_'; }
GETX(){ local p=$1 n; n=$(sl "$p"); local sc; sc=$(curl -sS -m 20 -D "$OUT$n.head" -o "$OUT$n.body" -w '%{http_code}' "$BASE$p" 2>"$OUT$n.err"); say "GET$p" GET "$p" "${sc:-ERR}" "$(head -c 120 "$OUT$n.err" 2>/dev/null | tr '\n' ' ')"; }
POSTX(){ local ep=$1 pay=$2 nm=$3 sc; sc=$(curl -sS -m 90 -D "$OUT$nm.head" -o "$OUT$nm.body" -H "Content-Type: application/json" -d "$pay" -w '%{http_code}' "$BASE$ep" 2>"$OUT$nm.err"); say "$nm" POST "$ep" "${sc:-ERR}" "$(head -c 120 "$OUT$nm.err" 2>/dev/null | tr '\n' ' ')"; }
SSEX(){ local ep=$1 pay=$2 nm=$3 rc nfr; curl -sS -N -m 120 -D "$OUT$nm.head" -H "Content-Type: application/json" -d "$pay" "$BASE$ep" 2>"$OUT$nm.err" | perl -MTime::HiRes -ne 'BEGIN{$t=Time::HiRes::time()} printf "[%.3f] %s", Time::HiRes::time()-$t, $_' > "$OUT$nm.sse"; rc=$?; nfr=$(grep -c '^data:' "$OUT$nm.sse" 2>/dev/null); say "$nm" POST "$ep" "stream" "rc=$rc frames=$nfr"; }
OPTIONSX(){ local p=$1 n; n=$(sl "opt$p"); local sc; sc=$(curl -sS -m 20 -X OPTIONS -D "$OUT$n.head" -o "$OUT$n.body" -H 'Origin: http://example.invalid' -H 'Access-Control-Request-Method: POST' -w '%{http_code}' "$BASE$p" 2>/dev/null); say "OPT$p" OPTIONS "$p" "${sc:-ERR}" ""; }
GETX /; GETX /docs; GETX /openapi.json; GETX /health; GETX /v1/models; GETX /metrics; GETX /v1/snapshots; GETX /admin; GETX /v1/embeddings; OPTIONSX /v1/chat/completions
MODEL=$(jq -r '.data[0].id // empty' "$OUT/_v1_models.body" 2>/dev/null)
[ -z "$MODEL" ] && MODEL=$(grep -o '"id":"[^"]*"' "$OUT/_v1_models.body" 2>/dev/null | head -1 | cut -d'"' -f4)
echo "MODEL_USED,$MODEL" >> "$SUM"
POSTX /v1/chat/completions "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: pong\"}],\"max_tokens\":8,\"temperature\":0}" chat_plain
SSEX  /v1/chat/completions "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Count to five.\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":true}" chat_stream
POSTX /v1/chat/completions "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Paris?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"tool_choice\":\"auto\",\"max_tokens\":40,\"temperature\":0}" chat_tools
POSTX /v1/chat/completions "{" chat_badjson
POSTX /v1/chat/completions "{\"model\":\"definitely-not-loaded-xyz\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}" chat_unknownmodel
BIG=$(perl -e 'print "alpha bravo " x 30000')
POSTX /v1/chat/completions "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"$BIG\"}],\"max_tokens\":4}" chat_overlong
POSTX /v1/chat/completions "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"temperature\":-1}" chat_negtemp
CHAT_KNOBS='"temperature":0.5|"top_p":0.9|"top_k":40|"min_p":0.05|"top_a":0.2|"typical_p":0.9|"presence_penalty":0.1|"frequency_penalty":0.1|"repetition_penalty":1.05|"xtc_temperature":0.1|"xtc_top_p":0.9|"xtc_tau":0.1|"logit_bias":{"50256":-100}|"seed":42|"stop":["Hello"]|"length_penalty":1.0|"no_repeat_ngram_size":3|"num_beams":1|"min_tokens":2|"ignore_eos":true|"include_stop_str_in_output":true|"stream_options":{"include_usage":true}|"dry_multiplier":0.8|"dry_allowed_length":2|"dry_penalty_base":1.5|"penalty_last_n":256|"additive_penalties":["frequency_penalty"]'
IFS='|'; for k in $CHAT_KNOBS; do kn=$(printf '%s' "$k" | cut -d'"' -f2); POSTX /v1/chat/completions "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"temperature\":0,$k}" "knob_chat_$kn"; done; unset IFS
POSTX /v1/completions "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":8,\"temperature\":0}" compl_plain
SSEX  /v1/completions "{\"model\":\"$MODEL\",\"prompt\":\"Count to five.\",\"max_tokens\":8,\"temperature\":0,\"stream\":true}" compl_stream
POSTX /v1/completions "{\"model\":\"$MODEL\",\"prompt\":\"say stopmarker STOP now\",\"max_tokens\":16,\"temperature\":0,\"stop\":[\"STOP\"]}" compl_stop
COMPL_KNOBS='"temperature":0.5|"top_p":0.9|"top_k":40|"min_p":0.05|"best_of":2|"echo":true|"frequency_penalty":0.1|"presence_penalty":0.1|"repetition_penalty":1.05|"seed":42|"logit_bias":{"50256":-100}|"length_penalty":1.0|"stop":["zz"]|"suffix":"END"|"raw":true'
IFS='|'; for k in $COMPL_KNOBS; do kn=$(printf '%s' "$k" | cut -d'"' -f2 2>/dev/null || printf '%s' "$k" | cut -d'"' -f2); POSTX /v1/completions "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"max_tokens\":4,\"temperature\":0,$k}" "knob_compl_$kn"; done; unset IFS
POSTX /v1/embeddings "{\"model\":\"$MODEL\",\"input\":\"hello\"}" emb_post
find "$OUT" -type f | sort | xargs sha256sum > "/tmp/r5_inc/manifest_inc_$STAMP.sha256"
tar czf "/tmp/r5_inc/inc_$STAMP.tar.gz" -C /tmp/r5_inc "inc_$STAMP"
echo "CAPTURE_DIR=$OUT"; echo "TAR=/tmp/r5_inc/inc_$STAMP.tar.gz"; echo "SHA256=$(sha256sum "/tmp/r5_inc/inc_$STAMP.tar.gz" | cut -d' ' -f1)"; wc -c "/tmp/r5_inc/inc_$STAMP.tar.gz"
