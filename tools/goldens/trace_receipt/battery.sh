#!/usr/bin/env bash
# Equivalence battery for tools/trace_receipt.v (port of quarantined trace_receipt.py).
# Build first:  v -prod -o /tmp/trace_receipt tools/trace_receipt.v   (from repo root)
# Parity = byte-identical stdout+stderr (merged, as captured) AND identical exit code
# against frozen expected_*.txt. Provenance + Python-era anchors: MANIFEST.json.
# Python is never executed (Human directive 2026-12-08); this battery + the hand-derived
# known-answer arithmetic inside MANIFEST.json are the certification surface.
set -u
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
BIN=${BIN:-/tmp/trace_receipt}
work=$(mktemp -d)
fail=0

run_case() {
  local id="$1"; shift
  ( cd "$repo" && "$BIN" "$@" ) > "$work/$id.merged" 2>&1; vr=$?
  local st=OK
  cmp -s "$work/$id.merged" "$here/expected_$id.txt" || st="OUTPUT-DIFF"
  local erc; erc=$(cat "$here/expected_$id.rc")
  [[ $vr -eq $erc ]] || st="RC-DIFF($vr!=$erc)"
  [[ $st != OK ]] && fail=1
  printf '%-22s %-14s rc=%s\n' "$id" "$st" "$vr"
}

IN=tools/goldens/trace_receipt/inputs

run_case graphlaunch   $IN/f4_graphlaunch_api_sum.csv --tokens 100
run_case basic        $IN/f1_api_sum.csv --tokens 100
run_case eqform       $IN/f1_api_sum.csv --tokens=100
run_case sidecar      $IN/sidecar/f2_api_sum.csv
run_case kern         $IN/f1_api_sum.csv --tokens 100 --kern $IN/f3_kern_sum.csv
run_case err_empty    $IN/empty.csv --tokens 100
run_case err_nocols   $IN/nocols.csv --tokens 100
run_case err_norows   $IN/norows.csv --tokens 100
run_case err_junk     $IN/junk.csv --tokens 100
run_case err_open     $IN/nonexistent.csv --tokens 5
run_case err_notokens $IN/plain.csv
run_case err_tokens0  $IN/f1_api_sum.csv --tokens 0
run_case usage_noargs
run_case usage_badint $IN/f1_api_sum.csv --tokens 12.5
run_case usage_unknown $IN/f1_api_sum.csv --frobnicate
run_case usage_twopos $IN/f1_api_sum.csv $IN/plain.csv

# ---- known-answer arithmetic anchors (hand-derived; see MANIFEST.json "anchors") ----
basic_out=$("$BIN" "$repo/$IN/f1_api_sum.csv" --tokens 100 2>/dev/null) || true
anchor() { grep -qF "$1" <<<"$basic_out" || { echo "ANCHOR-FAIL: $1"; fail=1; }; }
anchor 'launch-family          12.000     50.0'   # 1.2e9 ns /1e6/100tok; 5000/100
anchor 'sync                    4.300      1.0'   # (4e8+3e7)/1e8; 103/100 -> 1.0
anchor 'ALL host-API           18.000     51.6'   # 1.8e9/1e8; 5162/100 -> 51.6
anchor 'VERDICT(advisory): ALL host-API 18.000 ms/token -> LAUNCH/HOST-Dominated side of >=1.5 ms/tok bar'
anchor 'cudaMemcpyAsync'                          # quoted comma-name, regex ident extraction
anchor 'cudaEventSynchronize'                     # cuda-prefix ident before ' ('

# ---- graphlaunch fixture: launch-family exclusion fidelity (QA adversarial pass 2026-12-08) ----
gl_out=$("$BIN" "$repo/$IN/f4_graphlaunch_api_sum.csv" --tokens 100 2>/dev/null) || true
anchor_gl() { grep -qF "$1" <<<"$gl_out" || { echo "ANCHOR-FAIL(gl): $1"; fail=1; }; }
anchor_gl 'launch-family          10.000     40.0'   # cudaGraphLaunch 3e8 ns / 200 calls EXCLUDED (inclusion would read 13.000/42.0)
anchor_gl 'ALL host-API           20.000     43.5'   # cudaGraphLaunch INCLUDED in full sum: 2.0e9 ns /1e8; 4350/100
anchor_gl '15.00%     3.000 ms/tok      2.0 calls/tok  cudaGraphLaunch'   # ranked row present; tie w/ memcpy keeps input order
anchor_gl 'VERDICT(advisory): ALL host-API 20.000 ms/token'

echo "BATTERY_FAIL=$fail"
rm -rf "$work"
[[ $fail -eq 0 ]]
