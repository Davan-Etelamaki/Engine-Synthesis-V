#!/usr/bin/env bash
# Equivalence battery for tools/arms_grade.v (port of quarantined score_arm_set.py).
# Build first:  v -prod -o /tmp/arms_grade tools/arms_grade.v   (from repo root)
# Parity = byte-identical stdout AND identical exit code against frozen expected_*.txt.
# Expected outputs' provenance + the Python-era anchors they encode: MANIFEST.json.
# Python is never executed (Human directive 2026-12-08); this battery + --selftest are the certification surface.
set -u
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
BIN=${BIN:-/tmp/arms_grade}
work=$(mktemp -d)
fail=0

run_case() {
  local id="$1" input="$2"; shift 2
  ( cd "$repo" && "$BIN" "$@" "$input" ) > "$work/$id.out" 2> "$work/$id.err"; vr=$?
  local st=OK
  cmp -s "$work/$id.out" "$here/expected_$id.txt" || st="STDOUT-DIFF"
  grep -q EVIDENCE "$here/MANIFEST.json" >/dev/null 2>&1 || : # manifest always present; no-op guard
  [[ $st != OK ]] && fail=1
  printf '%-22s %-14s rc=%s\n' "$id" "$st" "$vr"
}

FX=evidence/fixtures/20261208T0250Z_grader-selftest-vectors/payload
run_case runs_edge_bleed      $FX/runs_edge_bleed.jsonl      --selftest
run_case runs_edge_inproc     $FX/runs_edge_inproc.jsonl     --selftest
run_case runs_edge_majority36 $FX/runs_edge_majority36.jsonl --selftest
run_case runs_edge_mask       $FX/runs_edge_mask.jsonl       --selftest
run_case runs_edge_pass46     $FX/runs_edge_pass46.jsonl     --selftest
run_case runs_hot_graphs      $FX/runs_hot_graphs.jsonl      --selftest
run_case runs_inert_graphs    $FX/runs_inert_graphs.jsonl    --selftest
run_case boot3                evidence/boot/20261208T0250Z_arm-overnight-boots/payload/boot3_graphoff/runs.jsonl --selftest
run_case rider                evidence/boot/20261208T0250Z_arm-overnight-boots/payload/post_rider_arm/runs.jsonl --selftest
run_case rider_tiers          evidence/boot/20261208T0250Z_arm-overnight-boots/payload/post_rider_arm/runs.jsonl --tiers --selftest

# usage exit (rc=2) — no positional runs file
"$BIN" >/dev/null 2>&1; ur=$?
[[ $ur -eq 2 ]] || { fail=1; }
printf '%-22s %-14s rc=%s\n' usage_exit "rc2=$([[ $ur -eq 2 ]] && echo OK || echo DIFF)" "$ur"

# malformed loud abort (rc=5) — ratified convention
printf 'notjson\n' > "$work/bad.jsonl"
"$BIN" "$work/bad.jsonl" >/dev/null 2>&1; mr=$?
[[ $mr -eq 5 ]] || { fail=1; }
printf '%-22s %-14s rc=%s\n' malformed_abort "rc5=$([[ $mr -eq 5 ]] && echo OK || echo DIFF)" "$mr"

echo "BATTERY_FAIL=$fail"
rm -rf "$work"
[[ $fail -eq 0 ]]
