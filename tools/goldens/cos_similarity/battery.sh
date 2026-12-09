#!/usr/bin/env bash
# Equivalence/golden battery for tools/cos_similarity.v (R-5 numeric tooling, D rulings thread:bb87bdf7).
# Build first:  v -prod -o /tmp/cos_similarity tools/cos_similarity.v   (from repo root)
# Parity = byte-identical stdout AND identical exit code against frozen expected_*.txt.
# Provenance of the frozen outputs: MANIFEST.json. Python is never executed (Human directive 2026-12-08).
set -u
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
BIN=${BIN:-/tmp/cos_similarity}
work=$(mktemp -d)
fail=0
FX=evidence/fixtures/20261209T0040Z_cos-similarity-vectors/payload

run_case() {
  local id="$1"; shift
  local rc_expect="$1"; shift
  ( cd "$repo" && "$BIN" "$@" ) > "$work/$id.out" 2> "$work/$id.err"; vr=$?
  local st=OK
  cmp -s "$work/$id.out" "$here/expected_$id.txt" || st="STDOUT-DIFF"
  [[ $vr -ne $rc_expect ]] && st="$st RC-DIFF($vr!=$rc_expect)"
  [[ $st != OK ]] && fail=1
  printf '%-16s %-16s rc=%s\n' "$id" "$st" "$vr"
}

run_case selftest      0 --selftest
run_case pair_clean    0 "$FX/clean_ref.f16"  "$FX/clean_cand.f16"  --dim 2
run_case pair_poison   1 "$FX/poison_ref.f16" "$FX/poison_cand.f16" --dim 2
run_case pair_thr      0 "$FX/clean_ref.f16"  "$FX/clean_cand.f16"  --dim 2 --threshold 0.9999
run_case dirpair       1 "$FX/dirpair_ref"    "$FX/dirpair_cand"    --dim 2
run_case json_pass     0 "$FX/embed_ref.json" "$FX/embed_cand.json" --json
run_case json_nan      1 "$FX/embed_ref.json" "$FX/embed_nan.json"  --json
run_case usage         2
run_case missing       2 "$FX/nope_a.f16" "$FX/nope_b.f16" --dim 2

echo "BATTERY_RESULT $([[ $fail -eq 0 ]] && echo PASS || echo FAIL)"
exit $fail
