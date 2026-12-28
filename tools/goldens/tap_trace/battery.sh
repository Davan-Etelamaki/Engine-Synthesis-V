#!/usr/bin/env bash
# Equivalence + known-answer battery for tools/tap_trace.v.
# Build first:  v -o /tmp/tap_trace tools/tap_trace.v     (cert build: plain `v`, this is what ships)
#
# Contract context (LE ruling, ratified): goldens are PLAIN-QWEN VANILLA semantics; Mode T
# grades engine-vs-vanilla sanity, NOT the PB-2 numerics axis (that is Mode S + output
# equivalence). The six pinned deviations are reproduced verbatim in DEVIATIONS.md beside
# this script (source: golden5 MANIFEST.md, sha256 9b87f68d181ac317…).
#
# Grades asserted per fixture: exact stdout bytes (paths normalized @WORK@), exact stderr
# bytes, exact exit code (rc5 = loud ABORT, rc1 = FAIL verdict, rc0 = clean).
# ms_ok additionally pins trace.jsonl byte-for-byte (seed line + cos_rows + measurements).
# Anchor-width guard case (mt_width) certifies the join-contract addition: es/golden prefill
# anchor width mismatch dies rc5 instead of slicing garbage.
#
# Environment legs (vacuous-clause doctrine — a check that cannot fire must print SKIP(reason)):
#   BAT_VIEWS=<dir>  real-data re-run dir holding views/{es_lp1_w0,es_lp1_w1,es_lp1_w2,
#                    es_lp3_w0} + matching g1..g4 golden anchors (golden5 drop layout).
#                    Defaults to .scratch/qa/golden5/views relative to repo root.
#                    Pins: expected/real_<es>_<g>.out|.err|.rc — byte reproduction of the
#                    four pre-cert Mode T diagnostic verdicts on the saved pairs.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-/tmp/tap_trace}
views=${BAT_VIEWS:-"$here/../../../.scratch/qa/golden5/views"}
work=$(mktemp -d)
fail=0
norm() { sed "s|$work|@WORK@|g" "$1"; }   # abs-fixture-path normalization for comparison
chk() { # chk <tag> <fixture-dir-es> <fixture-dir-gold> [extra args...]
  local tag="$1" esd="$2" gd="$3"; shift 3
  "$BIN" "$@" "$esd" "$gd" > "$work/$tag.o" 2> "$work/$tag.e"; local rc=$?
  local st=OK
  norm "$work/$tag.o" | cmp -s - "$here/expected/$tag.out" || st="STDOUT-DIFF"
  norm "$work/$tag.e" | cmp -s - "$here/expected/$tag.err" || st="$st STDERR-DIFF"
  [[ "$rc" == "$(cat "$here/expected/$tag.rc")" ]] || st="$st RC(expected $(cat "$here/expected/$tag.rc") got $rc)"
  [[ "$st" != OK ]] && fail=1
  printf '%-18s %-30s rc=%s\n' "$tag" "$st" "$rc"
}
# ---- generate fixtures -------------------------------------------------------
"$here/gen_fixtures.sh" "$work" > "$work/gen.log" 2>&1 || { echo "gen_fixtures FAILED"; cat "$work/gen.log"; exit 1; }

# ---- Mode S (self/symmetric; PB-2 numerics axis) -----------------------------
chk ms_ok       "$work/ms_ok/es"       "$work/ms_ok/gold"
chk ms_viol     "$work/ms_viol/es"     "$work/ms_viol/gold"
cmp -s "$work/ms_ok/es/trace.jsonl" "$here/expected/ms_ok.trace.jsonl" \
  && printf '%-18s %-30s\n' ms_ok.trace "PINNED-BYTES OK" \
  || { printf '%-18s %-30s\n' ms_ok.trace "TRACE-DIFF"; fail=1; }
chk ms_width    "$work/ms_width/es"    "$work/ms_width/gold"
chk ms_missing  "$work/ms_missing/es"  "$work/ms_missing/gold"
chk ms_goldonly "$work/ms_goldonly/es" "$work/ms_goldonly/gold"

# ---- Mode T (--golden; engine-vs-vanilla sanity axis) -------------------------
chk mt_graft    "$work/mt_graft/es"    "$work/mt_graft/gold"    --golden
chk mt_viol_mid "$work/mt_viol_mid/es" "$work/mt_viol_mid/gold" --golden
chk mt_uncov    "$work/mt_uncov/es"    "$work/mt_uncov/gold"    --golden
chk mt_width    "$work/mt_width/es"    "$work/mt_width/gold"    --golden
chk mt_nograft  "$work/mt_nograft/es"  "$work/mt_nograft/gold"  --golden
chk mt_segcount "$work/mt_segcount/es" "$work/mt_segcount/gold" --golden

# ---- real-data legs: byte reproduction of the four saved Mode T diagnostics ---
real_chk() { # real_chk <es-view> <golden-name>
  local es="$1" g="$2" tag
  tag="real_${es}_${g}"
  if [[ ! -d "$views/$es" || ! -d "$views/$g" ]]; then
    printf '%-26s %-30s\n' "$tag" "SKIP(view data absent)"
    return
  fi
  ( cd "$here/../../.." && "$BIN" --golden "$views/$es" "$views/$g" ) > "$work/$tag.o" 2> "$work/$tag.e"
  local rc=$? st=OK
  sed 's|-> .*trace\.jsonl.*|-> @TRACE@|' "$work/$tag.o" | cmp -s - "$here/expected/$tag.out" || st="STDOUT-DIFF"
  cmp -s "$work/$tag.e" "$here/expected/$tag.err" || st="$st STDERR-DIFF"
  [[ "$rc" == "$(cat "$here/expected/$tag.rc")" ]] || st="$st RC(expected $(cat "$here/expected/$tag.rc") got $rc)"
  [[ "$st" != OK ]] && fail=1
  printf '%-26s %-30s rc=%s\n' "$tag" "$st" "$rc"
}
real_chk es_lp1_w0 g1
real_chk es_lp1_w1 g2
real_chk es_lp1_w2 g3
real_chk es_lp3_w0 g4

echo "BATTERY_FAIL=$fail"
[[ $fail -eq 0 ]] || exit 1
[[ ${BAT_KEEP:-0} == 1 ]] || rm -rf "$work"
