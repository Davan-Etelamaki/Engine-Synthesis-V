#!/usr/bin/env bash
# Equivalence battery for tools/receipt_check.v vs .scratch/qa/pb2_kit/pb2_check.jq (reference).
# Build first:  v -prod -o /tmp/receipt_check tools/receipt_check.v
# Parity = identical stdout bytes AND identical exit code. stderr must agree in CLASS
# (SUMMARY FAIL line, or loud-abort rc=5); exact abort wording may differ.
# Documented divergence: exponent-form number literals abort loudly (rc=5) in the V tool;
# jq 1.7 preserves raw text of FIXED-notation literals when interpolating (probed), so the
# V tool passes fixed-notation tokens through verbatim and refuses exponent forms outright.
set -u
here=$(cd "$(dirname "$0")" && pwd)
JQREF=${JQREF:-"$here/../../../.scratch/qa/pb2_kit/pb2_check.jq"}
BIN=${BIN:-/tmp/receipt_check}
work=$(mktemp -d)
fail=0
parity() {
  local f="$1" tag="$2"
  jq -R -n -r -f "$JQREF" < "$f" > "$work/$tag.jq.out" 2> "$work/$tag.jq.err"; jr=$?
  "$BIN" "$f" > "$work/$tag.v.out" 2> "$work/$tag.v.err"; vr=$?
  local st=OK
  cmp -s "$work/$tag.jq.out" "$work/$tag.v.out" || st="STDOUT-DIFF"
  if [[ -s "$work/$tag.jq.err" || -s "$work/$tag.v.err" ]]; then
    if [[ $jr -eq 5 && $vr -eq 5 ]] || { grep -q "SUMMARY FAIL" "$work/$tag.jq.err" && grep -q "SUMMARY FAIL" "$work/$tag.v.err"; }; then :
    else st="$st STDERR-DIFF"; fi
  fi
  [[ $jr -ne $vr ]] && st="$st RC($jr!=$vr)"
  [[ "$st" != OK ]] && fail=1
  printf '%-18s %-24s jq_rc=%s v_rc=%s\n' "$tag" "$st" "$jr" "$vr"
}
die_doc() {
  local f="$1" tag="$2"
  "$BIN" "$f" > "$work/$tag.v.out" 2> "$work/$tag.v.err"; vr=$?
  if [[ $vr -eq 5 ]] && grep -q 'exponent-form number' "$work/$tag.v.err"; then
    printf '%-18s %-24s v_rc=5 (documented)\n' "$tag" 'DIE-AS-DOCUMENTED'
  else
    printf '%-18s %-24s v_rc=%s\n' "$tag" 'DIV-UNEXPECTED' "$vr"; fail=1
  fi
}
for f in sample_pass sample_fail sample_dup e_null e_missing e_int e_preserve e_empty e_blankline e_dupnorm e_notjson; do
  parity "$here/$f.jsonl" "$f"
done
die_doc "$here/e_fmt.jsonl" e_fmt
die_doc "$here/e_exp.jsonl" e_exp
echo "BATTERY_FAIL=$fail"
rm -rf "$work"
[[ $fail -eq 0 ]]
