#!/usr/bin/env bash
# Deterministic fixture generator for the tap_trace battery. Usage: gen_fixtures.sh <outdir>
# No Python. fp16 little-endian rows emitted by perl pack("v*"). Known-answer math (width 4):
#   P = (1,2,1,2)   self-cos = 1
#   S = (2,4,2,4)   cos(P,S) = 1  (scale-invariance probe: exactly representable)
#   F = (1,-2,1,-2) cos(P,F) = (1-4+1-4)/(sqrt(10)*sqrt(10)) = -0.6  (loud sub-bar)
#   Z = (1,0,1,0)   cos(Z,S) = 4/(sqrt(2)*sqrt(40)) ~= 0.632          (mid sub-bar)
# fp16 elems: 1.0=0x3C00 2.0=0x4000 4.0=0x4400 -1.0=0xBC00 -2.0=0xC000 0.0=0x0000
set -eu
out=${1:?outdir}
rm -rf "$out"; mkdir -p "$out"

# per-row emitters (8 bytes each), perl pack v* = uint16 LE = fp16 bit patterns
E_P='0x3c00 0x4000 0x3c00 0x4000'   # (1,2,1,2)
E_S='0x4000 0x4400 0x4000 0x4400'   # (2,4,2,4)
E_F='0x3c00 0xc000 0x3c00 0xc000'   # (1,-2,1,-2)
E_Z='0x3c00 0x0000 0x3c00 0x0000'   # (1,0,1,0)
emit_row() {
  local hex
  case "$1" in P) hex=$E_P;; S) hex=$E_S;; F) hex=$E_F;; Z) hex=$E_Z;; *) echo "bad token $1" >&2; exit 2;; esac
  perl -e 'print pack("v*", map hex, split /\s+/, $ARGV[0])' "$hex"
}

rows() { # <file> <n> [overrides "idx:TOK idx:TOK"]  base pattern P
  local f="$1" n="$2" ovr="${3:-}" i tok pat
  : > "$f"
  for ((i=0;i<n;i++)); do
    tok=P
    case " $ovr " in *" $i:"*) tok=$(sed -E "s/.* $i:([A-Z]).*/\1/" <<<" $ovr ");; esac
    emit_row "$tok" >> "$f"
  done
}

RECEIPT=$'es\tfib\t200\t0.023662\t53\t128\t53\nes\tfib_a0\t200\t0.053574\t229\t1\t229\nes\tfib_x\t000\t300.0\t0\t128\t0'
SEED='{"kind":"leg_meta","loop_passes":1}'

legsupport() { # common non-taps files for a leg dir
  local d="$1"
  printf '%s\n' "$RECEIPT" > "$d/receipt.tsv"
  printf '%s\n' "$SEED" > "$d/trace.seed"
}

# ---------------- Mode S fixtures ----------------
# ms_ok: self-consistent pair; gold drops skipped stage (must not be required);
#        joined rows P,S => cos=1 both; rc0; trace emitted.
mkdir -p "$out/ms_ok/es" "$out/ms_ok/gold"
{ echo stage,step,file,rows,dtype
  echo 'L0:in_norm,7,ea.bin,2,f16'
  echo 'L0:attn_out,7,eb.bin,1,f16'
  echo 'L1:gdn_out,7,ec.bin,1,f16'; } > "$out/ms_ok/es/taps.csv"
{ echo stage,step,file,rows,dtype
  echo 'L0:in_norm,7,ea.bin,2,f16'
  echo 'L0:attn_out,7,eb.bin,1,f16'; } > "$out/ms_ok/gold/taps.csv"
for d in es gold; do
  rows "$out/ms_ok/$d/ea.bin" 2 "1:S"
  rows "$out/ms_ok/$d/eb.bin" 1
  legsupport "$out/ms_ok/$d"
done
rows "$out/ms_ok/es/ec.bin" 1

# ms_viol: gold ea row1 = F => cos -0.6 => rc1 FAIL, trace row null
cp -r "$out/ms_ok" "$out/ms_viol"
rows "$out/ms_viol/gold/ea.bin" 2 "1:F"

# ms_width: gold ea.bin has 3 elems/row (12 B, divisible) => derived width 3 vs 4 => rc5
cp -r "$out/ms_ok" "$out/ms_width"
perl -e 'print pack("v*", map hex, split /\s+/, "0x3c00 0x4000 0x3c00 0x4000 0x3c00 0x4000")' > "$out/ms_width/gold/ea.bin"

# ms_missing: gold file listed in taps.csv absent => ABORT rc5
cp -r "$out/ms_ok" "$out/ms_missing"
rm "$out/ms_missing/gold/eb.bin"

# ms_goldonly: gold has extra GRADABLE stage with no es counterpart => rc5 (moe_out would be skipped)
cp -r "$out/ms_ok" "$out/ms_goldonly"
echo 'L2:attn_out,7,ed.bin,1,f16' >> "$out/ms_goldonly/gold/taps.csv"
rows "$out/ms_goldonly/gold/ed.bin" 1

# ---------------- Mode T fixtures ----------------
# Layout constants the comparator hard-codes: engine prefill rows=256 at window start;
# golden prefill rows=255 at segment start + 1-row graft file at segment_start+1;
# decode pool = other golden files in segment; buckets split at row 171/242 (256-row anchor).
mk_t_base() { # $1 = fixture dir; engine side
  mkdir -p "$1/es" "$1/gold"
  # tool reads step_ranges.tsv from os.dir(leg) = the fixture root, not inside the leg dir
  printf 'es\t10\t14\t1\tx\n' > "$1/step_ranges.tsv"
  { echo stage,step,file,rows,dtype
    echo 'L0:in_norm,10,pf.bin,256,f16'
    echo 'L0:in_norm,11,d1.bin,1,f16'
    echo 'L0:in_norm,12,d2.bin,1,f16'
    echo 'L0:in_norm,13,r.bin,257,f16'; } > "$1/es/taps.csv"
  rows "$1/es/pf.bin" 256
  rows "$1/es/d1.bin" 1
  rows "$1/es/d2.bin" 1 "0:S"
  rows "$1/es/r.bin" 257 "10:F"   # bonus-table row 10 -> report-only viol min -0.6
  legsupport "$1/es"
  { echo stage,step,file,rows,dtype
    echo 'L0:in_norm,1,gpf.bin,255,f16'
    echo 'L0:in_norm,2,gk2.bin,1,f16'
    echo 'L0:in_norm,3,p1.bin,1,f16'
    echo 'L0:in_norm,4,p2.bin,1,f16'; } > "$1/gold/taps.csv"
  rows "$1/gold/gpf.bin" 255
  rows "$1/gold/gk2.bin" 1           # graft = row 255 (P) completes the 256 anchor
  rows "$1/gold/p1.bin" 1            # P joins es d1 (P) -> cos 1
  rows "$1/gold/p2.bin" 1 "0:S"      # S joins es d2 (S) -> cos 1
}

mk_t_base "$out/mt_graft"            # expected: NOTE graft, viol=0, rc0, bonus viol visible
mk_t_base "$out/mt_viol_mid"         # golden anchor row 200 -> F : mid-bucket rc1
rows "$out/mt_viol_mid/gold/gpf.bin" 255 "200:F"
# uncovered: golden pool rows exist, engine has NO same-width candidate rows at all for the tag
mk_t_base "$out/mt_uncov"
grep -v '^L0:in_norm,1[123],' "$out/mt_uncov/es/taps.csv" > "$out/mt_uncov/e.tmp" && mv "$out/mt_uncov/e.tmp" "$out/mt_uncov/es/taps.csv"
# width mismatch: ENGINE prefill bin has 3 elems/row (1536 B) vs golden w=4 -> rc5
mk_t_base "$out/mt_width"
perl -e 'print pack("v*", (("0x3c00","0x4000","0x3c00") x 256))' > "$out/mt_width/es/pf.bin"
# missing graft: 255-row golden prefill with no 1-row companion -> rc5
mk_t_base "$out/mt_nograft"
grep -v '^L0:in_norm,2,' "$out/mt_nograft/gold/taps.csv" > "$out/mt_nograft/g.tmp" && mv "$out/mt_nograft/g.tmp" "$out/mt_nograft/gold/taps.csv"
# segment-count mismatch: second golden anchor -> 2 segments vs 1 graded window -> rc5
mk_t_base "$out/mt_segcount"
echo 'L0:in_norm,20,gpf2.bin,256,f16' >> "$out/mt_segcount/gold/taps.csv"
cp "$out/mt_segcount/es/pf.bin" "$out/mt_segcount/gold/gpf2.bin"

echo "fixtures -> $out"
