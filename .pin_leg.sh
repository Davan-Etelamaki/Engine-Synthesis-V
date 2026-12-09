#!/usr/bin/env bash
# OPS pin-leg runner (step 4 of PM3 pin arc). Usage: pin_leg.sh <PIN_TIP>
# Runs inside BA's SM89_HOST_LOCK claim. Zero GPU boots: --plan is CPU-static.
set -u
TIP=${1:?usage: pin_leg.sh PIN_TIP}
CLONE=$HOME/.scratch_ops/ladder_d1e5653
BASE=$HOME/.scratch_ops
OUT=$BASE/pin_${TIP}_results.txt
BUILD_LOG=$BASE/pin_${TIP}_build.log
CHECKC_LOG=$BASE/pin_${TIP}_checkc.log
PINS=$BASE/pin_${TIP}_PINS.txt
MODEL=$HOME/models/exl3/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw

exec > >(tee "$BASE/pin_${TIP}_run.log") 2>&1
echo "== OPS pin leg START utc=$(date -u +%FT%TZ) req_tip=$TIP lock_owner_check:"
cat "$HOME/.scratch_ops/SM89_HOST_LOCK" 2>/dev/null || echo "(lock file not readable/not present)"

df -B1 --output=avail / | tail -1 | xargs echo "DISK_AVAIL_BEFORE:"
cd "$CLONE" || { echo "CLONE MISSING"; exit 9; }

echo "== FETCH+DETACH"
git fetch origin main || { echo "FETCH_FAIL"; exit 10; }
git checkout --detach "$TIP^{commit}" >/dev/null 2>&1 || git checkout --detach "$TIP" >/dev/null 2>&1 || { echo "CHECKOUT_FAIL tip=$TIP"; exit 11; }
HEAD_SHA=$(git rev-parse HEAD)
OBJFMT=$(git rev-parse --show-object-format)
DIRTY=$(git status --porcelain | grep -v '^??' | wc -l)
echo "HEAD=$HEAD_SHA OBJFMT=$OBJFMT TRACKED_DIRTY=$DIRTY"
[ "$OBJFMT" = sha256 ] || { echo "OBJFORMAT_NOT_SHA256"; exit 12; }
[ "$DIRTY" -eq 0 ] || { echo "TRACKED_DIRTY_NONZERO"; exit 13; }

echo "== MAKE BUILD sm_89"
make -j8 build CUDA_ARCH=sm_89 >"$BUILD_LOG" 2>&1
BUILD_RC=$?
echo "BUILD_RC=$BUILD_RC (log: $BUILD_LOG tail:)"; tail -5 "$BUILD_LOG"
[ "$BUILD_RC" -eq 0 ] || { echo "BUILD_FAILED"; exit 14; }

echo "== SIX-TIER --PLAN LADDER (frozen tiers)"
: >"$OUT"
for T in 32768 65536 131072 196608 262144 393216; do
  echo "=== tier $T ===" >>"$OUT"
  timeout 180 ./bin/engine-synthesis --plan --model-dir "$MODEL" --max-batch-size 1 --max-seq-len "$T" >>"$OUT" 2>&1
  echo "RC=$?" >>"$OUT"
done
grep -E '^=== tier|^RC=|fits=' "$OUT"
echo "LADDER_SUMMARY: $(grep -c '^RC=0' "$OUT") / 6 tiers RC=0"

echo "== TEST-V CANONICAL SUITE (second witness)"
TESTV_LOG=$BASE/pin_${TIP}_testv.log
make test-v >"$TESTV_LOG" 2>&1
TESTV_RC=$?
echo "TESTV_RC=$TESTV_RC (tail: pass line)"
grep -E 'FAIL|passed|^OK|SUMMARY|error' "$TESTV_LOG" | tail -8

echo "== CHECK-C HYGIENE"
make -j8 check-c >"$CHECKC_LOG" 2>&1
CHECKC_RC=$?
echo "CHECKC_RC=$CHECKC_RC"

echo "== FRESH PINS"
{
  echo "# PINS @ $HEAD_SHA (UTC $(date -u +%FT%TZ), sm89-host, CUDA_ARCH=sm_89, build_rc=$BUILD_RC checkc_rc=$CHECKC_RC)"
  find ./bin -type f \( -name '*.so' -o -name '*.fatbin' -o -name 'engine-synthesis*' \) | sort | xargs -r sha256sum
  sha256sum "$MODEL"/*.safetensors 2>/dev/null | head -1 || true
  cuobjdump --list-elf-functions ./bin/libes_kernels.so 2>/dev/null | grep -c es_gdn || echo "GDN_FATBIN_SYMBOLS_LIST_NA"
} >"$PINS"
cat "$PINS"

df -B1 --output=avail / | tail -1 | xargs echo "DISK_AVAIL_AFTER:"
du -sb "$CLONE" | cut -f1 | xargs echo "CLONE_BYTES:"
echo "== OPS pin leg DONE utc=$(date -u +%FT%TZ)"
