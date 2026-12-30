#!/usr/bin/env bash
# compare_bench.sh — Pure bash + jq + awk benchmark comparator with statistical gating.
# Enforces A-B-B-A palindromic drift rejection, Tukey fences (central tendency ONLY; raw
# outliers preserved for p99/max), multi-offset Scott-half mValue calibrated to n,
# Welch's t-test, Mann-Whitney U test, TOST equivalence, clocksource/TSC flags, and >=100x
# timer granularity. Pure bash + jq + awk (zero dynamic interpreters).
set -euo pipefail
trap 'echo "[compare:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

THRESHOLD="2.0"
ALPHA="0.05"
MAX_DRIFT_PCT="3.0"
HIGHER_IS_BETTER=0
CLOCKSOURCE_FILE="/sys/devices/system/clocksource/clocksource0/current_clocksource"
CPUINFO_FILE="/proc/cpuinfo"
TIMER_RES_NS=""
STRICT_HOST_CHECKS=0
MODE="compare"
MIN_SAMPLE_NS=""

usage() {
  cat <<'EOF'
Usage:
  compare_bench.sh [options] <baseline.json> <candidate.json>
  compare_bench.sh [options] --check-host [report.json]
  compare_bench.sh [options] --stat-analyze <baseline.json> <candidate.json>
  compare_bench.sh --self-test

Options:
  --threshold PCT           Practical threshold % (default: 2.0)
  --alpha A                 Significance level alpha for Welch t / MWU / TOST (default: 0.05)
  --max-drift-pct PCT       Max allowed A-B-B-A palindromic drift % (default: 3.0)
  --higher-is-better        Treat sample arrays as higher-is-better (default: lower-is-better)
  --clocksource-file PATH   Override current_clocksource path (default: sysfs)
  --cpuinfo-file PATH       Override cpuinfo path (default: /proc/cpuinfo)
  --timer-res-ns NS         Explicit timer resolution in nanoseconds
  --min-sample-ns NS        Explicit minimum sample duration in nanoseconds
  --strict-host-checks      Fail closed if clocksource/cpuinfo/timer_res_ns unavailable
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --threshold) THRESHOLD="$2"; shift 2 ;;
    --alpha) ALPHA="$2"; shift 2 ;;
    --max-drift-pct) MAX_DRIFT_PCT="$2"; shift 2 ;;
    --higher-is-better) HIGHER_IS_BETTER=1; shift ;;
    --clocksource-file) CLOCKSOURCE_FILE="$2"; shift 2 ;;
    --cpuinfo-file) CPUINFO_FILE="$2"; shift 2 ;;
    --timer-res-ns) TIMER_RES_NS="$2"; shift 2 ;;
    --min-sample-ns) MIN_SAMPLE_NS="$2"; shift 2 ;;
    --strict-host-checks) STRICT_HOST_CHECKS=1; shift ;;
    --check-host) MODE="check_host"; shift ;;
    --stat-analyze) MODE="stat_analyze"; shift ;;
    --self-test) MODE="self_test"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done

is_num() {
  [[ "${1:-}" =~ ^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]]
}

check_host_and_timer() {
  local json_path="${1:-}"
  local sample_min_ns="${2:-}"
  local base_json="${3:-}"
  local cs="" flags="" res_ns="" fail=0 jp="" bcs="" bflags="" bres="" awk_rc=0

  for jp in "$json_path" "$base_json"; do
    [[ -n "$jp" && -r "$jp" ]] || continue
    bcs="$(jq -r '.measurement.clocksource // .clocksource // empty' "$jp")"
    bflags="$(jq -r '(.measurement.cpu_flags // .cpu_flags // empty) | if type == "array" then join(" ") else tostring end' "$jp")"
    bres="$(jq -r '.measurement.timer_res_ns // .timer_res_ns // empty' "$jp")"
    if [[ -n "$bcs" && "$bcs" != "tsc" ]]; then
      echo "[host-check:FAIL] ${jp}: clocksource='${bcs}' != 'tsc'" >&2
      fail=1
    fi
    if [[ -n "$bflags" ]]; then
      if ! [[ " ${bflags} " == *" constant_tsc "* ]]; then
        echo "[host-check:FAIL] ${jp}: missing CPU flag constant_tsc" >&2
        fail=1
      fi
      if ! [[ " ${bflags} " == *" nonstop_tsc "* ]]; then
        echo "[host-check:FAIL] ${jp}: missing CPU flag nonstop_tsc" >&2
        fail=1
      fi
    fi
    [[ -z "$cs" && -n "$bcs" ]] && cs="$bcs"
    [[ -z "$flags" && -n "$bflags" ]] && flags="$bflags"
    [[ -z "$TIMER_RES_NS" && -z "$res_ns" && -n "$bres" ]] && res_ns="$bres"
  done
  [[ -n "$TIMER_RES_NS" ]] && res_ns="$TIMER_RES_NS"

  if [[ -z "$cs" && -r "$CLOCKSOURCE_FILE" ]]; then
    cs="$(tr -d '[:space:]' < "$CLOCKSOURCE_FILE")"
  fi
  if [[ -z "$cs" ]]; then
    if (( STRICT_HOST_CHECKS == 1 )); then
      echo "[host-check:FAIL] clocksource unavailable (${CLOCKSOURCE_FILE})" >&2
      fail=1
    fi
  elif [[ "$cs" != "tsc" ]]; then
    echo "[host-check:FAIL] current_clocksource='${cs}' != 'tsc'" >&2
    fail=1
  fi

  if [[ -z "$flags" && -r "$CPUINFO_FILE" ]]; then
    flags="$(awk '/^flags[ \t]*:/ { sub(/^[^:]*:[ \t]*/, ""); print; exit }' "$CPUINFO_FILE")"
  fi
  if [[ -z "$flags" ]]; then
    if (( STRICT_HOST_CHECKS == 1 )); then
      echo "[host-check:FAIL] cpu_flags unavailable (${CPUINFO_FILE})" >&2
      fail=1
    fi
  else
    if ! [[ " ${flags} " == *" constant_tsc "* ]]; then
      echo "[host-check:FAIL] missing CPU flag constant_tsc" >&2
      fail=1
    fi
    if ! [[ " ${flags} " == *" nonstop_tsc "* ]]; then
      echo "[host-check:FAIL] missing CPU flag nonstop_tsc" >&2
      fail=1
    fi
  fi

  if [[ -z "$res_ns" && -r /proc/timer_list ]]; then
    res_ns="$(awk '/resolution:[ \t]*[0-9]+[ \t]*nsecs/ { for (i = 1; i <= NF; i++) if ($i == "resolution:") { v = $(i+1) + 0; if (min == 0 || v < min) min = v } } END { if (min > 0) print min }' /proc/timer_list)"
  fi

  if [[ -n "$sample_min_ns" && -n "$res_ns" ]]; then
    if ! is_num "$sample_min_ns" || ! is_num "$res_ns"; then
      echo "[host-check:FAIL] non-numeric timer check (min_sample_ns=${sample_min_ns}, timer_res_ns=${res_ns})" >&2
      fail=1
    else
      awk_rc=0
      awk -v s="$sample_min_ns" -v r="$res_ns" 'BEGIN { exit !(r > 0 && s >= 100.0 * r) }' || awk_rc=$?
      if (( awk_rc >= 2 )); then
        echo "[host-check:FAIL] awk timer granularity check error (rc=${awk_rc})" >&2
        fail=1
      elif (( awk_rc == 1 )); then
        local ratio=""
        ratio="$(awk -v s="$sample_min_ns" -v r="$res_ns" 'BEGIN { if (r <= 0) print "0"; else printf "%.2f", s / r }')"
        echo "[host-check:FAIL] timer granularity ratio ${ratio}x < 100x (min_sample_ns=${sample_min_ns}, timer_res_ns=${res_ns})" >&2
        fail=1
      fi
    fi
  elif (( STRICT_HOST_CHECKS == 1 )) && [[ -n "$sample_min_ns" && -z "$res_ns" ]]; then
    echo "[host-check:FAIL] timer_res_ns unavailable for >=100x granularity check" >&2
    fail=1
  fi

  (( fail == 0 ))
}

_validate_abba_rows() {
  local rows="$1"
  local max_drift="$2"
  local schema="$3"
  local json_path="$4"
  printf '%s\n' "$rows" | awk -F '\t' -v maxd="$max_drift" -v schema="$schema" -v jp="$json_path" '
    function abs(v) { return (v < 0) ? -v : v }
    function isnum(v) { return v ~ /^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ }
    NF >= 4 {
      q++
      if (!isnum($1) || !isnum($2) || !isnum($3) || !isnum($4)) {
        printf "[abba:FAIL] %s (%s) quartet %d has non-numeric value\n", jp, schema, q > "/dev/stderr"
        bad = 1; next
      }
      a1 = $1 + 0; b1 = $2 + 0; b2 = $3 + 0; a2 = $4 + 0
      if (a1 <= 0 || a2 <= 0 || b1 <= 0 || b2 <= 0) {
        printf "[abba:FAIL] %s (%s) quartet %d has non-positive anchor (a1=%g b1=%g b2=%g a2=%g)\n", jp, schema, q, a1, b1, b2, a2 > "/dev/stderr"
        bad = 1; next
      }
      ma = 0.5 * (a1 + a2)
      mb = 0.5 * (b1 + b2)
      mh = 0.25 * (a1 + b1 + b2 + a2)
      da = 100.0 * abs(a2 - a1) / ma
      db = 100.0 * abs(b2 - b1) / mb
      dh = 100.0 * abs((a2 + b2) - (a1 + b1)) / (2.0 * mh)
      if (da > max_da) max_da = da
      if (db > max_db) max_db = db
      if (dh > max_dh) max_dh = dh
      if (da > maxd + 0 || db > maxd + 0 || dh > maxd + 0) {
        printf "[abba:FAIL] %s (%s) quartet %d drift exceeded %.2f%% (drift_a=%.2f%% drift_b=%.2f%% half_drift=%.2f%%)\n", jp, schema, q, maxd + 0, da, db, dh > "/dev/stderr"
        bad = 1
      }
    }
    END {
      if (q == 0) { printf "[abba:FAIL] %s (%s) zero ABBA quartets parsed\n", jp, schema > "/dev/stderr"; exit 1 }
      if (bad) exit 1
      printf "[abba:PASS] %s quartets=%d max_drift_a=%.2f%% max_drift_b=%.2f%% max_half_drift=%.2f%% (limit=%.2f%%)\n", schema, q, max_da, max_db, max_dh, maxd + 0
    }
  '
}

check_abba_drift() {
  local json_path="$1"
  local max_drift="$2"
  local has_blocks="" has_quartets="" has_ab="" fail=0 rows=""

  has_blocks="$(jq -r 'if has("abba_blocks") and .abba_blocks != null then "1" else "0" end' "$json_path")"
  has_quartets="$(jq -r 'if has("abba_quartets") and .abba_quartets != null then "1" else "0" end' "$json_path")"
  has_ab="$(jq -r 'if (has("abba_a") and .abba_a != null) or (has("abba_b") and .abba_b != null) then "1" else "0" end' "$json_path")"

  if [[ "$has_blocks" == "1" ]]; then
    local bad_pat=""
    bad_pat="$(jq -r '
      if (.abba_blocks | type) != "array" then "not_array"
      elif (.abba_blocks | length) == 0 then "empty"
      elif ((.abba_blocks | length) % 4) != 0 then "len_not_mult_4"
      else
        .abba_blocks as $b |
        ([range(0; ($b | length)) |
          (if ((. % 4) == 0 or (. % 4) == 3) then "A" else "B" end) as $exp |
          if ($b[.].label // "") != $exp then "\(.):\($b[.].label // "?")!=\($exp)" else empty end
        ] | join(","))
      end
    ' "$json_path")"
    if [[ -n "$bad_pat" ]]; then
      echo "[abba:FAIL] non-palindromic ABBA block pattern in ${json_path}: ${bad_pat}" >&2
      fail=1
    else
      rows="$(jq -r '.abba_blocks as $b | range(0; ($b | length); 4) | [$b[.].value, $b[.+1].value, $b[.+2].value, $b[.+3].value] | @tsv' "$json_path")"
      _validate_abba_rows "$rows" "$max_drift" "abba_blocks" "$json_path" || fail=1
    fi
  fi

  if [[ "$has_quartets" == "1" ]]; then
    local bad_q=""
    bad_q="$(jq -r 'if (.abba_quartets | type) != "array" then "not_array" elif (.abba_quartets | length) == 0 then "empty" else "" end' "$json_path")"
    if [[ -n "$bad_q" ]]; then
      echo "[abba:FAIL] invalid abba_quartets in ${json_path}: ${bad_q}" >&2
      fail=1
    else
      rows="$(jq -r '.abba_quartets[] | [.a1, .b1, .b2, .a2] | @tsv' "$json_path")"
      _validate_abba_rows "$rows" "$max_drift" "abba_quartets" "$json_path" || fail=1
    fi
  fi

  if [[ "$has_ab" == "1" ]]; then
    local bad_ab=""
    bad_ab="$(jq -r '
      if (has("abba_a") | not) or (.abba_a | type) != "array" then "abba_a_missing_or_not_array"
      elif (has("abba_b") | not) or (.abba_b | type) != "array" then "abba_b_missing_or_not_array"
      elif (.abba_a | length) == 0 or (.abba_b | length) == 0 then "empty"
      elif (.abba_a | length) != (.abba_b | length) then "len_mismatch"
      elif ((.abba_a | length) % 2) != 0 then "len_odd"
      else "" end
    ' "$json_path")"
    if [[ -n "$bad_ab" ]]; then
      echo "[abba:FAIL] invalid abba_a/abba_b arrays in ${json_path}: ${bad_ab}" >&2
      fail=1
    else
      rows="$(jq -r '.abba_a as $a | .abba_b as $b | range(0; ($a | length); 2) | [$a[.], $b[.], $b[.+1], $a[.+1]] | @tsv' "$json_path")"
      _validate_abba_rows "$rows" "$max_drift" "abba_ab_arrays" "$json_path" || fail=1
    fi
  fi

  (( fail == 0 ))
}

# Pure POSIX mawk-compatible statistical engine for two sample arrays:
# stdin format: "A\t<val>" and "B\t<val>"
run_sample_stats() {
  local label="$1"
  local thr_pct="$2"
  local alpha="$3"
  local higher="$4"

  awk -F '\t' -v label="$label" -v thr="$thr_pct" -v alpha="$alpha" -v higher="$higher" '
    function abs(x) { return (x < 0) ? -x : x }
    function max2(a, b) { return (a > b) ? a : b }
    function min2(a, b) { return (a < b) ? a : b }

    function shell_sort(arr, n,    gap, i, j, tmp) {
      for (gap = int(n / 2); gap > 0; gap = int(gap / 2)) {
        for (i = gap + 1; i <= n; i++) {
          tmp = arr[i]
          j = i
          while (j > gap && arr[j - gap] > tmp) {
            arr[j] = arr[j - gap]
            j -= gap
          }
          arr[j] = tmp
        }
      }
    }

    # Type-7 quantile on 1-indexed sorted array.
    function quantile(arr, n, p,    pos, lo, hi, f) {
      if (n <= 0) return 0
      if (n == 1) return arr[1]
      pos = 1.0 + p * (n - 1)
      lo = int(pos)
      hi = lo + 1
      if (hi > n) return arr[n]
      f = pos - lo
      return arr[lo] + f * (arr[hi] - arr[lo])
    }

    function mean_arr(arr, n,    i, s) {
      s = 0.0
      for (i = 1; i <= n; i++) s += arr[i]
      return (n > 0) ? (s / n) : 0.0
    }

    function var_arr(arr, n, mu,    i, d, s) {
      if (n < 2) return 0.0
      s = 0.0
      for (i = 1; i <= n; i++) { d = arr[i] - mu; s += d * d }
      return s / (n - 1)
    }

    # Lanczos approximation to ln(Gamma(z)) for z > 0.
    function lgamma_pos(z,    x, t, ser, pi) {
      pi = 3.14159265358979323846
      if (z < 0.5) return log(pi / sin(pi * z)) - lgamma_pos(1.0 - z)
      x = z - 1.0
      ser = 0.99999999999980993
      ser += 676.5203681218851 / (x + 1.0)
      ser += -1259.1392167224028 / (x + 2.0)
      ser += 771.32342877765313 / (x + 3.0)
      ser += -176.61502916214059 / (x + 4.0)
      ser += 12.507343278686905 / (x + 5.0)
      ser += -0.13857109526572012 / (x + 6.0)
      ser += 9.9843695780195716e-6 / (x + 7.0)
      ser += 1.5056327351493116e-7 / (x + 8.0)
      t = x + 7.5
      return 0.5 * log(2.0 * pi) + (x + 0.5) * log(t) - t + log(ser)
    }

    # Modified Lentz continued fraction for regularized incomplete beta.
    function betacf(a, b, x,    qab, qap, qam, c, d, h, m, m2, aa, del, fpmin) {
      fpmin = 1.0e-30
      qab = a + b; qap = a + 1.0; qam = a - 1.0
      c = 1.0
      d = 1.0 - qab * x / qap
      if (abs(d) < fpmin) d = fpmin
      d = 1.0 / d
      h = d
      for (m = 1; m <= 200; m++) {
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; if (abs(d) < fpmin) d = fpmin
        c = 1.0 + aa / c; if (abs(c) < fpmin) c = fpmin
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; if (abs(d) < fpmin) d = fpmin
        c = 1.0 + aa / c; if (abs(c) < fpmin) c = fpmin
        d = 1.0 / d; del = d * c; h *= del
        if (abs(del - 1.0) < 3.0e-10) break
      }
      return h
    }

    function betai(a, b, x,    bt) {
      if (x <= 0.0) return 0.0
      if (x >= 1.0) return 1.0
      bt = exp(lgamma_pos(a + b) - lgamma_pos(a) - lgamma_pos(b) + a * log(x) + b * log(1.0 - x))
      if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(a, b, x) / a
      return 1.0 - bt * betacf(b, a, 1.0 - x) / b
    }

    function student_t_two_sided_p(tval, df,    x) {
      if (df <= 0.0) return 1.0
      x = df / (df + tval * tval)
      return betai(0.5 * df, 0.5, x)
    }

    function student_t_upper_p(tval, df,    two) {
      if (df <= 0.0) return 1.0
      two = student_t_two_sided_p(tval, df)
      return (tval >= 0.0) ? (0.5 * two) : (1.0 - 0.5 * two)
    }

    function erfc_pos(x,    t, p, a1, a2, a3, a4, a5) {
      if (x <= 0.0) return 1.0
      p = 0.3275911
      a1 = 0.254829592; a2 = -0.284496736; a3 = 1.421413741; a4 = -1.453152027; a5 = 1.061405429
      t = 1.0 / (1.0 + p * x)
      return (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-x * x)
    }

    # Multi-offset Scott-half mValue calibrated to n (8 shifted origins, valley-merged peaks).
    function mvalue_scott_half(arr, n,    mu, v, s, h, xmin, xmax, min_dx, n_distinct, dx, m_off, k, off, orig, nb, i, bi, bins, nr, rval, j, pk_n, pk_h, pk_pos, p_i, changed, v_min, min_adj, m_vals, sum_pk, max_pk, min_pk_h, m_med, m_max, m_thr) {
      m_thr = (n >= 20) ? 1.65 : (1.65 + 0.5 / sqrt(n > 0 ? n : 1))
      if (n < 4) { mv_med = 1.0; mv_max = 1.0; mv_thr = m_thr; return }
      mu = mean_arr(arr, n)
      v = var_arr(arr, n, mu)
      s = sqrt(v)
      if (s <= 0.0) { mv_med = 1.0; mv_max = 1.0; mv_thr = m_thr; return }
      xmin = arr[1]; xmax = arr[n]
      if (xmax <= xmin) { mv_med = 1.0; mv_max = 1.0; mv_thr = m_thr; return }
      min_dx = 0.0
      n_distinct = 1
      for (i = 2; i <= n; i++) {
        dx = arr[i] - arr[i - 1]
        if (dx > 0.0) {
          n_distinct++
          if (min_dx == 0.0 || dx < min_dx) min_dx = dx
        }
      }
      # Scott normal-reference width halved: h = 0.5 * 3.5 * s * n^(-1/3).
      # Only floor h at 1.5*min_dx when >=3 distinct values form a small relative lattice step
      # (<= 0.02*|mu| and <= 0.5*range), keeping quantized unimodal data gap-free without
      # collapsing widely spaced trimodal/multimodal clusters.
      h = 1.75 * s / exp(log(n) / 3.0)
      if (n_distinct >= 3 && min_dx > 0.0 && min_dx <= 0.02 * abs(mu) && min_dx <= 0.5 * (xmax - xmin) && h < 1.5 * min_dx) {
        h = 1.5 * min_dx
      } else if (n_distinct == 2 && h > 0.45 * (xmax - xmin)) {
        h = 0.45 * (xmax - xmin)
      }
      if ((xmax - xmin) / h > 500.0) h = (xmax - xmin) / 500.0
      m_off = 8
      min_pk_h = (n >= 20) ? 2 : 1
      for (k = 0; k < m_off; k++) {
        off = (k / m_off) * h
        orig = xmin - off
        nb = int((xmax - orig) / h) + 2
        if (nb > 512) nb = 512
        for (i = 0; i <= nb + 1; i++) bins[i] = 0
        for (i = 1; i <= n; i++) {
          bi = int((arr[i] - orig) / h) + 1
          if (bi < 1) bi = 1
          if (bi > nb) bi = nb
          bins[bi]++
        }
        nr = 0
        rval[0] = 0
        for (i = 1; i <= nb; i++) {
          if (nr == 0 || bins[i] != rval[nr]) {
            nr++
            rval[nr] = bins[i]
          }
        }
        rval[nr + 1] = 0
        pk_n = 0
        for (i = 1; i <= nr; i++) {
          if (rval[i] >= min_pk_h && rval[i] > rval[i - 1] && rval[i] > rval[i + 1]) {
            pk_n++
            pk_h[pk_n] = rval[i]
            pk_pos[pk_n] = i
          }
        }
        # Never merge separated peaks with an empty (v_min == 0) valley; merge only non-empty
        # shallow Poisson-noise ripples.
        changed = 1
        while (changed && pk_n >= 2) {
          changed = 0
          for (p_i = 1; p_i < pk_n; p_i++) {
            v_min = rval[pk_pos[p_i]]
            for (j = pk_pos[p_i] + 1; j < pk_pos[p_i + 1]; j++) {
              if (rval[j] < v_min) v_min = rval[j]
            }
            min_adj = min2(pk_h[p_i], pk_h[p_i + 1])
            if (v_min > 0 && (v_min > 0.5 * min_adj || v_min > (min_adj - 2.0 * sqrt(min_adj)))) {
              if (pk_h[p_i + 1] > pk_h[p_i]) {
                pk_h[p_i] = pk_h[p_i + 1]
                pk_pos[p_i] = pk_pos[p_i + 1]
              }
              for (j = p_i + 1; j < pk_n; j++) {
                pk_h[j] = pk_h[j + 1]
                pk_pos[j] = pk_pos[j + 1]
              }
              pk_n--
              changed = 1
              break
            }
          }
        }
        if (pk_n <= 1) {
          m_vals[k + 1] = 1.0
        } else {
          sum_pk = 0.0; max_pk = 0.0
          for (p_i = 1; p_i <= pk_n; p_i++) {
            sum_pk += pk_h[p_i]
            if (pk_h[p_i] > max_pk) max_pk = pk_h[p_i]
          }
          m_vals[k + 1] = (max_pk > 0.0) ? (sum_pk / max_pk) : 1.0
        }
      }
      shell_sort(m_vals, m_off)
      m_med = 0.5 * (m_vals[4] + m_vals[5])
      m_max = m_vals[m_off]
      mv_med = m_med
      mv_max = m_max
      mv_thr = m_thr
    }

    # Mann-Whitney U two-sided p-value with tie correction + continuity correction.
    function mwu_two_sided_p(a, na, b, nb,    N, i, j, k, val, grp, tmpv, tmpg, gap, rsum_b, tie_corr, tcnt, avg_r, mu_u, ub, var_u, z) {
      N = na + nb
      if (na < 1 || nb < 1) return 1.0
      k = 0
      for (i = 1; i <= na; i++) { k++; val[k] = a[i]; grp[k] = 0 }
      for (i = 1; i <= nb; i++) { k++; val[k] = b[i]; grp[k] = 1 }
      for (gap = int(N / 2); gap > 0; gap = int(gap / 2)) {
        for (i = gap + 1; i <= N; i++) {
          tmpv = val[i]; tmpg = grp[i]; j = i
          while (j > gap && val[j - gap] > tmpv) {
            val[j] = val[j - gap]; grp[j] = grp[j - gap]; j -= gap
          }
          val[j] = tmpv; grp[j] = tmpg
        }
      }
      rsum_b = 0.0; tie_corr = 0.0
      i = 1
      while (i <= N) {
        j = i
        while (j < N && val[j + 1] == val[i]) j++
        tcnt = j - i + 1
        avg_r = 0.5 * (i + j)
        for (k = i; k <= j; k++) {
          if (grp[k] == 1) rsum_b += avg_r
        }
        if (tcnt > 1) tie_corr += (tcnt * tcnt * tcnt - tcnt)
        i = j + 1
      }
      ub = rsum_b - nb * (nb + 1.0) / 2.0
      mu_u = na * nb / 2.0
      if (N > 1) var_u = (na * nb / 12.0) * ((N + 1.0) - tie_corr / (N * (N - 1.0)))
      else var_u = 0.0
      if (var_u <= 0.0) return 1.0
      z = abs(ub - mu_u) - 0.5
      if (z < 0.0) z = 0.0
      return erfc_pos((z / sqrt(var_u)) / sqrt(2.0))
    }

    function tukey_central(raw, nr, out,    q1, q3, iqr, lo, hi, i, nc) {
      q1 = quantile(raw, nr, 0.25)
      q3 = quantile(raw, nr, 0.75)
      iqr = q3 - q1
      lo = q1 - 1.5 * iqr
      hi = q3 + 1.5 * iqr
      nc = 0
      for (i = 1; i <= nr; i++) {
        if (raw[i] >= lo && raw[i] <= hi) { nc++; out[nc] = raw[i] }
      }
      if (nc < 2) {
        for (i = 1; i <= nr; i++) out[i] = raw[i]
        return nr
      }
      return nc
    }

    function isnum_s(v) { return v ~ /^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ }

    $1 == "A" {
      if (!isnum_s($2)) { bad_input = 1; bad_tok = $2; next }
      na_raw++; raw_a[na_raw] = $2 + 0.0
    }
    $1 == "B" {
      if (!isnum_s($2)) { bad_input = 1; bad_tok = $2; next }
      nb_raw++; raw_b[nb_raw] = $2 + 0.0
    }

    END {
      if (bad_input) {
        printf "[stats:FAIL] %s non-numeric sample value: %s\n", label, bad_tok > "/dev/stderr"
        exit 1
      }
      if (na_raw < 2 || nb_raw < 2) {
        printf "[stats:FAIL] %s insufficient samples (na=%d nb=%d)\n", label, na_raw, nb_raw > "/dev/stderr"
        exit 1
      }
      shell_sort(raw_a, na_raw)
      shell_sort(raw_b, nb_raw)

      # Raw tail metrics preserve ALL outliers (never Tukey-trimmed).
      raw_a_min = raw_a[1]; raw_b_min = raw_b[1]
      raw_a_p01 = quantile(raw_a, na_raw, 0.01); raw_b_p01 = quantile(raw_b, nb_raw, 0.01)
      raw_a_p50 = quantile(raw_a, na_raw, 0.50); raw_b_p50 = quantile(raw_b, nb_raw, 0.50)
      raw_a_p95 = quantile(raw_a, na_raw, 0.95); raw_b_p95 = quantile(raw_b, nb_raw, 0.95)
      raw_a_p99 = quantile(raw_a, na_raw, 0.99); raw_b_p99 = quantile(raw_b, nb_raw, 0.99)
      raw_a_max = raw_a[na_raw]; raw_b_max = raw_b[nb_raw]

      # Tukey fences apply to central tendency ONLY.
      na_c = tukey_central(raw_a, na_raw, cen_a)
      nb_c = tukey_central(raw_b, nb_raw, cen_b)
      drop_a = na_raw - na_c
      drop_b = nb_raw - nb_c

      mu_a = mean_arr(cen_a, na_c); mu_b = mean_arr(cen_b, nb_c)
      va = var_arr(cen_a, na_c, mu_a); vb = var_arr(cen_b, nb_c, mu_b)
      pct = (mu_a != 0.0) ? ((mu_b - mu_a) / abs(mu_a)) * 100.0 : ((mu_b == 0.0) ? 0.0 : 100.0)
      p01_pct = (raw_a_p01 != 0.0) ? ((raw_b_p01 - raw_a_p01) / abs(raw_a_p01)) * 100.0 : ((raw_b_p01 == 0.0) ? 0.0 : 100.0)
      p99_pct = (raw_a_p99 != 0.0) ? ((raw_b_p99 - raw_a_p99) / abs(raw_a_p99)) * 100.0 : ((raw_b_p99 == 0.0) ? 0.0 : 100.0)
      tail_pct = (higher == 1) ? p01_pct : p99_pct
      tail_lbl = (higher == 1) ? "p01" : "p99"

      # Multi-offset Scott-half mValue calibrated to n.
      mvalue_scott_half(cen_a, na_c); ma_med = mv_med; ma_max = mv_max; ma_thr = mv_thr
      mvalue_scott_half(cen_b, nb_c); mb_med = mv_med; mb_max = mv_max; mb_thr = mv_thr

      # Welch t-test + Welch-Satterthwaite df.
      se2 = (va / na_c) + (vb / nb_c)
      diff = mu_b - mu_a
      delta_eq = (thr / 100.0) * abs(mu_a)
      if (se2 <= 0.0) {
        t_stat = (diff == 0.0) ? 0.0 : ((diff > 0.0) ? 1.0e9 : -1.0e9)
        df = na_c + nb_c - 2.0
        p_welch = (diff == 0.0) ? 1.0 : 0.0
        p_tost = (abs(diff) < delta_eq) ? 0.0 : 1.0
      } else {
        se = sqrt(se2)
        t_stat = diff / se
        denom = ((va / na_c) * (va / na_c)) / (na_c - 1.0) + ((vb / nb_c) * (vb / nb_c)) / (nb_c - 1.0)
        df = (denom > 0.0) ? ((se2 * se2) / denom) : (na_c + nb_c - 2.0)
        if (df < 1.0) df = 1.0
        p_welch = student_t_two_sided_p(t_stat, df)
        t_lo = (diff + delta_eq) / se
        t_hi = (delta_eq - diff) / se
        p_tost = max2(student_t_upper_p(t_lo, df), student_t_upper_p(t_hi, df))
      }

      p_mwu = mwu_two_sided_p(cen_a, na_c, cen_b, nb_c)
      worse = (higher == 1) ? (pct < -thr) : (pct > thr)
      tail_worse = (higher == 1) ? (p01_pct < -thr) : (p99_pct > thr)
      multi_a = (ma_med > ma_thr) ? 1 : 0
      multi_b = (mb_med > mb_thr) ? 1 : 0

      verdict = "PASS"
      reason = ""
      if (multi_a || multi_b) {
        verdict = "FAIL"; reason = "multimodal_scott_half"
      } else if (worse && (p_welch < alpha || p_mwu < alpha)) {
        verdict = "FAIL"; reason = "stat_regression"
      } else if (tail_worse) {
        verdict = "FAIL"; reason = (higher == 1) ? "raw_p01_regression" : "raw_p99_regression"
      } else if (p_tost < alpha) {
        verdict = "EQUIVALENT"; reason = "tost_equiv"
      } else if (worse) {
        verdict = "INCONCLUSIVE"; reason = "above_thr_underpowered"
      }

      printf "| `%s` central | %.4f (n=%d/%d, drop=%d) | %.4f (n=%d/%d, drop=%d) | %+.2f%% | t=%.3f df=%.1f p_w=%.4g p_u=%.4g p_tost=%.4g mA=%.2f/%.2f mB=%.2f/%.2f **%s** |\n",
        label, mu_a, na_c, na_raw, drop_a, mu_b, nb_c, nb_raw, drop_b, pct,
        t_stat, df, p_welch, p_mwu, p_tost, ma_med, ma_thr, mb_med, mb_thr, verdict
      printf "| `%s` raw_tail | min=%.4f p01=%.4f p50=%.4f p95=%.4f p99=%.4f max=%.4f | min=%.4f p01=%.4f p50=%.4f p95=%.4f p99=%.4f max=%.4f | %s:%+.2f%% | outliers_preserved=%d/%d |\n",
        label, raw_a_min, raw_a_p01, raw_a_p50, raw_a_p95, raw_a_p99, raw_a_max,
        raw_b_min, raw_b_p01, raw_b_p50, raw_b_p95, raw_b_p99, raw_b_max, tail_lbl, tail_pct, drop_a, drop_b
      if (verdict == "FAIL") {
        printf "[stats:FAIL] %s reason=%s (delta=%+.2f%% %s_delta=%+.2f%% p_welch=%.4g p_mwu=%.4g p_tost=%.4g mA=%.2f>%.2f:%d mB=%.2f>%.2f:%d)\n",
          label, reason, pct, tail_lbl, tail_pct, p_welch, p_mwu, p_tost, ma_med, ma_thr, multi_a, mb_med, mb_thr, multi_b > "/dev/stderr"
        exit 1
      }
      if (verdict == "EQUIVALENT") {
        printf "[stats:EQUIVALENT] %s p_tost=%.4g < alpha=%.4g\n", label, p_tost, alpha
      }
    }
  '
}

analyze_json_samples() {
  local base_json="$1"
  local cand_json="$2"
  local fail=0 min_ns="${MIN_SAMPLE_NS}"

  local has_wall=""
  has_wall="$(jq -rn --slurpfile b "$base_json" --slurpfile c "$cand_json" '
    if (($b[0].wall_ms_samples | type) == "array" and ($b[0].wall_ms_samples | length) >= 2) and
       (($c[0].wall_ms_samples | type) == "array" and ($c[0].wall_ms_samples | length) >= 2)
    then "1" else "0" end
  ')"
  if [[ "$has_wall" == "1" && -z "$min_ns" ]]; then
    local min_ms=""
    min_ms="$(jq -rn --slurpfile b "$base_json" --slurpfile c "$cand_json" '
      ($b[0].wall_ms_samples + $c[0].wall_ms_samples) | map(select(type == "number")) | if length > 0 then (min | tostring) else "" end
    ')"
    if is_num "$min_ms"; then
      min_ns="$(awk -v m="$min_ms" 'BEGIN { printf "%.0f", (m + 0.0) * 1000000.0 }')"
    fi
  fi

  local ms_keys=""
  ms_keys="$(jq -rn --slurpfile b "$base_json" --slurpfile c "$cand_json" '
    (($b[0].metrics_samples // {}) | keys) as $bk |
    (($c[0].metrics_samples // {}) | keys) as $ck |
    ($bk - ($bk - $ck))[]
  ')"
  if [[ -z "$min_ns" && -n "$ms_keys" ]]; then
    local mk0="" mval="" scale="" cand_ns=""
    while IFS= read -r mk0; do
      [[ -n "$mk0" ]] || continue
      scale=""
      case "$mk0" in
        *_ns) scale="1" ;;
        *_us) scale="1000" ;;
        *_ms) scale="1000000" ;;
      esac
      [[ -n "$scale" ]] || continue
      mval="$(jq -rn --slurpfile b "$base_json" --slurpfile c "$cand_json" --arg k "$mk0" '
        (($b[0].metrics_samples[$k] // []) + ($c[0].metrics_samples[$k] // [])) | map(select(type == "number")) | if length > 0 then (min | tostring) else "" end
      ')"
      if is_num "$mval"; then
        cand_ns="$(awk -v m="$mval" -v s="$scale" 'BEGIN { printf "%.0f", (m + 0.0) * (s + 0.0) }')"
        if [[ -z "$min_ns" ]] || awk -v a="$cand_ns" -v b="$min_ns" 'BEGIN { exit !(a + 0 < b + 0) }'; then
          min_ns="$cand_ns"
        fi
      fi
    done <<< "$ms_keys"
  fi

  if ! check_host_and_timer "$cand_json" "$min_ns" "$base_json"; then
    fail=1
  fi

  if [[ "$has_wall" == "1" ]]; then
    if ! {
      jq -r '.wall_ms_samples[] | "A\t\(.)"' "$base_json"
      jq -r '.wall_ms_samples[] | "B\t\(.)"' "$cand_json"
    } | run_sample_stats "wall_ms_samples" "$THRESHOLD" "$ALPHA" "$HIGHER_IS_BETTER"; then
      fail=1
    fi
  fi

  if [[ -n "$ms_keys" ]]; then
    local mk="" dir_flag=0
    while IFS= read -r mk; do
      [[ -n "$mk" ]] || continue
      dir_flag="$HIGHER_IS_BETTER"
      case "$mk" in
        *_tps|*_pct|*_speedup|*_tokens) dir_flag=1 ;;
        *_ms|*_ns|*_us) dir_flag=0 ;;
      esac
      if ! {
        jq -r --arg k "$mk" '.metrics_samples[$k][] | "A\t\(.)"' "$base_json"
        jq -r --arg k "$mk" '.metrics_samples[$k][] | "B\t\(.)"' "$cand_json"
      } | run_sample_stats "metrics_samples.${mk}" "$THRESHOLD" "$ALPHA" "$dir_flag"; then
        fail=1
      fi
    done <<< "$ms_keys"
  fi

  if ! check_abba_drift "$base_json" "$MAX_DRIFT_PCT"; then
    fail=1
  fi
  if ! check_abba_drift "$cand_json" "$MAX_DRIFT_PCT"; then
    fail=1
  fi
  return "$fail"
}

run_self_test() {
  local tmp="" pass=0 fail=0 out="" rc=0
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/es_cmp_st_XXXXXX")"
  trap 'rm -rf "$tmp"' RETURN

  printf 'tsc\n' > "${tmp}/cs_ok"
  printf 'hpet\n' > "${tmp}/cs_bad"
  printf 'flags : fpu constant_tsc nonstop_tsc avx2\n' > "${tmp}/cpu_ok"
  printf 'flags : fpu constant_tsc avx2\n' > "${tmp}/cpu_bad"

  # 1. Host clocksource / TSC flags / >=100x timer granularity positive + sabotage.
  if bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --timer-res-ns 1000 --min-sample-ns 100000 --strict-host-checks --check-host >/dev/null 2>&1; then
    pass=$((pass + 1)); echo "[PASS] st: host tsc + flags + 100x timer granularity"
  else
    fail=$((fail + 1)); echo "[FAIL] st: valid host check rejected" >&2
  fi
  rc=0; bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_bad" --cpuinfo-file "${tmp}/cpu_ok" --check-host >/dev/null 2>&1 || rc=$?
  if (( rc != 0 )); then pass=$((pass + 1)); echo "[PASS] st: hpet clocksource rejected"; else fail=$((fail + 1)); echo "[FAIL] st: hpet accepted" >&2; fi
  rc=0; bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_bad" --check-host >/dev/null 2>&1 || rc=$?
  if (( rc != 0 )); then pass=$((pass + 1)); echo "[PASS] st: missing nonstop_tsc rejected"; else fail=$((fail + 1)); echo "[FAIL] st: missing nonstop_tsc accepted" >&2; fi
  rc=0; bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --timer-res-ns 1000 --min-sample-ns 99000 --check-host >/dev/null 2>&1 || rc=$?
  if (( rc != 0 )); then pass=$((pass + 1)); echo "[PASS] st: 99x timer granularity rejected"; else fail=$((fail + 1)); echo "[FAIL] st: 99x timer granularity accepted" >&2; fi

  # 2. ABBA palindromic positive + drift sabotage + non-palindromic ABAB sabotage.
  cat > "${tmp}/base_eq.json" <<'EOF'
{"host":"h","arch":"sm_120","metrics":{"d0_long_decode_tps":200.0},"gates":{"all_passed":true},"timer_res_ns":1000,"wall_ms_samples":[10.0,10.1,9.9,10.0,10.05,9.95,10.02,9.98,10.01,9.99,10.03,9.97,10.04,9.96,10.0,10.0,10.01,9.99,10.02,9.98],"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.0},{"label":"B","value":10.05},{"label":"A","value":10.02}]}
EOF
  cat > "${tmp}/cand_eq.json" <<'EOF'
{"host":"h","arch":"sm_120","metrics":{"d0_long_decode_tps":200.2},"gates":{"all_passed":true},"timer_res_ns":1000,"wall_ms_samples":[10.01,10.09,9.91,10.0,10.04,9.96,10.01,9.99,10.02,9.98,10.0,10.0,10.03,9.97,10.01,9.99,10.02,9.98,10.0,10.0],"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.02},{"label":"B","value":10.01},{"label":"A","value":10.03}]}
EOF
  if out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --threshold 2.0 "${tmp}/base_eq.json" "${tmp}/cand_eq.json" 2>&1)"; then
    if grep -q 'EQUIVALENT' <<< "$out" && grep -q 'abba:PASS' <<< "$out"; then
      pass=$((pass + 1)); echo "[PASS] st: TOST equivalence + ABBA PASS"
    else
      fail=$((fail + 1)); echo "[FAIL] st: missing EQUIVALENT/abba:PASS" >&2
    fi
  else
    fail=$((fail + 1)); echo "[FAIL] st: equivalent ABBA rejected: ${out}" >&2
  fi

  cat > "${tmp}/cand_drift.json" <<'EOF'
{"metrics":{"d0_long_decode_tps":200.0},"gates":{"all_passed":true},"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.0},{"label":"B","value":10.6},{"label":"A","value":10.7}]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_drift.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'abba:FAIL' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: ABBA drift rejected"; else fail=$((fail + 1)); echo "[FAIL] st: ABBA drift accepted" >&2; fi

  cat > "${tmp}/cand_abab.json" <<'EOF'
{"metrics":{"d0_long_decode_tps":200.0},"gates":{"all_passed":true},"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.0},{"label":"A","value":10.0},{"label":"B","value":10.0}]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_abab.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'non-palindromic' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: non-palindromic A-B-A-B rejected"; else fail=$((fail + 1)); echo "[FAIL] st: ABAB accepted" >&2; fi

  # 3. Tukey fence preserves raw p99 outlier (central mean ~10.0 passes, raw_p99=50.0 FAILS).
  cat > "${tmp}/cand_tail.json" <<'EOF'
{"metrics":{"d0_long_decode_tps":200.0},"gates":{"all_passed":true},"timer_res_ns":1000,"wall_ms_samples":[10.0,10.01,9.99,10.02,9.98,10.0,10.01,9.99,10.0,10.02,9.98,10.01,9.99,10.0,10.0,10.01,9.99,10.0,10.0,50.0]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --threshold 2.0 --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_tail.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'raw_p99_regression' <<< "$out" && grep -q 'drop=1' <<< "$out" && grep -q 'max=50.0000' <<< "$out"; then
    pass=$((pass + 1)); echo "[PASS] st: Tukey dropped outlier from central only & preserved raw p99/max"
  else
    fail=$((fail + 1)); echo "[FAIL] st: Tukey tail preservation failed (rc=${rc}): ${out}" >&2
  fi

  # 4. Bimodal distribution caught by multi-offset Scott-half mValue.
  cat > "${tmp}/cand_bimodal.json" <<'EOF'
{"metrics":{"d0_long_decode_tps":200.0},"gates":{"all_passed":true},"timer_res_ns":1000,"wall_ms_samples":[10.0,10.02,10.05,9.98,10.01,10.03,9.99,10.04,9.97,10.0,10.01,10.02,15.0,15.02,15.05,14.98,15.01,15.03,14.99,15.04,14.97,15.0,15.01,15.02]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --threshold 2.0 --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_bimodal.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'multimodal_scott_half' <<< "$out"; then
    pass=$((pass + 1)); echo "[PASS] st: bimodal Scott-half mValue rejected"
  else
    fail=$((fail + 1)); echo "[FAIL] st: bimodal Scott-half accepted (rc=${rc}): ${out}" >&2
  fi

  # 5. Clear central regression caught by Welch t + Mann-Whitney U.
  cat > "${tmp}/cand_reg.json" <<'EOF'
{"metrics":{"d0_long_decode_tps":200.0},"gates":{"all_passed":true},"timer_res_ns":1000,"wall_ms_samples":[10.8,10.9,10.7,10.85,10.75,10.82,10.78,10.81,10.79,10.83,10.77,10.84,10.76,10.8,10.8,10.81,10.79,10.82,10.78,10.8]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --threshold 2.0 --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_reg.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'stat_regression' <<< "$out"; then
    pass=$((pass + 1)); echo "[PASS] st: Welch t / Mann-Whitney U regression rejected"
  else
    fail=$((fail + 1)); echo "[FAIL] st: stat regression accepted (rc=${rc}): ${out}" >&2
  fi

  # 6. Negative ABBA anchor, empty abba_a, combined blocks+quartets, non-numeric sample,
  #    quantized unimodal, low-height bimodal, and throughput raw_p01 regression.
  cat > "${tmp}/cand_neg_abba.json" <<'EOF'
{"abba_blocks":[{"label":"A","value":-10.0},{"label":"B","value":10.0},{"label":"B","value":10.0},{"label":"A","value":-10.0}]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_neg_abba.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'non-positive anchor' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: negative ABBA anchor rejected"; else fail=$((fail + 1)); echo "[FAIL] st: negative ABBA anchor accepted: ${out}" >&2; fi

  cat > "${tmp}/cand_empty_ab.json" <<'EOF'
{"abba_a":[],"abba_b":[10.0,10.0]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_empty_ab.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'invalid abba_a/abba_b' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: empty abba_a rejected"; else fail=$((fail + 1)); echo "[FAIL] st: empty abba_a accepted: ${out}" >&2; fi

  cat > "${tmp}/cand_both_abba.json" <<'EOF'
{"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.0},{"label":"B","value":10.01},{"label":"A","value":10.01}],"abba_quartets":[{"a1":10.0,"b1":10.0,"b2":10.9,"a2":10.9}]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_both_abba.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'abba_quartets' <<< "$out" && grep -q 'abba:FAIL' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: combined blocks + drifting quartets rejected"; else fail=$((fail + 1)); echo "[FAIL] st: combined ABBA bypassed: ${out}" >&2; fi

  cat > "${tmp}/cand_bad_num.json" <<'EOF'
{"timer_res_ns":1000,"wall_ms_samples":[10.0,10.0,"bad",10.0,10.0,10.0]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_bad_num.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'non-numeric sample' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: non-numeric sample rejected"; else fail=$((fail + 1)); echo "[FAIL] st: non-numeric sample accepted: ${out}" >&2; fi

  cat > "${tmp}/cand_quant.json" <<'EOF'
{"timer_res_ns":1000,"wall_ms_samples":[10.0,10.01,9.99,10.0,10.0,10.01,9.99,10.0,10.01,9.99,10.0,10.0,10.01,9.99,10.0,10.01,9.99,10.0,10.0,10.01]}
EOF
  if out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_quant.json" 2>&1)"; then
    pass=$((pass + 1)); echo "[PASS] st: quantized unimodal [10,10.01,9.99] accepted"
  else
    fail=$((fail + 1)); echo "[FAIL] st: quantized unimodal falsely rejected: ${out}" >&2
  fi

  cat > "${tmp}/cand_trimodal.json" <<'EOF'
{"timer_res_ns":1000,"wall_ms_samples":[10,10,10,10,10,10,10,15,15,15,15,15,15,20,20,20,20,20,20,20]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_eq.json" "${tmp}/cand_trimodal.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'multimodal_scott_half' <<< "$out"; then
    pass=$((pass + 1)); echo "[PASS] st: trimodal [10x7,15x6,20x7] rejected"
  else
    fail=$((fail + 1)); echo "[FAIL] st: trimodal accepted (rc=${rc}): ${out}" >&2
  fi

  cat > "${tmp}/base_lowbi.json" <<'EOF'
{"timer_res_ns":1000,"wall_ms_samples":[50.0,50.0,50.0,50.0]}
EOF
  cat > "${tmp}/cand_lowbi.json" <<'EOF'
{"timer_res_ns":1000,"wall_ms_samples":[1.0,1.0,100.0,100.0]}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --stat-analyze "${tmp}/base_lowbi.json" "${tmp}/cand_lowbi.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'multimodal_scott_half' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: low-height bimodal [1,1,100,100] rejected"; else fail=$((fail + 1)); echo "[FAIL] st: low-height bimodal accepted: ${out}" >&2; fi

  cat > "${tmp}/base_tps.json" <<'EOF'
{"timer_res_ns":1000,"metrics_samples":{"decode_tps":[200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200]}}
EOF
  cat > "${tmp}/cand_tps_p01.json" <<'EOF'
{"timer_res_ns":1000,"metrics_samples":{"decode_tps":[200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,200,120]}}
EOF
  rc=0; out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --threshold 2.0 --stat-analyze "${tmp}/base_tps.json" "${tmp}/cand_tps_p01.json" 2>&1)" || rc=$?
  if (( rc != 0 )) && grep -q 'raw_p01_regression' <<< "$out"; then pass=$((pass + 1)); echo "[PASS] st: throughput worst-tail raw_p01 regression rejected"; else fail=$((fail + 1)); echo "[FAIL] st: throughput raw_p01 missed: ${out}" >&2; fi

  echo "=== compare_bench.sh self-test: PASS=${pass} FAIL=${fail} ==="
  (( fail == 0 ))
}

case "$MODE" in
  self_test) run_self_test; exit $? ;;
  check_host)
    check_host_and_timer "${1:-}" "$MIN_SAMPLE_NS"
    exit $?
    ;;
  stat_analyze)
    [[ $# -eq 2 ]] || { usage >&2; exit 2; }
    [[ -r "$1" && -r "$2" ]] || { echo "[compare] ERROR: unreadable input" >&2; exit 2; }
    sa_rc=0
    analyze_json_samples "$1" "$2" || sa_rc=$?
    exit "$sa_rc"
    ;;
esac

if [[ $# -ne 2 ]]; then
  usage >&2
  exit 2
fi

BASE_JSON="$1"
CAND_JSON="$2"
[[ -r "$BASE_JSON" ]] || { echo "[compare] ERROR: cannot read $BASE_JSON" >&2; exit 2; }
[[ -r "$CAND_JSON" ]] || { echo "[compare] ERROR: cannot read $CAND_JSON" >&2; exit 2; }

# Metric specs: key|direction (higher=higher-is-better, lower=lower-is-better)|unit
METRIC_SPECS=(
  "boot_ms|lower|ms"
  "kv_pool_tokens|higher|tok"
  "d0_long_decode_tps|higher|tok/s"
  "d0_long_ttft_ms|lower|ms"
  "d0_long_itl_p50_ms|lower|ms"
  "d0_long_itl_p95_ms|lower|ms"
  "prefill_cold_ms|lower|ms"
  "prefill_cold_tps|higher|tok/s"
  "prefill_cold_e2e_ms|lower|ms"
  "prefill_warm_ttft_ms|lower|ms"
  "prefill_cache_speedup|info|x"
  "d2_ev_off_decode_tps|higher|tok/s"
  "d3_ev_off_decode_tps|higher|tok/s"
  "d3_ev_off_accept_pct|higher|%"
  "d3_ev_off_speedup|higher|x"
  "d3_ev_on_decode_tps|higher|tok/s"
  "d3_ev_on_accept_pct|higher|%"
  "d3_ev_on_speedup|higher|x"
  "lane2_agg_tps|higher|tok/s"
  "lane4_agg_tps|higher|tok/s"
  "warm_long_decode_tps|higher|tok/s"
  "warm_long_ttft_ms|lower|ms"
  "warm_long_itl_p50_ms|lower|ms"
  "warm_long_itl_p95_ms|lower|ms"
  "prefill_2k_ms|lower|ms"
  "prefill_2k_tps|higher|tok/s"
)

base_meta="$(jq -r '"\(.host // "?") (\(.arch // "?")) sha=\(.sha12 // "?") ts=\(.timestamp // "?")"' "$BASE_JSON")"
cand_meta="$(jq -r '"\(.host // "?") (\(.arch // "?")) sha=\(.sha12 // "?") ts=\(.timestamp // "?")"' "$CAND_JSON")"

echo "### Benchmark Comparison (regression threshold: ${THRESHOLD}%, alpha: ${ALPHA}, max_drift: ${MAX_DRIFT_PCT}%)"
echo "- **Baseline**: \`${BASE_JSON}\` — ${base_meta}"
echo "- **Candidate**: \`${CAND_JSON}\` — ${cand_meta}"
echo ""
echo "| Metric | Baseline | Candidate | Delta % | Verdict |"
echo "|---|---:|---:|---:|---|"

regressions=0
compared=0

for spec in "${METRIC_SPECS[@]}"; do
  IFS='|' read -r key dir unit <<<"$spec"
  bhas="$(jq -r --arg k "$key" 'if (.metrics | type) == "object" and (.metrics | has($k)) then "1" else "0" end' "$BASE_JSON")"
  chas="$(jq -r --arg k "$key" 'if (.metrics | type) == "object" and (.metrics | has($k)) then "1" else "0" end' "$CAND_JSON")"
  if [[ "$bhas" != "$chas" ]]; then
    echo "[compare] ERROR: metric '${key}' missing in $([[ "$bhas" == "0" ]] && echo "baseline" || echo "candidate")" >&2
    exit 2
  fi
  [[ "$bhas" == "1" ]] || continue
  bval="$(jq -r --arg k "$key" '.metrics[$k] | if type == "number" then tostring else "NON_NUMERIC" end' "$BASE_JSON")"
  cval="$(jq -r --arg k "$key" '.metrics[$k] | if type == "number" then tostring else "NON_NUMERIC" end' "$CAND_JSON")"
  if ! is_num "$bval" || ! is_num "$cval"; then
    echo "[compare] ERROR: non-numeric metric '${key}' (baseline=${bval}, candidate=${cval})" >&2
    exit 2
  fi

  compared=$((compared + 1))
  res="$(awk -v b="$bval" -v c="$cval" -v dir="$dir" -v thr="$THRESHOLD" 'BEGIN {
    if (b == 0) delta = (c == 0) ? 0.0 : 100.0
    else delta = ((c - b) / b) * 100.0
    verdict = "OK"
    if (dir == "info") verdict = "INFO"
    else if (dir == "higher") {
      if (delta < -thr) verdict = "REGRESSION"
      else if (delta > thr) verdict = "IMPROVED"
    } else {
      if (delta > thr) verdict = "REGRESSION"
      else if (delta < -thr) verdict = "IMPROVED"
    }
    printf "%.2f|%s\n", delta, verdict
  }')"
  IFS='|' read -r delta verdict <<<"$res"
  sign=""
  awk_rc=0
  if awk -v d="$delta" 'BEGIN{exit !(d > 0)}'; then
    sign="+"
  else
    awk_rc=$?
    if [[ "${awk_rc}" -ge 2 ]]; then
      echo "ERROR: awk comparison failed rc=${awk_rc} for delta=${delta}" >&2
      exit 1
    fi
  fi
  printf '| `%s` (%s) | %.2f | %.2f | %s%s%% | **%s** |\n' "$key" "$unit" "$bval" "$cval" "$sign" "$delta" "$verdict"
  if [[ "$verdict" == "REGRESSION" ]]; then
    regressions=$((regressions + 1))
  fi
done

# Stage profile diffs (when both reports include metrics.esv_profile_stages)
stage_keys="$(jq -rn --slurpfile b "$BASE_JSON" --slurpfile c "$CAND_JSON" '
  (($b[0].metrics.esv_profile_stages // {}) | keys) as $bk |
  (($c[0].metrics.esv_profile_stages // {}) | keys) as $ck |
  ($bk - ($bk - $ck))[]
')"
if [[ -n "$stage_keys" ]]; then
  echo ""
  echo "#### Stage Profile Diff (ms)"
  echo "| Stage | Baseline | Candidate | Delta % |"
  echo "|---|---:|---:|---:|"
  while IFS= read -r sk; do
    [[ -n "$sk" ]] || continue
    sb="$(jq -r --arg k "$sk" '.metrics.esv_profile_stages[$k] // empty' "$BASE_JSON")"
    sc="$(jq -r --arg k "$sk" '.metrics.esv_profile_stages[$k] // empty' "$CAND_JSON")"
    is_num "$sb" && is_num "$sc" || continue
    sdelta="$(awk -v b="$sb" -v c="$sc" 'BEGIN { if (b == 0) printf "%.2f", (c == 0 ? 0.0 : 100.0); else printf "%.2f", ((c - b) / b) * 100.0 }')"
    ssign=""
    awk_rc=0
    if awk -v d="$sdelta" 'BEGIN{exit !(d > 0)}'; then
      ssign="+"
    else
      awk_rc=$?
      if [[ "${awk_rc}" -ge 2 ]]; then
        echo "ERROR: awk comparison failed rc=${awk_rc} for stage delta=${sdelta}" >&2
        exit 1
      fi
    fi
    printf '| `%s` | %.3f | %.3f | %s%s%% |\n' "$sk" "$sb" "$sc" "$ssign" "$sdelta"
  done <<<"$stage_keys"
fi

echo ""
stat_fail=0
echo "#### Statistical & Measurement Integrity Checks"
if ! analyze_json_samples "$BASE_JSON" "$CAND_JSON"; then
  stat_fail=1
fi
echo ""

# Optional statistical diff via es-proc-bench when both JSON reports provide wall_ms_samples.
PROC_BENCH_BIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/bin/es-proc-bench"
if [[ -x "$PROC_BENCH_BIN" ]] && jq -e '(.wall_ms_samples | type == "array" and length >= 2)' "$BASE_JSON" >/dev/null && jq -e '(.wall_ms_samples | type == "array" and length >= 2)' "$CAND_JSON" >/dev/null; then
  echo "#### es-proc-bench Statistical Diff"
  "$PROC_BENCH_BIN" --stat-diff "$BASE_JSON" "$CAND_JSON" --threshold-pct "$THRESHOLD"
  echo ""
fi
if (( compared == 0 )); then
  echo "**ERROR**: No overlapping numeric metrics found between baseline and candidate." >&2
  exit 2
fi

cand_gates_ok="$(jq -r 'if (.gates | type) == "object" and (.gates.all_passed | type) == "boolean" then (.gates.all_passed | tostring) else "missing_or_non_bool" end' "$CAND_JSON")"
if [[ "$cand_gates_ok" != "true" ]]; then
  echo "**VERDICT: FAIL** (candidate gates.all_passed=${cand_gates_ok} != true; regressions=${regressions} across ${compared} metrics; stat_fail=${stat_fail})"
  exit 1
fi

if (( regressions > 0 || stat_fail != 0 )); then
  echo "**VERDICT: FAIL** (${regressions} regression(s) across ${compared} metrics, stat_fail=${stat_fail}, threshold=${THRESHOLD}%)"
  exit 1
else
  echo "**VERDICT: PASS** (0 regressions across ${compared} metrics, threshold=${THRESHOLD}%)"
  exit 0
fi
