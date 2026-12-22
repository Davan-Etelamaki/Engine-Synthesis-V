#!/usr/bin/env bash
# test_integrity_gate.sh - Enforce Rule 49 anti-weak-test and gate-integrity invariants:
#   1. Zero silent early-return skips (if ![pkg.]is_cuda_enabled() ... return) in *_gpu_test.v / *_gpu_integration_test.v
#   2. Zero "numerical parity" docblocks in *_gpu_test.v without device_to_host readback
#   3. Zero GCOV_EXCL / LCOV_EXCL coverage exclusions in src/ and kernels/
#   4. Zero `git status ... || true` or `awk ... || true` error-swallowing in scripts/gates/*.sh and scripts/check_*.sh
set -euo pipefail

TMP_DIR=""
cleanup() {
  if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
    rm -rf "${TMP_DIR}"
  fi
}
on_err() {
  local rc=$?
  echo "[test_integrity_gate] ERROR rc=${rc} at line ${BASH_LINENO[0]}" >&2
  exit "${rc}"
}
trap on_err ERR
trap cleanup EXIT

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

scan_silent_gpu_skips() {
  local root="$1"
  local src_dir="${root}/src"
  if [[ ! -d "${src_dir}" ]]; then
    return 0
  fi
  local files=()
  local f=""
  while IFS= read -r f; do
    files+=("${f}")
  done < <(find "${src_dir}" -type f \( -name '*_gpu_test.v' -o -name '*_gpu_integration_test.v' \) | sort)
  if [[ ${#files[@]} -eq 0 ]]; then
    return 0
  fi
  awk '
    function check_block(   i) {
      if (in_guard && saw_return) {
        printf "%s:%d: %s\n", guard_file, guard_line, guard_text
      }
      in_guard = 0
      saw_return = 0
      brace_depth = 0
      guard_file = ""
      guard_line = 0
      guard_text = ""
    }
    FNR == 1 {
      check_block()
    }
    {
      line = $0
      if (!in_guard) {
        if (line ~ /^[[:space:]]*if[[:space:]]+!([a-zA-Z_][a-zA-Z0-9_]*\.)?is_cuda_enabled\(\)/) {
          in_guard = 1
          saw_return = 0
          brace_depth = 0
          guard_file = FILENAME
          guard_line = FNR
          guard_text = line
          sub(/^[[:space:]]+/, "", guard_text)
        }
      }
      if (in_guard) {
        opens = gsub(/\{/, "{", line)
        closes = gsub(/\}/, "}", line)
        brace_depth += opens - closes
        if (line ~ /(^|[^a-zA-Z0-9_])return([^a-zA-Z0-9_]|$)/) {
          saw_return = 1
        }
        if (brace_depth <= 0 && (closes > 0 || FNR > guard_line)) {
          check_block()
        }
      }
    }
    END {
      check_block()
    }
  ' "${files[@]}"
}

scan_parity_docblock_no_d2h() {
  local root="$1"
  local src_dir="${root}/src"
  if [[ ! -d "${src_dir}" ]]; then
    return 0
  fi
  local f=""
  local rc=0
  local has_claim=0
  local has_d2h=0
  while IFS= read -r f; do
    has_claim=0
    has_d2h=0
    rc=0
    head -n 10 "${f}" | grep -qiE 'numerical[[:space:]]+parity' || rc=$?
    if [[ ${rc} -eq 0 ]]; then
      has_claim=1
    elif [[ ${rc} -ge 2 ]]; then
      echo "[test_integrity_gate] grep error rc=${rc} on ${f}" >&2
      return 2
    fi
    if [[ ${has_claim} -eq 1 ]]; then
      rc=0
      grep -q 'device_to_host' "${f}" || rc=$?
      if [[ ${rc} -eq 0 ]]; then
        has_d2h=1
      elif [[ ${rc} -ge 2 ]]; then
        echo "[test_integrity_gate] grep error rc=${rc} on ${f}" >&2
        return 2
      fi
      if [[ ${has_d2h} -eq 0 ]]; then
        printf "%s:1: top-10-line docblock claims numerical parity without device_to_host readback\n" "${f}"
      fi
    fi
  done < <(find "${src_dir}" -type f -name '*_gpu_test.v' | sort)
}

scan_coverage_exclusions() {
  local root="$1"
  local dirs=()
  if [[ -d "${root}/src" ]]; then
    dirs+=("${root}/src")
  fi
  if [[ -d "${root}/kernels" ]]; then
    dirs+=("${root}/kernels")
  fi
  if [[ ${#dirs[@]} -eq 0 ]]; then
    return 0
  fi
  local rc=0
  local out=""
  out="$(grep -rnE 'GCOV_EXCL|LCOV_EXCL' "${dirs[@]}")" || rc=$?
  if [[ ${rc} -eq 0 ]]; then
    printf "%s\n" "${out}"
  elif [[ ${rc} -ge 2 ]]; then
    echo "[test_integrity_gate] grep error rc=${rc} scanning coverage exclusions" >&2
    return 2
  fi
}

scan_gate_swallowed_errors() {
  local root="$1"
  local files=()
  local f=""
  if [[ -d "${root}/scripts/gates" ]]; then
    while IFS= read -r f; do
      files+=("${f}")
    done < <(find "${root}/scripts/gates" -maxdepth 1 -type f -name '*.sh' | sort)
  fi
  if [[ -d "${root}/scripts" ]]; then
    while IFS= read -r f; do
      files+=("${f}")
    done < <(find "${root}/scripts" -maxdepth 1 -type f -name 'check_*.sh' | sort)
  fi
  if [[ ${#files[@]} -eq 0 ]]; then
    return 0
  fi
  awk '
    {
      line = $0
      if (line ~ /^[[:space:]]*#/) {
        next
      }
      if (line ~ /git[[:space:]]+status.*\|\|[[:space:]]*true/ || line ~ /(^|[^a-zA-Z0-9_])awk([^a-zA-Z0-9_]|$).*\|[|][[:space:]]*true/) {
        printf "%s:%d: %s\n", FILENAME, FNR, line
      }
    }
  ' "${files[@]}"
}

run_checks() {
  local root="$1"
  local quiet="${2:-0}"
  local failures=0

  local skip_hits=""
  skip_hits="$(scan_silent_gpu_skips "${root}")"
  local skip_count=0
  if [[ -n "${skip_hits}" ]]; then
    skip_count="$(printf "%s\n" "${skip_hits}" | awk 'END{print NR}')"
    failures=$((failures + 1))
  fi

  local d2h_hits=""
  d2h_hits="$(scan_parity_docblock_no_d2h "${root}")"
  local d2h_count=0
  if [[ -n "${d2h_hits}" ]]; then
    d2h_count="$(printf "%s\n" "${d2h_hits}" | awk 'END{print NR}')"
    failures=$((failures + 1))
  fi

  local excl_hits=""
  excl_hits="$(scan_coverage_exclusions "${root}")"
  local excl_count=0
  if [[ -n "${excl_hits}" ]]; then
    excl_count="$(printf "%s\n" "${excl_hits}" | awk 'END{print NR}')"
    failures=$((failures + 1))
  fi

  local swallow_hits=""
  swallow_hits="$(scan_gate_swallowed_errors "${root}")"
  local swallow_count=0
  if [[ -n "${swallow_hits}" ]]; then
    swallow_count="$(printf "%s\n" "${swallow_hits}" | awk 'END{print NR}')"
    failures=$((failures + 1))
  fi

  if [[ "${quiet}" -eq 0 ]]; then
    echo "[test_integrity_gate] root=${root}"
    echo "[test_integrity_gate] CHECK 1 silent_gpu_skips: ${skip_count}"
    if [[ -n "${skip_hits}" ]]; then
      printf "%s\n" "${skip_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    echo "[test_integrity_gate] CHECK 2 parity_docblock_no_d2h: ${d2h_count}"
    if [[ -n "${d2h_hits}" ]]; then
      printf "%s\n" "${d2h_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    echo "[test_integrity_gate] CHECK 3 coverage_exclusions: ${excl_count}"
    if [[ -n "${excl_hits}" ]]; then
      printf "%s\n" "${excl_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    echo "[test_integrity_gate] CHECK 4 gate_swallowed_errors: ${swallow_count}"
    if [[ -n "${swallow_hits}" ]]; then
      printf "%s\n" "${swallow_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    if [[ ${failures} -eq 0 ]]; then
      echo "[test_integrity_gate] VERDICT: GREEN (0 failing checks)"
    else
      echo "[test_integrity_gate] VERDICT: RED (${failures} failing check(s): skips=${skip_count} parity_no_d2h=${d2h_count} excl=${excl_count} swallowed=${swallow_count})"
    fi
  fi

  if [[ ${failures} -ne 0 ]]; then
    return 1
  fi
  return 0
}

expect_empty() {
  local label="$1"
  local out="$2"
  if [[ -n "${out}" ]]; then
    echo "[self-test] FAIL ${label}: expected GREEN (empty), got: ${out}" >&2
    return 1
  fi
  echo "[self-test] PASS ${label}: GREEN"
}

expect_nonempty() {
  local label="$1"
  local out="$2"
  if [[ -z "${out}" ]]; then
    echo "[self-test] FAIL ${label}: expected RED (non-empty), got empty" >&2
    return 1
  fi
  echo "[self-test] PASS ${label}: RED caught ($(printf "%s\n" "${out}" | awk 'END{print NR}') hit(s))"
}

run_self_test() {
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/test_integrity_gate.XXXXXX")"
  local pos="${TMP_DIR}/pos"
  local neg="${TMP_DIR}/neg"
  mkdir -p "${pos}/src/cuda" "${pos}/kernels/cuda" "${pos}/scripts/gates"
  mkdir -p "${neg}/src/cuda" "${neg}/kernels/cuda" "${neg}/scripts/gates"

  cat > "${pos}/src/cuda/ok_gpu_test.v" <<'EOF'
// Test: verifies numerical parity with non-zero inputs and D2H readback.
module cuda

fn test_ok() {
	assert is_cuda_enabled() && device_count() > 0
	device_to_host(mut out, d_out, 4)
}
EOF
  cat > "${pos}/src/cuda/ok_gpu_integration_test.v" <<'EOF'
// Test: integration check failing closed.
module cuda

fn test_int_ok() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
}
EOF
  cat > "${pos}/kernels/cuda/ok.cu" <<'EOF'
int ok_kernel() { return 0; }
EOF
  cat > "${pos}/scripts/gates/ok_gate.sh" <<'EOF'
#!/usr/bin/env bash
rc=0
out="$(git status --porcelain)" || rc=$?
awk '{print $1}' /dev/null
# git status || true in comment must not trigger
EOF
  cat > "${pos}/scripts/check_ok.sh" <<'EOF'
#!/usr/bin/env bash
rc=0
out="$(awk '{print $1}' /dev/null)" || rc=$?
EOF

  expect_empty "pos_check1_silent_gpu_skips" "$(scan_silent_gpu_skips "${pos}")"
  expect_empty "pos_check2_parity_no_d2h" "$(scan_parity_docblock_no_d2h "${pos}")"
  expect_empty "pos_check3_coverage_exclusions" "$(scan_coverage_exclusions "${pos}")"
  expect_empty "pos_check4_gate_swallowed_errors" "$(scan_gate_swallowed_errors "${pos}")"

  cat > "${neg}/src/cuda/bad_skip_gpu_test.v" <<'EOF'
// Test: silent skip sabotage fixture.
module cuda

fn test_skip() {
	if !is_cuda_enabled() || device_count() <= 0 {
		return
	}
}
EOF
  cat > "${neg}/src/cuda/bad_skip_gpu_integration_test.v" <<'EOF'
// Test: qualified silent skip sabotage fixture.
module cuda

fn test_skip_int() {
	if !cuda.is_cuda_enabled() { return }
}
EOF
  cat > "${neg}/src/cuda/bad_parity_gpu_test.v" <<'EOF'
// Test: verifies numerical parity without readback.
module cuda

fn test_fake_parity() {
	assert true
}
EOF
  cat > "${neg}/src/cuda/bad_excl.v" <<'EOF'
// GCOV_EXCL_START
fn hidden() {}
EOF
  cat > "${neg}/kernels/cuda/bad_excl.cu" <<'EOF'
// LCOV_EXCL_LINE
int hidden_cu() { return 0; }
EOF
  local pipe_true="|| true"
  cat > "${neg}/scripts/gates/bad_gate.sh" <<EOF
#!/usr/bin/env bash
st="\$(git status --porcelain ${pipe_true})"
EOF
  cat > "${neg}/scripts/check_bad.sh" <<EOF
#!/usr/bin/env bash
v="\$(awk '{print \$1}' /dev/null ${pipe_true})"
EOF

  local neg1=""
  neg1="$(scan_silent_gpu_skips "${neg}")"
  expect_nonempty "neg_check1_silent_gpu_skips" "${neg1}"
  if [[ "$(printf "%s\n" "${neg1}" | awk 'END{print NR}')" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check1_silent_gpu_skips: expected 2 hits, got:" >&2
    printf "%s\n" "${neg1}" >&2
    return 1
  fi

  local neg2=""
  neg2="$(scan_parity_docblock_no_d2h "${neg}")"
  expect_nonempty "neg_check2_parity_no_d2h" "${neg2}"

  local neg3=""
  neg3="$(scan_coverage_exclusions "${neg}")"
  expect_nonempty "neg_check3_coverage_exclusions" "${neg3}"
  if [[ "$(printf "%s\n" "${neg3}" | awk 'END{print NR}')" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check3_coverage_exclusions: expected 2 hits, got:" >&2
    printf "%s\n" "${neg3}" >&2
    return 1
  fi

  local neg4=""
  neg4="$(scan_gate_swallowed_errors "${neg}")"
  expect_nonempty "neg_check4_gate_swallowed_errors" "${neg4}"
  if [[ "$(printf "%s\n" "${neg4}" | awk 'END{print NR}')" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check4_gate_swallowed_errors: expected 2 hits, got:" >&2
    printf "%s\n" "${neg4}" >&2
    return 1
  fi

  local rc_pos=0
  run_checks "${pos}" 1 || rc_pos=$?
  if [[ ${rc_pos} -ne 0 ]]; then
    echo "[self-test] FAIL full_run_pos: expected rc=0, got rc=${rc_pos}" >&2
    return 1
  fi
  local rc_neg=0
  run_checks "${neg}" 1 || rc_neg=$?
  if [[ ${rc_neg} -eq 0 ]]; then
    echo "[self-test] FAIL full_run_neg: expected non-zero rc, got 0" >&2
    return 1
  fi
  echo "[self-test] VERDICT: GREEN (all positive GREEN and sabotage RED proofs passed)"
}

case "${1:-}" in
  --self-test)
    run_self_test
    ;;
  "")
    gate_rc=0
    run_checks "${REPO_ROOT}" 0 || gate_rc=$?
    exit "${gate_rc}"
    ;;
  *)
    echo "Usage: $0 [--self-test]" >&2
    exit 2
    ;;
esac
