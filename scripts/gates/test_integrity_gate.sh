#!/usr/bin/env bash
# test_integrity_gate.sh - Enforce Rule 49 anti-weak-test and gate-integrity invariants:
#   1. Zero silent early-return skips (if ![pkg.]is_cuda_enabled() ... return, $if !cuda ? { return }) in *_gpu_test.v / *_gpu_integration_test.v, and zero [SKIP] in tests/cuda/**/*.cu
#   2. Zero "numerical parity" docblocks in *_gpu_test.v without non-comment device_to_host readback
#   3. Zero GCOV_EXCL / LCOV_EXCL coverage exclusions in src/ and kernels/
#   4. Zero `git status ... || true` or `awk ... || true` error-swallowing in scripts/gates/*.sh and scripts/check_*.sh
#   5. Zero hardcoded dimension fallbacks in non-test src/model/qwen4_mtp*.v
#   6. Zero `|| true` directly paired with `[[ -s ... ]]` silent skips in scripts/e2e/checks.sh
#   7. Zero `cfg_scale > 1.0` / `cfg_scale > 1` checks in non-test src/diffusion/*.v (use math.abs(...cfg_scale - 1.0) > 1e-6)
#   8. Every *_gpu_test.v calling commit_tree_verify_state_slot must have fail-closed check + device_to_host readback of base_ssm_state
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
  if [[ -d "${src_dir}" ]]; then
    local files=()
    local f=""
    while IFS= read -r f; do
      files+=("${f}")
    done < <(find "${src_dir}" -type f \( -name '*_gpu_test.v' -o -name '*_gpu_integration_test.v' \) | sort)
    if [[ ${#files[@]} -gt 0 ]]; then
      awk '
        function check_block() {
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
            if (line ~ /^[[:space:]]*if[[:space:]]+!([a-zA-Z_][a-zA-Z0-9_]*\.)?is_cuda_enabled\(\)/ ||
                line ~ /^[[:space:]]*\$if[[:space:]]+!cuda[[:space:]]*\?/) {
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
    fi
  fi

  local cu_dir="${root}/tests/cuda"
  if [[ -d "${cu_dir}" ]]; then
    local cu_files=()
    local cf=""
    while IFS= read -r cf; do
      cu_files+=("${cf}")
    done < <(find "${cu_dir}" -type f -name '*.cu' | sort)
    if [[ ${#cu_files[@]} -gt 0 ]]; then
      awk '
        BEGIN { in_blk = 0 }
        FNR == 1 { in_blk = 0 }
        {
          line = $0
          out = ""
          while (length(line) > 0) {
            if (in_blk) {
              idx = index(line, "*/")
              if (idx == 0) { line = ""; break }
              line = substr(line, idx + 2)
              in_blk = 0
            } else {
              idx_blk = index(line, "/*")
              idx_sl  = index(line, "//")
              if (idx_sl > 0 && (idx_blk == 0 || idx_sl < idx_blk)) {
                out = out substr(line, 1, idx_sl - 1)
                line = ""
                break
              } else if (idx_blk > 0) {
                out = out substr(line, 1, idx_blk - 1)
                line = substr(line, idx_blk + 2)
                in_blk = 1
              } else {
                out = out line
                line = ""
                break
              }
            }
          }
          if (out ~ /\[SKIP\]/) {
            txt = $0
            sub(/^[[:space:]]+/, "", txt)
            printf "%s:%d: %s\n", FILENAME, FNR, txt
          }
        }
      ' "${cu_files[@]}"
    fi
  fi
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
      awk '
        BEGIN { in_blk = 0; found = 0 }
        {
          line = $0
          out = ""
          n = length(line)
          i = 1
          while (i <= n) {
            c = substr(line, i, 1)
            c2 = (i < n) ? substr(line, i, 2) : ""
            if (in_blk) {
              if (c2 == "*/") { in_blk = 0; i += 2; continue }
              i++; continue
            }
            if (c2 == "//") {
              break
            }
            if (c2 == "/*") {
              in_blk = 1; i += 2; continue
            }
            out = out c
            i++
          }
          if (out ~ /device_to_host/) {
            found = 1
            exit 0
          }
        }
        END {
          if (!found) exit 1
        }
      ' "${f}" || rc=$?
      if [[ ${rc} -eq 0 ]]; then
        has_d2h=1
      elif [[ ${rc} -ge 2 ]]; then
        echo "[test_integrity_gate] awk error rc=${rc} on ${f}" >&2
        return 2
      fi
      if [[ ${has_d2h} -eq 0 ]]; then
        printf "%s:1: top-10-line docblock claims numerical parity without non-comment device_to_host readback\n" "${f}"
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

scan_qwen4_mtp_fallback_dims() {
  local root="$1"
  local model_dir="${root}/src/model"
  if [[ ! -d "${model_dir}" ]]; then
    return 0
  fi
  local files=()
  local f=""
  while IFS= read -r f; do
    files+=("${f}")
  done < <(find "${model_dir}" -maxdepth 1 -type f -name 'qwen4_mtp*.v' ! -name '*_test.v' | sort)
  if [[ ${#files[@]} -eq 0 ]]; then
    return 0
  fi
  awk '
    function reset_if() {
      in_le_zero_if = 0
      if_depth = 0
      if_file = ""
      if_line = 0
      if_text = ""
    }
    FNR == 1 {
      reset_if()
    }
    {
      line = $0
      trimmed = line
      sub(/^[[:space:]]+/, "", trimmed)
      if (trimmed ~ /^\/\//) {
        next
      }
      if (line ~ /else[[:space:]]*\{[[:space:]]*[0-9][0-9][0-9][0-9]?[0-9]?[0-9]?[[:space:]]*\}/) {
        printf "%s:%d: %s\n", FILENAME, FNR, trimmed
      }
      if (!in_le_zero_if) {
        if (line ~ /(^|[^a-zA-Z0-9_])if[[:space:]].*<=[[:space:]]*0[[:space:]]*\{/) {
          in_le_zero_if = 1
          if_depth = 0
          if_file = FILENAME
          if_line = FNR
          if_text = trimmed
        }
      }
      if (in_le_zero_if) {
        opens = gsub(/\{/, "{", line)
        closes = gsub(/\}/, "}", line)
        if_depth += opens - closes
        if (line ~ /(:=|=)[[:space:]]*[0-9][0-9][0-9][0-9]?[0-9]?[0-9]?([^0-9.]|$)/) {
          printf "%s:%d: %s\n", FILENAME, FNR, trimmed
        }
        if (if_depth <= 0 && (closes > 0 || FNR > if_line)) {
          reset_if()
        }
      }
    }
  ' "${files[@]}"
}

scan_e2e_silent_file_size_skip() {
  local root="$1"
  local checks_file="${root}/scripts/e2e/checks.sh"
  if [[ ! -f "${checks_file}" ]]; then
    return 0
  fi
  awk '
    {
      line = $0
      trimmed = line
      sub(/^[[:space:]]+/, "", trimmed)
      if (trimmed == "" || trimmed ~ /^#/) {
        next
      }
      if (trimmed ~ /\[\[[[:space:]]+-s[[:space:]]/) {
        if (trimmed ~ /\|\|[[:space:]]*true/ || prev_line ~ /\|\|[[:space:]]*true/) {
          printf "%s:%d: %s\n", FILENAME, FNR, trimmed
        }
      }
      prev_line = trimmed
    }
  ' "${checks_file}"
}

scan_cfg_scale_gt_one_only() {
  local root="$1"
  local diff_dir="${root}/src/diffusion"
  if [[ ! -d "${diff_dir}" ]]; then
    return 0
  fi
  local files=()
  local f=""
  while IFS= read -r f; do
    files+=("${f}")
  done < <(find "${diff_dir}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' | sort)
  if [[ ${#files[@]} -eq 0 ]]; then
    return 0
  fi
  awk '
    {
      line = $0
      trimmed = line
      sub(/^[[:space:]]+/, "", trimmed)
      if (trimmed ~ /^\/\//) {
        next
      }
      if (line ~ /cfg_scale[[:space:]]*>[[:space:]]*(f(32|64)\()?1(\.0+)?\)?([^0-9.]|$)/) {
        printf "%s:%d: %s\n", FILENAME, FNR, trimmed
      }
    }
  ' "${files[@]}"
}

scan_tree_verify_commit_readback() {
  local root="$1"
  local src_dir="${root}/src"
  if [[ ! -d "${src_dir}" ]]; then
    return 0
  fi
  local f=""
  local rc=0
  while IFS= read -r f; do
    rc=0
    grep -q 'commit_tree_verify_state_slot' "${f}" || rc=$?
    if [[ ${rc} -eq 1 ]]; then
      continue
    elif [[ ${rc} -ge 2 ]]; then
      echo "[test_integrity_gate] grep error rc=${rc} on ${f}" >&2
      return 2
    fi
    rc=0
    grep -q 'no GDN commit path available' "${f}" || rc=$?
    if [[ ${rc} -eq 1 ]]; then
      printf "%s:1: calls commit_tree_verify_state_slot without fail-closed 'no GDN commit path available' check\n" "${f}"
    elif [[ ${rc} -ge 2 ]]; then
      echo "[test_integrity_gate] grep error rc=${rc} on ${f}" >&2
      return 2
    fi
    rc=0
    awk '
      /device_to_host/ && /base_ssm_state/ { found = 1; exit }
      END { if (!found) exit 1 }
    ' "${f}" || rc=$?
    if [[ ${rc} -eq 1 ]]; then
      printf "%s:1: calls commit_tree_verify_state_slot without device_to_host readback referencing base_ssm_state\n" "${f}"
    elif [[ ${rc} -ge 2 ]]; then
      echo "[test_integrity_gate] awk error rc=${rc} on ${f}" >&2
      return 2
    fi
  done < <(find "${src_dir}" -type f -name '*_gpu_test.v' | sort)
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

  local mtp_hits=""
  mtp_hits="$(scan_qwen4_mtp_fallback_dims "${root}")"
  local mtp_count=0
  if [[ -n "${mtp_hits}" ]]; then
    mtp_count="$(printf "%s\n" "${mtp_hits}" | awk 'END{print NR}')"
    failures=$((failures + 1))
  fi

  local e2e_skip_hits=""
  e2e_skip_hits="$(scan_e2e_silent_file_size_skip "${root}")"
  local e2e_skip_count=0
  if [[ -n "${e2e_skip_hits}" ]]; then
    e2e_skip_count="$(printf "%s\n" "${e2e_skip_hits}" | awk 'END{print NR}')"
    failures=$((failures + 1))
  fi

  local cfg_hits=""
  cfg_hits="$(scan_cfg_scale_gt_one_only "${root}")"
  local cfg_count=0
  if [[ -n "${cfg_hits}" ]]; then
    cfg_count="$(printf "%s\n" "${cfg_hits}" | awk 'END{print NR}')"
    failures=$((failures + 1))
  fi

  local tree_hits=""
  tree_hits="$(scan_tree_verify_commit_readback "${root}")"
  local tree_count=0
  if [[ -n "${tree_hits}" ]]; then
    tree_count="$(printf "%s\n" "${tree_hits}" | awk 'END{print NR}')"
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
    echo "[test_integrity_gate] CHECK 5 qwen4_mtp_fallback_dims: ${mtp_count}"
    if [[ -n "${mtp_hits}" ]]; then
      printf "%s\n" "${mtp_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    echo "[test_integrity_gate] CHECK 6 e2e_silent_file_size_skip: ${e2e_skip_count}"
    if [[ -n "${e2e_skip_hits}" ]]; then
      printf "%s\n" "${e2e_skip_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    echo "[test_integrity_gate] CHECK 7 cfg_scale_gt_one_only: ${cfg_count}"
    if [[ -n "${cfg_hits}" ]]; then
      printf "%s\n" "${cfg_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    echo "[test_integrity_gate] CHECK 8 tree_verify_commit_readback: ${tree_count}"
    if [[ -n "${tree_hits}" ]]; then
      printf "%s\n" "${tree_hits}" | awk -v pfx="${root}/" '{ sub("^" pfx, "", $0); print "  " $0 }'
    fi
    if [[ ${failures} -eq 0 ]]; then
      echo "[test_integrity_gate] VERDICT: GREEN (0 failing checks)"
    else
      echo "[test_integrity_gate] VERDICT: RED (${failures} failing check(s): skips=${skip_count} parity_no_d2h=${d2h_count} excl=${excl_count} swallowed=${swallow_count} mtp_fallback=${mtp_count} e2e_skip=${e2e_skip_count} cfg_gt_one=${cfg_count} tree_readback=${tree_count})"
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
  mkdir -p "${pos}/src/cuda" "${pos}/src/model" "${pos}/src/diffusion" "${pos}/kernels/cuda" "${pos}/tests/cuda/ops" "${pos}/scripts/gates" "${pos}/scripts/e2e"
  mkdir -p "${neg}/src/cuda" "${neg}/src/model" "${neg}/src/diffusion" "${neg}/kernels/cuda" "${neg}/tests/cuda/ops" "${neg}/scripts/gates" "${neg}/scripts/e2e"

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
	$if !cuda ? {
		assert false, 'cuda required'
	}
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
}
EOF
  cat > "${pos}/tests/cuda/ops/ok_test.cu" <<'EOF'
// [SKIP] only in comment must not trigger
/* [SKIP] block comment must not trigger */
int test_ok_cu() { return 0; }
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
  cat > "${pos}/src/model/qwen4_mtp_ok.v" <<'EOF'
// Valid config-driven dimensions.
module model

fn mtp_ok(cfg_dim int) !int {
	if cfg_dim <= 0 {
		return error('missing cfg_dim')
	}
	return cfg_dim
}
EOF
  cat > "${pos}/scripts/e2e/checks.sh" <<'EOF'
#!/usr/bin/env bash
rc=0
echo ok > /tmp/out || rc=$?
if [[ "$rc" -ne 0 ]]; then
  exit "$rc"
fi
if [[ ! -s /tmp/out ]]; then
  exit 1
fi
EOF
  cat > "${pos}/src/diffusion/dit_ok.v" <<'EOF'
// Valid cfg_scale != 1.0 check.
module diffusion

fn use_cfg_ok(cfg_scale f32) bool {
	return math.abs(f64(cfg_scale) - 1.0) > 1e-6 && cfg_scale > 1.5
}
EOF
  cat > "${pos}/src/model/tree_ok_gpu_test.v" <<'EOF'
// Test: tree verify commit with fail-closed check and D2H readback.
module model

fn test_tree_ok() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut fc := false
	m.commit_tree_verify_state_slot(0, 0, [i32(0), 1]) or {
		fc = err.msg().contains('no GDN commit path available')
	}
	assert fc
	assert cuda.memcpy_sync(h_base.data, m.gdn_bufs.base_ssm_state, ss, cuda.cuda_memcpy_device_to_host) == 0
}
EOF

  expect_empty "pos_check1_silent_gpu_skips" "$(scan_silent_gpu_skips "${pos}")"
  expect_empty "pos_check2_parity_no_d2h" "$(scan_parity_docblock_no_d2h "${pos}")"
  expect_empty "pos_check3_coverage_exclusions" "$(scan_coverage_exclusions "${pos}")"
  expect_empty "pos_check4_gate_swallowed_errors" "$(scan_gate_swallowed_errors "${pos}")"
  expect_empty "pos_check5_qwen4_mtp_fallback_dims" "$(scan_qwen4_mtp_fallback_dims "${pos}")"
  expect_empty "pos_check6_e2e_silent_file_size_skip" "$(scan_e2e_silent_file_size_skip "${pos}")"
  expect_empty "pos_check7_cfg_scale_gt_one_only" "$(scan_cfg_scale_gt_one_only "${pos}")"
  expect_empty "pos_check8_tree_verify_commit_readback" "$(scan_tree_verify_commit_readback "${pos}")"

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
  cat > "${neg}/src/cuda/bad_comptime_skip_gpu_test.v" <<'EOF'
// Test: comptime !cuda silent return sabotage fixture.
module cuda

fn test_comptime_skip() {
	$if !cuda ? {
		return
	}
}
EOF
  cat > "${neg}/tests/cuda/ops/bad_skip.cu" <<'EOF'
#include <cstdio>
int test_bad_cu() {
    std::printf("  [SKIP] unsupported arch\n");
    return 0;
}
EOF
  cat > "${neg}/src/cuda/bad_parity_gpu_test.v" <<'EOF'
// Test: verifies numerical parity without readback.
module cuda

fn test_fake_parity() {
	assert true
}
EOF
  cat > "${neg}/src/cuda/bad_parity_comment_gpu_test.v" <<'EOF'
// Test: verifies numerical parity with comment-only D2H mention.
module cuda

fn test_fake_parity_comment() {
	// device_to_host(mut out, d_out, 4)
	/* device_to_host(mut out, d_out, 4) */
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
  cat > "${neg}/src/model/qwen4_mtp_bad.v" <<'EOF'
// Sabotage fixture for Check 5.
module model

fn mtp_bad(h int, c int) int {
	hidden := if h > 0 { h } else { 2048 }
	mut ctx := c
	if ctx <= 0 {
		ctx := 32768
		return ctx
	}
	return hidden
}
EOF
  cat > "${neg}/scripts/e2e/checks.sh" <<EOF
#!/usr/bin/env bash
jq -Rrj '.text' > "\$out_file" ${pipe_true}
[[ -s "\$out_file" ]]
EOF
  cat > "${neg}/src/diffusion/dit_bad.v" <<'EOF'
// Sabotage fixture for Check 7.
module diffusion

fn use_cfg_bad(cfg_scale f32) bool {
	a := cfg_scale > 1.0
	b := cfg_scale > 1
	return a || b
}
EOF
  cat > "${neg}/src/model/tree_bad_gpu_test.v" <<'EOF'
// Test: sabotage fixture missing fail-closed check and base_ssm_state D2H readback.
module model

fn test_tree_bad() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	m.commit_tree_verify_state_slot(0, 0, [i32(0), 1])!
}
EOF

  local neg1=""
  neg1="$(scan_silent_gpu_skips "${neg}")"
  expect_nonempty "neg_check1_silent_gpu_skips" "${neg1}"
  if [[ "$(printf "%s\n" "${neg1}" | awk 'END{print NR}')" -ne 4 ]]; then
    echo "[self-test] FAIL neg_check1_silent_gpu_skips: expected 4 hits, got:" >&2
    printf "%s\n" "${neg1}" >&2
    return 1
  fi

  local neg2=""
  neg2="$(scan_parity_docblock_no_d2h "${neg}")"
  expect_nonempty "neg_check2_parity_no_d2h" "${neg2}"
  if [[ "$(printf "%s\n" "${neg2}" | awk 'END{print NR}')" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check2_parity_no_d2h: expected 2 hits, got:" >&2
    printf "%s\n" "${neg2}" >&2
    return 1
  fi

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

  local neg5=""
  neg5="$(scan_qwen4_mtp_fallback_dims "${neg}")"
  expect_nonempty "neg_check5_qwen4_mtp_fallback_dims" "${neg5}"
  if [[ "$(printf "%s\n" "${neg5}" | awk 'END{print NR}')" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check5_qwen4_mtp_fallback_dims: expected 2 hits, got:" >&2
    printf "%s\n" "${neg5}" >&2
    return 1
  fi

  local neg6=""
  neg6="$(scan_e2e_silent_file_size_skip "${neg}")"
  expect_nonempty "neg_check6_e2e_silent_file_size_skip" "${neg6}"
  if [[ "$(printf "%s\n" "${neg6}" | awk 'END{print NR}')" -ne 1 ]]; then
    echo "[self-test] FAIL neg_check6_e2e_silent_file_size_skip: expected 1 hit, got:" >&2
    printf "%s\n" "${neg6}" >&2
    return 1
  fi

  local neg7=""
  neg7="$(scan_cfg_scale_gt_one_only "${neg}")"
  expect_nonempty "neg_check7_cfg_scale_gt_one_only" "${neg7}"
  if [[ "$(printf "%s\n" "${neg7}" | awk 'END{print NR}')" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check7_cfg_scale_gt_one_only: expected 2 hits, got:" >&2
    printf "%s\n" "${neg7}" >&2
    return 1
  fi

  local neg8=""
  neg8="$(scan_tree_verify_commit_readback "${neg}")"
  expect_nonempty "neg_check8_tree_verify_commit_readback" "${neg8}"
  if [[ "$(printf "%s\n" "${neg8}" | awk 'END{print NR}')" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check8_tree_verify_commit_readback: expected 2 hits, got:" >&2
    printf "%s\n" "${neg8}" >&2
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
