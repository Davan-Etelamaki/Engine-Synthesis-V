#!/usr/bin/env bash
# test_integrity_gate.sh - Enforce Rule 49 anti-weak-test and gate-integrity invariants:
#   1. Zero silent early-return skips (device/arch/cuda availability guards in V GPU tests, arch/device
#      early returns in tests/cuda/**/*.cu, compile-time `$if cuda ?` test bodies without a fail-closed
#      `$if !cuda ?` guard, and skip/unsupported/exempt output labels in V and CU DA test literals)
#   2. Zero "numerical parity" docblocks in GPU tests without a D2H readback whose destination is
#      asserted, and zero tautological/weak-oracle assertions across all *_test.v files
#   3. Zero GCOV_EXCL / LCOV_EXCL coverage exclusions in src/ and kernels/
#   4. Zero `|| true` error-swallowing of git/grep/rg/xargs/awk pipelines in scripts/**/*.sh
#   5. Zero hardcoded dimension fallbacks in non-test src/model/qwen4_mtp*.v
#   6. Zero `|| true` directly paired with `[[ -s ... ]]` silent skips in scripts/e2e/checks.sh
#   7. Zero `cfg_scale > 1.0` / `cfg_scale > 1` checks in non-test src/diffusion/*.v
#   8. Every *_gpu_test.v calling commit_tree_verify_state_slot must fail closed + read back base_ssm_state
#   9. Zero tautological / diff-only / res.ok-only / execution-code-only test assertions
# Thin bash launcher: all scanning/lexing is implemented in compiled test_integrity_scan*.v parts.
set -euo pipefail

TMP_DIR=""
BIN_DIR=""
SCAN_BIN=""
V_BIN=""

cleanup() {
  if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
    rm -rf "${TMP_DIR}"
  fi
  if [[ -n "${BIN_DIR}" && -d "${BIN_DIR}" ]]; then
    rm -rf "${BIN_DIR}"
  fi
}
on_err() {
  local rc=$?
  echo "[test_integrity_gate] ERROR rc=${rc} at line ${BASH_LINENO[0]}" >&2
  exit "${rc}"
}
trap on_err ERR
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SCAN_PARTS=(
  "${SCRIPT_DIR}/test_integrity_scan.v"
  "${SCRIPT_DIR}/test_integrity_scan_checks.v"
)
source "${SCRIPT_DIR}/../../lib/gate_helpers/test_integrity_gpu_skip_scan.sh"
if [[ -f "${SCRIPT_DIR}/../../lib/gate_helpers/gate_cache.sh" ]]; then
  # shellcheck source=../../lib/gate_helpers/gate_cache.sh
  source "${SCRIPT_DIR}/../../lib/gate_helpers/gate_cache.sh"
fi

ensure_scan_bin() {
  if [[ -n "${SCAN_BIN}" && -x "${SCAN_BIN}" ]]; then
    return 0
  fi
  local part=""
  for part in "${SCAN_PARTS[@]}"; do
    if [[ ! -f "${part}" ]]; then
      echo "[test_integrity_gate] ERROR: missing ${part}" >&2
      return 2
    fi
  done
  local cache_dir="${REPO_ROOT}/build/bin"
  local bin="${cache_dir}/es_test_integrity_scan"
  local lock_file="${REPO_ROOT}/build/.es_test_integrity_scan.lock"
  local need_build=0
  if [[ ! -x "${bin}" ]]; then
    need_build=1
  else
    for part in "${SCAN_PARTS[@]}"; do
      if [[ "${part}" -nt "${bin}" ]]; then
        need_build=1
        break
      fi
    done
  fi
  if [[ "${need_build}" -eq 1 ]]; then
    if [[ -z "${V_BIN}" ]]; then
      if command -v v >/dev/null 2>&1; then
        V_BIN="$(command -v v)"
      elif [[ -x "${HOME}/.local/bin/v" ]]; then
        V_BIN="${HOME}/.local/bin/v"
      else
        echo "[test_integrity_gate] ERROR: V compiler not found" >&2
        return 2
      fi
    fi
    mkdir -p "${cache_dir}"
    (
      flock -x 9
      local still_need=0 p=""
      if [[ ! -x "${bin}" ]]; then
        still_need=1
      else
        for p in "${SCAN_PARTS[@]}"; do
          if [[ "${p}" -nt "${bin}" ]]; then
            still_need=1
            break
          fi
        done
      fi
      if [[ "${still_need}" -eq 1 ]]; then
        local stage_dir=""
        stage_dir="$(mktemp -d "${TMPDIR:-/tmp}/test_integrity_scan.XXXXXX")"
        local tmp_bin="${bin}.tmp.$$"
        for p in "${SCAN_PARTS[@]}"; do
          if ! cp "${p}" "${stage_dir}/${p##*/}"; then
            rm -rf "${stage_dir}"
            echo "[test_integrity_gate] ERROR: failed to stage ${p}" >&2
            exit 2
          fi
        done
        if ! "${V_BIN}" -o "${tmp_bin}" "${stage_dir}" >&2; then
          rm -rf "${stage_dir}" "${tmp_bin}"
          echo "[test_integrity_gate] ERROR: failed to compile test_integrity_scan parts" >&2
          exit 2
        fi
        mv -f "${tmp_bin}" "${bin}"
        rm -rf "${stage_dir}"
      fi
    ) 9>"${lock_file}" || return 2
  fi
  SCAN_BIN="${bin}"
  return 0
}

run_scan_check() {
  local check="$1"
  local root="$2"
  ensure_scan_bin || return 2
  local rc=0
  "${SCAN_BIN}" --root "${root}" --check "${check}" || rc=$?
  return "${rc}"
}

scan_parity_docblock_no_d2h() { run_scan_check parity-docblock-no-d2h "$1"; }
scan_coverage_exclusions() { run_scan_check coverage-exclusions "$1"; }
scan_gate_swallowed_errors() { run_scan_check gate-swallowed-errors "$1"; }
scan_qwen4_mtp_fallback_dims() { run_scan_check qwen4-mtp-fallback-dims "$1"; }
scan_e2e_silent_file_size_skip() { run_scan_check e2e-silent-file-size-skip "$1"; }
scan_cfg_scale_gt_one_only() { run_scan_check cfg-scale-gt-one-only "$1"; }
scan_tree_verify_commit_readback() { run_scan_check tree-verify-commit-readback "$1"; }
scan_weak_oracles() { run_scan_check weak-oracles "$1"; }

count_hits() {
  local out="$1"
  if [[ -z "${out}" ]]; then
    echo 0
    return 0
  fi
  local n=0
  local line=""
  while IFS= read -r line; do
    n=$((n + 1))
  done <<< "${out}"
  echo "${n}"
}

run_checks() {
  local root="$1"
  local quiet="${2:-0}"
  local failures=0

  ensure_scan_bin || return 2
  local all_out=""
  local scan_rc=0
  all_out="$("${SCAN_BIN}" --root "${root}" --all)" || scan_rc=$?
  if [[ ${scan_rc} -ne 0 ]]; then
    return "${scan_rc}"
  fi

  local -a skip_lines=()
  local -a d2h_lines=()
  local -a excl_lines=()
  local -a swallow_lines=()
  local -a mtp_lines=()
  local -a e2e_skip_lines=()
  local -a cfg_lines=()
  local -a tree_lines=()
  local -a weak_lines=()
  local line=""
  while IFS= read -r line; do
    case "${line}" in
      CHECK1:*) skip_lines+=("${line#CHECK1:}") ;;
      CHECK2:*) d2h_lines+=("${line#CHECK2:}") ;;
      CHECK3:*) excl_lines+=("${line#CHECK3:}") ;;
      CHECK4:*) swallow_lines+=("${line#CHECK4:}") ;;
      CHECK5:*) mtp_lines+=("${line#CHECK5:}") ;;
      CHECK6:*) e2e_skip_lines+=("${line#CHECK6:}") ;;
      CHECK7:*) cfg_lines+=("${line#CHECK7:}") ;;
      CHECK8:*) tree_lines+=("${line#CHECK8:}") ;;
      CHECK9:*) weak_lines+=("${line#CHECK9:}") ;;
    esac
  done <<< "${all_out}"

  local skip_count=${#skip_lines[@]}
  local d2h_count=${#d2h_lines[@]}
  local excl_count=${#excl_lines[@]}
  local swallow_count=${#swallow_lines[@]}
  local mtp_count=${#mtp_lines[@]}
  local e2e_skip_count=${#e2e_skip_lines[@]}
  local cfg_count=${#cfg_lines[@]}
  local tree_count=${#tree_lines[@]}
  local weak_count=${#weak_lines[@]}

  if [[ ${skip_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${d2h_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${excl_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${swallow_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${mtp_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${e2e_skip_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${cfg_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${tree_count} -gt 0 ]]; then failures=$((failures + 1)); fi
  if [[ ${weak_count} -gt 0 ]]; then failures=$((failures + 1)); fi

  if [[ "${quiet}" -eq 0 ]]; then
    echo "[test_integrity_gate] root=${root}"
    echo "[test_integrity_gate] CHECK 1 silent_gpu_skips: ${skip_count}"
    if [[ ${skip_count} -gt 0 ]]; then
      local h=""
      for h in "${skip_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 2 parity_docblock_no_d2h: ${d2h_count}"
    if [[ ${d2h_count} -gt 0 ]]; then
      local h=""
      for h in "${d2h_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 3 coverage_exclusions: ${excl_count}"
    if [[ ${excl_count} -gt 0 ]]; then
      local h=""
      for h in "${excl_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 4 gate_swallowed_errors: ${swallow_count}"
    if [[ ${swallow_count} -gt 0 ]]; then
      local h=""
      for h in "${swallow_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 5 qwen4_mtp_fallback_dims: ${mtp_count}"
    if [[ ${mtp_count} -gt 0 ]]; then
      local h=""
      for h in "${mtp_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 6 e2e_silent_file_size_skip: ${e2e_skip_count}"
    if [[ ${e2e_skip_count} -gt 0 ]]; then
      local h=""
      for h in "${e2e_skip_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 7 cfg_scale_gt_one_only: ${cfg_count}"
    if [[ ${cfg_count} -gt 0 ]]; then
      local h=""
      for h in "${cfg_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 8 tree_verify_commit_readback: ${tree_count}"
    if [[ ${tree_count} -gt 0 ]]; then
      local h=""
      for h in "${tree_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    echo "[test_integrity_gate] CHECK 9 weak_oracles: ${weak_count}"
    if [[ ${weak_count} -gt 0 ]]; then
      local h=""
      for h in "${weak_lines[@]}"; do
        printf '  %s\n' "${h#"${root}/"}"
      done
    fi
    if [[ ${failures} -eq 0 ]]; then
      echo "[test_integrity_gate] VERDICT: GREEN (0 failing checks)"
    else
      echo "[test_integrity_gate] VERDICT: RED (${failures} failing check(s): skips=${skip_count} parity_no_d2h=${d2h_count} excl=${excl_count} swallowed=${swallow_count} mtp_fallback=${mtp_count} e2e_skip=${e2e_skip_count} cfg_gt_one=${cfg_count} tree_readback=${tree_count} weak_oracles=${weak_count})"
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
  echo "[self-test] PASS ${label}: RED caught ($(count_hits "${out}") hit(s))"
}

run_self_test() {
  ensure_scan_bin || return 2
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/test_integrity_gate.XXXXXX")"
  local pos="${TMP_DIR}/pos"
  local neg="${TMP_DIR}/neg"
  mkdir -p "${pos}/src/cuda" "${pos}/src/model" "${pos}/src/diffusion" "${pos}/kernels/cuda" "${pos}/tests/cuda/ops" "${pos}/scripts/gates" "${pos}/scripts/e2e" "${pos}/scripts/lib"
  mkdir -p "${neg}/src/cuda" "${neg}/src/model" "${neg}/src/diffusion" "${neg}/kernels/cuda" "${neg}/tests/cuda/ops" "${neg}/scripts/gates" "${neg}/scripts/e2e" "${neg}/scripts/lib"

  cat > "${pos}/src/cuda/ok_gpu_test.v" <<'EOF'
// Test: verifies numerical parity with non-zero inputs and asserted D2H readback.
module cuda

fn test_ok() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut h_out := []f32{len: 4}
	cuda.device_to_host(mut h_out, d_out, 4)
	assert h_out[0] == f32(1.5) && h_out[1] == f32(-2.0)
}
EOF
  cat > "${pos}/src/cuda/ok_gpu_integration_test.v" <<'EOF'
// Test: integration check failing closed.
module cuda

fn test_int_ok() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'cuda required'
	}
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
}

fn test_fail_closed_guard() {
	if !cuda.is_cuda_enabled() {
		panic('CUDA GPU required for *_gpu_test.v')
	}
	if cuda.device_count() == 0 {
		panic('no CUDA device')
	}
}
EOF
  cat > "${pos}/tests/cuda/ops/ok_test.cu" <<'EOF'
// [SKIP] only in comment must not trigger
/* [SKIP] block comment must not trigger */
// [UNSUPPORTED_ARCH] only in comment must not trigger
// SKIP: only in comment must not trigger
/* printf("[SKIPPED] comment-only marker"); UNSUPPORTED: comment */
int test_ok_cu() {
    int major = 12;
    if (major >= 12) {
        std::printf("  PASS graph_pdl_flush: default 3-edge flushes=1 (PDL skipped on sm_%d), output=20.0 exact\n", 120);
        return 0;
    } else {
        int x = 5;
        return x == 5 ? 0 : 1;
    }
}
EOF
  cat > "${pos}/kernels/cuda/ok.cu" <<'EOF'
int ok_kernel() { return 0; }
EOF
  cat > "${pos}/scripts/gates/ok_gate.sh" <<'EOF'
#!/usr/bin/env bash
rc=0
out="$(git status --porcelain)" || rc=$?
if [[ "${rc}" -ge 2 ]]; then exit "${rc}"; fi
out2="$(git -C . status --porcelain)" || rc=$?
if [[ "${rc}" -ge 2 ]]; then exit "${rc}"; fi
awk '{print $1}' /dev/null
# git status || true in comment must not trigger
EOF
  cat > "${pos}/scripts/check_ok.sh" <<'EOF'
#!/usr/bin/env bash
rc=0
out="$(awk '{print $1}' /dev/null)" || rc=$?
if [[ "${rc}" -ge 2 ]]; then exit "${rc}"; fi
EOF
  cat > "${pos}/scripts/lib/ok_lib.sh" <<'EOF'
#!/usr/bin/env bash
rc=0
out="$(rg -n foo .)" || rc=$?
if [[ "${rc}" -ge 2 ]]; then exit "${rc}"; fi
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
  cat > "${pos}/src/model/strong_oracle_test.v" <<'EOF'
// Valid bounded oracle test.
module model

fn test_strong(cfg_dim int) {
	assert cfg_dim > 0 && cfg_dim <= 4096
	assert cfg_dim == 128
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
  expect_empty "pos_check9_weak_oracles" "$(scan_weak_oracles "${pos}")"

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
  cat > "${neg}/src/cuda/bad_cuda_compile_body_gpu_test.v" <<'EOF'
// Test: `$if cuda ?` body silently omitted without -d cuda, no fail-closed guard.
module cuda

fn test_cuda_compile_body() {
	$if cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	}
}
EOF
  cat > "${neg}/src/cuda/bad_cuda_compile_else_gpu_test.v" <<'EOF'
// Test: `$if cuda ? ... else` fail-open fallback.
module cuda

fn test_cuda_compile_else() {
	$if cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	} else {
		println('skipped')
	}
}
EOF
  cat > "${neg}/src/cuda/bad_paren_skip_gpu_test.v" <<'EOF'
// Test: parenthesized fail-open GPU skip sabotage fixture.
module cuda

fn test_paren_skip() {
	if (!cuda.is_cuda_enabled()) {
		return
	}
}
EOF
  cat > "${neg}/src/cuda/bad_eq_false_skip_gpu_test.v" <<'EOF'
// Test: equality-form fail-open GPU skip sabotage fixture.
module cuda

fn test_eq_false_skip() {
	if cuda.is_cuda_enabled() == false { return }
}
EOF
  cat > "${neg}/src/cuda/bad_count_skip_gpu_test.v" <<'EOF'
// Test: device-count fail-open GPU skip sabotage fixture.
module cuda

fn test_count_skip() {
	if cuda.device_count() <= 0 {
		return
	}
}
EOF
  cat > "${neg}/src/cuda/bad_bare_assert_skip_gpu_test.v" <<'EOF'
// Test: bare assert is not a fail-closed cuda guard.
module cuda

fn test_bare_assert_skip() {
	if !cuda.is_cuda_enabled() {
		assert true
		return
	}
}
EOF
  cat > "${neg}/src/cuda/bad_v_skip_label_gpu_test.v" <<'EOF'
// Test: V test emits a skip label instead of failing closed.
module cuda

fn test_skip_label() {
	println('  [SKIP] no gpu context')
	println('SKIP: unsupported compute capability')
	println('  [ARCH_GATED_EXEMPT] sm_89')
}
EOF
  cat > "${neg}/tests/cuda/ops/bad_skip.cu" <<'EOF'
#include <cstdio>
int test_bad_cu() {
    std::printf("  [SKIP] unsupported arch\n");
    return 0;
}
EOF
  cat > "${neg}/tests/cuda/ops/bad_unsupported_arch.cu" <<'EOF'
#include <cstdio>
int test_bad_arch_cu() {
    std::printf("  [UNSUPPORTED_ARCH] sm_120 required\n");
    return 0;
}
EOF
  cat > "${neg}/tests/cuda/ops/bad_skip_labels.cu" <<'EOF'
#include <cstdio>
int test_bad_labels_cu() {
    std::printf("  [SKIPPED] no gpu context\n");
    std::printf("  SKIP: unsupported compute capability\n");
    std::printf("  [NOT_APPLICABLE] fp8 path\n");
    std::printf("  UNSUPPORTED: sm_120 only\n");
    return 0;
}
EOF
  cat > "${neg}/tests/cuda/ops/bad_arch_early_return.cu" <<'EOF'
#include <cstdio>
int test_arch_early_return() {
    int major = 0;
    if (major < 12) {
        std::printf("  [ARCH_GATED_EXEMPT] requires sm_120\n");
        return 0;
    }
    return 0;
}
EOF
  cat > "${neg}/tests/cuda/ops/bad_arch_return_no_label.cu" <<'EOF'
int test_arch_return_no_label() {
    int cc_major = 0;
    if (cc_major < 9) {
        return 0;
    }
    return 1;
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
  cat > "${neg}/src/cuda/bad_parity_string_gpu_test.v" <<'EOF'
// Test: verifies numerical parity with a quoted string mention only.
module cuda

fn test_fake_parity_string() {
	println('device_to_host is not a real readback')
	assert true
}
EOF
  cat > "${neg}/src/cuda/bad_parity_unused_d2h_gpu_test.v" <<'EOF'
// Test: verifies numerical parity with D2H result never asserted.
module cuda

fn test_fake_parity_unused() {
	mut h_out := []f32{len: 4}
	cuda.device_to_host(mut h_out, d_out, 4)
}
EOF
  cat > "${neg}/src/cuda/bad_parity_late_docblock_gpu_test.v" <<'EOF'
// filler line 1
// filler line 2
// filler line 3
// filler line 4
// filler line 5
// filler line 6
// filler line 7
// filler line 8
// filler line 9
// filler line 10
// filler line 11
// filler line 12
// filler line 13
// filler line 14
// filler line 15
// filler line 16
// filler line 17
// filler line 18
// filler line 19
// filler line 20
// filler line 21
// Test: verifies numerical parity beyond any fixed top-N scan window.
module cuda

fn test_fake_parity_late() {
	assert true
}
EOF
  cat > "${neg}/src/cuda/bad_weak_oracles_test.v" <<'EOF'
// Sabotage fixtures for weak oracles.
module cuda

fn test_tautology() {
	assert true
}

fn test_len_ge_zero() {
	mut bounds := []int{len: 2}
	assert bounds.len >= 0
}

fn test_diff_only() {
	mut diff := 3
	assert diff > 0
}

fn test_res_ok_only() {
	res := fake_result()
	assert res.ok
}

fn test_eq_zero_only() {
	count := 0
	assert count == 0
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
  cat > "${neg}/scripts/gates/bad_git_c.sh" <<EOF
#!/usr/bin/env bash
st="\$(git -C "\${root}" status --porcelain -- src ${pipe_true})"
EOF
  cat > "${neg}/scripts/check_bad.sh" <<EOF
#!/usr/bin/env bash
v="\$(awk '{print \$1}' /dev/null ${pipe_true})"
EOF
  cat > "${neg}/scripts/lib/bad_lib.sh" <<EOF
#!/usr/bin/env bash
v="\$(grep -n foo /dev/null ${pipe_true})"
EOF
  cat > "${neg}/scripts/gates/bad_crossline.sh" <<EOF
#!/usr/bin/env bash
hits="\$(find . -type f \\
    | xargs -r grep -n foo ${pipe_true})"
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
  local exp1=20
  if [[ "$(count_hits "${neg1}")" -ne ${exp1} ]]; then
    echo "[self-test] FAIL neg_check1_silent_gpu_skips: expected ${exp1} hits, got:" >&2
    printf "%s\n" "${neg1}" >&2
    return 1
  fi
  local must_hit
  for must_hit in bad_bare_assert_skip_gpu_test bad_cuda_compile_body_gpu_test bad_cuda_compile_else_gpu_test bad_arch_early_return.cu bad_arch_return_no_label.cu; do
    if [[ "${neg1}" != *"${must_hit}"* ]]; then
      echo "[self-test] FAIL neg_check1_silent_gpu_skips: missing required sabotage hit ${must_hit}" >&2
      printf "%s\n" "${neg1}" >&2
      return 1
    fi
  done

  local neg2=""
  neg2="$(scan_parity_docblock_no_d2h "${neg}")"
  expect_nonempty "neg_check2_parity_no_d2h" "${neg2}"
  if [[ "$(count_hits "${neg2}")" -ne 5 ]]; then
    echo "[self-test] FAIL neg_check2_parity_no_d2h: expected 5 hits, got:" >&2
    printf "%s\n" "${neg2}" >&2
    return 1
  fi

  local neg3=""
  neg3="$(scan_coverage_exclusions "${neg}")"
  expect_nonempty "neg_check3_coverage_exclusions" "${neg3}"
  if [[ "$(count_hits "${neg3}")" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check3_coverage_exclusions: expected 2 hits, got:" >&2
    printf "%s\n" "${neg3}" >&2
    return 1
  fi

  local neg4=""
  neg4="$(scan_gate_swallowed_errors "${neg}")"
  expect_nonempty "neg_check4_gate_swallowed_errors" "${neg4}"
  if [[ "$(count_hits "${neg4}")" -ne 5 ]]; then
    echo "[self-test] FAIL neg_check4_gate_swallowed_errors: expected 5 hits, got:" >&2
    printf "%s\n" "${neg4}" >&2
    return 1
  fi

  local neg5=""
  neg5="$(scan_qwen4_mtp_fallback_dims "${neg}")"
  expect_nonempty "neg_check5_qwen4_mtp_fallback_dims" "${neg5}"
  if [[ "$(count_hits "${neg5}")" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check5_qwen4_mtp_fallback_dims: expected 2 hits, got:" >&2
    printf "%s\n" "${neg5}" >&2
    return 1
  fi

  local neg6=""
  neg6="$(scan_e2e_silent_file_size_skip "${neg}")"
  expect_nonempty "neg_check6_e2e_silent_file_size_skip" "${neg6}"
  if [[ "$(count_hits "${neg6}")" -ne 1 ]]; then
    echo "[self-test] FAIL neg_check6_e2e_silent_file_size_skip: expected 1 hit, got:" >&2
    printf "%s\n" "${neg6}" >&2
    return 1
  fi

  local neg7=""
  neg7="$(scan_cfg_scale_gt_one_only "${neg}")"
  expect_nonempty "neg_check7_cfg_scale_gt_one_only" "${neg7}"
  if [[ "$(count_hits "${neg7}")" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check7_cfg_scale_gt_one_only: expected 2 hits, got:" >&2
    printf "%s\n" "${neg7}" >&2
    return 1
  fi

  local neg8=""
  neg8="$(scan_tree_verify_commit_readback "${neg}")"
  expect_nonempty "neg_check8_tree_verify_commit_readback" "${neg8}"
  if [[ "$(count_hits "${neg8}")" -ne 2 ]]; then
    echo "[self-test] FAIL neg_check8_tree_verify_commit_readback: expected 2 hits, got:" >&2
    printf "%s\n" "${neg8}" >&2
    return 1
  fi

  local neg9=""
  neg9="$(scan_weak_oracles "${neg}")"
  expect_nonempty "neg_check9_weak_oracles" "${neg9}"
  if [[ "$(count_hits "${neg9}")" -lt 5 ]]; then
    echo "[self-test] FAIL neg_check9_weak_oracles: expected at least 5 hits, got:" >&2
    printf "%s\n" "${neg9}" >&2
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
    ti_cache_hash=""
    if [[ -f "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
      ti_self_hash="$(
        {
          if declare -F gate_cache_emit_sh_source_closure_nul >/dev/null 2>&1; then
            gate_cache_emit_sh_source_closure_nul "${REPO_ROOT}" "scripts/gates/parity_runtime/test_integrity_gate.sh"
          else
            printf '%s\0' \
              "scripts/gates/parity_runtime/test_integrity_gate.sh" \
              "scripts/lib/gate_helpers/test_integrity_gpu_skip_scan.sh" \
              "scripts/lib/gate_helpers/gate_cache.sh"
          fi
          printf '%s\0' \
            "scripts/gates/parity_runtime/test_integrity_scan.v" \
            "scripts/gates/parity_runtime/test_integrity_scan_checks.v"
        } | gate_cache_hash_nul_stdin "${REPO_ROOT}" "test_integrity_self_v1"
      )" || ti_self_hash=""
      if [[ -n "${ti_self_hash}" ]]; then
        ti_cache_hash="$(
          (
            cd "${REPO_ROOT}"
            local_dirs=()
            [[ -d src ]] && local_dirs+=(src)
            [[ -d kernels ]] && local_dirs+=(kernels)
            [[ -d tests/cuda ]] && local_dirs+=(tests/cuda)
            if [[ "${#local_dirs[@]}" -gt 0 ]]; then
              find "${local_dirs[@]}" -type f \( -name '*.v' -o -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.sh' \) -print0
            fi
            # Check 4 (scan_gate_swallowed_errors in test_integrity_scan_checks.v:589) scans scripts/**/*.sh as data.
            [[ -d scripts ]] && find scripts -type f -name '*.sh' -print0
          ) | gate_cache_hash_nul_stdin "${REPO_ROOT}" "test_integrity:${ti_self_hash}"
        )" || ti_cache_hash=""
        if [[ -n "${ti_cache_hash}" ]] && gate_cache_try_hit "${REPO_ROOT}" "test_integrity_gate" "${ti_cache_hash}"; then
          exit 0
        fi
      fi
    fi
    gate_rc=0
    ti_out_file="$(mktemp "${TMPDIR:-/tmp}/es_ti_out.XXXXXX")"
    run_checks "${REPO_ROOT}" 0 > "${ti_out_file}" || gate_rc=$?
    cat "${ti_out_file}"
    if [[ "${gate_rc}" -eq 0 && -n "${ti_cache_hash}" ]]; then
      gate_cache_store "${REPO_ROOT}" "test_integrity_gate" "${ti_cache_hash}" "${ti_out_file}"
    fi
    rm -f "${ti_out_file}"
    exit "${gate_rc}"
    ;;
  *)
    echo "Usage: $0 [--self-test]" >&2
    exit 2
    ;;
esac
