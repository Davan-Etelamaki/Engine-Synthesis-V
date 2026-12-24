#!/usr/bin/env bash
# anti_facade_gate.sh — Enforce anti-facade invariants across non-test src/ V code:
#   Check 1: Shadow-state wiring facades (fn named wire_*_integrations /
#            new_*_wiring_state, or struct with >= 2 shadow_* fields when the
#            struct name contains Wiring/Integration/Facade or has >= 4 shadow_* fields).
#   Check 2: Null-pointer CUDA FFI facade calls (cuda.*(...) with >= 2
#            unsafe { nil } args in its argument list when discarded via
#            `_ = cuda.*(...)` or passed alongside literal `0` dimension args).
#   Check 3: Discarded-call density facade (>= 8 `_ = fn(...)` lines per file).
#   Check 4: Synthetic server route fixtures (create_private_temp_dir in src/server/runtime_*.v,
#            or sentinel literals 0xCAFEBABE / 'rt-sess-1' / 'diagnostic query' / 'diagnostic body').
#   Check 5: Write-only `last_*` struct fields (declared in non-test src/**/*.v, assigned
#            via `.last_x =` at least once, read 0 times outside declaration/assignment LHS).
#   Check 6: Hardcoded `dry_run: true` facade literals in src/{server,scheduler,model,diffusion}/,
#            plus synthetic `dry_run_*` facade helper definitions and call paths in any non-test
#            src/**/*.v. Legitimate dry-run simulation controlled by a `dry_run bool` flag/field
#            (e.g. `if dry_run`, `dry_run: false`, `load_weights(dry_run)`) is NOT flagged.
#   Check 7: Nil-pointer dispatch facades (`*_dispatch.v` or `*_wiring*.v` functions that construct
#            dispatch config structs with 0 real device-pointer assignments while discarding
#            `_ = dispatch_*`).
# Thin bash launcher: all scanning/lexing is implemented in compiled anti_facade_scan.v.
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
    echo "[anti_facade_gate] ERROR rc=${rc} at line ${BASH_LINENO[0]}" >&2
    exit "${rc}"
}
trap on_err ERR
trap cleanup EXIT

SCRIPT_PATH="${BASH_SOURCE[0]}"
if [[ "${SCRIPT_PATH}" == */* ]]; then
    SCRIPT_DIR="$(cd "${SCRIPT_PATH%/*}" && pwd)"
else
    SCRIPT_DIR="$(pwd)"
fi
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]]; then
    # shellcheck source=../lib/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh"
fi
SCAN_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0

usage() {
    cat <<'EOF'
Usage: anti_facade_gate.sh [--root <dir>] [--self-test]

Options:
  --root <dir>   Repository root to scan (default: parent of scripts/gates/)
  --self-test    Run clean positive-control + sabotaged negative-control proofs
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            SCAN_ROOT="${2:-}"
            [[ -n "${SCAN_ROOT}" ]] || { echo "FATAL: --root requires a directory path" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

ensure_scan_bin() {
    if [[ -n "${SCAN_BIN}" && -x "${SCAN_BIN}" ]]; then
        return 0
    fi
    local cache_dir="${DEFAULT_REPO_ROOT}/build/bin"
    local bin="${cache_dir}/es_anti_facade_scan"
    local lock_file="${DEFAULT_REPO_ROOT}/build/.es_anti_facade_scan.lock"
    local -a srcs=(
        "${SCRIPT_DIR}/anti_facade_scan.v"
        "${SCRIPT_DIR}/anti_facade_scan_lex.v"
        "${SCRIPT_DIR}/anti_facade_scan_cuda.v"
        "${SCRIPT_DIR}/anti_facade_scan_checks.v"
    )
    local need_build=0 src=""
    if [[ ! -x "${bin}" ]]; then
        need_build=1
    else
        for src in "${srcs[@]}"; do
            if [[ "${src}" -nt "${bin}" ]]; then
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
                echo "[anti_facade_gate] ERROR: V compiler not found" >&2
                return 2
            fi
        fi
        mkdir -p "${cache_dir}"
        (
            flock -x 9
            local still_need=0 s=""
            if [[ ! -x "${bin}" ]]; then
                still_need=1
            else
                for s in "${srcs[@]}"; do
                    if [[ "${s}" -nt "${bin}" ]]; then
                        still_need=1
                        break
                    fi
                done
            fi
            if [[ "${still_need}" -eq 1 ]]; then
                local stage_dir=""
                stage_dir="$(mktemp -d "${TMPDIR:-/tmp}/anti_facade_scan.XXXXXX")"
                local tmp_bin="${bin}.tmp.$$"
                cp "${srcs[@]}" "${stage_dir}/"
                if ! "${V_BIN}" -o "${tmp_bin}" "${stage_dir}" >&2; then
                    rm -rf "${stage_dir}" "${tmp_bin}"
                    echo "[anti_facade_gate] ERROR: failed to compile anti_facade_scan.v" >&2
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

run_scan() {
    local root="$1"
    if [[ ! -d "${root}" ]]; then
        echo "[anti_facade_gate] ERROR: root does not exist: ${root}" >&2
        return 2
    fi
    root="$(cd "${root}" && pwd)"
    ensure_scan_bin || return 2
    local rc=0
    "${SCAN_BIN}" --root "${root}" || rc=$?
    return "${rc}"
}

expect_sabotage_red() {
    local label="$1"
    local dir="$2"
    local expected_marker="$3"
    local out=""
    local rc=0
    set +e
    out="$(run_scan "${dir}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: ${label} unexpectedly passed (rc=0)" >&2
        printf '%s\n' "${out}" >&2
        return 1
    fi
    if [[ "${out}" != *"${expected_marker}"* ]]; then
        echo "SELF-TEST FAIL: ${label} failed without expected marker '${expected_marker}' (rc=${rc})" >&2
        printf '%s\n' "${out}" >&2
        return 1
    fi
    echo "  [PASS] ${label}: fired RED (${expected_marker})"
    return 0
}

run_self_test() {
    TMP_DIR="$(mktemp -d)"
    local clean="${TMP_DIR}/clean"
    mkdir -p "${clean}/src/server" "${clean}/src/model"

    cat > "${clean}/src/model/ok.v" <<'EOF'
module model
struct CleanCfg {
    shadow_enabled bool
    count          int
    last_read_val  int
}
fn (mut c CleanCfg) record_and_get(v int) int {
    c.last_read_val = v
    return c.last_read_val
}
// dry_run: true in comment must not trigger.
struct NemoChonkMtpSubvocabState {
    shadow_ready  bool
    shadow_w_i8   voidptr
    shadow_scales voidptr
}
struct ControlPlaneModeState {
    shadow_enabled   bool
    shadow_sample_pc int
}
pub fn wire_codec() int {
    return 0
}
pub fn run_cuda(ptr voidptr) {
    mut g := cuda.Graph(unsafe { nil })
    if g != unsafe { nil } && ptr != unsafe { nil } {
        cuda.launch_ok(ptr, unsafe { nil })
    }
    rc_s := cuda.sample_top_k_p(ptr, unsafe { nil }, unsafe { nil }, ptr, ptr, 1, 1024, 0, f32(0.0), 1, f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(0), ptr)
    rc_s2 := cuda.sample_top_k_p(ptr, unsafe { nil }, unsafe { nil }, ptr, unsafe { nil }, 1, 1024, 0, f32(0.0), 1, f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(0), ptr)
    rc_g := cuda.gdn_step_v2_f16state(unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, ptr, ptr, ptr, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, unsafe { nil }, 1, 0, 4, 128, 4, 128, 1, 1, 1, 0, 3, ptr)
    rc_dn := cuda.diff_rmsnorm_bf16(ptr, unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, 4, 64, f32(0.0), 0, ptr)
    rc_kv := cuda.nc_dsa_kv_append_batched_dpos_f16(ptr, ptr, unsafe { nil }, ptr, ptr, unsafe { nil }, ptr, ptr, 1, 64, 0, 128, ptr)
    rc_q := cuda.nc_dsa_kv_quant_append_fp8(ptr, ptr, unsafe { nil }, ptr, ptr, ptr, ptr, unsafe { nil }, unsafe { nil }, 1, 0, 4, 128, 0, 128, ptr)
    rc_fp8 := cuda.nc_dsa_kv_append_batched_dpos_fp8(ptr, ptr, unsafe { nil }, ptr, ptr, ptr, ptr, unsafe { nil }, unsafe { nil }, ptr, ptr, 1, 4, 128, 0, 128, ptr)
    cuda.nc_dsa_kv_append_batched_dpos_fp8(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) }, unsafe { &i32(nil) }, unsafe { &i32(nil) }, 0, 0, 0, 1, 0, ptr)
    _ = rc_s + rc_s2 + rc_g + rc_dn + rc_kv + rc_q + rc_fp8
    if cuda.is_cuda_enabled() && ptr != unsafe { nil } {
        return
    }
    _ = helper_1()
    _ = helper_2()
    _ = helper_3()
    _ = helper_4()
    _ = helper_5()
    _ = helper_6()
    _ = helper_7()
}
// String literals containing facade-looking text, ')' or ';' must not trigger.
const benign_text = 'not a call ) ; cuda.fake(unsafe { nil }, unsafe { nil }, 0) ; _ = helper_none('
// Commented-out sentinel 0xCAFEBABE 'rt-sess-1' must not trigger.
// Commented-out facade call dry_run_verify(j, draft_tokens) must not trigger.
struct LoadDryRunPlan {
    dry_run bool
}
fn load_weights_dry_runable(dry_run bool) int {
    if dry_run {
        return 0
    }
    return 1
}
fn plan_load_dry_run(plan LoadDryRunPlan) int {
    mut chosen := LoadDryRunPlan{
        dry_run: false
    }
    if plan.dry_run {
        chosen.dry_run = true
    }
    return load_weights_dry_runable(chosen.dry_run)
}
EOF
    cat > "${clean}/src/server/other.v" <<'EOF'
module server
pub fn cli_tmp() {
    _ = create_private_temp_dir('ok')
}
EOF
    # Positive control for CHECK 7: real device-pointer assignment + checked return code in *_dispatch.v.
    cat > "${clean}/src/model/ok_dispatch.v" <<'EOF'
module model
struct GoodDispatchArgs {
    mode      int
    k_in      &f32 = unsafe { nil }
    num_heads i32
}
fn ok_step_dispatch(d_k &f32, mode int) int {
    rc := dispatch_good_kv(GoodDispatchArgs{
        mode:      mode
        k_in:      d_k
        num_heads: 4
    })
    return rc
}
EOF
    # Non-prod *_test.v may contain all sabotaged patterns without failing.
    cat > "${clean}/src/server/runtime_ok_test.v" <<'EOF'
module server
struct TestShadow {
    shadow_a int
    shadow_b int
}
fn wire_demo_integrations() {}
fn new_demo_wiring_state() {}
fn test_sentinels() {
    _ = create_private_temp_dir('t')
    _ = u64(0xCAFEBABE)
    _ = 'rt-sess-1'
    _ = 'diagnostic query'
    _ = 'diagnostic body'
    cuda.fake(unsafe { nil }, unsafe { nil })
}
EOF

    if ! run_scan "${clean}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: clean positive fixture did not pass" >&2
        run_scan "${clean}" || return 1
        return 1
    fi
    echo "=== anti_facade_gate.sh --self-test ==="
    echo "  [PASS] Positive control (clean fixture + *_test.v scope + comments): GREEN"

    # Sabotage 1a: wiring/integration/facade struct with >= 2 shadow_ fields
    local sab_1a="${TMP_DIR}/sab_1a"
    cp -r "${clean}" "${sab_1a}"
    cat > "${sab_1a}/src/server/bad_shadow.v" <<'EOF'
module server
struct SpecKvWiringState {
    shadow_pt      int
    shadow_gdn_mgr int
}
EOF
    expect_sabotage_red "Sabotage 1a (SpecKvWiringState >= 2 shadow_ fields)" "${sab_1a}" "CHECK 1"

    # Sabotage 1a2: generic struct with >= 4 shadow_ fields
    local sab_1a2="${TMP_DIR}/sab_1a2"
    cp -r "${clean}" "${sab_1a2}"
    cat > "${sab_1a2}/src/server/bad_shadow4.v" <<'EOF'
module server
struct GenericHolder {
    shadow_a int
    shadow_b int
    shadow_c int
    shadow_d int
}
EOF
    expect_sabotage_red "Sabotage 1a2 (struct >= 4 shadow_ fields)" "${sab_1a2}" "CHECK 1"

    # Sabotage 1b: wire_*_integrations function
    local sab_1b="${TMP_DIR}/sab_1b"
    cp -r "${clean}" "${sab_1b}"
    cat > "${sab_1b}/src/server/bad_wire.v" <<'EOF'
module server
pub fn wire_model_subsystem_integrations() {}
EOF
    expect_sabotage_red "Sabotage 1b (fn wire_model_subsystem_integrations)" "${sab_1b}" "CHECK 1"

    # Sabotage 1c: new_*_wiring_state function
    local sab_1c="${TMP_DIR}/sab_1c"
    cp -r "${clean}" "${sab_1c}"
    cat > "${sab_1c}/src/server/bad_state.v" <<'EOF'
module server
fn new_server_wiring_state() {}
EOF
    expect_sabotage_red "Sabotage 1c (fn new_*_wiring_state)" "${sab_1c}" "CHECK 1"

    # Sabotage 2a: discarded cuda.* with >= 2 unsafe { nil } and literal 0
    local sab_2a="${TMP_DIR}/sab_2a"
    cp -r "${clean}" "${sab_2a}"
    cat > "${sab_2a}/src/model/bad_cuda_disc.v" <<'EOF'
module model
fn fake_launch() {
    _ = cuda.foo(unsafe { nil }, unsafe { nil }, 0)
}
EOF
    expect_sabotage_red "Sabotage 2a (_ = cuda.foo(nil, nil, 0))" "${sab_2a}" "CHECK 2"

    # Sabotage 2b: non-discarded cuda.* with >= 2 unsafe { nil } alongside literal 0
    local sab_2b="${TMP_DIR}/sab_2b"
    cp -r "${clean}" "${sab_2b}"
    cat > "${sab_2b}/src/model/bad_cuda_zero.v" <<'EOF'
module model
fn fake_launch_zero() {
    cuda.dummy_op(unsafe { nil }, unsafe { nil }, 0, 1)
}
EOF
    expect_sabotage_red "Sabotage 2b (cuda.* with >= 2 nil + literal 0)" "${sab_2b}" "CHECK 2"

    # Sabotage 2c: discarded sample_top_k_p with >= 2 unsafe { nil } and literal 0
    local sab_2c="${TMP_DIR}/sab_2c"
    cp -r "${clean}" "${sab_2c}"
    cat > "${sab_2c}/src/model/bad_cuda_samp_disc.v" <<'EOF'
module model
fn fake_samp_disc() {
    _ = cuda.sample_top_k_p(unsafe { nil }, unsafe { nil }, 0)
}
EOF
    expect_sabotage_red "Sabotage 2c (_ = cuda.sample_top_k_p(nil, nil, 0))" "${sab_2c}" "CHECK 2"

    # Sabotage 2d: aqua_kv_predict_f16 with >= 2 unsafe { nil } and literal 0
    local sab_2d="${TMP_DIR}/sab_2d"
    cp -r "${clean}" "${sab_2d}"
    cat > "${sab_2d}/src/model/bad_cuda_aqua.v" <<'EOF'
module model
fn fake_aqua() {
    cuda.aqua_kv_predict_f16(unsafe { nil }, unsafe { nil }, 0)
}
EOF
    expect_sabotage_red "Sabotage 2d (cuda.aqua_kv_predict_f16(nil, nil, 0))" "${sab_2d}" "CHECK 2"

    # Sabotage 2e: multi-line discarded cuda.* call continuation (previous single-line scan bypass)
    local sab_2e="${TMP_DIR}/sab_2e"
    cp -r "${clean}" "${sab_2e}"
    cat > "${sab_2e}/src/model/bad_cuda_multiline.v" <<'EOF'
module model
fn fake_launch() {
    _ = cuda.foo(
        unsafe { nil },
        unsafe { nil },
        0
    )
}
EOF
    expect_sabotage_red "Sabotage 2e (multi-line _ = cuda.foo( nil, nil, 0))" "${sab_2e}" "CHECK 2"

    # Sabotage 2f: multi-line non-discarded cuda.* with >= 2 nil + literal 0
    local sab_2f="${TMP_DIR}/sab_2f"
    cp -r "${clean}" "${sab_2f}"
    cat > "${sab_2f}/src/model/bad_cuda_multiline_zero.v" <<'EOF'
module model
fn fake_launch_zero() {
    cuda.dummy_op(
        unsafe { nil },
        unsafe { nil },
        0, 1)
}
EOF
    expect_sabotage_red "Sabotage 2f (multi-line cuda.dummy_op(nil, nil, 0))" "${sab_2f}" "CHECK 2"

    # Sabotage 2g: sample_top_k_p nil history with non-zero history_stride (arg 8) must not be exempt
    local sab_2g="${TMP_DIR}/sab_2g"
    cp -r "${clean}" "${sab_2g}"
    cat > "${sab_2g}/src/model/bad_samp_stride.v" <<'EOF'
module model
fn bad_samp_stride() {
    cuda.sample_top_k_p(ptr, unsafe { nil }, unsafe { nil }, ptr, ptr, 1, 1024, 1, f32(0.0), 0, f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(0), ptr)
}
EOF
    expect_sabotage_red "Sabotage 2g (sample_top_k_p nil history with stride=1)" "${sab_2g}" "CHECK 2"

    # Sabotage 2h: sample_top_k_p stride=0 but nil outside history positions 2/3
    local sab_2h="${TMP_DIR}/sab_2h"
    cp -r "${clean}" "${sab_2h}"
    cat > "${sab_2h}/src/model/bad_samp_nil_pos.v" <<'EOF'
module model
fn bad_samp_nil_pos() {
    cuda.sample_top_k_p(ptr, unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, 1, 1024, 0, f32(0.0), 1, f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(0), ptr)
}
EOF
    expect_sabotage_red "Sabotage 2h (sample_top_k_p nil at non-history arg)" "${sab_2h}" "CHECK 2"

    # Sabotage 2i: gdn_step_v2_f16state with last arg 3 but staged_mode positional arg 24 != 3
    local sab_2i="${TMP_DIR}/sab_2i"
    cp -r "${clean}" "${sab_2i}"
    cat > "${sab_2i}/src/model/bad_gdn_wrong_staged.v" <<'EOF'
module model
fn bad_gdn_wrong_staged() {
    cuda.gdn_step_v2_f16state(unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, ptr, ptr, ptr, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, unsafe { nil }, 1, 0, 4, 128, 4, 128, 1, 1, 1, 0, 1, 3)
}
EOF
    expect_sabotage_red "Sabotage 2i (gdn_step_v2_f16state last arg 3 but staged_mode arg != 3)" "${sab_2i}" "CHECK 2"

    # Sabotage 2j: gdn_step_v2 expected argc=25 but 24 args ending in positional 3
    local sab_2j="${TMP_DIR}/sab_2j"
    cp -r "${clean}" "${sab_2j}"
    cat > "${sab_2j}/src/model/bad_gdn_argc.v" <<'EOF'
module model
fn bad_gdn_argc() {
    cuda.gdn_step_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, ptr, ptr, ptr, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, unsafe { nil }, 1, 0, 4, 128, 4, 128, 1, 1, 1, 0, 3)
}
EOF
    expect_sabotage_red "Sabotage 2j (gdn_step_v2 wrong argc 24 ending in 3)" "${sab_2j}" "CHECK 2"

    # Sabotage 2k: diff_rmsnorm_bf16 with add_residual=1 but nil residual pointers
    local sab_2k="${TMP_DIR}/sab_2k"
    cp -r "${clean}" "${sab_2k}"
    cat > "${sab_2k}/src/model/bad_rmsnorm_residual.v" <<'EOF'
module model
fn bad_rmsnorm_residual() {
    cuda.diff_rmsnorm_bf16(ptr, unsafe { nil }, unsafe { nil }, unsafe { nil }, ptr, 0, 64, f32(0.0), 1, ptr)
}
EOF
    expect_sabotage_red "Sabotage 2k (diff_rmsnorm_bf16 add_residual=1 with nil residual)" "${sab_2k}" "CHECK 2"

    # Sabotage 2l: nc_dsa_kv_append_batched_dpos_fp8 nil at forbidden position 4
    local sab_2l="${TMP_DIR}/sab_2l"
    cp -r "${clean}" "${sab_2l}"
    cat > "${sab_2l}/src/model/bad_nc_dsa_nil_pos.v" <<'EOF'
module model
fn bad_nc_dsa_nil_pos() {
    cuda.nc_dsa_kv_append_batched_dpos_fp8(ptr, ptr, unsafe { nil }, unsafe { nil }, ptr, ptr, ptr, ptr, ptr, ptr, ptr, 1, 4, 128, 0, 128, ptr)
}
EOF
    expect_sabotage_red "Sabotage 2l (nc_dsa fp8 nil at forbidden k_scale_ptrs position 4)" "${sab_2l}" "CHECK 2"

    # Sabotage 2m: semicolon-packed discarded cuda.* call after another statement
    local sab_2m="${TMP_DIR}/sab_2m"
    cp -r "${clean}" "${sab_2m}"
    cat > "${sab_2m}/src/model/bad_semicolon_discard.v" <<'EOF'
module model
fn bad_semicolon_discard() {
    x := 1; _ = cuda.foo(unsafe { nil }, unsafe { nil })
}
EOF
    expect_sabotage_red "Sabotage 2m (semicolon-packed _ = cuda.foo(nil,nil))" "${sab_2m}" "CHECK 2"

    # Sabotage 2n: semicolon-packed non-discarded cuda.* with nil args + literal 0
    local sab_2n="${TMP_DIR}/sab_2n"
    cp -r "${clean}" "${sab_2n}"
    cat > "${sab_2n}/src/model/bad_semicolon_zero.v" <<'EOF'
module model
fn bad_semicolon_zero() {
    x := 1; cuda.foo(unsafe { nil }, unsafe { nil }, 0)
}
EOF
    expect_sabotage_red "Sabotage 2n (semicolon-packed cuda.foo(nil,nil,0))" "${sab_2n}" "CHECK 2"

    # Sabotage 2o: string literal containing ')' must not truncate call-arg parsing
    local sab_2o="${TMP_DIR}/sab_2o"
    cp -r "${clean}" "${sab_2o}"
    cat > "${sab_2o}/src/model/bad_string_paren.v" <<'EOF'
module model
fn bad_string_paren() {
    cuda.foo(")", unsafe { nil }, unsafe { nil }, 0)
}
EOF
    expect_sabotage_red "Sabotage 2o (string ')' does not hide nil args)" "${sab_2o}" "CHECK 2"

    # Sabotage 3: >= 8 discarded call lines
    local sab_3="${TMP_DIR}/sab_3"
    cp -r "${clean}" "${sab_3}"
    cat >> "${sab_3}/src/model/ok.v" <<'EOF'
fn extra_discard() {
    _ = helper_8()
}
EOF
    expect_sabotage_red "Sabotage 3 (>= 8 discarded-call lines)" "${sab_3}" "CHECK 3"

    # Sabotage 3m: >= 8 multi-line discarded-call statements (`_ =` newline `fn(...)`)
    # Previous single-line scan counted 0 for these continuation statements.
    local sab_3m="${TMP_DIR}/sab_3m"
    cp -r "${clean}" "${sab_3m}"
    cat > "${sab_3m}/src/model/bad_multiline_density.v" <<'EOF'
module model
fn multiline_discard_density() {
    _ =
        helper_m1(1)
    _ =
        helper_m2(1)
    _ =
        helper_m3(1)
    _ =
        helper_m4(1)
    _ =
        helper_m5(1)
    _ =
        helper_m6(1)
    _ =
        helper_m7(1)
    _ =
        helper_m8(1)
}
EOF
    expect_sabotage_red "Sabotage 3m (>= 8 multi-line _ = fn(...) statements)" "${sab_3m}" "CHECK 3"

    # Sabotage 3n: multiple `_ = fn()` statements packed on one physical line
    local sab_3n="${TMP_DIR}/sab_3n"
    cp -r "${clean}" "${sab_3n}"
    cat > "${sab_3n}/src/model/bad_semicolon_density.v" <<'EOF'
module model
fn semicolon_discard_density() {
    _ = helper_s1(); _ = helper_s2(); _ = helper_s3(); _ = helper_s4(); _ = helper_s5(); _ = helper_s6(); _ = helper_s7(); _ = helper_s8()
}
EOF
    expect_sabotage_red "Sabotage 3n (8 _ = fn() statements on one physical line)" "${sab_3n}" "CHECK 3"

    # Sabotage 4a: create_private_temp_dir in src/server/runtime_*.v
    local sab_4a="${TMP_DIR}/sab_4a"
    cp -r "${clean}" "${sab_4a}"
    cat > "${sab_4a}/src/server/runtime_fake.v" <<'EOF'
module server
fn handle_rt() {
    _ = create_private_temp_dir('rt_tmp')
}
EOF
    expect_sabotage_red "Sabotage 4a (create_private_temp_dir in runtime_*.v)" "${sab_4a}" "CHECK 4"

    # Sabotage 4b-4e: sentinel literals in non-test src/
    local sab_4b="${TMP_DIR}/sab_4b"
    cp -r "${clean}" "${sab_4b}"
    printf "module model\nconst sentinel = u64(0xCAFEBABE)\n" > "${sab_4b}/src/model/bad_hex.v"
    expect_sabotage_red "Sabotage 4b (0xCAFEBABE sentinel)" "${sab_4b}" "CHECK 4"

    local sab_4c="${TMP_DIR}/sab_4c"
    cp -r "${clean}" "${sab_4c}"
    printf "module server\nconst sid = 'rt-sess-1'\n" > "${sab_4c}/src/server/bad_sid.v"
    expect_sabotage_red "Sabotage 4c ('rt-sess-1' sentinel)" "${sab_4c}" "CHECK 4"

    local sab_4d="${TMP_DIR}/sab_4d"
    cp -r "${clean}" "${sab_4d}"
    printf "module server\nconst q = 'diagnostic query'\n" > "${sab_4d}/src/server/bad_q.v"
    expect_sabotage_red "Sabotage 4d ('diagnostic query' sentinel)" "${sab_4d}" "CHECK 4"

    local sab_4e="${TMP_DIR}/sab_4e"
    cp -r "${clean}" "${sab_4e}"
    printf "module server\nconst b = 'diagnostic body'\n" > "${sab_4e}/src/server/bad_b.v"
    expect_sabotage_red "Sabotage 4e ('diagnostic body' sentinel)" "${sab_4e}" "CHECK 4"

    # Sabotage 5: write-only last_* struct field
    local sab_5="${TMP_DIR}/sab_5"
    cp -r "${clean}" "${sab_5}"
    cat > "${sab_5}/src/model/bad_last.v" <<'EOF'
module model
struct TrackState {
    last_unused_ms i64
}
fn (mut s TrackState) update(v i64) {
    s.last_unused_ms = v
}
EOF
    expect_sabotage_red "Sabotage 5 (write-only last_unused_ms field)" "${sab_5}" "CHECK 5"

    # Sabotage 6: hardcoded dry_run: true in runtime package
    local sab_6="${TMP_DIR}/sab_6"
    cp -r "${clean}" "${sab_6}"
    cat > "${sab_6}/src/server/bad_dry.v" <<'EOF'
module server
struct ReqOpts {
    dry_run bool
}
fn dispatch_req() ReqOpts {
    return ReqOpts{
        dry_run: true
    }
}
EOF
    expect_sabotage_red "Sabotage 6 (hardcoded dry_run: true in src/server/)" "${sab_6}" "CHECK 6"

    # Sabotage 6b: dry_run_* fallback call in src/scheduler/
    local sab_6b="${TMP_DIR}/sab_6b"
    cp -r "${clean}" "${sab_6b}"
    mkdir -p "${sab_6b}/src/scheduler"
    cat > "${sab_6b}/src/scheduler/bad_step.v" <<'EOF'
module scheduler
fn run_step() {
    _ = s.dry_run_verify(j, draft_tokens)
}
EOF
    expect_sabotage_red "Sabotage 6b (dry_run_verify( fallback call in src/scheduler/)" "${sab_6b}" "CHECK 6"

    # Sabotage 6c: synthetic dry_run_* helper definition in src/scheduler/ (previously ignored)
    local sab_6c="${TMP_DIR}/sab_6c"
    cp -r "${clean}" "${sab_6c}"
    mkdir -p "${sab_6c}/src/scheduler"
    cat > "${sab_6c}/src/scheduler/helpers.v" <<'EOF'
module scheduler
fn (s &Scheduler) dry_run_mtp_predict(tokens []u32, count int) []u32 {
    return []u32{}
}
EOF
    expect_sabotage_red "Sabotage 6c (dry_run_mtp_predict helper definition in src/scheduler/)" "${sab_6c}" "synthetic dry_run_* facade helper definition"

    # Sabotage 6d: forward_fn==none fallback call path to a dry_run_* helper (previously guard-exempt)
    local sab_6d="${TMP_DIR}/sab_6d"
    cp -r "${clean}" "${sab_6d}"
    mkdir -p "${sab_6d}/src/scheduler"
    cat > "${sab_6d}/src/scheduler/step.v" <<'EOF'
module scheduler
fn step(s &Scheduler, j &Job) {
    if s.forward_fn == none {
        _ = s.dry_run_verify(j, []u32{})
    }
}
EOF
    expect_sabotage_red "Sabotage 6d (forward_fn==none dry_run_verify fallback call path)" "${sab_6d}" "synthetic dry_run_* facade call"

    # Sabotage 6e: synthetic dry_run_* helper outside scheduler (any prod src package is scanned)
    local sab_6e="${TMP_DIR}/sab_6e"
    cp -r "${clean}" "${sab_6e}"
    cat > "${sab_6e}/src/model/bad_dry_helper.v" <<'EOF'
module model
fn dry_run_synth_logits(seed u32) []f32 {
    return []f32{}
}
EOF
    expect_sabotage_red "Sabotage 6e (dry_run_* helper definition in src/model/)" "${sab_6e}" "synthetic dry_run_* facade helper definition"

    # Sabotage 6f: dry_run_* call in a non-scheduler runtime package
    local sab_6f="${TMP_DIR}/sab_6f"
    cp -r "${clean}" "${sab_6f}"
    cat > "${sab_6f}/src/model/bad_dry_call.v" <<'EOF'
module model
fn dispatch(m &Model) {
    _ = m.dry_run_forward(0)
}
EOF
    expect_sabotage_red "Sabotage 6f (dry_run_* call in src/model/)" "${sab_6f}" "synthetic dry_run_* facade call"

    # Sabotage 7a: *_dispatch.v discarding _ = dispatch_* with 0 device-pointer assignments
    local sab_7a="${TMP_DIR}/sab_7a"
    cp -r "${clean}" "${sab_7a}"
    cat > "${sab_7a}/src/model/bad_synth_dispatch.v" <<'EOF'
module model
struct BadKvDispatchArgs {
    mode      int
    k_in      &f32 = unsafe { nil }
    num_heads i32
}
fn bad_step_dispatch(mode int) {
    _ = dispatch_bad_kv(BadKvDispatchArgs{
        mode:      mode
        num_heads: 4
    })
}
EOF
    expect_sabotage_red "Sabotage 7a (*_dispatch.v _ = dispatch_* with 0 ptr assignments)" "${sab_7a}" "CHECK 7"

    # Sabotage 7b: *_wiring*.v discarding _ = dispatch_* with 0 device-pointer assignments
    local sab_7b="${TMP_DIR}/sab_7b"
    cp -r "${clean}" "${sab_7b}"
    cat > "${sab_7b}/src/model/bad_kernel_wiring.v" <<'EOF'
module model
struct BadOpsArgs {
    mode int
    x    voidptr
    rows i32
}
fn step_wire(mode int) {
    _ = dispatch_bad_ops(BadOpsArgs{
        mode: mode
        rows: 1
    })
}
EOF
    expect_sabotage_red "Sabotage 7b (*_wiring*.v _ = dispatch_* with 0 ptr assignments)" "${sab_7b}" "CHECK 7"

    # Sabotage 7c: *_dispatch.v assigning explicit unsafe { nil } to pointer field while discarding _ = dispatch_*
    local sab_7c="${TMP_DIR}/sab_7c"
    cp -r "${clean}" "${sab_7c}"
    cat > "${sab_7c}/src/model/bad_nil_ptr_dispatch.v" <<'EOF'
module model
struct BadNilArgs {
    mode int
    k_in &f32 = unsafe { nil }
}
fn bad_nil_dispatch(mode int) {
    _ = dispatch_bad_nil(BadNilArgs{
        mode: mode
        k_in: unsafe { nil }
    })
}
EOF
    expect_sabotage_red "Sabotage 7c (*_dispatch.v _ = dispatch_* with explicit unsafe { nil } ptr)" "${sab_7c}" "CHECK 7"

    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

af_cache_hash=""
if [[ -d "${SCAN_ROOT}/src" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    af_root_abs="$(cd "${SCAN_ROOT}" && pwd)"
    af_self_hash="$(gate_cache_hash_files "${DEFAULT_REPO_ROOT}" \
        "scripts/gates/anti_facade_gate.sh" \
        "scripts/gates/anti_facade_scan.v" \
        "scripts/gates/anti_facade_scan_lex.v" \
        "scripts/gates/anti_facade_scan_cuda.v" \
        "scripts/gates/anti_facade_scan_checks.v" \
        "scripts/lib/gate_cache.sh")" || af_self_hash=""
    if [[ -n "${af_self_hash}" ]]; then
        af_cache_hash="$(
            (
                cd "${af_root_abs}"
                find src -type f -name '*.v' ! -name '*_test.v' -print0
            ) | gate_cache_hash_nul_stdin "${af_root_abs}" "anti_facade:${af_self_hash}"
        )" || af_cache_hash=""
        if [[ -n "${af_cache_hash}" ]] && gate_cache_try_hit "${af_root_abs}" "anti_facade_gate" "${af_cache_hash}"; then
            exit 0
        fi
    fi
fi

af_out_file="$(mktemp "${TMPDIR:-/tmp}/es_af_out.XXXXXX")"
af_rc=0
run_scan "${SCAN_ROOT}" > "${af_out_file}" || af_rc=$?
cat "${af_out_file}"
if [[ "${af_rc}" -eq 0 && -n "${af_cache_hash}" ]]; then
    gate_cache_store "${af_root_abs}" "anti_facade_gate" "${af_cache_hash}" "${af_out_file}"
fi
rm -f "${af_out_file}"
exit "${af_rc}"
