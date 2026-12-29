#!/usr/bin/env bash
# Self-test suite extracted from scripts/gates/safety/anti_facade_gate.sh.
# Sourced exclusively when --self-test is requested.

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

    # Check 8 positive + sabotage arms (visibility downgrade blocker)
    local vis_pos="${TMP_DIR}/vis_pos"
    mkdir -p "${vis_pos}/src/model"
    cat > "${vis_pos}/src/model/vis.v" <<'EOF'
module model
pub struct Foo {
    x int
}
pub fn (mut s Foo) bar() int {
    return s.x
}
EOF
    git -C "${vis_pos}" init -q
    git -C "${vis_pos}" config user.email "selftest@example.invalid"
    git -C "${vis_pos}" config user.name "selftest"
    git -C "${vis_pos}" add src/model/vis.v
    git -C "${vis_pos}" commit -q -m "vis init"
    # Positive: reformat while keeping pub
    cat > "${vis_pos}/src/model/vis.v" <<'EOF'
module model
pub struct Foo {
    x int
}

pub fn (mut s Foo) bar() int {
    return s.x + 0
}
EOF
    if ! check_visibility_downgrade "${vis_pos}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Check 8 positive control (kept pub) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 8a (pub fn kept pub across reformat): GREEN"

    # Sabotage 8b: pub fn (mut s Foo) bar() -> fn (mut s Foo) bar()
    cat > "${vis_pos}/src/model/vis.v" <<'EOF'
module model
pub struct Foo {
    x int
}
fn (mut s Foo) bar() int {
    return s.x
}
EOF
    local vis_out="" vis_rc=0
    set +e
    vis_out="$(check_visibility_downgrade "${vis_pos}" 2>&1)"
    vis_rc=$?
    set -e
    if [[ "${vis_rc}" -eq 0 ]] || [[ "${vis_out}" != *"VISIBILITY-DOWNGRADE"* ]]; then
        echo "SELF-TEST FAIL: Sabotage 8b (pub fn -> fn) did not fail RED (rc=${vis_rc}): ${vis_out}" >&2
        return 1
    fi
    echo "  [PASS] Sabotage 8b (pub fn -> fn downgrade): fired RED (CHECK 8 [VISIBILITY-DOWNGRADE])"

    # Sabotage 8c: pub struct Foo -> struct Foo
    cat > "${vis_pos}/src/model/vis.v" <<'EOF'
module model
struct Foo {
    x int
}
pub fn (mut s Foo) bar() int {
    return s.x
}
EOF
    vis_out=""
    vis_rc=0
    set +e
    vis_out="$(check_visibility_downgrade "${vis_pos}" 2>&1)"
    vis_rc=$?
    set -e
    if [[ "${vis_rc}" -eq 0 ]] || [[ "${vis_out}" != *"VISIBILITY-DOWNGRADE"* ]]; then
        echo "SELF-TEST FAIL: Sabotage 8c (pub struct -> struct) did not fail RED (rc=${vis_rc}): ${vis_out}" >&2
        return 1
    fi
    echo "  [PASS] Sabotage 8c (pub struct -> struct downgrade): fired RED (CHECK 8 [VISIBILITY-DOWNGRADE])"

    # Check 9 positive + sabotage arms (P0 tolerance widening)
    local tol_pos="${TMP_DIR}/tol_pos"
    mkdir -p "${tol_pos}/src/model"
    cat > "${tol_pos}/src/model/num_test.v" <<'EOF'
module model
fn test_tol() {
    max_abs := 0.01
    rel_l2 := 0.02
    assert max_abs < 0.05
    assert rel_l2 < 0.05
}
EOF
    git -C "${tol_pos}" init -q
    git -C "${tol_pos}" config user.email "selftest@example.invalid"
    git -C "${tol_pos}" config user.name "selftest"
    git -C "${tol_pos}" add src/model/num_test.v
    git -C "${tol_pos}" commit -q -m "tol init"
    # Positive 9a: tightened threshold 0.05 -> 0.02
    cat > "${tol_pos}/src/model/num_test.v" <<'EOF'
module model
fn test_tol() {
    max_abs := 0.01
    rel_l2 := 0.02
    assert max_abs < 0.02
    assert rel_l2 < 0.05
}
EOF
    if ! check_tolerance_widening "${tol_pos}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 9a (tightened tolerance 0.05 -> 0.02) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 9a (tightened tolerance 0.05 -> 0.02): GREEN"

    # Sabotage 9b: widened threshold 0.05 -> 0.25
    cat > "${tol_pos}/src/model/num_test.v" <<'EOF'
module model
fn test_tol() {
    max_abs := 0.01
    rel_l2 := 0.02
    assert max_abs < 0.25
    assert rel_l2 < 0.05
}
EOF
    local tol_out="" tol_rc=0
    set +e
    tol_out="$(check_tolerance_widening "${tol_pos}" 2>&1)"
    tol_rc=$?
    set -e
    if [[ "${tol_rc}" -eq 0 ]] || [[ "${tol_out}" != *"P0-TOLERANCE-WIDENING"* ]]; then
        echo "SELF-TEST FAIL: Sabotage 9b (0.05 -> 0.25 widening) did not fail RED (rc=${tol_rc}): ${tol_out}" >&2
        return 1
    fi
    echo "  [PASS] Sabotage 9b (tolerance widening 0.05 -> 0.25): fired RED (CHECK 9 [P0-TOLERANCE-WIDENING])"

    # Check 10 positive (zero-arg / variable-only) + sabotage (bare literal dummy args)
    local sab_10a="${TMP_DIR}/sab_10a"
    cp -r "${clean}" "${sab_10a}"
    printf "module model\nfn f() { _ = noop_call(0, 1, '') }\n" > "${sab_10a}/src/model/bad_dummy_call.v"
    expect_sabotage_red "Sabotage 10a (_ = noop_call(0, 1, ''))" "${sab_10a}" "CHECK 10"
    local sab_10b="${TMP_DIR}/sab_10b"
    cp -r "${clean}" "${sab_10b}"
    printf "module model\nfn f() { _ = noop_slice([]u8{}) }\n" > "${sab_10b}/src/model/bad_dummy_slice.v"
    expect_sabotage_red "Sabotage 10b (_ = noop_slice([]u8{}))" "${sab_10b}" "CHECK 10"

    # Check 11 generalized write-only struct field (non-`last_` prefix) + string interpolation rules
    local sab_11="${TMP_DIR}/sab_11"
    cp -r "${clean}" "${sab_11}"
    printf "module model\nstruct Metrics {\n    total_dropped int\n}\nfn (mut m Metrics) note(v int) {\n    m.total_dropped = v\n}\n" > "${sab_11}/src/model/bad_wo_field.v"
    expect_sabotage_red "Sabotage 11 (write-only non-last_ field total_dropped)" "${sab_11}" "CHECK 11"
    local pos_11i="${TMP_DIR}/pos_11i"
    cp -r "${clean}" "${pos_11i}"
    printf "module model\nstruct InterpCfg {\n    real_field bool\n}\nfn (mut c InterpCfg) note(v bool) string {\n    c.real_field = v\n    return '\${c.real_field}'\n}\n" > "${pos_11i}/src/model/ok_interp.v"
    if ! run_scan "${pos_11i}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 11i (\${c.real_field} read inside interpolation) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 11i (\${c.real_field} inside interpolated string counts as read): GREEN"
    local sab_11i="${TMP_DIR}/sab_11i"
    cp -r "${clean}" "${sab_11i}"
    printf "module model\nstruct FakeStrCfg {\n    fake_field bool\n}\nfn (mut c FakeStrCfg) note(v bool) string {\n    c.fake_field = v\n    return 'c.fake_field ' + r'\${c.fake_field}'\n}\n" > "${sab_11i}/src/model/bad_str_read.v"
    expect_sabotage_red "Sabotage 11i (plain string + raw string do not count as read)" "${sab_11i}" "CHECK 11"
    local sab_5i="${TMP_DIR}/sab_5i"
    cp -r "${clean}" "${sab_5i}"
    printf "module model\nstruct FakeLastCfg {\n    last_plain_str int\n}\nfn (mut c FakeLastCfg) note(v int) string {\n    c.last_plain_str = v\n    return 'c.last_plain_str'\n}\n" > "${sab_5i}/src/model/bad_last_str.v"
    expect_sabotage_red "Sabotage 5i (plain string does not count as Check 5 read)" "${sab_5i}" "CHECK 5"
    local pos_11d="${TMP_DIR}/pos_11d"
    cp -r "${clean}" "${pos_11d}"
    printf "module model\nstruct DigitRecv {\n    d_suh int\n}\nfn (mut c0 DigitRecv) reset() {\n    c0.d_suh = 0\n}\nfn use_digit(exl3 &DigitRecv) int {\n    return exl3.d_suh\n}\n" > "${pos_11d}/src/model/ok_digit_recv.v"
    if ! run_scan "${pos_11d}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 11d (exl3.d_suh ident ending in digit) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 11d (ident ending in digit receiver exl3.d_suh counts as read): GREEN"

    # Check 12 unassigned gating field guarding new_/register_/open_ + RuntimeConfig knob descriptor
    local sab_12="${TMP_DIR}/sab_12"
    cp -r "${clean}" "${sab_12}"
    printf "module model\nstruct GatedRuntime {\n    enable_extra_store bool\n}\nfn (mut r GatedRuntime) boot() {\n    if r.enable_extra_store {\n        _ = open_extra_store()\n    }\n}\n" > "${sab_12}/src/model/bad_gate_field.v"
    expect_sabotage_red "Sabotage 12 (unassigned gating field guarding open_extra_store)" "${sab_12}" "CHECK 12"
    local pos_12k="${TMP_DIR}/pos_12k"
    cp -r "${clean}" "${pos_12k}"
    mkdir -p "${pos_12k}/src/config"
    printf "module config\nstruct RuntimeConfig {\n    memory_data_dir string\n}\nfn boot_cfg(cfg &RuntimeConfig) {\n    if cfg.memory_data_dir != '' {\n        _ = open_store(cfg.memory_data_dir)\n    }\n}\n" > "${pos_12k}/src/config/rt.v"
    printf "module config\nfn desc() {\n    mut d := map[string]KnobDescriptor{}\n    d['memory_data_dir'] = KnobDescriptor{}\n    _ = d\n}\n" > "${pos_12k}/src/config/knob_descriptors.v"
    if ! run_scan "${pos_12k}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 12k (RuntimeConfig field registered in knob_descriptors.v) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 12k (RuntimeConfig knob registered in knob_descriptors.v): GREEN"
    local sab_12k="${TMP_DIR}/sab_12k"
    cp -r "${pos_12k}" "${sab_12k}"
    printf "module config\nstruct OtherCfg {\n    memory_data_dir string\n}\nfn boot_cfg(cfg &OtherCfg) {\n    if cfg.memory_data_dir != '' {\n        _ = open_store(cfg.memory_data_dir)\n    }\n}\n" > "${sab_12k}/src/config/rt.v"
    expect_sabotage_red "Sabotage 12k (non-RuntimeConfig struct not exempted by knob_descriptors.v)" "${sab_12k}" "CHECK 12"

    # Check 13 encode_* immediately fed into discarded _ = decode_*
    local sab_13="${TMP_DIR}/sab_13"
    cp -r "${clean}" "${sab_13}"
    printf "module model\nfn (mut m CleanCfg) roundtrip_only(x []f32) {\n    enc := encode_payload(x)\n    _ = decode_payload(enc)\n}\n" > "${sab_13}/src/model/bad_rtrip.v"
    expect_sabotage_red "Sabotage 13 (encode_* -> discarded _ = decode_*)" "${sab_13}" "CHECK 13"
    local pos_13="${TMP_DIR}/pos_13"
    cp -r "${clean}" "${pos_13}"
    printf "module model\nfn (mut m CleanCfg) encode_and_return(x []f32) []u8 {\n    enc := encode_payload(x)\n    _ = decode_payload(enc)\n    return enc\n}\n" > "${pos_13}/src/model/ok_rtrip.v"
    if ! run_scan "${pos_13}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 13 (encode_* returned after decode_*) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 13 (encode_* returned after decode_*): GREEN"

    # Check 14 tautological self-check + constant-arg normalize_* facade
    local sab_14a="${TMP_DIR}/sab_14a"
    cp -r "${clean}" "${sab_14a}"
    printf "module model\nfn f(mut obj CleanCfg) {\n    _ = obj.validate_state(obj.count)\n}\n" > "${sab_14a}/src/model/bad_self_chk.v"
    expect_sabotage_red "Sabotage 14a (obj.validate_state(obj.count))" "${sab_14a}" "CHECK 14"
    local sab_14b="${TMP_DIR}/sab_14b"
    cp -r "${clean}" "${sab_14b}"
    printf "module model\nfn f(err IError) {\n    _ = normalize_err_status(true, false, err.msg())\n}\n" > "${sab_14b}/src/model/bad_norm_facade.v"
    expect_sabotage_red "Sabotage 14b (normalize_err_status(true, false, err.msg()))" "${sab_14b}" "CHECK 14"
    local pos_14="${TMP_DIR}/pos_14"
    cp -r "${clean}" "${pos_14}"
    printf "module model\nfn f(mut obj CleanCfg, other int, raw string) {\n    ok1 := obj.validate_state(other)\n    ok2 := normalize_err_status(true, raw)\n    _ = ok1\n    _ = ok2\n}\n" > "${pos_14}/src/model/ok_chk.v"
    if ! run_scan "${pos_14}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 14 (non-tautological validate/normalize) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 14 (non-tautological validate/normalize): GREEN"
    local sab_14c="${TMP_DIR}/sab_14c"
    cp -r "${clean}" "${sab_14c}"
    printf "module model\nfn f(mut obj CleanCfg) {\n    ok := obj.check_foo(obj.size, 0)\n    _ = ok\n}\n" > "${sab_14c}/src/model/bad_self_chk_dummy.v"
    expect_sabotage_red "Sabotage 14c (obj.check_foo(obj.size, 0))" "${sab_14c}" "CHECK 14"
    local pos_14c="${TMP_DIR}/pos_14c"
    cp -r "${clean}" "${pos_14c}"
    printf "module model\nfn f(mut obj CleanCfg, ext_bytes int, policy int) {\n    ok := obj.check_foo(obj.size, ext_bytes, policy)\n    _ = ok\n}\n" > "${pos_14c}/src/model/ok_self_chk_ext.v"
    if ! run_scan "${pos_14c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 14c (obj.check_foo(obj.size, ext_bytes, policy)) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 14c (obj.check_foo(obj.size, ext_bytes, policy)): GREEN"

    # Check 15a-15d positive + sabotage RED controls
    local sab_15a="${TMP_DIR}/sab_15a"
    cp -r "${clean}" "${sab_15a}"
    printf "module model\nfn f() {\n    _ = probe_math([f32(0.1), 0.2, -0.1, 0.05])\n}\n" > "${sab_15a}/src/model/bad_15a_disc.v"
    expect_sabotage_red "Sabotage 15a-disc (_ = probe_math([f32(0.1), ...]))" "${sab_15a}" "CHECK 15a"
    local sab_15a_note="${TMP_DIR}/sab_15a_note"
    cp -r "${clean}" "${sab_15a_note}"
    printf "module model\nfn f() {\n    mut notes := []string{}\n    r := probe_vec([f32(1.0), f32(4)])\n    notes << '\${r}'\n}\n" > "${sab_15a_note}/src/model/bad_15a_note.v"
    expect_sabotage_red "Sabotage 15a-note (note-only numeric literal array call)" "${sab_15a_note}" "CHECK 15a"
    local pos_15a="${TMP_DIR}/pos_15a"
    cp -r "${clean}" "${pos_15a}"
    printf "module model\nfn f() []f32 {\n    r := build_weights([f32(1.0), f32(2.0)])\n    return r\n}\n" > "${pos_15a}/src/model/ok_15a.v"
    if ! run_scan "${pos_15a}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 15a (returned numeric literal array call) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 15a (returned numeric literal array call): GREEN"

    local sab_15b="${TMP_DIR}/sab_15b"
    cp -r "${clean}" "${sab_15b}"
    printf "module model\nfn f() {\n    mut notes := []string{}\n    mut st := pkg.new_scratch(4)\n    st.step(1)\n    notes << '\${st}'\n}\n" > "${sab_15b}/src/model/bad_15b.v"
    expect_sabotage_red "Sabotage 15b (throwaway mut st := pkg.new_scratch)" "${sab_15b}" "CHECK 15b"
    local pos_15b="${TMP_DIR}/pos_15b"
    cp -r "${clean}" "${pos_15b}"
    printf "module model\nfn f(mut out CleanCfg) int {\n    mut st := new_scratch(4)\n    st.step(1)\n    return st.total()\n}\n" > "${pos_15b}/src/model/ok_15b.v"
    if ! run_scan "${pos_15b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 15b (returned new_* local) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 15b (returned new_* local): GREEN"
    local pos_15b_edge="${TMP_DIR}/pos_15b_edge"
    cp -r "${clean}" "${pos_15b_edge}"
    cat > "${pos_15b_edge}/src/model/ok_15b_edge.v" <<'EOF'
module model
fn f_inline(cond bool) string {
    mut sb := strings.new_builder(8)
    sb.write_string('a')
    if cond { return sb.str() }
    return ''
}
fn f_val_expr(cond bool, x int) string {
    mut sb := strings.new_builder(8)
    sb.write_string('b')
    out := match x {
        1 {
            sb.str()
        }
        else {
            if cond { sb.str() } else { '' }
        }
    }
    return out
}
fn f_cmp_call(ref string) ! {
    mut sb := strings.new_builder(8)
    sb.write_string('c')
    if sb.str() != ref {
        return error('mismatch')
    }
    os.write_file('x', sb.str())!
}
fn f_mut_arg(w string, mut ids []u32) {
    mut cache := new_short_cache(4)
    cache.touch()
    if cache.append_str(w, mut ids) {
        return
    }
}
fn f_ml_interp(ok bool) string {
    mut sb := strings.new_builder(8)
    sb.write_string('k ${if ok {
        1
    } else {
        0
    }}\n')
    return sb.str()
}
fn f_enclosing_else(cond bool) string {
    line := if cond {
        'a'
    } else {
        mut sb := strings.new_builder(8)
        sb.write_string('b')
        sb.str()
    }
    return line
}
EOF
    if ! run_scan "${pos_15b_edge}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 15b-edge (inline return/val-expr/cmp/outer-call/mut-arg/multiline-interp) failed" >&2
        run_scan "${pos_15b_edge}" || return 1
        return 1
    fi
    echo "  [PASS] Positive 15b-edge (inline return/val-expr/cmp/outer-call/mut-arg/multiline-interp): GREEN"
    local sab_15b_notes="${TMP_DIR}/sab_15b_notes"
    cp -r "${clean}" "${sab_15b_notes}"
    printf "module model\nfn f() {\n    mut notes := []string{}\n    mut sb := strings.new_builder(8)\n    sb.write_string('x')\n    notes << sb.str()\n}\n" > "${sab_15b_notes}/src/model/bad_15b_notes.v"
    expect_sabotage_red "Sabotage 15b-str-notes (sb.str() -> notes <<)" "${sab_15b_notes}" "CHECK 15b"
    local sab_15b_eprint="${TMP_DIR}/sab_15b_eprint"
    cp -r "${clean}" "${sab_15b_eprint}"
    printf "module model\nfn f() {\n    mut sb := strings.new_builder(8)\n    sb.write_string('x')\n    eprintln(sb.str())\n}\n" > "${sab_15b_eprint}/src/model/bad_15b_eprint.v"
    expect_sabotage_red "Sabotage 15b-str-eprintln (eprintln(sb.str()))" "${sab_15b_eprint}" "CHECK 15b"

    local sab_15c="${TMP_DIR}/sab_15c"
    cp -r "${clean}" "${sab_15c}"
    printf "module model\nfn f() {\n    mut notes := []string{}\n    if os.getenv('ES_DEMO_CHECK') == '1' {\n        v := [f32(0.1), 0.2]\n        notes << '\${v}'\n    }\n}\n" > "${sab_15c}/src/model/bad_15c.v"
    expect_sabotage_red "Sabotage 15c (ES_DEMO_CHECK literal vector -> notes)" "${sab_15c}" "CHECK 15c"
    local pos_15c="${TMP_DIR}/pos_15c"
    cp -r "${clean}" "${pos_15c}"
    printf "module model\nfn f() []f32 {\n    if os.getenv('ES_DEMO_CHECK') == '1' {\n        v := [f32(0.1), 0.2]\n        return v\n    }\n    return []f32{}\n}\n" > "${pos_15c}/src/model/ok_15c.v"
    if ! run_scan "${pos_15c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 15c (ES_DEMO_CHECK returning vector) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 15c (ES_DEMO_CHECK returning vector): GREEN"

    local sab_15d="${TMP_DIR}/sab_15d"
    cp -r "${clean}" "${sab_15d}"
    printf "module model\nfn f(batch LoadDryRunPlan, flag bool) {\n    if !batch.dry_run {\n        if flag && batch.dry_run {\n            println('dead')\n        }\n    }\n}\n" > "${sab_15d}/src/model/bad_15d.v"
    expect_sabotage_red "Sabotage 15d (nested && batch.dry_run inside !batch.dry_run)" "${sab_15d}" "CHECK 15d"
    local pos_15d="${TMP_DIR}/pos_15d"
    cp -r "${clean}" "${pos_15d}"
    printf "module model\nfn f(batch LoadDryRunPlan, flag bool) {\n    if !batch.dry_run {\n        if flag {\n            println('ok')\n        }\n    } else if batch.dry_run {\n        println('dry')\n    }\n}\n" > "${pos_15d}/src/model/ok_15d.v"
    if ! run_scan "${pos_15d}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive 15d (else if batch.dry_run after !batch.dry_run) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive 15d (else if batch.dry_run after !batch.dry_run): GREEN"

    # Shrink-only baseline ratchet proofs (CHECK 11 & CHECK 12 ONLY; never Checks 1-10, 13, 14).
    local base_pos="${TMP_DIR}/base_pos"
    cp -r "${clean}" "${base_pos}"
    mkdir -p "${base_pos}/scripts/gates/data"
    printf "module model\nstruct LegacyWo {\n    legacy_dropped int\n}\nfn (mut m LegacyWo) note(v int) {\n    m.legacy_dropped = v\n}\nstruct LegacyGate {\n    legacy_enable bool\n}\nfn (mut g LegacyGate) boot() {\n    if g.legacy_enable {\n        _ = open_legacy_store()\n    }\n}\n" > "${base_pos}/src/model/legacy.v"
    printf "CHECK 11|LegacyWo.legacy_dropped\nCHECK 12|src/model/legacy.v:legacy_enable\n" > "${base_pos}/scripts/gates/data/anti_facade_legacy_debt.baseline"
    if ! run_scan "${base_pos}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive baseline (matching CHECK 11/12 legacy debt) failed" >&2
        return 1
    fi
    echo "  [PASS] Positive baseline (exact-match CHECK 11 + CHECK 12 entries): GREEN"

    local base_sab_11="${TMP_DIR}/base_sab_11"
    cp -r "${base_pos}" "${base_sab_11}"
    printf "module model\nstruct NewWo {\n    fresh_dropped int\n}\nfn (mut m NewWo) note(v int) {\n    m.fresh_dropped = v\n}\n" > "${base_sab_11}/src/model/new_wo.v"
    expect_sabotage_red "Sabotage baseline-11 (unbaselined CHECK 11 hit)" "${base_sab_11}" "[NEW] CHECK 11|NewWo.fresh_dropped"

    local base_sab_12="${TMP_DIR}/base_sab_12"
    cp -r "${base_pos}" "${base_sab_12}"
    printf "module model\nstruct NewGate {\n    fresh_enable bool\n}\nfn (mut g NewGate) boot() {\n    if g.fresh_enable {\n        _ = open_fresh_store()\n    }\n}\n" > "${base_sab_12}/src/model/new_gate.v"
    expect_sabotage_red "Sabotage baseline-12 (unbaselined CHECK 12 hit)" "${base_sab_12}" "[NEW] CHECK 12|src/model/new_gate.v:fresh_enable"

    local base_sab_stale="${TMP_DIR}/base_sab_stale"
    cp -r "${base_pos}" "${base_sab_stale}"
    printf "CHECK 11|LegacyWo.legacy_dropped\nCHECK 11|Ghost.fixed_field\nCHECK 12|src/model/legacy.v:legacy_enable\n" > "${base_sab_stale}/scripts/gates/data/anti_facade_legacy_debt.baseline"
    expect_sabotage_red "Sabotage baseline-stale (fixed entry still in baseline)" "${base_sab_stale}" "[STALE-BASELINE] CHECK 11|Ghost.fixed_field"

    echo "VERDICT: SELF-TEST GREEN"
    return 0
}
