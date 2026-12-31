#!/usr/bin/env bash
# Scope: self-test harness for mutation_campaign.sh (suite resolution, discovery,
# COMPILE_ERR replacement draw, baseline-fail, coverage, and gate proofs).
# Sourced exclusively by mutation_campaign.sh when invoked with --self-test.
# Pure bash + POSIX tools (zero dynamic interpreters).

: "${MC_SELF_BIN:?MC_SELF_BIN must be set by mutation_campaign.sh}"

run_compile_err_replacement_selftest() {
    local rep_root="${SNAP_ROOT}/repl_selftest"
    local pos_repo="${rep_root}/pos_repo"
    local ce_repo="${rep_root}/ce_repo"
    local surv_repo="${rep_root}/surv_repo"
    mkdir -p "${pos_repo}/src/rep" "${ce_repo}/src/ce_only" "${surv_repo}/src/rep"

    cat > "${pos_repo}/v.mod" <<'VMOD'
Module {
    name: 'rep'
    version: '0.1.0'
}
VMOD
    cat > "${pos_repo}/src/rep/smart.v" <<'VSRC'
module rep

pub fn smart(a ?int) bool {
	if a != none && a > 0 {
		return true
	}
	return false
}
VSRC
    cat > "${pos_repo}/src/rep/smart_test.v" <<'VTEST'
module rep

fn test_smart() {
	assert smart(1)
	assert !smart(none)
	assert !smart(0)
}
VTEST

    # Find deterministic seed where candidate #1 is COMPILE_ERR (rel_ne/log_and)
    # and candidate #2 is valid (rel_gt).
    local disc_rep="${rep_root}/smart_disc.tsv"
    discover_mutants "${pos_repo}" "src/rep/smart.v" > "${disc_rep}"
    local cand_seed="" picked_seed="" k1="" k2=""
    for cand_seed in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        select_mutants_ranked "${disc_rep}" "${rep_root}/seed_${cand_seed}.tsv" "${cand_seed}" 2 all 0
        k1="$(LC_ALL=C awk -F '\t' 'NR==1 { print $4 }' "${rep_root}/seed_${cand_seed}.tsv")"
        k2="$(LC_ALL=C awk -F '\t' 'NR==2 { print $4 }' "${rep_root}/seed_${cand_seed}.tsv")"
        if [[ ( "${k1}" == "rel_ne" || "${k1}" == "log_and" ) && "${k2}" == "rel_gt" ]]; then
            picked_seed="${cand_seed}"
            break
        fi
    done
    if [[ -z "${picked_seed}" ]]; then
        echo "SELF-TEST FAIL [repl]: could not find seed placing COMPILE_ERR before rel_gt" >&2
        exit 1
    fi

    # Positive: candidate #1 is COMPILE_ERR, replacement #2 is valid & KILLED.
    local pos_out="${rep_root}/pos.jsonl" pos_log="" pos_rc=0
    pos_log="$(bash "${MC_SELF_BIN}" --repo "${pos_repo}" --file src/rep/smart.v --max-mutants 1 --jobs 1 --seed "${picked_seed}" --gate --out "${pos_out}" 2>&1)" || pos_rc=$?
    if [[ "${pos_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL [repl-positive]: expected rc=0, got rc=${pos_rc}: ${pos_log}" >&2
        exit 1
    fi
    local pos_stats=""
    pos_stats="$(jq -scr '[
        (map(select(.status=="KILLED"))|length),
        (map(select(.status=="SURVIVED"))|length),
        (map(select(.status=="COMPILE_ERR"))|length),
        length
    ] | @tsv' "${pos_out}")"
    if [[ "${pos_stats}" != $'1\t0\t1\t2' ]]; then
        echo "SELF-TEST FAIL [repl-positive]: expected killed=1 survived=0 compile_err=1 total=2, got '${pos_stats}'" >&2
        cat "${pos_out}" >&2
        exit 1
    fi
    if ! grep -q '(replaced: 1)' <<< "${pos_log}" || ! grep -q 'attempted=2 replaced=1' <<< "${pos_log}"; then
        echo "SELF-TEST FAIL [repl-positive]: scorecard/gate missing replaced=1: ${pos_log}" >&2
        exit 1
    fi
    printf '  repl-positive: PASS (seed=%s killed=1 survived=0 compile_err=1 replaced=1)\n' "${picked_seed}"

    # Sabotage 1: ALL candidates are COMPILE_ERR -> must still fail closed with zero_valid_mutants.
    cat > "${ce_repo}/v.mod" <<'VMOD'
Module {
    name: 'ce_only'
    version: '0.1.0'
}
VMOD
    cat > "${ce_repo}/src/ce_only/helper.v" <<'VSRC'
module ce_only

fn accept_int(x int) bool {
	return x >= 0
}
VSRC
    cat > "${ce_repo}/src/ce_only/only_ce.v" <<'VSRC'
module ce_only

pub fn only_ce(a ?int) bool {
	if a != none && accept_int(a) {
		return true
	}
	return false
}
VSRC
    cat > "${ce_repo}/src/ce_only/only_ce_test.v" <<'VTEST'
module ce_only

fn test_only_ce() {
	assert only_ce(1)
	assert !only_ce(none)
}
VTEST
    local ce_out="${rep_root}/ce.jsonl" ce_log="" ce_rc=0
    ce_log="$(bash "${MC_SELF_BIN}" --repo "${ce_repo}" --file src/ce_only/only_ce.v --max-mutants 1 --jobs 1 --seed 42 --gate --out "${ce_out}" 2>&1)" || ce_rc=$?
    if [[ "${ce_rc}" -eq 0 ]] || ! grep -q 'zero_valid_mutants' <<< "${ce_log}" || ! grep -q 'replaced=1' <<< "${ce_log}"; then
        echo "SELF-TEST FAIL [repl-sabotage-all-ce]: expected zero_valid_mutants and replaced=1 failure (rc=${ce_rc}): ${ce_log}" >&2
        exit 1
    fi
    local ce_stats=""
    ce_stats="$(jq -scr '[(map(select(.status=="KILLED"))|length),(map(select(.status=="COMPILE_ERR"))|length),length] | @tsv' "${ce_out}")"
    if [[ "${ce_stats}" != $'0\t2\t2' ]]; then
        echo "SELF-TEST FAIL [repl-sabotage-all-ce]: expected killed=0 compile_err=2 total=2, got '${ce_stats}'" >&2
        cat "${ce_out}" >&2
        exit 1
    fi
    printf '  repl-sabotage-all-ce: PASS (zero_valid_mutants fail-closed, compile_err=2, replaced=1)\n'

    # Sabotage 2: replacement candidate is valid & SURVIVED -> must fail closed, never replaced.
    cp -f "${pos_repo}/v.mod" "${surv_repo}/v.mod"
    cp -f "${pos_repo}/src/rep/smart.v" "${surv_repo}/src/rep/smart.v"
    cat > "${surv_repo}/src/rep/smart_test.v" <<'VTEST'
module rep

fn test_smart_weak() {
	assert smart(1)
	assert !smart(none)
}
VTEST
    local surv_out="${rep_root}/surv.jsonl" surv_log="" surv_rc=0
    surv_log="$(bash "${MC_SELF_BIN}" --repo "${surv_repo}" --file src/rep/smart.v --max-mutants 1 --jobs 1 --seed "${picked_seed}" --gate --out "${surv_out}" 2>&1)" || surv_rc=$?
    if [[ "${surv_rc}" -eq 0 ]] || ! grep -q 'survived=1' <<< "${surv_log}"; then
        echo "SELF-TEST FAIL [repl-sabotage-survived]: expected survived=1 failure (rc=${surv_rc}): ${surv_log}" >&2
        exit 1
    fi
    local surv_stats=""
    surv_stats="$(jq -scr '[(map(select(.status=="KILLED"))|length),(map(select(.status=="SURVIVED"))|length),(map(select(.status=="COMPILE_ERR"))|length),length] | @tsv' "${surv_out}")"
    if [[ "${surv_stats}" != $'0\t1\t1\t2' ]]; then
        echo "SELF-TEST FAIL [repl-sabotage-survived]: expected killed=0 survived=1 compile_err=1 total=2, got '${surv_stats}'" >&2
        cat "${surv_out}" >&2
        exit 1
    fi
    printf '  repl-sabotage-survived: PASS (survived=1 fail-closed, never replaced)\n'

    # Sabotage 3: initial candidate is valid & SURVIVED with --max-mutants 1 -> replaced=0, fails closed.
    local init_surv_seed=""
    for cand_seed in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        select_mutants_ranked "${disc_rep}" "${rep_root}/iseed_${cand_seed}.tsv" "${cand_seed}" 1 all 0
        k1="$(LC_ALL=C awk -F '\t' 'NR==1 { print $4 }' "${rep_root}/iseed_${cand_seed}.tsv")"
        if [[ "${k1}" == "rel_gt" ]]; then
            init_surv_seed="${cand_seed}"
            break
        fi
    done
    if [[ -z "${init_surv_seed}" ]]; then
        echo "SELF-TEST FAIL [repl-sabotage-init-survived]: could not find seed placing rel_gt first" >&2
        exit 1
    fi
    local is_out="${rep_root}/init_surv.jsonl" is_log="" is_rc=0
    is_log="$(bash "${MC_SELF_BIN}" --repo "${surv_repo}" --file src/rep/smart.v --max-mutants 1 --jobs 1 --seed "${init_surv_seed}" --gate --out "${is_out}" 2>&1)" || is_rc=$?
    if [[ "${is_rc}" -eq 0 ]] || ! grep -q 'survived=1' <<< "${is_log}" || ! grep -q 'replaced=0' <<< "${is_log}"; then
        echo "SELF-TEST FAIL [repl-sabotage-init-survived]: expected survived=1 and replaced=0 (rc=${is_rc}): ${is_log}" >&2
        exit 1
    fi
    local is_stats=""
    is_stats="$(jq -scr '[(map(select(.status=="KILLED"))|length),(map(select(.status=="SURVIVED"))|length),(map(select(.status=="COMPILE_ERR"))|length),length] | @tsv' "${is_out}")"
    if [[ "${is_stats}" != $'0\t1\t0\t1' ]]; then
        echo "SELF-TEST FAIL [repl-sabotage-init-survived]: expected killed=0 survived=1 compile_err=0 total=1, got '${is_stats}'" >&2
        cat "${is_out}" >&2
        exit 1
    fi
    printf '  repl-sabotage-init-survived: PASS (seed=%s total=1 survived=1 replaced=0)\n' "${init_surv_seed}"
}

run_self_test() {
    printf 'Running mutation_campaign.sh --self-test ...\n'
    local st_repo="${SNAP_ROOT}/repo"
    mkdir -p "${st_repo}/src/mut_smoke"
    cat > "${st_repo}/v.mod" <<'EOF'
Module {
    name: 'mut_smoke'
    version: '0.1.0'
}
EOF
    cat > "${st_repo}/src/mut_smoke/sample.v" <<'EOF'
module mut_smoke

import math

pub fn clamp_pos(x int) int {
	if x < 0 {
		return 0
	}
	if x > 10 {
		return 10
	}
	return x + 1
}

pub fn check_finite(v f64) !f64 {
	if math.is_nan(v) || !is_finite_f64(v) {
		return error('non-finite')
	}
	return v
}

pub fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}
EOF
    cat > "${st_repo}/src/mut_smoke/sample_test.v" <<'EOF'
module mut_smoke

import math

fn test_clamp_pos() {
	assert clamp_pos(-1) == 0
	assert clamp_pos(0) == 1
	assert clamp_pos(5) == 6
	assert clamp_pos(10) == 11
	assert clamp_pos(11) == 10
}

fn test_check_finite() {
	assert check_finite(1.5)! == 1.5
	mut threw_nan := false
	_ = check_finite(math.nan()) or {
		threw_nan = true
		0.0
	}
	assert threw_nan
	mut threw_inf := false
	_ = check_finite(math.inf(1)) or {
		threw_inf = true
		0.0
	}
	assert threw_inf
	assert !is_finite_f64(math.nan())
	assert !is_finite_f64(math.inf(1))
	assert is_finite_f64(2.0)
}
EOF

    cat > "${st_repo}/src/mut_smoke/other_test.v" <<'EOF'
module mut_smoke

fn test_other_unrelated() {
	assert 1 + 1 == 2
}
EOF

    # Verify stem-based suite resolution picks only sample_test.v and falls back cleanly.
    local resolved_line resolved_label resolved_args
    resolved_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/sample.v" "src/mut_smoke/other_test.v src/mut_smoke/sample_test.v" 1)"
    IFS=$'\t' read -r resolved_label resolved_args <<< "${resolved_line}"
    if [[ "${resolved_args}" != "src/mut_smoke/sample_test.v" ]]; then
        echo "SELF-TEST FAIL: expected stem match src/mut_smoke/sample_test.v, got: ${resolved_args}" >&2
        exit 1
    fi
    local fb_line fb_label fb_args
    fb_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/unmatched.v" "src/mut_smoke/other_test.v src/mut_smoke/sample_test.v" 1)"
    IFS=$'\t' read -r fb_label fb_args <<< "${fb_line}"
    if [[ "${fb_label}" != *"fallback(1/2)"* ]]; then
        echo "SELF-TEST FAIL: expected bounded fallback(1/2), got label=${fb_label} args=${fb_args}" >&2
        exit 1
    fi
    # Verify symbol-based suite resolution ranks distinct matched symbol count DESC,
    # breaking ties by byte size ascending (zero hardcoded filenames).
    printf 'module mut_smoke\n\npub fn unique_sym_probe_fn(x int) int {\n\treturn x + 1\n}\n\npub fn unique_sym_probe_two(x int) int {\n\treturn x * 2\n}\n' > "${st_repo}/src/mut_smoke/helper_mod.v"
    printf 'module mut_smoke\n\nfn test_one() {\n\tassert unique_sym_probe_fn(1) == 2\n}\n' > "${st_repo}/src/mut_smoke/a_one_sym_test.v"
    printf 'module mut_smoke\n\nfn test_sym_ref() {\n\tassert unique_sym_probe_fn(1) == 2\n\tassert unique_sym_probe_two(3) == 6\n}\n' > "${st_repo}/src/mut_smoke/z_sym_caller_test.v"
    local sym_line sym_label sym_args
    sym_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/helper_mod.v" "src/mut_smoke/a_one_sym_test.v src/mut_smoke/other_test.v src/mut_smoke/z_sym_caller_test.v" 1 "${st_repo}")"
    IFS=$'\t' read -r sym_label sym_args <<< "${sym_line}"
    if [[ "${sym_args}" != "src/mut_smoke/z_sym_caller_test.v src/mut_smoke/a_one_sym_test.v" ]]; then
        echo "SELF-TEST FAIL: expected ranked symbol matches (z_sym_caller_test.v first, then a_one_sym_test.v), got label=${sym_label} args=${sym_args}" >&2
        exit 1
    fi
    # Verify quoted route-literal matches rank ahead of unrelated tests.
    printf "module mut_smoke\n\npub fn dispatch_route(p string) bool {\n\treturn p == '/v1/probe/alpha' || p == '/v1/probe/beta'\n}\n" > "${st_repo}/src/mut_smoke/route_mod.v"
    printf "module mut_smoke\n\nfn test_route_hits() {\n\tassert '/v1/probe/alpha' != '/v1/probe/beta'\n}\n" > "${st_repo}/src/mut_smoke/z_route_caller_test.v"
    local rt_line rt_label rt_args
    rt_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/route_mod.v" "src/mut_smoke/other_test.v src/mut_smoke/z_route_caller_test.v" 1 "${st_repo}")"
    IFS=$'\t' read -r rt_label rt_args <<< "${rt_line}"
    if [[ "${rt_args}" != "src/mut_smoke/z_route_caller_test.v" ]]; then
        echo "SELF-TEST FAIL: expected route-literal match src/mut_smoke/z_route_caller_test.v, got label=${rt_label} args=${rt_args}" >&2
        exit 1
    fi
    # Verify equal-count byte-size ASC tie-break, src/model sym_cap=1, and grep rc=2 fail-closed.
    printf 'module mut_smoke\n\nfn test_tie_a() {\n\t// padding comment to make file larger\n\tassert unique_sym_probe_fn(1) == 2\n}\n' > "${st_repo}/src/mut_smoke/a_big_tie_test.v"
    printf 'module mut_smoke\n\nfn test_tie_b() {\n\tassert unique_sym_probe_fn(1) == 2\n}\n' > "${st_repo}/src/mut_smoke/z_small_tie_test.v"
    local tie_line tie_label tie_args
    tie_line="$(resolve_test_suite "src/mut_smoke" "src/mut_smoke/helper_mod.v" "src/mut_smoke/a_big_tie_test.v src/mut_smoke/z_small_tie_test.v" 1 "${st_repo}")"
    IFS=$'\t' read -r tie_label tie_args <<< "${tie_line}"
    if [[ "${tie_args}" != "src/mut_smoke/z_small_tie_test.v src/mut_smoke/a_big_tie_test.v" ]]; then
        echo "SELF-TEST FAIL: expected byte-size ASC tie-break (z_small_tie_test.v first), got args=${tie_args}" >&2
        exit 1
    fi
    mkdir -p "${st_repo}/src/model"
    printf 'module model\n\npub fn mdl_cap_probe(x int) int {\n\treturn x + 1\n}\n' > "${st_repo}/src/model/cap_mod.v"
    printf 'module model\n\nfn test_c1() {\n\tassert mdl_cap_probe(1) == 2\n}\n' > "${st_repo}/src/model/c1_test.v"
    printf 'module model\n\nfn test_c2() {\n\tassert mdl_cap_probe(2) == 3\n}\n' > "${st_repo}/src/model/c2_test.v"
    local mc_line mc_label mc_args
    mc_line="$(resolve_test_suite "src/model" "src/model/cap_mod.v" "src/model/c1_test.v src/model/c2_test.v" 2 "${st_repo}")"
    IFS=$'\t' read -r mc_label mc_args <<< "${mc_line}"
    if [[ "${mc_args}" != "src/model/c1_test.v" ]]; then
        echo "SELF-TEST FAIL: expected src/model sym_cap=1 (only c1_test.v), got args=${mc_args}" >&2
        exit 1
    fi
    local mg_dir="${SNAP_ROOT}/mock_grep"
    mkdir -p "${mg_dir}"
    printf '#!/usr/bin/env bash\necho "simulated grep error" >&2\nexit 2\n' > "${mg_dir}/grep"
    chmod +x "${mg_dir}/grep"
    local gr_rc=0 gr_out=""
    gr_out="$(PATH="${mg_dir}:${PATH}" resolve_test_suite "src/model" "src/model/cap_mod.v" "src/model/c1_test.v" 1 "${st_repo}" 2>&1)" || gr_rc=$?
    if [[ "${gr_rc}" -eq 0 ]] || [[ "${gr_out}" != *"grep failed (rc=2)"* ]]; then
        echo "SELF-TEST FAIL: simulated grep rc=2 did not fail closed (rc=${gr_rc}): ${gr_out}" >&2
        exit 1
    fi
    # Verify strict 5-line min/max equivalence check (positive skip + 3 sabotage emits).
    cat > "${st_repo}/src/mut_smoke/minmax_probe.v" <<'EOF'
module mut_smoke

pub fn clamp_equiv(top_n int, vocab int, c int, other int) int {
	a := if top_n > 20 {
		20
	} else if top_n > vocab {
		vocab
	} else {
		top_n
	}
	b := if top_n > vocab {
		vocab + 1
	} else {
		top_n
	}
	d := if top_n > vocab {
		vocab
	} else {
		other
	}
	e := if top_n == vocab {
		vocab
	} else {
		top_n
	}
	f := if top_n > vocab && c > 0 {
		vocab
	} else {
		top_n
	}
	return a + b + d + e + f
}
EOF
    local mm_tsv="${SNAP_ROOT}/minmax_disc.tsv"
    discover_mutants "${st_repo}" "src/mut_smoke/minmax_probe.v" > "${mm_tsv}"
    if grep -qE $'\t6\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: equivalent 5-line clamp at line 6 was not skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi
    if ! grep -qE $'\t11\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: sabotage then_v=vocab+1 (line 11) was skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi
    if ! grep -qE $'\t16\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: sabotage else_v=other (line 16) was skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi
    if ! grep -qE $'\t21\trel_eq\t' "${mm_tsv}" || ! grep -qE $'\t26\tlog_and\t' "${mm_tsv}" || ! grep -qE $'\t26\trel_gt\t' "${mm_tsv}"; then
        echo "SELF-TEST FAIL: sabotage rel_eq (line 21) or compound log_and/rel_gt (line 26) was skipped" >&2
        cat "${mm_tsv}" >&2
        exit 1
    fi

    # Verify void-Result (`!`) function/closure scope tracking and persistent V lexer.
    mkdir -p "${st_repo}/src/mut_probe"
    cat > "${st_repo}/src/mut_probe/void_result_probe.v" <<'EOF'
module mut_probe

fn C.probe_extern_fn(x int) int

fn C.reg_cb(
	fn (int) !
) int

type ProbeCbAlias = fn (int) !

type MultiAny =
	fn (int) !
	| fn (int) int

type AnyFn = fn (int) int | fn (int) !

struct Foo {}

const top_void_closure = fn (x int) ! {
	if x < 0 {
		return error('top const void closure')
	}
}

pub fn void_with_tricky_lex(m map[string]string, v AnyFn) ! {
	multi := 'line1
}
line3'
	raw_s := r'a\' // }
	interp := 'val=${m['k'] or { '}' }}'
	/* /* nested block comment */ } */
	ch := `{`
	_ = ch // }
	_ = multi
	_ = raw_s
	_ = interp
	non_void_cb := fn (a int) !int {
		if a < 0 {
			return error('nested non-void closure inside void fn')
		}
		return a
	}
	_ = non_void_cb(1) or { 0 }
	if v is fn (int) int {
		return error('inside is fn (int) int branch')
	}
	match v {
		fn (int) int {
			return error('inside match fn (int) int arm')
		}
		else {}
	}
	my_fn := 1
	fn_name := 2
	_ = my_fn + fn_name
	if my_fn < 0 {
		return error('multiline line1
line2')
	}
	return error('after tricky lex in void fn')
}

pub fn non_void_with_traps(v AnyFn, x int) !int {
	if v is fn (int) ! {
		return error('non-void after is fn (int) !')
	}
	_ = v as fn (int) !
	_ = []fn (int) !{}
	_ = map[string]fn (int) !{}
	match v {
		fn (int) ! {
			return error('non-void inside match fn (int) ! arm')
		}
		int, fn (int) ! {
			return error('non-void inside multi-type match arm')
		}
		else {}
	}
	if v ==
		fn (int) ! {
		return error('non-void inside multiline eq comparison')
	}
	inner_void_cb := fn [x] (y int) ! {
		if x + y < 0 {
			return error('capture-list void closure inside !int fn')
		}
	}
	inner_void_cb(1)!
	if x == 99 { return error('inline guard drop still works in !int') }
	return error('outer !int fn must not emit silent_err_flip')
}

pub fn make_void_closure() fn (int) ! {
	return
		fn (x int) ! {
			if x < 0 {
				return error('newline return void closure')
			}
		}
}

pub fn (mut f Foo) bar() ! {
	return error('method receiver void result')
}

pub fn Foo.create() ! {
	return error('static type method void result')
}

pub fn g[T](x T) ! {
	_ = x
	return error('generic void result')
}

// Synthetic parser-only probes: one-line void fn must pop its scope on the same line
// so the immediately following non-void `!int` function `baz` does not inherit void state.
fn void_one_liner() ! { _ = 1 }

fn baz() !int {
	return error('baz is !int after void_one_liner')
}
EOF
    local vr_tsv="${SNAP_ROOT}/void_result_disc.tsv"
    discover_mutants "${st_repo}" "src/mut_probe/void_result_probe.v" > "${vr_tsv}"
    local vr_line
    for vr_line in 21 45 49 60 85 97 103 107 112; do
        if ! grep -qE $'\t'"${vr_line}"$'\tsilent_err_flip\t' "${vr_tsv}"; then
            echo "SELF-TEST FAIL: expected silent_err_flip on void_result_probe.v:${vr_line}" >&2
            cat "${vr_tsv}" >&2
            exit 1
        fi
    done
    for vr_line in 39 57 65 72 75 81 89 90 120; do
        if grep -qE $'\t'"${vr_line}"$'\tsilent_err_flip\t' "${vr_tsv}"; then
            echo "SELF-TEST FAIL: unexpected silent_err_flip on void_result_probe.v:${vr_line}" >&2
            cat "${vr_tsv}" >&2
            exit 1
        fi
    done
    if ! grep -qE $'\t89\tsilent_err_drop\t' "${vr_tsv}"; then
        echo "SELF-TEST FAIL: expected silent_err_drop on void_result_probe.v:89" >&2
        cat "${vr_tsv}" >&2
        exit 1
    fi

    # 1. Verify clean baseline passes.
    local base_rc=0
    (
        cd "${st_repo}"
        VTMP="${SNAP_ROOT}/.base_vtmp" V3CACHE="${SNAP_ROOT}/.base_vcache" \
            timeout -k 2 "${TIMEOUT_SEC}" "${V_BIN}" -cc tcc -enable-globals -path "src:tools:@vlib:@vmodules" \
            test -timeout "${TIMEOUT_SEC}" src/mut_smoke/sample_test.v
    ) > "${SNAP_ROOT}/baseline.log" 2>&1 || base_rc=$?
    if [[ "${base_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL: baseline test failed (rc=${base_rc})" >&2
        cat "${SNAP_ROOT}/baseline.log" >&2
        exit 1
    fi
    printf '  baseline: PASS\n'

    # 2. Discover and run mutants.
    local disc_tsv="${SNAP_ROOT}/discovered.tsv"
    local sel_raw="${SNAP_ROOT}/selected_raw.tsv"
    local sel_tsv="${SNAP_ROOT}/selected.tsv"
    discover_mutants "${st_repo}" "src/mut_smoke/sample.v" > "${disc_tsv}"
    local disc_count
    disc_count="$(wc -l < "${disc_tsv}" | tr -d ' ')"
    if [[ "${disc_count}" -lt 1 ]]; then
        echo "SELF-TEST FAIL: expected >= 1 discovered mutant" >&2
        exit 1
    fi

    select_mutants "${disc_tsv}" "${sel_raw}" "${SEED}" 4
    : > "${sel_tsv}"
    while IFS=$'\t' read -r mid rel_file line_num kind before_tok after_tok; do
        local st_suite_line st_slabel st_sargs
        st_suite_line="$(resolve_test_suite "src/mut_smoke" "${rel_file}" "src/mut_smoke/other_test.v src/mut_smoke/sample_test.v" 1)"
        IFS=$'\t' read -r st_slabel st_sargs <<< "${st_suite_line}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${mid}" "${rel_file}" "${line_num}" "${kind}" "${before_tok}" "${after_tok}" "${st_slabel}" "${st_sargs}" \
            >> "${sel_tsv}"
    done < "${sel_raw}"
    local sel_count
    sel_count="$(wc -l < "${sel_tsv}" | tr -d ' ')"

    {
        printf 'V_BIN=%q\n' "${V_BIN}"
        printf 'TIMEOUT_SEC=%q\n' "${TIMEOUT_SEC}"
    } > "${SNAP_ROOT}/config.env"

    cut -f1 "${sel_tsv}" | xargs -r -P "${JOBS}" -n 1 \
        bash "${MC_SELF_BIN}" --_run-one "${SNAP_ROOT}"

    local st_out="${SNAP_ROOT}/self_test_report.jsonl"
    local -a _st_res=()
    shopt -s nullglob
    _st_res=("${SNAP_ROOT}/results/"*.jsonl)
    shopt -u nullglob
    if [[ "${#_st_res[@]}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: zero mutant result files produced" >&2
        exit 1
    fi
    cat "${_st_res[@]}" > "${st_out}"
    print_scorecard "${st_out}" "${disc_count}" "${sel_count}"

    local killed_cnt
    killed_cnt="$(jq -sc 'map(select(.status == "KILLED")) | length' "${st_out}")"
    if [[ "${killed_cnt}" -lt 1 ]]; then
        echo "SELF-TEST FAIL: expected >= 1 KILLED mutant, got ${killed_cnt}" >&2
        cat "${st_out}" >&2
        exit 1
    fi

    # 3. Gate positive + sabotage proofs: killed mutant passes, survivor / compile-err /
    # timeout-only reports fail closed, and zero executed mutants fail closed.
    local gp_out="${SNAP_ROOT}/gate_pos.jsonl"
    local gs_surv="${SNAP_ROOT}/gate_surv.jsonl"
    local gs_comp="${SNAP_ROOT}/gate_comp.jsonl"
    local gs_time="${SNAP_ROOT}/gate_time.jsonl"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"KILLED",elapsed_ms:5,suite:"s"}' > "${gp_out}"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"SURVIVED",elapsed_ms:5,suite:"s"}' > "${gs_surv}"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"COMPILE_ERR",elapsed_ms:5,suite:"s"}' > "${gs_comp}"
    jq -cn '{id:1,file:"src/mut_smoke/sample.v",line:1,kind:"rel_gt",before:" > ",after:" >= ",status:"TIMEOUT",elapsed_ms:5,suite:"s"}' > "${gs_time}"
    local gate_saved_min_killed="${GATE_MIN_KILLED}" gate_saved_max_surv="${GATE_MAX_SURVIVED}" gate_saved_pct="${GATE_MIN_KILL_PCT}"
    GATE_MIN_KILLED=1
    GATE_MAX_SURVIVED=0
    GATE_MIN_KILL_PCT="50"
    local gate_pos_rc=0 gate_pos_out="" gate_sab_rc=0 gate_sab_out=""
    gate_pos_out="$(apply_mutation_gate "${gp_out}" 1 1 2>&1)" || gate_pos_rc=$?
    if [[ "${gate_pos_rc}" -ne 0 ]] || ! grep -q '^\[PASS\] mutation gate:' <<< "${gate_pos_out}"; then
        echo "SELF-TEST FAIL: gate positive proof (one killed mutant) failed (rc=${gate_pos_rc})" >&2
        printf '%s\n' "${gate_pos_out}" >&2
        exit 1
    fi
    for gate_sab_file in "${gs_surv}" "${gs_comp}" "${gs_time}"; do
        gate_sab_rc=0
        gate_sab_out="$(apply_mutation_gate "${gate_sab_file}" 1 1 2>&1)" || gate_sab_rc=$?
        if [[ "${gate_sab_rc}" -ne 1 ]] || ! grep -q '^\[FAIL\] mutation gate:' <<< "${gate_sab_out}"; then
            echo "SELF-TEST FAIL: gate sabotage proof failed for ${gate_sab_file##*/} (rc=${gate_sab_rc})" >&2
            printf '%s\n' "${gate_sab_out}" >&2
            exit 1
        fi
    done
    gate_sab_rc=0
    gate_sab_out="$(apply_mutation_gate "${gp_out}" 0 0 2>&1)" || gate_sab_rc=$?
    if [[ "${gate_sab_rc}" -ne 1 ]] || ! grep -q 'zero_executed_mutants' <<< "${gate_sab_out}"; then
        echo "SELF-TEST FAIL: gate sabotage proof (zero executed mutants) did not fail closed (rc=${gate_sab_rc})" >&2
        printf '%s\n' "${gate_sab_out}" >&2
        exit 1
    fi
    GATE_MIN_KILLED="${gate_saved_min_killed}"
    GATE_MAX_SURVIVED="${gate_saved_max_surv}"
    GATE_MIN_KILL_PCT="${gate_saved_pct}"

    local _to_bad="" _to_rc=0 _to_out=""
    for _to_bad in 29 31 18446744073709551616; do
        _to_rc=0
        _to_out="$(bash "${MC_SELF_BIN}" --timeout "${_to_bad}" 2>&1)" || _to_rc=$?
        if [[ "${_to_rc}" -ne 2 ]] || ! grep -q "FATAL: --timeout ${_to_bad}" <<< "${_to_out}"; then
            echo "SELF-TEST FAIL: --timeout ${_to_bad} did not fail closed with rc=2 (rc=${_to_rc}): ${_to_out}" >&2
            exit 1
        fi
    done

    # 4. Non-self-test baseline-failure sabotage + coverage filter (abs SF, TSV 0-hit, 0-kept fail) + AOR anchor + selective4.
    local cov_f="${SNAP_ROOT}/cov.info" cov_out="${SNAP_ROOT}/cov_disc.tsv" rk_out="${SNAP_ROOT}/rk_disc.tsv"
    printf 'SF:%s/src/mut_smoke/sample.v\nDA:6,3\nDA:9,0\nend_of_record\n' "${st_repo}" > "${cov_f}"
    filter_mutants_by_coverage "${cov_f}" "${st_repo}" "${disc_tsv}" "${cov_out}"
    if ! awk -F '\t' '$2 != 6 { exit 1 }' "${cov_out}" || [[ ! -s "${cov_out}" ]]; then
        echo "SELF-TEST FAIL: abs-path LCOV coverage filter did not keep strictly line 6" >&2; exit 1
    fi
    printf 'src/mut_smoke/sample.v\t6\t2\nsrc/mut_smoke/sample.v\t9\t0\n' > "${SNAP_ROOT}/cov.tsv"
    filter_mutants_by_coverage "${SNAP_ROOT}/cov.tsv" "${st_repo}" "${disc_tsv}" "${cov_out}"
    if ! awk -F '\t' '$2 != 6 { exit 1 }' "${cov_out}" || [[ ! -s "${cov_out}" ]]; then
        echo "SELF-TEST FAIL: TSV 0-hit coverage filter failed" >&2; exit 1
    fi
    printf 'src/mut_smoke/sample.v\t999\t1\n' > "${SNAP_ROOT}/cov_none.tsv"
    if filter_mutants_by_coverage "${SNAP_ROOT}/cov_none.tsv" "${st_repo}" "${disc_tsv}" "${cov_out}" 2>/dev/null; then
        echo "SELF-TEST FAIL: 0-kept coverage filter did not fail closed" >&2; exit 1
    fi
    printf 'module mut_smoke\npub fn aor_probe(a int, b int) int {\n\treturn a + b + 1 - 2\n}\n' > "${st_repo}/src/mut_smoke/aor_probe.v"
    discover_mutants "${st_repo}" "src/mut_smoke/aor_probe.v" > "${SNAP_ROOT}/aor_disc.tsv"
    if ! grep -qE $'\tarith_add\t \+ 1 \t - 1 ' "${SNAP_ROOT}/aor_disc.tsv" || ! grep -qE $'\tarith_sub\t - 2\t \+ 2' "${SNAP_ROOT}/aor_disc.tsv"; then
        echo "SELF-TEST FAIL: AOR independent anchored + 1 / - 2 discovery failed" >&2; cat "${SNAP_ROOT}/aor_disc.tsv" >&2; exit 1
    fi
    select_mutants_ranked "${disc_tsv}" "${rk_out}" 42 2 selective4 1
    if [[ "$(wc -l < "${rk_out}" | tr -d ' ')" -lt 1 ]]; then
        echo "SELF-TEST FAIL: selective4 impact rank emitted 0 mutants" >&2; exit 1
    fi
    local bad_repo="${SNAP_ROOT}/bad_repo"
    mkdir -p "${bad_repo}/src/bad_pkg"
    printf "Module { name: 'bad_pkg' version: '0.1.0' }\n" > "${bad_repo}/v.mod"
    printf 'module bad_pkg\npub fn f(x int) int {\n\tif x > 0 { return 1 }\n\treturn 0\n}\n' > "${bad_repo}/src/bad_pkg/f.v"
    printf 'module bad_pkg\nfn test_broken() { assert f(1) == 999 }\n' > "${bad_repo}/src/bad_pkg/f_test.v"
    local bl_rc=0 bl_out=""
    bl_out="$(bash "${MC_SELF_BIN}" --repo "${bad_repo}" --file src/bad_pkg/f.v --max-mutants 1 --jobs 1 --out "${SNAP_ROOT}/bad.jsonl" 2>&1)" || bl_rc=$?
    if [[ "${bl_rc}" -eq 0 ]] || ! grep -q 'baseline suite failed before mutation' <<< "${bl_out}"; then
        echo "SELF-TEST FAIL: non-self-test broken baseline did not fail closed (rc=${bl_rc}): ${bl_out}" >&2; exit 1
    fi

    run_prefer_diff_selftest
    run_compile_err_replacement_selftest
    printf 'SELF-TEST PASS: baseline clean, %s mutant(s) killed, repl-draw + non-self-test baseline-fail + cov-filter + selective4 + gate positive/sabotage GREEN (%s)\n' "${killed_cnt}" "${SNAP_ROOT}"
}
