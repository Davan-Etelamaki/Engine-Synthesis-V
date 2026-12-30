// Scope: Integration regression proofs for /v1/decisions repeat and prefix-hit logits contracts.
// Targets: resolve_single_candidate_logits, extract_candidate_logits_for_ids,
// nemochonk.extract_batch_candidate_logits_f32, run_decision_logits, handle_openai_decisions,
// Scheduler.step_batch terminal outcomes, and build_batch_forward_fn mixed/error routing.
// Invariants: fail-closed finiteness/OOB/shape checks, HTTP 400 vs 500 mapping, zero faulted_jobs
// on invalid_candidate_token_ids, decision draft exclusion, and forward_verify error preservation.
module integration

import config
import draft.store
import json2
import kv.core
import loader.manifest
import math
import model.nemochonk
import model.qwen4
import net.http
import scheduler.core as sched_core
import server.http as srv_http
import server.infra
import server.protocols.openai
import storage
import sys.telemetry
import tokenizer

@[heap]
struct DecisionFwdSpy {
mut:
	calls       int
	fail_job_id int
	fail_msg    string
	draft_lens  []int
}

fn new_dec_test_handler(served string, page_size int, forward_fn sched_core.ForwardFn) srv_http.Handler {
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		served_name: served
		page_size:   page_size
		chunk_size:  page_size * 4
	})
	mut pt := core.new_page_table(64, page_size, true, true)
	mut h := srv_http.new_handler(mut cfg_store, mut pt, server_http_opts_for_dec(forward_fn))
	h.bind_handler_callbacks()
	return h
}

fn server_http_opts_for_dec(forward_fn sched_core.ForwardFn) srv_http.ServerOptions {
	return srv_http.ServerOptions{
		dry_run:    true
		forward_fn: forward_fn
	}
}

fn dec_json_req(body string) http.Request {
	return http.Request{
		method: .post
		url:    '/v1/decisions'
		data:   body
	}
}

fn test_resolve_single_candidate_logits_contracts() {
	req_ids := [u32(10), u32(25)]
	// (1) batch_candidate_logits is authoritative when present.
	got_batch := srv_http.resolve_single_candidate_logits([f32(99.0), f32(88.0)], [
		[f32(1.5), f32(-2.5)],
	], req_ids, false, 64) or { panic('expected batch logits to succeed: ${err}') }
	assert got_batch == [f32(1.5), f32(-2.5)]

	// (2) Mismatched batch row length MUST NOT fall through to res_cand.
	mut mismatch_err := ''
	_ = srv_http.resolve_single_candidate_logits([f32(1.0), f32(2.0)], [
		[f32(1.0)],
	], req_ids, false, 64) or {
		mismatch_err = err.msg()
		[]f32{}
	}
	assert mismatch_err.contains('mismatch'), 'expected batch len mismatch, got: ${mismatch_err}'

	// (3) NemoChonk res_cand is strictly full-vocab sized and rejects vocab<=0 or len!=vocab.
	mut nc_full := []f32{len: 32, init: f32(-5.0)}
	nc_full[10] = f32(2.25)
	nc_full[25] = f32(-0.75)
	got_nc := srv_http.resolve_single_candidate_logits(nc_full, [][]f32{}, req_ids, true, 32) or {
		panic('expected nemochonk full-vocab logits to succeed: ${err}')
	}
	assert got_nc == [f32(2.25), f32(-0.75)]

	mut nc_bad_vocab_err := ''
	_ = srv_http.resolve_single_candidate_logits(nc_full, [][]f32{}, req_ids, true, 0) or {
		nc_bad_vocab_err = err.msg()
		[]f32{}
	}
	assert nc_bad_vocab_err.contains('does not match vocab size'), 'got: ${nc_bad_vocab_err}'

	mut nc_bad_len_err := ''
	_ = srv_http.resolve_single_candidate_logits([f32(1.0), f32(2.0)], [][]f32{}, req_ids, true,
		32) or {
		nc_bad_len_err = err.msg()
		[]f32{}
	}
	assert nc_bad_len_err.contains('does not match vocab size'), 'got: ${nc_bad_len_err}'

	mut nc_oob_err := ''
	_ = srv_http.resolve_single_candidate_logits(nc_full, [][]f32{}, [u32(32)], true, 32) or {
		nc_oob_err = err.msg()
		[]f32{}
	}
	assert nc_oob_err.contains('out of range'), 'got: ${nc_oob_err}'

	// (4) Empty req_ids and empty logits fail closed.
	mut empty_ids_err := ''
	_ = srv_http.resolve_single_candidate_logits(nc_full, [][]f32{}, []u32{}, false, 32) or {
		empty_ids_err = err.msg()
		[]f32{}
	}
	assert empty_ids_err.contains('must not be empty'), 'got: ${empty_ids_err}'
	mut empty_logits_err := ''
	_ = srv_http.resolve_single_candidate_logits([]f32{}, [][]f32{}, req_ids, false, 32) or {
		empty_logits_err = err.msg()
		[]f32{}
	}
	assert empty_logits_err.contains('unavailable'), 'got: ${empty_logits_err}'

	// (5) Non-finite values (NaN, +Inf, -Inf) fail closed across all 3 extract paths.
	non_finite := [f32(math.nan()), f32(math.inf(1)), f32(math.inf(-1))]
	for bad_val in non_finite {
		mut full_bad := [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
		full_bad[1] = bad_val
		mut full_err := ''
		_ = srv_http.extract_candidate_logits_for_ids(full_bad, [u32(0), u32(1)], map[u32]int{},
			0, true) or {
			full_err = err.msg()
			[]f32{}
		}
		assert full_err.contains('non-finite'), 'full-vocab path err=${full_err} for ${bad_val}'

		mut map_err := ''
		_ = srv_http.extract_candidate_logits_for_ids([f32(1.0), bad_val], [u32(10), u32(25)], {
			u32(10): 0
			u32(25): 1
		}, 2, false) or {
			map_err = err.msg()
			[]f32{}
		}
		assert map_err.contains('non-finite'), 'packed map path err=${map_err} for ${bad_val}'

		mut direct_packed_err := ''
		_ = srv_http.extract_candidate_logits_for_ids([f32(1.0), bad_val], [u32(10), u32(25)],
			map[u32]int{}, 2, false) or {
			direct_packed_err = err.msg()
			[]f32{}
		}
		assert direct_packed_err.contains('non-finite'), 'packed direct path err=${direct_packed_err} for ${bad_val}'

		mut unmapped_err := ''
		_ = srv_http.extract_candidate_logits_for_ids([f32(1.0), bad_val], [u32(10), u32(25)],
			map[u32]int{}, 0, false) or {
			unmapped_err = err.msg()
			[]f32{}
		}
		assert unmapped_err.contains('non-finite'), 'unmapped direct path err=${unmapped_err} for ${bad_val}'
	}
}

fn test_nemochonk_extract_batch_candidate_logits_f32() {
	// Valid bsz=2 (forward_batch_last) and rows=4 (forward_batch) shapes.
	mut logits_2 := []f32{len: 2 * 6, init: f32(0.0)}
	logits_2[1] = f32(1.25)
	logits_2[4] = f32(-2.5)
	logits_2[6 + 1] = f32(3.75)
	logits_2[6 + 4] = f32(0.5)
	out_2 := nemochonk.extract_batch_candidate_logits_f32(logits_2, 2, 6, [u32(1), u32(4)]) or {
		panic('valid bsz=2 extraction failed: ${err}')
	}
	assert out_2.len == 2
	assert out_2[0] == [f32(1.25), f32(-2.5)]
	assert out_2[1] == [f32(3.75), f32(0.5)]

	mut logits_4 := []f32{len: 4 * 5, init: f32(0.0)}
	logits_4[3 * 5 + 2] = f32(7.0)
	out_4 := nemochonk.extract_batch_candidate_logits_f32(logits_4, 4, 5, [u32(2)]) or {
		panic('valid rows=4 extraction failed: ${err}')
	}
	assert out_4.len == 4
	assert out_4[3] == [f32(7.0)]

	// Empty candidate list returns empty matrix.
	empty_out := nemochonk.extract_batch_candidate_logits_f32(logits_2, 2, 6, []u32{}) or {
		panic('empty cand_ids failed: ${err}')
	}
	assert empty_out.len == 0

	// Invalid dims, truncated logits, and OOB token IDs fail closed.
	mut bad_rows_err := ''
	_ = nemochonk.extract_batch_candidate_logits_f32(logits_2, 0, 6, [u32(1)]) or {
		bad_rows_err = err.msg()
		[][]f32{}
	}
	assert bad_rows_err.contains('invalid dims'), 'got: ${bad_rows_err}'
	mut bad_vocab_err := ''
	_ = nemochonk.extract_batch_candidate_logits_f32(logits_2, 2, 0, [u32(1)]) or {
		bad_vocab_err = err.msg()
		[][]f32{}
	}
	assert bad_vocab_err.contains('invalid dims'), 'got: ${bad_vocab_err}'
	mut trunc_err := ''
	_ = nemochonk.extract_batch_candidate_logits_f32(logits_2[..11], 2, 6, [u32(1)]) or {
		trunc_err = err.msg()
		[][]f32{}
	}
	assert trunc_err.contains('logits len'), 'got: ${trunc_err}'
	mut oob_err := ''
	_ = nemochonk.extract_batch_candidate_logits_f32(logits_2, 2, 6, [u32(6)]) or {
		oob_err = err.msg()
		[][]f32{}
	}
	assert oob_err.contains('out of range'), 'got: ${oob_err}'
	mut sign_oob_err := ''
	_ = nemochonk.extract_batch_candidate_logits_f32(logits_2, 2, 6, [u32(0x8000_0000)]) or {
		sign_oob_err = err.msg()
		[][]f32{}
	}
	assert sign_oob_err.contains('out of range'), 'got: ${sign_oob_err}'
}

fn test_decisions_repeat_memo_radix_and_question_types() {
	mut spy := &DecisionFwdSpy{}
	fwd := fn [mut spy] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		spy.calls++
		if inp.is_prefill {
			if spy.fail_job_id == 2 {
				return sched_core.ForwardVerifyOutput{
					finished:    true
					fault_stage: 'invalid_candidate_token_ids'
					error_msg:   spy.fail_msg
				}
			}
			return sched_core.ForwardVerifyOutput{}
		}
		if spy.fail_job_id > 0 {
			return sched_core.ForwardVerifyOutput{
				finished:    true
				fault_stage: 'forward_verify'
				error_msg:   spy.fail_msg
			}
		}
		return sched_core.ForwardVerifyOutput{
			next_token: u32(1)
			finished:   true
		}
	}
	mut h := new_dec_test_handler('dec-test-model', 64, fwd)
	mut sched_ptr := h.sched
	if h.owner != unsafe { nil } {
		h.owner.run_barrier(fn [mut sched_ptr] () {
			sched_ptr.gdn_milestones.configure_slabs(8, 64, 32)
			sched_ptr.on_snapshot_milestone = fn (_ int, _ voidptr, _ voidptr) !([]i64, int) {
				return []i64{}, 0
			}
			sched_ptr.on_restore_milestone = fn (_ int, _ voidptr, _ voidptr, _ []i64, _ int) ! {}
		})
	} else {
		h.sched.gdn_milestones.configure_slabs(8, 64, 32)
		h.sched.on_snapshot_milestone = fn (_ int, _ voidptr, _ voidptr) !([]i64, int) {
			return []i64{}, 0
		}
		h.sched.on_restore_milestone = fn (_ int, _ voidptr, _ voidptr, _ []i64, _ int) ! {}
	}
	defer {
		h.sched.gdn_milestones.free_slabs()
	}
	defer {
		h.close_resources()
	}

	mut shared_in := ''
	for i := 0; i < 36; i++ {
		shared_in += 'Distributed ledger shard consistency verification block number ${i} confirms monotonic epochs. '
	}
	pred_body := '{"model":"dec-test-model","input":"${shared_in}","questions":[{"type":"predicate","name":"is_ok","instructions":"Is consistency confirmed?"}]}'
	choice_body := '{"model":"dec-test-model","input":"${shared_in}","questions":[{"type":"choice","name":"topic","instructions":"Pick topic.","choices":["consensus","cooking","music"]}]}'
	score_body := '{"model":"dec-test-model","input":"${shared_in}","questions":[{"type":"score","name":"rigor","instructions":"Rate rigor.","levels":["low","mid","high"]}]}'

	// Cold predicate run populates both branch_memo and live RadixTree.
	r1 := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(pred_body))
	assert r1.status_code == 200
	assert h.branch_memo.stats().misses == 1
	assert h.branch_memo.stats().hits == 0

	// Warm repeat hits branch_memo and returns identical JSON payload.
	r2 := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(pred_body))
	assert r2.status_code == 200
	assert h.branch_memo.stats().hits == 1
	j1 := (json2.decode[json2.Any](r1.body) or { panic('bad r1 json') }).as_map()
	j2 := (json2.decode[json2.Any](r2.body) or { panic('bad r2 json') }).as_map()
	a1 := j1['answers'] or { panic('missing r1 answers') }
	a2 := j2['answers'] or { panic('missing r2 answers') }
	assert a1.json_str() == a2.json_str()

	// Clear branch_memo only; repeat MUST hit live RadixTree (cached_tokens > 0).
	h.branch_memo.clear()
	r3 := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(pred_body))
	assert r3.status_code == 200
	j3 := (json2.decode[json2.Any](r3.body) or { panic('bad r3 json') }).as_map()
	a3 := j3['answers'] or { panic('missing r3 answers') }
	assert a3.json_str() == a1.json_str()
	u3 := (j3['usage'] or { panic('missing r3 usage') }).as_map()
	ud3 := (u3['input_tokens_details'] or { panic('missing r3 input_tokens_details') }).as_map()
	cached_r3 := (ud3['cached_tokens'] or { panic('missing r3 cached_tokens') }).int()
	assert cached_r3 > 0, 'expected RadixTree cached_tokens > 0 after branch_memo clear, got ${cached_r3}'

	// Shared-prefix choice and score MUST also hit live RadixTree (cached_tokens > 0).
	rc := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(choice_body))
	assert rc.status_code == 200
	jc := (json2.decode[json2.Any](rc.body) or { panic('bad rc json') }).as_map()
	uc := (jc['usage'] or { panic('missing rc usage') }).as_map()
	udc := (uc['input_tokens_details'] or { panic('missing rc input_tokens_details') }).as_map()
	cached_rc := (udc['cached_tokens'] or { panic('missing rc cached_tokens') }).int()
	assert cached_rc > 0, 'expected choice cached_tokens > 0, got ${cached_rc}'

	rs := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(score_body))
	assert rs.status_code == 200
	js := (json2.decode[json2.Any](rs.body) or { panic('bad rs json') }).as_map()
	us := (js['usage'] or { panic('missing rs usage') }).as_map()
	uds := (us['input_tokens_details'] or { panic('missing rs input_tokens_details') }).as_map()
	cached_rs := (uds['cached_tokens'] or { panic('missing rs cached_tokens') }).int()
	assert cached_rs > 0, 'expected score cached_tokens > 0, got ${cached_rs}'

	// run_decision_logits must propagate fault finish_reason instead of masking as got 0.
	spy.fail_job_id = 1
	spy.fail_msg = 'boom_fault'
	mut fault_err := ''
	if _, _, _, _ := h.run_decision_logits('fault test prompt', [u32(1), u32(2)]) {
		assert false, 'expected run_decision_logits to fail on faulted request'
	} else {
		fault_err = err.msg()
	}
	assert fault_err.contains('fault'), 'expected fault finish_reason propagation, got: ${fault_err}'
	assert !fault_err.contains('got 0'), 'must not mask fault as unavailable logits: ${fault_err}'

	// run_decision_logits must preserve o.error_msg on finish_reason=='error' (prefill path).
	spy.fail_job_id = 2
	spy.fail_msg = 'candidate token id 99999 out of range for vocab size 1000'
	mut oob_err := ''
	if _, _, _, _ := h.run_decision_logits('oob prefill prompt', [u32(1), u32(2)]) {
		assert false, 'expected run_decision_logits to fail on invalid_candidate_token_ids'
	} else {
		oob_err = err.msg()
	}
	assert oob_err == 'candidate token id 99999 out of range for vocab size 1000', 'got: ${oob_err}'
	spy.fail_job_id = 0

	// HTTP 400 vs 500 error boundary in openai_decisions.v.
	h.branch_memo.clear()
	h.openai_st.run_decision_logits_fn = fn (_ string, _ []u32) !([]f32, int, int, int) {
		return error('candidate token id 99999 out of range for vocab size 1000')
	}
	r_400_oob := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(pred_body))
	assert r_400_oob.status_code == 400
	assert r_400_oob.body.contains('invalid_request_error')
	assert r_400_oob.body.contains('invalid_value')

	h.openai_st.run_decision_logits_fn = fn (_ string, _ []u32) !([]f32, int, int, int) {
		return error('candidate_token_ids must not be empty')
	}
	r_400_empty := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(pred_body))
	assert r_400_empty.status_code == 400
	assert r_400_empty.body.contains('invalid_request_error')
	assert r_400_empty.body.contains('invalid_value')

	h.openai_st.run_decision_logits_fn = fn (_ string, _ []u32) !([]f32, int, int, int) {
		return error('slot_id 99 out of range')
	}
	r_500 := openai.handle_openai_decisions(mut h.openai_st, dec_json_req(pred_body))
	assert r_500.status_code == 500
	assert r_500.body.contains('internal_error')
}

fn test_scheduler_step_batch_terminal_verify_outcomes() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:      64
		max_batch_size: 4
	})
	mut pt := core.new_page_table(64, 64, false, true)
	mut mmap_store := &store.MmapStore{}
	mut sched_val := sched_core.new_scheduler(cs, mmap_store, pt)
	mut sched := &sched_val

	mut mode := [0]
	mut mode_ref := mode
	sched.set_forward_fn(fn [mut mode_ref] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		if inp.is_prefill {
			return sched_core.ForwardVerifyOutput{}
		}
		return match mode_ref[0] {
			0 {
				sched_core.ForwardVerifyOutput{
					finished:  true
					cancelled: true
				}
			}
			1 {
				sched_core.ForwardVerifyOutput{
					finished:    true
					fault_stage: 'invalid_candidate_token_ids'
					error_msg:   'candidate token id 999 out of range for vocab size 64'
				}
			}
			2 {
				sched_core.ForwardVerifyOutput{
					finished:    true
					fault_stage: 'forward_verify'
					error_msg:   'boom_502'
				}
			}
			else {
				sched_core.ForwardVerifyOutput{
					finished:    true
					fault_stage: 'batch_candidate_logits'
					error_msg:   'short_row'
				}
			}
		}
	})

	run_one := fn [mut sched, mut mode_ref] (m int) sched_core.StepOutput {
		mode_ref[0] = m
		jid := sched.submit_request(sched_core.SubmitReq{
			prompt_tokens:  [u32(1), 2, 3]
			max_new_tokens: 4
		}) or { panic('submit_request failed: ${err}') }
		_ = sched.step_batch() or { panic('prefill step failed: ${err}') }
		outs := sched.step_batch() or { panic('decode step failed: ${err}') }
		for o in outs {
			if o.job_id == jid {
				return o
			}
		}
		panic('missing output for job ${jid}')
	}

	o_cancel := run_one(0)
	assert o_cancel.finished && o_cancel.finish_reason == 'cancelled'
	assert sched.cancelled_jobs == 1 && sched.faulted_jobs == 0
	assert sched.export_prometheus().contains('es_counter_slot{slot="cancels"} 1')
	assert sched.jobs.len == 0

	o_invalid := run_one(1)
	assert o_invalid.finished && o_invalid.finish_reason == 'error'
	assert o_invalid.error_msg.contains('candidate token id 999')
	assert sched.faulted_jobs == 0 && sched.cancelled_jobs == 1
	assert sched.jobs.len == 0

	o_fwd_err := run_one(2)
	assert o_fwd_err.finished && o_fwd_err.finish_reason == 'fault'
	assert o_fwd_err.error_msg.contains('boom_502')
	assert sched.faulted_jobs == 1
	assert sched.jobs.len == 0

	o_batch_err := run_one(3)
	assert o_batch_err.finished && o_batch_err.finish_reason == 'fault'
	assert o_batch_err.error_msg.contains('short_row')
	assert sched.faulted_jobs == 2
	assert sched.jobs.len == 0

	// Single prefill cancelled and invalid_candidate_token_ids must terminate before finish_prefill_job.
	mut pf_mode := [0]
	sched.set_forward_fn(fn [mut pf_mode] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		if inp.is_prefill {
			if pf_mode[0] == 0 {
				return sched_core.ForwardVerifyOutput{
					finished:  true
					cancelled: true
				}
			}
			return sched_core.ForwardVerifyOutput{
				finished:    true
				fault_stage: 'invalid_candidate_token_ids'
				error_msg:   'candidate token id 777 out of range for vocab size 64'
			}
		}
		return sched_core.ForwardVerifyOutput{
			next_token: u32(1)
		}
	})
	pre_cancel_jid := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(10), 11, 12]
		max_new_tokens: 4
	}) or { panic('submit prefill cancel failed: ${err}') }
	pre_cancel_outs := sched.step_batch() or { panic('prefill cancel step failed: ${err}') }
	assert pre_cancel_outs.len == 1 && pre_cancel_outs[0].job_id == pre_cancel_jid
	assert pre_cancel_outs[0].finished && pre_cancel_outs[0].finish_reason == 'cancelled'
	assert pre_cancel_outs[0].prefill_toks == 0
	assert sched.cancelled_jobs == 2 && sched.faulted_jobs == 2 && sched.jobs.len == 0

	pf_mode[0] = 1
	pre_inv_jid := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(13), 14, 15]
		max_new_tokens: 4
	}) or { panic('submit prefill invalid failed: ${err}') }
	pre_inv_outs := sched.step_batch() or { panic('prefill invalid step failed: ${err}') }
	assert pre_inv_outs.len == 1 && pre_inv_outs[0].job_id == pre_inv_jid
	assert pre_inv_outs[0].finished && pre_inv_outs[0].finish_reason == 'error'
	assert pre_inv_outs[0].error_msg.contains('candidate token id 777')
	assert pre_inv_outs[0].prefill_toks == 0
	assert sched.cancelled_jobs == 2 && sched.faulted_jobs == 2 && sched.jobs.len == 0

	// Batched prefill (bsz=2) must also honor cancelled and invalid_candidate_token_ids before finish_prefill_job.
	sched.set_forward_batch_fn(fn (inps []sched_core.ForwardVerifyInput) ![]sched_core.ForwardVerifyOutput {
		mut outs := []sched_core.ForwardVerifyOutput{cap: inps.len}
		for i, _ in inps {
			if i == 0 {
				outs << sched_core.ForwardVerifyOutput{
					finished:  true
					cancelled: true
				}
			} else {
				outs << sched_core.ForwardVerifyOutput{
					finished:    true
					fault_stage: 'invalid_candidate_token_ids'
					error_msg:   'candidate token id 888 out of range for vocab size 64'
				}
			}
		}
		return outs
	})
	_ = sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(21), 22, 23, 24]
		max_new_tokens: 4
	}) or { panic('submit batch prefill 0 failed: ${err}') }
	_ = sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(25), 26, 27, 28]
		max_new_tokens: 4
	}) or { panic('submit batch prefill 1 failed: ${err}') }
	bp_outs := sched.step_batch() or { panic('batched prefill step failed: ${err}') }
	assert bp_outs.len == 2
	assert bp_outs[0].finished && bp_outs[0].finish_reason == 'cancelled'
		&& bp_outs[0].prefill_toks == 0
	assert bp_outs[1].finished && bp_outs[1].finish_reason == 'error'
		&& bp_outs[1].prefill_toks == 0
	assert bp_outs[1].error_msg.contains('candidate token id 888')
	assert sched.cancelled_jobs == 3 && sched.faulted_jobs == 2 && sched.jobs.len == 0
}

fn test_batch_forward_decisions_draft_exclusion_mixed_and_errors() {
	mut mdl := &qwen4.Qwen4ExpModel{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				vocab_size: 64
			}
		}
	}
	mdl.cfg.max_batch_size = 8
	mdl.cfg.draft_mode = 'off'

	mut pt := core.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{
		draft_mode:       'mtp'
		mtp_draft_tokens: 4
	})
	mut mmap_store := &store.MmapStore{}
	mut sched_bf := sched_core.new_scheduler(cs, mmap_store, pt)
	mut fwd_state := &srv_http.LiveForwardState{
		jobs: map[int]srv_http.JobForwardState{}
	}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}
	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heat_map_val := telemetry.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &infra.ServerMetrics{}
	mut tel_bus := &infra.TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	mut spy := &DecisionFwdSpy{}
	stub_fwd := fn [mut spy] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		spy.calls++
		spy.draft_lens << inp.draft_tokens.len
		if inp.job_id == spy.fail_job_id {
			return error(spy.fail_msg)
		}
		return sched_core.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := srv_http.build_batch_forward_fn(mdl, mut pt, &sched_bf, fwd_state, watchdog, heat,
		heat_map, metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{},
		?&tokenizer.BpeTokenizer(none), stub_fwd)

	// (1) bsz=2 decision batch with draft_tokens must NOT enter use_draft_batch (stride > 1)
	// and must emit zero mtp_tokens.
	fwd_state.jobs[301] = srv_http.JobForwardState{
		kv_synced_len:       3
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(4), u32(8)]
		capture:             &srv_http.JobCapture{}
	}
	fwd_state.jobs[302] = srv_http.JobForwardState{
		kv_synced_len:       3
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(5), u32(9)]
		capture:             &srv_http.JobCapture{}
	}
	dec_outs := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:       301
			gdn_slot:     0
			prefix:       [u32(1), 2, 3, 4]
			draft_tokens: [u32(10), 11]
			loop_passes:  1
		},
		sched_core.ForwardVerifyInput{
			job_id:       302
			gdn_slot:     1
			prefix:       [u32(1), 2, 3, 4]
			draft_tokens: [u32(12), 13]
			loop_passes:  1
		},
	]) or { panic('bsz=2 decision batch failed: ${err}') }
	assert dec_outs.len == 2
	assert spy.calls == 0
	assert dec_outs[0].mtp_tokens.len == 0 && dec_outs[1].mtp_tokens.len == 0
	assert dec_outs[0].accepted_count == 0 && dec_outs[1].accepted_count == 0

	// (2) Mixed [chat, decision_ok, chat, decision_oob]: invalid candidate lane returns
	// invalid_candidate_token_ids without incrementing watchdog.faulted_jobs and clears capture.
	mut cap_ok := &srv_http.JobCapture{}
	mut cap_oob := &srv_http.JobCapture{
		candidate_logits: [f32(9.0)]
	}
	fwd_state.jobs[401] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	fwd_state.jobs[402] = srv_http.JobForwardState{
		kv_synced_len:       3
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(5), u32(12)]
		capture:             cap_ok
	}
	fwd_state.jobs[403] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	fwd_state.jobs[404] = srv_http.JobForwardState{
		kv_synced_len:       3
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(64)]
		capture:             cap_oob
	}
	mixed_outs := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:      401
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      402
			gdn_slot:    1
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      403
			gdn_slot:    2
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      404
			gdn_slot:    3
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
	]) or { panic('mixed 4-lane batch failed: ${err}') }
	assert mixed_outs.len == 4
	assert !mixed_outs[0].finished && !mixed_outs[1].finished && !mixed_outs[2].finished
	assert cap_ok.candidate_logits.len == 2
	assert mixed_outs[3].finished
	assert mixed_outs[3].fault_stage == 'invalid_candidate_token_ids'
	assert mixed_outs[3].error_msg.contains('candidate token id 64')
	assert cap_oob.candidate_logits.len == 0
	assert watchdog.faulted_jobs == 0

	// (3) elig_orig_idx.len < 2 error arm preserves fault_stage='forward_verify' and cancelled=false.
	fwd_state.jobs[501] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	fwd_state.jobs[502] = srv_http.JobForwardState{
		kv_synced_len: 3
		has_tpl:       true
	}
	spy.fail_job_id = 502
	spy.fail_msg = 'boom_502'
	lt2_outs := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:      501
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      502
			gdn_slot:    1
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
	]) or { panic('elig<2 arm failed unexpectedly: ${err}') }
	assert lt2_outs.len == 2
	assert !lt2_outs[0].finished && lt2_outs[0].next_token == 501
	assert lt2_outs[1].finished && !lt2_outs[1].cancelled
	assert lt2_outs[1].fault_stage == 'forward_verify'
	assert lt2_outs[1].error_msg == 'boom_502'
	assert watchdog.faulted_jobs == 1

	// (4) fallback_orig_idx error arm preserves fault_stage='forward_verify' and cancelled=false.
	fwd_state.jobs[511] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	fwd_state.jobs[512] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	fwd_state.jobs[513] = srv_http.JobForwardState{
		kv_synced_len: 3
		has_tpl:       true
	}
	spy.fail_job_id = 513
	spy.fail_msg = 'boom_513'
	fb_outs := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:      511
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      512
			gdn_slot:    1
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      513
			gdn_slot:    2
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
	]) or { panic('fallback_orig_idx arm failed unexpectedly: ${err}') }
	assert fb_outs.len == 3
	assert !fb_outs[0].finished && !fb_outs[1].finished
	assert fb_outs[2].finished && !fb_outs[2].cancelled
	assert fb_outs[2].fault_stage == 'forward_verify'
	assert fb_outs[2].error_msg == 'boom_513'
	assert watchdog.faulted_jobs == 2

	// (5) elig_orig_idx.len < 2 with invalid_candidate_token_ids must not overwrite with fwd().
	fwd_state.jobs[521] = srv_http.JobForwardState{
		kv_synced_len:       3
		is_decision_only:    true
		candidate_token_ids: [u32(99)]
		capture:             &srv_http.JobCapture{
			candidate_logits: [f32(3.0)]
		}
	}
	fwd_state.jobs[522] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	prev_calls := spy.calls
	lt2_inv_outs := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:      521
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      522
			gdn_slot:    1
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
	]) or { panic('elig<2 invalid candidate arm failed: ${err}') }
	assert spy.calls == prev_calls + 1
	assert lt2_inv_outs[0].finished
	assert lt2_inv_outs[0].fault_stage == 'invalid_candidate_token_ids'
	assert lt2_inv_outs[0].error_msg.contains('candidate token id 99')
	assert watchdog.faulted_jobs == 2
}
