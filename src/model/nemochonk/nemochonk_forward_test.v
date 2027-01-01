// Scope: CPU-safe unit tests for run_nemochonk_forward dry-run and non-CUDA fail-closed guards.
// Targets: NemoChonkEngine.run_nemochonk_forward, nc_can_flush_pending_mtp, nc_verify_sample_rows,
//          and validate_nc_forward_out_tokens.
// Invariants: Empty token_ids fails closed; synthetic echo executes only when batch.dry_run == true;
//             non-dry-run without CUDA fails closed with an explicit error instead of echoing.
module nemochonk

import model.qwen4.infra

fn test_run_nemochonk_forward_dry_run_and_non_cuda_fail_closed() {
	mut eng := NemoChonkEngine{}

	empty_batch := infra.ForwardBatch{
		token_ids: []u32{}
		dry_run:   true
	}
	if _ := eng.run_nemochonk_forward(&empty_batch) {
		assert false, 'empty token_ids must fail closed'
	}

	dry_batch := infra.ForwardBatch{
		token_ids: [u32(7), u32(42)]
		dry_run:   true
	}
	dry_res := eng.run_nemochonk_forward(&dry_batch) or {
		panic('dry_run must echo last token: ${err}')
	}
	assert dry_res.next_tokens == [u32(42)]
	assert dry_res.candidate_logits.len == 0

	$if !cuda ? {
		live_batch := infra.ForwardBatch{
			token_ids: [u32(7), u32(42)]
			dry_run:   false
		}
		mut err_msg := ''
		if _ := eng.run_nemochonk_forward(&live_batch) {
			assert false, 'non-dry-run without CUDA must fail closed'
		} else {
			err_msg = err.msg()
		}
		assert err_msg.contains('requires CUDA (non-dry-run)'), 'got: ${err_msg}'
	}
}

fn test_nc_forward_cpu_helpers_edges() {
	assert !nc_can_flush_pending_mtp(0, 0, [true], [-1], [-1])
	assert nc_can_flush_pending_mtp(1, 0, [true], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [false], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], [1], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], [0], [1])
	assert !nc_can_flush_pending_mtp(1, -1, [true], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 1, [true], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, []bool{}, [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], []int{}, [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], [0], []int{})

	assert nc_verify_sample_rows(4, 4) == 4
	assert nc_verify_sample_rows(4, 2) == 2
	assert nc_verify_sample_rows(4, 1) == 1
	assert nc_verify_sample_rows(4, 5) == 1
	assert nc_verify_sample_rows(4, 0) == 1

	validate_nc_forward_out_tokens([i32(10), 20, 30], NcSampleMeta{}) or {
		assert false, 'valid non-Leviathan tokens should pass: ${err}'
	}
	mut neg_err := ''
	validate_nc_forward_out_tokens([i32(10), -1, 30], NcSampleMeta{}) or { neg_err = err.msg() }
	assert neg_err.contains('invalid argmax sentinel token'), 'got: ${neg_err}'
	validate_nc_forward_out_tokens([i32(10), 42, -1, -1], NcSampleMeta{
		leviathan_used:     true
		leviathan_accepted: 1
		leviathan_bonus:    42
	}) or { assert false, 'valid Leviathan partial accept should pass: ${err}' }
	mut acc_err := ''
	validate_nc_forward_out_tokens([i32(10), 11], NcSampleMeta{
		leviathan_used:     true
		leviathan_accepted: 2
		leviathan_bonus:    42
	}) or { acc_err = err.msg() }
	assert acc_err.contains('invalid leviathan_accepted'), 'got: ${acc_err}'
	mut bonus_err := ''
	validate_nc_forward_out_tokens([i32(10), -1], NcSampleMeta{
		leviathan_used:     true
		leviathan_accepted: 0
		leviathan_bonus:    -1
	}) or { bonus_err = err.msg() }
	assert bonus_err.contains('invalid leviathan bonus sentinel token'), 'got: ${bonus_err}'
}
