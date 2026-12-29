// Scope: prefill_head_alias scratch geometry and truthful plan accounting.
// Targets: act_arena_layout, prefill_head_alias_scratch_bytes, plan_prefill_head_alias.
// Invariants: logits_f16/logits alias the non-overlapping q_buf/work_x scratch bands; the plan
//   reports aliased only when the complete prefill logits fit, and saved bytes equal the avoided buffer.
module runtime

import math
import model.qwen4.infra

fn test_prefill_head_alias_scratch_geometry_and_plan_fit() {
	for region_size in [infra.act_region_len, infra.act_region_large_len] {
		lay := infra.act_arena_layout(region_size)
		q_start := lay.q_buf_off
		q_end := q_start + lay.q_buf_len
		w_start := lay.work_x_off
		w_end := w_start + lay.work_x_len
		assert q_end <= w_start || w_end <= q_start, 'q_buf and work_x scratch bands must not overlap'
		got := infra.prefill_head_alias_scratch_bytes(lay.q_buf_len, lay.work_x_len)
		want := if lay.q_buf_len < lay.work_x_len / 2 { lay.q_buf_len } else { lay.work_x_len / 2 }
		assert got == want
	}
	small := infra.act_arena_layout(infra.act_region_len)
	alias_bytes := infra.prefill_head_alias_scratch_bytes(small.q_buf_len, small.work_x_len)
	assert alias_bytes > 0
	vocab := 151936
	rows_fit := int(alias_bytes / (u64(vocab) * 2))
	assert rows_fit > 8
	fit := infra.plan_prefill_head_alias(true, 8, vocab, 2, alias_bytes, false)
	assert fit.aliased
	assert fit.head_logits_bytes == u64(8) * u64(vocab) * 2
	assert fit.vram_saved_bytes == fit.head_logits_bytes
	exact := infra.plan_prefill_head_alias(true, rows_fit, vocab, 2, alias_bytes, false)
	assert exact.aliased
	assert exact.vram_saved_bytes == exact.head_logits_bytes
	// One row beyond scratch capacity cannot be aliased; no saving is fabricated.
	over := infra.plan_prefill_head_alias(true, rows_fit + 1, vocab, 2, alias_bytes, false)
	assert !over.aliased
	assert over.head_logits_bytes == u64(rows_fit + 1) * u64(vocab) * 2
	assert over.vram_saved_bytes == 0
	assert math.abs(f64(over.scratch_bytes) - f64(alias_bytes)) < 1e-6
	// Disabled / all-token paths never claim an alias.
	off := infra.plan_prefill_head_alias(false, 8, vocab, 2, alias_bytes, false)
	assert !off.aliased
	assert off.vram_saved_bytes == 0
	all_toks := infra.plan_prefill_head_alias(true, 8, vocab, 2, alias_bytes, true)
	assert !all_toks.aliased
	assert all_toks.vram_saved_bytes == 0
}
