// Scope: LoRA spec parsing, collision-free graph keys, causal confidence trimming, KLD accumulation, and DFlash tap bounds.
// Targets: parse_lora_specs, LoraStack.graph_cache_key, causal trim logic, KLD identical/shifted scores, and block-2 chaining.
// Invariants: zero divergence on identical distributions; distinct LoRA stacks never collide on GraphBucketKey; valid tap/cap clamping.
module dflash

import contracts
import cuda
import math
import model.adapters
import os

fn test_parse_lora_specs() {
	empty := adapters.parse_lora_specs('   ') or {
		assert false, 'empty spec should succeed: ${err}'
		return
	}
	assert empty.len == 0

	single := adapters.parse_lora_specs('/tmp/sparkle.safetensors') or {
		assert false, 'single path should succeed: ${err}'
		return
	}
	assert single.len == 1
	assert single[0].path == '/tmp/sparkle.safetensors'
	assert math.abs(f64(single[0].scale) - 1.0) < 1e-6

	multi := adapters.parse_lora_specs('/path/sparkle.safetensors:1.0, /path/head.safetensors:0.8 , /path/tail.safetensors') or {
		assert false, 'multi spec should succeed: ${err}'
		return
	}
	assert multi.len == 3
	assert multi[0].path == '/path/sparkle.safetensors'
	assert math.abs(f64(multi[0].scale) - 1.0) < 1e-6
	assert multi[1].path == '/path/head.safetensors'
	assert math.abs(f64(multi[1].scale) - 0.8) < 1e-6
	assert multi[2].path == '/path/tail.safetensors'
	assert math.abs(f64(multi[2].scale) - 1.0) < 1e-6

	mut bad_scale := false
	_ = adapters.parse_lora_specs('/path/a.safetensors:notanumber') or {
		bad_scale = true
		[]adapters.LoraSpec{}
	}
	assert bad_scale

	mut empty_path := false
	_ = adapters.parse_lora_specs(':0.5') or {
		empty_path = true
		[]adapters.LoraSpec{}
	}
	assert empty_path
}

fn test_lora_stack_graph_cache_key_collision_free() {
	inactive := adapters.LoraStack{}
	assert inactive.graph_cache_key() == ''

	ad_a := adapters.LoraTargetTensor{
		module_key: 'model.layers.0.self_attn.q_proj'
		rank:       8
		in_dim:     64
		out_dim:    64
		scale:      1.0
		a_dev:      unsafe { voidptr(u64(0x1000)) }
		b_dev:      unsafe { voidptr(u64(0x2000)) }
	}
	ad_b := adapters.LoraTargetTensor{
		module_key: 'model.layers.0.self_attn.v_proj'
		rank:       8
		in_dim:     64
		out_dim:    64
		scale:      1.0
		a_dev:      unsafe { voidptr(u64(0x3000)) }
		b_dev:      unsafe { voidptr(u64(0x4000)) }
	}
	ad_a_scaled := adapters.LoraTargetTensor{
		...ad_a
		scale: 0.5
	}
	ad_a_diff_ptr := adapters.LoraTargetTensor{
		...ad_a
		a_dev: unsafe { voidptr(u64(0x5000)) }
	}

	// Active stack with empty base_fingerprint must NOT collide with no-LoRA ('').
	no_fp := adapters.LoraStack{
		active:           true
		base_fingerprint: ''
		adapters:         [ad_a]
	}
	k_no_fp := no_fp.graph_cache_key()
	assert k_no_fp.len > 0

	same_fp_a := adapters.LoraStack{
		active:           true
		base_fingerprint: 'qwen4_exp'
		adapters:         [ad_a]
	}
	same_fp_b := adapters.LoraStack{
		active:           true
		base_fingerprint: 'qwen4_exp'
		adapters:         [ad_b]
	}
	same_fp_scaled := adapters.LoraStack{
		active:           true
		base_fingerprint: 'qwen4_exp'
		adapters:         [ad_a_scaled]
	}
	same_fp_diff_ptr := adapters.LoraStack{
		active:           true
		base_fingerprint: 'qwen4_exp'
		adapters:         [ad_a_diff_ptr]
	}
	order_ab := adapters.LoraStack{
		active:           true
		base_fingerprint: 'qwen4_exp'
		adapters:         [ad_a, ad_b]
	}
	order_ba := adapters.LoraStack{
		active:           true
		base_fingerprint: 'qwen4_exp'
		adapters:         [ad_b, ad_a]
	}
	abl_only := adapters.LoraStack{
		active:   true
		abl_proj: adapters.AblProjSidecar{
			active:  true
			dim:     64
			vec_dev: unsafe { voidptr(u64(0x6000)) }
			scale:   1.0
		}
	}
	abl_scaled := adapters.LoraStack{
		active:   true
		abl_proj: adapters.AblProjSidecar{
			active:  true
			dim:     64
			vec_dev: unsafe { voidptr(u64(0x6000)) }
			scale:   0.25
		}
	}
	keys := [
		inactive.graph_cache_key(),
		k_no_fp,
		same_fp_a.graph_cache_key(),
		same_fp_b.graph_cache_key(),
		same_fp_scaled.graph_cache_key(),
		same_fp_diff_ptr.graph_cache_key(),
		order_ab.graph_cache_key(),
		order_ba.graph_cache_key(),
		abl_only.graph_cache_key(),
		abl_scaled.graph_cache_key(),
	]
	mut seen_gk := map[string]bool{}
	for k in keys {
		gk := cuda.GraphBucketKey{
			bucket_rows:   1
			max_seq_pages: 16
			lora_id:       k
		}
		sk := gk.str_key()
		assert sk !in seen_gk, 'GraphBucketKey collision for lora_id=${k}'
		seen_gk[sk] = true
	}
}

fn test_causal_confidence_trim() {
	// Empty input -> empty output.
	t_empty, p_empty := causal_confidence_trim([]u32{}, []f32{}, []f32{}, 0.35)
	assert t_empty.len == 0
	assert p_empty.len == 0

	// High confidence prefix:
	// i=0: 0.9 * 0.85 = 0.765 >= 0.35
	// i=1: 0.81 * 0.85 = 0.6885 >= 0.35
	// i=2: 0.729 * 0.85 = 0.61965 >= 0.35
	toks := [u32(10), 20, 30]
	probs := [f32(0.9), 0.9, 0.9]
	sq := [f32(0.85), 0.85, 0.85]
	kept_t, kept_p := causal_confidence_trim(toks, probs, sq, 0.35)
	assert kept_t == [u32(10), 20, 30]
	assert kept_p.len == 3

	// Mid-sequence drop (strictly causal: cum_prod is product of j < i):
	// i=0: 1.0  * 0.85 = 0.850 >= 0.35 (keep 1), cum_prod -> 0.9
	// i=1: 0.9  * 0.60 = 0.540 >= 0.35 (keep 2), cum_prod -> 0.72
	// i=2: 0.72 * 0.40 = 0.288 <  0.35 (stop!)
	// i=3: even if high, causal trim stopped at i=2.
	toks2 := [u32(1), 2, 3, 4]
	probs2 := [f32(0.9), 0.8, 0.5, 0.99]
	sq2 := [f32(0.85), 0.60, 0.40, 0.99]
	kept_t2, kept_p2 := causal_confidence_trim(toks2, probs2, sq2, 0.35)
	assert kept_t2 == [u32(1), 2]
	assert kept_p2.len == 2

	// Low confidence even at token 0 -> always keeps at least 1 token.
	toks3 := [u32(77), 88, 99]
	probs3 := [f32(0.2), 0.95, 0.95]
	sq3 := [f32(0.2), 0.95, 0.95]
	kept_t3, kept_p3 := causal_confidence_trim(toks3, probs3, sq3, 0.35)
	assert kept_t3 == [u32(77)]
	assert kept_p3.len == 1
	assert math.abs(f64(kept_p3[0]) - 0.2) < 1e-6

	// Inactive loader returns cleanly when dir is empty.
	d := load_dflash_drafter('', false) or {
		assert false, 'empty dir should return inactive drafter: ${err}'
		return
	}
	assert !d.active
	assert !d.cfg.active
}

fn test_kld_accumulator_identical_and_shifted() {
	// Identical distribution: KLD forward & symmetric must be 0.0, top1=1.0, top5=1.0.
	logits_a := [f32(4.0), 1.0, 0.5, -1.0, -2.0, -3.0]
	ref_lp := contracts.log_softmax_f64(logits_a)

	mut acc_same := contracts.KldAccumulator{}
	acc_same.observe_logits_f32(logits_a, u32(0), ref_lp)
	rep_same := acc_same.finalize()
	assert rep_same.tokens == 1
	assert math.abs(rep_same.top1_match - 1.0) < 1e-12
	assert math.abs(rep_same.top5_match - 1.0) < 1e-12
	assert math.abs(rep_same.kld_forward) < 1e-12
	assert math.abs(rep_same.kld_sym) < 1e-12
	expected_nll := -ref_lp[0]
	assert math.abs(rep_same.nll - expected_nll) < 1e-12
	assert math.abs(rep_same.ppl - math.exp(expected_nll)) < 1e-12

	// Shifted distribution: KLD forward & symmetric must be strictly > 0.
	// Target token 5 is rank 5 (0-indexed) in logits_b -> top1=0, top5=0;
	// on second observation target token 2 is rank 1 -> top1=0, top5=1.
	logits_b := [f32(1.0), 3.0, 2.0, 0.0, -0.5, -4.0]
	mut acc_shift := contracts.KldAccumulator{}
	acc_shift.observe_logits_f32(logits_b, u32(5), ref_lp)
	acc_shift.observe_logits_f32(logits_b, u32(2), ref_lp)
	rep_shift := acc_shift.finalize()
	assert rep_shift.tokens == 2
	assert math.abs(rep_shift.top1_match - 0.0) < 1e-12
	assert math.abs(rep_shift.top5_match - 0.5) < 1e-12
	assert rep_shift.kld_forward > 0.5
	assert rep_shift.kld_sym > 0.5
	assert rep_shift.ppl > rep_same.ppl
}

fn test_dflash_tap_cap_floor_and_block2_chaining_and_cjk_cache() {
	// Item 1: tap_cap_rows floor is 512 (never 64) so wide 63..511 verifies never wipe KV ring
	assert dflash_effective_tap_cap(0) == 512
	assert dflash_effective_tap_cap(64) == 512
	assert dflash_effective_tap_cap(511) == 512
	assert dflash_effective_tap_cap(512) == 512
	assert dflash_effective_tap_cap(2048) == 2048

	// Item 2: conditional block-2 chaining triggers iff prod(b1_probs) >= 0.75
	assert !dflash_should_chain_block2([]f32{}, dflash_chain_block2_thresh)
	high_probs := [f32(0.98), 0.97, 0.97, 0.97, 0.97, 0.97, 0.97] // ~0.816 >= 0.75
	assert dflash_should_chain_block2(high_probs, dflash_chain_block2_thresh)
	low_probs := [f32(0.92), 0.90, 0.90, 0.90, 0.90, 0.90, 0.90] // ~0.489 < 0.75
	assert !dflash_should_chain_block2(low_probs, dflash_chain_block2_thresh)
	zero_probs := [f32(0.99), 0.99, 0.0, 0.99, 0.99, 0.99, 0.99]
	assert !dflash_should_chain_block2(zero_probs, dflash_chain_block2_thresh)

	// Item 6: cached CjkHeadBlock built from real vocab masks CJK tokens and leaves ASCII intact
	set_cjk_head_block_vocab_cfg(['hello', 'world', '你好', '世界', '123'], true)
	mut logits := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	cand_ids := [u32(0), 1, 2, 3, 4]
	masked := apply_cached_cjk_head_block_candidates(mut logits, cand_ids)
	assert masked
	assert logits[0] == f32(1.0) && logits[1] == f32(2.0) && logits[4] == f32(5.0)
	assert logits[2] < f32(-1e20) && logits[3] < f32(-1e20)

	// Prompt containing CJK bypasses head block; ASCII prompt enforces masking again.
	set_cjk_head_block_prompt('请解释一下')
	mut logits_cjk_prompt := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	assert !apply_cached_cjk_head_block_candidates(mut logits_cjk_prompt, cand_ids)
	assert logits_cjk_prompt[2] == f32(3.0) && logits_cjk_prompt[3] == f32(4.0)
	set_cjk_head_block_prompt('Explain this in English')
	mut logits_en_prompt := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	assert apply_cached_cjk_head_block_candidates(mut logits_en_prompt, cand_ids)
	assert logits_en_prompt[2] < f32(-1e20) && logits_en_prompt[3] < f32(-1e20)
	set_cjk_head_block_prompt('')
	set_cjk_head_block_vocab_cfg([]string{}, true)

	// 3-tier EOS resolution via DFlashDrafter.resolve_eos_tokens
	df := DFlashDrafter{
		cfg: DFlashConfig{
			vocab_size: 8
		}
	}
	r1 := df.resolve_eos_tokens([2], [3], []string{})
	assert r1.tier == 1 && r1.eos_ids == [2]
	r2 := df.resolve_eos_tokens([]int{}, [3], []string{})
	assert r2.tier == 2 && r2.eos_ids == [3]
	r3 := df.resolve_eos_tokens([]int{}, []int{}, ['a', 'b', '<|im_end|>'])
	assert r3.tier == 3 && r3.eos_ids == [2]
	r0 := df.resolve_eos_tokens([]int{}, []int{}, ['a', 'b'])
	assert r0.tier == 0 && r0.eos_ids.len == 0
}

fn test_dflash_config_validation_fail_closed() {
	// Missing identifier must fail closed (P3-A-15).
	if _ := parse_dflash_config_json('{}', false) {
		assert false, 'empty dflash config must fail closed'
	}
	// Invalid numeric fields and head divisibility must fail closed.
	bad_cfgs := [
		'{"model_type":"dflash2","hidden_size":0}',
		'{"model_type":"dflash2","num_hidden_layers":-1}',
		'{"model_type":"dflash2","rms_norm_eps":0.0}',
		'{"model_type":"dflash2","num_attention_heads":10,"num_key_value_heads":4}',
	]
	for bad in bad_cfgs {
		if _ := parse_dflash_config_json(bad, false) {
			assert false, 'invalid dflash config must fail closed: ${bad}'
		}
	}
	// load_dflash_drafter must reject config missing required fields.
	tmp := os.join_path(os.temp_dir(), 'es_dflash_req_${os.getpid()}')
	if os.exists(tmp) {
		os.rmdir_all(tmp) or { panic('failed to remove stale ${tmp}: ${err}') }
	}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		if os.exists(tmp) {
			os.rmdir_all(tmp) or { eprintln('[test] WARN: failed to remove ${tmp}: ${err}') }
		}
	}
	os.write_file(os.join_path(tmp, 'config.json'), '{"model_type":"dflash2","hidden_size":64}') or {
		panic(err)
	}
	if _ := load_dflash_drafter(tmp, false) {
		assert false, 'load_dflash_drafter must reject config missing num_hidden_layers/block_size'
	}
}

fn test_dflash_cjk_cfg_metrics_and_ring_meta() {
	set_cjk_head_block_vocab_cfg(['hello', '你好'], false)
	mut logits_off := [f32(1.0), 3.0]
	assert !apply_cached_cjk_head_block_candidates(mut logits_off, [u32(0), 1])
	assert logits_off[1] == f32(3.0)
	set_cjk_head_block_vocab_cfg(['hello', '你好'], true)
	mut logits_on := [f32(1.0), 3.0]
	assert apply_cached_cjk_head_block_candidates(mut logits_on, [u32(0), 1])
	assert logits_on[1] < f32(-1e20)
	set_cjk_head_block_vocab_cfg([]string{}, false)

	mut df := DFlashDrafter{
		ring_slots: 2
		ring_cap:   16
	}
	df.note_ring_append(-1, 0, 4)
	df.note_ring_append(5, 0, 4)
	df.note_ring_append(0, 0, 4)
	assert df.slot_valid_len.len >= 1 && df.slot_valid_len[0] == 4
	df.note_ring_append(0, 4, 3)
	assert df.slot_valid_len[0] == 7
	df.reset_dflash2_slot_meta(-1)
	assert df.slot_valid_len[0] == 7
	df.reset_dflash2_slot_meta(0)
	assert df.slot_valid_len[0] == 0
	snap := df.metrics_snapshot()
	assert snap.total_drafts == u64(0)
}
