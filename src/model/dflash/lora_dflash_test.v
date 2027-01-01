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
	mut logits_cjk_prompt := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	assert !apply_cached_cjk_head_block_candidates_for_prompt(mut logits_cjk_prompt, cand_ids, true)
	assert logits_cjk_prompt[2] == f32(3.0) && logits_cjk_prompt[3] == f32(4.0)
	mut logits_en_prompt := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	assert apply_cached_cjk_head_block_candidates_for_prompt(mut logits_en_prompt, cand_ids, false)
	assert logits_en_prompt[2] < f32(-1e20) && logits_en_prompt[3] < f32(-1e20)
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

	// Edge guards: empty row, bad_len carrying a blocked token ID, ASCII-only vocab,
	// blocked token at id 0, OOB/negative-wrap cand_ids, and non-identity cand_ids.
	set_cjk_head_block_vocab_cfg(['hello', 'world'], true)
	mut ascii_only := [f32(1.0), 2.0]
	assert !apply_cached_cjk_head_block_candidates_for_prompt(mut ascii_only, [u32(0), 1], false)
	set_cjk_head_block_vocab_cfg(['hello', '你好'], true)
	mut empty_row := []f32{}
	assert !apply_cached_cjk_head_block_candidates_for_prompt(mut empty_row, []u32{}, false)
	mut bad_len := [f32(1.0), 2.0]
	assert !apply_cached_cjk_head_block_candidates_for_prompt(mut bad_len, [u32(1)], false)
	assert bad_len[0] == f32(1.0) && bad_len[1] == f32(2.0)
	mut oob_row := [f32(1.0), 2.0]
	assert !apply_cached_cjk_head_block_candidates_for_prompt(mut oob_row, [u32(2), u32(0xffffffff)], false)
	assert oob_row[0] == f32(1.0) && oob_row[1] == f32(2.0)
	mut non_ident := [f32(3.0), 1.0]
	assert apply_cached_cjk_head_block_candidates_for_prompt(mut non_ident, [u32(1), 0], false)
	assert non_ident[0] < f32(-1e20) && non_ident[1] == f32(1.0)
	set_cjk_head_block_vocab_cfg(['你好', 'hello'], true)
	mut id0_row := [f32(3.0), 1.0]
	assert apply_cached_cjk_head_block_candidates_for_prompt(mut id0_row, [u32(0), 1], false)
	assert id0_row[0] < f32(-1e20) && id0_row[1] == f32(1.0)

	// Concurrent mixed English and CJK requests must never interfere with each other.
	set_cjk_head_block_vocab_cfg(['hello', '你好'], true)
	n_threads := 8
	per_iter := 64
	mut threads := []thread bool{cap: n_threads}
	for tid in 0 .. n_threads {
		threads << spawn fn [tid, per_iter] () bool {
			is_cjk := (tid % 2) == 1
			for _ in 0 .. per_iter {
				mut row := [f32(1.0), 3.0]
				got := apply_cached_cjk_head_block_candidates_for_prompt(mut row, [u32(0), 1], is_cjk)
				if is_cjk {
					if got || row[1] != f32(3.0) {
						return false
					}
				} else {
					if !got || row[1] >= f32(-1e20) {
						return false
					}
				}
			}
			return true
		}()
	}
	for t in threads {
		assert t.wait()
	}

	// Row dispatcher bounds: -1 and == len fall back to non-CJK masking; 0 uses [true].
	mut row_neg := [f32(1.0), 3.0]
	assert apply_cached_cjk_head_block_candidates_row(mut row_neg, [u32(0), 1], [true], -1)
	assert row_neg[1] < f32(-1e20)
	mut row_cjk := [f32(1.0), 3.0]
	assert !apply_cached_cjk_head_block_candidates_row(mut row_cjk, [u32(0), 1], [true], 0)
	assert row_cjk[1] == f32(3.0)
	mut row_oob := [f32(1.0), 3.0]
	assert apply_cached_cjk_head_block_candidates_row(mut row_oob, [u32(0), 1], [true], 1)
	assert row_oob[1] < f32(-1e20)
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

fn write_test_safetensors_fc(path string, shape []i64) ! {
	mut elems := i64(1)
	for dim in shape {
		elems *= dim
	}
	nbytes := elems * 2
	shape_parts := shape.map(it.str()).join(',')
	hdr := '{"fc.weight":{"dtype":"BF16","shape":[${shape_parts}],"data_offsets":[0,${nbytes}]}}'
	hdr_bytes := hdr.bytes()
	hlen := u64(hdr_bytes.len)
	mut out := []u8{cap: 8 + hdr_bytes.len + int(nbytes)}
	for shift in 0 .. 8 {
		out << u8((hlen >> u64(shift * 8)) & u64(0xff))
	}
	out << hdr_bytes
	for _ in 0 .. int(nbytes) {
		out << u8(0)
	}
	os.write_file_array(path, out)!
}

fn test_dflash_h88_target_layer_bounds_and_fc_input_validation() {
	base_cfg := DFlashConfig{
		active:            true
		kind:              'dflash2'
		num_hidden_layers: 2
		hidden_size:       8
		target_layer_ids:  [0, 2, 4]
	}
	// Valid taps and fc.weight shape [hidden_size, n_taps * hidden_size] = [8, 24].
	validate_dflash_target_taps(base_cfg, [i64(8), 24], 8) or {
		assert false, 'valid target taps and fc shape must succeed: ${err}'
	}
	// Negative mismatch: lid >= target_num_layers.
	if _ := validate_dflash_target_taps(base_cfg, [i64(8), 24], 4) {
		assert false, 'lid >= target_num_layers must fail closed'
	}
	// Negative mismatch: negative lid.
	neg_cfg := DFlashConfig{
		...base_cfg
		target_layer_ids: [-1, 2, 4]
	}
	if _ := validate_dflash_target_taps(neg_cfg, [i64(8), 24], 8) {
		assert false, 'negative target_layer_id must fail closed'
	}
	// Negative mismatch: duplicate lid.
	dup_cfg := DFlashConfig{
		...base_cfg
		target_layer_ids: [2, 2, 4]
	}
	if _ := validate_dflash_target_taps(dup_cfg, [i64(8), 24], 8) {
		assert false, 'duplicate target_layer_id must fail closed'
	}
	// Negative mismatch: fc.input_size != n_taps * hidden_dim.
	if _ := validate_dflash_target_taps(base_cfg, [i64(8), 16], 8) {
		assert false, 'fc.weight input_size mismatch must fail closed'
	}
	// Negative mismatch: rank-1 and rank-3 fc.weight.
	if _ := validate_dflash_target_taps(base_cfg, [i64(24)], 8) {
		assert false, '1D fc.weight must fail closed'
	}
	if _ := validate_dflash_target_taps(base_cfg, [i64(8), 24, 1], 8) {
		assert false, '3D fc.weight must fail closed'
	}
	// Negative mismatch: wrong fc_shape[0] (output dim != hidden_size).
	if _ := validate_dflash_target_taps(base_cfg, [i64(4), 24], 8) {
		assert false, 'fc.weight output_size mismatch must fail closed'
	}
	// Negative mismatch: omitted target_layer_ids with wrong fc.weight vs default 5 taps.
	omitted_cfg := DFlashConfig{
		...base_cfg
		target_layer_ids: []int{}
	}
	if _ := validate_dflash_target_taps(omitted_cfg, [i64(8), 16], 0) {
		assert false, 'omitted target_layer_ids with mismatched fc.weight must fail closed'
	}
	// Negative mismatch: i32 overflow on expected_in.
	overflow_cfg := DFlashConfig{
		...base_cfg
		hidden_size: 600_000_000
	}
	if _ := validate_dflash_target_taps(overflow_cfg, [i64(600_000_000), 100], 8) {
		assert false, 'expected_in i32 overflow must fail closed'
	}
	// parse_dflash_config_json rejects negative, duplicate, and non-integer target_layer_ids.
	for bad_ids in [
		'{"model_type":"dflash2","target_layer_ids":[-1,2]}',
		'{"model_type":"dflash2","target_layer_ids":[2,2]}',
		'{"model_type":"dflash2","target_layer_ids":["2"]}',
		'{"model_type":"dflash2","target_layer_ids":[2.5]}',
		'{"model_type":"dflash2","target_layer_ids":[true]}',
	] {
		if _ := parse_dflash_config_json(bad_ids, false) {
			assert false, 'parse_dflash_config_json must reject bad target_layer_ids: ${bad_ids}'
		}
	}

	// End-to-end load_dflash_drafter validation against real safetensors header.
	tmp := os.join_path(os.temp_dir(), 'es_dflash_h88_${os.getpid()}')
	if os.exists(tmp) {
		os.rmdir_all(tmp) or { panic(err) }
	}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		if os.exists(tmp) {
			os.rmdir_all(tmp) or { eprintln('[test] WARN: failed to remove ${tmp}: ${err}') }
		}
	}
	st_path := os.join_path(tmp, 'model.safetensors')
	write_test_safetensors_fc(st_path, [i64(8), 24]) or { panic(err) }

	// Valid config loads cleanly.
	os.write_file(os.join_path(tmp, 'config.json'), '{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":8,"target_layer_ids":[0,2,4]}') or {
		panic(err)
	}
	d_ok := load_dflash_drafter(tmp, false) or {
		assert false, 'valid load_dflash_drafter failed: ${err}'
		return
	}
	assert d_ok.target_layer_slot[0] == 0
	assert d_ok.target_layer_slot[2] == 1
	assert d_ok.target_layer_slot[4] == 2

	// Out-of-range, non-positive, conflicting, and non-integer target_num_layers fail closed.
	for bad_cfg in [
		'{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":4,"target_layer_ids":[0,2,4]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":0,"target_layer_ids":[0,2,4]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":8,"target_num_hidden_layers":12,"target_layer_ids":[0,2,4]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":"8","target_layer_ids":[0,2,4]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":8.5,"target_layer_ids":[0,2,4]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":true,"target_layer_ids":[0,2,4]}',
	] {
		os.write_file(os.join_path(tmp, 'config.json'), bad_cfg) or { panic(err) }
		if _ := load_dflash_drafter(tmp, false) {
			assert false, 'load_dflash_drafter must reject: ${bad_cfg}'
		}
	}

	// Mismatched fc.weight input width fails closed.
	write_test_safetensors_fc(st_path, [i64(8), 16]) or { panic(err) }
	os.write_file(os.join_path(tmp, 'config.json'), '{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"target_num_layers":8,"target_layer_ids":[0,2,4]}') or {
		panic(err)
	}
	if _ := load_dflash_drafter(tmp, false) {
		assert false, 'load_dflash_drafter must reject fc.weight input_size mismatch'
	}

	// Omitting BOTH target_layer_ids and target_num_layers still fails closed on bad fc.weight.
	os.write_file(os.join_path(tmp, 'config.json'), '{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4}') or {
		panic(err)
	}
	for bad_shape in [[i64(24)], [i64(8), 40, 1], [i64(8), 16], [i64(4), 40]] {
		write_test_safetensors_fc(st_path, bad_shape) or { panic(err) }
		if _ := load_dflash_drafter(tmp, false) {
			assert false, 'load_dflash_drafter must reject bad fc.weight shape ${bad_shape} even when target_layer_ids omitted'
		}
	}
}

fn test_dflash_layer_types_mixed_swa_full_fail_closed() {
	// Uniform full attention, uniform sliding-window attention, whitespace/case variants,
	// and dflash_config (sub) overriding root must be accepted.
	ok_cfgs := [
		'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":["full_attention","full_attention"]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":["sliding_attention","sliding_attention"]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":["sliding_window","sliding_window_attention"]}',
		'{"model_type":"dflash2","dflash_config":{"num_hidden_layers":2,"layer_types":["swa","local_attention"]}}',
		'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":[" FULL_ATTENTION ","full_attention"]}',
		'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":[" Sliding_Window ","SWA"]}',
		'{"model_type":"dflash2","layer_types":["sliding_attention","full_attention"],"dflash_config":{"num_hidden_layers":2,"layer_types":["full_attention","full_attention"]}}',
		'{"model_type":"dflash2","layer_types":["sliding_attention","sliding_attention"],"dflash_config":{"num_hidden_layers":2}}',
		'{"model_type":"dflash2","layer_types":["full_attention","full_attention"]}',
		'{"model_type":"dflash2","layer_types":[]}',
		'{"model_type":"dflash2","num_hidden_layers":2}',
	]
	for ok in ok_cfgs {
		cfg := parse_dflash_config_json(ok, false) or {
			assert false, 'uniform/absent layer_types must succeed for ${ok}: ${err}'
			return
		}
		assert cfg.active
	}

	// Mixed SWA + full attention, invalid types, length mismatch, null, empty w/ explicit
	// num_hidden_layers, sub-over-root precedence, and strict num_hidden_layers must fail closed
	// with the expected error diagnostic.
	bad_cases := [
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":["sliding_attention","full_attention"]}',
			'mixed sliding_window and full_attention',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":4,"layer_types":["full_attention","sliding_window","full_attention","full_attention"]}',
			'mixed sliding_window and full_attention',
		],
		[
			'{"model_type":"dflash2","dflash_config":{"num_hidden_layers":2,"layer_types":["swa","full_attention"]}}',
			'mixed sliding_window and full_attention',
		],
		[
			'{"model_type":"dflash2","layer_types":["full_attention","full_attention"],"dflash_config":{"num_hidden_layers":2,"layer_types":["swa","full_attention"]}}',
			'mixed sliding_window and full_attention',
		],
		[
			'{"model_type":"dflash2","layer_types":["sliding_attention","full_attention"],"dflash_config":{"num_hidden_layers":2}}',
			'mixed sliding_window and full_attention',
		],
		[
			'{"model_type":"dflash2","layer_types":["local_attention","full_attention"]}',
			'mixed sliding_window and full_attention',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":["full_attention"]}',
			'layer_types length (1) must match num_hidden_layers (2)',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":["full_attention","full_attention","full_attention"]}',
			'layer_types length (3) must match num_hidden_layers (2)',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":[]}',
			'layer_types length (0) must match num_hidden_layers (2)',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":"full_attention"}',
			'must be an array of strings',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":null}',
			'must be an array of strings',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":[123, "full_attention"]}',
			'layer_types[0]" must be a string',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2,"layer_types":["linear_attention","linear_attention"]}',
			'unsupported layer_types[0]: "linear_attention"',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":2.5}',
			'strict integer',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":"2"}',
			'strict integer',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":true}',
			'strict integer',
		],
		[
			'{"model_type":"dflash2","num_hidden_layers":0}',
			'out of range (1..2147483647)',
		],
	]
	for bc in bad_cases {
		if _ := parse_dflash_config_json(bc[0], false) {
			assert false, 'invalid or mixed config must fail closed: ${bc[0]}'
		} else {
			assert err.msg().contains(bc[1]), 'unexpected error for ${bc[0]}: got "${err.msg()}", want substring "${bc[1]}"'
		}
	}

	// Verify load_dflash_drafter also rejects mixed SWA+full and accepts uniform full/SWA.
	tmp := os.join_path(os.temp_dir(), 'es_dflash_lt_${os.getpid()}')
	if os.exists(tmp) {
		os.rmdir_all(tmp) or { panic(err) }
	}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		if os.exists(tmp) {
			os.rmdir_all(tmp) or { eprintln('[test] WARN: failed to remove ${tmp}: ${err}') }
		}
	}
	write_test_safetensors_fc(os.join_path(tmp, 'model.safetensors'), [i64(8), 40]) or {
		panic(err)
	}
	os.write_file(os.join_path(tmp, 'config.json'), '{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"layer_types":["sliding_attention","full_attention"]}') or {
		panic(err)
	}
	if _ := load_dflash_drafter(tmp, false) {
		assert false, 'load_dflash_drafter must reject mixed sliding_attention + full_attention'
	} else {
		assert err.msg().contains('mixed sliding_window and full_attention'), 'unexpected load_dflash_drafter error: ${err.msg()}'
	}
	for uniform_lt in ['["full_attention","full_attention"]',
		'["sliding_attention","sliding_attention"]'] {
		os.write_file(os.join_path(tmp, 'config.json'), '{"model_type":"dflash2","num_hidden_layers":2,"hidden_size":8,"block_size":4,"layer_types":${uniform_lt}}') or {
			panic(err)
		}
		d_ok := load_dflash_drafter(tmp, false) or {
			assert false, 'load_dflash_drafter must accept uniform layer_types ${uniform_lt}: ${err}'
			return
		}
		assert d_ok.active
	}
}

fn test_dflash_drafter_tap_and_draft_fail_closed_when_not_ready() {
	mut dummy_f32 := f32(0.0)
	mut dr := DFlashDrafter{}
	no_lm := fn (_ voidptr, _ voidptr, _ int) ! {}
	tapped := dr.capture_target_tap(&dummy_f32, voidptr(&dummy_f32), 1, 1, 1, 64, 0,
		cuda.Stream(unsafe { nil })) or {
		assert false, 'capture_target_tap should return false when not ready: ${err}'
		return
	}
	assert !tapped
	if _ := dr.forward_draft_block([i32(1)], [i32(0)], [i32(4)], [i32(4)], voidptr(&dummy_f32),
		no_lm, 1, cuda.Stream(unsafe { nil })) {
		assert false, 'forward_draft_block must fail closed when drafter is not GPU-ready'
	} else {
		assert err.msg().contains('drafter not GPU-ready'), 'unexpected error: ${err.msg()}'
	}
	if _ := dr.forward_draft_tree(i32(1), i32(0), i32(4), i32(4), voidptr(&dummy_f32), no_lm, 8,
		2, cuda.Stream(unsafe { nil })) {
		assert false, 'forward_draft_tree must fail closed when drafter is not GPU-ready'
	} else {
		assert err.msg().contains('drafter not GPU-ready'), 'unexpected error: ${err.msg()}'
	}
}
