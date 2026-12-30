// Scope: Unit and boundary tests for pure L0 port DTOs and validators in model_vision_graph_ports.v.
// Targets: SharedGraphPoolGuard, validate_exl3_linear_launch, exl3_valid_bpw, LoopCDState,
//          VocabBitmask, CjkHeadBlock, is_cjk_codepoint, is_cjk_token, resolve_eos_tokens_3tier.
// Invariants: Every error branch fails closed with exact code, bitmask words stay exact across
//             multi-word boundaries, CJK bypass respects prompt script, and EOS tiers follow 1->2->3->0.
module contracts

fn test_shared_graph_pool_guard_invariants_and_lru() {
	if _ := new_shared_graph_pool_guard(-1, 1, 1, 128, 4, [0]) {
		assert false, 'negative device_id must fail'
	}
	if _ := new_shared_graph_pool_guard(0, 0, 1, 128, 4, [0]) {
		assert false, 'zero stream must fail'
	}
	if _ := new_shared_graph_pool_guard(0, 1, 0, 128, 4, [0]) {
		assert false, 'zero pool must fail'
	}
	if _ := new_shared_graph_pool_guard(0, 1, 1, 0, 4, [0]) {
		assert false, 'zero seq_max must fail'
	}

	mut g := new_shared_graph_pool_guard(0, 0x1001, 0x2002, 32768, 8, [0, 4]) or { panic(err) }
	assert g.static_kv_seq_cap == graph_max_tokens
	assert g.is_full_attn_layer(0) && g.is_full_attn_layer(4) && !g.is_full_attn_layer(2)
	g.validate_pool_invariants() or { panic(err) }

	// Stream mismatch and pool mismatch fail closed.
	if _ := g.request_capture(4, 0x9999, 0x2002) {
		assert false, 'stream mismatch must fail'
	}
	assert g.rejected_stream_mismatch_count == 1
	if _ := g.request_capture(4, 0x1001, 0x9999) {
		assert false, 'pool mismatch must fail'
	}
	if _ := g.request_capture(0, 0x1001, 0x2002) {
		assert false, 'zero token_count must fail'
	}

	// Exceeding graph_max_tokens falls back to eager.
	eager := g.request_capture(graph_max_tokens + 1, 0x1001, 0x2002) or { panic(err) }
	assert !eager.should_capture && eager.reason == 'exceeds_graph_max_tokens'
	assert g.eager_fallback_count == 1

	// New capture followed by cache hit with identical key, distinct miss on changed capture_key.
	g.capture_key = 'k1'
	d1 := g.request_capture(8, 0x1001, 0x2002) or { panic(err) }
	assert d1.should_capture && !d1.cache_hit && d1.graph_id == 1
	g.capture_key = 'k1'
	d1_hit := g.request_capture(8, 0x1001, 0x2002) or { panic(err) }
	assert d1_hit.should_capture && d1_hit.cache_hit && d1_hit.graph_id == 1
	g.capture_key = 'k2'
	d2 := g.request_capture(8, 0x1001, 0x2002) or { panic(err) }
	assert d2.should_capture && !d2.cache_hit && d2.graph_id == 2

	// Bounded cache eviction at 256 distinct keys and shapes.
	for i in 1 .. 270 {
		g.capture_key = 'shape_${i}'
		_ = g.request_capture(i, 0x1001, 0x2002) or { panic(err) }
	}
	assert g.captured_shapes.len <= 256
	assert g.captured_graph_keys.len <= 256
	g.validate_pool_invariants() or { panic(err) }

	// Duplicate and out-of-range full_attn_layers rejected.
	mut bad_dup := new_shared_graph_pool_guard(0, 1, 1, 64, 4, [1, 1]) or { panic(err) }
	if _ := bad_dup.validate_pool_invariants() {
		assert false, 'duplicate full_attn_layer must fail'
	}
	mut bad_range := new_shared_graph_pool_guard(0, 1, 1, 64, 4, [4]) or { panic(err) }
	if _ := bad_range.validate_pool_invariants() {
		assert false, 'out-of-range full_attn_layer must fail'
	}
	bad_layers := SharedGraphPoolGuard{
		capture_stream_id:  1
		shared_pool_handle: 1
		max_tokens:         64
		static_kv_seq_cap:  64
		num_model_layers:   0
	}
	mut layers_err := ''
	bad_layers.validate_pool_invariants() or { layers_err = err.msg() }
	assert layers_err.contains('num_model_layers=0'), 'expected num_model_layers=0 error, got "${layers_err}"'
}

fn test_validate_exl3_linear_launch_all_codes() {
	assert exl3_valid_bpw(1) && exl3_valid_bpw(8) && exl3_valid_bpw(103) && exl3_valid_bpw(105)
		&& exl3_valid_bpw(107)
	assert !exl3_valid_bpw(0) && !exl3_valid_bpw(9) && !exl3_valid_bpw(104)

	valid := Exl3LinearDesc{
		in_features:     128
		out_features:    128
		bits_per_weight: 4
		codebook_id:     2
	}
	is_r8, rc_ok := validate_exl3_linear_launch(&valid, 2, true, true, true, true, true, true, true)
	assert !is_r8 && rc_ok == 0

	// EXL3 error codes -1..-9.
	_, rc1 := validate_exl3_linear_launch(&valid, 0, true, true, true, true, true, true, true)
	assert rc1 == -1
	bad_align := Exl3LinearDesc{
		in_features:     130
		out_features:    128
		bits_per_weight: 4
		codebook_id:     0
	}
	_, rc2 := validate_exl3_linear_launch(&bad_align, 1, true, true, false, false, false, true, true)
	assert rc2 == -2
	bad_bpw := Exl3LinearDesc{
		in_features:     128
		out_features:    128
		bits_per_weight: 9
		codebook_id:     0
	}
	_, rc3 := validate_exl3_linear_launch(&bad_bpw, 1, true, true, false, false, false, true, true)
	assert rc3 == -3
	bad_cb := Exl3LinearDesc{
		in_features:     128
		out_features:    128
		bits_per_weight: 4
		codebook_id:     15
	}
	_, rc4 := validate_exl3_linear_launch(&bad_cb, 1, true, true, false, false, false, true, true)
	assert rc4 == -4
	bad_half := Exl3LinearDesc{
		in_features:     128
		out_features:    128
		bits_per_weight: 103
		codebook_id:     1
	}
	_, rc5 := validate_exl3_linear_launch(&bad_half, 1, true, true, false, false, false, true, true)
	assert rc5 == -5
	bad_pair := Exl3LinearDesc{
		in_features:     128
		out_features:    128
		bits_per_weight: 8
		codebook_id:     3
	}
	_, rc6 := validate_exl3_linear_launch(&bad_pair, 1, true, true, false, false, false, true, true)
	assert rc6 == -6
	_, rc7 := validate_exl3_linear_launch(&valid, 1, false, true, false, false, false, true, true)
	assert rc7 == -7
	_, rc8 := validate_exl3_linear_launch(&valid, 1, true, true, true, false, false, true, true)
	assert rc8 == -8
	bad_svh := Exl3LinearDesc{
		in_features:     128
		out_features:    144
		bits_per_weight: 4
		codebook_id:     0
	}
	_, rc9 := validate_exl3_linear_launch(&bad_svh, 1, true, true, false, true, false, true, true)
	assert rc9 == -9

	// EXLR8 path (codebook 6..14).
	r8 := Exl3LinearDesc{
		in_features:     128
		out_features:    128
		bits_per_weight: 4
		codebook_id:     8
	}
	is_r8_ok, r8_rc := validate_exl3_linear_launch(&r8, 1, true, true, true, true, true, true, true)
	assert is_r8_ok && r8_rc == 0
	is_r8_ns, r8_rc_ns := validate_exl3_linear_launch(&r8, 1, true, true, false, true, true, true, true)
	assert is_r8_ns && r8_rc_ns == -8
	is_r8_nx, r8_rc_nx := validate_exl3_linear_launch(&r8, 1, true, true, true, true, true, false, true)
	assert is_r8_nx && r8_rc_nx == -7
	bad_r8_al := Exl3LinearDesc{
		in_features:     144
		out_features:    128
		bits_per_weight: 4
		codebook_id:     8
	}
	is_r8_al, r8_rc_al := validate_exl3_linear_launch(&bad_r8_al, 1, true, true, true, true, true, true, true)
	assert is_r8_al && r8_rc_al == -2
}

fn test_loop_cd_state_and_vocab_bitmask() {
	mut s := new_loop_cd_state(3, 1, f32(0.02), f32(0.92))
	assert s.credits == f32(2.0)
	assert s.should_continue(0, f32(0.5), f32(0.1))
	assert !s.early_exited && s.passes_run == 1
	assert !s.should_continue(1, f32(0.01), f32(0.95))
	assert s.early_exited && s.passes_run == 2

	mut min2 := new_loop_cd_state(4, 2, f32(0.02), f32(0.92))
	assert min2.should_continue(0, f32(0.0), f32(1.0))
	assert !min2.should_continue(1, f32(0.0), f32(1.0))
	assert min2.early_exited

	mut clamped := new_loop_cd_state(0, 5, f32(0.02), f32(0.92))
	assert clamped.max_passes == 1 && clamped.min_passes == 1
	assert !clamped.should_continue(0, f32(0.5), f32(2.0))

	// Multi-word VocabBitmask (>32 tokens) plus OOB safety.
	mut bm := new_vocab_bitmask(40)
	assert bm.words.len == 2 && bm.allowed_count() == 0
	bm.set_allowed(-1)
	bm.set_allowed(40)
	bm.set_allowed(0)
	bm.set_allowed(32)
	bm.set_allowed(39)
	assert bm.is_allowed(0) && bm.is_allowed(32) && bm.is_allowed(39)
	assert !bm.is_allowed(-1) && !bm.is_allowed(40) && !bm.is_allowed(5)
	assert bm.allowed_count() == 3
	words := bm.as_u32_words()
	assert words[0] == u32(1)
	assert words[1] == (u32(1) | (u32(1) << u32(7)))
	bm.clear_allowed(32)
	assert !bm.is_allowed(32) && bm.allowed_count() == 2
	bm.allow_all()
	assert bm.allowed_count() == 40
}

fn test_cjk_head_block_and_eos_resolution() {
	def_cfg := CjkHeadBlockConfig{}
	assert is_cjk_codepoint(0x4E2D, def_cfg)
	assert is_cjk_codepoint(0x3042, def_cfg)
	assert is_cjk_codepoint(0xAC00, def_cfg)
	assert !is_cjk_codepoint(0xFF21, def_cfg)
	assert is_cjk_codepoint(0xFF21, CjkHeadBlockConfig{ block_fullwidth: true })
	assert is_cjk_token('a中b', def_cfg) && !is_cjk_token('hello', def_cfg)
	assert text_contains_cjk('你好') && !text_contains_cjk('ASCII only')

	vocab := ['hello', 'world', '你好', 'あ', '한', 'a中b', '<|im_end|>']
	hb := build_cjk_head_block(vocab, def_cfg)
	assert hb.blocked_count == 4
	assert hb.blocked_ids == [2, 3, 4, 5]
	assert hb.allowed_mask.is_allowed(0) && !hb.allowed_mask.is_allowed(2)
	assert hb.should_apply('English prompt')
	assert !hb.should_apply('请用中文回答')
	hb_off := build_cjk_head_block(vocab, CjkHeadBlockConfig{ enabled: false })
	assert hb_off.blocked_count == 0 && !hb_off.should_apply('English prompt')

	r1 := resolve_eos_tokens_3tier([2, 2, -1, 99], [5], vocab, vocab.len)
	assert r1.tier == 1 && r1.eos_ids == [2] && r1.source == 'generation_config'
	r2 := resolve_eos_tokens_3tier([-1, 99], [5, 1, 5], vocab, vocab.len)
	assert r2.tier == 2 && r2.eos_ids == [5, 1] && r2.source == 'config'
	r3 := resolve_eos_tokens_3tier([], [], vocab, vocab.len)
	assert r3.tier == 3 && r3.eos_ids == [6] && r3.source == 'vocab_sentinel_probe'
	r0 := resolve_eos_tokens_3tier([], [], ['a', 'b'], 2)
	assert r0.tier == 0 && r0.eos_ids.len == 0 && r0.source == 'none'
}
