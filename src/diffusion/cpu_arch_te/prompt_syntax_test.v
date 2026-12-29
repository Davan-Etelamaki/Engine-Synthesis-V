// Scope: Prompt emphasis AST, token weight scaling, step schedules, alternations, BREAK chunks, attribute cutoff, and choices.
// Targets: parse_weighted_prompt, apply_token_weights_f32, compile_prompt_schedule, split_prompt_chunks_break, pad_clip_chunk_ids, apply_attribute_cutoff_f32, expand_prompt_choices.
// Invariants: bit-exact identity on plain prompts/weight=1/strength=0, strict clamp [0.05, 4.0], hard cap <= 256, NaN/Inf and malformed input rejection.
// Integration: exercises ClipTextEncoder, T5TextEncoder, and QwenTextEncoder weighted prompt helpers for plain parity and weighted delta.
module cpu_arch_te

import math
import tokenizer
import diffusion.core

fn approx_f32(a f32, b f32, tol f64) bool {
	return math.abs(f64(a) - f64(b)) <= tol
}

fn ps_det_f32(seed u64, n int, scale f64) []f32 {
	mut out := []f32{len: n}
	mut s := seed
	for i := 0; i < n; i++ {
		s = s * u64(6364136223846793005) + u64(1442695040888963407)
		val := f64(i64(s >> 33) - i64(1 << 30)) / f64(1 << 30)
		out[i] = f32(val * scale)
	}
	return out
}

fn ps_make_clip_weights(cfg ClipEncoderConfig, seed u64) ClipTextWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	mut layers := []ClipLayerWeights{cap: cfg.num_layers}
	for li := 0; li < cfg.num_layers; li++ {
		ls := seed + u64(li + 1) * u64(100)
		layers << ClipLayerWeights{
			ln1_w: []f32{len: h, init: f32(1.0)}
			ln1_b: ps_det_f32(ls + 1, h, 0.05)
			q_w:   ps_det_f32(ls + 2, h * h, 0.2)
			q_b:   ps_det_f32(ls + 3, h, 0.05)
			k_w:   ps_det_f32(ls + 4, h * h, 0.2)
			k_b:   ps_det_f32(ls + 5, h, 0.05)
			v_w:   ps_det_f32(ls + 6, h * h, 0.2)
			v_b:   ps_det_f32(ls + 7, h, 0.05)
			o_w:   ps_det_f32(ls + 8, h * h, 0.2)
			o_b:   ps_det_f32(ls + 9, h, 0.05)
			ln2_w: []f32{len: h, init: f32(1.0)}
			ln2_b: ps_det_f32(ls + 10, h, 0.05)
			fc1_w: ps_det_f32(ls + 11, inter * h, 0.2)
			fc1_b: ps_det_f32(ls + 12, inter, 0.05)
			fc2_w: ps_det_f32(ls + 13, h * inter, 0.2)
			fc2_b: ps_det_f32(ls + 14, h, 0.05)
		}
	}
	return ClipTextWeights{
		token_emb:   ps_det_f32(seed + 1, cfg.vocab_size * h, 0.3)
		pos_emb:     ps_det_f32(seed + 2, cfg.max_position_embeddings * h, 0.1)
		layers:      layers
		final_ln_w:  []f32{len: h, init: f32(1.0)}
		final_ln_b:  ps_det_f32(seed + 3, h, 0.05)
		text_proj_w: if cfg.has_projection {
			ps_det_f32(seed + 4, cfg.projection_dim * h, 0.25)
		} else {
			[]f32{}
		}
	}
}

fn ps_make_t5_weights(cfg T5EncoderConfig, seed u64) T5TextWeights {
	h := cfg.hidden_size
	inner := cfg.num_heads * cfg.head_dim
	inter := cfg.intermediate_size
	mut layers := []T5LayerWeights{cap: cfg.num_layers}
	for li := 0; li < cfg.num_layers; li++ {
		ls := seed + u64(li + 1) * u64(100)
		layers << T5LayerWeights{
			ln1_w:  []f32{len: h, init: f32(1.0)}
			q_w:    ps_det_f32(ls + 1, inner * h, 0.2)
			k_w:    ps_det_f32(ls + 2, inner * h, 0.2)
			v_w:    ps_det_f32(ls + 3, inner * h, 0.2)
			o_w:    ps_det_f32(ls + 4, h * inner, 0.2)
			ln2_w:  []f32{len: h, init: f32(1.0)}
			wi_0_w: ps_det_f32(ls + 5, inter * h, 0.2)
			wi_1_w: ps_det_f32(ls + 6, inter * h, 0.2)
			wo_w:   ps_det_f32(ls + 7, h * inter, 0.2)
		}
	}
	return T5TextWeights{
		token_emb:  ps_det_f32(seed + 1, cfg.vocab_size * h, 0.3)
		rel_bias:   ps_det_f32(seed + 2, cfg.rel_bias_num_buckets * cfg.num_heads, 0.1)
		layers:     layers
		final_ln_w: []f32{len: h, init: f32(1.0)}
	}
}

fn ps_make_qwen_cfg() QwenTextEncoderConfig {
	return QwenTextEncoderConfig{
		preset:              .qwen3_vl_8b
		num_hidden_layers:   1
		hidden_size:         8
		intermediate_size:   16
		num_attention_heads: 2
		num_key_value_heads: 1
		head_dim:            4
		vocab_size:          128
		rope_theta:          5000000.0
		rms_norm_eps:        1e-6
		mrope_section:       [1, 1, 0]!
		interleaved_mrope:   true
		has_vision:          false
		weight_format:       .bf16
	}
}

fn ps_make_qwen_weights(cfg QwenTextEncoderConfig, seed u64) QwenTextEncoderWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	q_dim := cfg.num_attention_heads * cfg.head_dim
	kv_dim := cfg.num_key_value_heads * cfg.head_dim
	mut layers := []QwenEncoderLayerWeights{cap: cfg.num_hidden_layers}
	for li := 0; li < cfg.num_hidden_layers; li++ {
		ls := seed + u64(li + 1) * u64(100)
		layers << QwenEncoderLayerWeights{
			input_norm: []f32{len: h, init: f32(1.0)}
			post_norm:  []f32{len: h, init: f32(1.0)}
			wq:         ps_det_f32(ls + 1, q_dim * h, 0.2)
			wk:         ps_det_f32(ls + 2, kv_dim * h, 0.2)
			wv:         ps_det_f32(ls + 3, kv_dim * h, 0.2)
			wo:         ps_det_f32(ls + 4, h * q_dim, 0.2)
			w_gate:     ps_det_f32(ls + 5, inter * h, 0.2)
			w_up:       ps_det_f32(ls + 6, inter * h, 0.2)
			w_down:     ps_det_f32(ls + 7, h * inter, 0.2)
		}
	}
	return QwenTextEncoderWeights{
		embed_tokens: ps_det_f32(seed + 1, cfg.vocab_size * h, 0.3)
		final_norm:   []f32{len: h, init: f32(1.0)}
		layers:       layers
	}
}

fn make_test_bpe_tok() tokenizer.BpeTokenizer {
	mut vocab := map[string]u32{}
	vocab['a'] = 1
	vocab['b'] = 2
	vocab['c'] = 3
	vocab['d'] = 4
	vocab[' '] = 5
	vocab['e'] = 6
	vocab['f'] = 7
	return tokenizer.new_bpe_tokenizer(vocab, []string{}, map[string]u32{})
}

fn make_test_unigram_tok() tokenizer.UnigramTokenizer {
	return tokenizer.new_unigram_tokenizer_from_pieces([
		tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '</s>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 },
		tokenizer.UnigramPiece{ token: 'a', score: -1.0 },
		tokenizer.UnigramPiece{ token: 'b', score: -1.0 },
		tokenizer.UnigramPiece{ token: 'c', score: -1.0 },
		tokenizer.UnigramPiece{ token: ' ', score: -0.5 },
	])
}

fn test_parse_weighted_prompt_and_clamping() {
	assert !core.has_prompt_emphasis('plain mountain sunset')
	plain := core.parse_weighted_prompt('plain mountain sunset')
	assert plain.len == 1
	assert plain[0].text == 'plain mountain sunset'
	assert plain[0].weight == f32(1.0)

	assert core.parse_weighted_prompt('').len == 0

	sp1 := core.parse_weighted_prompt('(cat:1.3)')
	assert sp1.len == 1
	assert sp1[0].text == 'cat'
	assert approx_f32(sp1[0].weight, 1.3, 1e-5)

	sp2 := core.parse_weighted_prompt('((term))')
	assert sp2.len == 1
	assert sp2[0].text == 'term'
	assert approx_f32(sp2[0].weight, 1.21, 1e-5)

	sp3 := core.parse_weighted_prompt('[term]')
	assert sp3.len == 1
	assert sp3[0].text == 'term'
	assert approx_f32(sp3[0].weight, f32(1.0 / 1.1), 1e-5)

	sp_nest := core.parse_weighted_prompt('((a:1.2) b)')
	assert sp_nest.len == 2
	assert sp_nest[0].text == 'a'
	assert approx_f32(sp_nest[0].weight, 1.32, 1e-5)
	assert sp_nest[1].text == ' b'
	assert approx_f32(sp_nest[1].weight, 1.1, 1e-5)

	sp_esc := core.parse_weighted_prompt('\\(literal\\) \\[box\\] \\\\slash')
	assert sp_esc.len == 1
	assert sp_esc[0].text == '(literal) [box] \\slash'
	assert sp_esc[0].weight == f32(1.0)

	sp_hi := core.parse_weighted_prompt('(loud:9.9)')
	assert sp_hi.len == 1 && sp_hi[0].weight == f32(4.0)

	sp_lo := core.parse_weighted_prompt('(quiet:0.001)')
	assert sp_lo.len == 1 && sp_lo[0].weight == f32(0.05)

	sp_neg := core.parse_weighted_prompt('(neg:-2.0)')
	assert sp_neg.len == 1 && sp_neg[0].weight == f32(0.05)

	// Malformed & boundary prompt syntax cases (M7).
	unclosed := core.parse_weighted_prompt('(cat')
	assert unclosed.len >= 1 && unclosed[0].text.contains('cat')
	unmatched := core.parse_weighted_prompt('cat)')
	assert unmatched.len >= 1 && unmatched[0].text.contains('cat')
	assert core.parse_weighted_prompt('()').len == 0
	assert core.parse_weighted_prompt('(:1.5)').len == 0
	assert core.parse_weighted_prompt('   ').len == 1
	// Deeply nested parens must terminate cleanly without stack overflow or NaN/Inf.
	deep := '('.repeat(64) + 'fox' + ')'.repeat(64)
	sp_deep := core.parse_weighted_prompt(deep)
	assert sp_deep.len == 1 && !math.is_nan(f64(sp_deep[0].weight)) && !math.is_inf(f64(sp_deep[0].weight), 0)
	assert sp_deep[0].weight <= f32(4.0)
	for bad_w in ['(cat:nan)', '(cat:inf)', '(cat:abc)'] {
		sp_bad := core.parse_weighted_prompt(bad_w)
		assert sp_bad.len >= 1
		assert !math.is_nan(f64(sp_bad[0].weight)) && !math.is_inf(f64(sp_bad[0].weight), 0)
	}
}

fn test_apply_token_weights_f32_identity_norm_and_guards() {
	embeds := [f32(1.0), -2.0, 3.0, 4.0, -5.0, 6.0]
	ident := core.apply_token_weights_f32(embeds, 3, [f32(1.0), 1.0], true) or { panic(err) }
	assert ident == embeds

	// Uniform non-1 weights with preserve_mean_norm restore exact original vectors.
	uniform := core.apply_token_weights_f32(embeds, 3, [f32(2.5), 2.5], true) or { panic(err) }
	for i := 0; i < embeds.len; i++ {
		assert approx_f32(uniform[i], embeds[i], 1e-5)
	}

	// Non-uniform weights preserve mean per-token L2 norm while boosting token 0 relative to token 1.
	weighted := core.apply_token_weights_f32(embeds, 3, [f32(2.0), 0.5], true) or { panic(err) }
	orig_n0 := math.sqrt(1.0 + 4.0 + 9.0)
	orig_n1 := math.sqrt(16.0 + 25.0 + 36.0)
	new_n0 := math.sqrt(f64(weighted[0] * weighted[0] + weighted[1] * weighted[1] + weighted[2] * weighted[2]))
	new_n1 := math.sqrt(f64(weighted[3] * weighted[3] + weighted[4] * weighted[4] + weighted[5] * weighted[5]))
	assert math.abs((orig_n0 + orig_n1) - (new_n0 + new_n1)) <= 1e-4
	assert new_n0 / new_n1 > orig_n0 / orig_n1 * 3.9

	// Without mean norm preservation, scaling is exact elementwise multiply.
	raw := core.apply_token_weights_f32(embeds, 3, [f32(2.0), 0.5], false) or { panic(err) }
	assert approx_f32(raw[0], 2.0, 1e-6)
	assert approx_f32(raw[3], 2.0, 1e-6)

	// Negative guards: dim mismatch, weight len mismatch, NaN.
	if _ := core.apply_token_weights_f32(embeds, 4, [f32(1.0)], false) {
		assert false
	}
	if _ := core.apply_token_weights_f32(embeds, 3, [f32(1.0)], false) {
		assert false
	}
	if _ := core.apply_token_weights_f32([f32(math.nan()), 1.0, 1.0], 3, [f32(1.0)], false) {
		assert false
	}
	if _ := core.apply_token_weights_f32([f32(1.0), 1.0, 1.0], 3, [f32(math.inf(1))], false) {
		assert false
	}
	// Zero-vector embeddings must not divide by zero when preserve_mean_norm=true.
	zeros := [f32(0.0), 0.0, 0.0, 0.0, 0.0, 0.0]
	zw := core.apply_token_weights_f32(zeros, 3, [f32(2.0), 0.5], true) or { panic(err) }
	for v in zw {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0) && v == 0.0
	}
	if _ := core.apply_token_weights_f32(embeds, 0, [f32(1.0), 1.0], true) {
		assert false
	}
	if _ := core.apply_token_weights_f32(embeds, -3, [f32(1.0), 1.0], true) {
		assert false
	}
	if _ := core.apply_token_weights_f32([f32(math.inf(1)), 1.0, 1.0], 3, [f32(1.0)], false) {
		assert false
	}
}

fn test_compile_prompt_schedule_and_alternations() {
	// Fractional trigger [from:to:when].
	sched := core.compile_prompt_schedule('a [cat:dog:0.5] b', 4) or { panic(err) }
	assert sched == ['a cat b', 'a cat b', 'a dog b', 'a dog b']

	entries := core.compile_prompt_schedule_entries('a [cat:dog:0.5] b', 4) or { panic(err) }
	assert entries.len == 2
	assert entries[0].step == 0 && entries[0].prompt == 'a cat b'
	assert entries[1].step == 2 && entries[1].prompt == 'a dog b'

	// Integer step trigger and [:to:when] empty-from form.
	sched_int := core.compile_prompt_schedule('[:sunset:2]', 4) or { panic(err) }
	assert sched_int == ['', '', 'sunset', 'sunset']

	// Alternating [a|b|c] deterministic step % len.
	alt := core.compile_prompt_schedule('[red|green|blue]', 5) or { panic(err) }
	assert alt == ['red', 'green', 'blue', 'red', 'green']

	// Escaped pipe preserved literally.
	esc := core.compile_prompt_schedule('a\\|b [x\\|y|z]', 3) or { panic(err) }
	assert esc == ['a|b x|y', 'a|b z', 'a|b x|y']

	// Nested combination + weighted paren colon does not split schedule.
	nested := core.compile_prompt_schedule('[(cat:1.2):[bird|fish]:0.5]', 6) or { panic(err) }
	assert nested == ['(cat:1.2)', '(cat:1.2)', '(cat:1.2)', 'fish', 'bird', 'fish']

	// Plain [term] de-emphasis stays intact for parse_weighted_prompt.
	keep_emph := core.compile_prompt_schedule('[soft] [(glow:1.3)]', 2) or { panic(err) }
	assert keep_emph == ['[soft] [(glow:1.3)]', '[soft] [(glow:1.3)]']

	// Invalid step count / triggers rejected.
	if _ := core.compile_prompt_schedule('a', 0) {
		assert false
	}
	if _ := core.compile_prompt_schedule('[a:b:1.5]', 4) {
		assert false
	}
	if _ := core.compile_prompt_schedule('[a:b:-1]', 4) {
		assert false
	}
	if _ := core.compile_prompt_schedule('[a:b:xyz]', 4) {
		assert false
	}
	if _ := core.compile_prompt_schedule('[a:b:nan]', 4) {
		assert false
	}
	if _ := core.compile_prompt_schedule('[a:b:inf]', 4) {
		assert false
	}
	// Boundary steps=1 and triggers 0.0 / 1.0.
	s1 := core.compile_prompt_schedule('[cat:dog:0.0]', 1) or { panic(err) }
	assert s1.len == 1
	s1_end := core.compile_prompt_schedule('[cat:dog:1.0]', 4) or { panic(err) }
	assert s1_end == ['cat', 'cat', 'cat', 'cat']
}

fn test_break_chunk_split_and_clip_chunk_padding() {
	chunks := core.split_prompt_chunks_break('  first part  BREAK second BREAK  BREAK breakfast break outbreak  ')
	assert chunks == ['first part', 'second', 'breakfast break outbreak']

	assert core.split_prompt_chunks_break('   BREAK  ').len == 0

	// 0 tokens -> 1 isolated block of content_len + 2.
	p0 := core.pad_clip_chunk_ids([]int{}, 4, 100, 101, 0)
	assert p0 == [100, 101, 0, 0, 0, 0]

	// 5 tokens with content_len=4 -> 2 isolated blocks (total 12), chunk 1 never shifts chunk 2.
	p5 := core.pad_clip_chunk_ids([10, 11, 12, 13, 14], 4, 100, 101, 0)
	assert p5 == [100, 10, 11, 12, 13, 101, 100, 14, 101, 0, 0, 0]

	// Separate BREAK chunks padded independently so chunk 2 always starts at block boundary.
	pb := core.pad_clip_chunks_break_ids([[7, 8], [9]], 4, 100, 101, 0)
	assert pb == [100, 7, 8, 101, 0, 0, 100, 9, 101, 0, 0, 0]

	// Standard 75-content-token CLIP block isolation (77 each).
	mut ids76 := []int{len: 76}
	for i := 0; i < 76; i++ {
		ids76[i] = i + 1
	}
	p76 := core.pad_clip_chunk_ids(ids76, 75, 49406, 49407, 0)
	assert p76.len == 154
	assert p76[0] == 49406 && p76[76] == 49407
	assert p76[77] == 49406 && p76[78] == 76 && p76[79] == 49407 && p76[153] == 0
}

fn test_attribute_cutoff_and_unmasked_bit_exact() {
	embeds := [
		f32(1.0),
		2.0,
		3.0,
		f32(10.0),
		20.0,
		30.0,
		f32(-4.0),
		-5.0,
		-6.0,
	]
	ref := [f32(0.0), 0.0, 0.0]
	cutoff := core.AttributeCutoff{
		targets: ['Blue']
		padding: '_'
		weight:  1.0
	}
	mask := core.build_cutoff_token_mask(['cat', ' blue ', 'sky'], &cutoff)
	assert mask == [false, true, false]

	// strength == 0 is bit-exact identity.
	id_out := core.apply_attribute_cutoff_f32(embeds, 3, mask, ref, 0.0) or { panic(err) }
	assert id_out == embeds

	// strength == 0.5 attenuates strictly row 1; rows 0 and 2 are bit-exact.
	half_out := core.apply_attribute_cutoff_f32(embeds, 3, mask, ref, 0.5) or { panic(err) }
	assert half_out[0] == embeds[0] && half_out[1] == embeds[1] && half_out[2] == embeds[2]
	assert approx_f32(half_out[3], 5.0, 1e-6)
	assert approx_f32(half_out[4], 10.0, 1e-6)
	assert approx_f32(half_out[5], 15.0, 1e-6)
	assert half_out[6] == embeds[6] && half_out[7] == embeds[7] && half_out[8] == embeds[8]

	// strength == 1.0 sets row 1 exactly to target_ref.
	full_out := core.apply_attribute_cutoff_f32(embeds, 3, mask, ref, 1.0) or { panic(err) }
	assert full_out[3] == 0.0 && full_out[4] == 0.0 && full_out[5] == 0.0
	assert full_out[0] == embeds[0] && full_out[8] == embeds[8]

	// Negative guards.
	if _ := core.apply_attribute_cutoff_f32(embeds, 3, mask, ref, 1.5) {
		assert false
	}
	if _ := core.apply_attribute_cutoff_f32(embeds, 3, mask, [f32(1.0)], 0.5) {
		assert false
	}
	if _ := core.apply_attribute_cutoff_f32(embeds, 3, [true], ref, 0.5) {
		assert false
	}
	if _ := core.apply_attribute_cutoff_f32(embeds, 3, mask, [f32(math.nan()), 0.0, 0.0], 0.5) {
		assert false
	}
}

fn test_expand_prompt_choices_deterministic_and_hard_cap() {
	a := core.expand_prompt_choices('{red|blue} {cat|{dog|fox}}', 42, 16) or { panic(err) }
	b := core.expand_prompt_choices('{red|blue} {cat|{dog|fox}}', 42, 16) or { panic(err) }
	assert a.len == 6
	assert a == b
	assert 'red cat' in a
	assert 'blue fox' in a
	assert 'red dog' in a

	// Different seed changes deterministic ordering for same set (L6).
	mut diff_seed := false
	for probe_seed in [u64(99999), 1234567, 7777777] {
		c := core.expand_prompt_choices('{red|blue} {cat|{dog|fox}}', probe_seed, 16) or { panic(err) }
		assert c.len == 6
		for item in a {
			assert item in c
		}
		if c != a {
			diff_seed = true
			break
		}
	}
	assert diff_seed, 'different seed must change deterministic ordering'

	// Escaped braces and pipe stay literal.
	lit := core.expand_prompt_choices('\\{keep\\|me\\}', 1, 4) or { panic(err) }
	assert lit == ['{keep|me}']

	// Hard cap > 256 or <= 0 rejected.
	if _ := core.expand_prompt_choices('{a|b}', 1, 257) {
		assert false
	}
	if _ := core.expand_prompt_choices('{a|b}', 1, 0) {
		assert false
	}
	// Combinatorial bomb (2^10 = 1024 > 256) rejected fail-fast.
	bomb := '{a|b}{a|b}{a|b}{a|b}{a|b}{a|b}{a|b}{a|b}{a|b}{a|b}'
	if _ := core.expand_prompt_choices(bomb, 1, 256) {
		assert false
	}
	// Exceeding caller max_combos rejected.
	if _ := core.expand_prompt_choices('{a|b|c}{1|2|3}', 1, 8) {
		assert false
	}
	// Unmatched brace rejected.
	if _ := core.expand_prompt_choices('{a|b', 1, 8) {
		assert false
	}
}

fn test_text_encoders_weighted_prompt_parity_and_delta() {
	// CLIP-L tiny encoder parity + weighted delta + BREAK chunk isolation.
	clip_cfg := ClipEncoderConfig{
		variant:                 'clip_tiny'
		hidden_size:             8
		num_layers:              1
		num_heads:               2
		head_dim:                4
		intermediate_size:       16
		max_position_embeddings: 8
		vocab_size:              16
		layer_norm_eps:          f32(1e-5)
		quick_gelu:              true
		has_projection:          false
		projection_dim:          8
		bos_token_id:            u32(10)
		eos_token_id:            u32(11)
		pad_token_id:            u32(0)
		weight_format:           .bf16
	}
	mut clip_enc := new_clip_encoder(&clip_cfg, ps_make_clip_weights(clip_cfg, 17)) or {
		panic(err)
	}
	bpe := make_test_bpe_tok()
	clip_enc.set_bpe_tokenizer(&bpe)

	base_clip := clip_enc.encode_prompt('ab cd', unsafe { nil }) or { panic(err) }
	plain_w_clip := clip_enc.encode_weighted_prompt('ab cd', unsafe { nil }, true) or { panic(err) }
	assert plain_w_clip.hidden_states == base_clip.hidden_states
	assert plain_w_clip.pooled_output == base_clip.pooled_output

	emph_clip := clip_enc.encode_weighted_prompt('(ab:2.0) [cd]', unsafe { nil }, true) or {
		panic(err)
	}
	assert emph_clip.hidden_states != base_clip.hidden_states

	break_outs := clip_enc.encode_prompt_chunked_break('ab BREAK cd', unsafe { nil }) or {
		panic(err)
	}
	assert break_outs.len == 2
	assert break_outs[0].seq_len == clip_cfg.max_position_embeddings
	assert break_outs[1].seq_len == clip_cfg.max_position_embeddings

	// T5 tiny encoder parity + weighted delta.
	t5_cfg := T5EncoderConfig{
		variant:               't5_tiny'
		hidden_size:           8
		num_layers:            1
		num_heads:             2
		head_dim:              4
		intermediate_size:     16
		max_length:            16
		vocab_size:            16
		rms_eps:               f32(1e-6)
		rel_bias_num_buckets:  8
		rel_bias_max_distance: 16
		eos_token_id:          u32(1)
		pad_token_id:          u32(0)
		weight_format:         .bf16
	}
	mut t5_enc := new_t5_encoder(&t5_cfg, ps_make_t5_weights(t5_cfg, 29)) or { panic(err) }
	uni := make_test_unigram_tok()
	t5_enc.set_unigram_tokenizer(&uni)

	base_t5 := t5_enc.encode_prompt('ab c', unsafe { nil }) or { panic(err) }
	plain_w_t5 := t5_enc.encode_weighted_prompt('ab c', unsafe { nil }, true) or { panic(err) }
	assert plain_w_t5.hidden_states == base_t5.hidden_states

	emph_t5 := t5_enc.encode_weighted_prompt('(ab:2.0) [c]', unsafe { nil }, true) or { panic(err) }
	assert emph_t5.hidden_states != base_t5.hidden_states

	// Qwen tiny encoder parity + weighted delta with minimal real BpeTokenizer.
	q_cfg := ps_make_qwen_cfg()
	mut q_vocab := map[string]u32{}
	q_vocab['ab'] = u32(4)
	q_vocab['cd'] = u32(5)
	q_vocab['ef'] = u32(6)
	q_vocab[' '] = u32(7)
	q_vocab['a'] = u32(8)
	q_vocab['b'] = u32(9)
	q_vocab['c'] = u32(10)
	q_vocab['d'] = u32(11)
	q_vocab['e'] = u32(12)
	q_vocab['f'] = u32(13)
	mut q_tok := tokenizer.new_bpe_tokenizer(q_vocab, []string{}, map[string]u32{})
	q_base := new_qwen_text_encoder(&q_cfg, ps_make_qwen_weights(q_cfg, 41)) or { panic(err) }
	q_enc := QwenTextEncoder{
		cfg:     q_base.cfg
		weights: q_base.weights
		bpe:     &q_tok
	}
	qc, qu, ql := q_enc.encode_prompt('ab cd', 'ef', []core.EmbeddingUnit{}) or { panic(err) }
	qwc, qwu, qwl := q_enc.encode_weighted_prompt('ab cd', 'ef', []core.EmbeddingUnit{}, true) or {
		panic(err)
	}
	assert ql == qwl && qc == qwc && qu == qwu

	qec, _, _ := q_enc.encode_weighted_prompt('(ab:2.0) [cd]', 'ef', []core.EmbeddingUnit{}, true) or {
		panic(err)
	}
	assert qec != qc
}
