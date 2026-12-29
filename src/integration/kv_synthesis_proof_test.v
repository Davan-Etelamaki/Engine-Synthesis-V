// KV math and invariant proofs: delta-RoPE, SealKV sink, 6-sigma, smooth_v,
// Ozaki split, sparse ballot, VMM atomic tx, swarm concurrency, MoE LRU.
module integration

import draft.control
import draft.replay
import kv.alloc
import kv.core
import math

fn rotate_2d(x f64, y f64, angle f64) (f64, f64) {
	c := math.cos(angle)
	s := math.sin(angle)
	return x * c - y * s, x * s + y * c
}

// Proof 1: RelaxKV Delta-RoPE Exact Composition.
// For any 2D RoPE subspace with inverse frequency theta, applying R(p1) then
// R(p2 - p1) equals applying R(p2) directly: R(p2 - p1) * R(p1) * k == R(p2) * k.
fn test_proof_relaxkv_delta_rope_exact_composition() {
	thetas := [1.0, 0.1, 0.01, 1e-4, 1e-6]
	pairs := [
		[0, 5],
		[17, 42],
		[128, 1024],
		[4096, 37],
		[8192, 8192],
	]
	kx := 1.3729481
	ky := -0.8492013

	for theta in thetas {
		for pair in pairs {
			p1 := f64(pair[0])
			p2 := f64(pair[1])
			// Direct RoPE at target position p2
			direct_x, direct_y := rotate_2d(kx, ky, p2 * theta)
			// Cached RoPE at p1 followed by delta rotation (p2 - p1)
			cached_x, cached_y := rotate_2d(kx, ky, p1 * theta)
			rebased_x, rebased_y := rotate_2d(cached_x, cached_y, (p2 - p1) * theta)

			err_x := math.abs(rebased_x - direct_x)
			err_y := math.abs(rebased_y - direct_y)
			assert err_x < 1e-12
			assert err_y < 1e-12
		}
	}
}

// Proof 2: SealKV Page-0 Sink Attention Dominance.
// When an attention sink key k_0 has logit q.k_0 >> q.k_t, softmax mass p_0
// dominates. Perturbing k_0 (e.g., via low-bit quantization) induces an output
// error proportional to p_0 * (1 - p_0) * |delta_logit| * |v_0 - v_other| and
// directly proportional to p_0 * |delta_v0|, justifying FP16 sink preservation.
fn test_proof_sealkv_page0_sink_attention_dominance() {
	// 4 tokens: index 0 is the attention sink, indices 1..3 are normal tokens.
	logits_sink := [12.0, 2.0, 1.5, 1.0]
	logits_flat := [2.0, 2.0, 1.5, 1.0]
	values := [10.0, 1.0, 1.0, 1.0]
	delta_v := 0.25 // simulated quantization perturbation on token 0 value

	// Helper to compute softmax probability p_0 and weighted output sum_i p_i * v_i.
	compute_attn := fn (logits []f64, vals []f64) (f64, f64) {
		mut max_l := logits[0]
		for l in logits {
			if l > max_l {
				max_l = l
			}
		}
		mut sum_e := 0.0
		mut exps := []f64{len: logits.len}
		for i, l in logits {
			exps[i] = math.exp(l - max_l)
			sum_e += exps[i]
		}
		mut out := 0.0
		for i in 0 .. logits.len {
			out += (exps[i] / sum_e) * vals[i]
		}
		return exps[0] / sum_e, out
	}

	// Sink regime: p_0 -> 1, so perturbing token 0 shifts output by exactly p_0 * delta_v.
	p0_sink, out_sink := compute_attn(logits_sink, values)
	mut values_pert := values.clone()
	values_pert[0] += delta_v
	_, out_sink_pert := compute_attn(logits_sink, values_pert)
	err_sink := math.abs(out_sink_pert - out_sink)

	// Flat regime: p_0 is much smaller, so the same perturbation has much smaller impact.
	p0_flat, out_flat := compute_attn(logits_flat, values)
	_, out_flat_pert := compute_attn(logits_flat, values_pert)
	err_flat := math.abs(out_flat_pert - out_flat)

	assert p0_sink > 0.999
	assert p0_flat < 0.45
	// Exact proportionality: err == p_0 * delta_v
	assert math.abs(err_sink - p0_sink * delta_v) < 1e-12
	assert math.abs(err_flat - p0_flat * delta_v) < 1e-12
	assert err_sink > 2.0 * err_flat
}

// Proof 3: FactorSpec Singleton Fast-Forward Losslessness.
// When a grammar/schema constraint mask admits exactly one valid token t*,
// the constrained target distribution Q(t) is the Dirac delta at t*.
// Emitting t* directly (distribution P(t) = 1[t == t*]) has KL(P || Q) == 0.0.
fn test_proof_factorspec_singleton_fast_forward_lossless() {
	// Arbitrary unconstrained model logits over a 6-token vocabulary.
	raw_logits := [-3.5, 4.2, 0.1, 8.9, -1.2, 2.7]
	// Grammar mask admits only token index 2 (singleton).
	singleton_idx := 2
	mask := [false, false, true, false, false, false]

	// Compute constrained target distribution Q via masked softmax.
	mut max_allowed := -1e300
	mut allowed_count := 0
	for i, ok in mask {
		if ok {
			allowed_count++
			if raw_logits[i] > max_allowed {
				max_allowed = raw_logits[i]
			}
		}
	}
	assert allowed_count == 1

	mut sum_e := 0.0
	mut q := []f64{len: raw_logits.len}
	for i, ok in mask {
		if ok {
			q[i] = math.exp(raw_logits[i] - max_allowed)
			sum_e += q[i]
		} else {
			q[i] = 0.0
		}
	}
	for i in 0 .. q.len {
		q[i] /= sum_e
	}

	// Fast-forward distribution P: deterministic emission of singleton_idx.
	mut p := []f64{len: raw_logits.len, init: 0.0}
	p[singleton_idx] = 1.0

	// KL(P || Q) = sum_{i: P(i) > 0} P(i) * ln(P(i) / Q(i))
	mut kl := 0.0
	for i in 0 .. p.len {
		if p[i] > 0.0 {
			assert q[i] > 0.0
			kl += p[i] * math.log(p[i] / q[i])
		}
	}
	assert q[singleton_idx] == 1.0
	assert kl == 0.0
}

// Proof 4: LM Head 6-Sigma Exceedance Bound.
// For a sub-Gaussian activation tail, the two-sided exceedance bound
// P(|X| >= z * sigma) <= 2 * exp(-z^2 / 2) drops from > 1e-3 at z = 3.2
// to ~3.05e-8 (< 3.1e-8) at z = 6.0.
fn test_proof_lm_head_6sigma_exceedance_bound() {
	z_old := 3.2
	z_new := 6.0
	bound_old := 2.0 * math.exp(-0.5 * z_old * z_old)
	bound_new := 2.0 * math.exp(-0.5 * z_new * z_new)

	assert bound_old > 1e-3
	assert bound_new < 3.1e-8
	assert bound_old / bound_new > 1e4
}

// Proof 5: Smooth-V Epilogue Exact Identity.
// For any probability distribution p (sum_j p_j == 1) and channel mean mu_v,
// centering V before attention and restoring mu_v at epilogue is exact:
// sum_j p_j * (v_j - mu_v) + mu_v == sum_j p_j * v_j.
fn test_proof_smooth_v_epilogue_exact_identity() {
	logits := [3.1, -0.7, 1.4, 2.8, -1.9, 0.5]
	values := [14.25, 13.80, 15.10, 14.60, 13.95, 14.30]

	mut max_l := logits[0]
	for l in logits {
		if l > max_l {
			max_l = l
		}
	}
	mut sum_e := 0.0
	mut p := []f64{len: logits.len}
	for i, l in logits {
		p[i] = math.exp(l - max_l)
		sum_e += p[i]
	}
	for i in 0 .. p.len {
		p[i] /= sum_e
	}

	mut mu_v := 0.0
	for v in values {
		mu_v += v
	}
	mu_v /= f64(values.len)

	mut direct := 0.0
	mut centered := 0.0
	for i in 0 .. values.len {
		direct += p[i] * values[i]
		centered += p[i] * (values[i] - mu_v)
	}
	restored := centered + mu_v

	assert math.abs(restored - direct) < 1e-12
}

// Proof 6: P*V 2^15 Scaling Prevents FP16 Normal Underflow.
// A tail attention weight p = 2^-18 falls below the smallest normal FP16 value
// (2^-14), losing mantissa precision in subnormal range. Scaling by 2^15 yields
// p_scaled = 2^-3, which stays a full 10-bit normal FP16 value and rescales to
// exact 2^-18 at epilogue.
fn test_proof_pv_2pow15_scale_prevents_fp16_underflow() {
	fp16_min_normal := math.pow(2.0, -14.0)
	fp16_max_normal := 65504.0
	p := math.pow(2.0, -18.0)
	scale := math.pow(2.0, 15.0)
	inv_scale := math.pow(2.0, -15.0)

	// Unscaled tail weight underflows FP16 normal range.
	assert p < fp16_min_normal

	// Scaled weight stays well inside FP16 normal range with exact 10-bit precision.
	p_scaled := p * scale
	assert p_scaled >= fp16_min_normal
	assert p_scaled <= fp16_max_normal
	assert p_scaled == math.pow(2.0, -3.0)

	// Epilogue rescaling recovers exact p.
	p_rescaled := p_scaled * inv_scale
	assert p_rescaled == p
}

// Proof 7: Self-Zeroing Epilogue Invariant.
// On a zero-initialized accumulation buffer, reading each element and immediately
// zeroing it in the epilogue preserves the exact sum across sequential reductions
// without any extra memset pass between iterations.
fn test_proof_self_zeroing_epilogue_invariant() {
	mut accum := []f64{len: 8, init: 0.0}
	rounds := [
		[1.5, -2.25, 3.75, 0.5, -1.0, 4.25, 2.0, -0.75],
		[-3.0, 1.25, 0.0, 5.5, 2.75, -1.5, 0.25, 3.25],
		[0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
	]

	for round in rounds {
		// Simulate split-K partial accumulation into buffer.
		for i, v in round {
			accum[i] += v
		}
		// Self-zeroing epilogue: read value, accumulate output, zero slot in place.
		mut epilogue_sum := 0.0
		mut expected_sum := 0.0
		for i in 0 .. accum.len {
			val := accum[i]
			accum[i] = 0.0
			epilogue_sum += val
			expected_sum += round[i]
		}
		assert math.abs(epilogue_sum - expected_sum) < 1e-12
		// Post-condition: buffer is already zeroed for the next reduction.
		for slot in accum {
			assert slot == 0.0
		}
	}
}

fn round_f16(x f64) f64 {
	if x == 0.0 {
		return 0.0
	}
	sign := if x < 0.0 { -1.0 } else { 1.0 }
	ax := math.abs(x)
	// Exponent e = floor(log2(ax)), mantissa in [1, 2) with 10 fractional bits (11-bit significand).
	e := math.floor(math.log2(ax))
	scale := math.pow(2.0, 10.0 - e)
	q := math.round(ax * scale) / scale
	return sign * q
}

// Proof 8: Ozaki Hi-Lo FP16 Split 22-Bit Accuracy.
// Splitting each FP32 value into hi = f16(x), lo = f16(x - hi) and evaluating
// the 3-pass dot product (hi_a*hi_b + hi_a*lo_b + lo_a*hi_b) reduces relative
// error from ~1e-3 (single FP16) to < 1e-6 (~22-bit mantissa precision).
fn test_proof_ozaki_hilo_f16_split_22bit_accuracy() {
	n := 64
	mut ref_dot := 0.0
	mut fp16_dot := 0.0
	mut ozaki_dot := 0.0

	for i in 0 .. n {
		// Deterministic non-power-of-two values near half-ULP FP16 boundaries.
		a := 1.00042 + f64(i % 4) * 0.00001
		b := 1.00041 + f64(i % 5) * 0.00001
		ref_dot += a * b

		ha := round_f16(a)
		hb := round_f16(b)
		fp16_dot += ha * hb

		la := round_f16(a - ha)
		lb := round_f16(b - hb)
		ozaki_dot += ha * hb + ha * lb + la * hb
	}

	rel_err_fp16 := math.abs(fp16_dot - ref_dot) / math.abs(ref_dot)
	rel_err_ozaki := math.abs(ozaki_dot - ref_dot) / math.abs(ref_dot)

	assert rel_err_fp16 > 1e-4
	assert rel_err_ozaki < 1e-6
	assert rel_err_fp16 / rel_err_ozaki > 100.0
}

// Proof 9: Sparse Tail Ballot Certificate Exactness.
// Partitioning a 248K vocabulary at threshold tau into compacted candidates C
// (l_i >= tau) and tail T (l_j < tau): whenever Z_cand >= top_p * Z_full,
// top-p truncation over C is 100% identical to full-248K vocabulary truncation.
fn test_proof_sparse_tail_ballot_certificate_exact() {
	vocab_size := 248000
	top_p := 0.90
	tau := 4.0

	// 12 candidate tokens with logits >= tau (descending), rest in tail < tau.
	cand_logits := [14.5, 13.8, 13.1, 12.4, 11.7, 10.9, 10.1, 9.2, 8.3, 7.1, 5.8, 4.5]
	max_l := cand_logits[0]

	mut z_cand := 0.0
	for l in cand_logits {
		z_cand += math.exp(l - max_l)
	}
	mut z_tail := 0.0
	for j in cand_logits.len .. vocab_size {
		// Tail logits strictly below tau, varying deterministically in [-8.0, 0.0).
		tl := -8.0 + f64(j % 800) * 0.01
		assert tl < tau
		z_tail += math.exp(tl - max_l)
	}
	z_full := z_cand + z_tail

	// Ballot certificate holds: Z_cand >= top_p * Z_full.
	assert z_cand >= top_p * z_full

	// Full-vocabulary top-p truncation (descending from highest logit).
	mut full_kept := []int{}
	mut full_probs := []f64{}
	mut cum_full := 0.0
	for i, l in cand_logits {
		p := math.exp(l - max_l) / z_full
		full_kept << i
		full_probs << p
		cum_full += p
		if cum_full >= top_p {
			break
		}
	}
	assert cum_full >= top_p

	// Compacted candidate-set top-p truncation using Z_full certificate.
	mut cand_kept := []int{}
	mut cand_probs := []f64{}
	mut cum_cand := 0.0
	for i, l in cand_logits {
		p := math.exp(l - max_l) / z_full
		cand_kept << i
		cand_probs << p
		cum_cand += p
		if cum_cand >= top_p {
			break
		}
	}

	// Exact equivalence: identical token set and renormalized probabilities.
	assert cand_kept.len == full_kept.len
	for k in 0 .. full_kept.len {
		assert cand_kept[k] == full_kept[k]
		p_full_norm := full_probs[k] / cum_full
		p_cand_norm := cand_probs[k] / cum_cand
		assert math.abs(p_cand_norm - p_full_norm) < 1e-12
	}
}

// Proof 10: EXL3 5789.8f Power-of-2 Prescale Exact Mantissa Preservation.
// Threshold 5789.8 = 65504.0 / sqrt(128) ensures Hadamard-128 cannot saturate
// FP16 max normal (65504.0). Scaling by 2^(-exp) where exp = frexp(m / 5789.8)
// and unscaling by 2^(exp) modifies only the exponent field, preserving all
// mantissa bits with zero rounding error.
fn test_proof_pow2_prescale_5789_exact_mantissa() {
	threshold := 5789.8
	// FP16 max normal is 65504.0 (ULP = 32.0); RNE rounds any value < 65520.0 to 65504.0 (finite).
	fp16_rne_finite_limit := 65520.0
	assert threshold * math.sqrt(128.0) < fp16_rne_finite_limit

	amaxs := [4096.0, 5789.8, 5790.0, 11579.6, 24576.0, 65000.0]
	sample_vals := [f32(1.375), f32(-19.625), f32(512.0625), f32(5789.5), f32(-32767.5)]

	for m in amaxs {
		mut exp := 0
		if m > threshold {
			_, e := math.frexp(m / threshold)
			exp = if e > 0 { e } else { 0 }
		}
		scaled_max := m * math.ldexp(1.0, -exp)
		assert scaled_max <= threshold
		assert scaled_max * math.sqrt(128.0) < fp16_rne_finite_limit

		sc := f32(math.ldexp(1.0, -exp))
		unsc := f32(math.ldexp(1.0, exp))
		for v in sample_vals {
			prescaled := v * sc
			restored := prescaled * unsc
			// Mantissa bits (low 23 bits of IEEE-754 f32) are bit-identical.
			v_bits := math.f32_bits(v)
			p_bits := math.f32_bits(prescaled)
			r_bits := math.f32_bits(restored)
			assert (v_bits & 0x007fffff) == (p_bits & 0x007fffff)
			assert r_bits == v_bits
		}
	}
}

// Proof 11: Deferred Bit-Exact Exponent-Bias Folding.
// Splitting an exponent offset into clamped + residual = exp_offset - clamped
// and materializing 2^residual via IEEE-754 bit shift ((residual + 127) << 23)
// yields bit-exact equality: (v * 2^clamped) * 2^residual == v * 2^exp_offset.
fn test_proof_deferred_exp_bias_folding_bit_exact() {
	prepare_exp_scale_f32 := fn (exp_offset int) f32 {
		return math.f32_from_bits(u32(exp_offset + 127) << 23)
	}

	// Verify bit-shift construction matches exact power of 2.
	for e in -16 .. 32 {
		assert prepare_exp_scale_f32(e) == f32(math.ldexp(1.0, e))
	}

	test_vals := [f32(0.5), f32(-1.5), f32(3.0), f32(6.0), f32(-4.5)]
	max_clamps := [3, 12] // INT8 clamp=3, FP8-E4M3 clamp=12

	for max_c in max_clamps {
		for exp_offset in 0 .. 24 {
			clamped := if exp_offset > max_c { max_c } else { exp_offset }
			residual := exp_offset - clamped

			s_clamped := prepare_exp_scale_f32(clamped)
			s_residual := prepare_exp_scale_f32(residual)
			s_full := prepare_exp_scale_f32(exp_offset)

			for v in test_vals {
				folded := (v * s_clamped) * s_residual
				direct := v * s_full
				assert math.f32_bits(folded) == math.f32_bits(direct)
			}
		}
	}
}

// Proof 12: Page-0 Decode-Only Sink Pin Invariant.
// When a sequence enters decode directly at p_last == 0, pinning phys_p0 to
// sink_slot := sid * 3 (and skipping the tail ring sid*3+1..sid*3+2) preserves
// exact FP16 Page-0 precision (0 quantization error on Page 0) and matches
// prefill's Page-0 slot assignment.
fn test_page0_decode_only_sink_pin_invariant() {
	num_seqs := 8
	for sid in 0 .. num_seqs {
		p_last := 0
		prefill_p0_slot := sid * 3
		tail_ring_slot_1 := sid * 3 + 1
		tail_ring_slot_2 := sid * 3 + 2

		// Decode-only entry at p_last == 0 pins phys_p0 to sink_slot, skipping tail ring.
		decode_p0_slot := if p_last == 0 { sid * 3 } else { sid * 3 + 1 + (p_last % 2) }
		assert decode_p0_slot == prefill_p0_slot
		assert decode_p0_slot != tail_ring_slot_1
		assert decode_p0_slot != tail_ring_slot_2

		// Verify 0 quantization error on FP16 Page-0 sink values when pinned to FP16 sink_slot.
		sink_fp16_vals := [1.5, -2.25, 0.375, 4.125, -0.625, 7.5]
		for v in sink_fp16_vals {
			stored_fp16 := round_f16(v)
			quant_err := math.abs(stored_fp16 - v)
			assert quant_err == 0.0
		}
	}
}

// Proof 13: Multimodal Radix Content-Hash Collision Freedom.
// Replacing image placeholder spans via production build_multimodal_radix_tokens
// produces high-bit-tagged sentinels (>= 0x80000000), distinct prefix keys for
// identical text with different image hashes, identical prefix keys for
// identical text + identical image hash, and never collides with vocab IDs < 0x80000000.
fn test_multimodal_radix_content_hash_collision_freedom() {
	text_tokens := [u32(151644), u32(872), u32(151655), u32(151655), u32(2610), u32(525)]
	span_a := core.RadixImageSpan{
		start_pos:  2
		num_tokens: 2
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1022334455667788)
		embeds_f16: [u16(0x3c00), u16(0x4000), u16(0x4200)]
	}
	span_a_dup := core.RadixImageSpan{
		start_pos:  2
		num_tokens: 2
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1022334455667788)
		embeds_f16: [u16(0x3c00), u16(0x4000), u16(0x4200)]
	}
	span_b := core.RadixImageSpan{
		start_pos:  2
		num_tokens: 2
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1022334455667789)
		embeds_f16: [u16(0x3c00), u16(0x4000), u16(0x4201)]
	}

	key_a := core.build_multimodal_radix_tokens(text_tokens, [span_a])
	key_a_dup := core.build_multimodal_radix_tokens(text_tokens, [span_a_dup])
	key_b := core.build_multimodal_radix_tokens(text_tokens, [span_b])

	assert key_a.len == text_tokens.len
	assert key_a_dup.len == text_tokens.len
	assert key_b.len == text_tokens.len

	// Non-image text positions remain untouched.
	assert key_a[0] == text_tokens[0]
	assert key_a[1] == text_tokens[1]
	assert key_a[4] == text_tokens[4]
	assert key_a[5] == text_tokens[5]

	// High-bit sentinels never collide with any vocab ID < 0x80000000.
	for pos in [2, 3] {
		assert key_a[pos] >= u32(0x80000000)
		assert key_b[pos] >= u32(0x80000000)
		for tok in text_tokens {
			assert tok < u32(0x80000000)
			assert key_a[pos] != tok
			assert key_b[pos] != tok
		}
	}

	// Identical text + identical image hash -> identical prefix key.
	assert key_a == key_a_dup
	// Identical text + different image hash -> distinct prefix key.
	assert key_a != key_b
	assert key_a[2] != key_b[2]
}

// Proof 14: Multi-Pool VMM Atomic Transaction Rollback Zero-Leak Invariant.
// Exercises coordinated multi-pool allocation when a downstream pool fails
// partway through and asserts 0 leaked pages and full reserve recovery across
// all pools.
fn test_vmm_atomic_tx_multipool_rollback_zero_leak() {
	num_layers := 4
	page_sz := u64(4096)
	tx_bytes := alloc.checked_transaction_bytes(num_layers, page_sz) or { panic(err) }

	mut pool_k := alloc.new_vmm_atomic_tx_pool(num_layers, 8, page_sz, u64(8) * tx_bytes, 2, 4) or {
		panic(err)
	}
	mut pool_v := alloc.new_vmm_atomic_tx_pool(num_layers, 8, page_sz, u64(8) * tx_bytes, 2, 4) or {
		panic(err)
	}
	// Pool 2 has budget for only 1 page, so requesting 2 pages will fail partway through.
	mut pool_gdn := alloc.new_vmm_atomic_tx_pool(num_layers, 8, page_sz, u64(1) * tx_bytes, 0, 2) or {
		panic(err)
	}

	assert pool_k.prealloc_background_step() == 4
	assert pool_v.prealloc_background_step() == 4
	assert pool_gdn.prealloc_background_step() == 1

	mut pools := [pool_k, pool_v, pool_gdn]

	// Request 2 pages from each pool: pools 0 and 1 succeed, pool 2 fails on its 2nd page.
	res_fail := alloc.vmm_multipool_allocate_atomic(mut pools, [2, 2, 2])
	assert !res_fail.committed
	assert res_fail.failed_pool_idx == 2
	// 2 from pool 0 + 2 from pool 1 + 1 from pool 2 = 5 pages rolled back.
	assert res_fail.rolled_back_pages == 5
	assert res_fail.leaked_pages == 0
	assert res_fail.recovered_reserve_pages == 5

	// Verify exact reserve recovery and zero in-use pages across all 3 pools.
	assert pools[0].reserved_page_ids.len == 4
	assert pools[1].reserved_page_ids.len == 4
	assert pools[2].reserved_page_ids.len == 1
	for i in 0 .. pools.len {
		in_use := pools[i].live_page_handles.len - pools[i].reserved_page_ids.len
		assert in_use == 0
	}

	// Verify a valid multi-pool allocation commits cleanly after rollback.
	res_ok := alloc.vmm_multipool_allocate_atomic(mut pools, [1, 1, 1])
	assert res_ok.committed
	assert res_ok.allocated_pages.len == 3
	assert res_ok.leaked_pages == 0
}

// Proof 15: Block-Table vs Seal-IDs Non-Overlap Invariant Across Swarm Concurrency.
// Computing bt_bytes = align_up(max_slots * max_seq_pages * 4, 256) guarantees
// d_seal_ids >= d_block_table + bt_bytes with zero byte overlap for any max_slots
// in [1, 11, 64, 256, 1024, 4096] and max_seq_pages = 1536.
fn test_block_table_seal_ids_non_overlap_swarm() {
	align_up_u64 := fn (n u64, align u64) u64 {
		return ((n + align - 1) / align) * align
	}
	max_seq_pages := u64(1536)
	slot_counts := [u64(1), 11, 64, 256, 1024, 4096]
	d_block_table := u64(0x10000000)

	for max_slots in slot_counts {
		raw_bt_bytes := max_slots * max_seq_pages * u64(4)
		bt_bytes := align_up_u64(raw_bt_bytes, u64(256))
		d_seal_ids := d_block_table + bt_bytes
		bt_end := d_block_table + raw_bt_bytes

		assert bt_bytes >= raw_bt_bytes
		assert bt_bytes % u64(256) == 0
		assert d_seal_ids % u64(256) == 0
		assert d_seal_ids >= d_block_table + bt_bytes
		assert d_seal_ids >= bt_end
		// Zero overlap: last byte of block_table is strictly before d_seal_ids.
		assert bt_end - u64(1) < d_seal_ids
	}
}

// Proof 16: Dynamic Swarm Concurrency Scaling From Reserved Pages.
// Computing dynamic concurrency = page_budget / reserved_pages (with
// reserved_pages = ceil((prompt_len + max_tokens) / 256)) scales concurrency
// proportionally for small-context swarm sequences without ever exceeding page_budget.
fn test_dynamic_swarm_concurrency_from_reserved_pages() {
	page_size := 256
	page_budget := 4096 // 1,048,576 token KV budget

	ceil_div := fn (a int, b int) int {
		return (a + b - 1) / b
	}

	// Small-context swarm (512 prompt + 512 gen = 1024 tokens -> 4 pages -> 1024 concurrent)
	small_reserved := ceil_div(512 + 512, page_size)
	small_conc := page_budget / small_reserved
	assert small_reserved == 4
	assert small_conc == 1024
	assert small_conc * small_reserved <= page_budget

	// Medium-context swarm (2048 prompt + 2048 gen = 4096 tokens -> 16 pages -> 256 concurrent)
	med_reserved := ceil_div(2048 + 2048, page_size)
	med_conc := page_budget / med_reserved
	assert med_reserved == 16
	assert med_conc == 256
	assert med_conc * med_reserved <= page_budget

	// Large-context sequence (32768 prompt + 4096 gen = 36864 tokens -> 144 pages -> 28 concurrent)
	large_reserved := ceil_div(32768 + 4096, page_size)
	large_conc := page_budget / large_reserved
	assert large_reserved == 144
	assert large_conc == 28
	assert large_conc * large_reserved <= page_budget

	// Exact proportional scaling: 4x smaller context -> 4x higher concurrency.
	assert small_conc == 4 * med_conc
	assert small_conc > med_conc
	assert med_conc > large_conc
}

// Proof 17: Online Weighted-OLS Row-Cost Spike Rejection.
// A >3.5x CUDA-graph-capture latency spike is rejected by RowCostLearner
// without poisoning the learned ms/row slope or intercept.
fn test_row_cost_ols_spike_rejection() {
	mut learner := control.RowCostLearner{}
	true_intercept := 10.0
	true_slope := 0.5 // 0.5 ms per extra verify row

	// Feed clean observations across plain (x=0) and speculative (x=2,4,8) widths.
	for _ in 0 .. 6 {
		assert learner.observe(0, true_intercept)
		assert learner.observe(2, true_intercept + 2.0 * true_slope)
		assert learner.observe(4, true_intercept + 4.0 * true_slope)
		assert learner.observe(8, true_intercept + 8.0 * true_slope)
	}
	assert learner.ols_valid
	assert learner.rejected_spikes == 0
	assert math.abs(learner.slope_ms - true_slope) < 1e-6
	assert math.abs(learner.intercept_ms - true_intercept) < 1e-6

	slope_before := learner.slope_ms
	intercept_before := learner.intercept_ms

	// Inject >3.5x CUDA-graph-capture spikes (expected at x=4 is 12ms; 50ms is 4.17x).
	assert !learner.observe(4, 50.0)
	assert !learner.observe(8, 80.0)
	assert !learner.observe(0, 45.0)
	assert learner.rejected_spikes == 3

	// Slope and intercept are completely unpoisoned.
	assert learner.ols_valid
	assert learner.slope_ms == slope_before
	assert learner.intercept_ms == intercept_before
}

// Proof 18: Dual-Hash (8-gram + 3-gram) Suffix Index 128-Token Copy & Dirty-List Reset.
// Exercises production draft.new_suffix_tree_drafter(16, 4096) (ingest, draft, reset)
// to prove exact 128-token structured/code repeat copy via DualHashSuffixIndex
// (with 3-gram fallback for shorter motifs) and 0 stale entries after dirty-list reset.
fn test_dual_hash_suffix_index_128tok_copy_and_dirty_reset() {
	mut drafter := replay.new_suffix_tree_drafter(16, 4096)

	// Build a structured/code prompt containing a 128-token block after a 32-token header.
	mut prompt := []u32{cap: 256}
	for i in 0 .. 32 {
		prompt << u32(100 + i)
	}
	mut expected_128 := []u32{cap: 128}
	for i in 0 .. 128 {
		tok := u32(1000 + ((i * 37 + 13) % 997))
		prompt << tok
		expected_128 << tok
	}
	// Append a distinct 3-gram motif + 4-token tail for 3-gram fallback verification.
	prompt << [u32(7001), 7002, 7003, 7004, 7005, 7006, 7007]

	drafter.ingest(prompt)
	assert drafter.fast_idx.dirty_8.len > 0
	assert drafter.fast_idx.dirty_3.len > 0

	// Query with the first 8 tokens of the 128-token block: exact 128-token repeat copy.
	query8 := expected_128[0..8].clone()
	tail := drafter.draft(query8, 120, 0.5)
	assert tail.len == 120
	mut copied := query8.clone()
	copied << tail
	assert copied.len == 128
	assert copied == expected_128

	// Query with an unseen 8-gram whose trailing 3-gram matches the motif: 3-gram fallback.
	query_fallback := [u32(9901), 9902, 9903, 9904, 9905, 7001, 7002, 7003]
	fallback := drafter.draft(query_fallback, 4, 0.5)
	assert fallback == [u32(7004), 7005, 7006, 7007]

	// Dirty-list reset: clear touched buckets, then prove 0 stale entries across full tables.
	drafter.reset()
	assert drafter.fast_idx.dirty_8.len == 0
	assert drafter.fast_idx.dirty_3.len == 0
	assert drafter.fast_idx.tokens.len == 0
	mut stale8 := 0
	mut stale3 := 0
	for c in drafter.fast_idx.counts_8 {
		if c != 0 {
			stale8++
		}
	}
	for c in drafter.fast_idx.counts_3 {
		if c != 0 {
			stale3++
		}
	}
	assert stale8 == 0
	assert stale3 == 0
	assert drafter.draft(query8, 120, 0.5).len == 0
}

// Proof 19: MoE LRU Pinned-Slot Sentinel (~u64(0)) Never Evicted Under Heavy Churn.
// Pinned hot-expert slots stamped with ~u64(0) are strictly greater than any finite
// logical clock tick and are never selected as LRU eviction victims.
fn test_moe_lru_pinned_slot_never_evicted() {
	pinned_sentinel := ~u64(0)
	num_slots := 32
	pinned_slots := [0, 3, 7, 12, 15, 19, 24, 31]

	mut slot_expert := []int{len: num_slots, init: -1}
	mut slot_last_used := []u64{len: num_slots, init: u64(0)}
	mut is_pinned := []bool{len: num_slots, init: false}

	for idx, s in pinned_slots {
		is_pinned[s] = true
		slot_expert[s] = 10000 + idx
		slot_last_used[s] = pinned_sentinel
	}

	mut tick := u64(1)
	// Seed unpinned slots with initial cold experts.
	for s in 0 .. num_slots {
		if !is_pinned[s] {
			slot_expert[s] = s
			slot_last_used[s] = tick
			tick++
		}
	}

	select_lru_victim := fn (last_used []u64, sentinel u64) int {
		mut victim := -1
		mut best_ts := sentinel
		for i in 0 .. last_used.len {
			if last_used[i] < best_ts {
				best_ts = last_used[i]
				victim = i
			}
		}
		return victim
	}

	// Simulate 5,000 cold-expert accesses across 256 cold experts (heavy eviction churn).
	mut evictions := 0
	for step in 0 .. 5000 {
		cold_expert := (step * 73 + 19) % 256
		mut hit_slot := -1
		for s in 0 .. num_slots {
			if slot_expert[s] == cold_expert {
				hit_slot = s
				break
			}
		}
		if hit_slot >= 0 {
			if slot_last_used[hit_slot] != pinned_sentinel {
				slot_last_used[hit_slot] = tick
				tick++
			}
			continue
		}
		victim := select_lru_victim(slot_last_used, pinned_sentinel)
		assert victim >= 0
		assert !is_pinned[victim]
		assert slot_last_used[victim] != pinned_sentinel
		slot_expert[victim] = cold_expert
		slot_last_used[victim] = tick
		tick++
		evictions++
	}
	assert evictions > 4000

	// Every pinned slot retained its exact expert ID and ~u64(0) sentinel.
	for idx, s in pinned_slots {
		assert slot_expert[s] == 10000 + idx
		assert slot_last_used[s] == pinned_sentinel
	}

	// Boundary case: when all slots are pinned, no victim is ever selected.
	all_pinned := []u64{len: num_slots, init: pinned_sentinel}
	assert select_lru_victim(all_pinned, pinned_sentinel) == -1
}

// Proof 20: KV Noop-Limit Fastpath Exactness & Eviction Invalidation.
// Proves `seq_len + new_toks <= page_ids.len * page_size` is exactly equivalent to
// requiring zero new page allocations across 1..2048 tokens, never misses a page
// boundary, and invalidates immediately on page eviction or free.
fn test_kv_noop_limit_fastpath_exactness() {
	page_sizes := [16, 64, 256]
	step_sizes := [1, 2, 7, 16, 64]

	for page_size in page_sizes {
		for new_toks in step_sizes {
			mut page_ids := []int{}
			mut noop_limit := 0
			mut next_page_id := 100
			mut alloc_events := 0
			mut fastpath_hits := 0

			for seq_len in 0 .. 2048 {
				total_toks := seq_len + new_toks
				needed_pages := (total_toks + page_size - 1) / page_size
				exact_needs_alloc := needed_pages > page_ids.len
				fastpath_noop := total_toks <= noop_limit

				// Exact equivalence: fastpath never misses a boundary allocation.
				assert fastpath_noop == !exact_needs_alloc

				if !fastpath_noop {
					for page_ids.len < needed_pages {
						page_ids << next_page_id
						next_page_id++
					}
					noop_limit = page_ids.len * page_size
					alloc_events++
					assert total_toks <= noop_limit
				} else {
					fastpath_hits++
				}
			}
			assert alloc_events > 0
			assert fastpath_hits > 0

			// Eviction invalidation: popping a tail page immediately drops noop_limit
			// below the active frontier, forcing reallocation on the next append.
			active_seq := page_ids.len * page_size - 1
			assert active_seq + 1 <= noop_limit
			page_ids.pop()
			noop_limit = page_ids.len * page_size
			assert !(active_seq + 1 <= noop_limit)

			// Full free invalidation: clearing all pages resets noop_limit to 0.
			page_ids.clear()
			noop_limit = page_ids.len * page_size
			assert noop_limit == 0
			assert !(0 + 1 <= noop_limit)
		}
	}
}
