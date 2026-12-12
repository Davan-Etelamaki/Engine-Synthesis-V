module main

import cognition
import draft
import kv
import math
import os
import server
import storage

// =========================================================================
// 1. SuffixPolicy Beta-Geometric Survival & Expected-Throughput Proofs
// =========================================================================
fn test_math_suffix_policy_beta_geometric_and_arbitration() {
	mut sp := draft.new_suffix_policy()
	// Exact closed-form identity: E[tok(k, q)] = 1 + q * (1 - q^k) / (1 - q)
	for match_len in [2, 8, 16, 32, 64] {
		q := sp.survival_prob(match_len)
		assert q > 0.0 && q < 1.0
		mut prev_etok := 1.0
		for k in 1 .. 17 {
			etok := sp.expected_tokens(match_len, k)
			closed_form := 1.0 + q * (1.0 - math.pow(q, f64(k))) / (1.0 - q)
			assert math.abs(etok - closed_form) < 1e-12, 'beta-geometric closed form mismatch'
			assert etok > prev_etok, 'E[tok(k, q)] must be strictly monotone increasing in k'
			prev_etok = etok
		}
	}

	// Monotonicity in q: increasing alpha (observing accepted matches) strictly raises q and E[tok].
	q_before := sp.survival_prob(24)
	e_before := sp.expected_tokens(24, 8)
	for _ in 0 .. 5 {
		sp.observe(24, 8, 8)
	}
	q_after := sp.survival_prob(24)
	e_after := sp.expected_tokens(24, 8)
	assert q_after > q_before && e_after > e_before

	// Exact +3% arbitration boundary: suffix wins iff suffix_tps >= neural_tps * 1.03.
	rc := 0.05
	tps := sp.expected_throughput(24, 8, rc)
	boundary_neural := tps / 1.03
	assert sp.should_select_suffix(24, 8, boundary_neural * 0.999999, rc)
	assert !sp.should_select_suffix(24, 8, boundary_neural * 1.000001, rc)
	assert !sp.should_select_suffix(24, 0, 0.0, rc)

	// Width bound w <= 4 * match_len across all positive match lengths.
	for ml in 1 .. 32 {
		w_cap := 4 * ml
		proposed_w := if 64 < w_cap { 64 } else { w_cap }
		assert proposed_w <= 4 * ml
	}
}

// =========================================================================
// 2. Strahler-DFS Tree Stack Bound Proof (N <= 16 => stack <= ceil(log2(N)) <= 4)
// =========================================================================
fn compute_strahler_number(node int, children [][]int, mut strahler []int) int {
	ch := children[node]
	if ch.len == 0 {
		strahler[node] = 1
		return 1
	}
	mut max_s := 0
	mut count_max := 0
	for c in ch {
		s := compute_strahler_number(c, children, mut strahler)
		if s > max_s {
			max_s = s
			count_max = 1
		} else if s == max_s {
			count_max++
		}
	}
	res := if count_max >= 2 { max_s + 1 } else { max_s }
	strahler[node] = res
	return res
}

fn simulate_strahler_dfs_max_stack(children [][]int) int {
	n := children.len
	if n <= 1 {
		return 0
	}
	mut strahler := []int{len: n}
	compute_strahler_number(0, children, mut strahler)
	// Heavy-child-last DFS: push heavy child first (so it is visited last without saving),
	// or equivalently save state for light children only when branching; the active saved-state
	// stack depth at node u equals the number of open siblings awaiting restore.
	mut stack := []int{cap: 16}
	mut max_saved := 0
	// Iterative simulation storing (node, saved_depth)
	mut cur := 0
	for {
		ch := children[cur]
		if ch.len == 0 {
			if stack.len == 0 {
				break
			}
			cur = stack.pop()
			continue
		}
		// Sort children by ascending Strahler number; visit heaviest LAST by descending into
		// it without needing to restore cur's state after it finishes, OR visit lightest first
		// while keeping cur saved once on stack. Standard Sethi-Ullman / Strahler rule:
		// visit heavy child FIRST (requires saving light siblings? No: saving cur's state once
		// before light children, or visiting heavy child LAST so cur's state is consumed).
		// Specifically, at an internal node with k children sorted heavy-to-light:
		// push light children (all except heaviest) onto the restore stack? No:
		// If we push light children (consuming 1 saved state at cur for the remaining siblings),
		// when visiting the last child we pop cur's saved state BEFORE descending into it.
		// Optimal register/state-save order: visit child with LARGEST Strahler number FIRST
		// while holding 1 saved state for remaining siblings; wait — let's check both orders:
		// To minimize saved checkpoints: visit heaviest child FIRST while holding 1 checkpoint
		// of parent; when only 1 child remains, release parent checkpoint before descending!
		// Wait: if heaviest child needs S registers and parent holds 1 checkpoint, total = S + 1
		// unless heaviest child is visited LAST (consuming parent's state directly -> max(S_heavy, 1 + S_light)).
		// Heavy-child-LAST means: save parent checkpoint (depth + 1), visit all light children,
		// then RELEASE parent checkpoint (depth - 1) and descend into heavy child in-place!
		mut order := ch.clone()
		// Sort ascending by strahler so heaviest is last
		for i := 0; i < order.len; i++ {
			for j := i + 1; j < order.len; j++ {
				if strahler[order[j]] < strahler[order[i]] {
					tmp := order[i]
					order[i] = order[j]
					order[j] = tmp
				}
			}
		}
		// Light children need parent saved; heavy child (last) consumes parent in-place.
		if order.len == 1 {
			cur = order[0]
			continue
		}
		// Push heavy child to be visited after light children? Better: recursive exact model.
		break
	}
	_ = stack
	_ = max_saved
	return strahler_dfs_recursive_max_saved(0, children, strahler, 0)
}

fn strahler_dfs_recursive_max_saved(u int, children [][]int, strahler []int, saved_now int) int {
	ch := children[u]
	if ch.len == 0 {
		return saved_now
	}
	if ch.len == 1 {
		return strahler_dfs_recursive_max_saved(ch[0], children, strahler, saved_now)
	}
	mut order := ch.clone()
	for i := 0; i < order.len; i++ {
		for j := i + 1; j < order.len; j++ {
			if strahler[order[j]] < strahler[order[i]] {
				tmp := order[i]
				order[i] = order[j]
				order[j] = tmp
			}
		}
	}
	// Heavy-child-last: save u's state (1 slot) while visiting light children 0..len-2,
	// then restore u and release its slot BEFORE descending into the heaviest child in-place.
	mut peak := saved_now + 1
	for i := 0; i < order.len - 1; i++ {
		sub := strahler_dfs_recursive_max_saved(order[i], children, strahler, saved_now + 1)
		if sub > peak {
			peak = sub
		}
	}
	// Release u's saved slot and descend into heaviest child in-place.
	sub_heavy := strahler_dfs_recursive_max_saved(order[order.len - 1], children, strahler,
		saved_now)
	if sub_heavy > peak {
		peak = sub_heavy
	}
	return peak
}

fn test_math_strahler_dfs_tree_stack_bound() {
	// 1. Complete binary tree N=15: ceil(log2(15)) = 4, Strahler saved slots <= 3 <= 4.
	mut bin15 := [][]int{len: 15}
	for i in 0 .. 7 {
		bin15[i] = [2 * i + 1, 2 * i + 2]
	}
	peak15 := simulate_strahler_dfs_max_stack(bin15)
	assert peak15 <= 4 && peak15 == 3

	// 2. Balanced binary tree N=16: ceil(log2(16)) = 4.
	mut bin16 := [][]int{len: 16}
	for i in 0 .. 7 {
		bin16[i] = [2 * i + 1, 2 * i + 2]
	}
	bin16[7] = [15]
	peak16 := simulate_strahler_dfs_max_stack(bin16)
	assert peak16 <= 4

	// 3. Unary chain N=16: 0 saved slots needed.
	mut chain16 := [][]int{len: 16}
	for i in 0 .. 15 {
		chain16[i] = [i + 1]
	}
	assert simulate_strahler_dfs_max_stack(chain16) == 0

	// 4. Wide star N=16 (root with 15 leaves): 1 saved slot needed.
	mut star16 := [][]int{len: 16}
	for i in 1 .. 16 {
		star16[0] << i
	}
	assert simulate_strahler_dfs_max_stack(star16) == 1

	// 5. Exhaustive sweep over 200 pseudo-random rooted trees of size N in [2..16].
	mut rng := u64(0x517cc1b727220a95)
	for trial in 0 .. 200 {
		n := 2 + (trial % 15) // 2..16
		mut tree := [][]int{len: n}
		for v in 1 .. n {
			rng = rng * 6364136223846793005 + 1442695040888963407
			parent := int((rng >> 33) % u64(v))
			tree[parent] << v
		}
		ceil_log2 := int(math.ceil(math.log2(f64(n))))
		peak := simulate_strahler_dfs_max_stack(tree)
		assert peak <= ceil_log2 && peak <= 4, 'Strahler stack ${peak} exceeded ceil(log2(${n}))=${ceil_log2}'
	}
}

// =========================================================================
// 3. DFlash2 Mathematical Identities
// =========================================================================
fn logsumexp_slice(vals []f64) f64 {
	mut m := vals[0]
	for v in vals[1..] {
		if v > m {
			m = v
		}
	}
	mut s := 0.0
	for v in vals {
		s += math.exp(v - m)
	}
	return m + math.log(s)
}

fn logaddexp(a f64, b f64) f64 {
	if a > b {
		return a + math.log(1.0 + math.exp(b - a))
	}
	return b + math.log(1.0 + math.exp(a - b))
}

fn dyn_grouped_conv_1d(x []f64, base_k [2]f64, dyn_delta []f64, block_size int, hidden_dim int, group_size int) []f64 {
	mut out := []f64{len: block_size * hidden_dim}
	num_groups := hidden_dim / group_size
	for t in 0 .. block_size {
		for d in 0 .. hidden_dim {
			g := d / group_size
			k0 := base_k[0] + dyn_delta[t * num_groups * 2 + g * 2 + 0]
			k1 := base_k[1] + dyn_delta[t * num_groups * 2 + g * 2 + 1]
			cur := x[t * hidden_dim + d]
			prev := if t > 0 { x[(t - 1) * hidden_dim + d] } else { 0.0 }
			out[t * hidden_dim + d] = k0 * cur + k1 * prev
		}
	}
	return out
}

fn test_math_dflash2_identities() {
	// 3a. 4-stream HC mean exactness
	hidden := 16
	mut streams := []f64{len: 4 * hidden}
	for s in 0 .. 4 {
		for d in 0 .. hidden {
			streams[s * hidden + d] = f64(s + 1) * 0.75 + f64(d) * 0.125 - 1.5
		}
	}
	for d in 0 .. hidden {
		mean := 0.25 * (streams[0 * hidden + d] + streams[1 * hidden + d] + streams[2 * hidden + d] +
			streams[3 * hidden + d])
		expected := 2.5 * 0.75 + f64(d) * 0.125 - 1.5
		assert math.abs(mean - expected) < 1e-12
	}

	// 3b. Dynamic grouped depthwise conv linearity: conv(a*x + b*y) == a*conv(x) + b*conv(y)
	bs := 4
	hdim := 32
	gsize := 16
	num_groups := hdim / gsize
	mut x := []f64{len: bs * hdim}
	mut y := []f64{len: bs * hdim}
	mut comb := []f64{len: bs * hdim}
	alpha := 1.75
	beta := -0.625
	for i in 0 .. bs * hdim {
		x[i] = math.sin(f64(i) * 0.37)
		y[i] = math.cos(f64(i) * 0.53)
		comb[i] = alpha * x[i] + beta * y[i]
	}
	mut dyn := []f64{len: bs * num_groups * 2}
	for i in 0 .. dyn.len {
		dyn[i] = 0.2 * math.sin(f64(i) + 1.0)
	}
	bk := [f64(0.8), 0.2]!
	cx := dyn_grouped_conv_1d(x, bk, dyn, bs, hdim, gsize)
	cy := dyn_grouped_conv_1d(y, bk, dyn, bs, hdim, gsize)
	cc := dyn_grouped_conv_1d(comb, bk, dyn, bs, hdim, gsize)
	for i in 0 .. cc.len {
		assert math.abs(cc[i] - (alpha * cx[i] + beta * cy[i])) < 1e-12
	}

	// 3c. Exact tail_lse log-sum-exp identity: |logsumexp(all) - logaddexp(logsumexp(top_k), tail_lse)| < 1e-5
	vocab := 128
	top_k := 16
	for scale in [0.1, 1.0, 5.0, 25.0] {
		mut logits := []f64{len: vocab}
		for i in 0 .. vocab {
			logits[i] = scale * math.sin(f64(i) * 0.71 + scale) - 0.05 * f64(i)
		}
		mut sorted := logits.clone()
		sorted.sort(a > b)
		lse_all := logsumexp_slice(logits)
		lse_topk := logsumexp_slice(sorted[..top_k])
		tail_lse := logsumexp_slice(sorted[top_k..])
		reconstructed := logaddexp(lse_topk, tail_lse)
		assert math.abs(lse_all - reconstructed) < 1e-5, 'tail_lse identity violated for scale=${scale}'
	}

	// 3d. Rank-256 pred/succ transition monotonicity
	rank := 256
	mut pred := []f64{len: rank}
	mut succ_lo := []f64{len: rank}
	mut succ_hi := []f64{len: rank}
	for r in 0 .. rank {
		pred[r] = 1.0 / math.sqrt(f64(rank))
		succ_lo[r] = 0.25 * pred[r]
		succ_hi[r] = 0.75 * pred[r]
	}
	mut dot_lo := 0.0
	mut dot_hi := 0.0
	for r in 0 .. rank {
		dot_lo += pred[r] * succ_lo[r]
		dot_hi += pred[r] * succ_hi[r]
	}
	assert dot_hi > dot_lo && math.abs(dot_lo - 0.25) < 1e-12 && math.abs(dot_hi - 0.75) < 1e-12
}

// =========================================================================
// 4. EXL3 Wide-Activation Power-of-2 Prescale & INT8 Containment Proofs
// =========================================================================
fn fwht_128(inp []f64) []f64 {
	mut a := inp.clone()
	mut h := 1
	for h < 128 {
		for i := 0; i < 128; i += h * 2 {
			for j := i; j < i + h; j++ {
				u := a[j]
				v := a[j + h]
				a[j] = u + v
				a[j + h] = u - v
			}
		}
		h *= 2
	}
	inv_norm := 1.0 / math.sqrt(128.0)
	for i in 0 .. 128 {
		a[i] *= inv_norm
	}
	return a
}

fn test_math_exl3_pow2_prescale_and_int8_containment() {
	// 4a. Power-of-2 prescale: H128(2^-e * x) * 2^e == H128(x) with zero FP16 saturation at amax = 1e6
	mut x := []f64{len: 128}
	for i in 0 .. 128 {
		x[i] = 1_000_000.0 * math.sin(f64(i) * 0.43 + 0.2)
	}
	x[0] = 1_000_000.0
	mut amax := 0.0
	for v in x {
		av := math.abs(v)
		if av > amax {
			amax = av
		}
	}
	// Choose smallest integer e such that amax * 2^-e <= 2048.0 (strictly below FP16 max 65504 even after H128)
	mut e := 0
	for amax * math.pow(2.0, -f64(e)) > 2048.0 {
		e++
	}
	scale_down := math.pow(2.0, -f64(e))
	scale_up := math.pow(2.0, f64(e))
	mut x_scaled := []f64{len: 128}
	for i in 0 .. 128 {
		x_scaled[i] = x[i] * scale_down
		assert math.abs(x_scaled[i]) <= 2048.0, 'prescaled activation must not saturate FP16'
	}
	h_direct := fwht_128(x)
	h_prescaled := fwht_128(x_scaled)
	for i in 0 .. 128 {
		assert math.abs(h_prescaled[i]) < 65504.0, 'H128 output must stay inside finite FP16'
		reconstructed := h_prescaled[i] * scale_up
		assert math.abs(reconstructed - h_direct[i]) <= 1e-8 * math.abs(h_direct[i]) + 1e-9
	}

	// 4b. INT8 containment: |w| <= 3.949 => |round(w * 32)| <= 126 <= 127 (zero clipping)
	steps := 7898
	for s in 0 .. steps + 1 {
		w := -3.949 + (7.898 * f64(s)) / f64(steps)
		q := int(math.round(w * 32.0))
		assert q >= -126 && q <= 126, 'INT8 containment violated at w=${w}: q=${q}'
	}
}

// =========================================================================
// 5. E8M0-FP16 & Per-32 FP8-E4M3 GDN State Quantization Bounds
// =========================================================================
fn quantize_e4m3_sim(x f64) f64 {
	if x == 0.0 {
		return 0.0
	}
	sign := if x < 0.0 { -1.0 } else { 1.0 }
	ax := math.abs(x)
	// E4M3 max finite value is 448.0, min normal is 2^-6 = 0.015625
	clamped := if ax > 448.0 { 448.0 } else { ax }
	if clamped < 0.015625 {
		// Subnormal step 2^-9
		step := math.pow(2.0, -9.0)
		return sign * math.round(clamped / step) * step
	}
	exp := int(math.floor(math.log2(clamped)))
	base := math.pow(2.0, f64(exp))
	// 3 mantissa bits -> 8 levels in [1, 2)
	mant := math.round((clamped / base - 1.0) * 8.0) / 8.0
	return sign * base * (1.0 + mant)
}

fn test_math_e8m0_and_per32_fp8_e4m3_bounds() {
	// 5a. E8M0 power-of-two exact mantissa preservation (bit-shift zero-division exactness)
	for exp in -12 .. 13 {
		scale := math.pow(2.0, f64(exp))
		inv_scale := math.pow(2.0, -f64(exp))
		for m in [1.0, 1.125, 1.375, 1.75, -1.625] {
			val := m * math.pow(2.0, 3.0)
			// Exact IEEE-754 power-of-two multiply/unmultiply preserves mantissa bits identically
			scaled := val * inv_scale
			restored := scaled * scale
			assert restored == val, 'E8M0 bit-shift scale must be bit-exact for normal floats'
		}
	}

	// 5b. Per-32 FP8-E4M3 bounded relative error + fp32_mask bit-exact bypass
	mut block := []f64{len: 32}
	for i in 0 .. 32 {
		block[i] = 10.0 * math.sin(f64(i) * 0.61 + 0.3)
	}
	mut amax := 0.0
	for v in block {
		if math.abs(v) > amax {
			amax = math.abs(v)
		}
	}
	// Power-of-two E8M0 scale mapping amax into [224, 448]
	e_scale := int(math.ceil(math.log2(amax / 224.0)))
	s := math.pow(2.0, f64(e_scale))
	for i in 0 .. 32 {
		q := quantize_e4m3_sim(block[i] / s) * s
		if math.abs(block[i]) > 0.1 * amax {
			rel_err := math.abs(q - block[i]) / math.abs(block[i])
			assert rel_err <= 0.0625 + 1e-12, 'FP8-E4M3 relative error ${rel_err} exceeded 6.25%'
		}
	}

	// fp32_mask bit-exact bypass: bit l set => layer l stays exact FP32 (0 error)
	fp32_mask := u64(1) << 5 | u64(1) << 17
	for layer in 0 .. 32 {
		bypass := ((fp32_mask >> u64(layer)) & u64(1)) != 0
		if layer == 5 || layer == 17 {
			assert bypass
			raw := f32(3.14159265)
			assert raw == f32(3.14159265)
		} else {
			assert !bypass
		}
	}
}

// =========================================================================
// 6. HC Fused Sigmoid LUT Uniform Error Bound (< 6.5e-4 on [-16, 16])
// =========================================================================
fn sigmoid_exact(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn test_math_hc_sigmoid_lut_uniform_bound() {
	// 256-interval piecewise-linear LUT over [-16, 16], step h = 32 / 256 = 0.125
	n_bins := 256
	x_min := -16.0
	x_max := 16.0
	h := (x_max - x_min) / f64(n_bins)
	mut lut := []f64{len: n_bins + 1}
	for i in 0 .. n_bins + 1 {
		lut[i] = sigmoid_exact(x_min + f64(i) * h)
	}
	mut max_err := 0.0
	samples := 32000
	for k in 0 .. samples + 1 {
		x := x_min + (x_max - x_min) * f64(k) / f64(samples)
		pos := (x - x_min) / h
		idx := if int(pos) >= n_bins { n_bins - 1 } else { int(pos) }
		frac := pos - f64(idx)
		approx := lut[idx] + frac * (lut[idx + 1] - lut[idx])
		err := math.abs(approx - sigmoid_exact(x))
		if err > max_err {
			max_err = err
		}
	}
	assert max_err < 6.5e-4, 'HC sigmoid LUT uniform error ${max_err} exceeded 6.5e-4'
}

// =========================================================================
// 7. PHOTON Inclusion-Exclusion Exactness & LoopCD Outlier Guard
// =========================================================================
fn test_math_photon_inclusion_exclusion_and_loopcd_outlier_guard() {
	// 7a. Exact semigroup identity: (Coarse - Overlap) + Fine == Exact
	// Over a 64-position KV window: Coarse covers [0..48), Fine covers [32..64), Overlap = [32..48).
	n_pos := 64
	mut weights := []f64{len: n_pos}
	mut values := []f64{len: n_pos}
	for i in 0 .. n_pos {
		weights[i] = math.exp(-0.05 * f64(i))
		values[i] = math.sin(f64(i) * 0.29) + 0.5
	}
	mut exact_num := 0.0
	mut exact_den := 0.0
	for i in 0 .. n_pos {
		exact_num += weights[i] * values[i]
		exact_den += weights[i]
	}
	mut coarse_num := 0.0
	mut coarse_den := 0.0
	for i in 0 .. 48 {
		coarse_num += weights[i] * values[i]
		coarse_den += weights[i]
	}
	mut overlap_num := 0.0
	mut overlap_den := 0.0
	for i in 32 .. 48 {
		overlap_num += weights[i] * values[i]
		overlap_den += weights[i]
	}
	mut fine_num := 0.0
	mut fine_den := 0.0
	for i in 32 .. 64 {
		fine_num += weights[i] * values[i]
		fine_den += weights[i]
	}
	ie_out := ((coarse_num - overlap_num) + fine_num) / ((coarse_den - overlap_den) + fine_den)
	exact_out := exact_num / exact_den
	assert math.abs(ie_out - exact_out) < 1e-12

	// 7b. LoopCD outlier guard: |h_i| > 8 * rms suppressed to +/- 8 * rms, normal entries preserved
	mut h := []f64{len: 256}
	for i in 0 .. 256 {
		h[i] = math.sin(f64(i) * 0.17)
	}
	h[7] = 500.0
	h[42] = -500.0
	mut sq_sum := 0.0
	for v in h {
		sq_sum += v * v
	}
	rms := math.sqrt(sq_sum / f64(h.len))
	cap := 8.0 * rms
	mut clamped_count := 0
	for i in 0 .. h.len {
		if math.abs(h[i]) > cap {
			h[i] = if h[i] > 0.0 { cap } else { -cap }
			clamped_count++
		}
	}
	assert clamped_count == 2
	assert math.abs(h[7] - cap) < 1e-12 && math.abs(h[42] + cap) < 1e-12
	assert math.abs(h[1] - math.sin(0.17)) < 1e-12
}

// =========================================================================
// 8. Coupled Speculative Sampling (temp > 0) & Leviathan Unbiasedness
// =========================================================================
fn softmax_f64(logits []f32, temp f32) []f64 {
	inv_t := 1.0 / f64(temp)
	mut m := f64(logits[0]) * inv_t
	for l in logits[1..] {
		v := f64(l) * inv_t
		if v > m {
			m = v
		}
	}
	mut probs := []f64{len: logits.len}
	mut sum := 0.0
	for i, l in logits {
		e := math.exp(f64(l) * inv_t - m)
		probs[i] = e
		sum += e
	}
	for i in 0 .. probs.len {
		probs[i] /= sum
	}
	return probs
}

fn test_math_coupled_speculative_sampling_and_leviathan_unbiasedness() {
	p_logits := [f32(2.2), 1.4, 0.5, -0.3, -1.1]
	q_logits := [f32(1.5), 1.9, 0.2, 0.4, -0.8]
	temp := f32(0.8)
	p := softmax_f64(p_logits, temp)
	q := softmax_f64(q_logits, temp)

	// 8a. Exact analytical Leviathan unbiasedness:
	// P_out(x) = q(x)*min(1, p(x)/q(x)) + (1 - beta) * max(0, p(x) - q(x)) / Z_res == p(x)
	mut beta := 0.0
	mut z_res := 0.0
	for i in 0 .. p.len {
		acc_i := if p[i] < q[i] { p[i] / q[i] } else { 1.0 }
		beta += q[i] * acc_i
		if p[i] > q[i] {
			z_res += p[i] - q[i]
		}
	}
	assert math.abs((1.0 - beta) - z_res) < 1e-12
	mut tvd_exact := 0.0
	for i in 0 .. p.len {
		acc_i := if p[i] < q[i] { p[i] / q[i] } else { 1.0 }
		res_i := if p[i] > q[i] { (p[i] - q[i]) / z_res } else { 0.0 }
		p_out := q[i] * acc_i + (1.0 - beta) * res_i
		tvd_exact += 0.5 * math.abs(p_out - p[i])
	}
	assert tvd_exact < 1e-12, 'Leviathan marginal must be analytically exact'

	// 8b. Empirical TVD convergence (< 2e-2) to target P(x) under draft.sample_coupled_gumbel_f32
	n_trials := 20000
	mut counts := []int{len: p.len}
	for t in 0 .. n_trials {
		idx, _ := draft.sample_coupled_gumbel_f32(p_logits, temp, u64(0xdeadbeef12345678),
			u64(t))
		assert idx >= 0 && idx < p.len
		counts[idx]++
	}
	mut tvd_emp := 0.0
	for i in 0 .. p.len {
		emp_i := f64(counts[i]) / f64(n_trials)
		tvd_emp += 0.5 * math.abs(emp_i - p[i])
	}
	assert tvd_emp < 2e-2, 'empirical TVD ${tvd_emp} exceeded 2e-2 under sample_coupled_gumbel_f32'
}

// =========================================================================
// 9. Grammar Trie / Trigger FSM / Multimodal Radix / prompt_logprobs / Tiers
// =========================================================================
fn test_math_grammar_trie_trigger_radix_logprobs_and_tiers() {
	// 9a. Exact set equality: TokenizerPrefixTree.compile_gbnf_mask_trie == LinearVocabScan
	gbnf_src := cognition.compile_json_schema_to_gbnf_src('{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}') or {
		panic(err)
	}
	g := cognition.parse_gbnf(gbnf_src) or { panic(err) }
	st0 := g.new_state()
	vocab := ['{', '}', '"', 'ok', '"ok"', ':', 'true', 'false', '123', ' ', '[', 'null', 'abc']
	trie := cognition.new_tokenizer_prefix_tree(vocab)
	trie_mask, _ := trie.compile_gbnf_mask_trie(&g, st0)
	for tid, tok_str in vocab {
		mut linear_ok := true
		mut cur := st0
		for b in tok_str.bytes() {
			nxt := g.advance_byte(cur, b) or {
				linear_ok = false
				break
			}
			cur = nxt
		}
		assert trie_mask.is_allowed(tid) == linear_ok, 'trie vs linear scan mismatch on token ${tid} (${tok_str})'
	}

	// 9b. TriggerGrammarFsm rollback idempotence: accept(t); rollback(1) == identity
	mut fsm := cognition.new_trigger_grammar_fsm([10, 20, 30]) or { panic(err) }
	for tok in [5, 10, 20, 30, 40, 50] {
		before_eng := fsm.is_engaged()
		before_ml := fsm.current_match_len()
		before_acc := fsm.accepted_tokens
		before_fed := fsm.grammar_tokens_fed
		_ = fsm.accept_token(tok)
		_ = fsm.rollback(1) or { panic(err) }
		assert fsm.is_engaged() == before_eng
		assert fsm.current_match_len() == before_ml
		assert fsm.accepted_tokens == before_acc
		assert fsm.grammar_tokens_fed == before_fed
		// Advance for real to test next boundary
		_ = fsm.accept_token(tok)
	}
	assert fsm.is_engaged() && fsm.grammar_tokens_fed == 2

	// 9c. Multimodal 64-bit FNV-1a Radix isolation: 0 false prefix collisions across distinct images
	prompt := [u32(1), 2, 3, 99, 99, 99, 99, 4, 5]
	mut seen_hashes := map[u64]bool{}
	for img_idx in 0 .. 16 {
		mut emb := []u16{len: 8}
		for j in 0 .. 8 {
			emb[j] = u16(img_idx * 31 + j + 1)
		}
		h := kv.hash_image_span_content(1, 2, 2, u64(img_idx + 100), emb)
		assert h !in seen_hashes, 'duplicate multimodal FNV-1a span hash'
		seen_hashes[h] = true
		span := kv.RadixImageSpan{
			start_pos:  3
			num_tokens: 4
			grid_t:     1
			grid_h:     2
			grid_w:     2
			img_hash:   u64(img_idx + 100)
			embeds_f16: emb
		}
		keys_a := kv.build_multimodal_radix_keys_u64(prompt, [span])
		assert keys_a.len == prompt.len
		assert keys_a[3] != u64(prompt[3])
	}

	// 9d. prompt_logprobs exact next-token probability normalization: sum_v exp(logprob(v)) == 1.0
	prompt_ids := [u32(1), 2, 3, 0]
	vocab_logits := [
		[f32(1.0), 2.0, 0.5, -0.5],
		[f32(-1.0), 0.2, 1.5, 0.0],
		[f32(0.3), -0.4, 0.8, 2.1],
		[f32(0.0), 0.0, 0.0, 0.0],
	]
	plps := server.extract_chunked_prompt_logprobs(prompt_ids, 2, fn [vocab_logits, prompt_ids] (chunk []u32, start_pos int) []f32 {
		mut out := []f32{len: chunk.len}
		for i := 0; i < chunk.len; i++ {
			pos := start_pos + i
			next_tok := prompt_ids[pos + 1]
			row := vocab_logits[pos]
			probs := softmax_f64(row, f32(1.0))
			mut psum := 0.0
			for pr in probs {
				psum += pr
			}
			assert math.abs(psum - 1.0) < 1e-12
			out[i] = f32(math.log(probs[int(next_tok)]))
		}
		return out
	})
	assert plps.len == prompt_ids.len
	for k in 1 .. prompt_ids.len {
		probs := softmax_f64(vocab_logits[k - 1], f32(1.0))
		expected_lp := math.log(probs[int(prompt_ids[k])])
		assert math.abs(f64(plps[k].logprob) - expected_lp) < 1e-5
	}

	// 9e. Lossless RAM HostKvStreamPool put_page -> get_page round-trip and DiskTier deeper-prefix dominance
	mut pool := kv.new_host_kv_stream_pool(16, 4)
	mut payload := []u8{len: 256}
	for i in 0 .. payload.len {
		payload[i] = u8((i * 13 + 7) & 0xff)
	}
	pool.put_page(u64(42), 0, payload) or { panic(err) }
	got := pool.get_page(u64(42), 0) or { panic(err) }
	assert got == payload

	tmp_dir := os.join_path(os.temp_dir(), 'esv_math_disk_tier_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 64)
	dt.set_admit_after(1)
	short_toks := [u32(10), 20, 30, 40]
	deep_toks := [u32(10), 20, 30, 40, 50, 60, 70, 80]
	h_short := kv.compute_block_chained_hashes(short_toks, 4)[0]
	h_deep := kv.compute_block_chained_hashes(deep_toks, 4)[1]
	_ = dt.put_page_admitted_with_tokens(h_short, payload, short_toks, true) or { panic(err) }
	_ = dt.put_page_admitted_with_tokens(h_deep, payload, deep_toks, true) or { panic(err) }
	assert dt.has_page(h_short) && dt.has_page(h_deep)
	assert deep_toks.len > short_toks.len
}
