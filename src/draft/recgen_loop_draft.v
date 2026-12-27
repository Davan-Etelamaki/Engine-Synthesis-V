module draft

import math

fn vec_dot_f64(a []f32, b []f32) f64 {
	mut acc := f64(0.0)
	for i := 0; i < a.len; i++ {
		acc += f64(a[i]) * f64(b[i])
	}
	return acc
}

fn vec_rms_f64(v []f32, eps f64) f64 {
	if v.len == 0 {
		return 0.0
	}
	mut sum_sq := f64(0.0)
	for x in v {
		xf := f64(x)
		sum_sq += xf * xf
	}
	return math.sqrt(sum_sq / f64(v.len) + eps)
}

fn cdiv_int(a int, b int) int {
	if a <= 0 {
		return 0
	}
	return (a + b - 1) / b
}

// ============================================================================
// Deduplicated Active-Token Base Dictionary + Hot/Cold CTA Bucketing
// ============================================================================

pub struct ActiveTokenBaseDict {
pub:
	active_types []u32
	slots        []int
	type_counts  []int
}

pub struct HotColdCtaBuckets {
pub:
	hot_type_indices  []int
	cold_type_indices []int
	hot_ctas          int
	cold_ctas         int
	total_ctas        int
}

// Deduplicate context tokens into unique active types and slot mappings slots[t] -> type_idx.
pub fn build_active_token_base_dict(context_tokens []u32) !ActiveTokenBaseDict {
	if context_tokens.len == 0 {
		return error('context_tokens must be non-empty')
	}
	mut type_to_idx := map[u32]int{}
	mut active_types := []u32{}
	mut type_counts := []int{}
	mut slots := []int{len: context_tokens.len}

	for i, tok in context_tokens {
		if tok in type_to_idx {
			ty := type_to_idx[tok]
			slots[i] = ty
			type_counts[ty]++
		} else {
			ty := active_types.len
			type_to_idx[tok] = ty
			active_types << tok
			type_counts << 1
			slots[i] = ty
		}
	}
	return ActiveTokenBaseDict{
		active_types: active_types
		slots:        slots
		type_counts:  type_counts
	}
}

// Partition active types into hot CTAs (1 CTA per top frequent type) and cold CTAs (packed).
pub fn partition_hot_cold_cta_buckets(dict &ActiveTokenBaseDict, max_hot_types int, cold_types_per_cta int) !HotColdCtaBuckets {
	if dict.active_types.len == 0 {
		return error('active token dictionary is empty')
	}
	if max_hot_types < 0 || cold_types_per_cta <= 0 {
		return error('invalid hot/cold CTA bucket parameters')
	}

	mut order := []int{len: dict.active_types.len}
	for i := 0; i < dict.active_types.len; i++ {
		order[i] = i
	}
	for i := 0; i < order.len; i++ {
		for j := i + 1; j < order.len; j++ {
			ci := dict.type_counts[order[i]]
			cj := dict.type_counts[order[j]]
			if cj > ci || (cj == ci && order[j] < order[i]) {
				tmp := order[i]
				order[i] = order[j]
				order[j] = tmp
			}
		}
	}

	n_hot := if max_hot_types < order.len { max_hot_types } else { order.len }
	mut hot := []int{cap: n_hot}
	mut cold := []int{cap: order.len - n_hot}
	for i := 0; i < order.len; i++ {
		if i < n_hot {
			hot << order[i]
		} else {
			cold << order[i]
		}
	}
	hot_ctas := hot.len
	cold_ctas := if cold.len > 0 { cdiv_int(cold.len, cold_types_per_cta) } else { 0 }
	return HotColdCtaBuckets{
		hot_type_indices:  hot
		cold_type_indices: cold
		hot_ctas:          hot_ctas
		cold_ctas:         cold_ctas
		total_ctas:        hot_ctas + cold_ctas
	}
}

// Compute Base-bias attention once per unique type and contract gathered type mass with base_vals.
pub fn compute_dedup_base_attention(dict &ActiveTokenBaseDict, query []f32, base_keys [][]f32, base_vals [][]f32, stage_logits []f32) !([]f32, []f64) {
	n_types := dict.active_types.len
	seq_len := dict.slots.len
	if n_types == 0 || seq_len == 0 || stage_logits.len != seq_len {
		return error('invalid dictionary or stage_logits length')
	}
	if base_keys.len != n_types || base_vals.len != n_types || query.len == 0 {
		return error('base_keys, base_vals, and query dimensions must match active types')
	}
	vdim := base_vals[0].len
	if vdim == 0 {
		return error('base_vals dimension must be positive')
	}
	for ty := 0; ty < n_types; ty++ {
		if base_keys[ty].len != query.len || base_vals[ty].len != vdim {
			return error('inconsistent base key/value dimension')
		}
	}

	inv_sqrt_d := 1.0 / math.sqrt(f64(query.len))
	mut beta := []f64{len: n_types}
	for ty := 0; ty < n_types; ty++ {
		beta[ty] = vec_dot_f64(query, base_keys[ty]) * inv_sqrt_d
	}

	mut logits := []f64{len: seq_len}
	mut max_l := -1e300
	for t := 0; t < seq_len; t++ {
		l := f64(stage_logits[t]) + beta[dict.slots[t]]
		logits[t] = l
		if l > max_l {
			max_l = l
		}
	}

	mut weights := []f64{len: seq_len}
	mut sum_w := f64(0.0)
	for t := 0; t < seq_len; t++ {
		w := math.exp(logits[t] - max_l)
		weights[t] = w
		sum_w += w
	}

	mut type_mass := []f64{len: n_types}
	for t := 0; t < seq_len; t++ {
		type_mass[dict.slots[t]] += weights[t] / sum_w
	}

	mut out := []f32{len: vdim}
	for d := 0; d < vdim; d++ {
		mut acc := f64(0.0)
		for ty := 0; ty < n_types; ty++ {
			acc += type_mass[ty] * f64(base_vals[ty][d])
		}
		out[d] = f32(acc)
	}
	return out, type_mass
}

// ============================================================================
// Adaptive split_shape Workspace Cap + Inter-Pass update_norm Tracker
// ============================================================================

pub struct SplitShapeConfig {
pub:
	batch                 int
	n_heads               int
	head_groups           int
	seq_len               int
	head_dim              int
	num_sms               int
	min_span              int = 64
	workspace_limit_bytes u64
}

pub struct SplitShapePlan {
pub:
	n_splits          int
	span              int
	workspace_bytes   u64
	within_budget     bool
	cta_target_splits int
}

// Scale split-K span upward so FP32 partial-sum scratch stays strictly <= workspace_limit_bytes.
pub fn compute_adaptive_split_shape(cfg SplitShapeConfig) !SplitShapePlan {
	if cfg.batch <= 0 || cfg.n_heads <= 0 || cfg.head_groups <= 0 || cfg.seq_len <= 0
		|| cfg.head_dim <= 0 || cfg.num_sms <= 0 || cfg.min_span <= 0 {
		return error('all SplitShapeConfig dimensions must be positive')
	}
	if cfg.workspace_limit_bytes == 0 {
		return error('workspace_limit_bytes must be positive')
	}

	per_split_bytes := u64(4) * u64(cfg.batch) * u64(cfg.n_heads) * u64(cfg.head_dim + 2)
	max_budget_splits := int(cfg.workspace_limit_bytes / per_split_bytes)
	if max_budget_splits < 1 {
		return error('workspace_limit_bytes (${cfg.workspace_limit_bytes}) cannot fit even 1 split (${per_split_bytes} bytes)')
	}

	cta_target := cdiv_int(cfg.num_sms, cfg.batch * cfg.head_groups)
	max_seq_splits := cdiv_int(cfg.seq_len, cfg.min_span)

	mut n_splits := cta_target
	if max_seq_splits < n_splits {
		n_splits = max_seq_splits
	}
	if max_budget_splits < n_splits {
		n_splits = max_budget_splits
	}
	if n_splits < 1 {
		n_splits = 1
	}

	span := cdiv_int(cfg.seq_len, n_splits)
	ws_bytes := u64(n_splits) * per_split_bytes
	return SplitShapePlan{
		n_splits:          n_splits
		span:              span
		workspace_bytes:   ws_bytes
		within_budget:     ws_bytes <= cfg.workspace_limit_bytes
		cta_target_splits: cta_target
	}
}

pub struct UpdateNormStep {
pub:
	pass_idx          int
	raw_delta_rms     f64
	applied_delta_rms f64
}

pub const update_norm_max_history = 1024

pub struct UpdateNormTracker {
pub:
	eps         f64 = 1e-6
	target_rms  f64 = 1.0
	max_history int = update_norm_max_history
pub mut:
	history []UpdateNormStep
}

pub fn new_update_norm_tracker(target_rms f64) UpdateNormTracker {
	trms := if target_rms > 0.0 { target_rms } else { 1.0 }
	return UpdateNormTracker{
		eps:         1e-6
		target_rms:  trms
		max_history: update_norm_max_history
		history:     []UpdateNormStep{}
	}
}

// Compute hidden_out = recursion_input + update_norm(hidden - recursion_input) and log norms.
pub fn (mut t UpdateNormTracker) apply_interpass_update_norm(pass_idx int, recursion_input []f32, hidden []f32) ![]f32 {
	if recursion_input.len == 0 || recursion_input.len != hidden.len {
		return error('recursion_input and hidden must be non-empty and equal length')
	}
	mut delta := []f32{len: hidden.len}
	for i := 0; i < hidden.len; i++ {
		delta[i] = hidden[i] - recursion_input[i]
	}
	raw_rms := vec_rms_f64(delta, 0.0)
	denom := vec_rms_f64(delta, t.eps)
	mut out := []f32{len: hidden.len}
	mut applied_delta := []f32{len: hidden.len}
	if raw_rms <= 1e-12 {
		for i := 0; i < hidden.len; i++ {
			out[i] = recursion_input[i]
		}
	} else {
		scale := t.target_rms / denom
		for i := 0; i < hidden.len; i++ {
			ad := f32(f64(delta[i]) * scale)
			applied_delta[i] = ad
			out[i] = recursion_input[i] + ad
		}
	}
	applied_rms := vec_rms_f64(applied_delta, 0.0)
	cap_h := if t.max_history > 0 { t.max_history } else { update_norm_max_history }
	if t.history.len >= cap_h {
		drop := t.history.len - cap_h + 1
		t.history = t.history[drop..].clone()
	}
	t.history << UpdateNormStep{
		pass_idx:          pass_idx
		raw_delta_rms:     raw_rms
		applied_delta_rms: applied_rms
	}
	return out
}

// ============================================================================
// Zero-MTP Target-Layer-Reuse RecGen Drafter
// ============================================================================

pub struct RecGenConfig {
pub:
	hidden_dim      int
	draft_k         int
	lora_rank       int
	shortlist_vocab []u32
	slot_gates      []f32
}

pub struct RecGenDraftResult {
pub:
	draft_tokens        []u32
	latent_states       [][]f32
	reused_target_layer bool
	separate_mtp_bytes  u64
}

// Fuse 2 intermediate backbone tap hidden states with the final layer hidden state.
pub fn fuse_recgen_target_taps(tap0 []f32, tap1 []f32, final_hidden []f32, w0 f32, w1 f32, w2 f32) ![]f32 {
	if tap0.len == 0 || tap0.len != tap1.len || tap0.len != final_hidden.len {
		return error('tap0, tap1, and final_hidden must be non-empty and equal length')
	}
	mut out := []f32{len: tap0.len}
	for i := 0; i < tap0.len; i++ {
		out[i] = w0 * tap0[i] + w1 * tap1[i] + w2 * final_hidden[i]
	}
	return out
}

// Execute K recursive latent draft steps with slot-gated LoRA and batched shortlist lm_head.
pub fn run_recgen_zero_mtp_draft(fused_hidden []f32, lora_down [][]f32, lora_up [][]f32, shortlist_lm_head [][]f32, cfg RecGenConfig) !RecGenDraftResult {
	if cfg.hidden_dim <= 0 || cfg.draft_k <= 0 || cfg.lora_rank <= 0 {
		return error('hidden_dim, draft_k, and lora_rank must be positive')
	}
	if fused_hidden.len != cfg.hidden_dim {
		return error('fused_hidden dimension mismatch')
	}
	if cfg.slot_gates.len != cfg.draft_k {
		return error('slot_gates length must match draft_k')
	}
	if lora_down.len != cfg.lora_rank || lora_up.len != cfg.hidden_dim {
		return error('LoRA projection shapes do not match lora_rank/hidden_dim')
	}
	for r := 0; r < cfg.lora_rank; r++ {
		if lora_down[r].len != cfg.hidden_dim {
			return error('lora_down row dimension mismatch')
		}
	}
	for d := 0; d < cfg.hidden_dim; d++ {
		if lora_up[d].len != cfg.lora_rank {
			return error('lora_up row dimension mismatch')
		}
	}
	if cfg.shortlist_vocab.len == 0 || shortlist_lm_head.len != cfg.shortlist_vocab.len {
		return error('shortlist_lm_head rows must match non-empty shortlist_vocab')
	}
	for row in shortlist_lm_head {
		if row.len != cfg.hidden_dim {
			return error('shortlist_lm_head dimension mismatch')
		}
	}

	mut state := fused_hidden.clone()
	mut latents := [][]f32{cap: cfg.draft_k}
	for j := 0; j < cfg.draft_k; j++ {
		mut mid := []f32{len: cfg.lora_rank}
		for r := 0; r < cfg.lora_rank; r++ {
			mid[r] = f32(vec_dot_f64(lora_down[r], state))
		}
		mut next_s := []f32{len: cfg.hidden_dim}
		gate := f64(cfg.slot_gates[j])
		for d := 0; d < cfg.hidden_dim; d++ {
			delta := vec_dot_f64(lora_up[d], mid)
			next_s[d] = f32(f64(state[d]) + gate * delta)
		}
		rms := vec_rms_f64(next_s, 1e-6)
		for d := 0; d < cfg.hidden_dim; d++ {
			next_s[d] = f32(f64(next_s[d]) / rms)
		}
		latents << next_s
		state = next_s.clone()
	}

	// Single batched shortlist lm_head projection across all K latent states.
	mut tokens := []u32{len: cfg.draft_k}
	for j := 0; j < cfg.draft_k; j++ {
		mut best_v := 0
		mut best_score := -1e300
		for v := 0; v < shortlist_lm_head.len; v++ {
			s := vec_dot_f64(shortlist_lm_head[v], latents[j])
			if s > best_score {
				best_score = s
				best_v = v
			}
		}
		tokens[j] = cfg.shortlist_vocab[best_v]
	}

	return RecGenDraftResult{
		draft_tokens:        tokens
		latent_states:       latents
		reused_target_layer: true
		separate_mtp_bytes:  0
	}
}

// ============================================================================
// Verified-Only O(1) Ring + 1/4-Rate Coarse Prefix Draft KV Manager
// ============================================================================

pub struct VerifiedRingPrefixKv {
pub:
	ring_window   int
	prefix_slots  int
	coarse_stride int
pub mut:
	total_verified_ingested      int
	ring_count                   int
	ring_head                    int
	ring_tokens                  []u32
	ring_keys                    [][]f32
	ring_vals                    [][]f32
	coarse_pending_k             [][]f32
	coarse_pending_v             [][]f32
	prefix_k                     [][]f32
	prefix_v                     [][]f32
	prefix_count                 int
	prefix_merge_cursor          int
	rejected_unverified_attempts int
}

pub fn new_verified_ring_prefix_kv(ring_window int, prefix_slots int, coarse_stride int) !VerifiedRingPrefixKv {
	if ring_window <= 0 || prefix_slots <= 0 || coarse_stride <= 0 {
		return error('ring_window, prefix_slots, and coarse_stride must be positive')
	}
	return VerifiedRingPrefixKv{
		ring_window:      ring_window
		prefix_slots:     prefix_slots
		coarse_stride:    coarse_stride
		ring_tokens:      []u32{len: ring_window}
		ring_keys:        [][]f32{len: ring_window}
		ring_vals:        [][]f32{len: ring_window}
		coarse_pending_k: [][]f32{}
		coarse_pending_v: [][]f32{}
		prefix_k:         [][]f32{cap: prefix_slots}
		prefix_v:         [][]f32{cap: prefix_slots}
	}
}

fn mean_pool_vecs(vecs [][]f32) []f32 {
	dim := vecs[0].len
	mut out := []f32{len: dim}
	inv_n := 1.0 / f64(vecs.len)
	for d := 0; d < dim; d++ {
		mut acc := f64(0.0)
		for v in vecs {
			acc += f64(v[d])
		}
		out[d] = f32(acc * inv_n)
	}
	return out
}

// Ingest ONLY verified target tokens; unverified draft tokens are rejected with zero state mutation.
pub fn (mut kv VerifiedRingPrefixKv) ingest_verified_tokens(tokens []u32, keys [][]f32, vals [][]f32, is_verified bool) ! {
	if !is_verified {
		kv.rejected_unverified_attempts++
		return error('unverified draft tokens cannot be ingested into verified-only draft KV')
	}
	if tokens.len == 0 || tokens.len != keys.len || tokens.len != vals.len {
		return error('tokens, keys, and vals must be non-empty and equal length')
	}
	for i := 0; i < tokens.len; i++ {
		if keys[i].len == 0 || vals[i].len == 0 {
			return error('empty key or value vector')
		}
	}

	for i := 0; i < tokens.len; i++ {
		if kv.ring_count == kv.ring_window {
			// Evict oldest ring token at ring_head into coarse prefix aggregator.
			kv.coarse_pending_k << kv.ring_keys[kv.ring_head].clone()
			kv.coarse_pending_v << kv.ring_vals[kv.ring_head].clone()
			if kv.coarse_pending_k.len >= kv.coarse_stride {
				ck := mean_pool_vecs(kv.coarse_pending_k)
				cv := mean_pool_vecs(kv.coarse_pending_v)
				if kv.prefix_k.len > kv.prefix_slots {
					kv.prefix_k.trim(kv.prefix_slots)
				}
				if kv.prefix_v.len > kv.prefix_slots {
					kv.prefix_v.trim(kv.prefix_slots)
				}
				if kv.prefix_count < kv.prefix_slots && kv.prefix_k.len < kv.prefix_slots
					&& kv.prefix_v.len < kv.prefix_slots {
					kv.prefix_k << ck
					kv.prefix_v << cv
					kv.prefix_count++
				} else {
					slot := kv.prefix_merge_cursor % kv.prefix_slots
					for d := 0; d < ck.len; d++ {
						kv.prefix_k[slot][d] = f32(0.5 * (f64(kv.prefix_k[slot][d]) + f64(ck[d])))
					}
					for d := 0; d < cv.len; d++ {
						kv.prefix_v[slot][d] = f32(0.5 * (f64(kv.prefix_v[slot][d]) + f64(cv[d])))
					}
					kv.prefix_merge_cursor++
				}
				kv.coarse_pending_k = [][]f32{}
				kv.coarse_pending_v = [][]f32{}
			}
		} else {
			kv.ring_count++
		}
		kv.ring_tokens[kv.ring_head] = tokens[i]
		kv.ring_keys[kv.ring_head] = keys[i].clone()
		kv.ring_vals[kv.ring_head] = vals[i].clone()
		kv.ring_head = (kv.ring_head + 1) % kv.ring_window
		kv.total_verified_ingested++
	}
}

pub fn (kv &VerifiedRingPrefixKv) effective_kv_len() int {
	return kv.prefix_count + kv.ring_count
}

// ============================================================================
// Fused HC-Write + State-Injection + HC-Read + RMSNorm Planner & Kernel
// ============================================================================

pub struct FusedHcPlan {
pub:
	hidden_dim                int
	num_streams               int
	unfused_launches          int
	fused_launches            int
	eliminated_hbm_roundtrips int
	fp32_register_state       bool
}

pub fn plan_fused_hc_write_inject_read_rmsnorm(hidden_dim int, num_streams int) !FusedHcPlan {
	if hidden_dim <= 0 || num_streams < 2 {
		return error('hidden_dim must be positive and num_streams >= 2')
	}
	return FusedHcPlan{
		hidden_dim:                hidden_dim
		num_streams:               num_streams
		unfused_launches:          5
		fused_launches:            1
		eliminated_hbm_roundtrips: 4
		fp32_register_state:       true
	}
}

// Execute fused FP32: x = r_in + b_in*z_in -> h0 = x*exp(-dt*exp(log_a)) + proj -> u = a00*h0 + a10*h1 -> RMSNorm.
pub fn exec_fused_hc_write_inject_read_rmsnorm(r_in []f32, b_in f32, z_in []f32, dt f64, log_a f64, proj []f32, h1 []f32, a00 f32, a10 f32, norm_weight []f32, eps f64) ![]f32 {
	n := r_in.len
	if n == 0 || z_in.len != n || proj.len != n || h1.len != n || norm_weight.len != n {
		return error('all vector inputs must be non-empty and equal length')
	}
	if dt < 0.0 || eps <= 0.0 {
		return error('dt must be non-negative and eps must be positive')
	}
	decay := math.exp(-dt * math.exp(log_a))
	mut u := []f64{len: n}
	mut sum_sq := f64(0.0)
	for i := 0; i < n; i++ {
		x := f64(r_in[i]) + f64(b_in) * f64(z_in[i])
		h0 := x * decay + f64(proj[i])
		ui := f64(a00) * h0 + f64(a10) * f64(h1[i])
		u[i] = ui
		sum_sq += ui * ui
	}
	inv_rms := 1.0 / math.sqrt(sum_sq / f64(n) + eps)
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = f32(u[i] * inv_rms * f64(norm_weight[i]))
	}
	return out
}

// ============================================================================
// Small-M (M=1..3) Register-Resident GEMV Dispatch Descriptor
// ============================================================================

pub struct SmallMGemvDescriptor {
pub:
	m_passes               int
	n_out                  int
	k_in                   int
	block_n                int
	block_k                int
	register_accumulators  int
	weight_hbm_reads       int
	bw_amortization_factor f64
}

pub fn plan_small_m_gemv_dispatch(m_passes int, n_out int, k_in int, block_n int, block_k int) !SmallMGemvDescriptor {
	if m_passes < 1 || m_passes > 3 {
		return error('small-M register-resident GEMV requires m_passes in 1..3 (got ${m_passes})')
	}
	if n_out <= 0 || k_in <= 0 || block_n <= 0 || block_k <= 0 {
		return error('GEMV dimensions and tile sizes must be positive')
	}
	return SmallMGemvDescriptor{
		m_passes:               m_passes
		n_out:                  n_out
		k_in:                   k_in
		block_n:                block_n
		block_k:                block_k
		register_accumulators:  m_passes
		weight_hbm_reads:       1
		bw_amortization_factor: f64(m_passes)
	}
}

// Reference small-M (M=1..3) GEMV reading each weight element once across all M passes.
pub fn exec_small_m_gemv(x_passes [][]f32, w_nk [][]f32) ![][]f32 {
	m := x_passes.len
	if m < 1 || m > 3 {
		return error('exec_small_m_gemv requires 1..3 passes')
	}
	n_out := w_nk.len
	if n_out == 0 || w_nk[0].len == 0 {
		return error('w_nk must be non-empty')
	}
	k_in := w_nk[0].len
	for p := 0; p < m; p++ {
		if x_passes[p].len != k_in {
			return error('x_passes row length mismatch with k_in')
		}
	}
	for n := 0; n < n_out; n++ {
		if w_nk[n].len != k_in {
			return error('inconsistent w_nk row length')
		}
	}

	mut y := [][]f32{len: m, init: []f32{len: n_out}}
	for n := 0; n < n_out; n++ {
		mut acc0 := f64(0.0)
		mut acc1 := f64(0.0)
		mut acc2 := f64(0.0)
		for k := 0; k < k_in; k++ {
			w := f64(w_nk[n][k])
			acc0 += w * f64(x_passes[0][k])
			if m >= 2 {
				acc1 += w * f64(x_passes[1][k])
			}
			if m == 3 {
				acc2 += w * f64(x_passes[2][k])
			}
		}
		y[0][n] = f32(acc0)
		if m >= 2 {
			y[1][n] = f32(acc1)
		}
		if m == 3 {
			y[2][n] = f32(acc2)
		}
	}
	return y
}

// ============================================================================
// RMS-Scaled Horizontal Feedback Step
// ============================================================================

// Compute e_out = e + alpha * rms_norm(prev_proj * sigmoid(gate_logits)) * rms(e), zeroed at doc boundaries.
pub fn exec_rms_scaled_horizontal_feedback(e []f32, prev_proj []f32, gate_logits []f32, alpha f64, is_doc_boundary bool, eps f64) ![]f32 {
	n := e.len
	if n == 0 || prev_proj.len != n || gate_logits.len != n {
		return error('e, prev_proj, and gate_logits must be non-empty and equal length')
	}
	if eps <= 0.0 {
		return error('eps must be positive')
	}
	if is_doc_boundary {
		return e.clone()
	}
	rms_e := vec_rms_f64(e, eps)
	mut gated := []f32{len: n}
	for i := 0; i < n; i++ {
		g := 1.0 / (1.0 + math.exp(-f64(gate_logits[i])))
		gated[i] = f32(f64(prev_proj[i]) * g)
	}
	rms_g := vec_rms_f64(gated, eps)
	scale := alpha * (rms_e / rms_g)
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = f32(f64(e[i]) + scale * f64(gated[i]))
	}
	return out
}
