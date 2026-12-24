// Folded-standardization pass-1 request depth router and data-driven loop KV pool layout.
module planner

import math

pub struct DepthRouteDecision {
pub:
	selected_depth int
	continue_probs []f64
	logits         []f64
}

pub struct Pass1DepthRouter {
pub:
	d_model    int
	feat_dim   int
	max_loops  int
	u_weights  [][]f64
	b_biases   []f64
	thresholds []f64
}

pub enum LoopKvPolicyKind {
	per_loop
	last_loop
	share_prev
	first_global_window
}

pub struct LoopKvPolicy {
pub:
	kind  LoopKvPolicyKind
	param int
}

pub struct StateSlotSpec {
pub mut:
	slot_id             int
	family_name         string
	is_recurrent        bool
	window_tokens       int
	bytes_per_token     f64
	fixed_bytes_per_ctx u64
	owner_loops         []int
}

pub struct LoopCacheLayout {
pub:
	num_loops               int
	policy                  LoopKvPolicy
	layer_count             int
	kv_heads                int
	head_dim                int
	bytes_per_tok_per_layer f64
	loop_to_slot            []int
	slots                   []StateSlotSpec
}

pub struct KVFamilyPoolGroup {
pub:
	group_key           string
	is_recurrent        bool
	window_tokens       int
	slot_ids            []int
	bytes_per_token     f64
	fixed_bytes_per_ctx u64
	total_bytes         u64
}

pub struct KVFamilyPoolPlan {
pub:
	layout                       LoopCacheLayout
	groups                       []KVFamilyPoolGroup
	total_kv_bytes               u64
	total_recurrent_bytes        u64
	total_bytes                  u64
	effective_kv_bytes_per_token f64
}

fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn stable_sigmoid(x f64) f64 {
	if x >= 0.0 {
		return 1.0 / (1.0 + math.exp(-x))
	}
	ex := math.exp(x)
	return ex / (1.0 + ex)
}

fn dot_f64(a []f64, b []f64) f64 {
	mut acc := 0.0
	for i := 0; i < a.len; i++ {
		acc += a[i] * b[i]
	}
	return acc
}

// Folds feature standardization (x - mean) / std directly into (u_t, b_t) so runtime
// routing over [mean_pool(z_1), last(z_1)] executes a single dot product per gate:
//   u_t[i] = raw_w_t[i] / std[i]
//   b_t    = raw_b_t - sum_i(u_t[i] * mean[i])
pub fn new_pass1_depth_router(d_model int, max_loops int, raw_weights [][]f64, raw_biases []f64, feat_mean []f64, feat_std []f64, thresholds []f64) !Pass1DepthRouter {
	if d_model <= 0 {
		return error('Pass1DepthRouter requires d_model > 0, got ${d_model}')
	}
	if max_loops < 1 {
		return error('Pass1DepthRouter requires max_loops >= 1, got ${max_loops}')
	}
	feat_dim := d_model * 2
	n_heads := max_loops - 1
	if feat_mean.len != feat_dim || feat_std.len != feat_dim {
		return error('standardization vectors must have length ${feat_dim}, got mean=${feat_mean.len} std=${feat_std.len}')
	}
	if raw_weights.len != n_heads || raw_biases.len != n_heads || thresholds.len != n_heads {
		return error('expected ${n_heads} routing heads for max_loops=${max_loops}, got weights=${raw_weights.len} biases=${raw_biases.len} thresholds=${thresholds.len}')
	}
	for i := 0; i < feat_dim; i++ {
		if !is_finite_f64(feat_mean[i]) {
			return error('non-finite feat_mean[${i}]')
		}
		if !is_finite_f64(feat_std[i]) || feat_std[i] <= 0.0 {
			return error('feat_std[${i}] must be finite and > 0, got ${feat_std[i]}')
		}
	}
	mut u_weights := [][]f64{cap: n_heads}
	mut b_biases := []f64{cap: n_heads}
	mut thr_copy := []f64{cap: n_heads}
	for t := 0; t < n_heads; t++ {
		w := raw_weights[t]
		if w.len != feat_dim {
			return error('raw_weights[${t}] length ${w.len} != feat_dim ${feat_dim}')
		}
		if !is_finite_f64(raw_biases[t]) {
			return error('non-finite raw_biases[${t}]')
		}
		if !is_finite_f64(thresholds[t]) || thresholds[t] < 0.0 || thresholds[t] > 1.0 {
			return error('thresholds[${t}] must be in [0, 1], got ${thresholds[t]}')
		}
		mut u := []f64{len: feat_dim}
		mut mean_shift := 0.0
		for i := 0; i < feat_dim; i++ {
			if !is_finite_f64(w[i]) {
				return error('non-finite raw_weights[${t}][${i}]')
			}
			ui := w[i] / feat_std[i]
			u[i] = ui
			mean_shift += ui * feat_mean[i]
		}
		u_weights << u
		b_biases << (raw_biases[t] - mean_shift)
		thr_copy << thresholds[t]
	}
	return Pass1DepthRouter{
		d_model:    d_model
		feat_dim:   feat_dim
		max_loops:  max_loops
		u_weights:  u_weights
		b_biases:   b_biases
		thresholds: thr_copy
	}
}

pub fn (r &Pass1DepthRouter) route_pass1(z1 []f64, seq_len int) !DepthRouteDecision {
	if seq_len <= 0 {
		return error('route_pass1 requires seq_len > 0, got ${seq_len}')
	}
	expected_len := seq_len * r.d_model
	if z1.len != expected_len {
		return error('route_pass1 z1 length ${z1.len} != seq_len*d_model (${expected_len})')
	}
	mut feat := []f64{len: r.feat_dim}
	inv_seq := 1.0 / f64(seq_len)
	for s := 0; s < seq_len; s++ {
		base := s * r.d_model
		for d := 0; d < r.d_model; d++ {
			v := z1[base + d]
			if !is_finite_f64(v) {
				return error('non-finite activation in z1 at pos=${s} dim=${d}')
			}
			feat[d] += v * inv_seq
		}
	}
	last_base := (seq_len - 1) * r.d_model
	for d := 0; d < r.d_model; d++ {
		feat[r.d_model + d] = z1[last_base + d]
	}

	mut probs := []f64{cap: r.u_weights.len}
	mut logits := []f64{cap: r.u_weights.len}
	for t := 0; t < r.u_weights.len; t++ {
		logit := dot_f64(r.u_weights[t], feat) + r.b_biases[t]
		prob := stable_sigmoid(logit)
		logits << logit
		probs << prob
		if prob < r.thresholds[t] {
			return DepthRouteDecision{
				selected_depth: t + 1
				continue_probs: probs
				logits:         logits
			}
		}
	}
	return DepthRouteDecision{
		selected_depth: r.max_loops
		continue_probs: probs
		logits:         logits
	}
}

pub fn build_loop_cache_layout(num_loops int, policy LoopKvPolicy, layer_count int, kv_heads int, head_dim int, bytes_per_tok_per_layer f64, recurrent_specs []StateSlotSpec) !LoopCacheLayout {
	if num_loops < 1 {
		return error('build_loop_cache_layout requires num_loops >= 1, got ${num_loops}')
	}
	if layer_count < 0 || kv_heads < 0 || head_dim < 0 {
		return error('negative KV geometry: layers=${layer_count} kv_heads=${kv_heads} head_dim=${head_dim}')
	}
	if !is_finite_f64(bytes_per_tok_per_layer) || bytes_per_tok_per_layer < 0.0 {
		return error('invalid bytes_per_tok_per_layer: ${bytes_per_tok_per_layer}')
	}
	slot_bpt := f64(layer_count) * bytes_per_tok_per_layer
	mut slots := []StateSlotSpec{}
	mut loop_to_slot := []int{len: num_loops, init: -1}

	match policy.kind {
		.per_loop {
			for l := 0; l < num_loops; l++ {
				loop_to_slot[l] = l
				slots << StateSlotSpec{
					slot_id:         l
					family_name:     'kv_global'
					is_recurrent:    false
					window_tokens:   0
					bytes_per_token: slot_bpt
					owner_loops:     [l]
				}
			}
		}
		.last_loop {
			loop_to_slot[num_loops - 1] = 0
			slots << StateSlotSpec{
				slot_id:         0
				family_name:     'kv_last_loop'
				is_recurrent:    false
				window_tokens:   0
				bytes_per_token: slot_bpt
				owner_loops:     [num_loops - 1]
			}
		}
		.share_prev {
			if policy.param < 1 {
				return error('share_prev policy requires param k >= 1, got ${policy.param}')
			}
			unique_k := if policy.param < num_loops { policy.param } else { num_loops }
			for s := 0; s < unique_k; s++ {
				slots << StateSlotSpec{
					slot_id:         s
					family_name:     'kv_shared_prev'
					is_recurrent:    false
					window_tokens:   0
					bytes_per_token: slot_bpt
					owner_loops:     []int{}
				}
			}
			for l := 0; l < num_loops; l++ {
				sid := l % unique_k
				loop_to_slot[l] = sid
				slots[sid].owner_loops << l
			}
		}
		.first_global_window {
			if policy.param < 1 {
				return error('first_global_window policy requires window w >= 1, got ${policy.param}')
			}
			for l := 0; l < num_loops; l++ {
				loop_to_slot[l] = l
				is_first := l == 0
				slots << StateSlotSpec{
					slot_id:         l
					family_name:     if is_first { 'kv_global' } else { 'kv_window' }
					is_recurrent:    false
					window_tokens:   if is_first { 0 } else { policy.param }
					bytes_per_token: slot_bpt
					owner_loops:     [l]
				}
			}
		}
	}

	for rspec in recurrent_specs {
		if !rspec.is_recurrent {
			return error('recurrent_specs entry "${rspec.family_name}" must set is_recurrent=true')
		}
		if rspec.window_tokens < 0 {
			return error('recurrent_specs entry "${rspec.family_name}" has negative window_tokens=${rspec.window_tokens}')
		}
		if !is_finite_f64(rspec.bytes_per_token) || rspec.bytes_per_token < 0.0 {
			return error('recurrent_specs entry "${rspec.family_name}" has invalid bytes_per_token=${rspec.bytes_per_token}')
		}
		next_id := slots.len
		slots << StateSlotSpec{
			slot_id:             next_id
			family_name:         if rspec.family_name.len > 0 { rspec.family_name } else { 'recurrent_state' }
			is_recurrent:        true
			window_tokens:       rspec.window_tokens
			bytes_per_token:     rspec.bytes_per_token
			fixed_bytes_per_ctx: rspec.fixed_bytes_per_ctx
			owner_loops:         rspec.owner_loops.clone()
		}
	}

	return LoopCacheLayout{
		num_loops:               num_loops
		policy:                  policy
		layer_count:             layer_count
		kv_heads:                kv_heads
		head_dim:                head_dim
		bytes_per_tok_per_layer: bytes_per_tok_per_layer
		loop_to_slot:            loop_to_slot
		slots:                   slots
	}
}

struct PoolGroupAccum {
mut:
	group_key           string
	is_recurrent        bool
	window_tokens       int
	slot_ids            []int
	bytes_per_token     f64
	fixed_bytes_per_ctx u64
}

pub fn plan_kv_family_pools(layout LoopCacheLayout, ctx_count int, max_seq_len i64) !KVFamilyPoolPlan {
	if ctx_count < 0 || max_seq_len < 0 {
		return error('plan_kv_family_pools requires ctx_count >= 0 and max_seq_len >= 0')
	}
	mut accums := map[string]PoolGroupAccum{}
	for sl in layout.slots {
		prefix := if sl.is_recurrent { 'recurrent' } else { 'kv' }
		key := if sl.window_tokens == 0 {
			'${prefix}:global'
		} else {
			'${prefix}:window_${sl.window_tokens}'
		}
		mut acc := accums[key] or {
			PoolGroupAccum{
				group_key:     key
				is_recurrent:  sl.is_recurrent
				window_tokens: sl.window_tokens
			}
		}
		acc.slot_ids << sl.slot_id
		acc.bytes_per_token += sl.bytes_per_token
		acc.fixed_bytes_per_ctx += sl.fixed_bytes_per_ctx
		accums[key] = acc
	}

	mut keys := accums.keys()
	keys.sort()
	mut groups := []KVFamilyPoolGroup{cap: keys.len}
	mut total_kv := u64(0)
	mut total_rec := u64(0)

	for k in keys {
		acc := accums[k]
		eff_len := if acc.window_tokens > 0 && i64(acc.window_tokens) < max_seq_len {
			i64(acc.window_tokens)
		} else {
			max_seq_len
		}
		tok_bytes_f := f64(ctx_count) * f64(eff_len) * acc.bytes_per_token
		tok_bytes := if tok_bytes_f > 0.0 { u64(math.round(tok_bytes_f)) } else { u64(0) }
		fixed_bytes := u64(ctx_count) * acc.fixed_bytes_per_ctx
		grp_total := tok_bytes + fixed_bytes
		groups << KVFamilyPoolGroup{
			group_key:           acc.group_key
			is_recurrent:        acc.is_recurrent
			window_tokens:       acc.window_tokens
			slot_ids:            acc.slot_ids.clone()
			bytes_per_token:     acc.bytes_per_token
			fixed_bytes_per_ctx: acc.fixed_bytes_per_ctx
			total_bytes:         grp_total
		}
		if acc.is_recurrent {
			total_rec += grp_total
		} else {
			total_kv += grp_total
		}
	}

	eff_bpt := if ctx_count > 0 && max_seq_len > 0 {
		f64(total_kv) / (f64(ctx_count) * f64(max_seq_len))
	} else {
		0.0
	}
	return KVFamilyPoolPlan{
		layout:                       layout
		groups:                       groups
		total_kv_bytes:               total_kv
		total_recurrent_bytes:        total_rec
		total_bytes:                  total_kv + total_rec
		effective_kv_bytes_per_token: eff_bpt
	}
}
