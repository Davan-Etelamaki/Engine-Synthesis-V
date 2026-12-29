module codecs

import math

// ============================================================================
// 1-Pass Online Critical Retrieval Layer Profiler
// ============================================================================

pub struct RetrievalLayerSample {
pub:
	layer_idx      int
	exact_out      []f32
	compressed_out []f32
	attn_probs     []f32
}

pub struct RetrievalLayerProfile {
pub:
	layer_idx         int
	relative_drift    f64
	attn_entropy      f64
	peak_sharpness    f64
	criticality_score f64
	is_critical       bool
	raw_block_budget  int
}

pub struct RetrievalProfilerConfig {
pub:
	critical_fraction   f64 = 0.25
	full_top_k_blocks   int = 16
	non_critical_blocks int = 2
	drift_weight        f64 = 0.7
	sharpness_weight    f64 = 0.3
}

// Compute relative Frobenius drift ||exact - compressed||_F / ||exact||_F.
pub fn compute_layer_relative_drift(exact_out []f32, compressed_out []f32) !f64 {
	if exact_out.len == 0 || exact_out.len != compressed_out.len {
		return error('exact_out and compressed_out must be non-empty and equal length')
	}
	mut diff_sq := f64(0.0)
	mut exact_sq := f64(0.0)
	for i := 0; i < exact_out.len; i++ {
		e := f64(exact_out[i])
		c := f64(compressed_out[i])
		d := e - c
		diff_sq += d * d
		exact_sq += e * e
	}
	if exact_sq <= 1e-24 {
		return if diff_sq <= 1e-24 { 0.0 } else { math.sqrt(diff_sq) }
	}
	return math.sqrt(diff_sq) / math.sqrt(exact_sq)
}

// Compute Shannon entropy H(p) and normalized peak sharpness 1 - H(p)/ln(N) in [0, 1].
pub fn compute_attn_entropy_and_sharpness(attn_probs []f32) !(f64, f64) {
	if attn_probs.len == 0 {
		return error('attn_probs must be non-empty')
	}
	mut total := f64(0.0)
	for p in attn_probs {
		if p < 0.0 {
			return error('attn_probs must be non-negative')
		}
		total += f64(p)
	}
	if total <= 1e-12 {
		return error('attn_probs sum must be positive')
	}
	mut entropy := f64(0.0)
	for p in attn_probs {
		pn := f64(p) / total
		if pn > 1e-15 {
			entropy -= pn * math.log(pn)
		}
	}
	if attn_probs.len == 1 {
		return 0.0, 1.0
	}
	max_entropy := math.log(f64(attn_probs.len))
	mut sharpness := 1.0 - (entropy / max_entropy)
	if sharpness < 0.0 {
		sharpness = 0.0
	}
	if sharpness > 1.0 {
		sharpness = 1.0
	}
	return entropy, sharpness
}

// Identify top critical needle-retrieval layers in a single calibration pass.
pub fn profile_retrieval_layers_one_pass(samples []RetrievalLayerSample, cfg RetrievalProfilerConfig) ![]RetrievalLayerProfile {
	if samples.len == 0 {
		return error('samples must be non-empty')
	}
	if cfg.critical_fraction <= 0.0 || cfg.critical_fraction > 1.0 {
		return error('critical_fraction must be in (0, 1]')
	}
	if cfg.full_top_k_blocks <= 0 || cfg.non_critical_blocks < 0 {
		return error('invalid block budgets')
	}

	mut scored := []RetrievalLayerProfile{cap: samples.len}
	for s in samples {
		drift := compute_layer_relative_drift(s.exact_out, s.compressed_out)!
		ent, sharp := compute_attn_entropy_and_sharpness(s.attn_probs)!
		score := cfg.drift_weight * drift + cfg.sharpness_weight * sharp
		scored << RetrievalLayerProfile{
			layer_idx:         s.layer_idx
			relative_drift:    drift
			attn_entropy:      ent
			peak_sharpness:    sharp
			criticality_score: score
			is_critical:       false
			raw_block_budget:  cfg.non_critical_blocks
		}
	}

	// Sort indices descending by criticality_score (tie-break by lower layer_idx).
	mut order := []int{len: scored.len}
	for i := 0; i < scored.len; i++ {
		order[i] = i
	}
	for i := 0; i < order.len; i++ {
		for j := i + 1; j < order.len; j++ {
			ai := scored[order[i]]
			aj := scored[order[j]]
			if aj.criticality_score > ai.criticality_score
				|| (aj.criticality_score == ai.criticality_score && aj.layer_idx < ai.layer_idx) {
				tmp := order[i]
				order[i] = order[j]
				order[j] = tmp
			}
		}
	}

	mut n_crit := int(math.ceil(f64(samples.len) * cfg.critical_fraction))
	if n_crit < 1 {
		n_crit = 1
	}
	if n_crit > samples.len {
		n_crit = samples.len
	}

	mut out := []RetrievalLayerProfile{len: scored.len}
	for rank := 0; rank < order.len; rank++ {
		idx := order[rank]
		orig := scored[idx]
		crit := rank < n_crit
		out[idx] = RetrievalLayerProfile{
			layer_idx:         orig.layer_idx
			relative_drift:    orig.relative_drift
			attn_entropy:      orig.attn_entropy
			peak_sharpness:    orig.peak_sharpness
			criticality_score: orig.criticality_score
			is_critical:       crit
			raw_block_budget:  if crit { cfg.full_top_k_blocks } else { cfg.non_critical_blocks }
		}
	}
	return out
}

// ============================================================================
// Farthest-Point Sampling (FPS) K=2 K-Means Chunk Splitting for PHOTON
// ============================================================================

pub struct PhotonFpsCluster {
pub:
	key            []f32
	val            []f32
	member_indices []int
	raw_count      int
	effective_mass f64
	log_m_eff      f64
}

pub struct PhotonFpsSplitResult {
pub:
	clusters       [2]PhotonFpsCluster
	seed0          int
	seed1          int
	iterations_run int
}

fn vec_l2_sq_f64(a []f32, b []f32) f64 {
	mut sum := f64(0.0)
	for i := 0; i < a.len; i++ {
		d := f64(a[i]) - f64(b[i])
		sum += d * d
	}
	return sum
}

fn vec_dot_f64(a []f32, b []f32) f64 {
	mut sum := f64(0.0)
	for i := 0; i < a.len; i++ {
		sum += f64(a[i]) * f64(b[i])
	}
	return sum
}

fn synthesize_lse_cluster(keys [][]f32, vals [][]f32, members []int, query_probe []f32) PhotonFpsCluster {
	dim := keys[0].len
	vdim := vals[0].len
	if members.len == 0 {
		return PhotonFpsCluster{
			key:            []f32{len: dim}
			val:            []f32{len: vdim}
			member_indices: []int{}
			raw_count:      0
			effective_mass: 0.0
			log_m_eff:      0.0
		}
	}
	inv_sqrt_d := 1.0 / math.sqrt(f64(dim))
	mut logits := []f64{len: members.len}
	mut max_l := -1e300
	for i, m in members {
		l := if query_probe.len == dim {
			vec_dot_f64(query_probe, keys[m]) * inv_sqrt_d
		} else {
			0.0
		}
		logits[i] = l
		if l > max_l {
			max_l = l
		}
	}
	mut weights := []f64{len: members.len}
	mut sum_w := f64(0.0)
	for i := 0; i < members.len; i++ {
		w := math.exp(logits[i] - max_l)
		weights[i] = w
		sum_w += w
	}
	mut entropy := f64(0.0)
	mut k_acc := []f64{len: dim}
	mut v_acc := []f64{len: vdim}
	for i, m in members {
		p := weights[i] / sum_w
		if p > 1e-15 {
			entropy -= p * math.log(p)
		}
		for d := 0; d < dim; d++ {
			k_acc[d] += p * f64(keys[m][d])
		}
		for d := 0; d < vdim; d++ {
			v_acc[d] += p * f64(vals[m][d])
		}
	}
	mut k_out := []f32{len: dim}
	for d := 0; d < dim; d++ {
		k_out[d] = f32(k_acc[d])
	}
	mut v_out := []f32{len: vdim}
	for d := 0; d < vdim; d++ {
		v_out[d] = f32(v_acc[d])
	}
	raw_n := f64(members.len)
	mut m_eff := math.exp(entropy)
	if m_eff > raw_n {
		m_eff = raw_n
	}
	if m_eff < 1.0 {
		m_eff = 1.0
	}
	return PhotonFpsCluster{
		key:            k_out
		val:            v_out
		member_indices: members.clone()
		raw_count:      members.len
		effective_mass: m_eff
		log_m_eff:      math.log(m_eff)
	}
}

// Split a chunk of keys/values into K=2 unbalanced centroids via FPS L2 K-means.
pub fn photon_fps_kmeans_split_k2(keys [][]f32, vals [][]f32, query_probe []f32, lloyd_iters int) !PhotonFpsSplitResult {
	if keys.len < 2 || keys.len != vals.len {
		return error('keys and vals must have equal length >= 2')
	}
	dim := keys[0].len
	vdim := vals[0].len
	if dim == 0 || vdim == 0 {
		return error('key and val dimensions must be positive')
	}
	for i := 0; i < keys.len; i++ {
		if keys[i].len != dim || vals[i].len != vdim {
			return error('inconsistent key or val vector dimension')
		}
	}
	if query_probe.len != 0 && query_probe.len != dim {
		return error('query_probe dimension mismatch')
	}
	iters := if lloyd_iters > 0 { lloyd_iters } else { 4 }

	// Seed 0: max query probe score if probe supplied, else closest to mean key.
	mut seed0 := 0
	if query_probe.len == dim {
		mut best_score := -1e300
		for i := 0; i < keys.len; i++ {
			s := vec_dot_f64(query_probe, keys[i])
			if s > best_score {
				best_score = s
				seed0 = i
			}
		}
	} else {
		mut mean_k := []f32{len: dim}
		for k in keys {
			for d := 0; d < dim; d++ {
				mean_k[d] += k[d]
			}
		}
		inv_n := f32(1.0 / f64(keys.len))
		for d := 0; d < dim; d++ {
			mean_k[d] *= inv_n
		}
		mut best_dist := 1e300
		for i := 0; i < keys.len; i++ {
			dist := vec_l2_sq_f64(keys[i], mean_k)
			if dist < best_dist {
				best_dist = dist
				seed0 = i
			}
		}
	}

	// Seed 1: farthest L2 key from seed0.
	mut seed1 := if seed0 == 0 { 1 } else { 0 }
	mut max_dist := -1.0
	for i := 0; i < keys.len; i++ {
		if i == seed0 {
			continue
		}
		dist := vec_l2_sq_f64(keys[i], keys[seed0])
		if dist > max_dist {
			max_dist = dist
			seed1 = i
		}
	}

	mut c0 := keys[seed0].clone()
	mut c1 := keys[seed1].clone()
	mut assign := []int{len: keys.len}
	mut m0 := []int{cap: keys.len}
	mut m1 := []int{cap: keys.len}
	mut tmp_m := []int{cap: keys.len}
	mut ran := 0

	for iter := 0; iter < iters; iter++ {
		ran = iter + 1
		m0.clear()
		m1.clear()
		for i := 0; i < keys.len; i++ {
			d0 := vec_l2_sq_f64(keys[i], c0)
			d1 := vec_l2_sq_f64(keys[i], c1)
			if d0 <= d1 {
				assign[i] = 0
				m0 << i
			} else {
				assign[i] = 1
				m1 << i
			}
		}
		// Prevent empty cluster collapse by moving the farthest point from the non-empty cluster.
		if m0.len == 0 {
			mut far_idx := m1[0]
			mut far_d := -1.0
			for idx in m1 {
				d := vec_l2_sq_f64(keys[idx], c1)
				if d > far_d {
					far_d = d
					far_idx = idx
				}
			}
			assign[far_idx] = 0
			m0 << far_idx
			tmp_m.clear()
			for idx in m1 {
				if idx != far_idx {
					tmp_m << idx
				}
			}
			m1.clear()
			m1 << tmp_m
		} else if m1.len == 0 {
			mut far_idx := m0[0]
			mut far_d := -1.0
			for idx in m0 {
				d := vec_l2_sq_f64(keys[idx], c0)
				if d > far_d {
					far_d = d
					far_idx = idx
				}
			}
			assign[far_idx] = 1
			m1 << far_idx
			tmp_m.clear()
			for idx in m0 {
				if idx != far_idx {
					tmp_m << idx
				}
			}
			m0.clear()
			m0 << tmp_m
		}

		// Update centroids to cluster means.
		for d := 0; d < dim; d++ {
			mut s0 := f64(0.0)
			for idx in m0 {
				s0 += f64(keys[idx][d])
			}
			c0[d] = f32(s0 / f64(m0.len))

			mut s1 := f64(0.0)
			for idx in m1 {
				s1 += f64(keys[idx][d])
			}
			c1[d] = f32(s1 / f64(m1.len))
		}
	}

	mut final_m0 := []int{}
	mut final_m1 := []int{}
	for i := 0; i < keys.len; i++ {
		if assign[i] == 0 {
			final_m0 << i
		} else {
			final_m1 << i
		}
	}

	cl0 := synthesize_lse_cluster(keys, vals, final_m0, query_probe)
	cl1 := synthesize_lse_cluster(keys, vals, final_m1, query_probe)
	return PhotonFpsSplitResult{
		clusters:       [cl0, cl1]!
		seed0:          seed0
		seed1:          seed1
		iterations_run: ran
	}
}

// ============================================================================
// Control-Plane Pinning Policy (Tool Schema, Active Turn, Header-First)
// ============================================================================

pub struct TokenSpan {
pub:
	start int
	end   int
}

pub struct ControlPlanePinConfig {
pub:
	seq_len           int
	tool_schema_spans []TokenSpan
	active_turn_span  TokenSpan
	header_span       TokenSpan
	max_pinned_budget int
	header_first      bool = true
}

pub struct ControlPlanePinPlan {
pub:
	pinned_mask          []bool
	header_indices       []int
	tool_indices         []int
	active_turn_indices  []int
	compressible_indices []int
	layout_order         []int
	pinned_count         int
	header_first_applied bool
}

fn validate_span(span TokenSpan, seq_len int) ! {
	if span.start < 0 || span.end < span.start || span.end > seq_len {
		return error('invalid token span [${span.start}, ${span.end}) for seq_len=${seq_len}')
	}
}

// Build a control-plane pinning plan protecting header, tool-schema, and active-turn spans.
pub fn plan_control_plane_pinning(cfg ControlPlanePinConfig) !ControlPlanePinPlan {
	if cfg.seq_len <= 0 {
		return error('seq_len must be positive')
	}
	validate_span(cfg.header_span, cfg.seq_len)!
	validate_span(cfg.active_turn_span, cfg.seq_len)!
	for sp in cfg.tool_schema_spans {
		validate_span(sp, cfg.seq_len)!
	}

	mut mask := []bool{len: cfg.seq_len, init: false}
	mut header_idx := []int{}
	mut tool_idx := []int{}
	mut active_idx := []int{}
	budget := if cfg.max_pinned_budget > 0 { cfg.max_pinned_budget } else { cfg.seq_len }
	mut pinned := 0

	// Priority 1: Header structural role tokens.
	for i := cfg.header_span.start; i < cfg.header_span.end && pinned < budget; i++ {
		if !mask[i] {
			mask[i] = true
			header_idx << i
			pinned++
		}
	}
	// Priority 2: Tool declaration schema spans.
	for sp in cfg.tool_schema_spans {
		for i := sp.start; i < sp.end && pinned < budget; i++ {
			if !mask[i] {
				mask[i] = true
				tool_idx << i
				pinned++
			}
		}
	}
	// Priority 3: Active turn request + latest tool call/result span.
	for i := cfg.active_turn_span.start; i < cfg.active_turn_span.end && pinned < budget; i++ {
		if !mask[i] {
			mask[i] = true
			active_idx << i
			pinned++
		}
	}

	mut compressible := []int{}
	for i := 0; i < cfg.seq_len; i++ {
		if !mask[i] {
			compressible << i
		}
	}

	// Build physical slot layout: when header_first is true, header tokens precede compressed prefix slots.
	mut layout := []int{cap: cfg.seq_len}
	if cfg.header_first {
		for i in header_idx {
			layout << i
		}
		for i in tool_idx {
			layout << i
		}
		for i in compressible {
			layout << i
		}
		for i in active_idx {
			layout << i
		}
	} else {
		for i := 0; i < cfg.seq_len; i++ {
			layout << i
		}
	}

	return ControlPlanePinPlan{
		pinned_mask:          mask
		header_indices:       header_idx
		tool_indices:         tool_idx
		active_turn_indices:  active_idx
		compressible_indices: compressible
		layout_order:         layout
		pinned_count:         pinned
		header_first_applied: cfg.header_first && header_idx.len > 0
	}
}

pub fn is_token_pinned(plan &ControlPlanePinPlan, pos int) bool {
	if pos < 0 || pos >= plan.pinned_mask.len {
		return false
	}
	return plan.pinned_mask[pos]
}

// ============================================================================
// Two-Level fine_skip + split_pooling Hierarchical KV Scheduler
// ============================================================================

pub struct FineSkipBlendResult {
pub:
	fused       []f32
	gate_weight f64
}

// Blend coarse parent and fine encoder hidden states via w = sigmoid(fine_skip_logit).
pub fn photon_fine_skip_blend(parent []f32, fine_hidden []f32, fine_skip_logit f64) !FineSkipBlendResult {
	if parent.len == 0 || parent.len != fine_hidden.len {
		return error('parent and fine_hidden must be non-empty and equal length')
	}
	w := 1.0 / (1.0 + math.exp(-fine_skip_logit))
	mut fused := []f32{len: parent.len}
	for i := 0; i < parent.len; i++ {
		p := f64(parent[i])
		f := f64(fine_hidden[i])
		fused[i] = f32(p + w * (f - p))
	}
	return FineSkipBlendResult{
		fused:       fused
		gate_weight: w
	}
}

// Multi-head split pooling: H pooling queries attend over children and write disjoint width/H slices.
pub fn photon_split_pooling(children [][]f32, pool_queries [][]f32) ![]f32 {
	if children.len == 0 || pool_queries.len == 0 {
		return error('children and pool_queries must be non-empty')
	}
	width := children[0].len
	n_heads := pool_queries.len
	if width == 0 || width % n_heads != 0 {
		return error('width must be positive and divisible by pool_queries.len')
	}
	for ch in children {
		if ch.len != width {
			return error('inconsistent child vector width')
		}
	}
	for q in pool_queries {
		if q.len != width {
			return error('pool query width mismatch')
		}
	}

	slice_w := width / n_heads
	inv_sqrt_w := 1.0 / math.sqrt(f64(width))
	mut out := []f32{len: width}
	mut logits := []f64{len: children.len}
	mut probs := []f64{len: children.len}

	for h := 0; h < n_heads; h++ {
		mut max_l := -1e300
		for c := 0; c < children.len; c++ {
			l := vec_dot_f64(pool_queries[h], children[c]) * inv_sqrt_w
			logits[c] = l
			if l > max_l {
				max_l = l
			}
		}
		mut sum_w := f64(0.0)
		for c := 0; c < children.len; c++ {
			ew := math.exp(logits[c] - max_l)
			probs[c] = ew
			sum_w += ew
		}
		base := h * slice_w
		for d := 0; d < slice_w; d++ {
			mut acc := f64(0.0)
			for c := 0; c < children.len; c++ {
				acc += (probs[c] / sum_w) * f64(children[c][base + d])
			}
			out[base + d] = f32(acc)
		}
	}
	return out
}

pub struct TwoLevelKvSchedule {
pub:
	fine_chunks int
	top_chunks  int
	gate_weight f64
	pool_heads  int
	slice_width int
}

pub fn schedule_two_level_photon_kv(seq_len int, fine_stride int, top_stride int, width int, pool_heads int, fine_skip_logit f64) !TwoLevelKvSchedule {
	if seq_len <= 0 || fine_stride <= 0 || top_stride <= 0 {
		return error('seq_len, fine_stride, and top_stride must be positive')
	}
	if width <= 0 || pool_heads <= 0 || width % pool_heads != 0 {
		return error('width must be positive and divisible by pool_heads')
	}
	fine_chunks := (seq_len + fine_stride - 1) / fine_stride
	top_chunks := (fine_chunks + top_stride - 1) / top_stride
	w := 1.0 / (1.0 + math.exp(-fine_skip_logit))
	return TwoLevelKvSchedule{
		fine_chunks: fine_chunks
		top_chunks:  top_chunks
		gate_weight: w
		pool_heads:  pool_heads
		slice_width: width / pool_heads
	}
}

// ============================================================================
// Decoupled TSP (Guarded OFF on GDN) + GQA 1D-Pooled Scoring
// ============================================================================

pub enum PoolMode {
	avg
	max
}

pub struct TspConfig {
pub:
	layer_idx          int
	tsp_layer          int
	is_gdn_layer       bool
	has_downstream_gdn bool
	seq_len            int
	obs_window         int
	tsp_rate           f64
	kv_retain_rate     f64
}

pub struct TspPlan {
pub:
	tsp_applied            bool
	gdn_guard_triggered    bool
	kept_indices           []int
	rescaled_kv_retain_rate f64
}

// Plan Decoupled Token-Selective Propagation; explicitly guarded OFF when GDN is present.
pub fn plan_decoupled_tsp(token_scores []f32, cfg TspConfig) !TspPlan {
	if cfg.seq_len <= 0 || token_scores.len != cfg.seq_len {
		return error('token_scores length must match positive seq_len')
	}
	if cfg.obs_window < 0 || cfg.obs_window > cfg.seq_len {
		return error('obs_window out of range')
	}
	if cfg.tsp_rate <= 0.0 || cfg.tsp_rate > 1.0 || cfg.kv_retain_rate <= 0.0
		|| cfg.kv_retain_rate > 1.0 {
		return error('tsp_rate and kv_retain_rate must be in (0, 1]')
	}

	// Safety guard: dropping intermediate tokens corrupts causal Conv1D + GDN recurrence.
	if cfg.is_gdn_layer || cfg.has_downstream_gdn {
		mut all_idx := []int{len: cfg.seq_len}
		for i := 0; i < cfg.seq_len; i++ {
			all_idx[i] = i
		}
		return TspPlan{
			tsp_applied:             false
			gdn_guard_triggered:     true
			kept_indices:            all_idx
			rescaled_kv_retain_rate: cfg.kv_retain_rate
		}
	}

	// Layers prior to tsp_layer propagate full sequence.
	if cfg.layer_idx < cfg.tsp_layer {
		mut all_idx := []int{len: cfg.seq_len}
		for i := 0; i < cfg.seq_len; i++ {
			all_idx[i] = i
		}
		return TspPlan{
			tsp_applied:             false
			gdn_guard_triggered:     false
			kept_indices:            all_idx
			rescaled_kv_retain_rate: cfg.kv_retain_rate
		}
	}

	mut target_len := int(math.round(f64(cfg.seq_len) * cfg.tsp_rate))
	if target_len < cfg.obs_window {
		target_len = cfg.obs_window
	}
	if target_len > cfg.seq_len {
		target_len = cfg.seq_len
	}

	prefix_len := cfg.seq_len - cfg.obs_window
	prefix_keep := target_len - cfg.obs_window

	mut prefix_order := []int{len: prefix_len}
	for i := 0; i < prefix_len; i++ {
		prefix_order[i] = i
	}
	for i := 0; i < prefix_order.len; i++ {
		for j := i + 1; j < prefix_order.len; j++ {
			si := token_scores[prefix_order[i]]
			sj := token_scores[prefix_order[j]]
			if sj > si || (sj == si && prefix_order[j] < prefix_order[i]) {
				tmp := prefix_order[i]
				prefix_order[i] = prefix_order[j]
				prefix_order[j] = tmp
			}
		}
	}

	mut kept := []int{cap: target_len}
	for i := 0; i < prefix_keep && i < prefix_order.len; i++ {
		kept << prefix_order[i]
	}
	for i := prefix_len; i < cfg.seq_len; i++ {
		kept << i
	}
	kept.sort()

	mut rescaled := cfg.kv_retain_rate / cfg.tsp_rate
	if rescaled > 1.0 {
		rescaled = 1.0
	}
	return TspPlan{
		tsp_applied:             true
		gdn_guard_triggered:     false
		kept_indices:            kept
		rescaled_kv_retain_rate: rescaled
	}
}

// Compute GQA-grouped observation-window 1D-pooled importance scores [n_kv_heads][prefix_len].
pub fn gqa_pooled_importance_scores(attn_obs_weights [][][]f32, n_kv_heads int, kernel_size int, mode PoolMode) ![][]f32 {
	if attn_obs_weights.len == 0 || n_kv_heads <= 0 || attn_obs_weights.len % n_kv_heads != 0 {
		return error('n_q_heads must be positive and divisible by n_kv_heads')
	}
	if kernel_size <= 0 || kernel_size % 2 == 0 {
		return error('kernel_size must be a positive odd integer')
	}
	obs_window := attn_obs_weights[0].len
	if obs_window == 0 {
		return error('obs_window must be positive')
	}
	prefix_len := attn_obs_weights[0][0].len
	if prefix_len == 0 {
		return error('prefix_len must be positive')
	}
	for h := 0; h < attn_obs_weights.len; h++ {
		if attn_obs_weights[h].len != obs_window {
			return error('inconsistent obs_window across query heads')
		}
		for w := 0; w < obs_window; w++ {
			if attn_obs_weights[h][w].len != prefix_len {
				return error('inconsistent prefix_len across observation queries')
			}
		}
	}

	group_size := attn_obs_weights.len / n_kv_heads
	pad := kernel_size / 2
	mut kv_scores := [][]f32{len: n_kv_heads, init: []f32{len: prefix_len}}
	mut summed := []f64{len: prefix_len}

	for qh := 0; qh < attn_obs_weights.len; qh++ {
		kvh := qh / group_size
		for t := 0; t < prefix_len; t++ {
			summed[t] = 0.0
		}
		for w := 0; w < obs_window; w++ {
			for t := 0; t < prefix_len; t++ {
				summed[t] += f64(attn_obs_weights[qh][w][t])
			}
		}
		for t := 0; t < prefix_len; t++ {
			mut val := f64(0.0)
			if mode == .max {
				val = -1e300
				for k := -pad; k <= pad; k++ {
					pos := t + k
					v := if pos >= 0 && pos < prefix_len { summed[pos] } else { 0.0 }
					if v > val {
						val = v
					}
				}
			} else {
				mut acc := f64(0.0)
				for k := -pad; k <= pad; k++ {
					pos := t + k
					if pos >= 0 && pos < prefix_len {
						acc += summed[pos]
					}
				}
				val = acc / f64(kernel_size)
			}
			kv_scores[kvh][t] += f32(val)
		}
	}
	return kv_scores
}

// Select top-(budget - obs_window) prefix tokens plus recent obs_window tokens per KV head.
pub fn select_gqa_topk_with_recent(kv_scores [][]f32, budget int, obs_window int) ![][]int {
	if kv_scores.len == 0 || kv_scores[0].len == 0 {
		return error('kv_scores must be non-empty')
	}
	prefix_len := kv_scores[0].len
	if obs_window < 0 || budget < obs_window {
		return error('budget must be >= obs_window >= 0')
	}
	total_len := prefix_len + obs_window
	mut eff_budget := budget
	if eff_budget > total_len {
		eff_budget = total_len
	}
	prefix_keep := eff_budget - obs_window

	mut out := [][]int{len: kv_scores.len}
	mut order := []int{len: prefix_len}
	for kvh := 0; kvh < kv_scores.len; kvh++ {
		if kv_scores[kvh].len != prefix_len {
			return error('inconsistent kv_scores row length')
		}
		for i := 0; i < prefix_len; i++ {
			order[i] = i
		}
		for i := 0; i < order.len; i++ {
			for j := i + 1; j < order.len; j++ {
				si := kv_scores[kvh][order[i]]
				sj := kv_scores[kvh][order[j]]
				if sj > si || (sj == si && order[j] < order[i]) {
					tmp := order[i]
					order[i] = order[j]
					order[j] = tmp
				}
			}
		}
		mut kept := []int{cap: eff_budget}
		for i := 0; i < prefix_keep && i < order.len; i++ {
			kept << order[i]
		}
		for i := prefix_len; i < total_len; i++ {
			kept << i
		}
		kept.sort()
		out[kvh] = kept
	}
	return out
}

// ============================================================================
// HsCache Hidden-State Restoration Cache for Sparse Layer Skip/Recompute
// ============================================================================

pub struct HsCacheEntry {
pub:
	layer_idx int
	block_id  int
	hidden    []f32
pub mut:
	restore_hits int
}

pub struct HsCache {
pub:
	max_entries int
pub mut:
	entries        map[string]HsCacheEntry
	total_stashes  int
	total_restores int
	total_misses   int
}

fn hs_cache_key(layer_idx int, block_id int) string {
	return '${layer_idx}:${block_id}'
}

pub fn new_hs_cache(max_entries int) HsCache {
	cap := if max_entries > 0 { max_entries } else { 256 }
	return HsCache{
		max_entries: cap
		entries:     map[string]HsCacheEntry{}
	}
}

pub fn (mut c HsCache) stash_pruned_block(layer_idx int, block_id int, hidden []f32) ! {
	if layer_idx < 0 || block_id < 0 || hidden.len == 0 {
		return error('invalid layer_idx, block_id, or empty hidden state')
	}
	key := hs_cache_key(layer_idx, block_id)
	if key !in c.entries && c.entries.len >= c.max_entries {
		return error('HsCache capacity reached (${c.max_entries})')
	}
	c.entries[key] = HsCacheEntry{
		layer_idx:    layer_idx
		block_id:     block_id
		hidden:       hidden.clone()
		restore_hits: 0
	}
	c.total_stashes++
}

pub fn (c &HsCache) has_block(layer_idx int, block_id int) bool {
	return hs_cache_key(layer_idx, block_id) in c.entries
}

pub fn (mut c HsCache) restore_block(layer_idx int, block_id int) ![]f32 {
	if !c.has_block(layer_idx, block_id) {
		c.total_misses++
		return error('HsCache miss for layer=${layer_idx} block=${block_id}')
	}
	key := hs_cache_key(layer_idx, block_id)
	c.entries[key].restore_hits++
	c.total_restores++
	return c.entries[key].hidden.clone()
}

// Restore a pruned block's hidden state and project its K and V vectors on demand.
pub fn (mut c HsCache) restore_and_project_kv(layer_idx int, block_id int, wk [][]f32, wv [][]f32) !([]f32, []f32) {
	if wk.len == 0 || wv.len == 0 {
		return error('wk and wv projection matrices must be non-empty')
	}
	h := c.restore_block(layer_idx, block_id)!
	mut k_out := []f32{len: wk.len}
	for row := 0; row < wk.len; row++ {
		if wk[row].len != h.len {
			return error('wk input dimension mismatch')
		}
		k_out[row] = f32(vec_dot_f64(wk[row], h))
	}
	mut v_out := []f32{len: wv.len}
	for row := 0; row < wv.len; row++ {
		if wv[row].len != h.len {
			return error('wv input dimension mismatch')
		}
		v_out[row] = f32(vec_dot_f64(wv[row], h))
	}
	return k_out, v_out
}
