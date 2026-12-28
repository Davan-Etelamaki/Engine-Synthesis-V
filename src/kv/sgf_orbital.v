module kv

import contracts
import math
import storage
import strings

pub type RehydrateFn = fn (cand OrbitalRecallCandidate, system_prompt string) []SgfExactToken

pub struct SgfConfig {
pub mut:
	anchor_len              int = 4
	gist_cap                int = 16
	recalled_cap            int = 8
	bridge_len              int = 4
	window_len              int = 16
	rope_dim                int = 64
	rotary_dim              int // 0 => fallback to rope_dim (partial RoPE for Qwen3.8/Qwen4)
	rope_theta              f64  = 10000.0
	yarn_factor             f32  = 1.0
	is_full_attention_layer bool = true
	num_kv_groups           int  = 1
	min_gap                 f64  = 1.0
	heavy_mass_alpha        f64  = 0.5
	active_protect_beta     f64  = 1.0
	cross_topic_penalty     f64  = 2.0
	sharpness_mass_ratio    f64  = 4.0
	sharpness_age_gap       f64  = 16.0
	sharpness_blend         f64  = 0.35
	read_ema_decay          f64  = 0.25
	monopoly_share_limit    f32  = 0.65
	monopoly_steps          int  = 3
	surprisal_threshold     f64  = 1.5
	idf_weight              f64  = 0.5
	attn_weight             f64  = 0.35
	recency_weight          f64  = 0.15
}

pub struct SgfExactToken {
pub mut:
	token_id  int
	true_pos  f64
	frame_pos f64
	key       []f32
	value     []f32
	topic_id  int = -1
}

pub struct SgfWell {
pub mut:
	mass            f64 = 1.0
	key_centroid    []f32
	val_centroid    []f32
	true_pos        f64
	frame_pos       f64
	birth_pos       f64
	last_pos        f64
	topic_id        int = -1
	read_ema        f64
	monopoly_streak int
}

pub struct SgfOrbitalRecord {
pub mut:
	mass         f64
	key_centroid []f32
	val_centroid []f32
	true_pos     f64
	birth_pos    f64
	last_pos     f64
	topic_id     int = -1
	read_ema     f64
}

pub struct SgfTopicCodebook {
pub mut:
	centroids [][]f32
}

pub struct SgfHeadField {
pub mut:
	cfg          SgfConfig
	anchor       []SgfExactToken
	gist         []SgfWell
	recalled     []SgfExactToken
	bridge       []SgfExactToken
	window       []SgfExactToken
	codebook     SgfTopicCodebook
	total_tokens i64
}

pub struct OrbitalRecallCandidate {
pub mut:
	storage_key    string
	content        string
	preceding_span string
	told_day       string
	true_pos       i64
	turn_idx       int
	score          f64
	retired        bool
	via_hop        bool
}

const sgf_orbital_max_entity_entries = 4096
const sgf_orbital_max_doc_freq_entries = 4096

@[heap]
pub struct SgfOrbitalController {
pub mut:
	cfg   SgfConfig
	store &storage.NativeMemoryStore
mut:
	entity_latest map[string]string
	entity_order  []string
	doc_freq      map[string]int
	doc_count     int
}

pub fn new_sgf_head_field(cfg SgfConfig) SgfHeadField {
	return SgfHeadField{
		cfg:          cfg
		anchor:       []SgfExactToken{cap: cfg.anchor_len}
		gist:         []SgfWell{cap: cfg.gist_cap + 1}
		recalled:     []SgfExactToken{cap: cfg.recalled_cap}
		bridge:       []SgfExactToken{cap: cfg.bridge_len}
		window:       []SgfExactToken{cap: cfg.window_len + 1}
		codebook:     SgfTopicCodebook{}
		total_tokens: 0
	}
}

pub fn rope_rotate_half(vec []f32, pos f64, rope_dim int, theta f64, inverse bool) []f32 {
	mut out := vec.clone()
	if vec.len == 0 || rope_dim <= 0 {
		return out
	}
	dim := if rope_dim < vec.len { rope_dim } else { vec.len }
	half := dim / 2
	if half == 0 {
		return out
	}
	base := if theta > 0.0 { theta } else { 10000.0 }
	sign := if inverse { -1.0 } else { 1.0 }
	for i in 0 .. half {
		exp := f64(2 * i) / f64(half * 2)
		inv_freq := 1.0 / math.pow(base, exp)
		angle := sign * pos * inv_freq
		c := math.cos(angle)
		s := math.sin(angle)
		x := f64(vec[i])
		y := f64(vec[i + half])
		out[i] = f32(x * c - y * s)
		out[i + half] = f32(x * s + y * c)
	}
	return out
}

fn effective_rotary_dim(cfg &SgfConfig) int {
	return if cfg.rotary_dim > 0 { cfg.rotary_dim } else { cfg.rope_dim }
}

fn rope_rotate_half_cfg(vec []f32, pos f64, cfg &SgfConfig, inverse bool) []f32 {
	rot_dim := effective_rotary_dim(cfg)
	if cfg.yarn_factor <= 1.0 {
		return rope_rotate_half(vec, pos, rot_dim, cfg.rope_theta, inverse)
	}
	mut out := vec.clone()
	if vec.len == 0 || rot_dim <= 0 {
		return out
	}
	dim := if rot_dim < vec.len { rot_dim } else { vec.len }
	half := dim / 2
	if half == 0 {
		return out
	}
	base := if cfg.rope_theta > 0.0 { cfg.rope_theta } else { 10000.0 }
	sign := if inverse { -1.0 } else { 1.0 }
	yf := f64(cfg.yarn_factor)
	log_base := math.log(base)
	orig_f := 32768.0
	low_dim := math.floor((f64(dim) * math.log(orig_f / (32.0 * 2.0 * math.pi))) / (2.0 * log_base))
	high_dim := math.ceil((f64(dim) * math.log(orig_f / (1.0 * 2.0 * math.pi))) / (2.0 * log_base))
	denom := math.max(high_dim - low_dim, 1e-5)
	for i in 0 .. half {
		exp := f64(2 * i) / f64(half * 2)
		freq := 1.0 / math.pow(base, exp)
		gamma := clamp_f64((f64(i) - low_dim) / denom, 0.0, 1.0)
		inv_freq := gamma * (freq / yf) + (1.0 - gamma) * freq
		angle := sign * pos * inv_freq
		c := math.cos(angle)
		s := math.sin(angle)
		x := f64(vec[i])
		y := f64(vec[i + half])
		out[i] = f32(x * c - y * s)
		out[i + half] = f32(x * s + y * c)
	}
	return out
}

pub fn (mut h SgfHeadField) append_token(tok SgfExactToken, cfg SgfConfig) {
	mut t := tok
	if t.true_pos == 0.0 && h.total_tokens > 0 {
		t.true_pos = f64(h.total_tokens)
	}
	t.frame_pos = t.true_pos
	if t.topic_id < 0 && h.codebook.centroids.len > 0 {
		t.topic_id = assign_topic(h.codebook, t.key)
	}
	if t.topic_id >= h.codebook.centroids.len {
		_ = h.remap_out_of_range_topics()
		t.topic_id = if h.codebook.centroids.len > 0 { assign_topic(h.codebook, t.key) } else { -1 }
	}
	h.total_tokens += 1
	if cfg.anchor_len > 0 && h.anchor.len > cfg.anchor_len {
		h.anchor.trim(cfg.anchor_len)
	}
	if h.anchor.len < cfg.anchor_len {
		h.anchor << t
		return
	}
	h.window << t
	if h.window.len > cfg.window_len {
		evicted := h.window[0]
		h.window.delete(0)
		h.bridge << evicted
		if h.bridge.len >= cfg.bridge_len {
			h.absorb_bridge(&cfg)
		}
	}
}

fn (mut h SgfHeadField) absorb_bridge(cfg &SgfConfig) {
	if !h.cfg.is_full_attention_layer || !cfg.is_full_attention_layer {
		return
	}
	if h.bridge.len == 0 {
		return
	}
	n := f64(h.bridge.len)
	klen := h.bridge[0].key.len
	vlen := h.bridge[0].value.len
	mut ksum := []f64{len: klen}
	mut vsum := []f64{len: vlen}
	mut pos_sum := 0.0
	mut min_pos := h.bridge[0].true_pos
	mut max_pos := h.bridge[0].true_pos
	mut topic_counts := map[int]int{}
	for tok in h.bridge {
		// Unrotate post-RoPE key to position 0 before averaging to prevent phase cancellation
		k_unrot := rope_rotate_half_cfg(tok.key, tok.true_pos, cfg, true)
		for i in 0 .. klen {
			if i < k_unrot.len {
				ksum[i] += f64(k_unrot[i])
			}
		}
		for i in 0 .. vlen {
			if i < tok.value.len {
				vsum[i] += f64(tok.value[i])
			}
		}
		pos_sum += tok.true_pos
		if tok.true_pos < min_pos {
			min_pos = tok.true_pos
		}
		if tok.true_pos > max_pos {
			max_pos = tok.true_pos
		}
		if tok.topic_id >= 0 {
			topic_counts[tok.topic_id] = topic_counts[tok.topic_id] + 1
		}
	}
	p_new := pos_sum / n
	mut kcent_unrot := []f32{len: klen}
	for i in 0 .. klen {
		kcent_unrot[i] = f32(ksum[i] / n)
	}
	kcent := rope_rotate_half_cfg(kcent_unrot, p_new, cfg, false)
	mut vcent := []f32{len: vlen}
	for i in 0 .. vlen {
		vcent[i] = f32(vsum[i] / n)
	}
	mut best_topic := -1
	mut best_cnt := 0
	for tid, cnt in topic_counts {
		if cnt > best_cnt {
			best_cnt = cnt
			best_topic = tid
		}
	}
	well := SgfWell{
		mass:         n
		key_centroid: kcent
		val_centroid: vcent
		true_pos:     p_new
		frame_pos:    p_new
		birth_pos:    min_pos
		last_pos:     max_pos
		topic_id:     best_topic
	}
	h.bridge.clear()
	h.gist << well
	for h.gist.len > cfg.gist_cap && h.gist.len >= 2 {
		mut best_i := 0
		mut best_j := 1
		mut best_cost := math.inf(1)
		for i in 0 .. h.gist.len {
			for j in i + 1 .. h.gist.len {
				c := sgf_merge_cost(&h.gist[i], &h.gist[j], cfg)
				if c < best_cost {
					best_cost = c
					best_i = i
					best_j = j
				}
			}
		}
		merged := sgf_merge_wells(&h.gist[best_i], &h.gist[best_j], cfg)
		h.gist[best_i] = merged
		h.gist.delete(best_j)
	}
}

pub fn sgf_merge_cost(a &SgfWell, b &SgfWell, cfg &SgfConfig) f64 {
	dist := key_centroid_distance(a.key_centroid, b.key_centroid)
	min_mass := math.min(math.max(1.0, a.mass), math.max(1.0, b.mass))
	heavy_pen := 1.0 + cfg.heavy_mass_alpha * math.log1p(min_mass)
	active_pen := 1.0 + cfg.active_protect_beta * math.max(a.read_ema, b.read_ema)
	cross_pen := if a.topic_id >= 0 && b.topic_id >= 0 && a.topic_id != b.topic_id {
		cfg.cross_topic_penalty
	} else {
		1.0
	}
	return dist * heavy_pen * active_pen * cross_pen
}

pub fn sgf_merge_wells(a &SgfWell, b &SgfWell, cfg &SgfConfig) SgfWell {
	ma := if a.mass > 0.0 { a.mass } else { 1.0 }
	mb := if b.mass > 0.0 { b.mass } else { 1.0 }
	m_total := ma + mb
	wa := ma / m_total
	wb := mb / m_total

	// Sharpness preservation when merging an old heavy well with a young sharp well
	mut key_wa := wa
	mut key_wb := wb
	mass_ratio_ab := ma / mb
	mass_ratio_ba := mb / ma
	if mass_ratio_ab >= cfg.sharpness_mass_ratio && (b.true_pos - a.true_pos) >= cfg.sharpness_age_gap {
		boost := math.max(wb, cfg.sharpness_blend)
		key_wb = boost
		key_wa = 1.0 - boost
	} else if mass_ratio_ba >= cfg.sharpness_mass_ratio && (a.true_pos - b.true_pos) >= cfg.sharpness_age_gap {
		boost := math.max(wa, cfg.sharpness_blend)
		key_wa = boost
		key_wb = 1.0 - boost
	}

	p_new := wa * a.true_pos + wb * b.true_pos

	// Unrotate post-RoPE key centroids to position 0 before blending, then re-rotate to p_new
	ka_unrot := rope_rotate_half_cfg(a.key_centroid, a.true_pos, cfg, true)
	kb_unrot := rope_rotate_half_cfg(b.key_centroid, b.true_pos, cfg, true)
	klen := if ka_unrot.len > kb_unrot.len {
		ka_unrot.len
	} else {
		kb_unrot.len
	}
	mut k_unrot := []f32{len: klen}
	for i in 0 .. klen {
		va := if i < ka_unrot.len { f64(ka_unrot[i]) } else { 0.0 }
		vb := if i < kb_unrot.len { f64(kb_unrot[i]) } else { 0.0 }
		k_unrot[i] = f32(key_wa * va + key_wb * vb)
	}
	k_new := rope_rotate_half_cfg(k_unrot, p_new, cfg, false)

	vlen := if a.val_centroid.len > b.val_centroid.len {
		a.val_centroid.len
	} else {
		b.val_centroid.len
	}
	mut v_new := []f32{len: vlen}
	for i in 0 .. vlen {
		va := if i < a.val_centroid.len { f64(a.val_centroid[i]) } else { 0.0 }
		vb := if i < b.val_centroid.len { f64(b.val_centroid[i]) } else { 0.0 }
		v_new[i] = f32(wa * va + wb * vb)
	}

	topic := if ma >= mb { a.topic_id } else { b.topic_id }
	return SgfWell{
		mass:            m_total
		key_centroid:    k_new
		val_centroid:    v_new
		true_pos:        p_new
		frame_pos:       p_new
		birth_pos:       math.min(a.birth_pos, b.birth_pos)
		last_pos:        math.max(a.last_pos, b.last_pos)
		topic_id:        topic
		read_ema:        math.max(a.read_ema, b.read_ema)
		monopoly_streak: 0
	}
}

pub fn (h &SgfHeadField) logit_bias_for_well(idx int) f32 {
	if idx < 0 || idx >= h.gist.len {
		return 0.0
	}
	m := h.gist[idx].mass
	if m <= 1.0 {
		return 0.0
	}
	b := math.log(m)
	return if b > 0.0 { f32(b) } else { f32(0.0) }
}

pub fn (mut h SgfHeadField) record_attention_feedback(well_weights []f32, cfg &SgfConfig) []SgfOrbitalRecord {
	mut offloaded := []SgfOrbitalRecord{}
	if h.gist.len == 0 || well_weights.len == 0 {
		return offloaded
	}
	n := if well_weights.len < h.gist.len { well_weights.len } else { h.gist.len }
	mut total_w := f32(0.0)
	for i in 0 .. n {
		if well_weights[i] > 0.0 {
			total_w += well_weights[i]
		}
	}
	decay := cfg.read_ema_decay
	mut release_indices := []int{}
	for i in 0 .. n {
		w := if well_weights[i] > 0.0 { well_weights[i] } else { f32(0.0) }
		share := if total_w > 0.0 { w / total_w } else { f32(0.0) }
		h.gist[i].read_ema = (1.0 - decay) * h.gist[i].read_ema + decay * f64(share)
		if share > cfg.monopoly_share_limit {
			h.gist[i].monopoly_streak += 1
			if h.gist[i].monopoly_streak >= cfg.monopoly_steps {
				release_indices << i
			}
		} else {
			h.gist[i].monopoly_streak = 0
		}
	}
	// Preserve mass by offloading monopolizing wells as orbital records before removing from gist
	for idx in release_indices {
		w := h.gist[idx]
		offloaded << SgfOrbitalRecord{
			mass:         w.mass
			key_centroid: w.key_centroid
			val_centroid: w.val_centroid
			true_pos:     w.true_pos
			birth_pos:    w.birth_pos
			last_pos:     w.last_pos
			topic_id:     w.topic_id
			read_ema:     w.read_ema
		}
	}
	for idx := release_indices.len - 1; idx >= 0; idx-- {
		h.gist.delete(release_indices[idx])
	}
	return offloaded
}

pub fn sgf_reduce_gqa_scores(q_head_scores []f64, num_kv_heads int, num_kv_groups int) []f64 {
	if num_kv_heads <= 0 || num_kv_groups <= 0 || q_head_scores.len == 0 {
		return []f64{}
	}
	mut out := []f64{len: num_kv_heads}
	for kvh in 0 .. num_kv_heads {
		base := kvh * num_kv_groups
		mut sum := 0.0
		mut cnt := 0
		for g in 0 .. num_kv_groups {
			idx := base + g
			if idx < q_head_scores.len {
				sum += q_head_scores[idx]
				cnt += 1
			}
		}
		out[kvh] = if cnt > 0 { sum / f64(cnt) } else { 0.0 }
	}
	return out
}

pub fn sgf_layer_budget(layer_idx int, num_attn_layers int, base_gist_cap int, base_window_len int) (int, int) {
	if num_attn_layers <= 1 {
		g := if base_gist_cap > 1 { base_gist_cap } else { 1 }
		w := if base_window_len > 1 { base_window_len } else { 1 }
		return g, w
	}
	frac := clamp_f64(f64(layer_idx) / f64(num_attn_layers - 1), 0.0, 1.0)
	// PyramidKV/FastKV linear taper: 1.5x at layer 0 down to 0.5x at final layer
	scale := 1.5 - frac
	g := int(math.max(1.0, math.round(f64(base_gist_cap) * scale)))
	w := int(math.max(1.0, math.round(f64(base_window_len) * scale)))
	if layer_idx >= 0 && num_attn_layers <= 1024 && layer_idx < num_attn_layers
		&& base_gist_cap >= 4 && base_gist_cap <= 4096 {
		min_bound := contracts.sgf_layer_budget_bounds(layer_idx, num_attn_layers, base_gist_cap)
		assert min_bound >= 4 && min_bound <= base_gist_cap
	}
	return g, w
}

pub fn (mut h SgfHeadField) apply_frame_rerotation() int {
	if !h.cfg.is_full_attention_layer {
		return 0
	}
	mut rotated := 0
	for i in 0 .. h.anchor.len {
		delta := h.anchor[i].frame_pos - h.anchor[i].true_pos
		if math.abs(delta) > 1e-9 && h.anchor[i].key.len > 0 {
			h.anchor[i].key = rope_rotate_half_cfg(h.anchor[i].key, delta, &h.cfg, false)
			rotated += 1
		}
	}
	for i in 0 .. h.gist.len {
		delta := h.gist[i].frame_pos - h.gist[i].true_pos
		if math.abs(delta) > 1e-9 && h.gist[i].key_centroid.len > 0 {
			h.gist[i].key_centroid = rope_rotate_half_cfg(h.gist[i].key_centroid, delta,
				&h.cfg, false)
			rotated += 1
		}
	}
	for i in 0 .. h.recalled.len {
		delta := h.recalled[i].frame_pos - h.recalled[i].true_pos
		if math.abs(delta) > 1e-9 && h.recalled[i].key.len > 0 {
			h.recalled[i].key = rope_rotate_half_cfg(h.recalled[i].key, delta, &h.cfg, false)
			rotated += 1
		}
	}
	for i in 0 .. h.bridge.len {
		delta := h.bridge[i].frame_pos - h.bridge[i].true_pos
		if math.abs(delta) > 1e-9 && h.bridge[i].key.len > 0 {
			h.bridge[i].key = rope_rotate_half_cfg(h.bridge[i].key, delta, &h.cfg, false)
			rotated += 1
		}
	}
	for i in 0 .. h.window.len {
		delta := h.window[i].frame_pos - h.window[i].true_pos
		if math.abs(delta) > 1e-9 && h.window[i].key.len > 0 {
			h.window[i].key = rope_rotate_half_cfg(h.window[i].key, delta, &h.cfg, false)
			rotated += 1
		}
	}
	return rotated
}

pub fn (h &SgfHeadField) active_query_pos() f32 {
	if h.window.len > 0 {
		return f32(h.window[h.window.len - 1].frame_pos + 1.0)
	}
	if h.bridge.len > 0 {
		return f32(h.bridge[h.bridge.len - 1].frame_pos + 1.0)
	}
	if h.recalled.len > 0 {
		return f32(h.recalled[h.recalled.len - 1].frame_pos + 1.0)
	}
	if h.gist.len > 0 {
		return f32(h.gist[h.gist.len - 1].frame_pos + 1.0)
	}
	if h.anchor.len > 0 {
		return f32(h.anchor[h.anchor.len - 1].frame_pos + 1.0)
	}
	return f32(0.0)
}

pub fn (mut h SgfHeadField) compute_frame_positions(cfg SgfConfig) {
	span := cfg.gist_cap + cfg.recalled_cap + cfg.bridge_len + cfg.window_len
	if h.total_tokens <= i64(cfg.anchor_len + span) {
		for i in 0 .. h.anchor.len {
			h.anchor[i].frame_pos = h.anchor[i].true_pos
		}
		for i in 0 .. h.gist.len {
			h.gist[i].frame_pos = h.gist[i].true_pos
		}
		for i in 0 .. h.recalled.len {
			h.recalled[i].frame_pos = h.recalled[i].true_pos
		}
		for i in 0 .. h.bridge.len {
			h.bridge[i].frame_pos = h.bridge[i].true_pos
		}
		for i in 0 .. h.window.len {
			h.window[i].frame_pos = h.window[i].true_pos
		}
		return
	}

	// Anchor sits at [0, A)
	for i in 0 .. h.anchor.len {
		h.anchor[i].frame_pos = f64(i)
	}

	g_far := f64(cfg.anchor_len)
	g_near := g_far + f64(math.max(1, cfg.gist_cap - 1)) * cfg.min_gap

	// Gist wells in [g_far, g_near] via age map + exact two-step minimum-gap spacing
	if h.gist.len > 0 {
		h.gist.sort(a.true_pos < b.true_pos)
		n := h.gist.len
		l_cur := f64(h.total_tokens)
		mut ages := []f64{len: n}
		mut max_age := 1.0
		for i in 0 .. n {
			a := math.max(0.0, l_cur - h.gist[i].true_pos)
			ages[i] = a
			if a > max_age {
				max_age = a
			}
		}
		eff_gap := if n > 1 {
			math.min(cfg.min_gap, (g_near - g_far) / f64(n - 1))
		} else {
			cfg.min_gap
		}
		mut xs := []f64{len: n}
		gf_i := int(g_far)
		gn_i := int(g_near)
		for i in 0 .. n {
			u := ages[i] / max_age
			raw_x := g_near - u * (g_near - g_far)
			if gf_i >= 0 && gn_i >= gf_i && gn_i <= 1048576 {
				rx_i := int(raw_x)
				if rx_i >= 0 && rx_i <= 1048576 {
					slot_b := contracts.sgf_frame_slot_bound(gf_i, gn_i, rx_i)
					assert slot_b >= gf_i && slot_b <= gn_i
				}
			}
			// Step 1: rank clamp
			lo := g_far + f64(i) * eff_gap
			hi := g_near - f64(n - 1 - i) * eff_gap
			xs[i] = clamp_f64(raw_x, lo, hi)
		}
		// Step 2: single upward max pass
		for i in 1 .. n {
			if xs[i] < xs[i - 1] + eff_gap {
				xs[i] = xs[i - 1] + eff_gap
			}
		}
		for i in 0 .. n {
			h.gist[i].frame_pos = xs[i]
		}
	}

	// Recalled, bridge, window follow contiguously after g_near
	mut cursor := g_near + cfg.min_gap
	for i in 0 .. h.recalled.len {
		h.recalled[i].frame_pos = cursor
		cursor += 1.0
	}
	for i in 0 .. h.bridge.len {
		h.bridge[i].frame_pos = cursor
		cursor += 1.0
	}
	for i in 0 .. h.window.len {
		h.window[i].frame_pos = cursor
		cursor += 1.0
	}
}

pub fn new_sgf_orbital_controller(cfg SgfConfig, store &storage.NativeMemoryStore) &SgfOrbitalController {
	return &SgfOrbitalController{
		cfg:           cfg
		store:         store
		entity_latest: map[string]string{}
		entity_order:  []string{}
		doc_freq:      map[string]int{}
		doc_count:     0
	}
}

fn (mut c SgfOrbitalController) prune_entity_latest_if_full(incoming_key string) {
	if incoming_key in c.entity_latest || c.entity_latest.len < sgf_orbital_max_entity_entries {
		return
	}
	target := sgf_orbital_max_entity_entries * 3 / 4
	mut drop_n := 0
	for c.entity_latest.len > target && drop_n < c.entity_order.len {
		old_k := c.entity_order[drop_n]
		drop_n++
		c.entity_latest.delete(old_k)
	}
	if drop_n >= c.entity_order.len {
		c.entity_order.clear()
	} else if drop_n > 0 {
		c.entity_order = c.entity_order[drop_n..].clone()
	}
	if c.entity_latest.len >= sgf_orbital_max_entity_entries {
		keys := c.entity_latest.keys()
		for k in keys {
			if c.entity_latest.len <= target {
				break
			}
			c.entity_latest.delete(k)
		}
	}
}

fn sgf_is_stopword(tok string) bool {
	return match tok {
		'a', 'an', 'the', 'and', 'or', 'but', 'if', 'then', 'else', 'of', 'to', 'in', 'on', 'at',
		'by', 'for', 'with', 'as', 'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being', 'it',
		'its', 'this', 'that', 'these', 'those', 'do', 'does', 'did', 'has', 'have', 'had', 'not',
		'no', 'so', 'up', 'out' {
			true
		}
		else {
			false
		}
	}
}

fn (mut c SgfOrbitalController) prune_doc_freq_if_full(incoming_tok string) {
	if incoming_tok in c.doc_freq || c.doc_freq.len < sgf_orbital_max_doc_freq_entries {
		return
	}
	target := sgf_orbital_max_doc_freq_entries * 3 / 4
	keys := c.doc_freq.keys()
	for k in keys {
		if c.doc_freq.len <= target {
			break
		}
		if (c.doc_freq[k] or { 0 }) <= 1 {
			c.doc_freq.delete(k)
		}
	}
	if c.doc_freq.len >= sgf_orbital_max_doc_freq_entries {
		rem := c.doc_freq.keys()
		for k in rem {
			if c.doc_freq.len <= target {
				break
			}
			c.doc_freq.delete(k)
		}
	}
}

pub fn split_statement_units(text string) []string {
	trimmed := text.trim_space()
	if trimmed.len == 0 {
		return []string{}
	}
	mut units := []string{}
	mut cur := strings.new_builder(64)
	for i in 0 .. trimmed.len {
		ch := trimmed[i]
		if ch == `\n` || ch == `;` {
			s := cur.str().trim_space()
			if s.len > 0 {
				units << s
			}
			cur = strings.new_builder(64)
			continue
		}
		cur.write_u8(ch)
		if ch == `.` || ch == `!` || ch == `?` {
			next_is_sep := (i + 1 == trimmed.len) || trimmed[i + 1] == ` ` || trimmed[i + 1] == `\n`
				|| trimmed[i + 1] == `\t`
			if next_is_sep {
				s := cur.str().trim_space()
				if s.len > 0 {
					units << s
				}
				cur = strings.new_builder(64)
			}
		}
	}
	tail := cur.str().trim_space()
	if tail.len > 0 {
		units << tail
	}
	return units
}

pub fn (mut c SgfOrbitalController) write_turn(conv_id string, turn_idx int, turn_text string, preceding_span string, true_pos i64, unit_surprisals []f64, told_day string) []string {
	units := split_statement_units(turn_text)
	mut stored_keys := []string{}
	for idx, unit in units {
		surp := if idx < unit_surprisals.len {
			unit_surprisals[idx]
		} else {
			c.cfg.surprisal_threshold
		}
		if surp < c.cfg.surprisal_threshold {
			continue
		}
		entity := extract_entity_key(unit)
		key := 'sgf_${sanitize_key_part(conv_id)}_t${turn_idx}_u${idx}'
		mut links := ''
		if entity != '' {
			ent_map_key := '${conv_id}:${entity}'
			if ent_map_key in c.entity_latest {
				prev_key := c.entity_latest[ent_map_key]
				links = prev_key
				if mut prev_rec := c.store.retrieve(prev_key) {
					prev_rec.metadata['retired'] = 'true'
					prev_rec.metadata['superseded_by'] = key
					c.store.store(prev_rec) or {
						eprintln('[sgf_orbital] WARN: failed to persist retired record ${prev_key}: ${err}')
					}
				}
			}
			c.prune_entity_latest_if_full(ent_map_key)
			if ent_map_key !in c.entity_latest {
				c.entity_order << ent_map_key
			}
			c.entity_latest[ent_map_key] = key
		}
		mut meta := map[string]string{}
		meta['turn_idx'] = '${turn_idx}'
		meta['true_pos'] = '${true_pos + i64(idx)}'
		meta['told_day'] = told_day
		meta['preceding_span'] = preceding_span
		meta['surprisal'] = '${surp:.4f}'
		meta['retired'] = 'false'
		if entity != '' {
			meta['entity'] = entity
		}
		if links != '' {
			meta['links'] = links
		}
		rec := storage.MemoryRecord{
			storage_key:     key
			content:         unit
			title:           if entity != '' { entity } else { 'turn_${turn_idx}_unit_${idx}' }
			tags:            if entity != '' { ['sgf_orbital', entity] } else { ['sgf_orbital'] }
			conversation_id: conv_id
			record_type:     'sgf_orbital'
			role:            'user'
			metadata:        meta
		}
		if saved_key := c.store.store(rec) {
			stored_keys << saved_key
			c.doc_count += 1
			mut seen_tok := map[string]bool{}
			for tok in tokenize_simple(unit) {
				if sgf_is_stopword(tok) {
					continue
				}
				if tok !in seen_tok {
					seen_tok[tok] = true
					c.prune_doc_freq_if_full(tok)
					c.doc_freq[tok] = c.doc_freq[tok] + 1
				}
			}
		}
	}
	return stored_keys
}

pub fn (mut c SgfOrbitalController) recall_for_prompt(conv_id string, prompt string, window_start_pos i64, is_followup bool, attn_scores map[string]f64) []OrbitalRecallCandidate {
	if is_followup && !has_reminder_cue(prompt) {
		return []OrbitalRecallCandidate{}
	}
	limit := if c.cfg.recalled_cap > 0 { c.cfg.recalled_cap * 3 } else { 24 }
	hits := c.store.search(prompt, storage.MemoryFilter{
		conversation_id: conv_id
		record_type:     'sgf_orbital'
	}, limit)
	if hits.len == 0 {
		return []OrbitalRecallCandidate{}
	}

	mut seen := map[string]bool{}
	mut pool := []storage.MemoryRecord{}
	mut via_hop_map := map[string]bool{}
	for rec in hits {
		tpos := rec.metadata['true_pos'].i64()
		if tpos >= window_start_pos {
			continue
		}
		if rec.storage_key !in seen {
			seen[rec.storage_key] = true
			pool << rec
		}
		// 1-hop expansion of linked / retired copies
		for link_field in ['links', 'superseded_by'] {
			raw_links := rec.metadata[link_field]
			if raw_links == '' {
				continue
			}
			for lk in raw_links.split(',') {
				lk_trim := lk.trim_space()
				if lk_trim == '' || lk_trim in seen {
					continue
				}
				if linked := c.store.retrieve(lk_trim) {
					ltpos := linked.metadata['true_pos'].i64()
					if ltpos < window_start_pos {
						seen[lk_trim] = true
						via_hop_map[lk_trim] = true
						pool << linked
					}
				}
			}
		}
	}
	if pool.len == 0 {
		return []OrbitalRecallCandidate{}
	}

	q_tokens := tokenize_simple(prompt)
	q_entities := extract_code_entities(prompt)
	mut max_pos := i64(1)
	for rec in pool {
		tp := rec.metadata['true_pos'].i64()
		if tp > max_pos {
			max_pos = tp
		}
	}

	mut out := []OrbitalRecallCandidate{cap: pool.len}
	mut doc_ent_set := map[string]bool{}
	for rec in pool {
		idf_score := if c.doc_count > 0 {
			idf_lexical_score(q_tokens, rec.content, c.doc_freq, c.doc_count)
		} else {
			lexical_overlap_score(q_tokens, rec.content)
		}
		attn_score := attn_scores[rec.storage_key]
		tpos := rec.metadata['true_pos'].i64()
		recency := if max_pos > 0 { f64(tpos) / f64(max_pos) } else { 0.0 }
		mut entity_boost := 0.0
		if q_entities.len > 0 {
			doc_entities := extract_code_entities(rec.content)
			if doc_entities.len > 0 {
				doc_ent_set.clear()
				for de in doc_entities {
					doc_ent_set[de] = true
				}
				mut ent_hits := 0
				for qe in q_entities {
					if qe in doc_ent_set {
						ent_hits += 1
					}
				}
				entity_overlap_ratio := f64(ent_hits) / f64(q_entities.len)
				entity_boost = 0.25 * entity_overlap_ratio
			}
		}
		retired := rec.metadata['retired'] == 'true'
		retired_mult := if retired { 0.85 } else { 1.0 }
		total_score := (c.cfg.idf_weight * idf_score + c.cfg.attn_weight * attn_score +
			c.cfg.recency_weight * recency + entity_boost) * retired_mult
		out << OrbitalRecallCandidate{
			storage_key:    rec.storage_key
			content:        rec.content
			preceding_span: rec.metadata['preceding_span']
			told_day:       rec.metadata['told_day']
			true_pos:       tpos
			turn_idx:       rec.metadata['turn_idx'].int()
			score:          total_score
			retired:        retired
			via_hop:        via_hop_map[rec.storage_key]
		}
	}
	out.sort(a.score > b.score)
	if c.cfg.recalled_cap > 0 && out.len > c.cfg.recalled_cap {
		return out[..c.cfg.recalled_cap]
	}
	return out
}

pub fn (mut c SgfOrbitalController) run_turn_lifecycle(mut field SgfHeadField, conv_id string, _turn_idx int, system_prompt string, prompt string, is_followup bool, rehydrate RehydrateFn) int {
	field.recalled.clear()
	window_start_pos := if field.window.len > 0 {
		i64(field.window[0].true_pos)
	} else {
		math.max(i64(0), field.total_tokens - i64(field.cfg.window_len))
	}
	cands := c.recall_for_prompt(conv_id, prompt, window_start_pos, is_followup, map[string]f64{})
	mut rehydrated_count := 0
	for cand in cands {
		if field.recalled.len >= field.cfg.recalled_cap {
			break
		}
		toks := rehydrate(cand, system_prompt)
		for tok in toks {
			if field.recalled.len >= field.cfg.recalled_cap {
				break
			}
			field.recalled << tok
			rehydrated_count += 1
		}
	}
	return rehydrated_count
}

// validate_recalled_admission fails closed if recalled_count is negative or exceeds recalled_cap.
pub fn validate_recalled_admission(recalled_count int, recalled_cap int) ! {
	if recalled_cap < 0 || recalled_count < 0 {
		return error('sgf_orbital: invalid recalled bounds (count=${recalled_count}, cap=${recalled_cap})')
	}
	if recalled_count > recalled_cap {
		return error('sgf_orbital: recalled token count ${recalled_count} exceeds recalled_cap ${recalled_cap}')
	}
}

// run_bounded_rehydrate combines recall_for_prompt (lexical + entity + 1-hop + semantic attn_scores)
// with RehydrateFn strictly inside recalled_cap so GPU bounded-ring KV bytes remain O(1).
pub fn (mut c SgfOrbitalController) run_bounded_rehydrate(conv_id string, prompt string, system_prompt string, window_start_pos i64, is_followup bool, attn_scores map[string]f64, recalled_cap int, rehydrate RehydrateFn) ![]SgfExactToken {
	validate_recalled_admission(0, recalled_cap)!
	if recalled_cap == 0 {
		return []SgfExactToken{}
	}
	prev_cap := c.cfg.recalled_cap
	c.cfg.recalled_cap = recalled_cap
	defer {
		c.cfg.recalled_cap = prev_cap
	}
	cands := c.recall_for_prompt(conv_id, prompt, window_start_pos, is_followup, attn_scores)
	mut out := []SgfExactToken{cap: recalled_cap}
	for cand in cands {
		if out.len >= recalled_cap {
			break
		}
		toks := rehydrate(cand, system_prompt)
		for tok in toks {
			if out.len >= recalled_cap {
				break
			}
			out << tok
		}
	}
	validate_recalled_admission(out.len, recalled_cap)!
	return out
}

pub fn (mut cb SgfTopicCodebook) clamp_max_topics(max_topics int) int {
	eff_max := if max_topics > 0 { max_topics } else { 256 }
	if cb.centroids.len > eff_max {
		cb.centroids.trim(eff_max)
	}
	return eff_max
}

pub fn (mut cb SgfTopicCodebook) update_or_assign(vec []f32, max_topics int, sim_threshold f64) int {
	if vec.len == 0 {
		return -1
	}
	eff_max := cb.clamp_max_topics(max_topics)
	if cb.centroids.len == 0 {
		cb.centroids << vec.clone()
		return 0
	}
	mut best_id := 0
	mut best_sim := -2.0
	for i, cent in cb.centroids {
		sim := cosine_similarity(vec, cent)
		if sim > best_sim {
			best_sim = sim
			best_id = i
		}
	}
	if best_sim < sim_threshold && cb.centroids.len < eff_max {
		cb.centroids << vec.clone()
		return cb.centroids.len - 1
	}
	if best_id < 0 || best_id >= cb.centroids.len {
		return -1
	}
	// Online centroid EMA update
	n := if vec.len < cb.centroids[best_id].len { vec.len } else { cb.centroids[best_id].len }
	for i in 0 .. n {
		cb.centroids[best_id][i] = f32(0.8 * f64(cb.centroids[best_id][i]) + 0.2 * f64(vec[i]))
	}
	return best_id
}

// update_or_assign_topic updates or assigns a topic centroid on h.codebook and
// immediately remaps any dangling window, recalled, or gist topic_ids when shrinking
// max_topics trims centroids.
pub fn (mut h SgfHeadField) update_or_assign_topic(vec []f32, max_topics int, sim_threshold f64) int {
	prev_len := h.codebook.centroids.len
	topic := h.codebook.update_or_assign(vec, max_topics, sim_threshold)
	if h.codebook.centroids.len < prev_len {
		_ = h.remap_out_of_range_topics()
	}
	return topic
}

pub fn (mut h SgfHeadField) remap_out_of_range_topics() int {
	limit := h.codebook.centroids.len
	mut remapped := 0
	for i := 0; i < h.window.len; i++ {
		if h.window[i].topic_id >= limit {
			h.window[i].topic_id = if limit > 0 { assign_topic(h.codebook, h.window[i].key) } else { -1 }
			remapped++
		}
	}
	for i := 0; i < h.recalled.len; i++ {
		if h.recalled[i].topic_id >= limit {
			h.recalled[i].topic_id = if limit > 0 { assign_topic(h.codebook, h.recalled[i].key) } else { -1 }
			remapped++
		}
	}
	for i := 0; i < h.gist.len; i++ {
		if h.gist[i].topic_id >= limit {
			h.gist[i].topic_id = if limit > 0 { assign_topic(h.codebook, h.gist[i].key_centroid) } else { -1 }
			remapped++
		}
	}
	return remapped
}

fn cosine_similarity(a []f32, b []f32) f64 {
	n := if a.len < b.len { a.len } else { b.len }
	if n == 0 {
		return 0.0
	}
	mut dot := 0.0
	mut na := 0.0
	mut nb := 0.0
	for i in 0 .. n {
		va := f64(a[i])
		vb := f64(b[i])
		dot += va * vb
		na += va * va
		nb += vb * vb
	}
	denom := math.sqrt(na) * math.sqrt(nb)
	if denom <= 1e-12 {
		return 0.0
	}
	return dot / denom
}

fn assign_topic(cb SgfTopicCodebook, key []f32) int {
	if cb.centroids.len == 0 || key.len == 0 {
		return -1
	}
	mut best_id := 0
	mut best_dist := math.inf(1)
	for i, cent in cb.centroids {
		d := key_centroid_distance(key, cent)
		if d < best_dist {
			best_dist = d
			best_id = i
		}
	}
	return best_id
}

fn key_centroid_distance(a []f32, b []f32) f64 {
	n := if a.len > b.len { a.len } else { b.len }
	if n == 0 {
		return 0.0
	}
	mut sum_sq := 0.0
	for i in 0 .. n {
		va := if i < a.len { f64(a[i]) } else { 0.0 }
		vb := if i < b.len { f64(b[i]) } else { 0.0 }
		d := va - vb
		sum_sq += d * d
	}
	return math.sqrt(sum_sq)
}

fn clamp_f64(v f64, lo f64, hi f64) f64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

fn sanitize_key_part(s string) string {
	mut sb := strings.new_builder(s.len)
	for ch in s {
		if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-` {
			sb.write_u8(ch)
		} else {
			sb.write_u8(`_`)
		}
	}
	res := sb.str()
	return if res.len == 0 { 'default' } else { res }
}

fn extract_entity_key(unit string) string {
	low := unit.to_lower()
	for marker in [' is ', ' are ', ' was ', ' lives in ', ' works at ', ' uses ', ' = ', ': '] {
		idx := low.index(marker) or { continue }
		if idx > 0 {
			subj := low[..idx].trim_space()
			words := subj.split(' ')
			if words.len > 0 {
				return sanitize_key_part(words[words.len - 1])
			}
		}
	}
	return ''
}

fn has_reminder_cue(prompt string) bool {
	low := prompt.to_lower()
	for cue in ['remember', 'earlier', 'before', 'previously', 'last time', 'what did', 'remind',
		'forgot'] {
		if low.contains(cue) {
			return true
		}
	}
	return false
}

fn tokenize_simple(text string) []string {
	low := text.to_lower()
	mut toks := []string{}
	mut cur := strings.new_builder(16)
	for ch in low {
		if (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) {
			cur.write_u8(ch)
		} else if cur.len > 0 {
			toks << cur.str()
			cur = strings.new_builder(16)
		}
	}
	if cur.len > 0 {
		toks << cur.str()
	}
	return toks
}

pub fn idf_lexical_score(q_tokens []string, doc string, doc_freq map[string]int, doc_count int) f64 {
	if q_tokens.len == 0 {
		return 0.0
	}
	doc_toks := tokenize_simple(doc)
	mut doc_set := map[string]bool{}
	for dt in doc_toks {
		doc_set[dt] = true
	}
	n_docs := if doc_count > 0 { f64(doc_count) } else { 1.0 }
	mut matched_w := 0.0
	mut total_w := 0.0
	mut seen_q := map[string]bool{}
	for qt in q_tokens {
		if qt in seen_q || sgf_is_stopword(qt) {
			continue
		}
		seen_q[qt] = true
		df := doc_freq[qt]
		idf := math.log((n_docs + 1.0) / (f64(df) + 1.0)) + 1.0
		total_w += idf
		if qt in doc_set {
			matched_w += idf
		}
	}
	if total_w <= 0.0 {
		return 0.0
	}
	return matched_w / total_w
}

fn lexical_overlap_score(q_tokens []string, doc string) f64 {
	if q_tokens.len == 0 {
		return 0.0
	}
	doc_toks := tokenize_simple(doc)
	mut doc_set := map[string]bool{}
	for dt in doc_toks {
		doc_set[dt] = true
	}
	mut hits := 0
	for qt in q_tokens {
		if qt in doc_set {
			hits += 1
		}
	}
	return f64(hits) / f64(q_tokens.len)
}

pub fn extract_code_entities(text string) []string {
	if text.len == 0 {
		return []string{}
	}
	mut raw_toks := []string{}
	mut cur := strings.new_builder(32)
	for ch in text {
		is_tok_char := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`)
			|| (ch >= `0` && ch <= `9`) || ch == `_` || ch == `/` || ch == `.` || ch == `-`
		if is_tok_char {
			cur.write_u8(ch)
		} else if cur.len > 0 {
			raw_toks << cur.str()
			cur = strings.new_builder(32)
		}
	}
	if cur.len > 0 {
		raw_toks << cur.str()
	}

	code_exts := ['.v', '.cu', '.cuh', '.h', '.hpp', '.c', '.cc', '.cpp', '.py', '.rs', '.ts',
		'.tsx', '.js', '.jsx', '.go']
	mut entities := []string{}
	mut seen := map[string]bool{}
	for raw in raw_toks {
		tok := raw.trim('.-/')
		if tok.len < 2 || tok in seen {
			continue
		}
		mut has_alnum := false
		mut has_underscore := false
		mut has_slash := false
		mut has_upper_after_first := false
		mut has_lower_after_first := false
		for i, ch in tok {
			is_upper := ch >= `A` && ch <= `Z`
			is_lower := ch >= `a` && ch <= `z`
			is_digit := ch >= `0` && ch <= `9`
			if is_upper || is_lower || is_digit {
				has_alnum = true
			}
			if ch == `_` {
				has_underscore = true
			}
			if ch == `/` {
				has_slash = true
			}
			if i > 0 {
				if is_upper {
					has_upper_after_first = true
				}
				if is_lower {
					has_lower_after_first = true
				}
			}
		}
		if !has_alnum {
			continue
		}
		is_camel := has_upper_after_first && has_lower_after_first
		is_snake := has_underscore && has_alnum
		mut is_path := has_slash
		if !is_path && tok.contains('.') {
			low_tok := tok.to_lower()
			for ext in code_exts {
				if low_tok.ends_with(ext) && low_tok.len > ext.len {
					is_path = true
					break
				}
			}
		}
		if is_camel || is_snake || is_path {
			seen[tok] = true
			entities << tok
		}
	}
	return entities
}
