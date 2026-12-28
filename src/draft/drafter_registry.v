module draft

import cognition

// D6-07: Additional drafters & tree verification:
//   - DFly2 zero-KV Cross-QSA static-graph drafter
//   - DSpark chained Markov RNN
//   - DSpine code-bridge + best-first TreeGenerator wired into SmartTreeController
//   - LiLiCorr online logit-correlation calibrator
//   - EAGLE3 standalone head (d2t vocab mapper)
//   - External draft model / FlashCascade tier selector

pub enum DrafterKind {
	mtp
	dflash
	dfly2_cross_qsa
	dspark_markov_rnn
	dspine_code_bridge
	lilicorr
	eagle3_d2t
	external_cascade
	suffix_lookup
	ncm_concept
}

pub struct DrafterProfile {
pub:
	kind          DrafterKind
	name          string
	kv_bytes      u64
	static_graph  bool
	supports_tree bool
	max_width     int = 8
	cost_ms       f64 = 0.25
pub mut:
	enabled    bool = true
	accept_ema f64  = 0.65
}

pub const drafter_registry_max_profiles = 64

pub struct DrafterRegistry {
pub mut:
	max_profiles int = drafter_registry_max_profiles
	profiles     []DrafterProfile
}

pub fn new_drafter_registry() DrafterRegistry {
	return DrafterRegistry{
		max_profiles: drafter_registry_max_profiles
		profiles:     []DrafterProfile{cap: 8}
	}
}

pub fn (mut reg DrafterRegistry) register(p DrafterProfile) {
	for i := 0; i < reg.profiles.len; i++ {
		if reg.profiles[i].kind == p.kind {
			reg.profiles[i] = p
			return
		}
	}
	cap_p := if reg.max_profiles > 0 { reg.max_profiles } else { drafter_registry_max_profiles }
	if reg.profiles.len >= cap_p {
		drop := reg.profiles.len - cap_p + 1
		reg.profiles.delete_many(0, drop)
	}
	reg.profiles << p
}

// select_best picks the enabled drafter maximizing expected tokens per ms: (1 + accept_ema * max_width) / (base_decode_ms + cost_ms).
pub fn (reg &DrafterRegistry) select_best(base_decode_ms f64, require_tree bool) ?DrafterProfile {
	d := if base_decode_ms > 1e-4 { base_decode_ms } else { 10.0 }
	mut best_idx := -1
	mut best_tps := -1.0
	for i, p in reg.profiles {
		if !p.enabled {
			continue
		}
		if require_tree && !p.supports_tree {
			continue
		}
		w := if p.max_width > 0 { f64(p.max_width) } else { 1.0 }
		tps := (1.0 + p.accept_ema * w) / (d + p.cost_ms)
		if best_idx < 0 || tps > best_tps {
			best_idx = i
			best_tps = tps
		}
	}
	if best_idx < 0 {
		return none
	}
	return reg.profiles[best_idx]
}

// --- 1. DFly2 zero-KV Cross-QSA static-graph drafter ---

pub struct Dfly2CrossQsaConfig {
pub:
	tap_layers    []int
	graph_buckets []int = [2, 4, 8, 16]
	zero_kv       bool  = true
}

pub struct Dfly2GraphPlan {
pub:
	bucket_width int
	kv_bytes     u64 // invariant: always 0 for zero-KV Cross-QSA
	graph_key    u64
	tap_count    int
	valid        bool
}

pub fn dfly2_plan_step(cfg Dfly2CrossQsaConfig, requested_width int, batch_size int) Dfly2GraphPlan {
	if !cfg.zero_kv || requested_width <= 0 || batch_size <= 0 || cfg.graph_buckets.len == 0 {
		return Dfly2GraphPlan{
			valid: false
		}
	}
	mut bucket := cfg.graph_buckets[cfg.graph_buckets.len - 1]
	for b in cfg.graph_buckets {
		if b >= requested_width {
			bucket = b
			break
		}
	}
	// Deterministic 64-bit mixed static graph key combining bucket, batch_size, and exact tap layers.
	mut key := u64(0xcbf29ce484222325)
	prime := u64(0x100000001b3)
	key = (key ^ u64(bucket)) * prime
	key = (key ^ u64(batch_size)) * prime
	key = (key ^ u64(cfg.tap_layers.len)) * prime
	for tl in cfg.tap_layers {
		key = (key ^ u64(tl)) * prime
	}
	key ^= key >> 30
	key *= u64(0xbf58476d1ce4e5b9)
	key ^= key >> 27
	key *= u64(0x94d049bb133111eb)
	key ^= key >> 31
	if key == 0 {
		key = 1
	}
	return Dfly2GraphPlan{
		bucket_width: bucket
		kv_bytes:     0
		graph_key:    key
		tap_count:    cfg.tap_layers.len
		valid:        true
	}
}

// --- 2. DSpark chained Markov RNN drafter ---

pub struct DsparkTransition {
pub:
	next_token u32
	prob       f32
}

pub const dspark_default_max_entries = 16384

pub struct DsparkMarkovState {
pub:
	min_cum_conf f32 = 0.20
	max_steps    int = 8
	max_entries  int = dspark_default_max_entries
pub mut:
	transitions map[u32]DsparkTransition
	hidden_norm f32 = 1.0
mut:
	transition_order      []u32
	transition_order_head int
}

pub fn new_dspark_markov_state(max_steps int, min_cum_conf f32) DsparkMarkovState {
	return DsparkMarkovState{
		min_cum_conf: if min_cum_conf > 0.0 { min_cum_conf } else { f32(0.20) }
		max_steps:    if max_steps > 0 { max_steps } else { 8 }
		max_entries:  dspark_default_max_entries
		transitions:  map[u32]DsparkTransition{}
	}
}

pub fn (mut ds DsparkMarkovState) set_transition(from_tok u32, to_tok u32, prob f32) {
	p := if prob < 0.0 {
		f32(0.0)
	} else if prob > 1.0 {
		f32(1.0)
	} else {
		prob
	}
	if from_tok in ds.transitions {
		ds.transitions[from_tok] = DsparkTransition{
			next_token: to_tok
			prob:       p
		}
		return
	}
	cap_e := if ds.max_entries > 0 { ds.max_entries } else { dspark_default_max_entries }
	for ds.transitions.len >= cap_e && ds.transition_order_head < ds.transition_order.len {
		oldest := ds.transition_order[ds.transition_order_head]
		ds.transition_order_head++
		ds.transitions.delete(oldest)
	}
	for ds.transitions.len >= cap_e {
		mut evicted := false
		for k, _ in ds.transitions {
			ds.transitions.delete(k)
			evicted = true
			break
		}
		if !evicted {
			break
		}
	}
	if ds.transition_order_head >= 1024
		&& ds.transition_order_head * 2 >= ds.transition_order.len {
		ds.transition_order.delete_many(0, ds.transition_order_head)
		ds.transition_order_head = 0
	}
	ds.transitions[from_tok] = DsparkTransition{
		next_token: to_tok
		prob:       p
	}
	ds.transition_order << from_tok
}

// dspark_chain_step chains Markov transitions from `seed_tok`, decaying cumulative
// confidence `cum_conf *= p_t` and halting as soon as `cum_conf < min_cum_conf`.
pub fn (ds &DsparkMarkovState) chain_step(seed_tok u32, max_k int) ([]u32, []f32) {
	lim := if max_k > 0 && max_k < ds.max_steps { max_k } else { ds.max_steps }
	if lim <= 0 {
		return []u32{}, []f32{}
	}
	mut out_toks := []u32{cap: lim}
	mut out_confs := []f32{cap: lim}
	mut cur := seed_tok
	mut cum_conf := f32(1.0)
	for _ in 0 .. lim {
		tr := ds.transitions[cur] or { break }
		cum_conf *= tr.prob
		if cum_conf < ds.min_cum_conf {
			break
		}
		out_toks << tr.next_token
		out_confs << cum_conf
		cur = tr.next_token
	}
	return out_toks, out_confs
}

// --- 3. DSpine code-bridge + best-first TreeGenerator wired into SmartTreeController ---

pub struct TreeCandidateEdge {
pub:
	parent_idx     int
	token_id       u32
	cond_prob      f32
	is_code_bridge bool
}

pub struct DraftTreeNode {
pub:
	idx            int
	parent_idx     int
	depth          int
	token_id       u32
	cum_prob       f32
	marginal_gain  f32
	is_code_bridge bool
}

pub struct BestFirstTree {
pub:
	nodes     []DraftTreeNode
	max_depth int
}

// expand_best_first builds a bounded speculative verification tree using best-first
// expansion governed by SmartTreeController.marginal_gain() and DSpine code-bridge boost.
pub fn (c &SmartTreeController) expand_best_first(root_tok u32, edges []TreeCandidateEdge, batch_size int, max_nodes int, max_depth int, code_bridge_boost f32) BestFirstTree {
	m_nodes := if max_nodes > 1 { max_nodes } else { 1 }
	m_depth := if max_depth > 0 { max_depth } else { 4 }
	mut nodes := []DraftTreeNode{cap: m_nodes}
	nodes << DraftTreeNode{
		idx:           0
		parent_idx:    -1
		depth:         0
		token_id:      root_tok
		cum_prob:      1.0
		marginal_gain: 1.0
	}
	if !c.enabled || edges.len == 0 {
		return BestFirstTree{
			nodes:     nodes
			max_depth: 0
		}
	}
	mut used := []bool{len: edges.len, init: false}
	mut reached_depth := 0
	for nodes.len < m_nodes {
		mut best_edge := -1
		mut best_score := f32(-1e9)
		mut best_cum := f32(0.0)
		mut best_depth := 0
		for ei, e in edges {
			if used[ei] {
				continue
			}
			if e.parent_idx < 0 || e.parent_idx >= nodes.len {
				continue
			}
			pnode := nodes[e.parent_idx]
			nd := pnode.depth + 1
			if nd > m_depth {
				continue
			}
			cum := pnode.cum_prob * e.cond_prob
			eff_prob := if e.is_code_bridge {
				boosted := cum + code_bridge_boost
				if boosted > 1.0 { f32(1.0) } else { boosted }
			} else {
				cum
			}
			if !c.should_expand(nd, batch_size, eff_prob) {
				continue
			}
			gain := c.marginal_gain(nd, batch_size, eff_prob)
			if best_edge < 0 || gain > best_score {
				best_edge = ei
				best_score = gain
				best_cum = cum
				best_depth = nd
			}
		}
		if best_edge < 0 {
			break
		}
		used[best_edge] = true
		e := edges[best_edge]
		nodes << DraftTreeNode{
			idx:            nodes.len
			parent_idx:     e.parent_idx
			depth:          best_depth
			token_id:       e.token_id
			cum_prob:       best_cum
			marginal_gain:  best_score
			is_code_bridge: e.is_code_bridge
		}
		if best_depth > reached_depth {
			reached_depth = best_depth
		}
	}
	return BestFirstTree{
		nodes:     nodes
		max_depth: reached_depth
	}
}

pub struct TreeVerifyResult {
pub:
	accepted_tokens []u32
	accepted_nodes  []int
	bonus_token     u32
	accepted_len    int
}

// verify_draft_tree verifies a BestFirstTree against greedy target predictions indexed by
// node index (`target_next_at_node[node_idx]` is the target model's next-token prediction
// conditioned on the path ending at `node_idx`). Returns the longest accepted root-to-leaf
// path plus the target bonus token at the deepest accepted node.
pub fn verify_draft_tree(tree BestFirstTree, target_next_at_node []u32) TreeVerifyResult {
	if tree.nodes.len == 0 || target_next_at_node.len == 0 {
		return TreeVerifyResult{}
	}
	mut cur := 0
	mut acc_toks := []u32{cap: tree.max_depth}
	mut acc_nodes := []int{cap: tree.max_depth + 1}
	acc_nodes << 0
	for cur >= 0 && cur < target_next_at_node.len {
		want := target_next_at_node[cur]
		mut next_node := -1
		for n in tree.nodes {
			if n.parent_idx == cur && n.token_id == want {
				next_node = n.idx
				break
			}
		}
		if next_node < 0 {
			return TreeVerifyResult{
				accepted_tokens: acc_toks
				accepted_nodes:  acc_nodes
				bonus_token:     want
				accepted_len:    acc_toks.len
			}
		}
		acc_toks << want
		acc_nodes << next_node
		cur = next_node
	}
	return TreeVerifyResult{
		accepted_tokens: acc_toks
		accepted_nodes:  acc_nodes
		bonus_token:     u32(0)
		accepted_len:    acc_toks.len
	}
}

// --- 4. LiLiCorr online linear-logit correlation calibrator ---

pub struct LiliCorrCalibrator {
pub mut:
	slope     f64 = 0.5
	intercept f64 = 0.25
	lr        f64 = 0.08
	updates   u64
}

pub fn new_lilicorr_calibrator(lr f64) LiliCorrCalibrator {
	return LiliCorrCalibrator{
		lr: if lr > 0.0 && lr <= 1.0 { lr } else { 0.08 }
	}
}

pub fn (lc &LiliCorrCalibrator) predict_accept_prob(logit_margin f64) f64 {
	raw := lc.slope * logit_margin + lc.intercept
	if raw < 0.0 {
		return 0.0
	}
	if raw > 1.0 {
		return 1.0
	}
	return raw
}

pub fn (mut lc LiliCorrCalibrator) observe(logit_margin f64, accepted bool) {
	y := if accepted { 1.0 } else { 0.0 }
	pred := lc.predict_accept_prob(logit_margin)
	err := y - pred
	norm := 1.0 + logit_margin * logit_margin
	lc.slope += lc.lr * err * logit_margin / norm
	lc.intercept += lc.lr * err / norm
	if lc.slope < -4.0 {
		lc.slope = -4.0
	} else if lc.slope > 4.0 {
		lc.slope = 4.0
	}
	if lc.intercept < -2.0 {
		lc.intercept = -2.0
	} else if lc.intercept > 2.0 {
		lc.intercept = 2.0
	}
	lc.updates++
}

// --- 5. EAGLE3 standalone head d2t vocab mapper ---

pub struct Eagle3D2tMapper {
pub:
	target_vocab_size int
	d2t_offsets       []int
pub mut:
	t2d_map map[u32]int
}

pub fn new_eagle3_d2t_mapper(target_vocab_size int, d2t_offsets []int) Eagle3D2tMapper {
	mut inv := map[u32]int{}
	for d_id, off in d2t_offsets {
		t_id := d_id + off
		if t_id >= 0 && t_id < target_vocab_size {
			key := u32(t_id)
			// Preserve first draft_id deterministically rather than silently overwriting collisions.
			if key !in inv {
				inv[key] = d_id
			}
		}
	}
	return Eagle3D2tMapper{
		target_vocab_size: target_vocab_size
		d2t_offsets:       d2t_offsets.clone()
		t2d_map:           inv
	}
}

pub fn (m &Eagle3D2tMapper) draft_to_target(draft_id int) ?u32 {
	if draft_id < 0 || draft_id >= m.d2t_offsets.len {
		return none
	}
	t_id := draft_id + m.d2t_offsets[draft_id]
	if t_id < 0 || t_id >= m.target_vocab_size {
		return none
	}
	return u32(t_id)
}

pub fn (m &Eagle3D2tMapper) target_to_draft(target_id u32) int {
	return m.t2d_map[target_id] or { -1 }
}

// --- 6. External draft model / FlashCascade tier selector ---

pub struct ExternalCascadeTier {
pub:
	name        string
	draft_width int
	cost_ms     f64
	min_accept  f64
}

pub struct ExternalCascadeConfig {
pub:
	tiers []ExternalCascadeTier
}

// cascade_select_tier selects the highest-throughput tier whose `expected_accept` meets
// `min_accept` and whose total latency stays under `latency_budget_ms`.
pub fn cascade_select_tier(cfg ExternalCascadeConfig, expected_accept f64, base_verify_ms f64, latency_budget_ms f64) int {
	if cfg.tiers.len == 0 {
		return -1
	}
	mut best := -1
	mut best_tps := -1.0
	for i, t in cfg.tiers {
		if expected_accept < t.min_accept {
			continue
		}
		total_ms := base_verify_ms + t.cost_ms
		if latency_budget_ms > 0.0 && total_ms > latency_budget_ms {
			continue
		}
		tps := (1.0 + expected_accept * f64(t.draft_width)) / (if total_ms > 1e-6 {
			total_ms
		} else {
			1e-6
		})
		if best < 0 || tps > best_tps {
			best = i
			best_tps = tps
		}
	}
	return best
}

pub struct DrafterDispatchConfig {
pub:
	dfly2_cfg           Dfly2CrossQsaConfig
	requested_width     int
	batch_size          int
	markov_max_steps    int
	markov_min_conf     f32
	markov_from_tok     u32
	markov_to_tok       u32
	markov_prob         f32
	tree_root_tok       u32
	tree_edges          []TreeCandidateEdge
	tree_max_nodes      int
	tree_max_depth      int
	code_bridge_boost   f32
	target_next_at_node []u32
	lilicorr_lr         f64
	lilicorr_margin     f64
	eagle3_target_vocab int
	eagle3_d2t_offsets  []int
	eagle3_draft_id     int
	eagle3_target_id    u32
	eagle3_tap_layers   [3]int
	eagle3_hidden_low   []f32
	eagle3_hidden_mid   []f32
	eagle3_hidden_high  []f32
	cascade_cfg         ExternalCascadeConfig
	expected_accept     f64
	base_verify_ms      f64
	latency_budget_ms   f64
}

pub struct DrafterDispatchResult {
pub:
	selected_profile    ?DrafterProfile
	dfly2_plan          Dfly2GraphPlan
	markov_tokens       []u32
	markov_confs        []f32
	tree                BestFirstTree
	tree_verify         TreeVerifyResult
	lilicorr_prob       f64
	mapped_target_id    ?u32
	mapped_draft_id     int
	eagle3_fused_hidden []f32
	cascade_tier        int
}

// dispatch_registered_drafter selects the best enabled profile from the registry and
// dispatches only the configured drafter planner, tree verifier, calibrator, vocab mapper,
// or cascade tier requested in cfg.
pub fn (reg &DrafterRegistry) dispatch_registered_drafter(tree_ctrl &SmartTreeController, base_decode_ms f64, require_tree bool, cfg &DrafterDispatchConfig) DrafterDispatchResult {
	sel := reg.select_best(base_decode_ms, require_tree)
	dfly2_plan := if cfg.requested_width > 0 {
		dfly2_plan_step(cfg.dfly2_cfg, cfg.requested_width, cfg.batch_size)
	} else {
		Dfly2GraphPlan{}
	}
	mut mtoks := []u32{}
	mut mconfs := []f32{}
	if cfg.markov_max_steps > 0 && cfg.markov_prob > f32(0.0) {
		mut ms := new_dspark_markov_state(cfg.markov_max_steps, cfg.markov_min_conf)
		ms.set_transition(cfg.markov_from_tok, cfg.markov_to_tok, cfg.markov_prob)
		mtoks, mconfs = ms.chain_step(cfg.markov_from_tok, cfg.markov_max_steps)
	}
	mut tree := BestFirstTree{}
	mut tver := TreeVerifyResult{}
	if cfg.tree_edges.len > 0 && cfg.tree_max_nodes > 0 {
		tree = tree_ctrl.expand_best_first(cfg.tree_root_tok, cfg.tree_edges, cfg.batch_size,
			cfg.tree_max_nodes, cfg.tree_max_depth, cfg.code_bridge_boost)
		tver = verify_draft_tree(tree, cfg.target_next_at_node)
	}
	lc_prob := if cfg.lilicorr_lr > 0.0 || cfg.lilicorr_margin != 0.0 {
		mut lc := new_lilicorr_calibrator(cfg.lilicorr_lr)
		pred := lc.predict_accept_prob(cfg.lilicorr_margin)
		if cfg.expected_accept > 0.0 {
			lc.observe(cfg.lilicorr_margin, cfg.expected_accept >= 0.5)
		}
		pred
	} else {
		0.0
	}
	mut mapped_t := ?u32(none)
	mut mapped_d := -1
	if cfg.eagle3_d2t_offsets.len > 0 {
		mapper := new_eagle3_d2t_mapper(cfg.eagle3_target_vocab, cfg.eagle3_d2t_offsets)
		mapped_t = mapper.draft_to_target(cfg.eagle3_draft_id)
		mapped_d = mapper.target_to_draft(cfg.eagle3_target_id)
	}
	mut eagle3_fused := []f32{}
	if cfg.eagle3_hidden_low.len > 0 && cfg.eagle3_hidden_mid.len > 0
		&& cfg.eagle3_hidden_high.len > 0 {
		mix := cognition.new_eagle3_feature_mix(cfg.eagle3_tap_layers[0], cfg.eagle3_tap_layers[1],
			cfg.eagle3_tap_layers[2])
		eagle3_fused = mix.fuse_hidden_f32(cfg.eagle3_hidden_low, cfg.eagle3_hidden_mid,
			cfg.eagle3_hidden_high)
	}
	tier := if cfg.cascade_cfg.tiers.len > 0 {
		cascade_select_tier(cfg.cascade_cfg, cfg.expected_accept, cfg.base_verify_ms,
			cfg.latency_budget_ms)
	} else {
		-1
	}
	return DrafterDispatchResult{
		selected_profile:    sel
		dfly2_plan:          dfly2_plan
		markov_tokens:       mtoks
		markov_confs:        mconfs
		tree:                tree
		tree_verify:         tver
		lilicorr_prob:       lc_prob
		mapped_target_id:    mapped_t
		mapped_draft_id:     mapped_d
		eagle3_fused_hidden: eagle3_fused
		cascade_tier:        tier
	}
}
