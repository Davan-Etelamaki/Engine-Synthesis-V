module cognition

import math

// ============================================================================
// 1. Fail-Closed Margin-vs-Error Qualification Gate
// ============================================================================

pub const margin_gate_default_max_error = f64(0.1)
pub const margin_gate_default_min_delta = f64(0.05)

// MarginGateReason classifies the outcome of a margin-vs-error qualification check.
pub enum MarginGateReason {
	passed
	non_finite_input
	invalid_config
	error_exceeds_limit
	margin_below_bound
	insufficient_candidates
}

// MarginGateConfig configures the fail-closed qualification gate thresholds.
pub struct MarginGateConfig {
pub:
	max_error f64 = margin_gate_default_max_error
	min_delta f64 = margin_gate_default_min_delta
}

// MarginGateVerdict records the certified margin decision and rejection cause.
pub struct MarginGateVerdict {
pub:
	passed          bool
	winner_idx      int
	runner_up_idx   int
	margin          f64
	required_margin f64
	approx_error    f64
	reason          MarginGateReason
}

// default_margin_gate_config returns the standard fail-closed qualification thresholds.
pub fn default_margin_gate_config() MarginGateConfig {
	return MarginGateConfig{
		max_error: margin_gate_default_max_error
		min_delta: margin_gate_default_min_delta
	}
}

fn mqt_is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn mqt_stable_softplus(x f64) f64 {
	if x > 20.0 {
		return x
	}
	if x < -20.0 {
		return math.exp(x)
	}
	return math.log1p(math.exp(x))
}

// qualify_binary_margin evaluates the fail-closed margin bound |score_a - score_b| > 2*e + delta
// for a binary candidate pair, rejecting non-finite inputs, invalid bounds, or insufficient margin.
pub fn qualify_binary_margin(score_a f64, score_b f64, approx_error f64, cfg MarginGateConfig) MarginGateVerdict {
	return qualify_scores_margin([score_a, score_b], approx_error, cfg)
}

// qualify_scores_margin evaluates the fail-closed margin bound (s_(1) - s_(2)) > 2*e + delta
// across a candidate score vector. Ties break deterministically by lowest index.
pub fn qualify_scores_margin(scores []f64, approx_error f64, cfg MarginGateConfig) MarginGateVerdict {
	if !mqt_is_finite_f64(cfg.max_error) || !mqt_is_finite_f64(cfg.min_delta) || cfg.max_error < 0.0
		|| cfg.min_delta < 0.0 {
		return MarginGateVerdict{
			passed:          false
			winner_idx:      -1
			runner_up_idx:   -1
			margin:          0.0
			required_margin: 0.0
			approx_error:    approx_error
			reason:          .invalid_config
		}
	}
	if scores.len < 2 {
		return MarginGateVerdict{
			passed:          false
			winner_idx:      -1
			runner_up_idx:   -1
			margin:          0.0
			required_margin: 2.0 * approx_error + cfg.min_delta
			approx_error:    approx_error
			reason:          .insufficient_candidates
		}
	}
	if !mqt_is_finite_f64(approx_error) || approx_error < 0.0 {
		return MarginGateVerdict{
			passed:          false
			winner_idx:      -1
			runner_up_idx:   -1
			margin:          0.0
			required_margin: 0.0
			approx_error:    approx_error
			reason:          .non_finite_input
		}
	}
	for s in scores {
		if !mqt_is_finite_f64(s) {
			return MarginGateVerdict{
				passed:          false
				winner_idx:      -1
				runner_up_idx:   -1
				margin:          0.0
				required_margin: 2.0 * approx_error + cfg.min_delta
				approx_error:    approx_error
				reason:          .non_finite_input
			}
		}
	}

	mut best_idx := 0
	mut best_val := scores[0]
	mut second_idx := 1
	mut second_val := scores[1]
	if second_val > best_val {
		best_idx = 1
		best_val = scores[1]
		second_idx = 0
		second_val = scores[0]
	}
	for i := 2; i < scores.len; i++ {
		v := scores[i]
		if v > best_val {
			second_idx = best_idx
			second_val = best_val
			best_idx = i
			best_val = v
		} else if v > second_val {
			second_idx = i
			second_val = v
		}
	}

	margin := best_val - second_val
	req_margin := 2.0 * approx_error + cfg.min_delta
	if approx_error > cfg.max_error {
		return MarginGateVerdict{
			passed:          false
			winner_idx:      -1
			runner_up_idx:   second_idx
			margin:          margin
			required_margin: req_margin
			approx_error:    approx_error
			reason:          .error_exceeds_limit
		}
	}
	if margin <= req_margin {
		return MarginGateVerdict{
			passed:          false
			winner_idx:      -1
			runner_up_idx:   second_idx
			margin:          margin
			required_margin: req_margin
			approx_error:    approx_error
			reason:          .margin_below_bound
		}
	}
	return MarginGateVerdict{
		passed:          true
		winner_idx:      best_idx
		runner_up_idx:   second_idx
		margin:          margin
		required_margin: req_margin
		approx_error:    approx_error
		reason:          .passed
	}
}

// finalize_margin_decision returns the certified winner index when the gate passed,
// or fails closed to exact_winner_idx otherwise.
pub fn finalize_margin_decision(verdict MarginGateVerdict, exact_winner_idx int) int {
	if verdict.passed && verdict.winner_idx >= 0 {
		return verdict.winner_idx
	}
	return exact_winner_idx
}

// ============================================================================
// 2. Pre-Expansion Budget-Checked Typed Local Personalized PageRank (PPR)
// ============================================================================

pub const ppr_default_alpha = f64(0.15)
pub const ppr_default_epsilon = f64(1e-5)

// TypedEdgeKind classifies heterogeneous graph edge relations for local PPR.
pub enum TypedEdgeKind {
	explicit_reference
	adjacency
	containment
	geometric_neighbor
}

// TypedGraphEdge represents a directed typed edge to target node.
pub struct TypedGraphEdge {
pub:
	target int
	kind   TypedEdgeKind
}

// TypedPprConfig configures push-based typed local PPR parameters and hard budgets.
pub struct TypedPprConfig {
pub:
	alpha               f64 = ppr_default_alpha
	epsilon             f64 = ppr_default_epsilon
	max_node_expansions int = 256
	max_edge_visits     int = 4096
}

// PprStopReason records why local PPR expansion terminated.
pub enum PprStopReason {
	converged
	node_budget_exhausted
	edge_budget_exhausted
	invalid_input
}

// PprRankedNode pairs a node identifier with its accumulated PPR score.
pub struct PprRankedNode {
pub:
	node_id int
	score   f64
}

// TypedPprResult holds the full probability-conserving state of a local PPR run.
pub struct TypedPprResult {
pub:
	scores              map[int]f64
	residuals           map[int]f64
	total_score_mass    f64
	total_residual_mass f64
	nodes_expanded      int
	edges_visited       int
	stop_reason         PprStopReason
}

// typed_edge_weight returns the canonical relative transition weight for each edge kind.
pub fn typed_edge_weight(kind TypedEdgeKind) f64 {
	return match kind {
		.explicit_reference { 2.0 }
		.adjacency { 1.0 }
		.containment { 0.5 }
		.geometric_neighbor { 0.25 }
	}
}

// default_typed_ppr_config returns the standard local PPR configuration.
pub fn default_typed_ppr_config() TypedPprConfig {
	return TypedPprConfig{
		alpha:               ppr_default_alpha
		epsilon:             ppr_default_epsilon
		max_node_expansions: 256
		max_edge_visits:     4096
	}
}

// run_typed_local_ppr executes push-based typed local Personalized PageRank from seed_node.
// Before inspecting any outgoing edges of node u, it atomically verifies both node and edge
// budgets so transitions are never normalized against a truncated edge prefix.
pub fn run_typed_local_ppr(adj map[int][]TypedGraphEdge, seed_node int, cfg TypedPprConfig) !TypedPprResult {
	if !mqt_is_finite_f64(cfg.alpha) || cfg.alpha <= 0.0 || cfg.alpha >= 1.0 {
		return error('alpha must be finite and strictly in (0, 1)')
	}
	if !mqt_is_finite_f64(cfg.epsilon) || cfg.epsilon <= 0.0 {
		return error('epsilon must be finite and > 0')
	}
	if cfg.max_node_expansions < 0 || cfg.max_edge_visits < 0 {
		return error('expansion budgets must be non-negative')
	}

	mut scores := map[int]f64{}
	mut residuals := map[int]f64{}
	residuals[seed_node] = 1.0

	mut nodes_expanded := 0
	mut edges_visited := 0
	mut stop_reason := PprStopReason.converged

	for {
		// Deterministic selection: highest residual > epsilon, tie-breaking by lowest node ID.
		mut pick_found := false
		mut pick_node := 0
		mut pick_res := f64(0.0)
		for node_id, r_val in residuals {
			if r_val > cfg.epsilon {
				if !pick_found || r_val > pick_res || (r_val == pick_res && node_id < pick_node) {
					pick_found = true
					pick_node = node_id
					pick_res = r_val
				}
			}
		}
		if !pick_found {
			stop_reason = .converged
			break
		}

		edges := adj[pick_node]
		deg := edges.len

		// Pre-expansion atomic budget reservation: never partially expand a node.
		if nodes_expanded + 1 > cfg.max_node_expansions {
			stop_reason = .node_budget_exhausted
			break
		}
		if edges_visited + deg > cfg.max_edge_visits {
			stop_reason = .edge_budget_exhausted
			break
		}

		nodes_expanded++
		edges_visited += deg

		r_u := residuals[pick_node]
		residuals[pick_node] = 0.0

		if deg == 0 {
			// Dangling node absorbs all residual mass as a self-loop.
			scores[pick_node] = scores[pick_node] + r_u
			continue
		}

		scores[pick_node] = scores[pick_node] + cfg.alpha * r_u

		mut deg_by_kind := [4]int{}
		for e in edges {
			deg_by_kind[int(e.kind)]++
		}
		mut w_present := f64(0.0)
		if deg_by_kind[int(TypedEdgeKind.explicit_reference)] > 0 {
			w_present += typed_edge_weight(.explicit_reference)
		}
		if deg_by_kind[int(TypedEdgeKind.adjacency)] > 0 {
			w_present += typed_edge_weight(.adjacency)
		}
		if deg_by_kind[int(TypedEdgeKind.containment)] > 0 {
			w_present += typed_edge_weight(.containment)
		}
		if deg_by_kind[int(TypedEdgeKind.geometric_neighbor)] > 0 {
			w_present += typed_edge_weight(.geometric_neighbor)
		}

		push_mass := (1.0 - cfg.alpha) * r_u
		for e in edges {
			k_idx := int(e.kind)
			w_t := typed_edge_weight(e.kind)
			delta := push_mass * (w_t / (w_present * f64(deg_by_kind[k_idx])))
			residuals[e.target] = residuals[e.target] + delta
		}
	}

	mut total_score := f64(0.0)
	for _, s in scores {
		total_score += s
	}
	mut total_res := f64(0.0)
	for _, r in residuals {
		total_res += r
	}

	return TypedPprResult{
		scores:              scores
		residuals:           residuals
		total_score_mass:    total_score
		total_residual_mass: total_res
		nodes_expanded:      nodes_expanded
		edges_visited:       edges_visited
		stop_reason:         stop_reason
	}
}

// top_ppr_nodes returns up to top_k nodes ranked by descending PPR score (lowest node_id on ties).
pub fn top_ppr_nodes(res TypedPprResult, top_k int) []PprRankedNode {
	if top_k <= 0 {
		return []PprRankedNode{}
	}
	mut ranked := []PprRankedNode{cap: res.scores.len}
	for node_id, sc in res.scores {
		ranked << PprRankedNode{
			node_id: node_id
			score:   sc
		}
	}
	ranked.sort_with_compare(fn (a &PprRankedNode, b &PprRankedNode) int {
		if a.score > b.score {
			return -1
		}
		if a.score < b.score {
			return 1
		}
		if a.node_id < b.node_id {
			return -1
		}
		if a.node_id > b.node_id {
			return 1
		}
		return 0
	})
	if ranked.len > top_k {
		return ranked[..top_k].clone()
	}
	return ranked
}

// ============================================================================
// 3. GDN Decay Half-Life & Recurrent State Health Evaluator
// ============================================================================

// GdnHeadHealth classifies a linear-recurrence head's decay and state energy health.
pub enum GdnHeadHealth {
	healthy
	over_decayed
	unstable_retention
	state_saturated
	non_finite
}

// GdnDecayAuditConfig specifies health bounds for GDN decay and recurrent state RMS.
pub struct GdnDecayAuditConfig {
pub:
	min_lambda_healthy f64 = 0.05
	max_lambda_healthy f64 = 0.9999
	max_state_rms      f64 = 100.0
	min_abs_g          f64 = 1e-6
}

// GdnHeadDecayReport captures static or live decay, half-life, and state RMS health for a head.
pub struct GdnHeadDecayReport {
pub:
	layer_idx        int
	head_idx         int
	position_bucket  int
	g_mean           f64
	lambda_eff       f64
	half_life_tokens f64
	beta_open        f64
	state_rms        f64
	health           GdnHeadHealth
}

// default_gdn_decay_audit_config returns standard thresholds for GDN head health audits.
pub fn default_gdn_decay_audit_config() GdnDecayAuditConfig {
	return GdnDecayAuditConfig{}
}

// gdn_position_bucket maps a sequence token position into one of 6 log-spaced buckets:
// 0: [0..31], 1: [32..127], 2: [128..511], 3: [512..2047], 4: [2048..8191], 5: [8192+].
pub fn gdn_position_bucket(pos int) int {
	if pos < 32 {
		return 0
	}
	if pos < 128 {
		return 1
	}
	if pos < 512 {
		return 2
	}
	if pos < 2048 {
		return 3
	}
	if pos < 8192 {
		return 4
	}
	return 5
}

// eval_gdn_static_head_decay computes zero-input retention lambda_0 = exp(-exp(a_log)*softplus(dt_bias))
// and half-life directly from loaded checkpoint parameters before serving any tokens.
pub fn eval_gdn_static_head_decay(layer_idx int, head_idx int, a_log f64, dt_bias f64, cfg GdnDecayAuditConfig) GdnHeadDecayReport {
	if !mqt_is_finite_f64(a_log) || !mqt_is_finite_f64(dt_bias) {
		return GdnHeadDecayReport{
			layer_idx:        layer_idx
			head_idx:         head_idx
			position_bucket:  0
			g_mean:           math.nan()
			lambda_eff:       math.nan()
			half_life_tokens: math.nan()
			beta_open:        0.0
			state_rms:        0.0
			health:           .non_finite
		}
	}
	g0 := -math.exp(a_log) * mqt_stable_softplus(dt_bias)
	return eval_gdn_live_head_health(layer_idx, head_idx, 0, g0, 0.5, 0.0, cfg)
}

// eval_gdn_live_head_health evaluates live GDN head log-decay, half-life, write gate, and state RMS.
pub fn eval_gdn_live_head_health(layer_idx int, head_idx int, seq_pos int, g_mean f64, beta_open f64, state_rms f64, cfg GdnDecayAuditConfig) GdnHeadDecayReport {
	bucket := gdn_position_bucket(seq_pos)
	if !mqt_is_finite_f64(g_mean) || !mqt_is_finite_f64(beta_open) || !mqt_is_finite_f64(state_rms)
		|| beta_open < 0.0 || beta_open > 1.0 || state_rms < 0.0 {
		return GdnHeadDecayReport{
			layer_idx:        layer_idx
			head_idx:         head_idx
			position_bucket:  bucket
			g_mean:           g_mean
			lambda_eff:       math.nan()
			half_life_tokens: math.nan()
			beta_open:        beta_open
			state_rms:        state_rms
			health:           .non_finite
		}
	}
	if g_mean >= 0.0 {
		return GdnHeadDecayReport{
			layer_idx:        layer_idx
			head_idx:         head_idx
			position_bucket:  bucket
			g_mean:           g_mean
			lambda_eff:       math.exp(g_mean)
			half_life_tokens: math.inf(1)
			beta_open:        beta_open
			state_rms:        state_rms
			health:           .unstable_retention
		}
	}
	lambda_eff := math.exp(g_mean)
	abs_g := math.abs(g_mean)
	half_life := if abs_g > cfg.min_abs_g { math.ln2 / abs_g } else { math.inf(1) }

	mut health := GdnHeadHealth.healthy
	if state_rms > cfg.max_state_rms {
		health = .state_saturated
	} else if lambda_eff < cfg.min_lambda_healthy {
		health = .over_decayed
	} else if lambda_eff > cfg.max_lambda_healthy || abs_g <= cfg.min_abs_g {
		health = .unstable_retention
	}

	return GdnHeadDecayReport{
		layer_idx:        layer_idx
		head_idx:         head_idx
		position_bucket:  bucket
		g_mean:           g_mean
		lambda_eff:       lambda_eff
		half_life_tokens: half_life
		beta_open:        beta_open
		state_rms:        state_rms
		health:           health
	}
}

// verify_gdn_zero_write_decay checks that under zero writes (beta=0) with constant g_const < 0,
// state_rms(N) / state_rms(0) matches exp(N * g_const) within rel_tol.
pub fn verify_gdn_zero_write_decay(rms_start f64, rms_end f64, steps int, g_const f64, rel_tol f64) bool {
	if !mqt_is_finite_f64(rms_start) || !mqt_is_finite_f64(rms_end) || !mqt_is_finite_f64(g_const)
		|| !mqt_is_finite_f64(rel_tol) || rms_start <= 0.0 || rms_end < 0.0 || steps < 0
		|| g_const >= 0.0 || rel_tol < 0.0 {
		return false
	}
	expected_ratio := math.exp(f64(steps) * g_const)
	observed_ratio := rms_end / rms_start
	if expected_ratio == 0.0 {
		return math.abs(observed_ratio) <= rel_tol
	}
	return math.abs(observed_ratio - expected_ratio) / expected_ratio <= rel_tol
}

// ============================================================================
// 4. MoE Co-Routing Prefetch Recommender & Router Health Driver
// ============================================================================

// CoRoutingCandidate pairs a candidate co-activated expert with its independence lift.
pub struct CoRoutingCandidate {
pub:
	expert_id int
	co_count  int
	lift      f64
}

// MoePrefetchRecommendation lists top-K speculative prefetch targets for a triggered expert.
pub struct MoePrefetchRecommendation {
pub:
	trigger_expert int
	candidates     []CoRoutingCandidate
}

// MoeRouterHealthSummary aggregates per-layer router entropy, effective experts, margin, and safety.
pub struct MoeRouterHealthSummary {
pub:
	normalized_entropy         f64
	effective_experts          f64
	mean_top1_top2_margin      f64
	all_selected_pruned_tokens int
}

// compute_reap_importance computes router-weighted expert activation importance:
// mean(w_{t,e} * ||y_{t,e}||_2) over tokens where expert e was selected.
pub fn compute_reap_importance(weighted_norm_sum f64, selection_count int) f64 {
	if selection_count <= 0 || !mqt_is_finite_f64(weighted_norm_sum) || weighted_norm_sum < 0.0 {
		return 0.0
	}
	return weighted_norm_sum / f64(selection_count)
}

// compute_corouting_lift computes P(a and b) / (P(a) * P(b)) = (co_count * total_tokens) / (count_a * count_b),
// returning 0.0 when below min_co_count or when counts are invalid.
pub fn compute_corouting_lift(total_tokens int, count_a int, count_b int, co_count int, min_co_count int) f64 {
	if total_tokens <= 0 || count_a <= 0 || count_b <= 0 || co_count < min_co_count || co_count <= 0 {
		return 0.0
	}
	if co_count > count_a || co_count > count_b || count_a > total_tokens || count_b > total_tokens {
		return 0.0
	}
	return (f64(co_count) * f64(total_tokens)) / (f64(count_a) * f64(count_b))
}

// recommend_corouting_prefetch returns up to top_k co-routed experts for trigger_expert
// ranked by descending independence lift (tie-breaking by higher co_count, then lowest expert_id).
pub fn recommend_corouting_prefetch(total_tokens int, expert_counts []int, co_counts [][]int, trigger_expert int, top_k int, min_co_count int, min_lift f64) !MoePrefetchRecommendation {
	n_exp := expert_counts.len
	if n_exp == 0 || co_counts.len != n_exp {
		return error('expert_counts and co_counts dimensions must be non-empty and match')
	}
	if trigger_expert < 0 || trigger_expert >= n_exp {
		return error('trigger_expert out of range')
	}
	if co_counts[trigger_expert].len != n_exp {
		return error('co_counts row length mismatch')
	}
	if top_k <= 0 || !mqt_is_finite_f64(min_lift) || min_lift < 0.0 {
		return error('invalid top_k or min_lift')
	}

	count_a := expert_counts[trigger_expert]
	mut cands := []CoRoutingCandidate{}
	for b := 0; b < n_exp; b++ {
		if b == trigger_expert {
			continue
		}
		co := co_counts[trigger_expert][b]
		lift := compute_corouting_lift(total_tokens, count_a, expert_counts[b], co, min_co_count)
		if lift >= min_lift && lift > 0.0 {
			cands << CoRoutingCandidate{
				expert_id: b
				co_count:  co
				lift:      lift
			}
		}
	}

	cands.sort_with_compare(fn (a &CoRoutingCandidate, b &CoRoutingCandidate) int {
		if a.lift > b.lift {
			return -1
		}
		if a.lift < b.lift {
			return 1
		}
		if a.co_count > b.co_count {
			return -1
		}
		if a.co_count < b.co_count {
			return 1
		}
		if a.expert_id < b.expert_id {
			return -1
		}
		if a.expert_id > b.expert_id {
			return 1
		}
		return 0
	})

	if cands.len > top_k {
		cands = cands[..top_k].clone()
	}
	return MoePrefetchRecommendation{
		trigger_expert: trigger_expert
		candidates:     cands
	}
}

// eval_moe_router_health computes normalized router entropy, effective expert count,
// mean top1-top2 confidence margin, and records all-pruned fallback count.
pub fn eval_moe_router_health(expert_probs []f64, top1_top2_margins []f64, all_selected_pruned_tokens int) !MoeRouterHealthSummary {
	if expert_probs.len < 2 {
		return error('expert_probs must contain at least 2 experts')
	}
	if all_selected_pruned_tokens < 0 {
		return error('all_selected_pruned_tokens must be non-negative')
	}
	mut sum_p := f64(0.0)
	for p in expert_probs {
		if !mqt_is_finite_f64(p) || p < 0.0 {
			return error('expert_probs must be finite and non-negative')
		}
		sum_p += p
	}
	if sum_p <= 0.0 {
		return error('expert_probs must have positive total mass')
	}

	mut h := f64(0.0)
	for p in expert_probs {
		pn := p / sum_p
		if pn > 0.0 {
			h -= pn * math.log(pn)
		}
	}
	norm_h := h / math.log(f64(expert_probs.len))
	eff_exp := math.exp(h)

	mut mean_margin := f64(0.0)
	if top1_top2_margins.len > 0 {
		mut m_sum := f64(0.0)
		for m in top1_top2_margins {
			if !mqt_is_finite_f64(m) || m < 0.0 {
				return error('top1_top2_margins must be finite and non-negative')
			}
			m_sum += m
		}
		mean_margin = m_sum / f64(top1_top2_margins.len)
	}

	return MoeRouterHealthSummary{
		normalized_entropy:         norm_h
		effective_experts:          eff_exp
		mean_top1_top2_margin:      mean_margin
		all_selected_pruned_tokens: all_selected_pruned_tokens
	}
}

// safe_confidence_prune_mask keeps experts whose weight >= keep_threshold while enforcing
// the pruning safety invariant: at least one expert (the maximum-weight expert) always survives.
pub fn safe_confidence_prune_mask(weights []f64, keep_threshold f64) []bool {
	if weights.len == 0 {
		return []bool{}
	}
	mut mask := []bool{len: weights.len, init: false}
	mut kept := 0
	mut best_idx := 0
	mut best_w := f64(-1e308)
	for i, w in weights {
		if mqt_is_finite_f64(w) {
			if w > best_w {
				best_w = w
				best_idx = i
			}
			if mqt_is_finite_f64(keep_threshold) && w >= keep_threshold {
				mask[i] = true
				kept++
			}
		}
	}
	if kept == 0 {
		mask[best_idx] = true
	}
	return mask
}

// ============================================================================
// 5. Quantization Fragility & Underflow Tripwire
// ============================================================================

pub const quant_sqnr_clamp_db = f64(999.0)

// QuantTripwireStatus identifies the specific quantization integrity failure mode.
pub enum QuantTripwireStatus {
	ok
	kl_fragility_exceeded
	underflow_zero_spike
	deployed_scale_gap
	non_finite_metric
}

// QuantFragilityConfig sets per-layer fragility KL, underflow zero-fraction, and SQNR gap limits.
pub struct QuantFragilityConfig {
pub:
	max_tail25_kl         f64 = 0.05
	max_qdq_zero_fraction f64 = 0.10
	max_sqnr_gap_db       f64 = 3.0
}

// QuantFragilityReport summarizes per-layer quantization fragility and tripwire verdict.
pub struct QuantFragilityReport {
pub:
	layer_idx         int
	tail25_kl         f64
	ideal_sqnr_db     f64
	deployed_sqnr_db  f64
	sqnr_gap_db       f64
	qdq_zero_fraction f64
	tripped           bool
	status            QuantTripwireStatus
}

// default_quant_fragility_config returns the standard quantization fragility tripwire thresholds.
pub fn default_quant_fragility_config() QuantFragilityConfig {
	return QuantFragilityConfig{}
}

// compute_sqnr_db computes 10 * log10(||orig||_2^2 / max(||orig - quant||_2^2, 1e-20)),
// clamped to quant_sqnr_clamp_db when quantization error is zero.
pub fn compute_sqnr_db(orig []f64, quant []f64) !f64 {
	if orig.len == 0 || orig.len != quant.len {
		return error('orig and quant must be non-empty and have equal length')
	}
	mut sig_pow := f64(0.0)
	mut err_pow := f64(0.0)
	for i := 0; i < orig.len; i++ {
		if !mqt_is_finite_f64(orig[i]) || !mqt_is_finite_f64(quant[i]) {
			return error('non-finite value in sqnr input')
		}
		sig_pow += orig[i] * orig[i]
		diff := orig[i] - quant[i]
		err_pow += diff * diff
	}
	if err_pow <= 0.0 {
		return quant_sqnr_clamp_db
	}
	if sig_pow <= 0.0 {
		return 0.0
	}
	denom := if err_pow > 1e-20 { err_pow } else { 1e-20 }
	sqnr := 10.0 * math.log10(sig_pow / denom)
	if sqnr > quant_sqnr_clamp_db {
		return quant_sqnr_clamp_db
	}
	return sqnr
}

// compute_qdq_zero_fraction computes the fraction of non-zero original activations
// that underflowed to exact 0.0 after quantize-dequantize.
pub fn compute_qdq_zero_fraction(orig []f64, quant []f64) !f64 {
	if orig.len == 0 || orig.len != quant.len {
		return error('orig and quant must be non-empty and have equal length')
	}
	mut non_zero_orig := 0
	mut zeroed := 0
	for i := 0; i < orig.len; i++ {
		if !mqt_is_finite_f64(orig[i]) || !mqt_is_finite_f64(quant[i]) {
			return error('non-finite value in qdq input')
		}
		if orig[i] != 0.0 {
			non_zero_orig++
			if quant[i] == 0.0 {
				zeroed++
			}
		}
	}
	if non_zero_orig == 0 {
		return 0.0
	}
	return f64(zeroed) / f64(non_zero_orig)
}

// compute_tail25_kl_fragility computes mean forward KL(P_base || P_quant) strictly over
// the final quarter of sequence positions [floor(3*L/4), L).
pub fn compute_tail25_kl_fragility(base_probs [][]f64, quant_probs [][]f64) !f64 {
	seq_len := base_probs.len
	if seq_len == 0 || quant_probs.len != seq_len {
		return error('base_probs and quant_probs must be non-empty and have equal sequence length')
	}
	start_pos := (3 * seq_len) / 4
	tail_count := seq_len - start_pos
	mut total_kl := f64(0.0)
	for t := start_pos; t < seq_len; t++ {
		pb := base_probs[t]
		pq := quant_probs[t]
		if pb.len == 0 || pb.len != pq.len {
			return error('probability vectors must be non-empty and have equal vocab length')
		}
		mut sum_b := f64(0.0)
		mut sum_q := f64(0.0)
		for v := 0; v < pb.len; v++ {
			if !mqt_is_finite_f64(pb[v]) || !mqt_is_finite_f64(pq[v]) || pb[v] < 0.0 || pq[v] < 0.0 {
				return error('probabilities must be finite and non-negative')
			}
			sum_b += pb[v]
			sum_q += pq[v]
		}
		if sum_b <= 0.0 || sum_q <= 0.0 {
			return error('probability distributions must have positive mass')
		}
		mut step_kl := f64(0.0)
		for v := 0; v < pb.len; v++ {
			p := pb[v] / sum_b
			if p > 0.0 {
				q := pq[v] / sum_q
				q_safe := if q > 1e-30 { q } else { 1e-30 }
				step_kl += p * math.log(p / q_safe)
			}
		}
		if step_kl < 0.0 && step_kl > -1e-12 {
			step_kl = 0.0
		}
		total_kl += step_kl
	}
	return total_kl / f64(tail_count)
}

// eval_quant_fragility_tripwire evaluates per-layer tail-25% KL fragility, deployed-vs-ideal
// SQNR gap, and QDQ underflow zero fraction against configured fail-closed limits.
pub fn eval_quant_fragility_tripwire(layer_idx int, tail25_kl f64, ideal_sqnr_db f64, deployed_sqnr_db f64, qdq_zero_fraction f64, cfg QuantFragilityConfig) QuantFragilityReport {
	if !mqt_is_finite_f64(tail25_kl) || !mqt_is_finite_f64(ideal_sqnr_db)
		|| !mqt_is_finite_f64(deployed_sqnr_db) || !mqt_is_finite_f64(qdq_zero_fraction)
		|| tail25_kl < 0.0 || qdq_zero_fraction < 0.0 || qdq_zero_fraction > 1.0 {
		return QuantFragilityReport{
			layer_idx:         layer_idx
			tail25_kl:         tail25_kl
			ideal_sqnr_db:     ideal_sqnr_db
			deployed_sqnr_db:  deployed_sqnr_db
			sqnr_gap_db:       math.nan()
			qdq_zero_fraction: qdq_zero_fraction
			tripped:           true
			status:            .non_finite_metric
		}
	}

	gap_db := ideal_sqnr_db - deployed_sqnr_db
	mut status := QuantTripwireStatus.ok
	if tail25_kl > cfg.max_tail25_kl {
		status = .kl_fragility_exceeded
	} else if qdq_zero_fraction > cfg.max_qdq_zero_fraction {
		status = .underflow_zero_spike
	} else if gap_db > cfg.max_sqnr_gap_db {
		status = .deployed_scale_gap
	}

	return QuantFragilityReport{
		layer_idx:         layer_idx
		tail25_kl:         tail25_kl
		ideal_sqnr_db:     ideal_sqnr_db
		deployed_sqnr_db:  deployed_sqnr_db
		sqnr_gap_db:       gap_db
		qdq_zero_fraction: qdq_zero_fraction
		tripped:           status != .ok
		status:            status
	}
}

// ============================================================================
// 6. Cauchy-Schwarz Top-K Certificate Verification Report
// ============================================================================

pub const cert_eps_f64 = f64(2.220446049250313e-16)
pub const cert_eps_f32 = f64(1.1920928955078125e-7)

// RetrievalCertReport summarizes certified Cauchy-Schwarz top-K pruning and verification.
pub struct RetrievalCertReport {
pub:
	total_items     int
	top_k           int
	tau_k           f64
	candidate_ids   []int
	pruned_count    int
	pruned_fraction f64
	lower_bounds    []f64
	upper_bounds    []f64
}

// RetrievalCertVerification records the result of auditing a certificate against exact scores.
pub struct RetrievalCertVerification {
pub:
	certified_sound bool
	exact_topk_ids  []int
	missing_ids     []int
	violation_count int
}

// pad_residual_l2_error conservatively pads an item's L2 quantization residual norm
// for floating-point accumulation rounding: nextafter(e * (1 + 64 * dim * eps), +inf).
pub fn pad_residual_l2_error(l2_err f64, dim int, machine_eps f64) !f64 {
	if !mqt_is_finite_f64(l2_err) || l2_err < 0.0 {
		return error('l2_err must be finite and non-negative')
	}
	if dim <= 0 {
		return error('dim must be positive')
	}
	if !mqt_is_finite_f64(machine_eps) || machine_eps <= 0.0 {
		return error('machine_eps must be finite and positive')
	}
	scaled := l2_err * (1.0 + 64.0 * f64(dim) * machine_eps)
	return math.nextafter(scaled, math.inf(1))
}

// build_cauchy_schwarz_cert_report constructs certified lower/upper bounds
// L_i = s_hat_i - r_i, U_i = s_hat_i + r_i where r_i = e'_i * ||q||_2 + 64*D*eps*(1 + <|x_hat_i|, |q|>),
// computes the k-th largest lower bound tau_k, and returns the refinement candidate set {i : U_i >= tau_k}.
pub fn build_cauchy_schwarz_cert_report(approx_scores []f64, abs_dots []f64, padded_l2_errs []f64, query_norm f64, dim int, top_k int, machine_eps f64) !RetrievalCertReport {
	n := approx_scores.len
	if n == 0 || abs_dots.len != n || padded_l2_errs.len != n {
		return error('score, abs_dot, and error arrays must be non-empty and equal length')
	}
	if top_k <= 0 || top_k > n {
		return error('top_k must be in [1, N]')
	}
	if dim <= 0 || !mqt_is_finite_f64(query_norm) || query_norm < 0.0 || !mqt_is_finite_f64(machine_eps)
		|| machine_eps <= 0.0 {
		return error('invalid dim, query_norm, or machine_eps')
	}

	mut lower := []f64{len: n}
	mut upper := []f64{len: n}
	slack_scale := 64.0 * f64(dim) * machine_eps
	for i := 0; i < n; i++ {
		if !mqt_is_finite_f64(approx_scores[i]) || !mqt_is_finite_f64(abs_dots[i]) || abs_dots[i] < 0.0
			|| !mqt_is_finite_f64(padded_l2_errs[i]) || padded_l2_errs[i] < 0.0 {
			return error('non-finite or negative bound inputs')
		}
		slack := slack_scale * (1.0 + abs_dots[i])
		radius := padded_l2_errs[i] * query_norm + slack
		lower[i] = approx_scores[i] - radius
		upper[i] = approx_scores[i] + radius
	}

	mut sorted_lower := lower.clone()
	sorted_lower.sort(a > b)
	tau_k := sorted_lower[top_k - 1]

	mut candidates := []int{}
	for i := 0; i < n; i++ {
		if upper[i] >= tau_k {
			candidates << i
		}
	}
	pruned := n - candidates.len
	return RetrievalCertReport{
		total_items:     n
		top_k:           top_k
		tau_k:           tau_k
		candidate_ids:   candidates
		pruned_count:    pruned
		pruned_fraction: f64(pruned) / f64(n)
		lower_bounds:    lower
		upper_bounds:    upper
	}
}

struct ExactScoreItem {
	idx   int
	score f64
}

// verify_retrieval_cert_against_exact audits a RetrievalCertReport against exact full-precision
// inner products, proving zero false exclusions (every exact top-K item is in candidate_ids).
pub fn verify_retrieval_cert_against_exact(report RetrievalCertReport, exact_scores []f64) !RetrievalCertVerification {
	if exact_scores.len != report.total_items || report.total_items == 0 {
		return error('exact_scores length must match report.total_items')
	}
	mut items := []ExactScoreItem{cap: exact_scores.len}
	for i, sc in exact_scores {
		if !mqt_is_finite_f64(sc) {
			return error('exact_scores must be finite')
		}
		items << ExactScoreItem{
			idx:   i
			score: sc
		}
	}
	items.sort_with_compare(fn (a &ExactScoreItem, b &ExactScoreItem) int {
		if a.score > b.score {
			return -1
		}
		if a.score < b.score {
			return 1
		}
		if a.idx < b.idx {
			return -1
		}
		if a.idx > b.idx {
			return 1
		}
		return 0
	})

	mut cand_set := map[int]bool{}
	for id in report.candidate_ids {
		cand_set[id] = true
	}

	mut exact_topk := []int{cap: report.top_k}
	mut missing := []int{}
	for k := 0; k < report.top_k; k++ {
		id := items[k].idx
		exact_topk << id
		if !cand_set[id] {
			missing << id
		}
	}

	return RetrievalCertVerification{
		certified_sound: missing.len == 0
		exact_topk_ids:  exact_topk
		missing_ids:     missing
		violation_count: missing.len
	}
}
