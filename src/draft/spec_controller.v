module draft

pub enum SpecPolicy {
	plain
	mtp
	lookup
	dflash
}

pub struct SpecDecision {
pub:
	policy              SpecPolicy
	draft_width         int
	expected_tok_per_ms f64
}

pub struct SpeculationController {
pub:
	max_width      int
	has_dflash     bool
	has_mtp        bool
	probe_interval int = 250 // <= 0.4% probe budget (1 / 250 = 0.004)
pub mut:
	base_decode_ms         f64 = 10.0 // D: plain single-token decode latency (ms)
	gamma                  f64 = 0.06 // NLMS per-draft-token verify latency slope
	mtp_draft_cost_ms      f64 = 0.35 // c * kappa for MTP
	dflash_draft_cost_ms   f64 = 0.20 // c * kappa for DFlash
	lookup_draft_cost_ms   f64 = 0.02 // c * kappa for lookup copy-row
	q                      []f64      // per-position marginal acceptance EMA
	lookup_accept_ema      f64 = 0.85
	spec_armed              bool = true
	plain_steps_since_probe int
	steps_below_max_width   int
	stale_probe_interval    int = 64
	observations            u64
	dflash_prime_queue      DFlashPrimeQueue
	gdn_ring                GdnReplayRing
	penalty_ring            MirroredPenaltyRing
	drafter_registry        DrafterRegistry
	jacobi_width            DraftWidthController
	capture_buf             DrafterCaptureBuffer
	mtp_vocab_map           MtpVocabPruneMap
	suffix_policy           SuffixPolicy
	prob_deciles            ProbDeciles
}

pub fn new_spec_controller(max_width int, has_dflash bool, has_mtp bool) SpeculationController {
	w := if max_width > 0 { max_width } else { 8 }
	mut reg := new_drafter_registry()
	if has_dflash {
		reg.register(DrafterProfile{
			kind:          .dflash
			name:          'dflash'
			static_graph:  true
			supports_tree: false
			max_width:     w
			cost_ms:       0.20
			enabled:       true
			accept_ema:    0.65
		})
	}
	if has_mtp {
		reg.register(DrafterProfile{
			kind:          .mtp
			name:          'mtp'
			static_graph:  true
			supports_tree: false
			max_width:     w
			cost_ms:       0.35
			enabled:       true
			accept_ema:    0.65
		})
	}
	return SpeculationController{
		max_width:          w
		has_dflash:         has_dflash
		has_mtp:            has_mtp
		q:                  []f64{len: w, init: 0.65}
		spec_armed:         has_dflash || has_mtp
		dflash_prime_queue: new_dflash_prime_queue(32, u64(256 * 1024 * 1024))
		gdn_ring:           new_gdn_replay_ring(64)
		penalty_ring:       new_mirrored_penalty_ring(mirrored_penalty_ring_cap)
		drafter_registry:   reg
		jacobi_width:       new_draft_width_controller(2, w, if w >= 4 { 4 } else { w })
		capture_buf:        new_drafter_capture_buffer(1024)
		suffix_policy:      new_suffix_policy()
		prob_deciles:       new_prob_deciles()
	}
}

pub fn (mut c SpeculationController) record_offline_capture(s DrafterCaptureSample) !bool {
	return c.capture_buf.record_sample(s)
}

pub fn (c &SpeculationController) map_full_to_short_token(full_id int) int {
	if full_id in c.mtp_vocab_map.full_to_short {
		return c.mtp_vocab_map.full_to_short[full_id]
	}
	return -1
}

fn (sc &SpeculationController) draft_cost_for(policy SpecPolicy) f64 {
	return match policy {
		.dflash { sc.dflash_draft_cost_ms }
		.mtp { sc.mtp_draft_cost_ms }
		.lookup { sc.lookup_draft_cost_ms }
		.plain { 0.0 }
	}
}

fn (sc &SpeculationController) predict_step_ms(policy SpecPolicy, width int, batch_size int) f64 {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	if policy == .plain || width <= 0 {
		return d
	}
	b_scale := if batch_size > 1 { 1.0 + 0.05 * f64(batch_size - 1) } else { 1.0 }
	t := f64(width)
	c_kappa := sc.draft_cost_for(policy)
	// L(T) = D * (1 + gamma * T) + c * kappa * T
	return d * (1.0 + sc.gamma * b_scale * t) + c_kappa * t
}

fn (sc &SpeculationController) expected_extra_tokens(width int) f64 {
	if width <= 0 || sc.q.len == 0 {
		return 0.0
	}
	lim := if width < sc.q.len { width } else { sc.q.len }
	mut sum := 0.0
	for i := 0; i < lim; i++ {
		sum += sc.q[i]
	}
	return sum
}

fn (sc &SpeculationController) best_neural_width(policy SpecPolicy, batch_size int) (int, f64, f64, f64) {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	mut best_w := 1
	mut best_tps := 0.0
	mut best_e_acc := 0.0
	mut best_e_star := 0.0
	for w := 1; w <= sc.max_width; w++ {
		e_acc := sc.expected_extra_tokens(w)
		l_ms := sc.predict_step_ms(policy, w, batch_size)
		tps := (1.0 + e_acc) / l_ms
		e_star := (l_ms / d) - 1.0
		if w == 1 || tps > best_tps {
			best_w = w
			best_tps = tps
			best_e_acc = e_acc
			best_e_star = e_star
		}
	}
	return best_w, best_tps, best_e_acc, best_e_star
}

pub fn (mut sc SpeculationController) recommend(batch_size int, has_lookup_match bool, lookup_len int) SpecDecision {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	plain_tps := 1.0 / d
	bs := if batch_size > 0 { batch_size } else { 1 }

	// 1. Lookup burst takes priority whenever a match beats plain decode.
	if has_lookup_match && lookup_len > 0 {
		max_lookup := if sc.max_width > 63 { sc.max_width } else { 63 }
		w := if lookup_len < max_lookup { lookup_len } else { max_lookup }
		l_ms := sc.predict_step_ms(.lookup, w, bs)
		e_tokens := 1.0 + f64(w) * sc.lookup_accept_ema
		lookup_tps := e_tokens / l_ms
		if lookup_tps > plain_tps {
			return SpecDecision{
				policy:              .lookup
				draft_width:         w
				expected_tok_per_ms: lookup_tps
			}
		}
	}

	// 2. Neural draft policy (DFlash preferred over MTP when available).
	if !sc.has_dflash && !sc.has_mtp {
		return SpecDecision{
			policy:              .plain
			draft_width:         0
			expected_tok_per_ms: plain_tps
		}
	}
	neural_policy := if sc.has_dflash { SpecPolicy.dflash } else { SpecPolicy.mtp }
	best_w, best_tps, _, _ := sc.best_neural_width(neural_policy, bs)

	if sc.spec_armed {
		sc.plain_steps_since_probe = 0
		mut rec_w := best_w
		if rec_w < sc.max_width {
			sc.steps_below_max_width++
			if sc.stale_probe_interval > 0 && sc.steps_below_max_width >= sc.stale_probe_interval {
				sc.steps_below_max_width = 0
				rec_w = best_w + 1
			}
		} else {
			sc.steps_below_max_width = 0
		}
		rec_tps := if rec_w == best_w {
			best_tps
		} else {
			(1.0 + sc.expected_extra_tokens(rec_w)) / sc.predict_step_ms(neural_policy, rec_w, bs)
		}
		return SpecDecision{
			policy:              neural_policy
			draft_width:         rec_w
			expected_tok_per_ms: rec_tps
		}
	}

	// Disarmed: honor <= 0.4% probe budget (1 probe per 250 plain steps).
	sc.plain_steps_since_probe++
	if sc.plain_steps_since_probe >= sc.probe_interval {
		sc.plain_steps_since_probe = 0
		probe_w := if sc.max_width >= 1 { 1 } else { 0 }
		probe_tps := (1.0 + sc.expected_extra_tokens(probe_w)) / sc.predict_step_ms(neural_policy, probe_w, bs)
		return SpecDecision{
			policy:              neural_policy
			draft_width:         probe_w
			expected_tok_per_ms: probe_tps
		}
	}

	return SpecDecision{
		policy:              .plain
		draft_width:         0
		expected_tok_per_ms: plain_tps
	}
}

// recommend_deterministic evaluates the speculative policy without mutating
// probe counters or shared controller state (seed-deterministic mode for temp==0).
pub fn (sc &SpeculationController) recommend_deterministic(batch_size int, has_lookup_match bool, lookup_len int) SpecDecision {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	plain_tps := 1.0 / d
	bs := if batch_size > 0 { batch_size } else { 1 }
	if has_lookup_match && lookup_len > 0 {
		max_lookup := if sc.max_width > 63 { sc.max_width } else { 63 }
		w := if lookup_len < max_lookup { lookup_len } else { max_lookup }
		l_ms := sc.predict_step_ms(.lookup, w, bs)
		lookup_tps := (1.0 + f64(w) * sc.lookup_accept_ema) / l_ms
		if lookup_tps > plain_tps {
			return SpecDecision{
				policy:              .lookup
				draft_width:         w
				expected_tok_per_ms: lookup_tps
			}
		}
	}
	if !sc.has_dflash && !sc.has_mtp {
		return SpecDecision{
			policy:              .plain
			draft_width:         0
			expected_tok_per_ms: plain_tps
		}
	}
	neural_policy := if sc.has_dflash { SpecPolicy.dflash } else { SpecPolicy.mtp }
	best_w, best_tps, _, _ := sc.best_neural_width(neural_policy, bs)
	if sc.spec_armed {
		return SpecDecision{
			policy:              neural_policy
			draft_width:         best_w
			expected_tok_per_ms: best_tps
		}
	}
	return SpecDecision{
		policy:              .plain
		draft_width:         0
		expected_tok_per_ms: plain_tps
	}
}

pub fn (mut sc SpeculationController) observe(policy SpecPolicy, proposed int, accepted int, step_ms f64) {
	sc.observations++
	acc := if accepted < 0 { 0 } else if accepted > proposed { proposed } else { accepted }

	// 1. Update NLMS latency model with outlier clamping so OS/GC spikes cannot destabilize gamma.
	if step_ms > 0.0 {
		expected_ms := sc.predict_step_ms(policy, proposed, 1)
		max_clamp := if expected_ms > 0.1 { 5.0 * expected_ms } else { 500.0 }
		eff_step_ms := if step_ms > max_clamp { max_clamp } else if step_ms < 0.05 { 0.05 } else { step_ms }
		if policy == .plain || proposed <= 0 {
			alpha_d := 0.15
			sc.base_decode_ms = (1.0 - alpha_d) * sc.base_decode_ms + alpha_d * eff_step_ms
			if sc.base_decode_ms < 0.1 {
				sc.base_decode_ms = 0.1
			}
		} else {
			d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
			t := f64(proposed)
			c_kappa := sc.draft_cost_for(policy)
			l_hat := d * (1.0 + sc.gamma * t) + c_kappa * t
			err := eff_step_ms - l_hat
			x := d * t
			mu := 0.15
			eps := 1.0
			sc.gamma += mu * err * x / (x * x + eps)
			if sc.gamma < 0.005 {
				sc.gamma = 0.005
			} else if sc.gamma > 0.50 {
				sc.gamma = 0.50
			}
		}
	}

	// 2. Update acceptance statistics.
	if proposed > 0 {
		if policy == .lookup {
			rate := f64(acc) / f64(proposed)
			sc.lookup_accept_ema = 0.8 * sc.lookup_accept_ema + 0.2 * rate
		} else if policy == .mtp || policy == .dflash {
			ema_alpha := 0.20
			lim := if proposed < sc.q.len { proposed } else { sc.q.len }
			for i := 0; i < lim; i++ {
				hit := if i < acc { 1.0 } else { 0.0 }
				sc.q[i] = (1.0 - ema_alpha) * sc.q[i] + ema_alpha * hit
				if sc.q[i] < 0.0 {
					sc.q[i] = 0.0
				} else if sc.q[i] > 1.0 {
					sc.q[i] = 1.0
				}
			}
			// If a rejection occurred before `proposed`, positions beyond `proposed` also could not be accepted.
			if acc < proposed {
				for j := lim; j < sc.q.len; j++ {
					sc.q[j] = (1.0 - ema_alpha) * sc.q[j]
				}
			}
			// Enforce monotone non-increasing marginal acceptance probability across draft positions.
			for i := 1; i < sc.q.len; i++ {
				if sc.q[i] > sc.q[i - 1] {
					sc.q[i] = sc.q[i - 1]
				}
			}
			// 3. Schmitt-trigger (+/-10% hysteresis) on online speculative breakeven e*.
			_, _, best_e_acc, best_e_star := sc.best_neural_width(policy, 1)
			if sc.spec_armed {
				if sc.observations >= 8 && best_e_acc <= 0.90 * best_e_star {
					sc.spec_armed = false
				}
			} else {
				if best_e_acc >= 1.10 * best_e_star {
					sc.spec_armed = true
				}
			}
		}
	}
}

// --- Wired P2 APIs (D6-03 .. D6-08) ---

// plan_mtp_verify_split computes the KV-only prefill + single-row bridge finish split plan.
pub fn (sc &SpeculationController) plan_mtp_verify_split(base_pos int, draft_len int, accepted_len int) MtpVerifySplitPlan {
	return plan_mtp_verify_split(base_pos, draft_len, accepted_len, sc.mtp_draft_cost_ms)
}

// park_dflash_prefill defers DFlash priming onto the host-parked queue.
pub fn (mut sc SpeculationController) park_dflash_prefill(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int) bool {
	return sc.dflash_prime_queue.park_prefill(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority)
}

// claim_dflash_prime claims a deferred host-parked DFlash entry when DFlash is armed.
pub fn (mut sc SpeculationController) claim_dflash_prime(slot_id int, expected_hash u64) ?DFlashPrimeEntry {
	if !sc.has_dflash || !sc.spec_armed {
		return none
	}
	return sc.dflash_prime_queue.claim_prime(slot_id, expected_hash)
}

pub fn (mut sc SpeculationController) complete_dflash_prime(slot_id int) bool {
	return sc.dflash_prime_queue.complete_prime(slot_id)
}

// recommend_with_union combines SpeculationController's breakeven model with the pluggable
// tri-proposer union (neural + suffix + session), honoring GPU-drafter bypass on strong suffix hits.
pub fn (mut sc SpeculationController) recommend_with_union(batch_size int, neural DraftCandidate, suffix DraftCandidate, session DraftCandidate, cfg TriUnionConfig) (SpecDecision, TriUnionResult) {
	merged := union_tri_proposers(neural, suffix, session, cfg)
	if merged.bypass_gpu_drafter {
		dec := sc.recommend(batch_size, true, merged.tokens.len)
		return dec, merged
	}
	dec := sc.recommend(batch_size, false, 0)
	return dec, merged
}

// recommend_from_registry selects the optimal enabled drafter profile from the registry.
pub fn (sc &SpeculationController) recommend_from_registry(require_tree bool) ?DrafterProfile {
	return sc.drafter_registry.select_best(sc.base_decode_ms, require_tree)
}

// register_ncm_concept_drafter registers the NCM coarse-to-fine parallel drafter in the registry.
fn (mut sc SpeculationController) register_ncm_concept_drafter(max_width int, cost_ms f64, accept_ema f64) {
	w := if max_width > 0 { max_width } else { sc.max_width }
	c := if cost_ms > 0.0 { cost_ms } else { 0.18 }
	a := if accept_ema < 0.0 { 0.0 } else if accept_ema > 1.0 { 1.0 } else { accept_ema }
	sc.drafter_registry.register(DrafterProfile{
		kind:          .ncm_concept
		name:          'ncm_concept'
		kv_bytes:      0
		static_graph:  true
		supports_tree: false
		max_width:     w
		cost_ms:       c
		enabled:       true
		accept_ema:    a
	})
}

// effective_verify_rows computes the adaptive verify row budget:
//   min(16, max(8, suffix_max_draft + 1)) when suffix speculation is enabled, else 8.
fn effective_verify_rows(suffix_spec_on bool, suffix_max_draft int) int {
	if !suffix_spec_on {
		return 8
	}
	mut rows := suffix_max_draft + 1
	if rows < 8 {
		rows = 8
	}
	if rows > 16 {
		rows = 16
	}
	return rows
}

// observe_jacobi_probe updates the controller's Jacobi free-prediction width controller.
fn (mut sc SpeculationController) observe_jacobi_probe(curr_draft []u32) (int, JacobiProbeObservation) {
	return sc.jacobi_width.step_jacobi(curr_draft)
}

// verify_gated_step verifies a single gated speculative proposal using the exact lossless target measure.
pub fn (sc &SpeculationController) verify_gated_step(p []f64, q []f64, draft_tok int, min_spec_prob f64, u_accept f64, u_fallback f64) GatedVerifyResult {
	gate_open := if draft_tok >= 0 && draft_tok < p.len && draft_tok < q.len {
		spec_prob_gate(p[draft_tok], q[draft_tok], min_spec_prob)
	} else {
		false
	}
	return verify_gated_proposal(p, q, draft_tok, gate_open, u_accept, u_fallback)
}

// Evaluates whether suffix replay beats neural draft throughput by the configured margin (>= 3%).
pub fn (sc &SpeculationController) should_select_suffix(match_len int, suffix_width int, batch_size int) bool {
	if suffix_width <= 0 {
		return false
	}
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	bs := if batch_size > 0 { batch_size } else { 1 }
	b_scale := if bs > 1 { 1.0 + 0.05 * f64(bs - 1) } else { 1.0 }
	rc := sc.gamma * b_scale + sc.lookup_draft_cost_ms / d
	mut neural_norm_tps := 1.0
	if sc.spec_armed && (sc.has_dflash || sc.has_mtp) {
		neural_policy := if sc.has_dflash { SpecPolicy.dflash } else { SpecPolicy.mtp }
		_, best_tps, _, _ := sc.best_neural_width(neural_policy, bs)
		if best_tps * d > neural_norm_tps {
			neural_norm_tps = best_tps * d
		}
	}
	return sc.suffix_policy.should_select_suffix(match_len, suffix_width, neural_norm_tps, rc)
}

// Updates the empirical 5-bucket Beta-geometric survival model from a verified suffix step.
pub fn (mut sc SpeculationController) observe_suffix(match_len int, proposed int, accepted int) {
	sc.suffix_policy.observe(match_len, proposed, accepted)
}

// Online 10-bin probability decile hit-rate calibrator (TandemEngine StairCut / ProbDeciles).
pub struct ProbDeciles {
pub mut:
	hits  [10]f32
	total [10]f32
	decay f32 = 0.995
}

pub fn new_prob_deciles() ProbDeciles {
	mut pd := ProbDeciles{}
	for i in 0 .. 10 {
		pd.total[i] = f32(4.0)
		pd.hits[i] = f32(4.0) * (f32(i) + 0.5) / f32(10.0)
	}
	return pd
}

fn prob_decile_bin(p f32) int {
	if p <= 0.0 {
		return 0
	}
	if p >= 1.0 {
		return 9
	}
	b := int(p * f32(10.0))
	return if b < 0 { 0 } else if b > 9 { 9 } else { b }
}

pub fn (mut pd ProbDeciles) observe(raw_p f32, accepted bool) {
	b := prob_decile_bin(raw_p)
	pd.total[b] = pd.total[b] * pd.decay + f32(1.0)
	pd.hits[b] = pd.hits[b] * pd.decay + if accepted { f32(1.0) } else { f32(0.0) }
}

pub fn (pd &ProbDeciles) calibrate(raw_p f32) f32 {
	b := prob_decile_bin(raw_p)
	if pd.total[b] <= f32(1e-6) {
		return if raw_p < 0.0 { f32(0.0) } else if raw_p > 1.0 { f32(1.0) } else { raw_p }
	}
	cal := pd.hits[b] / pd.total[b]
	return if cal < 0.0 { f32(0.0) } else if cal > 1.0 { f32(1.0) } else { cal }
}

pub struct MergedTreePlan {
pub:
	tokens  []u32
	parents []i32
	probs   []f32
	ev      f32
}

// TandemEngine StairCut merged tree admission: combines DFlash2 spine, sibling branches,
// and suffix/template continuation using ProbDeciles-calibrated expected value per verify row.
pub fn staircut_admit_merged_tree(spine_toks []u32, spine_probs []f32, sib_toks []u32, sib_parents []i32, sib_probs []f32, suffix_toks []u32, suffix_prob f32, pd &ProbDeciles, row_cost f32, max_nodes int) MergedTreePlan {
	if max_nodes <= 0 || spine_toks.len == 0 {
		return MergedTreePlan{}
	}
	cost := if row_cost < 0.0 { f32(0.0) } else { row_cost }
	mut toks := []u32{cap: max_nodes}
	mut parents := []i32{cap: max_nodes}
	mut probs := []f32{cap: max_nodes}
	mut cum_q := f32(0.0)
	// 1. Always admit spine root + calibrated spine chain up to max_nodes.
	spine_lim := if spine_toks.len < max_nodes { spine_toks.len } else { max_nodes }
	for i in 0 .. spine_lim {
		raw_p := if i < spine_probs.len { spine_probs[i] } else { f32(0.5) }
		q := pd.calibrate(raw_p)
		if i > 0 {
			cur_ev := (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1))
			next_ev := (f32(1.0) + cum_q + q) / (f32(1.0) + cost * f32(toks.len))
			if next_ev < cur_ev {
				break
			}
		}
		toks << spine_toks[i]
		parents << if i == 0 { i32(-1) } else { i32(i - 1) }
		probs << q
		cum_q += q
	}
	// 2. Admit calibrated sibling branches when they improve StairCut EV.
	for i in 0 .. sib_toks.len {
		if toks.len >= max_nodes {
			break
		}
		par := if i < sib_parents.len { sib_parents[i] } else { i32(0) }
		if par < 0 || int(par) >= toks.len {
			continue
		}
		raw_p := if i < sib_probs.len { sib_probs[i] } else { f32(0.25) }
		q := pd.calibrate(raw_p)
		cur_ev := (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1))
		next_ev := (f32(1.0) + cum_q + q) / (f32(1.0) + cost * f32(toks.len))
		if next_ev > cur_ev {
			toks << sib_toks[i]
			parents << par
			probs << q
			cum_q += q
		}
	}
	// 3. Admit suffix/template continuation branch chained off root when it improves EV.
	if suffix_toks.len > 0 && toks.len < max_nodes {
		mut par := i32(0)
		mut q_chain := pd.calibrate(suffix_prob)
		for st in suffix_toks {
			if toks.len >= max_nodes {
				break
			}
			cur_ev := (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1))
			next_ev := (f32(1.0) + cum_q + q_chain) / (f32(1.0) + cost * f32(toks.len))
			if next_ev <= cur_ev {
				break
			}
			toks << st
			parents << par
			probs << q_chain
			cum_q += q_chain
			par = i32(toks.len - 1)
			q_chain *= f32(0.95)
		}
	}
	final_ev := if toks.len > 0 { (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1)) } else { f32(0.0) }
	return MergedTreePlan{
		tokens:  toks
		parents: parents
		probs:   probs
		ev:      final_ev
	}
}
