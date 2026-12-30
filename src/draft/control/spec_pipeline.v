module control

import draft.methods
import draft.replay
import draft.store
import draft.template

// D6-03: MTP KV-only prefill + verify bridge-only single-row finish &
// deferred host-parked DFlash prefill priming.

pub struct MtpVerifySplitPlan {
pub:
	base_pos           int
	draft_len          int
	accepted_len       int
	kv_start_pos       int
	kv_only_rows       int
	bridge_pos         int
	bridge_rows        int
	skip_lm_head_kv    bool
	run_lm_head_bridge bool
	saved_lm_head_rows int
	saved_ms           f64
	is_noop            bool
}

// plan_mtp_verify_split splits MTP verification into:
//   Phase 1 (KV-only prefill): [base_pos .. base_pos + accepted_len - 1] with skip_lm_head = true
//   Phase 2 (bridge finish):   single row at base_pos + accepted_len with run_lm_head = true
// Invariant for draft_len > 0: kv_only_rows + bridge_rows == accepted_len + 1,
// bridge_pos == base_pos + accepted_len, and saved_lm_head_rows == kv_only_rows.
pub fn plan_mtp_verify_split(base_pos int, draft_len int, accepted_len int, lm_head_row_ms f64) MtpVerifySplitPlan {
	if draft_len <= 0 {
		return MtpVerifySplitPlan{
			base_pos:           if base_pos >= 0 { base_pos } else { 0 }
			draft_len:          0
			accepted_len:       0
			kv_start_pos:       if base_pos >= 0 { base_pos } else { 0 }
			kv_only_rows:       0
			bridge_pos:         if base_pos >= 0 { base_pos } else { 0 }
			bridge_rows:        0
			skip_lm_head_kv:    false
			run_lm_head_bridge: false
			saved_lm_head_rows: 0
			saved_ms:           0.0
			is_noop:            true
		}
	}
	pos := if base_pos >= 0 { base_pos } else { 0 }
	acc := if accepted_len < 0 {
		0
	} else if accepted_len > draft_len {
		draft_len
	} else {
		accepted_len
	}
	row_ms := if lm_head_row_ms > 0.0 { lm_head_row_ms } else { 0.0 }
	kv_rows := acc
	return MtpVerifySplitPlan{
		base_pos:           pos
		draft_len:          draft_len
		accepted_len:       acc
		kv_start_pos:       pos
		kv_only_rows:       kv_rows
		bridge_pos:         pos + acc
		bridge_rows:        1
		skip_lm_head_kv:    kv_rows > 0
		run_lm_head_bridge: true
		saved_lm_head_rows: kv_rows
		saved_ms:           f64(kv_rows) * row_ms
		is_noop:            false
	}
}

pub enum DFlashPrimeStatus {
	idle
	parked
	priming
	primed
	invalidated
}

pub struct DFlashPrimeEntry {
pub:
	slot_id      int
	prompt_len   int
	tap_layers   int
	host_bytes   u64
	context_hash u64
	parked_at_ms i64
	priority     int
pub mut:
	host_data []u8
	status    DFlashPrimeStatus = .parked
}

pub struct DFlashPrimeQueue {
pub:
	max_entries      int = 32
	max_parked_bytes u64 = 256 * 1024 * 1024 // 256 MiB host staging budget
pub mut:
	entries      []DFlashPrimeEntry
	parked_bytes u64
	evictions    u64
	primes_done  u64
}

pub fn new_dflash_prime_queue(max_entries int, max_parked_bytes u64) DFlashPrimeQueue {
	me := if max_entries > 0 { max_entries } else { 32 }
	mb := if max_parked_bytes > 0 { max_parked_bytes } else { u64(256 * 1024 * 1024) }
	return DFlashPrimeQueue{
		max_entries:      me
		max_parked_bytes: mb
		entries:          []DFlashPrimeEntry{cap: me}
	}
}

fn (mut q DFlashPrimeQueue) remove_at(idx int) {
	if idx < 0 || idx >= q.entries.len {
		return
	}
	e := q.entries[idx]
	if e.status == .parked || e.status == .priming {
		if q.parked_bytes >= e.host_bytes {
			q.parked_bytes -= e.host_bytes
		} else {
			q.parked_bytes = 0
		}
	}
	q.entries.delete(idx)
}

fn (mut q DFlashPrimeQueue) evict_one_lowest() bool {
	if q.entries.len == 0 {
		return false
	}
	// First reclaim completed/invalidated entries so they never lock out park_prefill.
	for i, e in q.entries {
		if e.status == .primed || e.status == .invalidated || e.status == .idle {
			q.remove_at(i)
			q.evictions++
			return true
		}
	}
	mut victim := -1
	for i, e in q.entries {
		if e.status != .parked {
			continue
		}
		if victim < 0 || e.priority < q.entries[victim].priority
			|| (e.priority == q.entries[victim].priority && e.parked_at_ms < q.entries[victim].parked_at_ms) {
			victim = i
		}
	}
	if victim < 0 {
		return false
	}
	q.remove_at(victim)
	q.evictions++
	return true
}

// park_prefill defers DFlash priming by parking host-side hidden-state tap metadata.
// Returns false if a single entry exceeds max_parked_bytes or has invalid dimensions.
fn (mut q DFlashPrimeQueue) park_prefill_impl(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int, host_data []u8) bool {
	if slot_id < 0 || prompt_len <= 0 || tap_layers <= 0 || host_bytes == 0
		|| host_bytes > q.max_parked_bytes {
		return false
	}
	if host_data.len > 0 && u64(host_data.len) != host_bytes {
		return false
	}
	// Pre-admission feasibility check (transactional replacement): a priming
	// entry is not evictable, so if the new entry plus every priming entry
	// (excluding the slot being replaced) cannot fit, refuse BEFORE freeing the
	// existing entry or evicting any sibling.
	mut blocking_entries := 0
	mut blocking_bytes := u64(0)
	for e in q.entries {
		if e.slot_id == slot_id {
			continue
		}
		if e.status == .priming {
			blocking_entries++
			blocking_bytes += e.host_bytes
		}
	}
	if blocking_entries + 1 > q.max_entries || blocking_bytes + host_bytes > q.max_parked_bytes {
		return false
	}
	// Replace any existing entry for the same slot_id.
	q.invalidate_slot(slot_id)
	for q.entries.len >= q.max_entries || q.parked_bytes + host_bytes > q.max_parked_bytes {
		if !q.evict_one_lowest() {
			return false
		}
	}
	q.entries << DFlashPrimeEntry{
		slot_id:      slot_id
		prompt_len:   prompt_len
		tap_layers:   tap_layers
		host_bytes:   host_bytes
		context_hash: context_hash
		parked_at_ms: now_ms
		priority:     priority
		host_data:    host_data.clone()
		status:       .parked
	}
	q.parked_bytes += host_bytes
	return true
}

pub fn (mut q DFlashPrimeQueue) park_prefill(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int) bool {
	return q.park_prefill_impl(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority, []u8{})
}

pub fn (mut q DFlashPrimeQueue) park_prefill_data(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int, host_data []u8) bool {
	return q.park_prefill_impl(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority, host_data)
}

// claim_prime transitions a parked entry for `slot_id` into `.priming` only if its
// context_hash matches `expected_hash`. Mismatched hashes are invalidated and evicted.
pub fn (mut q DFlashPrimeQueue) claim_prime(slot_id int, expected_hash u64) ?DFlashPrimeEntry {
	for i := 0; i < q.entries.len; i++ {
		if q.entries[i].slot_id == slot_id {
			if q.entries[i].status != .parked {
				return none
			}
			if q.entries[i].context_hash != expected_hash {
				q.remove_at(i)
				return none
			}
			q.entries[i].status = .priming
			return q.entries[i]
		}
	}
	return none
}

// complete_prime marks a `.priming` entry as `.primed` and releases its host-parked byte accounting.
pub fn (mut q DFlashPrimeQueue) complete_prime(slot_id int) bool {
	for i := 0; i < q.entries.len; i++ {
		if q.entries[i].slot_id == slot_id && q.entries[i].status == .priming {
			if q.parked_bytes >= q.entries[i].host_bytes {
				q.parked_bytes -= q.entries[i].host_bytes
			} else {
				q.parked_bytes = 0
			}
			q.entries[i].status = .primed
			// The claimed copy owns the staged host bytes; release the queue copy.
			q.entries[i].host_data = []u8{}
			q.primes_done++
			return true
		}
	}
	return false
}

pub fn (mut q DFlashPrimeQueue) invalidate_slot(slot_id int) bool {
	for i := 0; i < q.entries.len; i++ {
		if q.entries[i].slot_id == slot_id {
			q.remove_at(i)
			return true
		}
	}
	return false
}

pub fn (q &DFlashPrimeQueue) status_of(slot_id int) DFlashPrimeStatus {
	for e in q.entries {
		if e.slot_id == slot_id {
			return e.status
		}
	}
	return .idle
}

// --- Cohesive Draft Pipeline Execution Entrypoints ---

pub struct BidirMarkovStepConfig {
pub:
	prefix_len      int
	max_draft_k     int
	mask_token_id   int
	anchor_token_id int
	block_k         int
	accepted_count  int
	shortlist_ids   []int
	markov_rank     int
	softcap         f32
	prev_token_id   int
	next_token_id   int
	update_lr       f32
	base_logits     []f32
	top_k           int
	step_idx        int
}

pub struct BidirMarkovStepResult {
pub:
	mask           methods.Slot0CleanBidirMask
	new_prefix_len int
	updated        bool
	proposed_top_k []int
}

// run_bidir_markov_draft_step runs a single read-only prefix bidirectional draft block
// with validated slot0-clean mask and top-256 factored Markov head update/proposal.
pub fn run_bidir_markov_draft_step(cfg &BidirMarkovStepConfig) !BidirMarkovStepResult {
	mut st := methods.new_bidir_prefix_draft_state(cfg.prefix_len, cfg.max_draft_k, cfg.mask_token_id)!
	mask := st.begin_draft_block(cfg.anchor_token_id, cfg.block_k)!
	methods.validate_slot0_clean_bidir_mask(&mask)!
	new_prefix := st.commit_or_rollback(cfg.accepted_count)!
	mut head := methods.new_factored_markov_head(cfg.shortlist_ids, cfg.markov_rank, cfg.softcap)!
	updated := if cfg.update_lr > f32(0.0) {
		head.update_transition(cfg.prev_token_id, cfg.next_token_id, cfg.update_lr)
	} else {
		false
	}
	top := head.propose_top_k(cfg.step_idx, cfg.prev_token_id, cfg.base_logits, cfg.top_k)!
	return BidirMarkovStepResult{
		mask:           mask
		new_prefix_len: new_prefix
		updated:        updated
		proposed_top_k: top
	}
}

pub struct GdnShortlistStepConfig {
pub:
	ring_capacity  int
	seq_pos        int
	token_id       u32
	conv_sample    f32
	accepted_pos   int
	do_rollback    bool
	old_prefix_len int
	new_prefix_len int
	new_epoch      u64
	static_base    []u32
	static_cap     int
	dynamic_cap    int
	context_tokens []u32
	query_full_id  u32
	topk_scores    []f32
	topk_ids       []u32
	topk_k         int
	topk_num_ctas  int
}

pub struct GdnShortlistStepResult {
pub:
	pushed          bool
	committed       bool
	rolled_back     bool
	migrated_slots  int
	added_dynamic   int
	mapped_short_id int
	roundtrip_id    ?u32
	topk            []replay.ScoredToken
}

// run_gdn_shortlist_draft_step executes a GDN replay ring step (push/commit/rollback/migrate)
// together with dynamic draft shortlist ingestion and 4-stage radix Top-K selection.
pub fn run_gdn_shortlist_draft_step(mut ring replay.GdnReplayRing, cfg &GdnShortlistStepConfig) GdnShortlistStepResult {
	pushed := ring.push_spec_step(cfg.seq_pos, cfg.token_id, cfg.conv_sample)
	committed := if pushed && !cfg.do_rollback {
		ring.commit_up_to(cfg.accepted_pos)
	} else {
		false
	}
	rolled_back := if pushed && cfg.do_rollback {
		ring.rollback_to(cfg.accepted_pos)
	} else {
		false
	}
	migrated := if cfg.new_epoch > ring.epoch {
		ring.migrate_prefix_cache(cfg.old_prefix_len, cfg.new_prefix_len, cfg.new_epoch)
	} else {
		0
	}
	mut sl := replay.new_dynamic_draft_shortlist(cfg.static_base, cfg.static_cap, cfg.dynamic_cap)
	added := sl.ingest_context_tokens(cfg.context_tokens)
	short_id := sl.to_short_id(cfg.query_full_id)
	rt_id := if short_id >= 0 && short_id < sl.len() {
		sl.to_full_id(short_id)
	} else {
		?u32(none)
	}
	topk := replay.radix_topk_1024_4stage(cfg.topk_scores, cfg.topk_ids, cfg.topk_k, cfg.topk_num_ctas)
	return GdnShortlistStepResult{
		pushed:          pushed
		committed:       committed
		rolled_back:     rolled_back
		migrated_slots:  migrated
		added_dynamic:   added
		mapped_short_id: short_id
		roundtrip_id:    rt_id
		topk:            topk
	}
}

pub struct HybridMtpStepConfig {
pub:
	target_attn_layers []int
	target_kv_heads    int
	target_head_size   int
	draft_kv_heads     int
	draft_head_dim     int
	elem_bytes         int
	probe_head_idx     int
	tau                f64
	max_steps          int
	d1_t1_min_conf     f64
	logits             []f64
	is_stochastic      bool
	temp               f64
	match_count        int
	match_len          int
	dist_verified      bool
}

pub struct HybridMtpStepResult {
pub:
	kv_plan       methods.HybridDrafterKvPlan
	target_layer  int
	head_slot     int
	step_decision methods.MtpStepDecision
	graft_verdict methods.SuffixGraftVerdict
}

// run_hybrid_mtp_draft_step validates a virtual head-packed drafter KV plan, resolves the
// requested draft head slot, evaluates adaptive-tau MTP continuation, and guards suffix grafting.
pub fn run_hybrid_mtp_draft_step(cfg &HybridMtpStepConfig) !HybridMtpStepResult {
	plan := methods.build_hybrid_drafter_kv_plan(cfg.target_attn_layers, cfg.target_kv_heads,
		cfg.target_head_size, cfg.draft_kv_heads, cfg.draft_head_dim, cfg.elem_bytes)!
	methods.validate_hybrid_drafter_kv_plan(&plan)!
	layer_idx, slot_off := plan.locate_draft_head(cfg.probe_head_idx)!
	mut ctrl := methods.new_adaptive_mtp_controller(cfg.tau, cfg.max_steps, cfg.d1_t1_min_conf)!
	step_dec := ctrl.evaluate_step(cfg.logits, cfg.is_stochastic)!
	if !step_dec.continue_draft {
		ctrl.reset()
	}
	graft := methods.evaluate_stochastic_suffix_graft(cfg.temp, cfg.match_count, cfg.match_len,
		cfg.dist_verified)
	return HybridMtpStepResult{
		kv_plan:       plan
		target_layer:  layer_idx
		head_slot:     slot_off
		step_decision: step_dec
		graft_verdict: graft
	}
}

pub struct NcmDraftStepConfig {
pub:
	levels         []int
	alpha          f64
	dim            int
	codebook_size  int
	codebooks      [][][]f64
	mode_linear    bool
	latents        [][]f64
	active_levels  int
	vocab_size     int
	prompt_context []u32
	max_draft      int
}

pub struct NcmDraftStepResult {
pub:
	schedule      methods.NcmLevelSchedule
	level_weights []f64
	vq_result     methods.NcmVqResult
	mask          [][]bool
	proposal      methods.NcmDraftProposal
}

// run_ncm_draft_step constructs the multiscale NCM schedule, executes residual VQ
// encode/decode, builds the block-diagonal mask, and produces a coarse-to-fine draft proposal.
pub fn run_ncm_draft_step(cfg &NcmDraftStepConfig) !NcmDraftStepResult {
	sched := if cfg.levels.len > 0 {
		methods.new_ncm_level_schedule(cfg.levels, cfg.alpha)!
	} else {
		methods.default_ncm_schedule(cfg.alpha)
	}
	lw := sched.level_weights()
	mut vq_res := methods.NcmVqResult{}
	if cfg.codebooks.len > 0 && cfg.latents.len > 0 {
		vq := methods.new_ncm_multiscale_vq(sched, cfg.dim, cfg.codebook_size, cfg.codebooks, cfg.mode_linear)!
		vq_res = vq.encode_decode(cfg.latents, cfg.active_levels)
	}
	mask := methods.build_ncm_block_diagonal_mask(sched)
	drafter := methods.new_ncm_coarse_to_fine_drafter(sched, cfg.vocab_size, cfg.codebook_size,
		cfg.mode_linear)
	prop := drafter.propose_coarse_to_fine(cfg.prompt_context, cfg.max_draft, cfg.active_levels)
	return NcmDraftStepResult{
		schedule:      sched
		level_weights: lw
		vq_result:     vq_res
		mask:          mask
		proposal:      prop
	}
}

pub struct RecGenStepConfig {
pub:
	context_tokens     []u32
	max_hot_types      int
	cold_types_per_cta int
	query              []f32
	base_keys          [][]f32
	base_vals          [][]f32
	stage_logits       []f32
	split_cfg          methods.SplitShapeConfig
	target_rms         f64
	pass_idx           int
	recursion_input    []f32
	hidden             []f32
	tap0               []f32
	tap1               []f32
	w0                 f32
	w1                 f32
	w2                 f32
	lora_down          [][]f32
	lora_up            [][]f32
	shortlist_lm_head  [][]f32
	recgen_cfg         methods.RecGenConfig
	ring_window        int
	prefix_slots       int
	coarse_stride      int
	kv_tokens          []u32
	kv_keys            [][]f32
	kv_vals            [][]f32
	kv_verified        bool
	hc_num_streams     int
	hc_r_in            []f32
	hc_b_in            f32
	hc_z_in            []f32
	hc_dt              f64
	hc_log_a           f64
	hc_proj            []f32
	hc_h1              []f32
	hc_a00             f32
	hc_a10             f32
	hc_norm_w          []f32
	hc_eps             f64
	gemv_m_passes      int
	gemv_n_out         int
	gemv_k_in          int
	gemv_block_n       int
	gemv_block_k       int
	gemv_x_passes      [][]f32
	gemv_w_nk          [][]f32
	fb_prev_proj       []f32
	fb_gate_logits     []f32
	fb_alpha           f64
	fb_doc_boundary    bool
}

pub struct RecGenStepResult {
pub:
	buckets          methods.HotColdCtaBuckets
	dedup_out        []f32
	type_mass        []f64
	split_plan       methods.SplitShapePlan
	normed_hidden    []f32
	draft_result     methods.RecGenDraftResult
	effective_kv_len int
	hc_plan          methods.FusedHcPlan
	hc_output        []f32
	gemv_desc        methods.SmallMGemvDescriptor
	gemv_output      [][]f32
	feedback_output  []f32
}

// run_recgen_draft_step executes zero-MTP RecGen drafting including active-token dedup
// bucketing, adaptive split-K planning, inter-pass norm tracking, verified-only ring KV,
// fused HC RMSNorm, small-M GEMV, and horizontal feedback.
pub fn run_recgen_draft_step(cfg &RecGenStepConfig) !RecGenStepResult {
	dict := methods.build_active_token_base_dict(cfg.context_tokens)!
	buckets := methods.partition_hot_cold_cta_buckets(&dict, cfg.max_hot_types, cfg.cold_types_per_cta)!
	dedup_out, type_mass := methods.compute_dedup_base_attention(&dict, cfg.query, cfg.base_keys,
		cfg.base_vals, cfg.stage_logits)!
	split_plan := methods.compute_adaptive_split_shape(cfg.split_cfg)!
	mut tracker := methods.new_update_norm_tracker(cfg.target_rms)
	normed := tracker.apply_interpass_update_norm(cfg.pass_idx, cfg.recursion_input, cfg.hidden)!
	fused := methods.fuse_recgen_target_taps(cfg.tap0, cfg.tap1, normed, cfg.w0, cfg.w1, cfg.w2)!
	draft_res := methods.run_recgen_zero_mtp_draft(fused, cfg.lora_down, cfg.lora_up, cfg.shortlist_lm_head,
		cfg.recgen_cfg)!
	mut rkv := methods.new_verified_ring_prefix_kv(cfg.ring_window, cfg.prefix_slots, cfg.coarse_stride)!
	rkv.ingest_verified_tokens(cfg.kv_tokens, cfg.kv_keys, cfg.kv_vals, cfg.kv_verified)!
	eff_kv := rkv.effective_kv_len()
	hc_plan := methods.plan_fused_hc_write_inject_read_rmsnorm(fused.len, cfg.hc_num_streams)!
	hc_out := methods.exec_fused_hc_write_inject_read_rmsnorm(cfg.hc_r_in, cfg.hc_b_in, cfg.hc_z_in,
		cfg.hc_dt, cfg.hc_log_a, cfg.hc_proj, cfg.hc_h1, cfg.hc_a00, cfg.hc_a10, cfg.hc_norm_w,
		cfg.hc_eps)!
	gemv_desc := methods.plan_small_m_gemv_dispatch(cfg.gemv_m_passes, cfg.gemv_n_out, cfg.gemv_k_in,
		cfg.gemv_block_n, cfg.gemv_block_k)!
	gemv_out := methods.exec_small_m_gemv(cfg.gemv_x_passes, cfg.gemv_w_nk)!
	fb_out := methods.exec_rms_scaled_horizontal_feedback(hc_out, cfg.fb_prev_proj, cfg.fb_gate_logits,
		cfg.fb_alpha, cfg.fb_doc_boundary, cfg.hc_eps)!
	return RecGenStepResult{
		buckets:          buckets
		dedup_out:        dedup_out
		type_mass:        type_mass
		split_plan:       split_plan
		normed_hidden:    normed
		draft_result:     draft_res
		effective_kv_len: eff_kv
		hc_plan:          hc_plan
		hc_output:        hc_out
		gemv_desc:        gemv_desc
		gemv_output:      gemv_out
		feedback_output:  fb_out
	}
}

pub struct CoupledVerifyOutcome {
pub:
	tok_f64       int
	key_f64       f64
	tok_f32       int
	key_f32       f64
	penalized     []f64
	marginal_dist []f64
	rescue        methods.PrefixRescueResult
}

// run_coupled_verify_step executes Gumbel-max coupled sampling, mirrored penalty ring
// push/commit, analytical marginal output distribution, and prefix-only rescue.
pub fn run_coupled_verify_step(mut ring methods.MirroredPenaltyRing, log_probs []f64, logits_f32 []f32, temp f32, seed u64, seq_pos u64, repeat_pen f64, freq_pen f64, pres_pen f64, target_p []f64, draft_q []f64, gate_prob f64, proposed []u32, gate_probs []f64, min_gate f64) CoupledVerifyOutcome {
	tok64, key64 := methods.sample_coupled_gumbel(log_probs, seed, seq_pos)
	tok32, key32 := methods.sample_coupled_gumbel_f32(logits_f32, temp, seed, seq_pos)
	for tok in proposed {
		ring.spec_push(tok)
	}
	rescue := methods.prefix_only_rescue(proposed, gate_probs, min_gate)
	ring.spec_commit(rescue.rescued_len)
	penalized := ring.apply_penalties(log_probs, repeat_pen, freq_pen, pres_pen)
	marg := methods.exact_marginal_output_dist(target_p, draft_q, gate_prob)
	return CoupledVerifyOutcome{
		tok_f64:       tok64
		key_f64:       key64
		tok_f32:       tok32
		key_f32:       key32
		penalized:     penalized
		marginal_dist: marg
		rescue:        rescue
	}
}

pub struct LookupSessionResult {
pub:
	splice       replay.SpecLookupSplice
	grafted      replay.GraftedDraft
	ingested_ok  bool
	session_hits []u32
}

// run_lookup_session_splice_with_store combines edit-tolerant lookup splicing, PLD
// suffix leaf grafting onto a neural spine, and a caller-owned per-session pattern
// store that persists across turns/steps instead of being rebuilt per call.
pub fn run_lookup_session_splice_with_store(corpus []u32, verified_prefix []u32, neural_spine []u32, mut sam replay.ReplaySAM, route_hints []u16, expected_pos int, max_draft int, eos_tokens []u32, session_id string, now_ms i64, mut pat_store template.SessionPatternStore) LookupSessionResult {
	sp := replay.splice_edit_lookup(corpus, verified_prefix, expected_pos, 4, 32, max_draft, 4, eos_tokens)
	gr := replay.graft_pld_leaves(verified_prefix, neural_spine, mut sam, route_hints, max_draft, eos_tokens)
	if session_id.len == 0 {
		return LookupSessionResult{
			splice:  sp
			grafted: gr
		}
	}
	pat_store.evict_expired(now_ms)
	ok := pat_store.ingest_turn(session_id, verified_prefix, now_ms)
	hits := if ok {
		pat_store.query(session_id, verified_prefix, max_draft, f32(0.5), now_ms, eos_tokens)
	} else {
		[]u32{}
	}
	return LookupSessionResult{
		splice:       sp
		grafted:      gr
		ingested_ok:  ok
		session_hits: hits
	}
}

// run_lookup_session_splice is the stateless one-shot helper; production uses
// run_lookup_session_splice_with_store via SpeculationController's held store.
pub fn run_lookup_session_splice(corpus []u32, verified_prefix []u32, neural_spine []u32, mut sam replay.ReplaySAM, route_hints []u16, expected_pos int, max_draft int, eos_tokens []u32, session_id string, now_ms i64, ttl_ms i64) LookupSessionResult {
	if session_id.len == 0 {
		sp := replay.splice_edit_lookup(corpus, verified_prefix, expected_pos, 4, 32, max_draft, 4, eos_tokens)
		gr := replay.graft_pld_leaves(verified_prefix, neural_spine, mut sam, route_hints, max_draft, eos_tokens)
		return LookupSessionResult{
			splice:  sp
			grafted: gr
		}
	}
	mut pat_store := template.new_session_pattern_store(ttl_ms, 64, 12, 8192)
	return run_lookup_session_splice_with_store(corpus, verified_prefix, neural_spine, mut sam, route_hints, expected_pos, max_draft, eos_tokens, session_id, now_ms, mut pat_store)
}

// run_sparse_rejection_step normalizes target logits via softmax_logits_f64 and executes
// lossless sparse rejection verification over the batch.
pub fn run_sparse_rejection_step(logits_rows [][]f64, temperature f64, inp &methods.SparseRejectionBatchInput) ![]methods.SparseRejectionRowResult {
	mut probs := []f64{cap: inp.target_probs.len}
	if logits_rows.len > 0 {
		for row in logits_rows {
			probs << methods.softmax_logits_f64(row, temperature)
		}
	} else {
		probs = inp.target_probs.clone()
	}
	batch_inp := methods.SparseRejectionBatchInput{
		...(*inp)
		target_probs: probs
	}
	return methods.sparse_rejection_verify_batch(batch_inp)
}

// record_draft_telemetry records veto, latency, and chain attribution telemetry into
// the live draft bandit, EV controller, and mmap store.
pub fn record_draft_telemetry(mut bandit replay.ReplayBandit, mut ev replay.EvDraftController, mut mmap_store store.MmapStore, vetoed bool, target_ms f64, draft_ms f64, chain_hits u64, misses u64) {
	if vetoed {
		bandit.record_veto()
	}
	ev.observe_latency(target_ms, draft_ms)
	mmap_store.record_attribution(chain_hits, misses)
}

// prime_queue_status returns the lifecycle status of `slot_id` inside the DFlash prime queue.
pub fn prime_queue_status(q &DFlashPrimeQueue, slot_id int) DFlashPrimeStatus {
	return q.status_of(slot_id)
}
