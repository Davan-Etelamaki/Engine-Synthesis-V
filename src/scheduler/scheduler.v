module scheduler

import cognition
import config
import contracts
import draft
import kv
import recovery
import strings
import substrate
import sync.stdatomic
import time

pub struct SubmitReq {
pub:
	prompt_tokens        []u32
	max_new_tokens       int = 128
	temperature          f32
	top_p                f32 = 1.0
	rep_penalty          f32 = 1.0
	stop_tokens          []u32
	snapshot_id          int = -1
	enable_thinking      bool = true
	loop_passes          int = 1
	reserved_pages       int
	max_context_tokens   int
	disable_prefix_cache bool
	checkpoint_positions []int
	on_seed              ?fn (int)
	priority             PriorityLane = .normal
	prefix_hash          u64
}

pub struct StepOutput {
pub mut:
	job_id          int
	new_tokens      []u32
	finished        bool
	finish_reason   string
	prefill_toks    int
	accepted_drafts int
	proposed_drafts int
	rewound_toks    int
	draft_source    draft.DraftSource
	graph_bucket    int
	error_msg       string
	// step_index: monotone scheduler step boundary at which this frame was
	// produced (contract §3/I6 — feeds x-esv-step-index). Zero for frames
	// produced outside the owner loop (today's handler-driven path).
	step_index int
}

pub struct ForwardVerifyInput {
pub:
	job_id             int
	gdn_slot           int
	prefix             []u32
	draft_tokens       []u32
	draft_parents      []i32
	is_prefill         bool
	prefill_len        int
	prefill_synced_len int
	prefill_has_more   bool
	loop_passes        int
	use_partial_kv     bool
	partial_kv_ratio   f32
	skip_mtp           bool
}

pub struct SpecPvPolicy {
pub mut:
	enabled              bool
	partial_kv_ratio     f32 = 0.25
	full_verify_interval int = 8
	min_seq_len          int = 4096
}

pub struct SloWeaveController {
pub mut:
	target_itl_ms f32 = 35.0
	min_chunk     int = 64
	max_chunk     int = 2048
}

pub fn (c &SloWeaveController) adaptive_chunk_size(active_decodes int, last_step_ms f32, streams_cap int) int {
	min_c := if c.min_chunk > 0 { c.min_chunk } else { 64 }
	max_c := if c.max_chunk >= min_c { c.max_chunk } else { min_c }
	mut chunk := max_c
	if active_decodes > 0 {
		target := if c.target_itl_ms > 0.0 { c.target_itl_ms } else { f32(35.0) }
		if last_step_ms <= 0.0 {
			chunk = (min_c + max_c) / 2
		} else if last_step_ms > target {
			ratio := target / last_step_ms
			chunk = min_c + int(f32(max_c - min_c) * ratio * f32(0.5))
		} else {
			headroom := (target - last_step_ms) / target
			chunk = min_c + int(f32(max_c - min_c) * (f32(0.5) + f32(0.5) * headroom))
		}
	}
	if chunk < min_c {
		chunk = min_c
	}
	if chunk > max_c {
		chunk = max_c
	}
	if streams_cap > 0 && chunk > streams_cap {
		chunk = streams_cap
	}
	return chunk
}

pub fn new_spec_pv_policy(enabled bool) SpecPvPolicy {
	return SpecPvPolicy{
		enabled: enabled
	}
}

pub fn (p &SpecPvPolicy) should_use_partial_verify(step int, seq_len int) bool {
	if !p.enabled {
		return false
	}
	if seq_len < p.min_seq_len {
		return false
	}
	if p.full_verify_interval > 0 && step % p.full_verify_interval == 0 {
		return false
	}
	return true
}

pub struct ForwardVerifyOutput {
pub:
	accepted_count       int
	accepted_tokens      []u32
	next_token           u32
	extra_emitted_tokens []u32
	mtp_tokens           []u32
	mtp_parents          []i32
	finished             bool
}

pub type ForwardFn = fn (inp ForwardVerifyInput) !ForwardVerifyOutput

pub type ForwardBatchFn = fn (inputs []ForwardVerifyInput) ![]ForwardVerifyOutput

struct DecodePrep {
mut:
	idx           int
	draft_tokens  []u32
	used_replay   bool
	used_template bool
	draft_source  draft.DraftSource
	proposed     int
	matched      int
	use_partial  bool
	input        ForwardVerifyInput
	eligible     bool
	has_vout     bool
	vout         ForwardVerifyOutput
}

pub type MilestoneSnapshotFn = fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int)

pub type MilestoneRestoreFn = fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) !

pub type KvPageExportFn = fn (pid int) ![]u8

pub type KvPageImportFn = fn (pid int, data []u8) !

pub struct Job {
pub:
	id int
pub mut:
	prompt_left       int
	is_generating     bool
	seq_len           int
	tokens            []u32
	bandit            draft.ReplayBandit
	suffix_idx        draft.SuffixIndex
	sam               draft.ReplaySAM
	tpl_extrap        draft.TemplateExtrapolator
	gdn_state         kv.GdnSlotState
	gdn_slot          int = -1
	page_ids          []int
	max_new_tokens    int = 128
	generated_tokens  int
	temperature       f32
	top_p             f32 = 1.0
	rep_penalty       f32 = 1.0
	stop_tokens       []u32
	snapshot_id       int = -1
	enable_thinking    bool = true
	loop_passes        int  = 1
	reserved_pages       int
	max_context_tokens   int
	disable_prefix_cache bool
	checkpoint_positions []int
	prefill_ingested     int
	sam_ingested      int
	prefix_synced_len int
	cancelled         bool
	faulted           bool
	finished          bool
	finish_reason     string
	last_draft_source draft.DraftSource = .none
	last_mtp_tokens   []u32
	last_mtp_parents  []i32
	forced_draft_tokens []u32
	accept_hist_mask    u16
	accept_hist_count   int
	adapt_bypass_steps  int
	adapt_q           [8]f32 = [f32(0.75), 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.10]!
	adapt_full_streak int
	adapt_probe_steps int
	adapt_k_target    int
	priority          PriorityLane = .normal
	prefix_hash       u64
	parked_leader_job_id int = -1
	parked_until_ms      i64
}

@[inline]
fn popcount_u16(x u16) int {
	mut v := x
	mut c := 0
	for v != 0 {
		v &= v - 1
		c++
	}
	return c
}

pub fn (mut j Job) recommend_adapt_k(max_k int) int {
	cap_k := if max_k > 8 { 8 } else { max_k }
	if cap_k <= 0 {
		j.adapt_k_target = 0
		return 0
	}
	mut best_k := 1
	mut best_score := f32(0.0)
	mut survive := f32(1.0)
	mut exp_toks := f32(1.0)
	for k := 1; k <= cap_k; k++ {
		survive *= j.adapt_q[k - 1]
		exp_toks += survive
		score := exp_toks / (f32(1.0) + f32(0.045) * f32(k))
		if k == 1 || score > best_score {
			best_score = score
			best_k = k
		}
	}
	if best_k < cap_k && (j.adapt_full_streak >= 2 || j.adapt_probe_steps >= 8) {
		best_k++
		j.adapt_probe_steps = 0
	}
	j.adapt_k_target = best_k
	return best_k
}

pub fn (mut j Job) observe_adapt_k(proposed int, accepted int, max_k int) {
	if proposed <= 0 {
		return
	}
	mut cap_k := if max_k > 8 { 8 } else { max_k }
	if cap_k <= 0 {
		cap_k = 8
	}
	prop := if proposed > cap_k { cap_k } else { proposed }
	acc := if accepted < 0 {
		0
	} else if accepted > prop {
		prop
	} else {
		accepted
	}
	verified := if acc + 1 < prop { acc + 1 } else { prop }
	alpha := f32(0.25)
	for pos := 0; pos < verified; pos++ {
		obs := if pos < acc { f32(1.0) } else { f32(0.0) }
		j.adapt_q[pos] += alpha * (obs - j.adapt_q[pos])
	}
	if acc == prop {
		j.adapt_full_streak++
	} else {
		j.adapt_full_streak = 0
	}
	if prop < cap_k {
		j.adapt_probe_steps++
	} else {
		j.adapt_probe_steps = 0
	}
	j.adapt_k_target = j.recommend_adapt_k(cap_k)
}

pub struct StepSummary {
pub:
	prefill_jobs []int
	prefill_toks int
	decode_jobs  int
	graph_bucket int
	draft_width  int
	skipped_mtp  bool
}

pub struct SchedulerMetrics {
pub:
	active_jobs          int
	prefill_jobs         int
	decode_jobs          int
	completed_jobs       u64
	cancelled_jobs       u64
	faulted_jobs         u64
	preemptions          u64
	total_prefill_tokens u64
	total_decode_tokens  u64
	acc_a                u64
	acc_w                u64
	acc_src_a            [5]u64 // per merged-source accepted (DraftSource order: none,replay,gs_mtp_ride,mtp,ngram)
	acc_src_w            [5]u64 // per merged-source proposed (per-source accept-rate denominator)
	draft_accept_rate    f64
	gs_hits              u64 // rider split: now carries per-LOOKUP hits (was chain-token mass)
	gs_misses            u64
	gs_chain_tokens      u64
	replay_hits          u64
	rewinds              u64
	rep_penalty_hits     u64
	stop_hits            u64
	xpool_evictions      u64
	xpool_restores       u64
	last_graph_bucket    int
	mtp_skipped_steps    u64
	radix_prefix_hits    u64
	radix_prefix_tokens  u64
	radix_cached_pages   int
	prefix_ram_pages     int
	prefix_disk_pages    int
	prefix_ram_hits      u64
	prefix_disk_hits     u64
	eager_fallback       bool
	config_epoch         u64
}

pub struct PendingDiskPersist {
pub:
	nch      u64
	ckpt_id  int
	page_ids []int
	chashes  []u64
}

pub struct InFlightPrefixFill {
pub mut:
	job_id      int
	salt_hash   u64
	prefix_hash u64
	target_len  int
	started_ms  i64
}

pub struct Scheduler {
pub mut:
	cfg_store             &config.ConfigStore
	jobs                  []Job
	store                 &draft.MmapStore
	pt                    &kv.PageTable
	radix_tree            kv.RadixTree
	gdn_mgr               kv.GdnStateManager
	gdn_milestones        kv.GdnMilestoneCache
	next_ckpt_id          int = 1
	radix_prefix_hits     u64
	radix_prefix_tokens   i64 // atomic counter for lock-free reads
	on_snapshot_milestone ?MilestoneSnapshotFn
	on_restore_milestone  ?MilestoneRestoreFn
	on_export_kv_page     ?KvPageExportFn
	on_import_kv_page     ?KvPageImportFn
	recovery              recovery.RecoveryManager
	ev_draft             draft.EvDraftController
	smart_tree           draft.SmartTreeController
	spec_ctrl            draft.SpeculationController
	spec_pv              SpecPvPolicy
	slo_weave            SloWeaveController
	suffix_drafter       draft.SuffixTreeDrafter
	prefill_rot          int
	prefill_chunk_streak int
	ecu_chunk_scale      f32 = 1.0
	ecu_max_batch        int
	admission_hint       int
	streams_row_cap      int
	next_job_id          int = 1
	forward_fn           ?ForwardFn
	forward_batch_fn     ?ForwardBatchFn
	dry_run_accept_cap   int = -1
	completed_jobs       u64
	cancelled_jobs       u64
	faulted_jobs         u64
	preemptions          u64
	total_prefill_tokens u64
	total_decode_tokens  u64
	acc_a                u64
	acc_w                u64
	// I-5 rider tap registers, indexed by int(draft.DraftSource): none,replay,gs_mtp_ride,mtp,ngram
	acc_src_a            [5]u64
	acc_src_w            [5]u64
	replay_hits          u64
	rewinds              u64
	rep_penalty_hits     u64
	stop_hits            u64
	last_graph_bucket    int
	mtp_skipped_steps    u64
	last_step_ms          f32
	adapt_k_enabled       bool
	pending_disk_persists []PendingDiskPersist
	overlap               OverlapScheduler
	time_share            TimeSharePolicy
	side_lane             SideLanePreemptor
	dispatch_guard        DispatchGuard
	pf_auto_enabled       bool
	stage_prof            substrate.StageProfiler
	kernel_cov            substrate.KernelCoverageWatchdog
	ecu_sup               EcuSupervisor
	placement_solver      PlacementSolver
	cluster_ctrl          DistributedClusterController
	in_flight_prefixes    []InFlightPrefixFill
	prefix_wait_ms        i64 = 250
	prefix_coalesce_min_gap int = 256
	prefix_coalesce_parks u64
	service_price         cognition.ServicePrice
	cohort_bandit         cognition.LinUcbBandit
	accept_drift          cognition.AdwinDriftDetector
	cohort_fair_enabled   bool
	decode_age_steps      int
	cohort_prefill_yields u64
	counterfactual_evals  u64
	digit_vocab_map       draft.DigitVocabMap
	template_hits         u64
}

pub fn (mut s Scheduler) set_digit_vocab_map(m draft.DigitVocabMap) {
	s.digit_vocab_map = m
}

fn (mut s Scheduler) enqueue_pending_disk_persist(nch u64, ckpt_id int, page_ids []int, chashes []u64) {
	if nch == 0 || page_ids.len == 0 {
		return
	}
	for existing in s.pending_disk_persists {
		if existing.nch == nch {
			return
		}
	}
	if s.pending_disk_persists.len >= 16 {
		s.pending_disk_persists.delete(0)
	}
	s.pending_disk_persists << PendingDiskPersist{
		nch:      nch
		ckpt_id:  ckpt_id
		page_ids: page_ids.clone()
		chashes:  chashes.clone()
	}
}

// flush_pending_disk_persistence drains queued prefix-cache persistence items to
// DiskTier when the scheduler is completely idle or shutting down (max_items <= 0
// drains all), avoiding synchronous NVMe / D2H stalls on the prefill hot path.
pub fn (mut s Scheduler) flush_pending_disk_persistence(max_items int) int {
	if s.pt.disk_tier == unsafe { nil } || s.pending_disk_persists.len == 0 {
		s.pending_disk_persists.clear()
		return 0
	}
	limit := if max_items <= 0 || max_items > s.pending_disk_persists.len {
		s.pending_disk_persists.len
	} else {
		max_items
	}
	mut flushed := 0
	for _ in 0 .. limit {
		if s.pending_disk_persists.len == 0 {
			break
		}
		item := s.pending_disk_persists[0]
		s.pending_disk_persists.delete(0)
		if !s.gdn_milestones.has_disk_hash(item.nch) {
			if slab := s.gdn_milestones.get_slot(item.ckpt_id) {
				_ = s.gdn_milestones.persist_slab_by_hash(item.nch, slab)
			}
		}
		if exp_fn := s.on_export_kv_page {
			mut dt := unsafe { s.pt.disk_tier }
			for pi := 0; pi < item.chashes.len && pi < item.page_ids.len; pi++ {
				ch := item.chashes[pi]
				if ch != 0 && !dt.has_page(ch) {
					if payload := exp_fn(item.page_ids[pi]) {
						if payload.len > 0 {
							if s.pt.dual_stream_dma {
								_ = dt.put_page_background(ch, payload) or { false }
							} else {
								dt.put_page(ch, payload) or {}
							}
						}
					}
				}
			}
		}
		flushed++
	}
	return flushed
}

// persist_long_lived_on_shutdown queues and flushes prefix-cache nodes that
// reached min_hits reuse hits during live serving, persisting their KV pages
// and GDN milestones to DiskTier once at graceful shutdown.
pub fn (mut s Scheduler) persist_long_lived_on_shutdown(min_hits u32) int {
	if s.pt.disk_tier == unsafe { nil } {
		return 0
	}
	for nidx := 1; nidx < s.radix_tree.nodes.len; nidx++ {
		node := s.radix_tree.nodes[nidx]
		if !node.alive || node.reuse_hits < min_hits || node.gdn_checkpoint_id < 0
			|| node.disk_persisted || node.page_id < 0 {
			continue
		}
		mut rev_pids := []int{}
		mut rev_chashes := []u64{}
		mut cur := nidx
		mut chain_ok := true
		for cur > 0 {
			if cur >= s.radix_tree.nodes.len {
				chain_ok = false
				break
			}
			an := s.radix_tree.nodes[cur]
			if !an.alive || an.page_id < 0 {
				chain_ok = false
				break
			}
			rev_pids << an.page_id
			rev_chashes << an.chained_hash
			cur = an.parent
		}
		if !chain_ok || cur != 0 || rev_pids.len == 0 {
			continue
		}
		mut page_ids := []int{cap: rev_pids.len}
		mut chashes := []u64{cap: rev_chashes.len}
		for i := rev_pids.len - 1; i >= 0; i-- {
			page_ids << rev_pids[i]
			chashes << rev_chashes[i]
		}
		s.radix_tree.nodes[nidx].disk_persisted = true
		nch := s.radix_tree.node_chained_hash(nidx)
		if nch != 0 && !s.gdn_milestones.has_disk_hash(nch) {
			s.enqueue_pending_disk_persist(nch, node.gdn_checkpoint_id, page_ids, chashes)
		}
	}
	return s.flush_pending_disk_persistence(0)
}

pub fn new_scheduler(cfg_store &config.ConfigStore, store &draft.MmapStore, pt &kv.PageTable) Scheduler {
	cfg := cfg_store.snapshot()
	// Rider truth-set integrity: the per-source exporter labels below are
	// positional against DraftSource. Enum-order drift would silently
	// attribute draft mass to the wrong source; fail loudly at boot instead.
	if int(draft.DraftSource.none) != 0 || int(draft.DraftSource.replay) != 1
		|| int(draft.DraftSource.gs_mtp_ride) != 2 || int(draft.DraftSource.mtp) != 3
		|| int(draft.DraftSource.ngram) != 4 {
		panic('rider: DraftSource enum order drifted from metric src_labels (expected none,replay,gs_mtp_ride,mtp,ngram at 0..4)')
	}
	slot_cap := if cfg.max_batch_size > 0 { cfg.max_batch_size * 2 } else { 16 }
	has_dflash_cfg := cfg.draft_mode == 'dflash' || cfg.draft_model_dir.len > 0
		|| cfg.dflash_model_dir.len > 0
	mut spec_max_w := if cfg.mtp_draft_tokens > 0 { cfg.mtp_draft_tokens } else { 8 }
	if cfg.draft_tokens > spec_max_w {
		spec_max_w = cfg.draft_tokens
	}
	if has_dflash_cfg && spec_max_w < 15 {
		spec_max_w = 15
	}
	mut ts := new_time_share_policy()
	ts.window_cap = 0
	return Scheduler{
		cfg_store: cfg_store
		jobs: []Job{}
		store: store
		pt: pt
		radix_tree: kv.new_radix_tree()
		gdn_mgr: kv.new_gdn_state_manager(slot_cap, 16, cfg.gdn_staged)
		gdn_milestones: kv.new_gdn_milestone_cache(16)
		recovery: recovery.new_recovery_manager('/tmp/es_quarantine')
		ev_draft: draft.new_ev_draft_controller(cfg.replay_max_tokens, cfg.ev_draft_enabled)
		smart_tree: draft.new_smart_tree_controller(cfg.spec_tree_enabled)
		spec_ctrl: draft.new_spec_controller(spec_max_w, has_dflash_cfg, cfg.draft_mode != 'off')
		spec_pv: new_spec_pv_policy(cfg.sparse_spec_enabled)
		suffix_drafter: draft.new_suffix_tree_drafter(draft.suffix_tree_max_depth, draft.suffix_tree_max_nodes)
		adapt_k_enabled: cfg.spec_adapt_k
		overlap: new_overlap_scheduler()
		time_share: ts
		side_lane: new_side_lane_preemptor()
		dispatch_guard: new_dispatch_guard(.blackwell_sm120)
		stage_prof: substrate.new_stage_profiler(false)
		kernel_cov: substrate.KernelCoverageWatchdog{
			sm_count:   128
			per_kernel: map[string]substrate.KernelLaunchStat{}
		}
		ecu_sup:          new_ecu_supervisor(false)
		placement_solver: new_placement_solver(true, HardwarePhysics{}, ModelPhysics{})
		cluster_ctrl:     new_distributed_cluster_controller()
		service_price:    cognition.new_service_price(1.0, 1.0, 10.0, 0.05, 50.0) or {
			cognition.ServicePrice{
				log_price: 0.0
				mass:      1.0
				tau:       10.0
				min_price: 0.05
				max_price: 50.0
			}
		}
		cohort_bandit:    cognition.new_linucb_bandit(4, 0.25, 1.0, 64) or {
			cognition.LinUcbBandit{}
		}
		accept_drift:     cognition.new_adwin_detector(64, 8, cognition.adwin_default_delta) or {
			cognition.AdwinDriftDetector{}
		}
		cohort_fair_enabled: true
	}
}

fn (mut s Scheduler) apply_ecu_supervision(inp EcuInputSnapshot) EcuSupervisionVerdict {
	v := s.ecu_sup.evaluate(inp)
	if s.ecu_sup.enabled {
		s.ecu_chunk_scale = v.chunk_scale
		s.ecu_max_batch = v.max_batch_cap
	}
	return v
}

fn (mut s Scheduler) solve_placement_budget(c SolverConstraints) PlacementSolution {
	sol := s.placement_solver.solve(c)
	if s.placement_solver.enabled && sol.feasible {
		if s.ecu_max_batch <= 0 || sol.optimal_batch < s.ecu_max_batch {
			s.ecu_max_batch = sol.optimal_batch
		}
	}
	return sol
}

pub fn (mut s Scheduler) set_forward_fn(f ForwardFn) {
	s.forward_fn = f
}

pub fn (mut s Scheduler) clear_forward_fn() {
	s.forward_fn = none
}

pub fn (mut s Scheduler) set_forward_batch_fn(f ForwardBatchFn) {
	s.forward_batch_fn = f
}

pub fn (mut s Scheduler) clear_forward_batch_fn() {
	s.forward_batch_fn = none
}

pub fn (mut s Scheduler) set_milestone_hooks(snap MilestoneSnapshotFn, rest MilestoneRestoreFn, max_slots int, gdn_bytes u64, ple_bytes u64) {
	s.gdn_milestones.configure_slabs(max_slots, gdn_bytes, ple_bytes)
	s.on_snapshot_milestone = snap
	s.on_restore_milestone = rest
}

pub fn (mut s Scheduler) set_kv_page_io_hooks(exp KvPageExportFn, imp KvPageImportFn) {
	s.on_export_kv_page = exp
	s.on_import_kv_page = imp
}

pub fn (mut s Scheduler) reset_radix_cache() {
	ev_pages, ckpts := s.radix_tree.evict_lru_with_checkpoints(s.radix_tree.cached_pages())
	if ev_pages.len > 0 {
		s.pt.unpin_pages(ev_pages)
	}
	for cid in ckpts {
		s.gdn_milestones.evict_slot(cid)
	}
	s.radix_tree = kv.new_radix_tree()
}

pub fn (mut s Scheduler) set_dry_run_accept_cap(cap int) {
	s.dry_run_accept_cap = cap
}

pub fn (mut s Scheduler) set_ev_draft_enabled(enabled bool) {
	s.ev_draft.enabled = enabled
}

fn (mut s Scheduler) set_smart_tree_enabled(enabled bool) {
	s.smart_tree.enabled = enabled
}

pub fn (mut s Scheduler) set_spec_pv_enabled(enabled bool) {
	s.spec_pv.enabled = enabled
}

pub fn (mut s Scheduler) set_adapt_k_enabled(enabled bool) {
	s.adapt_k_enabled = enabled
}

fn (mut s Scheduler) set_job_forced_draft(job_id int, toks []u32) {
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].id == job_id {
			s.jobs[i].forced_draft_tokens = toks.clone()
			return
		}
	}
}

// set_streams_row_cap wires the named streams band's row capacity
// (registry 1.3b); see next_prefill_batch for how it clamps prefill chunks.
pub fn (mut s Scheduler) set_streams_row_cap(cap int) {
	if cap > 0 {
		s.streams_row_cap = cap
	}
}

pub fn (s &Scheduler) should_throttle_prefix_admission(recent_hit_rate f32) bool {
	total := s.pt.pages.len
	used := total - s.pt.free_list.len
	return s.pt.metastability.should_throttle_admission(used, total, recent_hit_rate)
}

pub fn select_graph_bucket(rows int, buckets []int) int {
	for b in buckets {
		if b >= rows {
			return b
		}
	}
	return 0
}

fn (mut s Scheduler) ensure_free_pages(need int) bool {
	if s.pt.free_list.len >= need {
		return true
	}
	for s.pt.free_list.len < need && s.radix_tree.cached_pages() > 0 {
		deficit := need - s.pt.free_list.len
		if exp_fn := s.on_export_kv_page {
			if s.pt.max_ram_bytes > 0 || s.pt.disk_tier != unsafe { nil } {
				rt_ptr := &s.radix_tree
				victims := s.radix_tree.evict_vram_lru_to_offload(deficit, fn [rt_ptr] (nidx int, bh u64) u64 {
					h := rt_ptr.node_chained_hash(nidx)
					return if h != 0 { h } else { bh }
				})
				if victims.len == 0 {
					break
				}
				for v in victims {
					phash := s.radix_tree.nodes[v.node_idx].offloaded_phash
					mut offloaded_ok := false
					if data := exp_fn(v.page_id) {
						s.pt.store_offloaded_prefix_page(phash, data) or {
							offloaded_ok = false
						}
						if phash in s.pt.ram_pages || (s.pt.disk_tier != unsafe { nil } && phash in s.pt.disk_pages) {
							offloaded_ok = true
						}
					}
					s.pt.unpin_pages([v.page_id])
					if !offloaded_ok {
						s.radix_tree.drop_offloaded_node(v.node_idx)
						if v.gdn_checkpoint_id >= 0 {
							s.gdn_milestones.evict_slot(v.gdn_checkpoint_id)
						}
					}
				}
				continue
			}
		}
		ev_pages, ev_ckpts := s.radix_tree.evict_lru_with_checkpoints(deficit)
		if ev_pages.len == 0 {
			break
		}
		s.pt.unpin_pages(ev_pages)
		for cid in ev_ckpts {
			s.gdn_milestones.evict_slot(cid)
		}
	}
	if s.pt.free_list.len >= need {
		return true
	}
	for s.pt.free_list.len < need {
		if _ := s.pt.reclaim_disk_synced() {
			continue
		}
		break
	}
	return s.pt.free_list.len >= need
}

fn (mut s Scheduler) fault_job(idx int, stage string, err_msg string, bucket int) StepOutput {
	jid := s.jobs[idx].id
	if err_msg.to_lower().contains('graph') || stage == 'cuda_graph_capture' {
		_ = s.recovery.handle_graph_capture_failure(err_msg)
	}
	rec := s.recovery.contain_job_fault(jid, stage, err_msg)
	s.faulted_jobs++
	s.jobs[idx].faulted = true
	s.jobs[idx].finished = true
	s.jobs[idx].finish_reason = 'fault'
	s.release_job_resources(s.jobs[idx])
	return StepOutput{
		job_id: jid
		finished: true
		finish_reason: 'fault'
		error_msg: rec.message
		graph_bucket: bucket
	}
}

pub fn (mut s Scheduler) recover_cuda_graphs() {
	s.recovery.clear_eager_fallback()
}

pub fn (mut s Scheduler) recover_mmap_store(path string, cap int) !string {
	quarantined, new_store := s.recovery.quarantine_and_rebuild_mmap(path, cap)!
	unsafe {
		*s.store = new_store
	}
	return quarantined
}

pub fn (mut s Scheduler) recovery_stats() recovery.RecoveryStats {
	return s.recovery.stats()
}

pub fn (mut s Scheduler) submit_request(req SubmitReq) !int {
	// Legacy handler-driven entry (toggle-off path): auto id + soft batch cap.
	return s.submit_request_at(req, -1, true)
}

// reserve_job_id — monotone id allocation for the owner loop's queueing path
// (contract §2 deferred-admit). Bumps next_job_id so no later auto submit
// collides with the reserved id. Owner-thread use only (I1).
pub fn (mut s Scheduler) reserve_job_id() int {
	id := s.next_job_id
	s.next_job_id++
	return id
}

// submit_request_at — admission-boundary execution. `wanted_id` < 0 keeps
// auto numbering; >= 0 pins the id reserved upfront. `enforce_cap` gates the
// soft max_batch_size refusal: batch sizing is owned by step-boundary
// admission (contract §2), so the owner loop's deferred submits must not be
// secondarily refused by the transport layer — capacity fights are settled
// by admission (with §2 forced-admit preemption), never by silent drops.
pub fn (mut s Scheduler) submit_request_at(req SubmitReq, wanted_id int, enforce_cap bool) !int {
	cfg := s.cfg_store.snapshot()
	return s.submit_request_at_with_cfg(req, wanted_id, enforce_cap, cfg)
}

pub fn (mut s Scheduler) submit_request_at_with_cfg(req SubmitReq, wanted_id int, enforce_cap bool, cfg config.RuntimeConfig) !int {
	if req.prompt_tokens.len == 0 {
		return error('prompt_tokens must not be empty')
	}
	if req.prompt_tokens.len > cfg.max_seq_len {
		return error('prompt length ${req.prompt_tokens.len} exceeds max_seq_len ${cfg.max_seq_len}')
	}
	ps_check := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	prompt_pages_check := (req.prompt_tokens.len + ps_check - 1) / ps_check
	if s.pt.pages.len > 0 && prompt_pages_check > s.pt.pages.len {
		return error('prompt pages ${prompt_pages_check} exceeds total KV pool ${s.pt.pages.len}')
	}
	if enforce_cap && s.jobs.len >= cfg.max_batch_size {
		return error('scheduler batch full (${s.jobs.len}/${cfg.max_batch_size})')
	}

	// Run prefix cache match BEFORE ensure_free_pages so cached prefix pages are not evicted.
	ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	mut matched_prefix := kv.RadixPrefixMatch{}
	mut has_prefix_match := false
	if !req.disable_prefix_cache && req.snapshot_id < 0 && s.on_restore_milestone != none
		&& req.prompt_tokens.len > ps {
		max_prefix_toks := ((req.prompt_tokens.len - 1) / ps) * ps
		if max_prefix_toks >= ps {
			matched_prefix = s.radix_tree.match_prefix_full(req.prompt_tokens[..max_prefix_toks], ps)
			has_prefix_match = matched_prefix.gdn_checkpoint_id >= 0
				&& matched_prefix.gdn_matched_tokens > 0
				&& s.gdn_milestones.contains(matched_prefix.gdn_checkpoint_id)
		}
	}

	if has_prefix_match {
		for nidx in matched_prefix.node_indices {
			if nidx > 0 && nidx < s.radix_tree.nodes.len {
				s.radix_tree.nodes[nidx].ref_count++
			}
		}
	}
	has_free := s.ensure_free_pages(1)
	if has_prefix_match {
		for nidx in matched_prefix.node_indices {
			if nidx > 0 && nidx < s.radix_tree.nodes.len && s.radix_tree.nodes[nidx].ref_count > 0 {
				s.radix_tree.nodes[nidx].ref_count--
			}
		}
	}
	if !has_free {
		return error('no KV pages available for new request')
	}
	mut job_id := wanted_id
	if job_id < 0 {
		job_id = s.next_job_id
	}
	if job_id >= s.next_job_id {
		s.next_job_id = job_id + 1
	}
	if s.recovery.is_job_quarantined(job_id) {
		s.recovery.clear_job_fault(job_id)
	}
	if cfg.log_prompt || cfg.log_chat_requests {
		eprintln('[scheduler] submit job=${job_id} prompt_toks=${req.prompt_tokens.len} max_new=${req.max_new_tokens} temp=${req.temperature:.2f} thinking=${cfg.default_enable_thinking}')
	}
	gdn_slot := s.gdn_mgr.alloc_slot()!
	mut gdn_state := kv.new_gdn_slot_state(gdn_slot, unsafe { nil }, unsafe { nil })
	gdn_state.staged_mode = cfg.gdn_staged

	mut page_ids := []int{}
	mut initial_seq := 0
	if req.snapshot_id >= 0 {
		page_ids = s.pt.fork_sequence(req.snapshot_id, job_id) or {
			s.gdn_mgr.free_slot(gdn_slot) or {}
			return err
		}
		initial_seq = s.pt.seq_lens[job_id] or { 0 }
		mut restored_ms := true
		s.gdn_milestones.restore_into_slot(req.snapshot_id, mut gdn_state) or {
			restored_ms = false
			0
		}
		if !restored_ms {
			gdn_state.restore_checkpoint(req.snapshot_id) or {}
		}
	} else {
		mut vram_usable_toks := 0
		if has_prefix_match {
			mut vt := if matched_prefix.matched_tokens < matched_prefix.gdn_matched_tokens {
				matched_prefix.matched_tokens
			} else {
				matched_prefix.gdn_matched_tokens
			}
			vt = (vt / ps) * ps
			max_skip := ((req.prompt_tokens.len - 1) / ps) * ps
			if vt > max_skip {
				vt = max_skip
			}
			vram_usable_toks = vt
		}
		if !req.disable_prefix_cache && s.pt.disk_tier != unsafe { nil }
			&& s.on_import_kv_page != none && s.on_restore_milestone != none
			&& req.prompt_tokens.len > ps {
			max_prefix_toks := ((req.prompt_tokens.len - 1) / ps) * ps
			if max_prefix_toks >= ps && max_prefix_toks > vram_usable_toks {
				chashes := kv.compute_block_chained_hashes(req.prompt_tokens[..max_prefix_toks], ps)
				mut best_k := 0
				for k := 0; k < chashes.len; k++ {
					if !s.pt.disk_tier.has_page(chashes[k]) {
						break
					}
					if s.gdn_milestones.has_disk_hash(chashes[k]) {
						best_k = k + 1
					}
				}
				if best_k * ps > vram_usable_toks {
					want_hashes := chashes[..best_k]
					payloads, _, _ := s.pt.load_offloaded_prefix_pages_batch(want_hashes)
					mut all_present := payloads.len == best_k
					if all_present {
						for p in payloads {
							if p.len == 0 {
								all_present = false
								break
							}
						}
					}
					if all_present {
						if imp_fn := s.on_import_kv_page {
							if rest_fn := s.on_restore_milestone {
								ckpt_id := s.next_ckpt_id
								s.next_ckpt_id++
								if slab := s.gdn_milestones.restore_slab_by_hash(chashes[best_k - 1],
									ckpt_id) {
									skip_toks := best_k * ps
									if slab.seq_len == skip_toks && s.ensure_free_pages(best_k) {
										mut new_pids := []int{cap: best_k}
										mut import_ok := true
										for i := 0; i < best_k; i++ {
											pid := s.pt.alloc_page(i == 0) or {
												import_ok = false
												break
											}
											imp_fn(pid, payloads[i]) or {
												s.pt.free_page(pid)
												import_ok = false
												break
											}
											s.pt.pages[pid].phash = want_hashes[i]
											s.pt.pages[pid].tok_count = ps
											new_pids << pid
										}
										if import_ok {
											_, newly_inserted := s.radix_tree.insert_prefix_with_state_tracked(
												req.prompt_tokens[..skip_toks], new_pids, ps, ckpt_id,
												slab.photon_coarse_len)
											if newly_inserted.len > 0 {
												s.pt.pin_pages(newly_inserted)
											}
											for pid in new_pids {
												s.pt.free_page(pid)
											}
											canonical := s.radix_tree.match_prefix_full(
												req.prompt_tokens[..skip_toks], ps)
											attach_pids := if canonical.page_ids.len == best_k {
												canonical.page_ids
											} else {
												new_pids
											}
											mut attached := true
											s.pt.attach_prefix_pages(job_id, attach_pids, skip_toks) or {
												attached = false
											}
											if attached {
												mut restored := true
												rest_fn(gdn_slot, slab.gdn_ptr, slab.ple_ptr,
													slab.slot_id_hist, slab.photon_coarse_len) or {
													restored = false
												}
												if restored {
													page_ids = attach_pids.clone()
													initial_seq = skip_toks
													s.radix_prefix_hits++
													stdatomic.add_i64(&s.radix_prefix_tokens, skip_toks)
												} else {
													s.pt.free_sequence(job_id)
												}
											}
										} else {
											for pid in new_pids {
												s.pt.free_page(pid)
											}
											s.gdn_milestones.evict_slot(ckpt_id)
										}
									} else {
										s.gdn_milestones.evict_slot(ckpt_id)
									}
								}
							}
						}
					}
				}
			}
		}
		if initial_seq == 0 && has_prefix_match {
			if rest_fn := s.on_restore_milestone {
				m := matched_prefix
				mut skip_toks := if m.matched_tokens < m.gdn_matched_tokens {
					m.matched_tokens
				} else {
					m.gdn_matched_tokens
				}
				skip_toks = (skip_toks / ps) * ps
				max_skip := ((req.prompt_tokens.len - 1) / ps) * ps
				if skip_toks > max_skip {
					skip_toks = max_skip
				}
				if skip_toks > 0 && m.gdn_checkpoint_id >= 0 {
					num_pages := contracts.kv_page_index_bound(skip_toks, ps)
					if num_pages > 0 && num_pages <= m.page_ids.len && num_pages <= m.node_indices.len
						&& num_pages <= m.offloaded_hashes.len {
						if slab := s.gdn_milestones.get_slot(m.gdn_checkpoint_id) {
							if slab.seq_len == skip_toks {
								mut off_pos := []int{}
								mut need_hashes := []u64{}
								for i := 0; i < num_pages; i++ {
									if m.page_ids[i] < 0 && m.offloaded_hashes[i] != 0 {
										off_pos << i
										need_hashes << m.offloaded_hashes[i]
									}
								}
								mut prefix_pids := m.page_ids[..num_pages].clone()
								mut all_vram_ok := true
								if need_hashes.len > 0 {
									all_vram_ok = false
									if imp_fn := s.on_import_kv_page {
										payloads, _, _ := s.pt.load_offloaded_prefix_pages_batch(need_hashes)
										mut all_present := payloads.len == need_hashes.len
										if all_present {
											for p in payloads {
												if p.len == 0 {
													all_present = false
													break
												}
											}
										}
										if !all_present {
											for k := off_pos.len - 1; k >= 0; k-- {
												if k >= payloads.len || payloads[k].len == 0 {
													s.radix_tree.drop_offloaded_node(m.node_indices[off_pos[k]])
												}
											}
										} else {
											for i := 0; i < num_pages; i++ {
												nidx := m.node_indices[i]
												if nidx > 0 && nidx < s.radix_tree.nodes.len {
													s.radix_tree.nodes[nidx].ref_count++
												}
											}
											have_pages := s.ensure_free_pages(need_hashes.len)
											mut promoted_pids := []int{cap: need_hashes.len}
											mut promoted_nidxs := []int{cap: need_hashes.len}
											mut promoted_ok := have_pages
											if promoted_ok {
												for k, pos in off_pos {
													new_pid := s.pt.alloc_page(pos == 0) or {
														promoted_ok = false
														break
													}
													imp_fn(new_pid, payloads[k]) or {
														s.pt.free_page(new_pid)
														promoted_ok = false
														break
													}
													s.pt.pages[new_pid].phash = need_hashes[k]
													s.pt.pages[new_pid].tok_count = ps
													promoted_pids << new_pid
													promoted_nidxs << m.node_indices[pos]
													prefix_pids[pos] = new_pid
												}
											}
											for i := 0; i < num_pages; i++ {
												nidx := m.node_indices[i]
												if nidx > 0 && nidx < s.radix_tree.nodes.len
													&& s.radix_tree.nodes[nidx].ref_count > 0 {
													s.radix_tree.nodes[nidx].ref_count--
												}
											}
											if promoted_ok {
												for k := 0; k < promoted_pids.len; k++ {
													s.radix_tree.promote_node_to_vram(promoted_nidxs[k],
														promoted_pids[k])
												}
												all_vram_ok = true
											} else {
												for pid in promoted_pids {
													s.pt.free_page(pid)
												}
											}
										}
									}
								}
								if all_vram_ok {
									mut attached := true
									s.pt.attach_prefix_pages(job_id, prefix_pids, skip_toks) or {
										attached = false
									}
									if attached {
										mut restored := true
										rest_fn(gdn_slot, slab.gdn_ptr, slab.ple_ptr, slab.slot_id_hist,
											slab.photon_coarse_len) or {
											restored = false
										}
										if restored {
											page_ids = prefix_pids.clone()
											initial_seq = skip_toks
											s.radix_prefix_hits++
											stdatomic.add_i64(&s.radix_prefix_tokens, skip_toks)
											ckpt_nidx := m.node_indices[num_pages - 1]
											if ckpt_nidx > 0 && ckpt_nidx < s.radix_tree.nodes.len
												&& s.radix_tree.nodes[ckpt_nidx].alive {
												s.radix_tree.nodes[ckpt_nidx].reuse_hits++
											}
										} else {
											s.pt.free_sequence(job_id)
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	mut sam := draft.new_replay_sam(draft.default_sam_window)
	mut sidx := draft.new_suffix_index(cfg.hybrid_tokens)
	mut tokens := req.prompt_tokens.clone()
	mut prompt_left := tokens.len
	mut sam_ingested := 0
	if initial_seq > 0 && initial_seq < tokens.len {
		// Prefix covered by CoW snapshot; only remaining tail needs prefill
		sam_start := if sam.max_window > 0 && initial_seq > sam.max_window {
			initial_seq - sam.max_window
		} else {
			0
		}
		for i := sam_start; i < initial_seq; i++ {
			sam.extend(tokens[i])
		}
		sam_ingested = initial_seq
		sidx.update(tokens[..initial_seq])
		prompt_left = tokens.len - initial_seq
	}

	passes := if req.loop_passes in [1, 2] { req.loop_passes } else { cfg.loop_passes }
	eff_thinking := match cfg.default_enable_thinking {
		'true' { true }
		'false' { false }
		else { req.enable_thinking }
	}
	mut parked_leader := -1
	mut parked_until := i64(0)
	if !req.disable_prefix_cache && req.snapshot_id < 0 && prompt_left > 0 {
		pf_hash, pf_target := compute_prefix_fill_key(tokens, ps, req.prefix_hash)
		min_gap := if s.prefix_coalesce_min_gap > 0 { s.prefix_coalesce_min_gap } else { ps }
		if pf_target >= ps && pf_target - initial_seq >= min_gap {
			now_ms := time.now().unix_milli()
			if leader_id := s.find_in_flight_leader(req.prefix_hash, pf_hash, initial_seq, now_ms) {
				parked_leader = leader_id
				wait_ms := if s.prefix_wait_ms > 0 { s.prefix_wait_ms } else { i64(250) }
				parked_until = now_ms + wait_ms
				s.prefix_coalesce_parks++
			} else {
				s.register_in_flight_prefix(job_id, req.prefix_hash, pf_hash, pf_target, now_ms)
			}
		}
	}

	s.jobs << Job{
		id: job_id
		prompt_left: prompt_left
		is_generating: prompt_left == 0
		seq_len: initial_seq
		tokens: tokens
		bandit: draft.new_replay_bandit(cfg.hybrid_tokens)
		suffix_idx: sidx
		sam: sam
		gdn_state: gdn_state
		gdn_slot: gdn_slot
		page_ids: page_ids
		max_new_tokens: if req.max_new_tokens > 0 { req.max_new_tokens } else { 128 }
		temperature: req.temperature
		top_p: req.top_p
		rep_penalty: if req.rep_penalty > 0.0 { req.rep_penalty } else { 1.0 }
		stop_tokens: req.stop_tokens.clone()
		snapshot_id: req.snapshot_id
		enable_thinking: eff_thinking
		loop_passes: passes
		reserved_pages: req.reserved_pages
		max_context_tokens: req.max_context_tokens
		disable_prefix_cache: req.disable_prefix_cache
		checkpoint_positions: req.checkpoint_positions.clone()
		prefill_ingested: initial_seq
		sam_ingested: sam_ingested
		prefix_synced_len: initial_seq
		priority: req.priority
		prefix_hash: req.prefix_hash
		parked_leader_job_id: parked_leader
		parked_until_ms: parked_until
	}
	return job_id
}

fn compute_prefix_fill_key(tokens []u32, ps int, salt_hash u64) (u64, int) {
	if ps <= 0 || tokens.len <= ps {
		return 0, 0
	}
	target_len := ((tokens.len - 1) / ps) * ps
	if target_len < ps {
		return 0, 0
	}
	mut h := u64(14695981039346656037) ^ salt_hash
	for i := 0; i < target_len; i++ {
		h ^= u64(tokens[i])
		h *= u64(1099511628211)
	}
	if h == 0 {
		h = 1
	}
	return h, target_len
}

fn (s &Scheduler) is_leader_prefilling(job_id int) bool {
	for j in s.jobs {
		if j.id == job_id {
			return !j.cancelled && !j.faulted && !j.finished && j.prompt_left > 0
		}
	}
	return false
}

fn (s &Scheduler) find_in_flight_leader(salt_hash u64, prefix_hash u64, have_len int, now_ms i64) ?int {
	min_gap := if s.prefix_coalesce_min_gap > 0 { s.prefix_coalesce_min_gap } else { 256 }
	max_age := if s.prefix_wait_ms > 0 { s.prefix_wait_ms * 4 } else { i64(1000) }
	for f in s.in_flight_prefixes {
		if f.salt_hash == salt_hash && f.prefix_hash == prefix_hash
			&& f.target_len - have_len >= min_gap && now_ms - f.started_ms <= max_age
			&& s.is_leader_prefilling(f.job_id) {
			return f.job_id
		}
	}
	return none
}

fn (mut s Scheduler) register_in_flight_prefix(job_id int, salt_hash u64, prefix_hash u64, target_len int, now_ms i64) {
	for i := 0; i < s.in_flight_prefixes.len; i++ {
		if s.in_flight_prefixes[i].job_id == job_id {
			s.in_flight_prefixes[i].salt_hash = salt_hash
			s.in_flight_prefixes[i].prefix_hash = prefix_hash
			s.in_flight_prefixes[i].target_len = target_len
			s.in_flight_prefixes[i].started_ms = now_ms
			return
		}
	}
	s.in_flight_prefixes << InFlightPrefixFill{
		job_id:      job_id
		salt_hash:   salt_hash
		prefix_hash: prefix_hash
		target_len:  target_len
		started_ms:  now_ms
	}
}

fn (mut s Scheduler) complete_in_flight_prefix(leader_job_id int) {
	mut kept := []InFlightPrefixFill{cap: s.in_flight_prefixes.len}
	for f in s.in_flight_prefixes {
		if f.job_id != leader_job_id {
			kept << f
		}
	}
	s.in_flight_prefixes = kept
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].parked_leader_job_id == leader_job_id {
			s.jobs[i].parked_leader_job_id = -1
			s.jobs[i].parked_until_ms = 0
		}
	}
}

pub fn (s &Scheduler) is_job_parked_on_prefix(job_id int) bool {
	for j in s.jobs {
		if j.id == job_id {
			return j.parked_leader_job_id >= 0
		}
	}
	return false
}

pub fn (s &Scheduler) active_in_flight_prefixes() int {
	return s.in_flight_prefixes.len
}

pub fn (mut s Scheduler) cancel_request(id int) bool {
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].id == id {
			s.release_job_resources(s.jobs[i])
			s.jobs[i].cancelled = true
			s.jobs[i].finished = true
			s.jobs[i].finish_reason = 'cancelled'
			s.jobs.delete(i)
			s.cancelled_jobs++
			return true
		}
	}
	return false
}

pub fn (mut s Scheduler) preempt_job(id int) ! {
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].id == id {
			mut victim := s.jobs[i]
			victim.gdn_state.stash_checkpoint(id)
			victim.gdn_state.stage_discard()
			s.gdn_milestones.save_with_id(id, victim.gdn_state.conv_state,
				victim.gdn_state.ssm_state, victim.seq_len, unsafe { nil }, false)
			for pid in victim.page_ids {
				if pid >= 0 && pid < s.pt.pages.len && s.pt.pages[pid].ref_count == 1
					&& s.pt.pages[pid].state != .fp16_sink {
					if s.pt.disk_tier != unsafe { nil } {
						s.pt.demote_to_disk(pid) or {}
					} else {
						s.pt.demote_to_ram(pid) or {}
					}
				}
			}
			// Real preemption: remove victim from s.jobs and release its VRAM pages + GDN slot.
			s.jobs.delete(i)
			s.release_job_resources(victim)
			s.preemptions++
			s.admission_hint = 2
			return
		}
	}
	return error('unknown job ${id}')
}

fn (mut s Scheduler) release_job_resources(j Job) {
	s.complete_in_flight_prefix(j.id)
	s.pt.free_sequence(j.id)
	if j.gdn_slot >= 0 {
		s.gdn_mgr.free_slot(j.gdn_slot) or {}
	}
}

fn (mut s Scheduler) borrow_side_lane_slot(borrower_job_id int, utility_prompt int, utility_max_new int) !BorrowedSlotLease {
	for i := 0; i < s.jobs.len; i++ {
		if !s.jobs[i].finished && !s.jobs[i].cancelled && !s.jobs[i].faulted
			&& s.jobs[i].gdn_slot >= 0 {
			return s.side_lane.borrow_slot(mut s.jobs[i], borrower_job_id, utility_prompt,
				utility_max_new)
		}
	}
	s.side_lane.rejects_total++
	return error('no active job available for side-lane slot borrow')
}

fn (mut s Scheduler) restore_side_lane_slot() !BorrowedSlotLease {
	if !s.side_lane.active_lease.active {
		return error('no active side-lane borrow lease')
	}
	owner_id := s.side_lane.active_lease.owner_job_id
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].id == owner_id {
			return s.side_lane.restore_slot(mut s.jobs[i])
		}
	}
	return error('borrowed owner job ${owner_id} no longer present')
}

pub fn (mut s Scheduler) next_prefill_batch() ([]int, int) {
	cfg := s.cfg_store.snapshot()
	return s.next_prefill_batch_with_cfg(cfg)
}

pub fn (mut s Scheduler) next_prefill_batch_with_cfg(cfg config.RuntimeConfig) ([]int, int) {
	mut chunk := cfg.chunk_size
	if s.admission_hint > 0 {
		s.admission_hint--
		chunk = if cfg.page_size < chunk { cfg.page_size } else { chunk }
	}
	now_ms := time.now().unix_milli()
	mut prefilling := []int{}
	mut active_decodes := 0
	mut max_pre_prompt := 0
	for i := 0; i < s.jobs.len; i++ {
		mut j := &s.jobs[i]
		if j.cancelled || j.faulted || j.finished || s.side_lane.is_owner_borrowed(j.id) {
			continue
		}
		if j.prompt_left > 0 {
			if j.parked_leader_job_id >= 0 {
				if now_ms >= j.parked_until_ms || !s.is_leader_prefilling(j.parked_leader_job_id) {
					j.parked_leader_job_id = -1
					j.parked_until_ms = 0
				} else {
					continue
				}
			}
			prefilling << j.id
			if j.prompt_left > max_pre_prompt {
				max_pre_prompt = j.prompt_left
			}
		} else if j.is_generating {
			active_decodes++
		}
	}
	has_gen := active_decodes > 0
	if prefilling.len == 0 {
		s.prefill_chunk_streak = 0
		s.decode_age_steps = 0
		return []int{}, chunk
	}
	if s.cohort_fair_enabled && has_gen {
		decode_dur_ms := if s.last_step_ms > 1.0 { f64(s.last_step_ms) } else { 10.0 }
		prefill_dur_ms := decode_dur_ms + f64(chunk) * 0.01
		cur_price := s.service_price.price()
		eff_age := if s.decode_age_steps > 0 {
			f64(s.decode_age_steps)
		} else if cur_price > 2.0 {
			1.0
		} else {
			0.0
		}
		decode_cand := cognition.CohortCandidate{
			cohort_id:        0
			expected_value:   f64(active_decodes)
			duration_ms:      decode_dur_ms
			decode_age_price: 0.0
		}
		prefill_cand := cognition.CohortCandidate{
			cohort_id:        1
			expected_value:   f64(active_decodes) + f64(chunk) / 64.0
			duration_ms:      prefill_dur_ms
			decode_age_price: cur_price * 0.005 * eff_age
		}
		best_cohort := cognition.select_best_cohort([decode_cand, prefill_cand]) or { 1 }
		if best_cohort == 0 {
			s.decode_age_steps = 0
			s.cohort_prefill_yields++
			return []int{}, chunk
		}
		s.decode_age_steps++
	} else {
		s.decode_age_steps = 0
	}
	// D8-02: Time-share decode-debt yielding and short-prompt interval coalescing.
	if s.time_share.should_yield_prefill(active_decodes) {
		return []int{}, chunk
	}
	if s.time_share.should_coalesce_short_prefill(prefilling.len, max_pre_prompt, active_decodes) {
		return []int{}, chunk
	}
	if has_gen && cfg.prefill_yield_chunks > 0 {
		if s.prefill_chunk_streak >= cfg.prefill_yield_chunks {
			s.prefill_chunk_streak = 0
			return []int{}, chunk
		}
		s.prefill_chunk_streak++
	} else {
		s.prefill_chunk_streak = 0
	}
	if s.ecu_chunk_scale > 0.0 && s.ecu_chunk_scale < 1.0 {
		scaled := int(f32(chunk) * s.ecu_chunk_scale)
		chunk = if scaled >= 64 { scaled } else { 64 }
	}
	if s.pf_auto_enabled && s.pt != unsafe { nil } {
		auto_c := pf_auto(max_pre_prompt, active_decodes, s.pt.free_list.len, cfg.page_size,
			64, chunk)
		if auto_c > 0 && auto_c < chunk {
			chunk = auto_c
		}
	}
	chunk = s.time_share.apply_window_cap(chunk, active_decodes)
	dg_verdict := s.dispatch_guard.check_dispatch(active_decodes + prefilling.len, 0, chunk)
	if dg_verdict.allowed && dg_verdict.clamped_prefill > 0 && dg_verdict.clamped_prefill < chunk {
		chunk = dg_verdict.clamped_prefill
	}
	if cfg.sloweave_target_itl_ms > 0 {
		s.slo_weave.target_itl_ms = f32(cfg.sloweave_target_itl_ms)
		s.slo_weave.max_chunk = if has_gen && cfg.shared_chunk_size > 0 && cfg.shared_chunk_size < cfg.chunk_size {
			cfg.shared_chunk_size
		} else {
			cfg.chunk_size
		}
		s.slo_weave.min_chunk = if cfg.shared_chunk_size >= 1024 {
			1024
		} else if cfg.shared_chunk_size >= 64 {
			cfg.shared_chunk_size
		} else {
			64
		}
		mut sw_chunk := s.slo_weave.adaptive_chunk_size(active_decodes, s.last_step_ms, s.streams_row_cap)
		if cfg.page_size > 0 && sw_chunk >= cfg.page_size {
			sw_chunk = (sw_chunk / cfg.page_size) * cfg.page_size
		}
		if sw_chunk > 0 && sw_chunk < chunk {
			chunk = sw_chunk
		}
	}
	// Pick batch BEFORE dividing streams_row_cap so shared-chunk single-job
	// dispatch does not get divided by the total number of waiting prefill jobs.
	mut batch := prefilling
	if has_gen && cfg.shared_chunk_size < cfg.chunk_size {
		if cfg.shared_chunk_size < chunk {
			chunk = cfg.shared_chunk_size
		}
		idx := s.prefill_rot % prefilling.len
		s.prefill_rot++
		batch = [prefilling[idx]]
	}
	if s.streams_row_cap > 0 && batch.len > 0 {
		mut per_job := s.streams_row_cap / batch.len
		if per_job < 1 {
			per_job = 1
		}
		if per_job < chunk {
			chunk = per_job
		}
	}
	return batch, chunk
}

// Preserved signature used by truth conformance.
pub fn (mut s Scheduler) step(mtp_short []u32, simulated_accept int) StepSummary {
	cfg := s.cfg_store.snapshot()
	pre_ids, chunk := s.next_prefill_batch()
	for mut j in s.jobs {
		if j.id in pre_ids && j.prompt_left > 0 {
			take := if j.prompt_left < chunk { j.prompt_left } else { chunk }
			j.prompt_left -= take
			j.seq_len += take
			if j.prompt_left == 0 {
				j.is_generating = true
				if !j.disable_prefix_cache {
					_, inserted := s.radix_tree.insert_prefix_with_state_tracked(j.tokens[..j.prefill_ingested],
						j.page_ids, cfg.page_size, -1, 0)
					if inserted.len > 0 {
						s.pt.pin_pages(inserted)
					}
				}
			}
		}
	}
	eff_replay_max := if cfg.replay_max_tokens > 1023 {
		1023
	} else {
		cfg.replay_max_tokens
	}
	rcfg := draft.ReplayConfig{
		hybrid_tokens: cfg.hybrid_tokens
		max_tokens: eff_replay_max
		gate_rounds: cfg.replay_gate_rounds
		relax_veto: cfg.replay_relax_veto
		skip_mtp: cfg.replay_skip_mtp
		batch_cap: cfg.replay_batch_cap
		ramp_cap: cfg.replay_ramp_cap
		hyst: cfg.replay_hyst
		anchor_chunk: cfg.replay_anchor_chunk
	}
	mut dec_n := 0
	mut replay_n := 0
	for j in s.jobs {
		if j.is_generating {
			dec_n++
			if j.bandit.streak >= rcfg.gate_rounds {
				replay_n++
			}
		}
	}
	skip_mtp := rcfg.skip_mtp && dec_n > 0 && replay_n == dec_n
	mut max_w := cfg.draft_tokens
	if skip_mtp {
		max_w = cfg.hybrid_tokens
	}
	for mut j in s.jobs {
		if !j.is_generating {
			continue
		}
		j.gdn_state.stage_begin()
		sm := j.suffix_idx.match_fast(j.tokens, rcfg.max_tokens)
		w := if sm.matched >= cfg.hybrid_tokens {
			j.bandit.target_width(rcfg, sm.matched, replay_n, dec_n)
		} else {
			cfg.draft_tokens
		}
		if w > max_w {
			max_w = w
		}
		acc := if simulated_accept < w { simulated_accept } else { w }
		if sm.matched >= cfg.hybrid_tokens && j.bandit.mtp_agrees(rcfg, mtp_short, sm.draft, sm.matched) {
			j.bandit.observe(rcfg, w, acc)
		}
		if acc > 0 {
			j.gdn_state.stage_commit(acc)
		} else {
			j.gdn_state.stage_discard()
		}
		if j.tokens.len >= 2 {
			s.store.insert(u64(j.tokens[j.tokens.len - 2]), j.tokens[j.tokens.len - 1])
		}
	}
	total_rows := dec_n * (max_w + 1)
	bucket := if s.recovery.is_eager_fallback() {
		0
	} else {
		select_graph_bucket(total_rows, cfg.graph_buckets)
	}
	s.last_graph_bucket = bucket
	return StepSummary{
		prefill_jobs: pre_ids
		prefill_toks: if pre_ids.len > 0 { chunk } else { 0 }
		decode_jobs: dec_n
		graph_bucket: bucket
		draft_width: max_w
		skipped_mtp: skip_mtp
	}
}

fn (s &Scheduler) dry_run_mtp_predict(tokens []u32, count int) []u32 {
	if count <= 0 || tokens.len == 0 {
		return []u32{}
	}
	mut out := []u32{cap: count}
	mut prev := tokens[tokens.len - 1]
	for _ in 0 .. count {
		next_t := u32((u64(prev) + 1) % 50000)
		out << next_t
		prev = next_t
	}
	return out
}

fn (mut s Scheduler) dry_run_verify(j &Job, draft_tokens []u32) ForwardVerifyOutput {
	mut acc := 0
	max_acc := if s.dry_run_accept_cap >= 0 && s.dry_run_accept_cap < draft_tokens.len {
		s.dry_run_accept_cap
	} else {
		draft_tokens.len
	}
	// Verify against deterministic sequence or stop-token boundary
	for i := 0; i < max_acc; i++ {
		tok := draft_tokens[i]
		acc++
		if tok in j.stop_tokens {
			return ForwardVerifyOutput{
				accepted_count: acc
				next_token: tok
				finished: true
			}
		}
	}
	last := if acc > 0 {
		draft_tokens[acc - 1]
	} else if j.tokens.len > 0 {
		j.tokens[j.tokens.len - 1]
	} else {
		u32(1)
	}
	mut next_tok := u32((u64(last) + 1) % 50000)
	if j.rep_penalty > 1.0 && j.tokens.len > 0 && next_tok == j.tokens[j.tokens.len - 1] {
		s.rep_penalty_hits++
		next_tok = u32((u64(next_tok) + 1) % 50000)
	}
	mtp := s.dry_run_mtp_predict([next_tok], 4)
	return ForwardVerifyOutput{
		accepted_count: acc
		next_token: next_tok
		mtp_tokens: mtp
		finished: next_tok in j.stop_tokens
	}
}

fn (mut j Job) ingest_sam_delta(target_len int) {
	n := if target_len < j.tokens.len { target_len } else { j.tokens.len }
	if n < j.sam_ingested {
		j.sam.reset()
		j.sam_ingested = 0
	}
	if n <= j.sam_ingested {
		return
	}
	mut start := j.sam_ingested
	if j.sam.max_window > 0 && n - start > j.sam.max_window {
		j.sam.reset()
		start = n - j.sam.max_window
	}
	for i := start; i < n; i++ {
		j.sam.extend(j.tokens[i])
	}
	j.sam_ingested = n
}

pub fn (mut s Scheduler) step_batch() ![]StepOutput {
	cfg := s.cfg_store.snapshot()
	return s.step_batch_with_cfg(cfg)
}

pub fn (mut s Scheduler) step_batch_with_cfg(cfg config.RuntimeConfig) ![]StepOutput {
	step_t0 := time.sys_mono_now()
	s.ev_draft.enabled = cfg.ev_draft_enabled
	s.set_adapt_k_enabled(cfg.spec_adapt_k)
	s.set_spec_pv_enabled(cfg.sparse_spec_enabled)
	if s.ecu_sup.enabled && s.ecu_sup.evaluations > 0 {
		s.ecu_chunk_scale = s.ecu_sup.last_verdict.chunk_scale
		s.ecu_max_batch = s.ecu_sup.last_verdict.max_batch_cap
	}
	pre_ids, mut chunk := s.next_prefill_batch_with_cfg(cfg)
	if s.placement_solver.enabled && s.placement_solver.last_solution.feasible
		&& s.placement_solver.last_solution.optimal_chunk > 0
		&& chunk > s.placement_solver.last_solution.optimal_chunk {
		chunk = s.placement_solver.last_solution.optimal_chunk
	}
	ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }

	eff_replay_max := if cfg.replay_max_tokens > 1023 {
		1023
	} else {
		cfg.replay_max_tokens
	}
	rcfg := draft.ReplayConfig{
		hybrid_tokens: cfg.hybrid_tokens
		max_tokens: eff_replay_max
		gate_rounds: cfg.replay_gate_rounds
		relax_veto: cfg.replay_relax_veto
		skip_mtp: cfg.replay_skip_mtp
		batch_cap: cfg.replay_batch_cap
		ramp_cap: cfg.replay_ramp_cap
		hyst: cfg.replay_hyst
		anchor_chunk: cfg.replay_anchor_chunk
	}

	mut dec_n := 0
	mut replay_n := 0
	mut batchable_dec_n := 0
	for j in s.jobs {
		if !j.cancelled && !j.faulted && !j.finished && j.is_generating {
			dec_n++
			if j.bandit.streak >= rcfg.gate_rounds {
				replay_n++
			}
			if !s.side_lane.is_owner_borrowed(j.id) && j.loop_passes == 1
				&& j.forced_draft_tokens.len == 0 {
				batchable_dec_n++
			}
		}
	}
	draft_enabled := cfg.draft_mode != 'off'
		&& (cfg.draft_mode == 'ngram' || cfg.draft_mode == 'dflash' || cfg.draft_tokens > 0 || cfg.mtp_draft_tokens > 0)
	batch_suppress_spec := s.forward_batch_fn != none
		&& (cfg.max_batch_size <= 0 || cfg.max_batch_size >= 2) && batchable_dec_n >= 2
	skip_mtp := (draft_enabled && cfg.draft_mode == 'ngram') || batch_suppress_spec
	if skip_mtp {
		s.mtp_skipped_steps++
	}

	// Estimate graph bucket for this batch step
	dflash_active := cfg.draft_mode == 'dflash' || cfg.dflash_model_dir.len > 0
		|| cfg.draft_model_dir.len > 0
	mut max_w := if !draft_enabled || batch_suppress_spec {
		0
	} else if skip_mtp {
		cfg.hybrid_tokens
	} else if dflash_active && cfg.draft_tokens > cfg.mtp_draft_tokens {
		cfg.draft_tokens
	} else {
		cfg.mtp_draft_tokens
	}
	if draft_enabled && !batch_suppress_spec {
		for j in s.jobs {
			if j.is_generating && j.bandit.cap > max_w {
				max_w = j.bandit.cap
			}
		}
	}
	total_rows := (dec_n + pre_ids.len) * (max_w + 1)
	bucket := if s.recovery.is_eager_fallback() {
		0
	} else {
		select_graph_bucket(total_rows, cfg.graph_buckets)
	}
	s.last_graph_bucket = bucket

	mut outputs := []StepOutput{cap: s.jobs.len}
	mut did_prefill := []bool{len: s.jobs.len}

	// Pass 1: Prefill jobs
	prefill_t0 := time.sys_mono_now()
	mut prefill_toks_step := 0
	for idx := 0; idx < s.jobs.len; idx++ {
		mut j := &s.jobs[idx]
		if j.cancelled || j.faulted || j.finished || s.side_lane.is_owner_borrowed(j.id) {
			continue
		}
		if j.id in pre_ids && j.prompt_left > 0 {
			did_prefill[idx] = true
			aligned_toks := if j.tokens.len > ps { ((j.tokens.len - 1) / ps) * ps } else { 0 }
			mut take := if j.prompt_left < chunk { j.prompt_left } else { chunk }
			start_pos := j.prefill_ingested
			if cfg.uniprefill_keep_ratio >= f32(0.999) && s.on_snapshot_milestone != none && aligned_toks >= ps {
				if start_pos < aligned_toks && start_pos + take > aligned_toks {
					take = aligned_toks - start_pos
				}
				for cp in j.checkpoint_positions {
					if cp > start_pos {
						cp_aligned := ((cp + ps - 1) / ps) * ps
						if cp_aligned >= ps && cp_aligned <= aligned_toks
							&& start_pos < cp_aligned && start_pos + take > cp_aligned {
							take = cp_aligned - start_pos
						}
					}
				}
			}
			end_pos := start_pos + take
			chunk_toks := unsafe { j.tokens[start_pos..end_pos] }
			need_pages := (take + ps - 1) / ps + 1
			s.ensure_free_pages(need_pages)
			j.page_ids = s.pt.append_tokens_kv(j.id, chunk_toks) or {
				outputs << s.fault_job(idx, 'prefill_kv', err.msg(), bucket)
				continue
			}
			j.gdn_state.advance_tokens(chunk_toks)
			if fwd := s.forward_fn {
				_ = fwd(ForwardVerifyInput{
					job_id: j.id
					gdn_slot: j.gdn_slot
					prefix: unsafe { j.tokens[..end_pos] }
					draft_tokens: []u32{}
					is_prefill: true
					prefill_len: take
					prefill_synced_len: j.prefix_synced_len
					prefill_has_more: end_pos < j.tokens.len
					loop_passes: j.loop_passes
				}) or {
					outputs << s.fault_job(idx, 'prefill_forward', err.msg(), bucket)
					continue
				}
			}
			// Greedy freeze: temperature==0 requests must not mutate the shared
			// n-gram store, so greedy text stays independent of store history.
			if cfg.gs_mmap_enabled && j.temperature != 0 {
				s.store.ingest_sequence(chunk_toks)
			}
			if j.temperature != 0 {
				if s.suffix_drafter.nodes.len >= draft.suffix_tree_max_nodes {
					s.suffix_drafter.reset()
				}
				s.suffix_drafter.ingest(chunk_toks)
			}
			prev_ingested := start_pos
			j.prefill_ingested = end_pos
			j.prompt_left -= take
			j.seq_len += take
			s.total_prefill_tokens += u64(take)
			prefill_toks_step += take
			if !j.disable_prefix_cache && cfg.uniprefill_keep_ratio >= f32(0.999) {
				if snap_fn := s.on_snapshot_milestone {
					snap_toks := j.prefill_ingested
					if snap_toks >= ps && snap_toks <= aligned_toks && (snap_toks % ps) == 0 {
						mut hit_cp := false
						for cp in j.checkpoint_positions {
							if cp <= snap_toks && cp > prev_ingested {
								hit_cp = true
								break
							}
						}
						should_snap_interval := hit_cp
							|| cfg.recurrent_checkpoint_interval_pp <= 0
							|| j.prompt_left <= cfg.chunk_size
							|| (snap_toks == aligned_toks && j.prompt_left <= 2 * cfg.chunk_size)
							|| (snap_toks % cfg.recurrent_checkpoint_interval_pp) == 0
							|| j.prompt_left == 0
						if should_snap_interval {
							aligned_pages := contracts.kv_page_index_bound(snap_toks, ps)
							if aligned_pages > 0 && aligned_pages <= j.page_ids.len {
								existing := s.radix_tree.match_prefix_full(j.tokens[..snap_toks], ps)
								already_cached := existing.page_ids.len == aligned_pages
									&& existing.gdn_checkpoint_id >= 0
									&& s.gdn_milestones.contains(existing.gdn_checkpoint_id)
								if !already_cached {
									ckpt_id := s.next_ckpt_id
									s.next_ckpt_id++
									if mut slab := s.gdn_milestones.alloc_slot(ckpt_id, snap_toks,
										[]i64{}, 0) {
										if s.gdn_milestones.last_evicted_ckpt >= 0
											&& !s.gdn_milestones.contains(s.gdn_milestones.last_evicted_ckpt) {
											s.radix_tree.clear_gdn_checkpoint(s.gdn_milestones.last_evicted_ckpt)
										}
										if hist, plen := snap_fn(j.gdn_slot, slab.gdn_ptr, slab.ple_ptr) {
											slab.slot_id_hist = hist
											slab.photon_coarse_len = plen
											prefix_pages := unsafe { j.page_ids[..aligned_pages] }
											_, newly_inserted := s.radix_tree.insert_prefix_with_state_tracked(
												j.tokens[..snap_toks], prefix_pages, ps, ckpt_id, plen)
											if newly_inserted.len > 0 {
												s.pt.pin_pages(newly_inserted)
											}
										} else {
											s.gdn_milestones.evict_slot(ckpt_id)
										}
									}
								}
							}
						}
					}
				}
			}
			if j.prompt_left == 0 {
				j.ingest_sam_delta(j.prefill_ingested)
				j.suffix_idx.update(j.tokens[..j.prefill_ingested])
				j.is_generating = true
				s.complete_in_flight_prefix(j.id)
				if !j.disable_prefix_cache && cfg.uniprefill_keep_ratio >= f32(0.999)
					&& s.on_snapshot_milestone == none {
					_, newly_inserted := s.radix_tree.insert_prefix_with_state_tracked(
						j.tokens[..j.prefill_ingested], j.page_ids, ps, -1, 0)
					if newly_inserted.len > 0 {
						s.pt.pin_pages(newly_inserted)
					}
				}
			}
			outputs << StepOutput{
				job_id: j.id
				prefill_toks: take
				graph_bucket: bucket
			}
		}
	}

	prefill_ns := if prefill_toks_step > 0 { time.sys_mono_now() - prefill_t0 } else { i64(0) }
	if prefill_toks_step > 0 {
		pf_us := f64(prefill_ns) / 1000.0
		s.stage_prof.record_stage('prefill_step', pf_us, prefill_toks_step)
		s.kernel_cov.record_kernel_launch('prefill_batch', prefill_toks_step, pf_us)
	}

	// Pass 2a: Prepare decode jobs (propose -> merge -> speculative KV/GDN advance)
	decode_t0 := time.sys_mono_now()
	mut decode_toks_step := 0
	mut preps := []DecodePrep{cap: dec_n}
	for idx := 0; idx < s.jobs.len; idx++ {
		if did_prefill[idx] {
			continue
		}
		mut j := &s.jobs[idx]
		if j.cancelled || j.faulted || j.finished || !j.is_generating
			|| s.side_lane.is_owner_borrowed(j.id) {
			continue
		}

		// Enforce per-request context limit before proposing/decoding.
		ctx_limit := if j.max_context_tokens > 0 && j.max_context_tokens < cfg.max_seq_len { j.max_context_tokens } else { cfg.max_seq_len }
		if j.seq_len >= ctx_limit {
			j.finished = true
			j.finish_reason = 'length'
			s.completed_jobs++
			s.release_job_resources(*j)
			outputs << StepOutput{
				job_id: j.id
				finished: true
				finish_reason: 'length'
				graph_bucket: bucket
			}
			continue
		}

		// Decode phase: propose -> merge -> speculative KV/GDN advance -> verify -> accept/rewind
		mut draft_tokens := []u32{}
		mut used_replay := false
		mut used_template := false
		mut draft_source := draft.DraftSource.none
		mut job_bypass_mtp := false
		mut replay_matched := 0
		if j.forced_draft_tokens.len > 0 {
			draft_tokens = j.forced_draft_tokens.clone()
			j.forced_draft_tokens = []u32{}
			draft_source = .replay
		} else if draft_enabled && batch_suppress_spec && j.loop_passes == 1 {
			// Multi-lane decode: batch normal lanes into one forward_batch_fn call
			// instead of serializing per-lane speculation. Only peel off a lane for
			// proven high-confidence long literal context replay (>= 16 matched tokens),
			// routed through target_width / effective_replay_cap / merge_drafts.
			j.ingest_sam_delta(j.tokens.len)
			if cfg.suffix_replay_enabled {
				min_match := if j.bandit.streak >= rcfg.gate_rounds {
					cfg.hybrid_tokens
				} else {
					12
				}
				mut sm := draft.SuffixMatch{}
				if j.sam.follow_pos >= 0 && j.tokens.len >= 4 {
					recent_start := if j.tokens.len > 128 { j.tokens.len - 128 } else { 0 }
					sm = j.sam.match_sticky_follow(j.tokens[recent_start..], rcfg.max_tokens)
				}
				if sm.matched < min_match {
					sm = j.sam.match_suffix_sam_tiled_seeded(min_match, rcfg.max_tokens)
				}
				if sm.matched < min_match {
					sm = j.suffix_idx.match_fast(j.tokens, rcfg.max_tokens)
					if sm.matched >= min_match && sm.match_pos >= 0 {
						j.sam.seed_follow(sm.match_pos)
					}
				}
				if sm.matched >= min_match && sm.draft.len > 0 {
					peel_w := j.bandit.target_width(rcfg, sm.matched, replay_n, dec_n)
					policy_ok := s.spec_ctrl.should_select_suffix(sm.matched, peel_w, dec_n)
					peel_state := draft.RowDraftState{
						row_id: idx
						bandit: j.bandit
						cfg: rcfg
						gs_mtp_ride: false
						gs_union: false
						matched: sm.matched
						n_replay_rows: replay_n
						total_rows: dec_n
						replay_cap: j.bandit.cap
						replay_streak: j.bandit.streak
						replay_ramp_cap: cfg.replay_ramp_cap
						replay_relax_veto: cfg.replay_relax_veto
						replay_batch_cap: cfg.replay_batch_cap
						replay_skip_mtp: cfg.replay_skip_mtp
						suffix_policy_active: policy_ok
					}
					peel_mtp := if s.forward_fn != none { j.last_mtp_tokens } else { []u32{} }
					merged_peel := draft.merge_drafts(peel_mtp, []u32{}, sm.draft, peel_state)
					if merged_peel.used_replay && merged_peel.tokens.len > 0 {
						draft_tokens = merged_peel.tokens
						used_replay = true
						draft_source = merged_peel.source
						replay_matched = sm.matched
					}
				}
			}
		} else if draft_enabled {
			if j.adapt_bypass_steps > 0 {
				j.adapt_bypass_steps--
				job_bypass_mtp = true
			}
			j.ingest_sam_delta(j.tokens.len)
			mut sm := draft.SuffixMatch{}
			mut sticky_relock := false
			if cfg.suffix_replay_enabled {
				if j.sam.follow_pos >= 0 && j.tokens.len >= 4 {
					recent_start := if j.tokens.len > 128 { j.tokens.len - 128 } else { 0 }
					sm = j.sam.match_sticky_follow(j.tokens[recent_start..], rcfg.max_tokens)
					if sm.matched >= 4 && sm.draft.len > 0 && j.sam.follow_streak >= 1 {
						sticky_relock = true
					}
				}
				if !sticky_relock && sm.matched < cfg.hybrid_tokens {
					sm = j.sam.match_suffix_sam_tiled_seeded(cfg.hybrid_tokens, rcfg.max_tokens)
				}
				if !sticky_relock && sm.matched < cfg.hybrid_tokens {
					sm = j.suffix_idx.match_fast(j.tokens, rcfg.max_tokens)
					if sm.matched >= cfg.hybrid_tokens && sm.match_pos >= 0 {
						j.sam.seed_follow(sm.match_pos)
					}
				}
			}
			replay_matched = sm.matched
			mtp_cand := if skip_mtp || job_bypass_mtp {
				[]u32{}
			} else if s.forward_fn != none {
				j.last_mtp_tokens
			} else {
				s.dry_run_mtp_predict(j.tokens, cfg.mtp_draft_tokens)
			}
			min_gs := if cfg.min_gs_draft_len > 0 { cfg.min_gs_draft_len } else { 3 }
			mut has_gs_multitok_match := false
			if cfg.gs_mmap_enabled && j.tokens.len >= min_gs {
				for k in draft.gs_ladder {
					if k >= min_gs && j.tokens.len >= k {
						if _ := s.store.lookup(draft.ngram_key(j.tokens, k)) {
							has_gs_multitok_match = true
							break
						}
					}
				}
			}
			mut gs_cand := []u32{}
			if cfg.gs_mmap_enabled && (has_gs_multitok_match || (cfg.gs_union && mtp_cand.len > 0)) {
				raw_gs := s.store.predict_chain(j.tokens, cfg.hybrid_tokens)
				if raw_gs.len >= min_gs
					&& (has_gs_multitok_match || (mtp_cand.len > 0 && raw_gs[0] == mtp_cand[0])) {
					gs_cand = raw_gs.clone()
				}
			}
			suffix_w := if sm.matched >= cfg.hybrid_tokens {
				j.bandit.target_width(rcfg, sm.matched, replay_n, dec_n)
			} else {
				0
			}
			policy_ok := suffix_w > 0 && s.spec_ctrl.should_select_suffix(sm.matched, suffix_w, dec_n)
			row_state := draft.RowDraftState{
				row_id: idx
				bandit: j.bandit
				cfg: rcfg
				gs_mtp_ride: cfg.gs_mtp_ride
				gs_union: cfg.gs_union
				matched: sm.matched
				n_replay_rows: replay_n
				total_rows: dec_n
				replay_cap: j.bandit.cap
				replay_streak: j.bandit.streak
				replay_ramp_cap: cfg.replay_ramp_cap
				replay_relax_veto: cfg.replay_relax_veto
				replay_batch_cap: cfg.replay_batch_cap
				replay_skip_mtp: cfg.replay_skip_mtp
				suffix_policy_active: policy_ok
				sticky_relock_active: sticky_relock
			}
			merged := draft.merge_drafts(mtp_cand, gs_cand, sm.draft, row_state)
			draft_tokens = merged.tokens
			used_replay = merged.used_replay
			draft_source = merged.source
			if s.digit_vocab_map.ready && cfg.suffix_replay_enabled {
				tpl_draft := j.tpl_extrap.try_propose_over_replay(j.tokens, &s.digit_vocab_map, mtp_cand, draft_tokens, used_replay, j.bandit.full_copy_streak, eff_replay_max)
				if tpl_draft.len > 0 {
					draft_tokens, used_replay, used_template, draft_source = tpl_draft.clone(), true, true, .replay
					s.template_hits++
				}
			}
			if !used_replay && !used_template && draft_tokens.len > 0 && cfg.suffix_replay_enabled {
				vtail_cap := if eff_replay_max >= 31 { 31 } else { 15 }
				draft_tokens = draft.splice_virtual_tail_suffix(j.tokens, draft_tokens, &j.sam, vtail_cap)
			}
			if sm.draft.len == 0 && gs_cand.len == 0 && draft_tokens.len == 0 {
				st_cand := s.suffix_drafter.draft(j.tokens, cfg.hybrid_tokens, 0.5)
				if st_cand.len > 0 {
					draft_tokens = st_cand.clone()
				}
			}
			is_dflash := cfg.draft_mode == 'dflash'
			if draft_tokens.len > 0 && !used_replay {
				if !is_dflash || (s.spec_ctrl.observations >= 16 && s.spec_ctrl.q.len > 0 && s.spec_ctrl.q[0] < 0.15) {
					has_lkp := sm.draft.len > 0 || gs_cand.len > 0
					lkp_len := if sm.draft.len > gs_cand.len { sm.draft.len } else { gs_cand.len }
					spec_dec := if j.temperature == 0 {
						s.spec_ctrl.recommend_deterministic(dec_n, has_lkp, lkp_len)
					} else {
						s.spec_ctrl.recommend(dec_n, has_lkp, lkp_len)
					}
					if spec_dec.policy == .plain && draft_tokens.len > 1 {
						draft_tokens = draft_tokens[..1]
					} else if spec_dec.draft_width > 0 && spec_dec.draft_width < draft_tokens.len {
						draft_tokens = draft_tokens[..spec_dec.draft_width]
					}
				}
				if !is_dflash {
					if s.ev_draft.enabled {
						opt_w := s.ev_draft.optimal_width(draft_tokens.len)
						if opt_w < draft_tokens.len {
							draft_tokens = draft_tokens[..opt_w]
						}
					}
					if s.adapt_k_enabled && draft_tokens.len > 0 {
						max_k := if draft_tokens.len > 8 { 8 } else { draft_tokens.len }
						target_k := j.recommend_adapt_k(max_k)
						if target_k > 0 && target_k < draft_tokens.len {
							draft_tokens = draft_tokens[..target_k]
						}
					}
					if s.ev_draft.enabled && s.smart_tree.enabled && draft_tokens.len > 0 {
						mut keep := 1
						mut p_acc := f32(1.0)
						for d := 0; d < draft_tokens.len; d++ {
							p_acc *= f32(s.ev_draft.cond_accept_prob(d))
							if !s.smart_tree.should_expand(d, dec_n, p_acc) {
								break
							}
							if d + 1 > keep {
								keep = d + 1
							}
						}
						if keep < draft_tokens.len {
							draft_tokens = draft_tokens[..keep]
						}
					}
				}
			}
		}
		// Cap speculative draft_tokens.len to remaining_budget, ctx_limit, and reserved_pages.
		if draft_tokens.len > 0 {
			mut cap_d := j.max_new_tokens - j.generated_tokens
			rem_ctx := ctx_limit - j.seq_len
			if rem_ctx < cap_d {
				cap_d = rem_ctx
			}
			if j.reserved_pages > 0 {
				rem_res := j.prefix_synced_len + j.reserved_pages * ps - j.seq_len
				if rem_res < cap_d {
					cap_d = rem_res
				}
			}
			if cap_d < 0 {
				cap_d = 0
			}
			if draft_tokens.len > cap_d {
				draft_tokens = draft_tokens[..cap_d]
			}
		}
		proposed := draft_tokens.len
		if used_replay {
			s.replay_hits++
		}
		j.last_draft_source = draft_source

		j.gdn_state.stage_begin()
		if proposed > 0 {
			need_pages := (proposed + ps - 1) / ps + 1
			s.ensure_free_pages(need_pages)
			j.page_ids = s.pt.append_tokens_kv(j.id, draft_tokens) or {
				outputs << s.fault_job(idx, 'decode_kv_speculate', err.msg(), bucket)
				continue
			}
			j.gdn_state.advance_tokens(draft_tokens)
		}

		use_partial := proposed > 0 && s.spec_pv.should_use_partial_verify(j.generated_tokens, j.seq_len)
		inp := ForwardVerifyInput{
			job_id: j.id
			gdn_slot: j.gdn_slot
			prefix: j.tokens
			draft_tokens: draft_tokens
			draft_parents: if draft_source == .mtp && j.last_mtp_parents.len == draft_tokens.len { j.last_mtp_parents } else { []i32{} }
			is_prefill: false
			prefill_synced_len: j.prefix_synced_len
			loop_passes: j.loop_passes
			use_partial_kv: use_partial
			partial_kv_ratio: if use_partial { s.spec_pv.partial_kv_ratio } else { f32(1.0) }
			skip_mtp: skip_mtp || job_bypass_mtp
				|| (used_template && j.tpl_extrap.streak >= 1)
				|| (used_replay && cfg.replay_skip_mtp
					&& (j.bandit.full_copy_streak >= 1 || replay_matched >= 16))
		}
		eligible := s.forward_batch_fn != none && proposed == 0 && j.loop_passes == 1
			&& !use_partial
		preps << DecodePrep{
			idx:           idx
			draft_tokens:  draft_tokens
			used_replay:   used_replay
			used_template: used_template
			draft_source:  draft_source
			proposed: proposed
			matched: replay_matched
			use_partial: use_partial
			input: inp
			eligible: eligible
		}
	}

	// Pass 2b: Multi-lane batched decode for >= 2 eligible non-speculative jobs
	if batch_fn := s.forward_batch_fn {
		mut elig_indices := []int{cap: preps.len}
		for pi, p in preps {
			if p.eligible {
				elig_indices << pi
			}
		}
		if elig_indices.len >= 2 {
			mut batch_inps := []ForwardVerifyInput{cap: elig_indices.len}
			for pi in elig_indices {
				batch_inps << preps[pi].input
			}
			if batch_outs := batch_fn(batch_inps) {
				if batch_outs.len == elig_indices.len {
					for bi, pi in elig_indices {
						preps[pi].vout = batch_outs[bi]
						preps[pi].has_vout = true
					}
				}
			}
		}
	}

	// Pass 2c: Per-job verify fallback (if not batched) + commit/rewind/emit
	mut total_proposed_step := 0
	for p in preps {
		idx := p.idx
		mut j := &s.jobs[idx]
		draft_tokens := p.draft_tokens
		used_replay := p.used_replay
		draft_source := p.draft_source
		proposed := p.proposed
		total_proposed_step += proposed

		vout := if p.has_vout {
			p.vout
		} else if fwd := s.forward_fn {
			fwd(p.input) or {
				outputs << s.fault_job(idx, 'forward_verify', err.msg(), bucket)
				continue
			}
		} else {
			s.dry_run_verify(j, draft_tokens)
		}

		accepted := if vout.accepted_count < 0 { 0 } else if vout.accepted_count > proposed { proposed } else { vout.accepted_count }

		// Collect emitted tokens (accepted drafts + bonus next_token unless stopped earlier),
		// then cap at max_new_tokens & ctx_limit BEFORE committing/rewinding KV and GDN.
		mut emitted := []u32{cap: accepted + 1 + vout.extra_emitted_tokens.len}
		mut hit_stop := vout.finished
		mut accepted_kept := 0
		for i := 0; i < accepted; i++ {
			t := if i < vout.accepted_tokens.len { vout.accepted_tokens[i] } else { draft_tokens[i] }
			if t in j.stop_tokens {
				hit_stop = true
				break
			}
			emitted << t
			accepted_kept++
		}
		mut has_bonus := false
		if !hit_stop {
			if vout.next_token in j.stop_tokens {
				hit_stop = true
			} else {
				emitted << vout.next_token
				has_bonus = true
			}
		}
		extra_start := emitted.len
		if !hit_stop && vout.extra_emitted_tokens.len > 0 {
			for et in vout.extra_emitted_tokens {
				if et in j.stop_tokens {
					hit_stop = true
					break
				}
				emitted << et
			}
		}
		if hit_stop {
			s.stop_hits++
		}

		// Cap emitted tokens at max_new_tokens and per-request context limit
		ctx_limit := if j.max_context_tokens > 0 && j.max_context_tokens < cfg.max_seq_len { j.max_context_tokens } else { cfg.max_seq_len }
		mut remaining_budget := j.max_new_tokens - j.generated_tokens
		rem_ctx := ctx_limit - j.seq_len
		if rem_ctx < remaining_budget {
			remaining_budget = rem_ctx
		}
		if remaining_budget < 0 {
			remaining_budget = 0
		}
		if emitted.len > remaining_budget {
			emitted = emitted[..remaining_budget].clone()
		}
		kept_drafts := if emitted.len < accepted_kept { emitted.len } else { accepted_kept }
		kept_bonus := has_bonus && emitted.len > kept_drafts
		kept_extra := if emitted.len > extra_start { emitted[extra_start..].clone() } else { []u32{} }
		rewound := proposed - kept_drafts

		if rewound > 0 {
			s.pt.rewind(j.id, rewound) or {
				outputs << s.fault_job(idx, 'kv_rewind', err.msg(), bucket)
				continue
			}
			j.page_ids = (s.pt.seq_pages[j.id] or { []int{} }).clone()
			if j.gdn_state.staged_active {
				if kept_drafts > 0 {
					j.gdn_state.stage_commit(kept_drafts)
				} else {
					j.gdn_state.stage_discard()
				}
			} else {
				j.gdn_state.rewind(rewound) or {
					j.gdn_state.stage_discard()
					0
				}
			}
			s.rewinds += u64(rewound)
		} else {
			j.gdn_state.stage_commit(kept_drafts)
		}

		if kept_bonus {
			// Append bonus token into KV and GDN; fault cleanly on OOM instead of swallowing.
			s.ensure_free_pages(1)
			j.page_ids = s.pt.append_tokens_kv(j.id, [vout.next_token]) or {
				outputs << s.fault_job(idx, 'decode_kv_bonus', err.msg(), bucket)
				continue
			}
			j.gdn_state.advance_tokens([vout.next_token])
		}
		if kept_extra.len > 0 {
			need_ex := (kept_extra.len + ps - 1) / ps + 1
			s.ensure_free_pages(need_ex)
			j.page_ids = s.pt.append_tokens_kv(j.id, kept_extra) or {
				outputs << s.fault_job(idx, 'decode_kv_extra', err.msg(), bucket)
				continue
			}
			j.gdn_state.advance_tokens(kept_extra)
		}

		for t in emitted {
			j.tokens << t
			j.seq_len++
			j.generated_tokens++
		}
		j.last_mtp_tokens = vout.mtp_tokens.clone()
		j.last_mtp_parents = vout.mtp_parents.clone()
		j.ingest_sam_delta(j.tokens.len)
		j.suffix_idx.update(j.tokens)
		// Greedy freeze (decode side): same rule as the prefill site — a
		// temperature==0 request must not mutate the shared n-gram store.
		if cfg.gs_mmap_enabled && j.temperature != 0 {
			s.store.ingest_ladder(j.tokens)
		}
		if j.temperature != 0 && emitted.len > 0 {
			if s.suffix_drafter.nodes.len >= draft.suffix_tree_max_nodes {
				s.suffix_drafter.reset()
			}
			win_len := emitted.len + draft.suffix_tree_max_depth
			win_start := if j.tokens.len > win_len { j.tokens.len - win_len } else { 0 }
			s.suffix_drafter.ingest(j.tokens[win_start..])
		}
		if proposed > 0 {
			j.accept_hist_mask = ((j.accept_hist_mask << 1) & u16(0x0fff)) | u16(if accepted > 0 { 1 } else { 0 })
			if j.accept_hist_count < 12 {
				j.accept_hist_count++
			}
			if j.accept_hist_count >= 12 && popcount_u16(j.accept_hist_mask) <= 1 {
				j.adapt_bypass_steps = 8
			}
			if used_replay {
				if p.used_template {
					j.tpl_extrap.observe(proposed, accepted, eff_replay_max)
				} else {
					j.bandit.observe(rcfg, proposed, accepted)
					follow_adv := kept_drafts + if kept_bonus { 1 } else { 0 }
					j.sam.commit_follow(follow_adv)
					if j.temperature != 0 {
						s.spec_ctrl.observe_suffix(p.matched, proposed, accepted)
					}
				}
			} else {
				j.bandit.reset_non_replay(cfg.hybrid_tokens)
				j.sam.commit_follow(0)
				if s.adapt_k_enabled {
					max_k := if cfg.mtp_draft_tokens > 0 {
						if cfg.mtp_draft_tokens > 8 { 8 } else { cfg.mtp_draft_tokens }
					} else {
						8
					}
					j.observe_adapt_k(proposed, accepted, max_k)
				}
			}
			if !used_replay {
				s.ev_draft.observe_accept(proposed, accepted)
			}
			if j.temperature != 0 {
				obs_policy := if used_replay {
					draft.SpecPolicy.lookup
				} else if cfg.draft_mode == 'dflash' || s.spec_ctrl.has_dflash {
					draft.SpecPolicy.dflash
				} else {
					draft.SpecPolicy.mtp
				}
				obs_ms := if s.last_step_ms > 0.0 { f64(s.last_step_ms) } else { 10.0 }
				s.spec_ctrl.observe(obs_policy, proposed, accepted, obs_ms)
				if s.cohort_bandit.arms.len > 0 {
					ctx_x := [
						1.0,
						f64(dec_n) / 8.0,
						f64(j.seq_len) / 4096.0,
						f64(accepted) / f64(proposed),
					]!
					cf_n := s.cohort_bandit.observe_counterfactual_narrow_blocks(ctx_x, proposed,
						accepted, obs_ms)
					s.counterfactual_evals += u64(cf_n)
					if s.accept_drift.max_window >= 4 {
						drifted := s.accept_drift.observe(f64(accepted) / f64(proposed)) or { false }
						if drifted {
							s.cohort_bandit.reset_all()
						}
					}
				}
			}
		} else {
			j.bandit.reset_non_replay(cfg.hybrid_tokens)
			j.sam.commit_follow(0)
			if j.temperature != 0 && s.last_step_ms > 0.0 {
				s.spec_ctrl.observe(.plain, 0, 0, f64(s.last_step_ms))
			}
		}

		s.acc_a += u64(accepted)
		s.acc_w += u64(proposed)
		// I-5 rider tap (both registers, §4bis rule 2). Label = this round's merged
		// draft source (j.last_draft_source = merged.source, written once/round) —
		// winner label; losing sources' candidates price under it (gauge-text caveat).
		src_i := int(j.last_draft_source)
		if src_i >= 0 && src_i < 5 {
			s.acc_src_a[src_i] += u64(accepted)
			s.acc_src_w[src_i] += u64(proposed)
		}
		s.total_decode_tokens += u64(emitted.len)
		decode_toks_step += emitted.len

		mut finished := false
		mut reason := ''
		if hit_stop {
			finished = true
			reason = 'stop'
		} else if j.generated_tokens >= j.max_new_tokens || j.seq_len >= ctx_limit {
			finished = true
			reason = 'length'
		}
		if finished {
			j.finished = true
			j.finish_reason = reason
			s.completed_jobs++
			s.release_job_resources(*j)
		}
		outputs << StepOutput{
			job_id: j.id
			new_tokens: emitted
			finished: finished
			finish_reason: reason
			accepted_drafts: accepted
			proposed_drafts: proposed
			rewound_toks: rewound
			draft_source: draft_source
			graph_bucket: bucket
		}
	}

	// Reap finished/faulted/cancelled jobs
	mut active := []Job{cap: s.jobs.len}
	for j in s.jobs {
		if !j.finished && !j.cancelled && !j.faulted {
			active << j
		}
	}
	s.jobs = active
	step_now := time.sys_mono_now()
	decode_ns := if decode_toks_step > 0 { step_now - decode_t0 } else { i64(0) }
	if decode_toks_step > 0 {
		dec_us := f64(decode_ns) / 1000.0
		s.stage_prof.record_stage('decode_step', dec_us, decode_toks_step)
		s.kernel_cov.record_kernel_launch('decode_verify', decode_toks_step * 16, dec_us)
	}
	if bucket > 0 {
		s.kernel_cov.record_graph_hit()
	} else if s.recovery.is_eager_fallback() {
		s.kernel_cov.record_eager_fallback()
	} else if prefill_toks_step > 0 || decode_toks_step > 0 {
		s.kernel_cov.record_graph_miss()
	}
	s.time_share.record_step(prefill_ns, decode_ns)
	step_ms := f32(step_now - step_t0) / f32(1e6)
	s.last_step_ms = step_ms
	if s.cohort_fair_enabled && (prefill_toks_step > 0 || decode_toks_step > 0) {
		demand_rate := f64(pre_ids.len + dec_n)
		cap_rate := f64(if decode_toks_step + prefill_toks_step / 64 > 0 {
			decode_toks_step + prefill_toks_step / 64
		} else {
			1
		})
		dt := if step_ms > 0.001 { f64(step_ms) * 0.001 } else { 0.01 }
		_ = s.service_price.observe(demand_rate, cap_rate, dt) or { s.service_price.price() }
	}
	_ = total_proposed_step
	return outputs
}

pub fn (s &Scheduler) radix_prefix_tokens_atomic() u64 {
	return u64(stdatomic.load_i64(&s.radix_prefix_tokens))
}

pub fn (s &Scheduler) metrics() SchedulerMetrics {
	cfg := s.cfg_store.snapshot()
	mut pre_n := 0
	mut dec_n := 0
	for j in s.jobs {
		if j.cancelled || j.faulted || j.finished {
			continue
		}
		if j.prompt_left > 0 {
			pre_n++
		} else if j.is_generating {
			dec_n++
		}
	}
	gs_h, gs_m, gs_tok := s.store.gs_stats()
	rate := if s.acc_w > 0 { f64(s.acc_a) / f64(s.acc_w) } else { 0.0 }
	return SchedulerMetrics{
		active_jobs: s.jobs.len
		prefill_jobs: pre_n
		decode_jobs: dec_n
		completed_jobs: s.completed_jobs
		cancelled_jobs: s.cancelled_jobs
		faulted_jobs: s.faulted_jobs
		preemptions: s.preemptions
		total_prefill_tokens: s.total_prefill_tokens
		total_decode_tokens: s.total_decode_tokens
		acc_a: s.acc_a
		acc_w: s.acc_w
		acc_src_a: s.acc_src_a
		acc_src_w: s.acc_src_w
		draft_accept_rate: rate
		gs_hits: gs_h
		gs_misses: gs_m
		gs_chain_tokens: gs_tok
		replay_hits: s.replay_hits
		rewinds: s.rewinds
		rep_penalty_hits: s.rep_penalty_hits
		stop_hits: s.stop_hits
		xpool_evictions: s.pt.evictions_to_ram + s.pt.demotions_to_disk
		xpool_restores: s.pt.restores
		last_graph_bucket: s.last_graph_bucket
		mtp_skipped_steps: s.mtp_skipped_steps
		radix_prefix_hits: s.radix_prefix_hits
		radix_prefix_tokens: u64(stdatomic.load_i64(&s.radix_prefix_tokens))
		radix_cached_pages: s.radix_tree.cached_pages()
		prefix_ram_pages: s.pt.ram_prefix_pages_count()
		prefix_disk_pages: s.pt.disk_prefix_pages_count()
		prefix_ram_hits: s.pt.prefix_ram_hits
		prefix_disk_hits: s.pt.prefix_disk_hits
		eager_fallback: s.recovery.eager_fallback
		config_epoch: cfg.epoch
	}
}

// export_prometheus renders scheduler-global cumulative totals for /metrics
// (I-5 rider, §4bis rule 3: wired into the existing handle_metrics emitter — one
// endpoint, gauges appended; es_ prefix, _total for cumulative counters; no locks
// beyond the caller's snapshot). es_active_jobs / es_config_epoch are intentionally
// NOT emitted here — handle_metrics already exposes them with its own aggregation.
pub fn (s &Scheduler) export_prometheus() string {
	m := s.metrics()
	gs_total := m.gs_hits + m.gs_misses
	gs_rate := if gs_total > 0 { f64(m.gs_hits) / f64(gs_total) } else { 0.0 }
	src_names := ['none', 'replay', 'gs_mtp_ride', 'mtp', 'ngram']
	mut sb := strings.new_builder(2048)
	sb.write_string('es_prefill_jobs ${m.prefill_jobs}\n')
	sb.write_string('es_decode_jobs ${m.decode_jobs}\n')
	sb.write_string('es_completed_jobs_total ${m.completed_jobs}\n')
	sb.write_string('es_cancelled_jobs_total ${m.cancelled_jobs}\n')
	sb.write_string('es_faulted_jobs_total ${m.faulted_jobs}\n')
	sb.write_string('es_preemptions_total ${m.preemptions}\n')
	sb.write_string('es_prefill_tokens_total ${m.total_prefill_tokens}\n')
	sb.write_string('es_decode_tokens_total ${m.total_decode_tokens}\n')
	sb.write_string('es_draft_accepted_total ${m.acc_a}\n')
	sb.write_string('es_draft_proposed_total ${m.acc_w}\n')
	sb.write_string('es_draft_accept_rate ${m.draft_accept_rate:.4f}\n')
	sb.write_string('# NOTE *_by_source labels carry the per-round MERGED draft source (merge_drafts\n')
	sb.write_string('# winner, scheduler j.last_draft_source), not the per-candidate origin: losing\n')
	sb.write_string('# sources\' candidates price under the winning label. Sufficient for >=2-source\n')
	sb.write_string('# share gating; not for loser-skip pricing.\n')
	for i, nm in src_names {
		sb.write_string('es_draft_accepted_by_source_total{source="${nm}"} ${m.acc_src_a[i]}\n')
	}
	for i, nm in src_names {
		sb.write_string('es_draft_proposed_by_source_total{source="${nm}"} ${m.acc_src_w[i]}\n')
	}
	sb.write_string('es_gs_lookup_hits_total ${m.gs_hits}\n')
	sb.write_string('es_gs_misses_total ${m.gs_misses}\n')
	sb.write_string('es_gs_chain_tokens_total ${m.gs_chain_tokens}\n')
	sb.write_string('# es_gs_lookup_hit_rate = per-lookup probability [0,1] (rider truth set). The\n')
	sb.write_string('# legacy es_gs_hit_rate gauge below stays the DEPRECATED pre-rider aggregate\n')
	sb.write_string('# (chain-TOKENS over LOOKUP-COUNT, can exceed 1) — never for new claims;\n')
	sb.write_string('# recomputable from *_total series. QA-GATES §6 erratum.\n')
	sb.write_string('es_gs_lookup_hit_rate ${gs_rate:.4f}\n')
	sb.write_string('es_replay_hits_total ${m.replay_hits}\n')
	sb.write_string('es_rewinds_total ${m.rewinds}\n')
	sb.write_string('es_xpool_evictions_total ${m.xpool_evictions}\n')
	sb.write_string('es_xpool_restores_total ${m.xpool_restores}\n')
	sb.write_string('es_last_graph_bucket ${m.last_graph_bucket}\n')
	sb.write_string('es_mtp_skipped_steps_total ${m.mtp_skipped_steps}\n')
	sb.write_string('es_prefix_ram_pages ${m.prefix_ram_pages}\n')
	sb.write_string('es_prefix_disk_pages ${m.prefix_disk_pages}\n')
	sb.write_string('es_prefix_ram_hits_total ${m.prefix_ram_hits}\n')
	sb.write_string('es_prefix_disk_hits_total ${m.prefix_disk_hits}\n')
	sb.write_string('es_overlap_rounds_total ${s.overlap.total_rounds}\n')
	sb.write_string('es_overlap_bubbles_avoided_total ${s.overlap.bubbles_avoided}\n')
	sb.write_string('es_time_share_yields_total ${s.time_share.yield_count}\n')
	sb.write_string('es_time_share_decode_debt_ns ${s.time_share.decode_debt_ns}\n')
	sb.write_string('es_side_lane_borrows_total ${s.side_lane.borrows_total}\n')
	sb.write_string('es_side_lane_restores_total ${s.side_lane.restores_total}\n')
	sb.write_string('es_dispatch_guard_blocks_total ${s.dispatch_guard.blocks_total}\n')
	sb.write_string('es_in_flight_prefixes ${s.active_in_flight_prefixes()}\n')
	return sb.str()
}
