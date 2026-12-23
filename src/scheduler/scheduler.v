module scheduler

import cognition
import config
import draft
import cuda
import kv
import multimodal
import recovery
import storage
import strings
import substrate
import sync.stdatomic
import time

pub struct SubmitReq {
pub:
	prompt_tokens        []u32
	radix_tokens         []u32
	max_new_tokens       int = 128
	temperature          f32
	top_p                f32 = 1.0
	top_k                int
	min_p                f32
	rep_penalty          f32 = 1.0
	freq_penalty         f32
	pres_penalty         f32
	seed                 u64
	stop_tokens          []u32
	snapshot_id          int  = -1
	enable_thinking      bool = true
	loop_passes          int  = 1
	reserved_pages       int
	max_context_tokens   int
	disable_prefix_cache bool
	checkpoint_positions []int
	on_seed              ?fn (int)
	priority             PriorityLane = .normal
	prefix_hash          u64
	image_spans          []multimodal.ImageSpanMeta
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
	sample_params      SampleParams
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
	idx             int
	jid             int
	draft_tokens    []u32
	used_replay     bool
	used_template   bool
	draft_source    draft.DraftSource
	proposed        int
	matched         int
	use_partial     bool
	input           ForwardVerifyInput
	eligible        bool
	has_vout        bool
	batch_faulted   bool
	batch_fault_msg string
	vout            ForwardVerifyOutput
}

pub type MilestoneSnapshotFn = fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int)

pub type MilestoneRestoreFn = fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) !

pub type KvPageExportFn = fn (pid int) ![]u8

pub type KvPageImportFn = fn (pid int, data []u8) !

pub type KvHostStagePrepareFn = fn () !HostKvStage

pub type KvHostStageFinishFn = fn (pid int, nbytes u64) !
pub type DFlashPrimeConsumerFn = fn (draft.DFlashPrimeEntry) !

pub struct HostKvStage {
pub:
	dev    voidptr
	stream cuda.Stream
}

pub type PrefixPagesCaptureFn = fn (slot int, page_ids []int, page_size int) !

pub type PrefixPagesRestoreFn = fn (slot int, page_ids []int, page_size int) !

pub struct Job {
pub:
	id int
pub mut:
	prompt_left          int
	is_generating        bool
	seq_len              int
	tokens               []u32
	radix_tokens         []u32
	bandit               draft.ReplayBandit
	suffix_idx           draft.SuffixIndex
	sam                  draft.ReplaySAM
	tpl_extrap           draft.TemplateExtrapolator
	gdn_state            kv.GdnSlotState
	gdn_slot             int = -1
	swap_ckpt_id         int = -1
	last_active_step     u64
	page_ids             []int
	kv_noop_limit        int
	max_new_tokens       int = 128
	generated_tokens     int
	temperature          f32
	top_p                f32 = 1.0
	top_k                int
	min_p                f32
	rep_penalty          f32 = 1.0
	freq_penalty         f32
	pres_penalty         f32
	seed                 u64
	stop_tokens          []u32
	snapshot_id          int  = -1
	enable_thinking      bool = true
	loop_passes          int  = 1
	reserved_pages       int
	max_context_tokens   int
	disable_prefix_cache bool
	checkpoint_positions []int
	prefill_ingested     int
	sam_ingested         int
	prefix_synced_len    int
	cancelled            bool
	faulted              bool
	finished             bool
	finish_reason        string
	last_draft_source    draft.DraftSource = .none
	last_mtp_tokens      []u32
	last_mtp_parents     []i32
	forced_draft_tokens  []u32
	accept_hist_mask     u16
	accept_hist_count    int
	adapt_bypass_steps   int
	adapt_q              [8]f32 = [f32(0.75), 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.10]!
	adapt_full_streak    int
	adapt_probe_steps    int
	adapt_k_target       int
	priority             PriorityLane = .normal
	prefix_hash          u64
	image_spans          []multimodal.ImageSpanMeta
	parked_leader_job_id int = -1
	parked_until_ms      i64
}

// Branchless SWAR parallel bit-counting (Graphics Gems II, Paeth & Schilling, bit32.c).
@[inline]
fn popcount_u16(x u16) int {
	mut v := x
	v = (v & u16(0x5555)) + ((v >> 1) & u16(0x5555))
	v = (v & u16(0x3333)) + ((v >> 2) & u16(0x3333))
	v = (v & u16(0x0f0f)) + ((v >> 4) & u16(0x0f0f))
	v = (v & u16(0x00ff)) + ((v >> 8) & u16(0x00ff))
	return int(v)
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
	preempted_jobs       []Job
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

pub struct KvOutOfPagesError {
	Error
pub:
	message string
}

pub fn (e KvOutOfPagesError) msg() string {
	return e.message
}

pub struct PrefixRingRecord {
pub:
	slot_id     int
	digest_hi   u64
	digest_lo   u64
	page_ids    []int
	page_size   int
	token_count int
	salt        u64
}

pub struct Scheduler {
pub mut:
	cfg_store               &config.ConfigStore
	jobs                    []Job
	store                   &draft.MmapStore
	pt                      &kv.PageTable
	braid_mgr               &kv.BraidKvManager = unsafe { nil }
	braid_evictions         u64
	failed_pairs            draft.FailedPairRing = draft.new_failed_pair_ring()
	radix_tree              kv.RadixTree
	gdn_mgr                 kv.GdnStateManager
	gdn_milestones          kv.GdnMilestoneCache
	step_counter            u64
	next_ckpt_id            int = 1
	radix_prefix_hits       u64
	radix_prefix_tokens     i64 // atomic counter for lock-free reads
	on_snapshot_milestone   ?MilestoneSnapshotFn
	on_restore_milestone    ?MilestoneRestoreFn
	on_export_kv_page       ?KvPageExportFn
	on_import_kv_page       ?KvPageImportFn
	on_kv_host_stage_prepare ?KvHostStagePrepareFn
	on_kv_host_stage_finish  ?KvHostStageFinishFn
	on_dflash_prime          ?DFlashPrimeConsumerFn
	on_capture_prefix_pages ?PrefixPagesCaptureFn
	on_restore_prefix_pages ?PrefixPagesRestoreFn
	recovery                recovery.RecoveryManager
	ev_draft                draft.EvDraftController
	smart_tree              draft.SmartTreeController
	spec_ctrl               draft.SpeculationController
	spec_pv                 SpecPvPolicy
	slo_weave               SloWeaveController
	suffix_drafter          draft.SuffixTreeDrafter
	prefill_rot             int
	prefill_chunk_streak    int
	ecu_chunk_scale         f32 = 1.0
	ecu_max_batch           int
	admission_hint          int
	streams_row_cap         int
	next_job_id             int = 1
	forward_fn              ?ForwardFn
	forward_batch_fn        ?ForwardBatchFn
	dry_run_accept_cap      int = -1
	completed_jobs          u64
	cancelled_jobs          u64
	faulted_jobs            u64
	preemptions             u64
	preempted_jobs          []Job
	total_prefill_tokens    u64
	total_decode_tokens     u64
	acc_a                   u64
	acc_w                   u64
	// I-5 rider tap registers, indexed by int(draft.DraftSource): none,replay,gs_mtp_ride,mtp,ngram
	acc_src_a                   [5]u64
	acc_src_w                   [5]u64
	replay_hits                 u64
	rewinds                     u64
	rep_penalty_hits            u64
	stop_hits                   u64
	last_graph_bucket           int
	mtp_skipped_steps           u64
	bounded_slot_exhausted      u64
	batch_spec_suppressed_steps u64
	last_step_ms                f32
	adapt_k_enabled             bool
	pending_disk_persists       []PendingDiskPersist
	overlap                     OverlapScheduler
	time_share                  TimeSharePolicy
	side_lane                   SideLanePreemptor
	dispatch_guard              DispatchGuard
	seat_budget                 SeatBudgetEstimate
	affinity_plan               AffinityPlan
	owner_cpu_list              string
	pf_auto_enabled             bool
	stage_prof                  substrate.StageProfiler
	kernel_cov                  substrate.KernelCoverageWatchdog
	ecu_sup                     EcuSupervisor
	placement_solver            PlacementSolver
	cluster_ctrl                DistributedClusterController
	in_flight_prefixes          []InFlightPrefixFill
	prefix_registry_cap         int = 64
	prefix_wait_ms              i64 = 250
	prefix_coalesce_min_gap     int = 256
	prefix_coalesce_parks       u64
	prefix_coalesce_hits        u64
	prefix_coalesce_fallbacks   u64
	last_batch_sample_params    []SampleParams
	last_batch_hetero           bool
	service_price               cognition.ServicePrice
	cohort_bandit               cognition.LinUcbBandit
	accept_drift                cognition.AdwinDriftDetector
	cohort_fair_enabled         bool
	decode_age_steps            int
	cohort_prefill_yields       u64
	counterfactual_evals        u64
	digit_vocab_map             draft.DigitVocabMap
	template_hits               u64
	transfer_ring               AsyncTransferRing
	scratch_pool                PowerOfTwoScratchPool
	counters                    CountersTable
	cognition_step_cfg          cognition.CognitionStepConfig
	cognition_guard_cfg         cognition.CognitionPolicyGuardConfig
	last_cognition_plan         cognition.CognitionStepPlan
	last_cognition_guard        cognition.CognitionPolicyGuardResult
	last_sparse_block_gate      SparseBlockGateDecision
	gpu_budget_ledger           GpuBudgetLedger
	gpu_budget_ledger_ready     bool
	gpu_budget_grant_pool       int
	gpu_budget_grant_dev        u64
	gpu_budget_grant_ino        u64
	deferred_copies             kv.DeferredDoneCopyQueue
	host_chats                  kv.HostChatsPool
	prefix_ring_records          map[int]PrefixRingRecord
	prefix_ring_salt             u64
	vmm_slabs_reclaimed          u64
}

const counter_slot_steps = 0
const counter_slot_prefill_toks = 1
const counter_slot_decode_toks = 2
const counter_slot_cancels = 3
const counter_slot_policy_errors = 5

pub fn (mut s Scheduler) configure_cognition_step(cfg cognition.CognitionStepConfig) {
	s.cognition_step_cfg = cfg
}

pub fn (mut s Scheduler) configure_cognition_guard(cfg cognition.CognitionPolicyGuardConfig) {
	s.cognition_guard_cfg = cfg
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
		dropped := s.pending_disk_persists[0]
		s.pending_disk_persists.delete(0)
		eprintln('[scheduler] WARN: pending_disk_persists full (16); dropping nch=${dropped.nch} ckpt_id=${dropped.ckpt_id}')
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
		mut item_ok := true
		if !s.gdn_milestones.has_disk_hash(item.nch) {
			if slab := s.gdn_milestones.get_slot_pinned(item.ckpt_id) {
				ok := s.gdn_milestones.persist_slab_by_hash(item.nch, slab)
				s.gdn_milestones.unpin_slot(item.ckpt_id)
				if !ok {
					item_ok = false
					eprintln('[scheduler] WARN: persist_slab_by_hash failed for nch=${item.nch} ckpt_id=${item.ckpt_id}')
				}
			} else {
				item_ok = false
				eprintln('[scheduler] WARN: gdn checkpoint slot unavailable for nch=${item.nch} ckpt_id=${item.ckpt_id}')
			}
		}
		if exp_fn := s.on_export_kv_page {
			mut dt := unsafe { &storage.DiskTier(s.pt.disk_tier) }
			for pi := 0; pi < item.chashes.len && pi < item.page_ids.len; pi++ {
				ch := item.chashes[pi]
				if ch != 0 && !dt.has_page(ch) {
					if payload := exp_fn(item.page_ids[pi]) {
						if payload.len > 0 {
							if s.pt.dual_stream_dma {
								wrote := dt.put_page_background(ch, payload) or {
									item_ok = false
									eprintln('[scheduler] WARN: put_page_background failed for ch=${ch} page_id=${item.page_ids[pi]}: ${err}')
									false
								}
								if !wrote {
									item_ok = false
									eprintln('[scheduler] WARN: put_page_background deferred (busy) for ch=${ch} page_id=${item.page_ids[pi]}')
								}
							} else {
								dt.put_page(ch, payload) or {
									item_ok = false
									eprintln('[scheduler] WARN: put_page failed for ch=${ch} page_id=${item.page_ids[pi]}: ${err}')
								}
							}
						}
					} else {
						item_ok = false
						eprintln('[scheduler] WARN: on_export_kv_page returned none for ch=${ch} page_id=${item.page_ids[pi]}')
					}
				}
			}
		}
		for nidx := 1; nidx < s.radix_tree.nodes.len; nidx++ {
			if s.radix_tree.nodes[nidx].alive
				&& s.radix_tree.node_chained_hash(nidx) == item.nch {
				s.radix_tree.nodes[nidx].disk_persisted = item_ok
			}
		}
		if item_ok {
			flushed++
		}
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
	slot_cap := if cfg.max_batch_size > 0 { cfg.max_batch_size } else { 16 }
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
	mut rt := kv.new_radix_tree()
	rt.tier_pt = pt
	gpu_class := classify_gpu_class('12.0', 32.0, false)
	seat_est := estimate_hybrid_seat_budget(SeatBudgetInput{
		free_vram_bytes:           u64(32) * 1024 * 1024 * 1024
		kv_bytes_per_token:        4096
		gdn_state_bytes_per_seat:  16 * 1024 * 1024
		activation_overhead_bytes: 1024 * 1024 * 1024
		hard_max_seats:            slot_cap
	})
	aff_plan := plan_cpu_affinity([]CpuCoreInfo{}, 0, 1, 2, 1)
	owner_cpus := format_cpu_list(aff_plan.owner_cpus)
	transfer_ring := new_async_transfer_ring(32, 4) or {
		panic('failed to init AsyncTransferRing: ${err.msg()}')
	}
	mut counters := new_counters_table(16) or {
		panic('failed to init CountersTable: ${err.msg()}')
	}
	counters.register_counter(counter_slot_steps, 1, 0, 'steps') or {
		panic('failed to register counter steps: ${err.msg()}')
	}
	counters.register_counter(counter_slot_prefill_toks, 2, 0, 'prefill_toks') or {
		panic('failed to register counter prefill_toks: ${err.msg()}')
	}
	counters.register_counter(counter_slot_decode_toks, 3, 0, 'decode_toks') or {
		panic('failed to register counter decode_toks: ${err.msg()}')
	}
	counters.register_counter(counter_slot_cancels, 4, 0, 'cancels') or {
		panic('failed to register counter cancels: ${err.msg()}')
	}
	counters.register_counter(counter_slot_policy_errors, 6, 0, 'policy_errors') or {
		panic('failed to register counter policy_errors: ${err.msg()}')
	}
	mut sched := Scheduler{
		cfg_store:           cfg_store
		jobs:                []Job{}
		store:               store
		pt:                  pt
		braid_mgr:           if cfg.braid_kv_enabled {
			kv.new_braid_kv_manager(kv.default_braid_compute_model('blackwell_sm120'),
				kv.braid_bw_from_probe_for_gpu('blackwell_sm120', 3500.0, 80.0, 131072.0))
		} else {
			unsafe { nil }
		}
		radix_tree:          rt
		gdn_mgr:             kv.new_gdn_state_manager(slot_cap, 16, cfg.gdn_staged)
		gdn_milestones:      kv.new_gdn_milestone_cache(16)
		recovery:            recovery.new_recovery_manager('/tmp/es_quarantine')
		ev_draft:            draft.new_ev_draft_controller(cfg.replay_max_tokens, cfg.ev_draft_enabled)
		smart_tree:          draft.new_smart_tree_controller(cfg.spec_tree_enabled)
		spec_ctrl:           draft.new_spec_controller(spec_max_w, has_dflash_cfg, cfg.draft_mode != 'off')
		spec_pv:             new_spec_pv_policy(cfg.sparse_spec_enabled)
		suffix_drafter:      draft.new_suffix_tree_drafter(draft.suffix_tree_max_depth, draft.suffix_tree_max_nodes)
		adapt_k_enabled:     cfg.spec_adapt_k
		overlap:             new_overlap_scheduler()
		time_share:          ts
		side_lane:           new_side_lane_preemptor()
		dispatch_guard:      new_dispatch_guard(gpu_class)
		seat_budget:         seat_est
		affinity_plan:       aff_plan
		owner_cpu_list:      owner_cpus
		stage_prof:          substrate.new_stage_profiler(false)
		kernel_cov:          substrate.KernelCoverageWatchdog{
			sm_count:   128
			per_kernel: map[string]substrate.KernelLaunchStat{}
		}
		ecu_sup:             new_ecu_supervisor(false)
		placement_solver:    new_placement_solver(true, HardwarePhysics{}, ModelPhysics{})
		cluster_ctrl:        new_distributed_cluster_controller()
		service_price:       cognition.new_service_price(1.0, 1.0, 10.0, 0.05, 50.0) or {
			cognition.ServicePrice{
				log_price: 0.0
				mass:      1.0
				tau:       10.0
				min_price: 0.05
				max_price: 50.0
			}
		}
		cohort_bandit:       cognition.new_linucb_bandit(4, 0.25, 1.0, 64) or {
			cognition.LinUcbBandit{}
		}
		accept_drift:        cognition.new_adwin_detector(64, 8, cognition.adwin_default_delta) or {
			cognition.AdwinDriftDetector{}
		}
		cohort_fair_enabled: true
		transfer_ring:       transfer_ring
		scratch_pool:        new_power_of_two_scratch_pool()
		counters:            counters
		deferred_copies:     kv.new_deferred_done_copy_queue()
		host_chats:          kv.new_host_chats_pool(cfg.sysmem_recurrent_mb)
		prefix_ring_records: map[int]PrefixRingRecord{}
		prefix_ring_salt:    u64(0x9e3779b97f4a7c15)
		prefix_wait_ms:      effective_prefix_wait_ms(i64(cfg.prefix_wait_ms))
	}
	sched.set_smart_tree_enabled(cfg.spec_tree_enabled)
	// Cognition policy wiring from live runtime config: FactorSpec drafting is
	// enabled by the factorspec_fast_forward knob; the policy guard evaluates
	// margin qualification over live speculative acceptance statistics.
	sched.configure_cognition_step(cognition.CognitionStepConfig{
		factorspec: cognition.CognitionFactorSpecConfig{
			enabled:    cfg.factorspec_fast_forward
			field_name: 'status'
			field_type: 'string'
		}
	})
	// Guard defaults to disabled until configured explicitly by the caller
	// (configure_cognition_guard); do not fabricate enabled audit policy here.
	sched.configure_cognition_guard(cognition.CognitionPolicyGuardConfig{})
	// Verification acceptance cap bound by the configured speculative width.
	sched.set_dry_run_accept_cap(spec_max_w)
	// Cross-process GPU budget ledger keyed by physical PCI bus id discovered
	// from the host sysfs; total budget is the configured host state budget.
	if pci := discover_gpu_pci_bus_id() {
		budget_mb := i64(cfg.sysmem_kv_mb) + i64(cfg.sysmem_recurrent_mb) + i64(cfg.sysmem_multimodal_mb)
		if budget_mb > 0 && slot_cap > 0 {
			max_pools := if slot_cap > 256 { 256 } else { slot_cap }
			mut ledger := new_gpu_budget_ledger(config.private_runtime_base_dir(), pci,
				u64(budget_mb) * 1024 * 1024, max_pools) or {
				eprintln('[scheduler] WARN: failed to init GPU budget ledger pci=${pci}: ${err.msg()}')
				GpuBudgetLedger{
					lock_fd: -1
				}
			}
			if ledger.lock_fd >= 0 {
				sched.gpu_budget_ledger = ledger
				sched.gpu_budget_ledger_ready = true
				sched.gpu_budget_grant_pool = 0
			}
		}
	}
	return sched
}

fn (mut s Scheduler) recover_runtime_state(mmap_path string, cap int) !string {
	s.recover_cuda_graphs()
	if mmap_path.len == 0 {
		return ''
	}
	return s.recover_mmap_store(mmap_path, cap)
}

fn (mut s Scheduler) check_runtime_subsystems(_ i64) ! {
	u, n, b := s.transfer_ring.pending_counts()
	if u > 0 || n > 0 || b > 0 {
		eprintln('[scheduler] WARN: pending async transfers at hibernate urgent=${u} normal=${n} background=${b}')
	}
	// Deterministic broadcast-contract integrity check in multi-shard cluster mode.
	if s.cluster_ctrl.pp_plan.shards.len > 1 {
		workers := s.cluster_ctrl.pp_plan.shards.len
		violations := verify_broadcast_roundtrip(workers, u32(s.step_counter & 0xffff), 64,
			s.step_counter + 1) or {
			return error('broadcast roundtrip check failed: ${err.msg()}')
		}
		if violations.len > 0 {
			eprintln('[scheduler] ALARM: broadcast contract violations=${violations.len} first=${violations[0].detail}')
			return error('broadcast contract violation: ${violations[0].detail}')
		}
	}
	compacted := s.radix_tree.compact_interior_checkpoints()
	if compacted.compacted_nodes > 0 {
		s.radix_tree.advance_fence_epoch(s.step_counter)
	}
	if s.store != unsafe { nil } && s.recovery.stats().mmap_quarantines > 0 {
		quarantined := s.recover_runtime_state(s.store.path, s.store.cap)!
		if quarantined.len > 0 {
			eprintln('[scheduler] WARN: recovered quarantined mmap=${quarantined}')
		}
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
	if max_slots > 1 {
		vram_slots := if s.cfg_store != unsafe { nil } {
			unsafe { s.cfg_store.snapshot().max_batch_size }
		} else {
			s.gdn_mgr.max_slots / 2
		}
		mut res_cap := if vram_slots > 1 { vram_slots } else { 1 }
		if res_cap > s.gdn_mgr.max_slots {
			res_cap = s.gdn_mgr.max_slots
		}
		s.gdn_mgr.enable_bounded_resident_pool(res_cap)
	}
	if s.pt != unsafe { nil } {
		mut pt := unsafe { s.pt }
		pt.on_demote_ram_to_disk = fn [mut s] (phash u64) {
			if phash == 0 || s.gdn_milestones.disk_tier == unsafe { nil }
				|| s.gdn_milestones.has_disk_hash(phash) {
				return
			}
			for slab in s.gdn_milestones.slabs {
				if slab.in_use && slab.chained_hash == phash {
					_ = s.gdn_milestones.persist_slab_by_hash(phash, slab)
					break
				}
			}
		}
	}
}

pub fn (mut s Scheduler) set_kv_page_io_hooks(exp KvPageExportFn, imp KvPageImportFn) {
	s.on_export_kv_page = exp
	s.on_import_kv_page = imp
}

pub fn (mut s Scheduler) set_kv_host_stage_hooks(prep KvHostStagePrepareFn, fin KvHostStageFinishFn) {
	s.on_kv_host_stage_prepare = prep
	s.on_kv_host_stage_finish = fin
}

// set_dflash_prime_consumer registers the real DFlash prime consumer on the
// scheduler and on the speculation controller; host-parked priming only reports
// success after this consumer primes the drafter state.
pub fn (mut s Scheduler) set_dflash_prime_consumer(cb DFlashPrimeConsumerFn) {
	s.on_dflash_prime = cb
	mut sc := &s.spec_ctrl
	sc.set_dflash_prime_consumer(cb)
}

// restore_host_kv_page restores a host-tier page, using the async H2D path with
// the model's real device staging buffer when the model hooks are installed and
// falling back to the synchronous host restore otherwise. A hook failure is
// never silent and never converts a recoverable prefix hit into a hard miss: it
// logs a structured warning, releases any partially staged page, and retries the
// synchronous restore.
fn (mut s Scheduler) restore_host_kv_page(phash u64, is_sink bool) !int {
	if s.pt.host_kv_pool.has_page(phash, 0) {
		if prep := s.on_kv_host_stage_prepare {
			if fin := s.on_kv_host_stage_finish {
				key := kv.host_kv_page_key(phash, 0)
				entry := s.pt.host_kv_pool.pages[key] or {
					return error('restore_host_kv_page: host page entry missing phash=${phash}')
				}
				mut hook_err := ''
				st := prep() or {
					hook_err = err.msg()
					HostKvStage{}
				}
				if hook_err.len == 0 {
					pid := s.pt.restore_page_from_host_h2d(phash, 0, is_sink, st.dev, st.stream) or {
						hook_err = err.msg()
						-1
					}
					if hook_err.len == 0 {
						fin(pid, u64(entry.length)) or {
							hook_err = err.msg()
							s.pt.free_page(pid)
							if s.pt.prefix_ram_hits > 0 {
								s.pt.prefix_ram_hits--
							}
							if s.pt.restores > 0 {
								s.pt.restores--
							}
						}
						if hook_err.len == 0 {
							s.pt.finalize_host_h2d_restore(phash, pid, is_sink)
							return pid
						}
					}
				}
				eprintln('[scheduler] WARN: restore_host_kv_page async host stage hook failed phash=${phash}; falling back to synchronous restore: ${hook_err}')
			}
		}
	}
	return s.pt.restore_page(phash, is_sink)!
}

pub fn (mut s Scheduler) set_prefix_page_hooks(cap PrefixPagesCaptureFn, rest PrefixPagesRestoreFn) {
	s.on_capture_prefix_pages = cap
	s.on_restore_prefix_pages = rest
}

pub fn (mut s Scheduler) reset_radix_cache() {
	ev_pages, ckpts := s.radix_tree.evict_lru_with_checkpoints(s.radix_tree.cached_pages())
	if ev_pages.len > 0 {
		s.pt.unpin_pages(ev_pages)
	}
	for cid in ckpts {
		s.gdn_milestones.evict_slot(cid)
	}
	// Offloaded nodes (page_id < 0) are skipped by evict_lru_with_checkpoints;
	// evict their retained GDN milestone slabs before discarding the tree.
	for node in s.radix_tree.nodes {
		if node.alive && node.gdn_checkpoint_id >= 0 {
			s.gdn_milestones.evict_slot(node.gdn_checkpoint_id)
		}
	}
	old_fp := s.radix_tree.model_fp
	old_lora := s.radix_tree.lora_id
	old_codec := s.radix_tree.kv_codec
	s.radix_tree = kv.new_radix_tree()
	s.radix_tree.tier_pt = s.pt
	if old_fp != 0 || old_lora.len > 0 || old_codec.len > 0 {
		s.radix_tree.set_cache_salt(old_fp, old_lora, old_codec)
	}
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

fn parse_braid_job_id(req_id string) ?int {
	if !req_id.starts_with('job_') {
		return none
	}
	id_str := req_id[4..]
	if id_str.len == 0 {
		return none
	}
	mut val := i64(0)
	for b in id_str.bytes() {
		if b < `0` || b > `9` {
			return none
		}
		val = val * 10 + i64(b - `0`)
		if val > i64(2147483647) {
			return none
		}
	}
	if val <= 0 {
		return none
	}
	return int(val)
}

fn (mut s Scheduler) active_braid_mgr() &kv.BraidKvManager {
	cfg := s.cfg_store.snapshot()
	if !cfg.braid_kv_enabled {
		return unsafe { nil }
	}
	if s.braid_mgr == unsafe { nil } {
		s.braid_mgr = kv.new_braid_kv_manager(kv.default_braid_compute_model('blackwell_sm120'),
			kv.braid_bw_from_probe_for_gpu('blackwell_sm120', 3500.0, 80.0, 131072.0))
	}
	return s.braid_mgr
}

fn (s &Scheduler) find_job_idx(jid int) int {
	for i, j in s.jobs {
		if j.id == jid {
			return i
		}
	}
	return -1
}

fn (mut s Scheduler) ensure_free_pages(need int) bool {
	return s.ensure_free_pages_for(need, 0)
}

fn (mut s Scheduler) ensure_free_pages_for(need int, protect_jid int) bool {
	if protect_jid != 0 {
		return s.ensure_free_pages_protecting(need, [protect_jid])
	}
	return s.ensure_free_pages_protecting(need, []int{})
}

// maybe_reclaim_vmm_slabs releases physically-free VMM slabs only when the
// allocation actually needs free pages. The normal growth path (free_list has
// enough pages) skips the O(layers*pages) reclaim scan entirely.
fn (mut s Scheduler) maybe_reclaim_vmm_slabs(need int) {
	if s.pt.free_list.len >= need || s.pt.vmm_pool.slab_bytes == 0 {
		return
	}
	s.vmm_slabs_reclaimed += u64(s.pt.reclaim_free_vmm_slabs())
}

fn (mut s Scheduler) ensure_free_pages_protecting(need int, protect_jids []int) bool {
	if s.pt.free_list.len >= need {
		return true
	}
	s.maybe_reclaim_vmm_slabs(need)
	_ = s.cluster_ctrl.on_vram_pressure(s.cluster_ctrl.residency.vram_reserve_mb, '',
		time.now().unix())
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
						_ = s.cluster_ctrl.check_kv_p2p_offload(u64(v.page_id) * 4096, u64(data.len))
						mut stored := true
						s.pt.store_offloaded_prefix_page(phash, data) or {
							stored = false
						}
						if stored
							&& (phash in s.pt.ram_pages || (s.pt.disk_tier != unsafe { nil } && phash in s.pt.disk_pages)) {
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
	// Offload-aware VRAM pressure relief: GDSF victim first, then LRU.
	for s.pt.free_list.len < need {
		if gdsf_pid := s.pt.evict_vram_gdsf_to_ram(kv.GdsfEvictConfig{}) {
			if gdsf_pid < 0 {
				break
			}
		} else if lru_pid := s.pt.evict_lru_to_ram() {
			if lru_pid < 0 {
				break
			}
		} else {
			break
		}
	}
	if s.pt.free_list.len >= need {
		return true
	}
	mut bmgr := s.active_braid_mgr()
	if bmgr != unsafe { nil } && s.jobs.len > 1 {
		used_blocks := s.pt.pages.len - s.pt.free_list.len
		valve_rids := bmgr.check_lru_safety_valve(used_blocks, s.pt.pages.len)
		for rid in valve_rids {
			if s.pt.free_list.len >= need || s.jobs.len <= 1 {
				break
			}
			if jid := parse_braid_job_id(rid) {
				if jid in protect_jids {
					continue
				}
				if _ := s.preempt_job(jid) {
					s.braid_evictions++
				}
			}
		}
		for s.pt.free_list.len < need && s.jobs.len > 1 {
			cand := bmgr.select_eviction(.vram) or { break }
			jid := parse_braid_job_id(cand.req_id) or { break }
			if jid in protect_jids {
				break
			}
			t0 := time.now().unix_micro()
			s.preempt_job(jid) or { break }
			elapsed_us := f64(time.now().unix_micro() - t0)
			bmgr.ml.update_observed(cand.to_tier, 1, elapsed_us)
			s.braid_evictions++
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
	if err_msg.to_lower().contains('graph') && stage != 'cuda_graph_capture' {
		_ = s.recovery.handle_graph_capture_failure(err_msg)
	}
	rec := s.recovery.contain_job_fault(jid, stage, err_msg)
	s.faulted_jobs++
	s.jobs[idx].faulted = true
	s.jobs[idx].finished = true
	s.jobs[idx].finish_reason = 'fault'
	s.release_job_resources(s.jobs[idx])
	return StepOutput{
		job_id:        jid
		finished:      true
		finish_reason: 'fault'
		error_msg:     rec.message
		graph_bucket:  bucket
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
		active_jobs:          s.jobs.len
		prefill_jobs:         pre_n
		decode_jobs:          dec_n
		completed_jobs:       s.completed_jobs
		cancelled_jobs:       s.cancelled_jobs
		faulted_jobs:         s.faulted_jobs
		preemptions:          s.preemptions
		total_prefill_tokens: s.total_prefill_tokens
		total_decode_tokens:  s.total_decode_tokens
		acc_a:                s.acc_a
		acc_w:                s.acc_w
		acc_src_a:            s.acc_src_a
		acc_src_w:            s.acc_src_w
		draft_accept_rate:    rate
		gs_hits:              gs_h
		gs_misses:            gs_m
		gs_chain_tokens:      gs_tok
		replay_hits:          s.replay_hits
		rewinds:              s.rewinds
		rep_penalty_hits:     s.rep_penalty_hits
		stop_hits:            s.stop_hits
		xpool_evictions:      s.pt.evictions_to_ram + s.pt.demotions_to_disk
		xpool_restores:       s.pt.restores
		last_graph_bucket:    s.last_graph_bucket
		mtp_skipped_steps:    s.mtp_skipped_steps
		radix_prefix_hits:    s.radix_prefix_hits
		radix_prefix_tokens:  u64(stdatomic.load_i64(&s.radix_prefix_tokens))
		radix_cached_pages:   s.radix_tree.cached_pages()
		prefix_ram_pages:     s.pt.ram_prefix_pages_count()
		prefix_disk_pages:    s.pt.disk_prefix_pages_count()
		prefix_ram_hits:      s.pt.prefix_ram_hits
		prefix_disk_hits:     s.pt.prefix_disk_hits
		eager_fallback:       s.recovery.eager_fallback
		config_epoch:         cfg.epoch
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
	sb.write_string("# sources' candidates price under the winning label. Sufficient for >=2-source\n")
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
	sb.write_string('es_bounded_slot_exhausted_total ${s.bounded_slot_exhausted}\n')
	sb.write_string('es_batch_spec_suppressed_steps_total ${s.batch_spec_suppressed_steps}\n')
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
	sb.write_string('es_prefix_coalesce_parks_total ${s.prefix_coalesce_parks}\n')
	sb.write_string('es_prefix_coalesce_hits_total ${s.prefix_coalesce_hits}\n')
	sb.write_string('es_prefix_coalesce_fallbacks_total ${s.prefix_coalesce_fallbacks}\n')
	sb.write_string('es_scheduler_steps_atomic ${s.counters.load_relaxed(counter_slot_steps)}\n')
	sb.write_string('es_transfer_cancel_epoch ${s.transfer_ring.cancel_epoch}\n')
	sb.write_string('es_last_batch_sample_params_len ${s.last_batch_sample_params.len}\n')
	sb.write_string('es_last_batch_hetero ${if s.last_batch_hetero { 1 } else { 0 }}\n')
	sb.write_string('es_last_cognition_plan_seq_weight_bytes ${s.last_cognition_plan.seq_weight_bytes}\n')
	sb.write_string('es_last_cognition_guard_gdn_ok ${if s.last_cognition_guard.gdn_zero_write_ok { 1 } else { 0 }}\n')
	sb.write_string('es_last_cognition_margin_winner ${s.last_cognition_guard.margin_winner_idx}\n')
	sb.write_string('es_sparse_rank_required ${if s.last_sparse_block_gate.requires_block_ranking { 1 } else { 0 }}\n')
	sb.write_string('es_sparse_total_blocks ${s.last_sparse_block_gate.total_blocks}\n')
	sb.write_string('es_sparse_block_budget ${s.last_sparse_block_gate.block_budget}\n')
	for slot_idx in 0 .. s.counters.capacity {
		label := s.counters.label_of(slot_idx)
		if label.len > 0 {
			sb.write_string('es_counter_slot{slot="${label}"} ${s.counters.load_relaxed(slot_idx)}\n')
		}
	}
	for bucket in 0 .. scratch_pool_buckets {
		sb.write_string('es_scratch_pool_free{bucket="${bucket}"} ${s.scratch_pool.free_count(bucket)}\n')
	}
	sb.write_string('es_gpu_budget_used_bytes ${if s.gpu_budget_ledger_ready { s.gpu_budget_ledger.used_bytes() } else { u64(0) }}\n')
	sb.write_string('es_gpu_budget_available_bytes ${if s.gpu_budget_ledger_ready { s.gpu_budget_ledger.available_bytes() } else { u64(0) }}\n')
	sb.write_string('es_cluster_last_disagg_beneficial ${if s.cluster_ctrl.last_disagg.should_disaggregate { 1 } else { 0 }}\n')
	sb.write_string('es_ecu_last_pressure_level ${int(s.ecu_sup.last_verdict.pressure)}\n')
	return sb.str()
}
