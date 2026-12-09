module scheduler

import config
import draft
import kv
import recovery

pub struct SubmitReq {
pub:
	prompt_tokens   []u32
	max_new_tokens  int   = 128
	temperature     f32
	top_p           f32   = 1.0
	rep_penalty     f32   = 1.0
	stop_tokens     []u32
	snapshot_id     int   = -1
	enable_thinking bool  = true
	loop_passes     int   = 1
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
	job_id       int
	prefix       []u32
	draft_tokens []u32
	is_prefill   bool
	prefill_len  int
	loop_passes  int
}

pub struct ForwardVerifyOutput {
pub:
	accepted_count int
	next_token     u32
	mtp_tokens     []u32
	finished       bool
}

pub type ForwardFn = fn (inp ForwardVerifyInput) !ForwardVerifyOutput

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
	enable_thinking   bool = true
	loop_passes       int  = 1
	prefill_ingested  int
	cancelled         bool
	faulted           bool
	finished          bool
	finish_reason     string
	last_draft_source draft.DraftSource = .none
	last_mtp_tokens   []u32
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
	eager_fallback       bool
	config_epoch         u64
}

pub struct Scheduler {
pub mut:
	cfg_store            &config.ConfigStore
	jobs                 []Job
	store                &draft.MmapStore
	pt                   &kv.PageTable
	gdn_mgr              kv.GdnStateManager
	recovery             recovery.RecoveryManager
	prefill_rot          int
	admission_hint       int
	streams_row_cap      int
	next_job_id          int = 1
	forward_fn           ?ForwardFn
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
	return Scheduler{
		cfg_store: cfg_store
		jobs: []Job{}
		store: store
		pt: pt
		gdn_mgr: kv.new_gdn_state_manager(slot_cap, 16, cfg.gdn_staged)
		recovery: recovery.new_recovery_manager('/tmp/es_quarantine')
	}
}

pub fn (mut s Scheduler) set_forward_fn(f ForwardFn) {
	s.forward_fn = f
}

pub fn (mut s Scheduler) clear_forward_fn() {
	s.forward_fn = none
}

pub fn (mut s Scheduler) set_dry_run_accept_cap(cap int) {
	s.dry_run_accept_cap = cap
}

// set_streams_row_cap wires the named streams band's row capacity
// (registry 1.3b); see next_prefill_batch for how it clamps prefill chunks.
pub fn (mut s Scheduler) set_streams_row_cap(cap int) {
	if cap > 0 {
		s.streams_row_cap = cap
	}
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
	for s.pt.free_list.len < need {
		if _ := s.pt.reclaim_disk_synced() {
			continue
		}
		if _ := s.pt.evict_lru_to_ram() {
			s.admission_hint = 2
			continue
		}
		break
	}
	return s.pt.free_list.len >= need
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
	if req.prompt_tokens.len == 0 {
		return error('prompt_tokens must not be empty')
	}
	if req.prompt_tokens.len > cfg.max_seq_len {
		return error('prompt length ${req.prompt_tokens.len} exceeds max_seq_len ${cfg.max_seq_len}')
	}
	if enforce_cap && s.jobs.len >= cfg.max_batch_size {
		return error('scheduler batch full (${s.jobs.len}/${cfg.max_batch_size})')
	}
	if !s.ensure_free_pages(1) {
		return error('no KV pages available for new request')
	}
	mut job_id := wanted_id
	if job_id < 0 {
		job_id = s.next_job_id
	}
	if job_id >= s.next_job_id {
		s.next_job_id = job_id + 1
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
	}

	mut sam := draft.new_replay_sam(draft.default_sam_window)
	mut sidx := draft.new_suffix_index(cfg.hybrid_tokens)
	mut tokens := req.prompt_tokens.clone()
	mut prompt_left := tokens.len
	if initial_seq > 0 && initial_seq < tokens.len {
		// Prefix covered by CoW snapshot; only remaining tail needs prefill
		sam.ingest(tokens[..initial_seq])
		sidx.update(tokens[..initial_seq])
		prompt_left = tokens.len - initial_seq
	}

	passes := if req.loop_passes in [1, 2] { req.loop_passes } else { cfg.loop_passes }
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
		enable_thinking: req.enable_thinking
		loop_passes: passes
		prefill_ingested: initial_seq
	}
	return job_id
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
	for mut j in s.jobs {
		if j.id == id {
			j.gdn_state.stash_checkpoint(id)
			j.gdn_state.stage_discard()
			s.preemptions++
			s.admission_hint = 2
			for pid in j.page_ids {
				if pid >= 0 && pid < s.pt.pages.len && s.pt.pages[pid].ref_count == 1
					&& s.pt.pages[pid].state != .fp16_sink {
					if s.pt.disk_tier != unsafe { nil } {
						s.pt.demote_to_disk(pid) or {}
					}
				}
			}
			return
		}
	}
	return error('unknown job ${id}')
}

fn (mut s Scheduler) release_job_resources(j Job) {
	s.pt.free_sequence(j.id)
	if j.gdn_slot >= 0 {
		s.gdn_mgr.free_slot(j.gdn_slot) or {}
	}
}

pub fn (mut s Scheduler) next_prefill_batch() ([]int, int) {
	cfg := s.cfg_store.snapshot()
	mut chunk := cfg.chunk_size
	if s.admission_hint > 0 {
		s.admission_hint--
		chunk = if cfg.page_size < chunk { cfg.page_size } else { chunk }
	}
	mut prefilling := []int{}
	mut has_gen := false
	for j in s.jobs {
		if j.cancelled || j.faulted || j.finished {
			continue
		}
		if j.prompt_left > 0 {
			prefilling << j.id
		} else if j.is_generating {
			has_gen = true
		}
	}
	if prefilling.len == 0 {
		return []int{}, chunk
	}
	// Registry 1.3b: bound the batch's aggregate prefill rows to the named
	// streams band ('act_scratch_and_graph_desc.streams_f32') row capacity.
	// chunk_size (default 8192) exceeds it at prod geometry (819 rows); a
	// chunk past the band writes into the moe/expert bands (long-prompt
	// corruption). Capacity arrives from the model at wiring time; 0 = unset.
	if s.streams_row_cap > 0 {
		mut per_job := s.streams_row_cap / prefilling.len
		if per_job < 1 {
			per_job = 1
		}
		if per_job < chunk {
			chunk = per_job
		}
	}
	if has_gen && cfg.shared_chunk_size < cfg.chunk_size {
		if cfg.shared_chunk_size < chunk {
			chunk = cfg.shared_chunk_size
		}
		idx := s.prefill_rot % prefilling.len
		s.prefill_rot++
		return [prefilling[idx]], chunk
	}
	return prefilling, chunk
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
			}
		}
	}
	rcfg := draft.ReplayConfig{
		hybrid_tokens: cfg.hybrid_tokens
		max_tokens: cfg.replay_max_tokens
		gate_rounds: cfg.replay_gate_rounds
		relax_veto: cfg.replay_relax_veto
		skip_mtp: cfg.replay_skip_mtp
		batch_cap: cfg.replay_batch_cap
		ramp_cap: cfg.replay_ramp_cap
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
		sm := j.suffix_idx.match_fast(j.tokens, cfg.replay_max_tokens)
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

pub fn (mut s Scheduler) step_batch() ![]StepOutput {
	cfg := s.cfg_store.snapshot()
	pre_ids, chunk := s.next_prefill_batch()

	rcfg := draft.ReplayConfig{
		hybrid_tokens: cfg.hybrid_tokens
		max_tokens: cfg.replay_max_tokens
		gate_rounds: cfg.replay_gate_rounds
		relax_veto: cfg.replay_relax_veto
		skip_mtp: cfg.replay_skip_mtp
		batch_cap: cfg.replay_batch_cap
		ramp_cap: cfg.replay_ramp_cap
	}

	mut dec_n := 0
	mut replay_n := 0
	for j in s.jobs {
		if !j.cancelled && !j.faulted && !j.finished && j.is_generating {
			dec_n++
			if j.bandit.streak >= rcfg.gate_rounds {
				replay_n++
			}
		}
	}
	skip_mtp := rcfg.skip_mtp && dec_n > 0 && replay_n == dec_n
	if skip_mtp {
		s.mtp_skipped_steps++
	}

	// Estimate graph bucket for this batch step
	mut max_w := if skip_mtp { cfg.hybrid_tokens } else { cfg.mtp_draft_tokens }
	for j in s.jobs {
		if j.is_generating && j.bandit.cap > max_w {
			max_w = j.bandit.cap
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
	for idx := 0; idx < s.jobs.len; idx++ {
		mut j := s.jobs[idx]
		if j.cancelled || j.faulted || j.finished {
			continue
		}

		// Prefill phase
		if j.id in pre_ids && j.prompt_left > 0 {
			take := if j.prompt_left < chunk { j.prompt_left } else { chunk }
			start_pos := j.prefill_ingested
			end_pos := start_pos + take
			chunk_toks := j.tokens[start_pos..end_pos].clone()
			need_pages := (take + cfg.page_size - 1) / cfg.page_size + 1
			s.ensure_free_pages(need_pages)
			j.page_ids = s.pt.append_tokens_kv(j.id, chunk_toks) or {
				rec := s.recovery.contain_job_fault(j.id, 'prefill_kv', err.msg())
				s.faulted_jobs++
				s.jobs[idx].faulted = true
				s.jobs[idx].finished = true
				s.jobs[idx].finish_reason = 'fault'
				s.release_job_resources(s.jobs[idx])
				outputs << StepOutput{
					job_id: j.id
					finished: true
					finish_reason: 'fault'
					error_msg: rec.message
					graph_bucket: bucket
				}
				continue
			}
			j.gdn_state.advance_tokens(chunk_toks)
			j.sam.ingest(j.tokens[..end_pos])
			j.suffix_idx.update(j.tokens[..end_pos])
			// Greedy freeze: temperature==0 requests must not mutate the shared
			// n-gram store, so greedy text stays independent of store history.
			if cfg.gs_mmap_enabled && j.temperature != 0 {
				s.store.ingest_sequence(chunk_toks)
			}
			j.prefill_ingested = end_pos
			j.prompt_left -= take
			j.seq_len += take
			s.total_prefill_tokens += u64(take)
			if j.prompt_left == 0 {
				j.is_generating = true
			}
			s.jobs[idx] = j
			outputs << StepOutput{
				job_id: j.id
				prefill_toks: take
				graph_bucket: bucket
			}
			continue
		}

		if !j.is_generating {
			continue
		}

		// Decode phase: propose -> merge -> speculative KV/GDN advance -> verify -> accept/rewind
		j.sam.ingest(j.tokens)
		mut sm := j.sam.match_suffix_sam(cfg.hybrid_tokens, cfg.replay_max_tokens)
		if sm.matched < cfg.hybrid_tokens {
			sm = j.suffix_idx.match_fast(j.tokens, cfg.replay_max_tokens)
		}
		mtp_cand := if skip_mtp {
			[]u32{}
		} else if s.forward_fn != none {
			j.last_mtp_tokens.clone()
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
		}
		merged := draft.merge_drafts(mtp_cand, gs_cand, sm.draft, row_state)
		proposed := merged.tokens.len
		if merged.used_replay {
			s.replay_hits++
		}
		j.last_draft_source = merged.source

		j.gdn_state.stage_begin()
		if proposed > 0 {
			need_pages := (proposed + cfg.page_size - 1) / cfg.page_size + 1
			s.ensure_free_pages(need_pages)
			j.page_ids = s.pt.append_tokens_kv(j.id, merged.tokens) or {
				rec := s.recovery.contain_job_fault(j.id, 'decode_kv_speculate', err.msg())
				s.faulted_jobs++
				s.jobs[idx].faulted = true
				s.jobs[idx].finished = true
				s.jobs[idx].finish_reason = 'fault'
				s.release_job_resources(s.jobs[idx])
				outputs << StepOutput{
					job_id: j.id
					finished: true
					finish_reason: 'fault'
					error_msg: rec.message
					graph_bucket: bucket
				}
				continue
			}
			j.gdn_state.advance_tokens(merged.tokens)
		}

		// Verify via pluggable forward callback or built-in CPU dry-run oracle
		vout := if fwd := s.forward_fn {
			fwd(ForwardVerifyInput{
				job_id: j.id
				prefix: j.tokens.clone()
				draft_tokens: merged.tokens.clone()
				is_prefill: false
				loop_passes: j.loop_passes
			}) or {
				rec := s.recovery.contain_job_fault(j.id, 'forward_verify', err.msg())
				s.faulted_jobs++
				s.jobs[idx].faulted = true
				s.jobs[idx].finished = true
				s.jobs[idx].finish_reason = 'fault'
				s.release_job_resources(s.jobs[idx])
				outputs << StepOutput{
					job_id: j.id
					finished: true
					finish_reason: 'fault'
					error_msg: rec.message
					graph_bucket: bucket
				}
				continue
			}
		} else {
			s.dry_run_verify(&j, merged.tokens)
		}

		accepted := if vout.accepted_count < 0 {
			0
		} else if vout.accepted_count > proposed {
			proposed
		} else {
			vout.accepted_count
		}
		rewound := proposed - accepted

		if rewound > 0 {
			s.pt.rewind(j.id, rewound) or {
				rec := s.recovery.contain_job_fault(j.id, 'kv_rewind', err.msg())
				s.faulted_jobs++
				s.jobs[idx].faulted = true
				s.jobs[idx].finished = true
				s.jobs[idx].finish_reason = 'fault'
				s.release_job_resources(s.jobs[idx])
				outputs << StepOutput{
					job_id: j.id
					finished: true
					finish_reason: 'fault'
					error_msg: rec.message
					graph_bucket: bucket
				}
				continue
			}
			j.gdn_state.rewind(rewound) or {
				j.gdn_state.stage_discard()
				0
			}
			s.rewinds += u64(rewound)
		} else {
			j.gdn_state.stage_commit(accepted)
		}

		// Collect emitted tokens (accepted drafts + bonus next_token unless stopped earlier)
		mut emitted := []u32{cap: accepted + 1}
		mut hit_stop := vout.finished
		for i := 0; i < accepted; i++ {
			t := merged.tokens[i]
			emitted << t
			if t in j.stop_tokens {
				hit_stop = true
				break
			}
		}
		if !hit_stop {
			emitted << vout.next_token
			if vout.next_token in j.stop_tokens {
				hit_stop = true
			}
			// Append bonus token into KV and GDN
			s.ensure_free_pages(1)
			j.page_ids = s.pt.append_tokens_kv(j.id, [vout.next_token]) or { j.page_ids }
			j.gdn_state.advance_tokens([vout.next_token])
		}
		if hit_stop {
			s.stop_hits++
		}

		// Cap emitted tokens at max_new_tokens
		remaining_budget := j.max_new_tokens - j.generated_tokens
		if emitted.len > remaining_budget && remaining_budget >= 0 {
			emitted = emitted[..remaining_budget].clone()
		}

		for t in emitted {
			j.tokens << t
			j.seq_len++
			j.generated_tokens++
		}
		j.last_mtp_tokens = vout.mtp_tokens.clone()
		j.sam.ingest(j.tokens)
		j.suffix_idx.update(j.tokens)
		// Greedy freeze (decode side): same rule as the prefill site — a
		// temperature==0 request must not mutate the shared n-gram store.
		if cfg.gs_mmap_enabled && j.temperature != 0 {
			s.store.ingest_ladder(j.tokens)
		}
		if proposed > 0 {
			j.bandit.observe(rcfg, proposed, accepted)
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

		mut finished := false
		mut reason := ''
		if hit_stop {
			finished = true
			reason = 'stop'
		} else if j.generated_tokens >= j.max_new_tokens {
			finished = true
			reason = 'length'
		}
		if finished {
			j.finished = true
			j.finish_reason = reason
			s.completed_jobs++
			s.release_job_resources(j)
		}
		s.jobs[idx] = j
		outputs << StepOutput{
			job_id: j.id
			new_tokens: emitted
			finished: finished
			finish_reason: reason
			accepted_drafts: accepted
			proposed_drafts: proposed
			rewound_toks: rewound
			draft_source: merged.source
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
	return outputs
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
	mut out := 'es_prefill_jobs ${m.prefill_jobs}\n' +
		'es_decode_jobs ${m.decode_jobs}\n' +
		'es_completed_jobs_total ${m.completed_jobs}\n' +
		'es_cancelled_jobs_total ${m.cancelled_jobs}\n' +
		'es_faulted_jobs_total ${m.faulted_jobs}\n' +
		'es_preemptions_total ${m.preemptions}\n' +
		'es_prefill_tokens_total ${m.total_prefill_tokens}\n' +
		'es_decode_tokens_total ${m.total_decode_tokens}\n' +
		'es_draft_accepted_total ${m.acc_a}\n' +
		'es_draft_proposed_total ${m.acc_w}\n' +
		'es_draft_accept_rate ${m.draft_accept_rate:.4f}\n' +
		'# NOTE *_by_source labels carry the per-round MERGED draft source (merge_drafts\n' +
		'# winner, scheduler j.last_draft_source), not the per-candidate origin: losing\n' +
		'# sources\' candidates price under the winning label. Sufficient for >=2-source\n' +
		'# share gating; not for loser-skip pricing.\n'
	for i, nm in src_names {
		out += 'es_draft_accepted_by_source_total{source="${nm}"} ${m.acc_src_a[i]}\n'
	}
	for i, nm in src_names {
		out += 'es_draft_proposed_by_source_total{source="${nm}"} ${m.acc_src_w[i]}\n'
	}
	out += 'es_gs_lookup_hits_total ${m.gs_hits}\n' +
		'es_gs_misses_total ${m.gs_misses}\n' +
		'es_gs_chain_tokens_total ${m.gs_chain_tokens}\n' +
		'# es_gs_lookup_hit_rate = per-lookup probability [0,1] (rider truth set). The\n' +
		'# legacy es_gs_hit_rate gauge below stays the DEPRECATED pre-rider aggregate\n' +
		'# (chain-TOKENS over LOOKUP-COUNT, can exceed 1) — never for new claims;\n' +
		'# recomputable from *_total series. QA-GATES §6 erratum.\n' +
		'es_gs_lookup_hit_rate ${gs_rate:.4f}\n' +
		'es_replay_hits_total ${m.replay_hits}\n' +
		'es_rewinds_total ${m.rewinds}\n' +
		'es_xpool_evictions_total ${m.xpool_evictions}\n' +
		'es_xpool_restores_total ${m.xpool_restores}\n' +
		'es_last_graph_bucket ${m.last_graph_bucket}\n' +
		'es_mtp_skipped_steps_total ${m.mtp_skipped_steps}\n'
	return out
}
