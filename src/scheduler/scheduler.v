module scheduler

import config
import draft
import kv

pub struct Job {
pub:
	id int
pub mut:
	prompt_left   int
	is_generating bool
	seq_len       int
	tokens        []u32
	bandit        draft.ReplayBandit
	suffix_idx    draft.SuffixIndex
	gdn_state     kv.GdnSlotState
	page_ids      []int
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

pub struct Scheduler {
pub mut:
	cfg_store      &config.ConfigStore
	jobs           []Job
	store          &draft.MmapStore
	pt             &kv.PageTable
	prefill_rot    int
	admission_hint int
}

pub fn new_scheduler(cfg_store &config.ConfigStore, store &draft.MmapStore, pt &kv.PageTable) Scheduler {
	return Scheduler{
		cfg_store: cfg_store
		jobs: []Job{}
		store: store
		pt: pt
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
		if j.prompt_left > 0 {
			prefilling << j.id
		} else if j.is_generating {
			has_gen = true
		}
	}
	if prefilling.len == 0 {
		return []int{}, chunk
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
	bucket := select_graph_bucket(total_rows, cfg.graph_buckets)
	return StepSummary{
		prefill_jobs: pre_ids
		prefill_toks: if pre_ids.len > 0 { chunk } else { 0 }
		decode_jobs: dec_n
		graph_bucket: bucket
		draft_width: max_w
		skipped_mtp: skip_mtp
	}
}
