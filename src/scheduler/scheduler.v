module scheduler

import config

pub struct Job {
pub:
	id int
pub mut:
	prompt_left   int
	is_generating bool
	seq_len       int
	replay_streak int
}

pub struct Scheduler {
pub mut:
	cfg_store      &config.ConfigStore
	jobs           []Job
	prefill_rot    int
	admission_hint int
}

pub fn new_scheduler(cfg_store &config.ConfigStore) Scheduler {
	return Scheduler{
		cfg_store: cfg_store
		jobs: []Job{}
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
	// Apply shared chunk & single-job rotation independently of admission_hint shrink.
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
