module config

import sync

pub struct RuntimeConfig {
pub mut:
	epoch              u64
	port               int    = 8888
	model_dir          string
	served_name        string = 'engine-synthesis'
	max_batch_size     int    = 6
	max_seq_len        int    = 393216
	page_size          int    = 256
	chunk_size         int    = 8192
	shared_chunk_size  int    = 4096
	draft_tokens       int    = 4
	hybrid_tokens      int    = 8
	replay_max_tokens  int    = 256
	replay_relax_veto  bool   = true
	replay_skip_mtp    bool   = true
	replay_batch_cap   bool   = true
	replay_ramp_cap    bool   = true
	sealkv_enabled     bool   = true
	sealkv_tail_pages  int    = 1
	xpool_reclaim      bool   = true
	cow_snapshots      bool   = true
	gdn_staged         bool   = true
	dual_stream_dma    bool   = true
	ple_hot_rows       int    = 16384
	ple_markov_pref    bool   = true
	moe_conf_topk      bool
	moe_conf_thresh    f32    = 0.92
	loop_passes        int    = 1
	graph_buckets      []int  = [8, 32, 64]
	sysmem_kv_mb       int    = 32768
	disk_cache_mb      int    = 51200
	gs_mmap_path       string
}

@[heap]
pub struct ConfigStore {
mut:
	mu  sync.RwMutex
	cfg RuntimeConfig
}

pub fn new_config_store(initial RuntimeConfig) &ConfigStore {
	return &ConfigStore{
		cfg: initial
	}
}

pub fn (mut s ConfigStore) snapshot() RuntimeConfig {
	s.mu.rlock()
	defer {
		s.mu.runlock()
	}
	return s.cfg
}

pub fn (mut s ConfigStore) set_knob(key string, val string) !u64 {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	match key {
		'replay_max_tokens' { s.cfg.replay_max_tokens = val.int() }
		'replay_relax_veto' { s.cfg.replay_relax_veto = val == '1' || val == 'true' }
		'replay_skip_mtp' { s.cfg.replay_skip_mtp = val == '1' || val == 'true' }
		'replay_batch_cap' { s.cfg.replay_batch_cap = val == '1' || val == 'true' }
		'replay_ramp_cap' { s.cfg.replay_ramp_cap = val == '1' || val == 'true' }
		'moe_conf_topk' { s.cfg.moe_conf_topk = val == '1' || val == 'true' }
		'moe_conf_thresh' { s.cfg.moe_conf_thresh = val.f32() }
		'loop_passes' { s.cfg.loop_passes = val.int() }
		'chunk_size' { s.cfg.chunk_size = val.int() }
		else { return error('unknown or boot-hard knob: ${key}') }
	}
	s.cfg.epoch++
	return s.cfg.epoch
}
