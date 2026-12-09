module config

import strconv
import sync

pub const default_contexts = 6
pub const default_max_seq_len = 393216
pub const default_page_size = 256

pub struct RuntimeConfig {
pub mut:
	epoch              u64
	port               int    = 8888
	model_dir          string
	served_name        string = 'engine-synthesis'
	api_key            string
	max_batch_size     int    = 6
	max_seq_len        int    = default_max_seq_len
	contexts           int    = default_contexts
	page_size          int    = default_page_size
	chunk_size         int    = 8192
	shared_chunk_size  int    = 4096
	draft_tokens       int    = 4
	mtp_draft_tokens   int    = 4
	hybrid_tokens      int    = 8
	gs_mmap_enabled    bool   = true
	gs_mtp_ride        bool   = true
	gs_union           bool   = true
	min_gs_draft_len   int    = 3
	replay_max_tokens  int    = 256
	replay_gate_rounds int    = 1
	replay_relax_veto  bool   = true
	replay_skip_mtp    bool   = true
	replay_batch_cap   bool   = true
	replay_ramp_cap    bool   = true
	sealkv_enabled     bool   = true
	sealkv_tail_pages  int    = 1
	xpool_reclaim      bool   = true
	cow_snapshots      bool   = true
	gdn_staged         bool   = true
	// I-1 phase-1 (boot #2): multi-row CUDA-graph capture gate. When true,
	// decode forwards with bsz==1 and rows>1 (draft-verify batches) may use
	// captured graphs keyed by exact width (see cuda.GraphBucketKey.rows).
	// Env-only (EXL3_DEV_EXTENTS), default OFF: zero executable-line change.
	dev_extents        bool
	dual_stream_dma    bool   = true
	ple_hot_rows       int    = 16384
	ple_markov_pref    bool   = true
	moe_conf_topk      bool
	moe_conf_thresh    f32    = 0.92
	nvfp4_online       bool   = true
	nvfp4_fast_q       bool   = true
	nvfp4_fast_dq      bool   = true
	loop_passes        int    = 1
	graph_buckets      []int  = [8, 32, 64]
	sysmem_kv_mb       int    = 32768
	disk_cache_mb      int    = 51200
	disk_tier_path     string = '/tmp/es_disk_tier'
	disk_tier_limit_gb int    = 50
	gs_mmap_path       string
}

@[heap]
pub struct ConfigStore {
mut:
	mu  sync.RwMutex
	cfg RuntimeConfig
}

pub fn new_config_store(initial RuntimeConfig) &ConfigStore {
	mut cfg := initial
	if cfg.contexts <= 0 {
		cfg.contexts = if cfg.max_batch_size > 0 { cfg.max_batch_size } else { default_contexts }
	}
	if cfg.max_batch_size <= 0 {
		cfg.max_batch_size = cfg.contexts
	}
	if cfg.mtp_draft_tokens <= 0 && cfg.draft_tokens > 0 {
		cfg.mtp_draft_tokens = cfg.draft_tokens
	} else if cfg.draft_tokens <= 0 && cfg.mtp_draft_tokens > 0 {
		cfg.draft_tokens = cfg.mtp_draft_tokens
	}
	if cfg.disk_tier_limit_gb <= 0 && cfg.disk_cache_mb > 0 {
		cfg.disk_tier_limit_gb = (cfg.disk_cache_mb + 1023) / 1024
	} else if cfg.disk_cache_mb <= 0 && cfg.disk_tier_limit_gb > 0 {
		cfg.disk_cache_mb = cfg.disk_tier_limit_gb * 1024
	}
	return &ConfigStore{
		cfg: cfg
	}
}

pub fn total_context_tokens(cfg RuntimeConfig) i64 {
	ctx := if cfg.contexts > 0 { cfg.contexts } else { cfg.max_batch_size }
	return i64(ctx) * i64(cfg.max_seq_len)
}

pub fn validate_config(cfg RuntimeConfig) ! {
	if cfg.port <= 0 || cfg.port > 65535 {
		return error('invalid port: ${cfg.port}')
	}
	if cfg.served_name.trim_space().len == 0 {
		return error('served_name must not be empty')
	}
	if cfg.max_batch_size <= 0 || cfg.contexts <= 0 {
		return error('max_batch_size and contexts must be > 0')
	}
	if cfg.max_seq_len <= 0 {
		return error('max_seq_len must be > 0')
	}
	if cfg.page_size <= 0 || (cfg.page_size & (cfg.page_size - 1)) != 0 {
		return error('page_size must be a positive power of 2, got ${cfg.page_size}')
	}
	// EXL3_PAGE_SIZE is honored into cfg.page_size, but only 256 is currently
	// executable: loader.plan_model_arenas reserves the sealkv_fp16_sink_tail
	// region assuming 256-token pages (max_batch * 2 * 256 * kv_heads * head_dim),
	// so any other value silently under/over-sizes that arena. Reject loudly
	// instead of mis-sizing; revisit when the reservation is page_size-aware.
	if cfg.page_size != default_page_size {
		return error('page_size ${cfg.page_size} is not supported: KV arena + sealkv sink-tail sizing assume ${default_page_size}-token pages; only page_size=${default_page_size} boots today')
	}
	if cfg.sealkv_tail_pages < 1 || cfg.sealkv_tail_pages > 16 {
		return error('sealkv_tail_pages must be in 1..16, got ${cfg.sealkv_tail_pages}')
	}
	if cfg.loop_passes < 1 || cfg.loop_passes > 4 {
		return error('loop_passes must be 1..4, got ${cfg.loop_passes}')
	}
	if cfg.mtp_draft_tokens < 0 || cfg.mtp_draft_tokens > 32 {
		return error('mtp_draft_tokens must be in 0..32, got ${cfg.mtp_draft_tokens}')
	}
	if cfg.min_gs_draft_len < 1 || cfg.min_gs_draft_len > 32 {
		return error('min_gs_draft_len must be in 1..32, got ${cfg.min_gs_draft_len}')
	}
	if cfg.replay_max_tokens < 1 || cfg.replay_max_tokens > 4096 {
		return error('replay_max_tokens must be in 1..4096, got ${cfg.replay_max_tokens}')
	}
	if cfg.replay_gate_rounds < 0 || cfg.replay_gate_rounds > 16 {
		return error('replay_gate_rounds must be in 0..16, got ${cfg.replay_gate_rounds}')
	}
	if cfg.moe_conf_thresh < 0.0 || cfg.moe_conf_thresh > 1.0 {
		return error('moe_conf_thresh must be in 0.0..1.0, got ${cfg.moe_conf_thresh}')
	}
	if cfg.chunk_size <= 0 || cfg.shared_chunk_size <= 0 || cfg.shared_chunk_size > cfg.chunk_size {
		return error('invalid chunk sizes: chunk=${cfg.chunk_size} shared=${cfg.shared_chunk_size}')
	}
	// An EMPTY graph_buckets set is legal and means CUDA graphs are disabled
	// (EXL3_GRAPH_BUCKETS=0). The eager launch path already handles it:
	// server/http.v gates batch.use_cuda_graph on graph_buckets.len > 0, and
	// qwen4_exp.v forward() requires bucket > 0 in can_graph, so rows > 0
	// decode falls through to execute_layer_pipeline without capture.
	for b in cfg.graph_buckets {
		if b <= 0 {
			return error('graph_buckets values must be > 0, got ${b}')
		}
	}
	if cfg.disk_tier_limit_gb < 0 {
		return error('disk_tier_limit_gb must be >= 0')
	}
}

pub fn (mut s ConfigStore) snapshot() RuntimeConfig {
	s.mu.rlock()
	defer {
		s.mu.runlock()
	}
	mut snap := s.cfg
	snap.graph_buckets = s.cfg.graph_buckets.clone()
	return snap
}

fn parse_bool(val string, key string) !bool {
	v := val.trim_space().to_lower()
	return match v {
		'1', 'true', 'yes', 'on' { true }
		'0', 'false', 'no', 'off' { false }
		else { error(tag_violation('invalid boolean value: ${val}', key, 'parse', '{"enum_values":["true","false"]}')) }
	}
}

fn parse_int_range(val string, min_v int, max_v int, name string) !int {
	parsed := strconv.atoi(val.trim_space()) or {
		return error('invalid integer for ${name}: ${val}')
	}
	if parsed < min_v || parsed > max_v {
		return error(tag_violation('${name} out of range [${min_v}..${max_v}]: ${parsed}',
			name, 'range', '{"min":${min_v},"max":${max_v}}'))
	}
	return parsed
}

// parse_desc_int validates an int knob against its descriptor's static bounds —
// the descriptor table is the single source; the 400 cites the served bounds.
fn parse_desc_int(val string, key string) !int {
	d := knob_descriptors()[key] or {
		return error('unknown knob: ${key}')
	}
	return parse_int_range(val, int(d.min_v), int(d.max_v), key)!
}

fn parse_buckets(val string) ![]int {
	sentinel := val.trim_space().to_lower()
	if sentinel in ['', '0', 'off', 'false', 'no'] {
		return []int{} // explicit disable: empty bucket set == CUDA graphs off
	}
	parts := val.split(',')
	mut out := []int{cap: parts.len}
	for p in parts {
		t := p.trim_space()
		if t.len == 0 {
			continue
		}
		v := parse_int_range(t, int(knob_descriptors()['graph_buckets']!.min_v), int(knob_descriptors()['graph_buckets']!.max_v), 'graph_buckets')!
		out << v
	}
	if out.len == 0 {
		return error('graph_buckets must contain at least one positive integer')
	}
	out.sort()
	return out
}

pub fn (mut s ConfigStore) set_knob(key string, val string) !u64 {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	apply_knob_locked(mut s.cfg, key, val)!
	s.cfg.epoch++
	return s.cfg.epoch
}

pub fn (mut s ConfigStore) update_knobs(updates map[string]string) !u64 {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	mut next := s.cfg
	next.graph_buckets = s.cfg.graph_buckets.clone()
	for k, v in updates {
		apply_knob_locked(mut next, k, v)!
	}
	validate_config(next)!
	next.epoch = s.cfg.epoch + 1
	s.cfg = next
	return s.cfg.epoch
}

fn apply_knob_locked(mut cfg RuntimeConfig, key string, val string) ! {
	match key {
		'served_name' {
			clean := val.trim_space()
			if clean.len == 0 {
				return error(tag_violation('served_name must not be empty', 'served_name', 'not_empty', '{"min_len":1}'))
			}
			cfg.served_name = clean
		}
		'api_key' {
			cfg.api_key = val
		}
		'chunk_size' {
			v := parse_int_range(val, int(knob_descriptors()['chunk_size']!.min_v), cfg.max_seq_len, key)!
			cfg.chunk_size = v
			if cfg.shared_chunk_size > v {
				cfg.shared_chunk_size = v
			}
		}
		'shared_chunk_size' {
			cfg.shared_chunk_size = parse_int_range(val, int(knob_descriptors()['shared_chunk_size']!.min_v), cfg.chunk_size, key)!
		}
		'draft_tokens', 'mtp_draft_tokens' {
			v := parse_desc_int(val, key)!
			cfg.draft_tokens = v
			cfg.mtp_draft_tokens = v
		}
		'hybrid_tokens' {
			cfg.hybrid_tokens = parse_desc_int(val, key)!
		}
		'gs_mmap_enabled' {
			cfg.gs_mmap_enabled = parse_bool(val, key)!
		}
		'gs_mtp_ride' {
			cfg.gs_mtp_ride = parse_bool(val, key)!
		}
		'gs_union' {
			cfg.gs_union = parse_bool(val, key)!
		}
		'min_gs_draft_len' {
			cfg.min_gs_draft_len = parse_desc_int(val, key)!
		}
		'replay_max_tokens' {
			cfg.replay_max_tokens = parse_desc_int(val, key)!
		}
		'replay_gate_rounds' {
			cfg.replay_gate_rounds = parse_desc_int(val, key)!
		}
		'replay_relax_veto' {
			cfg.replay_relax_veto = parse_bool(val, key)!
		}
		'replay_skip_mtp' {
			cfg.replay_skip_mtp = parse_bool(val, key)!
		}
		'replay_batch_cap' {
			cfg.replay_batch_cap = parse_bool(val, key)!
		}
		'dev_extents' {
			// I-1 phase-1 gate. Live like the other rider knobs; graphs and
			// captured buckets persist, so flip-off returns to eager verify.
			cfg.dev_extents = parse_bool(val, key)!
		}
		'replay_ramp_cap' {
			cfg.replay_ramp_cap = parse_bool(val, key)!
		}
		'sealkv_enabled' {
			cfg.sealkv_enabled = parse_bool(val, key)!
		}
		'sealkv_tail_pages' {
			cfg.sealkv_tail_pages = parse_desc_int(val, key)!
		}
		'xpool_reclaim' {
			cfg.xpool_reclaim = parse_bool(val, key)!
		}
		'cow_snapshots' {
			cfg.cow_snapshots = parse_bool(val, key)!
		}
		'gdn_staged' {
			cfg.gdn_staged = parse_bool(val, key)!
		}
		'dual_stream_dma' {
			cfg.dual_stream_dma = parse_bool(val, key)!
		}
		'ple_markov_pref' {
			cfg.ple_markov_pref = parse_bool(val, key)!
		}
		'moe_conf_topk' {
			cfg.moe_conf_topk = parse_bool(val, key)!
		}
		'moe_conf_thresh' {
			md := knob_descriptors()['moe_conf_thresh']!
			f := strconv.atof64(val.trim_space()) or {
				return error('invalid float for moe_conf_thresh: ${val}')
			}
			if f < md.min_v || f > md.max_v {
				return error(tag_violation('moe_conf_thresh out of range [${fmt_num(md.min_v)}..${fmt_num(md.max_v)}]: ${f}',
					'moe_conf_thresh', 'range', '{"min":${fmt_num(md.min_v)},"max":${fmt_num(md.max_v)}}'))
			}
			cfg.moe_conf_thresh = f32(f)
		}
		'nvfp4_online' {
			cfg.nvfp4_online = parse_bool(val, key)!
		}
		'nvfp4_fast_q' {
			cfg.nvfp4_fast_q = parse_bool(val, key)!
		}
		'nvfp4_fast_dq' {
			cfg.nvfp4_fast_dq = parse_bool(val, key)!
		}
		'loop_passes' {
			cfg.loop_passes = parse_desc_int(val, key)!
		}
		'graph_buckets' {
			cfg.graph_buckets = parse_buckets(val)!
		}
		'disk_tier_limit_gb' {
			gb := parse_desc_int(val, key)!
			cfg.disk_tier_limit_gb = gb
			cfg.disk_cache_mb = gb * 1024
		}
		'disk_cache_mb' {
			mb := parse_desc_int(val, key)!
			cfg.disk_cache_mb = mb
			cfg.disk_tier_limit_gb = (mb + 1023) / 1024
		}
		'port', 'model_dir', 'max_batch_size', 'max_seq_len', 'contexts', 'page_size',
		'ple_hot_rows', 'sysmem_kv_mb', 'gs_mmap_path', 'disk_tier_path' {
			return error(tag_violation('boot-hard knob requires restart: ${key}', key,
				'boot_hard', '{}'))
		}
		else {
			// Descriptor table is the single source for the valid-name list
			// (unknown-knob 400 enumerates it — server-side counterpart of the
			// unknown-tool-pin precedent, thread:6afb3cd1 rubric).
			valid := str_arr_json(knob_names_sorted())
			return error(tag_violation('unknown knob: ${key} (valid knobs: ${knob_names_sorted().join(', ')})',
				key, 'unknown_knob', '{"valid_knobs":${valid}}'))
		}
	}
}
