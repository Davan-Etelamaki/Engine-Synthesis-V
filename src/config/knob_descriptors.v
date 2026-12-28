module config



// KnobDescriptor is the single server-side source of truth for knob metadata:
// type, unit, static bounds, suggested step, hot (live-apply) vs boot-hard, and
// enum domains. Three consumers read this table and nothing else:
//   1. GET /admin/knobs embeds `knob_descriptors_json()` alongside the flat values
//      (additive: flat keys and their order are unchanged);
//   2. apply_knob_locked (runtime_config.v) validates against the same bounds, so a
//      400 can cite exactly the boundary the descriptor serves;
//   3. evidence audit rows store descriptor `type` verbatim (config_ns.value_type).
// Adding a knob means adding exactly one row here plus its apply arm; the console
// and CLI render new knobs typed without client-side tables.
pub struct KnobDescriptor {
pub mut:
	typ         string   // int | float | bool | enum | string | list_int
	unit        string   // '' when dimensionless
	min_v       f64      // meaningful for int/float/list_int (list_int: per element)
	max_v       f64      // meaningful for int/float/list_int
	step        f64      // UI increment hint; 0 = unset
	hot         bool     // false = boot-hard, requires restart
	max_ref     string   // non-empty => live max couples to this knob (see apply_knob_locked)
	write_only  bool     // true => POST-accepted but not returned by GET (secret); console renders a blank write-only input
	off_values  []string // non-empty for list_int: sentinel tokens that mean "off" (e.g. graph_buckets)
	enum_values []string // non-empty for typ == 'enum' (includes boolean domains)
}

// Internal marker separating the human-readable error message from structured
// violation fields carried inside V error strings (unit separator, never appears
// in messages). The /admin/knobs handler decodes this to build the machine-
// readable 400 envelope; CLI/console keep showing the clean message.
pub const violation_sep = '\x1f'

pub struct KnobViolation {
	pub param      string
	pub code       string // range | enum_values | parse
	pub constraint string // JSON fragment: {"min":64,"max":393216} / {"enum_values":[...]}
}

// tag_violation appends the structured violation payload to an error message.
pub fn tag_violation(msg string, param string, code string, constraint string) string {
	return '${msg}${violation_sep}${param}${violation_sep}${code}${violation_sep}${constraint}'
}

// split_violation separates a tagged error into its clean message and structured
// fields; untagged errors (invalid_json, unknown endpoints, ...) come back with
// had == false and the message unchanged.
pub fn split_violation(err string) (string, bool, KnobViolation) {
	if !err.contains(violation_sep) {
		return err, false, KnobViolation{}
	}
	parts := err.split(violation_sep)
	if parts.len != 4 {
		return err, false, KnobViolation{}
	}
	return parts[0], true, KnobViolation{
		param:      parts[1]
		code:       parts[2]
		constraint: parts[3]
	}
}

fn desc_int(min_v int, max_v int, hot bool) KnobDescriptor {
	return KnobDescriptor{ typ: 'int', unit: '', min_v: f64(min_v), max_v: f64(max_v), step: 1, hot: hot }
}

fn desc_int_unit(_name string, min_v int, max_v int, unit string, hot bool) KnobDescriptor {
	return KnobDescriptor{ typ: 'int', unit: unit, min_v: f64(min_v), max_v: f64(max_v), step: 1, hot: hot }
}

fn desc_bool() KnobDescriptor {
	return KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         true
		enum_values: ['true', 'false']
	}
}

// Boot-hard knobs are rejected by POST before range checks (restart-required),
// so their bounds are informational for rendering only.
fn desc_hard_str(unit string) KnobDescriptor {
	return KnobDescriptor{ typ: 'string', unit: unit, step: 0, hot: false }
}

fn desc_hard_i(unit string, min_v int, max_v int) KnobDescriptor {
	return KnobDescriptor{ typ: 'int', unit: unit, min_v: f64(min_v), max_v: f64(max_v), step: 1, hot: false }
}

// knob_descriptors returns the full descriptor table keyed by knob name. Keys and
// the apply_knob_locked arms must stay in lockstep; the admin_surface conformance
// leg asserts bidirectional completeness so drift fails the suite.
pub fn knob_descriptors() map[string]KnobDescriptor {
	mut d := map[string]KnobDescriptor{}
	// -- writable hot knobs (bounds identical to apply_knob_locked) --
	d['served_name'] = KnobDescriptor{ typ: 'string', hot: true }
	d['api_key'] = KnobDescriptor{ typ: 'string', hot: true, write_only: true }
	d['chunk_size'] = KnobDescriptor{ typ: 'int', unit: 'tokens', min_v: 64, max_v: 393216, step: 1, hot: true, max_ref: 'max_seq_len' }
	d['shared_chunk_size'] = KnobDescriptor{ typ: 'int', unit: 'tokens', min_v: 64, max_v: 393216, step: 1, hot: true, max_ref: 'chunk_size' }
	d['draft_tokens'] = desc_int_unit('draft_tokens', 0, 32, 'tokens', true)
	d['mtp_draft_tokens'] = desc_int_unit('mtp_draft_tokens', 0, 32, 'tokens', true)
	d['hybrid_tokens'] = desc_int_unit('hybrid_tokens', 1, 64, 'tokens', true)
	d['gs_mmap_enabled'] = desc_bool()
	d['gs_mtp_ride'] = desc_bool()
	d['gs_union'] = desc_bool()
	d['ev_draft_enabled'] = desc_bool()
	d['photon_enabled'] = desc_bool()
	d['profile_stages'] = desc_bool()
	d['sloweave_target_itl_ms'] = desc_int_unit('sloweave_target_itl_ms', 5, 500, 'ms', true)
	d['min_gs_draft_len'] = desc_int_unit('min_gs_draft_len', 1, 32, 'tokens', true)
	d['replay_max_tokens'] = desc_int_unit('replay_max_tokens', 1, 4096, 'tokens', true)
	d['replay_gate_rounds'] = desc_int(0, 16, true)
	d['replay_relax_veto'] = desc_bool()
	d['replay_skip_mtp'] = desc_bool()
	d['replay_batch_cap'] = desc_bool()
	d['replay_ramp_cap'] = desc_bool()
	d['replay_hyst'] = desc_bool()
	d['replay_anchor_chunk'] = desc_bool()
	d['sealkv_enabled'] = desc_bool()
	d['sealkv_tail_pages'] = desc_int_unit('sealkv_tail_pages', 1, 16, 'pages', true)
	d['xpool_reclaim'] = desc_bool()
	d['cow_snapshots'] = desc_bool()
	d['gdn_staged'] = desc_bool()
	d['gdn_deltalog_window'] = KnobDescriptor{
		typ:         'int'
		unit:        'steps'
		min_v:       0
		max_v:       16
		step:        8
		hot:         true
		enum_values: ['0', '8', '16']
	}
	d['hc_int8'] = desc_bool()
	d['hc_int4'] = desc_bool()
	d['gr_coop_enabled'] = desc_bool()
	d['pdl_enabled'] = desc_bool()
	d['mtp_shortlist_blocks'] = desc_int_unit('mtp_shortlist_blocks', 0, 1940, 'blocks', true)
	d['prefill_nvfp4_enabled'] = desc_bool()
	d['moe_spec_budget'] = desc_int_unit('moe_spec_budget', 0, 512, 'experts', true)
	d['spec_tree_enabled'] = desc_bool()
	d['triangle_mix_start_qsa'] = desc_int_unit('triangle_mix_start_qsa', 0, 64, 'qsa_layer', true)
	d['uniprefill_keep_ratio'] = KnobDescriptor{ typ: 'float', unit: 'ratio', min_v: 0.25, max_v: 1.0, step: 0.05, hot: true }
	d['qsa_sparse_enabled'] = desc_bool()
	d['lm_head_screen_enabled'] = desc_bool()
	d['draft_lm_32k_enabled'] = desc_bool()
	d['batch_spec_enabled'] = desc_bool()
	d['spec_leviathan_enabled'] = desc_bool()
	d['batch_mr_splitkv_enabled'] = desc_bool()
	d['batch_homogeneous_sampler_enabled'] = desc_bool()
	d['dflash_block2_enabled'] = desc_bool()
	d['dflash_block2_thresh'] = KnobDescriptor{ typ: 'float', unit: 'probability', min_v: 0.0, max_v: 1.0, step: 0.01, hot: true }
	d['dflash_confidence_thresh'] = KnobDescriptor{ typ: 'float', unit: 'probability', min_v: 0.0, max_v: 1.0, step: 0.01, hot: true }
	d['dflash_tree_row_cost'] = KnobDescriptor{ typ: 'float', unit: 'cost', min_v: 0.0, max_v: 1.0, step: 0.005, hot: true }
	d['dflash_target_layer_offset'] = desc_int(-1, 1, true)
	d['time_share_short_prompt_threshold'] = desc_int_unit('time_share_short_prompt_threshold', 0, 16384, 'tokens', true)
	d['time_share_window_cap'] = desc_int_unit('time_share_window_cap', 64, 8192, 'tokens', true)
	d['time_share_decode_share'] = KnobDescriptor{ typ: 'float', unit: 'ratio', min_v: 0.10, max_v: 0.95, step: 0.05, hot: true }
	d['dflash_pres_penalty_enabled'] = desc_bool()
	d['dflash_mlp_fp8'] = desc_bool()
	d['dflash_banded_lm_enabled'] = desc_bool()
	d['gdn_state_int8'] = desc_bool()
	d['moe_ballot_verify_enabled'] = desc_bool()
	d['spec_adapt_k'] = desc_bool()
	d['aux_stream_overlap'] = desc_bool()
	d['async_attn_enabled'] = desc_bool()
	d['async_attn_max_splits'] = desc_int_unit('async_attn_max_splits', 0, 128, 'splits', true)
	d['nvfp4_4over6_enabled'] = desc_bool()
	d['moe_lda_enabled'] = desc_bool()
	d['gdn_state_ef_enabled'] = desc_bool()
	d['hydragen_prefix_enabled'] = desc_bool()
	d['suffix_replay_enabled'] = desc_bool()
	d['xgrammar_cache_enabled'] = desc_bool()
	d['sparse_spec_enabled'] = desc_bool()
	d['dual_stream_dma'] = desc_bool()
	d['ple_markov_pref'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['ple_gpu_resident'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['moe_conf_topk'] = desc_bool()
	d['moe_conf_thresh'] = KnobDescriptor{ typ: 'float', unit: 'probability', min_v: 0.0, max_v: 1.0, step: 0.01, hot: true }
	d['loop_passes'] = desc_int_unit('loop_passes', 1, 4, 'passes', true)
	d['graph_buckets'] = KnobDescriptor{
		typ:        'list_int'
		unit:       'batch widths'
		min_v:      1
		max_v:      8192
		step:       0
		hot:        true
		off_values: ['', '0', 'off', 'false', 'no'] // whole-value sentinels: empty bucket set == CUDA graphs off
	}
	d['disk_tier_limit_gb'] = desc_int_unit('disk_tier_limit_gb', 0, 16384, 'GiB', false)
	d['disk_cache_mb'] = desc_int_unit('disk_cache_mb', 0, 16777216, 'MiB', false) // 16384 GiB expressed in MiB
	d['vram_reserve_gib'] = KnobDescriptor{ typ: 'float', unit: 'GiB', min_v: 0.0, max_v: 64.0, step: 0.5, hot: false }
	d['recurrent_checkpoint_interval_pp'] = desc_int_unit('recurrent_checkpoint_interval_pp', 0, 262144, 'tokens', true)
	d['default_enable_thinking'] = KnobDescriptor{
		typ:         'enum'
		hot:         true
		enum_values: ['auto', 'true', 'false']
	}
	d['log_prompt'] = desc_bool()
	d['log_chat_requests'] = desc_bool()
	d['draft_mode'] = KnobDescriptor{
		typ:         'enum'
		hot:         true
		enum_values: ['mtp', 'hybrid', 'dflash', 'ngram', 'off']
	}
	d['loopcd_omega'] = KnobDescriptor{ typ: 'float', unit: '', min_v: 0.0, max_v: 2.0, step: 0.05, hot: true }
	d['loopcd_ref'] = desc_int(0, 4, true)
	d['loop_cd_enabled'] = desc_bool()
	d['loop_cd_delta_thresh'] = KnobDescriptor{ typ: 'float', unit: '', min_v: 0.0, max_v: 1.0, step: 0.01, hot: true }
	d['loop_cd_conf_thresh'] = KnobDescriptor{ typ: 'float', unit: '', min_v: 0.0, max_v: 1.0, step: 0.01, hot: true }
	d['loop_recur_gate'] = KnobDescriptor{ typ: 'float', unit: '', min_v: 0.0, max_v: 1.0, step: 0.05, hot: true }
	d['answer_temp'] = KnobDescriptor{ typ: 'float', unit: '', min_v: -1.0, max_v: 2.0, step: 0.05, hot: true }
	d['power_mode'] = KnobDescriptor{
		typ:         'enum'
		hot:         true
		enum_values: ['full', 'auto', 'eco']
	}
	d['deterministic'] = desc_bool()
	d['prefill_yield_chunks'] = desc_int_unit('prefill_yield_chunks', 0, 64, 'chunks', true)
	d['gpu_health_interval_s'] = desc_int_unit('gpu_health_interval_s', 1, 3600, 's', true)
	d['stall_sentinel_s'] = desc_int_unit('stall_sentinel_s', 0, 86400, 's', true)
	d['exit_if_gpu_dead'] = desc_bool()
	d['drop_cache_on_exit'] = desc_bool()
	d['prefill_profile'] = KnobDescriptor{
		typ:         'enum'
		hot:         true
		enum_values: ['balanced', 'low_latency', 'throughput', 'eco']
	}
	// -- boot-hard knobs (hot: false; POST answers restart-required 400) --
	d['port'] = desc_hard_i('', 1, 65535)
	d['model_dir'] = desc_hard_str('')
	d['max_batch_size'] = desc_hard_i('rows', 1, 4096)
	d['max_seq_len'] = desc_hard_i('tokens', 64, 393216)
	d['total_kv_tokens'] = desc_hard_i('tokens', 0, 100663296)
	d['contexts'] = desc_hard_i('lanes', 1, 4096)
	d['page_size'] = desc_hard_i('tokens', 1, 4096)
	d['ple_hot_rows'] = desc_hard_i('rows', 0, 1048576)
	d['sysmem_kv_mb'] = desc_int_unit('sysmem_kv_mb', 0, 2097152, 'MiB', false)
	d['host_ram_reserve_mb'] = desc_hard_i('MiB', 0, 524288)
	d['host_ram_limit_mb'] = desc_hard_i('MiB', 0, 16777216)
	d['gs_mmap_path'] = desc_hard_str('')
	d['disk_tier_path'] = desc_hard_str('')
	d['weight_keeper_sock'] = desc_hard_str('')
	d['gdn_state_f16'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['sysmem_recurrent_mb'] = desc_hard_i('MiB', 0, 524288)
	d['sysmem_multimodal_mb'] = desc_hard_i('MiB', 0, 65536)
	d['vision_enabled'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['ngram_ram'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['warmup'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['loop_overlay_path'] = desc_hard_str('')
	d['kva_split_layer'] = desc_hard_i('layer', -1, 128)
	d['lora_spec'] = desc_hard_str('')
	d['abl_proj_path'] = desc_hard_str('')
	d['draft_model_dir'] = desc_hard_str('')
	d['dflash_model_dir'] = desc_hard_str('')
	d['gdn_state_fp32_mask'] = KnobDescriptor{ typ: 'int', unit: 'bitmask', min_v: 0, max_v: 18446744073709551615.0, step: 1, hot: true }
	d['gdn_state_fp8s_mode'] = desc_int_unit('gdn_state_fp8s_mode', 0, 2, 'mode', true)
	d['radix_tomography_refresh_interval'] = desc_int_unit('radix_tomography_refresh_interval', 0, 4096, 'steps', true)
	d['kv_wavefront_budget_enabled'] = desc_bool()
	d['think_tombstone_rope_enabled'] = desc_bool()
	d['prefix_wait_ms'] = desc_int_unit('prefix_wait_ms', 0, 5000, 'ms', true)
	d['cjk_head_block'] = desc_bool()
	d['kv_resident_tokens'] = desc_hard_i('tokens', 0, 393216)
	d['embed_host'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['prefill_head_alias'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['pooling_mode'] = KnobDescriptor{
		typ:         'enum'
		hot:         false
		enum_values: ['mean', 'last']
	}
	d['kv_codec'] = KnobDescriptor{
		typ:         'enum'
		hot:         false
		enum_values: ['nvfp4', 'fp8', 'fp8_e4m3', 'q8', 'k8v8', 'k8v4', 'k4v4', 'turbo4', 'fp16', 'tq3', 'tq4', 'aqua_kv']
	}
	d['fault_log_path'] = desc_hard_str('')
	d['request_log_path'] = desc_hard_str('')
	d['request_log_max_mb'] = desc_hard_i('MiB', 1, 4096)
	d['demo_tiny'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['cluster_hosts'] = KnobDescriptor{
		typ:  'string'
		unit: ''
		step: 0
		hot:  true
	}
	d['metrics_token'] = KnobDescriptor{
		typ:        'string'
		unit:       ''
		step:       0
		hot:        true
		write_only: true
	}
	d['allowed_cidrs'] = KnobDescriptor{
		typ:  'string'
		unit: ''
		step: 0
		hot:  true
	}
	d['tls_cert_path'] = desc_hard_str('')
	d['tls_key_path'] = desc_hard_str('')
	d['otlp_endpoint'] = KnobDescriptor{
		typ:  'string'
		unit: ''
		step: 0
		hot:  true
	}
	d['usage_json_path'] = desc_hard_str('')
	d['tui_sixel'] = KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         false
		enum_values: ['true', 'false']
	}
	d['ui_locale'] = KnobDescriptor{
		typ:         'enum'
		hot:         false
		enum_values: ['en', 'es', 'de', 'fr', 'ja']
	}
	d['lifeline_ppid'] = desc_hard_i('pid', 0, 4194304)
	d['ledger_path'] = desc_hard_str('')
	d['server_tools_enabled'] = desc_bool()
	d['searxng_url'] = KnobDescriptor{
		typ: 'string'
		hot: true
	}
	d['web_fetch_allowed_nets'] = desc_hard_str('')
	d['obscura_bin'] = desc_hard_str('')
	d['memory_data_dir'] = desc_hard_str('')
	d['image_agent_blob_offload_dir'] = desc_hard_str('')
	d['guard_score_mode'] = KnobDescriptor{
		typ:         'enum'
		hot:         true
		enum_values: ['off', 'receipt', 'enforce']
	}
	d['image_guard_mode'] = KnobDescriptor{
		typ:         'enum'
		hot:         true
		enum_values: ['upscale', 'replace', 'reject']
	}
	// KV cache policy knobs: hot-toggleable. DuoAttn/SnapKV/PyramidKV are enabled
	// by default in RuntimeConfig.v (they only bias VRAM eviction retention; pages
	// are demoted to RAM with payload intact, never dropped) and can be hot-opted
	// out via their *_enabled knobs. AsymCache stays disabled by default.
	d['duo_attn_enabled'] = desc_bool()
	d['duo_attn_retrieval_head_ratio'] = KnobDescriptor{ typ: 'float', unit: 'ratio', min_v: 0.0, max_v: 1.0, step: 0.05, hot: true }
	d['duo_attn_sink_tokens'] = desc_int_unit('duo_attn_sink_tokens', 0, 4096, 'tokens', true)
	d['duo_attn_window_tokens'] = desc_int_unit('duo_attn_window_tokens', 0, 393216, 'tokens', true)
	d['snap_kv_enabled'] = desc_bool()
	d['snap_kv_obs_window'] = desc_int_unit('snap_kv_obs_window', 0, 393216, 'tokens', true)
	d['snap_kv_keep_ratio'] = KnobDescriptor{ typ: 'float', unit: 'ratio', min_v: 0.0, max_v: 1.0, step: 0.05, hot: true }
	d['pyramid_kv_enabled'] = desc_bool()
	d['pyramid_kv_num_layers'] = desc_int_unit('pyramid_kv_num_layers', 1, 512, 'layers', true)
	d['pyramid_kv_base_budget'] = desc_int_unit('pyramid_kv_base_budget', 1, 393216, 'tokens', true)
	d['pyramid_kv_top_ratio'] = KnobDescriptor{ typ: 'float', unit: 'ratio', min_v: 0.0, max_v: 1.0, step: 0.05, hot: true }
	d['asym_cache_enabled'] = desc_bool()
	d['asym_cache_tile_align_pages'] = desc_int_unit('asym_cache_tile_align_pages', 1, 64, 'pages', true)
	d['braid_kv_enabled'] = desc_bool()
	d['sgf_orbital_enabled'] = desc_bool()
	d['relaxkv_rerope'] = desc_bool()
	d['factorspec_fast_forward'] = desc_bool()
	d['selective_prefill_qkv_fp16'] = desc_bool()
	d['swarm_dynamic_batch_enabled'] = desc_bool()
	return d
}

// knob_names_sorted returns every knob name in deterministic order; backs the
// unknown-knob 400 ("valid knobs: ...") so that message also derives from this
// single source.
pub fn knob_names_sorted() []string {
	mut names := []string{cap: knob_descriptors().len}
	for name, _ in knob_descriptors() {
		names << name
	}
	names.sort()
	return names
}

// admin_snapshot_meta_names lists GET /admin/knobs keys that are transport meta
// rather than knobs; the completeness conformance leg excludes exactly these.
pub const admin_snapshot_meta_names = ['epoch', 'graph_buckets_empty']

fn fmt_num(v f64) string {
	// IEEE 754 f64 rounds u64 max (2^64-1) up to 2^64; emit the exact uint64 max string
	// so consumers parsing `max` as u64 round-trip cleanly.
	max_u64 := ~u64(0)
	if v == f64(max_u64) {
		return '${max_u64}'
	}
	if v >= 0.0 && v < f64(max_u64) && v == f64(u64(v)) {
		return '${u64(v)}'
	}
	if v < 0.0 && v >= -9223372036854775808.0 && v == f64(i64(v)) {
		return '${i64(v)}'
	}
	return '${v}'
}

// knob_descriptors_json serializes the table deterministically: keys sorted,
// fields in fixed order, null-free optionals (unit omitted when empty,
// min/max/step only for numeric types, max_ref/off_values/enum_values/write_only only when set).
pub fn knob_descriptors_json() string {
	desc := knob_descriptors()
	mut names := []string{cap: desc.len}
	mut has_api_key := false
	for name, _ in desc {
		if name == 'api_key' {
			has_api_key = true
			continue
		}
		names << name
	}
	names.sort()
	if has_api_key {
		names.prepend('api_key')
	}
	mut out := '{'
	for i, name in names {
		d := desc[name]!
		if i > 0 {
			out += ','
		}
		out += '${jstr(name)}:{"type":${jstr(d.typ)},'
		if d.unit.len > 0 {
			out += '"unit":${jstr(d.unit)},'
		}
		if d.typ == 'int' || d.typ == 'float' || d.typ == 'list_int' {
			out += '"min":${fmt_num(d.min_v)},"max":${fmt_num(d.max_v)},'
			if d.step > 0 {
				out += '"step":${fmt_num(d.step)},'
			}
		}
		out += '"hot":${if d.hot { 'true' } else { 'false' }}'
		if d.write_only {
			out += ',"write_only":true'
		}
		if d.max_ref.len > 0 {
			out += ',"max_ref":${jstr(d.max_ref)}'
		}
		if d.off_values.len > 0 {
			out += ',"off_values":${str_arr_json(d.off_values)}'
		}
		if d.enum_values.len > 0 {
			out += ',"enum_values":${str_arr_json(d.enum_values)}'
		}
		out += '}'
	}
	out += '}'
	return out
}

// jstr JSON-encodes a string. Knob names/values are ASCII printable; the
// escapes below cover everything that can realistically appear.
fn jstr(s string) string {
	mut out := s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	out = out.replace('\x00', '')
	return '"${out}"'
}

fn str_arr_json(vals []string) string {
	mut out := '['
	for i, v in vals {
		if i > 0 {
			out += ','
		}
		out += jstr(v)
	}
	out += ']'
	return out
}

// config_json_schema emits a canonical JSON Schema (draft 2020-12) generated
// directly from knob_descriptors() as the single source of truth.
pub fn config_json_schema() string {
	desc := knob_descriptors()
	mut names := desc.keys()
	names.sort()
	mut props := '{'
	for i, name in names {
		d := desc[name]!
		if i > 0 {
			props += ','
		}
		js_type := match d.typ {
			'int' { 'integer' }
			'float' { 'number' }
			'bool' { 'boolean' }
			'list_int' { 'array' }
			else { 'string' }
		}
		props += '${jstr(name)}:{"type":${jstr(js_type)}'
		if d.typ == 'int' || d.typ == 'float' {
			props += ',"minimum":${fmt_num(d.min_v)},"maximum":${fmt_num(d.max_v)}'
			if d.typ == 'int' && d.enum_values.len > 0 {
				props += ',"enum":[${d.enum_values.join(',')}]'
			}
		} else if d.typ == 'list_int' {
			props += ',"items":{"type":"integer","minimum":${fmt_num(d.min_v)},"maximum":${fmt_num(d.max_v)}}'
		}
		if d.typ == 'enum' && d.enum_values.len > 0 {
			props += ',"enum":${str_arr_json(d.enum_values)}'
		}
		if d.step > 0 {
			props += ',"x-step":${fmt_num(d.step)}'
		}
		if d.max_ref.len > 0 {
			props += ',"x-max-ref":${jstr(d.max_ref)}'
		}
		if d.off_values.len > 0 {
			props += ',"x-off-values":${str_arr_json(d.off_values)}'
		}
		if d.unit.len > 0 {
			props += ',"x-unit":${jstr(d.unit)}'
		}
		props += ',"x-hot":${if d.hot { 'true' } else { 'false' }}'
		if d.write_only {
			props += ',"writeOnly":true'
		}
		props += '}'
	}
	props += '}'
	return '{"\$schema":"https://json-schema.org/draft/2020-12/schema","title":"EngineSynthesisRuntimeConfig","type":"object","additionalProperties":false,"properties":${props}}'
}

// export_config_json_schema returns the canonical JSON Schema document
// generated directly from knob_descriptors() with zero duplicated tables.
pub fn export_config_json_schema() string {
	return config_json_schema()
}
