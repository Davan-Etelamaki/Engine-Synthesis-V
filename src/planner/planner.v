module planner

import config
import kv.codecs
import loader.manifest
import loader.runtime
import os

pub struct PlanReport {
pub:
	weights_gib          f64
	kv_pool_gib          f64
	recurrent_gib        f64
	staging_gib          f64
	reserve_gib          f64
	total_needed_gib     f64
	card_gib             f64
	spare_gib            f64
	fits                 bool
	roofline_0k_tps      f64
	roofline_64k_tps     f64
	roofline_max_tps     f64
	buckets              []int
	total_context_tokens i64
	total_kv_pages       int
	sysmem_kv_gib        f64
	disk_tier_gib        f64
	sealkv_enabled       bool
	gdn_staged           bool
	kv_codec             string
	recommended_buckets  []int
	host_plan              HostMemoryPlan
	kv_pool_plan           KVFamilyPoolPlan
	hw_fingerprint         string
	recommended_loop_depth int
	from_manifest          bool
}

fn safetensors_dtype_bytes(dtype string) u64 {
	return match dtype.trim_space().to_upper() {
		'F64', 'I64', 'U64' { u64(8) }
		'F32', 'I32', 'U32' { u64(4) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F8_E4M3', 'F8_E5M2', 'I8', 'U8', 'BOOL' { u64(1) }
		else { u64(2) }
	}
}

fn manifest_embed_bytes(m &manifest.ModelManifest) u64 {
	names := ['model.embed_tokens.weight', 'embed_tokens.weight', 'transformer.wte.weight',
		'tok_embeddings.weight', 'language_model.model.embed_tokens.weight']
	for nm in names {
		if loc := m.tensor_index[nm] {
			if loc.meta.length > 0 {
				return loc.meta.length
			}
			if m.cfg.vocab_size > 0 && m.cfg.hidden_size > 0 {
				return u64(m.cfg.vocab_size) * u64(m.cfg.hidden_size) * safetensors_dtype_bytes(loc.meta.dtype)
			}
		}
	}
	if m.cfg.vocab_size > 0 && m.cfg.hidden_size > 0 {
		return u64(m.cfg.vocab_size) * u64(m.cfg.hidden_size) * u64(2)
	}
	return 0
}

fn compute_recurrent_bytes_per_ctx(m_cfg &manifest.ModelConfig, has_manifest bool, gdn_staged bool) u64 {
	if has_manifest {
		if m_cfg.gdp_n_v_heads > 0 || m_cfg.model_type.to_lower().contains('nemochonk') {
			n_gdp := u64(if m_cfg.num_hidden_layers > 0 { m_cfg.num_hidden_layers / 2 } else { 0 })
			hv := u64(if m_cfg.gdp_n_v_heads > 0 { m_cfg.gdp_n_v_heads } else { 32 })
			dk := u64(if m_cfg.gdp_qk_head_dim > 0 { m_cfg.gdp_qk_head_dim } else { 128 })
			dv := u64(if m_cfg.gdp_v_head_dim > 0 { m_cfg.gdp_v_head_dim } else { 64 })
			nhh := u64(if m_cfg.gdp_num_householder > 0 { m_cfg.gdp_num_householder } else { 3 })
			k := u64(if m_cfg.gdp_conv_kernel_size > 0 { m_cfg.gdp_conv_kernel_size } else { 4 })
			conv_b := (hv * dk * k + hv * nhh * dk * k + hv * nhh * dv * k) * 2
			ssm_b := hv * dk * dv * 4
			return n_gdp * (conv_b + ssm_b)
		}
		n_gdn := u64(m_cfg.gdn_layer_count())
		if n_gdn == 0 {
			return 0
		}
		conv_b, ssm_b := m_cfg.gdn_state_strides()
		copies := u64(if gdn_staged { 2 } else { 1 })
		return n_gdn * (conv_b + ssm_b) * copies
	}
	default_cfg := manifest.ModelConfig{}
	conv_b, ssm_b := default_cfg.gdn_state_strides()
	copies := u64(if gdn_staged { 2 } else { 1 })
	return u64(36) * (conv_b + ssm_b) * copies
}

fn compute_staging_bytes(cfg &config.RuntimeConfig, hidden_size int, vocab_size int, rec_per_ctx u64, ctx_count int) u64 {
	eff_h := u64(if hidden_size > 0 { hidden_size } else { 3584 })
	eff_v := u64(if vocab_size > 0 { vocab_size } else { 151936 })
	eff_b := u64(if cfg.max_batch_size > 0 { cfg.max_batch_size } else { 1 })
	eff_d := u64(if cfg.mtp_draft_tokens > 0 { cfg.mtp_draft_tokens + 1 } else { 1 })
	// Activation scratch + logits projection buffer (FP32 logits).
	rows := eff_b * eff_d
	act_bytes := rows * eff_h * u64(2) * u64(4)
	logits_bytes := eff_b * eff_v * u64(4)
	head_alias_bytes := if cfg.prefill_head_alias {
		u64(0)
	} else {
		eff_h * eff_v * u64(2)
	}
	// When staged and contexts are active, reserve one shared recurrent staging slab.
	// compute_recurrent_bytes_per_ctx already includes the 2x per-context staged copy,
	// so do not multiply by ctx_count here to avoid double-counting gdn_staged.
	gdn_stage_bytes := if cfg.gdn_staged && ctx_count > 0 {
		rec_per_ctx / u64(2)
	} else {
		u64(0)
	}
	return act_bytes + logits_bytes + head_alias_bytes + gdn_stage_bytes
}

fn checked_u64_to_int(v u64) int {
	return if v > u64(max_int) { max_int } else { int(v) }
}

pub fn compute_plan(cfg config.RuntimeConfig, card_gib f64, hbm_bw_gbs f64) PlanReport {
	// Inspect actual --model-dir safetensors manifest when present; fall back to
	// generic architecture defaults only when no model directory is provided.
	mut weights_gib := 48.78
	mut num_kv_layers := 12
	mut num_kv_heads := 4
	mut head_dim := 256
	mut hidden_size := 3584
	mut vocab_size := 151936
	mut ple_file_bytes := u64(0)
	mut from_manifest := false
	mut loaded_cfg := manifest.ModelConfig{}
	if cfg.model_dir.len > 0 {
		if m := runtime.load_model_manifest(cfg.model_dir) {
			loaded_cfg = m.cfg
			if m.total_bytes > 0 {
				weights_gib = f64(m.total_bytes) / f64(u64(1) << 30)
				from_manifest = true
			}
			if m.cfg.num_hidden_layers > 0 {
				num_kv_layers = m.cfg.kv_layer_count()
				if num_kv_layers < 1 {
					num_kv_layers = 1
				}
			}
			if m.cfg.num_key_value_heads > 0 {
				num_kv_heads = m.cfg.num_key_value_heads
			}
			if m.cfg.head_dim > 0 {
				head_dim = m.cfg.head_dim
			}
			if m.cfg.hidden_size > 0 {
				hidden_size = m.cfg.hidden_size
			}
			if m.cfg.vocab_size > 0 {
				vocab_size = m.cfg.vocab_size
			}
			if m.ple_path.len > 0 && os.is_file(m.ple_path) {
				ple_file_bytes = u64(os.file_size(m.ple_path))
			}
			if cfg.embed_host {
				embed_b := manifest_embed_bytes(&m)
				if embed_b > 0 {
					embed_gib := f64(embed_b) / f64(u64(1) << 30)
					if weights_gib > embed_gib {
						weights_gib -= embed_gib
					} else {
						weights_gib = 0.0
					}
				}
			}
		} else {
			eprintln('[planner] load_model_manifest failed for ${cfg.model_dir}: ${err}; falling back to default architecture estimates')
		}
	}
	if cfg.kva_split_layer >= 0 && cfg.kva_split_layer < num_kv_layers {
		num_kv_layers = if cfg.kva_split_layer > 0 { cfg.kva_split_layer } else { 1 }
	}
	codec := codecs.parse_kv_codec_strict(cfg.kv_codec) or {
		if cfg.kv_codec.trim_space().len == 0 {
			codecs.KvCodec.nvfp4
		} else {
			panic(err.msg())
		}
	}
	ctx_count := if cfg.contexts > 0 { cfg.contexts } else { cfg.max_batch_size }
	pool_tokens_i64 := config.total_context_tokens(cfg)
	pool_tokens := f64(pool_tokens_i64)
	mut bytes_per_tok := codecs.kv_codec_bytes_per_token(codec, num_kv_layers, num_kv_heads, head_dim)
	if cfg.kv_resident_tokens > 0 && f64(cfg.kv_resident_tokens) < pool_tokens {
		bytes_per_tok *= f64(cfg.kv_resident_tokens) / pool_tokens
	}
	gib := f64(u64(1) << 30)
	rec_per_ctx := compute_recurrent_bytes_per_ctx(&loaded_cfg, from_manifest, cfg.gdn_staged)
	mut rec_specs := []StateSlotSpec{}
	if rec_per_ctx > 0 && ctx_count > 0 {
		rec_specs << StateSlotSpec{
			family_name:         'recurrent_state'
			is_recurrent:        true
			window_tokens:       0
			fixed_bytes_per_ctx: rec_per_ctx
			owner_loops:         [0]
		}
	}
	bpt_per_layer := if num_kv_layers > 0 { bytes_per_tok / f64(num_kv_layers) } else { 0.0 }
	kv_layout := build_loop_cache_layout(1, LoopKvPolicy{ kind: .per_loop }, num_kv_layers,
		num_kv_heads, head_dim, bpt_per_layer, rec_specs) or { LoopCacheLayout{} }
	ctx_for_pool := if ctx_count > 0 { ctx_count } else { 1 }
	per_ctx_seq := if pool_tokens_i64 > 0 { pool_tokens_i64 / i64(ctx_for_pool) } else { i64(cfg.max_seq_len) }
	kv_pool_plan := plan_kv_family_pools(kv_layout, ctx_for_pool, per_ctx_seq) or { KVFamilyPoolPlan{} }
	kv_pool_gib := if kv_pool_plan.total_kv_bytes > 0 {
		f64(kv_pool_plan.total_kv_bytes) / gib
	} else {
		(pool_tokens * bytes_per_tok) / gib
	}
	recurrent_gib := if ctx_count > 0 && kv_pool_plan.total_recurrent_bytes > 0 {
		f64(kv_pool_plan.total_recurrent_bytes) / gib
	} else {
		(f64(ctx_count) * f64(rec_per_ctx)) / gib
	}
	staging_bytes := compute_staging_bytes(&cfg, hidden_size, vocab_size, rec_per_ctx, ctx_count)
	staging_gib := f64(staging_bytes) / gib
	reserve_gib := if cfg.vram_reserve_gib > 0.0 { cfg.vram_reserve_gib } else { 6.00 }
	total := weights_gib + kv_pool_gib + recurrent_gib + staging_gib + reserve_gib
	spare := card_gib - total

	// HBM bandwidth-bound single-step read estimate (active MoE weights + recurrent state)
	active_read_gb := 2.60
	kv_64k_gb := (65536.0 * bytes_per_tok) / 1e9
	kv_max_gb := (f64(cfg.max_seq_len) * bytes_per_tok) / 1e9
	page_sz := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	total_pages_u64 := if pool_tokens_i64 > 0 { u64(pool_tokens_i64) / u64(page_sz) } else { u64(0) }
	total_pages := checked_u64_to_int(total_pages_u64)
	disk_gb := if cfg.disk_tier_limit_gb > 0 {
		f64(cfg.disk_tier_limit_gb) * 1000.0 / 1024.0
	} else {
		f64(cfg.disk_cache_mb) / 1024.0
	}
	rec_buckets := recommend_buckets(cfg.max_batch_size, cfg.mtp_draft_tokens)
	host_plan := plan_host_memory(card_gib, ple_file_bytes)
	hw_spec := probe_hardware_live(0, hbm_bw_gbs) or {
		mut fallback_hw := HardwareSpec{
			arch:              'offline'
			device_name:       'plan_${card_gib:.1f}GiB'
			mem_bw_gbs:        hbm_bw_gbs
			mem_bw_overridden: hbm_bw_gbs > 0.0
			source:            'plan_fallback'
		}
		fallback_hw.fingerprint = hardware_spec_fingerprint(fallback_hw, 'plan_vram=${card_gib:.2f}')
		fallback_hw
	}
	max_loops := if cfg.loop_passes > 1 { cfg.loop_passes } else { 1 }
	mut rec_loop_depth := 1
	if max_loops > 1 {
		n_heads := max_loops - 1
		mut raw_w := [][]f64{cap: n_heads}
		mut raw_b := []f64{cap: n_heads}
		mut thresholds := []f64{cap: n_heads}
		for t := 0; t < n_heads; t++ {
			raw_w << [1.2, 0.8, 1.0, 0.6]
			raw_b << (0.4 - 0.35 * f64(t))
			thresholds << 0.5
		}
		if router := new_pass1_depth_router(2, max_loops, raw_w, raw_b, [0.25, 0.5, 0.25, 0.5],
			[0.5, 0.5, 0.5, 0.5], thresholds) {
			spare_ratio := if card_gib > 0.0 {
				raw_sr := spare / card_gib
				if raw_sr < -1.0 {
					-1.0
				} else if raw_sr > 1.0 {
					1.0
				} else {
					raw_sr
				}
			} else {
				0.0
			}
			ctx_norm := if cfg.max_seq_len > 0 {
				raw_cn := f64(cfg.max_seq_len) / 131072.0
				if raw_cn > 1.0 { 1.0 } else { raw_cn }
			} else {
				0.25
			}
			depth_sig := if cfg.loop_cd_enabled {
				(1.0 - f64(cfg.loop_cd_conf_thresh)) + ctx_norm
			} else {
				0.5 + ctx_norm
			}
			if dec := router.route_pass1([spare_ratio, depth_sig, spare_ratio, ctx_norm], 2) {
				rec_loop_depth = dec.selected_depth
			}
		}
	}

	return PlanReport{
		weights_gib: weights_gib
		kv_pool_gib: kv_pool_gib
		recurrent_gib: recurrent_gib
		staging_gib: staging_gib
		reserve_gib: reserve_gib
		total_needed_gib: total
		card_gib: card_gib
		spare_gib: spare
		fits: spare >= 0.0
		roofline_0k_tps: (hbm_bw_gbs / active_read_gb) * 0.62
		roofline_64k_tps: (hbm_bw_gbs / (active_read_gb + kv_64k_gb)) * 0.62
		roofline_max_tps: (hbm_bw_gbs / (active_read_gb + kv_max_gb)) * 0.62
		buckets: cfg.graph_buckets.clone()
		total_context_tokens: pool_tokens_i64
		total_kv_pages: total_pages
		sysmem_kv_gib: f64(cfg.sysmem_kv_mb) / 1024.0
		disk_tier_gib: disk_gb
		sealkv_enabled: cfg.sealkv_enabled
		gdn_staged: cfg.gdn_staged
		kv_codec: codecs.kv_codec_name(codec)
		recommended_buckets: rec_buckets
		host_plan: host_plan
		kv_pool_plan: kv_pool_plan
		hw_fingerprint: hw_spec.fingerprint
		recommended_loop_depth: rec_loop_depth
		from_manifest: from_manifest
	}
}

pub fn validate_plan(cfg config.RuntimeConfig, card_gib f64, hbm_bw_gbs f64) !PlanReport {
	config.validate_config(cfg)!
	page_sz := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	pool_tokens_i64 := config.total_context_tokens(cfg)
	if pool_tokens_i64 > 0 && (u64(pool_tokens_i64) / u64(page_sz)) > u64(max_int) {
		return error('total KV pages overflows int range')
	}
	rep := compute_plan(cfg, card_gib, hbm_bw_gbs)
	if !rep.fits {
		return error('plan exceeds card VRAM: need ${rep.total_needed_gib:.2f} GiB > ${rep.card_gib:.2f} GiB')
	}
	return rep
}

pub fn recommend_buckets(max_batch int, max_draft int) []int {
	max_rows := max_batch * (max_draft + 1)
	mut buckets := [8, 32, 64]
	if max_rows > 64 {
		mut b := 128
		for b < max_rows && b <= 1024 {
			buckets << b
			b *= 2
		}
		if buckets[buckets.len - 1] < max_rows {
			buckets << max_rows
		}
	}
	return buckets
}

pub struct HostMemoryPlan {
pub:
	mem_available_gib         f64
	ple_cached_gib            f64
	effective_avail_gib       f64
	recommend_low_ram_offload bool
	recommended_prefill_rows  int
}

fn parse_meminfo_kb(meminfo_text string, key string) u64 {
	prefix := '${key}:'
	for line in meminfo_text.split_into_lines() {
		if line.starts_with(prefix) {
			rest := line[prefix.len..].trim_space()
			fields := rest.fields()
			if fields.len > 0 {
				return fields[0].u64()
			}
		}
	}
	return 0
}

pub fn plan_host_memory_from_meminfo(meminfo_text string, vram_gib f64, ple_file_bytes u64) HostMemoryPlan {
	avail_kb := parse_meminfo_kb(meminfo_text, 'MemAvailable')
	cached_kb := parse_meminfo_kb(meminfo_text, 'Cached')
	mem_available_gib := f64(avail_kb) / (1024.0 * 1024.0)
	cached_gib := f64(cached_kb) / (1024.0 * 1024.0)
	ple_gib := f64(ple_file_bytes) / f64(u64(1) << 30)
	ple_cached_gib := if ple_gib < cached_gib { ple_gib } else { cached_gib }
	effective_avail_gib := if mem_available_gib > ple_cached_gib {
		mem_available_gib - ple_cached_gib
	} else {
		0.0
	}
	recommended_prefill_rows := if vram_gib >= 48.0 { 8192 } else { 4096 }
	return HostMemoryPlan{
		mem_available_gib:         mem_available_gib
		ple_cached_gib:            ple_cached_gib
		effective_avail_gib:       effective_avail_gib
		recommend_low_ram_offload: effective_avail_gib < 42.0
		recommended_prefill_rows:  recommended_prefill_rows
	}
}

// Rolemem PLE-aware MemAvailable accounting + GPU-parametric prefill row tiling.
pub fn plan_host_memory(vram_gib f64, ple_file_bytes u64) HostMemoryPlan {
	meminfo := os.read_file('/proc/meminfo') or {
		eprintln('[planner] WARN: failed to read /proc/meminfo: ${err}')
		''
	}
	return plan_host_memory_from_meminfo(meminfo, vram_gib, ple_file_bytes)
}

pub fn print_plan(r PlanReport, cfg config.RuntimeConfig) {
	src := if r.from_manifest { 'manifest' } else { 'default' }
	println('engine-synthesis --plan (CPU-only, source=${src}) | batch=${cfg.max_batch_size} ctx=${cfg.max_seq_len} codec=${r.kv_codec}')
	println('  weights   : ${r.weights_gib:.2f} GiB (embed_host=${cfg.embed_host})')
	println('  kv_pool   : ${r.kv_pool_gib:.2f} GiB (pages=${r.total_kv_pages}, resident=${cfg.kv_resident_tokens}, kva_split=${cfg.kva_split_layer})')
	println('  recurrent : ${r.recurrent_gib:.2f} GiB')
	println('  staging   : ${r.staging_gib:.2f} GiB (prefill_head_alias=${cfg.prefill_head_alias})')
	println('  reserve   : ${r.reserve_gib:.2f} GiB')
	println('  spare     : ${r.spare_gib:.2f} GiB (card=${r.card_gib:.2f} GiB, fits=${r.fits})')
	println('  buckets   : ${r.buckets} (recommended=${r.recommended_buckets})')
	println('  host_ram  : avail=${r.host_plan.mem_available_gib:.1f} GiB effective=${r.host_plan.effective_avail_gib:.1f} GiB low_ram_offload=${r.host_plan.recommend_low_ram_offload} prefill_rows=${r.host_plan.recommended_prefill_rows}')
	println('  hw_fp     : ${r.hw_fingerprint}')
	println('  loop_depth: ${r.recommended_loop_depth}/${cfg.loop_passes}')
	println('  roofline  : 0k=${r.roofline_0k_tps:.1f} | 64k=${r.roofline_64k_tps:.1f} | max=${r.roofline_max_tps:.1f} step/s')
}
