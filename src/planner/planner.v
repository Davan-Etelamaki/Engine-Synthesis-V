module planner

import config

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
	nvfp4_online         bool
	gdn_staged           bool
}

pub fn compute_plan(cfg config.RuntimeConfig, card_gib f64, hbm_bw_gbs f64) PlanReport {
	// Qwen4Exp 3.05bpw + NVFP4 (4.5 bpw + fp16 QSA indexer) defaults
	weights_gib := 48.78
	ctx_count := if cfg.contexts > 0 { cfg.contexts } else { cfg.max_batch_size }
	pool_tokens_i64 := i64(ctx_count) * i64(cfg.max_seq_len)
	pool_tokens := f64(pool_tokens_i64)
	bytes_per_tok := if cfg.sealkv_enabled { 12480.0 } else { 49152.0 }
	kv_pool_gib := (pool_tokens * bytes_per_tok) / f64(u64(1) << 30)
	recurrent_gib := f64(ctx_count) * 0.53
	staging_gib := if cfg.gdn_staged { 0.31 } else { 0.12 }
	reserve_gib := 6.00
	total := weights_gib + kv_pool_gib + recurrent_gib + staging_gib + reserve_gib
	spare := card_gib - total

	// HBM bandwidth-bound single-step read estimate (active MoE weights + recurrent state)
	active_read_gb := 2.60
	kv_64k_gb := (65536.0 * bytes_per_tok) / 1e9
	kv_max_gb := (f64(cfg.max_seq_len) * bytes_per_tok) / 1e9
	page_sz := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	total_pages := int(pool_tokens_i64 / i64(page_sz))
	disk_gb := if cfg.disk_tier_limit_gb > 0 {
		f64(cfg.disk_tier_limit_gb) * 1000.0 / 1024.0
	} else {
		f64(cfg.disk_cache_mb) / 1024.0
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
		nvfp4_online: cfg.nvfp4_online
		gdn_staged: cfg.gdn_staged
	}
}

pub fn validate_plan(cfg config.RuntimeConfig, card_gib f64, hbm_bw_gbs f64) !PlanReport {
	config.validate_config(cfg)!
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

pub fn print_plan(r PlanReport, cfg config.RuntimeConfig) {
	println('engine-synthesis --plan (CPU-only) | batch=${cfg.max_batch_size} ctx=${cfg.max_seq_len}')
	println('  weights   : ${r.weights_gib:.2f} GiB')
	println('  kv_pool   : ${r.kv_pool_gib:.2f} GiB')
	println('  recurrent : ${r.recurrent_gib:.2f} GiB')
	println('  staging   : ${r.staging_gib:.2f} GiB')
	println('  reserve   : ${r.reserve_gib:.2f} GiB')
	println('  spare     : ${r.spare_gib:.2f} GiB (card=${r.card_gib:.2f} GiB, fits=${r.fits})')
	println('  buckets   : ${r.buckets}')
	println('  roofline  : 0k=${r.roofline_0k_tps:.1f} | 64k=${r.roofline_64k_tps:.1f} | max=${r.roofline_max_tps:.1f} step/s')
}
