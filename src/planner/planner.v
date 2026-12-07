module planner

import config

pub struct PlanReport {
pub:
	weights_gib      f64
	kv_pool_gib      f64
	recurrent_gib    f64
	staging_gib      f64
	reserve_gib      f64
	total_needed_gib f64
	card_gib         f64
	spare_gib        f64
	fits             bool
	roofline_0k_tps  f64
	roofline_64k_tps f64
	roofline_max_tps f64
	buckets          []int
}

pub fn compute_plan(cfg config.RuntimeConfig, card_gib f64, hbm_bw_gbs f64) PlanReport {
	// Qwen4Exp 3.05bpw + NVFP4 (4.5 bpw + fp16 QSA indexer) defaults
	weights_gib := 48.78
	pool_tokens := f64(cfg.max_batch_size) * f64(cfg.max_seq_len)
	bytes_per_tok := 12480.0
	kv_pool_gib := (pool_tokens * bytes_per_tok) / f64(u64(1) << 30)
	recurrent_gib := f64(cfg.max_batch_size) * 0.53
	staging_gib := 0.31
	reserve_gib := 6.00
	total := weights_gib + kv_pool_gib + recurrent_gib + staging_gib + reserve_gib
	spare := card_gib - total

	// HBM bandwidth-bound single-step read estimate (active MoE weights + recurrent state)
	active_read_gb := 2.60
	kv_64k_gb := (65536.0 * bytes_per_tok) / 1e9
	kv_max_gb := (f64(cfg.max_seq_len) * bytes_per_tok) / 1e9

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
		buckets: cfg.graph_buckets
	}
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
