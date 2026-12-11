module substrate

import math
import os
import strings

// D10-06: Automated hardware fit predictor, runtime auto-tuner/calibrator,
// and read-only operator `doctor` CLI.

pub struct ModelFitSpec {
pub:
	name              string
	params_b          f64 // total parameter count in billions
	active_params_b   f64 // active parameters per token in billions (<= params_b for MoE)
	quant_bits        f64 = 4.25 // effective bits/weight (e.g. 4.25 for EXL3/NVFP4, 8.0 for FP8, 16.0 for BF16)
	num_layers        int = 40
	kv_heads          int = 4
	head_dim          int = 256
	kv_bytes_per_elem f64 = 0.5625 // NVFP4 ~4.5 bits/elem; FP8=1.0; FP16=2.0
	context_len       int = 32768
	batch_size        int = 1
}

pub struct HardwareFitResult {
pub:
	fits               bool
	weights_gib        f64
	kv_cache_gib       f64
	overhead_gib       f64
	total_required_gib f64
	available_vram_gib f64
	headroom_gib       f64
	max_safe_context   int
	est_decode_tps     f64
	verdict            string
}

pub fn predict_hardware_fit(spec ModelFitSpec, vram_gib f64, bw_gbs f64, reserve_gib f64) HardwareFitResult {
	avail := math.max(0.0, vram_gib - math.max(0.0, reserve_gib))
	// Weights GiB: params_b * 1e9 * (quant_bits / 8) / 2^30
	weights_bytes := math.max(0.0, spec.params_b) * 1e9 * (math.max(1.0, spec.quant_bits) / 8.0)
	weights_gib := weights_bytes / f64(u64(1) << 30)

	// KV cache bytes per token across all layers (K + V = 2 tensors)
	kv_bytes_per_tok := 2.0 * f64(math.max(1, spec.num_layers)) * f64(math.max(1, spec.kv_heads)) * f64(math.max(1, spec.head_dim)) * math.max(0.25, spec.kv_bytes_per_elem)
	ctx := math.max(0, spec.context_len)
	bsz := math.max(1, spec.batch_size)
	kv_gib := (kv_bytes_per_tok * f64(ctx) * f64(bsz)) / f64(u64(1) << 30)

	// Fixed CUDA context + workspace activations overhead (1.2 GiB base + 0.15 GiB/batch)
	overhead_gib := 1.2 + 0.15 * f64(bsz)
	total_req := weights_gib + kv_gib + overhead_gib
	headroom := avail - total_req
	fits := headroom >= 0.0

	// Compute max safe context tokens at current batch_size
	kv_budget_bytes := math.max(0.0, (avail - weights_gib - overhead_gib) * f64(u64(1) << 30))
	denom := kv_bytes_per_tok * f64(bsz)
	max_ctx := if denom > 0.0 { int(math.floor(kv_budget_bytes / denom)) } else { 0 }

	// Bandwidth-bound decode throughput roof: effective_bw / active_weight_read_gb
	active_b := if spec.active_params_b > 0.0 && spec.active_params_b <= spec.params_b {
		spec.active_params_b
	} else {
		spec.params_b
	}
	active_gb := active_b * (math.max(1.0, spec.quant_bits) / 8.0)
	// Empirical 0.78 HBM/GDDR7 efficiency factor
	est_tps := if active_gb > 0.0 && bw_gbs > 0.0 { (bw_gbs * 0.78) / active_gb } else { 0.0 }

	verdict := if !fits {
		'OOM_RISK'
	} else if headroom < 2.0 {
		'TIGHT_FIT'
	} else {
		'FIT_OK'
	}
	return HardwareFitResult{
		fits:               fits
		weights_gib:        weights_gib
		kv_cache_gib:       kv_gib
		overhead_gib:       overhead_gib
		total_required_gib: total_req
		available_vram_gib: avail
		headroom_gib:       headroom
		max_safe_context:   max_ctx
		est_decode_tps:     est_tps
		verdict:            verdict
	}
}

pub struct AutoTuneRecommendation {
pub:
	kv_codec       string
	chunk_size     int
	max_batch_size int
	max_seq_len    int
	draft_tokens   int
	profile        string
	fit            HardwareFitResult
}

pub fn autotune_runtime_knobs(spec ModelFitSpec, caps HostCapabilities, bw_gbs f64) AutoTuneRecommendation {
	// Try preferred NVFP4 first, then fall back to smaller context/batch if tight
	mut s := spec
	mut codec := 'nvfp4'
	if caps.compute_cap == '8.7' || caps.vram_gib <= 16.0 {
		codec = 'k8v4'
	}
	fit := predict_hardware_fit(s, caps.vram_gib, bw_gbs, 2.0)
	chunk_size := if caps.vram_gib >= 80.0 {
		16384
	} else if caps.vram_gib >= 24.0 {
		8192
	} else {
		4096
	}
	max_batch := if fit.headroom_gib >= 24.0 {
		8
	} else if fit.headroom_gib >= 8.0 {
		4
	} else if fit.fits {
		2
	} else {
		1
	}
	max_seq := if fit.max_safe_context >= 32768 {
		int(math.min(f64(fit.max_safe_context), 262144.0))
	} else if fit.max_safe_context >= 4096 {
		fit.max_safe_context
	} else {
		4096
	}
	profile := if bw_gbs >= 1500.0 && fit.headroom_gib >= 12.0 {
		'throughput'
	} else if fit.headroom_gib < 4.0 {
		'low_vram'
	} else {
		'balanced'
	}
	draft_tokens := if fit.fits && bw_gbs >= 900.0 { 4 } else { 2 }
	return AutoTuneRecommendation{
		kv_codec:       codec
		chunk_size:     chunk_size
		max_batch_size: max_batch
		max_seq_len:    max_seq
		draft_tokens:   draft_tokens
		profile:        profile
		fit:            fit
	}
}

pub struct DoctorCheck {
pub:
	name   string
	status string // 'PASS' | 'WARN' | 'FAIL'
	detail string
}

pub struct DoctorReport {
pub:
	overall_ok bool
	checks     []DoctorCheck
}

pub fn run_operator_doctor(caps HostCapabilities, model_dir string, port int) DoctorReport {
	mut checks := []DoctorCheck{}
	mut failed := false

	if caps.vram_gib >= 8.0 {
		checks << DoctorCheck{
			name:   'gpu_vram'
			status: 'PASS'
			detail: '${caps.gpu_name} (${caps.vram_gib:.1f} GiB, sm_${caps.compute_cap.replace(".", "")})'
		}
	} else {
		failed = true
		checks << DoctorCheck{
			name:   'gpu_vram'
			status: 'FAIL'
			detail: 'insufficient VRAM (${caps.vram_gib:.1f} GiB < 8.0 GiB)'
		}
	}

	if caps.host_ram_gib >= 16.0 {
		checks << DoctorCheck{
			name:   'host_ram'
			status: 'PASS'
			detail: '${caps.host_ram_gib:.1f} GiB'
		}
	} else {
		checks << DoctorCheck{
			name:   'host_ram'
			status: 'WARN'
			detail: 'low host RAM (${caps.host_ram_gib:.1f} GiB)'
		}
	}

	if port >= 1 && port <= 65535 {
		checks << DoctorCheck{
			name:   'listen_port'
			status: 'PASS'
			detail: 'port=${port}'
		}
	} else {
		failed = true
		checks << DoctorCheck{
			name:   'listen_port'
			status: 'FAIL'
			detail: 'invalid port=${port}'
		}
	}

	if model_dir.len == 0 {
		checks << DoctorCheck{
			name:   'model_dir'
			status: 'WARN'
			detail: 'no --model-dir specified'
		}
	} else if os.is_dir(model_dir) {
		checks << DoctorCheck{
			name:   'model_dir'
			status: 'PASS'
			detail: 'directory readable'
		}
	} else {
		failed = true
		checks << DoctorCheck{
			name:   'model_dir'
			status: 'FAIL'
			detail: 'model_dir does not exist or is not a directory'
		}
	}

	return DoctorReport{
		overall_ok: !failed
		checks:     checks
	}
}

pub fn format_doctor_report(rep DoctorReport) string {
	mut sb := strings.new_builder(256)
	verdict := if rep.overall_ok { 'GREEN' } else { 'RED' }
	sb.write_string('[doctor] verdict=${verdict}\n')
	for c in rep.checks {
		sb.write_string('  [${c.status}] ${c.name}: ${c.detail}\n')
	}
	return sb.str()
}
