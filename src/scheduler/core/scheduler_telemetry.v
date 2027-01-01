// Authoritative 3-tier KV telemetry, CUDA device probes, and model-observer
// hooks on scheduler.Scheduler (L4 facade with zero L3 model imports).
module core

import contracts
import cuda
import json2
import math
import os
import strings

// kv_tier_telemetry_snapshot returns authoritative 3-tier KV accounting + DiskTier encryption flag.
pub fn (s &Scheduler) kv_tier_telemetry_snapshot() contracts.KvTierTelemetrySnapshot {
	mut up := 0
	mut tp := 0
	mut rp := 0
	mut dp := 0
	mut evicted := u64(0)
	mut ps := 0
	mut kv_vram := u64(0)
	mut db := u64(0)
	mut disk_enc := false
	if s.pt != unsafe { nil } {
		tp = s.pt.pages.len
		ps = s.pt.page_size
		evicted = s.pt.evictions_to_ram
		for p in s.pt.pages {
			if p.state != .free_page {
				up++
			}
		}
		rp = s.pt.ram_pages.len
		dp = s.pt.disk_prefix_pages_count()
		bpt := s.pt.bytes_per_token(s.pt.vmm_num_kv_layers, s.pt.vmm_num_kv_heads, s.pt.vmm_head_dim)
		if ps > 0 && bpt > 0.0 {
			kv_vram = u64(f64(up) * f64(ps) * bpt)
		}
		if s.pt.disk_tier != unsafe { nil } {
			st := s.pt.disk_tier.stats()
			db = st.used_bytes
			disk_enc = st.aead_enabled
		}
	}
	radix_idx_bytes := if s.radix_tree.nodes.len > 0 {
		u64(s.radix_tree.nodes.len) * u64(sizeof(s.radix_tree.nodes[0]))
	} else {
		u64(0)
	}
	return contracts.KvTierTelemetrySnapshot{
		used_pages:        up
		total_pages:       tp
		ram_pages:         rp
		disk_pages:        dp
		disk_bytes:        db
		kv_vram_bytes:     kv_vram
		radix_index_bytes: radix_idx_bytes
		evicted_pages:     evicted
		page_size:         ps
		disk_encrypted:    disk_enc
	}
}

// gpu_sm_count returns the fail-soft CUDA device SM count (0 on non-CUDA builds or probe error).
pub fn (s &Scheduler) gpu_sm_count() int {
	_ = s
	return cuda.device_multi_processor_count(0) or {
		eprintln('[scheduler] WARN: gpu_sm_count probe failed: ${err}')
		0
	}
}

// gpu_mem_info_bytes returns fail-soft (free_bytes, total_bytes) CUDA VRAM info.
pub fn (s &Scheduler) gpu_mem_info_bytes() (u64, u64) {
	_ = s
	free_b, total_b := cuda.mem_info_bytes() or { return u64(0), u64(0) }
	return free_b, total_b
}

// mtp_desync_skips returns cumulative MTP speculative steps skipped due to KV length desync.
pub fn (s &Scheduler) mtp_desync_skips() u64 {
	if cb := s.on_mtp_desync_skips {
		return cb()
	}
	return u64(0)
}

// model_stage_breakdown builds a StageBreakdownDto from recorded StageProfiler stats.
pub fn (s &Scheduler) model_stage_breakdown() contracts.StageBreakdownDto {
	if !s.stage_prof.enabled {
		return contracts.StageBreakdownDto{}
	}
	avg_ms := fn [s] (key string) f64 {
		st := s.stage_prof.stages[key] or { return 0.0 }
		if st.calls == 0 {
			return 0.0
		}
		return (st.total_us / f64(st.calls)) / 1000.0
	}
	embed_ms := avg_ms('embed')
	attn_ms := avg_ms('attn')
	gdn_ms := avg_ms('gdn')
	moe_ms := avg_ms('moe')
	ple_ms := avg_ms('ple')
	lm_head_ms := avg_ms('lm_head')
	gr_mix_ms := avg_ms('gr_mix')
	gdn_proj_ms := avg_ms('gdn_proj')
	gdn_recur_ms := avg_ms('gdn_recur')
	qsa_proj_ms := avg_ms('qsa_proj')
	qsa_attn_ms := avg_ms('qsa_attn')
	moe_route_ms := avg_ms('moe_route')
	moe_experts_ms := avg_ms('moe_experts')
	shared_expert_ms := avg_ms('shared_expert')
	lm_head_sample_ms := if avg_ms('lm_head_sample') > 0.0 {
		avg_ms('lm_head_sample')
	} else {
		lm_head_ms
	}
	total_ms := embed_ms + attn_ms + gdn_ms + moe_ms + ple_ms + lm_head_ms
	return contracts.StageBreakdownDto{
		enabled:           s.stage_prof.stages.len > 0
		embed_ms:          embed_ms
		attn_ms:           attn_ms
		gdn_ms:            gdn_ms
		moe_ms:            moe_ms
		ple_ms:            ple_ms
		lm_head_ms:        lm_head_ms
		gr_mix_ms:         gr_mix_ms
		gdn_proj_ms:       gdn_proj_ms
		gdn_recur_ms:      gdn_recur_ms
		qsa_proj_ms:       qsa_proj_ms
		qsa_attn_ms:       qsa_attn_ms
		moe_route_ms:      moe_route_ms
		moe_experts_ms:    moe_experts_ms
		shared_expert_ms:  shared_expert_ms
		lm_head_sample_ms: lm_head_sample_ms
		total_ms:          total_ms
	}
}

// TelemetryProbeStatus distinguishes wired live probes from unwired telemetry slots.
pub enum TelemetryProbeStatus {
	unwired
	active
}

// telemetry_probe_status reports wiring status for expert-heat and vision-cache probes.
pub fn (s &Scheduler) telemetry_probe_status() (TelemetryProbeStatus, TelemetryProbeStatus) {
	heat_st := if s.on_expert_heat_mode != none {
		TelemetryProbeStatus.active
	} else {
		TelemetryProbeStatus.unwired
	}
	vis_st := if s.on_vision_cache_len != none {
		TelemetryProbeStatus.active
	} else {
		TelemetryProbeStatus.unwired
	}
	return heat_st, vis_st
}

// expert_heat_sampling_mode reports the active MoE expert-heat sampling mode from the live probe.
pub fn (s &Scheduler) expert_heat_sampling_mode() string {
	if cb := s.on_expert_heat_mode {
		return cb()
	}
	return 'unavailable'
}

// QmcSequenceMode selects the low-discrepancy sequence used for periodic-safe
// telemetry sampling (base-2 Hammersley is forbidden due to power-of-2 aliasing).
pub enum QmcSequenceMode {
	vdc_base3
	weyl_golden
}

const qmc_max_unit_f64 = 0.9999999999999998
const qmc_fib_mult = u64(0x9E3779B97F4A7C15)
const qmc_inv_2p53 = 1.0 / f64(u64(1) << 53)

// vdc_base3 computes the base-3 Van der Corput radical inverse strictly in [0, 1).
pub fn vdc_base3(index u64) f64 {
	mut n := index
	mut inv := 1.0 / 3.0
	mut res := 0.0
	for n > 0 {
		res += f64(n % u64(3)) * inv
		n /= u64(3)
		inv /= 3.0
	}
	if res < 0.0 {
		return 0.0
	}
	if res >= 1.0 {
		return qmc_max_unit_f64
	}
	return res
}

// weyl_golden computes the golden-ratio Weyl sequence via exact u64 Fibonacci
// multiplication so all 64-bit indices stay exact and strictly in [0, 1).
pub fn weyl_golden(index u64) f64 {
	return f64((index * qmc_fib_mult) >> 11) * qmc_inv_2p53
}

// qmc_sample_value evaluates the selected aliasing-resistant QMC sequence at index.
pub fn qmc_sample_value(index u64, mode QmcSequenceMode) f64 {
	return match mode {
		.vdc_base3 { vdc_base3(index) }
		.weyl_golden { weyl_golden(index) }
	}
}

// qmc_should_sample gates telemetry sampling at step using vdc_base3 or weyl_golden.
pub fn qmc_should_sample(index u64, rate f64, mode QmcSequenceMode) bool {
	if math.is_nan(rate) || math.is_inf(rate, 0) || rate <= 0.0 {
		return false
	}
	if rate >= 1.0 {
		return true
	}
	return qmc_sample_value(index, mode) < rate
}

// telemetry_qmc_mode reports the active low-discrepancy sequence identifier.
pub fn (s &Scheduler) telemetry_qmc_mode() string {
	_ = s
	return 'vdc_base3'
}

// should_sample_telemetry checks whether step should emit sampled telemetry via vdc_base3 QMC.
pub fn (s &Scheduler) should_sample_telemetry(step u64, rate f64) bool {
	_ = s
	return qmc_should_sample(step, rate, .vdc_base3)
}

// vision_cache_len returns cached vision encoder entry count from the live probe (0 when unwired).
pub fn (s &Scheduler) vision_cache_len() int {
	if cb := s.on_vision_cache_len {
		return cb()
	}
	return 0
}

const max_awq_config_bytes = u64(4 * 1024 * 1024)

// detect_awq_quant_config inspects model_dir/config.json quantization_config.quant_method
// so speculative control engages the AWQ-MTP 32K backoff guard only for AWQ checkpoints.
fn detect_awq_quant_config(model_dir string) bool {
	if model_dir.len == 0 {
		return false
	}
	cfg_path := os.join_path(model_dir, 'config.json')
	if !os.is_file(cfg_path) {
		return false
	}
	if os.file_size(cfg_path) > max_awq_config_bytes {
		eprintln('[scheduler] WARN: err=awq_config_oversize')
		return false
	}
	raw := os.read_file(cfg_path) or {
		eprintln('[scheduler] WARN: err=awq_config_read_failed')
		return false
	}
	val := json2.decode[json2.Any](raw) or {
		eprintln('[scheduler] WARN: err=invalid_config_json')
		return false
	}
	root := val.as_map()
	qcfg := (root['quantization_config'] or { return false }).as_map()
	method := (qcfg['quant_method'] or { return false }).str().trim_space().to_lower()
	return method == 'awq'
}

fn (s &Scheduler) append_extra_prometheus_metrics(mut sb strings.Builder) {
	sb.write_string('es_transfer_dropped_stale_total ${s.transfer_ring.dropped_stale_count}\n')
	sb.write_string('es_vmm_slabs_reclaimed_total ${s.vmm_slabs_reclaimed}\n')
}
