module qwen4

import cuda
import kv.codecs
import math

// plan_tomography_refresh_step configures per-(layer, kv_group) tomography slot budgets
// on m.tomography_rt and selects the staggered refresh layers for step when
// cfg.radix_tomography_refresh_interval > 0. Returns empty when disabled.
fn (mut m Qwen4ExpModel) plan_tomography_refresh_step(step int, num_layers int, kv_groups int) ![]int {
	if m.cfg.radix_tomography_refresh_interval <= 0 || num_layers <= 0 || kv_groups <= 0 {
		return []int{}
	}
	m.tomography_rt.refresh_interval = m.cfg.radix_tomography_refresh_interval
	need_entries := num_layers * kv_groups
	if m.tomography_rt.tomography_slots.len != need_entries {
		mut samples := []codecs.KvGroupTomographySample{cap: need_entries}
		for l := 0; l < num_layers; l++ {
			for g := 0; g < kv_groups; g++ {
				samples << codecs.KvGroupTomographySample{
					layer_idx:           l
					kv_group:            g
					retrieval_mass:      1.0
					residual_excess_err: 0.0
					min_slots:           1
				}
			}
		}
		total_slots := need_entries * 2
		_ = m.tomography_rt.configure_tomography_budget(samples, total_slots)!
	}
	mut refresh := []int{}
	for l := 0; l < num_layers; l++ {
		if m.tomography_rt.should_refresh_layer(l, num_layers, step) {
			mut layer_budget := 0
			for g := 0; g < kv_groups; g++ {
				layer_budget += m.tomography_rt.lookup_tomography_slots(l, g)
			}
			if layer_budget > 0 {
				refresh << l
			}
		}
	}
	return refresh
}

fn (m &Qwen4ExpModel) plan_wavefront_step_budget(seq_len int) !int {
	if !m.cfg.kv_wavefront_budget_enabled || seq_len <= 0 {
		return seq_len
	}
	max_entropy := if seq_len > 1 { math.log(f64(seq_len)) } else { 0.0 }
	return codecs.compute_entropy_adaptive_kv_budget(max_entropy, seq_len)
}

// run_optional_l4_step_hooks invokes the default-OFF L4 runtime knobs
// (radix_tomography_refresh_interval, kv_wavefront_budget_enabled, think_tombstone_rope_enabled)
// cleanly with zero overhead or behavior change when all three are at defaults.
fn (mut m Qwen4ExpModel) run_optional_l4_step_hooks(rows int, seq_len int, token_ids []u32, think_start_id u32, think_end_id u32) !string {
	if m.cfg.radix_tomography_refresh_interval <= 0 && !m.cfg.kv_wavefront_budget_enabled
		&& !m.cfg.think_tombstone_rope_enabled {
		return ''
	}
	mut notes := []string{}
	if m.cfg.radix_tomography_refresh_interval > 0 {
		n_layers := if m.qsa_layers.len > 0 { m.qsa_layers.len } else { m.layers.len }
		kv_groups := if m.manifest.cfg.num_key_value_heads > 0 {
			m.manifest.cfg.num_key_value_heads
		} else {
			1
		}
		refresh := m.plan_tomography_refresh_step(m.tomography_step, n_layers, kv_groups)!
		m.tomography_step++
		notes << 'tomo_refresh=${refresh.len}'
	}
	if m.cfg.kv_wavefront_budget_enabled && seq_len > 0 {
		wb := m.plan_wavefront_step_budget(seq_len)!
		notes << 'wf_budget=${wb}'
	}
	if m.cfg.radix_tomography_refresh_interval > 0 || m.cfg.kv_wavefront_budget_enabled {
		lw_layers := if m.qsa_layers.len > 0 {
			m.qsa_layers.len
		} else if m.layers.len > 0 {
			m.layers.len
		} else {
			1
		}
		lw_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 {
			m.manifest.cfg.num_key_value_heads
		} else {
			1
		}
		lw_head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
		lw_seq := if seq_len > 0 { seq_len } else { rows }
		if lw_seq > 0 {
			lw_kv_bpl := u64(lw_seq) * u64(lw_kv_heads) * u64(lw_head_dim) * u64(4)
			mut lw_vram_budget := m.arena.total_budget
			if cuda.is_cuda_enabled() && cuda.device_count() > 0 {
				free_b, _ := cuda.mem_info_bytes() or {
					eprintln('[qwen4_tomography] WARN: cuda.mem_info_bytes failed: ${err}')
					u64(0), u64(0)
				}
				if free_b > 0 {
					lw_vram_budget = free_b
				}
			}
			lw_plan := prefill_layerwise_l4(lw_layers, lw_seq, lw_kv_bpl, lw_vram_budget)!
			if lw_vram_budget > 0 && !lw_plan.fits_in_vram_budget {
				eprintln('[qwen4_tomography] WARN: layerwise prefill transient KV (${lw_plan.transient_kv_bytes} B) exceeds VRAM budget (${lw_vram_budget} B)')
			}
			notes << 'lw_transient=${lw_plan.transient_kv_bytes}'
		}
	}
	if m.cfg.think_tombstone_rope_enabled && token_ids.len > 0 {
		if think_start_id != 0 && think_end_id != 0 && think_start_id != think_end_id {
			ts, _ := codecs.compact_think_spans_with_tombstones(token_ids, think_start_id,
				think_end_id, rows / 2, true)!
			notes << 'tomb_live=${ts.live_erased_tokens},tomb_spill=${ts.spilled_erased_tokens}'
		} else {
			eprintln('[qwen4_tomography] WARN: think_tombstone_rope_enabled requires explicit think_start_id/think_end_id markers on ModelConfig; skipping erasure')
			notes << 'tomb_skipped=no_think_markers'
		}
	}
	return notes.join(',')
}

pub struct LayerwisePrefillPlan {
pub:
	num_layers           int
	seq_len              int
	transient_kv_bytes   u64
	full_kv_bytes        u64
	fits_in_vram_budget  bool
	layer_order          []int
}

// prefill_layerwise_l4 computes a 1/L transient GPU KV prefill plan (A1-#66)
// so only one layer's transient KV buffer occupies VRAM at a time during prefill.
pub fn prefill_layerwise_l4(num_layers int, seq_len int, kv_bytes_per_layer u64, vram_budget_bytes u64) !LayerwisePrefillPlan {
	if num_layers <= 0 || seq_len <= 0 || kv_bytes_per_layer == 0 {
		return error('prefill_layerwise_l4: invalid args (layers=${num_layers}, seq=${seq_len}, kv=${kv_bytes_per_layer})')
	}
	if u64(num_layers) > u64(0xFFFFFFFFFFFFFFFF) / kv_bytes_per_layer {
		return error('prefill_layerwise_l4: full KV byte calculation overflow')
	}
	full_bytes := u64(num_layers) * kv_bytes_per_layer
	mut order := []int{cap: num_layers}
	for l := 0; l < num_layers; l++ {
		order << l
	}
	return LayerwisePrefillPlan{
		num_layers:          num_layers
		seq_len:             seq_len
		transient_kv_bytes:  kv_bytes_per_layer
		full_kv_bytes:       full_bytes
		fits_in_vram_budget: kv_bytes_per_layer <= vram_budget_bytes
		layer_order:         order
	}
}
