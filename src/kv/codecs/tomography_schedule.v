module codecs

import math

// compute_staggered_refresh_phase assigns each layer a dispersed refresh phase in
// [0, refresh_interval) so cold-KV refreshes never synchronize on the same decode step.
pub fn compute_staggered_refresh_phase(layer_idx int, num_layers int, refresh_interval int) int {
	if refresh_interval <= 1 || num_layers <= 0 {
		return 0
	}
	norm_layer := if layer_idx < 0 { 0 } else { layer_idx % num_layers }
	return int((i64(norm_layer) * i64(refresh_interval)) / i64(num_layers))
}

// should_refresh_layer_at_step returns true on the staggered phase step for layer_idx.
pub fn should_refresh_layer_at_step(layer_idx int, num_layers int, step int, refresh_interval int) bool {
	if refresh_interval <= 0 || num_layers <= 0 || step < 0 {
		return false
	}
	phase := compute_staggered_refresh_phase(layer_idx, num_layers, refresh_interval)
	return (step % refresh_interval) == phase
}

pub struct KvGroupTomographySample {
pub:
	layer_idx           int
	kv_group            int
	retrieval_mass      f64
	residual_excess_err f64
	min_slots           int
}

pub struct KvGroupSlotAllocation {
pub:
	layer_idx int
	kv_group  int
	slots     int
	weight    f64
}

// compile_tomography_slot_budget allocates a fixed total_slots budget across (layer, kv_group)
// entries weighted by retrieval_mass * (1.0 + residual_excess_err) using exact largest-remainder
// apportionment while respecting per-group min_slots floors.
pub fn compile_tomography_slot_budget(samples []KvGroupTomographySample, total_slots int) ![]KvGroupSlotAllocation {
	if samples.len == 0 {
		return error('compile_tomography_slot_budget: samples must not be empty')
	}
	if total_slots <= 0 {
		return error('compile_tomography_slot_budget: total_slots must be > 0, got ${total_slots}')
	}
	mut min_sum := i64(0)
	mut weights := []f64{len: samples.len}
	mut total_w := f64(0.0)
	for i, s in samples {
		if s.min_slots < 0 {
			return error('compile_tomography_slot_budget: negative min_slots at (${s.layer_idx},${s.kv_group})')
		}
		if math.is_nan(s.retrieval_mass) || math.is_inf(s.retrieval_mass, 0)
			|| math.is_nan(s.residual_excess_err) || math.is_inf(s.residual_excess_err, 0) {
			return error('compile_tomography_slot_budget: non-finite sample at (${s.layer_idx},${s.kv_group})')
		}
		if i64(s.min_slots) > max_i64 - min_sum {
			return error('compile_tomography_slot_budget: min_slots sum overflow')
		}
		min_sum += i64(s.min_slots)
		mass := if s.retrieval_mass > 0.0 { s.retrieval_mass } else { 0.0 }
		excess := if s.residual_excess_err > 0.0 { s.residual_excess_err } else { 0.0 }
		w := mass * (1.0 + excess)
		if math.is_nan(w) || math.is_inf(w, 0) {
			return error('compile_tomography_slot_budget: non-finite weight at (${s.layer_idx},${s.kv_group})')
		}
		weights[i] = w
		total_w += w
		if math.is_nan(total_w) || math.is_inf(total_w, 0) {
			return error('compile_tomography_slot_budget: non-finite total weight')
		}
	}
	if min_sum > i64(total_slots) {
		return error('compile_tomography_slot_budget: min_slots sum ${min_sum} exceeds total_slots ${total_slots}')
	}
	rem_slots := total_slots - int(min_sum)
	mut allocs := []KvGroupSlotAllocation{len: samples.len}
	mut fracs := []f64{len: samples.len}
	mut used := int(min_sum)
	for i, s in samples {
		base_w := if total_w > 0.0 { weights[i] / total_w } else { 1.0 / f64(samples.len) }
		exact := f64(rem_slots) * base_w
		whole := int(math.floor(exact))
		allocs[i] = KvGroupSlotAllocation{
			layer_idx: s.layer_idx
			kv_group:  s.kv_group
			slots:     s.min_slots + whole
			weight:    base_w
		}
		fracs[i] = exact - f64(whole)
		used += whole
	}
	// Deterministic largest-remainder distribution (tie-break by layer_idx, then kv_group).
	mut leftover := total_slots - used
	mut assigned := []bool{len: samples.len}
	for leftover > 0 {
		mut best_i := -1
		for i in 0 .. samples.len {
			if assigned[i] {
				continue
			}
			if best_i < 0 || fracs[i] > fracs[best_i]
				|| (fracs[i] == fracs[best_i]
				&& (allocs[i].layer_idx < allocs[best_i].layer_idx
				|| (allocs[i].layer_idx == allocs[best_i].layer_idx
				&& allocs[i].kv_group < allocs[best_i].kv_group))) {
				best_i = i
			}
		}
		if best_i < 0 {
			break
		}
		assigned[best_i] = true
		allocs[best_i] = KvGroupSlotAllocation{
			...allocs[best_i]
			slots: allocs[best_i].slots + 1
		}
		leftover--
	}
	return allocs
}
