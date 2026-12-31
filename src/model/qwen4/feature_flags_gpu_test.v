// Scope: GPU behavioral tests for default-off MoE efficiency flags in qwen4_layers/qwen4_mtp.
// Targets: moe_conf_topk -> es_moe_topk_f32 confidence pruning; moe_spec_budget -> es_moe_spec_budget_f32 expert budget pruning/renormalization.
// Invariants: prune=0/thresh>=1/top_k<=2 unchanged; enabled prune drops tail to (-1,0) and rescales survivors; budget pins row0, drops unpinned slots; D2H finite; fails closed without CUDA.
// Roofline: tiny fixed dims (<=32 hidden, <=8 experts), one launch per case, device sync per readback.
module qwen4

import config
import cuda
import loader.manifest
import math
import model.adapters
import model.dflash
import model.qwen4.runtime as q4rt
import loader.runtime as core_rt

fn ffgpu_f32_to_f16_bits(x f32) u16 {
	if x == 0.0 {
		return u16(0)
	}
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff) - 127 + 15
	mant := u & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn ffgpu_upload_u16(vals []u16) !voidptr {
	d := cuda.malloc_device(u64(vals.len) * 2)!
	rc := cuda.memcpy_sync(d, vals.data, u64(vals.len) * 2, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(d)
		return error('upload_u16 failed rc=${rc}')
	}
	return d
}

fn ffgpu_upload_i32(vals []i32) !voidptr {
	d := cuda.malloc_device(u64(vals.len) * 4)!
	rc := cuda.memcpy_sync(d, vals.data, u64(vals.len) * 4, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(d)
		return error('upload_i32 failed rc=${rc}')
	}
	return d
}

fn ffgpu_upload_f32(vals []f32) !voidptr {
	d := cuda.malloc_device(u64(vals.len) * 4)!
	rc := cuda.memcpy_sync(d, vals.data, u64(vals.len) * 4, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(d)
		return error('upload_f32 failed rc=${rc}')
	}
	return d
}

fn ffgpu_read_i32(d voidptr, n int) []i32 {
	mut out := []i32{len: n}
	rc := cuda.memcpy_sync(out.data, d, u64(n) * 4, cuda.cuda_memcpy_device_to_host)
	assert rc == 0
	return out
}

fn ffgpu_read_f32(d voidptr, n int) []f32 {
	mut out := []f32{len: n}
	rc := cuda.memcpy_sync(out.data, d, u64(n) * 4, cuda.cuda_memcpy_device_to_host)
	assert rc == 0
	return out
}

fn ffgpu_finite(x f32) bool {
	return !math.is_nan(f64(x)) && !math.is_inf(f64(x), 0)
}

fn test_gpu_moe_conf_topk_prune_kernel_enabled_disabled() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA required for MoE kernel oracle'
	hidden_dim := 32
	num_experts := 4
	top_k := 3
	rows := 2
	stream := cuda.Stream(unsafe { nil })
	mut hidden := []u16{len: rows * hidden_dim, init: ffgpu_f32_to_f16_bits(1.0)}
	// Expert gate logits (hidden=all 1.0): 32, 31, 30, 0 -> normalized top3 .665/.245/.090.
	mut gate := []u16{len: num_experts * hidden_dim}
	gate_scales := [f32(1.0), f32(0.96875), f32(0.9375), f32(0.0)]
	for e in 0 .. num_experts {
		for d in 0 .. hidden_dim {
			gate[e * hidden_dim + d] = ffgpu_f32_to_f16_bits(gate_scales[e])
		}
	}
	d_hidden := ffgpu_upload_u16(hidden) or { panic(err) }
	defer { cuda.free_device(d_hidden) }
	d_gate := ffgpu_upload_u16(gate) or { panic(err) }
	defer { cuda.free_device(d_gate) }
	d_ids := cuda.malloc_device(u64(rows * top_k) * 4) or { panic(err) }
	defer { cuda.free_device(d_ids) }
	d_wts := cuda.malloc_device(u64(rows * top_k) * 4) or { panic(err) }
	defer { cuda.free_device(d_wts) }
	d_shared := cuda.malloc_device(u64(rows) * 4) or { panic(err) }
	defer { cuda.free_device(d_shared) }

	run_route := fn [d_hidden, d_gate, d_ids, d_wts, d_shared, stream, hidden_dim, num_experts, top_k, rows](thresh f32, tk int) ([]i32, []f32) {
		// Poison outputs before every launch so stale values cannot masquerade as results.
		poison_ids := []i32{len: rows * top_k, init: i32(12345)}
		poison_wts := []f32{len: rows * top_k, init: f32(-7.0)}
		assert cuda.memcpy_sync(d_ids, poison_ids.data, u64(poison_ids.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_wts, poison_wts.data, u64(poison_wts.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
		rc := cuda.moe_topk_f32(d_hidden, d_gate, unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, unsafe { &f32(d_shared) },
			unsafe { nil }, i32(rows), i32(hidden_dim), i32(num_experts), i32(tk), thresh, stream)
		assert rc == 0
		assert cuda.stream_synchronize(stream) == 0
		return ffgpu_read_i32(d_ids, rows * top_k), ffgpu_read_f32(d_wts, rows * top_k)
	}

	// Disabled: threshold 0.0 keeps all 3 routed experts per row.
	ids_off, wts_off := run_route(f32(0.0), top_k)
	for r in 0 .. rows {
		mut sum := f32(0.0)
		for k in 0 .. top_k {
			idx := r * top_k + k
			assert ids_off[idx] >= 0 && ids_off[idx] < num_experts
			assert ffgpu_finite(wts_off[idx]) && wts_off[idx] > 0.0
			sum += wts_off[idx]
		}
		assert math.abs(f64(sum) - 1.0) < 1e-4
	}
	// Enabled: top1 mass .665 then top2 crosses .85 target, so the third expert is pruned.
	ids_on, wts_on := run_route(f32(0.85), top_k)
	for r in 0 .. rows {
		base := r * top_k
		assert ids_on[base] >= 0 && ids_on[base] < num_experts
		assert ids_on[base + 1] >= 0 && ids_on[base + 1] < num_experts
		assert ids_on[base + 2] == i32(-1), 'third expert must be pruned to -1 (row ${r})'
		assert wts_on[base + 2] == f32(0.0), 'pruned weight must be zero (row ${r})'
		assert ffgpu_finite(wts_on[base]) && wts_on[base] > wts_off[base]
		assert ffgpu_finite(wts_on[base + 1]) && wts_on[base + 1] > 0.0
		// Surviving weights are rescaled upward (L1 or LDA RMS-preserving) without exceeding the original mass.
		sum := wts_on[base] + wts_on[base + 1]
		assert sum >= wts_off[base] + wts_off[base + 1] - 1e-4
		assert sum <= 1.0 + 1e-4
		assert ids_on[base] == ids_off[base] && ids_on[base + 1] == ids_off[base + 1]
	}
	// Boundary threshold 1.0 is outside the prune domain and must leave routing unchanged.
	ids_one, wts_one := run_route(f32(1.0), top_k)
	for i in 0 .. rows * top_k {
		assert ids_one[i] == ids_off[i]
		assert math.abs(f64(wts_one[i] - wts_off[i])) < 1e-6
	}
	// top_k <= 2 disables pruning even with an aggressive threshold.
	ids_two, wts_two := run_route(f32(0.85), 2)
	for i in 0 .. rows * 2 {
		assert ids_two[i] >= 0 && ids_two[i] < num_experts
		assert ffgpu_finite(wts_two[i]) && wts_two[i] > 0.0
	}
}

fn test_gpu_moe_spec_budget_kernel_prune_and_renormalize() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA required for MoE budget oracle'
	rows := 3
	stride := 3
	top_k := 2
	num_experts := 4
	stream := cuda.Stream(unsafe { nil })
	orig_ids := [
		i32(0), i32(1), i32(-1),
		i32(0), i32(2), i32(-1),
		i32(2), i32(3), i32(-1),
	]
	orig_wts := [
		f32(0.6), f32(0.4), f32(0.0),
		f32(0.5), f32(0.5), f32(0.0),
		f32(0.7), f32(0.3), f32(0.0),
	]
	d_ids := ffgpu_upload_i32(orig_ids) or { panic(err) }
	defer { cuda.free_device(d_ids) }
	d_wts := ffgpu_upload_f32(orig_wts) or { panic(err) }
	defer { cuda.free_device(d_wts) }

	reset_buffers := fn [d_ids, d_wts, orig_ids, orig_wts]() {
		assert cuda.memcpy_sync(d_ids, orig_ids.data, u64(orig_ids.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_wts, orig_wts.data, u64(orig_wts.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
	}

	// budget_b=2 keeps row0 pinned experts {0,1}; rows 1..2 are pruned and renormalized.
	reset_buffers()
	mut rc := cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride), i32(top_k),
		i32(num_experts), i32(2), i32(rows), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_out := ffgpu_read_i32(d_ids, rows * stride)
	wts_out := ffgpu_read_f32(d_wts, rows * stride)
	// Row 0 is pinned and untouched.
	for k in 0 .. top_k {
		assert ids_out[k] == orig_ids[k]
		assert math.abs(f64(wts_out[k] - orig_wts[k])) < 1e-6
	}
	// Row 1: expert 2 dropped, expert 0 weight scaled from .5 to 1.0 (orig_sum/kept_sum).
	assert ids_out[3] == i32(0)
	assert math.abs(f64(wts_out[3]) - 1.0) < 1e-5
	assert ids_out[4] == i32(-1)
	assert wts_out[4] == f32(0.0)
	// Row 2: both experts dropped (2,3 unpinned), zeroed slots.
	assert ids_out[6] == i32(-1) && wts_out[6] == f32(0.0)
	assert ids_out[7] == i32(-1) && wts_out[7] == f32(0.0)
	for i in 0 .. rows * stride {
		assert ffgpu_finite(wts_out[i])
	}

	// budget_b >= num_experts is a no-op; verify ids/weights remain identical.
	reset_buffers()
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride), i32(top_k),
		i32(num_experts), i32(num_experts), i32(rows), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_noop := ffgpu_read_i32(d_ids, rows * stride)
	wts_noop := ffgpu_read_f32(d_wts, rows * stride)
	for i in 0 .. rows * stride {
		assert ids_noop[i] == orig_ids[i]
		assert math.abs(f64(wts_noop[i] - orig_wts[i])) < 1e-6
	}

	// budget_b = 0 is disabled (no-op).
	reset_buffers()
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride), i32(top_k),
		i32(num_experts), i32(0), i32(rows), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_zero := ffgpu_read_i32(d_ids, rows * stride)
	wts_zero := ffgpu_read_f32(d_wts, rows * stride)
	for i in 0 .. rows * stride {
		assert ids_zero[i] == orig_ids[i]
		assert math.abs(f64(wts_zero[i] - orig_wts[i])) < 1e-6
	}

	// rows <= 1 is a no-op (row 0 has nothing to prune).
	reset_buffers()
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(1), i32(stride), i32(top_k),
		i32(num_experts), i32(2), i32(1), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_row1 := ffgpu_read_i32(d_ids, rows * stride)
	for i in 0 .. rows * stride {
		assert ids_row1[i] == orig_ids[i]
	}

	// Invalid top_k > stride and root_stride <= 0 must fail closed with a non-zero status.
	rc_bad := cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride),
		i32(stride + 1), i32(num_experts), i32(2), i32(rows), stream)
	assert rc_bad != 0
	rc_bad_rs := cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride),
		i32(top_k), i32(num_experts), i32(2), i32(0), stream)
	assert rc_bad_rs != 0
	rc_neg_rs := cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride),
		i32(top_k), i32(num_experts), i32(2), i32(-3), stream)
	assert rc_neg_rs != 0

	// bsz=2 batched speculative verify (rows=6, root_stride=3): BOTH row 0 and sibling root
	// row 3 must remain pinned and untouched even when budget_b < total pinned experts, while
	// non-root draft rows (1,2,4,5) are pruned/renormalized and folded shared slots stay intact.
	b2_rows := 6
	b2_stride := 3
	b2_ne := 8
	b2_ids := [
		i32(0), i32(1), i32(8), // req 0 root (pinned)
		i32(0), i32(6), i32(8), // req 0 draft 1: expert 6 unpinned
		i32(6), i32(7), i32(8), // req 0 draft 2: experts 6,7 unpinned
		i32(2), i32(3), i32(8), // req 1 root (pinned)
		i32(2), i32(7), i32(8), // req 1 draft 1: expert 7 unpinned
		i32(4), i32(5), i32(8), // req 1 draft 2: experts 4,5 unpinned
	]
	b2_wts := [
		f32(0.6), f32(0.4), f32(0.25),
		f32(0.5), f32(0.5), f32(0.30),
		f32(0.7), f32(0.3), f32(0.35),
		f32(0.55), f32(0.45), f32(0.40),
		f32(0.4), f32(0.6), f32(0.45),
		f32(0.65), f32(0.35), f32(0.50),
	]
	d_b2_ids := ffgpu_upload_i32(b2_ids) or { panic(err) }
	defer { cuda.free_device(d_b2_ids) }
	d_b2_wts := ffgpu_upload_f32(b2_wts) or { panic(err) }
	defer { cuda.free_device(d_b2_wts) }

	// budget_b=2 < 4 pinned experts across {row0:{0,1}, row3:{2,3}}: both roots stay untouched,
	// non-root rows only keep experts in {0,1,2,3} and renormalize survivors.
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_b2_ids) }, unsafe { &f32(d_b2_wts) }, i32(b2_rows), i32(b2_stride),
		i32(top_k), i32(b2_ne), i32(2), i32(3), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	b2_ids_out := ffgpu_read_i32(d_b2_ids, b2_rows * b2_stride)
	b2_wts_out := ffgpu_read_f32(d_b2_wts, b2_rows * b2_stride)
	for root_r in [0, 3] {
		for k in 0 .. top_k {
			off := root_r * b2_stride + k
			assert b2_ids_out[off] == b2_ids[off]
			assert math.abs(f64(b2_wts_out[off] - b2_wts[off])) < 1e-6
		}
	}
	// Draft row 1 keeps expert 0 rescaled to 1.0, drops expert 6.
	assert b2_ids_out[1 * b2_stride] == i32(0) && math.abs(f64(b2_wts_out[1 * b2_stride]) - 1.0) < 1e-5
	assert b2_ids_out[1 * b2_stride + 1] == i32(-1) && b2_wts_out[1 * b2_stride + 1] == f32(0.0)
	// Draft row 4 keeps expert 2 rescaled to 1.0, drops expert 7.
	assert b2_ids_out[4 * b2_stride] == i32(2) && math.abs(f64(b2_wts_out[4 * b2_stride]) - 1.0) < 1e-5
	assert b2_ids_out[4 * b2_stride + 1] == i32(-1) && b2_wts_out[4 * b2_stride + 1] == f32(0.0)
	// Draft rows 2 and 5 have all routed slots dropped; shared slot stays untouched on every row.
	for drop_r in [2, 5] {
		assert b2_ids_out[drop_r * b2_stride] == i32(-1) && b2_wts_out[drop_r * b2_stride] == f32(0.0)
		assert b2_ids_out[drop_r * b2_stride + 1] == i32(-1) && b2_wts_out[drop_r * b2_stride + 1] == f32(0.0)
	}
	for r in 0 .. b2_rows {
		assert b2_ids_out[r * b2_stride + 2] == i32(8)
		assert math.abs(f64(b2_wts_out[r * b2_stride + 2] - b2_wts[r * b2_stride + 2])) < 1e-6
	}

	// root_stride=1 (every row is a root, e.g., batched decode/MTP without draft tokens) is a no-op.
	assert cuda.memcpy_sync(d_b2_ids, b2_ids.data, u64(b2_ids.len) * 4, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_b2_wts, b2_wts.data, u64(b2_wts.len) * 4, cuda.cuda_memcpy_host_to_device) == 0
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_b2_ids) }, unsafe { &f32(d_b2_wts) }, i32(b2_rows), i32(b2_stride),
		i32(top_k), i32(b2_ne), i32(2), i32(1), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	b2_ids_rs1 := ffgpu_read_i32(d_b2_ids, b2_rows * b2_stride)
	b2_wts_rs1 := ffgpu_read_f32(d_b2_wts, b2_rows * b2_stride)
	for i in 0 .. b2_rows * b2_stride {
		assert b2_ids_rs1[i] == b2_ids[i], 'root_stride=1 id mismatch at ${i}: got=${b2_ids_rs1[i]} want=${b2_ids[i]}'
		assert math.f32_bits(b2_wts_rs1[i]) == math.f32_bits(b2_wts[i]), 'root_stride=1 weight bits changed at ${i}'
	}
}

fn sr_cpu_oracle_f16(k_f16 []u16, v_f16 []u16, alpha_f32 []f32, beta_f32 []f32, n_anchors int, vh int, kh int, dk int, dv int) []f32 {
	gf := vh / kh
	mut state := []f32{len: vh * dk * dv, init: f32(0.0)}
	for h in 0 .. vh {
		kg := h / gf
		s_base := h * dk * dv
		for t in 0 .. n_anchors {
			decay := alpha_f32[t * vh + h]
			mut k_sq := f32(0.0)
			for i in 0 .. dk {
				kv := adapters.f16_bits_to_f32(k_f16[(t * kh + kg) * dk + i])
				k_sq += kv * kv
			}
			b := beta_f32[t * vh + h]
			mut b_eff := f32(0.0)
			if k_sq > 0.0 && b > 0.0 {
				b_eff = if b * k_sq > 2.0 { f32(2.0) / k_sq } else { b }
			}
			for j in 0 .. dv {
				mut vp := f32(0.0)
				for i in 0 .. dk {
					kv := adapters.f16_bits_to_f32(k_f16[(t * kh + kg) * dk + i])
					state[s_base + i * dv + j] *= decay
					vp += state[s_base + i * dv + j] * kv
				}
				vv := adapters.f16_bits_to_f32(v_f16[(t * vh + h) * dv + j])
				delta := b_eff * (vv - vp)
				for i in 0 .. dk {
					kv := adapters.f16_bits_to_f32(k_f16[(t * kh + kg) * dk + i])
					state[s_base + i * dv + j] += kv * delta
				}
			}
		}
	}
	return state
}

fn test_gpu_suffix_replay_milestone_slot_isolation_and_fail_closed() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA required for SuffixReplay oracle'
	n_gdn := 2
	slots := 2
	kh := 2
	vh := 4
	dk := 16
	dv := 16
	n_anchors := 4
	ss_elems := vh * dk * dv
	ss_bytes := u64(ss_elems) * 2
	total_ssm_elems := n_gdn * slots * ss_elems
	total_ssm_bytes := u64(total_ssm_elems) * 2
	d_ssm := cuda.malloc_device(total_ssm_bytes) or { panic(err) }
	defer { cuda.free_device(d_ssm) }
	slot0_canary := u16(0xd758) // -117.5 in FP16
	slot1_poison := u16(0x7e00) // quiet NaN in FP16
	mut init_ssm := []u16{len: total_ssm_elems}
	for li in 0 .. n_gdn {
		for s in 0 .. slots {
			val := if s == 0 { slot0_canary } else { slot1_poison }
			off := (li * slots + s) * ss_elems
			for i in 0 .. ss_elems {
				init_ssm[off + i] = val
			}
		}
	}
	assert cuda.memcpy_sync(d_ssm, init_ssm.data, total_ssm_bytes, cuda.cuda_memcpy_host_to_device) == 0

	mut a := &q4rt.Qwen4Arenas{
		cfg:          config.RuntimeConfig{
			max_batch_size:        slots
			gdn_state_f16:         true
			suffix_replay_enabled: true
			kv_codec:              'gdn_suffix_replay'
		}
		device_arena: core_rt.DeviceArena{
			dry_run: false
		}
		manifest:     manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				hidden_size:            vh * dv
				num_hidden_layers:      n_gdn
				full_attention_interval: 4
				layer_types:            ['linear_attention', 'linear_attention']
				linear_num_key_heads:   kh
				linear_num_value_heads: vh
				linear_key_head_dim:    dk
				linear_value_head_dim:  dv
				linear_conv_kernel_dim: 4
			}
		}
		gdn_layers:   [0, 1]
	}
	a.gdn_bufs.base_ssm_state = d_ssm
	a.gdn_bufs.base_ssm_bytes = total_ssm_bytes
	mut df := dflash.DFlashDrafter{}
	mut rt := &q4rt.Qwen4MtpRuntime{
		arenas:          a
		dflash:          &df
		dflash_ready_cb: fn () bool { return false }
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: a
		mtp_rt: rt
	}
	sb.clear_sgf_slot_cb = fn (_ int) {}
	defer { a.close() }

	hist := [i64(11), i64(22), i64(33)]
	// Fail closed when anchors are missing for slot 1.
	mut missing_err := false
	sb.restore_slot_milestone(1, unsafe { nil }, unsafe { nil }, hist, 0) or {
		missing_err = true
	}
	assert missing_err, 'restore_slot_milestone must fail closed when anchors are absent'

	mut k_layers := [][]u16{len: n_gdn}
	mut v_layers := [][]u16{len: n_gdn}
	mut a_layers := [][]f32{len: n_gdn}
	mut b_layers := [][]f32{len: n_gdn}
	for li in 0 .. n_gdn {
		mut k_arr := []u16{len: n_anchors * kh * dk}
		mut v_arr := []u16{len: n_anchors * vh * dv}
		mut a_arr := []f32{len: n_anchors * vh}
		mut b_arr := []f32{len: n_anchors * vh}
		for t in 0 .. n_anchors {
			for kg in 0 .. kh {
				for i in 0 .. dk {
					val := f32(0.18 * math.sin(f64((li + 1) * 37 + t * 13 + kg * 7 + i)))
					k_arr[(t * kh + kg) * dk + i] = adapters.f32_to_f16_bits(val)
				}
			}
			for h in 0 .. vh {
				a_arr[t * vh + h] = f32(0.55 + 0.1 * f64((li + t + h) % 4))
				b_arr[t * vh + h] = f32(0.35 + 0.15 * f64((li * 2 + t + h) % 3))
				for j in 0 .. dv {
					val := f32(0.42 * math.cos(f64((li + 1) * 29 + t * 11 + h * 5 + j)))
					v_arr[(t * vh + h) * dv + j] = adapters.f32_to_f16_bits(val)
				}
			}
		}
		k_layers[li] = k_arr
		v_layers[li] = v_arr
		a_layers[li] = a_arr
		b_layers[li] = b_arr
	}

	// Reject out-of-range/non-finite alpha and beta, wrong lengths, and bad slots.
	mut bad_alpha := a_layers[0].clone()
	bad_alpha[0] = f32(math.nan())
	mut rejected := false
	sb.record_suffix_replay_anchors(1, 0, k_layers[0], v_layers[0], bad_alpha, b_layers[0], n_anchors, false) or { rejected = true }
	assert rejected, 'NaN alpha must fail closed'
	bad_alpha[0] = f32(1.25)
	rejected = false
	sb.record_suffix_replay_anchors(1, 0, k_layers[0], v_layers[0], bad_alpha, b_layers[0], n_anchors, false) or { rejected = true }
	assert rejected, 'alpha > 1 must fail closed'
	bad_alpha[0] = f32(-0.05)
	rejected = false
	sb.record_suffix_replay_anchors(1, 0, k_layers[0], v_layers[0], bad_alpha, b_layers[0], n_anchors, false) or { rejected = true }
	assert rejected, 'alpha < 0 must fail closed'
	mut bad_beta := b_layers[0].clone()
	bad_beta[0] = f32(-0.01)
	rejected = false
	sb.record_suffix_replay_anchors(1, 0, k_layers[0], v_layers[0], a_layers[0], bad_beta, n_anchors, false) or { rejected = true }
	assert rejected, 'negative beta must fail closed'
	bad_beta[0] = f32(math.inf(1))
	rejected = false
	sb.record_suffix_replay_anchors(1, 0, k_layers[0], v_layers[0], a_layers[0], bad_beta, n_anchors, false) or { rejected = true }
	assert rejected, 'Inf beta must fail closed'
	rejected = false
	sb.record_suffix_replay_anchors(slots, 0, k_layers[0], v_layers[0], a_layers[0], b_layers[0], n_anchors, false) or { rejected = true }
	assert rejected, 'out-of-range slot must fail closed'

	// Record layer 0 only first and verify restore fails closed until all layers match.
	sb.record_suffix_replay_anchors(1, 0, k_layers[0], v_layers[0], a_layers[0], b_layers[0], n_anchors, false) or { panic(err) }
	rejected = false
	sb.restore_slot_milestone(1, unsafe { nil }, unsafe { nil }, hist, 0) or { rejected = true }
	assert rejected, 'restore must fail closed when layer 1 anchors are missing'

	sb.record_suffix_replay_anchors(1, 1, k_layers[1], v_layers[1], a_layers[1], b_layers[1], n_anchors, false) or { panic(err) }
	assert a.gdn_bufs.sr_slot_anchors[1] == n_anchors

	// Restoring slot 0 (no recorded anchors) must fail closed and leave slot 0 untouched.
	rejected = false
	sb.restore_slot_milestone(0, unsafe { nil }, unsafe { nil }, hist, 0) or { rejected = true }
	assert rejected, 'restore slot 0 without anchors must fail closed'

	sb.restore_slot_milestone(1, unsafe { nil }, unsafe { nil }, hist, 0) or { panic(err) }
	mut got_ssm := []u16{len: total_ssm_elems}
	assert cuda.memcpy_sync(got_ssm.data, d_ssm, total_ssm_bytes, cuda.cuda_memcpy_device_to_host) == 0
	for li in 0 .. n_gdn {
		s0_off := (li * slots + 0) * ss_elems
		for i in 0 .. ss_elems {
			assert got_ssm[s0_off + i] == slot0_canary, 'slot 0 layer ${li} idx ${i} was overwritten'
		}
		want := sr_cpu_oracle_f16(k_layers[li], v_layers[li], a_layers[li], b_layers[li], n_anchors, vh, kh, dk, dv)
		s1_off := (li * slots + 1) * ss_elems
		mut num := f64(0.0)
		mut den := f64(0.0)
		for i in 0 .. ss_elems {
			g := adapters.f16_bits_to_f32(got_ssm[s1_off + i])
			assert ffgpu_finite(g), 'slot 1 layer ${li} idx ${i} non-finite'
			d := f64(g - want[i])
			num += d * d
			den += f64(want[i]) * f64(want[i])
		}
		assert den > 0.0
		rel_l2 := math.sqrt(num / den)
		assert rel_l2 < 5e-3, 'slot 1 layer ${li} rel_l2=${rel_l2} exceeded 5e-3'
	}
	assert ss_bytes == u64(ss_elems) * 2
	// Verify record_suffix_replay_from_layer fails closed on invalid dims and missing q_buf.
	mut sr_rec_rejected := false
	sb.record_suffix_replay_from_layer(-1, 0, [i32(0)], 1, 1, kh, vh, dk, dv, unsafe { nil }, unsafe { nil }) or {
		sr_rec_rejected = true
	}
	assert sr_rec_rejected, 'record_suffix_replay_from_layer must reject negative gdn_idx'
	sr_rec_rejected = false
	sb.record_suffix_replay_from_layer(0, 0, [i32(0)], 1, 1, kh, vh, dk, dv, unsafe { nil }, unsafe { nil }) or {
		sr_rec_rejected = true
	}
	assert sr_rec_rejected, 'record_suffix_replay_from_layer must reject missing device buffers'
	// Resetting slot 1 clears its anchor count and causes subsequent restore to fail closed.
	sb.reset_slot_state(1)
	assert a.gdn_bufs.sr_slot_anchors[1] == 0
	rejected = false
	sb.restore_slot_milestone(1, unsafe { nil }, unsafe { nil }, hist, 0) or { rejected = true }
	assert rejected, 'restore slot 1 after reset_slot_state must fail closed'
	// Explicit cleanup check.
	a.close()
	assert a.gdn_bufs.d_sr_k == unsafe { nil }
	assert a.gdn_bufs.d_sr_v == unsafe { nil }
	assert a.gdn_bufs.d_sr_alpha == unsafe { nil }
	assert a.gdn_bufs.d_sr_beta == unsafe { nil }
	assert a.gdn_bufs.sr_cap_anchors == 0
	assert a.gdn_bufs.sr_slot_anchors.len == 0
}
