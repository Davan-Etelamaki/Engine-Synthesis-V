module weight_reader

// Hand-authored constant model weights for WeightReader v1.
// Writes weight_reader_v1.safetensors; never reads any target model.

pub fn author_weight_reader_v1(out_path string) ! {
	mut t := map[string]TensorSpec{}

	// Layer 1: enc1 (6, 1) + b (6), followed by ReLU
	// h1[0] = ReLU(+w), h1[1] = ReLU(-w)
	// h1[2] = ReLU(+w - 0.02), h1[3] = ReLU(-w - 0.02)
	// h1[4] = ReLU(+w - 0.25), h1[5] = ReLU(-w - 0.25)
	t['enc1.w'] = TensorSpec{
		shape: [6, 1]
		data: [f32(1.0), -1.0, 1.0, -1.0, 1.0, -1.0]
	}
	t['enc1.b'] = TensorSpec{
		shape: [6]
		data: [f32(0.0), 0.0, -0.02, -0.02, -0.18, -0.18]
	}

	// Layer 2: enc2 (5, 6) + b (5)
	// ch0: |w| = h1[0] + h1[1]
	// ch1: w = h1[0] - h1[1]
	// ch2: active_excess = h1[2] + h1[3]
	// ch3: spike_excess = h1[4] + h1[5]
	// ch4: signed_active = h1[2] - h1[3]
	t['enc2.w'] = TensorSpec{
		shape: [5, 6]
		data: [
			f32(1.0), 1.0, 0.0, 0.0, 0.0, 0.0,
			1.0, -1.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
			0.0, 0.0, 1.0, -1.0, 0.0, 0.0,
		]
	}
	t['enc2.b'] = TensorSpec{
		shape: [5]
		data: [f32(0.0), 0.0, 0.0, 0.0, 0.0]
	}

	// Bilinear square projection: sq_proj (1, 6) + b (1) -> w, then hadamard(w, w) = w^2
	t['sq_proj.w'] = TensorSpec{
		shape: [1, 6]
		data: [f32(1.0), -1.0, 0.0, 0.0, 0.0, 0.0]
	}
	t['sq_proj.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}

	// After reduce_mean_cols -> u: (R, 6), reduce_mean_rows -> g: (1, 6)
	// broadcast_concat(u, g) -> ug: (R, 12)
	// indices: u=[0:|w|, 1:w, 2:act, 3:spk, 4:sact, 5:w2], g=[6..11]
	// Layer 3: unit_h (6, 12) + b (6) + ReLU
	// 0 DEAD_SIG:     ReLU(0.005 - u_abs)
	// 1 ACTIVE_SIG:   ReLU(u_abs - 0.5*g_abs)
	// 2 DOMINANT_SIG: ReLU(u_abs - 2.0*g_abs - 0.02)
	// 3 SPIKE_SIG:    ReLU(u_spk - 0.005)
	// 4 BIASED_POS:   ReLU(u_w - 0.5*u_abs - 0.01)
	// 5 BIASED_NEG:   ReLU(-u_w - 0.5*u_abs - 0.01)
	t['unit_h.w'] = TensorSpec{
		shape: [6, 12]
		data: [
			f32(-1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0,
			1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			-0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			-0.5, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		]
	}
	t['unit_h.b'] = TensorSpec{
		shape: [6]
		data: [f32(0.005), 0.0, -0.02, -0.0005, -0.01, -0.01]
	}

	// Unit readout head: unit_out (5, 6) + b (5)
	// Classes: 0:HEALTHY, 1:DEAD, 2:DOMINANT, 3:SPIKE_CARRIER, 4:POLARITY_BIASED
	t['unit_out.w'] = TensorSpec{
		shape: [5, 6]
		data: [
			f32(-400.0), 10.0, -20.0, -2000.0, -40.0, -40.0,
			500.0, -20.0, 0.0, 0.0, 0.0, 0.0,
			-200.0, 0.0, 80.0, -20.0, 0.0, 0.0,
			-200.0, 0.0, 0.0, 4000.0, 0.0, 0.0,
			-200.0, 0.0, 0.0, -20.0, 80.0, 80.0,
		]
	}
	t['unit_out.b'] = TensorSpec{
		shape: [5]
		data: [f32(0.5), -0.5, -0.5, -0.2, -0.2]
	}

	// Matrix-level head: input is concat(mean_rows(unit_h) [6], mean_rows(relu(unit_out)) [5]) = 11-D
	// mat_h (5, 11) + b (5) + ReLU
	// 0: healthy_ev  = uo_healthy_mean
	// 1: dead_ev     = ReLU(dead_sig_mean - 0.0020)
	// 2: spike_ev    = ReLU(spike_sig_mean - 0.0020)
	// 3: collapse_ev = ReLU(dead_sig_mean - 0.0045)
	// 4: active_ev   = active_sig_mean
	t['mat_h.w'] = TensorSpec{
		shape: [5, 11]
		data: [
			f32(0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
			1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		]
	}
	t['mat_h.b'] = TensorSpec{
		shape: [5]
		data: [f32(0.0), -0.0020, -0.0003, -0.0045, 0.0]
	}

	// mat_out (4, 5) + b (4)
	// Verdicts: 0:HEALTHY_BALANCED, 1:DEAD_HEAVY, 2:SPIKE_DOMINATED, 3:COLLAPSED_ZERO
	t['mat_out.w'] = TensorSpec{
		shape: [4, 5]
		data: [
			f32(1.0), -800.0, -4000.0, -2000.0, 10.0,
			0.0, 1200.0, 0.0, -3000.0, -20.0,
			0.0, 0.0, 8000.0, -2000.0, 0.0,
			0.0, 0.0, 0.0, 8000.0, -50.0,
		]
	}
	t['mat_out.b'] = TensorSpec{
		shape: [4]
		data: [f32(0.5), -0.2, -0.2, -0.5]
	}

	// Pair coupling head: input is concat(unit_h_in [6], unit_h_out [6]) = 12-D
	// pair_h (4, 12) + b (4) + ReLU
	// 0: in_dead  = unit_h_in[0]
	// 1: out_dead = unit_h_out[0]
	// 2: in_act   = unit_h_in[1]
	// 3: out_act  = unit_h_out[1]
	t['pair_h.w'] = TensorSpec{
		shape: [4, 12]
		data: [
			f32(1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
		]
	}
	t['pair_h.b'] = TensorSpec{
		shape: [4]
		data: [f32(0.0), 0.0, 0.0, 0.0]
	}

	// pair_out (4, 4) + b (4)
	// Classes: 0:COUPLED_ACTIVE, 1:BOTH_DEAD, 2:IN_ONLY_ORPHAN, 3:OUT_ONLY_ORPHAN
	t['pair_out.w'] = TensorSpec{
		shape: [4, 4]
		data: [
			f32(-600.0), -600.0, 10.0, 10.0,
			600.0, 600.0, -20.0, -20.0,
			-600.0, 600.0, 10.0, -20.0,
			600.0, -600.0, -20.0, 10.0,
		]
	}
	t['pair_out.b'] = TensorSpec{
		shape: [4]
		data: [f32(1.0), -3.0, -1.0, -1.0]
	}

	// SwiGLU Trio-Coupling layers (v2):
	// Bilinear gate*up elementwise encoder:
	// trio_align_enc1 (2, 1) + b (2) + ReLU -> [ReLU(+g*u), ReLU(-g*u)]
	t['trio_align_enc1.w'] = TensorSpec{
		shape: [2, 1]
		data: [f32(1.0), -1.0]
	}
	t['trio_align_enc1.b'] = TensorSpec{
		shape: [2]
		data: [f32(0.0), 0.0]
	}
	// trio_align_enc2 (2, 2) + b (2) -> ch0 = signed (g*u), ch1 = |g*u|
	t['trio_align_enc2.w'] = TensorSpec{
		shape: [2, 2]
		data: [
			f32(1.0), -1.0,
			1.0, 1.0,
		]
	}
	t['trio_align_enc2.b'] = TensorSpec{
		shape: [2]
		data: [f32(0.0), 0.0]
	}

	// Trio hidden layer: input is concat(unit_h_gate [6], unit_h_up [6], unit_h_down [6], align_pool [2]) = 20-D
	// indices: gate 0..5, up 6..11, down 12..17, align 18(signed), 19(abs)
	// 0: gate_dead = gate[0]
	// 1: up_dead   = up[0]
	// 2: down_dead = down[0]
	// 3: pos_align = ReLU(a_signed - 0.15*a_abs - 0.0002)
	// 4: neg_align = ReLU(-a_signed - 0.15*a_abs - 0.0002)
	// 5: all_act   = ReLU(gate[1] + up[1] + down[1])
	t['trio_h.w'] = TensorSpec{
		shape: [6, 20]
		data: [
			f32(1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.15,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -0.15,
			0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		]
	}
	t['trio_h.b'] = TensorSpec{
		shape: [6]
		data: [f32(0.0), 0.0, 0.0, -0.0002, -0.0002, 0.0]
	}

	// trio_out (5, 6) + b (5)
	// Classes: 0:TRIO_ALIGNED, 1:TRIO_OPPOSED, 2:TRIO_ORTHOGONAL, 3:TRIO_DEAD, 4:TRIO_ORPHAN
	t['trio_out.w'] = TensorSpec{
		shape: [5, 6]
		data: [
			f32(-4000.0), -4000.0, -4000.0, 2000.0, -2000.0, 10.0,
			-4000.0, -4000.0, -4000.0, -2000.0, 2000.0, 10.0,
			-4000.0, -4000.0, -4000.0, -2000.0, -2000.0, 10.0,
			600.0, 600.0, 600.0, 0.0, 0.0, -20.0,
			300.0, 300.0, 300.0, 0.0, 0.0, 0.0,
		]
	}
	t['trio_out.b'] = TensorSpec{
		shape: [5]
		data: [f32(0.2), 0.2, 0.5, -4.5, -1.0]
	}

	// Attention Head-Block layers (v3):
	// Input per Q-head: concat(hq[6], hk[6], hv[6], ho[6], qk_align[2], vo_align[2]) = 28-D
	// indices: hq 0..5, hk 6..11, hv 12..17, ho 18..23, qk 24(signed) 25(abs), vo 26(signed) 27(abs)
	// attn_h (8, 28) + b (8) + ReLU:
	// 0: q_dead  = hq[0]
	// 1: k_dead  = hk[0]
	// 2: v_dead  = hv[0]
	// 3: o_dead  = ho[0]
	// 4: vo_pos  = ReLU(vo_signed - 0.15*vo_abs - 0.0002)
	// 5: vo_neg  = ReLU(-vo_signed - 0.15*vo_abs - 0.0002)
	// 6: qk_pos  = ReLU(qk_signed - 0.15*qk_abs - 0.0002)
	// 7: all_act = ReLU(hq[1] + hk[1] + hv[1] + ho[1])
	mut attn_h_w := []f32{len: 8 * 28}
	attn_h_w[0 * 28 + 0] = 1.0
	attn_h_w[1 * 28 + 6] = 1.0
	attn_h_w[2 * 28 + 12] = 1.0
	attn_h_w[3 * 28 + 18] = 1.0
	attn_h_w[4 * 28 + 26] = 1.0
	attn_h_w[4 * 28 + 27] = -0.15
	attn_h_w[5 * 28 + 26] = -1.0
	attn_h_w[5 * 28 + 27] = -0.15
	attn_h_w[6 * 28 + 24] = 1.0
	attn_h_w[6 * 28 + 25] = -0.15
	attn_h_w[7 * 28 + 1] = 1.0
	attn_h_w[7 * 28 + 7] = 1.0
	attn_h_w[7 * 28 + 13] = 1.0
	attn_h_w[7 * 28 + 19] = 1.0
	t['attn_h.w'] = TensorSpec{
		shape: [8, 28]
		data: attn_h_w
	}
	t['attn_h.b'] = TensorSpec{
		shape: [8]
		data: [f32(0.0), 0.0, 0.0, 0.0, -0.0002, -0.0002, -0.0002, 0.0]
	}

	// attn_out (6, 8) + b (6)
	// Classes: 0:ATTN_COPY_HEAD, 1:ATTN_SUPPRESS_HEAD, 2:ATTN_MIXER_HEAD,
	//          3:ATTN_QK_SELF_MATCH, 4:ATTN_DEAD_HEAD, 5:ATTN_ORPHAN_HEAD
	t['attn_out.w'] = TensorSpec{
		shape: [6, 8]
		data: [
			f32(-4000.0), -4000.0, -4000.0, -4000.0, 2500.0, -2500.0, -500.0, 10.0,
			-4000.0, -4000.0, -4000.0, -4000.0, -2500.0, 2500.0, -500.0, 10.0,
			-4000.0, -4000.0, -4000.0, -4000.0, -2500.0, -2500.0, -2500.0, 10.0,
			-4000.0, -4000.0, -4000.0, -4000.0, -1000.0, -1000.0, 2500.0, 10.0,
			600.0, 600.0, 600.0, 600.0, 0.0, 0.0, 0.0, -20.0,
			300.0, 300.0, 300.0, 300.0, 0.0, 0.0, 0.0, 0.0,
		]
	}
	t['attn_out.b'] = TensorSpec{
		shape: [6]
		data: [f32(0.2), 0.2, 0.5, 0.2, -6.0, -1.0]
	}

	// Neural subtraction layer for checkpoint diffing (v3):
	// diff_sub (1, 2) = [+1.0, -1.0], b = [0.0]
	t['diff_sub.w'] = TensorSpec{
		shape: [1, 2]
		data: [f32(1.0), -1.0]
	}
	t['diff_sub.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}

	// Whole-Model Residual-Stream Path Propagation layers (v4):
	// path_abs_proj (1, 6) + b (1): selects |w| = h1[0] + h1[1] from enc1 output
	t['path_abs_proj.w'] = TensorSpec{
		shape: [1, 6]
		data: [f32(1.0), 1.0, 0.0, 0.0, 0.0, 0.0]
	}
	t['path_abs_proj.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}
	// path_demand_proj (1, 6) + b (1): projects per-channel u (D_model, 6) -> scalar demand (D_model, 1)
	t['path_demand_proj.w'] = TensorSpec{
		shape: [1, 6]
		data: [f32(1.0), 0.0, 0.0, 0.0, 0.0, 0.0]
	}
	t['path_demand_proj.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}
	// path_write_proj (1, 6) + b (1): projects per-unit u (H, 6) -> scalar write strength (H, 1)
	t['path_write_proj.w'] = TensorSpec{
		shape: [1, 6]
		data: [f32(1.0), 0.0, 0.0, 0.0, 0.0, 0.0]
	}
	t['path_write_proj.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}
	// path_demand_prop (1, 2) + b (1): backward residual recurrence demand_curr = 0.75*demand_next + 0.25*read_here
	t['path_demand_prop.w'] = TensorSpec{
		shape: [1, 2]
		data: [f32(0.75), 0.25]
	}
	t['path_demand_prop.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}
	// path_unit_h (5, 4) + b (5) + ReLU on [u_write_abs, reach, g_u_abs, g_reach]
	// 0: dead_write   = ReLU(0.005 - u_write_abs)
	// 1: dead_reach   = ReLU(0.0001 - reach)
	// 2: bottleneck   = ReLU(reach - 1.35*g_reach - 0.0002)
	// 3: load_bearing = ReLU(reach - 0.50*g_reach - 0.0001)
	// 4: local_loud   = ReLU(u_write_abs - 0.01)
	t['path_unit_h.w'] = TensorSpec{
		shape: [5, 4]
		data: [
			f32(-1.0), 0.0, 0.0, 0.0,
			0.0, -1.0, 0.0, 0.0,
			0.0, 1.0, 0.0, -1.35,
			0.0, 1.0, 0.0, -0.35,
			1.0, 0.0, 0.0, 0.0,
		]
	}
	t['path_unit_h.b'] = TensorSpec{
		shape: [5]
		data: [f32(0.005), 0.0001, -0.0002, -0.0001, -0.01]
	}
	// path_unit_out (4, 5) + b (4)
	// Classes: 0:PATH_BOTTLENECK, 1:PATH_LOAD_BEARING, 2:PATH_LOCAL_BUFFER, 3:PATH_ISOLATED_DEAD
	t['path_unit_out.w'] = TensorSpec{
		shape: [4, 5]
		data: [
			f32(-4000.0), -4000.0, 4000.0, 200.0, 5.0,
			-4000.0, -4000.0, -2000.0, 400.0, 5.0,
			-4000.0, 8000.0, -2000.0, -200.0, 20.0,
			6000.0, 100.0, 0.0, -200.0, -20.0,
		]
	}
	t['path_unit_out.b'] = TensorSpec{
		shape: [4]
		data: [f32(0.0), 0.2, -0.3, -1.0]
	}

	// Unified Neural Diagnostic Fusion layers (v5):
	// Input per hidden unit (13-D):
	//   0..5:   u_local_h [DEAD_SIG, ACTIVE_SIG, DOMINANT_SIG, SPIKE_SIG, BIASED_POS, BIASED_NEG]
	//   6..10:  path_unit_h [dead_write, dead_reach, bottleneck, load_bearing, local_loud]
	//   11..12: coupling_sig [antagonistic_sig, orphan_dead_sig]
	// diag_h (6, 13) + b (6) + ReLU:
	//   0: is_dead       = ReLU(dead_write + orphan_dead_sig - 0.001)
	//   1: is_spike      = ReLU(SPIKE_SIG)
	//   2: is_bottleneck = ReLU(bottleneck)
	//   3: is_antag      = ReLU(antagonistic_sig)
	//   4: is_live_path  = ReLU(load_bearing)
	//   5: is_local_only = ReLU(dead_reach)
	mut diag_h_w := []f32{len: 6 * 13}
	diag_h_w[0 * 13 + 6] = 1.0
	diag_h_w[0 * 13 + 12] = 1.0
	diag_h_w[1 * 13 + 3] = 1.0
	diag_h_w[2 * 13 + 8] = 1.0
	diag_h_w[3 * 13 + 11] = 1.0
	diag_h_w[4 * 13 + 9] = 1.0
	diag_h_w[5 * 13 + 7] = 1.0
	t['diag_h.w'] = TensorSpec{
		shape: [6, 13]
		data: diag_h_w
	}
	t['diag_h.b'] = TensorSpec{
		shape: [6]
		data: [f32(-0.001), 0.0, 0.0, 0.0, 0.0, 0.0]
	}

	// Bilinear conjunction gates on diag_h (6-D: 0:dead, 1:spike, 2:bneck, 3:antag, 4:live, 5:local_only):
	// g0 = hadamard(is_spike, is_live_path)
	// g1 = hadamard(is_spike, is_local_only)
	// g2 = hadamard(is_antag, is_live_path)
	t['diag_gate_a.w'] = TensorSpec{
		shape: [3, 6]
		data: [
			f32(0.0), 1.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
		]
	}
	t['diag_gate_a.b'] = TensorSpec{
		shape: [3]
		data: [f32(0.0), 0.0, 0.0]
	}
	t['diag_gate_b.w'] = TensorSpec{
		shape: [3, 6]
		data: [
			f32(0.0), 0.0, 0.0, 0.0, 1.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
			0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
		]
	}
	t['diag_gate_b.b'] = TensorSpec{
		shape: [3]
		data: [f32(0.0), 0.0, 0.0]
	}

	// diag_out (6, 9) + b (6) on concat(diag_h [6], gates [3])
	// Classes:
	//   0: DIAG_CLEAN
	//   1: DIAG_CRITICAL_SPIKE
	//   2: DIAG_HIGHWAY_BOTTLENECK
	//   3: DIAG_ANTAGONISTIC_PATH
	//   4: DIAG_DEAD_WASTE
	//   5: DIAG_LOCAL_NOISE
	t['diag_out.w'] = TensorSpec{
		shape: [6, 9]
		data: [
			f32(-4000.0), -50.0, -2000.0, -50.0, 100.0, -500.0, -80000.0, -80000.0, -80000.0,
			-4000.0, 100.0, 0.0, 0.0, 0.0, -4000.0, 200000.0, -80000.0, 0.0,
			-4000.0, 0.0, 4000.0, 0.0, 100.0, -4000.0, -80000.0, 0.0, 0.0,
			-4000.0, 0.0, -500.0, 100.0, 0.0, -4000.0, -80000.0, 0.0, 200000.0,
			6000.0, 0.0, 0.0, 0.0, -200.0, 0.0, 0.0, 0.0, 0.0,
			-4000.0, 100.0, -500.0, 0.0, -200.0, 4000.0, -80000.0, 200000.0, 0.0,
		]
	}
	t['diag_out.b'] = TensorSpec{
		shape: [6]
		data: [f32(0.3), -0.5, -0.2, -0.3, -1.0, -0.5]
	}

	// 1-D Norm-Gain Neural Head (v6):
	// norm_enc1 (4, 1) + b (4) + ReLU on raw 1-D norm gain g:
	//   0: suppressed = ReLU(0.05 - g)
	//   1: inverted   = ReLU(-g - 0.01)
	//   2: exploding  = ReLU(g - 4.0)
	//   3: healthy    = ReLU(g - 0.05)
	t['norm_enc1.w'] = TensorSpec{
		shape: [4, 1]
		data: [f32(-1.0), -1.0, 1.0, 1.0]
	}
	t['norm_enc1.b'] = TensorSpec{
		shape: [4]
		data: [f32(0.05), -0.01, -4.0, -0.05]
	}
	// norm_out (4, 4) + b (4)
	// Classes: 0:NORM_HEALTHY, 1:NORM_SUPPRESSED_DEAD, 2:NORM_INVERTED_SIGN, 3:NORM_EXPLODING_GAIN
	t['norm_out.w'] = TensorSpec{
		shape: [4, 4]
		data: [
			f32(-200.0), -400.0, -200.0, 1.0,
			400.0, -200.0, 0.0, -2.0,
			0.0, 800.0, 0.0, 0.0,
			0.0, 0.0, 400.0, 0.0,
		]
	}
	t['norm_out.b'] = TensorSpec{
		shape: [4]
		data: [f32(0.5), -0.5, -0.5, -0.5]
	}

	// Locked-Knowledge & Thinking-Loop Unlock Head (v7):
	// Input per SwiGLU MLP hidden unit (8-D):
	//   0: u_gate_abs, 1: u_up_abs, 2: u_down_abs,
	//   3: pos_align,  4: neg_align, 5: is_live_path,
	//   6: is_dead_or_local, 7: is_spike_or_dom
	// unlock_h (7, 8) + b (7) + ReLU:
	//   0: gate_weak  = ReLU(u_up_abs - 2.0*u_gate_abs - 0.015)
	//   1: gate_opp   = ReLU(neg_align - 0.0005)
	//   2: voice_weak = ReLU(u_up_abs - 2.0*u_down_abs - 0.015)
	//   3: pos_fb     = ReLU(pos_align - 0.0005)
	//   4: live       = ReLU(is_live_path)
	//   5: dead_local = ReLU(is_dead_or_local - 0.00005)
	//   6: loud_spike = ReLU(is_spike_or_dom - 0.001)
	t['unlock_h.w'] = TensorSpec{
		shape: [7, 8]
		data: [
			f32(-2.0), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
			0.0, 1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
		]
	}
	t['unlock_h.b'] = TensorSpec{
		shape: [7]
		data: [f32(-0.015), -0.0001, -0.030, -0.0001, 0.0, -0.00005, -0.0003]
	}
	// Bilinear conjunction gates on unlock_h (7-D):
	//   ug0 = hadamard(gate_weak + gate_opp, live) -> GATE_CHOKED on live path
	//   ug1 = hadamard(voice_weak, live)           -> VOICE_ATTENUATED on live path
	//   ug2 = hadamard(pos_fb, loud_spike)         -> THINK_LOOP_BRAKE (pos feedback + dominant/spike)
	t['unlock_gate_a.w'] = TensorSpec{
		shape: [3, 7]
		data: [
			f32(10.0), 10.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0,
		]
	}
	t['unlock_gate_a.b'] = TensorSpec{
		shape: [3]
		data: [f32(0.0), 0.0, 0.0]
	}
	t['unlock_gate_b.w'] = TensorSpec{
		shape: [3, 7]
		data: [
			f32(0.0), 0.0, 0.0, 0.0, 10.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0,
		]
	}
	t['unlock_gate_b.b'] = TensorSpec{
		shape: [3]
		data: [f32(0.0), 0.0, 0.0]
	}
	// unlock_out (5, 10) + b (5) on concat(unlock_h [7], gates [3])
	// Classes: 0:UNLOCK_NONE, 1:UNLOCK_GATE_CHOKED, 2:UNLOCK_VOICE_ATTENUATED,
	//          3:UNLOCK_THINK_LOOP_BRAKE, 4:UNLOCK_PRUNE_CANDIDATE
	t['unlock_out.w'] = TensorSpec{
		shape: [5, 10]
		data: [
			f32(0.0), 0.0, 0.0, 0.0, 50.0, -4000.0, 0.0, -80000.0, -80000.0, -80000.0,
			0.0, 0.0, 0.0, 0.0, 0.0, -4000.0, 0.0, 200000.0, -40000.0, -40000.0,
			0.0, 0.0, 0.0, 0.0, 0.0, -4000.0, 0.0, -40000.0, 200000.0, -40000.0,
			0.0, 0.0, 0.0, 0.0, 0.0, -4000.0, 0.0, -40000.0, -40000.0, 200000.0,
			0.0, 0.0, 0.0, 0.0, -200.0, 8000.0, 0.0, 0.0, 0.0, 0.0,
		]
	}
	t['unlock_out.b'] = TensorSpec{
		shape: [5]
		data: [f32(0.3), -0.3, -0.3, -0.3, -0.4]
	}

	// Cross-Layer Signed Interference Head (v7):
	// path_signed_proj (1, 6) + b (1): selects channel 1 (signed mean w) from encode_raw_u(W_out)
	t['path_signed_proj.w'] = TensorSpec{
		shape: [1, 6]
		data: [f32(0.0), 1.0, 0.0, 0.0, 0.0, 0.0]
	}
	t['path_signed_proj.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}
	// xinterf_h (2, 2) + b (2) + ReLU on [signed_interf, abs_interf]:
	//   0: constructive = ReLU(signed - 0.15*abs - 1e-6)
	//   1: destructive  = ReLU(-signed - 0.15*abs - 1e-6)
	t['xinterf_h.w'] = TensorSpec{
		shape: [2, 2]
		data: [
			f32(1.0), -0.15,
			-1.0, -0.15,
		]
	}
	t['xinterf_h.b'] = TensorSpec{
		shape: [2]
		data: [f32(-0.000001), -0.000001]
	}
	// xinterf_out (3, 2) + b (3)
	// Classes: 0:XINTERF_ORTHOGONAL_CLEAN, 1:XINTERF_CONSTRUCTIVE_AMPLIFY, 2:XINTERF_DESTRUCTIVE_CANCEL
	t['xinterf_out.w'] = TensorSpec{
		shape: [3, 2]
		data: [
			f32(-50000.0), -50000.0,
			200000.0, -50000.0,
			-50000.0, 200000.0,
		]
	}
	t['xinterf_out.b'] = TensorSpec{
		shape: [3]
		data: [f32(0.5), 0.0, 0.0]
	}

	// Neural Edit Prescription Head (v8):
	// Maps 5-class one-hot unlock state [NONE, GATE_CHOKED, VOICE_ATTEN, LOOP_BRAKE, PRUNE]
	// -> 3 continuous edit coefficients [scale_gate, mix_up_to_gate, scale_down]
	t['rx_out.w'] = TensorSpec{
		shape: [3, 5]
		data: [
			f32(0.0), -0.75, 0.0, 0.0, -1.0,
			0.0, 0.75, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.5, -0.4, -1.0,
		]
	}
	t['rx_out.b'] = TensorSpec{
		shape: [3]
		data: [f32(1.0), 0.0, 1.0]
	}

	// 3-factor full-path SwiGLU reach scale (v10): maps RMS-normalized (0.05) full_reach -> canonical 0.002 RMS
	t['full_reach_scale.w'] = TensorSpec{
		shape: [1, 1]
		data: [f32(0.04)]
	}
	t['full_reach_scale.b'] = TensorSpec{
		shape: [1]
		data: [f32(0.0)]
	}

	// Trio coupling extractor (2, 6) + b (2): maps trio_h (H, 6) -> [neg_align, gate_dead + up_dead]
	t['trio_cpl_proj.w'] = TensorSpec{
		shape: [2, 6]
		data: [
			f32(0.0), 0.0, 0.0, 0.0, 1.0, 0.0,
			1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
		]
	}
	t['trio_cpl_proj.b'] = TensorSpec{
		shape: [2]
		data: [f32(0.0), 0.0]
	}

	write_safetensors(out_path, t)!
}
