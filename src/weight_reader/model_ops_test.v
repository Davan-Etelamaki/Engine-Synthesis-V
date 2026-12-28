// Scope: Behavioral unit tests for weight_reader model loading, demand/write helpers, and SwiGLU patching.
// Targets: load_weight_reader_model, compute_read_demand, propagate_demand, compute_signed_write,
//          extract_trio_coupling_sig, apply_mlp_prescription, eval_swiglu_readout, eval_swiglu_readout_patched.
// Invariants: exact manual SwiGLU math, patch equivalence, immutability, RMSNorm scale invariance, and sign sensitivity.
module weight_reader

import math
import os

fn load_model_err(path string) string {
	load_weight_reader_model(path) or { return err.msg() }
	return ''
}

fn make_balanced_matrix(rows int, cols int, seed int) Tensor2D {
	mut data := []f32{len: rows * cols}
	for i in 0 .. data.len {
		data[i] = f32(((i * 37 + seed * 13) % 19) - 9) * f32(0.01)
	}
	return Tensor2D{
		rows: rows
		cols: cols
		data: data
	}
}

fn make_negated_matrix(t Tensor2D) Tensor2D {
	mut data := []f32{len: t.data.len}
	for i, v in t.data {
		data[i] = -v
	}
	return Tensor2D{
		rows: t.rows
		cols: t.cols
		data: data
	}
}

fn with_authored_model(tag string) (string, WeightReaderModel) {
	path := os.join_path(os.temp_dir(), 'es_wr_model_${tag}_${os.getpid()}.safetensors')
	author_weight_reader_v1(path) or { panic(err) }
	m := load_weight_reader_model(path) or { panic(err) }
	return path, m
}

fn test_load_weight_reader_model_shapes_and_missing_error() {
	path, m := with_authored_model('load')
	defer {
		os.rm(path) or {}
	}
	assert m.enc1_w.rows == 6 && m.enc1_w.cols == 1 && m.enc1_b.len == 6
	assert m.unit_out_w.rows == 5 && m.unit_out_w.cols == 6
	assert m.diag_out_w.rows == 6 && m.diag_out_w.cols == 9
	assert m.unlock_out_w.rows == 5 && m.unlock_out_w.cols == 10
	assert m.rx_out_w.rows == 3 && m.rx_out_w.cols == 5
	assert m.trio_cpl_proj_w.rows == 2 && m.trio_cpl_proj_w.cols == 6
	assert m.xinterf_out_w.rows == 3 && m.xinterf_out_w.cols == 2

	missing := os.join_path(os.temp_dir(), 'es_wr_missing_${os.getpid()}.safetensors')
	assert load_model_err(missing).len > 0
}

fn test_demand_signed_write_and_coupling_sig_invariants() {
	path, m := with_authored_model('ops')
	defer {
		os.rm(path) or {}
	}

	w_rect := make_balanced_matrix(12, 8, 1)
	w_scaled := Tensor2D{
		rows: w_rect.rows
		cols: w_rect.cols
		data: w_rect.data.map(it * f32(7.0))
	}

	// compute_read_demand maps (D_out, D_model) -> (D_model, 1) and is scale-invariant via RMSNorm
	dem := compute_read_demand(&m, w_rect)
	dem_scaled := compute_read_demand(&m, w_scaled)
	assert dem.rows == 8 && dem.cols == 1
	assert l2_diff_rms(dem, dem_scaled) < f32(1e-5)

	dem_zero := compute_read_demand(&m, Tensor2D{rows: 12, cols: 8, data: []f32{len: 96}})
	assert dem_zero.rows == 8 && dem_zero.cols == 1
	for v in dem_zero.data {
		assert v == f32(0.0)
	}

	// propagate_demand matches authored backward recurrence: 0.75 * next + 0.25 * here
	here := Tensor2D{rows: 8, cols: 1, data: [f32(0.1), 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}
	prop := propagate_demand(&m, dem, here)
	expected_prop := linear(concat_cols(dem, here), m.path_demand_prop_w, m.path_demand_prop_b)
	assert prop.rows == 8 && prop.cols == 1
	assert l2_diff_rms(prop, expected_prop) == f32(0.0)
	for i in 0 .. 8 {
		assert math.abs(prop.data[i] - (f32(0.75) * dem.data[i] + f32(0.25) * here.data[i])) < f32(1e-6)
	}

	// compute_signed_write: zero stays zero, positive vs negative flips sign
	w_pos := Tensor2D{rows: 6, cols: 4, data: []f32{len: 24, init: f32(0.2)}}
	w_neg := make_negated_matrix(w_pos)
	w_zero := Tensor2D{rows: 6, cols: 4, data: []f32{len: 24}}
	sw_pos := compute_signed_write(&m, w_pos)
	sw_neg := compute_signed_write(&m, w_neg)
	sw_zero := compute_signed_write(&m, w_zero)
	assert sw_pos.rows == 6 && sw_pos.cols == 1
	for i in 0 .. 6 {
		assert sw_zero.data[i] == f32(0.0)
		assert sw_pos.data[i] > f32(0.0)
		assert math.abs(sw_pos.data[i] + sw_neg.data[i]) < f32(1e-6)
	}

	// extract_trio_coupling_sig: rectangular (h=12, d=8), dead gate/up triggers orphan_dead_sig > 0
	w_g := make_balanced_matrix(12, 8, 2)
	w_u := make_balanced_matrix(12, 8, 2)
	w_d := make_balanced_matrix(8, 12, 3)
	cpl_live := extract_trio_coupling_sig(&m, w_g, w_u, w_d) or { panic(err) }
	assert cpl_live.rows == 12 && cpl_live.cols == 2
	for v in cpl_live.data {
		assert !math.is_nan(v) && !math.is_inf(v, 0)
	}

	w_dead := Tensor2D{rows: 12, cols: 8, data: []f32{len: 96}}
	cpl_dead := extract_trio_coupling_sig(&m, w_dead, w_dead, w_d) or { panic(err) }
	assert cpl_dead.rows == 12 && cpl_dead.cols == 2
	assert cpl_dead.data[1] > cpl_live.data[1]

	cpl_opp := extract_trio_coupling_sig(&m, w_g, make_negated_matrix(w_g), w_d) or { panic(err) }
	assert cpl_opp.rows == 12 && cpl_opp.cols == 2
	assert cpl_opp.data[0] >= cpl_live.data[0]
}

fn test_apply_mlp_prescription_mask_and_values() {
	w_g := Tensor2D{rows: 2, cols: 2, data: [f32(1.0), 2.0, 3.0, 4.0]}
	w_u := Tensor2D{rows: 2, cols: 2, data: [f32(10.0), 20.0, 30.0, 40.0]}
	w_d := Tensor2D{rows: 2, cols: 2, data: [f32(5.0), 6.0, 7.0, 8.0]}
	orig_g := w_g.data.clone()
	orig_u := w_u.data.clone()
	orig_d := w_d.data.clone()

	rx := Tensor2D{
		rows: 2
		cols: 3
		data: [
			f32(0.5), 0.25, 2.0,
			f32(1.0), 0.0, 1.0,
		]
	}
	// Apply only to unit 0; unit 1 must stay untouched
	ng, nu, nd := apply_mlp_prescription(w_g, w_u, w_d, rx, [0])
	assert w_g.data == orig_g && w_u.data == orig_u && w_d.data == orig_d
	assert nu.data == orig_u
	assert math.abs(ng.data[0] - (0.5 * 1.0 + 0.25 * 10.0)) < f32(1e-6)
	assert math.abs(ng.data[1] - (0.5 * 2.0 + 0.25 * 20.0)) < f32(1e-6)
	assert ng.data[2] == 3.0 && ng.data[3] == 4.0
	assert nd.data[0] == 10.0 && nd.data[2] == 14.0
	assert nd.data[1] == 6.0 && nd.data[3] == 8.0

	// Empty mask applies to all units
	rx_all := Tensor2D{
		rows: 2
		cols: 3
		data: [
			f32(2.0), 0.0, 0.5,
			f32(0.0), 1.0, 3.0,
		]
	}
	ng2, _, nd2 := apply_mlp_prescription(w_g, w_u, w_d, rx_all, []int{})
	// h=0: 2*w_g[0] + 0*w_u[0] = [2, 4]; h=1: 0*w_g[1] + 1*w_u[1] = [30, 40]
	assert ng2.data == [f32(2.0), 4.0, 30.0, 40.0]
	assert nd2.data == [f32(2.5), 18.0, 3.5, 24.0]
}

fn test_eval_swiglu_readout_and_patched_equivalence() {
	x := Tensor2D{rows: 1, cols: 2, data: [f32(1.0), -0.5]}
	w_g := Tensor2D{rows: 2, cols: 2, data: [f32(2.0), 0.0, 0.0, 2.0]}
	w_u := Tensor2D{rows: 2, cols: 2, data: [f32(1.0), 1.0, -1.0, 2.0]}
	w_d := Tensor2D{rows: 2, cols: 2, data: [f32(1.0), -1.0, 0.5, 1.5]}
	w_r := Tensor2D{rows: 2, cols: 2, data: [f32(1.0), 0.0, 0.0, 1.0]}

	// Manual: g = [2, -1], u = [0.5, -2], h = [silu(2)*0.5, silu(-1)*(-2)]
	s2 := f32(2.0 / (1.0 + math.exp(-2.0)))
	sn1 := f32(-1.0 / (1.0 + math.exp(1.0)))
	h0 := s2 * f32(0.5)
	h1 := sn1 * f32(-2.0)
	exp0 := h0 - h1
	exp1 := f32(0.5) * h0 + f32(1.5) * h1

	base := eval_swiglu_readout(x, w_g, w_u, w_d, w_r)
	assert base.rows == 1 && base.cols == 2
	assert math.abs(base.data[0] - exp0) < f32(1e-5)
	assert math.abs(base.data[1] - exp1) < f32(1e-5)

	// Identity patch + out-of-range unit index must match base exactly
	id_patched := eval_swiglu_readout_patched(x, w_g, w_u, w_d, w_r, [
		UnitEdit{layer: 0, unit: 0, scale_gate: 1.0, mix_up_to_gate: 0.0, scale_down: 1.0},
		UnitEdit{layer: 0, unit: 99, scale_gate: 0.0, mix_up_to_gate: 5.0, scale_down: 0.0},
		UnitEdit{layer: 0, unit: -1, scale_gate: 0.0, mix_up_to_gate: 5.0, scale_down: 0.0},
	])
	assert l2_diff_rms(base, id_patched) < f32(1e-6)

	// Non-identity patch must match explicit apply_mlp_prescription + eval_swiglu_readout
	edit := UnitEdit{layer: 0, unit: 0, scale_gate: 0.25, mix_up_to_gate: 0.75, scale_down: 1.5}
	patched := eval_swiglu_readout_patched(x, w_g, w_u, w_d, w_r, [edit])
	rx := Tensor2D{
		rows: 2
		cols: 3
		data: [
			edit.scale_gate, edit.mix_up_to_gate, edit.scale_down,
			f32(1.0), 0.0, 1.0,
		]
	}
	pg, pu, pd := apply_mlp_prescription(w_g, w_u, w_d, rx, [0])
	applied := eval_swiglu_readout(x, pg, pu, pd, w_r)
	assert l2_diff_rms(patched, applied) < f32(1e-5)
	assert l2_diff_rms(base, patched) > f32(1e-3)
}

fn test_forward_attn_rejects_zero_rows_without_div_zero() {
	path, m := with_authored_model('attn_zero')
	defer {
		os.rm(path) or {}
	}
	w_q := make_balanced_matrix(8, 8, 1)
	w_o := make_balanced_matrix(8, 8, 2)
	w_k_empty := Tensor2D{rows: 0, cols: 8, data: []f32{}}
	w_v_empty := Tensor2D{rows: 0, cols: 8, data: []f32{}}
	mut err_k := ''
	_ = forward_attn(&m, w_q, w_k_empty, w_v_empty, w_o, 4) or {
		err_k = err.msg()
		AttnReadResult{}
	}
	assert err_k.contains('empty weight matrix')

	w_q_empty := Tensor2D{rows: 0, cols: 8, data: []f32{}}
	w_o_empty := Tensor2D{rows: 8, cols: 0, data: []f32{}}
	w_k := make_balanced_matrix(8, 8, 3)
	mut err_q := ''
	_ = forward_attn(&m, w_q_empty, w_k, w_k, w_o_empty, 4) or {
		err_q = err.msg()
		AttnReadResult{}
	}
	assert err_q.contains('empty weight matrix')
}
