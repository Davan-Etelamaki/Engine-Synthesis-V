module adapters

// Scope: runtime activation capture lifecycle, Fisher-LDA abliteration math,
// dual-direction Gram-Schmidt orthogonalization, weight bake orthogonalization,
// and safetensors bake roundtrip/dimension fail-closed errors.
// Targets: activation_capture_count, begin_activation_capture, end_activation_capture,
// reset_activation_capture, observe_hidden, calibrate_direction,
// bake_weight_rows_orthogonalize, bake_safetensors_tensor.
// Invariants: analytic oracles (Fisher-LDA, Gram-Schmidt, W - s(Wu)u^T),
// invalid/NaN secondary directions leave x unchanged, atomic safetensors output.

import cuda
import loader.manifest
import loader.runtime
import math
import os

struct AblTensorSpec {
	name  string
	dtype string
	shape []int
	data  []u8
}

fn abl_f32_bytes(v f32) []u8 {
	bits := math.f32_bits(v)
	return [u8(bits & 0xff), u8((bits >> 8) & 0xff), u8((bits >> 16) & 0xff), u8((bits >> 24) & 0xff)]
}

fn abl_f16_bytes(v f32) []u8 {
	b := f32_to_f16_bits(v)
	return [u8(b & 0xff), u8((b >> 8) & 0xff)]
}

fn abl_bf16_bytes(v f32) []u8 {
	bits := math.f32_bits(v)
	return [u8((bits >> 16) & 0xff), u8((bits >> 24) & 0xff)]
}

fn abl_read_u16_le(buf []u8, off int) u16 {
	return u16(buf[off]) | (u16(buf[off + 1]) << 8)
}

fn abl_read_u32_le(buf []u8, off int) u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) |
		(u32(buf[off + 3]) << 24)
}

fn abl_write_safetensors(path string, tensors []AblTensorSpec) ! {
	mut parts := []string{}
	mut offset := u64(0)
	for t in tensors {
		mut dims := []string{}
		for d in t.shape {
			dims << d.str()
		}
		end := offset + u64(t.data.len)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${dims.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr := '{${parts.join(',')}}'
	hb := hdr.bytes()
	mut out := []u8{len: 8 + hb.len + int(offset), init: u8(0)}
	hlen := u64(hb.len)
	for i in 0 .. 8 {
		out[i] = u8((hlen >> u64(i * 8)) & 0xff)
	}
	for i in 0 .. hb.len {
		out[8 + i] = hb[i]
	}
	mut pos := 8 + hb.len
	for t in tensors {
		for b in t.data {
			out[pos] = b
			pos++
		}
	}
	os.write_file_array(path, out)!
}

fn abl_write_config(dir string) ! {
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":128,"intermediate_size":32,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":128,"eos_token_id":1,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(dir, 'config.json'), cfg)!
	os.write_file(os.join_path(dir, 'tokenizer.json'), '{}')!
}

fn abl_make_fixture(tag string) !string {
	dir := os.join_path(os.temp_dir(), 'es_abl_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir)!
	abl_write_config(dir)!
	// Three 2-D tensors of different dtypes plus a 1-D and a 3-D tensor for dim errors.
	mut f32_data := []u8{}
	// 3 rows x 4 cols: row r, col c -> (r+1) + (c+1)*0.5
	for r in 0 .. 3 {
		for c in 0 .. 4 {
			f32_data << abl_f32_bytes(f32(f64(r + 1) + f64(c + 1) * 0.5))
		}
	}
	mut f16_data := []u8{}
	// 2 rows x 4 cols of exactly representable f16 values.
	for r in 0 .. 2 {
		for c in 0 .. 4 {
			f16_data << abl_f16_bytes(f32((r + 1) * (c + 1)))
		}
	}
	mut bf16_data := []u8{}
	// 2 rows x 4 cols of exactly representable bf16 values.
	for r in 0 .. 2 {
		for c in 0 .. 4 {
			bf16_data << abl_bf16_bytes(f32(f64(r + 1) * 1.0 + f64(c) * 0.25))
		}
	}
	mut one_d := []u8{}
	for i in 0 .. 4 {
		one_d << abl_f32_bytes(f32(i + 1))
	}
	mut three_d := []u8{}
	for i in 0 .. 8 {
		three_d << abl_f32_bytes(f32(i + 1))
	}
	mut i8_data := []u8{}
	for i in 0 .. 8 {
		i8_data << u8(i + 1)
	}
	abl_write_safetensors(os.join_path(dir, 'model.safetensors'), [
		AblTensorSpec{ name: 'w_f32', dtype: 'F32', shape: [3, 4], data: f32_data },
		AblTensorSpec{ name: 'w_f16', dtype: 'F16', shape: [2, 4], data: f16_data },
		AblTensorSpec{ name: 'w_bf16', dtype: 'BF16', shape: [2, 4], data: bf16_data },
		AblTensorSpec{ name: 'vec_1d', dtype: 'F32', shape: [4], data: one_d },
		AblTensorSpec{ name: 'cube_3d', dtype: 'F32', shape: [2, 2, 2], data: three_d },
		AblTensorSpec{ name: 'w_i8', dtype: 'I8', shape: [2, 4], data: i8_data },
	])!
	return dir
}

fn abl_make_out_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_abl_out_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn abl_close(a f32, b f64, tol f64) bool {
	return math.abs(f64(a) - b) <= tol
}

fn test_abliteration_fisher_lda_analytic_oracle() {
	pos := [
		[f32(2.0), 1.0, 0.0, 0.0],
		[f32(4.0), 3.0, 0.0, 0.0],
	]
	neg := [
		[f32(0.0), 0.0, 1.0, 0.0],
		[f32(0.0), 2.0, 3.0, 0.0],
	]
	// Independent oracle: mu_p=[3,2,0,0], mu_n=[0,1,2,0], var_p=[1,1,0,0],
	// var_n=[0,1,1,0], reg=0.5 -> raw=[2, 0.4, -1.3333333, 0],
	// ||raw|| = sqrt(4 + 0.16 + 1.7777778) = 2.4367551.
	w := compute_fisher_lda_direction(pos, neg, f32(0.5)) or { panic(err) }
	assert w.len == 4
	raw := [f64(2.0), 0.4, -4.0 / 3.0, 0.0]
	norm := math.sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])
	for d in 0 .. 4 {
		assert abl_close(w[d], raw[d] / norm, 2e-4)
	}
	mut norm_w := 0.0
	for v in w {
		norm_w += f64(v) * f64(v)
	}
	assert math.abs(math.sqrt(norm_w) - 1.0) <= 1e-5

	// reg_eps <= 0 falls back to 1e-4.
	w_default := compute_fisher_lda_direction(pos, neg, f32(-3.0)) or { panic(err) }
	w_eps := compute_fisher_lda_direction(pos, neg, f32(1e-4)) or { panic(err) }
	for d in 0 .. 4 {
		assert abl_close(w_default[d], f64(w_eps[d]), 1e-5)
	}

	// Fail-closed negatives.
	if _ := compute_fisher_lda_direction([][]f32{}, neg, f32(1e-3)) {
		assert false, 'empty positive set must fail'
	}
	if _ := compute_fisher_lda_direction(pos, [][]f32{}, f32(1e-3)) {
		assert false, 'empty negative set must fail'
	}
	if _ := compute_fisher_lda_direction([[]f32{}], neg, f32(1e-3)) {
		assert false, 'zero hidden_dim must fail'
	}
	if _ := compute_fisher_lda_direction([[f32(1.0), 0.0]], neg, f32(1e-3)) {
		assert false, 'positive row dim mismatch must fail'
	}
	if _ := compute_fisher_lda_direction(pos, [[f32(0.0), 0.0, 0.0, 0.0, 0.0]], f32(1e-3)) {
		assert false, 'negative row dim mismatch must fail'
	}
	same := [[f32(1.0), 2.0], [f32(1.0), 2.0]]
	if _ := compute_fisher_lda_direction(same, same, f32(1e-3)) {
		assert false, 'identical class means must fail on zero direction norm'
	}
	if _ := compute_fisher_lda_direction([[f32(math.nan())], [f32(math.nan())]], [
		[f32(0.0)],
		[f32(0.0)],
	], f32(1e-3)) {
		assert false, 'NaN activation must fail'
	}
}

fn test_abliteration_calibrate_direction_lifecycle_and_apply() {
	mut s := SteeringRuntime{}
	// No captures yet.
	if _ := s.calibrate_direction(2, f32(1e-3), 1.0, 0.0) {
		assert false, 'calibrate without captures must fail'
	}
	s.capture.pos_acts = [
		[f32(2.0), 1.0, 0.0, 0.0],
		[f32(4.0), 3.0, 0.0, 0.0],
	]
	s.capture.neg_acts = [
		[f32(0.0), 0.0, 1.0, 0.0],
		[f32(0.0), 2.0, 3.0, 0.0],
	]
	if _ := s.calibrate_direction(-1, f32(1e-3), 1.0, 0.0) {
		assert false, 'negative layer_idx must fail'
	}
	ab := s.calibrate_direction(2, f32(0.5), 1.0, 0.0) or { panic(err) }
	assert ab.layer_idx == 2
	assert ab.alpha_primary == 1.0
	assert ab.alpha_secondary == 0.0
	assert ab.secondary_dir.len == 0
	assert s.enabled == true
	assert s.abliteration.len == 1
	assert s.abliteration[0].primary_dir.len == 4
	// Expected primary from the Fisher-LDA oracle above.
	norm := math.sqrt((3.0 / 1.5) * (3.0 / 1.5) + (1.0 / 2.5) * (1.0 / 2.5) +
		(-2.0 / 1.5) * (-2.0 / 1.5))
	expected := [3.0 / 1.5 / norm, 1.0 / 2.5 / norm, -2.0 / 1.5 / norm, 0.0]
	for d in 0 .. 4 {
		assert abl_close(ab.primary_dir[d], expected[d], 2e-4)
	}

	// Second calibration on the same layer replaces the entry; a new layer appends.
	ab2 := s.calibrate_direction(2, f32(0.5), 0.5, 0.0) or { panic(err) }
	assert ab2.alpha_primary == 0.5
	assert s.abliteration.len == 1
	assert s.abliteration[0].alpha_primary == 0.5
	ab3 := s.calibrate_direction(5, f32(0.5), 1.0, 0.25) or { panic(err) }
	assert s.abliteration.len == 2
	assert ab3.layer_idx == 5
	assert ab3.alpha_secondary == 0.25
	assert ab3.secondary_dir.len == 4
	// Secondary oracle = normalize(mean of all four captured rows).
	total := [
		f64(2.0) + 4.0 + 0.0 + 0.0,
		1.0 + 3.0 + 0.0 + 2.0,
		0.0 + 0.0 + 1.0 + 3.0,
		0.0,
	]
	total_norm := math.sqrt(total[0] * total[0] + total[1] * total[1] + total[2] * total[2])
	for d in 0 .. 4 {
		assert abl_close(ab3.secondary_dir[d], total[d] / total_norm, 2e-4)
	}
	// Captured mean exactly cancels while class means differ -> secondary error.
	mut s2 := SteeringRuntime{}
	s2.capture.pos_acts = [[f32(3.0), 0.0], [f32(-1.0), 0.0]]
	s2.capture.neg_acts = [[f32(-3.0), 0.0], [f32(1.0), 0.0]]
	if _ := s2.calibrate_direction(0, f32(1e-3), 1.0, 0.5) {
		assert false, 'zero captured mean with secondary requested must fail'
	}
	assert s2.abliteration.len == 0

	// apply_layer routes captured directions by layer and counts ops.
	mut x := [f32(1.0), 2.0, 3.0, 4.0]
	applied := s.apply_layer(2, mut x) or { panic(err) }
	assert applied == 1
	assert s.applied_ops == 1
	// x' is orthogonal to the installed primary direction u (alpha 0.5 leaves a component).
	mut proj := 0.0
	for d in 0 .. 4 {
		proj += f64(x[d]) * f64(expected[d])
	}
	assert math.abs(proj - 0.5 * (1.0 * expected[0] + 2.0 * expected[1] + 3.0 * expected[2])) <= 1e-3
	mut x_other := [f32(1.0), 2.0, 3.0, 4.0]
	before := x_other.clone()
	assert (s.apply_layer(9, mut x_other) or { panic(err) }) == 0
	assert x_other == before
	s.enabled = false
	assert (s.apply_layer(2, mut x_other) or { panic(err) }) == 0
	assert s.applied_ops == 1
}

fn test_abliteration_dual_orthogonalization_oracle_and_transaction() {
	// Independent oracle: Gram-Schmidt u2_perp = u2 - (u2.u1)u1, then
	// x' = x - a1(x.u1)u1 - a2(x.u2p)u2p.
	u1_raw := [f64(1.0), 1.0, 0.0, 0.0, 0.0]
	u2_raw := [f64(1.0), 0.0, 2.0, 0.0, 0.0]
	u1_n := math.sqrt(2.0)
	u1 := [u1_raw[0] / u1_n, u1_raw[1] / u1_n, 0.0, 0.0, 0.0]
	u2_n := math.sqrt(5.0)
	u2 := [u2_raw[0] / u2_n, 0.0, u2_raw[2] / u2_n, 0.0, 0.0]
	ov := u2[0] * u1[0] + u2[1] * u1[1]
	u2p := [u2[0] - ov * u1[0], u2[1] - ov * u1[1], u2[2], 0.0, 0.0]
	u2p_n := math.sqrt(u2p[0] * u2p[0] + u2p[1] * u2p[1] + u2p[2] * u2p[2])
	u2u := [u2p[0] / u2p_n, u2p[1] / u2p_n, u2p[2] / u2p_n, 0.0, 0.0]
	x0 := [f64(1.0), 2.0, 3.0, 4.0, 5.0]
	a1 := 1.0
	a2 := 1.0
	mut d1 := 0.0
	mut d2 := 0.0
	for i in 0 .. 5 {
		d1 += x0[i] * u1[i]
		d2 += x0[i] * u2u[i]
	}
	mut expected := []f64{len: 5}
	for i in 0 .. 5 {
		expected[i] = x0[i] - a1 * d1 * u1[i] - a2 * d2 * u2u[i]
	}
	dir := AbliterationDirection{
		layer_idx:       0
		primary_dir:     [f32(1.0), 1.0, 0.0, 0.0, 0.0]
		secondary_dir:   [f32(1.0), 0.0, 2.0, 0.0, 0.0]
		alpha_primary:   1.0
		alpha_secondary: 1.0
	}
	mut x := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	apply_dual_abliteration(mut x, dir) or { panic(err) }
	for i in 0 .. 5 {
		assert abl_close(x[i], expected[i], 2e-5)
	}
	// Result is orthogonal to both directions and does not increase norm.
	mut dot1 := 0.0
	mut dot2 := 0.0
	mut norm2 := 0.0
	mut orig2 := 0.0
	for i in 0 .. 5 {
		dot1 += f64(x[i]) * u1[i]
		dot2 += f64(x[i]) * u2u[i]
		norm2 += f64(x[i]) * f64(x[i])
		orig2 += x0[i] * x0[i]
	}
	assert math.abs(dot1) <= 1e-5
	assert math.abs(dot2) <= 1e-5
	assert norm2 <= orig2 + 1e-6

	// Partial strengths oracle.
	dir_part := AbliterationDirection{
		layer_idx:       dir.layer_idx
		primary_dir:     dir.primary_dir
		secondary_dir:   dir.secondary_dir
		alpha_primary:   0.5
		alpha_secondary: 0.75
	}
	mut x_part := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	apply_dual_abliteration(mut x_part, dir_part) or { panic(err) }
	for i in 0 .. 5 {
		exp_v := x0[i] - 0.5 * d1 * u1[i] - 0.75 * d2 * u2u[i]
		assert abl_close(x_part[i], exp_v, 2e-5)
	}

	// Collinear secondary direction is skipped after orthogonalization (no error, primary only).
	mut dir_collinear := AbliterationDirection{
		layer_idx:       0
		primary_dir:     [f32(1.0), 1.0, 0.0, 0.0, 0.0]
		secondary_dir:   [f32(2.0), 2.0, 0.0, 0.0, 0.0]
		alpha_primary:   1.0
		alpha_secondary: 1.0
	}
	mut x_col := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	apply_dual_abliteration(mut x_col, dir_collinear) or { panic(err) }
	for i in 0 .. 5 {
		assert abl_close(x_col[i], x0[i] - d1 * u1[i], 2e-5)
	}

	// alpha_secondary == 0 leaves secondary untouched even if it is non-finite? The
	// dim is still validated, but a finite unused secondary has no effect.
	dir_zero := AbliterationDirection{
		layer_idx:       dir.layer_idx
		primary_dir:     dir.primary_dir
		secondary_dir:   dir.secondary_dir
		alpha_primary:   dir.alpha_primary
		alpha_secondary: 0.0
	}
	mut x_zero := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	apply_dual_abliteration(mut x_zero, dir_zero) or { panic(err) }
	for i in 0 .. 5 {
		assert abl_close(x_zero[i], x0[i] - d1 * u1[i], 2e-5)
	}

	// Transactional fail-closed validation: invalid secondary leaves x byte-identical.
	mut bad_dim := AbliterationDirection{
		layer_idx:       0
		primary_dir:     [f32(1.0), 1.0, 0.0, 0.0, 0.0]
		secondary_dir:   [f32(1.0), 0.0, 2.0]
		alpha_primary:   1.0
		alpha_secondary: 1.0
	}
	mut x_bad := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	before := x_bad.clone()
	if _ := apply_dual_abliteration(mut x_bad, bad_dim) {
		assert false, 'secondary dim mismatch must fail'
	}
	assert x_bad == before
	bad_nan := AbliterationDirection{
		layer_idx:       0
		primary_dir:     [f32(1.0), 1.0, 0.0, 0.0, 0.0]
		secondary_dir:   [f32(1.0), math.nan(), 2.0, 0.0, 0.0]
		alpha_primary:   1.0
		alpha_secondary: 1.0
	}
	mut x_nan := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	if _ := apply_dual_abliteration(mut x_nan, bad_nan) {
		assert false, 'non-finite secondary direction must fail'
	}
	assert x_nan == before
	bad_alpha := AbliterationDirection{
		layer_idx:       0
		primary_dir:     [f32(1.0), 1.0, 0.0, 0.0, 0.0]
		secondary_dir:   [f32(1.0), 0.0, 2.0, 0.0, 0.0]
		alpha_primary:   1.0
		alpha_secondary: math.nan()
	}
	mut x_alpha := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	if _ := apply_dual_abliteration(mut x_alpha, bad_alpha) {
		assert false, 'non-finite alpha must fail'
	}
	assert x_alpha == before
	mut x_short := []f32{}
	if _ := apply_dual_abliteration(mut x_short, dir) {
		assert false, 'empty x must fail'
	}
	mut bad_primary := AbliterationDirection{
		layer_idx:     0
		primary_dir:   [f32(0.0), 0.0, 0.0, 0.0, 0.0]
		alpha_primary: 1.0
	}
	mut x_zero_dir := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	if _ := apply_dual_abliteration(mut x_zero_dir, bad_primary) {
		assert false, 'zero primary direction must fail'
	}
	assert x_zero_dir == before
}

fn test_abliteration_control_vector_oracle() {
	// scale * cvec addition without norm preservation.
	mut x1 := [f32(3.0), 4.0, 0.0]
	apply_control_vector(mut x1, ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(0.0), 2.0, -1.0]
		scale:         0.5
		norm_preserve: false
	}) or { panic(err) }
	assert abl_close(x1[0], 3.0, 1e-6)
	assert abl_close(x1[1], 5.0, 1e-6)
	assert abl_close(x1[2], -0.5, 1e-6)

	// Norm preservation rescales to the original L2 norm.
	mut x2 := [f32(3.0), 4.0, 0.0]
	orig_norm := 5.0
	apply_control_vector(mut x2, ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(0.0), 2.0, -1.0]
		scale:         0.5
		norm_preserve: true
	}) or { panic(err) }
	// Unscaled direction = [3, 5, -0.5], norm = sqrt(9 + 25 + 0.25) = sqrt(34.25).
	scale_r := orig_norm / math.sqrt(34.25)
	assert abl_close(x2[0], 3.0 * scale_r, 1e-5)
	assert abl_close(x2[1], 5.0 * scale_r, 1e-5)
	assert abl_close(x2[2], -0.5 * scale_r, 1e-5)
	mut norm2 := 0.0
	for v in x2 {
		norm2 += f64(v) * f64(v)
	}
	assert math.abs(math.sqrt(norm2) - orig_norm) <= 1e-5

	// Zero input keeps zero norm (no NaN from rescale).
	mut x3 := [f32(0.0), 0.0]
	apply_control_vector(mut x3, ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(1.0), 1.0]
		scale:         1.0
		norm_preserve: true
	}) or { panic(err) }
	assert x3 == [f32(1.0), 1.0]

	// Negatives.
	mut x4 := [f32(1.0), 2.0]
	if _ := apply_control_vector(mut x4, ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(1.0)]
		scale:         1.0
		norm_preserve: true
	}) {
		assert false, 'cvec dim mismatch must fail'
	}
	if _ := apply_control_vector(mut x4, ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(math.nan()), 0.0]
		scale:         1.0
		norm_preserve: true
	}) {
		assert false, 'NaN cvec must fail'
	}
	mut x5 := []f32{}
	if _ := apply_control_vector(mut x5, ControlVectorLayer{
		layer_idx:     0
		vec:           []f32{}
		scale:         1.0
		norm_preserve: true
	}) {
		assert false, 'empty x must fail'
	}
}

fn test_abliteration_activation_capture_lifecycle() {
	mut s := SteeringRuntime{}
	assert s.activation_capture_count() == 0
	assert s.capture.enabled == false
	// Disabled capture observes nothing (even nil buffer) without error.
	s.observe_hidden(0, unsafe { nil }, false, 1, 1, cuda.StreamPair{}) or { panic(err) }
	assert s.activation_capture_count() == 0

	// begin negatives.
	if _ := s.begin_activation_capture(-1, 1, 4) {
		assert false, 'negative layer_idx must fail'
	}
	if _ := s.begin_activation_capture(0, 0, 4) {
		assert false, 'class_id 0 must fail'
	}
	if _ := s.begin_activation_capture(0, 3, 4) {
		assert false, 'class_id 3 must fail'
	}
	if _ := s.begin_activation_capture(0, 1, -5) {
		assert false, 'negative max_samples must fail'
	}

	s.begin_activation_capture(2, 1, 0) or { panic(err) }
	assert s.capture.enabled == true
	assert s.capture.layer_idx == 2
	assert s.capture.class_id == 1
	assert s.capture.max_samples == 64
	assert s.activation_capture_count() == 0

	// Enabled capture with invalid hidden arguments fails closed.
	if _ := s.observe_hidden(2, unsafe { nil }, false, 2, 4, cuda.StreamPair{}) {
		assert false, 'nil hidden buffer must fail when capture is armed'
	}
	if _ := s.observe_hidden(2, unsafe { nil }, false, 0, 4, cuda.StreamPair{}) {
		assert false, 'zero rows must fail when capture is armed'
	}
	if _ := s.observe_hidden(2, unsafe { nil }, false, 2, 0, cuda.StreamPair{}) {
		assert false, 'zero hidden_dim must fail when capture is armed'
	}
	// Non-matching layer is ignored without error.
	s.observe_hidden(3, unsafe { nil }, false, 2, 4, cuda.StreamPair{}) or { panic(err) }
	assert s.activation_capture_count() == 0

	// Simulate captured samples for both classes and verify counts/end/reset.
	s.capture.pos_acts = [[f32(1.0), 2.0], [f32(3.0), 4.0]]
	s.capture.neg_acts = [[f32(-1.0), -2.0]]
	assert s.activation_capture_count() == 3
	s.begin_activation_capture(4, 2, 7) or { panic(err) }
	assert s.capture.layer_idx == 4
	assert s.capture.class_id == 2
	assert s.capture.max_samples == 7
	// Switching class preserves previously captured samples.
	assert s.activation_capture_count() == 3
	s.end_activation_capture()
	assert s.capture.enabled == false
	assert s.capture.class_id == 2
	s.reset_activation_capture()
	assert s.capture.enabled == false
	assert s.capture.class_id == 0
	assert s.capture.layer_idx == 0
	assert s.capture.max_samples == 64
	assert s.capture.pos_acts.len == 0
	assert s.capture.neg_acts.len == 0
	assert s.activation_capture_count() == 0
	// Reset is idempotent across consecutive calls.
	s.reset_activation_capture()
	assert s.activation_capture_count() == 0
}

fn abl_bake_expect_err(w [][]f32, dir []f32, strength f32) bool {
	_, _ := bake_weight_rows_orthogonalize('t', w, dir, strength) or { return true }
	return false
}

fn test_abliteration_bake_weight_rows_oracle() {
	w := [
		[f32(1.0), 2.0, 3.0, 4.0],
		[f32(-1.0), 0.5, 0.25, -2.0],
	]
	dir := [f32(1.0), 1.0, 0.0, 0.0]
	// Independent oracle: u = [1,1,0,0]/sqrt(2), W' = W - s (W u) u^T.
	u := [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0, 0.0]
	mut expected := [][]f64{len: 2}
	wd := [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 0.25, -2.0]]
	for r in 0 .. 2 {
		dot := wd[r][0] * u[0] + wd[r][1] * u[1]
		expected[r] = []f64{len: 4}
		for c in 0 .. 4 {
			expected[r][c] = wd[r][c] - 1.0 * dot * u[c]
		}
	}
	baked, rep := bake_weight_rows_orthogonalize('w', w, dir, f32(1.0)) or { panic(err) }
	assert rep.tensor_name == 'w'
	assert rep.rows == 2
	assert rep.cols == 4
	assert rep.strength == 1.0
	assert rep.max_direction_residual <= 1e-3
	assert rep.out_path == ''
	for r in 0 .. 2 {
		assert baked[r].len == 4
		for c in 0 .. 4 {
			assert abl_close(baked[r][c], expected[r][c], 1e-5)
		}
		mut residual := 0.0
		for c in 0 .. 4 {
			residual += f64(baked[r][c]) * u[c]
		}
		assert math.abs(residual) <= 1e-4
	}
	// Input rows are not mutated in place.
	assert w[0] == [f32(1.0), 2.0, 3.0, 4.0]
	assert w[1] == [f32(-1.0), 0.5, 0.25, -2.0]

	// strength=0 is identity.
	ident, rep0 := bake_weight_rows_orthogonalize('w', w, dir, f32(0.0)) or { panic(err) }
	assert rep0.max_direction_residual == 0.0
	for r in 0 .. 2 {
		for c in 0 .. 4 {
			assert ident[r][c] == w[r][c]
		}
	}
	// Partial strength oracle.
	half, _ := bake_weight_rows_orthogonalize('w', w, dir, f32(0.5)) or { panic(err) }
	for r in 0 .. 2 {
		dot := wd[r][0] * u[0] + wd[r][1] * u[1]
		for c in 0 .. 4 {
			assert abl_close(half[r][c], wd[r][c] - 0.5 * dot * u[c], 1e-5)
		}
	}

	// Negatives.
	empty_w := [][]f32{}
	assert abl_bake_expect_err(empty_w, dir, f32(1.0))
	assert abl_bake_expect_err([[f32(1.0), 2.0]], dir, f32(1.0))
	assert abl_bake_expect_err(w, [f32(0.0), 0.0, 0.0, 0.0], f32(1.0))
	assert abl_bake_expect_err(w, [f32(math.nan()), 1.0, 0.0, 0.0], f32(1.0))
	assert abl_bake_expect_err([[f32(math.nan()), 0.0, 0.0, 0.0]], dir, f32(1.0))
	assert abl_bake_expect_err([[f32(math.inf(1)), 0.0, 0.0, 0.0]], dir, f32(1.0))
	assert abl_bake_expect_err(w, dir, f32(math.nan()))
	assert abl_bake_expect_err(w, dir, f32(math.inf(1)))
}

fn test_abliteration_bake_safetensors_roundtrip_and_errors() {
	dir := abl_make_fixture('bake') or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	out_dir := abl_make_out_dir('bake')
	defer {
		os.rmdir_all(out_dir) or {}
	}
	out_path := os.join_path(out_dir, 'baked_f32.safetensors')
	dirv := [f32(1.0), -1.0, 0.5, 0.0]
	rep := bake_safetensors_tensor(dir, 'w_f32', dirv, f32(1.0), out_path) or { panic(err) }
	assert rep.tensor_name == 'w_f32'
	assert rep.rows == 3
	assert rep.cols == 4
	assert rep.strength == 1.0
	assert rep.max_direction_residual <= 1e-3
	assert rep.out_path == out_path
	assert os.is_file(out_path)
	assert !os.exists(out_path + '.tmp')

	// Independent oracle for the fixture rows: row r col c = (r+1) + (c+1)*0.5,
	// with orthogonalization against the unit direction d/||d||.
	mut unit := [f64(1.0), -1.0, 0.5, 0.0]
	un := math.sqrt(1.0 + 1.0 + 0.25)
	for d in 0 .. 4 {
		unit[d] /= un
	}
	// Read back through the real safetensors loader to prove file format/roundtrip.
	os.write_file(os.join_path(out_dir, 'config.json'), os.read_file(os.join_path(dir,
		'config.json'))!)!
	os.write_file(os.join_path(out_dir, 'tokenizer.json'), '{}')!
	m := runtime.load_model_manifest(out_dir) or { panic(err) }
	loc := m.find_tensor('w_f32') or { panic('baked tensor missing') }
	assert loc.meta.dtype == 'F32'
	assert loc.meta.shape == [i64(3), i64(4)]
	raw := manifest.read_tensor_loc_bytes(loc)!
	assert raw.len == 3 * 4 * 4
	for r in 0 .. 3 {
		mut dot := 0.0
		for c in 0 .. 4 {
			orig := f64(r + 1) + f64(c + 1) * 0.5
			dot += orig * unit[c]
		}
		mut residual := 0.0
		for c in 0 .. 4 {
			orig := f64(r + 1) + f64(c + 1) * 0.5
			exp_v := orig - dot * unit[c]
			off := (r * 4 + c) * 4
			got := math.f32_from_bits(abl_read_u32_le(raw, off))
			assert abl_close(got, exp_v, 1e-5)
			residual += f64(got) * unit[c]
		}
		assert math.abs(residual) <= 1e-4
	}

	// F16 and BF16 inputs decode to exact values and bake correctly.
	out_f16 := os.join_path(out_dir, 'baked_f16.safetensors')
	rep_f16 := bake_safetensors_tensor(dir, 'w_f16', [f32(1.0), 0.0, 0.0, 0.0], f32(1.0),
		out_f16) or { panic(err) }
	assert rep_f16.rows == 2
	assert rep_f16.cols == 4
	assert rep_f16.max_direction_residual <= 1e-3
	out_bf16 := os.join_path(out_dir, 'baked_bf16.safetensors')
	rep_bf16 := bake_safetensors_tensor(dir, 'w_bf16', [f32(0.0), 1.0, 0.0, 0.0], f32(1.0),
		out_bf16) or { panic(err) }
	assert rep_bf16.rows == 2
	assert rep_bf16.cols == 4
	assert rep_bf16.max_direction_residual <= 1e-3
	// Read back F16 output values: W row r col c = (r+1)*(c+1), direction e0.
	loc_f16 := manifest.open_safetensors_header(out_f16) or { panic(err) }
	meta_f16 := loc_f16.tensors['w_f16'] or { panic('f16 baked tensor missing') }
	assert meta_f16.dtype == 'F32'
	f16_raw := os.read_file_array[u8](out_f16)
	for r in 0 .. 2 {
		for c in 0 .. 4 {
			orig := f64((r + 1) * (c + 1))
			exp_v := if c == 0 { 0.0 } else { orig }
			off := int(loc_f16.data_offset + meta_f16.offset) + (r * 4 + c) * 4
			got := math.f32_from_bits(abl_read_u32_le(f16_raw, off))
			assert abl_close(got, exp_v, 1e-5)
		}
	}
	// Read back BF16 output values: W row r col c = (r+1) + c*0.25, direction e1.
	loc_bf16 := manifest.open_safetensors_header(out_bf16) or { panic(err) }
	meta_bf16 := loc_bf16.tensors['w_bf16'] or { panic('bf16 baked tensor missing') }
	assert meta_bf16.dtype == 'F32'
	bf16_raw := os.read_file_array[u8](out_bf16)
	for r in 0 .. 2 {
		for c in 0 .. 4 {
			orig := f64(r + 1) + f64(c) * 0.25
			// Direction is e1 and each row value at col 1 is (r+1)+0.25.
			col1 := f64(r + 1) + 0.25
			exp_v := if c == 1 { orig - col1 } else { orig }
			off := int(loc_bf16.data_offset + meta_bf16.offset) + (r * 4 + c) * 4
			got := math.f32_from_bits(abl_read_u32_le(bf16_raw, off))
			assert abl_close(got, exp_v, 1e-5)
		}
	}

	// Dimension and lookup negatives.
	if _ := bake_safetensors_tensor(dir, 'w_f32', [f32(1.0), 0.0], f32(1.0), out_path) {
		assert false, 'direction dim mismatch must fail'
	}
	if _ := bake_safetensors_tensor(dir, 'missing', dirv, f32(1.0), out_path) {
		assert false, 'missing tensor must fail'
	}
	if _ := bake_safetensors_tensor(dir, 'vec_1d', dirv, f32(1.0), out_path) {
		assert false, '1-D tensor must fail'
	}
	if _ := bake_safetensors_tensor(dir, 'cube_3d', dirv, f32(1.0), out_path) {
		assert false, '3-D tensor must fail'
	}
	if _ := bake_safetensors_tensor(dir, 'w_i8', dirv, f32(1.0), out_path) {
		assert false, 'I8 tensor must fail (unsupported host bake dtype)'
	}
	if _ := bake_safetensors_tensor('', 'w_f32', dirv, f32(1.0), out_path) {
		assert false, 'empty model dir must fail'
	}
	if _ := bake_safetensors_tensor(dir, '', dirv, f32(1.0), out_path) {
		assert false, 'empty tensor name must fail'
	}
	if _ := bake_safetensors_tensor(dir, 'w_f32', dirv, f32(1.0), '') {
		assert false, 'empty out path must fail'
	}
	if _ := bake_safetensors_tensor(dir, 'w_f32', [f32(0.0), 0.0, 0.0, 0.0], f32(1.0),
		os.join_path(out_dir, 'zero_dir.safetensors')) {
		assert false, 'zero direction must fail'
	}
	assert !os.exists(os.join_path(out_dir, 'zero_dir.safetensors'))

	// NaN weight payload in a fixture must fail closed, never silently emit NaN.
	bad_dir := os.join_path(os.temp_dir(), 'es_abl_bad_${os.getpid()}')
	os.rmdir_all(bad_dir) or {}
	os.mkdir_all(bad_dir) or { panic(err) }
	defer {
		os.rmdir_all(bad_dir) or {}
	}
	abl_write_config(bad_dir) or { panic(err) }
	mut nan_data := []u8{}
	for i in 0 .. 4 {
		nan_data << abl_f32_bytes(if i == 0 { f32(math.nan()) } else { f32(1.0) })
	}
	abl_write_safetensors(os.join_path(bad_dir, 'model.safetensors'), [
		AblTensorSpec{ name: 'w_nan', dtype: 'F32', shape: [1, 4], data: nan_data },
	]) or { panic(err) }
	if _ := bake_safetensors_tensor(bad_dir, 'w_nan', dirv, f32(1.0),
		os.join_path(out_dir, 'nan.safetensors')) {
		assert false, 'NaN weight payload must fail closed'
	}
	assert !os.exists(os.join_path(out_dir, 'nan.safetensors'))
}

fn test_abliteration_bake_f32_payload_roundtrip_exact() {
	dir := abl_make_fixture('exact') or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	out_dir := abl_make_out_dir('exact')
	defer {
		os.rmdir_all(out_dir) or {}
	}
	out_path := os.join_path(out_dir, 'exact.safetensors')
	// strength=0 must roundtrip the fixture values bit-for-bit in F32.
	rep := bake_safetensors_tensor(dir, 'w_f32', [f32(1.0), 0.0, 0.0, 0.0], f32(0.0),
		out_path) or { panic(err) }
	assert rep.max_direction_residual == 0.0
	loc := manifest.open_safetensors_header(out_path) or { panic(err) }
	meta := loc.tensors['w_f32'] or { panic('exact tensor missing') }
	raw := os.read_file_array[u8](out_path)
	for r in 0 .. 3 {
		for c in 0 .. 4 {
			orig := f32(f64(r + 1) + f64(c + 1) * 0.5)
			off := int(loc.data_offset + meta.offset) + (r * 4 + c) * 4
			got := math.f32_from_bits(abl_read_u32_le(raw, off))
			assert got == orig
		}
	}
}

fn test_adapters_helpers_coverage() {
	// bf16_to_f16_bits: zero, +1.0, -2.5, +Inf
	assert bf16_to_f16_bits(u16(0x0000)) == u16(0x0000)
	assert f16_bits_to_f32(bf16_to_f16_bits(u16(0x3f80))) == f32(1.0)
	assert f16_bits_to_f32(bf16_to_f16_bits(u16(0xc020))) == f32(-2.5)
	assert math.is_inf(f64(f16_bits_to_f32(bf16_to_f16_bits(u16(0x7f80)))), 1)

	// raw_tensor_to_f32_rows: F32 2x2 valid + wrong byte len fail-closed
	mut f32_bytes := []u8{cap: 16}
	for v in [f32(1.0), 2.0, -3.5, 4.25] {
		f32_bytes << abl_f32_bytes(v)
	}
	rows := raw_tensor_to_f32_rows('t', 'F32', 2, 2, f32_bytes) or { panic(err) }
	assert rows.len == 2 && rows[0] == [f32(1.0), 2.0] && rows[1] == [f32(-3.5), 4.25]
	if _ := raw_tensor_to_f32_rows('t', 'F32', 2, 2, [u8(1), 2, 3]) {
		assert false, 'truncated raw tensor must fail'
	}

	// load_ephemeral_weight_patch_json: missing file fails closed
	if _ := load_ephemeral_weight_patch_json('/nonexistent/esv_missing_patch.json', '') {
		assert false, 'missing patch json must fail'
	}
}
