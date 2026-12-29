module adapters

import cuda
import loader.manifest
import loader.runtime
import math
import os

// D4-17: Runtime directional activation abliteration (dual-direction + Fisher-LDA +
// weight bake orthogonalization) & control/steering vectors (cvec).

// ActivationCaptureState accumulates mean-pooled per-layer hidden activations
// from live forward passes for Fisher-LDA calibration (class 1 = positive,
// class 2 = negative). Disabled by default.
pub struct ActivationCaptureState {
pub mut:
	enabled     bool
	layer_idx   int
	class_id    int
	max_samples int = 64
	pos_acts    [][]f32
	neg_acts    [][]f32
}

pub struct WeightBakeReport {
pub:
	tensor_name            string
	rows                   int
	cols                   int
	strength               f32
	max_direction_residual f64
	out_path               string
}

pub struct AbliterationDirection {
pub:
	layer_idx       int
	primary_dir     []f32
	secondary_dir   []f32
	alpha_primary   f32 = 1.0
	alpha_secondary f32
}

pub struct ControlVectorLayer {
pub:
	layer_idx     int
	vec           []f32
	scale         f32  = 1.0
	norm_preserve bool = true
}

pub struct SteeringRuntime {
pub mut:
	enabled      bool
	abliteration []AbliterationDirection
	cvecs        []ControlVectorLayer
	applied_ops  u64
	capture      ActivationCaptureState
}

fn vec_dot_f32(a []f32, b []f32) f64 {
	mut s := f64(0.0)
	for i := 0; i < a.len; i++ {
		s += f64(a[i]) * f64(b[i])
	}
	return s
}

fn vec_norm_f32(a []f32) f64 {
	return math.sqrt(vec_dot_f32(a, a))
}

fn normalize_unit_vec(v []f32) ![]f32 {
	if v.len == 0 {
		return error('cannot normalize empty vector')
	}
	for x in v {
		if math.is_nan(x) || math.is_inf(x, 0) {
			return error('non-finite component in steering/abliteration vector')
		}
	}
	n := vec_norm_f32(v)
	if n <= 1e-12 {
		return error('zero-norm steering/abliteration vector')
	}
	mut u := []f32{len: v.len}
	for i := 0; i < v.len; i++ {
		u[i] = f32(f64(v[i]) / n)
	}
	return u
}

// compute_fisher_lda_direction computes regularized diagonal Fisher-LDA separating direction:
// w = normalize((mu_pos - mu_neg) / (var_pos + var_neg + reg_eps)).
pub fn compute_fisher_lda_direction(pos_acts [][]f32, neg_acts [][]f32, reg_eps f32) ![]f32 {
	if pos_acts.len == 0 || neg_acts.len == 0 {
		return error('Fisher-LDA requires non-empty positive and negative activation sets')
	}
	dim := pos_acts[0].len
	if dim == 0 {
		return error('Fisher-LDA requires non-zero hidden_dim')
	}
	eps := if reg_eps > 0.0 { f64(reg_eps) } else { 1e-4 }
	mut mu_p := []f64{len: dim}
	mut mu_n := []f64{len: dim}
	for row in pos_acts {
		if row.len != dim {
			return error('Fisher-LDA positive row dim mismatch')
		}
		for d := 0; d < dim; d++ {
			mu_p[d] += f64(row[d])
		}
	}
	for row in neg_acts {
		if row.len != dim {
			return error('Fisher-LDA negative row dim mismatch')
		}
		for d := 0; d < dim; d++ {
			mu_n[d] += f64(row[d])
		}
	}
	for d := 0; d < dim; d++ {
		mu_p[d] /= f64(pos_acts.len)
		mu_n[d] /= f64(neg_acts.len)
	}
	mut var_p := []f64{len: dim}
	mut var_n := []f64{len: dim}
	for row in pos_acts {
		for d := 0; d < dim; d++ {
			diff := f64(row[d]) - mu_p[d]
			var_p[d] += diff * diff
		}
	}
	for row in neg_acts {
		for d := 0; d < dim; d++ {
			diff := f64(row[d]) - mu_n[d]
			var_n[d] += diff * diff
		}
	}
	mut raw := []f32{len: dim}
	for d := 0; d < dim; d++ {
		vp := var_p[d] / f64(pos_acts.len)
		vn := var_n[d] / f64(neg_acts.len)
		raw[d] = f32((mu_p[d] - mu_n[d]) / (vp + vn + eps))
	}
	return normalize_unit_vec(raw)!
}

// apply_dual_abliteration removes primary and Gram-Schmidt-orthogonalized secondary directions:
// x' = x - a1*(x.u1)*u1 - a2*(x.u2_perp)*u2_perp.
// When a1 == a2 == 1.0, x' is exactly orthogonal to span(u1, u2) and ||x'||_2 <= ||x||_2.
pub fn apply_dual_abliteration(mut x []f32, dir AbliterationDirection) ! {
	if x.len == 0 || dir.primary_dir.len != x.len {
		return error('abliteration dimension mismatch: x=${x.len} primary=${dir.primary_dir.len}')
	}
	if math.is_nan(f64(dir.alpha_primary)) || math.is_inf(f64(dir.alpha_primary), 0) {
		return error('non-finite primary alpha in abliteration direction')
	}
	if math.is_nan(f64(dir.alpha_secondary)) || math.is_inf(f64(dir.alpha_secondary), 0) {
		return error('non-finite secondary alpha in abliteration direction')
	}
	if dir.secondary_dir.len > 0 && dir.secondary_dir.len != x.len {
		return error('secondary abliteration dim mismatch: ${dir.secondary_dir.len} != ${x.len}')
	}
	// Validate and build both directions before mutating x so an invalid
	// secondary direction leaves the caller's vector untouched.
	u1 := normalize_unit_vec(dir.primary_dir)!
	mut u2 := []f32{}
	if dir.secondary_dir.len > 0 && dir.alpha_secondary != 0.0 {
		u2_raw := normalize_unit_vec(dir.secondary_dir)!
		// Gram-Schmidt orthogonalization against u1
		overlap := vec_dot_f32(u2_raw, u1)
		mut u2_perp := []f32{len: x.len}
		for i := 0; i < x.len; i++ {
			u2_perp[i] = f32(f64(u2_raw[i]) - overlap * f64(u1[i]))
		}
		if vec_norm_f32(u2_perp) > 1e-8 {
			u2 = normalize_unit_vec(u2_perp)!
		}
	}
	proj1 := vec_dot_f32(x, u1) * f64(dir.alpha_primary)
	for i := 0; i < x.len; i++ {
		x[i] = f32(f64(x[i]) - proj1 * f64(u1[i]))
	}
	if u2.len > 0 {
		proj2 := vec_dot_f32(x, u2) * f64(dir.alpha_secondary)
		for i := 0; i < x.len; i++ {
			x[i] = f32(f64(x[i]) - proj2 * f64(u2[i]))
		}
	}
}

// plan_weight_bake_orthogonalize computes W' = W - strength * (W u) u^T for offline/persistent
// weight baking. At strength == 1.0, W' u == 0 for every output row.
pub fn plan_weight_bake_orthogonalize(w_rows [][]f32, dir []f32, strength f32) ![][]f32 {
	if w_rows.len == 0 {
		return error('empty weight matrix for abliteration bake')
	}
	if math.is_nan(f64(strength)) || math.is_inf(f64(strength), 0) {
		return error('weight bake strength must be finite, got ${strength}')
	}
	u := normalize_unit_vec(dir)!
	mut out := [][]f32{len: w_rows.len}
	for r := 0; r < w_rows.len; r++ {
		if w_rows[r].len != u.len {
			return error('weight row ${r} dim ${w_rows[r].len} != dir dim ${u.len}')
		}
		for c := 0; c < u.len; c++ {
			if math.is_nan(w_rows[r][c]) || math.is_inf(w_rows[r][c], 0) {
				return error('non-finite weight component at row ${r} col ${c} for abliteration bake')
			}
		}
		dot_wu := vec_dot_f32(w_rows[r], u) * f64(strength)
		mut row := []f32{len: u.len}
		for c := 0; c < u.len; c++ {
			row[c] = f32(f64(w_rows[r][c]) - dot_wu * f64(u[c]))
		}
		out[r] = row
	}
	return out
}

// apply_control_vector adds scale * cvec to x; when norm_preserve is true, rescales x' to ||x||_2.
pub fn apply_control_vector(mut x []f32, cv ControlVectorLayer) ! {
	if x.len == 0 || cv.vec.len != x.len {
		return error('cvec dimension mismatch: x=${x.len} vec=${cv.vec.len}')
	}
	for v in cv.vec {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('non-finite component in control vector')
		}
	}
	orig_norm := vec_norm_f32(x)
	for i := 0; i < x.len; i++ {
		x[i] = f32(f64(x[i]) + f64(cv.scale) * f64(cv.vec[i]))
	}
	if cv.norm_preserve && orig_norm > 1e-12 {
		new_norm := vec_norm_f32(x)
		if new_norm > 1e-12 {
			ratio := orig_norm / new_norm
			for i := 0; i < x.len; i++ {
				x[i] = f32(f64(x[i]) * ratio)
			}
		}
	}
}

pub fn (s &SteeringRuntime) is_active() bool {
	return s.enabled && (s.abliteration.len > 0 || s.cvecs.len > 0)
}

pub fn (mut s SteeringRuntime) apply_layer(layer_idx int, mut x []f32) !int {
	if !s.enabled {
		return 0
	}
	mut applied := 0
	for ab in s.abliteration {
		if ab.layer_idx == layer_idx {
			apply_dual_abliteration(mut x, ab)!
			applied++
			s.applied_ops++
		}
	}
	for cv in s.cvecs {
		if cv.layer_idx == layer_idx {
			apply_control_vector(mut x, cv)!
			applied++
			s.applied_ops++
		}
	}
	return applied
}

// begin_activation_capture arms live activation capture for one layer/class.
pub fn (mut s SteeringRuntime) begin_activation_capture(layer_idx int, class_id int, max_samples int) ! {
	if layer_idx < 0 {
		return error('activation capture requires non-negative layer_idx, got ${layer_idx}')
	}
	if class_id != 1 && class_id != 2 {
		return error('activation capture class_id must be 1 (positive) or 2 (negative), got ${class_id}')
	}
	if max_samples < 0 {
		return error('activation capture max_samples must be >= 0, got ${max_samples}')
	}
	s.capture.layer_idx = layer_idx
	s.capture.class_id = class_id
	s.capture.max_samples = if max_samples > 0 { max_samples } else { 64 }
	s.capture.enabled = true
}

pub fn (mut s SteeringRuntime) end_activation_capture() {
	s.capture.enabled = false
}

pub fn (mut s SteeringRuntime) reset_activation_capture() {
	s.capture.enabled = false
	s.capture.class_id = 0
	s.capture.layer_idx = 0
	s.capture.max_samples = 64
	s.capture.pos_acts = [][]f32{}
	s.capture.neg_acts = [][]f32{}
}

pub fn (mut s SteeringRuntime) activation_capture_count() int {
	return s.capture.pos_acts.len + s.capture.neg_acts.len
}

// observe_hidden pools a live hidden-state tensor (f16 or f32 rows x hidden_dim)
// read back from device into one mean-pooled activation sample.
pub fn (mut s SteeringRuntime) observe_hidden(layer_idx int, dev_hidden voidptr, is_f16 bool, rows int, hidden_dim int, streams cuda.StreamPair) ! {
	if !s.capture.enabled || layer_idx != s.capture.layer_idx {
		return
	}
	if s.capture.class_id != 1 && s.capture.class_id != 2 {
		return error('activation capture has invalid class_id ${s.capture.class_id} for active capture')
	}
	if dev_hidden == unsafe { nil } || rows <= 0 || hidden_dim <= 0 {
		return error('activation capture requires non-nil hidden buffer and positive rows/hidden_dim (layer=${layer_idx}, rows=${rows}, hidden_dim=${hidden_dim})')
	}
	if rows > 0x7fffffff / hidden_dim {
		return error('activation capture hidden element count overflow: rows=${rows} hidden_dim=${hidden_dim}')
	}
	if s.capture.class_id == 1 && s.capture.pos_acts.len >= s.capture.max_samples {
		return error('activation capture exceeded max_samples=${s.capture.max_samples} for positive class at layer ${layer_idx}')
	}
	if s.capture.class_id == 2 && s.capture.neg_acts.len >= s.capture.max_samples {
		return error('activation capture exceeded max_samples=${s.capture.max_samples} for negative class at layer ${layer_idx}')
	}
	mut vec := []f32{len: hidden_dim}
	if is_f16 {
		elems := rows * hidden_dim
		mut h := []u16{len: elems}
		rc := streams.dma_d2h_sync(h.data, dev_hidden, u64(elems) * 2)
		if rc != 0 {
			return error('activation capture D2H(f16) failed: rc=${rc}')
		}
		for r in 0 .. rows {
			for d in 0 .. hidden_dim {
				vec[d] = f32(f64(vec[d]) + f64(f16_bits_to_f32(h[r * hidden_dim + d])))
			}
		}
	} else {
		elems := rows * hidden_dim
		mut x := []f32{len: elems}
		rc := streams.dma_d2h_sync(x.data, dev_hidden, u64(elems) * 4)
		if rc != 0 {
			return error('activation capture D2H(f32) failed: rc=${rc}')
		}
		for r in 0 .. rows {
			for d in 0 .. hidden_dim {
				vec[d] = f32(f64(vec[d]) + f64(x[r * hidden_dim + d]))
			}
		}
	}
	for d in 0 .. hidden_dim {
		vec[d] = f32(f64(vec[d]) / f64(rows))
		if math.is_nan(vec[d]) || math.is_inf(vec[d], 0) {
			return error('activation capture observed non-finite hidden at layer ${layer_idx} dim ${d}')
		}
	}
	if s.capture.class_id == 1 {
		s.capture.pos_acts << vec
	} else {
		s.capture.neg_acts << vec
	}
}

// calibrate_direction computes the Fisher-LDA direction from captured activations
// and installs it as the layer's runtime abliteration vector.
pub fn (mut s SteeringRuntime) calibrate_direction(layer_idx int, reg_eps f32, alpha_primary f32, alpha_secondary f32) !AbliterationDirection {
	if s.capture.pos_acts.len == 0 || s.capture.neg_acts.len == 0 {
		return error('calibrate_direction requires captured positive and negative activations (pos=${s.capture.pos_acts.len} neg=${s.capture.neg_acts.len})')
	}
	if layer_idx < 0 {
		return error('calibrate_direction invalid layer_idx ${layer_idx}')
	}
	primary := compute_fisher_lda_direction(s.capture.pos_acts, s.capture.neg_acts, reg_eps)!
	dim := primary.len
	mut mean_all := []f32{len: dim}
	total := s.capture.pos_acts.len + s.capture.neg_acts.len
	for row in s.capture.pos_acts {
		for d in 0 .. dim {
			mean_all[d] = f32(f64(mean_all[d]) + f64(row[d]))
		}
	}
	for row in s.capture.neg_acts {
		for d in 0 .. dim {
			mean_all[d] = f32(f64(mean_all[d]) + f64(row[d]))
		}
	}
	for d in 0 .. dim {
		mean_all[d] = f32(f64(mean_all[d]) / f64(total))
	}
	mut secondary := []f32{}
	mut eff_alpha_secondary := f32(0.0)
	if alpha_secondary != 0.0 {
		sec_norm := vec_norm_f32(mean_all)
		if sec_norm <= 1e-12 {
			return error('calibrate_direction: captured mean vector has zero norm; cannot build secondary direction')
		}
		secondary = normalize_unit_vec(mean_all)!
		eff_alpha_secondary = alpha_secondary
	}
	ab := AbliterationDirection{
		layer_idx:       layer_idx
		primary_dir:     primary
		secondary_dir:   secondary
		alpha_primary:   alpha_primary
		alpha_secondary: eff_alpha_secondary
	}
	mut replaced := false
	for i in 0 .. s.abliteration.len {
		if s.abliteration[i].layer_idx == layer_idx {
			s.abliteration[i] = ab
			replaced = true
			break
		}
	}
	if !replaced {
		if s.abliteration.len >= 256 {
			s.abliteration.delete(0)
		}
		s.abliteration << ab
	}
	s.enabled = true
	return ab
}

// bake_weight_rows applies plan_weight_bake_orthogonalize and verifies the
// resulting matrix has (near-)zero projection on the unit direction at strength 1.
pub fn bake_weight_rows_orthogonalize(tensor_name string, w_rows [][]f32, dir []f32, strength f32) !([][]f32, WeightBakeReport) {
	unit := normalize_unit_vec(dir)!
	baked := plan_weight_bake_orthogonalize(w_rows, dir, strength)!
	mut max_res := f64(0.0)
	if math.abs(f64(strength) - 1.0) < 1e-6 {
		for row in baked {
			res := math.abs(vec_dot_f32(row, unit))
			if math.is_nan(res) || math.is_inf(res, 0) {
				return error('weight bake produced non-finite residual for ${tensor_name}')
			}
			if res > max_res {
				max_res = res
			}
		}
		if !(max_res <= 1e-3) {
			return error('weight bake residual ${max_res} exceeds 1e-3 for ${tensor_name}')
		}
	}
	rep := WeightBakeReport{
		tensor_name:            tensor_name
		rows:                   baked.len
		cols:                   if baked.len > 0 { baked[0].len } else { 0 }
		strength:               strength
		max_direction_residual: max_res
	}
	return baked, rep
}

pub fn raw_tensor_to_f32_rows(tensor_name string, dtype string, rows int, cols int, raw []u8) ![][]f32 {
	if rows <= 0 || cols <= 0 {
		return error('${tensor_name}: invalid tensor shape ${rows}x${cols}')
	}
	elems_u64 := u64(rows) * u64(cols)
	elem_bytes := match dtype {
		'F32' { u64(4) }
		'BF16', 'F16' { u64(2) }
		else {
			return error('${tensor_name}: unsupported dtype ${dtype} for host-side weight bake (expected F32/BF16/F16)')
		}
	}
	if elems_u64 > u64(max_i32) || elems_u64 > u64(max_i32) / elem_bytes {
		return error('${tensor_name}: tensor byte length overflows 32-bit slice limit (${rows}x${cols} ${dtype})')
	}
	expected_bytes := elems_u64 * elem_bytes
	if u64(raw.len) != expected_bytes {
		return error('${tensor_name}: ${dtype} byte length ${raw.len} != ${expected_bytes}')
	}
	elems := int(elems_u64)
	mut flat := []f32{len: elems}
	match dtype {
		'F32' {
			for i in 0 .. elems {
				off := i * 4
				bits := u32(raw[off]) | (u32(raw[off + 1]) << 8) | (u32(raw[off + 2]) << 16) |
					(u32(raw[off + 3]) << 24)
				flat[i] = math.f32_from_bits(bits)
			}
		}
		'BF16' {
			for i in 0 .. elems {
				off := i * 2
				v := u16(raw[off]) | (u16(raw[off + 1]) << 8)
				flat[i] = math.f32_from_bits(u32(v) << 16)
			}
		}
		'F16' {
			for i in 0 .. elems {
				off := i * 2
				v := u16(raw[off]) | (u16(raw[off + 1]) << 8)
				flat[i] = f16_bits_to_f32(v)
			}
		}
		else {}
	}
	for i := 0; i < elems; i++ {
		if math.is_nan(flat[i]) || math.is_inf(flat[i], 0) {
			return error('${tensor_name}: non-finite value at element ${i} in tensor payload')
		}
	}
	mut rows_f32 := [][]f32{len: rows}
	for r in 0 .. rows {
		rows_f32[r] = flat[r * cols..(r + 1) * cols]
	}
	return rows_f32
}

fn escape_safetensors_json_str(s string) string {
	mut out := []u8{cap: s.len + 8}
	for b in s {
		match b {
			`"` {
				out << `\\`
				out << `"`
			}
			`\\` {
				out << `\\`
				out << `\\`
			}
			`\b` {
				out << `\\`
				out << `b`
			}
			`\f` {
				out << `\\`
				out << `f`
			}
			`\n` {
				out << `\\`
				out << `n`
			}
			`\r` {
				out << `\\`
				out << `r`
			}
			`\t` {
				out << `\\`
				out << `t`
			}
			else {
				if b < 0x20 {
					hex := '0123456789abcdef'
					out << `\\`
					out << `u`
					out << `0`
					out << `0`
					out << hex[(b >> 4) & 0x0f]
					out << hex[b & 0x0f]
				} else {
					out << b
				}
			}
		}
	}
	return out.bytestr()
}

fn encode_f32_rows_safetensors(tensor_name string, rows [][]f32, out_path string) ! {
	if rows.len == 0 || rows[0].len == 0 {
		return error('encode_f32_rows_safetensors: empty matrix')
	}
	cols := rows[0].len
	for r := 0; r < rows.len; r++ {
		if rows[r].len != cols {
			return error('encode_f32_rows_safetensors: row ${r} len ${rows[r].len} != cols ${cols}')
		}
	}
	elems_u64 := u64(rows.len) * u64(cols)
	if elems_u64 > u64(max_i32) / u64(4) {
		return error('encode_f32_rows_safetensors: byte size overflows 32-bit buffer limit (${rows.len}x${cols})')
	}
	data_len_u64 := elems_u64 * u64(4)
	escaped_name := escape_safetensors_json_str(tensor_name)
	mut hdr := '{"${escaped_name}":{"dtype":"F32","shape":[${rows.len},${cols}],"data_offsets":[0,${data_len_u64}]}}'
	for hdr.len % 8 != 0 {
		hdr += ' '
	}
	total_u64 := u64(8) + u64(hdr.len) + data_len_u64
	if total_u64 > u64(max_i32) {
		return error('encode_f32_rows_safetensors: total safetensors size ${total_u64} exceeds 32-bit buffer limit')
	}
	mut out := []u8{cap: int(total_u64)}
	hlen := u64(hdr.len)
	for shift in 0 .. 8 {
		out << u8((hlen >> u64(shift * 8)) & 0xff)
	}
	out << hdr.bytes()
	for row in rows {
		for v in row {
			bits := math.f32_bits(v)
			out << u8(bits & 0xff)
			out << u8((bits >> 8) & 0xff)
			out << u8((bits >> 16) & 0xff)
			out << u8((bits >> 24) & 0xff)
		}
	}
	tmp_path := out_path + '.tmp'
	os.write_file(tmp_path, out.bytestr())!
	os.mv(tmp_path, out_path)!
}

// bake_safetensors_tensor loads a real checkpoint tensor (F32/BF16/F16), applies
// plan_weight_bake_orthogonalize, verifies the residual, and atomically writes a
// new single-tensor safetensors artifact.
pub fn bake_safetensors_tensor(input_model_dir string, tensor_name string, direction []f32, strength f32, out_path string) !WeightBakeReport {
	if input_model_dir.len == 0 || tensor_name.len == 0 || out_path.len == 0 {
		return error('bake_safetensors_tensor requires model_dir, tensor_name and out_path')
	}
	m := runtime.load_model_manifest(input_model_dir)!
	loc := m.find_tensor(tensor_name) or { return error('bake_safetensors_tensor: tensor not found: ${tensor_name}') }
	if loc.meta.shape.len != 2 {
		return error('bake_safetensors_tensor: ${tensor_name} must be 2-D, got shape=${loc.meta.shape}')
	}
	rows := int(loc.meta.shape[0])
	cols := int(loc.meta.shape[1])
	if rows <= 0 || cols <= 0 {
		return error('bake_safetensors_tensor: invalid shape for ${tensor_name}: ${loc.meta.shape}')
	}
	if direction.len != cols {
		return error('bake_safetensors_tensor: direction dim ${direction.len} != tensor cols ${cols} for ${tensor_name}')
	}
	raw := manifest.read_tensor_loc_bytes(loc)!
	mat := raw_tensor_to_f32_rows(tensor_name, loc.meta.dtype, rows, cols, raw)!
	mut baked, rep := bake_weight_rows_orthogonalize(tensor_name, mat, direction, strength)!
	encode_f32_rows_safetensors(tensor_name, baked, out_path)!
	return WeightBakeReport{
		tensor_name:            rep.tensor_name
		rows:                   rep.rows
		cols:                   rep.cols
		strength:               rep.strength
		max_direction_residual: rep.max_direction_residual
		out_path:               out_path
	}
}
