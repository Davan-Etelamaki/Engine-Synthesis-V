module weight_reader

pub const unit_class_names = ['HEALTHY', 'DEAD', 'DOMINANT', 'SPIKE_CARRIER', 'POLARITY_BIASED']
pub const matrix_verdict_names = ['HEALTHY_BALANCED', 'DEAD_HEAVY', 'SPIKE_DOMINATED', 'COLLAPSED_ZERO']
pub const pair_class_names = ['COUPLED_ACTIVE', 'BOTH_DEAD', 'IN_ONLY_ORPHAN', 'OUT_ONLY_ORPHAN']
pub const trio_class_names = ['TRIO_ALIGNED', 'TRIO_OPPOSED', 'TRIO_ORTHOGONAL', 'TRIO_DEAD', 'TRIO_ORPHAN']
pub const attn_class_names = ['ATTN_COPY_HEAD', 'ATTN_SUPPRESS_HEAD', 'ATTN_MIXER_HEAD', 'ATTN_QK_SELF_MATCH', 'ATTN_DEAD_HEAD', 'ATTN_ORPHAN_HEAD']
pub const path_class_names = ['PATH_BOTTLENECK', 'PATH_LOAD_BEARING', 'PATH_LOCAL_BUFFER', 'PATH_ISOLATED_DEAD']
pub const diag_class_names = ['DIAG_CLEAN', 'DIAG_CRITICAL_SPIKE', 'DIAG_HIGHWAY_BOTTLENECK', 'DIAG_ANTAGONISTIC_PATH', 'DIAG_DEAD_WASTE', 'DIAG_LOCAL_NOISE']
pub const norm_class_names = ['NORM_HEALTHY', 'NORM_SUPPRESSED_DEAD', 'NORM_INVERTED_SIGN', 'NORM_EXPLODING_GAIN']
pub const unlock_class_names = ['UNLOCK_NONE', 'UNLOCK_GATE_CHOKED', 'UNLOCK_VOICE_ATTENUATED', 'UNLOCK_THINK_LOOP_BRAKE', 'UNLOCK_PRUNE_CANDIDATE']
pub const xinterf_class_names = ['XINTERF_ORTHOGONAL_CLEAN', 'XINTERF_CONSTRUCTIVE_AMPLIFY', 'XINTERF_DESTRUCTIVE_CANCEL']

pub struct WeightReaderModel {
pub:
	enc1_w            Tensor2D
	enc1_b            []f32
	enc2_w            Tensor2D
	enc2_b            []f32
	sq_proj_w         Tensor2D
	sq_proj_b         []f32
	unit_h_w          Tensor2D
	unit_h_b          []f32
	unit_out_w        Tensor2D
	unit_out_b        []f32
	mat_h_w           Tensor2D
	mat_h_b           []f32
	mat_out_w         Tensor2D
	mat_out_b         []f32
	pair_h_w          Tensor2D
	pair_h_b          []f32
	pair_out_w        Tensor2D
	pair_out_b        []f32
	trio_align_enc1_w Tensor2D
	trio_align_enc1_b []f32
	trio_align_enc2_w Tensor2D
	trio_align_enc2_b []f32
	trio_h_w          Tensor2D
	trio_h_b          []f32
	trio_out_w        Tensor2D
	trio_out_b        []f32
	attn_h_w          Tensor2D
	attn_h_b          []f32
	attn_out_w        Tensor2D
	attn_out_b        []f32
	diff_sub_w        Tensor2D
	diff_sub_b        []f32
	path_abs_proj_w   Tensor2D
	path_abs_proj_b   []f32
	path_demand_proj_w Tensor2D
	path_demand_proj_b []f32
	path_write_proj_w Tensor2D
	path_write_proj_b []f32
	path_demand_prop_w Tensor2D
	path_demand_prop_b []f32
	path_unit_h_w     Tensor2D
	path_unit_h_b     []f32
	path_unit_out_w   Tensor2D
	path_unit_out_b   []f32
	diag_h_w          Tensor2D
	diag_h_b          []f32
	diag_gate_a_w     Tensor2D
	diag_gate_a_b     []f32
	diag_gate_b_w     Tensor2D
	diag_gate_b_b     []f32
	diag_out_w        Tensor2D
	diag_out_b        []f32
	trio_cpl_proj_w   Tensor2D
	trio_cpl_proj_b   []f32
	norm_enc1_w       Tensor2D
	norm_enc1_b       []f32
	norm_out_w        Tensor2D
	norm_out_b        []f32
	unlock_h_w        Tensor2D
	unlock_h_b        []f32
	unlock_gate_a_w   Tensor2D
	unlock_gate_a_b   []f32
	unlock_gate_b_w   Tensor2D
	unlock_gate_b_b   []f32
	unlock_out_w      Tensor2D
	unlock_out_b      []f32
	path_signed_proj_w Tensor2D
	path_signed_proj_b []f32
	xinterf_h_w       Tensor2D
	xinterf_h_b       []f32
	xinterf_out_w     Tensor2D
	xinterf_out_b     []f32
	rx_out_w          Tensor2D
	rx_out_b          []f32
	full_reach_scale_w Tensor2D
	full_reach_scale_b []f32
}

pub struct MatrixReadResult {
pub:
	unit_classes   []int
	matrix_verdict int
	matrix_logits  []f32
}

pub struct PairReadResult {
pub:
	pair_classes []int
}

pub struct TrioReadResult {
pub:
	trio_classes []int
}

pub struct AttnReadResult {
pub:
	head_classes []int
	n_q_heads    int
	n_kv_heads   int
	head_dim     int
}

pub struct PathBlockResult {
pub:
	unit_classes []int
	mean_reach   f32
}

pub struct DebugBlockResult {
pub:
	unit_classes []int
	unit_logits  Tensor2D
	mean_reach   f32
}

pub struct NormReadResult {
pub:
	verdict      int
	elem_classes []int
}

pub struct UnlockResult {
pub:
	unit_classes []int
	unit_logits  Tensor2D
}

pub struct XInterfResult {
pub:
	verdict int
}

pub struct PrescribeResult {
pub:
	unit_classes []int
	unit_logits  Tensor2D
	margins      []f32
	rx           Tensor2D
}

pub struct UnitEdit {
pub:
	layer          int
	unit           int
	scale_gate     f32
	mix_up_to_gate f32
	scale_down     f32
}

pub fn load_weight_reader_model(path string) !WeightReaderModel {
	hdr := read_safetensors_header(path)!
	return WeightReaderModel{
		enc1_w: read_tensor_2d(path, hdr, 'enc1.w')!
		enc1_b: read_tensor_1d(path, hdr, 'enc1.b')!
		enc2_w: read_tensor_2d(path, hdr, 'enc2.w')!
		enc2_b: read_tensor_1d(path, hdr, 'enc2.b')!
		sq_proj_w: read_tensor_2d(path, hdr, 'sq_proj.w')!
		sq_proj_b: read_tensor_1d(path, hdr, 'sq_proj.b')!
		unit_h_w: read_tensor_2d(path, hdr, 'unit_h.w')!
		unit_h_b: read_tensor_1d(path, hdr, 'unit_h.b')!
		unit_out_w: read_tensor_2d(path, hdr, 'unit_out.w')!
		unit_out_b: read_tensor_1d(path, hdr, 'unit_out.b')!
		mat_h_w: read_tensor_2d(path, hdr, 'mat_h.w')!
		mat_h_b: read_tensor_1d(path, hdr, 'mat_h.b')!
		mat_out_w: read_tensor_2d(path, hdr, 'mat_out.w')!
		mat_out_b: read_tensor_1d(path, hdr, 'mat_out.b')!
		pair_h_w: read_tensor_2d(path, hdr, 'pair_h.w')!
		pair_h_b: read_tensor_1d(path, hdr, 'pair_h.b')!
		pair_out_w: read_tensor_2d(path, hdr, 'pair_out.w')!
		pair_out_b: read_tensor_1d(path, hdr, 'pair_out.b')!
		trio_align_enc1_w: read_tensor_2d(path, hdr, 'trio_align_enc1.w')!
		trio_align_enc1_b: read_tensor_1d(path, hdr, 'trio_align_enc1.b')!
		trio_align_enc2_w: read_tensor_2d(path, hdr, 'trio_align_enc2.w')!
		trio_align_enc2_b: read_tensor_1d(path, hdr, 'trio_align_enc2.b')!
		trio_h_w: read_tensor_2d(path, hdr, 'trio_h.w')!
		trio_h_b: read_tensor_1d(path, hdr, 'trio_h.b')!
		trio_out_w: read_tensor_2d(path, hdr, 'trio_out.w')!
		trio_out_b: read_tensor_1d(path, hdr, 'trio_out.b')!
		attn_h_w: read_tensor_2d(path, hdr, 'attn_h.w')!
		attn_h_b: read_tensor_1d(path, hdr, 'attn_h.b')!
		attn_out_w: read_tensor_2d(path, hdr, 'attn_out.w')!
		attn_out_b: read_tensor_1d(path, hdr, 'attn_out.b')!
		diff_sub_w: read_tensor_2d(path, hdr, 'diff_sub.w')!
		diff_sub_b: read_tensor_1d(path, hdr, 'diff_sub.b')!
		path_abs_proj_w: read_tensor_2d(path, hdr, 'path_abs_proj.w')!
		path_abs_proj_b: read_tensor_1d(path, hdr, 'path_abs_proj.b')!
		path_demand_proj_w: read_tensor_2d(path, hdr, 'path_demand_proj.w')!
		path_demand_proj_b: read_tensor_1d(path, hdr, 'path_demand_proj.b')!
		path_write_proj_w: read_tensor_2d(path, hdr, 'path_write_proj.w')!
		path_write_proj_b: read_tensor_1d(path, hdr, 'path_write_proj.b')!
		path_demand_prop_w: read_tensor_2d(path, hdr, 'path_demand_prop.w')!
		path_demand_prop_b: read_tensor_1d(path, hdr, 'path_demand_prop.b')!
		path_unit_h_w: read_tensor_2d(path, hdr, 'path_unit_h.w')!
		path_unit_h_b: read_tensor_1d(path, hdr, 'path_unit_h.b')!
		path_unit_out_w: read_tensor_2d(path, hdr, 'path_unit_out.w')!
		path_unit_out_b: read_tensor_1d(path, hdr, 'path_unit_out.b')!
		diag_h_w: read_tensor_2d(path, hdr, 'diag_h.w')!
		diag_h_b: read_tensor_1d(path, hdr, 'diag_h.b')!
		diag_gate_a_w: read_tensor_2d(path, hdr, 'diag_gate_a.w')!
		diag_gate_a_b: read_tensor_1d(path, hdr, 'diag_gate_a.b')!
		diag_gate_b_w: read_tensor_2d(path, hdr, 'diag_gate_b.w')!
		diag_gate_b_b: read_tensor_1d(path, hdr, 'diag_gate_b.b')!
		diag_out_w: read_tensor_2d(path, hdr, 'diag_out.w')!
		diag_out_b: read_tensor_1d(path, hdr, 'diag_out.b')!
		trio_cpl_proj_w: read_tensor_2d(path, hdr, 'trio_cpl_proj.w')!
		trio_cpl_proj_b: read_tensor_1d(path, hdr, 'trio_cpl_proj.b')!
		norm_enc1_w: read_tensor_2d(path, hdr, 'norm_enc1.w')!
		norm_enc1_b: read_tensor_1d(path, hdr, 'norm_enc1.b')!
		norm_out_w: read_tensor_2d(path, hdr, 'norm_out.w')!
		norm_out_b: read_tensor_1d(path, hdr, 'norm_out.b')!
		unlock_h_w: read_tensor_2d(path, hdr, 'unlock_h.w')!
		unlock_h_b: read_tensor_1d(path, hdr, 'unlock_h.b')!
		unlock_gate_a_w: read_tensor_2d(path, hdr, 'unlock_gate_a.w')!
		unlock_gate_a_b: read_tensor_1d(path, hdr, 'unlock_gate_a.b')!
		unlock_gate_b_w: read_tensor_2d(path, hdr, 'unlock_gate_b.w')!
		unlock_gate_b_b: read_tensor_1d(path, hdr, 'unlock_gate_b.b')!
		unlock_out_w: read_tensor_2d(path, hdr, 'unlock_out.w')!
		unlock_out_b: read_tensor_1d(path, hdr, 'unlock_out.b')!
		path_signed_proj_w: read_tensor_2d(path, hdr, 'path_signed_proj.w')!
		path_signed_proj_b: read_tensor_1d(path, hdr, 'path_signed_proj.b')!
		xinterf_h_w: read_tensor_2d(path, hdr, 'xinterf_h.w')!
		xinterf_h_b: read_tensor_1d(path, hdr, 'xinterf_h.b')!
		xinterf_out_w: read_tensor_2d(path, hdr, 'xinterf_out.w')!
		xinterf_out_b: read_tensor_1d(path, hdr, 'xinterf_out.b')!
		rx_out_w: read_tensor_2d(path, hdr, 'rx_out.w')!
		rx_out_b: read_tensor_1d(path, hdr, 'rx_out.b')!
		full_reach_scale_w: read_tensor_2d(path, hdr, 'full_reach_scale.w')!
		full_reach_scale_b: read_tensor_1d(path, hdr, 'full_reach_scale.b')!
	}
}

fn encode_raw_u(m &WeightReaderModel, target_in Tensor2D) Tensor2D {
	// Standard input RMSNorm makes the hand-written model scale-invariant across model sizes (0.6B..180B).
	target := rms_norm_tensor(target_in)
	// Row-chunked streaming batching over the exact same generic NN primitives.
	// Bit-identical to full-matrix pass, bounded peak memory.
	chunk_rows := 256
	d_u := 6
	mut u_data := []f32{len: target.rows * d_u}
	mut r0 := 0
	for r0 < target.rows {
		mut r1 := r0 + chunk_rows
		if r1 > target.rows {
			r1 = target.rows
		}
		rc := r1 - r0
		raw_in := Tensor2D{
			rows: rc * target.cols
			cols: 1
			data: unsafe { target.data[r0 * target.cols..r1 * target.cols] }
		}
		h1 := relu(linear(raw_in, m.enc1_w, m.enc1_b))
		h2_lin := linear(h1, m.enc2_w, m.enc2_b)
		sq_lin := linear(h1, m.sq_proj_w, m.sq_proj_b)
		sq_e := hadamard(sq_lin, sq_lin)
		h2 := concat_cols(h2_lin, sq_e)
		u_chunk := reduce_mean_cols(h2, rc, target.cols)
		for i in 0 .. u_chunk.data.len {
			u_data[r0 * d_u + i] = u_chunk.data[i]
		}
		r0 = r1
	}
	return Tensor2D{
		rows: target.rows
		cols: d_u
		data: u_data
	}
}

fn encode_units(m &WeightReaderModel, target Tensor2D) Tensor2D {
	u := encode_raw_u(m, target)
	g := reduce_mean_rows(u)
	ug := broadcast_concat(u, g)
	return relu(linear(ug, m.unit_h_w, m.unit_h_b))
}

fn encode_bilinear_align(m &WeightReaderModel, w_a_in Tensor2D, w_b_in Tensor2D) Tensor2D {
	w_a := rms_norm_tensor(w_a_in)
	w_b := rms_norm_tensor(w_b_in)
	// Row-chunked bilinear Hadamard interaction over raw tensors (H, D) -> (H, 2)
	chunk_rows := 256
	mut a_data := []f32{len: w_a.rows * 2}
	mut r0 := 0
	for r0 < w_a.rows {
		mut r1 := r0 + chunk_rows
		if r1 > w_a.rows {
			r1 = w_a.rows
		}
		rc := r1 - r0
		ta := Tensor2D{
			rows: rc * w_a.cols
			cols: 1
			data: unsafe { w_a.data[r0 * w_a.cols..r1 * w_a.cols] }
		}
		tb := Tensor2D{
			rows: rc * w_b.cols
			cols: 1
			data: unsafe { w_b.data[r0 * w_b.cols..r1 * w_b.cols] }
		}
		prod := hadamard(ta, tb)
		h1 := relu(linear(prod, m.trio_align_enc1_w, m.trio_align_enc1_b))
		h2 := linear(h1, m.trio_align_enc2_w, m.trio_align_enc2_b)
		pooled := reduce_mean_cols(h2, rc, w_a.cols)
		for i in 0 .. pooled.data.len {
			a_data[r0 * 2 + i] = pooled.data[i]
		}
		r0 = r1
	}
	return Tensor2D{
		rows: w_a.rows
		cols: 2
		data: a_data
	}
}

pub fn forward_matrix(m &WeightReaderModel, target Tensor2D) MatrixReadResult {
	uh := encode_units(m, target)
	uo := linear(uh, m.unit_out_w, m.unit_out_b)
	u_classes := argmax_rows(uo)
	uh_mean := reduce_mean_rows(uh)
	uo_mean := reduce_mean_rows(relu(uo))
	mat_in := concat_cols(uh_mean, uo_mean)
	mh := relu(linear(mat_in, m.mat_h_w, m.mat_h_b))
	mo := linear(mh, m.mat_out_w, m.mat_out_b)
	return MatrixReadResult{
		unit_classes: u_classes
		matrix_verdict: argmax_vec(mo.data)
		matrix_logits: mo.data
	}
}

pub fn forward_pair(m &WeightReaderModel, w_in Tensor2D, w_out Tensor2D) !PairReadResult {
	w_out_t := transpose_2d(w_out)
	if w_in.rows != w_out_t.rows {
		return error('pair hidden-axis mismatch: w_in.rows=${w_in.rows} vs w_out.cols=${w_out_t.rows}')
	}
	uh_in := encode_units(m, w_in)
	uh_out := encode_units(m, w_out_t)
	joined := concat_cols(uh_in, uh_out)
	ph := relu(linear(joined, m.pair_h_w, m.pair_h_b))
	po := linear(ph, m.pair_out_w, m.pair_out_b)
	return PairReadResult{
		pair_classes: argmax_rows(po)
	}
}

pub fn forward_trio(m &WeightReaderModel, w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D) !TrioReadResult {
	if w_gate.rows != w_up.rows || w_gate.cols != w_up.cols {
		return error('trio gate/up shape mismatch: [${w_gate.rows},${w_gate.cols}] vs [${w_up.rows},${w_up.cols}]')
	}
	w_down_t := transpose_2d(w_down)
	if w_gate.rows != w_down_t.rows {
		return error('trio hidden-axis mismatch: gate.rows=${w_gate.rows} vs down.cols=${w_down_t.rows}')
	}
	uh_g := encode_units(m, w_gate)
	uh_u := encode_units(m, w_up)
	uh_d := encode_units(m, w_down_t)
	align := encode_bilinear_align(m, w_gate, w_up)
	j1 := concat_cols(uh_g, uh_u)
	j2 := concat_cols(j1, uh_d)
	j3 := concat_cols(j2, align)
	th := relu(linear(j3, m.trio_h_w, m.trio_h_b))
	to := linear(th, m.trio_out_w, m.trio_out_b)
	return TrioReadResult{
		trio_classes: argmax_rows(to)
	}
}

fn encode_head_bilinear_gqa(m &WeightReaderModel, w_q_in Tensor2D, w_kv_in Tensor2D, n_q int, n_kv int, head_dim int) Tensor2D {
	w_q := rms_norm_tensor(w_q_in)
	w_kv := rms_norm_tensor(w_kv_in)
	// For each Q-head q paired with KV-head kv = q / (n_q / n_kv),
	// computes bilinear hadamard(W_q[q], W_kv[kv]) -> align_enc1/2 -> reduce_mean over (head_dim * d_model) -> (n_q, 2)
	d_model := w_q.cols
	rep := n_q / n_kv
	head_elems := head_dim * d_model
	mut out_data := []f32{len: n_q * 2}
	for q in 0 .. n_q {
		kv := q / rep
		q_off := q * head_elems
		kv_off := kv * head_elems
		tq := Tensor2D{
			rows: head_elems
			cols: 1
			data: unsafe { w_q.data[q_off..q_off + head_elems] }
		}
		tkv := Tensor2D{
			rows: head_elems
			cols: 1
			data: unsafe { w_kv.data[kv_off..kv_off + head_elems] }
		}
		prod := hadamard(tq, tkv)
		h1 := relu(linear(prod, m.trio_align_enc1_w, m.trio_align_enc1_b))
		h2 := linear(h1, m.trio_align_enc2_w, m.trio_align_enc2_b)
		pooled := reduce_mean_rows(h2)
		out_data[q * 2] = pooled.data[0]
		out_data[q * 2 + 1] = pooled.data[1]
	}
	return Tensor2D{
		rows: n_q
		cols: 2
		data: out_data
	}
}

pub fn forward_attn(m &WeightReaderModel, w_q Tensor2D, w_k Tensor2D, w_v Tensor2D, w_o Tensor2D, head_dim int) !AttnReadResult {
	w_o_t := transpose_2d(w_o)
	if w_q.rows != w_o_t.rows || w_q.cols != w_o_t.cols {
		return error('attn q/o shape mismatch: q=[${w_q.rows},${w_q.cols}] vs o^T=[${w_o_t.rows},${w_o_t.cols}]')
	}
	if w_k.rows != w_v.rows || w_k.cols != w_v.cols || w_k.cols != w_q.cols {
		return error('attn k/v shape mismatch: k=[${w_k.rows},${w_k.cols}] v=[${w_v.rows},${w_v.cols}] q_cols=${w_q.cols}')
	}
	if w_q.rows <= 0 || w_k.rows <= 0 || w_q.cols <= 0 {
		return error('attn empty weight matrix: q=[${w_q.rows},${w_q.cols}] k=[${w_k.rows},${w_k.cols}]')
	}
	if head_dim <= 0 || w_q.rows % head_dim != 0 || w_k.rows % head_dim != 0 {
		return error('attn head_dim=${head_dim} does not divide q_rows=${w_q.rows} or kv_rows=${w_k.rows}')
	}
	n_q := w_q.rows / head_dim
	n_kv := w_k.rows / head_dim
	if n_q <= 0 || n_kv <= 0 || n_q % n_kv != 0 {
		return error('attn GQA mismatch: n_q=${n_q} not divisible by n_kv=${n_kv}')
	}
	rep := n_q / n_kv
	hq := reduce_mean_cols(encode_units(m, w_q), n_q, head_dim)
	ho := reduce_mean_cols(encode_units(m, w_o_t), n_q, head_dim)
	hk := gqa_repeat_rows(reduce_mean_cols(encode_units(m, w_k), n_kv, head_dim), rep)
	hv := gqa_repeat_rows(reduce_mean_cols(encode_units(m, w_v), n_kv, head_dim), rep)
	qk_align := encode_head_bilinear_gqa(m, w_q, w_k, n_q, n_kv, head_dim)
	vo_align := encode_head_bilinear_gqa(m, w_o_t, w_v, n_q, n_kv, head_dim)
	j1 := concat_cols(hq, hk)
	j2 := concat_cols(j1, hv)
	j3 := concat_cols(j2, ho)
	j4 := concat_cols(j3, qk_align)
	j5 := concat_cols(j4, vo_align)
	ah := relu(linear(j5, m.attn_h_w, m.attn_h_b))
	ao := linear(ah, m.attn_out_w, m.attn_out_b)
	return AttnReadResult{
		head_classes: argmax_rows(ao)
		n_q_heads: n_q
		n_kv_heads: n_kv
		head_dim: head_dim
	}
}

pub fn forward_diff(m &WeightReaderModel, w_a Tensor2D, w_b Tensor2D) !MatrixReadResult {
	if w_a.rows != w_b.rows || w_a.cols != w_b.cols {
		return error('diff shape mismatch: [${w_a.rows},${w_a.cols}] vs [${w_b.rows},${w_b.cols}]')
	}
	// Neural subtraction via hand-written diff_sub.w = [+1, -1] (row-chunked for bounded memory)
	chunk_rows := 256
	mut delta_data := []f32{len: w_a.rows * w_a.cols}
	mut r0 := 0
	for r0 < w_a.rows {
		mut r1 := r0 + chunk_rows
		if r1 > w_a.rows {
			r1 = w_a.rows
		}
		rc := r1 - r0
		elems := rc * w_a.cols
		ta := Tensor2D{
			rows: elems
			cols: 1
			data: unsafe { w_a.data[r0 * w_a.cols..r1 * w_a.cols] }
		}
		tb := Tensor2D{
			rows: elems
			cols: 1
			data: unsafe { w_b.data[r0 * w_a.cols..r1 * w_a.cols] }
		}
		ab := concat_cols(ta, tb)
		d_chunk := linear(ab, m.diff_sub_w, m.diff_sub_b)
		for i in 0 .. elems {
			delta_data[r0 * w_a.cols + i] = d_chunk.data[i]
		}
		r0 = r1
	}
	delta := Tensor2D{
		rows: w_a.rows
		cols: w_a.cols
		data: delta_data
	}
	return forward_matrix(m, delta)
}

pub fn compute_read_demand(m &WeightReaderModel, w_in Tensor2D) Tensor2D {
	// w_in: (D_out, D_model) -> transpose -> (D_model, D_out) -> encode_raw_u -> (D_model, 1)
	u := encode_raw_u(m, transpose_2d(w_in))
	return linear(u, m.path_demand_proj_w, m.path_demand_proj_b)
}

pub fn propagate_demand(m &WeightReaderModel, demand_next Tensor2D, read_here Tensor2D) Tensor2D {
	return linear(concat_cols(demand_next, read_here), m.path_demand_prop_w, m.path_demand_prop_b)
}

pub fn forward_path_block(m &WeightReaderModel, w_out Tensor2D, demand_next Tensor2D) !PathBlockResult {
	// w_out: (D_model, H), demand_next: (D_model, 1)
	if w_out.rows != demand_next.rows {
		return error('path block mismatch: w_out.rows=${w_out.rows} vs demand.rows=${demand_next.rows}')
	}
	d_model := w_out.rows
	w_out_t := rms_norm_tensor(transpose_2d(w_out)) // (H, D_model)
	h_units := w_out_t.rows
	u_abs := linear(encode_raw_u(m, w_out_t), m.path_write_proj_w, m.path_write_proj_b) // (H, 1)

	// Row-chunked demand-weighted reach: mean_d(|W_out[d, h]| * demand_next[d])
	chunk_rows := 256
	mut reach_data := []f32{len: h_units}
	mut r0 := 0
	for r0 < h_units {
		mut r1 := r0 + chunk_rows
		if r1 > h_units {
			r1 = h_units
		}
		rc := r1 - r0
		raw_in := Tensor2D{
			rows: rc * d_model
			cols: 1
			data: unsafe { w_out_t.data[r0 * d_model..r1 * d_model] }
		}
		abs_chunk := linear(relu(linear(raw_in, m.enc1_w, m.enc1_b)), m.path_abs_proj_w, m.path_abs_proj_b)
		// Broadcast demand_next (d_model, 1) across rc rows
		mut dem_rep := []f32{len: rc * d_model}
		for i in 0 .. rc {
			off := i * d_model
			for d in 0 .. d_model {
				dem_rep[off + d] = demand_next.data[d]
			}
		}
		dem_t := Tensor2D{
			rows: rc * d_model
			cols: 1
			data: dem_rep
		}
		weighted := hadamard(abs_chunk, dem_t)
		pooled := reduce_mean_cols(weighted, rc, d_model)
		for i in 0 .. rc {
			reach_data[r0 + i] = pooled.data[i]
		}
		r0 = r1
	}
	reach := Tensor2D{
		rows: h_units
		cols: 1
		data: reach_data
	}
	g_u := reduce_mean_rows(u_abs)
	g_r := reduce_mean_rows(reach)
	feat := broadcast_concat(concat_cols(u_abs, reach), concat_cols(g_u, g_r))
	ph := relu(linear(feat, m.path_unit_h_w, m.path_unit_h_b))
	po := linear(ph, m.path_unit_out_w, m.path_unit_out_b)
	return PathBlockResult{
		unit_classes: argmax_rows(po)
		mean_reach: g_r.data[0]
	}
}

pub fn extract_trio_coupling_sig(m &WeightReaderModel, w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D) !Tensor2D {
	w_down_t := transpose_2d(w_down)
	uh_g := encode_units(m, w_gate)
	uh_u := encode_units(m, w_up)
	uh_d := encode_units(m, w_down_t)
	align := encode_bilinear_align(m, w_gate, w_up)
	j1 := concat_cols(uh_g, uh_u)
	j2 := concat_cols(j1, uh_d)
	j3 := concat_cols(j2, align)
	th := relu(linear(j3, m.trio_h_w, m.trio_h_b))
	return linear(th, m.trio_cpl_proj_w, m.trio_cpl_proj_b)
}

pub fn forward_debug_block(m &WeightReaderModel, w_out Tensor2D, demand_next Tensor2D, coupling_sig Tensor2D) !DebugBlockResult {
	// Fuses local unit_h (6) + path_unit_h (5) + coupling_sig (2) -> diag_h (6) -> diag_out (6)
	if w_out.rows != demand_next.rows {
		return error('debug block mismatch: w_out.rows=${w_out.rows} vs demand.rows=${demand_next.rows}')
	}
	d_model := w_out.rows
	w_out_t := rms_norm_tensor(transpose_2d(w_out)) // (H, D_model)
	h_units := w_out_t.rows
	if coupling_sig.rows != h_units || coupling_sig.cols != 2 {
		return error('debug coupling_sig shape mismatch: [${coupling_sig.rows},${coupling_sig.cols}] vs [${h_units},2]')
	}
	u_raw := encode_raw_u(m, w_out_t)
	g_raw := reduce_mean_rows(u_raw)
	u_local_h := relu(linear(broadcast_concat(u_raw, g_raw), m.unit_h_w, m.unit_h_b)) // (H, 6)
	u_abs := linear(u_raw, m.path_write_proj_w, m.path_write_proj_b) // (H, 1)

	chunk_rows := 256
	mut reach_data := []f32{len: h_units}
	mut r0 := 0
	for r0 < h_units {
		mut r1 := r0 + chunk_rows
		if r1 > h_units {
			r1 = h_units
		}
		rc := r1 - r0
		raw_in := Tensor2D{
			rows: rc * d_model
			cols: 1
			data: unsafe { w_out_t.data[r0 * d_model..r1 * d_model] }
		}
		abs_chunk := linear(relu(linear(raw_in, m.enc1_w, m.enc1_b)), m.path_abs_proj_w, m.path_abs_proj_b)
		mut dem_rep := []f32{len: rc * d_model}
		for i in 0 .. rc {
			off := i * d_model
			for d in 0 .. d_model {
				dem_rep[off + d] = demand_next.data[d]
			}
		}
		dem_t := Tensor2D{
			rows: rc * d_model
			cols: 1
			data: dem_rep
		}
		weighted := hadamard(abs_chunk, dem_t)
		pooled := reduce_mean_cols(weighted, rc, d_model)
		for i in 0 .. rc {
			reach_data[r0 + i] = pooled.data[i]
		}
		r0 = r1
	}
	reach := Tensor2D{
		rows: h_units
		cols: 1
		data: reach_data
	}
	g_u := reduce_mean_rows(u_abs)
	g_r := reduce_mean_rows(reach)
	pfeat := broadcast_concat(concat_cols(u_abs, reach), concat_cols(g_u, g_r))
	ph := relu(linear(pfeat, m.path_unit_h_w, m.path_unit_h_b)) // (H, 5)
	fused := concat_cols(concat_cols(u_local_h, ph), coupling_sig) // (H, 13)
	dh := relu(linear(fused, m.diag_h_w, m.diag_h_b))
	ga := linear(dh, m.diag_gate_a_w, m.diag_gate_a_b)
	gb := linear(dh, m.diag_gate_b_w, m.diag_gate_b_b)
	gates := hadamard(ga, gb)
	dout := linear(concat_cols(dh, gates), m.diag_out_w, m.diag_out_b)
	return DebugBlockResult{
		unit_classes: argmax_rows(dout)
		unit_logits: dout
		mean_reach: g_r.data[0]
	}
}

pub fn forward_debug_mlp(m &WeightReaderModel, w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D, demand_next Tensor2D) !DebugBlockResult {
	// True 3-factor end-to-end SwiGLU causal reach:
	//   full_reach[h] = u_gate[h] * u_up[h] * reach_down[h]
	if w_down.rows != demand_next.rows || w_gate.rows != w_down.cols || w_up.rows != w_down.cols {
		return error('debug_mlp shape mismatch')
	}
	d_model := w_down.rows
	w_down_t := rms_norm_tensor(transpose_2d(w_down))
	h_units := w_down_t.rows
	u_g := linear(encode_raw_u(m, w_gate), m.path_write_proj_w, m.path_write_proj_b) // (H, 1)
	u_u := linear(encode_raw_u(m, w_up), m.path_write_proj_w, m.path_write_proj_b) // (H, 1)
	in_gain := hadamard(u_g, u_u) // (H, 1)

	u_raw := encode_raw_u(m, w_down_t)
	g_raw := reduce_mean_rows(u_raw)
	u_local_h := relu(linear(broadcast_concat(u_raw, g_raw), m.unit_h_w, m.unit_h_b))
	u_abs := linear(u_raw, m.path_write_proj_w, m.path_write_proj_b)

	chunk_rows := 256
	mut reach_data := []f32{len: h_units}
	mut r0 := 0
	for r0 < h_units {
		mut r1 := r0 + chunk_rows
		if r1 > h_units {
			r1 = h_units
		}
		rc := r1 - r0
		raw_in := Tensor2D{
			rows: rc * d_model
			cols: 1
			data: unsafe { w_down_t.data[r0 * d_model..r1 * d_model] }
		}
		abs_chunk := linear(relu(linear(raw_in, m.enc1_w, m.enc1_b)), m.path_abs_proj_w, m.path_abs_proj_b)
		mut dem_rep := []f32{len: rc * d_model}
		for i in 0 .. rc {
			off := i * d_model
			for d in 0 .. d_model {
				dem_rep[off + d] = demand_next.data[d]
			}
		}
		weighted := hadamard(abs_chunk, Tensor2D{rows: rc * d_model, cols: 1, data: dem_rep})
		pooled := reduce_mean_cols(weighted, rc, d_model)
		for i in 0 .. rc {
			reach_data[r0 + i] = pooled.data[i]
		}
		r0 = r1
	}
	reach_down := Tensor2D{rows: h_units, cols: 1, data: reach_data}
	raw_full := hadamard(in_gain, reach_down)
	full_reach := linear(rms_norm_tensor(raw_full), m.full_reach_scale_w, m.full_reach_scale_b)
	g_u := reduce_mean_rows(u_abs)
	g_r := reduce_mean_rows(full_reach)
	pfeat := broadcast_concat(concat_cols(u_abs, full_reach), concat_cols(g_u, g_r))
	ph := relu(linear(pfeat, m.path_unit_h_w, m.path_unit_h_b))
	cpl := extract_trio_coupling_sig(m, w_gate, w_up, w_down)!
	fused := concat_cols(concat_cols(u_local_h, ph), cpl)
	dh := relu(linear(fused, m.diag_h_w, m.diag_h_b))
	ga := linear(dh, m.diag_gate_a_w, m.diag_gate_a_b)
	gb := linear(dh, m.diag_gate_b_w, m.diag_gate_b_b)
	gates := hadamard(ga, gb)
	dout := linear(concat_cols(dh, gates), m.diag_out_w, m.diag_out_b)
	return DebugBlockResult{
		unit_classes: argmax_rows(dout)
		unit_logits: dout
		mean_reach: reduce_mean_rows(raw_full).data[0]
	}
}

pub fn forward_norm(m &WeightReaderModel, gain []f32) NormReadResult {
	raw_in := Tensor2D{
		rows: gain.len
		cols: 1
		data: gain
	}
	h := relu(linear(raw_in, m.norm_enc1_w, m.norm_enc1_b))
	elem_out := linear(h, m.norm_out_w, m.norm_out_b)
	pooled := reduce_mean_rows(h)
	vec_out := linear(pooled, m.norm_out_w, m.norm_out_b)
	return NormReadResult{
		verdict: argmax_vec(vec_out.data)
		elem_classes: argmax_rows(elem_out)
	}
}

pub fn compute_signed_write(m &WeightReaderModel, w_out Tensor2D) Tensor2D {
	// w_out: (D_model, H) -> per-residual-channel signed write (D_model, 1)
	u := encode_raw_u(m, w_out)
	return linear(u, m.path_signed_proj_w, m.path_signed_proj_b)
}

pub fn forward_xinterf(m &WeightReaderModel, s_curr Tensor2D, s_next Tensor2D, demand Tensor2D) XInterfResult {
	prod := hadamard(hadamard(s_curr, s_next), demand)
	h1 := relu(linear(prod, m.trio_align_enc1_w, m.trio_align_enc1_b))
	h2 := linear(h1, m.trio_align_enc2_w, m.trio_align_enc2_b)
	pooled := reduce_mean_rows(h2)
	xh := relu(linear(pooled, m.xinterf_h_w, m.xinterf_h_b))
	xo := linear(xh, m.xinterf_out_w, m.xinterf_out_b)
	return XInterfResult{
		verdict: argmax_vec(xo.data)
	}
}

pub fn forward_unlock_mlp(m &WeightReaderModel, w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D, demand_next Tensor2D) !UnlockResult {
	if w_gate.rows != w_up.rows || w_gate.cols != w_up.cols {
		return error('unlock gate/up mismatch')
	}
	d_model := w_down.rows
	w_down_t := rms_norm_tensor(transpose_2d(w_down))
	h_units := w_down_t.rows
	if h_units != w_gate.rows || d_model != demand_next.rows {
		return error('unlock hidden/demand mismatch')
	}
	u_g_raw := encode_raw_u(m, w_gate)
	u_u_raw := encode_raw_u(m, w_up)
	u_d_raw := encode_raw_u(m, w_down_t)
	g_g := reduce_mean_rows(u_g_raw)
	g_u := reduce_mean_rows(u_u_raw)
	g_d := reduce_mean_rows(u_d_raw)
	uh_g := relu(linear(broadcast_concat(u_g_raw, g_g), m.unit_h_w, m.unit_h_b))
	uh_u := relu(linear(broadcast_concat(u_u_raw, g_u), m.unit_h_w, m.unit_h_b))
	uh_d := relu(linear(broadcast_concat(u_d_raw, g_d), m.unit_h_w, m.unit_h_b))
	align := encode_bilinear_align(m, w_gate, w_up)
	th := relu(linear(concat_cols(concat_cols(concat_cols(uh_g, uh_u), uh_d), align), m.trio_h_w, m.trio_h_b))

	// Path reach for w_down_t
	u_g_abs := linear(u_g_raw, m.path_write_proj_w, m.path_write_proj_b)
	u_u_abs := linear(u_u_raw, m.path_write_proj_w, m.path_write_proj_b)
	u_d_abs := linear(u_d_raw, m.path_write_proj_w, m.path_write_proj_b)
	chunk_rows := 256
	mut reach_data := []f32{len: h_units}
	mut r0 := 0
	for r0 < h_units {
		mut r1 := r0 + chunk_rows
		if r1 > h_units {
			r1 = h_units
		}
		rc := r1 - r0
		raw_in := Tensor2D{
			rows: rc * d_model
			cols: 1
			data: unsafe { w_down_t.data[r0 * d_model..r1 * d_model] }
		}
		abs_chunk := linear(relu(linear(raw_in, m.enc1_w, m.enc1_b)), m.path_abs_proj_w, m.path_abs_proj_b)
		mut dem_rep := []f32{len: rc * d_model}
		for i in 0 .. rc {
			off := i * d_model
			for d in 0 .. d_model {
				dem_rep[off + d] = demand_next.data[d]
			}
		}
		weighted := hadamard(abs_chunk, Tensor2D{rows: rc * d_model, cols: 1, data: dem_rep})
		pooled := reduce_mean_cols(weighted, rc, d_model)
		for i in 0 .. rc {
			reach_data[r0 + i] = pooled.data[i]
		}
		r0 = r1
	}
	reach := Tensor2D{rows: h_units, cols: 1, data: reach_data}
	g_ud := reduce_mean_rows(u_d_abs)
	g_r := reduce_mean_rows(reach)
	ph := relu(linear(broadcast_concat(concat_cols(u_d_abs, reach), concat_cols(g_ud, g_r)), m.path_unit_h_w, m.path_unit_h_b))

	// Assemble 8-D input per hidden unit strictly from neural layer outputs
	mut uin := []f32{len: h_units * 8}
	for i in 0 .. h_units {
		off := i * 8
		uin[off + 0] = u_g_abs.data[i]
		uin[off + 1] = u_u_abs.data[i]
		uin[off + 2] = u_d_abs.data[i]
		uin[off + 3] = th.data[i * 6 + 3] // pos_align
		uin[off + 4] = th.data[i * 6 + 4] // neg_align
		uin[off + 5] = ph.data[i * 5 + 3] // is_live_path
		uin[off + 6] = ph.data[i * 5 + 0] + ph.data[i * 5 + 1] // dead_write + dead_reach
		uin[off + 7] = uh_d.data[i * 6 + 3] + uh_d.data[i * 6 + 2] // SPIKE_SIG + DOMINANT_SIG
	}
	uh := relu(linear(Tensor2D{rows: h_units, cols: 8, data: uin}, m.unlock_h_w, m.unlock_h_b))
	uga := linear(uh, m.unlock_gate_a_w, m.unlock_gate_a_b)
	ugb := linear(uh, m.unlock_gate_b_w, m.unlock_gate_b_b)
	ugates := hadamard(uga, ugb)
	uout := linear(concat_cols(uh, ugates), m.unlock_out_w, m.unlock_out_b)
	return UnlockResult{
		unit_classes: argmax_rows(uout)
		unit_logits: uout
	}
}

pub fn forward_prescribe_mlp(m &WeightReaderModel, w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D, demand_next Tensor2D) !PrescribeResult {
	ru := forward_unlock_mlp(m, w_gate, w_up, w_down, demand_next)!
	margins := logit_margins(ru.unit_logits)
	h := ru.unit_classes.len
	mut oh := []f32{len: h * 5}
	for i, c in ru.unit_classes {
		if c >= 0 && c < 5 {
			oh[i * 5 + c] = 1.0
		}
	}
	rx := linear(Tensor2D{rows: h, cols: 5, data: oh}, m.rx_out_w, m.rx_out_b)
	return PrescribeResult{
		unit_classes: ru.unit_classes
		unit_logits: ru.unit_logits
		margins: margins
		rx: rx
	}
}

pub fn apply_mlp_prescription(w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D, rx Tensor2D, only_units []int) (Tensor2D, Tensor2D, Tensor2D) {
	mut ng := Tensor2D{rows: w_gate.rows, cols: w_gate.cols, data: w_gate.data.clone()}
	nu := Tensor2D{rows: w_up.rows, cols: w_up.cols, data: w_up.data.clone()}
	mut nd := Tensor2D{rows: w_down.rows, cols: w_down.cols, data: w_down.data.clone()}
	mut mask := map[int]bool{}
	for u in only_units {
		mask[u] = true
	}
	use_mask := only_units.len > 0
	for h in 0 .. w_gate.rows {
		if use_mask && !(h in mask) {
			continue
		}
		sg := rx.data[h * 3 + 0]
		mu := rx.data[h * 3 + 1]
		sd := rx.data[h * 3 + 2]
		if sg != 1.0 || mu != 0.0 {
			off := h * w_gate.cols
			for c in 0 .. w_gate.cols {
				ng.data[off + c] = sg * w_gate.data[off + c] + mu * w_up.data[off + c]
			}
		}
		if sd != 1.0 {
			for r in 0 .. w_down.rows {
				nd.data[r * w_down.cols + h] = sd * w_down.data[r * w_down.cols + h]
			}
		}
	}
	return ng, nu, nd
}

pub fn eval_swiglu_readout(x Tensor2D, w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D, w_readout Tensor2D) Tensor2D {
	z_g := []f32{len: w_gate.rows}
	z_u := []f32{len: w_up.rows}
	z_d := []f32{len: w_down.rows}
	z_r := []f32{len: w_readout.rows}
	h := hadamard(silu(linear(x, w_gate, z_g)), linear(x, w_up, z_u))
	y := linear(h, w_down, z_d)
	return linear(y, w_readout, z_r)
}

pub fn eval_swiglu_readout_patched(x Tensor2D, w_gate Tensor2D, w_up Tensor2D, w_down Tensor2D, w_readout Tensor2D, patch []UnitEdit) Tensor2D {
	// Per-call ephemeral weight adaptation: base weights stay 100% immutable!
	z_g := []f32{len: w_gate.rows}
	z_u := []f32{len: w_up.rows}
	z_d := []f32{len: w_down.rows}
	z_r := []f32{len: w_readout.rows}
	g_lin := linear(x, w_gate, z_g)
	u_lin := linear(x, w_up, z_u)
	mut g_eff := Tensor2D{rows: g_lin.rows, cols: g_lin.cols, data: g_lin.data.clone()}
	if patch.len > 0 {
		for e in patch {
			if e.unit < 0 || e.unit >= g_eff.cols {
				continue
			}
			for r in 0 .. g_eff.rows {
				idx := r * g_eff.cols + e.unit
				g_eff.data[idx] = e.scale_gate * g_lin.data[idx] + e.mix_up_to_gate * u_lin.data[idx]
			}
		}
	}
	mut h := hadamard(silu(g_eff), u_lin)
	if patch.len > 0 {
		for e in patch {
			if e.unit < 0 || e.unit >= h.cols || e.scale_down == 1.0 {
				continue
			}
			for r in 0 .. h.rows {
				h.data[r * h.cols + e.unit] *= e.scale_down
			}
		}
	}
	y := linear(h, w_down, z_d)
	return linear(y, w_readout, z_r)
}
