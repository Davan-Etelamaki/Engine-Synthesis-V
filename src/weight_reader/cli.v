module weight_reader

import loader
import os
import substrate

fn is_float_dtype(dt string) bool {
	return dt == 'F32' || dt == 'BF16' || dt == 'F16'
}

pub fn run_weight_author(out_path string) ! {
	author_weight_reader_v1(out_path)!
	println('WEIGHT_READER_AUTHORED path=${out_path}')
}

pub fn run_weight_translate_exl3(in_path string, out_path string) ! {
	if out_path.to_lower().ends_with('.q4bin') {
		translate_exl3_to_q4bin(in_path, out_path)!
		return
	}
	translate_exl3_to_safetensors(in_path, out_path)!
}

pub struct WeightSelftestReport {
pub:
	model_path    string
	damped_len    int
	damped_0      f64
	ref_q_mse     f64
	ref_q_rtn_mse f64
	bridged_len   int
	bridged_last  u32
	ple_hits      u64
	shuf_id       u32
}

pub fn run_weight_selftest(model_path string) ! {
	rep := run_weight_selftest_report(model_path)!
	println('ENGINE_SYNTHESIS_WEIGHT_READER_SELFTEST PASS (clean=OK dead=OK sabotage=CAUGHT damped=${rep.damped_len}:${rep.damped_0:.4f} ref_mse=${rep.ref_q_mse:.6f}<=${rep.ref_q_rtn_mse:.6f} bridged=${rep.bridged_len}:${rep.bridged_last} ple_hits=${rep.ple_hits} shuf=${rep.shuf_id} model=${rep.model_path})')
}

pub fn run_weight_selftest_report(model_path string) !WeightSelftestReport {
	m := load_weight_reader_model(model_path)!
	mut clean_data := []f32{len: 16 * 16}
	for i in 0 .. clean_data.len {
		clean_data[i] = f32(((i * 37) % 19) - 9) * f32(0.01)
	}
	t_clean := Tensor2D{rows: 16, cols: 16, data: clean_data}
	r_clean := forward_matrix(&m, t_clean)
	if r_clean.matrix_verdict != 0 {
		return error('weight_reader selftest: clean matrix misclassified as ${r_clean.matrix_verdict}')
	}
	mut dead_data := []f32{len: 16 * 16}
	t_dead := Tensor2D{rows: 16, cols: 16, data: dead_data}
	r_dead := forward_matrix(&m, t_dead)
	if r_dead.unit_classes[0] != 1 {
		return error('weight_reader selftest: dead unit misclassified as ${r_dead.unit_classes[0]}')
	}
	// Weight sabotage proof: zeroed model weights must collapse discrimination
	sab := WeightReaderModel{
		...m
		unit_out_w: Tensor2D{
			rows: m.unit_out_w.rows
			cols: m.unit_out_w.cols
			data: []f32{len: m.unit_out_w.data.len}
		}
		unit_out_b: []f32{len: m.unit_out_b.len}
	}
	r_sab := forward_matrix(&sab, t_dead)
	if r_sab.unit_classes[0] == 1 {
		return error('weight_reader selftest: sabotage NOT caught')
	}
	// Live exercise of all 16 public weight_reader functions
	pr_pair := forward_pair(&m, t_clean, t_clean)!
	if pr_pair.pair_classes.len != 16 {
		return error('weight_reader selftest: forward_pair len=${pr_pair.pair_classes.len}')
	}
	pr_trio := forward_trio(&m, t_clean, t_clean, t_clean)!
	if pr_trio.trio_classes.len != 16 {
		return error('weight_reader selftest: forward_trio len=${pr_trio.trio_classes.len}')
	}
	pr_attn := forward_attn(&m, t_clean, t_clean, t_clean, t_clean, 4)!
	if pr_attn.head_classes.len != 4 || pr_attn.n_q_heads != 4 || pr_attn.head_dim != 4 {
		return error('weight_reader selftest: forward_attn heads=${pr_attn.head_classes.len}')
	}
	pr_diff := forward_diff(&m, t_clean, t_dead)!
	if pr_diff.unit_classes.len != 16 {
		return error('weight_reader selftest: forward_diff len=${pr_diff.unit_classes.len}')
	}
	demand := compute_read_demand(&m, t_clean)
	pr_path := forward_path_block(&m, t_clean, demand)!
	if pr_path.unit_classes.len != 16 {
		return error('weight_reader selftest: forward_path_block len=${pr_path.unit_classes.len}')
	}
	coupling_sig := Tensor2D{
		rows: 16
		cols: 2
		data: []f32{len: 32, init: f32(0.05)}
	}
	pr_dbg_blk := forward_debug_block(&m, t_clean, demand, coupling_sig)!
	if pr_dbg_blk.unit_classes.len != 16 {
		return error('weight_reader selftest: forward_debug_block len=${pr_dbg_blk.unit_classes.len}')
	}
	pr_dbg_mlp := forward_debug_mlp(&m, t_clean, t_clean, t_clean, demand)!
	if pr_dbg_mlp.unit_classes.len != 16 {
		return error('weight_reader selftest: forward_debug_mlp len=${pr_dbg_mlp.unit_classes.len}')
	}
	pr_norm := forward_norm(&m, []f32{len: 16, init: f32(1.0)})
	if pr_norm.elem_classes.len != 16 || pr_norm.verdict < 0
		|| pr_norm.verdict >= norm_class_names.len {
		return error('weight_reader selftest: forward_norm verdict=${pr_norm.verdict}')
	}
	sw := compute_signed_write(&m, t_clean)
	if sw.rows != 16 || sw.cols != 1 {
		return error('weight_reader selftest: compute_signed_write shape=[${sw.rows},${sw.cols}]')
	}
	xi := forward_xinterf(&m, sw, sw, demand)
	if xi.verdict < 0 || xi.verdict >= xinterf_class_names.len {
		return error('weight_reader selftest: forward_xinterf verdict=${xi.verdict}')
	}
	rx := Tensor2D{
		rows: 16
		cols: 3
		data: []f32{len: 16 * 3, init: f32(1.0)}
	}
	pg, pu, pd := apply_mlp_prescription(t_clean, t_clean, t_clean, rx, [0])
	if pg.rows != 16 || pu.rows != 16 || pd.rows != 16 {
		return error('weight_reader selftest: apply_mlp_prescription rows mismatch')
	}
	ro := eval_swiglu_readout(t_clean, t_clean, t_clean, t_clean, t_clean)
	ro_p := eval_swiglu_readout_patched(t_clean, t_clean, t_clean, t_clean, t_clean, [
		UnitEdit{
			layer: 0
			unit: 0
			scale_gate: 1.0
			mix_up_to_gate: 0.0
			scale_down: 1.0
		},
	])
	if ro.rows != 16 || ro.cols != 16 || ro_p.rows != 16 || ro_p.cols != 16 {
		return error('weight_reader selftest: eval_swiglu_readout shape mismatch')
	}
	if l2_diff_rms(ro, ro_p) > f32(1e-5) {
		return error('weight_reader selftest: l2_diff_rms identity patch mismatch')
	}
	if l2_diff_rms(t_clean, t_dead) <= f32(0.0) {
		return error('weight_reader selftest: l2_diff_rms clean vs dead must be > 0')
	}
	if tensor_checksum(t_clean) != tensor_checksum(t_clean)
		|| tensor_checksum(t_clean) == tensor_checksum(t_dead) {
		return error('weight_reader selftest: tensor_checksum invariant failed')
	}
	tmp_idx := '/tmp/es_wr_selftest_idx_${os.getpid()}.json'
	write_safetensors_index(tmp_idx, {
		'w': 'shard.safetensors'
	})!
	idx_body := os.read_file(tmp_idx)!
	os.rm(tmp_idx)!
	if !idx_body.contains('shard.safetensors') {
		return error('weight_reader selftest: write_safetensors_index missing entry')
	}
	col_seek := calc_quant_column_block_offset(64, 2, 35, 64, 32, 18)!
	if col_seek.byte_offset != 64 + 5 * 18 || col_seek.elem_in_block != 3 {
		return error('weight_reader selftest: calc_quant_column_block_offset mismatch')
	}
	damped := loader.ridge_damped_expert_imatrix([1.0, 2.0], [3.0, 4.0], 2.0, 1.0, 2.0)!
	if damped.len != 2 {
		return error('weight_reader selftest: ridge_damped_expert_imatrix len mismatch')
	}
	ref_q := loader.refine_fp16_scale_coord([f32(-0.7), f32(0.15), f32(0.45), f32(0.95)], []f64{}, 7)!
	if ref_q.refined_mse > ref_q.rtn_mse {
		return error('weight_reader selftest: refine_fp16_scale_coord regressed MSE')
	}
	swiglu_s := loader.analytical_swiglu_moment_score(1.0, 1.0, 0.25, 1.0)!
	if swiglu_s.sensitivity <= 0.0 {
		return error('weight_reader selftest: analytical_swiglu_moment_score non-positive')
	}
	mut w_lora := [f32(1.0), 2.0, 3.0, 4.0]
	loader.apply_lora_delta_fp32_shard(mut w_lora, [f32(1.0), 2.0], [f32(0.5), 1.0], 2, 2, 1, f32(1.0))!
	if w_lora[0] < f32(1.49) || w_lora[0] > f32(1.51) {
		return error('weight_reader selftest: apply_lora_delta_fp32_shard mismatch')
	}
	mut ple_cache := substrate.new_ple_hot_row_cache(8, 2)!
	defer {
		ple_cache.free()
	}
	if !ple_cache.insert(42, [f32(1.25), f32(-0.75)]) {
		return error('weight_reader selftest: ple_hot_row_cache insert failed')
	}
	mut ple_out := []f32{len: 2}
	if !ple_cache.lookup(42, mut ple_out) || ple_out[0] != f32(1.25) {
		return error('weight_reader selftest: ple_hot_row_cache lookup failed')
	}
	ple_hits, _ := ple_cache.stats()
	if ple_hits != 1 {
		return error('weight_reader selftest: ple_hot_row_cache stats mismatch')
	}
	bridged := substrate.bridge_post_think_context([u32(1), 2, 99, 50, 100, 3], 99, 100, .prompt_anchored)
	if bridged.len != 3 || bridged[2] != 3 {
		return error('weight_reader selftest: bridge_post_think_context mismatch')
	}
	if substrate.rectified_smooth_step_gate(-10.0, 0.0, 1.0) != 0.0
		|| substrate.masked_post_sigmoid_gate(0.0, 1e-3, 1.0, 1e-4) != 0.0 {
		return error('weight_reader selftest: smooth-step or post-sigmoid guard failed')
	}
	shuf := substrate.shuffle_in_bucket_id(7, 16, 12345)
	if shuf >= 16 {
		return error('weight_reader selftest: shuffle_in_bucket_id escaped bucket')
	}
	return WeightSelftestReport{
		model_path:    model_path
		damped_len:    damped.len
		damped_0:      damped[0]
		ref_q_mse:     ref_q.refined_mse
		ref_q_rtn_mse: ref_q.rtn_mse
		bridged_len:   bridged.len
		bridged_last:  bridged[bridged.len - 1]
		ple_hits:      ple_hits
		shuf_id:       shuf
	}
}

pub fn run_weight_export_patch(model_path string, target_path string, out_path string, top_k int) ! {
	m := load_weight_reader_model(model_path)!
	store := open_safetensors_store(target_path)!
	mut layer_pfx := 'layers.'
	if store.has_tensor('model.language_model.layers.0.mlp.down_proj.weight') {
		layer_pfx = 'model.language_model.layers.'
	} else if store.has_tensor('model.layers.0.mlp.down_proj.weight') {
		layer_pfx = 'model.layers.'
	}
	mut n_layers := 0
	for {
		if store.has_tensor('${layer_pfx}${n_layers}.mlp.down_proj.weight') {
			n_layers++
		} else {
			break
		}
	}
	if n_layers == 0 {
		return error('weight-export-patch: no ${layer_pfx}<N>.mlp.down_proj.weight found in ${target_path}')
	}
	mut readout_name := ''
	for cand in ['lm_head.weight', 'model.language_model.embed_tokens.weight', 'model.embed_tokens.weight'] {
		if store.has_tensor(cand) {
			readout_name = cand
			break
		}
	}
	if readout_name == '' {
		return error('weight-export-patch: no readout tensor found in ${target_path}')
	}
	w_readout := store.read_tensor_2d(readout_name)!
	mut demand := compute_read_demand(&m, w_readout)
	mut edit_lines := []string{}
	for li := n_layers - 1; li >= 0; li-- {
		pfx := '${layer_pfx}${li}'
		w_gate := store.read_tensor_2d('${pfx}.mlp.gate_proj.weight')!
		w_up := store.read_tensor_2d('${pfx}.mlp.up_proj.weight')!
		w_down := store.read_tensor_2d('${pfx}.mlp.down_proj.weight')!
		pr := forward_prescribe_mlp(&m, w_gate, w_up, w_down, demand)!
		for cls in [3, 1, 2] {
			idxs := topk_indices_for_class(pr.unit_logits, pr.unit_classes, cls, top_k)
			cname := unlock_class_names[cls]
			for u in idxs {
				sg := pr.rx.data[u * 3 + 0]
				mug := pr.rx.data[u * 3 + 1]
				sd := pr.rx.data[u * 3 + 2]
				edit_lines << '    {"layer": ${li}, "unit": ${u}, "class": "${cname}", "margin": ${pr.margins[u]:.4f}, "scale_gate": ${sg:.4f}, "mix_up_to_gate": ${mug:.4f}, "scale_down": ${sd:.4f}}'
			}
		}
		demand = propagate_demand(&m, demand, compute_read_demand(&m, w_up))
	}
	body := '{\n  "model": "${model_path}",\n  "target": "${target_path}",\n  "layers": ${n_layers},\n  "edits": [\n${edit_lines.join(",\n")}\n  ]\n}\n'
	os.write_file(out_path, body)!
	println('ENGINE_SYNTHESIS_EXPORT_PATCH out=${out_path} layers=${n_layers} total_edits=${edit_lines.len}')
}
