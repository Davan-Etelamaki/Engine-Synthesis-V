// Scope: Behavioral unit tests for weight_reader forward heads and GSM8K HTTP bench validation.
// Targets: forward_matrix, forward_pair, forward_trio, forward_attn, forward_diff, forward_path_block,
//          forward_debug_block, forward_debug_mlp, forward_norm, forward_xinterf, forward_unlock_mlp,
//          forward_prescribe_mlp, and run_http_bench_gsm8k.
// Invariants: valid class bounds, exact authored verdicts on canonical inputs, shape error rejections.
module weight_reader

import math
import os

fn forward_pair_err(m &WeightReaderModel, w_in Tensor2D, w_out Tensor2D) string {
	forward_pair(m, w_in, w_out) or { return err.msg() }
	return ''
}

fn forward_trio_err(m &WeightReaderModel, w_g Tensor2D, w_u Tensor2D, w_d Tensor2D) string {
	forward_trio(m, w_g, w_u, w_d) or { return err.msg() }
	return ''
}

fn forward_attn_err(m &WeightReaderModel, w_q Tensor2D, w_k Tensor2D, w_v Tensor2D, w_o Tensor2D, hd int) string {
	forward_attn(m, w_q, w_k, w_v, w_o, hd) or { return err.msg() }
	return ''
}

fn forward_diff_err(m &WeightReaderModel, a Tensor2D, b Tensor2D) string {
	forward_diff(m, a, b) or { return err.msg() }
	return ''
}

fn forward_path_err(m &WeightReaderModel, w_out Tensor2D, dem Tensor2D) string {
	forward_path_block(m, w_out, dem) or { return err.msg() }
	return ''
}

fn forward_dbg_blk_err(m &WeightReaderModel, w_out Tensor2D, dem Tensor2D, cpl Tensor2D) string {
	forward_debug_block(m, w_out, dem, cpl) or { return err.msg() }
	return ''
}

fn forward_dbg_mlp_err(m &WeightReaderModel, w_g Tensor2D, w_u Tensor2D, w_d Tensor2D, dem Tensor2D) string {
	forward_debug_mlp(m, w_g, w_u, w_d, dem) or { return err.msg() }
	return ''
}

fn forward_unlock_err(m &WeightReaderModel, w_g Tensor2D, w_u Tensor2D, w_d Tensor2D, dem Tensor2D) string {
	forward_unlock_mlp(m, w_g, w_u, w_d, dem) or { return err.msg() }
	return ''
}

fn run_http_bench_err(url string, model_name string, gsm8k_path string, patch_path string, n int, max_tok int) string {
	run_http_bench_gsm8k(url, model_name, gsm8k_path, patch_path, n, max_tok) or { return err.msg() }
	return ''
}

fn make_synth_matrix(rows int, cols int, seed int) Tensor2D {
	mut data := []f32{len: rows * cols}
	for i in 0 .. data.len {
		data[i] = f32(((i * 37 + seed * 17) % 19) - 9) * f32(0.01)
	}
	return Tensor2D{rows: rows, cols: cols, data: data}
}

fn load_fwd_model(tag string) (string, WeightReaderModel) {
	path := os.join_path(os.temp_dir(), 'es_wr_fwd_${tag}_${os.getpid()}.safetensors')
	author_weight_reader_v1(path) or { panic(err) }
	m := load_weight_reader_model(path) or { panic(err) }
	return path, m
}

fn test_forward_matrix_pair_trio_diff_and_attn() {
	path, m := load_fwd_model('core')
	defer {
		os.rm(path) or {}
	}

	clean := make_synth_matrix(16, 16, 0)
	dead := Tensor2D{rows: 16, cols: 16, data: []f32{len: 256}}

	// forward_matrix: clean=HEALTHY_BALANCED(0), dead=COLLAPSED_ZERO(3) and unit DEAD(1)
	rm_clean := forward_matrix(&m, clean)
	assert rm_clean.matrix_verdict == 0
	assert rm_clean.unit_classes.len == 16
	assert rm_clean.matrix_logits.len == matrix_verdict_names.len

	rm_dead := forward_matrix(&m, dead)
	assert rm_dead.unit_classes[0] == 1
	assert rm_dead.matrix_verdict == 1 || rm_dead.matrix_verdict == 3

	// forward_pair: rectangular (h=12, d=8), dead->BOTH_DEAD(1), mismatch errors
	p_in := make_synth_matrix(12, 8, 1)
	p_out := make_synth_matrix(8, 12, 2)
	rp := forward_pair(&m, p_in, p_out) or { panic(err) }
	assert rp.pair_classes.len == 12
	for c in rp.pair_classes {
		assert c >= 0 && c < pair_class_names.len
	}
	rp_dead := forward_pair(&m, Tensor2D{rows: 12, cols: 8, data: []f32{len: 96}}, Tensor2D{rows: 8, cols: 12, data: []f32{len: 96}}) or { panic(err) }
	assert rp_dead.pair_classes[0] == 1
	assert forward_pair_err(&m, p_in, make_synth_matrix(8, 10, 0)).contains('mismatch')

	// forward_trio: rectangular (h=12, d=8), mismatch errors
	w_g := make_synth_matrix(12, 8, 3)
	w_u := make_synth_matrix(12, 8, 3)
	w_d := make_synth_matrix(8, 12, 4)
	rt := forward_trio(&m, w_g, w_u, w_d) or { panic(err) }
	assert rt.trio_classes.len == 12
	for c in rt.trio_classes {
		assert c >= 0 && c < trio_class_names.len
	}
	assert forward_trio_err(&m, w_g, make_synth_matrix(10, 8, 0), w_d).contains('gate/up')
	assert forward_trio_err(&m, w_g, w_u, make_synth_matrix(8, 10, 0)).contains('hidden-axis')

	// forward_diff: self-diff is dead; diff against zero matches forward_matrix
	rd_self := forward_diff(&m, clean, clean) or { panic(err) }
	assert rd_self.unit_classes[0] == 1
	rd_zero := forward_diff(&m, clean, dead) or { panic(err) }
	assert rd_zero.matrix_verdict == rm_clean.matrix_verdict
	assert forward_diff_err(&m, clean, make_synth_matrix(8, 8, 0)).contains('mismatch')

	// forward_attn: GQA 4 Q / 2 KV heads, head_dim=4, d_model=8
	w_q := make_synth_matrix(16, 8, 5)
	w_k := make_synth_matrix(8, 8, 6)
	w_v := make_synth_matrix(8, 8, 7)
	w_o := make_synth_matrix(8, 16, 8)
	ra := forward_attn(&m, w_q, w_k, w_v, w_o, 4) or { panic(err) }
	assert ra.n_q_heads == 4 && ra.n_kv_heads == 2 && ra.head_dim == 4
	assert ra.head_classes.len == 4
	for c in ra.head_classes {
		assert c >= 0 && c < attn_class_names.len
	}
	assert forward_attn_err(&m, w_q, w_k, w_v, make_synth_matrix(8, 12, 0), 4).contains('q/o')
	assert forward_attn_err(&m, w_q, w_k, make_synth_matrix(12, 8, 0), w_o, 4).contains('k/v')
	assert forward_attn_err(&m, w_q, w_k, w_v, w_o, 3).contains('head_dim')
	assert forward_attn_err(&m, make_synth_matrix(12, 8, 0), w_k, w_v, make_synth_matrix(8, 12, 0), 4).contains('GQA')
}

fn test_forward_path_debug_norm_xinterf_unlock_and_prescribe() {
	path, m := load_fwd_model('diag')
	defer {
		os.rm(path) or {}
	}

	w_g := make_synth_matrix(12, 8, 1)
	w_u := make_synth_matrix(12, 8, 2)
	w_d := make_synth_matrix(8, 12, 3)
	dem := compute_read_demand(&m, make_synth_matrix(10, 8, 4))
	dem_zero := Tensor2D{rows: 8, cols: 1, data: []f32{len: 8}}

	// forward_path_block
	pb := forward_path_block(&m, w_d, dem) or { panic(err) }
	assert pb.unit_classes.len == 12
	for c in pb.unit_classes {
		assert c >= 0 && c < path_class_names.len
	}
	pb_z := forward_path_block(&m, w_d, dem_zero) or { panic(err) }
	assert pb_z.mean_reach == f32(0.0)
	assert forward_path_err(&m, w_d, Tensor2D{rows: 4, cols: 1, data: []f32{len: 4}}).contains('mismatch')

	// forward_debug_block
	cpl := extract_trio_coupling_sig(&m, w_g, w_u, w_d) or { panic(err) }
	db := forward_debug_block(&m, w_d, dem, cpl) or { panic(err) }
	assert db.unit_classes.len == 12
	assert db.unit_logits.rows == 12 && db.unit_logits.cols == diag_class_names.len
	assert forward_dbg_blk_err(&m, w_d, Tensor2D{rows: 4, cols: 1, data: []f32{len: 4}}, cpl).contains('mismatch')
	assert forward_dbg_blk_err(&m, w_d, dem, Tensor2D{rows: 12, cols: 1, data: []f32{len: 12}}).contains('coupling_sig')

	// forward_debug_mlp
	dm := forward_debug_mlp(&m, w_g, w_u, w_d, dem) or { panic(err) }
	assert dm.unit_classes.len == 12
	assert dm.unit_logits.rows == 12 && dm.unit_logits.cols == diag_class_names.len
	dm_z := forward_debug_mlp(&m, Tensor2D{rows: 12, cols: 8, data: []f32{len: 96}}, w_u, w_d, dem) or { panic(err) }
	assert dm_z.mean_reach == f32(0.0)
	assert forward_dbg_mlp_err(&m, make_synth_matrix(10, 8, 0), w_u, w_d, dem).contains('mismatch')

	// forward_norm: exact authored verdicts for healthy, suppressed, inverted, exploding
	assert forward_norm(&m, []f32{len: 8, init: f32(1.0)}).verdict == 0
	assert forward_norm(&m, []f32{len: 8, init: f32(0.0)}).verdict == 1
	assert forward_norm(&m, []f32{len: 8, init: f32(-1.0)}).verdict == 2
	assert forward_norm(&m, []f32{len: 8, init: f32(10.0)}).verdict == 3

	// forward_xinterf: orthogonal(0), constructive(1), destructive(2)
	s_zero := Tensor2D{rows: 8, cols: 1, data: []f32{len: 8}}
	s_pos := Tensor2D{rows: 8, cols: 1, data: []f32{len: 8, init: f32(0.1)}}
	s_neg := Tensor2D{rows: 8, cols: 1, data: []f32{len: 8, init: f32(-0.1)}}
	d_one := Tensor2D{rows: 8, cols: 1, data: []f32{len: 8, init: f32(1.0)}}
	assert forward_xinterf(&m, s_zero, s_pos, d_one).verdict == 0
	assert forward_xinterf(&m, s_pos, s_pos, d_one).verdict == 1
	assert forward_xinterf(&m, s_pos, s_neg, d_one).verdict == 2

	// forward_unlock_mlp
	ul := forward_unlock_mlp(&m, w_g, w_u, w_d, dem) or { panic(err) }
	assert ul.unit_classes.len == 12
	assert ul.unit_logits.rows == 12 && ul.unit_logits.cols == unlock_class_names.len
	assert forward_unlock_err(&m, w_g, make_synth_matrix(10, 8, 0), w_d, dem).contains('gate/up')
	assert forward_unlock_err(&m, w_g, w_u, w_d, Tensor2D{rows: 4, cols: 1, data: []f32{len: 4}}).contains('hidden/demand')

	// forward_prescribe_mlp matches forward_unlock_mlp + exact authored rx_out table
	pr := forward_prescribe_mlp(&m, w_g, w_u, w_d, dem) or { panic(err) }
	assert pr.unit_classes == ul.unit_classes
	assert pr.margins.len == 12
	assert pr.rx.rows == 12 && pr.rx.cols == 3
	rx_table := [
		[f32(1.0), 0.0, 1.0],
		[f32(0.25), 0.75, 1.0],
		[f32(1.0), 0.0, 1.5],
		[f32(1.0), 0.0, 0.6],
		[f32(0.0), 0.0, 0.0],
	]
	for i, cls in pr.unit_classes {
		assert pr.margins[i] >= f32(0.0)
		assert math.abs(pr.rx.data[i * 3 + 0] - rx_table[cls][0]) < f32(1e-6)
		assert math.abs(pr.rx.data[i * 3 + 1] - rx_table[cls][1]) < f32(1e-6)
		assert math.abs(pr.rx.data[i * 3 + 2] - rx_table[cls][2]) < f32(1e-6)
	}
}

fn test_run_http_bench_gsm8k_validation_and_error_paths() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_hbench_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	missing_patch := os.join_path(tmp_dir, 'no_patch.json')
	bad_patch := os.join_path(tmp_dir, 'bad_patch.json')
	good_patch := os.join_path(tmp_dir, 'good_patch.json')
	missing_gsm := os.join_path(tmp_dir, 'no_gsm8k.json')
	good_gsm := os.join_path(tmp_dir, 'gsm8k.json')

	os.write_file(bad_patch, '{"layers": 1}') or { panic(err) }
	os.write_file(good_patch, '{"edits":[' +
		'{"layer":0,"unit":1,"class":"UNLOCK_THINK_LOOP_BRAKE","scale_gate":1.0,"mix_up_to_gate":0.0,"scale_down":0.6},' +
		'{"layer":0,"unit":2,"class":"UNLOCK_GATE_CHOKED","scale_gate":0.25,"mix_up_to_gate":0.75,"scale_down":1.0},' +
		'{"layer":0,"unit":3,"class":"UNLOCK_VOICE_ATTENUATED","scale_gate":1.0,"mix_up_to_gate":0.0,"scale_down":1.5}' +
		']}') or { panic(err) }
	os.write_file(good_gsm, '[{"question":"What is 2+2?","answer":"2+2=4 #### 4"}]') or { panic(err) }

	url := 'invalid://127.0.0.1/v1/chat/completions'
	assert run_http_bench_err(url, 'm', good_gsm, missing_patch, 1, 8).len > 0
	assert run_http_bench_err(url, 'm', good_gsm, bad_patch, 1, 8).contains('missing edits')
	assert run_http_bench_err(url, 'm', missing_gsm, good_patch, 1, 8).len > 0
	// Exercises edit class filtering, random control generation, GSM8K decode, and immediate URL error
	assert run_http_bench_err(url, 'm', good_gsm, good_patch, 1, 8).len > 0
	// Rejects userinfo, disallowed service port, and metadata IP fail-closed via pinned HTTP client.
	assert run_http_bench_err('http://user:pass@127.0.0.1:8888/v1/chat/completions', 'm', good_gsm, good_patch, 1, 8).contains('userinfo')
	assert run_http_bench_err('http://127.0.0.1:6379/v1/chat/completions', 'm', good_gsm, good_patch, 1, 8).contains('port')
	assert run_http_bench_err('http://169.254.169.254/latest/meta-data/', 'm', good_gsm, good_patch, 1, 8).contains('ssrf_refused')
}
