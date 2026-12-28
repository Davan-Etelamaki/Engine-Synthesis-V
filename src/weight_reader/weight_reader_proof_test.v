// Scope: Safetensors I/O, sharded stores, tensor primitives, and self-test validation in weight_reader.
// Targets: F32/BF16 round-trips, transpose involution, matmul/bias, RMS norm, GQA repeat, and top-k helpers.
// Invariants: exact transpose involution, zero-preserving RMS norm, and clean end-to-end self-test.
module weight_reader

import math
import os

fn test_safetensors_f32_write_and_read_invariants() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_proof_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	st_path := os.join_path(tmp_dir, 'weights.safetensors')
	tensors := {
		'bias':   TensorSpec{
			shape: [3]
			data: [f32(0.5), -1.0, 2.5]
		}
		'weight': TensorSpec{
			shape: [2, 3]
			data: [f32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0]
		}
	}
	write_safetensors(st_path, tensors) or { panic(err) }

	hdr := read_safetensors_header(st_path) or { panic(err) }
	assert hdr.header_len > 0
	assert hdr.tensors.len == 2
	assert hdr.tensors['bias'].dtype == 'F32'
	assert hdr.tensors['bias'].end - hdr.tensors['bias'].start == 12
	assert hdr.tensors['weight'].end - hdr.tensors['weight'].start == 24

	b := read_tensor_1d(st_path, hdr, 'bias') or { panic(err) }
	assert b == [f32(0.5), -1.0, 2.5]

	w := read_tensor_2d(st_path, hdr, 'weight') or { panic(err) }
	assert w.rows == 2 && w.cols == 3
	assert w.data == [f32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0]

	// transpose_2d involution invariant
	wt := transpose_2d(w)
	assert wt.rows == 3 && wt.cols == 2
	assert wt.data == [f32(1.0), 4.0, 2.0, 5.0, 3.0, 6.0]
	wtt := transpose_2d(wt)
	assert wtt.rows == w.rows && wtt.cols == w.cols
	assert wtt.data == w.data
}

fn test_safetensors_bf16_and_sharded_store_invariants() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_store_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	s1 := os.join_path(tmp_dir, 'shard1.safetensors')
	s2 := os.join_path(tmp_dir, 'shard2.safetensors')
	write_safetensors_bf16(s1, {
		'mat': TensorSpec{
			shape: [2, 2]
			data: [f32(1.0), -2.0, 0.5, 4.0]
		}
	}) or { panic(err) }
	write_safetensors_bf16(s2, {
		'vec': TensorSpec{
			shape: [2]
			data: [f32(3.0), -0.25]
		}
	}) or { panic(err) }

	idx_path := os.join_path(tmp_dir, 'model.safetensors.index.json')
	write_safetensors_index(idx_path, {
		'mat': 'shard1.safetensors'
		'vec': 'shard2.safetensors'
	}) or { panic(err) }

	store := open_safetensors_store(tmp_dir) or { panic(err) }
	assert store.has_tensor('mat')
	assert store.has_tensor('vec')
	assert !store.has_tensor('missing')
	assert store.tensor_names() == ['mat', 'vec']
	assert (store.tensor_dtype('mat') or { '' }) == 'BF16'
	assert (store.tensor_dtype('vec') or { '' }) == 'F32'
	assert (store.tensor_shape('mat') or { []int{} }) == [2, 2]

	raw_mat := store.read_tensor_bytes('mat') or { panic(err) }
	assert raw_mat.len == 8 // 4 elements * 2 bytes (BF16)

	sh_nd, vals_nd := store.read_tensor_nd('mat') or { panic(err) }
	assert sh_nd == [2, 2]
	assert vals_nd == [f32(1.0), -2.0, 0.5, 4.0]

	sh_bf, u16_bf := store.read_tensor_bf16_u16('vec') or { panic(err) }
	assert sh_bf == [2]
	assert u16_bf.len == 2
}

fn test_runtime_primitives_invariants() {
	nt := runtime_num_threads()
	assert nt >= 1 && nt <= 8

	x := Tensor2D{
		rows: 2
		cols: 2
		data: [f32(1.0), -2.0, 3.0, 0.0]
	}
	w := Tensor2D{
		rows: 2
		cols: 2
		data: [f32(2.0), 1.0, -1.0, 3.0]
	}
	b := [f32(0.5), -0.5]
	y := linear(x, w, b)
	// row 0: [1*2 + (-2)*1 + 0.5, 1*(-1) + (-2)*3 - 0.5] = [0.5, -7.5]
	// row 1: [3*2 + 0 + 0.5, 3*(-1) + 0 - 0.5] = [6.5, -3.5]
	assert y.rows == 2 && y.cols == 2
	assert math.abs(y.data[0] - 0.5) < 1e-6
	assert math.abs(y.data[1] - (-7.5)) < 1e-6
	assert math.abs(y.data[2] - 6.5) < 1e-6
	assert math.abs(y.data[3] - (-3.5)) < 1e-6

	r := relu(x)
	assert r.data == [f32(1.0), 0.0, 3.0, 0.0]

	s := silu(Tensor2D{rows: 1, cols: 1, data: [f32(0.0)]})
	assert math.abs(s.data[0]) < 1e-6

	h := hadamard(x, x)
	assert h.data == [f32(1.0), 4.0, 9.0, 0.0]

	assert l2_diff_rms(x, x) == 0.0
	assert tensor_checksum(x) == tensor_checksum(x)

	// rms_norm_tensor: zero stays zero, nonzero scales to 0.05 RMS
	z := Tensor2D{rows: 1, cols: 4, data: [f32(0.0), 0.0, 0.0, 0.0]}
	zn := rms_norm_tensor(z)
	assert zn.data == [f32(0.0), 0.0, 0.0, 0.0]

	xn := rms_norm_tensor(Tensor2D{rows: 1, cols: 4, data: [f32(2.0), -2.0, 2.0, -2.0]})
	assert math.abs(math.abs(xn.data[0]) - 0.05) < 1e-6

	// Reductions, concats, GQA repeat, argmax, margins, topk
	rm := reduce_mean_rows(Tensor2D{rows: 2, cols: 2, data: [f32(1.0), 3.0, 5.0, 7.0]})
	assert rm.rows == 1 && rm.cols == 2
	assert rm.data == [f32(3.0), 5.0]

	rc := reduce_mean_cols(Tensor2D{rows: 4, cols: 1, data: [f32(2.0), 4.0, 6.0, 8.0]}, 2, 2)
	assert rc.rows == 2 && rc.cols == 1
	assert rc.data == [f32(3.0), 7.0]

	bc := broadcast_concat(Tensor2D{rows: 2, cols: 1, data: [f32(1.0), 2.0]}, Tensor2D{rows: 1, cols: 1, data: [f32(9.0)]})
	assert bc.rows == 2 && bc.cols == 2
	assert bc.data == [f32(1.0), 9.0, 2.0, 9.0]

	cc := concat_cols(Tensor2D{rows: 1, cols: 1, data: [f32(1.0)]}, Tensor2D{rows: 1, cols: 2, data: [f32(2.0), 3.0]})
	assert cc.rows == 1 && cc.cols == 3
	assert cc.data == [f32(1.0), 2.0, 3.0]

	gqa := gqa_repeat_rows(Tensor2D{rows: 2, cols: 2, data: [f32(1.0), 2.0, 3.0, 4.0]}, 2)
	assert gqa.rows == 4 && gqa.cols == 2
	assert gqa.data == [f32(1.0), 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]

	logits := Tensor2D{
		rows: 3
		cols: 3
		data: [f32(0.1), 2.0, 0.5, 5.0, 1.0, 0.0, 0.2, 4.0, 1.0]
	}
	assert argmax_rows(logits) == [1, 0, 1]
	assert argmax_vec([f32(-1.0), 3.5, 2.0]) == 1
	margins := logit_margins(logits)
	assert math.abs(margins[0] - 1.5) < 1e-6
	assert math.abs(margins[1] - 4.0) < 1e-6
	assert math.abs(margins[2] - 3.0) < 1e-6

	topk := topk_indices_for_class(logits, [1, 0, 1], 1, 2)
	assert topk == [2, 0]
}

fn test_run_weight_selftest_end_to_end() {
	tmp_model := os.join_path(os.temp_dir(), 'es_wr_selftest_model_${os.getpid()}.safetensors')
	defer {
		os.rm(tmp_model) or {}
	}
	author_weight_reader_v1(tmp_model) or { panic(err) }
	rep := run_weight_selftest_report(tmp_model) or { panic(err) }
	assert rep.damped_len == 2
	assert rep.ref_q_mse <= rep.ref_q_rtn_mse
	assert rep.bridged_len == 3
	assert rep.ple_hits == 1
	assert rep.shuf_id < 16
	run_weight_selftest(tmp_model) or { panic(err) }
}

fn test_calc_quant_column_block_offset_exact_and_guards() {
	// Q4_0: block_size=32, type_bytes=18, cols_per_row=128 (4 blocks/row), base=1024.
	// Row 3, col 70 -> block_in_row = 2, elem_in_block = 6, global_block = 3*4 + 2 = 14.
	off := calc_quant_column_block_offset(1024, 3, 70, 128, 32, 18) or {
		panic('calc_quant_column_block_offset failed: ${err}')
	}
	assert off.block_index == 14
	assert off.elem_in_block == 6
	assert off.block_bytes == 18
	assert off.byte_offset == 1024 + 14 * 18

	// Out-of-bounds col_idx fails closed.
	mut oob := false
	_ = calc_quant_column_block_offset(0, 0, 128, 128, 32, 18) or {
		oob = true
		QuantColumnSeekOffset{}
	}
	assert oob

	// Non-divisible cols_per_row fails closed.
	mut bad_div := false
	_ = calc_quant_column_block_offset(0, 0, 5, 100, 32, 18) or {
		bad_div = true
		QuantColumnSeekOffset{}
	}
	assert bad_div
}
