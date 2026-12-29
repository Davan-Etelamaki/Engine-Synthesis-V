// Test suite for zero-token sensitivity & calibration helpers:
// layer-mean ridge-damped MoE imatrix prior, FP16-scale-first 1-pass coordinate
// refinement (mse <= rtn_mse), 11x11 Gauss-Hermite analytical SwiGLU moment
// sensitivity scorer, and streaming 1-shard FP32 LoRA delta fusion.
module runtime

import encoding.binary
import loader.manifest
import loader.ple
import math
import os

fn test_ridge_damped_expert_imatrix_formula_and_cold_prior() {
	i_e := [10.0, 20.0, 30.0]
	i_layer := [2.0, 4.0, 6.0]
	// (n_e * I_e + lambda * n_bar * I_layer) / (n_e + lambda)
	// With n_e=3, n_bar=2, lambda=1: (3*10 + 1*2*2)/4 = 34/4 = 8.5
	out := ridge_damped_expert_imatrix(i_e, i_layer, 3.0, 2.0, 1.0) or {
		panic('ridge_damped_expert_imatrix failed: ${err}')
	}
	assert out.len == 3
	assert math.abs(out[0] - 8.5) < 1e-12
	assert math.abs(out[1] - 17.0) < 1e-12
	assert math.abs(out[2] - 25.5) < 1e-12

	// Cold expert (n_e = 0) with n_bar = 1.0 falls back exactly to I_layer.
	cold := ridge_damped_expert_imatrix(i_e, i_layer, 0.0, 1.0, 5.0) or {
		panic('cold expert failed: ${err}')
	}
	for idx in 0 .. 3 {
		assert math.abs(cold[idx] - i_layer[idx]) < 1e-12
	}

	// Length mismatch and NaN fail closed.
	mut mismatch_err := false
	_ = ridge_damped_expert_imatrix([1.0], [1.0, 2.0], 1.0, 1.0, 1.0) or {
		mismatch_err = true
		[]f64{}
	}
	assert mismatch_err
}

fn test_refine_fp16_scale_coord_never_worse_than_rtn_and_improves_outliers() {
	// Block with one outlier (1.0) and many clustered mid-range weights where RTN
	// wastes dynamic range; 1-pass FP16-scale coordinate refinement must strictly improve MSE.
	weights := [
		f32(1.0),
		0.14,
		-0.15,
		0.13,
		-0.14,
		0.16,
		-0.13,
		0.15,
		-0.16,
		0.14,
		-0.15,
		0.13,
		-0.14,
		0.15,
		-0.13,
		0.14,
	]
	imatrix := [
		0.1,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
	]
	res := refine_fp16_scale_coord(weights, imatrix, 7) or {
		panic('refine_fp16_scale_coord failed: ${err}')
	}
	assert res.codes.len == weights.len
	assert res.scale_f16 > 0
	assert res.scale_f32 == sens_fp16_to_f32(res.scale_f16)
	assert res.refined_mse <= res.rtn_mse
	assert res.refined_mse < res.rtn_mse

	// Uniform weights across multiple random-like patterns must always satisfy refined_mse <= rtn_mse.
	mut w2 := []f32{len: 32}
	for i := 0; i < 32; i++ {
		w2[i] = f32(math.sin(f64(i) * 0.73)) * f32(0.85)
	}
	res2 := refine_fp16_scale_coord(w2, []f64{}, 7) or { panic('uniform refine failed: ${err}') }
	assert res2.refined_mse <= res2.rtn_mse

	// All-zero block returns 0 scale and 0 MSE.
	res0 := refine_fp16_scale_coord([f32(0.0), 0.0, 0.0, 0.0], []f64{}, 7) or {
		panic('zero refine failed: ${err}')
	}
	assert res0.scale_f16 == 0 && res0.refined_mse == 0.0
}

fn test_gauss_hermite_11_exact_moments_and_swiglu_sensitivity() {
	// Verify the 11-point Gauss-Hermite quadrature rule reproduces exact standard
	// normal moments E[Z^(2k)] = (2k-1)!! for 2k = 0, 2, 4, 6, 8, 10.
	mut m0 := 0.0
	mut m2 := 0.0
	mut m4 := 0.0
	mut m6 := 0.0
	mut m8 := 0.0
	mut m10 := 0.0
	for i := 0; i < 11; i++ {
		z := sqrt_two * gh11_x[i]
		p := gh11_w[i] * inv_sqrt_pi
		z2 := z * z
		m0 += p
		m2 += p * z2
		m4 += p * z2 * z2
		m6 += p * z2 * z2 * z2
		m8 += p * z2 * z2 * z2 * z2
		m10 += p * z2 * z2 * z2 * z2 * z2
	}
	assert math.abs(m0 - 1.0) < 1e-12
	assert math.abs(m2 - 1.0) < 1e-12
	assert math.abs(m4 - 3.0) < 1e-11
	assert math.abs(m6 - 15.0) < 1e-10
	assert math.abs(m8 - 105.0) < 1e-9
	assert math.abs(m10 - 945.0) < 1e-8

	// Analytical SwiGLU sensitivity ranking: larger weight scale -> strictly higher sensitivity.
	s_lo := analytical_swiglu_moment_score(0.5, 0.5, 0.0, 1.0) or {
		panic('swiglu low failed: ${err}')
	}
	s_hi := analytical_swiglu_moment_score(1.5, 1.5, 0.4, 2.0) or {
		panic('swiglu high failed: ${err}')
	}
	assert s_lo.second_moment_y2 > 0.0
	assert s_lo.var_y > 0.0
	assert s_hi.sensitivity > s_lo.sensitivity
	// For rho = 0, E[SiLU(g) * u] = E[SiLU(g)] * E[u] = 0.
	assert math.abs(s_lo.mean_y) < 1e-12

	// Invalid rho outside [-1, 1] fails closed.
	mut rho_err := false
	_ = analytical_swiglu_moment_score(1.0, 1.0, 1.25, 1.0) or {
		rho_err = true
		SwiGluSensitivityScore{}
	}
	assert rho_err
}

fn test_apply_lora_delta_fp32_shard_exact_matmul() {
	// W[2, 3] += 0.5 * (B[2, 2] @ A[2, 3])
	mut w := [
		f32(1.0),
		2.0,
		3.0,
		4.0,
		5.0,
		6.0,
	]
	b := [
		f32(1.0),
		2.0,
		3.0,
		-1.0,
	]
	a := [
		f32(2.0),
		0.0,
		-1.0,
		1.0,
		4.0,
		2.0,
	]
	// B @ A:
	// row 0: [1*2+2*1, 1*0+2*4, 1*(-1)+2*2] = [4, 8, 3]
	// row 1: [3*2-1*1, 3*0-1*4, 3*(-1)-1*2] = [5, -4, -5]
	// W + 0.5*(B @ A):
	// row 0: [3.0, 6.0, 4.5]
	// row 1: [6.5, 3.0, 3.5]
	apply_lora_delta_fp32_shard(mut w, b, a, 2, 3, 2, f32(0.5)) or {
		panic('apply_lora_delta_fp32_shard failed: ${err}')
	}
	expected := [f32(3.0), 6.0, 4.5, 6.5, 3.0, 3.5]
	for i in 0 .. 6 {
		assert math.abs(f64(w[i] - expected[i])) < 1e-6
	}

	// Dimension mismatch fails closed.
	mut dim_err := false
	apply_lora_delta_fp32_shard(mut w, [f32(1.0)], a, 2, 3, 2, f32(0.5)) or { dim_err = true }
	assert dim_err
}

fn test_ple_table_fp32_hot_cache_default_on_bit_exact_and_close() {
	tmp_dir := '/tmp/es_ple_hot_cache_test_${os.getpid()}'
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	ple_path := os.join_path(tmp_dir, 'ngram_embedding.safetensors')
	// Build a minimal real BF16 PLE safetensors file: 4 heads, head_dim=4, 4 rows.
	mut payload := []u8{}
	append_i64_le := fn (mut b []u8, vals []i64) (u64, u64) {
		start := u64(b.len)
		for v in vals {
			mut tmp := []u8{len: 8}
			binary.little_endian_put_u64(mut tmp, u64(v))
			b << tmp
		}
		return start, u64(b.len)
	}
	ho_s, ho_e := append_i64_le(mut payload, [i64(0), 1, 2, 3])
	hv_s, hv_e := append_i64_le(mut payload, [i64(1), 1, 1, 1])
	lm_s, lm_e := append_i64_le(mut payload, [i64(1), 3, 5])
	sh_s := u64(payload.len)
	// 4 rows x 4 BF16 values (distinct non-zero dyadic floats).
	bf16_rows := [
		[u16(0x3f80), u16(0xc000), u16(0x4040), u16(0xbf00)], // 1.0, -2.0, 3.0, -0.5
		[u16(0x4080), u16(0xc0a0), u16(0x3e80), u16(0x4100)], // 4.0, -5.0, 0.25, 8.0
		[u16(0xbf80), u16(0x4000), u16(0xc040), u16(0x3f00)],
		[u16(0x4120), u16(0xc140), u16(0x3fc0), u16(0xbfc0)],
	]
	for row in bf16_rows {
		for h in row {
			payload << u8(h & 0xff)
			payload << u8((h >> 8) & 0xff)
		}
	}
	sh_e := u64(payload.len)
	hdr := '{"ple.head_offsets":{"dtype":"I64","shape":[4],"data_offsets":[${ho_s},${ho_e}]},"ple.head_vocab_sizes":{"dtype":"I64","shape":[4],"data_offsets":[${hv_s},${hv_e}]},"ple.layer_multipliers":{"dtype":"I64","shape":[3],"data_offsets":[${lm_s},${lm_e}]},"ple.shard_0.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[${sh_s},${sh_e}]}}'
	mut file_bytes := []u8{len: 8}
	binary.little_endian_put_u64(mut file_bytes, u64(hdr.len))
	file_bytes << hdr.bytes()
	file_bytes << payload
	os.write_file_array(ple_path, file_bytes) or { panic('write ple safetensors failed: ${err}') }

	sf := manifest.open_safetensors_header(ple_path) or { panic('open_safetensors_header failed: ${err}') }
	mm := manifest.ModelManifest{
		shards:   [sf]
		ple_path: ple_path
	}
	mut pt := ple.new_ple_table(ple_path, sf.data_offset, 16, false)
	pt.load_ple_metadata(&mm, 3, 2, 16, 2) or { panic('load_ple_metadata failed: ${err}') }
	assert pt.fp32_hot_cache != unsafe { nil }
	assert pt.fp32_hot_cache.row_dim == 4
	assert pt.fp32_hot_cache.num_slots == 16

	mut raw_buf := []u8{len: pt.row_bytes}
	mut stream_buf := []u32{len: 4}
	mut sym_buf := []u32{len: 4}
	mut miss_f32 := []f32{len: 4}
	mut miss_f16 := []u16{len: 4}
	pt.dequant_shard_row_into(1, 0, miss_f16.data, miss_f32.data, mut raw_buf, mut stream_buf, mut sym_buf)
	h0, m0 := pt.fp32_hot_cache.stats()
	assert h0 == 0 && m0 == 1

	mut hit_f32 := []f32{len: 4}
	mut hit_f16 := []u16{len: 4}
	pt.dequant_shard_row_into(1, 0, hit_f16.data, hit_f32.data, mut raw_buf, mut stream_buf, mut sym_buf)
	h1, m1 := pt.fp32_hot_cache.stats()
	assert h1 == 1 && m1 == 1
	for i := 0; i < 4; i++ {
		assert hit_f32[i] == miss_f32[i]
		assert hit_f16[i] == miss_f16[i]
	}

	pt.close()
	assert pt.fp32_hot_cache == unsafe { nil }
}

fn test_eval_quant_codes_and_mse_high_dynamic_range_clamps_without_overflow() {
	// High dynamic range +1e20 / -1e20 divided by tiny scale overflows 32-bit int
	// if converted before clamping in f64; +1e20 MUST clamp to +qmax, never -qmax.
	qmax := 7
	codes, mse := eval_quant_codes_and_mse([f32(1e20), f32(-1e20), f32(0.0)], []f64{},
		f32(1e-6), qmax)
	assert codes.len == 3
	assert codes[0] == i8(qmax)
	assert codes[1] == i8(-qmax)
	assert codes[2] == i8(0)
	assert !math.is_nan(mse)
}

fn test_sens_f32_to_fp16_rne_subnormal_boundary() {
	// exp == -25 (biased exp = 102): exact tie 2^-25 (mant == 0) rounds to even (0x0000).
	exact_half := math.f32_from_bits(u32(102) << 23)
	assert sens_f32_to_fp16_rne(exact_half) == u16(0x0000)
	assert sens_f32_to_fp16_rne(-exact_half) == u16(0x8000)

	// exp == -25 && mant > 0: strictly above 2^-25 rounds up to smallest FP16 subnormal 0x0001.
	above_half := math.f32_from_bits((u32(102) << 23) | u32(1))
	assert sens_f32_to_fp16_rne(above_half) == u16(0x0001)
	assert sens_f32_to_fp16_rne(-above_half) == u16(0x8001)

	// exp < -25 (biased exp = 101): strictly below 2^-25 flushes to signed zero.
	below_half := math.f32_from_bits((u32(101) << 23) | u32(0x7fffff))
	assert sens_f32_to_fp16_rne(below_half) == u16(0x0000)
	assert sens_f32_to_fp16_rne(-below_half) == u16(0x8000)
}
