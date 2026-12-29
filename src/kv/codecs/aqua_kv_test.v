// Scope: AQUA-KV ridge prediction, Cholesky solver, and periodic-anchor residual quantization.
// Targets: codec registration, ridge accumulator, 2-bit RHT/RTN round-trip, and hybrid anchor calibration.
// Invariants: exact linear bias recovery and bounded reconstruction error across correlated layers.
module codecs

import math

fn test_aqua_kv_codec_registration() {
	assert parse_kv_codec('aqua_kv') == .aqua_kv
	assert parse_kv_codec('aquakv') == .aqua_kv
	assert parse_kv_codec('aqua') == .aqua_kv
	assert kv_codec_name(.aqua_kv) == 'aqua_kv'
	assert kv_codec_bytes_per_pair(.aqua_kv) > 0.0
	assert kv_codec_bytes_per_pair(.aqua_kv) < kv_codec_bytes_per_pair(.nvfp4)
}

fn test_solve_ridge_cholesky_exact_recovery() {
	// Solve (X^T X + lambda I) W = X^T Y for known linear map Y = X * W_true.
	d_in := 4
	d_out := 3
	w_true := [
		f64(1.25), -0.5, 0.75,
		-0.8, 2.1, -0.3,
		0.4, 0.9, -1.5,
		-1.1, 0.2, 1.3,
	]
	mut xtx := []f64{len: d_in * d_in}
	mut xty := []f64{len: d_in * d_out}
	for s in 0 .. 40 {
		mut x := []f64{len: d_in}
		for i in 0 .. d_in {
			x[i] = math.sin(f64(s + 1) * f64(i + 1) * 0.73) + 0.25 * math.cos(f64(s) * 0.41 + f64(i))
		}
		mut y := []f64{len: d_out}
		for j in 0 .. d_out {
			mut acc := 0.0
			for i in 0 .. d_in {
				acc += x[i] * w_true[i * d_out + j]
			}
			y[j] = acc
		}
		for i in 0 .. d_in {
			for k in 0 .. d_in {
				xtx[i * d_in + k] += x[i] * x[k]
			}
			for j in 0 .. d_out {
				xty[i * d_out + j] += x[i] * y[j]
			}
		}
	}
	w_est := solve_ridge_cholesky(xtx, xty, d_in, d_out, 1e-10) or {
		assert false, 'solve_ridge_cholesky failed: ${err}'
		return
	}
	assert w_est.len == d_in * d_out
	for idx in 0 .. w_est.len {
		diff := math.abs(f64(w_est[idx]) - w_true[idx])
		assert diff < 1e-5, 'w_est[${idx}] = ${w_est[idx]} vs ${w_true[idx]} (diff=${diff})'
	}
}

fn test_aqua_ridge_accum_linear_bias_recovery() {
	mut acc := new_aqua_ridge_accum(3, 2)
	w_true := [f32(1.5), -0.75, -0.5, 2.0, 0.8, 0.4]
	b_true := [f32(0.35), -1.2]
	for s in 0 .. 50 {
		x := [
			f32(math.sin(f64(s) * 0.37)),
			f32(math.cos(f64(s) * 0.61)),
			f32(math.sin(f64(s) * 1.13 + 0.5)),
		]
		y := [
			b_true[0] + x[0] * w_true[0] + x[1] * w_true[2] + x[2] * w_true[4],
			b_true[1] + x[0] * w_true[1] + x[1] * w_true[3] + x[2] * w_true[5],
		]
		acc.add_sample(x, y)
	}
	assert acc.n_samples == 50
	w_est, b_est := acc.solve(1e-9) or {
		assert false, 'accum.solve failed: ${err}'
		return
	}
	for i in 0 .. w_true.len {
		assert math.abs(f64(w_est[i] - w_true[i])) < 1e-4
	}
	for j in 0 .. b_true.len {
		assert math.abs(f64(b_est[j] - b_true[j])) < 1e-4
	}
}

fn test_aqua_residual_2bit_rht_and_rtn_roundtrip() {
	n := 64
	mut res := []f32{len: n}
	for i in 0 .. n {
		res[i] = f32(math.sin(f64(i) * 0.45) * 0.8 + math.cos(f64(i) * 0.19) * 0.3)
	}
	// RHT + Lloyd-Max 2-bit
	c_rht, s_rht := aqua_quantize_residual_2bit(res, 32, true, 0x123456789abcdef0)
	assert c_rht.len == n / 4
	assert s_rht.len == 2
	dq_rht := aqua_dequantize_residual_2bit(c_rht, s_rht, n, 32, true, 0x123456789abcdef0)
	assert dq_rht.len == n
	mut mse_rht := 0.0
	mut sig_pow := 0.0
	for i in 0 .. n {
		d := f64(res[i] - dq_rht[i])
		mse_rht += d * d
		sig_pow += f64(res[i]) * f64(res[i])
	}
	assert mse_rht < sig_pow * 0.35

	// Asymmetric uniform 2-bit RTN
	c_rtn, s_rtn := aqua_quantize_residual_2bit(res, 32, false, 0)
	assert c_rtn.len == n / 4
	assert s_rtn.len == 4
	dq_rtn := aqua_dequantize_residual_2bit(c_rtn, s_rtn, n, 32, false, 0)
	assert dq_rtn.len == n
	mut mse_rtn := 0.0
	for i in 0 .. n {
		d := f64(res[i] - dq_rtn[i])
		mse_rtn += d * d
	}
	assert mse_rtn < sig_pow * 0.35
}

fn test_aqua_calibrate_encode_decode_correlated_multilayer() {
	num_layers := 3
	seq_len := 48
	dim := 16
	cfg := AquaKvConfig{
		num_layers:    num_layers
		d_k:           dim
		d_v:           dim
		group_size:    16
		sink_tokens:   4
		recent_window: 8
		ridge_lambda:  1e-4
		use_rht:       true
		rht_seed:      0x9e3779b97f4a7c15
	}

	// Synthesize strongly correlated multi-layer K/V with small per-layer innovation.
	mut keys := [][][]f32{len: num_layers}
	mut vals := [][][]f32{len: num_layers}
	for l in 0 .. num_layers {
		keys[l] = [][]f32{len: seq_len}
		vals[l] = [][]f32{len: seq_len}
		for t in 0 .. seq_len {
			mut kt := []f32{len: dim}
			mut vt := []f32{len: dim}
			for d in 0 .. dim {
				if l == 0 {
					kt[d] = f32(math.sin(f64(t + 1) * 0.29 + f64(d) * 0.53) * 1.4)
					vt[d] = f32(math.cos(f64(t + 1) * 0.31 - f64(d) * 0.47) * 1.3)
				} else {
					prev_k := keys[l - 1][t]
					prev_v := vals[l - 1][t]
					d2 := (d + 1) % dim
					noise_k := f32(0.05 * math.sin(f64(t * 7 + d * 13 + l * 31)))
					noise_v := f32(0.05 * math.cos(f64(t * 11 + d * 5 + l * 29)))
					kt[d] = f32(0.85) * prev_k[d] + f32(0.20) * prev_k[d2] + f32(0.1) + noise_k
					vt[d] = f32(0.75) * prev_v[d] + f32(0.25) * kt[d] - f32(0.05) + noise_v
				}
			}
			keys[l][t] = kt
			vals[l][t] = vt
		}
	}

	pset := aqua_calibrate_model(cfg, keys, vals) or {
		assert false, 'aqua_calibrate_model failed: ${err}'
		return
	}
	assert pset.layers.len == num_layers
	assert pset.layers[0].is_anchor == true
	assert pset.layers[1].is_anchor == false
	assert pset.layers[2].is_anchor == false

	// Encode and decode sequentially across all 3 layers.
	mut k_prev_enc := [][]f32{}
	mut v_prev_enc := [][]f32{}
	mut k_prev_dec := [][]f32{}
	mut v_prev_dec := [][]f32{}

	for l in 0 .. num_layers {
		enc, k_rec, v_rec := aqua_encode_layer(pset.layers[l], cfg, keys[l], vals[l], k_prev_enc, v_prev_enc)
		k_dec, v_dec := aqua_decode_layer(&enc, &pset.layers[l], &cfg, k_prev_dec, v_prev_dec)

		// Exact sink and recent-window preservation.
		for t in 0 .. cfg.sink_tokens {
			for d in 0 .. dim {
				assert k_dec[t][d] == keys[l][t][d]
				assert v_dec[t][d] == vals[l][t][d]
			}
		}
		for t in (seq_len - cfg.recent_window) .. seq_len {
			for d in 0 .. dim {
				assert k_dec[t][d] == keys[l][t][d]
				assert v_dec[t][d] == vals[l][t][d]
			}
		}

		// Encoder reconstruction matches decoder reconstruction on all tokens.
		for t in 0 .. seq_len {
			for d in 0 .. dim {
				assert math.abs(f64(k_rec[t][d] - k_dec[t][d])) < 1e-6
				assert math.abs(f64(v_rec[t][d] - v_dec[t][d])) < 1e-6
			}
		}

		// For predicted layers (l >= 1), AQUA-KV MSE must be strictly lower than predictorless 2-bit.
		if l >= 1 {
			mid_start := cfg.sink_tokens
			mid_end := seq_len - cfg.recent_window
			mut aqua_mse := 0.0
			mut base_mse := 0.0
			for t in mid_start .. mid_end {
				bc_k, bs_k := aqua_quantize_residual_2bit(keys[l][t], cfg.group_size, cfg.use_rht, cfg.rht_seed)
				bdq_k := aqua_dequantize_residual_2bit(bc_k, bs_k, dim, cfg.group_size, cfg.use_rht, cfg.rht_seed)
				bc_v, bs_v := aqua_quantize_residual_2bit(vals[l][t], cfg.group_size, cfg.use_rht, cfg.rht_seed)
				bdq_v := aqua_dequantize_residual_2bit(bc_v, bs_v, dim, cfg.group_size, cfg.use_rht, cfg.rht_seed)
				for d in 0 .. dim {
					ak := f64(keys[l][t][d] - k_dec[t][d])
					av := f64(vals[l][t][d] - v_dec[t][d])
					bk := f64(keys[l][t][d] - bdq_k[d])
					bv := f64(vals[l][t][d] - bdq_v[d])
					aqua_mse += ak * ak + av * av
					base_mse += bk * bk + bv * bv
				}
			}
			assert aqua_mse < base_mse * 0.25, 'layer ${l}: aqua_mse=${aqua_mse} not strictly lower than base_mse=${base_mse}'
		}

		k_prev_enc = k_rec.clone()
		v_prev_enc = v_rec.clone()
		k_prev_dec = k_dec.clone()
		v_prev_dec = v_dec.clone()
	}
}

fn test_aqua_calibrate_hybrid_model_periodic_anchors() {
	attn_layers := [3, 7, 11, 15, 19, 23]
	n_kv := attn_layers.len
	anchor_stride := 3
	seq_len := 40
	dim := 16
	cfg := AquaKvConfig{
		num_layers:    n_kv
		d_k:           dim
		d_v:           dim
		group_size:    16
		sink_tokens:   4
		recent_window: 8
		ridge_lambda:  1e-4
		use_rht:       true
		rht_seed:      0x9e3779b97f4a7c15
		pre_rope_keys: true
	}

	mut keys := [][][]f32{len: n_kv}
	mut vals := [][][]f32{len: n_kv}
	for l in 0 .. n_kv {
		keys[l] = [][]f32{len: seq_len}
		vals[l] = [][]f32{len: seq_len}
		for t in 0 .. seq_len {
			mut kt := []f32{len: dim}
			mut vt := []f32{len: dim}
			for d in 0 .. dim {
				if l == 0 || (l % anchor_stride) == 0 {
					kt[d] = f32(math.sin(f64(t + 1) * 0.27 + f64(d) * 0.49 + f64(l)) * 1.3)
					vt[d] = f32(math.cos(f64(t + 1) * 0.33 - f64(d) * 0.41 + f64(l)) * 1.2)
				} else {
					pk := keys[l - 1][t]
					pv := vals[l - 1][t]
					d2 := (d + 1) % dim
					nk := f32(0.04 * math.sin(f64(t * 5 + d * 11 + l * 17)))
					nv := f32(0.04 * math.cos(f64(t * 9 + d * 7 + l * 23)))
					kt[d] = f32(0.88) * pk[d] + f32(0.15) * pk[d2] + f32(0.08) + nk
					vt[d] = f32(0.80) * pv[d] + f32(0.20) * kt[d] - f32(0.04) + nv
				}
			}
			keys[l][t] = kt
			vals[l][t] = vt
		}
	}

	preds := aqua_calibrate_hybrid_model(attn_layers, anchor_stride, keys, vals, cfg) or {
		assert false, 'aqua_calibrate_hybrid_model failed: ${err}'
		return
	}
	assert preds.len == n_kv
	for i in 0 .. n_kv {
		assert preds[i].layer_idx == attn_layers[i]
		assert preds[i].kv_layer_idx == i
		assert preds[i].pre_rope_keys == true
		if i == 0 || i == 3 {
			assert preds[i].is_anchor == true
			assert preds[i].src_kv_layer_idx == -1
		} else {
			assert preds[i].is_anchor == false
			assert preds[i].src_kv_layer_idx == i - 1
			assert preds[i].w_k.len == dim * dim
			assert preds[i].w_v.len == (dim + dim) * dim
		}
	}

	// Verify end-to-end encode/decode across the periodic anchor chain.
	mut k_prev := [][]f32{}
	mut v_prev := [][]f32{}
	for i in 0 .. n_kv {
		enc, k_rec, v_rec := aqua_encode_layer(preds[i], cfg, keys[i], vals[i], k_prev, v_prev)
		k_dec, v_dec := aqua_decode_layer(&enc, &preds[i], &cfg, k_prev, v_prev)
		for t in 0 .. seq_len {
			for d in 0 .. dim {
				assert math.abs(f64(k_rec[t][d] - k_dec[t][d])) < 1e-6
				assert math.abs(f64(v_rec[t][d] - v_dec[t][d])) < 1e-6
			}
		}
		k_prev = k_rec.clone()
		v_prev = v_rec.clone()
	}
}

fn test_aqua_dequantize_residual_2bit_rtn_short_scales_boundary() {
	// Even short scales: group 0 uses scales[0..1]; group 1 hits exact boundary
	// g * 2 == scales.len (2 == 2), so vmin/step fall back to 0.0 without OOB.
	codes := [u8(0b11_10_01_00), u8(0b11_10_01_00)]
	scales_even := [f32(1.0), f32(0.5)]
	out_even := aqua_dequantize_residual_2bit(codes, scales_even, 8, 4, false, 0)
	assert out_even.len == 8
	assert out_even[0] == f32(1.0)
	assert out_even[1] == f32(1.5)
	assert out_even[2] == f32(2.0)
	assert out_even[3] == f32(2.5)
	for i in 4 .. 8 {
		assert out_even[i] == f32(0.0), 'expected fallback 0.0 at index ${i}, got ${out_even[i]}'
	}

	// Odd-length scales: group 0 hits exact boundary g * 2 + 1 == scales.len (1 == 1),
	// so `g * 2 + 1 < scales.len` must fall back to step=0.0 without OOB panic.
	scales_odd := [f32(1.25)]
	out_odd := aqua_dequantize_residual_2bit(codes, scales_odd, 4, 4, false, 0)
	assert out_odd.len == 4
	for i in 0 .. 4 {
		assert out_odd[i] == f32(1.25), 'expected vmin=1.25, step=0.0 at index ${i}, got ${out_odd[i]}'
	}
}
