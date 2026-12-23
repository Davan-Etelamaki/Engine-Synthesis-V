module kv

import contracts
import math

// AQUA-KV (arXiv:2501.19392v4): Cross-layer linear predictor + 2-bit residual KV cache codec.

const aqua_lm2_centroids = [f32(-1.5104), f32(-0.4528), f32(0.4528), f32(1.5104)]!
const aqua_lm2_thresholds = [f32(-0.9816), f32(0.0), f32(0.9816)]!

pub struct AquaKvConfig {
pub:
	num_layers    int
	d_k           int
	d_v           int
	group_size    int  = 32
	sink_tokens   int  = 4
	recent_window int  = 16
	ridge_lambda  f64  = 1e-3
	use_rht       bool = true
	rht_seed      u64  = 0x9e3779b97f4a7c15
	pre_rope_keys bool = true
}

pub struct AquaLayerPredictor {
pub:
	layer_idx        int
	kv_layer_idx     int
	src_kv_layer_idx int = -1
	is_anchor        bool
	pre_rope_keys    bool = true
	d_in_k           int
	d_out_k   int
	w_k       []f32 // [d_in_k * d_out_k] row-major
	b_k       []f32 // [d_out_k]
	d_in_v    int
	d_out_v   int
	w_v       []f32 // [d_in_v * d_out_v] row-major
	b_v       []f32 // [d_out_v]
}

pub struct AquaKvPredictorSet {
pub:
	cfg    AquaKvConfig
	layers []AquaLayerPredictor
}

pub struct AquaRidgeAccum {
pub mut:
	d_in      int
	d_out     int
	n_samples i64
	xtx       []f64 // [(d_in + 1) * (d_in + 1)] augmented with bias 1.0
	xty       []f64 // [(d_in + 1) * d_out]
}

pub struct AquaEncodedLayer {
pub:
	layer_idx     int
	seq_len       int
	d_k           int
	d_v           int
	sink_tokens   int
	recent_window int
	is_anchor     bool
	sink_k        []f32
	sink_v        []f32
	recent_k      []f32
	recent_v      []f32
	mid_tokens    int
	k_codes       []u8
	k_scales      []f32
	v_codes       []u8
	v_scales      []f32
}

pub fn new_aqua_ridge_accum(d_in int, d_out int) AquaRidgeAccum {
	aug := d_in + 1
	return AquaRidgeAccum{
		d_in:      d_in
		d_out:     d_out
		n_samples: 0
		xtx:       []f64{len: aug * aug}
		xty:       []f64{len: aug * d_out}
	}
}

pub fn (mut a AquaRidgeAccum) add_sample(x []f32, y []f32) {
	if x.len < a.d_in || y.len < a.d_out {
		return
	}
	aug := a.d_in + 1
	mut xa := []f64{len: aug}
	for i in 0 .. a.d_in {
		xa[i] = f64(x[i])
	}
	xa[a.d_in] = 1.0

	for i in 0 .. aug {
		xi := xa[i]
		row_g := i * aug
		for j in i .. aug {
			v := xi * xa[j]
			a.xtx[row_g + j] += v
			if j != i {
				a.xtx[j * aug + i] += v
			}
		}
		row_c := i * a.d_out
		for j in 0 .. a.d_out {
			a.xty[row_c + j] += xi * f64(y[j])
		}
	}
	a.n_samples++
}

pub fn (a &AquaRidgeAccum) solve(lambda f64) !([]f32, []f32) {
	aug := a.d_in + 1
	wb := solve_ridge_cholesky(a.xtx, a.xty, aug, a.d_out, lambda)!
	mut w := []f32{len: a.d_in * a.d_out}
	mut b := []f32{len: a.d_out}
	for i in 0 .. a.d_in * a.d_out {
		w[i] = wb[i]
	}
	bias_off := a.d_in * a.d_out
	for j in 0 .. a.d_out {
		b[j] = wb[bias_off + j]
	}
	return w, b
}

// solve_ridge_cholesky solves (xtx + lambda * I) * W = xty via Cholesky L L^T factorization.
pub fn solve_ridge_cholesky(xtx []f64, xty []f64, d_in int, d_out int, lambda f64) ![]f32 {
	if d_in <= 0 || d_out <= 0 {
		return error('solve_ridge_cholesky: invalid dimensions (${d_in}, ${d_out})')
	}
	if xtx.len < d_in * d_in || xty.len < d_in * d_out {
		return error('solve_ridge_cholesky: buffer size mismatch')
	}
	mut l := []f64{len: d_in * d_in}
	for i in 0 .. d_in {
		for j in 0 .. i + 1 {
			mut sum := xtx[i * d_in + j]
			if i == j {
				sum += lambda
			}
			for k in 0 .. j {
				sum -= l[i * d_in + k] * l[j * d_in + k]
			}
			if i == j {
				if sum <= 1e-18 || math.is_nan(sum) {
					return error('solve_ridge_cholesky: matrix not positive definite at row ${i}')
				}
				l[i * d_in + j] = math.sqrt(sum)
			} else {
				l[i * d_in + j] = sum / l[j * d_in + j]
			}
		}
	}

	mut out := []f32{len: d_in * d_out}
	mut z := []f64{len: d_in}
	mut w_col := []f64{len: d_in}
	for col in 0 .. d_out {
		// Forward substitution: L z = c
		for i in 0 .. d_in {
			mut sum := xty[i * d_out + col]
			for k in 0 .. i {
				sum -= l[i * d_in + k] * z[k]
			}
			z[i] = sum / l[i * d_in + i]
		}
		// Back substitution: L^T w = z
		for i := d_in - 1; i >= 0; i-- {
			mut sum := z[i]
			for k in i + 1 .. d_in {
				sum -= l[k * d_in + i] * w_col[k]
			}
			w_col[i] = sum / l[i * d_in + i]
		}
		for i in 0 .. d_in {
			out[i * d_out + col] = f32(w_col[i])
		}
	}
	return out
}

fn aqua_sign_bit(seed u64, idx int) f32 {
	mut z := seed ^ (u64(idx) * 0x9e3779b97f4a7c15)
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	z = z ^ (z >> 31)
	return if (z & 1) == 0 { f32(1.0) } else { f32(-1.0) }
}

fn aqua_largest_pow2(n int) int {
	mut p := 1
	for p * 2 <= n {
		p *= 2
	}
	return p
}

fn aqua_fwht_inplace(mut v []f32, off int, len int) {
	if len <= 1 {
		return
	}
	mut h := 1
	for h < len {
		for i := 0; i < len; i += h * 2 {
			for j in i .. i + h {
				a := v[off + j]
				b := v[off + j + h]
				v[off + j] = a + b
				v[off + j + h] = a - b
			}
		}
		h <<= 1
	}
	inv := f32(1.0 / math.sqrt(f64(len)))
	for i in 0 .. len {
		v[off + i] *= inv
	}
}

fn aqua_rht_forward(src []f32, group_size int, seed u64) []f32 {
	mut out := src.clone()
	for i in 0 .. out.len {
		out[i] *= aqua_sign_bit(seed, i)
	}
	blk := aqua_largest_pow2(if group_size > 0 { group_size } else { 32 })
	mut pos := 0
	for pos + blk <= out.len {
		aqua_fwht_inplace(mut out, pos, blk)
		pos += blk
	}
	return out
}

fn aqua_rht_inverse(src []f32, group_size int, seed u64) []f32 {
	mut out := src.clone()
	blk := aqua_largest_pow2(if group_size > 0 { group_size } else { 32 })
	mut pos := 0
	for pos + blk <= out.len {
		aqua_fwht_inplace(mut out, pos, blk)
		pos += blk
	}
	for i in 0 .. out.len {
		out[i] *= aqua_sign_bit(seed, i)
	}
	return out
}

// aqua_quantize_residual_2bit packs 4 2-bit codes per byte using RHT + Gaussian Lloyd-Max
// or asymmetric uniform 2-bit RTN when use_rht is false.
pub fn aqua_quantize_residual_2bit(residual []f32, group_size int, use_rht bool, seed u64) ([]u8, []f32) {
	n := residual.len
	if n == 0 {
		return []u8{}, []f32{}
	}
	gs := if group_size > 0 { group_size } else { 32 }
	num_groups := (n + gs - 1) / gs
	num_bytes := if n >= 0 && n <= 65536 {
		contracts.aqua_2bit_packed_bytes(n)
	} else {
		(n + 3) / 4
	}
	mut codes := []u8{len: num_bytes}

	if use_rht {
		rot := aqua_rht_forward(residual, gs, seed)
		mut scales := []f32{len: num_groups}
		for g in 0 .. num_groups {
			start := g * gs
			end := if start + gs < n { start + gs } else { n }
			mut sq := f64(0.0)
			for i in start .. end {
				v := f64(rot[i])
				sq += v * v
			}
			rms := f32(math.sqrt(sq / f64(end - start)))
			scale := if rms > 1e-8 { rms } else { f32(1.0) }
			scales[g] = scale
			inv := f32(1.0) / scale
			for i in start .. end {
				x := rot[i] * inv
				mut c := u8(3)
				if x < aqua_lm2_thresholds[0] {
					c = 0
				} else if x < aqua_lm2_thresholds[1] {
					c = 1
				} else if x < aqua_lm2_thresholds[2] {
					c = 2
				}
				codes[i >> 2] |= (c << u8((i & 3) * 2))
			}
		}
		return codes, scales
	}

	// Asymmetric uniform 2-bit RTN: stores [min_val, step] per group.
	mut scales := []f32{len: num_groups * 2}
	for g in 0 .. num_groups {
		start := g * gs
		end := if start + gs < n { start + gs } else { n }
		mut vmin := residual[start]
		mut vmax := residual[start]
		for i in start + 1 .. end {
			if residual[i] < vmin {
				vmin = residual[i]
			}
			if residual[i] > vmax {
				vmax = residual[i]
			}
		}
		span := vmax - vmin
		step := if span > 1e-8 { span / f32(3.0) } else { f32(0.0) }
		scales[g * 2] = vmin
		scales[g * 2 + 1] = step
		for i in start .. end {
			mut q := 0
			if step > 0.0 {
				q = int(math.round(f64((residual[i] - vmin) / step)))
				if q < 0 {
					q = 0
				} else if q > 3 {
					q = 3
				}
			}
			codes[i >> 2] |= (u8(q) << u8((i & 3) * 2))
		}
	}
	return codes, scales
}

pub fn aqua_dequantize_residual_2bit(codes []u8, scales []f32, n int, group_size int, use_rht bool, seed u64) []f32 {
	if n <= 0 {
		return []f32{}
	}
	gs := if group_size > 0 { group_size } else { 32 }
	num_groups := (n + gs - 1) / gs
	mut out := []f32{len: n}

	if use_rht {
		for g in 0 .. num_groups {
			start := g * gs
			end := if start + gs < n { start + gs } else { n }
			scale := if g < scales.len { scales[g] } else { f32(1.0) }
			for i in start .. end {
				c := int((codes[i >> 2] >> u8((i & 3) * 2)) & 0x03)
				out[i] = aqua_lm2_centroids[c] * scale
			}
		}
		return aqua_rht_inverse(out, gs, seed)
	}

	for g in 0 .. num_groups {
		start := g * gs
		end := if start + gs < n { start + gs } else { n }
		vmin := if g * 2 < scales.len { scales[g * 2] } else { f32(0.0) }
		step := if g * 2 + 1 < scales.len { scales[g * 2 + 1] } else { f32(0.0) }
		for i in start .. end {
			c := int((codes[i >> 2] >> u8((i & 3) * 2)) & 0x03)
			out[i] = vmin + f32(c) * step
		}
	}
	return out
}

// 4-bit symmetric anchor quantizer (2 codes/byte, signed [-7, 7] biased by +8).
fn aqua_quantize_4bit_anchor(src []f32, group_size int) ([]u8, []f32) {
	n := src.len
	if n == 0 {
		return []u8{}, []f32{}
	}
	gs := if group_size > 0 { group_size } else { 32 }
	num_groups := (n + gs - 1) / gs
	mut codes := []u8{len: (n + 1) / 2}
	mut scales := []f32{len: num_groups}
	for g in 0 .. num_groups {
		start := g * gs
		end := if start + gs < n { start + gs } else { n }
		mut absmax := f32(0.0)
		for i in start .. end {
			a := if src[i] < 0.0 { -src[i] } else { src[i] }
			if a > absmax {
				absmax = a
			}
		}
		scale := if absmax > 1e-8 { absmax / f32(7.0) } else { f32(1.0) }
		scales[g] = scale
		inv := f32(1.0) / scale
		for i in start .. end {
			mut q := int(math.round(f64(src[i] * inv)))
			if q < -7 {
				q = -7
			} else if q > 7 {
				q = 7
			}
			nib := u8(q + 8) & 0x0f
			if (i & 1) == 0 {
				codes[i >> 1] |= nib
			} else {
				codes[i >> 1] |= (nib << 4)
			}
		}
	}
	return codes, scales
}

fn aqua_dequantize_4bit_anchor(codes []u8, scales []f32, n int, group_size int) []f32 {
	if n <= 0 {
		return []f32{}
	}
	gs := if group_size > 0 { group_size } else { 32 }
	num_groups := (n + gs - 1) / gs
	mut out := []f32{len: n}
	for g in 0 .. num_groups {
		start := g * gs
		end := if start + gs < n { start + gs } else { n }
		scale := if g < scales.len { scales[g] } else { f32(1.0) }
		for i in start .. end {
			nib := if (i & 1) == 0 { codes[i >> 1] & 0x0f } else { (codes[i >> 1] >> 4) & 0x0f }
			out[i] = f32(int(nib) - 8) * scale
		}
	}
	return out
}

fn aqua_linear_predict(x []f32, w []f32, b []f32, d_in int, d_out int) []f32 {
	mut y := []f32{len: d_out}
	for j in 0 .. d_out {
		mut acc := f64(b[j])
		for i in 0 .. d_in {
			acc += f64(x[i]) * f64(w[i * d_out + j])
		}
		y[j] = f32(acc)
	}
	return y
}

fn aqua_concat_vec(a []f32, b []f32) []f32 {
	mut out := []f32{len: a.len + b.len}
	for i in 0 .. a.len {
		out[i] = a[i]
	}
	for i in 0 .. b.len {
		out[a.len + i] = b[i]
	}
	return out
}

// aqua_calibrate_model implements Algorithm 1 (sequential quantizer-specific layer calibration).
pub fn aqua_calibrate_model(cfg AquaKvConfig, keys_by_layer [][][]f32, vals_by_layer [][][]f32) !AquaKvPredictorSet {
	n_layers := keys_by_layer.len
	if n_layers == 0 || vals_by_layer.len != n_layers {
		return error('aqua_calibrate_model: layer count mismatch')
	}
	mut preds := []AquaLayerPredictor{cap: n_layers}
	mut k_prev_rec := [][]f32{}
	mut v_prev_rec := [][]f32{}

	for l in 0 .. n_layers {
		k_cur := keys_by_layer[l]
		v_cur := vals_by_layer[l]
		seq_len := k_cur.len
		if seq_len == 0 || v_cur.len != seq_len {
			return error('aqua_calibrate_model: empty or mismatched layer ${l}')
		}

		if l == 0 {
			preds << AquaLayerPredictor{
				layer_idx:        0
				kv_layer_idx:     0
				src_kv_layer_idx: -1
				is_anchor:        true
				pre_rope_keys:    cfg.pre_rope_keys
				d_in_k:           cfg.d_k
				d_out_k:          cfg.d_k
				d_in_v:           cfg.d_v
				d_out_v:          cfg.d_v
			}
			k_prev_rec = [][]f32{len: seq_len}
			v_prev_rec = [][]f32{len: seq_len}
			for t in 0 .. seq_len {
				if t < cfg.sink_tokens {
					k_prev_rec[t] = k_cur[t].clone()
					v_prev_rec[t] = v_cur[t].clone()
				} else {
					kc, ks := aqua_quantize_4bit_anchor(k_cur[t], cfg.group_size)
					vc, vs := aqua_quantize_4bit_anchor(v_cur[t], cfg.group_size)
					k_prev_rec[t] = aqua_dequantize_4bit_anchor(kc, ks, cfg.d_k, cfg.group_size)
					v_prev_rec[t] = aqua_dequantize_4bit_anchor(vc, vs, cfg.d_v, cfg.group_size)
				}
			}
			continue
		}

		// Key predictor: K_hat_{l-1} -> K_l (skipping sink tokens).
		mut acc_k := new_aqua_ridge_accum(cfg.d_k, cfg.d_k)
		for t in cfg.sink_tokens .. seq_len {
			acc_k.add_sample(k_prev_rec[t], k_cur[t])
		}
		w_k, b_k := acc_k.solve(cfg.ridge_lambda)!

		// Reconstruct K_hat_l using the fitted predictor + 2-bit residual quantizer.
		mut k_cur_rec := [][]f32{len: seq_len}
		for t in 0 .. seq_len {
			if t < cfg.sink_tokens {
				k_cur_rec[t] = k_cur[t].clone()
				continue
			}
			kp := aqua_linear_predict(k_prev_rec[t], w_k, b_k, cfg.d_k, cfg.d_k)
			mut res := []f32{len: cfg.d_k}
			for d in 0 .. cfg.d_k {
				res[d] = k_cur[t][d] - kp[d]
			}
			rc, rs := aqua_quantize_residual_2bit(res, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			rq := aqua_dequantize_residual_2bit(rc, rs, cfg.d_k, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			mut rec := []f32{len: cfg.d_k}
			for d in 0 .. cfg.d_k {
				rec[d] = kp[d] + rq[d]
			}
			k_cur_rec[t] = rec
		}

		// Value predictor: [V_hat_{l-1}; K_hat_l] -> V_l (skipping sink tokens).
		d_in_v := cfg.d_v + cfg.d_k
		mut acc_v := new_aqua_ridge_accum(d_in_v, cfg.d_v)
		for t in cfg.sink_tokens .. seq_len {
			xv := aqua_concat_vec(v_prev_rec[t], k_cur_rec[t])
			acc_v.add_sample(xv, v_cur[t])
		}
		w_v, b_v := acc_v.solve(cfg.ridge_lambda)!

		// Reconstruct V_hat_l for next layer calibration.
		mut v_cur_rec := [][]f32{len: seq_len}
		for t in 0 .. seq_len {
			if t < cfg.sink_tokens {
				v_cur_rec[t] = v_cur[t].clone()
				continue
			}
			xv := aqua_concat_vec(v_prev_rec[t], k_cur_rec[t])
			vp := aqua_linear_predict(xv, w_v, b_v, d_in_v, cfg.d_v)
			mut res := []f32{len: cfg.d_v}
			for d in 0 .. cfg.d_v {
				res[d] = v_cur[t][d] - vp[d]
			}
			rc, rs := aqua_quantize_residual_2bit(res, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			rq := aqua_dequantize_residual_2bit(rc, rs, cfg.d_v, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			mut rec := []f32{len: cfg.d_v}
			for d in 0 .. cfg.d_v {
				rec[d] = vp[d] + rq[d]
			}
			v_cur_rec[t] = rec
		}

		preds << AquaLayerPredictor{
			layer_idx:        l
			kv_layer_idx:     l
			src_kv_layer_idx: l - 1
			is_anchor:        false
			pre_rope_keys:    cfg.pre_rope_keys
			d_in_k:           cfg.d_k
			d_out_k:          cfg.d_k
			w_k:              w_k
			b_k:              b_k
			d_in_v:           d_in_v
			d_out_v:          cfg.d_v
			w_v:              w_v
			b_v:              b_v
		}
		k_prev_rec = k_cur_rec.clone()
		v_prev_rec = v_cur_rec.clone()
	}

	return AquaKvPredictorSet{
		cfg:    cfg
		layers: preds
	}
}

// aqua_calibrate_hybrid_model calibrates AQUA-KV predictors across the full-attention
// KV layers of a hybrid GDN + Full-Attention model, chaining prev_attn_kv_idx -> cur_attn_kv_idx
// with periodic 4-bit anchor resets every anchor_stride KV layers (and always at kv_idx == 0).
pub fn aqua_calibrate_hybrid_model(attn_layer_indices []int, anchor_stride int, keys_by_kv_layer [][][]f32, vals_by_kv_layer [][][]f32, cfg AquaKvConfig) ![]AquaLayerPredictor {
	n_kv := attn_layer_indices.len
	if n_kv == 0 || keys_by_kv_layer.len != n_kv || vals_by_kv_layer.len != n_kv {
		return error('aqua_calibrate_hybrid_model: kv layer count mismatch')
	}
	mut preds := []AquaLayerPredictor{cap: n_kv}
	mut k_prev_rec := [][]f32{}
	mut v_prev_rec := [][]f32{}
	mut last_anchor_idx := 0

	for kv_idx in 0 .. n_kv {
		model_layer := attn_layer_indices[kv_idx]
		k_cur := keys_by_kv_layer[kv_idx]
		v_cur := vals_by_kv_layer[kv_idx]
		seq_len := k_cur.len
		if seq_len == 0 || v_cur.len != seq_len {
			return error('aqua_calibrate_hybrid_model: empty or mismatched kv layer ${kv_idx}')
		}

		is_anchor := kv_idx == 0 || (anchor_stride > 0 && (kv_idx % anchor_stride) == 0)
		if is_anchor {
			last_anchor_idx = kv_idx
			preds << AquaLayerPredictor{
				layer_idx:        model_layer
				kv_layer_idx:     kv_idx
				src_kv_layer_idx: -1
				is_anchor:        true
				pre_rope_keys:    cfg.pre_rope_keys
				d_in_k:           cfg.d_k
				d_out_k:          cfg.d_k
				d_in_v:           cfg.d_v
				d_out_v:          cfg.d_v
			}
			k_prev_rec = [][]f32{len: seq_len}
			v_prev_rec = [][]f32{len: seq_len}
			for t in 0 .. seq_len {
				if t < cfg.sink_tokens {
					k_prev_rec[t] = k_cur[t].clone()
					v_prev_rec[t] = v_cur[t].clone()
				} else {
					kc, ks := aqua_quantize_4bit_anchor(k_cur[t], cfg.group_size)
					vc, vs := aqua_quantize_4bit_anchor(v_cur[t], cfg.group_size)
					k_prev_rec[t] = aqua_dequantize_4bit_anchor(kc, ks, cfg.d_k, cfg.group_size)
					v_prev_rec[t] = aqua_dequantize_4bit_anchor(vc, vs, cfg.d_v, cfg.group_size)
				}
			}
			continue
		}

		// Chain from previous full-attention KV layer (kv_idx - 1) -> kv_idx.
		if n_kv >= 1 && n_kv <= 1024 && last_anchor_idx >= 0 && last_anchor_idx < n_kv
			&& kv_idx >= last_anchor_idx && kv_idx < n_kv {
			assert contracts.aqua_hybrid_chain_acyclic(kv_idx, last_anchor_idx, n_kv) == kv_idx - last_anchor_idx
		}
		mut acc_k := new_aqua_ridge_accum(cfg.d_k, cfg.d_k)
		for t in cfg.sink_tokens .. seq_len {
			acc_k.add_sample(k_prev_rec[t], k_cur[t])
		}
		w_k, b_k := acc_k.solve(cfg.ridge_lambda)!

		mut k_cur_rec := [][]f32{len: seq_len}
		for t in 0 .. seq_len {
			if t < cfg.sink_tokens {
				k_cur_rec[t] = k_cur[t].clone()
				continue
			}
			kp := aqua_linear_predict(k_prev_rec[t], w_k, b_k, cfg.d_k, cfg.d_k)
			mut res := []f32{len: cfg.d_k}
			for d in 0 .. cfg.d_k {
				res[d] = k_cur[t][d] - kp[d]
			}
			rc, rs := aqua_quantize_residual_2bit(res, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			rq := aqua_dequantize_residual_2bit(rc, rs, cfg.d_k, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			mut rec := []f32{len: cfg.d_k}
			for d in 0 .. cfg.d_k {
				rec[d] = kp[d] + rq[d]
			}
			k_cur_rec[t] = rec
		}

		d_in_v := cfg.d_v + cfg.d_k
		mut acc_v := new_aqua_ridge_accum(d_in_v, cfg.d_v)
		for t in cfg.sink_tokens .. seq_len {
			xv := aqua_concat_vec(v_prev_rec[t], k_cur_rec[t])
			acc_v.add_sample(xv, v_cur[t])
		}
		w_v, b_v := acc_v.solve(cfg.ridge_lambda)!

		mut v_cur_rec := [][]f32{len: seq_len}
		for t in 0 .. seq_len {
			if t < cfg.sink_tokens {
				v_cur_rec[t] = v_cur[t].clone()
				continue
			}
			xv := aqua_concat_vec(v_prev_rec[t], k_cur_rec[t])
			vp := aqua_linear_predict(xv, w_v, b_v, d_in_v, cfg.d_v)
			mut res := []f32{len: cfg.d_v}
			for d in 0 .. cfg.d_v {
				res[d] = v_cur[t][d] - vp[d]
			}
			rc, rs := aqua_quantize_residual_2bit(res, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			rq := aqua_dequantize_residual_2bit(rc, rs, cfg.d_v, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			mut rec := []f32{len: cfg.d_v}
			for d in 0 .. cfg.d_v {
				rec[d] = vp[d] + rq[d]
			}
			v_cur_rec[t] = rec
		}

		preds << AquaLayerPredictor{
			layer_idx:        model_layer
			kv_layer_idx:     kv_idx
			src_kv_layer_idx: kv_idx - 1
			is_anchor:        false
			pre_rope_keys:    cfg.pre_rope_keys
			d_in_k:           cfg.d_k
			d_out_k:          cfg.d_k
			w_k:              w_k
			b_k:              b_k
			d_in_v:           d_in_v
			d_out_v:          cfg.d_v
			w_v:              w_v
			b_v:              b_v
		}
		k_prev_rec = k_cur_rec.clone()
		v_prev_rec = v_cur_rec.clone()
	}

	return preds
}

// aqua_encode_layer implements Algorithm 2 with exact FP32 sink and recent-window preservation.
pub fn aqua_encode_layer(pred AquaLayerPredictor, cfg AquaKvConfig, k_layer [][]f32, v_layer [][]f32, k_prev_rec [][]f32, v_prev_rec [][]f32) (AquaEncodedLayer, [][]f32, [][]f32) {
	seq_len := k_layer.len
	sink_n := if cfg.sink_tokens < seq_len { cfg.sink_tokens } else { seq_len }
	rem := seq_len - sink_n
	recent_n := if cfg.recent_window < rem { cfg.recent_window } else { rem }
	mid_start := sink_n
	mid_end := seq_len - recent_n
	mid_n := mid_end - mid_start

	mut sink_k := []f32{cap: sink_n * cfg.d_k}
	mut sink_v := []f32{cap: sink_n * cfg.d_v}
	mut recent_k := []f32{cap: recent_n * cfg.d_k}
	mut recent_v := []f32{cap: recent_n * cfg.d_v}
	mut k_rec := [][]f32{len: seq_len}
	mut v_rec := [][]f32{len: seq_len}

	for t in 0 .. sink_n {
		sink_k << k_layer[t]
		sink_v << v_layer[t]
		k_rec[t] = k_layer[t].clone()
		v_rec[t] = v_layer[t].clone()
	}

	mut k_mid_flat := []f32{len: mid_n * cfg.d_k}
	mut v_mid_flat := []f32{len: mid_n * cfg.d_v}
	mut k_codes := []u8{}
	mut k_scales := []f32{}
	mut v_codes := []u8{}
	mut v_scales := []f32{}

	if mid_n > 0 {
		if pred.is_anchor {
			for m in 0 .. mid_n {
				t := mid_start + m
				for d in 0 .. cfg.d_k {
					k_mid_flat[m * cfg.d_k + d] = k_layer[t][d]
				}
				for d in 0 .. cfg.d_v {
					v_mid_flat[m * cfg.d_v + d] = v_layer[t][d]
				}
			}
			k_codes, k_scales = aqua_quantize_4bit_anchor(k_mid_flat, cfg.group_size)
			v_codes, v_scales = aqua_quantize_4bit_anchor(v_mid_flat, cfg.group_size)
			k_dq := aqua_dequantize_4bit_anchor(k_codes, k_scales, mid_n * cfg.d_k, cfg.group_size)
			v_dq := aqua_dequantize_4bit_anchor(v_codes, v_scales, mid_n * cfg.d_v, cfg.group_size)
			for m in 0 .. mid_n {
				t := mid_start + m
				k_rec[t] = k_dq[m * cfg.d_k..(m + 1) * cfg.d_k].clone()
				v_rec[t] = v_dq[m * cfg.d_v..(m + 1) * cfg.d_v].clone()
			}
		} else {
			mut k_preds := [][]f32{len: mid_n}
			for m in 0 .. mid_n {
				t := mid_start + m
				kp := aqua_linear_predict(k_prev_rec[t], pred.w_k, pred.b_k, pred.d_in_k, pred.d_out_k)
				k_preds[m] = kp
				for d in 0 .. cfg.d_k {
					k_mid_flat[m * cfg.d_k + d] = k_layer[t][d] - kp[d]
				}
			}
			k_codes, k_scales = aqua_quantize_residual_2bit(k_mid_flat, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			k_res_dq := aqua_dequantize_residual_2bit(k_codes, k_scales, mid_n * cfg.d_k, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			for m in 0 .. mid_n {
				t := mid_start + m
				mut rec := []f32{len: cfg.d_k}
				for d in 0 .. cfg.d_k {
					rec[d] = k_preds[m][d] + k_res_dq[m * cfg.d_k + d]
				}
				k_rec[t] = rec
			}

			mut v_preds := [][]f32{len: mid_n}
			for m in 0 .. mid_n {
				t := mid_start + m
				xv := aqua_concat_vec(v_prev_rec[t], k_rec[t])
				vp := aqua_linear_predict(xv, pred.w_v, pred.b_v, pred.d_in_v, pred.d_out_v)
				v_preds[m] = vp
				for d in 0 .. cfg.d_v {
					v_mid_flat[m * cfg.d_v + d] = v_layer[t][d] - vp[d]
				}
			}
			v_codes, v_scales = aqua_quantize_residual_2bit(v_mid_flat, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			v_res_dq := aqua_dequantize_residual_2bit(v_codes, v_scales, mid_n * cfg.d_v, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			for m in 0 .. mid_n {
				t := mid_start + m
				mut rec := []f32{len: cfg.d_v}
				for d in 0 .. cfg.d_v {
					rec[d] = v_preds[m][d] + v_res_dq[m * cfg.d_v + d]
				}
				v_rec[t] = rec
			}
		}
	}

	for t in mid_end .. seq_len {
		recent_k << k_layer[t]
		recent_v << v_layer[t]
		k_rec[t] = k_layer[t].clone()
		v_rec[t] = v_layer[t].clone()
	}

	enc := AquaEncodedLayer{
		layer_idx:     pred.layer_idx
		seq_len:       seq_len
		d_k:           cfg.d_k
		d_v:           cfg.d_v
		sink_tokens:   sink_n
		recent_window: recent_n
		is_anchor:     pred.is_anchor
		sink_k:        sink_k
		sink_v:        sink_v
		recent_k:      recent_k
		recent_v:      recent_v
		mid_tokens:    mid_n
		k_codes:       k_codes
		k_scales:      k_scales
		v_codes:       v_codes
		v_scales:      v_scales
	}
	return enc, k_rec, v_rec
}

// aqua_decode_layer implements Algorithm 3 (exact sink/recent restoration + predicted residual decode).
pub fn aqua_decode_layer(enc AquaEncodedLayer, pred AquaLayerPredictor, cfg AquaKvConfig, k_prev_rec [][]f32, v_prev_rec [][]f32) ([][]f32, [][]f32) {
	mut k_out := [][]f32{len: enc.seq_len}
	mut v_out := [][]f32{len: enc.seq_len}

	for t in 0 .. enc.sink_tokens {
		k_out[t] = enc.sink_k[t * enc.d_k..(t + 1) * enc.d_k].clone()
		v_out[t] = enc.sink_v[t * enc.d_v..(t + 1) * enc.d_v].clone()
	}

	mid_start := enc.sink_tokens
	mid_end := enc.seq_len - enc.recent_window
	if enc.mid_tokens > 0 {
		if enc.is_anchor {
			k_dq := aqua_dequantize_4bit_anchor(enc.k_codes, enc.k_scales, enc.mid_tokens * enc.d_k, cfg.group_size)
			v_dq := aqua_dequantize_4bit_anchor(enc.v_codes, enc.v_scales, enc.mid_tokens * enc.d_v, cfg.group_size)
			for m in 0 .. enc.mid_tokens {
				t := mid_start + m
				k_out[t] = k_dq[m * enc.d_k..(m + 1) * enc.d_k].clone()
				v_out[t] = v_dq[m * enc.d_v..(m + 1) * enc.d_v].clone()
			}
		} else {
			k_res_dq := aqua_dequantize_residual_2bit(enc.k_codes, enc.k_scales, enc.mid_tokens * enc.d_k, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			for m in 0 .. enc.mid_tokens {
				t := mid_start + m
				kp := aqua_linear_predict(k_prev_rec[t], pred.w_k, pred.b_k, pred.d_in_k, pred.d_out_k)
				mut rec := []f32{len: enc.d_k}
				for d in 0 .. enc.d_k {
					rec[d] = kp[d] + k_res_dq[m * enc.d_k + d]
				}
				k_out[t] = rec
			}
			v_res_dq := aqua_dequantize_residual_2bit(enc.v_codes, enc.v_scales, enc.mid_tokens * enc.d_v, cfg.group_size, cfg.use_rht, cfg.rht_seed)
			for m in 0 .. enc.mid_tokens {
				t := mid_start + m
				xv := aqua_concat_vec(v_prev_rec[t], k_out[t])
				vp := aqua_linear_predict(xv, pred.w_v, pred.b_v, pred.d_in_v, pred.d_out_v)
				mut rec := []f32{len: enc.d_v}
				for d in 0 .. enc.d_v {
					rec[d] = vp[d] + v_res_dq[m * enc.d_v + d]
				}
				v_out[t] = rec
			}
		}
	}

	for r in 0 .. enc.recent_window {
		t := mid_end + r
		k_out[t] = enc.recent_k[r * enc.d_k..(r + 1) * enc.d_k].clone()
		v_out[t] = enc.recent_v[r * enc.d_v..(r + 1) * enc.d_v].clone()
	}

	return k_out, v_out
}
