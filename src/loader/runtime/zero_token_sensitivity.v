module runtime

import math

// Layer-mean ridge prior for cold MoE imatrix calibration, FP16-scale-first
// 1-pass coordinate refinement, zero-token 11x11 Gauss-Hermite analytical
// SwiGLU moment sensitivity scorer, and streaming 1-shard FP32 LoRA fusion.

// 11-point Gauss-Hermite abscissas x_i and weights w_i for weight exp(-x^2) on (-inf, inf).
const gh11_x = [
	-3.6684708465595825,
	-2.7832900997816518,
	-2.0259480158257553,
	-1.3265570844949328,
	-0.6568095668820998,
	0.0,
	0.6568095668820998,
	1.3265570844949328,
	2.0259480158257553,
	2.7832900997816518,
	3.6684708465595825,
]!

const gh11_w = [
	1.4395603937142582e-6,
	3.4681946632334632e-4,
	1.1911395444911534e-2,
	1.1722787516770850e-1,
	4.2935975235612500e-1,
	6.5475928691459190e-1,
	4.2935975235612500e-1,
	1.1722787516770850e-1,
	1.1911395444911534e-2,
	3.4681946632334632e-4,
	1.4395603937142582e-6,
]!

const inv_sqrt_pi = 0.56418958354775628695
const sqrt_two = 1.41421356237309504880

// Layer-mean ridge prior for cold MoE imatrix calibration:
//   I_damped = (n_e * I_e + lambda * n_bar * I_layer) / (n_e + lambda)
pub fn ridge_damped_expert_imatrix(i_e []f64, i_layer []f64, n_e f64, n_bar f64, lambda f64) ![]f64 {
	if i_e.len != i_layer.len {
		return error('ridge_damped_expert_imatrix: length mismatch (${i_e.len} != ${i_layer.len})')
	}
	if math.is_nan(n_e) || math.is_inf(n_e, 0) || n_e < 0.0 {
		return error('ridge_damped_expert_imatrix: invalid n_e ${n_e}')
	}
	if math.is_nan(n_bar) || math.is_inf(n_bar, 0) || n_bar < 0.0 {
		return error('ridge_damped_expert_imatrix: invalid n_bar ${n_bar}')
	}
	if math.is_nan(lambda) || math.is_inf(lambda, 0) || lambda < 0.0 {
		return error('ridge_damped_expert_imatrix: invalid lambda ${lambda}')
	}
	denom := n_e + lambda
	mut out := []f64{len: i_e.len}
	for idx := 0; idx < i_e.len; idx++ {
		ve := i_e[idx]
		vl := i_layer[idx]
		if math.is_nan(ve) || math.is_inf(ve, 0) || math.is_nan(vl) || math.is_inf(vl, 0) {
			return error('ridge_damped_expert_imatrix: non-finite imatrix entry at ${idx}')
		}
		if denom == 0.0 {
			out[idx] = vl
		} else {
			out[idx] = (n_e * ve + lambda * n_bar * vl) / denom
		}
	}
	return out
}

pub struct Fp16ScaleRefineResult {
pub:
	scale_f16   u16
	scale_f32   f32
	codes       []i8
	rtn_mse     f64
	refined_mse f64
}

fn sens_f32_to_fp16_rne(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & u32(0x8000))
	exp := int((bits >> 23) & u32(0xff)) - 127
	mant := bits & u32(0x7fffff)
	if exp == 128 {
		if mant != 0 {
			return sign | u16(0x7e00)
		}
		return sign | u16(0x7c00)
	}
	if exp > 15 {
		return sign | u16(0x7bff) // clamp to max finite FP16 for scale safety
	}
	if exp < -25 {
		return sign
	}
	if exp == -25 {
		return if mant > 0 { sign | u16(1) } else { sign }
	}
	if exp < -14 {
		full_m := mant | u32(0x800000)
		shift := u32(-14 - exp + 13)
		half_bit := u32(1) << (shift - 1)
		rem_mask := (u32(1) << shift) - 1
		rem := full_m & rem_mask
		mut q := full_m >> shift
		if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
			q++
		}
		return sign | u16(q)
	}
	mut f16_exp := u32(exp + 15)
	rem := mant & u32(0x1fff)
	mut f16_m := mant >> 13
	if rem > u32(0x1000) || (rem == u32(0x1000) && (f16_m & 1) != 0) {
		f16_m++
		if f16_m >= u32(0x400) {
			f16_m = 0
			f16_exp++
			if f16_exp >= 31 {
				return sign | u16(0x7bff)
			}
		}
	}
	return sign | u16((f16_exp << 10) | f16_m)
}

fn sens_fp16_to_f32(h u16) f32 {
	sign := u32(h >> 15) & 1
	exp := u32(h >> 10) & 0x1f
	mant := u32(h) & 0x3ff
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign << 31
		} else {
			mut m := mant
			mut e := int(-14)
			for (m & 0x400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x3ff
			bits = (sign << 31) | (u32(e + 127) << 23) | (m << 13)
		}
	} else if exp == 31 {
		bits = (sign << 31) | (u32(0xff) << 23) | (mant << 13)
	} else {
		bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13)
	}
	return math.f32_from_bits(bits)
}

fn eval_quant_codes_and_mse(weights []f32, imatrix []f64, scale_f32 f32, qmax int) ([]i8, f64) {
	mut codes := []i8{len: weights.len}
	mut weighted_err := 0.0
	mut weight_sum := 0.0
	inv_s := if scale_f32 > 0.0 { 1.0 / f64(scale_f32) } else { 0.0 }
	for i, w in weights {
		imp := if imatrix.len > 0 { imatrix[i] } else { 1.0 }
		mut q := 0
		if scale_f32 > 0.0 {
			qf := math.round(f64(w) * inv_s)
			qmax_f := f64(qmax)
			q = if math.is_nan(qf) {
				0
			} else if qf >= qmax_f {
				qmax
			} else if qf <= -qmax_f {
				-qmax
			} else {
				int(qf)
			}
		}
		codes[i] = i8(q)
		diff := f64(w) - f64(scale_f32) * f64(q)
		weighted_err += imp * diff * diff
		weight_sum += imp
	}
	mse := if weight_sum > 0.0 { weighted_err / weight_sum } else { 0.0 }
	return codes, mse
}

// FP16-scale-first 1-pass coordinate refinement guaranteeing refined_mse <= rtn_mse.
pub fn refine_fp16_scale_coord(weights []f32, imatrix []f64, qmax int) !Fp16ScaleRefineResult {
	if weights.len == 0 {
		return error('refine_fp16_scale_coord: empty weights')
	}
	if qmax < 1 || qmax > 127 {
		return error('refine_fp16_scale_coord: qmax ${qmax} out of range [1, 127]')
	}
	if imatrix.len != 0 && imatrix.len != weights.len {
		return error('refine_fp16_scale_coord: imatrix len ${imatrix.len} != weights len ${weights.len}')
	}
	mut max_abs := f32(0.0)
	for i, w in weights {
		if math.is_nan(f64(w)) || math.is_inf(f64(w), 0) {
			return error('refine_fp16_scale_coord: non-finite weight at ${i}')
		}
		aw := f32(math.abs(f64(w)))
		if aw > max_abs {
			max_abs = aw
		}
		if imatrix.len > 0 {
			imp := imatrix[i]
			if math.is_nan(imp) || math.is_inf(imp, 0) || imp < 0.0 {
				return error('refine_fp16_scale_coord: invalid imatrix weight at ${i}')
			}
		}
	}
	if max_abs == 0.0 {
		return Fp16ScaleRefineResult{
			scale_f16:   u16(0)
			scale_f32:   f32(0.0)
			codes:       []i8{len: weights.len}
			rtn_mse:     0.0
			refined_mse: 0.0
		}
	}
	rtn_scale_raw := max_abs / f32(qmax)
	mut best_h := sens_f32_to_fp16_rne(rtn_scale_raw)
	if best_h == 0 {
		best_h = u16(1) // smallest positive FP16 subnormal
	}
	mut best_s := sens_fp16_to_f32(best_h)
	mut best_codes, rtn_mse := eval_quant_codes_and_mse(weights, imatrix, best_s, qmax)
	mut best_mse := rtn_mse

	// 1-pass coordinate refinement: closed-form optimal scale given RTN codes,
	// rounded to FP16 first, checking +/- 1 FP16 ULP neighbors.
	mut num := 0.0
	mut den := 0.0
	for i, w in weights {
		imp := if imatrix.len > 0 { imatrix[i] } else { 1.0 }
		qf := f64(best_codes[i])
		num += imp * f64(w) * qf
		den += imp * qf * qf
	}
	if den > 0.0 && num > 0.0 {
		s_opt := f32(num / den)
		cand_h := sens_f32_to_fp16_rne(s_opt)
		mut cands := []u16{cap: 3}
		if cand_h > 0 && cand_h < u16(0x7c00) {
			cands << cand_h
		}
		if cand_h > 1 && cand_h < u16(0x7c00) {
			cands << cand_h - 1
		}
		if cand_h + 1 < u16(0x7c00) {
			cands << cand_h + 1
		}
		for ch in cands {
			cs := sens_fp16_to_f32(ch)
			if cs <= 0.0 {
				continue
			}
			cc, cmse := eval_quant_codes_and_mse(weights, imatrix, cs, qmax)
			if cmse < best_mse {
				best_mse = cmse
				best_h = ch
				best_s = cs
				best_codes = cc.clone()
			}
		}
	}
	return Fp16ScaleRefineResult{
		scale_f16:   best_h
		scale_f32:   best_s
		codes:       best_codes
		rtn_mse:     rtn_mse
		refined_mse: best_mse
	}
}

pub struct SwiGluSensitivityScore {
pub:
	mean_y           f64
	second_moment_y2 f64
	var_y            f64
	gate_grad_moment f64
	up_grad_moment   f64
	sensitivity      f64
}

// Zero-token 11x11 Gauss-Hermite analytical SwiGLU moment sensitivity scorer
// for dataset-free mixed-precision layer/head sensitivity ranking.
// Computes exact bivariate Gaussian moments of y = SiLU(g) * u where
// g ~ N(0, sigma_g^2), u ~ N(0, sigma_u^2), Corr(g, u) = rho.
pub fn analytical_swiglu_moment_score(sigma_g f64, sigma_u f64, rho f64, down_rms f64) !SwiGluSensitivityScore {
	if math.is_nan(sigma_g) || math.is_inf(sigma_g, 0) || sigma_g < 0.0 {
		return error('analytical_swiglu_moment_score: invalid sigma_g ${sigma_g}')
	}
	if math.is_nan(sigma_u) || math.is_inf(sigma_u, 0) || sigma_u < 0.0 {
		return error('analytical_swiglu_moment_score: invalid sigma_u ${sigma_u}')
	}
	if math.is_nan(rho) || math.is_inf(rho, 0) || rho < -1.0 || rho > 1.0 {
		return error('analytical_swiglu_moment_score: rho ${rho} out of [-1, 1]')
	}
	if math.is_nan(down_rms) || math.is_inf(down_rms, 0) || down_rms < 0.0 {
		return error('analytical_swiglu_moment_score: invalid down_rms ${down_rms}')
	}
	ortho := math.sqrt(math.max(0.0, 1.0 - rho * rho))
	mut e_y := 0.0
	mut e_y2 := 0.0
	mut e_gate_grad2 := 0.0
	mut e_up_grad2 := 0.0
	for i := 0; i < 11; i++ {
		z1 := sqrt_two * gh11_x[i]
		p1 := gh11_w[i] * inv_sqrt_pi
		g := sigma_g * z1
		sig := if g >= 0.0 {
			1.0 / (1.0 + math.exp(-g))
		} else {
			eg := math.exp(g)
			eg / (1.0 + eg)
		}
		silu := g * sig
		dsilu := sig * (1.0 + g * (1.0 - sig))
		silu2 := silu * silu
		for j := 0; j < 11; j++ {
			z2 := sqrt_two * gh11_x[j]
			p := p1 * (gh11_w[j] * inv_sqrt_pi)
			u := sigma_u * (rho * z1 + ortho * z2)
			y := silu * u
			dg := dsilu * u
			e_y += p * y
			e_y2 += p * y * y
			e_gate_grad2 += p * dg * dg
			e_up_grad2 += p * silu2
		}
	}
	var_y := math.max(0.0, e_y2 - e_y * e_y)
	down_sq := down_rms * down_rms
	sens := down_sq * (e_y2 + e_gate_grad2 * sigma_g * sigma_g + e_up_grad2 * sigma_u * sigma_u)
	return SwiGluSensitivityScore{
		mean_y:           e_y
		second_moment_y2: e_y2
		var_y:            var_y
		gate_grad_moment: e_gate_grad2
		up_grad_moment:   e_up_grad2
		sensitivity:      sens
	}
}

// Streaming 1-shard-at-a-time in-place FP32 LoRA merge:
//   W[out_dim, in_dim] += scale * (B[out_dim, rank] @ A[rank, in_dim])
// Zero intermediate [out_dim, in_dim] matrix allocation.
pub fn apply_lora_delta_fp32_shard(mut w []f32, b []f32, a []f32, out_dim int, in_dim int, rank int, scale f32) ! {
	if out_dim <= 0 || in_dim <= 0 || rank <= 0 {
		return error('apply_lora_delta_fp32_shard: non-positive dims (${out_dim}, ${in_dim}, ${rank})')
	}
	if math.is_nan(f64(scale)) || math.is_inf(f64(scale), 0) {
		return error('apply_lora_delta_fp32_shard: non-finite scale ${scale}')
	}
	out_u := u64(out_dim)
	in_u := u64(in_dim)
	rank_u := u64(rank)
	max_i32 := u64(0x7fffffff)
	if out_u > max_i32 / in_u || out_u > max_i32 / rank_u || rank_u > max_i32 / in_u {
		return error('apply_lora_delta_fp32_shard: dimension product overflow')
	}
	if u64(w.len) != out_u * in_u {
		return error('apply_lora_delta_fp32_shard: w len ${w.len} != ${out_dim * in_dim}')
	}
	if u64(b.len) != out_u * rank_u {
		return error('apply_lora_delta_fp32_shard: b len ${b.len} != ${out_dim * rank}')
	}
	if u64(a.len) != rank_u * in_u {
		return error('apply_lora_delta_fp32_shard: a len ${a.len} != ${rank * in_dim}')
	}
	scale_f64 := f64(scale)
	for r := 0; r < out_dim; r++ {
		w_row := r * in_dim
		b_row := r * rank
		for c := 0; c < in_dim; c++ {
			mut acc := 0.0
			for k := 0; k < rank; k++ {
				acc += f64(b[b_row + k]) * f64(a[k * in_dim + c])
			}
			w[w_row + c] = f32(f64(w[w_row + c]) + scale_f64 * acc)
		}
	}
}
