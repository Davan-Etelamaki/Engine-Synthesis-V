module truth

import math

pub struct KldReport {
pub:
	tokens      int
	nll         f64
	ppl         f64
	top1_match  f64
	top5_match  f64
	kld_forward f64
	kld_sym     f64
}

pub struct KldAccumulator {
pub mut:
	tokens        int
	kld_tokens    int
	sum_nll       f64
	top1_hits     int
	top5_hits     int
	sum_kld_fwd   f64
	sum_kld_fwd_c f64
	sum_kld_sym   f64
	sum_kld_sym_c f64
	last_kld_fwd  f64
}

@[inline]
fn neumaier_add(sum f64, comp f64, x f64) (f64, f64) {
	t := sum + x
	c := if math.abs(sum) >= math.abs(x) {
		comp + ((sum - t) + x)
	} else {
		comp + ((x - t) + sum)
	}
	return t, c
}

pub fn log_softmax_f64(logits []f32) []f64 {
	if logits.len == 0 {
		return []f64{}
	}
	mut max_l := f64(logits[0])
	if math.is_nan(max_l) || math.is_inf(max_l, 0) {
		return []f64{len: logits.len, init: math.nan()}
	}
	for i := 1; i < logits.len; i++ {
		v := f64(logits[i])
		if math.is_nan(v) || math.is_inf(v, 0) {
			return []f64{len: logits.len, init: math.nan()}
		}
		if v > max_l {
			max_l = v
		}
	}
	mut sum_exp := 0.0
	mut sum_exp_c := 0.0
	for v in logits {
		sum_exp, sum_exp_c = neumaier_add(sum_exp, sum_exp_c, math.exp(f64(v) - max_l))
	}
	sum_total := sum_exp + sum_exp_c
	if sum_total <= 0.0 || math.is_nan(sum_total) || math.is_inf(sum_total, 0) {
		return []f64{len: logits.len, init: math.nan()}
	}
	lse := max_l + math.log(sum_total)
	mut out := []f64{len: logits.len}
	for i, v in logits {
		out[i] = f64(v) - lse
	}
	return out
}

pub fn (mut acc KldAccumulator) observe_logits_f32(logits []f32, target_token u32, ref_logprobs []f64) {
	if logits.len == 0 {
		return
	}
	mut max_l := f64(logits[0])
	if math.is_nan(max_l) || math.is_inf(max_l, 0) {
		return
	}
	for i := 1; i < logits.len; i++ {
		v := f64(logits[i])
		if math.is_nan(v) || math.is_inf(v, 0) {
			return
		}
		if v > max_l {
			max_l = v
		}
	}
	mut sum_exp := 0.0
	mut sum_exp_c := 0.0
	for v in logits {
		sum_exp, sum_exp_c = neumaier_add(sum_exp, sum_exp_c, math.exp(f64(v) - max_l))
	}
	sum_total := sum_exp + sum_exp_c
	if sum_total <= 0.0 || math.is_nan(sum_total) || math.is_inf(sum_total, 0) {
		return
	}
	lse := max_l + math.log(sum_total)
	if math.is_nan(lse) || math.is_inf(lse, 0) {
		return
	}

	tid := int(target_token)
	if tid >= 0 && tid < logits.len {
		target_l := f64(logits[tid])
		acc.sum_nll += lse - target_l
		mut rank := 0
		for i, v in logits {
			fv := f64(v)
			if fv > target_l || (fv == target_l && i < tid) {
				rank++
			}
		}
		if rank == 0 {
			acc.top1_hits++
		}
		if rank < 5 {
			acc.top5_hits++
		}
		acc.tokens++
	}

	if ref_logprobs.len == logits.len {
		mut kld_fwd_s := 0.0
		mut kld_fwd_c := 0.0
		mut kld_rev_s := 0.0
		mut kld_rev_c := 0.0
		for i, v in logits {
			log_cur := f64(v) - lse
			log_ref := ref_logprobs[i]
			p_ref := math.exp(log_ref)
			p_cur := math.exp(log_cur)
			if p_ref > 0.0 {
				kld_fwd_s, kld_fwd_c = neumaier_add(kld_fwd_s, kld_fwd_c, p_ref * (log_ref - log_cur))
			}
			if p_cur > 0.0 {
				kld_rev_s, kld_rev_c = neumaier_add(kld_rev_s, kld_rev_c, p_cur * (log_cur - log_ref))
			}
		}
		mut kld_fwd := kld_fwd_s + kld_fwd_c
		mut kld_rev := kld_rev_s + kld_rev_c
		if kld_fwd < 0.0 && kld_fwd > -1e-12 {
			kld_fwd = 0.0
		}
		if kld_rev < 0.0 && kld_rev > -1e-12 {
			kld_rev = 0.0
		}
		acc.last_kld_fwd = kld_fwd
		acc.sum_kld_fwd, acc.sum_kld_fwd_c = neumaier_add(acc.sum_kld_fwd, acc.sum_kld_fwd_c, kld_fwd)
		acc.sum_kld_sym, acc.sum_kld_sym_c = neumaier_add(acc.sum_kld_sym, acc.sum_kld_sym_c, 0.5 * (kld_fwd + kld_rev))
		acc.kld_tokens++
	}
}

pub fn (acc &KldAccumulator) finalize() KldReport {
	if acc.tokens <= 0 {
		return KldReport{}
	}
	mean_nll := acc.sum_nll / f64(acc.tokens)
	ppl := if math.is_nan(mean_nll) || math.is_inf(mean_nll, 0) || mean_nll > 709.0 {
		math.inf(1)
	} else {
		math.exp(mean_nll)
	}
	kld_fwd := if acc.kld_tokens > 0 { (acc.sum_kld_fwd + acc.sum_kld_fwd_c) / f64(acc.kld_tokens) } else { 0.0 }
	kld_sym := if acc.kld_tokens > 0 { (acc.sum_kld_sym + acc.sum_kld_sym_c) / f64(acc.kld_tokens) } else { 0.0 }
	return KldReport{
		tokens:      acc.tokens
		nll:         mean_nll
		ppl:         ppl
		top1_match:  f64(acc.top1_hits) / f64(acc.tokens)
		top5_match:  f64(acc.top5_hits) / f64(acc.tokens)
		kld_forward: kld_fwd
		kld_sym:     kld_sym
	}
}
