module contracts

import math

// Pure L0 FP64 KLD, NLL, perplexity, and Neumaier compensated summation math
// extracted from truth/kld_eval.v and truth/truth.v (zero file I/O, zero C/FFI).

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
pub fn neumaier_add(sum f64, comp f64, x f64) (f64, f64) {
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

pub fn default_kld_corpus_text() string {
	return 'Paged attention partitions key-value caches into fixed-size physical blocks so that dynamic sequences share prefixes without contiguous memory fragmentation. When multiple concurrent requests share a common system prompt, a radix prefix tree pins the shared pages in VRAM and replays recurrent state checkpoints without re-prefilling earlier tokens.\n\nIn speculative decoding, a lightweight draft proposer predicts candidate continuations that the target model verifies in a single forward pass. Acceptance rates depend on both token entropy and the alignment between draft and target distributions; computing exact FP64 Kullback-Leibler divergence across the full vocabulary measures quantization fidelity far more reliably than single-token perplexity alone.\n\nModern memory hierarchies balance HBM capacity against pinned host RAM and NVMe storage. By streaming cold pages to host slabs and verifying every disk segment with cryptographic checksums and exact token identifiers, an inference engine can recover warm prefixes across restarts while guaranteeing bit-exact cache integrity.'
}

pub struct KldDetailedReport {
pub:
	tokens       int
	nll          f64
	ppl          f64
	ref_ppl      f64
	delta_ppl    f64
	top1_match   f64
	top5_match   f64
	kld_mean     f64
	kld_median   f64
	kld_p95      f64
	kld_max      f64
	kld_sym_mean f64
}

pub const kld_detailed_max_samples = 65536

pub struct KldDetailedAccumulator {
pub mut:
	base         KldAccumulator
	ref_nll_sum  f64
	ref_nll_comp f64
	ref_tokens   int
	max_samples  int = kld_detailed_max_samples
	kld_samples  []f64
}

pub fn (mut acc KldDetailedAccumulator) observe_logits_f32(logits []f32, target_token u32, ref_logprobs []f64) {
	if logits.len == 0 {
		return
	}
	prev_kld_n := acc.base.kld_tokens
	acc.base.observe_logits_f32(logits, target_token, ref_logprobs)
	if acc.base.kld_tokens > prev_kld_n {
		// Record direct per-token KL sample (avoids sum subtraction cancellation).
		cap_s := if acc.max_samples > 0 && acc.max_samples <= kld_detailed_max_samples {
			acc.max_samples
		} else {
			kld_detailed_max_samples
		}
		if acc.kld_samples.len >= cap_s {
			drop := acc.kld_samples.len - cap_s + 1
			acc.kld_samples = acc.kld_samples[drop..].clone()
		}
		acc.kld_samples << acc.base.last_kld_fwd
	}
	tid := int(target_token)
	if ref_logprobs.len == logits.len && tid >= 0 && tid < ref_logprobs.len {
		acc.ref_nll_sum, acc.ref_nll_comp = neumaier_add(acc.ref_nll_sum, acc.ref_nll_comp, -ref_logprobs[tid])
		acc.ref_tokens++
	}
}

pub fn (acc &KldDetailedAccumulator) finalize() KldDetailedReport {
	base := acc.base.finalize()
	mut median := 0.0
	mut p95 := 0.0
	mut kmax := 0.0
	if acc.kld_samples.len > 0 {
		mut sorted := acc.kld_samples.clone()
		sorted.sort()
		n := sorted.len
		median = if (n % 2) == 1 {
			sorted[n / 2]
		} else {
			0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
		}
		p95_pos := 0.95 * f64(n - 1)
		p95_lo := int(math.floor(p95_pos))
		p95_hi := if p95_lo + 1 < n { p95_lo + 1 } else { p95_lo }
		p95_frac := p95_pos - f64(p95_lo)
		p95 = sorted[p95_lo] + p95_frac * (sorted[p95_hi] - sorted[p95_lo])
		kmax = sorted[n - 1]
	}
	ref_ppl := if acc.ref_tokens > 0 {
		math.exp((acc.ref_nll_sum + acc.ref_nll_comp) / f64(acc.ref_tokens))
	} else {
		0.0
	}
	delta_ppl := if acc.ref_tokens > 0 { base.ppl - ref_ppl } else { 0.0 }
	return KldDetailedReport{
		tokens:       base.tokens
		nll:          base.nll
		ppl:          base.ppl
		ref_ppl:      ref_ppl
		delta_ppl:    delta_ppl
		top1_match:   base.top1_match
		top5_match:   base.top5_match
		kld_mean:     base.kld_forward
		kld_median:   median
		kld_p95:      p95
		kld_max:      kmax
		kld_sym_mean: base.kld_sym
	}
}
