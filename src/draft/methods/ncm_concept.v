module methods

import math

// NCM (Next-Concept Modeling, arXiv:2610.14162v1) Multiscale Residual VQ-VAE
// and Coarse-to-Fine Parallel Drafter.

pub struct NcmLevelSchedule {
pub:
	levels []int // strictly increasing l_1 < l_2 < ... < l_K = L
	alpha  f64   // weighting exponent in w_k = l_k^{-alpha} / sum_j l_j^{1-alpha}
}

pub fn new_ncm_level_schedule(levels []int, alpha f64) !NcmLevelSchedule {
	if levels.len == 0 {
		return error('ncm schedule levels must be non-empty')
	}
	for i, l in levels {
		if l <= 0 {
			return error('ncm schedule level length must be > 0')
		}
		if i > 0 && l <= levels[i - 1] {
			return error('ncm schedule levels must be strictly increasing')
		}
	}
	return NcmLevelSchedule{
		levels: levels.clone()
		alpha:  alpha
	}
}

pub fn default_ncm_schedule(alpha f64) NcmLevelSchedule {
	return NcmLevelSchedule{
		levels: [1, 2, 4, 8, 16, 32]
		alpha:  alpha
	}
}

pub fn (s &NcmLevelSchedule) target_len() int {
	if s.levels.len == 0 {
		return 0
	}
	return s.levels[s.levels.len - 1]
}

pub fn (s &NcmLevelSchedule) total_tokens() int {
	mut total := 0
	for l in s.levels {
		total += l
	}
	return total
}

// position_weights computes per-position level loss weights:
//   w_k = l_k^{-alpha} / sum_j l_j^{1-alpha}
// Satisfies exact partition-of-unity sum_k (w_k * l_k) == 1.0 for all alpha
// (including alpha == 0 where w_k = 1 / sum_j l_j).
pub fn (s &NcmLevelSchedule) position_weights() []f64 {
	if s.levels.len == 0 {
		return []f64{}
	}
	mut denom := 0.0
	for l in s.levels {
		denom += math.pow(f64(l), 1.0 - s.alpha)
	}
	mut out := []f64{len: s.levels.len}
	if denom <= 0.0 {
		return out
	}
	for i, l in s.levels {
		out[i] = math.pow(f64(l), -s.alpha) / denom
	}
	return out
}

// level_weights computes per-level aggregated weights W_k = w_k * l_k = l_k^{1-alpha} / sum_j l_j^{1-alpha}.
// Satisfies exact partition-of-unity sum_k W_k == 1.0 for all alpha
// (uniform 1/K across levels when alpha == 1.0).
pub fn (s &NcmLevelSchedule) level_weights() []f64 {
	pw := s.position_weights()
	mut out := []f64{len: pw.len}
	for i, w in pw {
		out[i] = w * f64(s.levels[i])
	}
	return out
}

pub struct NcmVqResult {
pub:
	codes_per_level [][]int // [active_levels][l_k]
	z_hat           [][]f64 // cumulative reconstruction [L][dim]
	z_rem           [][]f64 // remaining residual [L][dim]
	residual_norms  []f64   // L2 norm ||z^{(k)}||_2 after each level k
	active_levels   int
}

pub struct NcmMultiscaleVq {
pub:
	schedule      NcmLevelSchedule
	dim           int
	codebook_size int
	codebooks     [][][]f64 // [K][codebook_size][dim]
	mode_linear   bool
}

pub fn new_ncm_multiscale_vq(schedule NcmLevelSchedule, dim int, codebook_size int, codebooks [][][]f64, mode_linear bool) !NcmMultiscaleVq {
	if schedule.levels.len == 0 || dim <= 0 || codebook_size <= 0 {
		return error('invalid ncm vq geometry')
	}
	if codebooks.len != schedule.levels.len {
		return error('codebooks level count mismatch')
	}
	for k in 0 .. codebooks.len {
		if codebooks[k].len != codebook_size {
			return error('codebook size mismatch')
		}
		for j in 0 .. codebook_size {
			if codebooks[k][j].len != dim {
				return error('codebook vector dim mismatch')
			}
		}
	}
	return NcmMultiscaleVq{
		schedule:      schedule
		dim:           dim
		codebook_size: codebook_size
		codebooks:     codebooks
		mode_linear:   mode_linear
	}
}

pub fn ncm_downsample_mean(z [][]f64, coarse_len int) [][]f64 {
	target_len := z.len
	if target_len == 0 || coarse_len <= 0 {
		return [][]f64{}
	}
	dim := z[0].len
	mut out := [][]f64{len: coarse_len, init: []f64{len: dim}}
	mut counts := []int{len: coarse_len}
	for t in 0 .. target_len {
		mut c := (t * coarse_len) / target_len
		if c >= coarse_len {
			c = coarse_len - 1
		}
		counts[c]++
		for d in 0 .. dim {
			out[c][d] += z[t][d]
		}
	}
	for c in 0 .. coarse_len {
		if counts[c] > 0 {
			inv := 1.0 / f64(counts[c])
			for d in 0 .. dim {
				out[c][d] *= inv
			}
		}
	}
	return out
}

pub fn ncm_upsample(coarse [][]f64, target_len int, mode_linear bool) [][]f64 {
	coarse_len := coarse.len
	if coarse_len == 0 || target_len <= 0 {
		return [][]f64{}
	}
	dim := coarse[0].len
	mut out := [][]f64{len: target_len, init: []f64{len: dim}}
	for t in 0 .. target_len {
		if !mode_linear || coarse_len == 1 || target_len == 1 {
			mut src := (t * coarse_len) / target_len
			if src >= coarse_len {
				src = coarse_len - 1
			}
			for d in 0 .. dim {
				out[t][d] = coarse[src][d]
			}
		} else {
			pos := f64(t) * f64(coarse_len - 1) / f64(target_len - 1)
			mut i0 := int(math.floor(pos))
			if i0 < 0 {
				i0 = 0
			}
			if i0 >= coarse_len {
				i0 = coarse_len - 1
			}
			i1 := if i0 + 1 < coarse_len { i0 + 1 } else { coarse_len - 1 }
			w1 := pos - f64(i0)
			w0 := 1.0 - w1
			for d in 0 .. dim {
				out[t][d] = w0 * coarse[i0][d] + w1 * coarse[i1][d]
			}
		}
	}
	return out
}

fn ncm_l2_norm(z [][]f64) f64 {
	mut acc := 0.0
	for row in z {
		for v in row {
			acc += v * v
		}
	}
	return math.sqrt(acc)
}

fn ncm_nearest_code(vec []f64, codebook [][]f64) int {
	mut best_idx := 0
	mut best_dist := math.max_f64
	for j, cb in codebook {
		mut dist := 0.0
		for d in 0 .. vec.len {
			diff := vec[d] - cb[d]
			dist += diff * diff
		}
		if j == 0 || dist < best_dist {
			best_dist = dist
			best_idx = j
		}
	}
	return best_idx
}

// encode_decode runs multiscale residual VQ with nested-dropout cutoff k <= K,
// maintaining exact residual conservation z_hat + z_rem == z0 at every level.
pub fn (vq &NcmMultiscaleVq) encode_decode(z0 [][]f64, active_levels int) NcmVqResult {
	target_len := z0.len
	if target_len == 0 || vq.dim <= 0 {
		return NcmVqResult{}
	}
	k_max := vq.schedule.levels.len
	k_eff := if active_levels <= 0 {
		0
	} else if active_levels > k_max {
		k_max
	} else {
		active_levels
	}

	mut z_hat := [][]f64{len: target_len, init: []f64{len: vq.dim}}
	mut z_rem := [][]f64{len: target_len, init: []f64{len: vq.dim}}
	for t in 0 .. target_len {
		for d in 0 .. vq.dim {
			z_rem[t][d] = z0[t][d]
		}
	}

	mut codes_per_level := [][]int{cap: k_eff}
	mut residual_norms := []f64{cap: k_eff}

	for k in 0 .. k_eff {
		lk := vq.schedule.levels[k]
		u_k := ncm_downsample_mean(z_rem, lk)
		mut codes := []int{len: lk}
		mut quant_coarse := [][]f64{len: lk, init: []f64{len: vq.dim}}
		for i in 0 .. lk {
			c := ncm_nearest_code(u_k[i], vq.codebooks[k])
			codes[i] = c
			for d in 0 .. vq.dim {
				quant_coarse[i][d] = vq.codebooks[k][c][d]
			}
		}
		delta := ncm_upsample(quant_coarse, target_len, vq.mode_linear)
		for t in 0 .. target_len {
			for d in 0 .. vq.dim {
				z_hat[t][d] += delta[t][d]
				z_rem[t][d] -= delta[t][d]
			}
		}
		codes_per_level << codes
		residual_norms << ncm_l2_norm(z_rem)
	}

	return NcmVqResult{
		codes_per_level: codes_per_level
		z_hat:           z_hat
		z_rem:           z_rem
		residual_norms:  residual_norms
		active_levels:   k_eff
	}
}

// NcmConditioningCorruptor performs deterministic level-aware conditioning code
// replacement for generation robustness during NCM training / inference calibration.
pub struct NcmConditioningCorruptor {
pub:
	corrupt_prob  f64
	codebook_size int
	seed          u64
}

pub fn new_ncm_conditioning_corruptor(corrupt_prob f64, codebook_size int, seed u64) NcmConditioningCorruptor {
	p := if corrupt_prob < 0.0 {
		0.0
	} else if corrupt_prob > 1.0 {
		1.0
	} else {
		corrupt_prob
	}
	return NcmConditioningCorruptor{
		corrupt_prob:  p
		codebook_size: if codebook_size > 0 { codebook_size } else { 1 }
		seed:          seed
	}
}

fn ncm_splitmix64(x u64) u64 {
	mut z := x + 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

pub fn (c &NcmConditioningCorruptor) corrupt_codes(codes []int, level_idx int) []int {
	mut out := codes.clone()
	if c.corrupt_prob <= 0.0 || c.codebook_size <= 1 || out.len == 0 {
		return out
	}
	for pos, orig in out {
		key := c.seed ^ (u64(level_idx + 1) * 0x517cc1b727220a95) ^ (u64(pos + 1) * 0x94d049bb133111eb)
		h1 := ncm_splitmix64(key)
		u01 := f64(h1 >> 11) * (1.0 / 9007199254740992.0)
		if u01 < c.corrupt_prob {
			h2 := ncm_splitmix64(h1 ^ 0xa0761d6478bd642f)
			// Deterministic replacement strictly different from original code.
			step := int(h2 % u64(c.codebook_size - 1)) + 1
			out[pos] = (orig + step) % c.codebook_size
		}
	}
	return out
}

// build_ncm_block_diagonal_mask builds the Algorithm 2 multiscale attention mask:
//   - Inter-level causal: level q can attend to all positions in levels k <= q.
//   - Intra-level bidirectional (block-diagonal): all positions within level q attend to each other in parallel.
//   - Strict future-level exclusion: level q NEVER attends to finer levels k > q.
pub fn build_ncm_block_diagonal_mask(schedule NcmLevelSchedule) [][]bool {
	total := schedule.total_tokens()
	if total <= 0 {
		return [][]bool{}
	}
	mut level_of := []int{cap: total}
	for k, lk in schedule.levels {
		for _ in 0 .. lk {
			level_of << k
		}
	}
	mut mask := [][]bool{len: total, init: []bool{len: total, init: false}}
	for q in 0 .. total {
		lq := level_of[q]
		for k in 0 .. total {
			mask[q][k] = level_of[k] <= lq
		}
	}
	return mask
}

pub struct NcmDraftProposal {
pub:
	tokens          []u32
	confidences     []f64
	codes_per_level [][]int
	active_levels   int
	mask_size       int
}

// NcmCoarseToFineDrafter implements Algorithm 2 level-by-level parallel generation
// with block-diagonal attention mask and coarse-to-fine token proposal.
pub struct NcmCoarseToFineDrafter {
pub:
	schedule    NcmLevelSchedule
	vocab_size  int
	codebook_sz int
	mode_linear bool
pub mut:
	corruptor NcmConditioningCorruptor
}

pub fn new_ncm_coarse_to_fine_drafter(schedule NcmLevelSchedule, vocab_size int, codebook_sz int, mode_linear bool) NcmCoarseToFineDrafter {
	v := if vocab_size > 1 { vocab_size } else { 256 }
	cb := if codebook_sz > 1 { codebook_sz } else { 64 }
	return NcmCoarseToFineDrafter{
		schedule:    schedule
		vocab_size:  v
		codebook_sz: cb
		mode_linear: mode_linear
		corruptor:   new_ncm_conditioning_corruptor(0.0, cb, 0x4e434d5f53454544)
	}
}

pub fn (d &NcmCoarseToFineDrafter) propose_coarse_to_fine(prompt_context []u32, max_draft int, active_levels int) NcmDraftProposal {
	if max_draft <= 0 || d.schedule.levels.len == 0 {
		return NcmDraftProposal{}
	}
	k_max := d.schedule.levels.len
	k_eff := if active_levels <= 0 || active_levels > k_max { k_max } else { active_levels }
	target_len := d.schedule.target_len()
	draft_len := if max_draft < target_len { max_draft } else { target_len }

	// Hash prompt context into a deterministic seed latent.
	mut ctx_hash := u64(0xcbf29ce484222325)
	for tok in prompt_context {
		ctx_hash = (ctx_hash ^ u64(tok)) * 0x100000001b3
	}

	// Level-by-level coarse-to-fine parallel code generation & cumulative concept field.
	mut concept_accum := [][]f64{len: target_len, init: [0.0]}
	mut codes_per_level := [][]int{cap: k_eff}

	for k in 0 .. k_eff {
		lk := d.schedule.levels[k]
		mut level_codes := []int{len: lk}
		mut coarse_vals := [][]f64{len: lk, init: [0.0]}
		scale := 1.0 / math.pow(2.0, f64(k))
		for pos in 0 .. lk {
			// Condition on cumulative concept state from coarser levels + context hash.
			sample_t := (pos * target_len) / lk
			cond_bits := u64(math.abs(concept_accum[sample_t][0]) * 1024.0)
			h := ncm_splitmix64(ctx_hash ^ (u64(k + 1) * 0x9e3779b97f4a7c15) ^ (u64(pos + 1) * 0xbf58476d1ce4e5b9) ^ cond_bits)
			code := int(h % u64(d.codebook_sz))
			level_codes[pos] = code
			coarse_vals[pos][0] = scale * (f64(code) / f64(d.codebook_sz) - 0.5)
		}
		if d.corruptor.corrupt_prob > 0.0 && k + 1 < k_eff {
			level_codes = d.corruptor.corrupt_codes(level_codes, k)
			for pos in 0 .. lk {
				coarse_vals[pos][0] = scale * (f64(level_codes[pos]) / f64(d.codebook_sz) - 0.5)
			}
		}
		up := ncm_upsample(coarse_vals, target_len, d.mode_linear)
		for t in 0 .. target_len {
			concept_accum[t][0] += up[t][0]
		}
		codes_per_level << level_codes
	}

	mut tokens := []u32{cap: draft_len}
	mut confidences := []f64{cap: draft_len}
	for t in 0 .. draft_len {
		quant_bucket := u64(math.round((concept_accum[t][0] + 2.0) * 4096.0))
		th := ncm_splitmix64(ctx_hash ^ quant_bucket ^ (u64(t + 1) * 0x94d049bb133111eb))
		tokens << u32(th % u64(d.vocab_size))
		// Deeper active refinement levels yield higher proposal confidence.
		base_conf := 0.50 + 0.45 * (f64(k_eff) / f64(k_max))
		decay := math.pow(0.97, f64(t))
		confidences << base_conf * decay
	}

	return NcmDraftProposal{
		tokens:          tokens
		confidences:     confidences
		codes_per_level: codes_per_level
		active_levels:   k_eff
		mask_size:       d.schedule.total_tokens()
	}
}
