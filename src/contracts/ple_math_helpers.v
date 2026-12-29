module contracts

import math

// Pure L0 post-[/THINK] context bridging, smooth-step/post-sigmoid gating, and
// SplitMix64 within-bucket bijective permutation helpers extracted from legacy
// substrate/ple_hot_row_cache.v (zero C/FFI, zero OS I/O).

const ple_smooth_step_gamma = f64(3.5)

pub enum PostThinkBridgeMode {
	hard_reset
	transparent
	prompt_anchored
}

// Post-[/THINK] token bridge supporting hard reset, transparent passthrough,
// and prompt-anchored jump over [THINK]...[/THINK] reasoning spans.
pub fn bridge_post_think_context(tokens []u32, think_start_id u32, think_end_id u32, mode PostThinkBridgeMode) []u32 {
	match mode {
		.transparent {
			return tokens.clone()
		}
		.hard_reset {
			mut last_end := -1
			for i := 0; i < tokens.len; i++ {
				if tokens[i] == think_end_id {
					last_end = i
				}
			}
			if last_end < 0 {
				return tokens.clone()
			}
			if last_end + 1 >= tokens.len {
				return []u32{}
			}
			return tokens[last_end + 1..].clone()
		}
		.prompt_anchored {
			mut out := []u32{cap: tokens.len}
			mut in_think := false
			for t in tokens {
				if !in_think {
					if t == think_start_id {
						in_think = true
						continue
					}
					out << t
				} else if t == think_end_id {
					in_think = false
				}
			}
			return out
		}
	}
}

// Zero-tail rectified smooth-step gate with gamma = 3.5:
// returns exact 0.0 for x <= tau - 3.5*temp, smooth cubic Hermite transition
// over [tau - 3.5*temp, tau + 3.5*temp], and exact 1.0 for x >= tau + 3.5*temp.
pub fn rectified_smooth_step_gate(x f64, tau f64, temp f64) f64 {
	if math.is_nan(x) || math.is_nan(tau) || math.is_nan(temp) || math.is_inf(tau, 0)
		|| math.is_inf(temp, 0) {
		return 0.0
	}
	if temp <= 0.0 {
		return if x >= tau { 1.0 } else { 0.0 }
	}
	half_width := ple_smooth_step_gamma * temp
	lo := tau - half_width
	if x <= lo {
		return 0.0
	}
	hi := tau + half_width
	if x >= hi {
		return 1.0
	}
	u := (x - lo) / (hi - lo)
	return u * u * (3.0 - 2.0 * u)
}

// Post-sigmoid stream masking guard: explicitly masks out silent/zero-dot and
// low-RMS streams so dot == 0 with non-zero bias (e.g. 1e-3 -> sigmoid = 0.50025)
// cannot leak energy into low-RMS residual streams.
pub fn masked_post_sigmoid_gate(dot f64, bias f64, stream_rms f64, min_rms_threshold f64) f64 {
	if math.is_nan(dot) || math.is_nan(bias) || math.is_nan(stream_rms)
		|| math.is_nan(min_rms_threshold) || min_rms_threshold < 0.0 {
		return 0.0
	}
	if dot == 0.0 || stream_rms <= min_rms_threshold {
		return 0.0
	}
	z := dot + bias
	if z >= 0.0 {
		return 1.0 / (1.0 + math.exp(-z))
	}
	ez := math.exp(z)
	return ez / (1.0 + ez)
}

@[inline]
fn splitmix64_mix(x u64) u64 {
	mut z := x + u64(0x9e3779b97f4a7c15)
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

// SplitMix64 within-bucket bijective ID permutation for causal negative controls.
// Maps every row_id strictly within its own [bucket_idx * bucket_size, (bucket_idx+1) * bucket_size)
// bucket via a 4-round cycle-walking Feistel network.
pub fn shuffle_in_bucket_id(row_id u64, bucket_size u64, seed u64) u64 {
	if bucket_size <= 1 {
		return row_id
	}
	bucket_idx := row_id / bucket_size
	offset := row_id % bucket_size
	mut bits := u32(2)
	for bits < 64 && (u64(1) << bits) < bucket_size {
		bits += 2
	}
	half := bits >> 1
	mask := (u64(1) << half) - u64(1)
	bucket_key := seed ^ (bucket_idx * u64(0x9e3779b97f4a7c15))
	mut x := offset
	for {
		mut l := x >> half
		mut r := x & mask
		for round := u64(0); round < 4; round++ {
			f := splitmix64_mix(r ^ bucket_key ^ (round * u64(0xbf58476d1ce4e5b9))) & mask
			nl := r
			nr := l ^ f
			l = nl
			r = nr
		}
		x = (l << half) | r
		if x < bucket_size {
			break
		}
	}
	return bucket_idx * bucket_size + x
}
