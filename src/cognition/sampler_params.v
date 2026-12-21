module cognition

import math

// Server-default sampling profile: temp 0.8 / top_p 0.8 / top_k 40 / min_p 0.05.
// Request parsers override only keys present in the request.
pub struct SamplerParams {
pub mut:
	temperature        f32 = 0.8
	top_p              f32 = 0.8
	top_k              int = 40
	min_p              f32 = 0.05
	repetition_penalty f32 = 1.0
	presence_penalty   f32
	frequency_penalty  f32
	seed               i64 = -1
	max_tokens         int = 32768
	stop               []string
}

pub fn normalize_sampler_params(p SamplerParams) SamplerParams {
	mut out := p
	if math.is_nan(f64(out.temperature)) || math.is_inf(f64(out.temperature), 0) {
		out.temperature = 0.8
	} else if out.temperature < 0.0 {
		out.temperature = 0.0
	}
	if math.is_nan(f64(out.top_p)) || math.is_inf(f64(out.top_p), 0) || out.top_p <= 0.0
		|| out.top_p > 1.0 {
		out.top_p = 1.0
	}
	if out.top_k < 0 {
		out.top_k = 0
	}
	if math.is_nan(f64(out.min_p)) || math.is_inf(f64(out.min_p), 0) || out.min_p < 0.0 {
		out.min_p = 0.0
	}
	if out.min_p > 1.0 {
		out.min_p = 1.0
	}
	if math.is_nan(f64(out.repetition_penalty)) || math.is_inf(f64(out.repetition_penalty), 0)
		|| out.repetition_penalty <= 0.0 {
		out.repetition_penalty = 1.0
	}
	if math.is_nan(f64(out.presence_penalty)) || math.is_inf(f64(out.presence_penalty), 0) {
		out.presence_penalty = 0.0
	}
	if math.is_nan(f64(out.frequency_penalty)) || math.is_inf(f64(out.frequency_penalty), 0) {
		out.frequency_penalty = 0.0
	}
	if out.max_tokens <= 0 {
		out.max_tokens = 1
	}
	return out
}

// Eagle3FeatureMix blends low/mid/high hidden states for multi-layer MTP draft features.
pub struct Eagle3FeatureMix {
pub:
	low_layer  int
	mid_layer  int
	high_layer int
	weights    [3]f32 = [f32(0.2), 0.3, 0.5]!
}

pub fn new_eagle3_feature_mix(low_layer int, mid_layer int, high_layer int) Eagle3FeatureMix {
	return Eagle3FeatureMix{
		low_layer:  low_layer
		mid_layer:  mid_layer
		high_layer: high_layer
		weights:    [f32(0.2), 0.3, 0.5]!
	}
}

pub fn (m &Eagle3FeatureMix) fuse_hidden_f32(low []f32, mid []f32, high []f32) []f32 {
	mut n := low.len
	if mid.len < n {
		n = mid.len
	}
	if high.len < n {
		n = high.len
	}
	if n <= 0 {
		return []f32{}
	}
	w0 := m.weights[0]
	w1 := m.weights[1]
	w2 := m.weights[2]
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = w0 * low[i] + w1 * mid[i] + w2 * high[i]
	}
	return out
}
