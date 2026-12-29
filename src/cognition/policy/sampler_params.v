module policy

import contracts

// Server-default sampling profile: temp 0.8 / top_p 0.8 / top_k 40 / min_p 0.05.
// Request parsers override only keys present in the request.
pub type SamplerParams = contracts.SamplerParams

pub fn normalize_sampler_params(p SamplerParams) SamplerParams {
	return contracts.normalize_sampler_params(p)
}

// Eagle3FeatureMix blends low/mid/high hidden states for multi-layer MTP draft features.
// Delegates directly to contracts.Eagle3FeatureMix as the single canonical implementation.
pub struct Eagle3FeatureMix {
pub:
	low_layer  int
	mid_layer  int
	high_layer int
	weights    [3]f32 = [f32(0.2), 0.3, 0.5]!
}

pub fn (m &Eagle3FeatureMix) fuse_hidden_f32(low []f32, mid []f32, high []f32) []f32 {
	base := contracts.Eagle3FeatureMix{
		low_layer:  m.low_layer
		mid_layer:  m.mid_layer
		high_layer: m.high_layer
		weights:    m.weights
	}
	return base.fuse_hidden_f32(low, mid, high)
}
