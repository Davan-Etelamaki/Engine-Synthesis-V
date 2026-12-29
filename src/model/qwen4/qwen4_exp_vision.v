module qwen4

import multimodal

// encode_image_url_with_max_pixels encodes a single image URL with an optional
// per-call max_pixels cap without mutating VisionEncoder.vcfg.
pub fn (mut m Qwen4ExpModel) encode_image_url_with_max_pixels(url string, max_pixels int) !multimodal.EncodedImageTokens {
	if m.vision_enc == unsafe { nil } {
		return error('vision encoder is not initialized for this model')
	}
	return m.vision_enc.encode_image_gpu_with_max_pixels(url, max_pixels)
}
