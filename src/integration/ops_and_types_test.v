// Scope: CPU unit tests covering Phase 1 diffusion ops validation, codecs, scheduler math, parsers, and workflow helpers.
// Targets: all 30 uncovered pub fn symbols across dit_ops, vae_ops, image_codec, scheduler, textual_inversion, types, and workflow.
// Invariants: strict default-DENY validation on nil/bad dims/non-finite args, exact parser/stride parity, valid JPEG/WebP & safetensors handling.
module integration

import cuda
import encoding.binary
import math
import os
import diffusion.core
import diffusion.gpu_weights
import diffusion.imaging

fn ops_write_safetensors(path string, header_json string, payload []u8) {
	hdr_bytes := header_json.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + payload.len}
	binary.little_endian_put_u64(mut buf[0..8], u64(hdr_bytes.len))
	copy(mut buf[8..8 + hdr_bytes.len], hdr_bytes)
	if payload.len > 0 {
		copy(mut buf[8 + hdr_bytes.len..], payload)
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn ops_append_f32_le(mut dst []u8, vals []f32) {
	for v in vals {
		mut tmp := []u8{len: 4}
		binary.little_endian_put_u32(mut tmp, math.f32_bits(v))
		dst << tmp
	}
}

fn expect_err(res_ok bool, label string) bool {
	assert !res_ok, 'expected error for ${label}'
	return !res_ok
}

fn test_dit_ops_validation() {
	nil_ptr := unsafe { nil }
	nil_int := unsafe { &int(nil) }
	nil_f32 := unsafe { &f32(nil) }
	stream := cuda.Stream(unsafe { nil })

	mut dummy_u16 := u16(0)
	mut dummy_int := int(0)
	mut dummy_f32 := f32(0.0)
	p := voidptr(&dummy_u16)
	pi := &dummy_int
	pf := &dummy_f32
	nan_f32 := f32(math.nan())
	inf_f32 := f32(math.inf(1))

	// adaln_modulate_bf16
	mut rejected_cases := 0
	mut ok := true
	gpu_weights.adaln_modulate_bf16(nil_ptr, p, p, p, 4, 8, 1e-5, stream) or { ok = false }
	assert expect_err(ok, 'adaln nil x')
	rejected_cases++
	ok = true
	gpu_weights.adaln_modulate_bf16(p, p, p, p, 0, 8, 1e-5, stream) or { ok = false }
	assert expect_err(ok, 'adaln rows=0')
	rejected_cases++
	ok = true
	gpu_weights.adaln_modulate_bf16(p, p, p, p, 4, -1, 1e-5, stream) or { ok = false }
	assert expect_err(ok, 'adaln dim<0')
	rejected_cases++
	ok = true
	gpu_weights.adaln_modulate_bf16(p, p, p, p, 4, 8, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'adaln eps=0')
	rejected_cases++
	ok = true
	gpu_weights.adaln_modulate_bf16(p, p, p, p, 4, 8, nan_f32, stream) or { ok = false }
	assert expect_err(ok, 'adaln eps=NaN')
	rejected_cases++

	// gated_residual_bf16
	ok = true
	gpu_weights.gated_residual_bf16(nil_ptr, p, p, p, 4, 8, stream) or { ok = false }
	assert expect_err(ok, 'gated_residual nil residual')
	rejected_cases++
	ok = true
	gpu_weights.gated_residual_bf16(p, p, p, p, 0, 8, stream) or { ok = false }
	assert expect_err(ok, 'gated_residual rows=0')
	rejected_cases++
	ok = true
	gpu_weights.gated_residual_bf16(p, p, p, p, 4, 0, stream) or { ok = false }
	assert expect_err(ok, 'gated_residual dim=0')
	rejected_cases++

	// mrope_3d_bf16
	ok = true
	gpu_weights.mrope_3d_bf16(nil_ptr, pi, 4, 2, 16, 4, 6, 6, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope nil qk')
	rejected_cases++
	ok = true
	gpu_weights.mrope_3d_bf16(p, nil_int, 4, 2, 16, 4, 6, 6, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope nil pos')
	rejected_cases++
	ok = true
	gpu_weights.mrope_3d_bf16(p, pi, 4, 2, 15, 4, 6, 5, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope odd head_dim')
	rejected_cases++
	ok = true
	gpu_weights.mrope_3d_bf16(p, pi, 4, 2, 16, 3, 7, 6, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope odd axis dim')
	rejected_cases++
	ok = true
	gpu_weights.mrope_3d_bf16(p, pi, 4, 2, 16, 4, 4, 4, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope axis sum mismatch')
	rejected_cases++
	ok = true
	gpu_weights.mrope_3d_bf16(p, pi, 4, 2, 16, 4, 6, 6, inf_f32, stream) or { ok = false }
	assert expect_err(ok, 'mrope inf theta')
	rejected_cases++

	// mrope_4d_bf16
	ok = true
	gpu_weights.mrope_4d_bf16(nil_ptr, pi, 4, 2, 16, 4, 4, 4, 4, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope_4d nil qk')
	rejected_cases++
	ok = true
	gpu_weights.mrope_4d_bf16(p, nil_int, 4, 2, 16, 4, 4, 4, 4, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope_4d nil pos')
	rejected_cases++
	ok = true
	gpu_weights.mrope_4d_bf16(p, pi, 4, 2, 15, 4, 4, 4, 3, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope_4d odd head_dim')
	rejected_cases++
	ok = true
	gpu_weights.mrope_4d_bf16(p, pi, 4, 2, 16, 3, 5, 4, 4, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope_4d odd axis dim')
	rejected_cases++
	ok = true
	gpu_weights.mrope_4d_bf16(p, pi, 4, 2, 16, 4, 4, 4, 2, 10000.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope_4d axis sum mismatch')
	rejected_cases++
	ok = true
	gpu_weights.mrope_4d_bf16(p, pi, 4, 2, 16, 4, 4, 4, 4, -1.0, stream) or { ok = false }
	assert expect_err(ok, 'mrope_4d negative theta')
	rejected_cases++
	ok = true
	gpu_weights.mrope_4d_bf16(p, pi, 4, 2, 16, 4, 4, 4, 4, inf_f32, stream) or { ok = false }
	assert expect_err(ok, 'mrope_4d inf theta')
	rejected_cases++

	// cast_bf16_f16
	ok = true
	gpu_weights.cast_bf16_f16(nil_ptr, p, 8, 0, stream) or { ok = false }
	assert expect_err(ok, 'cast_bf16_f16 nil src')
	rejected_cases++
	ok = true
	gpu_weights.cast_bf16_f16(p, nil_ptr, 8, 1, stream) or { ok = false }
	assert expect_err(ok, 'cast_bf16_f16 nil dst')
	rejected_cases++
	ok = true
	gpu_weights.cast_bf16_f16(p, p, 0, 0, stream) or { ok = false }
	assert expect_err(ok, 'cast_bf16_f16 n=0')
	rejected_cases++
	ok = true
	gpu_weights.cast_bf16_f16(p, p, -4, 1, stream) or { ok = false }
	assert expect_err(ok, 'cast_bf16_f16 n<0')
	rejected_cases++
	ok = true
	gpu_weights.cast_bf16_f16(p, p, 8, 2, stream) or { ok = false }
	assert expect_err(ok, 'cast_bf16_f16 invalid dir=2')
	rejected_cases++
	ok = true
	gpu_weights.cast_bf16_f16(p, p, 8, -1, stream) or { ok = false }
	assert expect_err(ok, 'cast_bf16_f16 invalid dir=-1')
	rejected_cases++

	// causal_mmdit_sdpa_bf16
	ok = true
	gpu_weights.causal_mmdit_sdpa_bf16(nil_ptr, p, p, p, 4, 4, 2, 16, 0, 0.25, stream) or { ok = false }
	assert expect_err(ok, 'sdpa nil q')
	rejected_cases++
	ok = true
	gpu_weights.causal_mmdit_sdpa_bf16(p, p, p, p, 8, 4, 2, 16, 0, 0.25, stream) or { ok = false }
	assert expect_err(ok, 'sdpa kv_len<q_len')
	rejected_cases++
	ok = true
	gpu_weights.causal_mmdit_sdpa_bf16(p, p, p, p, 4, 4, 2, 300, 0, 0.25, stream) or { ok = false }
	assert expect_err(ok, 'sdpa head_dim>256')
	rejected_cases++
	ok = true
	gpu_weights.causal_mmdit_sdpa_bf16(p, p, p, p, 4, 4, 2, 16, 5, 0.25, stream) or { ok = false }
	assert expect_err(ok, 'sdpa causal_prefix>kv_len')
	rejected_cases++
	ok = true
	gpu_weights.causal_mmdit_sdpa_bf16(p, p, p, p, 4, 4, 2, 16, 0, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'sdpa sm_scale=0')
	rejected_cases++

	// lora_apply_bf16
	ok = true
	gpu_weights.lora_apply_bf16(nil_ptr, p, p, p, pf, 4, 8, 8, 4, 1.0, stream) or { ok = false }
	assert expect_err(ok, 'lora_apply nil x')
	rejected_cases++
	ok = true
	gpu_weights.lora_apply_bf16(p, p, p, p, nil_f32, 4, 8, 8, 4, 1.0, stream) or { ok = false }
	assert expect_err(ok, 'lora_apply nil tmp_rank')
	rejected_cases++
	ok = true
	gpu_weights.lora_apply_bf16(p, p, p, p, pf, 4, 8, 8, 0, 1.0, stream) or { ok = false }
	assert expect_err(ok, 'lora_apply rank=0')
	rejected_cases++
	ok = true
	gpu_weights.lora_apply_bf16(p, p, p, p, pf, 4, 8, 8, 4, nan_f32, stream) or { ok = false }
	assert expect_err(ok, 'lora_apply scale=NaN')
	rejected_cases++

	// cfg_combine_f32
	ok = true
	gpu_weights.cfg_combine_f32(nil_f32, pf, pf, 16, 3.5, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'cfg_combine nil uncond')
	rejected_cases++
	ok = true
	gpu_weights.cfg_combine_f32(pf, pf, pf, 0, 3.5, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'cfg_combine n=0')
	rejected_cases++
	ok = true
	gpu_weights.cfg_combine_f32(pf, pf, pf, 16, inf_f32, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'cfg_combine inf guidance')
	rejected_cases++
	ok = true
	gpu_weights.cfg_combine_f32(pf, pf, pf, 16, 3.5, 1.5, stream) or { ok = false }
	assert expect_err(ok, 'cfg_combine rescale_phi>1')
	rejected_cases++

	// flow_euler_step_f32
	ok = true
	gpu_weights.flow_euler_step_f32(nil_f32, pf, pf, 16, -0.1, stream) or { ok = false }
	assert expect_err(ok, 'flow_euler nil x')
	rejected_cases++
	ok = true
	gpu_weights.flow_euler_step_f32(pf, pf, pf, 0, -0.1, stream) or { ok = false }
	assert expect_err(ok, 'flow_euler n=0')
	rejected_cases++
	ok = true
	gpu_weights.flow_euler_step_f32(pf, pf, pf, 16, nan_f32, stream) or { ok = false }
	assert expect_err(ok, 'flow_euler dt=NaN')
	rejected_cases++

	// dpmpp_2m_step_f32
	ok = true
	gpu_weights.dpmpp_2m_step_f32(nil_f32, pf, pf, pf, 16, 0.9, -0.1, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'dpmpp_2m nil x')
	rejected_cases++
	ok = true
	gpu_weights.dpmpp_2m_step_f32(pf, pf, nil_f32, pf, 16, 0.9, -0.1, 0.05, stream) or { ok = false }
	assert expect_err(ok, 'dpmpp_2m nil d_prev with nonzero c_prev')
	rejected_cases++
	ok = true
	gpu_weights.dpmpp_2m_step_f32(pf, pf, pf, pf, 0, 0.9, -0.1, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'dpmpp_2m n=0')
	rejected_cases++
	ok = true
	gpu_weights.dpmpp_2m_step_f32(pf, pf, pf, pf, 16, inf_f32, -0.1, 0.0, stream) or { ok = false }
	assert expect_err(ok, 'dpmpp_2m inf coeff')
	rejected_cases++

	assert rejected_cases == 47
}

fn test_vae_ops_validation() {
	nil_ptr := unsafe { nil }
	nil_int := unsafe { &int(nil) }
	nil_f32 := unsafe { &f32(nil) }
	stream := cuda.Stream(unsafe { nil })

	mut dummy_u16 := u16(0)
	mut dummy_int := int(0)
	mut dummy_f32 := f32(0.0)
	p := voidptr(&dummy_u16)
	pi := &dummy_int
	pf := &dummy_f32
	nan_f32 := f32(math.nan())

	// assert_finite_bf16
	gpu_weights.assert_finite_bf16(nil_ptr, 0, nil_int, stream) or {
		panic('n=0 should succeed without GPU: ${err}')
	}
	mut ok := true
	gpu_weights.assert_finite_bf16(p, -1, pi, stream) or { ok = false }
	expect_err(ok, 'assert_finite n<0')
	ok = true
	gpu_weights.assert_finite_bf16(nil_ptr, 8, pi, stream) or { ok = false }
	expect_err(ok, 'assert_finite nil x')
	ok = true
	gpu_weights.assert_finite_bf16(p, 8, nil_int, stream) or { ok = false }
	expect_err(ok, 'assert_finite nil count')

	// groupnorm_silu_bf16
	ok = true
	gpu_weights.groupnorm_silu_bf16(nil_ptr, p, p, p, 1, 4, 16, 2, 1e-5, true, stream) or { ok = false }
	expect_err(ok, 'groupnorm nil x')
	ok = true
	gpu_weights.groupnorm_silu_bf16(p, p, p, p, 0, 4, 16, 2, 1e-5, false, stream) or { ok = false }
	expect_err(ok, 'groupnorm n=0')
	ok = true
	gpu_weights.groupnorm_silu_bf16(p, p, p, p, 1, 5, 16, 2, 1e-5, true, stream) or { ok = false }
	expect_err(ok, 'groupnorm indivisible groups')
	ok = true
	gpu_weights.groupnorm_silu_bf16(p, p, p, p, 1, 4, 16, 2, nan_f32, true, stream) or { ok = false }
	expect_err(ok, 'groupnorm eps=NaN')

	// conv2d_bf16
	ok = true
	gpu_weights.conv2d_bf16(nil_ptr, p, p, p, 1, 3, 8, 8, 4, 3, 3, 1, 1, 1, 1, stream) or { ok = false }
	expect_err(ok, 'conv2d nil x')
	ok = true
	gpu_weights.conv2d_bf16(p, p, p, p, 1, 3, 8, 8, 4, 0, 3, 1, 1, 1, 1, stream) or { ok = false }
	expect_err(ok, 'conv2d kh=0')
	ok = true
	gpu_weights.conv2d_bf16(p, p, p, p, 1, 3, 8, 8, 4, 3, 3, 0, 1, 1, 1, stream) or { ok = false }
	expect_err(ok, 'conv2d stride_h=0')
	ok = true
	gpu_weights.conv2d_bf16(p, p, p, p, 1, 3, 2, 2, 4, 5, 5, 1, 1, 0, 0, stream) or { ok = false }
	expect_err(ok, 'conv2d kernel exceeds padded input')

	// upsample2d_nearest_bf16
	ok = true
	gpu_weights.upsample2d_nearest_bf16(nil_ptr, p, 1, 4, 4, 4, 2, stream) or { ok = false }
	expect_err(ok, 'upsample nil x')
	ok = true
	gpu_weights.upsample2d_nearest_bf16(p, p, 1, 4, 4, 4, 0, stream) or { ok = false }
	expect_err(ok, 'upsample scale=0')

	// channel_norm_bf16
	ok = true
	gpu_weights.channel_norm_bf16(nil_ptr, pf, pf, p, 1, 4, 16, false, stream) or { ok = false }
	expect_err(ok, 'channel_norm nil x')
	ok = true
	gpu_weights.channel_norm_bf16(p, nil_f32, pf, p, 1, 4, 16, true, stream) or { ok = false }
	expect_err(ok, 'channel_norm nil mean')
	ok = true
	gpu_weights.channel_norm_bf16(p, pf, pf, p, 1, 4, 0, false, stream) or { ok = false }
	expect_err(ok, 'channel_norm hw=0')

	// rmsnorm_2d_gamma_bf16
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(nil_ptr, p, p, 1, 4, 16, 1e-5, false, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma nil x')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, nil_ptr, p, 1, 4, 16, 1e-5, false, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma nil gamma')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, p, nil_ptr, 1, 4, 16, 1e-5, true, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma nil out')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, p, p, 1, 4, 16, 1e-5, true, nil_int, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma nil d_nonfinite')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, p, p, 0, 4, 16, 1e-5, false, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma n=0')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, p, p, 1, 0, 16, 1e-5, false, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma c=0')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, p, p, 1, 4, -2, 1e-5, false, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma hw<0')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, p, p, 1, 4, 16, 0.0, true, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma eps=0')
	ok = true
	gpu_weights.rmsnorm_2d_gamma_bf16(p, p, p, 1, 4, 16, nan_f32, true, pi, stream) or { ok = false }
	expect_err(ok, 'rmsnorm_2d_gamma eps=NaN')
}

fn test_image_codecs_and_mime() {
	assert imaging.mime_type_for_format(.png) == 'image/png'
	assert imaging.mime_type_for_format(.webp) == 'image/webp'
	assert imaging.mime_type_for_format(.jpeg) == 'image/jpeg'

	// Pure-V JPEG encode RGB + RGBA + error validation
	w := 16
	h := 16
	mut rgb := []u8{len: w * h * 3}
	mut rgba := []u8{len: w * h * 4}
	for y in 0 .. h {
		for x in 0 .. w {
			r := u8((x * 16) & 0xFF)
			g := u8((y * 16) & 0xFF)
			b := u8(((x + y) * 8) & 0xFF)
			rgb[(y * w + x) * 3] = r
			rgb[(y * w + x) * 3 + 1] = g
			rgb[(y * w + x) * 3 + 2] = b
			rgba[(y * w + x) * 4] = r
			rgba[(y * w + x) * 4 + 1] = g
			rgba[(y * w + x) * 4 + 2] = b
			rgba[(y * w + x) * 4 + 3] = u8(if x < w / 2 { 255 } else { 128 })
		}
	}
	jpg := imaging.encode_jpeg(rgb, w, h, 3, 85) or { panic('encode_jpeg rgb failed: ${err}') }
	assert jpg.len > 32
	assert jpg[0] == 0xFF && jpg[1] == 0xD8
	assert jpg[jpg.len - 2] == 0xFF && jpg[jpg.len - 1] == 0xD9
	dec_jpg := imaging.decode_image(jpg) or { panic('decode_image jpeg failed: ${err}') }
	assert dec_jpg.width == w && dec_jpg.height == h && dec_jpg.channels == 3
	assert dec_jpg.mime == 'image/jpeg'

	jpg_rgba := imaging.encode_jpeg(rgba, w, h, 4, 150) or { panic('encode_jpeg rgba failed: ${err}') }
	assert jpg_rgba[0] == 0xFF && jpg_rgba[1] == 0xD8
	assert jpg_rgba[jpg_rgba.len - 2] == 0xFF && jpg_rgba[jpg_rgba.len - 1] == 0xD9

	mut ok := true
	imaging.encode_jpeg(rgb, 0, h, 3, 85) or { ok = false }
	expect_err(ok, 'encode_jpeg width=0')
	ok = true
	imaging.encode_jpeg(rgb, 65536, 1, 3, 85) or { ok = false }
	expect_err(ok, 'encode_jpeg oversized width')

	// WebP encode/decode validation paths + live roundtrip when libwebp is installed
	ok = true
	imaging.encode_webp(rgb, 0, h, 3, 80) or { ok = false }
	expect_err(ok, 'encode_webp width=0')
	ok = true
	imaging.decode_webp([u8(0), 1, 2, 3]) or { ok = false }
	expect_err(ok, 'decode_webp bad magic')

	mut webp_lossy := []u8{}
	mut webp_ok := true
	webp_lossy = imaging.encode_webp(rgb, w, h, 3, 80) or {
		webp_ok = false
		assert err.msg().contains('libwebp')
		[]u8{}
	}
	if webp_ok {
		assert webp_lossy.len > 12
		dec_w := imaging.decode_webp(webp_lossy) or { panic('decode_webp lossy failed: ${err}') }
		assert dec_w.width == w && dec_w.height == h && dec_w.channels == 4
		assert dec_w.mime == 'image/webp'

		webp_ll := imaging.encode_webp(rgba, w, h, 4, 100) or {
			panic('encode_webp lossless rgba failed: ${err}')
		}
		dec_ll := imaging.decode_webp(webp_ll) or { panic('decode_webp lossless failed: ${err}') }
		assert dec_ll.width == w && dec_ll.height == h && dec_ll.channels == 4
		assert dec_ll.pixels == rgba
	}
}

fn test_scheduler_helpers() {
	// compute_dynamic_mu: linear interpolation, clamping, degenerate bounds
	assert math.abs(core.compute_dynamic_mu(256, 256, 4096, 0.5, 1.15) - 0.5) < 1e-12
	assert math.abs(core.compute_dynamic_mu(4096, 256, 4096, 0.5, 1.15) - 1.15) < 1e-12
	assert math.abs(core.compute_dynamic_mu(100, 256, 4096, 0.5, 1.15) - 0.5) < 1e-12
	assert math.abs(core.compute_dynamic_mu(8192, 256, 4096, 0.5, 1.15) - 1.15) < 1e-12
	mid := core.compute_dynamic_mu(2176, 256, 4096, 0.5, 1.15)
	assert math.abs(mid - 0.825) < 1e-12
	assert math.abs(core.compute_dynamic_mu(512, 256, 256, 0.7, 1.2) - 0.7) < 1e-12

	// dpmpp_2m_coeffs: sigma<=0, first step, second-order invariant b1+b2==1
	ar0, b1_0, b2_0 := core.dpmpp_2m_coeffs(0.0, 0.0, 0.5)
	assert ar0 == 0.0 && b1_0 == 1.0 && b2_0 == 0.0

	ar1, b1_1, b2_1 := core.dpmpp_2m_coeffs(0.8, 0.5, 0.8)
	assert math.abs(ar1 - 0.625) < 1e-12
	assert b1_1 == 1.0 && b2_1 == 0.0

	ar2, b1_2, b2_2 := core.dpmpp_2m_coeffs(0.6, 0.3, 0.9)
	assert math.abs(ar2 - 0.5) < 1e-12
	assert math.abs((b1_2 + b2_2) - 1.0) < 1e-12
	assert b1_2 > 1.0 && b2_2 < 0.0
}

fn test_parse_textual_inversion_safetensors_direct() {
	dir := os.join_path(os.temp_dir(), 'es_diff_ops_ti_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	// Valid 1D tensor with default name from filename
	p1d := os.join_path(dir, 'cine_tone.safetensors')
	mut pay1d := []u8{}
	ops_append_f32_le(mut pay1d, [f32(0.25), -0.5, 1.0, 2.0])
	ops_write_safetensors(p1d, '{"emb_params":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}',
		pay1d)
	emb := core.parse_textual_inversion_safetensors(p1d, '') or { panic(err) }
	assert emb.name == 'cine_tone'
	assert emb.trigger == 'cine_tone'
	assert emb.num_tokens == 1
	assert emb.dims['default'] == 4
	assert math.abs(emb.vectors['default'][1] - (-0.5)) < 1e-6

	// Empty header rejected
	p_empty := os.join_path(dir, 'empty.safetensors')
	ops_write_safetensors(p_empty, '{}', []u8{})
	mut ok := true
	core.parse_textual_inversion_safetensors(p_empty, 'empty') or { ok = false }
	expect_err(ok, 'empty safetensors')

	// Unsupported 3D tensor rank rejected
	p_3d := os.join_path(dir, 'rank3.safetensors')
	mut pay3d := []u8{}
	ops_append_f32_le(mut pay3d, [f32(1.0), 2.0, 3.0, 4.0])
	ops_write_safetensors(p_3d, '{"emb_params":{"dtype":"F32","shape":[1,2,2],"data_offsets":[0,16]}}',
		pay3d)
	ok = true
	core.parse_textual_inversion_safetensors(p_3d, 'rank3') or { ok = false }
	expect_err(ok, 'rank-3 embedding tensor')
}

fn test_types_parsers_and_workflow_arch_helpers() {
	// Architecture parser + stride/channels/rgba parity
	assert core.parse_diffusion_arch('qwen-image-2.1') or { panic(err) } == .qwen_image_21
	assert core.parse_diffusion_arch('qwen_image') or { panic(err) } == .qwen_image_v1
	assert core.parse_diffusion_arch('flux.1') or { panic(err) } == .flux1
	assert core.parse_diffusion_arch('flux_2') or { panic(err) } == .flux2
	assert core.parse_diffusion_arch('flux3_klein') or { panic(err) } == .flux3_klein
	assert core.parse_diffusion_arch('flux3') or { panic(err) } == .flux3_klein
	assert core.parse_diffusion_arch('flux-3-klein') or { panic(err) } == .flux3_klein
	assert core.parse_diffusion_arch('flux3-klein') or { panic(err) } == .flux3_klein
	assert core.parse_diffusion_arch('sd3.5') or { panic(err) } == .sd35
	assert core.parse_diffusion_arch('SDXL') or { panic(err) } == .sdxl
	assert core.parse_diffusion_arch('sd1.5') or { panic(err) } == .sd15
	mut ok := true
	core.parse_diffusion_arch('unknown_arch') or { ok = false }
	expect_err(ok, 'unknown diffusion arch')

	assert core.DiffusionArch.qwen_image_21.spatial_stride() == 16
	assert core.DiffusionArch.qwen_image_21.latent_channels() == 64
	assert core.DiffusionArch.flux1.latent_channels() == 16
	assert core.DiffusionArch.flux3_klein.spatial_stride() == 16
	assert core.DiffusionArch.flux3_klein.latent_channels() == 128
	assert !core.DiffusionArch.flux3_klein.supports_rgba()
	assert core.DiffusionArch.flux3_klein.str() == 'flux3_klein'
	assert core.DiffusionArch.sdxl.spatial_stride() == 8
	assert core.DiffusionArch.sdxl.latent_channels() == 4
	assert core.DiffusionArch.sd15.spatial_stride() == 8
	assert core.DiffusionArch.sd15.latent_channels() == 4

	assert core.arch_spatial_stride(.qwen_image_21) == 16
	assert core.arch_spatial_stride(.sd15) == 8
	assert core.arch_supports_rgba(.qwen_image_21)
	assert !core.arch_supports_rgba(.sdxl)
	assert !core.arch_supports_rgba(.flux1)

	// ControlMode
	assert core.parse_control_mode('balanced') or { panic(err) } == .balanced
	assert core.parse_control_mode('prompt') or { panic(err) } == .prompt_priority
	assert core.parse_control_mode('control_priority') or { panic(err) } == .control_priority
	ok = true
	core.parse_control_mode('invalid') or { ok = false }
	expect_err(ok, 'unknown control mode')

	// PreprocessorKind
	assert core.parse_preprocessor_kind('') or { panic(err) } == .none
	assert core.parse_preprocessor_kind('canny') or { panic(err) } == .canny
	assert core.parse_preprocessor_kind('scribble') or { panic(err) } == .scribble
	assert core.parse_preprocessor_kind('sketch') or { panic(err) } == .sketch
	assert core.parse_preprocessor_kind('soft_edge') or { panic(err) } == .softedge
	assert core.parse_preprocessor_kind('line_art') or { panic(err) } == .lineart
	assert core.parse_preprocessor_kind('tile') or { panic(err) } == .tile
	assert core.parse_preprocessor_kind('invert') or { panic(err) } == .invert
	assert core.parse_preprocessor_kind('threshold') or { panic(err) } == .threshold
	ok = true
	core.parse_preprocessor_kind('bogus') or { ok = false }
	expect_err(ok, 'unknown preprocessor')

	// SamplerKind
	assert core.parse_sampler_kind('euler') or { panic(err) } == .euler
	assert core.parse_sampler_kind('euler_ancestral') or { panic(err) } == .euler_a
	assert core.parse_sampler_kind('heun') or { panic(err) } == .heun
	assert core.parse_sampler_kind('dpm++_2m') or { panic(err) } == .dpmpp_2m
	assert core.parse_sampler_kind('unipc') or { panic(err) } == .unipc
	ok = true
	core.parse_sampler_kind('bogus') or { ok = false }
	expect_err(ok, 'unknown sampler')

	// SchedulerKind
	assert core.parse_scheduler_kind('flowmatch') or { panic(err) } == .flow_match
	assert core.parse_scheduler_kind('turbo') or { panic(err) } == .flow_match_turbo
	assert core.parse_scheduler_kind('flow_map_klein') or { panic(err) } == .flow_map_klein
	assert core.parse_scheduler_kind('flow_map') or { panic(err) } == .flow_map_klein
	assert core.parse_scheduler_kind('flow-map') or { panic(err) } == .flow_map_klein
	klein_sigmas := core.build_sigmas(.flow_map_klein, 16, 1024) or { panic(err) }
	assert klein_sigmas.len == 17
	assert klein_sigmas[0] == 1.0 && klein_sigmas[16] == 0.0
	assert core.parse_scheduler_kind('karras') or { panic(err) } == .karras
	assert core.parse_scheduler_kind('ddim') or { panic(err) } == .ddim
	assert core.parse_scheduler_kind('beta') or { panic(err) } == .beta
	assert core.parse_scheduler_kind('sgm_uniform') or { panic(err) } == .sgm_uniform
	assert core.parse_scheduler_kind('sgm-uniform') or { panic(err) } == .sgm_uniform
	assert core.parse_scheduler_kind('normal') or { panic(err) } == .normal
	ok = true
	core.parse_scheduler_kind('bogus') or { ok = false }
	expect_err(ok, 'unknown scheduler')

	// OutputFormat
	assert core.parse_output_format('png') or { panic(err) } == .png
	assert core.parse_output_format('webp') or { panic(err) } == .webp
	assert core.parse_output_format('jpg') or { panic(err) } == .jpeg
	ok = true
	core.parse_output_format('gif') or { ok = false }
	expect_err(ok, 'unknown output format')

	// GuidanceMode
	assert core.parse_guidance_mode('') or { panic(err) } == .cfg
	assert core.parse_guidance_mode('  CFG ') or { panic(err) } == .cfg
	assert core.parse_guidance_mode('cfg_zero_star') or { panic(err) } == .cfg_zero_star
	assert core.parse_guidance_mode('cfg_zero') or { panic(err) } == .cfg_zero_star
	assert core.parse_guidance_mode('cfg-zero-star') or { panic(err) } == .cfg_zero_star
	assert core.parse_guidance_mode('apg') or { panic(err) } == .apg
	assert core.parse_guidance_mode('PAG') or { panic(err) } == .pag
	assert core.parse_guidance_mode('nag') or { panic(err) } == .nag
	ok = true
	core.parse_guidance_mode('bogus_guidance') or { ok = false }
	expect_err(ok, 'unknown guidance mode')

	// StepCacheMode
	assert core.parse_step_cache_mode('') or { panic(err) } == .none
	assert core.parse_step_cache_mode('none') or { panic(err) } == .none
	assert core.parse_step_cache_mode(' OFF ') or { panic(err) } == .none
	assert core.parse_step_cache_mode('teacache') or { panic(err) } == .teacache
	assert core.parse_step_cache_mode('tea_cache') or { panic(err) } == .teacache
	assert core.parse_step_cache_mode('fbcache') or { panic(err) } == .fbcache
	assert core.parse_step_cache_mode('fb_cache') or { panic(err) } == .fbcache
	assert core.parse_step_cache_mode('first_block_cache') or { panic(err) } == .fbcache
	assert core.parse_step_cache_mode('taylorseer') or { panic(err) } == .taylorseer
	assert core.parse_step_cache_mode('taylor_seer') or { panic(err) } == .taylorseer
	assert core.parse_step_cache_mode('deepcache') or { panic(err) } == .deepcache
	assert core.parse_step_cache_mode('deep_cache') or { panic(err) } == .deepcache
	ok = true
	core.parse_step_cache_mode('bogus_cache') or { ok = false }
	expect_err(ok, 'unknown cache mode')

	// AttentionBackend
	assert core.parse_attention_backend('') or { panic(err) } == .fa2
	assert core.parse_attention_backend(' FA2 ') or { panic(err) } == .fa2
	assert core.parse_attention_backend('fa3_bf16') or { panic(err) } == .fa3_bf16
	assert core.parse_attention_backend('fa3') or { panic(err) } == .fa3_bf16
	assert core.parse_attention_backend('fa3_fp8') or { panic(err) } == .fa3_fp8
	assert core.parse_attention_backend('sage2') or { panic(err) } == .sage2
	assert core.parse_attention_backend('sage_attn_2') or { panic(err) } == .sage2
	assert core.parse_attention_backend('sageattn2') or { panic(err) } == .sage2
	ok = true
	core.parse_attention_backend('flash_unknown') or { ok = false }
	expect_err(ok, 'unknown attention backend')

	// ControlNetUnit.union_mode presets & validation
	w_line, gs_line, ge_line := core.default_union_cn_preset('lineart')
	assert w_line == f32(0.70) && gs_line == f32(0.0) && ge_line == f32(0.70)
	w_depth, gs_depth, ge_depth := core.default_union_cn_preset('depth')
	assert w_depth == f32(0.35) && gs_depth == f32(0.0) && ge_depth == f32(0.65)
	w_flux, gs_flux, ge_flux := core.default_union_cn_preset('tile')
	assert w_flux == f32(0.40) && gs_flux == f32(0.0) && ge_flux == f32(0.60)
	core.validate_controlnet(&core.ControlNetUnit{
		model:      'union_cn'
		union_mode: 'canny'
	}) or { panic(err) }
	ok = true
	core.validate_controlnet(&core.ControlNetUnit{
		model:      'union_cn'
		union_mode: 'bogus_union_mode'
	}) or { ok = false }
	expect_err(ok, 'invalid union_mode')

	// color_match accepts mkl in request validation.
	mkl_req := core.ImageGenRequest{
		model:       'test'
		prompt:      'p'
		width:       64
		height:      64
		steps:       2
		color_match: 'mkl'
	}
	core.validate_guidance_params(&mkl_req) or { panic(err) }

	// xdog PreprocessorKind parse and string roundtrip + default PreprocParams.
	assert core.parse_preprocessor_kind('xdog') or { panic(err) } == .xdog
	assert core.PreprocessorKind.xdog.str() == 'xdog'
	xdog_p := core.PreprocParams{}
	assert math.abs(xdog_p.xdog_sigma - 0.5) < 1e-6
	assert math.abs(xdog_p.xdog_k - 1.6) < 1e-6
	assert math.abs(xdog_p.xdog_p - 19.0) < 1e-6
	assert math.abs(xdog_p.xdog_epsilon - 0.78) < 1e-6
	assert math.abs(xdog_p.xdog_phi - 10.0) < 1e-6

	// ControlTimestepCurve parser.
	assert core.parse_control_timestep_curve('') or { panic(err) } == .step
	assert core.parse_control_timestep_curve('cosine_taper') or { panic(err) } == .cosine_taper
	assert core.parse_control_timestep_curve('piecewise_linear') or { panic(err) } == .piecewise_linear
	assert core.parse_control_timestep_curve('early_structure') or { panic(err) } == .early_structure
	assert core.parse_control_timestep_curve('mid_detail') or { panic(err) } == .mid_detail
	ok = true
	core.parse_control_timestep_curve('invalid_curve') or { ok = false }
	expect_err(ok, 'unknown control timestep curve')

	// TaskModePreset lookup and bounds invariants across all 7 canonical presets.
	presets := core.builtin_task_mode_presets()
	assert presets.len == 7
	expected_ids := ['remove', 'replace', 'outpaint', 'detail_face', 'detail_hands', 'detail_eyes',
		'scan_to_art']
	for id in expected_ids {
		p := core.resolve_task_mode_preset(id) or { panic('missing task mode preset ${id}') }
		assert p.id == id
		assert p.strength > 0.0 && p.strength <= 1.0
		assert p.cfg > 0.0 && p.cfg <= 30.0
		assert p.steps >= 1 && p.steps <= 200
		assert p.dilation_px >= 0
		assert p.latent_feather_px >= 0
		assert p.paste_feather_px >= 0
		assert p.expand_px >= 0
		assert p.expand_factor >= 1.0
	}
	assert core.resolve_task_mode_preset('nonexistent_mode') == none
	rem := core.resolve_task_mode_preset('  REMOVE ') or { panic('case-insensitive remove lookup failed') }
	assert rem.id == 'remove'
}
