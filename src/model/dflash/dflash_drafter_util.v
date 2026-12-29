module dflash

import cuda
import loader.exlr8
import loader.fitq
import loader.manifest

pub fn dflash_remap_banded_token(c u32) u32 {
	return if c >= u32(dflash_banded_band0_end) && c < u32(dflash_banded_eff_vocab) {
		c + u32(dflash_banded_offset)
	} else {
		c
	}
}

pub fn dflash_effective_tap_cap(tap_cap_rows int) int {
	return if tap_cap_rows >= dflash_min_tap_cap_rows {
		tap_cap_rows
	} else {
		dflash_min_tap_cap_rows
	}
}

pub fn dflash_should_chain_block2(b1_probs []f32, min_joint_prob f32) bool {
	if b1_probs.len == 0 {
		return false
	}
	mut joint := f32(1.0)
	for p in b1_probs {
		if p <= 0.0 {
			return false
		}
		joint *= p
	}
	return joint >= min_joint_prob
}

// dflash_drafter_tensor_bytes returns the raw tensor bytes for the drafter.
// Exact FITQ tensors are read in place; encoded FITQ tensors are decoded to
// original-basis f16 bits; non-FITQ manifests use the regular raw shard read.
pub fn dflash_drafter_tensor_bytes(f &fitq.FitqFile, fitq_backed bool, name string, loc manifest.TensorLoc) ![]u8 {
	if fitq_backed && loc.meta.dtype == manifest.fitq_decoded_dtype {
		bits := fitq.fitq_decode_tensor_f16_bits(f, name)!
		mut raw := []u8{len: bits.len * 2}
		for i, b in bits {
			raw[i * 2] = u8(b & 0xff)
			raw[i * 2 + 1] = u8(b >> 8)
		}
		if u64(raw.len) != loc.meta.length {
			return error('FITQ decoded length ${raw.len} != ${loc.meta.length}')
		}
		return raw
	}
	return manifest.read_tensor_loc_bytes(loc)!
}

// dflash_drafter_exlr8_tensor_bytes decodes one EXLR8 drafter manifest tensor
// through the shared loader decode session into manifest-declared engine bytes.
pub fn dflash_drafter_exlr8_tensor_bytes(mut s exlr8.Exlr8DecodeSession, name string, loc manifest.TensorLoc) ![]u8 {
	meta := loc.meta
	if meta.dtype == manifest.exlr8_decoded_f16 {
		bits := s.decode_f16_bits(name)!
		mut raw := []u8{len: bits.len * 2}
		for i, b in bits {
			raw[i * 2] = u8(b & 0xff)
			raw[i * 2 + 1] = u8((b >> 8) & 0xff)
		}
		if u64(raw.len) != meta.length {
			return error('EXLR8 decoded length ${raw.len} != ${meta.length}')
		}
		return raw
	}
	if meta.dtype == manifest.exlr8_decoded_f32 {
		vals := s.decode_f32(name)!
		mut raw := []u8{len: vals.len * 4}
		for i, v in vals {
			u := *unsafe { &u32(&v) }
			raw[i * 4] = u8(u & 0xff)
			raw[i * 4 + 1] = u8((u >> 8) & 0xff)
			raw[i * 4 + 2] = u8((u >> 16) & 0xff)
			raw[i * 4 + 3] = u8((u >> 24) & 0xff)
		}
		if u64(raw.len) != meta.length {
			return error('EXLR8 decoded length ${raw.len} != ${meta.length}')
		}
		return raw
	}
	return error('EXLR8 tensor ${name} has unsupported drafter dtype ${meta.dtype}')
}

fn (mut d DFlashDrafter) quantize_mlp_weights_fp8() ! {
	h := i32(d.cfg.hidden_size)
	inter := i32(d.cfg.intermediate_size)
	if h <= 0 || inter <= 0 {
		return
	}
	d.invalidate_captured_graphs_before_free()
	w_bytes := u64(inter) * u64(h)
	inter_sc_bytes := u64(inter) * 4
	h_sc_bytes := u64(h) * 4
	stream := cuda.Stream(unsafe { nil })
	for li in 0 .. d.layers.len {
		if d.layers[li].gate_proj_w == unsafe { nil } || d.layers[li].up_proj_w == unsafe { nil }
			|| d.layers[li].down_proj_w == unsafe { nil } {
			continue
		}
		g_fp8 := cuda.malloc_device(w_bytes) or {
			return error('dflash quantize_mlp_weights_fp8: layer ${li} gate_proj_fp8 alloc failed: ${err}')
		}
		g_sc := cuda.malloc_device(inter_sc_bytes) or {
			cuda.free_device(g_fp8)
			return error('dflash quantize_mlp_weights_fp8: layer ${li} gate_proj_sc alloc failed: ${err}')
		}
		u_fp8 := cuda.malloc_device(w_bytes) or {
			cuda.free_device(g_fp8)
			cuda.free_device(g_sc)
			return error('dflash quantize_mlp_weights_fp8: layer ${li} up_proj_fp8 alloc failed: ${err}')
		}
		u_sc := cuda.malloc_device(inter_sc_bytes) or {
			cuda.free_device(g_fp8)
			cuda.free_device(g_sc)
			cuda.free_device(u_fp8)
			return error('dflash quantize_mlp_weights_fp8: layer ${li} up_proj_sc alloc failed: ${err}')
		}
		d_fp8 := cuda.malloc_device(w_bytes) or {
			cuda.free_device(g_fp8)
			cuda.free_device(g_sc)
			cuda.free_device(u_fp8)
			cuda.free_device(u_sc)
			return error('dflash quantize_mlp_weights_fp8: layer ${li} down_proj_fp8 alloc failed: ${err}')
		}
		d_sc := cuda.malloc_device(h_sc_bytes) or {
			cuda.free_device(g_fp8)
			cuda.free_device(g_sc)
			cuda.free_device(u_fp8)
			cuda.free_device(u_sc)
			cuda.free_device(d_fp8)
			return error('dflash quantize_mlp_weights_fp8: layer ${li} down_proj_sc alloc failed: ${err}')
		}
		g_fp8_p := unsafe { &u8(g_fp8) }
		g_sc_p := unsafe { &f32(g_sc) }
		u_fp8_p := unsafe { &u8(u_fp8) }
		u_sc_p := unsafe { &f32(u_sc) }
		d_fp8_p := unsafe { &u8(d_fp8) }
		d_sc_p := unsafe { &f32(d_sc) }
		// The 1-byte DFlash MLP path uses row-wise signed INT8 (7-bit mantissa):
		// E4M3 per-row scaling collapses DFlash2 acceptance (see es_kernels/gemv.h),
		// while INT8 keeps the same 1-byte weight + f32 row-scale layout and needs no
		// FP8-capable arch. The historical field names remain for ABI/graph-key parity.
		use_e4m3 := d.mlp_fp8_encoding == .e4m3
		rc_g := if use_e4m3 {
			cuda.quant_bf16_to_fp8_e4m3_rowwise(d.layers[li].gate_proj_w, g_fp8_p, g_sc_p,
				inter, h, stream)
		} else {
			cuda.quant_bf16_to_int8_rowwise(d.layers[li].gate_proj_w, g_fp8_p, g_sc_p,
				inter, h, stream)
		}
		rc_u := if use_e4m3 {
			cuda.quant_bf16_to_fp8_e4m3_rowwise(d.layers[li].up_proj_w, u_fp8_p, u_sc_p,
				inter, h, stream)
		} else {
			cuda.quant_bf16_to_int8_rowwise(d.layers[li].up_proj_w, u_fp8_p, u_sc_p,
				inter, h, stream)
		}
		rc_d := if use_e4m3 {
			cuda.quant_bf16_to_fp8_e4m3_rowwise(d.layers[li].down_proj_w, d_fp8_p, d_sc_p,
				h, inter, stream)
		} else {
			cuda.quant_bf16_to_int8_rowwise(d.layers[li].down_proj_w, d_fp8_p, d_sc_p,
				h, inter, stream)
		}
		if rc_g == 0 && rc_u == 0 && rc_d == 0 {
			d.layers[li].gate_proj_fp8 = g_fp8_p
			d.layers[li].gate_proj_sc = g_sc_p
			d.layers[li].up_proj_fp8 = u_fp8_p
			d.layers[li].up_proj_sc = u_sc_p
			d.layers[li].down_proj_fp8 = d_fp8_p
			d.layers[li].down_proj_sc = d_sc_p
		} else {
			cuda.free_device(g_fp8)
			cuda.free_device(g_sc)
			cuda.free_device(u_fp8)
			cuda.free_device(u_sc)
			cuda.free_device(d_fp8)
			cuda.free_device(d_sc)
			return error('dflash quantize_mlp_weights_fp8: layer ${li} quantize kernel failed (rc_g=${rc_g}, rc_u=${rc_u}, rc_d=${rc_d})')
		}
	}
	d.mlp_fp8_weight_encoding = d.mlp_fp8_encoding
	d.mlp_fp8_weights_quantized = true
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('dflash quantize_mlp_weights_fp8: stream_synchronize failed: rc=${rc_sync}')
	}
}
