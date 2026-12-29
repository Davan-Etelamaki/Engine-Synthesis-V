module infra

import cuda
import loader.exlr8
import loader.fitq
import loader.manifest as loader_manifest
import loader.runtime
import math
import weight_reader

// Exlr8WeightsState holds the open EXLR8 model decode session for an EXLR8
// release folder. Decoded tensors are materialized once into the same device
// weight arena ShardLoader uses for safetensors checkpoints, and every manifest
// tensor is bound into ShardLoader.device_ptrs before any weight lookup runs.
//
// The loader owns format parsing (dense/vocab/extra files, expert index +
// trellis/native stores, signs/suh/svh side vectors, mixed widths/codebooks,
// checksum validation); this state only stages decoded f16/f32 tensors into
// engine memory and exposes host-side decode helpers for PLE/conv/A_log paths.
pub struct Exlr8WeightsState {
pub mut:
	active  bool
	session exlr8.Exlr8DecodeSession
}

fn exlr8_align256(n u64) u64 {
	return (n + 255) & ~u64(255)
}

fn exlr8_f16_bits_to_le_bytes(bits []u16) []u8 {
	mut out := []u8{len: bits.len * 2}
	for i, b in bits {
		out[i * 2] = u8(b & 0xff)
		out[i * 2 + 1] = u8((b >> 8) & 0xff)
	}
	return out
}

fn exlr8_f32_to_le_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 4}
	for i, v in vals {
		bits := unsafe { &u32(&v) }
		u := *bits
		out[i * 4] = u8(u & 0xff)
		out[i * 4 + 1] = u8((u >> 8) & 0xff)
		out[i * 4 + 2] = u8((u >> 16) & 0xff)
		out[i * 4 + 3] = u8((u >> 24) & 0xff)
	}
	return out
}



fn exlr8_ref_bits_code(k4 int, cb_id int) !int {
	if cb_id == 10 {
		if k4 != 3 && k4 != 4 && k4 != 5 {
			return error('EXLR8 ref: q7x width k4=${k4} invalid')
		}
		return k4
	}
	if cb_id == 8 || cb_id == 9 || cb_id == 13 || cb_id == 14 {
		if k4 <= 0 || k4 % 2 != 0 {
			return error('EXLR8 ref: pair codebook width k4=${k4} invalid')
		}
		return 100 + k4 / 2
	}
	if k4 <= 0 || k4 % 4 != 0 {
		return error('EXLR8 ref: 16-bit codebook width k4=${k4} invalid')
	}
	return k4 / 4
}

// exlr8_dense_cpu_reference_diff cross-checks loader dense-trellis decode against
// weight_reader.dequant_exlr8_matrix on EVERY trellis dense matrix in the
// release and returns the maximum absolute difference across all of them.
// Used by --inspect fail-closed checks; a non-finite difference or any decode
// error fails closed, and a release with no trellis matrices returns -1.0.
pub fn exlr8_dense_cpu_reference_diff(manifest loader_manifest.ModelManifest) !f32 {
	mut session := exlr8.exlr8_decode_session_open(manifest.dir, &manifest)!
	mut names := session.dense_map.keys()
	names.sort()
	mut max_abs_all := f32(0.0)
	mut checked := 0
	mut stores := map[int]weight_reader.SafeTensorsStore{}
	for name in names {
		ref := session.dense_map[name] or { continue }
		if ref.is_vector || ref.file_idx < 0 || ref.file_idx >= session.dense_files.len {
			continue
		}
		mat := session.dense_sel[name] or { continue }
		if mat.format.kind != .trellis {
			continue
		}
		df := session.dense_files[ref.file_idx]
		cb_id := weight_reader.exlr8_codebook_id(mat.codebook)!
		bits_code := exlr8_ref_bits_code(mat.format.width_k4, cb_id)!
		layout := if mat.side == 'in' { 1 } else { 0 }
		suh_name := mat.data['suh']
		if !suh_name.ends_with('.suh') {
			return error('EXLR8 ref: matrix ${name} suh tensor ${suh_name} has unexpected name')
		}
		stem := suh_name[..suh_name.len - 4]
		trellis_name := mat.data['trellis']
		if trellis_name.len == 0 {
			return error('EXLR8 ref: matrix ${name} has no trellis tensor')
		}
		if ref.file_idx !in stores {
			stores[ref.file_idx] = weight_reader.open_safetensors_store(df.path)!
		}
		store := stores[ref.file_idx]
		// Default-codebook matrices store `${stem}.trellis`; route through the
		// canonical wrapper and use the explicit-name path only for suffixed
		// non-default codebook trellis tensors.
		ref_mat := if trellis_name == '${stem}.trellis' {
			weight_reader.dequant_exlr8_matrix(store, stem, bits_code, cb_id, layout)!
		} else {
			weight_reader.dequant_exlr8_matrix_named(store, stem, trellis_name, bits_code, cb_id, layout)!
		}
		vals := session.decode_f32(name)!
		if ref_mat.data.len != vals.len {
			return error('EXLR8 ref: ${name} reference decode has ${ref_mat.data.len} values, loader ${vals.len}')
		}
		for i, v in vals {
			w := ref_mat.data[i]
			if math.is_nan(f64(v)) || math.is_nan(f64(w))
				|| math.is_inf(f64(v), 0) || math.is_inf(f64(w), 0) {
				return error('EXLR8 ref: matrix ${name}[${i}] has non-finite value (loader=${v} ref=${w})')
			}
			d := f32(math.abs(f64(v) - f64(w)))
			if math.is_nan(f64(d)) || d > max_abs_all {
				max_abs_all = d
			}
		}
		checked++
	}
	if checked == 0 {
		return f32(-1.0)
	}
	return max_abs_all
}

// exlr8_open_session opens the EXLR8 decode session backing an EXLR8 manifest.
// Fail-closed: a non-EXLR8 manifest or an ambiguous/corrupt release errors.
pub fn (mut e Exlr8WeightsState) open_session(manifest &loader_manifest.ModelManifest) ! {
	if !exlr8.exlr8_manifest_is_exlr8(manifest) {
		return error('EXLR8 session requested for a non-EXLR8 manifest (${manifest.dir})')
	}
	session := exlr8.exlr8_decode_session_open(manifest.dir, manifest)!
	e.active = true
	e.session = session
}

// decode_engine_manifest_tensor decodes one manifest tensor to its
// manifest-declared engine bytes (EXLR8_DECODED_F16 little-endian f16 or
// EXLR8_DECODED_F32 little-endian f32) and validates the byte length.
pub fn (mut e Exlr8WeightsState) decode_engine_manifest_tensor(manifest &loader_manifest.ModelManifest, name string) ![]u8 {
	if !e.active {
		return error('EXLR8 tensor ${name} requested without an open decode session')
	}
	loc := manifest.find_tensor(name) or {
		return error('EXLR8 tensor ${name} missing from manifest')
	}
	match loc.meta.dtype {
		loader_manifest.exlr8_decoded_f16 {
			bits := e.session.decode_f16_bits(name)!
			raw := exlr8_f16_bits_to_le_bytes(bits)
			if u64(raw.len) != loc.meta.length {
				return error('EXLR8 decoded f16 tensor ${name} byte count ${raw.len} != manifest length ${loc.meta.length}')
			}
			return raw
		}
		loader_manifest.exlr8_decoded_f32 {
			vals := e.session.decode_f32(name)!
			raw := exlr8_f32_to_le_bytes(vals)
			if u64(raw.len) != loc.meta.length {
				return error('EXLR8 decoded f32 tensor ${name} byte count ${raw.len} != manifest length ${loc.meta.length}')
			}
			return raw
		}
		else {
			return error('EXLR8 tensor ${name} has non-EXLR8 manifest dtype ${loc.meta.dtype}')
		}
	}
}

// decode_engine_f16 decodes one manifest tensor to IEEE f16 bits in
// engine orientation, widening f32 manifest tensors to f16.
pub fn (mut e Exlr8WeightsState) decode_engine_f16(manifest &loader_manifest.ModelManifest, name string) ![]u16 {
	loc := manifest.find_tensor(name) or {
		return error('EXLR8 tensor ${name} missing from manifest')
	}
	if !e.active {
		return error('EXLR8 tensor ${name} requested without an open decode session')
	}
	match loc.meta.dtype {
		loader_manifest.exlr8_decoded_f16 {
			bits := e.session.decode_f16_bits(name)!
			if u64(bits.len) * 2 != loc.meta.length {
				return error('EXLR8 decoded tensor ${name} byte count ${bits.len * 2} != manifest length ${loc.meta.length}')
			}
			return bits
		}
		loader_manifest.exlr8_decoded_f32 {
			vals := e.session.decode_f32(name)!
			mut bits := []u16{len: vals.len}
			for i, v in vals {
				bits[i] = fitq.fitq_f32_to_f16_bits(v)
			}
			return bits
		}
		else {
			return error('EXLR8 tensor ${name} has unsupported dtype ${loc.meta.dtype}')
		}
	}
}

// decode_engine_f32 decodes one manifest tensor to f32 in engine
// orientation (host-side readers: PLE projections, conv weights, A_log/dt_bias).
pub fn (mut e Exlr8WeightsState) decode_engine_f32(manifest &loader_manifest.ModelManifest, name string) ![]f32 {
	loc := manifest.find_tensor(name) or {
		return error('EXLR8 tensor ${name} missing from manifest')
	}
	if !e.active {
		return error('EXLR8 tensor ${name} requested without an open decode session')
	}
	match loc.meta.dtype {
		loader_manifest.exlr8_decoded_f32 {
			vals := e.session.decode_f32(name)!
			if u64(vals.len) * 4 != loc.meta.length {
				return error('EXLR8 decoded f32 tensor ${name} byte count ${vals.len * 4} != manifest length ${loc.meta.length}')
			}
			return vals
		}
		loader_manifest.exlr8_decoded_f16 {
			bits := e.session.decode_f16_bits(name)!
			mut vals := []f32{len: bits.len}
			for i, b in bits {
				vals[i] = fitq.fitq_f16_to_f32(b)
			}
			return vals
		}
		else {
			return error('EXLR8 tensor ${name} has unsupported dtype ${loc.meta.dtype}')
		}
	}
}

// host_f16_tensor resolves a base tensor name through the manifest and
// decodes it to f16 bits for host-side readers.
pub fn (mut e Exlr8WeightsState) host_f16_tensor(manifest &loader_manifest.ModelManifest, base_name string) ![]u16 {
	qdesc := manifest.resolve_quant_tensor(base_name) or {
		return error('EXLR8 host f16 tensor not found: ${base_name}')
	}
	return e.decode_engine_f16(manifest, qdesc.weight.meta.name)
}

// host_f32_tensor resolves a base tensor name through the manifest and
// decodes it to f32 for host-side readers.
pub fn (mut e Exlr8WeightsState) host_f32_tensor(manifest &loader_manifest.ModelManifest, base_name string) ![]f32 {
	qdesc := manifest.resolve_quant_tensor(base_name) or {
		return error('EXLR8 host f32 tensor not found: ${base_name}')
	}
	return e.decode_engine_f32(manifest, qdesc.weight.meta.name)
}

// stage_engine_bytes copies one decoded engine tensor into the weight
// arena and binds its device pointer for ShardLoader lookups.
pub fn (mut e Exlr8WeightsState) stage_engine_bytes(manifest &loader_manifest.ModelManifest, streams cuda.StreamPair, mut sl runtime.ShardLoader, name string, data []u8) !int {
	loc := manifest.find_tensor(name) or {
		return error('EXLR8 engine tensor ${name} missing from manifest')
	}
	if u64(data.len) != loc.meta.length {
		return error('EXLR8 decoded tensor ${name} byte count ${data.len} != manifest length ${loc.meta.length}')
	}
	aligned := exlr8_align256(loc.meta.length)
	if sl.weight_limit > 0 && sl.weight_cursor + aligned > sl.weight_limit {
		return error('weights arena exhausted loading EXLR8 tensor ${name}')
	}
	dst := unsafe { voidptr(u64(sl.weight_base) + sl.weight_cursor) }
	if !sl.dry_run && data.len > 0 {
		if !cuda.is_cuda_enabled() {
			return error('EXLR8 weight staging requires CUDA when dry_run=false (tensor ${name}); no host staging path exists for the weight arena')
		}
		rc := streams.dma_h2d_sync(dst, data.data, u64(data.len))
		if rc != 0 {
			return error('EXLR8 H2D copy failed for ${name}: rc=${rc}')
		}
	}
	sl.weight_cursor += aligned
	sl.loaded_bytes += loc.meta.length
	sl.loaded_count++
	sl.device_ptrs[name] = dst
	return 1
}

// preload_weights materializes every manifest tensor exactly once into
// the weight arena (deterministic name order), preserving declared precision.
pub fn (mut e Exlr8WeightsState) preload_weights(manifest &loader_manifest.ModelManifest, streams cuda.StreamPair, mut sl runtime.ShardLoader) !int {
	if !e.active {
		return error('EXLR8 preload requested without an open decode session')
	}
	mut names := manifest.tensor_index.keys()
	names.sort()
	if names.len == 0 {
		return error('EXLR8 release ${manifest.dir} has an empty tensor index')
	}
	mut count := 0
	for name in names {
		loc := manifest.tensor_index[name] or {
			return error('EXLR8 tensor ${name} vanished from tensor index')
		}
		if loc.meta.length == 0 {
			continue
		}
		mut data := []u8{}
		if !sl.dry_run && cuda.is_cuda_enabled() && name in e.session.expert_map {
			native := e.session.decode_native_expert_gpu_f16(name, streams.compute)!
			if native.is_native {
				data = exlr8_f16_bits_to_le_bytes(native.f16)
			} else {
				data = e.decode_engine_manifest_tensor(manifest, name)!
			}
		} else {
			data = e.decode_engine_manifest_tensor(manifest, name)!
		}
		count += e.stage_engine_bytes(manifest, streams, mut sl, name, data)!
	}
	return count
}
