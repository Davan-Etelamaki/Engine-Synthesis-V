module manifest

import contracts
import encoding.binary
import loader.fitq
import math
import os

pub const fitq_decoded_dtype = contracts.fitq_decoded_dtype
pub const exlr8_decoded_f16 = 'EXLR8_DECODED_F16'
pub const exlr8_decoded_f32 = 'EXLR8_DECODED_F32'

pub fn (m &ModelManifest) build_tensor_index() map[string]TensorLoc {
	if m.tensor_index.len > 0 {
		return m.tensor_index.clone()
	}
	mut idx := map[string]TensorLoc{}
	for si, s in m.shards {
		for name, meta in s.tensors {
			idx[name] = TensorLoc{
				shard_idx:   si
				shard_path:  s.path
				data_offset: s.data_offset
				meta:        meta
			}
		}
	}
	return idx
}

pub fn (m &ModelManifest) find_tensor(name string) ?TensorLoc {
	if m.tensor_index.len > 0 {
		if loc := m.tensor_index[name] {
			return loc
		}
		return none
	}
	for si, s in m.shards {
		if meta := s.tensors[name] {
			return TensorLoc{
				shard_idx:   si
				shard_path:  s.path
				data_offset: s.data_offset
				meta:        meta
			}
		}
	}
	return none
}

pub fn (m &ModelManifest) find_tensors_prefix(prefix string) []TensorLoc {
	mut out := []TensorLoc{}
	for si, s in m.shards {
		for name, meta in s.tensors {
			if name.starts_with(prefix) {
				out << TensorLoc{
					shard_idx:   si
					shard_path:  s.path
					data_offset: s.data_offset
					meta:        meta
				}
			}
		}
	}
	return out
}

pub fn read_tensor_loc_prefix(loc TensorLoc, max_bytes u64) ![]u8 {
	if loc.meta.length == 0 || max_bytes == 0 {
		return []u8{}
	}
	want := if loc.meta.length < max_bytes { loc.meta.length } else { max_bytes }
	if want > u64(0x7fffffff) {
		return error('tensor ${loc.meta.name} prefix read exceeds max supported size (2 GiB - 1): ${want}')
	}
	if loc.data_offset > (~u64(0)) - loc.meta.offset {
		return error('tensor ${loc.meta.name} offset overflow: ${loc.data_offset} + ${loc.meta.offset}')
	}
	mut f := os.open(loc.shard_path)!
	defer {
		f.close()
	}
	buf := f.read_bytes_at(int(want), loc.data_offset + loc.meta.offset)
	if u64(buf.len) < want {
		return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${want}')
	}
	return buf
}

pub fn read_tensor_loc_bytes(loc TensorLoc) ![]u8 {
	if loc.meta.length == 0 {
		return []u8{}
	}
	mut f := os.open(loc.shard_path)!
	defer {
		f.close()
	}
	chunk_max := u64(256) * 1024 * 1024
	if loc.meta.length > u64(0x7fffffff) {
		return error('tensor ${loc.meta.name} exceeds max supported read size (2 GiB - 1): ${loc.meta.length}')
	}
	if loc.data_offset > (~u64(0)) - loc.meta.offset {
		return error('tensor ${loc.meta.name} offset overflow: ${loc.data_offset} + ${loc.meta.offset}')
	}
	if loc.meta.length <= chunk_max {
		buf := f.read_bytes_at(int(loc.meta.length), loc.data_offset + loc.meta.offset)
		if u64(buf.len) < loc.meta.length {
			return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${loc.meta.length}')
		}
		return buf
	}
	mut out := []u8{cap: int(loc.meta.length)}
	mut rem := loc.meta.length
	mut off := loc.data_offset + loc.meta.offset
	for rem > 0 {
		take := if rem > chunk_max { chunk_max } else { rem }
		part := f.read_bytes_at(int(take), off)
		if u64(part.len) < take {
			return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${u64(out.len) + u64(part.len)}/${loc.meta.length}')
		}
		out << part
		off += take
		rem -= take
	}
	return out
}

pub fn (m &ModelManifest) read_tensor_bytes(name string) ![]u8 {
	loc := m.find_tensor(name) or { return error('tensor not found: ${name}') }
	return read_tensor_loc_bytes(loc)
}

pub fn (m &ModelManifest) resolve_quant_tensor_meta(base_name string) ?QuantTensorDesc {
	// 1. Check EXL3 trellis naming (.trellis / .q_weight + .scales / .suh / .svh)
	if w := m.find_tensor('${base_name}.trellis') {
		raw_b := if w.meta.shape.len >= 3 { int(w.meta.shape[2]) } else { 64 }
		bpw := if raw_b > 16 && raw_b % 16 == 0 {
			raw_b / 16
		} else if raw_b >= 24 && raw_b % 8 == 0 && (raw_b / 8) <= 7 {
			100 + raw_b / 8
		} else {
			raw_b
		}
		valid_bpw := (bpw > 0 && bpw <= 16) || (bpw >= 103 && bpw <= 107 && (bpw & 1) == 1)
		if !valid_bpw {
			eprintln('[loader] ERROR: unrecognized EXL3 bits_per_weight=${bpw} (raw_b=${raw_b}) for ${base_name}')
			return none
		}
		cb_id := if mul1_loc := m.find_tensor('${base_name}.mul1') {
			mut id := 2
			if mul1_loc.shard_path.len > 0 || mul1_loc.meta.length > 0 {
				raw := read_tensor_loc_prefix(mul1_loc, 4) or {
					eprintln('[loader] ERROR: failed to read EXL3 codebook selector ${base_name}.mul1: ${err}')
					return none
				}
				if raw.len < 4 {
					eprintln('[loader] ERROR: truncated EXL3 codebook selector ${base_name}.mul1: ${raw.len}/4 bytes')
					return none
				}
				mul_val := u32(raw[0]) | (u32(raw[1]) << 8) | (u32(raw[2]) << 16) | (u32(raw[3]) << 24)
				if mul_val == u32(0x00DCD12D) {
					id = 5
				}
			}
			id
		} else if _ := m.find_tensor('${base_name}.mcg') {
			1
		} else {
			0
		}
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             .exl3
			weight:          w
			scales:          m.find_tensor('${base_name}.scales')
			suh:             m.find_tensor('${base_name}.suh')
			svh:             m.find_tensor('${base_name}.svh')
			bits_per_weight: bpw
			codebook_id:     cb_id
		}
	}
	if w := m.find_tensor('${base_name}.q_weight') {
		if w.meta.dtype == '' {
			eprintln('[loader] ERROR: missing dtype for ${base_name}.q_weight')
			return none
		}
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             .exl3
			weight:          w
			scales:          m.find_tensor('${base_name}.scales')
			suh:             m.find_tensor('${base_name}.suh')
			svh:             m.find_tensor('${base_name}.svh')
			bits_per_weight: 4
			codebook_id:     1
		}
	}
	// 2. Check NVFP4 naming (.weight_packed + .weight_scale + optional .weight_global_scale)
	if w := m.find_tensor('${base_name}.weight_packed') {
		return QuantTensorDesc{
			base_name:        base_name
			fmt:              .nvfp4
			weight:           w
			scales:           m.find_tensor('${base_name}.weight_scale')
			global_scale_loc: m.find_tensor('${base_name}.weight_global_scale')
			global_scale:     f32(1.0)
			bits_per_weight:  4
		}
	}
	// 2b. Check INT8-W32 naming (.int8_w32 + .int8_w32_scales)
	if w := m.find_tensor('${base_name}.int8_w32') {
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             .int8_w32
			weight:          w
			scales:          m.find_tensor('${base_name}.int8_w32_scales')
			bits_per_weight: 8
		}
	}
	// 3. Check MXFP4 (.weight U8 + .weight_scale U8) or standard unquantized/FP8 weight
	if w := m.find_tensor('${base_name}.weight') {
		if w.meta.dtype == 'U8' {
			if sc := m.find_tensor('${base_name}.weight_scale') {
				if sc.meta.dtype == 'U8' {
					return QuantTensorDesc{
						base_name:       base_name
						fmt:             .mxfp4
						weight:          w
						scales:          sc
						bits_per_weight: 4
					}
				}
			}
		}
		fmt := resolve_raw_quant_format(w.meta.dtype, '${base_name}.weight') or { return none }
		bpw := if fmt == .fp32 {
			32
		} else if fmt == .fp8_e4m3 {
			8
		} else {
			16
		}
		sc_opt := m.find_tensor('${base_name}.weight_scale_inv')
		mut bs_r := 0
		mut bs_c := 0
		if sc := sc_opt {
			if sc.meta.shape.len == 2 && w.meta.shape.len == 2 {
				exp_r := (w.meta.shape[0] + 127) / 128
				exp_c := (w.meta.shape[1] + 127) / 128
				if sc.meta.shape[0] == exp_r && sc.meta.shape[1] == exp_c {
					bs_r = 128
					bs_c = 128
				} else {
					eprintln('[loader] ERROR: weight_scale_inv shape ${sc.meta.shape} != expected [${exp_r}, ${exp_c}] for ${base_name}')
					return none
				}
			} else {
				eprintln('[loader] ERROR: non-2D weight_scale_inv (${sc.meta.shape}) or weight (${w.meta.shape}) for ${base_name}')
				return none
			}
		}
		return QuantTensorDesc{
			base_name:        base_name
			fmt:              fmt
			weight:           w
			scales:           sc_opt
			bits_per_weight:  bpw
			block_scale_rows: bs_r
			block_scale_cols: bs_c
		}
	}
	// 4. Direct raw tensor name (e.g. linear_attn.A_log, linear_attn.dt_bias)
	if w := m.find_tensor(base_name) {
		fmt := resolve_raw_quant_format(w.meta.dtype, base_name) or { return none }
		bpw := if fmt == .fp32 {
			32
		} else if fmt == .fp8_e4m3 {
			8
		} else {
			16
		}
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             fmt
			weight:          w
			bits_per_weight: bpw
		}
	}
	return none
}

pub fn resolve_raw_quant_format(dtype string, label string) ?QuantFormat {
	return match dtype {
		'F16' { QuantFormat.fp16 }
		fitq_decoded_dtype { QuantFormat.fp16 }
		exlr8_decoded_f16 { QuantFormat.fp16 }
		exlr8_decoded_f32 { QuantFormat.fp32 }
		'BF16' { QuantFormat.bf16 }
		'F8_E4M3' { QuantFormat.fp8_e4m3 }
		'F32' { QuantFormat.fp32 }
		// F64 exact tensors are host-widened via load_widened_f32; resolving them
		// to fp32 lets callers locate the tensor without any silent f16 staging.
		'F64' { QuantFormat.fp32 }
		'I32', 'I64', 'U8', 'U16', 'U32', 'I8', 'I16', 'BOOL' {
			eprintln('[loader] ERROR: unsupported tensor dtype "${dtype}" for ${label} (cannot label as fp16)')
			return none
		}
		else {
			eprintln('[loader] ERROR: unknown tensor dtype "${dtype}" for ${label}')
			return none
		}
	}
}

pub fn (m &ModelManifest) resolve_quant_tensor(base_name string) ?QuantTensorDesc {
	q := m.resolve_quant_tensor_meta(base_name) or { return none }
	if q.fmt == .nvfp4 {
		gs_loc := q.global_scale_loc or {
			eprintln('[loader] ERROR: missing weight_global_scale for NVFP4 tensor ${base_name}')
			return none
		}
		raw := m.read_tensor_bytes(gs_loc.meta.name) or {
			eprintln('[loader] ERROR: failed to read weight_global_scale ${gs_loc.meta.name}: ${err}')
			return none
		}
		if raw.len < 4 {
			eprintln('[loader] ERROR: truncated weight_global_scale ${gs_loc.meta.name}: ${raw.len}/4 bytes')
			return none
		}
		bits := binary.little_endian_u32(raw[..4])
		g_scale := *unsafe { &f32(&bits) }
		if math.is_nan(f64(g_scale)) || math.is_inf(f64(g_scale), 0) || g_scale <= f32(0.0) {
			eprintln('[loader] ERROR: invalid NVFP4 weight_global_scale=${g_scale} for ${base_name}')
			return none
		}
		return QuantTensorDesc{
			...q
			global_scale: g_scale
		}
	}
	return q
}

pub fn fitq_manifest_is_fitq(m &ModelManifest) bool {
	for s in m.shards {
		if s.path.to_lower().ends_with('.fitq') {
			return true
		}
	}
	return false
}

// fitq_open re-opens the FITQ container backing a manifest (full header,
// integrity, layout and source-file validation runs inside the core parser).
pub fn (m &ModelManifest) fitq_open() !fitq.FitqFile {
	if !fitq_manifest_is_fitq(m) {
		return error('manifest is not FITQ-backed')
	}
	if m.dir.len > 0 && os.is_dir(m.dir) {
		return fitq.fitq_open_folder(m.dir)!
	}
	for s in m.shards {
		if s.path.to_lower().ends_with('.fitq') {
			return fitq.fitq_open_file(s.path)!
		}
	}
	return error('manifest is not FITQ-backed')
}

// ManifestVisionSource adapts ModelManifest to the L0 contracts.VisionTensorSource
// port so multimodal consumes model tensors without importing loader.
pub struct ManifestVisionSource {
pub:
	manifest ModelManifest
}

pub fn new_manifest_vision_source(m ModelManifest) ManifestVisionSource {
	return ManifestVisionSource{
		manifest: m
	}
}

fn to_vision_tensor_meta(tm TensorMeta) contracts.VisionTensorMeta {
	return contracts.VisionTensorMeta{
		name:   tm.name
		dtype:  tm.dtype
		shape:  tm.shape.clone()
		offset: tm.offset
		length: tm.length
	}
}

fn to_vision_tensor_loc(loc TensorLoc) contracts.VisionTensorLoc {
	return contracts.VisionTensorLoc{
		shard_idx:   loc.shard_idx
		shard_path:  loc.shard_path
		data_offset: loc.data_offset
		meta:        to_vision_tensor_meta(loc.meta)
	}
}

fn from_vision_tensor_loc(loc contracts.VisionTensorLoc) TensorLoc {
	return TensorLoc{
		shard_idx:   loc.shard_idx
		shard_path:  loc.shard_path
		data_offset: loc.data_offset
		meta:        TensorMeta{
			name:   loc.meta.name
			dtype:  loc.meta.dtype
			shape:  loc.meta.shape.clone()
			offset: loc.meta.offset
			length: loc.meta.length
		}
	}
}

fn to_vision_quant_format(fmt QuantFormat) contracts.VisionQuantFormat {
	return match fmt {
		.fp16 { contracts.VisionQuantFormat.fp16 }
		.bf16 { contracts.VisionQuantFormat.bf16 }
		.fp32 { contracts.VisionQuantFormat.fp32 }
		.fp8_e4m3 { contracts.VisionQuantFormat.fp8_e4m3 }
		.exl3 { contracts.VisionQuantFormat.exl3 }
		.nvfp4 { contracts.VisionQuantFormat.nvfp4 }
		.int8_w32 { contracts.VisionQuantFormat.int8_w32 }
		.mxfp4 { contracts.VisionQuantFormat.mxfp4 }
	}
}

pub fn (s ManifestVisionSource) find_tensor(name string) ?contracts.VisionTensorLoc {
	loc := s.manifest.find_tensor(name) or { return none }
	return to_vision_tensor_loc(loc)
}

pub fn (s ManifestVisionSource) read_bytes(loc contracts.VisionTensorLoc) ![]u8 {
	return read_tensor_loc_bytes(from_vision_tensor_loc(loc))
}

pub fn (s ManifestVisionSource) is_fitq() bool {
	return fitq_manifest_is_fitq(&s.manifest)
}

pub fn (s ManifestVisionSource) shards_view() []contracts.VisionShardView {
	mut out := []contracts.VisionShardView{cap: s.manifest.shards.len}
	for sh in s.manifest.shards {
		mut tmap := map[string]contracts.VisionTensorMeta{}
		for k, tm in sh.tensors {
			tmap[k] = to_vision_tensor_meta(tm)
		}
		out << contracts.VisionShardView{
			path:        sh.path
			data_offset: sh.data_offset
			tensors:     tmap
		}
	}
	return out
}

pub fn (s ManifestVisionSource) resolve_quant_tensor(base_name string) ?contracts.VisionQuantTensorDesc {
	q := s.manifest.resolve_quant_tensor(base_name) or { return none }
	mut sc_opt := ?contracts.VisionTensorLoc(none)
	if sc := q.scales {
		sc_opt = to_vision_tensor_loc(sc)
	}
	mut suh_opt := ?contracts.VisionTensorLoc(none)
	if suh := q.suh {
		suh_opt = to_vision_tensor_loc(suh)
	}
	mut svh_opt := ?contracts.VisionTensorLoc(none)
	if svh := q.svh {
		svh_opt = to_vision_tensor_loc(svh)
	}
	mut gs_opt := ?contracts.VisionTensorLoc(none)
	if gs := q.global_scale_loc {
		gs_opt = to_vision_tensor_loc(gs)
	}
	return contracts.VisionQuantTensorDesc{
		base_name:        q.base_name
		fmt:              to_vision_quant_format(q.fmt)
		weight:           to_vision_tensor_loc(q.weight)
		scales:           sc_opt
		suh:              suh_opt
		svh:              svh_opt
		global_scale_loc: gs_opt
		global_scale:     q.global_scale
		bits_per_weight:  q.bits_per_weight
		codebook_id:      q.codebook_id
		block_scale_rows: q.block_scale_rows
		block_scale_cols: q.block_scale_cols
	}
}
