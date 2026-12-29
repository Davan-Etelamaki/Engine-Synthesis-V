module core

import encoding.binary
import math
import os
import x.json2

// SafetensorsTensorInfo stores parsed header metadata for one tensor inside a
// safetensors file.
pub struct SafetensorsTensorInfo {
pub:
	name   string
	dtype  string
	shape  []i64
	offset u64
	length u64
}

// SafetensorsHeader stores the parsed header, data section offset, and file size
// of a safetensors file. Shared within module diffusion to avoid circular imports.
pub struct SafetensorsHeader {
pub:
	path        string
	header_size u64
	data_offset u64
	file_size   u64
	tensors     map[string]SafetensorsTensorInfo
	metadata    map[string]string
}

// read_safetensors_header validates and parses the JSON header of a safetensors
// file without loading tensor payloads into memory.
pub fn read_safetensors_header(path string) !SafetensorsHeader {
	if path.len == 0 || !os.is_file(path) {
		return error('safetensors file not found: ${path}')
	}
	fsize := os.file_size(path)
	if fsize < 8 {
		return error('truncated safetensors header (<8 bytes): ${path}')
	}
	mut f := os.open(path)!
	defer {
		f.close()
	}
	mut hdr_len_buf := []u8{len: 8}
	n := f.read(mut hdr_len_buf)!
	if n < 8 {
		return error('truncated safetensors header length: ${path}')
	}
	hdr_len := binary.little_endian_u64(hdr_len_buf)
	if hdr_len == 0 || hdr_len > 128 * 1024 * 1024 || 8 + hdr_len > fsize {
		return error('invalid safetensors header length ${hdr_len} for size ${fsize}: ${path}')
	}
	mut json_buf := []u8{len: int(hdr_len)}
	read_n := f.read(mut json_buf)!
	if read_n < int(hdr_len) {
		return error('incomplete safetensors header json: ${path}')
	}
	raw := json2.decode[json2.Any](json_buf.bytestr())!
	if raw !is map[string]json2.Any {
		return error('safetensors header json is not an object: ${path}')
	}
	obj := raw.as_map()
	data_offset := 8 + hdr_len
	mut tensors := map[string]SafetensorsTensorInfo{}
	mut metadata := map[string]string{}
	for k, v in obj {
		if k == '__metadata__' {
			if v is map[string]json2.Any {
				for mk, mv in v.as_map() {
					metadata[mk] = mv.str()
				}
			}
			continue
		}
		if v !is map[string]json2.Any {
			return error('invalid tensor metadata entry for ${k}: ${path}')
		}
		tm := v.as_map()
		dtype := (tm['dtype'] or { return error('missing dtype for tensor ${k}: ${path}') }).str()
		shape_any := tm['shape'] or { return error('missing shape for tensor ${k}: ${path}') }
		if shape_any !is []json2.Any {
			return error('invalid shape for tensor ${k}: ${path}')
		}
		mut shape := []i64{}
		for s in shape_any.as_array() {
			dim := s.i64()
			if dim < 0 {
				return error('negative dimension ${dim} for tensor ${k}: ${path}')
			}
			shape << dim
		}
		offs_any := tm['data_offsets'] or {
			return error('missing data_offsets for tensor ${k}: ${path}')
		}
		if offs_any !is []json2.Any {
			return error('invalid data_offsets for tensor ${k}: ${path}')
		}
		offs := offs_any.as_array()
		if offs.len < 2 {
			return error('truncated data_offsets for tensor ${k}: ${path}')
		}
		start := offs[0].u64()
		end := offs[1].u64()
		if end < start || data_offset > fsize || end > fsize - data_offset {
			return error('tensor ${k} exceeds file size (start=${start}, end=${end}, data_offset=${data_offset}, fsize=${fsize}): ${path}')
		}
		span := end - start
		elem_bytes := header_dtype_byte_size(dtype)
		if elem_bytes > 0 {
			mut elem_count := u64(1)
			u64_max := ~u64(0)
			for d in shape {
				ud := u64(d)
				if ud > 0 && elem_count > u64_max / ud {
					return error('tensor ${k} shape overflows u64: ${path}')
				}
				elem_count *= ud
			}
			if elem_count > u64_max / elem_bytes {
				return error('tensor ${k} byte size overflows u64: ${path}')
			}
			expected_bytes := elem_count * elem_bytes
			if span != expected_bytes {
				return error('tensor ${k} byte size mismatch: header=${span} expected=${expected_bytes}: ${path}')
			}
		}
		tensors[k] = SafetensorsTensorInfo{
			name:   k
			dtype:  dtype
			shape:  shape
			offset: start
			length: span
		}
	}
	return SafetensorsHeader{
		path:        path
		header_size: hdr_len
		data_offset: data_offset
		file_size:   fsize
		tensors:     tensors
		metadata:    metadata
	}
}

fn header_dtype_byte_size(dtype string) u64 {
	return match dtype {
		'F32', 'I32', 'U32' { u64(4) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F64', 'I64', 'U64' { u64(8) }
		'F8_E4M3', 'F8_E5M2', 'FP8', 'U8', 'I8', 'BOOL' { u64(1) }
		else { u64(0) }
	}
}

fn dtype_byte_size(dtype string) !u64 {
	return match dtype {
		'F32', 'I32', 'U32' { u64(4) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F64', 'I64', 'U64' { u64(8) }
		'U8', 'I8', 'BOOL' { u64(1) }
		else { error('unsupported safetensors dtype: ${dtype}') }
	}
}

pub fn bf16_bits_to_f32(bits u16) f32 {
	return math.f32_from_bits(u32(bits) << 16)
}

pub fn f16_bits_to_f32(bits u16) f32 {
	sign := u32(bits >> 15) & 1
	exp := u32(bits >> 10) & 0x1f
	mant := u32(bits) & 0x3ff
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign << 31)
		}
		// Subnormal IEEE-754 binary16
		mut m := mant
		mut e := i32(-14)
		for (m & 0x400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x3ff
		return math.f32_from_bits((sign << 31) | (u32(e + 127) << 23) | (m << 13))
	}
	if exp == 0x1f {
		return math.f32_from_bits((sign << 31) | u32(0x7f800000) | (mant << 13))
	}
	return math.f32_from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
}

fn shape_elem_count(shape []i64) !u64 {
	if shape.len == 0 {
		return u64(1)
	}
	mut total := u64(1)
	for d in shape {
		if d < 0 {
			return error('negative tensor dimension ${d}')
		}
		total *= u64(d)
	}
	return total
}

// read_safetensors_tensor_f32 reads a single F32, F16, or BF16 tensor payload
// from a validated safetensors file and returns its values as []f32 along with shape.
pub fn read_safetensors_tensor_f32(hdr &SafetensorsHeader, tensor_name string) !([]f32, []i64) {
	info := hdr.tensors[tensor_name] or {
		return error('tensor ${tensor_name} not found in ${hdr.path}')
	}
	elem_bytes := dtype_byte_size(info.dtype)!
	elem_count := shape_elem_count(info.shape)!
	expected_bytes := elem_count * elem_bytes
	if info.length != expected_bytes {
		return error('tensor ${tensor_name} byte size mismatch: header=${info.length} expected=${expected_bytes}')
	}
	mut f := os.open(hdr.path)!
	defer {
		f.close()
	}
	f.seek(i64(hdr.data_offset + info.offset), .start)!
	mut raw := []u8{len: int(info.length)}
	if info.length > 0 {
		n := f.read(mut raw)!
		if u64(n) < info.length {
			return error('truncated payload for tensor ${tensor_name} in ${hdr.path}')
		}
	}
	mut out := []f32{len: int(elem_count)}
	match info.dtype {
		'F32' {
			for i := 0; i < int(elem_count); i++ {
				off := i * 4
				out[i] = math.f32_from_bits(binary.little_endian_u32(raw[off..off + 4]))
			}
		}
		'BF16' {
			for i := 0; i < int(elem_count); i++ {
				off := i * 2
				out[i] = bf16_bits_to_f32(binary.little_endian_u16(raw[off..off + 2]))
			}
		}
		'F16' {
			for i := 0; i < int(elem_count); i++ {
				off := i * 2
				out[i] = f16_bits_to_f32(binary.little_endian_u16(raw[off..off + 2]))
			}
		}
		else {
			return error('tensor ${tensor_name} dtype ${info.dtype} cannot convert to F32')
		}
	}
	return out, info.shape.clone()
}

// LoraFormat identifies the adapter serialization layout parsed from safetensors.
pub enum LoraFormat {
	kohya
	diffusers_peft
	lycoris_locon
	lycoris_loha
	lycoris_lokr
	lycoris_dora
}

// LoraPair describes one low-rank adapter tensor pair (plus optional CP-LoCon mid)
// and its scaling metadata.
pub struct LoraPair {
pub:
	target_key     string
	down_key       string
	mid_key        string
	up_key         string
	alpha_key      string
	dora_scale_key string
	format         LoraFormat
	rank           int
	in_dim         int
	out_dim        int
	alpha          f32
	scale          f32
}

// RuntimeLoraLayer holds host-side FP32 adapter matrices for CPU oracle execution.
pub struct RuntimeLoraLayer {
pub:
	a_weights []f32
	b_weights []f32
	rank      int
	in_dim    int
	out_dim   int
	scale     f32
}

// ParsedLora stores parsed LoRA adapter metadata and layer pairs without loading weights.
pub struct ParsedLora {
pub:
	name      string
	path      string
	arch_hint string
	format    LoraFormat
	pairs     []LoraPair
	metadata  map[string]string
}

fn detect_arch_hint(hdr &SafetensorsHeader) string {
	for k in ['ss_base_model_version', 'modelspec.architecture', 'base_model', 'arch'] {
		if v := hdr.metadata[k] {
			if v.len > 0 {
				return v
			}
		}
	}
	for k, _ in hdr.tensors {
		lk := k.to_lower()
		if lk.contains('double_blocks') || lk.contains('single_blocks') {
			return 'flux'
		}
		if lk.contains('transformer_blocks') && lk.contains('img_mod') {
			return 'qwen_image'
		}
		if lk.contains('lora_te2_') {
			return 'sdxl'
		}
	}
	return 'unknown'
}

fn read_scalar_alpha(hdr &SafetensorsHeader, alpha_key string, fallback f32) f32 {
	if alpha_key.len == 0 {
		return fallback
	}
	vals, _ := read_safetensors_tensor_f32(hdr, alpha_key) or { return fallback }
	if vals.len == 0 || !is_finite_f32(vals[0]) {
		return fallback
	}
	return vals[0]
}

fn infer_lora_dims(down_shape []i64, up_shape []i64) (int, int, int) {
	// Standard linear LoRA: down/A is [rank, in_dim], up/B is [out_dim, rank]
	if down_shape.len >= 2 && up_shape.len >= 2 {
		rank := int(down_shape[0])
		in_dim := int(down_shape[1])
		out_dim := int(up_shape[0])
		return rank, in_dim, out_dim
	}
	return 0, 0, 0
}

fn find_companion_key(tensors map[string]SafetensorsTensorInfo, base string, suffixes []string) string {
	for suf in suffixes {
		cand := base + suf
		if cand in tensors {
			return cand
		}
	}
	return ''
}

// parse_lora_safetensors parses the header of a Kohya, Diffusers/PEFT, or LyCORIS
// (LoCon, LoKr, DoRA) LoRA safetensors checkpoint.
pub fn parse_lora_safetensors(path string, name string) !ParsedLora {
	hdr := read_safetensors_header(path)!
	mut keys := hdr.tensors.keys()
	keys.sort()

	mut pairs := []LoraPair{}
	mut saw_dora := false
	mut saw_loha := false
	mut saw_lokr := false
	mut saw_locon := false
	mut saw_peft := false
	mut saw_kohya := false

	net_mod := (hdr.metadata['ss_network_module'] or { '' }).to_lower()
	meta_locon := net_mod.contains('locon') || net_mod.contains('lycoris')

	for k in keys {
		mut base := ''
		mut down_key := ''
		mut mid_key := ''
		mut up_key := ''
		mut alpha_key := ''
		mut dora_key := ''
		mut fmt := LoraFormat.kohya

		if k.ends_with('.lora_down.weight') {
			base = k[..k.len - '.lora_down.weight'.len]
			down_key = k
			mid_key = find_companion_key(hdr.tensors, base, ['.lora_mid.weight'])
			up_key = find_companion_key(hdr.tensors, base, ['.lora_up.weight'])
			alpha_key = find_companion_key(hdr.tensors, base, ['.alpha'])
			dora_key = find_companion_key(hdr.tensors, base, ['.dora_scale'])
			saw_kohya = true
		} else if k.ends_with('.lora_mid.weight') {
			base = k[..k.len - '.lora_mid.weight'.len]
			if find_companion_key(hdr.tensors, base, ['.lora_down.weight']).len == 0
				|| find_companion_key(hdr.tensors, base, ['.lora_up.weight']).len == 0 {
				return error('incomplete CP-LoCon set for ${base} (missing lora_down.weight/lora_up.weight): ${path}')
			}
			continue
		} else if k.ends_with('.lora_A.weight') {
			base = k[..k.len - '.lora_A.weight'.len]
			down_key = k
			up_key = find_companion_key(hdr.tensors, base, ['.lora_B.weight'])
			alpha_key = find_companion_key(hdr.tensors, base, ['.alpha'])
			dora_key = find_companion_key(hdr.tensors, base, ['.dora_scale'])
			fmt = .diffusers_peft
			saw_peft = true
		} else if k.ends_with('.lora_A.default.weight') {
			base = k[..k.len - '.lora_A.default.weight'.len]
			down_key = k
			up_key = find_companion_key(hdr.tensors, base, ['.lora_B.default.weight'])
			alpha_key = find_companion_key(hdr.tensors, base, ['.alpha'])
			dora_key = find_companion_key(hdr.tensors, base, ['.dora_scale'])
			fmt = .diffusers_peft
			saw_peft = true
		} else if k.ends_with('.hada_w1_a') {
			base = k[..k.len - '.hada_w1_a'.len]
			down_key = k
			up_key = find_companion_key(hdr.tensors, base, ['.hada_w1_b'])
			alpha_key = find_companion_key(hdr.tensors, base, ['.alpha'])
			dora_key = find_companion_key(hdr.tensors, base, ['.dora_scale'])
			fmt = .lycoris_loha
			saw_loha = true
		} else if k.ends_with('.lokr_w1') {
			base = k[..k.len - '.lokr_w1'.len]
			down_key = k
			up_key = find_companion_key(hdr.tensors, base, ['.lokr_w2', '.lokr_w2_a'])
			alpha_key = find_companion_key(hdr.tensors, base, ['.alpha'])
			dora_key = find_companion_key(hdr.tensors, base, ['.dora_scale'])
			fmt = .lycoris_lokr
			saw_lokr = true
		} else if k.ends_with('.lokr_w1_a') {
			base = k[..k.len - '.lokr_w1_a'.len]
			down_key = k
			up_key = find_companion_key(hdr.tensors, base, ['.lokr_w1_b'])
			alpha_key = find_companion_key(hdr.tensors, base, ['.alpha'])
			dora_key = find_companion_key(hdr.tensors, base, ['.dora_scale'])
			fmt = .lycoris_lokr
			saw_lokr = true
		} else {
			continue
		}

		if up_key.len == 0 {
			return error('incomplete LoRA pair for ${k} (missing matching up/B tensor): ${path}')
		}
		down_info := hdr.tensors[down_key] or { continue }
		up_info := hdr.tensors[up_key] or { continue }
		mut rank := 0
		mut in_dim := 0
		mut out_dim := 0
		mut is_full_lokr := false
		if fmt == .lycoris_loha {
			w2a_key := find_companion_key(hdr.tensors, base, ['.hada_w2_a'])
			w2b_key := find_companion_key(hdr.tensors, base, ['.hada_w2_b'])
			if w2a_key.len == 0 || w2b_key.len == 0 {
				return error('incomplete LoHa set for ${base} (missing hada_w2_a/hada_w2_b): ${path}')
			}
			w2a_info := hdr.tensors[w2a_key] or { continue }
			w2b_info := hdr.tensors[w2b_key] or { continue }
			if down_info.shape.len < 2 || up_info.shape.len < 2 || w2a_info.shape.len < 2
				|| w2b_info.shape.len < 2 || down_info.shape[1] != up_info.shape[0]
				|| w2a_info.shape[1] != w2b_info.shape[0] || down_info.shape[0] != w2a_info.shape[0]
				|| up_info.shape[1] != w2b_info.shape[1] {
				return error('invalid LoHa factor shapes for ${base}: ${path}')
			}
			out_dim = int(down_info.shape[0])
			rank = int(down_info.shape[1])
			in_dim = int(up_info.shape[1])
		} else if fmt == .lycoris_lokr {
			if down_key.ends_with('.lokr_w1') && up_key.ends_with('.lokr_w2') {
				if down_info.shape.len < 2 || up_info.shape.len < 2 {
					return error('invalid LoKr tensor shapes for ${base}: ${path}')
				}
				out_dim = int(down_info.shape[0] * up_info.shape[0])
				in_dim = int(down_info.shape[1] * up_info.shape[1])
				rank = 0
				is_full_lokr = true
			} else if down_key.ends_with('.lokr_w1') && up_key.ends_with('.lokr_w2_a') {
				w2b_key := find_companion_key(hdr.tensors, base, ['.lokr_w2_b'])
				if w2b_key.len == 0 {
					return error('incomplete LoKr factorized set for ${base} (missing lokr_w2_b): ${path}')
				}
				w2b_info := hdr.tensors[w2b_key] or { continue }
				if down_info.shape.len < 2 || up_info.shape.len < 2 || w2b_info.shape.len < 2
					|| up_info.shape[1] != w2b_info.shape[0] {
					return error('invalid LoKr factorized shapes for ${base}: ${path}')
				}
				out_dim = int(down_info.shape[0] * up_info.shape[0])
				in_dim = int(down_info.shape[1] * w2b_info.shape[1])
				rank = int(up_info.shape[1])
			} else {
				// down_key is .lokr_w1_a, up_key is .lokr_w1_b
				if down_info.shape.len < 2 || up_info.shape.len < 2
					|| down_info.shape[1] != up_info.shape[0] {
					return error('invalid LoKr w1 factor shapes for ${base}: ${path}')
				}
				m1 := down_info.shape[0]
				n1 := up_info.shape[1]
				rank = int(down_info.shape[1])
				w2_key := find_companion_key(hdr.tensors, base, ['.lokr_w2'])
				if w2_key.len > 0 {
					w2_info := hdr.tensors[w2_key] or { continue }
					if w2_info.shape.len < 2 {
						return error('invalid LoKr w2 shape for ${base}: ${path}')
					}
					out_dim = int(m1 * w2_info.shape[0])
					in_dim = int(n1 * w2_info.shape[1])
				} else {
					w2a_key := find_companion_key(hdr.tensors, base, ['.lokr_w2_a'])
					w2b_key := find_companion_key(hdr.tensors, base, ['.lokr_w2_b'])
					if w2a_key.len == 0 || w2b_key.len == 0 {
						return error('incomplete LoKr factorized set for ${base} (missing lokr_w2 or w2_a/w2_b): ${path}')
					}
					w2a_info := hdr.tensors[w2a_key] or { continue }
					w2b_info := hdr.tensors[w2b_key] or { continue }
					if w2a_info.shape.len < 2 || w2b_info.shape.len < 2
						|| w2a_info.shape[1] != w2b_info.shape[0] {
						return error('invalid LoKr w2 factor shapes for ${base}: ${path}')
					}
					out_dim = int(m1 * w2a_info.shape[0])
					in_dim = int(n1 * w2b_info.shape[1])
				}
			}
		} else {
			if mid_key.len > 0 {
				mid_info := hdr.tensors[mid_key] or { continue }
				if down_info.shape.len != 4 || mid_info.shape.len != 4 || up_info.shape.len != 4
					|| mid_info.shape[0] != up_info.shape[1]
					|| mid_info.shape[1] != down_info.shape[0] || mid_info.shape[2] <= 0
					|| mid_info.shape[3] <= 0 {
					return error('invalid CP-LoCon tensor shapes for ${base}: ${path}')
				}
			}
			rank, in_dim, out_dim = infer_lora_dims(down_info.shape, up_info.shape)
		}

		if dora_key.len > 0 {
			fmt = .lycoris_dora
			saw_dora = true
		} else if fmt == .kohya && (down_info.shape.len == 4 || meta_locon || mid_key.len > 0) {
			fmt = .lycoris_locon
			saw_locon = true
		}

		default_alpha := if is_full_lokr || rank <= 0 { f32(1.0) } else { f32(rank) }
		alpha := read_scalar_alpha(&hdr, alpha_key, default_alpha)
		scale := if is_full_lokr || rank <= 0 { f32(1.0) } else { alpha / f32(rank) }

		pairs << LoraPair{
			target_key:     base
			down_key:       down_key
			mid_key:        mid_key
			up_key:         up_key
			alpha_key:      alpha_key
			dora_scale_key: dora_key
			format:         fmt
			rank:           rank
			in_dim:         in_dim
			out_dim:        out_dim
			alpha:          alpha
			scale:          scale
		}
	}

	if pairs.len == 0 {
		return error('no valid LoRA tensor pairs found in ${path}')
	}

	overall_fmt := if saw_dora {
		LoraFormat.lycoris_dora
	} else if saw_loha {
		LoraFormat.lycoris_loha
	} else if saw_lokr {
		LoraFormat.lycoris_lokr
	} else if saw_locon {
		LoraFormat.lycoris_locon
	} else if saw_peft && !saw_kohya {
		LoraFormat.diffusers_peft
	} else {
		LoraFormat.kohya
	}

	final_name := if name.len > 0 {
		name
	} else {
		os.file_name(path).all_before_last('.safetensors')
	}
	return ParsedLora{
		name:      final_name
		path:      path
		arch_hint: detect_arch_hint(&hdr)
		format:    overall_fmt
		pairs:     pairs
		metadata:  hdr.metadata.clone()
	}
}

// remap_lora_key strips common trainer prefixes and normalizes block separators
// to canonical module paths for the requested diffusion architecture.
pub fn remap_lora_key(raw_key string, arch DiffusionArch) string {
	mut k := raw_key.trim_space()
	prefixes := [
		'base_model.model.',
		'diffusion_model.',
		'transformer.',
		'unet.',
		'lora_unet_',
		'lora_model.',
		'lora_te1_',
		'lora_te2_',
		'lora_te_',
		'model.',
	]
	mut changed := true
	for changed {
		changed = false
		for p in prefixes {
			if k.starts_with(p) {
				k = k[p.len..]
				changed = true
			}
		}
	}
	// Convert Kohya underscore-delimited paths into dot-delimited canonical paths.
	k = k.replace('single_transformer_blocks_', 'single_transformer_blocks.')
	k = k.replace('transformer_blocks_', 'transformer_blocks.')
	k = k.replace('double_blocks_', 'double_blocks.')
	k = k.replace('single_blocks_', 'single_blocks.')
	k = k.replace('joint_blocks_', 'joint_blocks.')
	k = k.replace('input_blocks_', 'input_blocks.')
	k = k.replace('middle_block_', 'middle_block.')
	k = k.replace('output_blocks_', 'output_blocks.')
	k = k.replace('down_blocks_', 'down_blocks.')
	k = k.replace('up_blocks_', 'up_blocks.')
	k = k.replace('mid_block_', 'mid_block.')
	k = k.replace('attentions_', 'attentions.')
	k = k.replace('resnets_', 'resnets.')
	k = k.replace('img_attn_', 'img_attn.')
	k = k.replace('txt_attn_', 'txt_attn.')
	k = k.replace('img_mlp_', 'img_mlp.')
	k = k.replace('txt_mlp_', 'txt_mlp.')
	k = k.replace('img_mod_', 'img_mod.')
	k = k.replace('txt_mod_', 'txt_mod.')
	k = k.replace('attn1_', 'attn1.')
	k = k.replace('attn2_', 'attn2.')
	k = k.replace('attn_', 'attn.')
	k = k.replace('ff_net_', 'ff.net.')
	k = k.replace('proj_in', 'proj_in')
	k = k.replace('proj_out', 'proj_out')
	// Normalize dot-digit-underscore block indices (e.g. blocks.0_attn -> blocks.0.attn).
	mut buf := []u8{cap: k.len}
	for i := 0; i < k.len; i++ {
		if k[i] == `_` && i > 0 && i + 1 < k.len && k[i - 1] >= `0` && k[i - 1] <= `9`
			&& k[i + 1] >= `a` && k[i + 1] <= `z` {
			buf << `.`
		} else {
			buf << k[i]
		}
	}
	k = buf.bytestr()

	match arch {
		.qwen_image_21, .qwen_image_v1 {
			if k.starts_with('blocks.') {
				k = 'transformer_' + k
			} else if k.contains('.blocks.') {
				k = k.replace('.blocks.', '.transformer_blocks.')
			}
			k = k.replace('.attn.to_add_out.0', '.attn.to_add_out')
			k = k.replace('.txt_mlp.net.0.proj', '.txt_mlp.gate_layer')
			k = k.replace('.txt_mlp.net.2', '.txt_mlp.out')
			k = k.replace('.img_mlp.net.0.proj', '.img_mlp.gate_layer')
			k = k.replace('.img_mlp.net.2', '.img_mlp.out')
		}
		.flux1, .flux2 {
			k = k.replace('single_transformer_blocks.', 'single_blocks.')
			k = k.replace('transformer_blocks.', 'double_blocks.')
		}
		.flux3_klein {
			if k.starts_with('transformer_blocks.') {
				k = 'double_blocks.' + k['transformer_blocks.'.len..]
			} else {
				k = k.replace('.transformer_blocks.', '.double_blocks.')
			}
		}
		.sd35 {
			k = k.replace('transformer_blocks.', 'joint_blocks.')
		}
		.sdxl, .sd15 {
			// Normalize Kohya/Diffusers SD1.5/SDXL UNet keys to canonical gpu_unet_sd paths.
			k = k.replace('.to_out_0', '.to_out')
			k = k.replace('.to_out.0', '.to_out')
			k = k.replace('.ff.net.0.proj', '.ff.net.0')
			k = k.replace('.ff_net_0_proj', '.ff.net.0')
		}
	}
	return k
}

fn parse_finite_weight(raw string) ?f32 {
	s := raw.trim_space()
	if s.len == 0 {
		return none
	}
	ls := s.to_lower()
	if ls == 'nan' || ls == 'inf' || ls == '-inf' || ls == '+inf' || ls == 'infinity'
		|| ls == '-infinity' || ls == '+infinity' {
		return none
	}
	mut saw_digit := false
	mut saw_dot := false
	mut saw_exp := false
	for i := 0; i < s.len; i++ {
		c := s[i]
		if c >= `0` && c <= `9` {
			saw_digit = true
		} else if c == `.` && !saw_dot && !saw_exp {
			saw_dot = true
		} else if (c == `e` || c == `E`) && saw_digit && !saw_exp {
			saw_exp = true
			saw_digit = false
		} else if (c == `-` || c == `+`) && (i == 0 || s[i - 1] == `e` || s[i - 1] == `E`) {
			continue
		} else {
			return none
		}
	}
	if !saw_digit {
		return none
	}
	val := s.f32()
	if !is_finite_f32(val) {
		return none
	}
	return val
}

// extract_prompt_loras strips inline <lora:name:weight> and <lora:name:unet_w:te_w>
// tags from prompt, returning the cleaned prompt and parsed LoraUnit list.
pub fn extract_prompt_loras(prompt string) (string, []LoraUnit) {
	mut out_buf := []u8{cap: prompt.len}
	mut units := []LoraUnit{}
	mut i := 0
	for i < prompt.len {
		if prompt[i] == `<` && i + 6 < prompt.len && prompt[i + 1..i + 6].to_lower() == 'lora:' {
			close_idx := prompt.index_after('>', i) or { -1 }
			if close_idx > i {
				inner := prompt[i + 6..close_idx]
				parts := inner.split(':')
				if parts.len == 2 || parts.len == 3 {
					name := parts[0].trim_space()
					if name.len > 0 {
						w_opt := parse_finite_weight(parts[1])
						if w := w_opt {
							mut te_w := w
							mut valid := true
							if parts.len == 3 {
								tw_opt := parse_finite_weight(parts[2])
								if tw := tw_opt {
									te_w = tw
								} else {
									valid = false
								}
							}
							if valid {
								units << LoraUnit{
									name:        name
									weight:      w
									text_weight: te_w
									start_step:  0.0
									end_step:    1.0
								}
							}
						}
					}
				}
				i = close_idx + 1
				continue
			}
		}
		out_buf << prompt[i]
		i++
	}
	// Collapse repeated spaces introduced by removed tags while keeping text intact.
	raw_clean := out_buf.bytestr().trim_space()
	mut collapsed := []u8{cap: raw_clean.len}
	mut prev_space := false
	for ch in raw_clean {
		is_sp := ch == ` ` || ch == `\t`
		if is_sp {
			if !prev_space {
				collapsed << ` `
			}
			prev_space = true
		} else {
			collapsed << ch
			prev_space = false
		}
	}
	return collapsed.bytestr(), units
}

// active_loras_for_step returns the subset of LoRA units active at step_frac
// with non-zero finite weight.
pub fn active_loras_for_step(units []LoraUnit, step_frac f32) []LoraUnit {
	if !is_finite_f32(step_frac) {
		return []LoraUnit{}
	}
	mut active := []LoraUnit{}
	for u in units {
		if !is_finite_f32(u.weight) || u.weight == 0.0 {
			continue
		}
		if step_frac >= u.start_step && step_frac <= u.end_step {
			active << u
		}
	}
	return active
}

// merge_lora_units merges explicit request LoRAs with prompt-extracted LoRAs.
// Explicit entries take precedence when names match.
pub fn merge_lora_units(explicit_units []LoraUnit, prompt_units []LoraUnit) []LoraUnit {
	mut merged := []LoraUnit{cap: explicit_units.len + prompt_units.len}
	mut seen := map[string]bool{}
	for u in explicit_units {
		key := u.name.trim_space()
		if key.len == 0 {
			continue
		}
		seen[key] = true
		merged << u
	}
	for u in prompt_units {
		key := u.name.trim_space()
		if key.len == 0 || key in seen {
			continue
		}
		seen[key] = true
		merged << u
	}
	return merged
}

// load_lora_weights_f32_pair reads the down (A) and up (B) adapter tensors from
// path, converting F32/F16/BF16 payloads to FP32 and asserting all values are finite.
pub fn load_lora_weights_f32_pair(path string, pair &LoraPair) !([]f32, []f32) {
	hdr := read_safetensors_header(path)!
	a_vals, _ := read_safetensors_tensor_f32(&hdr, pair.down_key)!
	b_vals, _ := read_safetensors_tensor_f32(&hdr, pair.up_key)!
	for v in a_vals {
		if !is_finite_f32(v) {
			return error('non-finite value in LoRA down tensor ${pair.down_key}: ${path}')
		}
	}
	for v in b_vals {
		if !is_finite_f32(v) {
			return error('non-finite value in LoRA up tensor ${pair.up_key}: ${path}')
		}
	}
	return a_vals, b_vals
}

// apply_lora_stack_cpu_f32 is the CPU reference oracle matching
// cuda.diff_lora_apply_bf16: out += scale * ((x @ A^T) @ B^T).
// x: [rows, in_dim], out: [rows, out_dim], A: [rank, in_dim], B: [out_dim, rank].
pub fn apply_lora_stack_cpu_f32(x []f32, mut out []f32, rows int, in_dim int, out_dim int, stack []RuntimeLoraLayer) ! {
	if rows < 0 || in_dim < 0 || out_dim < 0 {
		return error('negative dimensions in apply_lora_stack_cpu_f32')
	}
	if x.len != rows * in_dim {
		return error('x length mismatch: got ${x.len}, expected ${rows * in_dim}')
	}
	if out.len != rows * out_dim {
		return error('out length mismatch: got ${out.len}, expected ${rows * out_dim}')
	}
	if rows == 0 || in_dim == 0 || out_dim == 0 || stack.len == 0 {
		return
	}
	mut has_nonzero := false
	for layer in stack {
		if !is_finite_f32(layer.scale) {
			return error('non-finite LoRA scale in stack')
		}
		if layer.in_dim != in_dim || layer.out_dim != out_dim {
			return error('LoRA layer dim mismatch: got (${layer.in_dim}, ${layer.out_dim}), expected (${in_dim}, ${out_dim})')
		}
		if layer.rank <= 0 {
			return error('invalid LoRA rank ${layer.rank}')
		}
		if layer.a_weights.len != layer.rank * in_dim {
			return error('LoRA A length mismatch: got ${layer.a_weights.len}, expected ${layer.rank * in_dim}')
		}
		if layer.b_weights.len != out_dim * layer.rank {
			return error('LoRA B length mismatch: got ${layer.b_weights.len}, expected ${out_dim * layer.rank}')
		}
		if layer.scale != 0.0 {
			has_nonzero = true
		}
	}
	if !has_nonzero {
		return
	}
	// Linear LoRA is algebraically a 1x1 LoCon over NCHW [in_dim, rows, 1].
	mut x_nchw := []f32{len: in_dim * rows}
	for r := 0; r < rows; r++ {
		x_off := r * in_dim
		for j := 0; j < in_dim; j++ {
			x_nchw[j * rows + r] = x[x_off + j]
		}
	}
	for layer in stack {
		if layer.scale == 0.0 {
			continue
		}
		delta_nchw, _, _ := apply_locon_f32(x_nchw, rows, 1, layer.a_weights, layer.b_weights,
			in_dim, out_dim, layer.rank, 1, 1, 1, 0, layer.scale)!
		for r := 0; r < rows; r++ {
			o_off := r * out_dim
			for o := 0; o < out_dim; o++ {
				out[o_off + o] += delta_nchw[o * rows + r]
			}
		}
	}
}

pub fn lora_assert_all_finite(vals []f32, label string) ! {
	for i, v in vals {
		if !is_finite_f32(v) {
			return error('${label}: non-finite value at index ${i}')
		}
	}
}

fn lora_matmul_f64(a []f32, b []f32, m int, k_dim int, n int) []f64 {
	mut out := []f64{len: m * n}
	for r := 0; r < m; r++ {
		for c := 0; c < n; c++ {
			mut acc := 0.0
			for k := 0; k < k_dim; k++ {
				acc += f64(a[r * k_dim + k]) * f64(b[k * n + c])
			}
			out[r * n + c] = acc
		}
	}
	return out
}

// apply_loha_delta_f32 computes the exact LyCORIS LoHa Hadamard weight delta
// (FP64 accumulation): delta = scale * ((W1a @ W1b) ⊙ (W2a @ W2b)).
// W1a: [out_dim, r1], W1b: [r1, in_dim], W2a: [out_dim, r2], W2b: [r2, in_dim].
pub fn apply_loha_delta_f32(w1_a []f32, w1_b []f32, w2_a []f32, w2_b []f32, out_dim int, in_dim int, r1 int, r2 int, scale f32) ![]f32 {
	if out_dim <= 0 || in_dim <= 0 || r1 <= 0 || r2 <= 0 || !is_finite_f32(scale) {
		return error('apply_loha_delta_f32: invalid dims or scale')
	}
	if w1_a.len != out_dim * r1 || w1_b.len != r1 * in_dim
		|| w2_a.len != out_dim * r2 || w2_b.len != r2 * in_dim {
		return error('apply_loha_delta_f32: tensor shape mismatch')
	}
	lora_assert_all_finite(w1_a, 'loha.w1_a')!
	lora_assert_all_finite(w1_b, 'loha.w1_b')!
	lora_assert_all_finite(w2_a, 'loha.w2_a')!
	lora_assert_all_finite(w2_b, 'loha.w2_b')!
	p1 := lora_matmul_f64(w1_a, w1_b, out_dim, r1, in_dim)
	p2 := lora_matmul_f64(w2_a, w2_b, out_dim, r2, in_dim)
	sc := f64(scale)
	mut delta := []f32{len: out_dim * in_dim}
	for i := 0; i < delta.len; i++ {
		val := f32(sc * p1[i] * p2[i])
		if !is_finite_f32(val) {
			return error('apply_loha_delta_f32: non-finite output at ${i}')
		}
		delta[i] = val
	}
	return delta
}

// apply_lokr_delta_f32 computes the exact LyCORIS LoKr Kronecker product delta
// (FP64 accumulation): delta = scale * (W1 ⊗ W2) with shape [m1*m2, n1*n2].
pub fn apply_lokr_delta_f32(w1 []f32, m1 int, n1 int, w2 []f32, m2 int, n2 int, scale f32) ![]f32 {
	if m1 <= 0 || n1 <= 0 || m2 <= 0 || n2 <= 0 || !is_finite_f32(scale) {
		return error('apply_lokr_delta_f32: invalid dims or scale')
	}
	if w1.len != m1 * n1 || w2.len != m2 * n2 {
		return error('apply_lokr_delta_f32: tensor shape mismatch')
	}
	lora_assert_all_finite(w1, 'lokr.w1')!
	lora_assert_all_finite(w2, 'lokr.w2')!
	out_cols := n1 * n2
	sc := f64(scale)
	mut delta := []f32{len: (m1 * m2) * out_cols}
	for i1 := 0; i1 < m1; i1++ {
		for j1 := 0; j1 < n1; j1++ {
			a := f64(w1[i1 * n1 + j1]) * sc
			for i2 := 0; i2 < m2; i2++ {
				row := i1 * m2 + i2
				for j2 := 0; j2 < n2; j2++ {
					col := j1 * n2 + j2
					val := f32(a * f64(w2[i2 * n2 + j2]))
					if !is_finite_f32(val) {
						return error('apply_lokr_delta_f32: non-finite output at (${row},${col})')
					}
					delta[row * out_cols + col] = val
				}
			}
		}
	}
	return delta
}

// apply_lokr_factorized_delta_f32 computes scale * ((W1a @ W1b) ⊗ (W2a @ W2b))
// for factorized LoKr checkpoints (FP64 accumulation).
pub fn apply_lokr_factorized_delta_f32(w1_a []f32, w1_b []f32, w2_a []f32, w2_b []f32, m1 int, n1 int, r1 int, m2 int, n2 int, r2 int, scale f32) ![]f32 {
	if m1 <= 0 || n1 <= 0 || r1 <= 0 || m2 <= 0 || n2 <= 0 || r2 <= 0 || !is_finite_f32(scale) {
		return error('apply_lokr_factorized_delta_f32: invalid dims or scale')
	}
	if w1_a.len != m1 * r1 || w1_b.len != r1 * n1
		|| w2_a.len != m2 * r2 || w2_b.len != r2 * n2 {
		return error('apply_lokr_factorized_delta_f32: tensor shape mismatch')
	}
	lora_assert_all_finite(w1_a, 'lokr.w1_a')!
	lora_assert_all_finite(w1_b, 'lokr.w1_b')!
	lora_assert_all_finite(w2_a, 'lokr.w2_a')!
	lora_assert_all_finite(w2_b, 'lokr.w2_b')!
	w1_64 := lora_matmul_f64(w1_a, w1_b, m1, r1, n1)
	w2_64 := lora_matmul_f64(w2_a, w2_b, m2, r2, n2)
	mut w1_f32 := []f32{len: w1_64.len}
	mut w2_f32 := []f32{len: w2_64.len}
	for i, v in w1_64 {
		w1_f32[i] = f32(v)
	}
	for i, v in w2_64 {
		w2_f32[i] = f32(v)
	}
	return apply_lokr_delta_f32(w1_f32, m1, n1, w2_f32, m2, n2, scale)
}

// apply_locon_f32 computes the exact LyCORIS LoCon 2D convolution delta
// (NCHW, FP64 accumulation): out = scale * conv1x1(convKxK(x, down_w), up_w).
// down_w: [rank, in_ch, kh, kw], up_w: [out_ch, rank, 1, 1].
pub fn apply_locon_f32(x []f32, h_in int, w_in int, down_w []f32, up_w []f32, in_ch int, out_ch int, rank int, kh int, kw int, stride int, pad int, scale f32) !([]f32, int, int) {
	if h_in <= 0 || w_in <= 0 || in_ch <= 0 || out_ch <= 0 || rank <= 0
		|| kh <= 0 || kw <= 0 || stride <= 0 || pad < 0 || !is_finite_f32(scale) {
		return error('apply_locon_f32: invalid dims or scale')
	}
	if x.len != in_ch * h_in * w_in || down_w.len != rank * in_ch * kh * kw
		|| up_w.len != out_ch * rank {
		return error('apply_locon_f32: tensor shape mismatch')
	}
	lora_assert_all_finite(x, 'locon.x')!
	lora_assert_all_finite(down_w, 'locon.down')!
	lora_assert_all_finite(up_w, 'locon.up')!
	h_out := (h_in + 2 * pad - kh) / stride + 1
	w_out := (w_in + 2 * pad - kw) / stride + 1
	if h_out <= 0 || w_out <= 0 {
		return error('apply_locon_f32: invalid output spatial dims ${h_out}x${w_out}')
	}
	hw_out := h_out * w_out
	mut mid := []f64{len: rank * hw_out}
	for r := 0; r < rank; r++ {
		for oy := 0; oy < h_out; oy++ {
			for ox := 0; ox < w_out; ox++ {
				mut acc := 0.0
				for ic := 0; ic < in_ch; ic++ {
					wb := (r * in_ch + ic) * kh * kw
					xb := ic * h_in * w_in
					for ky := 0; ky < kh; ky++ {
						iy := oy * stride - pad + ky
						if iy < 0 || iy >= h_in {
							continue
						}
						for kx := 0; kx < kw; kx++ {
							ix := ox * stride - pad + kx
							if ix < 0 || ix >= w_in {
								continue
							}
							acc += f64(x[xb + iy * w_in + ix]) * f64(down_w[wb + ky * kw + kx])
						}
					}
				}
				mid[r * hw_out + oy * w_out + ox] = acc
			}
		}
	}
	sc := f64(scale)
	mut out := []f32{len: out_ch * hw_out}
	for oc := 0; oc < out_ch; oc++ {
		ub := oc * rank
		for p := 0; p < hw_out; p++ {
			mut acc := 0.0
			for r := 0; r < rank; r++ {
				acc += f64(up_w[ub + r]) * mid[r * hw_out + p]
			}
			val := f32(sc * acc)
			if !is_finite_f32(val) {
				return error('apply_locon_f32: non-finite output at oc=${oc} p=${p}')
			}
			out[oc * hw_out + p] = val
		}
	}
	return out, h_out, w_out
}

// apply_dora_linear_f32 computes exact DoRA magnitude-direction decomposition
// (FP64 accumulation): W'[o, i] = m[o] * (W[o, i] + dW[o, i]) / sqrt(||W[o] + dW[o]||_2^2 + eps).
pub fn apply_dora_linear_f32(base_w []f32, delta_w []f32, dora_scale []f32, out_dim int, in_dim int, eps f32) ![]f32 {
	if out_dim <= 0 || in_dim <= 0 || !is_finite_f32(eps) || eps <= 0.0 {
		return error('apply_dora_linear_f32: invalid dims or eps')
	}
	if base_w.len != out_dim * in_dim || delta_w.len != out_dim * in_dim
		|| dora_scale.len != out_dim {
		return error('apply_dora_linear_f32: tensor shape mismatch')
	}
	lora_assert_all_finite(base_w, 'dora.base_w')!
	lora_assert_all_finite(delta_w, 'dora.delta_w')!
	lora_assert_all_finite(dora_scale, 'dora.scale')!
	eps64 := f64(eps)
	mut out := []f32{len: out_dim * in_dim}
	for o := 0; o < out_dim; o++ {
		off := o * in_dim
		mut norm_sq := 0.0
		for i := 0; i < in_dim; i++ {
			v := f64(base_w[off + i]) + f64(delta_w[off + i])
			norm_sq += v * v
		}
		denom := math.sqrt(norm_sq + eps64)
		factor := f64(dora_scale[o]) / denom
		for i := 0; i < in_dim; i++ {
			val := f32((f64(base_w[off + i]) + f64(delta_w[off + i])) * factor)
			if !is_finite_f32(val) {
				return error('apply_dora_linear_f32: non-finite output at (${o},${i})')
			}
			out[off + i] = val
		}
	}
	return out
}

fn lora_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn lora_matmul_to_f32(a []f32, b []f32, m int, k_dim int, n int) []f32 {
	prod := lora_matmul_f64(a, b, m, k_dim, n)
	mut out := []f32{len: prod.len}
	for i, v in prod {
		out[i] = f32(v)
	}
	return out
}

fn compute_cp_locon_delta_f32(hdr &SafetensorsHeader, pair &LoraPair, eff_scale f32) ![]f32 {
	down_w, d_shape := read_safetensors_tensor_f32(hdr, pair.down_key)!
	mid_w, m_shape := read_safetensors_tensor_f32(hdr, pair.mid_key)!
	up_w, u_shape := read_safetensors_tensor_f32(hdr, pair.up_key)!
	if d_shape.len != 4 || m_shape.len != 4 || u_shape.len != 4 || d_shape[2] != 1
		|| d_shape[3] != 1 || u_shape[2] != 1 || u_shape[3] != 1 {
		return error('compute_lycoris_delta_f32: invalid CP-LoCon kernel dims for ${pair.target_key}')
	}
	r_in := int(d_shape[0])
	in_ch := int(d_shape[1])
	r_out := int(m_shape[0])
	kh := int(m_shape[2])
	kw := int(m_shape[3])
	out_ch := int(u_shape[0])
	if r_in <= 0 || in_ch <= 0 || r_out <= 0 || kh <= 0 || kw <= 0 || out_ch <= 0
		|| int(m_shape[1]) != r_in || int(u_shape[1]) != r_out {
		return error('compute_lycoris_delta_f32: CP-LoCon shape mismatch for ${pair.target_key}')
	}
	lora_assert_all_finite(down_w, 'cp_locon.down')!
	lora_assert_all_finite(mid_w, 'cp_locon.mid')!
	lora_assert_all_finite(up_w, 'cp_locon.up')!
	k_hw := kh * kw
	mut contracted := []f64{len: r_out * in_ch * k_hw}
	for ro := 0; ro < r_out; ro++ {
		for ic := 0; ic < in_ch; ic++ {
			for p := 0; p < k_hw; p++ {
				mut acc := 0.0
				for ri := 0; ri < r_in; ri++ {
					acc += f64(mid_w[(ro * r_in + ri) * k_hw + p]) * f64(down_w[ri * in_ch + ic])
				}
				contracted[(ro * in_ch + ic) * k_hw + p] = acc
			}
		}
	}
	sc := f64(eff_scale)
	in_elems := in_ch * k_hw
	mut delta := []f32{len: out_ch * in_elems}
	for oc := 0; oc < out_ch; oc++ {
		for p := 0; p < in_elems; p++ {
			mut acc := 0.0
			for ro := 0; ro < r_out; ro++ {
				acc += f64(up_w[oc * r_out + ro]) * contracted[ro * in_elems + p]
			}
			val := f32(sc * acc)
			if !is_finite_f32(val) {
				return error('compute_lycoris_delta_f32: non-finite CP-LoCon output at oc=${oc} p=${p}')
			}
			delta[oc * in_elems + p] = val
		}
	}
	return delta
}

// compute_lycoris_delta_f32 loads adapter tensors for pair from path and computes
// the exact additive FP32 weight delta (FP64 accumulation) scaled by pair.scale * strength.
// Supports .kohya, .diffusers_peft, .lycoris_locon (direct & CP-LoCon), .lycoris_loha,
// .lycoris_lokr (full & factorized), and the delta branch of .lycoris_dora.
pub fn compute_lycoris_delta_f32(path string, pair &LoraPair, strength f32) ![]f32 {
	if !is_finite_f32(strength) || !is_finite_f32(pair.scale) {
		return error('compute_lycoris_delta_f32: non-finite strength or scale for ${pair.target_key}')
	}
	eff_scale := f32(f64(pair.scale) * f64(strength))
	if !is_finite_f32(eff_scale) {
		return error('compute_lycoris_delta_f32: effective scale overflow for ${pair.target_key}')
	}
	hdr := read_safetensors_header(path)!
	if pair.down_key.ends_with('.hada_w1_a') {
		w1a, w1a_s := read_safetensors_tensor_f32(&hdr, pair.down_key)!
		w1b, w1b_s := read_safetensors_tensor_f32(&hdr, pair.up_key)!
		w2a, w2a_s := read_safetensors_tensor_f32(&hdr, pair.target_key + '.hada_w2_a')!
		w2b, w2b_s := read_safetensors_tensor_f32(&hdr, pair.target_key + '.hada_w2_b')!
		if w1a_s.len < 2 || w1b_s.len < 2 || w2a_s.len < 2 || w2b_s.len < 2 {
			return error('compute_lycoris_delta_f32: invalid LoHa rank for ${pair.target_key}')
		}
		out_dim, r1, r2 := int(w1a_s[0]), int(w1a_s[1]), int(w2a_s[1])
		if out_dim <= 0 || r1 <= 0 || r2 <= 0 || int(w2a_s[0]) != out_dim
			|| int(w1b_s[0]) != r1 || int(w2b_s[0]) != r2 {
			return error('compute_lycoris_delta_f32: LoHa shape mismatch for ${pair.target_key}')
		}
		in_elems := w1b.len / r1
		if in_elems <= 0 || w1b.len != r1 * in_elems || w2b.len != r2 * in_elems {
			return error('compute_lycoris_delta_f32: LoHa flattened dim mismatch for ${pair.target_key}')
		}
		return apply_loha_delta_f32(w1a, w1b, w2a, w2b, out_dim, in_elems, r1, r2, eff_scale)
	}
	if pair.down_key.ends_with('.lokr_w1') || pair.down_key.ends_with('.lokr_w1_a') {
		w2_key := find_companion_key(hdr.tensors, pair.target_key, ['.lokr_w2'])
		if pair.down_key.ends_with('.lokr_w1_a') && w2_key.len == 0 {
			w1a, s1a := read_safetensors_tensor_f32(&hdr, pair.down_key)!
			w1b, s1b := read_safetensors_tensor_f32(&hdr, pair.up_key)!
			if s1a.len < 2 || s1b.len < 2 || s1a[1] != s1b[0] || s1a[0] <= 0 || s1a[1] <= 0
				|| s1b[1] <= 0 {
				return error('compute_lycoris_delta_f32: invalid LoKr w1 factor shapes for ${pair.target_key}')
			}
			w2a, s2a := read_safetensors_tensor_f32(&hdr, pair.target_key + '.lokr_w2_a')!
			w2b, s2b := read_safetensors_tensor_f32(&hdr, pair.target_key + '.lokr_w2_b')!
			if s2a.len < 2 || s2b.len < 2 || s2a[1] != s2b[0] || s2a[0] <= 0 || s2a[1] <= 0
				|| s2b[1] <= 0 {
				return error('compute_lycoris_delta_f32: invalid LoKr w2 factor shapes for ${pair.target_key}')
			}
			return apply_lokr_factorized_delta_f32(w1a, w1b, w2a, w2b, int(s1a[0]),
				int(s1b[1]), int(s1a[1]), int(s2a[0]), int(s2b[1]), int(s2a[1]), eff_scale)
		}
		mut w1_vals := []f32{}
		mut m1 := 0
		mut n1 := 0
		if pair.down_key.ends_with('.lokr_w1') {
			v, s := read_safetensors_tensor_f32(&hdr, pair.down_key)!
			if s.len < 2 || s[0] <= 0 || s[1] <= 0 {
				return error('compute_lycoris_delta_f32: invalid LoKr w1 shape for ${pair.target_key}')
			}
			lora_assert_all_finite(v, 'lokr.w1')!
			w1_vals, m1, n1 = v.clone(), int(s[0]), int(s[1])
		} else {
			w1a, s1a := read_safetensors_tensor_f32(&hdr, pair.down_key)!
			w1b, s1b := read_safetensors_tensor_f32(&hdr, pair.up_key)!
			if s1a.len < 2 || s1b.len < 2 || s1a[1] != s1b[0] || s1a[0] <= 0 || s1a[1] <= 0
				|| s1b[1] <= 0 {
				return error('compute_lycoris_delta_f32: invalid LoKr w1 factor shapes for ${pair.target_key}')
			}
			lora_assert_all_finite(w1a, 'lokr.w1_a')!
			lora_assert_all_finite(w1b, 'lokr.w1_b')!
			m1, n1 = int(s1a[0]), int(s1b[1])
			w1_vals = lora_matmul_to_f32(w1a, w1b, m1, int(s1a[1]), n1)
		}
		mut w2_vals := []f32{}
		mut m2 := 0
		mut n2 := 0
		if w2_key.len > 0 {
			v, s := read_safetensors_tensor_f32(&hdr, w2_key)!
			if s.len < 2 || s[0] <= 0 || s[1] <= 0 {
				return error('compute_lycoris_delta_f32: invalid LoKr w2 shape for ${pair.target_key}')
			}
			lora_assert_all_finite(v, 'lokr.w2')!
			w2_vals, m2, n2 = v.clone(), int(s[0]), int(s[1])
		} else {
			w2a, s2a := read_safetensors_tensor_f32(&hdr, pair.target_key + '.lokr_w2_a')!
			w2b, s2b := read_safetensors_tensor_f32(&hdr, pair.target_key + '.lokr_w2_b')!
			if s2a.len < 2 || s2b.len < 2 || s2a[1] != s2b[0] || s2a[0] <= 0 || s2a[1] <= 0
				|| s2b[1] <= 0 {
				return error('compute_lycoris_delta_f32: invalid LoKr w2 factor shapes for ${pair.target_key}')
			}
			lora_assert_all_finite(w2a, 'lokr.w2_a')!
			lora_assert_all_finite(w2b, 'lokr.w2_b')!
			m2, n2 = int(s2a[0]), int(s2b[1])
			w2_vals = lora_matmul_to_f32(w2a, w2b, m2, int(s2a[1]), n2)
		}
		return apply_lokr_delta_f32(w1_vals, m1, n1, w2_vals, m2, n2, eff_scale)
	}
	if pair.mid_key.len > 0 {
		return compute_cp_locon_delta_f32(&hdr, pair, eff_scale)
	}
	down_w, d_shape := read_safetensors_tensor_f32(&hdr, pair.down_key)!
	up_w, u_shape := read_safetensors_tensor_f32(&hdr, pair.up_key)!
	if d_shape.len < 2 || u_shape.len < 2 {
		return error('compute_lycoris_delta_f32: invalid linear/LoCon tensor rank for ${pair.target_key}')
	}
	r := int(d_shape[0])
	out_dim := int(u_shape[0])
	if r <= 0 || out_dim <= 0 || up_w.len != out_dim * r || down_w.len % r != 0 {
		return error('compute_lycoris_delta_f32: linear/LoCon shape mismatch for ${pair.target_key}')
	}
	in_elems := down_w.len / r
	if in_elems <= 0 {
		return error('compute_lycoris_delta_f32: empty in_dim for ${pair.target_key}')
	}
	lora_assert_all_finite(down_w, 'lora.down')!
	lora_assert_all_finite(up_w, 'lora.up')!
	prod := lora_matmul_f64(up_w, down_w, out_dim, r, in_elems)
	sc := f64(eff_scale)
	mut delta := []f32{len: prod.len}
	for i, v in prod {
		val := f32(sc * v)
		if !is_finite_f32(val) {
			return error('compute_lycoris_delta_f32: non-finite output at ${i}')
		}
		delta[i] = val
	}
	return delta
}

// materialize_lycoris_overlay_bf16 computes the merged weight matrix for pair over base_w
// and packs it into IEEE BF16 (round-to-nearest-even) for GPU overlay upload.
// Supports .kohya, .diffusers_peft, .lycoris_locon, .lycoris_loha, .lycoris_lokr,
// and applies DoRA magnitude-direction decomposition when pair uses .dora_scale.
pub fn materialize_lycoris_overlay_bf16(path string, pair &LoraPair, base_w []f32, strength f32, dora_eps f32) ![]u16 {
	lora_assert_all_finite(base_w, 'overlay.base_w')!
	delta := compute_lycoris_delta_f32(path, pair, strength)!
	if delta.len != base_w.len {
		return error('materialize_lycoris_overlay_bf16: base_w len ${base_w.len} != delta len ${delta.len} for ${pair.target_key}')
	}
	mut merged := []f32{}
	if pair.format == .lycoris_dora || pair.dora_scale_key.len > 0 {
		if pair.dora_scale_key.len == 0 || pair.out_dim <= 0 || delta.len % pair.out_dim != 0 {
			return error('materialize_lycoris_overlay_bf16: invalid DoRA metadata for ${pair.target_key}')
		}
		hdr := read_safetensors_header(path)!
		dora_scale, _ := read_safetensors_tensor_f32(&hdr, pair.dora_scale_key)!
		in_elems := delta.len / pair.out_dim
		merged = apply_dora_linear_f32(base_w, delta, dora_scale, pair.out_dim, in_elems, dora_eps)!
	} else {
		merged = []f32{len: base_w.len}
		for i := 0; i < base_w.len; i++ {
			val := f32(f64(base_w[i]) + f64(delta[i]))
			if !is_finite_f32(val) {
				return error('materialize_lycoris_overlay_bf16: non-finite merged weight at ${i}')
			}
			merged[i] = val
		}
	}
	mut out := []u16{len: merged.len}
	for i, v in merged {
		out[i] = lora_f32_to_bf16(v)
	}
	return out
}

fn parse_lora_block_number(layer_key string, marker string) ?int {
	pos := layer_key.index(marker) or { return none }
	start := pos + marker.len
	mut end := start
	for end < layer_key.len && layer_key[end] >= `0` && layer_key[end] <= `9` {
		end++
	}
	if end == start {
		return none
	}
	return layer_key[start..end].int()
}

// resolve_lora_block_gain computes the effective LoRA weight for layer_key using
// optional per-block multipliers on unit. Empty or uniform [1..1] block_weights
// return unit.weight exactly.
pub fn resolve_lora_block_gain(unit &LoraUnit, layer_key string, total_blocks int) f32 {
	if unit == unsafe { nil } || !is_finite_f32(unit.weight) {
		return 0.0
	}
	bw := unit.block_weights
	if bw.len == 0 {
		return unit.weight
	}
	mut slot := -1
	if bw.len == 3 {
		if layer_key.contains('down_blocks.') || layer_key.contains('input_blocks.') {
			slot = 0
		} else if layer_key.contains('mid_block') || layer_key.contains('middle_block') {
			slot = 1
		} else if layer_key.contains('up_blocks.') || layer_key.contains('output_blocks.') {
			slot = 2
		}
	}
	if slot < 0 {
		if layer_key.contains('mid_block') || layer_key.contains('middle_block') {
			slot = bw.len / 2
		} else {
			markers := ['down_blocks.', 'up_blocks.', 'input_blocks.', 'output_blocks.',
				'single_transformer_blocks.', 'transformer_blocks.', 'double_blocks.', 'single_blocks.',
				'joint_blocks.', 'layers.', 'blocks.']
			for mk in markers {
				if idx := parse_lora_block_number(layer_key, mk) {
					if idx < 0 {
						slot = 0
					} else if total_blocks > 1 && bw.len != total_blocks {
						scaled := int(math.round(f64(idx) * f64(bw.len - 1) / f64(total_blocks - 1)))
						slot = if scaled < 0 {
							0
						} else if scaled >= bw.len {
							bw.len - 1
						} else {
							scaled
						}
					} else if idx >= bw.len {
						slot = bw.len - 1
					} else {
						slot = idx
					}
					break
				}
			}
		}
	}
	if slot < 0 || slot >= bw.len {
		return unit.weight
	}
	g := bw[slot]
	if !is_finite_f32(g) {
		return 0.0
	}
	if g == 1.0 {
		return unit.weight
	}
	res := f32(f64(unit.weight) * f64(g))
	if !is_finite_f32(res) {
		return 0.0
	}
	return res
}
