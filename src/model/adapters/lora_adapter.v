module adapters

import crypto.sha256
import cuda
import encoding.binary
import loader.manifest
import math
import strconv

pub struct LoraSpec {
pub:
	path  string
	scale f32 = 1.0
}

pub struct LoraTargetTensor {
pub:
	module_key string
	rank       int
	in_dim     int
	out_dim    int
	scale      f32
	a_dev      voidptr
	b_dev      voidptr
}

pub struct AblProjSidecar {
pub:
	active  bool
	dim     int
	vec_dev voidptr
	scale   f32
}

pub struct LoraStack {
pub mut:
	adapters         []LoraTargetTensor
	by_key           map[string][]int
	abl_proj         AblProjSidecar
	base_fingerprint string
	active           bool
}

pub fn (ap &AblProjSidecar) apply(hidden_f16 voidptr, rows int, hidden_dim int, stream cuda.Stream) int {
	if !ap.active || ap.vec_dev == unsafe { nil } || hidden_f16 == unsafe { nil } || rows <= 0
		|| hidden_dim <= 0 || ap.dim != hidden_dim || ap.scale == 0.0 {
		return 0
	}
	return cuda.lora_apply_f16(hidden_f16, hidden_f16, ap.vec_dev, ap.vec_dev, rows, hidden_dim,
		hidden_dim, 1, -ap.scale, stream)
}

pub fn (ls &LoraStack) validate_base_fingerprint(expected string) ! {
	exp := expected.trim_space()
	got := ls.base_fingerprint.trim_space()
	if exp.len > 0 {
		if got.len == 0 {
			return error('lora base_fingerprint missing: expected=${exp}')
		}
		if got != exp {
			return error('lora base_fingerprint mismatch: adapter=${got} expected=${exp}')
		}
	}
}

fn canonical_f32_bits(v f32) u32 {
	if v == 0.0 {
		return u32(0)
	}
	return unsafe { *(&u32(&v)) }
}

fn write_len_prefixed_sha256(mut h sha256.Digest, s string) {
	mut len_buf := []u8{len: 4}
	binary.little_endian_put_u32(mut len_buf, u32(s.len))
	h.write(len_buf) or { panic('lora graph_cache_key sha256 len write failed: ${err}') }
	if s.len > 0 {
		h.write(s.bytes()) or { panic('lora graph_cache_key sha256 data write failed: ${err}') }
	}
}

// graph_cache_key returns a canonical collision-resistant identity string for
// the active LoRA/ablation stack (order, target keys, shapes, scales, device pointers,
// and base_fingerprint). Returns '' when no adapter or ablation sidecar is active.
pub fn (ls &LoraStack) graph_cache_key() string {
	if !ls.active || (ls.adapters.len == 0 && !ls.abl_proj.active) {
		return ''
	}
	mut h := sha256.new()
	h.write('esv-lora-graph-v1\x00'.bytes()) or {
		panic('lora graph_cache_key sha256 domain write failed: ${err}')
	}
	write_len_prefixed_sha256(mut h, ls.base_fingerprint.trim_space())
	mut hdr := []u8{len: 4}
	binary.little_endian_put_u32(mut hdr, u32(ls.adapters.len))
	h.write(hdr) or { panic('lora graph_cache_key sha256 count write failed: ${err}') }
	mut rec := []u8{len: 32}
	for ad in ls.adapters {
		write_len_prefixed_sha256(mut h, ad.module_key)
		binary.little_endian_put_u32(mut rec[0..4], u32(ad.rank))
		binary.little_endian_put_u32(mut rec[4..8], u32(ad.in_dim))
		binary.little_endian_put_u32(mut rec[8..12], u32(ad.out_dim))
		binary.little_endian_put_u32(mut rec[12..16], canonical_f32_bits(ad.scale))
		binary.little_endian_put_u64(mut rec[16..24], unsafe { u64(ad.a_dev) })
		binary.little_endian_put_u64(mut rec[24..32], unsafe { u64(ad.b_dev) })
		h.write(rec) or { panic('lora graph_cache_key sha256 adapter write failed: ${err}') }
	}
	mut side := []u8{len: 17}
	side[0] = if ls.abl_proj.active { u8(1) } else { u8(0) }
	binary.little_endian_put_u32(mut side[1..5], u32(ls.abl_proj.dim))
	binary.little_endian_put_u32(mut side[5..9], canonical_f32_bits(ls.abl_proj.scale))
	binary.little_endian_put_u64(mut side[9..17], unsafe { u64(ls.abl_proj.vec_dev) })
	h.write(side) or { panic('lora graph_cache_key sha256 sidecar write failed: ${err}') }
	digest := h.sum([]u8{})
	hex_chars := '0123456789abcdef'
	mut out := []u8{len: 3 + digest.len * 2}
	out[0] = u8(`l`)
	out[1] = u8(`s`)
	out[2] = u8(`_`)
	for i, b in digest {
		out[3 + i * 2] = hex_chars[int(b >> 4)]
		out[3 + i * 2 + 1] = hex_chars[int(b & 0x0f)]
	}
	return out.bytestr()
}

pub fn parse_lora_specs(raw string) ![]LoraSpec {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return []LoraSpec{}
	}
	parts := trimmed.split(',')
	mut out := []LoraSpec{cap: parts.len}
	for part in parts {
		item := part.trim_space()
		if item.len == 0 {
			continue
		}
		mut path := item
		mut scale := f32(1.0)
		if colon_idx := item.last_index(':') {
			scale_str := item[colon_idx + 1..].trim_space()
			path_part := item[..colon_idx].trim_space()
			if path_part.len == 0 {
				return error('parse_lora_specs: empty adapter path in "${item}"')
			}
			parsed := strconv.atof64(scale_str) or {
				return error('parse_lora_specs: invalid scale "${scale_str}" in "${item}"')
			}
			if math.is_nan(parsed) || math.is_inf(parsed, 0) {
				return error('parse_lora_specs: non-finite scale "${scale_str}" in "${item}"')
			}
			path = path_part
			scale = f32(parsed)
		}
		if path.len == 0 {
			return error('parse_lora_specs: empty adapter path')
		}
		out << LoraSpec{
			path:  path
			scale: scale
		}
	}
	return out
}

pub fn bf16_to_f16_bits(b u16) u16 {
	u32_bits := u32(b) << 16
	v := unsafe { *(&f32(&u32_bits)) }
	return f32_to_f16_bits(v)
}

pub fn f32_to_f16_bits(v f32) u16 {
	bits := unsafe { *(&u32(&v)) }
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x800000) >> u32(1 - exp)
		return sign | u16((m + 0x1000) >> 13)
	}
	if exp >= 31 {
		if (bits & 0x7f800000) == 0x7f800000 && mant != 0 {
			return u16(0x7e00)
		}
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16((mant + 0x1000) >> 13)
}

pub fn f16_u16_to_f32(h u16) f32 {
	return f16_bits_to_f32(h)
}

pub fn f16_bits_to_f32(h u16) f32 {
	sign := u32((h >> 15) & 1) << 31
	exp := int((h >> 10) & 0x1f)
	mant := u32(h & 0x03ff)
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign
		} else {
			mut m := mant
			mut e := -14
			for (m & 0x0400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x03ff
			bits = sign | (u32(e + 127) << 23) | (m << 13)
		}
	} else if exp == 31 {
		bits = sign | 0x7f800000 | (mant << 13)
	} else {
		bits = sign | (u32(exp - 15 + 127) << 23) | (mant << 13)
	}
	return unsafe { *(&f32(&bits)) }
}

fn convert_tensor_bytes_to_f16(raw []u8, dtype string, expected_elems int) ![]u8 {
	if expected_elems <= 0 {
		return error('convert_tensor_bytes_to_f16: invalid element count ${expected_elems}')
	}
	match dtype {
		'F16' {
			if raw.len < expected_elems * 2 {
				return error('convert_tensor_bytes_to_f16: F16 buffer too short (${raw.len} < ${expected_elems * 2})')
			}
			return raw[..expected_elems * 2].clone()
		}
		'BF16' {
			if raw.len < expected_elems * 2 {
				return error('convert_tensor_bytes_to_f16: BF16 buffer too short (${raw.len} < ${expected_elems * 2})')
			}
			mut out := []u8{len: expected_elems * 2}
			for i := 0; i < expected_elems; i++ {
				b := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
				h := bf16_to_f16_bits(b)
				binary.little_endian_put_u16(mut out[i * 2..i * 2 + 2], h)
			}
			return out
		}
		'F32' {
			if raw.len < expected_elems * 4 {
				return error('convert_tensor_bytes_to_f16: F32 buffer too short (${raw.len} < ${expected_elems * 4})')
			}
			mut out := []u8{len: expected_elems * 2}
			for i := 0; i < expected_elems; i++ {
				u := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
				v := unsafe { *(&f32(&u)) }
				h := f32_to_f16_bits(v)
				binary.little_endian_put_u16(mut out[i * 2..i * 2 + 2], h)
			}
			return out
		}
		else {
			return error('convert_tensor_bytes_to_f16: unsupported dtype ${dtype}')
		}
	}
}

fn read_scalar_f32_from_sf(sf &manifest.SafetensorsFile, name string) !f32 {
	meta := sf.tensors[name] or { return error('tensor not found: ${name}') }
	loc := manifest.TensorLoc{
		shard_idx:   0
		shard_path:  sf.path
		data_offset: sf.data_offset
		meta:        meta
	}
	raw := manifest.read_tensor_loc_bytes(loc)!
	match meta.dtype {
		'F32' {
			if raw.len < 4 {
				return error('short F32 scalar ${name}')
			}
			u := binary.little_endian_u32(raw[..4])
			return unsafe { *(&f32(&u)) }
		}
		'F16' {
			if raw.len < 2 {
				return error('short F16 scalar ${name}')
			}
			return f16_bits_to_f32(binary.little_endian_u16(raw[..2]))
		}
		'BF16' {
			if raw.len < 2 {
				return error('short BF16 scalar ${name}')
			}
			u := u32(binary.little_endian_u16(raw[..2])) << 16
			return unsafe { *(&f32(&u)) }
		}
		'I32' {
			if raw.len < 4 {
				return error('short I32 scalar ${name}')
			}
			return f32(i32(binary.little_endian_u32(raw[..4])))
		}
		'I64' {
			if raw.len < 8 {
				return error('short I64 scalar ${name}')
			}
			return f32(i64(binary.little_endian_u64(raw[..8])))
		}
		else {
			return error('unsupported alpha scalar dtype ${meta.dtype} for ${name}')
		}
	}
}

pub fn load_lora_stack(spec_str string, abl_proj_path string, dry_run bool) !LoraStack {
	mut stack := LoraStack{
		adapters: []LoraTargetTensor{}
		by_key:   map[string][]int{}
		abl_proj: AblProjSidecar{}
		active:   false
	}
	specs := parse_lora_specs(spec_str)!
	for spec in specs {
		sf := manifest.open_safetensors_header(spec.path) or {
			stack.close()
			return error('load_lora_stack: failed to open ${spec.path}: ${err}')
		}
		sf_fp := (sf.metadata['base_fingerprint'] or { sf.metadata['base_model_fingerprint'] or { '' } }).trim_space()
		if sf_fp.len > 0 {
			if stack.base_fingerprint.len > 0 && stack.base_fingerprint != sf_fp {
				stack.close()
				return error('load_lora_stack: conflicting base_fingerprint across adapters (${stack.base_fingerprint} vs ${sf_fp})')
			}
			stack.base_fingerprint = sf_fp
		}
		mut a_names := []string{}
		for name, _ in sf.tensors {
			if name.ends_with('.lora_A.weight') {
				a_names << name
			}
		}
		a_names.sort()
		for a_name in a_names {
			prefix := a_name[..a_name.len - '.lora_A.weight'.len]
			b_name := '${prefix}.lora_B.weight'
			a_meta := sf.tensors[a_name] or { continue }
			b_meta := sf.tensors[b_name] or {
				stack.close()
				return error('load_lora_stack: missing matching ${b_name} for ${a_name} in ${spec.path}')
			}
			if a_meta.shape.len != 2 || b_meta.shape.len != 2 {
				stack.close()
				return error('load_lora_stack: expected 2D LoRA weights for ${prefix}')
			}
			rank := int(a_meta.shape[0])
			in_dim := int(a_meta.shape[1])
			out_dim := int(b_meta.shape[0])
			b_rank := int(b_meta.shape[1])
			if rank <= 0 || rank > 256 || rank != b_rank || in_dim <= 0 || out_dim <= 0 {
				stack.close()
				return error('load_lora_stack: invalid LoRA shape for ${prefix}: A=${a_meta.shape} B=${b_meta.shape}')
			}
			mut alpha := f32(rank)
			alpha_key := '${prefix}.alpha'
			lora_alpha_key := '${prefix}.lora_alpha'
			if alpha_key in sf.tensors {
				alpha = read_scalar_f32_from_sf(&sf, alpha_key) or { f32(rank) }
			} else if lora_alpha_key in sf.tensors {
				alpha = read_scalar_f32_from_sf(&sf, lora_alpha_key) or { f32(rank) }
			} else if 'alpha' in sf.tensors {
				alpha = read_scalar_f32_from_sf(&sf, 'alpha') or { f32(rank) }
			}
			eff_scale := spec.scale * (alpha / f32(rank))
			mut a_dev := voidptr(unsafe { nil })
			mut b_dev := voidptr(unsafe { nil })
			if !dry_run && cuda.is_cuda_enabled() {
				a_loc := manifest.TensorLoc{
					shard_idx:   0
					shard_path:  sf.path
					data_offset: sf.data_offset
					meta:        a_meta
				}
				b_loc := manifest.TensorLoc{
					shard_idx:   0
					shard_path:  sf.path
					data_offset: sf.data_offset
					meta:        b_meta
				}
				a_raw := manifest.read_tensor_loc_bytes(a_loc) or {
					stack.close()
					return err
				}
				b_raw := manifest.read_tensor_loc_bytes(b_loc) or {
					stack.close()
					return err
				}
				a_f16 := convert_tensor_bytes_to_f16(a_raw, a_meta.dtype, rank * in_dim) or {
					stack.close()
					return err
				}
				b_f16 := convert_tensor_bytes_to_f16(b_raw, b_meta.dtype, out_dim * rank) or {
					stack.close()
					return err
				}
				a_dev = cuda.malloc_device(u64(a_f16.len)) or {
					stack.close()
					return err
				}
				b_dev = cuda.malloc_device(u64(b_f16.len)) or {
					cuda.free_device(a_dev)
					stack.close()
					return err
				}
				rc_a := cuda.memcpy_sync(a_dev, a_f16.data, u64(a_f16.len), cuda.cuda_memcpy_host_to_device)
				rc_b := cuda.memcpy_sync(b_dev, b_f16.data, u64(b_f16.len), cuda.cuda_memcpy_host_to_device)
				if rc_a != 0 || rc_b != 0 {
					stack.invalidate_captured_before_free()
					cuda.free_device(a_dev)
					cuda.free_device(b_dev)
					stack.close()
					return error('load_lora_stack: H2D upload failed for ${prefix} (rc_a=${rc_a}, rc_b=${rc_b})')
				}
			}
			idx := stack.adapters.len
			stack.adapters << LoraTargetTensor{
				module_key: prefix
				rank:       rank
				in_dim:     in_dim
				out_dim:    out_dim
				scale:      eff_scale
				a_dev:      a_dev
				b_dev:      b_dev
			}
			mut key_list := stack.by_key[prefix] or { []int{} }
			key_list << idx
			stack.by_key[prefix] = key_list
		}
	}
	abl_trimmed := abl_proj_path.trim_space()
	if abl_trimmed.len > 0 {
		sf := manifest.open_safetensors_header(abl_trimmed) or {
			stack.close()
			return error('load_lora_stack: failed to open abl_proj ${abl_trimmed}: ${err}')
		}
		mut chosen_name := ''
		for cand in ['abl_proj', 'proj', 'direction', 'vector'] {
			if cand in sf.tensors {
				chosen_name = cand
				break
			}
		}
		if chosen_name.len == 0 {
			mut names := sf.tensors.keys()
			names.sort()
			if names.len > 0 {
				chosen_name = names[0]
			}
		}
		if chosen_name.len == 0 {
			stack.close()
			return error('load_lora_stack: abl_proj ${abl_trimmed} contains no tensors')
		}
		v_meta := sf.tensors[chosen_name] or {
			stack.close()
			return error('load_lora_stack: abl_proj tensor missing')
		}
		mut dim := 1
		for d in v_meta.shape {
			dim *= int(d)
		}
		if dim <= 0 {
			stack.close()
			return error('load_lora_stack: invalid abl_proj dim ${dim}')
		}
		mut vec_dev := voidptr(unsafe { nil })
		if !dry_run && cuda.is_cuda_enabled() {
			v_loc := manifest.TensorLoc{
				shard_idx:   0
				shard_path:  sf.path
				data_offset: sf.data_offset
				meta:        v_meta
			}
			v_raw := manifest.read_tensor_loc_bytes(v_loc) or {
				stack.close()
				return err
			}
			v_f16 := convert_tensor_bytes_to_f16(v_raw, v_meta.dtype, dim) or {
				stack.close()
				return err
			}
			vec_dev = cuda.malloc_device(u64(v_f16.len)) or {
				stack.close()
				return err
			}
			rc_v := cuda.memcpy_sync(vec_dev, v_f16.data, u64(v_f16.len), cuda.cuda_memcpy_host_to_device)
			if rc_v != 0 {
				stack.invalidate_captured_before_free()
				cuda.free_device(vec_dev)
				stack.close()
				return error('load_lora_stack: abl_proj H2D upload failed (rc=${rc_v})')
			}
		}
		mut abl_scale := f32(1.0)
		if 'scale' in sf.tensors {
			abl_scale = read_scalar_f32_from_sf(&sf, 'scale') or { f32(1.0) }
		}
		stack.abl_proj = AblProjSidecar{
			active:  true
			dim:     dim
			vec_dev: vec_dev
			scale:   abl_scale
		}
	}
	stack.active = stack.adapters.len > 0 || stack.abl_proj.active
	return stack
}

pub fn (ls &LoraStack) apply_module(module_key string, y_f16 voidptr, x_f16 voidptr, rows int, expected_in_dim int, expected_out_dim int, stream voidptr) int {
	if !ls.active || rows <= 0 || y_f16 == unsafe { nil } || x_f16 == unsafe { nil } {
		return 0
	}
	idxs := ls.by_key[module_key] or { return 0 }
	for idx in idxs {
		if idx < 0 || idx >= ls.adapters.len {
			continue
		}
		ad := ls.adapters[idx]
		if expected_in_dim <= 0 || expected_out_dim <= 0 || ad.in_dim != expected_in_dim
			|| ad.out_dim != expected_out_dim {
			eprintln('[lora] ERROR: dimension mismatch for ${module_key}: adapter=(in=${ad.in_dim}, out=${ad.out_dim}) expected=(in=${expected_in_dim}, out=${expected_out_dim})')
			return -1
		}
		if ad.a_dev == unsafe { nil } || ad.b_dev == unsafe { nil } || ad.rank <= 0 {
			continue
		}
		rc := cuda.lora_apply_f16(y_f16, x_f16, ad.a_dev, ad.b_dev, rows, ad.in_dim,
			ad.out_dim, ad.rank, ad.scale, stream)
		if rc != 0 {
			return rc
		}
	}
	return 0
}

// LoraStack does not own CUDA graphs; ensure no in-flight kernel references
// adapter or sidecar device buffers before freeing them.
fn (ls &LoraStack) invalidate_captured_before_free() {
	if !cuda.is_cuda_enabled() {
		return
	}
	mut has_dev := ls.abl_proj.vec_dev != unsafe { nil }
	if !has_dev {
		for ad in ls.adapters {
			if ad.a_dev != unsafe { nil } || ad.b_dev != unsafe { nil } {
				has_dev = true
				break
			}
		}
	}
	if has_dev {
		rc_sync := cuda.device_synchronize()
		if rc_sync != 0 {
			eprintln('[lora] WARN: device_synchronize before free failed: rc=${rc_sync}')
		}
	}
}

pub fn (mut ls LoraStack) close() {
	ls.invalidate_captured_before_free()
	if cuda.is_cuda_enabled() {
		for ad in ls.adapters {
			if ad.a_dev != unsafe { nil } {
				cuda.free_device(ad.a_dev)
			}
			if ad.b_dev != unsafe { nil } {
				cuda.free_device(ad.b_dev)
			}
		}
		if ls.abl_proj.vec_dev != unsafe { nil } {
			cuda.free_device(ls.abl_proj.vec_dev)
		}
	}
	ls.adapters.clear()
	ls.by_key.clear()
	ls.abl_proj = AblProjSidecar{}
	ls.base_fingerprint = ''
	ls.active = false
}
