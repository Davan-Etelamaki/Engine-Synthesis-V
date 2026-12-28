module weight_reader

import encoding.binary
import math
import os
import x.json2

pub struct Tensor2D {
pub:
	rows int
	cols int
pub mut:
	data []f32
}

pub struct TensorMeta {
pub:
	dtype  string
	shape  []int
	start  u64
	end    u64
}

pub struct SafeTensorsHeader {
pub:
	header_len u64
	tensors    map[string]TensorMeta
}

pub struct TensorSpec {
pub:
	shape []int
	data  []f32
}

pub fn read_safetensors_header(path string) !SafeTensorsHeader {
	mut f := os.open(path)!
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	n := f.read(mut len_buf)!
	if n != 8 {
		return error('safetensors: short header length read')
	}
	hdr_len := binary.little_endian_u64(len_buf)
	file_sz := os.file_size(path)
	if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 || 8 + hdr_len > file_sz {
		return error('safetensors: invalid header length ${hdr_len}')
	}
	mut hdr_buf := []u8{len: int(hdr_len)}
	hn := f.read(mut hdr_buf)!
	if u64(hn) != hdr_len {
		return error('safetensors: short header json read')
	}
	raw_any := json2.decode[json2.Any](hdr_buf.bytestr())!
	root := raw_any.as_map()
	mut tensors := map[string]TensorMeta{}
	for name, val in root {
		if name == '__metadata__' {
			continue
		}
		obj := val.as_map()
		dtype := obj['dtype'] or { return error('safetensors: missing dtype for ${name}') }.str()
		shape_arr := obj['shape'] or { return error('safetensors: missing shape for ${name}') }.as_array()
		mut shape := []int{cap: shape_arr.len}
		for s in shape_arr {
			d := s.int()
			if d < 0 {
				return error('safetensors: negative dim ${d} for ${name}')
			}
			shape << d
		}
		offs := obj['data_offsets'] or { return error('safetensors: missing data_offsets for ${name}') }.as_array()
		if offs.len != 2 {
			return error('safetensors: invalid data_offsets for ${name}')
		}
		start_off := offs[0].u64()
		end_off := offs[1].u64()
		if end_off < start_off || 8 + hdr_len + end_off > file_sz {
			return error('safetensors: out-of-bounds data_offsets [${start_off}, ${end_off}] for ${name}')
		}
		tensors[name] = TensorMeta{
			dtype: dtype
			shape: shape
			start: start_off
			end:   end_off
		}
	}
	return SafeTensorsHeader{
		header_len: hdr_len
		tensors: tensors
	}
}

fn f16_to_f32(h u16) f32 {
	sign := u32(h >> 15) & 1
	exp := u32(h >> 10) & 0x1f
	mant := u32(h) & 0x3ff
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign << 31
		} else {
			mut m := mant
			mut e := int(-14)
			for (m & 0x400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x3ff
			bits = (sign << 31) | (u32(e + 127) << 23) | (m << 13)
		}
	} else if exp == 31 {
		bits = (sign << 31) | (u32(0xff) << 23) | (mant << 13)
	} else {
		bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13)
	}
	return math.f32_from_bits(bits)
}

fn bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn checked_tensor_count(shape []int) !u64 {
	mut count := u64(1)
	max_i32 := u64(0x7fffffff)
	for d in shape {
		if d < 0 {
			return error('safetensors: negative tensor dimension ${d}')
		}
		du := u64(d)
		if du == 0 {
			return u64(0)
		}
		if count > max_i32 / du {
			return error('safetensors: tensor element count overflow for shape ${shape}')
		}
		count *= du
	}
	return count
}

fn dtype_byte_width(dtype string) !u64 {
	return match dtype {
		'F32' { u64(4) }
		'BF16', 'F16' { u64(2) }
		else { error('safetensors: unsupported dtype ${dtype}') }
	}
}

fn validate_index_shard_path(base_dir string, shard_rel string) !string {
	if shard_rel.len == 0 || shard_rel == '.' || shard_rel == '..' || shard_rel.contains('/')
		|| shard_rel.contains('\\') || shard_rel.contains('..') || shard_rel.contains('\x00') {
		return error('safetensors: unsafe shard filename in index: ${shard_rel}')
	}
	base_real := os.real_path(base_dir)
	shard_full := os.join_path(base_dir, shard_rel)
	shard_real := os.real_path(shard_full)
	prefix := if base_real.ends_with('/') { base_real } else { base_real + '/' }
	if !shard_real.starts_with(prefix) || shard_real.len <= prefix.len {
		return error('safetensors: shard path escapes base directory: ${shard_rel}')
	}
	return shard_real
}

fn decode_raw_f32(raw []u8, dtype string, count int) ![]f32 {
	if count < 0 {
		return error('safetensors: negative element count ${count}')
	}
	bpe := dtype_byte_width(dtype)!
	expected_bytes := u64(count) * bpe
	if u64(raw.len) != expected_bytes {
		return error('safetensors: ${dtype} byte count mismatch (got ${raw.len}, expected ${expected_bytes})')
	}
	mut out := []f32{len: count}
	match dtype {
		'F32' {
			for i in 0 .. count {
				bits := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
				out[i] = math.f32_from_bits(bits)
			}
		}
		'BF16' {
			for i in 0 .. count {
				b := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
				out[i] = bf16_to_f32(b)
			}
		}
		'F16' {
			for i in 0 .. count {
				h := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
				out[i] = f16_to_f32(h)
			}
		}
		else {
			return error('safetensors: unsupported dtype ${dtype}')
		}
	}
	return out
}

pub fn read_tensor_raw(path string, hdr SafeTensorsHeader, name string) !([]int, []f32) {
	meta := hdr.tensors[name] or { return error('safetensors: tensor "${name}" not found in ${path}') }
	if meta.end < meta.start {
		return error('safetensors: invalid data_offsets for ${name}')
	}
	count_u64 := checked_tensor_count(meta.shape)!
	bpe := dtype_byte_width(meta.dtype)!
	max_i32 := u64(0x7fffffff)
	if count_u64 > max_i32 / bpe {
		return error('safetensors: byte length overflow for ${name}')
	}
	expected_len := count_u64 * bpe
	span := meta.end - meta.start
	if span != expected_len {
		return error('safetensors: byte span mismatch for ${name} (span=${span}, expected=${expected_len})')
	}
	byte_len := int(span)
	max_u64 := ~u64(0)
	if hdr.header_len > max_u64 - 8 || meta.start > max_u64 - (8 + hdr.header_len) {
		return error('safetensors: file offset overflow for ${name}')
	}
	mut f := os.open(path)!
	defer {
		f.close()
	}
	offset := 8 + hdr.header_len + meta.start
	mut raw := []u8{len: byte_len}
	rn := f.read_bytes_into(offset, mut raw)!
	if rn != byte_len {
		return error('safetensors: short tensor read for ${name}')
	}
	data := decode_raw_f32(raw, meta.dtype, int(count_u64))!
	return meta.shape, data
}

pub fn read_tensor_2d(path string, hdr SafeTensorsHeader, name string) !Tensor2D {
	shape, data := read_tensor_raw(path, hdr, name)!
	if shape.len != 2 {
		return error('safetensors: expected 2D tensor for ${name}, got shape ${shape}')
	}
	return Tensor2D{
		rows: shape[0]
		cols: shape[1]
		data: data
	}
}

pub fn read_tensor_1d(path string, hdr SafeTensorsHeader, name string) ![]f32 {
	shape, data := read_tensor_raw(path, hdr, name)!
	if shape.len != 1 {
		return error('safetensors: expected 1D tensor for ${name}, got shape ${shape}')
	}
	return data
}

pub fn write_safetensors(path string, tensors map[string]TensorSpec) ! {
	dir := os.dir(path)
	if dir.len > 0 && !os.exists(dir) {
		os.mkdir_all(dir)!
	}
	mut keys := tensors.keys()
	keys.sort()
	mut offset := u64(0)
	mut parts := []string{cap: keys.len}
	for k in keys {
		spec := tensors[k]
		byte_len := u64(spec.data.len) * 4
		mut shape_strs := []string{cap: spec.shape.len}
		for d in spec.shape {
			shape_strs << d.str()
		}
		k_json := json2.encode(k)
		parts << '${k_json}:{"dtype":"F32","shape":[${shape_strs.join(",")}],"data_offsets":[${offset},${offset + byte_len}]}'
		offset += byte_len
	}
	hdr_json := '{${parts.join(",")}}'
	hdr_bytes := hdr_json.bytes()
	mut f := os.create(path)!
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	f.write(len_buf)!
	f.write(hdr_bytes)!
	mut fbuf := []u8{len: 4}
	for k in keys {
		spec := tensors[k]
		for v in spec.data {
			binary.little_endian_put_u32(mut fbuf, math.f32_bits(v))
			f.write(fbuf)!
		}
	}
}

pub fn transpose_2d(t Tensor2D) Tensor2D {
	mut out := []f32{len: t.rows * t.cols}
	for r in 0 .. t.rows {
		for c in 0 .. t.cols {
			out[c * t.rows + r] = t.data[r * t.cols + c]
		}
	}
	return Tensor2D{
		rows: t.cols
		cols: t.rows
		data: out
	}
}

pub struct SafeTensorsStore {
pub:
	tensor_to_file map[string]string
	headers        map[string]SafeTensorsHeader
}

pub fn open_safetensors_store(path string) !SafeTensorsStore {
	mut t2f := map[string]string{}
	mut hdrs := map[string]SafeTensorsHeader{}
	if os.is_dir(path) || path.ends_with('.index.json') {
		idx_path := if os.is_dir(path) { os.join_path(path, 'model.safetensors.index.json') } else { path }
		base_dir := os.dir(idx_path)
		if os.exists(idx_path) {
			txt := os.read_file(idx_path)!
			raw_any := json2.decode[json2.Any](txt)!
			root := raw_any.as_map()
			wmap := root['weight_map'] or { return error('safetensors index missing weight_map') }.as_map()
			mut shard_set := map[string]bool{}
			for tname, sval in wmap {
				shard_rel := sval.str()
				shard_full := validate_index_shard_path(base_dir, shard_rel)!
				t2f[tname] = shard_full
				shard_set[shard_full] = true
			}
			for sf, _ in shard_set {
				hdrs[sf] = read_safetensors_header(sf)!
			}
			return SafeTensorsStore{
				tensor_to_file: t2f
				headers: hdrs
			}
		}
		// Fallback: single model.safetensors inside directory
		single := os.join_path(path, 'model.safetensors')
		if !os.exists(single) {
			return error('safetensors: neither model.safetensors.index.json nor model.safetensors in ${path}')
		}
		h := read_safetensors_header(single)!
		hdrs[single] = h
		for tname, _ in h.tensors {
			t2f[tname] = single
		}
		return SafeTensorsStore{
			tensor_to_file: t2f
			headers: hdrs
		}
	}
	h := read_safetensors_header(path)!
	hdrs[path] = h
	for tname, _ in h.tensors {
		t2f[tname] = path
	}
	return SafeTensorsStore{
		tensor_to_file: t2f
		headers: hdrs
	}
}

pub fn (s SafeTensorsStore) has_tensor(name string) bool {
	return name in s.tensor_to_file
}

pub fn (s SafeTensorsStore) tensor_names() []string {
	mut names := s.tensor_to_file.keys()
	names.sort()
	return names
}

pub fn (s SafeTensorsStore) tensor_shape(name string) ![]int {
	fpath := s.tensor_to_file[name] or { return error('safetensors: tensor "${name}" not in store') }
	hdr := s.headers[fpath] or { return error('safetensors: header missing for ${fpath}') }
	meta := hdr.tensors[name] or { return error('safetensors: meta missing for ${name}') }
	return meta.shape
}

pub fn (s SafeTensorsStore) tensor_dtype(name string) !string {
	fpath := s.tensor_to_file[name] or { return error('safetensors: tensor "${name}" not in store') }
	hdr := s.headers[fpath] or { return error('safetensors: header missing for ${fpath}') }
	meta := hdr.tensors[name] or { return error('safetensors: meta missing for ${name}') }
	return meta.dtype
}

pub fn (s SafeTensorsStore) read_tensor_2d(name string) !Tensor2D {
	fpath := s.tensor_to_file[name] or { return error('safetensors: tensor "${name}" not in store') }
	hdr := s.headers[fpath] or { return error('safetensors: header missing for ${fpath}') }
	return read_tensor_2d(fpath, hdr, name)
}

pub fn (s SafeTensorsStore) read_tensor_1d(name string) ![]f32 {
	fpath := s.tensor_to_file[name] or { return error('safetensors: tensor "${name}" not in store') }
	hdr := s.headers[fpath] or { return error('safetensors: header missing for ${fpath}') }
	return read_tensor_1d(fpath, hdr, name)
}

pub fn (s SafeTensorsStore) read_tensor_nd(name string) !([]int, []f32) {
	fpath := s.tensor_to_file[name] or { return error('safetensors: tensor "${name}" not in store') }
	hdr := s.headers[fpath] or { return error('safetensors: header missing for ${fpath}') }
	meta := hdr.tensors[name] or { return error('safetensors: meta missing for ${name}') }
	count_u64 := checked_tensor_count(meta.shape)!
	bpe := dtype_byte_width(meta.dtype)!
	if count_u64 > u64(0x7fffffff) / bpe {
		return error('safetensors: byte length overflow for ${name}')
	}
	raw := s.read_tensor_bytes(name)!
	if u64(raw.len) != count_u64 * bpe {
		return error('safetensors: raw length mismatch for ${name} (got ${raw.len}, expected ${count_u64 * bpe})')
	}
	n := int(count_u64)
	mut out := []f32{len: n}
	if meta.dtype == 'F32' {
		for i in 0 .. n {
			out[i] = math.f32_from_bits(binary.little_endian_u32(raw[i * 4..i * 4 + 4]))
		}
	} else if meta.dtype == 'BF16' {
		for i in 0 .. n {
			bf := u32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
			out[i] = math.f32_from_bits(bf << 16)
		}
	} else if meta.dtype == 'F16' {
		for i in 0 .. n {
			out[i] = f16_to_f32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
		}
	} else {
		return error('safetensors: unsupported float dtype ${meta.dtype} for ${name}')
	}
	return meta.shape.clone(), out
}

pub fn (s SafeTensorsStore) read_tensor_bf16_u16(name string) !([]int, []u16) {
	fpath := s.tensor_to_file[name] or { return error('safetensors: tensor "${name}" not in store') }
	hdr := s.headers[fpath] or { return error('safetensors: header missing for ${fpath}') }
	meta := hdr.tensors[name] or { return error('safetensors: meta missing for ${name}') }
	count_u64 := checked_tensor_count(meta.shape)!
	bpe := dtype_byte_width(meta.dtype)!
	if count_u64 > u64(0x7fffffff) / bpe {
		return error('safetensors: byte length overflow for ${name}')
	}
	raw := s.read_tensor_bytes(name)!
	if u64(raw.len) != count_u64 * bpe {
		return error('safetensors: raw length mismatch for ${name} (got ${raw.len}, expected ${count_u64 * bpe})')
	}
	n := int(count_u64)
	mut out := []u16{len: n}
	if meta.dtype == 'BF16' {
		for i in 0 .. n {
			out[i] = u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
		}
	} else if meta.dtype == 'F32' {
		for i in 0 .. n {
			bits := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
			out[i] = f32_bits_to_bf16_rne(bits)
		}
	} else if meta.dtype == 'F16' {
		for i in 0 .. n {
			v := f16_to_f32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
			bits := math.f32_bits(v)
			out[i] = f32_bits_to_bf16_rne(bits)
		}
	} else {
		return error('safetensors: unsupported dtype ${meta.dtype} for ${name}')
	}
	return meta.shape.clone(), out
}

pub fn (s SafeTensorsStore) read_tensor_bytes(name string) ![]u8 {
	fpath := s.tensor_to_file[name] or { return error('safetensors: tensor "${name}" not in store') }
	hdr := s.headers[fpath] or { return error('safetensors: header missing for ${fpath}') }
	meta := hdr.tensors[name] or { return error('safetensors: meta missing for ${name}') }
	if meta.end < meta.start {
		return error('safetensors: invalid data_offsets for ${name}')
	}
	span := meta.end - meta.start
	if span > u64(0x7fffffff) {
		return error('safetensors: tensor byte span exceeds int limit for ${name}: ${span}')
	}
	max_u64 := ~u64(0)
	if hdr.header_len > max_u64 - 8 || meta.start > max_u64 - (8 + hdr.header_len) {
		return error('safetensors: file offset overflow for ${name}')
	}
	byte_len := int(span)
	mut f := os.open(fpath)!
	defer {
		f.close()
	}
	offset := 8 + hdr.header_len + meta.start
	mut raw := []u8{len: byte_len}
	rn := f.read_bytes_into(offset, mut raw)!
	if rn != byte_len {
		return error('safetensors: short raw byte read for ${name}')
	}
	return raw
}

pub fn write_safetensors_bf16(path string, tensors map[string]TensorSpec) ! {
	dir := os.dir(path)
	if dir.len > 0 && !os.exists(dir) {
		os.mkdir_all(dir)!
	}
	mut keys := tensors.keys()
	keys.sort()
	mut offset := u64(0)
	mut parts := []string{cap: keys.len}
	for k in keys {
		spec := tensors[k]
		use_bf16 := spec.shape.len == 2
		dt := if use_bf16 { 'BF16' } else { 'F32' }
		bpe := if use_bf16 { u64(2) } else { u64(4) }
		byte_len := u64(spec.data.len) * bpe
		mut shape_strs := []string{cap: spec.shape.len}
		for d in spec.shape {
			shape_strs << d.str()
		}
		k_json := json2.encode(k)
		parts << '${k_json}:{"dtype":"${dt}","shape":[${shape_strs.join(",")}],"data_offsets":[${offset},${offset + byte_len}]}'
		offset += byte_len
	}
	hdr_json := '{${parts.join(",")}}'
	hdr_bytes := hdr_json.bytes()
	mut f := os.create(path)!
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	f.write(len_buf)!
	f.write(hdr_bytes)!
	for k in keys {
		spec := tensors[k]
		if spec.shape.len == 2 {
			mut buf := []u8{len: spec.data.len * 2}
			for i, v in spec.data {
				bits := math.f32_bits(v)
				// Round-to-nearest-even f32 -> bf16 (preserving NaN/Inf)
				bf := f32_bits_to_bf16_rne(bits)
				buf[i * 2] = u8(bf & 0xff)
				buf[i * 2 + 1] = u8((bf >> 8) & 0xff)
			}
			f.write(buf)!
		} else {
			mut buf := []u8{len: spec.data.len * 4}
			for i, v in spec.data {
				bits := math.f32_bits(v)
				buf[i * 4] = u8(bits & 0xff)
				buf[i * 4 + 1] = u8((bits >> 8) & 0xff)
				buf[i * 4 + 2] = u8((bits >> 16) & 0xff)
				buf[i * 4 + 3] = u8((bits >> 24) & 0xff)
			}
			f.write(buf)!
		}
	}
}

@[inline]
fn f32_bits_to_bf16_rne(bits u32) u16 {
	exp := (bits >> 23) & u32(0xff)
	mant := bits & u32(0x7fffff)
	if exp == u32(0xff) {
		if mant != 0 {
			return u16((bits >> 16) | u32(0x0040))
		}
		return u16(bits >> 16)
	}
	return u16((bits + u32(0x7fff) + ((bits >> 16) & u32(1))) >> 16)
}

pub fn write_safetensors_index(path string, weight_map map[string]string) ! {
	mut keys := weight_map.keys()
	keys.sort()
	mut parts := []string{cap: keys.len}
	for k in keys {
		k_json := json2.encode(k)
		v_json := json2.encode(weight_map[k])
		parts << '${k_json}:${v_json}'
	}
	body := '{"metadata":{},"weight_map":{${parts.join(",")}}}'
	os.write_file(path, body)!
}

pub struct QuantColumnSeekOffset {
pub:
	byte_offset   u64
	block_index   u64
	elem_in_block u32
	block_bytes   u32
}

// Compute the exact byte offset and intra-block element index for a single column
// inside a row-major quantized tensor without decoding surrounding blocks.
pub fn calc_quant_column_block_offset(tensor_base_offset u64, row_idx u64, col_idx u64, cols_per_row u64, block_size u32, type_bytes u32) !QuantColumnSeekOffset {
	if block_size == 0 || type_bytes == 0 {
		return error('calc_quant_column_block_offset: block_size (${block_size}) and type_bytes (${type_bytes}) must be non-zero')
	}
	bs_u64 := u64(block_size)
	tb_u64 := u64(type_bytes)
	if cols_per_row == 0 || cols_per_row % bs_u64 != 0 {
		return error('calc_quant_column_block_offset: cols_per_row (${cols_per_row}) must be a positive multiple of block_size (${block_size})')
	}
	if col_idx >= cols_per_row {
		return error('calc_quant_column_block_offset: col_idx ${col_idx} >= cols_per_row ${cols_per_row}')
	}
	blocks_per_row := cols_per_row / bs_u64
	block_in_row := col_idx / bs_u64
	elem_in_block := u32(col_idx % bs_u64)
	max_u64 := ~u64(0)
	if row_idx > max_u64 / blocks_per_row {
		return error('calc_quant_column_block_offset: row block index overflow')
	}
	row_blocks := row_idx * blocks_per_row
	if row_blocks > max_u64 - block_in_row {
		return error('calc_quant_column_block_offset: global block index overflow')
	}
	global_block := row_blocks + block_in_row
	if global_block > max_u64 / tb_u64 {
		return error('calc_quant_column_block_offset: byte span overflow')
	}
	rel_bytes := global_block * tb_u64
	if tensor_base_offset > max_u64 - rel_bytes {
		return error('calc_quant_column_block_offset: absolute byte offset overflow')
	}
	return QuantColumnSeekOffset{
		byte_offset:   tensor_base_offset + rel_bytes
		block_index:   global_block
		elem_in_block: elem_in_block
		block_bytes:   type_bytes
	}
}
