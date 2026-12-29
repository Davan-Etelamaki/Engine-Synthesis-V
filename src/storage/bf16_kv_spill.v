module storage

import math
import os
import sys

pub const bf16_kv_spill_magic = 'ESBF16KV'
const bf16_kv_spill_version = u32(1)
const bf16_kv_spill_min_header = 8 + 4 + 4 + 4 + 4 + 4 + 8 + 4 // magic+ver+rows+cols+mfp_len+cfp_len+plen+crc

pub struct Bf16KvSpillMeta {
pub:
	rows             int
	cols             int
	payload_bytes    u64
	fp32_equiv_bytes u64
	crc32            u32
	model_fp         string
	ctx_fp           string
}

pub struct Bf16KvSpillData {
pub:
	meta          Bf16KvSpillMeta
	fp32_values   []f32
	row_l2_norms  []f32
	total_l2_norm f64
}

@[inline]
fn f32_to_bf16_rne(v f32) u16 {
	bits := math.f32_bits(v)
	// Preserve NaN as quiet NaN in BF16.
	if (bits & u32(0x7f800000)) == u32(0x7f800000) && (bits & u32(0x007fffff)) != 0 {
		return u16((bits >> 16) | u32(0x0040))
	}
	lsb := (bits >> 16) & u32(1)
	rounded := bits + u32(0x7fff) + lsb
	return u16(rounded >> 16)
}

@[inline]
fn bf16_u16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

// Atomic .tmp + fsync + rename BF16 KV/gist spill writer with magic header,
// CRC32C checksum, and model+ctx fingerprints (~50% payload reduction vs FP32).
pub fn write_bf16_kv_spill_atomic(path string, model_fp string, ctx_fp string, rows int, cols int, fp32_data []f32) !Bf16KvSpillMeta {
	if path.len == 0 || model_fp.len == 0 || ctx_fp.len == 0 {
		return error('write_bf16_kv_spill_atomic: path, model_fp, and ctx_fp must be non-empty')
	}
	if rows <= 0 || cols <= 0 {
		return error('write_bf16_kv_spill_atomic: rows (${rows}) and cols (${cols}) must be positive')
	}
	rows_u := u64(rows)
	cols_u := u64(cols)
	max_i32 := u64(0x7fffffff)
	if rows_u > max_i32 / cols_u {
		return error('write_bf16_kv_spill_atomic: element count overflow (${rows}x${cols})')
	}
	n_elems := rows_u * cols_u
	if u64(fp32_data.len) != n_elems {
		return error('write_bf16_kv_spill_atomic: fp32_data len ${fp32_data.len} != ${n_elems}')
	}
	if n_elems > max_i32 / u64(2) {
		return error('write_bf16_kv_spill_atomic: payload byte size overflow')
	}
	payload_bytes := n_elems * u64(2)
	fp32_equiv_bytes := n_elems * u64(4)
	mut payload := []u8{len: int(payload_bytes)}
	for i := 0; i < fp32_data.len; i++ {
		if math.is_nan(f64(fp32_data[i])) || math.is_inf(f64(fp32_data[i]), 0) {
			return error('write_bf16_kv_spill_atomic: non-finite element at index ${i}')
		}
		b16 := f32_to_bf16_rne(fp32_data[i])
		payload[i * 2] = u8(b16 & u16(0xff))
		payload[i * 2 + 1] = u8((b16 >> 8) & u16(0xff))
	}
	mut buf := []u8{cap: bf16_kv_spill_min_header + model_fp.len + ctx_fp.len + payload.len}
	buf << bf16_kv_spill_magic.bytes()
	append_u32_le(mut buf, bf16_kv_spill_version)
	append_u32_le(mut buf, u32(rows))
	append_u32_le(mut buf, u32(cols))
	append_u32_le(mut buf, u32(model_fp.len))
	buf << model_fp.bytes()
	append_u32_le(mut buf, u32(ctx_fp.len))
	buf << ctx_fp.bytes()
	append_u64_le(mut buf, payload_bytes)
	crc := crc32c(payload)
	append_u32_le(mut buf, crc)
	buf << payload

	parent := os.dir(path)
	if parent.len > 0 && !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	tmp_path := unique_temp_path(path)
	fd := sys.open_mode(tmp_path, sys.o_rdwr | sys.o_creat | sys.o_excl | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 {
		return error('write_bf16_kv_spill_atomic: failed to open tmp file ${tmp_path} (errno=${sys.last_errno()})')
	}
	wn := pwrite_all(fd, buf.data, buf.len, 0)
	if wn != buf.len {
		if sys.close(fd) != 0 {
			eprintln('[bf16_kv_spill] WARN: close failed on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'bf16_kv_spill_tmp')
		return error('write_bf16_kv_spill_atomic: short write ${wn}/${buf.len} on ${tmp_path}')
	}
	expected_sha := sha256_bytes32(buf)
	verify_cold_readback_sha256(fd, u64(buf.len), expected_sha, false, 'bf16_kv_spill_tmp') or {
		if sys.close(fd) != 0 {
			eprintln('[bf16_kv_spill] WARN: close failed after readback error on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'bf16_kv_spill_tmp')
		return error('write_bf16_kv_spill_atomic: ${err}')
	}
	cl_rc := sys.close(fd)
	if cl_rc != 0 {
		remove_tmp_checked(tmp_path, 'bf16_kv_spill_tmp')
		return error('write_bf16_kv_spill_atomic: close failed on ${tmp_path} (errno=${sys.last_errno()})')
	}
	atomic_install_or_exchange_file(tmp_path, path, 'bf16_kv_spill_tmp') or {
		if os.exists(tmp_path) {
			remove_tmp_checked(tmp_path, 'bf16_kv_spill_tmp')
		}
		return error('write_bf16_kv_spill_atomic: ${err}')
	}
	return Bf16KvSpillMeta{
		rows:             rows
		cols:             cols
		payload_bytes:    payload_bytes
		fp32_equiv_bytes: fp32_equiv_bytes
		crc32:            crc
		model_fp:         model_fp
		ctx_fp:           ctx_fp
	}
}

// Verified BF16 KV/gist spill reader: validates magic, version, model+ctx
// fingerprints, exact payload length, and CRC32C checksum, then decodes BF16->FP32
// and recomputes per-row and total L2 norms on reload.
pub fn read_bf16_kv_spill_verified(path string, expected_model_fp string, expected_ctx_fp string) !Bf16KvSpillData {
	raw := read_bytes_safe_nofollow(path)!
	raw_len := u64(raw.len)
	if raw_len < u64(bf16_kv_spill_min_header) {
		return error('read_bf16_kv_spill_verified: truncated file (${raw.len} B)')
	}
	if raw[0..8].bytestr() != bf16_kv_spill_magic {
		return error('read_bf16_kv_spill_verified: invalid magic')
	}
	ver := read_u32_le(raw, 8)
	if ver != bf16_kv_spill_version {
		return error('read_bf16_kv_spill_verified: unsupported version ${ver}')
	}
	rows_u := u64(read_u32_le(raw, 12))
	cols_u := u64(read_u32_le(raw, 16))
	if rows_u == 0 || cols_u == 0 || rows_u > u64(0x7fffffff) / cols_u {
		return error('read_bf16_kv_spill_verified: invalid dims ${rows_u}x${cols_u}')
	}
	mut pos := u64(20)
	if raw_len - pos < 4 {
		return error('read_bf16_kv_spill_verified: truncated model_fp len')
	}
	mfp_len := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if mfp_len == 0 || mfp_len > raw_len - pos {
		return error('read_bf16_kv_spill_verified: invalid model_fp len ${mfp_len}')
	}
	model_fp := raw[int(pos)..int(pos + mfp_len)].bytestr()
	pos += mfp_len
	if expected_model_fp.len > 0 && model_fp != expected_model_fp {
		return error('read_bf16_kv_spill_verified: model_fp mismatch (${model_fp} != ${expected_model_fp})')
	}
	if raw_len - pos < 4 {
		return error('read_bf16_kv_spill_verified: truncated ctx_fp len')
	}
	cfp_len := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if cfp_len == 0 || cfp_len > raw_len - pos {
		return error('read_bf16_kv_spill_verified: invalid ctx_fp len ${cfp_len}')
	}
	ctx_fp := raw[int(pos)..int(pos + cfp_len)].bytestr()
	pos += cfp_len
	if expected_ctx_fp.len > 0 && ctx_fp != expected_ctx_fp {
		return error('read_bf16_kv_spill_verified: ctx_fp mismatch (${ctx_fp} != ${expected_ctx_fp})')
	}
	if raw_len - pos < 12 {
		return error('read_bf16_kv_spill_verified: truncated payload header')
	}
	payload_bytes := read_u64_le(raw, int(pos))
	pos += 8
	exp_crc := read_u32_le(raw, int(pos))
	pos += 4
	expected_payload := rows_u * cols_u * u64(2)
	if payload_bytes != expected_payload {
		return error('read_bf16_kv_spill_verified: payload_bytes ${payload_bytes} != expected ${expected_payload}')
	}
	if raw_len - pos != payload_bytes {
		return error('read_bf16_kv_spill_verified: remaining bytes ${raw_len - pos} != payload_bytes ${payload_bytes}')
	}
	payload := raw[int(pos)..int(pos + payload_bytes)]
	got_crc := crc32c(payload)
	if got_crc != exp_crc {
		return error('read_bf16_kv_spill_verified: CRC32C mismatch (expected ${exp_crc:08x}, got ${got_crc:08x})')
	}
	rows := int(rows_u)
	cols := int(cols_u)
	n_elems := int(rows_u * cols_u)
	mut fp32_vals := []f32{len: n_elems}
	mut row_norms := []f32{len: rows}
	mut total_sq := 0.0
	for r := 0; r < rows; r++ {
		mut row_sq := 0.0
		base := r * cols
		for c := 0; c < cols; c++ {
			idx := base + c
			b16 := u16(payload[idx * 2]) | (u16(payload[idx * 2 + 1]) << 8)
			v := bf16_u16_to_f32(b16)
			fp32_vals[idx] = v
			row_sq += f64(v) * f64(v)
		}
		row_norms[r] = f32(math.sqrt(row_sq))
		total_sq += row_sq
	}
	return Bf16KvSpillData{
		meta:          Bf16KvSpillMeta{
			rows:             rows
			cols:             cols
			payload_bytes:    payload_bytes
			fp32_equiv_bytes: rows_u * cols_u * u64(4)
			crc32:            exp_crc
			model_fp:         model_fp
			ctx_fp:           ctx_fp
		}
		fp32_values:   fp32_vals
		row_l2_norms:  row_norms
		total_l2_norm: math.sqrt(total_sq)
	}
}
