module sys

import encoding.binary
import math

// Binary KLD reference logprob persistence extracted from truth/truth.v.

const kld_ref_magic = 'ESKLD001'
const kld_max_file_bytes = u64(0x7fffffff)

pub fn write_kld_ref_bin(path string, eval_ids []u32, vocab_size int, logprobs_rows [][]f64) ! {
	if vocab_size <= 0 {
		return error('write_kld_ref_bin: vocab_size must be positive, got ${vocab_size}')
	}
	for ri, row in logprobs_rows {
		if row.len != vocab_size {
			return error('write_kld_ref_bin: row ${ri} len ${row.len} != vocab_size ${vocab_size}')
		}
	}
	header_bytes := u64(20)
	if u64(eval_ids.len) > (kld_max_file_bytes - header_bytes) / u64(4) {
		return error('write_kld_ref_bin: eval_ids byte length overflows limit')
	}
	ids_bytes := u64(eval_ids.len) * u64(4)
	if u64(vocab_size) > kld_max_file_bytes / u64(4) {
		return error('write_kld_ref_bin: vocab row byte length overflows limit')
	}
	row_bytes := u64(vocab_size) * u64(4)
	rem_bytes := kld_max_file_bytes - (header_bytes + ids_bytes)
	if u64(logprobs_rows.len) > rem_bytes / row_bytes {
		return error('write_kld_ref_bin: total payload size overflows 2 GiB - 1 limit')
	}
	total_bytes := header_bytes + ids_bytes + u64(logprobs_rows.len) * row_bytes
	mut buf := []u8{cap: int(total_bytes)}
	buf << kld_ref_magic.bytes()
	mut tmp4 := []u8{len: 4}
	binary.little_endian_put_u32(mut tmp4, u32(eval_ids.len))
	buf << tmp4
	binary.little_endian_put_u32(mut tmp4, u32(vocab_size))
	buf << tmp4
	binary.little_endian_put_u32(mut tmp4, u32(logprobs_rows.len))
	buf << tmp4
	for tid in eval_ids {
		binary.little_endian_put_u32(mut tmp4, tid)
		buf << tmp4
	}
	for row in logprobs_rows {
		for i := 0; i < vocab_size; i++ {
			binary.little_endian_put_u32(mut tmp4, math.f32_bits(f32(row[i])))
			buf << tmp4
		}
	}
	write_atomic_exclusive(path, buf, 'kld_ref_io')!
}

pub fn read_kld_ref_bin(path string) !([]u32, int, [][]f64) {
	data := read_all_regular_safe(path, 'kld_ref_io')!
	if data.len < 20 || data[0..8].bytestr() != kld_ref_magic {
		return error('invalid KLD reference file header: ${path}')
	}
	n_ids_u32 := binary.little_endian_u32(data[8..12])
	vocab_u32 := binary.little_endian_u32(data[12..16])
	n_rows_u32 := binary.little_endian_u32(data[16..20])
	mut pos := 20
	if vocab_u32 == 0 || u64(n_ids_u32) > u64(0x7fffffff) || u64(vocab_u32) > u64(0x7fffffff)
		|| u64(n_rows_u32) > u64(0x7fffffff)
		|| u64(n_ids_u32) > u64(data.len - pos) / 4 {
		return error('truncated or invalid KLD reference header: ${path}')
	}
	n_ids := int(n_ids_u32)
	vocab_size := int(vocab_u32)
	n_rows := int(n_rows_u32)
	mut eval_ids := []u32{cap: n_ids}
	for _ in 0 .. n_ids {
		eval_ids << binary.little_endian_u32(data[pos..pos + 4])
		pos += 4
	}
	rem_floats := u64(data.len - pos) / 4
	if u64(n_rows) > rem_floats / u64(vocab_size) {
		return error('truncated KLD reference rows: ${path}')
	}
	mut rows := [][]f64{cap: n_rows}
	for _ in 0 .. n_rows {
		mut row := []f64{len: vocab_size}
		for i := 0; i < vocab_size; i++ {
			bits := binary.little_endian_u32(data[pos..pos + 4])
			row[i] = f64(math.f32_from_bits(bits))
			pos += 4
		}
		rows << row
	}
	return eval_ids, vocab_size, rows
}
