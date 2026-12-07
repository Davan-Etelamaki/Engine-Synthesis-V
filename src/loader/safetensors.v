module loader

import os

pub struct TensorMeta {
pub:
	name   string
	dtype  string
	shape  []i64
	offset u64
	length u64
}

pub struct SafetensorsFile {
pub:
	path        string
	header_size u64
	data_offset u64
	tensors     map[string]TensorMeta
}

pub struct PleTable {
pub:
	file_path     string
	hot_rows_cap  int
	markov_active bool
pub mut:
	hot_hits   u64
	disk_reads u64
}

pub fn open_safetensors_header(path string) !SafetensorsFile {
	mut f := os.open(path)!
	defer {
		f.close()
	}
	mut hdr_len_buf := []u8{len: 8}
	n := f.read(mut hdr_len_buf)!
	if n < 8 {
		return error('truncated safetensors header: ${path}')
	}
	mut hdr_len := u64(0)
	for i := 0; i < 8; i++ {
		hdr_len |= u64(hdr_len_buf[i]) << u64(8 * i)
	}
	return SafetensorsFile{
		path: path
		header_size: hdr_len
		data_offset: 8 + hdr_len
		tensors: map[string]TensorMeta{}
	}
}

pub fn new_ple_table(file_path string, hot_rows_cap int, markov_active bool) PleTable {
	return PleTable{
		file_path: file_path
		hot_rows_cap: hot_rows_cap
		markov_active: markov_active
	}
}
