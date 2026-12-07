module loader

import encoding.binary
import json2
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

pub struct ModelConfig {
pub:
	arch                    string
	model_type              string
	num_hidden_layers       int
	num_key_value_heads     int
	head_dim                int
	max_position_embeddings int
}

pub struct ModelManifest {
pub:
	dir         string
	cfg         ModelConfig
	shards      []SafetensorsFile
	total_bytes u64
	ple_path    string
}

pub struct PleTable {
pub:
	file_path     string
	data_offset   u64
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
	hdr_len := binary.little_endian_u64(hdr_len_buf)
	if hdr_len == 0 || hdr_len > 128 * 1024 * 1024 {
		return error('invalid safetensors header length ${hdr_len}: ${path}')
	}
	mut json_buf := []u8{len: int(hdr_len)}
	read_n := f.read(mut json_buf)!
	if read_n < int(hdr_len) {
		return error('incomplete safetensors header json: ${path}')
	}
	raw := json2.decode[json2.Any](json_buf.bytestr())!
	obj := raw.as_map()
	mut tensors := map[string]TensorMeta{}
	for k, v in obj {
		if k == '__metadata__' {
			continue
		}
		tm := v.as_map()
		dtype := tm['dtype'] or { json2.Any('') }.str()
		shape_arr := tm['shape'] or { json2.Any([]json2.Any{}) }.as_array()
		mut shape := []i64{cap: shape_arr.len}
		for s in shape_arr {
			shape << s.i64()
		}
		offs := tm['data_offsets'] or { json2.Any([]json2.Any{}) }.as_array()
		if offs.len < 2 {
			continue
		}
		start := offs[0].u64()
		end := offs[1].u64()
		tensors[k] = TensorMeta{
			name: k
			dtype: dtype
			shape: shape
			offset: start
			length: if end >= start { end - start } else { 0 }
		}
	}
	return SafetensorsFile{
		path: path
		header_size: hdr_len
		data_offset: 8 + hdr_len
		tensors: tensors
	}
}

pub fn load_model_config(dir string) !ModelConfig {
	cfg_path := os.join_path(dir, 'config.json')
	txt := os.read_file(cfg_path)!
	root := json2.decode[json2.Any](txt)!.as_map()
	archs := root['architectures'] or { json2.Any([]json2.Any{}) }.as_array()
	arch := if archs.len > 0 { archs[0].str() } else { 'unknown' }
	model_type := root['model_type'] or { json2.Any('unknown') }.str()
	tc := if 'text_config' in root { root['text_config'] or { json2.Any(root) }.as_map() } else { root }
	return ModelConfig{
		arch: arch
		model_type: model_type
		num_hidden_layers: (tc['num_hidden_layers'] or { json2.Any(0) }).int()
		num_key_value_heads: (tc['num_key_value_heads'] or { json2.Any(0) }).int()
		head_dim: (tc['head_dim'] or { json2.Any(0) }).int()
		max_position_embeddings: (tc['max_position_embeddings'] or { json2.Any(0) }).int()
	}
}

pub fn load_model_manifest(dir string) !ModelManifest {
	cfg := load_model_config(dir)!
	entries := os.ls(dir)!
	mut names := []string{}
	for e in entries {
		if e.ends_with('.safetensors') {
			names << e
		}
	}
	names.sort()
	mut shards := []SafetensorsFile{cap: names.len}
	mut total_bytes := u64(0)
	mut ple_path := ''
	for name in names {
		full := os.join_path(dir, name)
		st := open_safetensors_header(full)!
		total_bytes += os.file_size(full)
		if name == 'ngram_embedding.safetensors' {
			ple_path = full
		}
		shards << st
	}
	return ModelManifest{
		dir: dir
		cfg: cfg
		shards: shards
		total_bytes: total_bytes
		ple_path: ple_path
	}
}

pub fn new_ple_table(file_path string, data_offset u64, hot_rows_cap int, markov_active bool) PleTable {
	return PleTable{
		file_path: file_path
		data_offset: data_offset
		hot_rows_cap: hot_rows_cap
		markov_active: markov_active
	}
}

pub fn (mut p PleTable) read_row_bytes(rel_offset u64, nbytes int) ![]u8 {
	mut f := os.open(p.file_path)!
	defer {
		f.close()
	}
	buf := f.read_bytes_at(nbytes, p.data_offset + rel_offset)
	if buf.len < nbytes {
		return error('short pread on ${p.file_path}: got ${buf.len}/${nbytes}')
	}
	p.disk_reads++
	return buf
}
