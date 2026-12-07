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

pub struct TensorLoc {
pub:
	shard_idx   int
	shard_path  string
	data_offset u64
	meta        TensorMeta
}

pub enum QuantFormat {
	fp16
	bf16
	fp8_e4m3
	exl3
	nvfp4
}

pub struct QuantTensorDesc {
pub:
	base_name       string
	fmt             QuantFormat
	weight          TensorLoc
	scales          ?TensorLoc
	suh             ?TensorLoc
	svh             ?TensorLoc
	global_scale    f32 = 1.0
	bits_per_weight int = 16
	codebook_id     int
}

pub struct ModelConfig {
pub:
	arch                    string
	model_type              string
	num_hidden_layers       int
	num_attention_heads     int
	num_key_value_heads     int
	head_dim                int
	rotary_dim              int
	hidden_size             int
	intermediate_size       int
	moe_intermediate_size   int
	num_experts             int
	num_experts_per_tok     int
	full_attention_interval int = 4
	linear_num_key_heads    int
	linear_num_value_heads  int
	linear_key_head_dim     int
	linear_value_head_dim   int
	vocab_size              int
	max_position_embeddings int
	rms_norm_eps            f32 = 1e-6
	rope_theta              f32 = 1000000.0
	partial_rotary_factor   f32 = 1.0
	mtp_num_hidden_layers   int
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
	file_open     bool
	fd            os.File
	hot_cache     map[u32][]u8
	hot_freq      map[u32]u32
	hot_tick      map[u32]u64
	vram_hot_ptrs map[u32]voidptr
	tick          u64
	markov_counts map[u32]map[u32]u32
	markov_top    map[u32][]u32
	hot_hits      u64
	vram_hits     u64
	disk_reads    u64
	evictions     u64
	prefetched    u64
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
	head_dim := (tc['head_dim'] or { json2.Any(0) }).int()
	partial_rot := (tc['partial_rotary_factor'] or { json2.Any(1.0) }).f32()
	rot_dim := if head_dim > 0 {
		int(f32(head_dim) * partial_rot)
	} else {
		0
	}
	rms_eps := (tc['rms_norm_eps'] or { json2.Any(1e-6) }).f32()
	rope_theta := (tc['rope_theta'] or { json2.Any(1000000.0) }).f32()
	fai := (tc['full_attention_interval'] or { json2.Any(4) }).int()
	return ModelConfig{
		arch: arch
		model_type: model_type
		num_hidden_layers: (tc['num_hidden_layers'] or { json2.Any(0) }).int()
		num_attention_heads: (tc['num_attention_heads'] or { json2.Any(0) }).int()
		num_key_value_heads: (tc['num_key_value_heads'] or { json2.Any(0) }).int()
		head_dim: head_dim
		rotary_dim: if rot_dim > 0 { rot_dim } else { head_dim }
		hidden_size: (tc['hidden_size'] or { json2.Any(0) }).int()
		intermediate_size: (tc['intermediate_size'] or { json2.Any(0) }).int()
		moe_intermediate_size: (tc['moe_intermediate_size'] or { json2.Any(0) }).int()
		num_experts: (tc['num_experts'] or { json2.Any(0) }).int()
		num_experts_per_tok: (tc['num_experts_per_tok'] or { json2.Any(0) }).int()
		full_attention_interval: if fai > 0 { fai } else { 4 }
		linear_num_key_heads: (tc['linear_num_key_heads'] or { json2.Any(0) }).int()
		linear_num_value_heads: (tc['linear_num_value_heads'] or { json2.Any(0) }).int()
		linear_key_head_dim: (tc['linear_key_head_dim'] or { json2.Any(0) }).int()
		linear_value_head_dim: (tc['linear_value_head_dim'] or { json2.Any(0) }).int()
		vocab_size: (tc['vocab_size'] or { json2.Any(0) }).int()
		max_position_embeddings: (tc['max_position_embeddings'] or { json2.Any(0) }).int()
		rms_norm_eps: if rms_eps > 0 { rms_eps } else { f32(1e-6) }
		rope_theta: if rope_theta > 1.0 { rope_theta } else { f32(1000000.0) }
		partial_rotary_factor: if partial_rot > 0.0 { partial_rot } else { f32(1.0) }
		mtp_num_hidden_layers: (tc['mtp_num_hidden_layers'] or { json2.Any(0) }).int()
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

pub fn (m &ModelManifest) build_tensor_index() map[string]TensorLoc {
	mut idx := map[string]TensorLoc{}
	for si, s in m.shards {
		for name, meta in s.tensors {
			idx[name] = TensorLoc{
				shard_idx: si
				shard_path: s.path
				data_offset: s.data_offset
				meta: meta
			}
		}
	}
	return idx
}

pub fn (m &ModelManifest) find_tensor(name string) ?TensorLoc {
	for si, s in m.shards {
		if meta := s.tensors[name] {
			return TensorLoc{
				shard_idx: si
				shard_path: s.path
				data_offset: s.data_offset
				meta: meta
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
					shard_idx: si
					shard_path: s.path
					data_offset: s.data_offset
					meta: meta
				}
			}
		}
	}
	return out
}

pub fn read_tensor_loc_bytes(loc TensorLoc) ![]u8 {
	if loc.meta.length == 0 {
		return []u8{}
	}
	mut f := os.open(loc.shard_path)!
	defer {
		f.close()
	}
	buf := f.read_bytes_at(int(loc.meta.length), loc.data_offset + loc.meta.offset)
	if u64(buf.len) < loc.meta.length {
		return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${loc.meta.length}')
	}
	return buf
}

pub fn (m &ModelManifest) read_tensor_bytes(name string) ![]u8 {
	loc := m.find_tensor(name) or { return error('tensor not found: ${name}') }
	return read_tensor_loc_bytes(loc)
}

pub fn (m &ModelManifest) resolve_quant_tensor(base_name string) ?QuantTensorDesc {
	// 1. Check EXL3 trellis naming (.trellis / .q_weight + .scales / .suh / .svh)
	if w := m.find_tensor('${base_name}.trellis') {
		raw_b := if w.meta.shape.len >= 3 { int(w.meta.shape[2]) } else { 64 }
		bpw := if raw_b > 16 && raw_b % 16 == 0 { raw_b / 16 } else { raw_b }
		return QuantTensorDesc{
			base_name: base_name
			fmt: .exl3
			weight: w
			scales: m.find_tensor('${base_name}.scales')
			suh: m.find_tensor('${base_name}.suh')
			svh: m.find_tensor('${base_name}.svh')
			bits_per_weight: if bpw > 0 && bpw <= 16 { bpw } else { 4 }
			codebook_id: 1
		}
	}
	if w := m.find_tensor('${base_name}.q_weight') {
		return QuantTensorDesc{
			base_name: base_name
			fmt: .exl3
			weight: w
			scales: m.find_tensor('${base_name}.scales')
			suh: m.find_tensor('${base_name}.suh')
			svh: m.find_tensor('${base_name}.svh')
			bits_per_weight: 4
			codebook_id: 1
		}
	}
	// 2. Check NVFP4 naming (.weight_packed + .weight_scale + optional .weight_global_scale)
	if w := m.find_tensor('${base_name}.weight_packed') {
		mut g_scale := f32(1.0)
		if gs_loc := m.find_tensor('${base_name}.weight_global_scale') {
			if raw := read_tensor_loc_bytes(gs_loc) {
				if raw.len >= 4 {
					bits := binary.little_endian_u32(raw[..4])
					g_scale = *unsafe { &f32(&bits) }
				}
			}
		}
		return QuantTensorDesc{
			base_name: base_name
			fmt: .nvfp4
			weight: w
			scales: m.find_tensor('${base_name}.weight_scale')
			global_scale: g_scale
			bits_per_weight: 4
		}
	}
	// 3. Check standard unquantized or FP8 weight
	if w := m.find_tensor('${base_name}.weight') {
		fmt := match w.meta.dtype {
			'BF16' { QuantFormat.bf16 }
			'F8_E4M3' { QuantFormat.fp8_e4m3 }
			else { QuantFormat.fp16 }
		}
		return QuantTensorDesc{
			base_name: base_name
			fmt: fmt
			weight: w
			scales: m.find_tensor('${base_name}.weight_scale_inv')
		}
	}
	return none
}

pub fn new_ple_table(file_path string, data_offset u64, hot_rows_cap int, markov_active bool) PleTable {
	mut f := os.open(file_path) or { os.File{} }
	return PleTable{
		file_path: file_path
		data_offset: data_offset
		hot_rows_cap: hot_rows_cap
		markov_active: markov_active
		file_open: os.is_file(file_path)
		fd: f
		hot_cache: map[u32][]u8{}
		hot_freq: map[u32]u32{}
		hot_tick: map[u32]u64{}
		vram_hot_ptrs: map[u32]voidptr{}
		markov_counts: map[u32]map[u32]u32{}
		markov_top: map[u32][]u32{}
	}
}

pub fn (mut p PleTable) close() {
	if p.file_open {
		p.fd.close()
		p.file_open = false
	}
}

struct MarkovPair {
	cnt u32
	tok u32
}

pub fn (mut p PleTable) update_markov(prev_tok u32, next_tok u32) {
	if !p.markov_active {
		return
	}
	mut cmap := if prev_tok in p.markov_counts {
		unsafe { p.markov_counts[prev_tok].clone() }
	} else {
		map[u32]u32{}
	}
	cmap[next_tok] = (cmap[next_tok] or { u32(0) }) + 1
	p.markov_counts[prev_tok] = cmap.clone()

	// Recompute top-4 highest-frequency successors
	mut pairs := []MarkovPair{cap: cmap.len}
	for tok, cnt in cmap {
		pairs << MarkovPair{
			cnt: cnt
			tok: tok
		}
	}
	pairs.sort_with_compare(fn (a &MarkovPair, b &MarkovPair) int {
		if a.cnt > b.cnt {
			return -1
		}
		if a.cnt < b.cnt {
			return 1
		}
		if a.tok < b.tok {
			return -1
		}
		if a.tok > b.tok {
			return 1
		}
		return 0
	})
	limit := if pairs.len < 4 { pairs.len } else { 4 }
	mut top := []u32{cap: limit}
	for i := 0; i < limit; i++ {
		top << pairs[i].tok
	}
	p.markov_top[prev_tok] = top
}

pub fn (p &PleTable) predict_top4(prev_tok u32) []u32 {
	return p.markov_top[prev_tok] or { []u32{} }
}

pub fn (mut p PleTable) is_vram_hot(tok_id u32) bool {
	return tok_id in p.vram_hot_ptrs
}

pub fn (mut p PleTable) promote_to_vram_hot(tok_id u32, dev_ptr voidptr) {
	if dev_ptr != unsafe { nil } {
		p.vram_hot_ptrs[tok_id] = dev_ptr
	}
}

fn (mut p PleTable) evict_lru_one() {
	if p.hot_cache.len == 0 {
		return
	}
	mut victim := u32(0)
	mut min_tick := u64(0xFFFFFFFFFFFFFFFF)
	mut found := false
	for k, _ in p.hot_cache {
		t := p.hot_tick[k] or { u64(0) }
		if !found || t < min_tick {
			min_tick = t
			victim = k
			found = true
		}
	}
	if found {
		p.hot_cache.delete(victim)
		p.hot_tick.delete(victim)
		p.hot_freq.delete(victim)
		p.evictions++
	}
}

pub fn (mut p PleTable) read_row_bytes(rel_offset u64, nbytes int) ![]u8 {
	if !p.file_open {
		p.fd = os.open(p.file_path)!
		p.file_open = true
	}
	buf := p.fd.read_bytes_at(nbytes, p.data_offset + rel_offset)
	if buf.len < nbytes {
		return error('short pread on ${p.file_path}: got ${buf.len}/${nbytes}')
	}
	p.disk_reads++
	return buf
}

pub fn (mut p PleTable) fetch_token_row(tok_id u32, row_bytes int) ![]u8 {
	p.tick++
	if tok_id in p.vram_hot_ptrs {
		p.vram_hits++
	}
	if cached := p.hot_cache[tok_id] {
		p.hot_hits++
		p.hot_freq[tok_id] = (p.hot_freq[tok_id] or { u32(0) }) + 1
		p.hot_tick[tok_id] = p.tick
		return cached
	}
	buf := p.read_row_bytes(u64(tok_id) * u64(row_bytes), row_bytes)!
	if p.hot_rows_cap > 0 {
		for p.hot_cache.len >= p.hot_rows_cap {
			p.evict_lru_one()
		}
		p.hot_cache[tok_id] = buf
		p.hot_freq[tok_id] = 1
		p.hot_tick[tok_id] = p.tick
	}
	return buf
}

pub fn (mut p PleTable) prefetch_next(prev_tok u32, row_bytes int) int {
	if !p.markov_active || !p.file_open || row_bytes <= 0 {
		return 0
	}
	preds := p.predict_top4(prev_tok)
	mut loaded := 0
	for tok in preds {
		if tok in p.hot_cache || tok in p.vram_hot_ptrs {
			continue
		}
		_ = p.fetch_token_row(tok, row_bytes) or { continue }
		p.prefetched++
		loaded++
	}
	return loaded
}
