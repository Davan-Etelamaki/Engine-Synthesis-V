module diffusion

import cuda
import os
import x.json2

// Exl3LinearDesc is the canonical descriptor for a single EXL3 quantized linear
// layer, usable for both per-layer diffusion quantization.json checkpoints and
// standard sharded EXL3 safetensors text-encoder/LLM checkpoints.
pub struct Exl3LinearDesc {
pub:
	name            string
	bits_per_weight int
	codebook_id     int
	in_features     int
	out_features    int
	has_suh         bool
	has_svh         bool
	has_bias        bool
	mcg             bool
	mul1            bool
	trellis_shard   string
	suh_shard       string
	svh_shard       string
	trellis_key     string
	suh_key         string
	svh_key         string
	sha256          string
}

// Exl3ShardedLayout captures all validated EXL3 linear triplets discovered in a
// local sharded safetensors checkpoint directory.
pub struct Exl3ShardedLayout {
pub:
	dir                 string
	layers              []Exl3LinearDesc
	retained_tensors    []string
	total_trellis_bytes u64
	total_shards        int
	index_used          bool
}

struct Exl3TensorLoc {
	shard  string
	key    string
	dtype  string
	shape  []i64
	length u64
}

// exl3_codebook_id maps EXL3 codebook metadata flags to the kernel codebook ID
// expected by es_gemv_exl3_had_f16_scratch (matching src/loader/manifest.v).
// Callers with access to .mul1 tensor bytes should use exl3_codebook_id_from_mul1_bytes
// so mul24 (0x00DCD12D -> codebook_id=5) is distinguished from mul1 (codebook_id=2).
pub fn exl3_codebook_id(mcg bool, mul1 bool) int {
	if mul1 {
		return 2
	}
	if mcg {
		return 1
	}
	return 0
}

// exl3_codebook_id_from_mul1_bytes matches src/loader/manifest.v:272-293, mapping
// 4-byte LE .mul1 selector 0x00DCD12D -> codebook_id=5 (mul24), other .mul1 -> 2 (mul1),
// .mcg -> 1, and neither -> 0. Fails closed on truncated .mul1 payloads.
pub fn exl3_codebook_id_from_mul1_bytes(mcg bool, has_mul1 bool, mul1_bytes []u8) !int {
	if !has_mul1 {
		return if mcg { 1 } else { 0 }
	}
	if mul1_bytes.len < 4 {
		return error('truncated EXL3 codebook selector .mul1: ${mul1_bytes.len}/4 bytes')
	}
	mul_val := u32(mul1_bytes[0]) | (u32(mul1_bytes[1]) << 8) | (u32(mul1_bytes[2]) << 16) | (u32(mul1_bytes[3]) << 24)
	return if mul_val == u32(0x00DCD12D) { 5 } else { 2 }
}

fn exl3_is_f16_dtype(dtype string) bool {
	dt := dtype.trim_space().to_upper()
	return dt == 'F16' || dt == 'FP16' || dt == 'FLOAT16'
}

fn exl3_validate_suh_svh_meta(pfx string, suh &SafetensorsTensorInfo, in_feat int, svh &SafetensorsTensorInfo, out_feat int) ! {
	if !exl3_is_f16_dtype(suh.dtype) {
		return error('EXL3 ${pfx}.suh must have dtype F16, got ${suh.dtype}')
	}
	if !exl3_is_f16_dtype(svh.dtype) {
		return error('EXL3 ${pfx}.svh must have dtype F16, got ${svh.dtype}')
	}
	need_suh := u64(in_feat) * 2
	if suh.length != need_suh {
		return error('EXL3 ${pfx}.suh byte length ${suh.length} != expected ${need_suh} (${in_feat} F16 elements)')
	}
	need_svh := u64(out_feat) * 2
	if svh.length != need_svh {
		return error('EXL3 ${pfx}.svh byte length ${svh.length} != expected ${need_svh} (${out_feat} F16 elements)')
	}
}

fn exl3_read_mul1_codebook_id(path string, hdr &SafetensorsHeader, pfx string, has_mcg bool) !int {
	mul1_key := '${pfx}.mul1'
	mul1_info := hdr.tensors[mul1_key] or {
		return exl3_codebook_id(has_mcg, false)
	}
	if mul1_info.length < 4 {
		return error('truncated EXL3 codebook selector ${mul1_key}: ${mul1_info.length}/4 bytes')
	}
	mut f := os.open(path)!
	defer {
		f.close()
	}
	f.seek(i64(hdr.data_offset + mul1_info.offset), .start)!
	mut raw := []u8{len: 4}
	nread := f.read(mut raw)!
	if nread < 4 {
		return error('truncated read of EXL3 codebook selector ${mul1_key}: ${nread}/4 bytes')
	}
	return exl3_codebook_id_from_mul1_bytes(has_mcg, true, raw)
}

// exl3_scratch_bytes returns the bounded device workspace size in bytes for
// work_x (rows * k_dim FP16) plus w_f16_scratch (k_dim * n_dim FP16).
// Returns 0 if any dimension is non-positive.
pub fn exl3_scratch_bytes(rows int, k_dim int, n_dim int) u64 {
	if rows <= 0 || k_dim <= 0 || n_dim <= 0 {
		return 0
	}
	work_x_bytes := u64(rows) * u64(k_dim) * 2
	w_f16_bytes := u64(k_dim) * u64(n_dim) * 2
	return work_x_bytes + w_f16_bytes
}

fn exl3_valid_bpw(bpw int) bool {
	return (bpw >= 1 && bpw <= 8) || bpw == 103 || bpw == 105 || bpw == 107
}

fn infer_exl3_bpw_from_shape(shape []i64) !int {
	if shape.len < 3 {
		return error('exl3 trellis tensor requires >=3D shape, got ${shape}')
	}
	raw_b := int(shape[2])
	bpw := if raw_b > 16 && raw_b % 16 == 0 {
		raw_b / 16
	} else if raw_b >= 24 && raw_b % 8 == 0 && (raw_b / 8) <= 7 {
		100 + raw_b / 8
	} else {
		raw_b
	}
	if !exl3_valid_bpw(bpw) {
		return error('unrecognized exl3 bits_per_weight=${bpw} (raw_b=${raw_b})')
	}
	return bpw
}

// exl3_manifest_to_descriptors converts a parsed per-layer EXL3 diffusion
// manifest (quantization.json) into canonical Exl3LinearDesc records.
pub fn exl3_manifest_to_descriptors(m &Exl3DiffusionManifest) ![]Exl3LinearDesc {
	if m.layers.len == 0 {
		return error('exl3 manifest has no quantized layers')
	}
	mut out := []Exl3LinearDesc{cap: m.layers.len}
	for entry in m.layers {
		if entry.name.trim_space().len == 0 {
			return error('exl3 manifest layer name must not be empty')
		}
		if entry.in_features <= 0 || entry.out_features <= 0 {
			return error('exl3 layer ${entry.name} has invalid shape ${entry.in_features}x${entry.out_features}')
		}
		if !exl3_valid_bpw(entry.bits) {
			return error('exl3 layer ${entry.name} has unsupported bits_per_weight=${entry.bits}')
		}
		full_shard := if m.dir.len > 0 { os.join_path(m.dir, entry.file) } else { entry.file }
		out << Exl3LinearDesc{
			name:            entry.name
			bits_per_weight: entry.bits
			codebook_id:     exl3_codebook_id(entry.mcg, entry.mul1)
			in_features:     entry.in_features
			out_features:    entry.out_features
			has_suh:         true
			has_svh:         true
			has_bias:        entry.bias
			mcg:             entry.mcg
			mul1:            entry.mul1
			trellis_shard:   full_shard
			suh_shard:       full_shard
			svh_shard:       full_shard
			trellis_key:     '${entry.name}.trellis'
			suh_key:         '${entry.name}.suh'
			svh_key:         '${entry.name}.svh'
			sha256:          entry.sha256
		}
	}
	return out
}

// load_exl3_diffusion_descriptors parses quantization.json in dir, verifies
// referenced files exist (and SHA256 digests when verify_sha256 is true), and
// returns canonical Exl3LinearDesc descriptors.
pub fn load_exl3_diffusion_descriptors(dir string, verify_sha256 bool) !(Exl3DiffusionManifest, []Exl3LinearDesc) {
	manifest := parse_exl3_diffusion_manifest(dir)!
	_ = verify_exl3_manifest_files(&manifest, verify_sha256)!
	descs := exl3_manifest_to_descriptors(&manifest)!
	return manifest, descs
}

fn collect_safetensors_shards(dir string) !([]string, bool) {
	index_path := os.join_path(dir, 'model.safetensors.index.json')
	if os.is_file(index_path) {
		raw := os.read_file(index_path)!
		decoded := json2.decode[json2.Any](raw)!
		if decoded !is map[string]json2.Any {
			return error('invalid safetensors index json: ${index_path}')
		}
		root := decoded.as_map()
		wmap_any := root['weight_map'] or {
			return error('missing weight_map in safetensors index: ${index_path}')
		}
		if wmap_any !is map[string]json2.Any {
			return error('weight_map is not an object in safetensors index: ${index_path}')
		}
		mut seen := map[string]bool{}
		mut shards := []string{}
		for _, val in wmap_any.as_map() {
			rel := val.str()
			validate_manifest_rel_path(rel)!
			if rel !in seen {
				seen[rel] = true
				shards << os.join_path(dir, rel)
			}
		}
		shards.sort()
		if shards.len == 0 {
			return error('safetensors index lists zero shards: ${index_path}')
		}
		return shards, true
	}
	entries := os.ls(dir)!
	mut shards := []string{}
	for name in entries {
		if name.ends_with('.safetensors') {
			full := os.join_path(dir, name)
			if os.is_file(full) {
				shards << full
			}
		}
	}
	shards.sort()
	if shards.len == 0 {
		return error('no .safetensors shards found in ${dir}')
	}
	return shards, false
}

// discover_exl3_sharded_layers inspects safetensors headers in dir (using
// model.safetensors.index.json when present) and pairs every <prefix>.trellis
// tensor with <prefix>.suh and <prefix>.svh. Default-DENY on incomplete triplets,
// duplicate tensor keys, or zero discovered EXL3 layers.
pub fn discover_exl3_sharded_layers(dir string) !Exl3ShardedLayout {
	if dir.trim_space().len == 0 || !os.is_dir(dir) {
		return error('exl3 shard directory does not exist: ${dir}')
	}
	shards, index_used := collect_safetensors_shards(dir)!
	mut all_tensors := map[string]Exl3TensorLoc{}
	mut prefixes := []string{}
	mut prefix_seen := map[string]bool{}
	mut hdr_by_shard := map[string]SafetensorsHeader{}
	for shard_path in shards {
		hdr := read_safetensors_header(shard_path)!
		hdr_by_shard[shard_path] = hdr
		for tname, tinfo in hdr.tensors {
			if tname in all_tensors {
				return error('duplicate tensor key ${tname} across shards')
			}
			all_tensors[tname] = Exl3TensorLoc{
				shard:  shard_path
				key:    tname
				dtype:  tinfo.dtype
				shape:  tinfo.shape.clone()
				length: tinfo.length
			}
			if tname.ends_with('.trellis') {
				pfx := tname[..tname.len - '.trellis'.len]
				if pfx.len == 0 {
					return error('empty layer prefix for trellis tensor ${tname}')
				}
				if pfx !in prefix_seen {
					prefix_seen[pfx] = true
					prefixes << pfx
				}
			} else if tname.ends_with('.suh') {
				pfx := tname[..tname.len - '.suh'.len]
				if pfx.len > 0 && pfx !in prefix_seen {
					prefix_seen[pfx] = true
					prefixes << pfx
				}
			} else if tname.ends_with('.svh') {
				pfx := tname[..tname.len - '.svh'.len]
				if pfx.len > 0 && pfx !in prefix_seen {
					prefix_seen[pfx] = true
					prefixes << pfx
				}
			}
		}
	}
	prefixes.sort()
	if prefixes.len == 0 {
		return error('no EXL3 trellis layers found in ${dir}')
	}
	mut layers := []Exl3LinearDesc{cap: prefixes.len}
	mut total_trellis_bytes := u64(0)
	for pfx in prefixes {
		t_key := '${pfx}.trellis'
		suh_key := '${pfx}.suh'
		svh_key := '${pfx}.svh'
		t_loc := all_tensors[t_key] or {
			return error('incomplete EXL3 triplet for ${pfx}: missing ${t_key}')
		}
		suh_loc := all_tensors[suh_key] or {
			return error('incomplete EXL3 triplet for ${pfx}: missing ${suh_key}')
		}
		svh_loc := all_tensors[svh_key] or {
			return error('incomplete EXL3 triplet for ${pfx}: missing ${svh_key}')
		}
		bpw := infer_exl3_bpw_from_shape(t_loc.shape)!
		in_feat := if suh_loc.shape.len >= 1 { int(suh_loc.shape[0]) } else { 0 }
		out_feat := if svh_loc.shape.len >= 1 { int(svh_loc.shape[0]) } else { 0 }
		if in_feat <= 0 || out_feat <= 0 {
			return error('invalid EXL3 suh/svh dimensions for ${pfx}: in=${in_feat}, out=${out_feat}')
		}
		suh_info := SafetensorsTensorInfo{
			dtype:  suh_loc.dtype
			length: suh_loc.length
		}
		svh_info := SafetensorsTensorInfo{
			dtype:  svh_loc.dtype
			length: svh_loc.length
		}
		exl3_validate_suh_svh_meta(pfx, &suh_info, in_feat, &svh_info, out_feat)!
		has_mcg := '${pfx}.mcg' in all_tensors
		has_mul1 := '${pfx}.mul1' in all_tensors
		has_bias := '${pfx}.bias' in all_tensors
		cb_id := if has_mul1 {
			mul1_loc := all_tensors['${pfx}.mul1'] or {
				return error('missing EXL3 codebook selector ${pfx}.mul1')
			}
			m_hdr := hdr_by_shard[mul1_loc.shard] or {
				return error('missing cached header for ${mul1_loc.shard}')
			}
			exl3_read_mul1_codebook_id(mul1_loc.shard, &m_hdr, pfx, has_mcg)!
		} else {
			exl3_codebook_id(has_mcg, false)
		}
		total_trellis_bytes += t_loc.length
		layers << Exl3LinearDesc{
			name:            pfx
			bits_per_weight: bpw
			codebook_id:     cb_id
			in_features:     in_feat
			out_features:    out_feat
			has_suh:         true
			has_svh:         true
			has_bias:        has_bias
			mcg:             has_mcg
			mul1:            has_mul1
			trellis_shard:   t_loc.shard
			suh_shard:       suh_loc.shard
			svh_shard:       svh_loc.shard
			trellis_key:     t_key
			suh_key:         suh_key
			svh_key:         svh_key
		}
	}
	mut retained := []string{}
	for tname, _ in all_tensors {
		if tname.ends_with('.trellis') || tname.ends_with('.suh') || tname.ends_with('.svh')
			|| tname.ends_with('.mcg') || tname.ends_with('.mul1') {
			continue
		}
		retained << tname
	}
	retained.sort()
	return Exl3ShardedLayout{
		dir:                 dir
		layers:              layers
		retained_tensors:    retained
		total_trellis_bytes: total_trellis_bytes
		total_shards:        shards.len
		index_used:          index_used
	}
}

// exl3_linear_forward_f16_gpu validates EXL3/EXLR8 dimensions, alignment, pointers,
// bits_per_weight, and codebook invariants before dispatching to
// cuda.gemv_exl3_had_f16_scratch (codebook_id 0..5) or
// cuda.exlr8_gemv_had_f16_scratch (codebook_id 6..14). Returns 0 on success or
// negative error code.
pub fn exl3_linear_forward_f16_gpu(desc &Exl3LinearDesc, x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, w_f16_scratch voidptr, y voidptr, rows int, stream cuda.Stream) int {
	if rows <= 0 || desc.in_features <= 0 || desc.out_features <= 0 {
		return -1
	}
	k_dim := desc.in_features
	n_dim := desc.out_features
	if desc.codebook_id >= 6 && desc.codebook_id <= 14 {
		if (k_dim & 127) != 0 || (n_dim & 127) != 0 {
			return -2
		}
		if x == unsafe { nil } || trellis == unsafe { nil } || w_f16_scratch == unsafe { nil }
			|| y == unsafe { nil } {
			return -7
		}
		if suh == unsafe { nil } || svh == unsafe { nil } || work_x == unsafe { nil } {
			return -8
		}
		return cuda.exlr8_gemv_had_f16_scratch(x, trellis, suh, svh, work_x, w_f16_scratch, y,
			i32(rows), i32(k_dim), i32(n_dim), i32(desc.bits_per_weight), i32(desc.codebook_id),
			i32(0), stream)
	}
	if (k_dim & 15) != 0 || (n_dim & 15) != 0 {
		return -2
	}
	if !exl3_valid_bpw(desc.bits_per_weight) {
		return -3
	}
	if desc.codebook_id < 0 || desc.codebook_id > 5 {
		return -4
	}
	is_half_bpw := desc.bits_per_weight >= 103
	if is_half_bpw && desc.codebook_id != 2 && desc.codebook_id != 5 {
		return -5
	}
	if (desc.codebook_id == 3 || desc.codebook_id == 4) && desc.bits_per_weight > 6 {
		return -6
	}
	if x == unsafe { nil } || trellis == unsafe { nil } || w_f16_scratch == unsafe { nil }
		|| y == unsafe { nil } {
		return -7
	}
	if suh != unsafe { nil } && ((k_dim & 127) != 0 || work_x == unsafe { nil }) {
		return -8
	}
	if svh != unsafe { nil } && (n_dim & 127) != 0 {
		return -9
	}
	return cuda.gemv_exl3_had_f16_scratch(x, trellis, suh, svh, work_x, w_f16_scratch, y,
		i32(rows), i32(k_dim), i32(n_dim), i32(desc.bits_per_weight), i32(desc.codebook_id),
		stream)
}

// Reserve >= 8 GiB of free VRAM for activations, VAE, cuBLAS scratch, and other
// resident components before caching a dequantized EXL3 BF16 weight matrix, and
// cap total cached EXL3 BF16 weights per runtime at 4 GiB.
const exl3_dequant_cache_min_free_vram_bytes = u64(8) * 1024 * 1024 * 1024
const exl3_dequant_cache_max_bytes = u64(4) * 1024 * 1024 * 1024

// exl3_dequant_cache_supported reports whether cuda.eg2_dequant_exl3_had_f32
// supports folding suh/svh FWHT-128 into a dense [n_dim, k_dim] weight matrix
// for this layer geometry and quantization configuration.
fn exl3_dequant_cache_supported(bits int, codebook_id int, k_dim int, n_dim int) bool {
	if k_dim <= 0 || n_dim <= 0 || (k_dim & 127) != 0 || (n_dim & 127) != 0 {
		return false
	}
	if codebook_id < 0 || codebook_id > 2 {
		return false
	}
	return bits in [2, 3, 4, 5, 6, 8]
}

// exl3_dequant_cache_key returns the collision-free cache key encoding the
// exact device weight identity (trellis/suh/svh pointers, shape, bits, codebook).
fn exl3_dequant_cache_key(trellis voidptr, suh voidptr, svh voidptr, k_dim int, n_dim int, bits int, codebook_id int) string {
	return '__exl3_had_bf16__:${u64(trellis)}:${u64(suh)}:${u64(svh)}:${k_dim}:${n_dim}:${bits}:${codebook_id}'
}

// exl3_dequant_cache_can_fit verifies via checked integer arithmetic that
// allocating both the transient FP32 dequant buffer and the persistent BF16
// cached weight buffer keeps at least exl3_dequant_cache_min_free_vram_bytes free
// and keeps total cached EXL3 BF16 weights within exl3_dequant_cache_max_bytes.
fn exl3_dequant_cache_can_fit(free_vram_bytes u64, current_cached_bytes u64, k_dim int, n_dim int) bool {
	if k_dim <= 0 || n_dim <= 0 {
		return false
	}
	elems := checked_mul_u64(u64(k_dim), u64(n_dim)) or {
		eprintln('[diffusion] exl3_dequant_cache_can_fit elem overflow (${k_dim}x${n_dim}): ${err}')
		return false
	}
	bf16_bytes := checked_mul_u64(elems, u64(2)) or {
		eprintln('[diffusion] exl3_dequant_cache_can_fit bf16 overflow (${elems}): ${err}')
		return false
	}
	f32_bytes := checked_mul_u64(elems, u64(4)) or {
		eprintln('[diffusion] exl3_dequant_cache_can_fit f32 overflow (${elems}): ${err}')
		return false
	}
	projected_cached := checked_add_u64(current_cached_bytes, bf16_bytes) or {
		eprintln('[diffusion] exl3_dequant_cache_can_fit cache sum overflow (${current_cached_bytes}+${bf16_bytes}): ${err}')
		return false
	}
	if projected_cached > exl3_dequant_cache_max_bytes {
		return false
	}
	transient_need := checked_add_u64(bf16_bytes, f32_bytes) or {
		eprintln('[diffusion] exl3_dequant_cache_can_fit transient overflow (${bf16_bytes}+${f32_bytes}): ${err}')
		return false
	}
	required := checked_add_u64(transient_need, exl3_dequant_cache_min_free_vram_bytes) or {
		eprintln('[diffusion] exl3_dequant_cache_can_fit required overflow (${transient_need}): ${err}')
		return false
	}
	return free_vram_bytes >= required
}
