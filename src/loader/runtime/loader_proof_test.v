// Scope: Model loader path validation, FP8 scale detection, config partitioning, and safetensors I/O.
// Targets: validate_shard_basename, PLE resident limits, KV/GDN layer partition, state strides, and manifests.
// Invariants: traversal rejection, exact stride consistency, and lossless CPU header/manifest round-trip.
module runtime

import crypto.sha256
import encoding.binary
import loader.manifest
import loader.ple
import math
import os
import sys

fn write_minimal_safetensors(path string, name string, vals []f32) ! {
	byte_len := u64(vals.len * 4)
	hdr := '{"__metadata__":{"format":"pt"},"${name}":{"dtype":"F32","shape":[${vals.len}],"data_offsets":[0,${byte_len}]}}'
	hdr_bytes := hdr.bytes()
	mut f := os.create(path)!
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	f.write(len_buf)!
	f.write(hdr_bytes)!
	mut fbuf := []u8{len: 4}
	for v in vals {
		binary.little_endian_put_u32(mut fbuf, math.f32_bits(v))
		f.write(fbuf)!
	}
}

fn test_validate_shard_basename_invariants() {
	manifest.validate_shard_basename('model-00001-of-00002.safetensors') or {
		assert false, 'valid shard rejected: ${err}'
	}
	bad_names := ['', '../evil.safetensors', 'sub/model.safetensors', 'sub\\model.safetensors',
		'a..b.safetensors']
	for bad in bad_names {
		mut rejected := false
		manifest.validate_shard_basename(bad) or { rejected = true }
		assert rejected, 'expected rejection for "${bad}"'
	}
}

fn test_has_fp8_block_scale_128() {
	q_ok := manifest.QuantTensorDesc{
		fmt:              .fp8_e4m3
		block_scale_rows: 128
		block_scale_cols: 128
	}
	assert manifest.has_fp8_block_scale_128(q_ok)

	q_wrong_fmt := manifest.QuantTensorDesc{
		fmt:              .bf16
		block_scale_rows: 128
		block_scale_cols: 128
	}
	assert !manifest.has_fp8_block_scale_128(q_wrong_fmt)

	q_wrong_blk := manifest.QuantTensorDesc{
		fmt:              .fp8_e4m3
		block_scale_rows: 64
		block_scale_cols: 128
	}
	assert !manifest.has_fp8_block_scale_128(q_wrong_blk)
}

fn test_ple_resident_admit_boundaries() {
	gib := u64(1) << 30
	assert !ple.ple_resident_admit(0, 64 * gib, gib)
	assert !ple.ple_resident_admit(2 * gib, gib, gib)
	assert ple.ple_resident_admit(10 * gib, 11 * gib, gib)
	assert !ple.ple_resident_admit(10 * gib + 1, 11 * gib, gib)
}

fn test_model_config_kv_and_gdn_layer_partition_invariants() {
	// Hybrid model: 48 layers, full_attention_interval=4 -> 12 KV + 36 GDN = 48
	hybrid := manifest.ModelConfig{
		model_type:              'qwen3_next'
		num_hidden_layers:       48
		full_attention_interval: 4
		linear_num_value_heads:  48
	}
	assert hybrid.kv_layer_count() == 12
	assert hybrid.gdn_layer_count() == 36
	assert hybrid.kv_layer_count() + hybrid.gdn_layer_count() == 48

	// With MTP: adds 1 KV layer, GDN unchanged
	hybrid_mtp := manifest.ModelConfig{
		model_type:              'qwen3_next'
		num_hidden_layers:       48
		full_attention_interval: 4
		linear_num_value_heads:  48
		has_mtp:                 true
		mtp_num_hidden_layers:   2
	}
	assert hybrid_mtp.kv_layer_count() == 14
	assert hybrid_mtp.gdn_layer_count() == 36

	// Dense model: all layers are KV, 0 GDN
	dense := manifest.ModelConfig{
		model_type:             'qwen3'
		num_hidden_layers:      28
		linear_num_value_heads: 0
	}
	assert dense.kv_layer_count() == 28
	assert dense.gdn_layer_count() == 0

	// Explicit layer_types override
	explicit := manifest.ModelConfig{
		model_type:             'hybrid'
		num_hidden_layers:      4
		linear_num_value_heads: 16
		layer_types:            ['linear_attention', 'full_attention', 'linear_attention',
			'full_attention']
	}
	assert explicit.kv_layer_count() == 2
	assert explicit.gdn_layer_count() == 2
}

fn test_model_config_gdn_state_strides() {
	cfg := manifest.ModelConfig{
		linear_num_key_heads:   8
		linear_num_value_heads: 16
		linear_key_head_dim:    64
		linear_value_head_dim:  64
		linear_conv_kernel_dim: 4
	}
	conv_s, ssm_s := cfg.gdn_state_strides()
	// ch = 2*8*64 + 16*64 = 1024 + 1024 = 2048; conv = 2048 * 4 * 2 = 16384
	assert conv_s == 16384
	// ssm = 16 * 64 * 64 * 4 = 262144
	assert ssm_s == 262144
}

fn test_safetensors_header_and_manifest_cpu_roundtrip() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_loader_proof_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	cfg_json := '{"model_type":"qwen3","num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"hidden_size":256,"vocab_size":1024}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or { panic(err) }

	st_path := os.join_path(tmp_dir, 'model.safetensors')
	vals := [f32(1.5), -2.25, 3.75, 0.0]
	write_minimal_safetensors(st_path, 'model.norm.weight', vals) or { panic(err) }

	sf := manifest.open_safetensors_header(st_path) or {
		assert false, 'open_safetensors_header failed: ${err}'
		return
	}
	assert sf.metadata['format'] == 'pt'
	assert 'model.norm.weight' in sf.tensors
	meta := sf.tensors['model.norm.weight']
	assert meta.dtype == 'F32'
	assert meta.shape == [i64(4)]
	assert meta.length == 16
	assert sf.data_offset == 8 + sf.header_size

	mm := load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest failed: ${err}'
		return
	}
	assert mm.cfg.num_hidden_layers == 2
	assert mm.cfg.num_key_value_heads == 2
	assert mm.shards.len == 1
	assert mm.total_bytes == u64(os.file_size(st_path))
	assert mm.total_bytes == sf.data_offset + 16

	idx := mm.build_tensor_index()
	assert 'model.norm.weight' in idx
	loc := mm.find_tensor('model.norm.weight') or {
		assert false, 'find_tensor missed tensor'
		return
	}
	assert loc.meta.length == 16

	prefixed := mm.find_tensors_prefix('model.norm')
	assert prefixed.len == 1

	raw := mm.read_tensor_bytes('model.norm.weight') or {
		assert false, 'read_tensor_bytes failed: ${err}'
		return
	}
	assert raw.len == 16
	for i, v in vals {
		got := math.f32_from_bits(binary.little_endian_u32(raw[i * 4..i * 4 + 4]))
		assert got == v
	}
}

fn write_multi_tensor_safetensors(path string, names []string, sizes_f32 []int) ! {
	mut parts := []string{cap: names.len + 1}
	parts << '"__metadata__":{"format":"pt"}'
	mut off := u64(0)
	mut total_f32 := 0
	for i, name in names {
		blen := u64(sizes_f32[i] * 4)
		parts << '"${name}":{"dtype":"F32","shape":[${sizes_f32[i]}],"data_offsets":[${off},${off + blen}]}'
		off += blen
		total_f32 += sizes_f32[i]
	}
	hdr := '{' + parts.join(',') + '}'
	hdr_bytes := hdr.bytes()
	mut f := os.create(path)!
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	f.write(len_buf)!
	f.write(hdr_bytes)!
	zeros := []u8{len: total_f32 * 4}
	f.write(zeros)!
}

fn test_plan_parallel_shard_preload_alphabetical_order_with_overlay_precedence() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_loader_preload_order_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	cfg_json := '{"model_type":"qwen3","num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"hidden_size":256,"vocab_size":1024}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or { panic(err) }

	// a_base sorts before exl3_overlay, which sorts before z_base alphabetically.
	// shared.weight appears in both a_base (256B) and exl3_overlay (512B);
	// manifest.tensor_index must make exl3_overlay win without reordering shards.
	write_multi_tensor_safetensors(os.join_path(tmp_dir, 'a_base.safetensors'), [
		'a_only.weight',
		'shared.weight',
	], [64, 64]) or { panic(err) }
	write_multi_tensor_safetensors(os.join_path(tmp_dir, 'exl3_overlay.safetensors'), [
		'shared.weight',
		'o_only.weight',
	], [128, 64]) or { panic(err) }
	write_multi_tensor_safetensors(os.join_path(tmp_dir, 'z_base.safetensors'), [
		'z_only.weight',
	], [64]) or { panic(err) }

	mm := load_model_manifest(tmp_dir) or { panic(err) }
	base := unsafe { voidptr(u64(0x1000000)) }
	plan := plan_parallel_shard_preload(mm, base, u64(64 * 1024), false, preload_chunk_bytes) or {
		panic(err)
	}

	assert plan.tensor_count == 4
	assert plan.total_bytes == u64(1280)
	assert plan.total_aligned == u64(1280)
	// Exact alphabetical offsets: a_only (0), shared from overlay (256, 512B), o_only (768), z_only (1024).
	assert u64(plan.tensor_ptrs['a_only.weight'] or { unsafe { nil } }) == u64(base) + 0
	assert u64(plan.tensor_ptrs['shared.weight'] or { unsafe { nil } }) == u64(base) + 256
	assert u64(plan.tensor_ptrs['o_only.weight'] or { unsafe { nil } }) == u64(base) + 768
	assert u64(plan.tensor_ptrs['z_only.weight'] or { unsafe { nil } }) == u64(base) + 1024

	assert plan.chunks.len == 3
	assert os.file_name(plan.chunks[0].shard_path) == 'a_base.safetensors'
	assert os.file_name(plan.chunks[1].shard_path) == 'exl3_overlay.safetensors'
	assert os.file_name(plan.chunks[2].shard_path) == 'z_base.safetensors'
	assert plan.chunks[0].slices.len == 1
	assert plan.chunks[0].slices[0].name == 'a_only.weight'
	assert plan.chunks[1].slices.len == 2
	assert plan.chunks[1].slices[0].name == 'shared.weight'
	assert plan.chunks[1].slices[0].length == u64(512)
	assert plan.chunks[1].slices[1].name == 'o_only.weight'
	assert plan.chunks[2].slices.len == 1
	assert plan.chunks[2].slices[0].name == 'z_only.weight'

	// Arena planner must agree byte-for-byte with preloader (plus its 4 MiB pad).
	arena := plan_model_arenas_with_opts(mm, 1, 128, u64(1024), 16.0, i64(128), 1.5, true, false) or {
		panic(err)
	}
	mut weights_sz := u64(0)
	for reg in arena.regions {
		if reg.name == 'weights' {
			weights_sz = reg.size
			break
		}
	}
	assert weights_sz == plan.total_aligned + 4 * 1024 * 1024
}

fn legacy_wk_v1_fingerprint(mm manifest.ModelManifest, skip_embed_tokens bool) string {
	mut shard_idxs := []int{cap: mm.shards.len}
	for si, s in mm.shards {
		if s.path != mm.ple_path {
			shard_idxs << si
		}
	}
	shard_idxs.sort_with_compare(fn [mm] (a &int, b &int) int {
		pa := os.file_name(mm.shards[*a].path)
		pb := os.file_name(mm.shards[*b].path)
		if pa < pb {
			return -1
		}
		if pa > pb {
			return 1
		}
		return 0
	})
	mut h := sha256.new()
	legacy_ver := 'v1'
	h.write('esv-wk-${legacy_ver}|skip_embed=${skip_embed_tokens}|'.bytes()) or {}
	for si in shard_idxs {
		s := mm.shards[si]
		fsize := os.file_size(s.path)
		mut aligned_sum := u64(0)
		mut tcount := 0
		for name, tm in s.tensors {
			if tm.length == 0 {
				continue
			}
			if skip_embed_tokens && is_embed_tokens_tensor(name) {
				continue
			}
			aligned_sum += manifest.align_up(tm.length, 256)
			tcount++
		}
		line := '${os.file_name(s.path)}:${fsize}:${s.data_offset}:${tcount}:${aligned_sum}\n'
		h.write(line.bytes()) or {}
	}
	return h.sum([]).hex()
}

fn test_weight_keeper_fingerprint_v2_and_layout_sensitivity() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_loader_wk_fp_v2_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	cfg_json := '{"model_type":"qwen3","num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"hidden_size":256,"vocab_size":1024}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or { panic(err) }

	write_multi_tensor_safetensors(os.join_path(tmp_dir, 'a_base.safetensors'), [
		't0.weight',
		't1.weight',
		'shared.weight',
	], [64, 64, 64]) or { panic(err) }
	write_multi_tensor_safetensors(os.join_path(tmp_dir, 'exl3_overlay.safetensors'), [
		'shared.weight',
	], [128]) or { panic(err) }

	mm := load_model_manifest(tmp_dir) or { panic(err) }
	fp_base := compute_model_weight_fingerprint(mm, false) or { panic(err) }
	assert fp_base.len == 64
	assert fp_base == (compute_model_weight_fingerprint(mm, false) or { panic(err) })
	// Must differ from legacy v1 fingerprint prefix/format.
	assert fp_base != legacy_wk_v1_fingerprint(mm, false)
	// Must differ when skip_embed_tokens flips.
	assert fp_base != (compute_model_weight_fingerprint(mm, true) or { panic(err) })

	// Sabotage 1: swap offsets of two equal-sized tensors in the same shard.
	// Legacy v1 fingerprint stays IDENTICAL; v2 MUST change!
	mut shards_swapped := mm.shards.clone()
	mut t_map := shards_swapped[0].tensors.clone()
	t0 := t_map['t0.weight']
	t1 := t_map['t1.weight']
	t_map['t0.weight'] = manifest.TensorMeta{
		dtype:  t0.dtype
		shape:  t0.shape
		offset: t1.offset
		length: t0.length
	}
	t_map['t1.weight'] = manifest.TensorMeta{
		dtype:  t1.dtype
		shape:  t1.shape
		offset: t0.offset
		length: t1.length
	}
	shards_swapped[0] = manifest.SafetensorsFile{
		...shards_swapped[0]
		tensors: t_map
	}
	manifest_swapped := manifest.ModelManifest{
		...mm
		shards: shards_swapped
	}
	assert legacy_wk_v1_fingerprint(mm, false) == legacy_wk_v1_fingerprint(manifest_swapped, false)
	assert fp_base != (compute_model_weight_fingerprint(manifest_swapped, false) or { panic(err) })

	// Sabotage 2: change shard filename so alphabetical shard order flips.
	mut shards_renamed := mm.shards.clone()
	shards_renamed[0] = manifest.SafetensorsFile{
		...shards_renamed[0]
		path: os.join_path(tmp_dir, 'z_base.safetensors')
	}
	manifest_renamed := manifest.ModelManifest{
		...mm
		shards: shards_renamed
	}
	assert fp_base != (compute_model_weight_fingerprint(manifest_renamed, false) or { panic(err) })

	// Sabotage 3: change tensor length.
	mut shards_len := mm.shards.clone()
	mut t_map_len := shards_len[0].tensors.clone()
	t_map_len['t0.weight'] = manifest.TensorMeta{
		dtype:  t0.dtype
		shape:  t0.shape
		offset: t0.offset
		length: t0.length + 256
	}
	shards_len[0] = manifest.SafetensorsFile{
		...shards_len[0]
		tensors: t_map_len
	}
	manifest_len := manifest.ModelManifest{
		...mm
		shards: shards_len
	}
	assert fp_base != (compute_model_weight_fingerprint(manifest_len, false) or { panic(err) })

	// Sabotage 4: flip tensor_index winner for shared.weight back to a_base.
	mut idx_alt := mm.tensor_index.clone()
	idx_alt['shared.weight'] = manifest.TensorLoc{
		shard_idx:   0
		shard_path:  mm.shards[0].path
		data_offset: mm.shards[0].data_offset
		meta:        mm.shards[0].tensors['shared.weight']
	}
	manifest_alt_winner := manifest.ModelManifest{
		...mm
		tensor_index: idx_alt
	}
	assert fp_base != (compute_model_weight_fingerprint(manifest_alt_winner, false) or { panic(err) })
}

fn test_resolve_quant_tensor_rejects_non_float_and_labels_f32() {
	mut idx := map[string]manifest.TensorLoc{}
	make_loc := fn (name string, dtype string, length u64) manifest.TensorLoc {
		return manifest.TensorLoc{
			shard_idx:   0
			shard_path:  'dummy.safetensors'
			data_offset: 0
			meta:        manifest.TensorMeta{
				name:   name
				dtype:  dtype
				shape:  [i64(4)]
				offset: 0
				length: length
			}
		}
	}
	idx['ok_f16.weight'] = make_loc('ok_f16.weight', 'F16', 8)
	idx['ok_bf16.weight'] = make_loc('ok_bf16.weight', 'BF16', 8)
	idx['ok_fp8.weight'] = make_loc('ok_fp8.weight', 'F8_E4M3', 4)
	idx['ok_f32.weight'] = make_loc('ok_f32.weight', 'F32', 16)
	idx['ok_f32_raw'] = make_loc('ok_f32_raw', 'F32', 16)
	idx['ok_mxfp4.weight'] = make_loc('ok_mxfp4.weight', 'U8', 4)
	idx['ok_mxfp4.weight_scale'] = make_loc('ok_mxfp4.weight_scale', 'U8', 4)
	bad_dtypes := ['I32', 'I64', 'U8', 'U16', 'U32', 'I8', 'I16', 'BOOL', 'UNKNOWN']
	for dt in bad_dtypes {
		k_w := 'bad_${dt}.weight'
		k_r := 'bad_${dt}_raw'
		idx[k_w] = make_loc(k_w, dt, 16)
		idx[k_r] = make_loc(k_r, dt, 16)
	}
	mm := manifest.ModelManifest{
		tensor_index: idx
	}
	q_f16 := mm.resolve_quant_tensor_meta('ok_f16') or {
		assert false, 'F16 should resolve'
		return
	}
	assert q_f16.fmt == .fp16 && q_f16.bits_per_weight == 16
	q_bf16 := mm.resolve_quant_tensor_meta('ok_bf16') or {
		assert false, 'BF16 should resolve'
		return
	}
	assert q_bf16.fmt == .bf16 && q_bf16.bits_per_weight == 16
	q_fp8 := mm.resolve_quant_tensor_meta('ok_fp8') or {
		assert false, 'F8_E4M3 should resolve'
		return
	}
	assert q_fp8.fmt == .fp8_e4m3 && q_fp8.bits_per_weight == 8
	q_f32 := mm.resolve_quant_tensor_meta('ok_f32') or {
		assert false, 'F32 .weight should resolve as fp32'
		return
	}
	assert q_f32.fmt == .fp32 && q_f32.bits_per_weight == 32
	q_f32_raw := mm.resolve_quant_tensor_meta('ok_f32_raw') or {
		assert false, 'F32 raw tensor should resolve as fp32'
		return
	}
	assert q_f32_raw.fmt == .fp32 && q_f32_raw.bits_per_weight == 32
	q_mx := mm.resolve_quant_tensor_meta('ok_mxfp4') or {
		assert false, 'MXFP4 U8+U8 should still resolve'
		return
	}
	assert q_mx.fmt == .mxfp4 && q_mx.bits_per_weight == 4

	for dt in bad_dtypes {
		if _ := mm.resolve_quant_tensor_meta('bad_${dt}') {
			assert false, 'expected .weight dtype ${dt} to be rejected fail-closed'
		}
		if _ := mm.resolve_quant_tensor_meta('bad_${dt}_raw') {
			assert false, 'expected raw dtype ${dt} to be rejected fail-closed'
		}
	}

	mut sl := ShardLoader{
		manifest: &mm
		dry_run:  true
	}
	if _ := sl.load_quant_tensor('ok_f32', unsafe { nil }) {
		assert false, 'load_quant_tensor must reject F32 instead of staging as fp16'
	}
	if _ := sl.load_quant_tensor('bad_I32', unsafe { nil }) {
		assert false, 'load_quant_tensor must reject I32 instead of staging as fp16'
	}
}

fn test_parse_and_load_trellis_v4_manifest_real_fields() {
	base_vals := [f32(1.0), 2.0, -3.0, 0.5]
	mut base_bytes := []u8{len: base_vals.len * 4}
	for i, v in base_vals {
		binary.little_endian_put_u32(mut base_bytes[i * 4..(i + 1) * 4], math.f32_bits(v))
	}
	base_crc := ple.trellis_crc32_ieee(base_bytes)

	hdr := ple.TrellisManifestHeader{
		format_version:          ple.trellis_v4_format_version
		required_min_engine_ver: 1
		rotation_groups:         {
			'layer0.q_proj': .attn_in
			'layer0.k_proj': .attn_in
			'layer0.up':     .mlp_in
		}
		expert_codebooks:        [u8(0), 2, 4]
		overlays:                [
			ple.TrellisTensorOverlay{
				name:       'layer0.q_proj.suh'
				kind:       .side_vector
				values:     [f32(1.0), -0.5]
				base_crc32: base_crc
			},
		]
	}
	valid_crc := ple.compute_trellis_manifest_crc32(&hdr)
	valid_json := '{"format_version":4,"required_min_engine_ver":1,"rotation_groups":{"layer0.q_proj":"attn_in","layer0.k_proj":"attn_in","layer0.up":"mlp_in"},"expert_codebooks":[0,2,4],"overlays":[{"name":"layer0.q_proj.suh","kind":"side_vector","base_crc32":${base_crc},"values":[1.0,-0.5]}],"manifest_crc32":${valid_crc}}'

	parsed := parse_trellis_v4_manifest_json(valid_json) or {
		assert false, 'valid trellis_v4.json rejected: ${err}'
		return
	}
	assert parsed.format_version == 4
	assert parsed.required_min_engine_ver == 1
	assert parsed.rotation_groups.len == 3
	assert parsed.rotation_groups['layer0.q_proj'] == .attn_in
	assert parsed.rotation_groups['layer0.up'] == .mlp_in
	assert parsed.expert_codebooks == [u8(0), 2, 4]
	assert parsed.overlays.len == 1
	assert parsed.overlays[0].name == 'layer0.q_proj.suh'
	assert parsed.overlays[0].kind == .side_vector
	assert parsed.overlays[0].base_crc32 == base_crc
	assert parsed.overlays[0].values == [f32(1.0), -0.5]
	assert parsed.manifest_crc32 == valid_crc

	// Fail closed on missing required fields, bad types, bad enums, and corrupt overlays.
	bad_jsons := [
		'',
		'[]',
		'{"required_min_engine_ver":1,"manifest_crc32":0}',
		'{"format_version":4,"manifest_crc32":0}',
		'{"format_version":4,"required_min_engine_ver":1}',
		'{"format_version":"4","required_min_engine_ver":1,"manifest_crc32":0}',
		'{"format_version":4,"required_min_engine_ver":1,"rotation_groups":{"a":"bad_group"},"manifest_crc32":0}',
		'{"format_version":4,"required_min_engine_ver":1,"expert_codebooks":[256],"manifest_crc32":0}',
		'{"format_version":4,"required_min_engine_ver":1,"overlays":[{"name":"x","kind":"scale","base_crc32":1}],"manifest_crc32":0}',
		'{"format_version":4,"required_min_engine_ver":1,"overlays":[{"name":"x","kind":"bogus","base_crc32":1,"values":[1.0]}],"manifest_crc32":0}',
	]
	for bad in bad_jsons {
		if _ := parse_trellis_v4_manifest_json(bad) {
			assert false, 'expected parse_trellis_v4_manifest_json to reject: ${bad}'
		}
	}

	// End-to-end load_model_manifest validation against real shard tensor CRC32.
	tmp_dir := os.join_path(os.temp_dir(), 'esv_trellis_v4_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":32}') or {
		panic(err)
	}
	write_minimal_safetensors(os.join_path(tmp_dir, 'model.safetensors'), 'layer0.q_proj.suh', base_vals) or {
		panic(err)
	}
	os.write_file(os.join_path(tmp_dir, 'trellis_v4.json'), valid_json) or { panic(err) }

	m := load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest rejected valid trellis_v4.json: ${err}'
		return
	}
	assert m.find_tensor('layer0.q_proj.suh') != none

	// Tampered rotation_groups with old CRC must fail closed.
	tampered_rg := '{"format_version":4,"required_min_engine_ver":1,"rotation_groups":{"layer0.q_proj":"mlp_in","layer0.k_proj":"attn_in","layer0.up":"mlp_in"},"expert_codebooks":[0,2,4],"overlays":[{"name":"layer0.q_proj.suh","kind":"side_vector","base_crc32":${base_crc},"values":[1.0,-0.5]}],"manifest_crc32":${valid_crc}}'
	os.write_file(os.join_path(tmp_dir, 'trellis_v4.json'), tampered_rg) or { panic(err) }
	if _ := load_model_manifest(tmp_dir) {
		assert false, 'load_model_manifest must reject tampered rotation_groups CRC mismatch'
	}

	// Wrong base_crc32 with recomputed manifest CRC must fail closed against shard bytes.
	bad_base_hdr := ple.TrellisManifestHeader{
		...hdr
		overlays: [
			ple.TrellisTensorOverlay{
				name:       'layer0.q_proj.suh'
				kind:       .side_vector
				values:     [f32(1.0), -0.5]
				base_crc32: base_crc ^ u32(1)
			},
		]
	}
	bad_base_crc := ple.compute_trellis_manifest_crc32(&bad_base_hdr)
	bad_base_json := '{"format_version":4,"required_min_engine_ver":1,"rotation_groups":{"layer0.q_proj":"attn_in","layer0.k_proj":"attn_in","layer0.up":"mlp_in"},"expert_codebooks":[0,2,4],"overlays":[{"name":"layer0.q_proj.suh","kind":"side_vector","base_crc32":${base_crc ^ u32(1)},"values":[1.0,-0.5]}],"manifest_crc32":${bad_base_crc}}'
	os.write_file(os.join_path(tmp_dir, 'trellis_v4.json'), bad_base_json) or { panic(err) }
	if _ := load_model_manifest(tmp_dir) {
		assert false, 'load_model_manifest must reject overlay base_crc32 mismatch'
	}
}

fn test_bf16_bits_to_f16_bits_subnormal_rne() {
	// Exact 2^-25 (exp=102, mant=0): tie rounds to even (0x0000).
	assert bf16_bits_to_f16_bits(u16(0x3300)) == u16(0x0000)
	// Strictly inside (2^-25, 2^-24): smallest BF16 above 2^-25 rounds up to 0x0001 (2^-24).
	assert bf16_bits_to_f16_bits(u16(0x3301)) == u16(0x0001)
	assert bf16_bits_to_f16_bits(u16(0x337F)) == u16(0x0001)
	// Negative counterparts preserve sign bit.
	assert bf16_bits_to_f16_bits(u16(0xB300)) == u16(0x8000)
	assert bf16_bits_to_f16_bits(u16(0xB301)) == u16(0x8001)
	// Exact smallest F16 subnormal 2^-24 (exp=103, mant=0) stays 0x0001.
	assert bf16_bits_to_f16_bits(u16(0x3380)) == u16(0x0001)
	// Subnormal 2^-24 * 1.5 (exp=103, mant=0x400000 -> BF16 0x33C0) rounds to even 0x0002.
	assert bf16_bits_to_f16_bits(u16(0x33C0)) == u16(0x0002)
	// Strictly below 2^-25 underflows to signed zero.
	assert bf16_bits_to_f16_bits(u16(0x32FF)) == u16(0x0000)
	assert bf16_bits_to_f16_bits(u16(0xB2FF)) == u16(0x8000)
}

fn test_quant_tensor_bytes_overflow() {
	// Verify exact max non-overflowing boundary and +1 overflow with f32 (block_size=1, type_bytes=4).
	f32_spec := quant_format_spec(.f32)
	assert f32_spec.block_size == 1 && f32_spec.type_bytes == 4
	max_f32_elems := ~u64(0) / u64(f32_spec.type_bytes)
	ok_f32 := quant_tensor_bytes(.f32, max_f32_elems) or {
		assert false, 'valid max_f32_elems should not overflow: ${err}'
		return
	}
	assert ok_f32 == max_f32_elems * u64(f32_spec.type_bytes)
	if _ := quant_tensor_bytes(.f32, max_f32_elems + 1) {
		assert false, 'quant_tensor_bytes must reject f32 u64 overflow'
	}
	// Verify non-divisible block size rejection and normal q4_k calculation.
	spec := quant_format_spec(.q4_k)
	ok_q4 := quant_tensor_bytes(.q4_k, u64(spec.block_size) * 4) or {
		assert false, 'valid q4_k byte count failed: ${err}'
		return
	}
	assert ok_q4 == u64(spec.type_bytes) * 4
	if _ := quant_tensor_bytes(.q4_k, u64(spec.block_size) - 1) {
		assert false, 'quant_tensor_bytes must reject nelements not divisible by block_size'
	}
}

fn write_raw_safetensors_header(path string, hdr string) ! {
	hdr_bytes := hdr.bytes()
	mut f := os.create(path)!
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	f.write(len_buf)!
	f.write(hdr_bytes)!
}

fn test_open_safetensors_header_rejects_non_object_json() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_st_nonobj_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	bad_hdrs := [
		'[]',
		'"str"',
		'123',
		'null',
		'{"__metadata__":[]}',
		'{"w":[]}',
		'{"w":"bad"}',
		'{"w":{"dtype":"F32","shape":{},"data_offsets":[0,0]}}',
		'{"w":{"dtype":"F32","shape":[1],"data_offsets":{}}}',
	]
	for i, hdr in bad_hdrs {
		p := os.join_path(tmp_dir, 'bad_${i}.safetensors')
		write_raw_safetensors_header(p, hdr) or { panic(err) }
		if _ := manifest.open_safetensors_header(p) {
			assert false, 'open_safetensors_header must reject non-object/malformed JSON: ${hdr}'
		}
	}
}

fn test_load_model_config_hybrid_pattern_validation() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_hybrid_pat_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	// Unknown char in hybrid_layer_pattern must fail closed.
	bad_char_cfg := '{"model_type":"nemochonk","num_hidden_layers":3,"hybrid_layer_pattern":"M?E"}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), bad_char_cfg) or { panic(err) }
	if _ := manifest.load_model_config(tmp_dir) {
		assert false, 'load_model_config must reject unknown char in hybrid_layer_pattern'
	}
	// Length mismatch vs num_hidden_layers must fail closed.
	bad_len_cfg := '{"model_type":"nemochonk","num_hidden_layers":4,"hybrid_layer_pattern":"M*E"}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), bad_len_cfg) or { panic(err) }
	if _ := manifest.load_model_config(tmp_dir) {
		assert false, 'load_model_config must reject hybrid_layer_pattern length mismatch'
	}
	// Valid pattern matching num_hidden_layers succeeds.
	ok_cfg := '{"model_type":"nemochonk","num_hidden_layers":3,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"hidden_size":128,"vocab_size":256,"hybrid_layer_pattern":"M*E"}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), ok_cfg) or { panic(err) }
	cfg := manifest.load_model_config(tmp_dir) or {
		assert false, 'valid hybrid_layer_pattern failed: ${err}'
		return
	}
	assert cfg.layer_specs.len == 3
}

fn test_load_model_manifest_rejects_duplicate_base_tensor() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_dup_base_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	cfg_json := '{"model_type":"qwen3","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"hidden_size":8,"vocab_size":16}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or { panic(err) }
	write_minimal_safetensors(os.join_path(tmp_dir, 'model-00001-of-00002.safetensors'),
		'model.norm.weight', [f32(1.0), 2.0]) or { panic(err) }
	write_minimal_safetensors(os.join_path(tmp_dir, 'model-00002-of-00002.safetensors'),
		'model.norm.weight', [f32(3.0), 4.0]) or { panic(err) }
	if _ := load_model_manifest(tmp_dir) {
		assert false, 'load_model_manifest must reject duplicate tensor across base shards'
	}
	// Replace second base shard with an exl3_ overlay shard: allowed.
	os.rm(os.join_path(tmp_dir, 'model-00002-of-00002.safetensors')) or { panic(err) }
	write_minimal_safetensors(os.join_path(tmp_dir, 'exl3_overlay.safetensors'),
		'model.norm.weight', [f32(3.0), 4.0]) or { panic(err) }
	m := load_model_manifest(tmp_dir) or {
		assert false, 'exl3_ overlay overriding base tensor should be allowed: ${err}'
		return
	}
	assert m.find_tensor('model.norm.weight') != none
}

fn test_rans256_decode_rejects_trailing_garbage_and_bad_state() {
	syms := [u8(0), 1, 2, 1, 0, 3, 2, 1, 0, 0]
	mut freq := [256]u32{}
	for s in syms {
		freq[int(s)]++
	}
	enc := rans256_encode_symbols(syms, freq) or {
		assert false, 'rans256_encode_symbols failed: ${err}'
		return
	}
	dec := rans256_decode_symbols(enc, freq, syms.len) or {
		assert false, 'rans256_decode_symbols failed on valid stream: ${err}'
		return
	}
	assert dec == syms
	// Trailing garbage byte must fail closed.
	mut with_garbage := enc.clone()
	with_garbage << u8(0xAA)
	if _ := rans256_decode_symbols(with_garbage, freq, syms.len) {
		assert false, 'rans256_decode_symbols must reject trailing garbage'
	}
	// Decoding too few symbols leaves non-initial state / unconsumed bytes and must fail closed.
	if _ := rans256_decode_symbols(enc, freq, syms.len - 1) {
		assert false, 'rans256_decode_symbols must reject bad final state / premature stop'
	}
	// Corrupted initial state (valid >= rans_l but wrong) must fail final state check.
	mut bad_state := enc.clone()
	bad_state[0] ^= u8(0x01)
	if _ := rans256_decode_symbols(bad_state, freq, syms.len) {
		assert false, 'rans256_decode_symbols must reject corrupted final state'
	}
}

fn test_espack_codec_roundtrips_rans_nvfp4_hadamard_and_mxfp8() {
	// 1. .espack rANS-256 archive pack -> parse -> decode exact round-trip.
	syms := [u8(0), 1, 2, 1, 0, 3, 2, 1, 0, 0, 42, 42, 255, 7, 7, 7]
	arch := encode_espack_rans256_archive('qwen3', syms) or {
		assert false, 'encode_espack_rans256_archive failed: ${err}'
		return
	}
	hdr, dec := decode_espack_rans256_archive(arch) or {
		assert false, 'decode_espack_rans256_archive failed: ${err}'
		return
	}
	assert hdr.arch == 'qwen3'
	assert hdr.quant == .rans_256
	assert hdr.tensor_count == 1
	assert dec == syms
	// Tampering payload byte must fail rANS state or CRC check.
	mut bad_arch := arch.clone()
	bad_arch[bad_arch.len - 1] ^= u8(0xff)
	if _, _ := decode_espack_rans256_archive(bad_arch) {
		assert false, 'decode_espack_rans256_archive must reject corrupted bitstream'
	}
	// Truncated archive must fail closed.
	if _, _ := decode_espack_rans256_archive(arch[..arch.len - 1]) {
		assert false, 'decode_espack_rans256_archive must reject truncated payload'
	}
	// 2. Hadamard + BF16 + NVFP4 pack -> dequant round-trip (non-degenerate 16-elem power-of-2 vector).
	mut weights := []f32{len: 16}
	for i := 0; i < 16; i++ {
		weights[i] = f32(i - 8) * 0.25
	}
	nv_plain := encode_espack_f32_to_nvfp4(weights, 16, false) or {
		assert false, 'encode_espack_f32_to_nvfp4 (plain) failed: ${err}'
		return
	}
	deq_plain := decode_espack_nvfp4_to_f32(nv_plain, false) or {
		assert false, 'decode_espack_nvfp4_to_f32 (plain) failed: ${err}'
		return
	}
	assert deq_plain.len == weights.len
	mut max_err_plain := f32(0.0)
	for i := 0; i < weights.len; i++ {
		d := if weights[i] >= deq_plain[i] { weights[i] - deq_plain[i] } else { deq_plain[i] - weights[i] }
		if d > max_err_plain {
			max_err_plain = d
		}
	}
	assert max_err_plain < f32(0.35), 'plain NVFP4 max_err too large: ${max_err_plain}'
	nv_had := encode_espack_f32_to_nvfp4(weights, 16, true) or {
		assert false, 'encode_espack_f32_to_nvfp4 (hadamard) failed: ${err}'
		return
	}
	deq_had := decode_espack_nvfp4_to_f32(nv_had, true) or {
		assert false, 'decode_espack_nvfp4_to_f32 (hadamard) failed: ${err}'
		return
	}
	assert deq_had.len == weights.len
	mut max_err_had := f32(0.0)
	for i := 0; i < weights.len; i++ {
		d := if weights[i] >= deq_had[i] { weights[i] - deq_had[i] } else { deq_had[i] - weights[i] }
		if d > max_err_had {
			max_err_had = d
		}
	}
	assert max_err_had < f32(0.5), 'Hadamard NVFP4 max_err too large: ${max_err_had}'
	// Wrong format passed to decode_espack_nvfp4_to_f32 must fail closed.
	mxfp_vals := []u8{len: 32, init: u8(0x38)}
	mxfp_blk := convert_espack_mxfp8_block(mxfp_vals, [u8(129)], 32) or {
		assert false, 'convert_espack_mxfp8_block failed: ${err}'
		return
	}
	assert mxfp_blk.target_format == .fp8_e4m3
	assert mxfp_blk.scales.len == 1
	assert mxfp_blk.scales[0] == f32(4.0) // 2^(129-127)
	assert mxfp_blk.packed_bytes == mxfp_vals
	if _ := decode_espack_nvfp4_to_f32(mxfp_blk, false) {
		assert false, 'decode_espack_nvfp4_to_f32 must reject non-nvfp4 block'
	}
	// Non-matching UE8M0 exponent count must fail closed.
	if _ := convert_espack_mxfp8_block(mxfp_vals, [u8(127), 128], 32) {
		assert false, 'convert_espack_mxfp8_block must reject mismatched ue8m0_exps len'
	}
}

fn test_load_model_config_rope_scaling_and_head_geometry_validation() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_cfg_val_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	cfg_path := os.join_path(tmp_dir, 'config.json')
	bad_cfgs := [
		'{"model_type":"qwen3","rope_scaling":"invalid"}',
		'{"model_type":"qwen3","rope_parameters":123}',
		'{"model_type":"qwen3","rope_scaling":{"factor":0.0}}',
		'{"model_type":"qwen3","rope_scaling":{"factor":-2.0}}',
		'{"model_type":"qwen3","rope_theta":0.0}',
		'{"model_type":"qwen3","rope_scaling":{"rope_theta":-10000.0}}',
		'{"model_type":"qwen3","partial_rotary_factor":1.5}',
		'{"model_type":"qwen3","partial_rotary_factor":0.0}',
		'{"model_type":"qwen3","rope_scaling":{"original_max_position_embeddings":-1}}',
		'{"model_type":"qwen3","num_attention_heads":12,"num_key_value_heads":5,"head_dim":64}',
		'{"model_type":"qwen3","num_attention_heads":8,"num_key_value_heads":4,"head_dim":63}',
		'{"model_type":"qwen3","num_attention_heads":8,"num_key_value_heads":4,"head_dim":66,"partial_rotary_factor":0.5}',
		'{"model_type":"qwen3","num_attention_heads":8,"num_key_value_heads":4,"hidden_size":510}',
		'{"model_type":"qwen3","num_attention_heads":-2,"num_key_value_heads":1,"head_dim":64}',
	]
	for i, bad in bad_cfgs {
		os.write_file(cfg_path, bad) or { panic(err) }
		if _ := manifest.load_model_config(tmp_dir) {
			assert false, 'bad config #${i} must fail closed: ${bad}'
		}
	}
	// Valid rope_scaling + divisible head geometry must succeed.
	ok_cfg := '{"model_type":"qwen3","num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":64,"hidden_size":512,"vocab_size":256,"rope_scaling":{"factor":2.0,"rope_theta":500000.0,"original_max_position_embeddings":4096}}'
	os.write_file(cfg_path, ok_cfg) or { panic(err) }
	cfg := manifest.load_model_config(tmp_dir) or {
		assert false, 'valid rope_scaling config failed: ${err}'
		return
	}
	assert math.abs(f64(cfg.rope_factor) - 2.0) < 1e-6
	assert math.abs(f64(cfg.rope_theta) - 500000.0) < 1e-1
	assert cfg.original_max_position_embeddings == 4096
}

fn test_parse_gguf_all_13_kv_types_and_tensor_validation() {
	mut buf := []u8{}
	manifest.q4bin_put_u32(mut buf, gguf_magic_u32)
	manifest.q4bin_put_u32(mut buf, u32(3))
	manifest.q4bin_put_u64(mut buf, u64(1))  // 1 tensor
	manifest.q4bin_put_u64(mut buf, u64(13)) // all 13 GGUF KV value types
	// 0: uint8
	wr_gguf_str(mut buf, 'k.u8'); manifest.q4bin_put_u32(mut buf, 0); buf << u8(7)
	// 1: int8
	wr_gguf_str(mut buf, 'k.i8'); manifest.q4bin_put_u32(mut buf, 1); buf << u8(0xff)
	// 2: uint16
	wr_gguf_str(mut buf, 'split.count'); manifest.q4bin_put_u32(mut buf, 2); wr_u16_le(mut buf, 1)
	// 3: int16
	wr_gguf_str(mut buf, 'k.i16'); manifest.q4bin_put_u32(mut buf, 3); wr_u16_le(mut buf, 0xfff0)
	// 4: uint32
	wr_gguf_str(mut buf, 'k.u32'); manifest.q4bin_put_u32(mut buf, 4); manifest.q4bin_put_u32(mut buf, 42)
	// 5: int32
	wr_gguf_str(mut buf, 'k.i32'); manifest.q4bin_put_u32(mut buf, 5); manifest.q4bin_put_u32(mut buf, 0xffffffff)
	// 6: float32
	wr_gguf_str(mut buf, 'k.f32'); manifest.q4bin_put_u32(mut buf, 6); manifest.q4bin_put_u32(mut buf, math.f32_bits(1.5))
	// 7: bool
	wr_gguf_str(mut buf, 'k.bool'); manifest.q4bin_put_u32(mut buf, 7); buf << u8(1)
	// 8: string
	wr_gguf_str(mut buf, 'general.architecture'); manifest.q4bin_put_u32(mut buf, 8); wr_gguf_str(mut buf, 'llama')
	// 9: array of 2 strings
	wr_gguf_str(mut buf, 'k.arr'); manifest.q4bin_put_u32(mut buf, 9); manifest.q4bin_put_u32(mut buf, 8); manifest.q4bin_put_u64(mut buf, 2)
	wr_gguf_str(mut buf, 'a'); wr_gguf_str(mut buf, 'bc')
	// 10: uint64
	wr_gguf_str(mut buf, 'k.u64'); manifest.q4bin_put_u32(mut buf, 10); manifest.q4bin_put_u64(mut buf, 99)
	// 11: int64
	wr_gguf_str(mut buf, 'k.i64'); manifest.q4bin_put_u32(mut buf, 11); manifest.q4bin_put_u64(mut buf, ~u64(0))
	// 12: float64
	wr_gguf_str(mut buf, 'k.f64'); manifest.q4bin_put_u32(mut buf, 12); manifest.q4bin_put_u64(mut buf, math.f64_bits(2.25))
	// 1 valid F32 tensor [4] = 16 bytes at offset 0
	wr_gguf_str(mut buf, 'blk.0.w')
	manifest.q4bin_put_u32(mut buf, 1)
	manifest.q4bin_put_u64(mut buf, 4)
	manifest.q4bin_put_u32(mut buf, quant_format_spec(.f32).ggml_type_id)
	manifest.q4bin_put_u64(mut buf, 0)
	// Pad to 32-byte alignment + 16 bytes of tensor payload.
	for (buf.len % 32) != 0 {
		buf << u8(0)
	}
	for _ in 0 .. 16 {
		buf << u8(0)
	}
	mf := parse_gguf_buffer(buf) or { panic('expected valid 13-type GGUF to parse: ${err}') }
	assert mf.arch == 'llama'
	assert mf.tensors.len == 1 && mf.tensors[0].name == 'blk.0.w'

	// Sabotage: empty tensor name must fail.
	bad_empty := encode_gguf_minimal('llama', [
		GgufTensorInfo{name: '', dims: [u64(4)], quant: .f32, offset: 0},
	], 0, 1)
	mut got_err := ''
	parse_gguf_buffer(bad_empty) or { got_err = err.msg() }
	assert got_err.contains('empty GGUF tensor name'), 'got: ${got_err}'

	// Sabotage: duplicate tensor name must fail.
	bad_dup := encode_gguf_minimal('llama', [
		GgufTensorInfo{name: 'dup', dims: [u64(4)], quant: .f32, offset: 0},
		GgufTensorInfo{name: 'dup', dims: [u64(4)], quant: .f32, offset: 16},
	], 0, 1)
	got_err = ''
	parse_gguf_buffer(bad_dup) or { got_err = err.msg() }
	assert got_err.contains('duplicate GGUF tensor name'), 'got: ${got_err}'

	// Sabotage: zero dim must fail.
	bad_zero := encode_gguf_minimal('llama', [
		GgufTensorInfo{name: 'z', dims: [u64(4), 0], quant: .f32, offset: 0},
	], 0, 1)
	got_err = ''
	parse_gguf_buffer(bad_zero) or { got_err = err.msg() }
	assert got_err.contains('zero GGUF tensor dim'), 'got: ${got_err}'

	// Sabotage: dim overflow must fail.
	bad_ovf := encode_gguf_minimal('llama', [
		GgufTensorInfo{name: 'o', dims: [u64(1) << 40, u64(1) << 40], quant: .f32, offset: 0},
	], 0, 1)
	got_err = ''
	parse_gguf_buffer(bad_ovf) or { got_err = err.msg() }
	assert got_err.contains('dim overflow'), 'got: ${got_err}'

	// Sabotage: out-of-bounds tensor offset with payload present must fail.
	mut bad_off := encode_gguf_minimal('llama', [
		GgufTensorInfo{name: 'oob', dims: [u64(4)], quant: .f32, offset: 32},
	], 0, 1)
	for (bad_off.len % 32) != 0 {
		bad_off << u8(0)
	}
	for _ in 0 .. 16 {
		bad_off << u8(0)
	}
	got_err = ''
	parse_gguf_buffer(bad_off) or { got_err = err.msg() }
	assert got_err.contains('offset out of bounds'), 'got: ${got_err}'
}

fn test_read_tensor_loc_prefix_reads_only_4_bytes() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_prefix_read_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	p := os.join_path(tmp_dir, 'model.safetensors')
	mut payload := []u8{len: 64}
	payload[0] = 0x2d
	payload[1] = 0xd1
	payload[2] = 0xdc
	payload[3] = 0x00
	os.write_file(p, payload.bytestr()) or { panic(err) }
	loc := manifest.TensorLoc{
		shard_path: p
		meta:       manifest.TensorMeta{
			name:   'l.mul1'
			length: 64
		}
	}
	got := manifest.read_tensor_loc_prefix(loc, 4) or { panic(err) }
	assert got.len == 4
	assert got == [u8(0x2d), 0xd1, 0xdc, 0x00]
}

// Regression: VRAM-hot tracking obeys hot_rows_cap with LRU eviction, moves a
// touched row to MRU instead of evicting it first, and keeps pointer map plus
// order list synchronized even when stale/duplicate order entries are present.
fn test_ple_vram_hot_lru_cap_eviction_and_order_sync() {
	mut pt := ple.PleTable{
		hot_rows_cap: 2
	}
	mut p1 := u64(0x11)
	mut p2 := u64(0x22)
	mut p3 := u64(0x33)
	pt.promote_to_vram_hot(1, voidptr(&p1))
	pt.promote_to_vram_hot(2, voidptr(&p2))
	assert pt.vram_hot_ptrs.len == 2
	assert pt.vram_hot_order == [u32(1), u32(2)]

	// Touch row 1 (the LRU end): it must move to MRU, so row 2 is evicted next.
	pt.promote_to_vram_hot(1, voidptr(&p1))
	assert pt.vram_hot_order == [u32(2), u32(1)]
	pt.promote_to_vram_hot(3, voidptr(&p3))
	assert pt.vram_hot_ptrs.len == 2
	assert pt.vram_hot_order == [u32(1), u32(3)]
	assert pt.is_vram_hot(1)
	assert !pt.is_vram_hot(2)
	assert pt.is_vram_hot(3)

	// Duplicate/stale order entries are repaired without desyncing map/order.
	pt.vram_hot_order = [u32(2), u32(1), u32(2)]
	pt.promote_to_vram_hot(1, voidptr(&p1))
	assert pt.vram_hot_order == [u32(2), u32(1)]
	pt.vram_hot_order = [u32(99), u32(1), u32(2)]
	pt.promote_to_vram_hot(3, voidptr(&p3))
	assert pt.vram_hot_ptrs.len == 2
	assert pt.vram_hot_order == [u32(1), u32(3)]
	assert pt.is_vram_hot(1)
	assert !pt.is_vram_hot(2)
	assert pt.is_vram_hot(3)
	for k, _ in pt.vram_hot_ptrs {
		assert k in pt.vram_hot_order
	}
	for k in pt.vram_hot_order {
		assert k in pt.vram_hot_ptrs
	}

	// Cap 0 disables tracking; close clears both map and order.
	pt.hot_rows_cap = 0
	pt.promote_to_vram_hot(4, voidptr(&p3))
	assert !pt.is_vram_hot(4)
	pt.close()
	assert pt.vram_hot_ptrs.len == 0
	assert pt.vram_hot_order.len == 0
}

fn test_moe_prefetch_queue_drain_ready_fast_and_partial_paths() {
	mut q := new_moe_prefetch_queue(16)
	assert q.drain_ready() == 0

	// All-ready fast path clears in-place without reallocating.
	for i in 0 .. 12 {
		q.enqueue(i, i % 4, u64(i * 4096), 4096)
	}
	assert q.entries.len == 12
	assert q.drain_ready() == 12
	assert q.entries.len == 0
	assert q.drained_count == 12

	// Partial-ready path compacts unready entries in-place and preserves order.
	q.enqueue(1, 0, 0, 1024)
	q.enqueue(2, 1, 1024, 1024)
	q.enqueue(3, 2, 2048, 1024)
	q.enqueue(4, 3, 3072, 1024)
	q.entries[1].ready = false
	q.entries[3].ready = false
	assert q.drain_ready() == 2
	assert q.entries.len == 2
	assert q.entries[0].layer_idx == 2 && !q.entries[0].ready
	assert q.entries[1].layer_idx == 4 && !q.entries[1].ready
	assert q.drained_count == 14
}

fn test_compute_model_weight_fingerprint_v2_detects_content_change() {
	tmp := os.join_path(os.temp_dir(), 'esv_wk_fp_v2_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		if os.exists(tmp) {
			os.rmdir_all(tmp) or { panic(err) }
		}
	}
	shard := os.join_path(tmp, 'model-00001-of-00001.safetensors')
	os.write_file_array(shard, []u8{len: 128, init: u8(0x11)}) or { panic(err) }
	mm := manifest.ModelManifest{
		dir:    tmp
		shards: [
			manifest.SafetensorsFile{
				path:        shard
				data_offset: 8
			},
		]
	}
	fp1 := compute_model_weight_fingerprint_v2(mm, false) or { panic(err) }
	fp1_skip := compute_model_weight_fingerprint_v2(mm, true) or { panic(err) }
	assert fp1.len == 64
	assert fp1 == (compute_model_weight_fingerprint_v2(mm, false) or { panic(err) })
	assert fp1 != fp1_skip
	// Mutating bytes inside the 64 KiB sample window must change v2 fingerprint.
	os.write_file_array(shard, []u8{len: 128, init: u8(0x22)}) or { panic(err) }
	fp2 := compute_model_weight_fingerprint_v2(mm, false) or { panic(err) }
	assert fp2 != fp1
}

fn test_weight_keeper_stat_sig_validation() {
	// L1.2/A-16: verify stat_sig checks regular files and rejects missing paths cleanly.
	mut missing_err := false
	_ := pread_shard_bounded_parallel('/nonexistent_esv_wk_shard.safetensors', 0, 16, 1) or {
		missing_err = true
		[]u8{}
	}
	assert missing_err
}

fn test_pread_shard_bounded_parallel_round_trip_and_bounds() {
	tmp := os.join_path(os.temp_dir(), 'esv_l12_pread_${os.getpid()}')
	if os.exists(tmp) {
		os.rmdir_all(tmp) or { panic(err) }
	}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		if os.exists(tmp) {
			os.rmdir_all(tmp) or { panic(err) }
		}
	}
	shard := os.join_path(tmp, 'model.safetensors')
	// 2.5 MiB payload spans 3 x 1 MiB chunks.
	total := 2 * 1024 * 1024 + 512 * 1024
	mut src := []u8{len: total}
	for i := 0; i < total; i++ {
		src[i] = u8((i * 29 + 7) & 0xff)
	}
	os.write_file_array(shard, src) or { panic(err) }
	got := pread_shard_bounded_parallel(shard, 0, u64(total), 3) or { panic(err) }
	assert got.len == total
	assert got == src

	// Out-of-bounds read must fail closed.
	mut oob_err := false
	_ := pread_shard_bounded_parallel(shard, u64(total - 8), u64(16), 2) or {
		oob_err = true
		[]u8{}
	}
	assert oob_err, 'expected out-of-bounds pread_shard_bounded_parallel to fail closed'
	assert (pread_shard_bounded_parallel(shard, 0, 0, 2) or { panic(err) }).len == 0
}

fn test_gdn_loader_env_options_and_deltalog_window() {
	prev := get_gdn_loader_env_options()
	defer {
		set_gdn_loader_env_options(prev)
	}
	set_gdn_loader_env_options(GdnLoaderEnvOptions{})
	def_opts := get_gdn_loader_env_options()
	assert !def_opts.gdn_state_int8
	assert def_opts.deltalog_window == 16

	weight_bytes := u64(4) * 1024 * 1024 * 1024
	mm := manifest.ModelManifest{
		cfg:         manifest.ModelConfig{
			arch:                    'Qwen3NextForCausalLM'
			model_type:              'qwen3_next'
			num_hidden_layers:       16
			num_attention_heads:     16
			num_key_value_heads:     4
			head_dim:                128
			hidden_size:             2048
			full_attention_interval: 4
			linear_num_key_heads:    16
			linear_num_value_heads:  48
			linear_key_head_dim:     128
			linear_value_head_dim:   128
			linear_conv_kernel_dim:  4
			num_experts:             8
			num_experts_per_tok:     2
		}
		shards:      [
			manifest.SafetensorsFile{
				path:        '/synthetic/model-00001.safetensors'
				header_size: 64
				data_offset: 72
				tensors:     {
					'model.layers.0.weight': manifest.TensorMeta{
						name:   'model.layers.0.weight'
						dtype:  'BF16'
						shape:  [i64(1)]
						offset: 0
						length: weight_bytes
					}
				}
			},
		]
		total_bytes: weight_bytes
	}

	plan_dl0 := plan_model_arenas_with_gdn_opts(mm, 2, 4096, 16384, 96.0, 65536, 8.0, true,
		true, GdnLoaderEnvOptions{
		gdn_state_int8:  false
		deltalog_window: 0
	}) or { panic(err) }
	plan_dl8 := plan_model_arenas_with_gdn_opts(mm, 2, 4096, 16384, 96.0, 65536, 8.0, true,
		true, GdnLoaderEnvOptions{
		gdn_state_int8:  false
		deltalog_window: 8
	}) or { panic(err) }
	plan_dl16 := plan_model_arenas_with_gdn_opts(mm, 2, 4096, 16384, 96.0, 65536, 8.0, true,
		true, GdnLoaderEnvOptions{
		gdn_state_int8:  false
		deltalog_window: 16
	}) or { panic(err) }
	assert plan_dl0.resolved_max_batch > plan_dl8.resolved_max_batch
	assert plan_dl8.resolved_max_batch > plan_dl16.resolved_max_batch

	set_gdn_loader_env_options(GdnLoaderEnvOptions{
		gdn_state_int8:  true
		deltalog_window: 8
	})
	plan_opts_i8 := plan_model_arenas_with_opts(mm, 2, 4096, 16384, 96.0, 65536, 8.0, true,
		true) or { panic(err) }
	plan_knobs_f32 := plan_model_arenas_with_knobs(mm, 2, 4096, 16384, 96.0, 65536, 8.0, true,
		true, false) or { panic(err) }
	assert plan_opts_i8.resolved_max_batch < plan_dl8.resolved_max_batch
	assert plan_knobs_f32.resolved_max_batch == plan_dl8.resolved_max_batch
}

fn test_device_arena_dynamic_region_ptr_bounds_and_gdn_flag() {
	mut dummy := [1024]u8{}
	mut static_dummy := u8(1)
	base := unsafe { voidptr(&dummy[0]) }
	static_ptr := unsafe { voidptr(&static_dummy) }
	mut a := DeviceArena{
		dynamic_base_ptr:  base
		dynamic_allocated: true
		dynamic_size:      1024
		dynamic_kv_off:    0
		dynamic_sk_off:    256
		dynamic_gdn_off:   512
		dynamic_has_gdn:   true
		region_ptrs:       {
			'weights':               static_ptr
			'kv_pool_nvfp4':         unsafe { nil }
			'sealkv_fp16_sink_tail': unsafe { nil }
			'gdn_base_and_stage':    unsafe { nil }
		}
	}
	assert a.region_ptr('missing') == none
	kv_p := a.region_ptr('kv_pool_nvfp4') or { panic('expected kv_pool_nvfp4') }
	sk_p := a.region_ptr('sealkv_fp16_sink_tail') or { panic('expected sealkv_fp16_sink_tail') }
	gdn_p := a.region_ptr('gdn_base_and_stage') or { panic('expected gdn_base_and_stage') }
	w_p := a.region_ptr('weights') or { panic('expected weights') }
	assert u64(kv_p) == u64(base)
	assert u64(sk_p) == u64(base) + 256
	assert u64(gdn_p) == u64(base) + 512
	assert u64(w_p) == u64(static_ptr)

	// Exact dynamic_size boundary succeeds; > dynamic_size fails closed.
	a.dynamic_kv_off = 1024
	kv_edge := a.region_ptr('kv_pool_nvfp4') or { panic('exact dynamic_size edge must succeed') }
	assert u64(kv_edge) == u64(base) + 1024
	a.dynamic_kv_off = 1025
	assert a.region_ptr('kv_pool_nvfp4') == none
	a.dynamic_sk_off = 1025
	assert a.region_ptr('sealkv_fp16_sink_tail') == none
	a.dynamic_gdn_off = 1025
	assert a.region_ptr('gdn_base_and_stage') == none

	// dynamic_has_gdn == false hides gdn_base_and_stage even with valid offset.
	a.dynamic_gdn_off = 512
	a.dynamic_has_gdn = false
	assert a.region_ptr('gdn_base_and_stage') == none

	// When dynamic_allocated is false, region_ptr falls back to region_ptrs.
	a.dynamic_allocated = false
	a.region_ptrs['kv_pool_nvfp4'] = static_ptr
	kv_fb := a.region_ptr('kv_pool_nvfp4') or { panic('expected fallback ptr') }
	assert u64(kv_fb) == u64(static_ptr)
}

fn test_dynamic_layout_matches_accounting_and_prefetch_drain_guards() {
	mut dummy := [1024]u8{}
	base := unsafe { voidptr(&dummy[0]) }
	base_arena := DeviceArena{
		dry_run:           false
		dynamic_allocated: true
		dynamic_base_ptr:  base
		dynamic_size:      1024
		dynamic_kv_off:    0
		dynamic_sk_off:    256
		dynamic_gdn_off:   512
		dynamic_has_gdn:   true
	}
	assert dynamic_layout_matches(&base_arena, 1024, 0, 256, 512, true)
	assert !dynamic_layout_matches(&DeviceArena{
		...base_arena
		dry_run: true
	}, 1024, 0, 256, 512, true)
	assert !dynamic_layout_matches(&DeviceArena{
		...base_arena
		dynamic_allocated: false
	}, 1024, 0, 256, 512, true)
	assert !dynamic_layout_matches(&DeviceArena{
		...base_arena
		dynamic_base_ptr: unsafe { nil }
	}, 1024, 0, 256, 512, true)
	assert !dynamic_layout_matches(&base_arena, 1025, 0, 256, 512, true)
	assert !dynamic_layout_matches(&base_arena, 1024, 1, 256, 512, true)
	assert !dynamic_layout_matches(&base_arena, 1024, 0, 257, 512, true)
	assert !dynamic_layout_matches(&base_arena, 1024, 0, 256, 513, true)
	assert !dynamic_layout_matches(&base_arena, 1024, 0, 256, 512, false)

	// Accounting boundary: loaded_bytes == weight_cursor succeeds; +1 fails closed.
	shard_loader_check_accounting(512, 512) or { panic('equal accounting must succeed: ${err}') }
	shard_loader_check_accounting(256, 512) or { panic('loaded <= cursor must succeed: ${err}') }
	mut acct_failed := false
	shard_loader_check_accounting(513, 512) or { acct_failed = true }
	assert acct_failed, 'loaded_bytes > weight_cursor must fail closed'

	// Prefetch drain invariant: exact equality succeeds; short or excess fails closed.
	moe_prefetch_verify_drain(3, 3) or { panic('matching drain count must succeed: ${err}') }
	mut drain_short := false
	moe_prefetch_verify_drain(3, 2) or { drain_short = true }
	assert drain_short, 'short drain count must fail closed'
	mut drain_over := false
	moe_prefetch_verify_drain(3, 4) or { drain_over = true }
	assert drain_over, 'excess drain count must fail closed'
}

fn test_loader_overflow_q4bin_fp_err_and_peer_uid() {
	assert (checked_add_u64(5, 7) or { panic(err) }) == 12
	if _ := checked_add_u64(~u64(0), 1) {
		assert false, 'checked_add_u64 must fail on overflow'
	}
	assert (checked_mul_u64(6, 7) or { panic(err) }) == 42
	if _ := checked_mul_u64(~u64(0), 2) {
		assert false, 'checked_mul_u64 must fail on overflow'
	}
	assert (checked_align_up_u64(257, 256) or { panic(err) }) == 512
	assert (checked_align_up_u64(~u64(0) - 255, 256) or { panic(err) }) == ~u64(0) - 255
	for bad in [[u64(0), u64(0)], [u64(10), u64(3)], [~u64(0), u64(256)]] {
		if _ := checked_align_up_u64(bad[0], bad[1]) {
			assert false, 'checked_align_up_u64(${bad[0]}, ${bad[1]}) must fail'
		}
	}
	hc_ok := compute_hc_int8_headroom(2560, 4, 320, 1, 0) or { panic(err) }
	assert hc_ok == u64(26564096)
	hc_non_i4 := compute_hc_int8_headroom(2048, 4, 320, 1, 0) or { panic(err) }
	assert hc_non_i4 == u64(15967232)
	if _ := compute_hc_int8_headroom(2048, 4, 320, ~u64(0), 0) {
		assert false, 'compute_hc_int8_headroom must fail on overflow'
	}

	mut aa := new_arena_allocator(0)
	aa.cursor = ~u64(0) - 10
	if _ := aa.reserve('overflow', 20) {
		assert false, 'ArenaAllocator.reserve must fail on u64 overflow'
	}
	mut da := DeviceArena{
		dry_run: true
	}
	if _ := da.reallocate_dynamic(~u64(0), 1, 0) {
		assert false, 'DeviceArena.reallocate_dynamic must fail on u64 overflow'
	}

	mut sl := ShardLoader{
		q4bin_error: 'corrupt q4bin boom'
	}
	mut q4_err := ''
	_ = sl.read_loc_bytes_cached(manifest.TensorLoc{
		shard_path: '/nonexistent_esv_shard.safetensors'
		meta:       manifest.TensorMeta{
			name:   'w'
			dtype:  'F32'
			length: 4
		}
	}) or {
		q4_err = err.msg()
		[]u8{}
	}
	assert q4_err == 'corrupt q4bin boom'

	missing_mm := manifest.ModelManifest{
		dir:    os.temp_dir()
		shards: [
			manifest.SafetensorsFile{
				path: os.join_path(os.temp_dir(), 'no_such_wk_shard_${os.getpid()}.safetensors')
			},
		]
	}
	if _ := compute_model_weight_fingerprint_v2(missing_mm, false) {
		assert false, 'compute_model_weight_fingerprint_v2 must fail closed on missing shard'
	}
	assert sys.check_peer_uid(-1) < 0
}
