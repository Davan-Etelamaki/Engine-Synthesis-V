// Scope: Textual inversion safetensors loading, mtime registry refresh, and immutable prompt patches.
// Targets: single- and multi-encoder loads, multi-token trigger splices, weight scaling, dim mismatch reject.
// Invariants: zero cross-request bleed across prompts (A -> B -> plain) and base tables stay untouched.
module diffusion

import encoding.binary
import math
import os

fn ti_write_safetensors(path string, header_json string, payload []u8) {
	hdr_bytes := header_json.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + payload.len}
	binary.little_endian_put_u64(mut buf[0..8], u64(hdr_bytes.len))
	copy(mut buf[8..8 + hdr_bytes.len], hdr_bytes)
	if payload.len > 0 {
		copy(mut buf[8 + hdr_bytes.len..], payload)
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn ti_append_f32_le(mut dst []u8, vals []f32) {
	for v in vals {
		mut tmp := []u8{len: 4}
		binary.little_endian_put_u32(mut tmp, math.f32_bits(v))
		dst << tmp
	}
}

fn make_ti_tmp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_diff_ti_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn test_ti_single_and_multi_encoder_loading_and_splice() {
	dir := make_ti_tmp_dir('load')
	defer {
		os.rmdir_all(dir) or {}
	}

	// Single-tensor multi-token embedding [2, 4] = 8 f32 = 32 bytes
	single_path := os.join_path(dir, 'neon_style.safetensors')
	mut s_pay := []u8{}
	ti_append_f32_le(mut s_pay, [f32(1.0), 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0])
	s_hdr := '{"emb_params":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}}'
	ti_write_safetensors(single_path, s_hdr, s_pay)

	// Multi-encoder embedding with clip_l [1, 4] and qwen_vl [2, 4]
	multi_path := os.join_path(dir, 'cyber_look.safetensors')
	mut m_pay := []u8{}
	ti_append_f32_le(mut m_pay, [f32(0.5), 1.0, 1.5, 2.0])
	ti_append_f32_le(mut m_pay, [f32(2.0), 0.0, -2.0, 4.0, 1.0, 1.0, 1.0, 1.0])
	m_hdr := '{
		"clip_l":{"dtype":"F32","shape":[1,4],"data_offsets":[0,16]},
		"qwen_vl":{"dtype":"F32","shape":[2,4],"data_offsets":[16,48]}
	}'
	ti_write_safetensors(multi_path, m_hdr, m_pay)

	mut reg := new_embedding_registry()
	loaded_n := reg.refresh_dir(dir) or { panic(err) }
	assert loaded_n == 2
	assert reg.list() == ['cyber_look', 'neon_style']

	// Prompt A: both triggers, angle brackets + explicit weight scaling
	patch_a := build_prompt_embedding_patch(&reg, 'portrait in <neon_style> and cyber_look',
		[EmbeddingUnit{ name: 'neon_style', weight: 0.5 }], 'qwen_vl', 4) or { panic(err) }
	assert patch_a.slices.len == 2
	assert patch_a.hidden_dim == 4
	assert patch_a.slices[0].trigger == 'neon_style'
	assert patch_a.slices[0].num_tokens == 2
	assert math.abs(patch_a.slices[0].vectors[0] - 0.5) < 1e-6
	assert math.abs(patch_a.slices[0].vectors[3] - 2.0) < 1e-6
	assert patch_a.slices[1].trigger == 'cyber_look'
	assert math.abs(patch_a.slices[1].vectors[0] - 2.0) < 1e-6
	assert patch_a.segments.len == 4
	assert patch_a.segments[0].kind == .text && patch_a.segments[0].text == 'portrait in '
	assert patch_a.segments[1].kind == .embedding && patch_a.segments[1].slice_index == 0
	assert patch_a.segments[2].kind == .text && patch_a.segments[2].text == ' and '
	assert patch_a.segments[3].kind == .embedding && patch_a.segments[3].slice_index == 1

	// Segment-based token index resolution is immune to template prefix shifts (e.g. drop_idx=34).
	tok_fn := fn (s string) []u32 {
		parts := s.trim_space().split(' ').filter(it.len > 0)
		mut ids := []u32{len: parts.len}
		for i, _ in parts {
			ids[i] = u32(10 + i)
		}
		return ids
	}
	ids_a, pos_a := patch_a.resolve_token_positions(tok_fn, 34)
	assert ids_a.len == 3 // 'portrait', 'in', 'and'
	assert pos_a == [36, 37] // 34 + 2, 34 + 3

	// Prompt B: only clip_l for cyber_look
	patch_b := build_prompt_embedding_patch(&reg, 'cyber_look skyline', []EmbeddingUnit{},
		'clip_l', 4) or { panic(err) }
	assert patch_b.slices.len == 1
	assert patch_b.slices[0].num_tokens == 1
	assert math.abs(patch_b.slices[0].vectors[2] - 1.5) < 1e-6
	assert patch_b.segments.len == 2
	assert patch_b.segments[0].kind == .embedding && patch_b.segments[0].slice_index == 0
	assert patch_b.segments[1].kind == .text && patch_b.segments[1].text == ' skyline'

	// Plain prompt: zero bleed from A or B
	patch_plain := build_prompt_embedding_patch(&reg, 'ordinary landscape photo', []EmbeddingUnit{},
		'qwen_vl', 4) or { panic(err) }
	assert patch_plain.slices.len == 0
	assert patch_plain.embedding_names.len == 0
	assert patch_plain.segments.len == 1 && patch_plain.segments[0].kind == .text

	// Original patch_a remains untouched
	assert patch_a.slices.len == 2
	assert math.abs(patch_a.slices[0].vectors[0] - 0.5) < 1e-6
}

fn test_ti_hidden_dim_mismatch_rejected_and_mtime_refresh() {
	dir := make_ti_tmp_dir('mismatch')
	defer {
		os.rmdir_all(dir) or {}
	}
	p := os.join_path(dir, 'emb.safetensors')
	mut pay1 := []u8{}
	ti_append_f32_le(mut pay1, [f32(1.0), 2.0, 3.0, 4.0])
	ti_write_safetensors(p, '{"emb_params":{"dtype":"F32","shape":[1,4],"data_offsets":[0,16]}}', pay1)

	mut reg := new_embedding_registry()
	reg.load_file(p, 'emb') or { panic(err) }

	// Wrong expected hidden dim must fail default-DENY
	mut dim_err := false
	build_prompt_embedding_patch(&reg, 'use emb here', []EmbeddingUnit{}, 'default', 8) or {
		dim_err = true
	}
	assert dim_err

	// Unchanged mtime -> 0 reloads
	reloaded_same := reg.refresh_dir(dir) or { panic(err) }
	assert reloaded_same == 0

	// Remove works
	assert reg.remove('emb')
	assert !reg.remove('emb')
	assert reg.list().len == 0
}

fn test_resolve_arch_embedding_patch_multi_encoder() {
	dir := make_ti_tmp_dir('multi_enc')
	defer {
		os.rmdir_all(dir) or {}
	}
	make_vec_file := fn (dir_p string, fname string, dim int, val f32) string {
		path := os.join_path(dir_p, fname)
		mut vec := []f32{len: dim, init: val}
		mut pay := []u8{}
		ti_append_f32_le(mut pay, vec)
		nbytes := dim * 4
		hdr := '{"emb_params":{"dtype":"F32","shape":[1,${dim}],"data_offsets":[0,${nbytes}]}}'
		ti_write_safetensors(path, hdr, pay)
		return path
	}
	p_g := make_vec_file(dir, 'style_g.safetensors', 1280, 0.25)
	p_t5 := make_vec_file(dir, 'style_t5.safetensors', 4096, 0.5)
	mut reg := new_embedding_registry()
	reg.load_file(p_g, 'style_g') or { panic(err) }
	reg.load_file(p_t5, 'style_t5') or { panic(err) }

	// SDXL resolves clip_g (1280) embedding when clip_l (768) does not match.
	pg := resolve_arch_embedding_patch(&reg, 'a style_g painting', []EmbeddingUnit{}, .sdxl) or {
		panic(err)
	}
	assert pg.hidden_dim == 1280
	assert pg.slices.len == 1

	// SD3.5 and FLUX.1 resolve t5_xxl (4096) embedding when clip_l/clip_g do not match.
	pt_sd35 := resolve_arch_embedding_patch(&reg, 'a style_t5 landscape', []EmbeddingUnit{},
		.sd35) or { panic(err) }
	assert pt_sd35.hidden_dim == 4096
	assert pt_sd35.slices.len == 1

	pt_flux1 := resolve_arch_embedding_patch(&reg, 'a style_t5 portrait', []EmbeddingUnit{},
		.flux1) or { panic(err) }
	assert pt_flux1.hidden_dim == 4096
	assert pt_flux1.slices.len == 1

	// Single-encoder arch (sd15) rejects 1280-dim embedding fail-closed.
	mut rejected_sd15 := false
	resolve_arch_embedding_patch(&reg, 'a style_g painting', []EmbeddingUnit{}, .sd15) or {
		rejected_sd15 = true
	}
	assert rejected_sd15

	// Missing requested embedding fails immediately on multi-encoder arch.
	mut rejected_missing := false
	resolve_arch_embedding_patch(&reg, 'plain prompt', [
		EmbeddingUnit{
			name:   'no_such_emb'
			weight: 1.0
		},
	], .sdxl) or { rejected_missing = true }
	assert rejected_missing
}
