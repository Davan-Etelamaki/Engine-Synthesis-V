// Scope: LoRA safetensors parsing, key remapping, prompt tag extraction, and CPU oracle math.
// Targets: Kohya/PEFT/LyCORIS-DoRA headers, F32/F16/BF16 weight loads, step windowing, A->B->none identity.
// Invariants: malformed headers and non-finite tags are rejected safely without mutating base outputs.
module engine

import cuda
import encoding.binary
import math
import os
import diffusion.core
import diffusion.gpu_weights

fn lora_write_test_safetensors(path string, header_json string, payload []u8) {
	hdr_bytes := header_json.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + payload.len}
	binary.little_endian_put_u64(mut buf[0..8], u64(hdr_bytes.len))
	copy(mut buf[8..8 + hdr_bytes.len], hdr_bytes)
	if payload.len > 0 {
		copy(mut buf[8 + hdr_bytes.len..], payload)
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn append_f32_le(mut dst []u8, vals []f32) {
	for v in vals {
		mut tmp := []u8{len: 4}
		binary.little_endian_put_u32(mut tmp, math.f32_bits(v))
		dst << tmp
	}
}

fn append_bf16_le(mut dst []u8, vals []f32) {
	for v in vals {
		bits := u16(math.f32_bits(v) >> 16)
		mut tmp := []u8{len: 2}
		binary.little_endian_put_u16(mut tmp, bits)
		dst << tmp
	}
}

fn make_lora_tmp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_diff_lora_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn test_parse_kohya_peft_and_dora_safetensors() {
	dir := make_lora_tmp_dir('parse')
	defer {
		os.rmdir_all(dir) or {}
	}

	// 1. Kohya format with alpha tensor (rank=2, in_dim=4, out_dim=3, alpha=4 -> scale=2.0)
	kohya_path := os.join_path(dir, 'kohya.safetensors')
	mut k_pay := []u8{}
	// down [2, 4] = 8 f32 = 32 bytes
	append_f32_le(mut k_pay, [f32(1.0), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
	// up [3, 2] = 6 f32 = 24 bytes
	append_f32_le(mut k_pay, [f32(0.5), 0.0, 0.0, 0.5, 0.25, 0.25])
	// alpha scalar = 4.0 (4 bytes)
	append_f32_le(mut k_pay, [f32(4.0)])
	k_hdr := '{
		"__metadata__": {"ss_base_model_version": "qwen_image_21"},
		"lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, 32]},
		"lora_unet_transformer_blocks_0_attn_to_q.lora_up.weight": {"dtype": "F32", "shape": [3, 2], "data_offsets": [32, 56]},
		"lora_unet_transformer_blocks_0_attn_to_q.alpha": {"dtype": "F32", "shape": [], "data_offsets": [56, 60]}
	}'
	lora_write_test_safetensors(kohya_path, k_hdr, k_pay)
	kp := core.parse_lora_safetensors(kohya_path, 'style_k') or { panic(err) }
	assert kp.format == .kohya
	assert kp.arch_hint == 'qwen_image_21'
	assert kp.pairs.len == 1
	assert kp.pairs[0].rank == 2
	assert kp.pairs[0].in_dim == 4
	assert kp.pairs[0].out_dim == 3
	assert math.abs(kp.pairs[0].alpha - 4.0) < 1e-6
	assert math.abs(kp.pairs[0].scale - 2.0) < 1e-6
	a_w, b_w := core.load_lora_weights_f32_pair(kohya_path, &kp.pairs[0]) or { panic(err) }
	assert a_w.len == 8
	assert b_w.len == 6
	assert math.abs(b_w[0] - 0.5) < 1e-6

	// 2. Diffusers/PEFT format with BF16 tensors
	peft_path := os.join_path(dir, 'peft.safetensors')
	mut p_pay := []u8{}
	append_bf16_le(mut p_pay, [f32(1.0), 2.0, 3.0, 4.0])
	append_bf16_le(mut p_pay, [f32(0.5), -0.5, 1.0, -1.0])
	p_hdr := '{
		"transformer.double_blocks.0.img_attn.qkv.lora_A.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
		"transformer.double_blocks.0.img_attn.qkv.lora_B.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [8, 16]}
	}'
	lora_write_test_safetensors(peft_path, p_hdr, p_pay)
	pp := core.parse_lora_safetensors(peft_path, 'style_p') or { panic(err) }
	assert pp.format == .diffusers_peft
	assert pp.arch_hint == 'flux'
	assert pp.pairs.len == 1
	assert math.abs(pp.pairs[0].scale - 1.0) < 1e-6
	pa, pb := core.load_lora_weights_f32_pair(peft_path, &pp.pairs[0]) or { panic(err) }
	assert math.abs(pa[3] - 4.0) < 1e-2
	assert math.abs(pb[1] - (-0.5)) < 1e-2

	// 3. LyCORIS DoRA detection
	dora_path := os.join_path(dir, 'dora.safetensors')
	mut d_pay := []u8{}
	append_f32_le(mut d_pay, [f32(1.0), 0.0, 0.0, 1.0])
	append_f32_le(mut d_pay, [f32(0.5), 0.5, -0.5, 0.5])
	append_f32_le(mut d_pay, [f32(1.0), 1.0])
	d_hdr := '{
		"lora_unet_blocks_0_proj.lora_down.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
		"lora_unet_blocks_0_proj.lora_up.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [16, 32]},
		"lora_unet_blocks_0_proj.dora_scale": {"dtype": "F32", "shape": [2], "data_offsets": [32, 40]}
	}'
	lora_write_test_safetensors(dora_path, d_hdr, d_pay)
	dp := core.parse_lora_safetensors(dora_path, 'style_d') or { panic(err) }
	assert dp.format == .lycoris_dora
	assert dp.pairs[0].dora_scale_key.ends_with('.dora_scale')
}

fn test_remap_lora_keys_across_archs() {
	assert core.remap_lora_key('lora_unet_transformer_blocks_0_attn_to_q', .qwen_image_21) == 'transformer_blocks.0.attn.to_q'
	assert core.remap_lora_key('transformer.transformer_blocks.3.attn.qkv', .flux1) == 'double_blocks.3.attn.qkv'
	assert core.remap_lora_key('diffusion_model.transformer_blocks.1.proj', .sd35) == 'joint_blocks.1.proj'
	assert core.remap_lora_key('lora_model.blocks.2.mlp', .qwen_image_v1) == 'transformer_blocks.2.mlp'
	assert core.remap_lora_key('lora_unet_down_blocks_1_attentions_0_to_v', .sdxl) == 'down_blocks.1.attentions.0.to_v'
	assert core.remap_lora_key('model.transformer_blocks.0.to_k', .sd15) == 'transformer_blocks.0.to_k'
	assert core.remap_lora_key('transformer.single_transformer_blocks.4.proj', .flux3_klein) == 'single_transformer_blocks.4.proj'
	assert core.remap_lora_key('transformer.single_transformer_blocks.4.proj', .flux1) == 'single_blocks.4.proj'
}

fn test_prompt_extraction_step_window_and_merge() {
	cleaned, units := core.extract_prompt_loras('a studio photo <lora:cinematic:0.8> <lora:detail:0.6:0.2> <lora:bad:nan> <lora::1.0> <lora:inf_t:inf> sharp lighting')
	assert cleaned == 'a studio photo sharp lighting'
	assert units.len == 2
	assert units[0].name == 'cinematic'
	assert math.abs(units[0].weight - 0.8) < 1e-6
	assert math.abs(units[0].text_weight - 0.8) < 1e-6
	assert units[1].name == 'detail'
	assert math.abs(units[1].weight - 0.6) < 1e-6
	assert math.abs(units[1].text_weight - 0.2) < 1e-6

	windowed := [
		core.LoraUnit{ name: 'early', weight: 1.0, start_step: 0.0, end_step: 0.5 },
		core.LoraUnit{ name: 'late', weight: 0.7, start_step: 0.4, end_step: 1.0 },
		core.LoraUnit{ name: 'zero', weight: 0.0, start_step: 0.0, end_step: 1.0 },
	]
	a02 := core.active_loras_for_step(windowed, 0.2)
	assert a02.len == 1 && a02[0].name == 'early'
	a045 := core.active_loras_for_step(windowed, 0.45)
	assert a045.len == 2
	a09 := core.active_loras_for_step(windowed, 0.9)
	assert a09.len == 1 && a09[0].name == 'late'

	explicit := [core.LoraUnit{ name: 'cinematic', weight: 1.2 }]
	merged := core.merge_lora_units(explicit, units)
	assert merged.len == 2
	assert merged[0].name == 'cinematic' && math.abs(merged[0].weight - 1.2) < 1e-6
	assert merged[1].name == 'detail'
}

fn test_lora_cpu_oracle_non_destructive_a_b_none() {
	// x: [2, 3], baseline out: [2, 2]
	x := [f32(1.0), 2.0, -1.0, 0.5, -0.5, 1.5]
	base := [f32(0.25), -0.75, 1.1, 0.3]

	// Adapter A (rank 1)
	la := core.RuntimeLoraLayer{
		a_weights: [f32(1.0), -1.0, 2.0]
		b_weights: [f32(0.5), -0.25]
		rank:      1
		in_dim:    3
		out_dim:   2
		scale:     1.0
	}
	// Adapter B (rank 1)
	lb := core.RuntimeLoraLayer{
		a_weights: [f32(0.0), 1.0, 1.0]
		b_weights: [f32(-1.0), 2.0]
		rank:      1
		in_dim:    3
		out_dim:   2
		scale:     0.5
	}

	mut out_a := base.clone()
	core.apply_lora_stack_cpu_f32(x, mut out_a, 2, 3, 2, [la]) or { panic(err) }
	// row0: x.A = 1 - 2 - 2 = -3; delta = [-1.5, 0.75]
	assert math.abs(out_a[0] - (0.25 - 1.5)) < 1e-6
	assert math.abs(out_a[1] - (-0.75 + 0.75)) < 1e-6

	mut out_b := base.clone()
	core.apply_lora_stack_cpu_f32(x, mut out_b, 2, 3, 2, [lb]) or { panic(err) }
	// row0: x.A = 2 - 1 = 1; delta = 0.5 * [-1, 2] = [-0.5, 1.0]
	assert math.abs(out_b[0] - (0.25 - 0.5)) < 1e-6
	assert math.abs(out_b[1] - (-0.75 + 1.0)) < 1e-6

	mut out_none := base.clone()
	core.apply_lora_stack_cpu_f32(x, mut out_none, 2, 3, 2, []) or { panic(err) }
	assert out_none == base
}

fn test_corrupt_safetensors_header_rejected() {
	dir := make_lora_tmp_dir('corrupt')
	defer {
		os.rmdir_all(dir) or {}
	}
	bad_len_path := os.join_path(dir, 'bad_len.safetensors')
	os.write_file_array(bad_len_path, [u8(0xff), 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]) or {
		panic(err)
	}
	mut failed_len := false
	core.parse_lora_safetensors(bad_len_path, 'x') or { failed_len = true }
	assert failed_len

	oob_path := os.join_path(dir, 'oob.safetensors')
	oob_hdr := '{"a.lora_down.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,999]},"a.lora_up.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[999,1015]}}'
	lora_write_test_safetensors(oob_path, oob_hdr, [u8(0), 1, 2, 3])
	mut failed_oob := false
	core.parse_lora_safetensors(oob_path, 'x') or { failed_oob = true }
	assert failed_oob

	// u64 overflow in data_offset + end must be rejected cleanly.
	ovf_path := os.join_path(dir, 'ovf.safetensors')
	ovf_hdr := '{"a.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,18446744073709551615]}}'
	lora_write_test_safetensors(ovf_path, ovf_hdr, [u8(0), 1, 2, 3])
	mut failed_ovf := false
	core.parse_lora_safetensors(ovf_path, 'x') or { failed_ovf = true }
	assert failed_ovf

	// Byte-size mismatch against dtype * shape must be rejected in header validation.
	mismatch_path := os.join_path(dir, 'mismatch.safetensors')
	mismatch_hdr := '{"a.lora_down.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]},"a.lora_up.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[8,24]}}'
	lora_write_test_safetensors(mismatch_path, mismatch_hdr, []u8{len: 24})
	mut failed_mm := false
	core.parse_lora_safetensors(mismatch_path, 'x') or { failed_mm = true }
	assert failed_mm
}

fn test_lycoris_loha_lokr_locon_and_dora_fp64_oracles() {
	// 1. LoHa safetensors header detection.
	dir := make_lora_tmp_dir('lycoris')
	defer {
		os.rmdir_all(dir) or {}
	}
	loha_path := os.join_path(dir, 'loha.safetensors')
	mut lh_pay := []u8{}
	// w1_a [6, 2]=12, w1_b [2, 4]=8, w2_a [6, 2]=12, w2_b [2, 4]=8, alpha [1]=1 (41 f32 = 164 bytes)
	append_f32_le(mut lh_pay, []f32{len: 40, init: f32(0.5)})
	append_f32_le(mut lh_pay, [f32(4.0)])
	lh_hdr := '{
		"lora_unet_blocks_0_proj.hada_w1_a": {"dtype": "F32", "shape": [6, 2], "data_offsets": [0, 48]},
		"lora_unet_blocks_0_proj.hada_w1_b": {"dtype": "F32", "shape": [2, 4], "data_offsets": [48, 80]},
		"lora_unet_blocks_0_proj.hada_w2_a": {"dtype": "F32", "shape": [6, 2], "data_offsets": [80, 128]},
		"lora_unet_blocks_0_proj.hada_w2_b": {"dtype": "F32", "shape": [2, 4], "data_offsets": [128, 160]},
		"lora_unet_blocks_0_proj.alpha": {"dtype": "F32", "shape": [], "data_offsets": [160, 164]}
	}'
	lora_write_test_safetensors(loha_path, lh_hdr, lh_pay)
	lhp := core.parse_lora_safetensors(loha_path, 'loha') or { panic(err) }
	assert lhp.format == .lycoris_loha
	assert lhp.pairs[0].out_dim == 6
	assert lhp.pairs[0].rank == 2
	assert lhp.pairs[0].in_dim == 4
	assert math.abs(lhp.pairs[0].scale - 2.0) < 1e-6

	// 1b. LoKr full and factorized safetensors header parsing.
	lokr_full_path := os.join_path(dir, 'lokr_full.safetensors')
	mut lkf_pay := []u8{}
	append_f32_le(mut lkf_pay, []f32{len: 12, init: f32(0.25)}) // w1 [2,3]=6, w2 [3,2]=6
	lkf_hdr := '{
		"lora_unet_blocks_0_proj.lokr_w1": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
		"lora_unet_blocks_0_proj.lokr_w2": {"dtype": "F32", "shape": [3, 2], "data_offsets": [24, 48]}
	}'
	lora_write_test_safetensors(lokr_full_path, lkf_hdr, lkf_pay)
	lkfp := core.parse_lora_safetensors(lokr_full_path, 'lokr_full') or { panic(err) }
	assert lkfp.format == .lycoris_lokr
	assert lkfp.pairs[0].out_dim == 6 && lkfp.pairs[0].in_dim == 6 && lkfp.pairs[0].rank == 0
	assert math.abs(lkfp.pairs[0].scale - 1.0) < 1e-6

	lokr_fac_path := os.join_path(dir, 'lokr_fac.safetensors')
	mut lkfa_pay := []u8{}
	// w1_a [2,2]=4, w1_b [2,3]=6, w2_a [4,2]=8, w2_b [2,5]=10, alpha=6 -> scale=3.0
	append_f32_le(mut lkfa_pay, []f32{len: 28, init: f32(0.1)})
	append_f32_le(mut lkfa_pay, [f32(6.0)])
	lkfa_hdr := '{
		"lora_unet_blocks_0_proj.lokr_w1_a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
		"lora_unet_blocks_0_proj.lokr_w1_b": {"dtype": "F32", "shape": [2, 3], "data_offsets": [16, 40]},
		"lora_unet_blocks_0_proj.lokr_w2_a": {"dtype": "F32", "shape": [4, 2], "data_offsets": [40, 72]},
		"lora_unet_blocks_0_proj.lokr_w2_b": {"dtype": "F32", "shape": [2, 5], "data_offsets": [72, 112]},
		"lora_unet_blocks_0_proj.alpha": {"dtype": "F32", "shape": [], "data_offsets": [112, 116]}
	}'
	lora_write_test_safetensors(lokr_fac_path, lkfa_hdr, lkfa_pay)
	lkfap := core.parse_lora_safetensors(lokr_fac_path, 'lokr_fac') or { panic(err) }
	assert lkfap.format == .lycoris_lokr
	assert lkfap.pairs[0].out_dim == 8 && lkfap.pairs[0].in_dim == 15 && lkfap.pairs[0].rank == 2
	assert math.abs(lkfap.pairs[0].scale - 3.0) < 1e-6

	// 2. LoHa math oracle: scale * ((W1a @ W1b) ⊙ (W2a @ W2b)).
	w1a := [f32(1.0), 2.0, 3.0, -1.0]
	w1b := [f32(0.5), -0.5, 1.0, 2.0]
	w2a := [f32(2.0), 0.0, -1.0, 1.5]
	w2b := [f32(-1.0), 0.25, 0.5, 1.0]
	lh := core.apply_loha_delta_f32(w1a, w1b, w2a, w2b, 2, 2, 2, 2, f32(0.5))!
	for r := 0; r < 2; r++ {
		for c := 0; c < 2; c++ {
			mut p1 := 0.0
			mut p2 := 0.0
			for k := 0; k < 2; k++ {
				p1 += f64(w1a[r * 2 + k]) * f64(w1b[k * 2 + c])
				p2 += f64(w2a[r * 2 + k]) * f64(w2b[k * 2 + c])
			}
			want := 0.5 * p1 * p2
			assert math.abs(f64(lh[r * 2 + c]) - want) < 1e-6
		}
	}

	// 3. LoKr math oracle (direct and factorized Kronecker product).
	kw1 := [f32(1.0), -2.0, 3.0, 0.5]
	kw2 := [f32(2.0), 4.0, -1.0, 0.25]
	lk := core.apply_lokr_delta_f32(kw1, 2, 2, kw2, 2, 2, f32(0.25))!
	assert lk.len == 16
	for i1 := 0; i1 < 2; i1++ {
		for j1 := 0; j1 < 2; j1++ {
			for i2 := 0; i2 < 2; i2++ {
				for j2 := 0; j2 < 2; j2++ {
					want := 0.25 * f64(kw1[i1 * 2 + j1]) * f64(kw2[i2 * 2 + j2])
					got := lk[(i1 * 2 + i2) * 4 + (j1 * 2 + j2)]
					assert math.abs(f64(got) - want) < 1e-6
				}
			}
		}
	}
	lkf := core.apply_lokr_factorized_delta_f32([f32(1.0), 2.0], [f32(3.0), -1.0],
		[f32(2.0), 1.0], [f32(0.5), 4.0], 2, 2, 1, 2, 2, 1, f32(1.0))!
	assert lkf.len == 16
	// (0,0) = (1*3) * (2*0.5) = 3.0; (3,3) = (2*-1) * (1*4) = -8.0
	assert math.abs(f64(lkf[0]) - 3.0) < 1e-6
	assert math.abs(f64(lkf[15]) - (-8.0)) < 1e-6

	// 4. LoCon math oracle (3x3 rank-1 down -> 1x1 up, stride=1, pad=1).
	x := [f32(1.0), 2.0, 3.0, 4.0] // 1x2x2
	down_w := []f32{len: 9, init: f32(1.0)} // box sum
	up_w := [f32(0.5), -1.0] // out_ch=2, rank=1
	lc, ho, wo := core.apply_locon_f32(x, 2, 2, down_w, up_w, 1, 2, 1, 3, 3, 1, 1, f32(2.0))!
	assert ho == 2 && wo == 2 && lc.len == 8
	// Every pixel's 3x3 padded box sum is 1+2+3+4=10.
	assert math.abs(f64(lc[0]) - 10.0) < 1e-6
	assert math.abs(f64(lc[4]) - (-20.0)) < 1e-6

	// 5. DoRA magnitude-direction decomposition oracle (uses sqrt(norm_sq + eps)).
	base_w := [f32(3.0), 0.0, 0.0, 2.0]
	delta_w := [f32(0.0), 4.0, 0.0, 0.0]
	dora_s := [f32(10.0), 6.0]
	dw := core.apply_dora_linear_f32(base_w, delta_w, dora_s, 2, 2, f32(1e-8))!
	// Row 0: [3, 4] norm=5 -> scaled by 10/5=2 -> [6, 8].
	// Row 1: [0, 2] norm=2 -> scaled by 6/2=3 -> [0, 6].
	assert math.abs(f64(dw[0]) - 6.0) < 1e-5
	assert math.abs(f64(dw[1]) - 8.0) < 1e-5
	assert math.abs(f64(dw[2]) - 0.0) < 1e-5
	assert math.abs(f64(dw[3]) - 6.0) < 1e-5

	// Distinguish sqrt(norm_sq + eps) from sqrt(norm_sq) + eps at small magnitude.
	dw_sm := core.apply_dora_linear_f32([f32(1e-4), 0.0], [f32(0.0), 0.0], [f32(2.0)], 1, 2, f32(3e-8))!
	// norm_sq = 1e-8, eps = 3e-8 -> sqrt(4e-8) = 2e-4 -> factor = 2 / 2e-4 = 1e4 -> [1.0, 0.0].
	assert math.abs(f64(dw_sm[0]) - 1.0) < 1e-5
	assert math.abs(f64(dw_sm[1]) - 0.0) < 1e-6

	// Reject NaN / invalid eps.
	mut bad_eps := false
	core.apply_dora_linear_f32(base_w, delta_w, dora_s, 2, 2, f32(0.0)) or { bad_eps = true }
	assert bad_eps
}

fn test_cp_locon_pairing_and_lycoris_overlay_bf16() {
	dir := make_lora_tmp_dir('overlay')
	defer {
		os.rmdir_all(dir) or {}
	}

	// 1. CP-LoCon 3-tensor (.lora_down, .lora_mid, .lora_up) parsing & contraction oracle.
	cp_path := os.join_path(dir, 'cp_locon.safetensors')
	// rank=2, in_ch=2, out_ch=2, kh=2, kw=2
	cp_down := [f32(1.0), 0.5, -0.5, 2.0] // [2, 2, 1, 1]
	cp_mid := [f32(0.5), -0.25, 0.1, 0.2, 0.3, 0.4, -0.1, 0.6, 0.2, -0.3, 0.5, 0.1, -0.2, 0.4,
		0.3, -0.5] // [2, 2, 2, 2]
	cp_up := [f32(1.0), -0.5, 0.25, 0.75] // [2, 2, 1, 1]
	mut cp_pay := []u8{}
	append_f32_le(mut cp_pay, cp_down)
	append_f32_le(mut cp_pay, cp_mid)
	append_f32_le(mut cp_pay, cp_up)
	append_f32_le(mut cp_pay, [f32(4.0)]) // alpha=4, rank=2 -> scale=2.0
	cp_hdr := '{
		"lora_unet_conv0.lora_down.weight": {"dtype": "F32", "shape": [2, 2, 1, 1], "data_offsets": [0, 16]},
		"lora_unet_conv0.lora_mid.weight": {"dtype": "F32", "shape": [2, 2, 2, 2], "data_offsets": [16, 80]},
		"lora_unet_conv0.lora_up.weight": {"dtype": "F32", "shape": [2, 2, 1, 1], "data_offsets": [80, 96]},
		"lora_unet_conv0.alpha": {"dtype": "F32", "shape": [], "data_offsets": [96, 100]}
	}'
	lora_write_test_safetensors(cp_path, cp_hdr, cp_pay)
	cp := core.parse_lora_safetensors(cp_path, 'cp') or { panic(err) }
	assert cp.format == .lycoris_locon
	assert cp.pairs[0].mid_key == 'lora_unet_conv0.lora_mid.weight'
	cp_delta := core.compute_lycoris_delta_f32(cp_path, &cp.pairs[0], f32(0.5))!
	assert cp_delta.len == 16 // [out_ch=2, in_ch=2, kh=2, kw=2]
	// Independent direct contraction oracle (eff_scale = 2.0 * 0.5 = 1.0).
	for oc in 0 .. 2 {
		for ic in 0 .. 2 {
			for p in 0 .. 4 {
				mut want := 0.0
				for ro in 0 .. 2 {
					for ri in 0 .. 2 {
						want += f64(cp_up[oc * 2 + ro]) * f64(cp_mid[(ro * 2 + ri) * 4 + p]) * f64(cp_down[ri * 2 + ic])
					}
				}
				assert math.abs(f64(cp_delta[(oc * 2 + ic) * 4 + p]) - want) < 1e-6
			}
		}
	}
	cp_base := []f32{len: 16, init: f32(0.25)}
	cp_bf16 := core.materialize_lycoris_overlay_bf16(cp_path, &cp.pairs[0], cp_base, f32(0.5), f32(1e-8))!
	assert cp_bf16.len == 16
	assert math.abs(f64(core.bf16_bits_to_f32(cp_bf16[0])) - (0.25 + f64(cp_delta[0]))) < 2e-2

	// Orphan lora_mid.weight without down/up must fail closed.
	bad_cp := os.join_path(dir, 'orphan_mid.safetensors')
	lora_write_test_safetensors(bad_cp, '{"a.lora_mid.weight":{"dtype":"F32","shape":[1,1,1,1],"data_offsets":[0,4]}}',
		[u8(0), 0, 0, 0])
	if _ := core.parse_lora_safetensors(bad_cp, 'bad_cp') {
		assert false, 'expected orphan lora_mid rejection'
	}

	// 2. LoHa overlay helper.
	loha_path := os.join_path(dir, 'loha_ov.safetensors')
	w1a := [f32(1.0), 2.0, 3.0, -1.0]
	w1b := [f32(0.5), -0.5, 1.0, 2.0]
	w2a := [f32(2.0), 0.0, -1.0, 1.5]
	w2b := [f32(-1.0), 0.25, 0.5, 1.0]
	mut lh_pay := []u8{}
	append_f32_le(mut lh_pay, w1a)
	append_f32_le(mut lh_pay, w1b)
	append_f32_le(mut lh_pay, w2a)
	append_f32_le(mut lh_pay, w2b)
	lh_hdr := '{
		"m.hada_w1_a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
		"m.hada_w1_b": {"dtype": "F32", "shape": [2, 2], "data_offsets": [16, 32]},
		"m.hada_w2_a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [32, 48]},
		"m.hada_w2_b": {"dtype": "F32", "shape": [2, 2], "data_offsets": [48, 64]}
	}'
	lora_write_test_safetensors(loha_path, lh_hdr, lh_pay)
	lhp := core.parse_lora_safetensors(loha_path, 'lh')!
	lh_delta := core.compute_lycoris_delta_f32(loha_path, &lhp.pairs[0], f32(0.5))!
	lh_ref := core.apply_loha_delta_f32(w1a, w1b, w2a, w2b, 2, 2, 2, 2, f32(0.5))!
	assert lh_delta == lh_ref
	lh_bf16 := core.materialize_lycoris_overlay_bf16(loha_path, &lhp.pairs[0], [f32(1.0), 1.0, 1.0, 1.0],
		f32(0.5), f32(1e-8))!
	for i in 0 .. 4 {
		assert math.abs(f64(core.bf16_bits_to_f32(lh_bf16[i])) - (1.0 + f64(lh_ref[i]))) < 2e-2
	}

	// 3. LoKr full overlay helper.
	lokr_path := os.join_path(dir, 'lokr_ov.safetensors')
	kw1 := [f32(1.0), -2.0, 3.0, 0.5]
	kw2 := [f32(2.0), 4.0, -1.0, 0.25]
	mut lk_pay := []u8{}
	append_f32_le(mut lk_pay, kw1)
	append_f32_le(mut lk_pay, kw2)
	lk_hdr := '{
		"m.lokr_w1": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
		"m.lokr_w2": {"dtype": "F32", "shape": [2, 2], "data_offsets": [16, 32]}
	}'
	lora_write_test_safetensors(lokr_path, lk_hdr, lk_pay)
	lkp := core.parse_lora_safetensors(lokr_path, 'lk')!
	lk_delta := core.compute_lycoris_delta_f32(lokr_path, &lkp.pairs[0], f32(0.25))!
	lk_ref := core.apply_lokr_delta_f32(kw1, 2, 2, kw2, 2, 2, f32(0.25))!
	assert lk_delta == lk_ref
	lk_bf16 := core.materialize_lycoris_overlay_bf16(lokr_path, &lkp.pairs[0], []f32{len: 16, init: 0.0},
		f32(0.25), f32(1e-8))!
	for i in 0 .. 16 {
		assert math.abs(f64(core.bf16_bits_to_f32(lk_bf16[i])) - f64(lk_ref[i])) < 2e-2
	}

	// 3b. LoKr fully-factorized overlay routes through apply_lokr_factorized_delta_f32.
	lokrf_path := os.join_path(dir, 'lokr_fact.safetensors')
	w1a_f := [f32(1.0), 2.0]
	w1b_f := [f32(3.0), -1.0]
	w2a_f := [f32(2.0), 1.0]
	w2b_f := [f32(0.5), 4.0]
	mut lkf_pay := []u8{}
	append_f32_le(mut lkf_pay, w1a_f)
	append_f32_le(mut lkf_pay, w1b_f)
	append_f32_le(mut lkf_pay, w2a_f)
	append_f32_le(mut lkf_pay, w2b_f)
	lkf_hdr := '{
		"m.lokr_w1_a": {"dtype": "F32", "shape": [2, 1], "data_offsets": [0, 8]},
		"m.lokr_w1_b": {"dtype": "F32", "shape": [1, 2], "data_offsets": [8, 16]},
		"m.lokr_w2_a": {"dtype": "F32", "shape": [2, 1], "data_offsets": [16, 24]},
		"m.lokr_w2_b": {"dtype": "F32", "shape": [1, 2], "data_offsets": [24, 32]}
	}'
	lora_write_test_safetensors(lokrf_path, lkf_hdr, lkf_pay)
	lkfp := core.parse_lora_safetensors(lokrf_path, 'lkf')!
	lkf_delta := core.compute_lycoris_delta_f32(lokrf_path, &lkfp.pairs[0], f32(0.5))!
	lkf_ref := core.apply_lokr_factorized_delta_f32(w1a_f, w1b_f, w2a_f, w2b_f, 2, 2, 1, 2, 2, 1,
		f32(0.5))!
	assert lkf_delta == lkf_ref

	// 4. DoRA overlay helper (applies sqrt(norm_sq + eps) decomposition).
	dora_path := os.join_path(dir, 'dora_ov.safetensors')
	mut dr_pay := []u8{}
	append_f32_le(mut dr_pay, [f32(1.0), 0.0, 0.0, 1.0]) // down [2, 2]
	append_f32_le(mut dr_pay, [f32(0.0), 4.0, 0.0, 0.0]) // up [2, 2]
	append_f32_le(mut dr_pay, [f32(10.0), 6.0]) // dora_scale [2]
	dr_hdr := '{
		"m.lora_down.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
		"m.lora_up.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [16, 32]},
		"m.dora_scale": {"dtype": "F32", "shape": [2], "data_offsets": [32, 40]}
	}'
	lora_write_test_safetensors(dora_path, dr_hdr, dr_pay)
	drp := core.parse_lora_safetensors(dora_path, 'dr')!
	dr_base := [f32(3.0), 0.0, 0.0, 2.0]
	dr_bf16 := core.materialize_lycoris_overlay_bf16(dora_path, &drp.pairs[0], dr_base, f32(1.0),
		f32(1e-8))!
	assert math.abs(f64(core.bf16_bits_to_f32(dr_bf16[0])) - 6.0) < 1e-2
	assert math.abs(f64(core.bf16_bits_to_f32(dr_bf16[1])) - 8.0) < 1e-2
	assert math.abs(f64(core.bf16_bits_to_f32(dr_bf16[2])) - 0.0) < 1e-2
	assert math.abs(f64(core.bf16_bits_to_f32(dr_bf16[3])) - 6.0) < 1e-2

	// 5. Default-DENY: mismatched base_w length & non-finite strength.
	if _ := core.materialize_lycoris_overlay_bf16(dora_path, &drp.pairs[0], [f32(1.0)], f32(1.0),
		f32(1e-8)) {
		assert false, 'expected base_w length mismatch rejection'
	}
	if _ := core.compute_lycoris_delta_f32(dora_path, &drp.pairs[0], f32(math.nan())) {
		assert false, 'expected NaN strength rejection'
	}
}

fn test_resolve_lora_block_gain_and_validation() {
	base_u := core.LoraUnit{
		name:   'style'
		weight: 0.75
	}
	assert core.resolve_lora_block_gain(&base_u, 'down_blocks.1.attentions.0', 4) == f32(0.75)

	// Uniform [1, 1, 1] returns scalar unit.weight bit-exact.
	uni := core.LoraUnit{
		name:          'style'
		weight:        0.75
		block_weights: [f32(1.0), 1.0, 1.0]
	}
	assert core.resolve_lora_block_gain(&uni, 'down_blocks.0.attn', 3) == f32(0.75)
	assert core.resolve_lora_block_gain(&uni, 'mid_block.attn', 3) == f32(0.75)
	assert core.resolve_lora_block_gain(&uni, 'up_blocks.2.attn', 3) == f32(0.75)

	// Coarse 3-group UNet block weights.
	coarse := core.LoraUnit{
		name:          'style'
		weight:        0.8
		block_weights: [f32(0.25), 0.5, 1.5]
	}
	assert math.abs(f64(core.resolve_lora_block_gain(&coarse, 'down_blocks.2.res', 4)) - 0.2) < 1e-6
	assert math.abs(f64(core.resolve_lora_block_gain(&coarse, 'mid_block.attn', 4)) - 0.4) < 1e-6
	assert math.abs(f64(core.resolve_lora_block_gain(&coarse, 'up_blocks.0.res', 4)) - 1.2) < 1e-6

	// DiT block index mapping (exact length & proportional length).
	dit_exact := core.LoraUnit{
		name:          'dit'
		weight:        1.0
		block_weights: [f32(0.0), 0.5, 1.0, 2.0]
	}
	assert core.resolve_lora_block_gain(&dit_exact, 'transformer_blocks.2.attn.to_q', 4) == f32(1.0)
	assert core.resolve_lora_block_gain(&dit_exact, 'transformer_blocks.3.attn.to_k', 4) == f32(2.0)

	// Proportional mapping for 11 blocks onto 3 weights.
	assert core.resolve_lora_block_gain(&coarse, 'layers.0.attn', 11) == f32(0.2)
	assert math.abs(f64(core.resolve_lora_block_gain(&coarse, 'layers.5.attn', 11)) - 0.4) < 1e-6
	assert math.abs(f64(core.resolve_lora_block_gain(&coarse, 'layers.10.attn', 11)) - 1.2) < 1e-6

	// Unknown layer key falls back to unit.weight.
	assert core.resolve_lora_block_gain(&coarse, 'time_mlp1.weight', 4) == f32(0.8)

	// Request validation rejects non-finite / out-of-range block_weights.
	mut req := core.ImageGenRequest{
		prompt: 'test'
		width:  64
		height: 64
		steps:  2
		loras:  [
			core.LoraUnit{
				name:          'bad'
				weight:        1.0
				block_weights: [f32(1.0), f32(math.nan())]
			},
		]
	}
	if _ := req.validate(.sdxl) {
		assert false, 'expected NaN block_weights rejection'
	}
}

fn test_lycoris_overlay_restore_and_lora_accum_cleanup() {
	stream := cuda.Stream(unsafe { nil })

	// 1. Empty state is a clean no-op across all three cleanup helpers.
	mut w := gpu_weights.GpuModelWeights{
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
		bf16_cache:    map[string]gpu_weights.GpuTensorBuf{}
	}
	restore_and_free_lycoris_overlays(mut w, [], stream)
	assert w.dense_tensors.len == 0
	assert w.bf16_cache.len == 0
	free_live_gpu_lora_temps([], stream)
	mut empty_acc := gpu_weights.LiveLoraAccum{}
	cleanup_live_lora_accum(mut w, mut empty_acc, stream)
	assert w.dense_tensors.len == 0
	assert w.bf16_cache.len == 0

	// 2. Restore original dense_tensors and bf16_cache pointers (cached, uncached,
	//    and stacked overlays on the same key) and verify idempotency across 2 calls.
	orig_a := gpu_weights.GpuTensorBuf{
		name:    'layer_a'
		dev_ptr: voidptr(u64(0x1001))
		bytes:   32
		dtype:   'F32'
		shape:   [i64(2), 4]
	}
	orig_a_cache := gpu_weights.GpuTensorBuf{
		name:    'layer_a_bf16'
		dev_ptr: voidptr(u64(0x1002))
		bytes:   16
		dtype:   'BF16'
		shape:   [i64(2), 4]
	}
	mid_a := gpu_weights.GpuTensorBuf{
		name:    'layer_a_mid'
		dev_ptr: voidptr(u64(0x1003))
		bytes:   16
		dtype:   'BF16'
		shape:   [i64(2), 4]
	}
	orig_b := gpu_weights.GpuTensorBuf{
		name:    'layer_b'
		dev_ptr: voidptr(u64(0x1004))
		bytes:   64
		dtype:   'BF16'
		shape:   [i64(4), 8]
	}
	// Simulate mutated live state before restore (overlay active on both keys,
	// stale bf16_cache entry on layer_b which originally had no cache entry).
	w.dense_tensors['k_a'] = gpu_weights.GpuTensorBuf{
		name:    'layer_a_merged_2'
		dev_ptr: voidptr(u64(0x1099))
		bytes:   16
		dtype:   'BF16'
		shape:   [i64(2), 4]
	}
	w.dense_tensors['k_b'] = gpu_weights.GpuTensorBuf{
		name:    'layer_b_merged'
		dev_ptr: voidptr(u64(0x1098))
		bytes:   64
		dtype:   'BF16'
		shape:   [i64(4), 8]
	}
	w.bf16_cache['k_b'] = gpu_weights.GpuTensorBuf{
		name:    'layer_b_stale_cache'
		dev_ptr: voidptr(u64(0x1097))
		bytes:   64
		dtype:   'BF16'
		shape:   [i64(4), 8]
	}
	overlays := [
		gpu_weights.LycorisGpuOverlay{
			key:             'k_a'
			has_orig_cache:  true
			orig_cache_buf:  orig_a_cache
			orig_dense_buf:  orig_a
			merged_dev_ptr:  unsafe { nil }
			merged_bytes:    16
			is_first_on_key: true
		},
		gpu_weights.LycorisGpuOverlay{
			key:             'k_a'
			has_orig_cache:  false
			orig_dense_buf:  mid_a
			merged_dev_ptr:  unsafe { nil }
			merged_bytes:    16
			is_first_on_key: false
		},
		gpu_weights.LycorisGpuOverlay{
			key:             'k_b'
			has_orig_cache:  false
			orig_dense_buf:  orig_b
			merged_dev_ptr:  unsafe { nil }
			merged_bytes:    64
			is_first_on_key: true
		},
	]
	for _ in 0 .. 2 {
		restore_and_free_lycoris_overlays(mut w, overlays, stream)
		got_a := w.dense_tensors['k_a'] or { panic('missing k_a after restore') }
		assert u64(got_a.dev_ptr) == u64(orig_a.dev_ptr)
		assert got_a.dtype == 'F32'
		assert got_a.bytes == 32
		got_a_cache := w.bf16_cache['k_a'] or { panic('missing k_a bf16_cache after restore') }
		assert u64(got_a_cache.dev_ptr) == u64(orig_a_cache.dev_ptr)
		got_b := w.dense_tensors['k_b'] or { panic('missing k_b after restore') }
		assert u64(got_b.dev_ptr) == u64(orig_b.dev_ptr)
		assert 'k_b' !in w.bf16_cache
	}

	// 3. Partial and populated LiveLoraAccum cleanup, plus deduplicated tmp_rank free.
	mut shared_tmp := &f32(unsafe { nil })
	$if !cuda ? {
		shared_tmp = unsafe { &f32(voidptr(u64(0x2000))) }
	}
	mut flat_only := gpu_weights.LiveLoraAccum{
		flat: [
			gpu_weights.GpuLoraAdapter{
				tmp_rank: unsafe { nil }
			},
			gpu_weights.GpuLoraAdapter{
				tmp_rank:       shared_tmp
				tmp_rank_bytes: 16
			},
			gpu_weights.GpuLoraAdapter{
				tmp_rank:       shared_tmp
				tmp_rank_bytes: 16
			},
		]
	}
	free_live_gpu_lora_temps(flat_only.flat, stream)
	cleanup_live_lora_accum(mut w, mut flat_only, stream)

	// Re-mutate k_b and verify populated cleanup_live_lora_accum restores it alongside flat temps.
	w.dense_tensors['k_b'] = gpu_weights.GpuTensorBuf{
		name:    'layer_b_overlaid_again'
		dev_ptr: voidptr(u64(0x10aa))
		bytes:   64
		dtype:   'BF16'
		shape:   [i64(4), 8]
	}
	mut pop_acc := gpu_weights.LiveLoraAccum{
		flat:     flat_only.flat
		overlays: overlays
	}
	cleanup_live_lora_accum(mut w, mut pop_acc, stream)
	got_b2 := w.dense_tensors['k_b'] or { panic('missing k_b after populated cleanup') }
	assert u64(got_b2.dev_ptr) == u64(orig_b.dev_ptr)

	// 4. Nil backbone pointer is safely ignored by cleanup_live_lora_accum.
	mut nil_bb := unsafe { &gpu_weights.GpuModelWeights(nil) }
	cleanup_live_lora_accum(mut nil_bb, mut pop_acc, stream)
}

fn test_remap_sd15_sdxl_unet_keys_and_sd35_block_gain() {
	assert core.remap_lora_key('unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0',
		.sdxl) == 'down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out'
	assert core.remap_lora_key('lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_out_0',
		.sd15) == 'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out'
	assert core.remap_lora_key('unet.up_blocks.2.attentions.0.transformer_blocks.0.ff.net.0.proj',
		.sdxl) == 'up_blocks.2.attentions.0.transformer_blocks.0.ff.net.0'
	assert core.remap_lora_key('lora_unet_mid_block_attentions_0_transformer_blocks_0_ff_net_0_proj',
		.sd15) == 'mid_block.attentions.0.transformer_blocks.0.ff.net.0'
	// Non-UNet architectures preserve .to_out.0 verbatim.
	assert core.remap_lora_key('transformer.transformer_blocks.0.attn.to_out.0', .qwen_image_21) == 'transformer_blocks.0.attn.to_out.0'

	// SD3.5 joint_blocks block-weight scaling with real total_blocks=38.
	u := core.LoraUnit{
		name:          'sd35_bw'
		weight:        1.0
		block_weights: [f32(0.25), 0.5, 1.5]
	}
	assert math.abs(f64(core.resolve_lora_block_gain(&u, 'joint_blocks.0.x_block.attn.qkv', 38)) - 0.25) < 1e-6
	assert math.abs(f64(core.resolve_lora_block_gain(&u, 'joint_blocks.19.x_block.attn.qkv', 38)) - 0.5) < 1e-6
	assert math.abs(f64(core.resolve_lora_block_gain(&u, 'joint_blocks.37.x_block.attn.qkv', 38)) - 1.5) < 1e-6
}
