// Scope: GPU-vs-CPU numerical differential parity for spatial hint adapter,
//        ViT visual encoder, decoupled cross-attention, and Control-LoRA
//        cached and uncached BF16 CUDA entrypoints in t2i_ip_adapter_gpu.v.
// Invariants: rel_l2 < 0.02, bounded max_abs, zero NaN/Inf, clean VRAM teardown.
module gpu_weights

import cuda
import math
import diffusion.core
import diffusion.cpu_arch_te

fn tipg_fill(n int, seed f64, scale f64) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = f32(math.sin(seed * 1.31 + f64(i) * 0.73) * scale)
	}
	return out
}

fn tipg_assert_parity(got []f32, ref []f32, max_rel_l2 f64, max_abs_lim f64, label string) {
	assert got.len == ref.len, '${label}: len mismatch got=${got.len} ref=${ref.len}'
	mut err_sq := 0.0
	mut ref_sq := 0.0
	mut max_abs := 0.0
	for i := 0; i < ref.len; i++ {
		assert core.is_finite_f32(got[i]), '${label}: non-finite GPU output at ${i}: ${got[i]}'
		assert core.is_finite_f32(ref[i]), '${label}: non-finite CPU ref at ${i}: ${ref[i]}'
		diff := f64(got[i]) - f64(ref[i])
		ad := math.abs(diff)
		if ad > max_abs {
			max_abs = ad
		}
		err_sq += diff * diff
		ref_sq += f64(ref[i]) * f64(ref[i])
	}
	denom := if ref_sq > 1e-12 { math.sqrt(ref_sq) } else { 1.0 }
	rel_l2 := math.sqrt(err_sq) / denom
	assert rel_l2 < max_rel_l2, '${label}: rel_l2=${rel_l2:.6f} >= ${max_rel_l2}'
	assert max_abs < max_abs_lim, '${label}: max_abs=${max_abs:.6f} >= ${max_abs_lim}'
}

fn test_t2i_spatial_hint_visual_cross_attn_and_control_rank_gpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}
	d_nf_ptr := unsafe { &int(d_nf) }

	// 1. SpatialHintAdapter GPU-vs-CPU parity (exercises upload + cached + wrapper entrypoints).
	sp_ad := cpu_arch_te.SpatialHintAdapter{
		config:    cpu_arch_te.SpatialHintConfig{
			in_channels:       1
			downscale_factor:  2
			channels:          [2, 4]
			nums_rb:           1
			ksize:             3
			sk:                false
			light_mode:        false
			activation:        .relu
			downsample_stages: [false, true]
		}
		conv_in_w: tipg_fill(2 * 4 * 3 * 3, 2.0, 0.2)
		conv_in_b: tipg_fill(2, 3.0, 0.1)
		stages:    [
			cpu_arch_te.SpatialHintStage{
				downsample_before: false
				in_ch:             2
				out_ch:            2
				resnets:           [
					cpu_arch_te.SpatialHintResBlock{
						in_ch:    2
						out_ch:   2
						mid_ch:   2
						ksize:    3
						block1_w: tipg_fill(2 * 2 * 3 * 3, 4.0, 0.15)
						block1_b: tipg_fill(2, 5.0, 0.05)
						block2_w: tipg_fill(2 * 2 * 3 * 3, 6.0, 0.15)
						block2_b: tipg_fill(2, 7.0, 0.05)
					},
				]
			},
			cpu_arch_te.SpatialHintStage{
				downsample_before: true
				in_ch:             2
				out_ch:            4
				resnets:           [
					cpu_arch_te.SpatialHintResBlock{
						in_ch:       2
						out_ch:      4
						mid_ch:      4
						ksize:       3
						has_in_conv: true
						in_conv_k:   3
						in_conv_w:   tipg_fill(4 * 2 * 3 * 3, 8.0, 0.25)
						in_conv_b:   tipg_fill(4, 9.0, 0.05)
						block1_w:    tipg_fill(4 * 4 * 3 * 3, 10.0, 0.1)
						block1_b:    tipg_fill(4, 11.0, 0.05)
						block2_w:    tipg_fill(4 * 4 * 3 * 3, 12.0, 0.1)
						block2_b:    tipg_fill(4, 13.0, 0.05)
					},
				]
			},
		]
	}
	sp_x := tipg_fill(1 * 1 * 8 * 8, 1.5, 0.8)
	sp_ref := cpu_arch_te.spatial_hint_forward_cpu_f32(&sp_ad, sp_x, 1, 8, 8) or { panic(err) }
	sp_gpu := spatial_hint_forward_gpu_bf16(&sp_ad, sp_x, 1, 8, 8, d_nf_ptr, stream) or {
		panic(err)
	}
	assert sp_gpu.len == sp_ref.len
	for i := 0; i < sp_ref.len; i++ {
		tipg_assert_parity(sp_gpu[i].data, sp_ref[i].data, 0.02, 0.05, 'spatial_hint_s${i}')
	}
	mut sp_cached := upload_spatial_hint_gpu_weights(&sp_ad, stream) or { panic(err) }
	defer {
		sp_cached.free()
	}
	mut sp_nil_err := false
	_ = spatial_hint_forward_cached_gpu_bf16(&sp_ad, &sp_cached, sp_x, 1, 8, 8, unsafe { nil },
		stream) or {
		sp_nil_err = true
		[]cpu_arch_te.SpatialHintFeatureMap{}
	}
	assert sp_nil_err, 'spatial_hint_forward_cached_gpu_bf16 must reject nil d_nonfinite'
	sp_c1 := spatial_hint_forward_cached_gpu_bf16(&sp_ad, &sp_cached, sp_x, 1, 8, 8, d_nf_ptr,
		stream) or { panic(err) }
	sp_c2 := spatial_hint_forward_cached_gpu_bf16(&sp_ad, &sp_cached, sp_x, 1, 8, 8, d_nf_ptr,
		stream) or { panic(err) }
	assert sp_c1.len == sp_ref.len && sp_c2.len == sp_ref.len
	for i := 0; i < sp_ref.len; i++ {
		tipg_assert_parity(sp_c1[i].data, sp_ref[i].data, 0.02, 0.05, 'spatial_hint_cached_s${i}')
		assert sp_c1[i].data == sp_c2[i].data, 'spatial_hint cached output must be deterministic across calls'
	}

	// 2. VisualEncoderWeights GPU-vs-CPU parity (exercises upload + cached + wrapper entrypoints).
	ve := cpu_arch_te.VisualEncoderWeights{
		config:    cpu_arch_te.VisualEncoderConfig{
			image_size:  4
			patch_size:  2
			in_channels: 1
			embed_dim:   4
			num_layers:  1
			num_heads:   2
			mlp_dim:     6
			eps:         1e-5
			quick_gelu:  true
		}
		cls_token: tipg_fill(4, 1.0, 0.2)
		patch_w:   tipg_fill(4 * 1 * 2 * 2, 2.0, 0.2)
		patch_b:   tipg_fill(4, 3.0, 0.1)
		pos_embed: tipg_fill(5 * 4, 4.0, 0.1)
		pre_ln_w:  [f32(1.0), 1.0, 1.0, 1.0]
		pre_ln_b:  [f32(0.0), 0.0, 0.0, 0.0]
		layers:    [
			cpu_arch_te.VisualEncoderLayerWeights{
				ln1_w: [f32(1.0), 1.0, 1.0, 1.0]
				ln1_b: [f32(0.0), 0.0, 0.0, 0.0]
				q_w:   tipg_fill(16, 5.0, 0.2)
				q_b:   tipg_fill(4, 6.0, 0.05)
				k_w:   tipg_fill(16, 7.0, 0.2)
				k_b:   tipg_fill(4, 8.0, 0.05)
				v_w:   tipg_fill(16, 9.0, 0.2)
				v_b:   tipg_fill(4, 10.0, 0.05)
				o_w:   tipg_fill(16, 11.0, 0.2)
				o_b:   tipg_fill(4, 12.0, 0.05)
				ln2_w: [f32(1.0), 1.0, 1.0, 1.0]
				ln2_b: [f32(0.0), 0.0, 0.0, 0.0]
				fc1_w: tipg_fill(24, 13.0, 0.2)
				fc1_b: tipg_fill(6, 14.0, 0.05)
				fc2_w: tipg_fill(24, 15.0, 0.2)
				fc2_b: tipg_fill(4, 16.0, 0.05)
			},
		]
		post_ln_w: [f32(1.0), 1.0, 1.0, 1.0]
		post_ln_b: [f32(0.0), 0.0, 0.0, 0.0]
	}
	ve_img := tipg_fill(16, 17.0, 0.5)
	ve_ref, ve_ref_seq := cpu_arch_te.visual_encoder_forward_cpu_f32(&ve, ve_img) or { panic(err) }
	ve_gpu, ve_gpu_seq := visual_encoder_forward_gpu_bf16(&ve, ve_img, d_nf_ptr, stream) or {
		panic(err)
	}
	assert ve_gpu_seq == ve_ref_seq
	tipg_assert_parity(ve_gpu, ve_ref, 0.02, 0.05, 'visual_encoder')
	mut ve_cached := upload_visual_encoder_gpu_weights(&ve, stream) or { panic(err) }
	defer {
		ve_cached.free()
	}
	mut ve_nil_err := false
	_, _ = visual_encoder_forward_cached_gpu_bf16(&ve, &ve_cached, ve_img, unsafe { nil }, stream) or {
		ve_nil_err = true
		[]f32{}, 0
	}
	assert ve_nil_err, 'visual_encoder_forward_cached_gpu_bf16 must reject nil d_nonfinite'
	ve_c1, ve_c1_seq := visual_encoder_forward_cached_gpu_bf16(&ve, &ve_cached, ve_img, d_nf_ptr,
		stream) or { panic(err) }
	ve_c2, ve_c2_seq := visual_encoder_forward_cached_gpu_bf16(&ve, &ve_cached, ve_img, d_nf_ptr,
		stream) or { panic(err) }
	assert ve_c1_seq == ve_ref_seq && ve_c2_seq == ve_ref_seq
	tipg_assert_parity(ve_c1, ve_ref, 0.02, 0.05, 'visual_encoder_cached')
	assert ve_c1 == ve_c2, 'visual_encoder cached output must be deterministic across calls'

	// 3. Decoupled cross-attention GPU-vs-CPU parity.
	q := tipg_fill(3 * 4, 21.0, 0.5)
	kt := tipg_fill(2 * 4, 22.0, 0.5)
	vt := tipg_fill(2 * 4, 23.0, 0.5)
	ki := tipg_fill(2 * 4, 24.0, 0.5)
	vi := tipg_fill(2 * 4, 25.0, 0.5)
	dca_ref := cpu_arch_te.decoupled_cross_attention_cpu_f32(q, kt, vt, ki, vi, 3, 2, 2, 2, 2, 0.75) or {
		panic(err)
	}
	dca_gpu := decoupled_cross_attention_gpu_bf16(q, kt, vt, ki, vi, 3, 2, 2, 2, 2, 0.75,
		d_nf_ptr, stream) or { panic(err) }
	tipg_assert_parity(dca_gpu, dca_ref, 0.02, 0.05, 'decoupled_cross_attn')

	// 4. ControlRankAdapter upload + cached + uncached GPU-vs-CPU parity.
	target := 'down_blocks.0.attentions.0.proj_in'
	cr_ad := cpu_arch_te.ControlRankAdapter{
		kind:        .control_lora
		lora_layers: {
			target: core.RuntimeLoraLayer{
				a_weights: tipg_fill(2 * 4, 31.0, 0.4)
				b_weights: tipg_fill(3 * 2, 32.0, 0.4)
				rank:      2
				in_dim:    4
				out_dim:   3
				scale:     2.0
			}
		}
	}
	cr_x := [f32(1.0), 2.0, -1.0, 0.5, -0.5, 1.5, 0.25, -0.75]
	cr_base := [f32(0.1), 0.2, 0.3, -0.1, -0.2, -0.3]
	mut cr_ref := cr_base.clone()
	cpu_arch_te.control_rank_apply_delta_cpu_f32(&cr_ad, target, cr_x, mut cr_ref, 2, 4, 3, 0.5) or {
		panic(err)
	}
	mut cr_cached := upload_control_rank_gpu_weights(&cr_ad, stream) or { panic(err) }
	defer {
		cr_cached.free()
	}
	cr_gpu_cached := control_rank_apply_delta_cached_gpu_bf16(&cr_ad, &cr_cached, target,
		cr_x, cr_base, 2, 4, 3, 0.5, d_nf_ptr, stream) or { panic(err) }
	tipg_assert_parity(cr_gpu_cached, cr_ref, 0.02, 0.05, 'control_rank_cached')
	cr_gpu_uncached := control_rank_apply_delta_gpu_bf16(&cr_ad, target, cr_x, cr_base,
		2, 4, 3, 0.5, d_nf_ptr, stream) or { panic(err) }
	tipg_assert_parity(cr_gpu_uncached, cr_ref, 0.02, 0.05, 'control_rank_uncached')

	// 5. High-level apply_* GPU dispatch helpers parity vs CPU.
	mut t2i_u_ref := [][]f32{cap: sp_ref.len}
	mut t2i_u_gpu := [][]f32{cap: sp_ref.len}
	for i, fm in sp_ref {
		base_u := tipg_fill(fm.data.len, 40.0 + f64(i), 0.2)
		t2i_u_ref << base_u.clone()
		t2i_u_gpu << base_u.clone()
	}
	_ = cpu_arch_te.apply_t2i_adapter_cpu_f32(&sp_ad, sp_x, 1, 8, 8, mut t2i_u_ref, 0.5) or { panic(err) }
	_ = apply_t2i_adapter_gpu_bf16(&sp_ad, sp_x, 1, 8, 8, mut t2i_u_gpu, 0.5, d_nf_ptr,
		stream) or { panic(err) }
	for i := 0; i < sp_ref.len; i++ {
		tipg_assert_parity(t2i_u_gpu[i], t2i_u_ref[i], 0.02, 0.05, 'apply_t2i_s${i}')
	}

	vad := cpu_arch_te.VisualConditionAdapter{
		proj_config: cpu_arch_te.VisualProjConfig{
			kind:           .linear
			clip_dim:       4
			cross_attn_dim: 4
			num_tokens:     2
			eps:            1e-5
		}
		proj_w:      tipg_fill(8 * 4, 51.0, 0.25)
		proj_b:      tipg_fill(8, 52.0, 0.05)
		proj_norm_w: [f32(1.0), 1.0, 1.0, 1.0]
		proj_norm_b: [f32(0.0), 0.0, 0.0, 0.0]
		kv_layers:   [
			cpu_arch_te.VisualCrossAttnKvLayer{
				layer_key: 'ip_adapter.0'
				to_k_w:    tipg_fill(16, 53.0, 0.25)
				to_v_w:    tipg_fill(16, 54.0, 0.25)
			},
		]
	}
	ip_ref := cpu_arch_te.apply_ip_adapter_cpu_f32(&ve, &vad, ve_img, 0, q, kt, vt, 3, 2, 2, 2, 0.5) or {
		panic(err)
	}
	ip_gpu := apply_ip_adapter_gpu_bf16(&ve, &vad, ve_img, 0, q, kt, vt, 3, 2, 2, 2, 0.5,
		d_nf_ptr, stream) or { panic(err) }
	tipg_assert_parity(ip_gpu, ip_ref, 0.03, 0.06, 'apply_ip_adapter')

	cr_wrap_c := apply_control_rank_gpu_bf16(&cr_ad, &cr_cached, target, cr_x, cr_base, 2,
		4, 3, 0.5, d_nf_ptr, stream) or { panic(err) }
	tipg_assert_parity(cr_wrap_c, cr_ref, 0.02, 0.05, 'apply_control_rank_cached')
	cr_wrap_u := apply_control_rank_gpu_bf16(&cr_ad, unsafe { nil }, target, cr_x, cr_base,
		2, 4, 3, 0.5, d_nf_ptr, stream) or { panic(err) }
	tipg_assert_parity(cr_wrap_u, cr_ref, 0.02, 0.05, 'apply_control_rank_uncached')
	cr_batch := apply_control_rank_batch_gpu_bf16(&cr_ad, [target, target], [cr_x, cr_x],
		[cr_base, cr_base], [2, 2], [4, 4], [3, 3], 0.5, d_nf_ptr, stream) or { panic(err) }
	assert cr_batch.len == 2
	tipg_assert_parity(cr_batch[0], cr_ref, 0.02, 0.05, 'apply_control_rank_batch_0')
	tipg_assert_parity(cr_batch[1], cr_ref, 0.02, 0.05, 'apply_control_rank_batch_1')
}

// Fail-closed non-finite propagation: a poisoned weight or input must surface as an
// error (never a silently returned NaN output), and the valid path must keep d_nonfinite==0.
fn test_t2i_ip_adapter_nan_poison_fail_closed_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_destroy(stream)
	}
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
	}
	d_nf_ptr := unsafe { &int(d_nf) }
	nan := math.f32_from_bits(0x7fc00000)

	ad := cpu_arch_te.SpatialHintAdapter{
		config:    cpu_arch_te.SpatialHintConfig{
			in_channels:       1
			downscale_factor:  2
			channels:          [2, 4]
			nums_rb:           1
			ksize:             3
			sk:                false
			light_mode:        false
			activation:        .relu
			downsample_stages: [false, true]
		}
		conv_in_w: tipg_fill(2 * 4 * 3 * 3, 2.0, 0.2)
		conv_in_b: tipg_fill(2, 3.0, 0.1)
		stages:    [
			cpu_arch_te.SpatialHintStage{
				downsample_before: false
				in_ch:             2
				out_ch:            2
				resnets:           [
					cpu_arch_te.SpatialHintResBlock{
						in_ch:    2
						out_ch:   2
						mid_ch:   2
						ksize:    3
						block1_w: tipg_fill(2 * 2 * 3 * 3, 4.0, 0.15)
						block1_b: tipg_fill(2, 5.0, 0.05)
						block2_w: tipg_fill(2 * 2 * 3 * 3, 6.0, 0.15)
						block2_b: tipg_fill(2, 7.0, 0.05)
					},
				]
			},
			cpu_arch_te.SpatialHintStage{
				downsample_before: true
				in_ch:             2
				out_ch:            4
				resnets:           [
					cpu_arch_te.SpatialHintResBlock{
						in_ch:       2
						out_ch:      4
						mid_ch:      4
						ksize:       3
						has_in_conv: true
						in_conv_k:   3
						in_conv_w:   tipg_fill(4 * 2 * 3 * 3, 8.0, 0.25)
						in_conv_b:   tipg_fill(4, 9.0, 0.05)
						block1_w:    tipg_fill(4 * 4 * 3 * 3, 10.0, 0.1)
						block1_b:    tipg_fill(4, 11.0, 0.05)
						block2_w:    tipg_fill(4 * 4 * 3 * 3, 12.0, 0.1)
						block2_b:    tipg_fill(4, 13.0, 0.05)
					},
				]
			},
		]
	}
	x_clean := tipg_fill(1 * 1 * 8 * 8, 1.5, 0.8)

	// Valid call: must succeed and report zero non-finite elements (D2H readback).
	_ = spatial_hint_forward_gpu_bf16(&ad, x_clean, 1, 8, 8, d_nf_ptr, stream) or {
		panic('clean spatial hint forward failed: ${err}')
	}
	assert cuda.stream_synchronize(stream) == 0
	mut nf_count := int(-1)
	assert cuda.memcpy_sync(voidptr(&nf_count), d_nf, u64(sizeof(int)), cuda.cuda_memcpy_device_to_host) == 0
	assert nf_count == 0, 'clean spatial hint call reported ${nf_count} non-finite elements'

	// Poisoned input: NaN in x must be detected and fail closed (no silent NaN output).
	mut x_nan := x_clean.clone()
	x_nan[13] = nan
	mut input_caught := false
	_ = spatial_hint_forward_gpu_bf16(&ad, x_nan, 1, 8, 8, d_nf_ptr, stream) or {
		input_caught = true
		[]cpu_arch_te.SpatialHintFeatureMap{}
	}
	assert input_caught, 'NaN input must fail closed in spatial_hint_forward_gpu_bf16'

	// Poisoned weight: NaN in conv weights must be detected and fail closed.
	mut ad_nan := ad
	unsafe {
		ad_nan.conv_in_w[5] = nan
	}
	mut weight_caught := false
	_ = spatial_hint_forward_gpu_bf16(&ad_nan, x_clean, 1, 8, 8, d_nf_ptr, stream) or {
		weight_caught = true
		[]cpu_arch_te.SpatialHintFeatureMap{}
	}
	assert weight_caught, 'NaN weight must fail closed in spatial_hint_forward_gpu_bf16'
}
