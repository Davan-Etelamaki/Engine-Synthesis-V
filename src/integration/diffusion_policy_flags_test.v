// Scope: Diffusion efficiency policy flags: FP8 metadata detection, opt-in gates, micro_cond architecture defaults, graph flag reset.
// Targets: detect_unscaled_fp8_policy, detect_native_fp8_gemm_policy, gpu_weights FP8 refusal, free_gpu_weights reset,
//          SdUnetConfig.use_micro_cond defaults/validation, GpuFlux/GpuQwen/GpuUnet step-graph cache-key reset.
// Invariants: Unscaled FP8 is rejected without explicit metadata opt-in; SDXL defaults micro_cond on and SD1.5 off;
//             free helpers clear every KV-cache/micro_cond binding so a stale flag cannot leak into the next capture.
module integration

import cuda
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_qwen
import diffusion.gpu_sd_flux
import diffusion.gpu_weights

fn dpf_info(name string, dtype string) core.SafetensorsTensorInfo {
	return core.SafetensorsTensorInfo{
		name:   name
		dtype:  dtype
		shape:  [i64(2), i64(2)]
		offset: 0
		length: 4
	}
}

fn test_detect_unscaled_fp8_policy_metadata_matrix() {
	// No metadata and no tensors => policy stays off.
	empty := core.SafetensorsHeader{
		path:        'empty.safetensors'
		header_size: 0
		data_offset: 0
		file_size:   0
		tensors:     map[string]core.SafetensorsTensorInfo{}
		metadata:    map[string]string{}
	}
	assert !gpu_weights.detect_unscaled_fp8_policy(&empty)

	// Explicit metadata opt-in: trimmed, case-insensitive boolean.
	for val in ['true', 'TRUE', ' true ', 'TrUe'] {
		hdr := core.SafetensorsHeader{
			metadata: {'allow_unscaled_fp8': val}
		}
		assert gpu_weights.detect_unscaled_fp8_policy(&hdr), 'allow_unscaled_fp8=${val} must opt in'
	}
	// Non-true spellings must not opt in.
	for val in ['false', '1', 'yes', 'on', ''] {
		hdr := core.SafetensorsHeader{
			metadata: {'allow_unscaled_fp8': val}
		}
		assert !gpu_weights.detect_unscaled_fp8_policy(&hdr), 'allow_unscaled_fp8=${val} must not opt in'
	}

	// fp8_scale_mode == unscaled opts in; other modes do not.
	for val in ['unscaled', ' UNSCALED ', 'Unscaled'] {
		hdr := core.SafetensorsHeader{
			metadata: {'fp8_scale_mode': val}
		}
		assert gpu_weights.detect_unscaled_fp8_policy(&hdr), 'fp8_scale_mode=${val} must opt in'
	}
	for val in ['scaled', 'per_row', ''] {
		hdr := core.SafetensorsHeader{
			metadata: {'fp8_scale_mode': val}
		}
		assert !gpu_weights.detect_unscaled_fp8_policy(&hdr)
	}

	// RealFlux EXL3 path: exl3_arch=flux1 + FP8 tensor with zero scale tensors.
	flux_fp8 := core.SafetensorsHeader{
		metadata: {'exl3_arch': 'flux1'}
		tensors:  {'double_blocks.0.img_attn.qkv.weight': dpf_info('double_blocks.0.img_attn.qkv.weight', 'F8_E4M3')}
	}
	assert gpu_weights.detect_unscaled_fp8_policy(&flux_fp8)
	// Alternate FP8 dtype spellings and surrounding whitespace/case are recognized.
	flux_fp8_alt := core.SafetensorsHeader{
		metadata: {'exl3_arch': ' FLUX1 '}
		tensors:  {'w': dpf_info('w', ' fp8 ')}
	}
	assert gpu_weights.detect_unscaled_fp8_policy(&flux_fp8_alt)
	flux_fp8_e4m3 := core.SafetensorsHeader{
		metadata: {'exl3_arch': 'flux1'}
		tensors:  {'w': dpf_info('w', 'FP8_E4M3')}
	}
	assert gpu_weights.detect_unscaled_fp8_policy(&flux_fp8_e4m3)

	// Any recognized scale tensor disqualifies the zero-scale shortcut.
	for scale_key in ['w_scale', 'layer.scale_weight', 'layer.scale'] {
		hdr := core.SafetensorsHeader{
			metadata: {'exl3_arch': 'flux1'}
			tensors:  {
				'w':              dpf_info('w', 'F8_E4M3')
				scale_key:        dpf_info(scale_key, 'F32')
			}
		}
		assert !gpu_weights.detect_unscaled_fp8_policy(&hdr), 'scale tensor ${scale_key} must disable zero-scale shortcut'
	}
	// Other exl3_arch values never trigger the flux1 shortcut.
	other_arch := core.SafetensorsHeader{
		metadata: {'exl3_arch': 'qwen_image'}
		tensors:  {'w': dpf_info('w', 'F8_E4M3')}
	}
	assert !gpu_weights.detect_unscaled_fp8_policy(&other_arch)
	// flux1 without any FP8 tensor does not opt in.
	no_fp8 := core.SafetensorsHeader{
		metadata: {'exl3_arch': 'flux1'}
		tensors:  {'w': dpf_info('w', 'BF16')}
	}
	assert !gpu_weights.detect_unscaled_fp8_policy(&no_fp8)
	// Explicit metadata false does not override the flux1 zero-scale rule; the policy is OR-ed.
	flux_opt_false := core.SafetensorsHeader{
		metadata: {'exl3_arch': 'flux1', 'allow_unscaled_fp8': 'false'}
		tensors:  {'w': dpf_info('w', 'F8_E4M3')}
	}
	assert gpu_weights.detect_unscaled_fp8_policy(&flux_opt_false)
}

fn test_detect_native_fp8_gemm_policy_metadata_matrix() {
	empty := core.SafetensorsHeader{
		metadata: map[string]string{}
	}
	assert !gpu_weights.detect_native_fp8_gemm_policy(&empty)

	for val in ['true', 'TRUE', ' true '] {
		hdr := core.SafetensorsHeader{
			metadata: {'use_native_fp8_gemm': val}
		}
		assert gpu_weights.detect_native_fp8_gemm_policy(&hdr)
	}
	for val in ['false', '1', 'on', ''] {
		hdr := core.SafetensorsHeader{
			metadata: {'use_native_fp8_gemm': val}
		}
		assert !gpu_weights.detect_native_fp8_gemm_policy(&hdr)
	}
	for val in ['native', ' NATIVE '] {
		hdr := core.SafetensorsHeader{
			metadata: {'fp8_gemm_mode': val}
		}
		assert gpu_weights.detect_native_fp8_gemm_policy(&hdr)
	}
	for val in ['emulated', 'bf16', ''] {
		hdr := core.SafetensorsHeader{
			metadata: {'fp8_gemm_mode': val}
		}
		assert !gpu_weights.detect_native_fp8_gemm_policy(&hdr)
	}
	for val in ['fp8', ' FP8 '] {
		hdr := core.SafetensorsHeader{
			metadata: {'quant_mode': val}
		}
		assert gpu_weights.detect_native_fp8_gemm_policy(&hdr)
	}
	for val in ['fp8_e4m3', 'bf16', 'int4', ''] {
		hdr := core.SafetensorsHeader{
			metadata: {'quant_mode': val}
		}
		assert !gpu_weights.detect_native_fp8_gemm_policy(&hdr)
	}
	// Independent knobs: unscaled has no effect on native-gemm policy and vice versa.
	unscaled_only := core.SafetensorsHeader{
		metadata: {'allow_unscaled_fp8': 'true', 'fp8_scale_mode': 'unscaled'}
	}
	assert !gpu_weights.detect_native_fp8_gemm_policy(&unscaled_only)
	native_only := core.SafetensorsHeader{
		metadata: {'use_native_fp8_gemm': 'true'}
	}
	assert !gpu_weights.detect_unscaled_fp8_policy(&native_only)
}

fn test_gpu_weights_fp8_refusal_and_free_reset() {
	fake_ptr := unsafe { voidptr(0x1000) }
	mut w := gpu_weights.GpuModelWeights{}

	// Unscaled FP8 tensor is rejected without the opt-in policy, naming tensor and label.
	for dtype in ['F8_E4M3', 'FP8', 'FP8_E4M3'] {
		buf := gpu_weights.GpuTensorBuf{
			name:    'w'
			dev_ptr: fake_ptr
			bytes:   8
			dtype:   dtype
		}
		mut rejected := false
		mut msg := ''
		_ := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &buf, false, 8, 'dpf_label', cuda.Stream{}) or {
			rejected = true
			msg = err.msg()
			unsafe { nil }
		}
		assert rejected, '${dtype} must be rejected when allow_unscaled_fp8=false'
		assert msg.contains('unscaled FP8 tensor w')
		assert msg.contains('dpf_label')
		assert msg.contains('rejected without explicit allow_unscaled_fp8 policy')
	}

	// Nil device pointer fails before dtype/policy dispatch.
	nil_buf := gpu_weights.GpuTensorBuf{
		name:    'w_nil'
		dev_ptr: unsafe { nil }
		bytes:   8
		dtype:   'F8_E4M3'
	}
	mut nil_rejected := false
	mut nil_msg := ''
	_ := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &nil_buf, true, 8, 'dpf_nil', cuda.Stream{}) or {
		nil_rejected = true
		nil_msg = err.msg()
		unsafe { nil }
	}
	assert nil_rejected
	assert nil_msg.contains('has nil dev_ptr')

	// BF16 passes straight through without touching CUDA or the bf16 cache.
	bf16_buf := gpu_weights.GpuTensorBuf{
		name:    'w_bf16'
		dev_ptr: fake_ptr
		bytes:   8
		dtype:   'BF16'
	}
	got := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &bf16_buf, false, 4, 'dpf_bf16', cuda.Stream{}) or {
		assert false, 'BF16 passthrough must not error: ${err}'
		return
	}
	assert got == fake_ptr
	assert w.bf16_cache.len == 0

	// Unsupported dtype fails closed with an explicit diagnostic.
	bad_buf := gpu_weights.GpuTensorBuf{
		name:    'w_bad'
		dev_ptr: fake_ptr
		bytes:   8
		dtype:   'U8'
	}
	mut bad_rejected := false
	mut bad_msg := ''
	_ := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &bad_buf, false, 8, 'dpf_bad', cuda.Stream{}) or {
		bad_rejected = true
		bad_msg = err.msg()
		unsafe { nil }
	}
	assert bad_rejected
	assert bad_msg.contains('unsupported dtype U8')

	// free_gpu_weights must clear every policy flag and cache/workspace accounting.
	w = gpu_weights.GpuModelWeights{
		allow_unscaled_fp8:   true
		use_native_fp8_gemm:  true
		fp8_row_scale_cache:  {
			'__unit_fp8_scale__:8': gpu_weights.GpuTensorBuf{
				name: '__unit_fp8_scale__:8'
			}
		}
		svdquant_group_size:  64
		total_vram_bytes:     123
		workspace_bytes:      456
		exl3_had_cache_bytes: 11
		fp8_scale_bytes:      789
	}
	gpu_weights.free_gpu_weights(mut w)
	assert !w.allow_unscaled_fp8
	assert !w.use_native_fp8_gemm
	assert w.fp8_row_scale_cache.len == 0
	assert w.svdquant_group_size == 0
	assert w.total_vram_bytes == 0
	assert w.workspace_bytes == 0
	assert w.exl3_had_cache_bytes == 0
	assert w.fp8_scale_bytes == 0
	assert w.fp8_scale_buf == unsafe { nil }
	assert w.fp8_stream == unsafe { nil }
	assert w.exl3_layers.len == 0
	assert w.svdquant_layers.len == 0
	assert w.dense_tensors.len == 0
	assert w.bf16_cache.len == 0
	// Idempotent second free leaves clean state.
	gpu_weights.free_gpu_weights(mut w)
	assert !w.allow_unscaled_fp8 && !w.use_native_fp8_gemm && w.fp8_row_scale_cache.len == 0
		&& w.fp8_scale_buf == unsafe { nil }
}

fn dpf_sd15_config_with_micro(use_micro_cond bool) cpu_arch.SdUnetConfig {
	return cpu_arch.SdUnetConfig{
		arch:                  .sd15
		in_channels:           4
		out_channels:          4
		block_channels:        [320, 640, 1280, 1280]
		layers_per_block:      2
		transformer_depths:    [1, 1, 1, 0]
		mid_transformer_depth: 1
		attention_head_dim:    64
		num_attention_heads:   8
		context_dim:           768
		time_embed_dim:        1280
		add_time_proj_dim:     0
		projection_dim:        0
		pooled_dim:            0
		num_groups:            32
		norm_eps:              1e-5
		use_micro_cond:        use_micro_cond
	}
}

fn dpf_sdxl_config_with(use_micro_cond bool, projection_dim int, add_time_proj_dim int) cpu_arch.SdUnetConfig {
	return cpu_arch.SdUnetConfig{
		arch:                  .sdxl
		in_channels:           4
		out_channels:          4
		block_channels:        [320, 640, 1280]
		layers_per_block:      2
		transformer_depths:    [0, 2, 10]
		mid_transformer_depth: 10
		attention_head_dim:    64
		context_dim:           2048
		time_embed_dim:        1280
		add_time_proj_dim:     add_time_proj_dim
		projection_dim:        projection_dim
		pooled_dim:            1280
		num_groups:            32
		norm_eps:              1e-5
		use_micro_cond:        use_micro_cond
	}
}

fn test_unet_arch_micro_cond_defaults_and_validation() {
	xl := cpu_arch.sdxl_unet_config()
	s15 := cpu_arch.sd15_unet_config()

	// SDXL = micro-conditioning on with projection_dim == pooled + 6 micro fields.
	assert xl.arch == .sdxl
	assert xl.use_micro_cond
	assert xl.add_time_proj_dim == 256
	assert xl.pooled_dim == 1280
	assert xl.projection_dim == xl.pooled_dim + 6 * xl.add_time_proj_dim
	assert xl.projection_dim == 2816
	xl.validate() or { panic('canonical SDXL config must validate: ${err}') }

	// SD1.5 = micro-conditioning off and no extra projection.
	assert s15.arch == .sd15
	assert !s15.use_micro_cond
	assert s15.add_time_proj_dim == 0
	assert s15.projection_dim == 0
	assert s15.pooled_dim == 0
	s15.validate() or { panic('canonical SD1.5 config must validate: ${err}') }

	// Flipping SD1.5 micro_cond on without SDXL projection dims must fail closed.
	s15_bad := dpf_sd15_config_with_micro(true)
	mut micro_err := false
	s15_bad.validate() or {
		micro_err = true
	}
	assert micro_err, 'micro_cond=true with add_time_proj_dim=0 must be rejected'

	// Flipping SDXL micro_cond off remains valid (projection values become unused).
	xl_off := dpf_sdxl_config_with(false, 2816, 256)
	xl_off.validate() or { panic('SDXL with micro_cond disabled must still validate: ${err}') }

	// SDXL micro_cond on rejects wrong projection_dim and non-even add_time_proj_dim.
	xl_proj_bad := dpf_sdxl_config_with(true, 2815, 256)
	mut proj_err := false
	xl_proj_bad.validate() or {
		proj_err = true
	}
	assert proj_err, 'projection_dim mismatch under use_micro_cond must fail'

	xl_step_bad := dpf_sdxl_config_with(true, 1280 + 6 * 255, 255)
	mut step_err := false
	xl_step_bad.validate() or {
		step_err = true
	}
	assert step_err, 'odd add_time_proj_dim under use_micro_cond must fail'

	// resolved_mid_depth falls back to the deepest encoder level only when unset.
	mid_unset := cpu_arch.SdUnetConfig{
		mid_transformer_depth: -1
		transformer_depths:    [1, 2, 3]
	}
	assert mid_unset.resolved_mid_depth() == 3
	mid_set := cpu_arch.SdUnetConfig{
		mid_transformer_depth: 7
		transformer_depths:    [1, 2, 3]
	}
	assert mid_set.resolved_mid_depth() == 7
	assert xl.resolved_mid_depth() == 10
	assert s15.resolved_mid_depth() == 1

	// SdxlMicroCond defaults: 1024 canvas, zero crop offsets.
	mc := cpu_arch.SdxlMicroCond{}
	assert mc.orig_h == 1024.0 && mc.orig_w == 1024.0
	assert mc.crop_y == 0.0 && mc.crop_x == 0.0
	assert mc.target_h == 1024.0 && mc.target_w == 1024.0
}

fn test_fast_step_graph_flags_reset_and_guards() {
	fake_ptr := unsafe { voidptr(0x2000) }
	nil_stream := cuda.Stream{}

	// GpuFluxStepGraph: KV-cache binding and capture flags must clear on free_gpu.
	mut fg := gpu_sd_flux.GpuFluxStepGraph{
		captured:          true
		weights_ptr:       fake_ptr
		weights_epoch:     9
		arch:              .flux1
		hidden_size:       3072
		num_heads:         24
		head_dim:          128
		num_double_blocks: 19
		num_single_blocks: 38
		in_channels:       64
		out_channels:      64
		guidance_embeds:   true
		shared_modulation: true
		lat_h:             8
		lat_w:             8
		txt_len:           16
		bsz:               2
		use_cfg:           true
		pag_perturb_mid:   true
		has_kv_cache:      true
		kv_cond_ptr:       fake_ptr
		kv_cond_gen:       11
		kv_uncond_ptr:     fake_ptr
		kv_uncond_gen:     12
		cond_txt_ptr:      fake_ptr
		uncond_txt_ptr:    fake_ptr
		cond_txt_hash:     21
		uncond_txt_hash:   22
		cond_pool_ptr:     fake_ptr
		uncond_pool_ptr:   fake_ptr
		cond_pool_hash:    23
		uncond_pool_hash:  24
		lora_epoch:        5
		d_nonfinite_ptr:   fake_ptr
		arena_ptr:         fake_ptr
		arena_cap:         4096
		lat_bytes:         1024
		out_bytes:         1024
		replays:           3
	}
	fg.free_gpu(nil_stream)
	assert !fg.captured
	assert fg.weights_ptr == unsafe { nil }
	assert fg.weights_epoch == 0
	assert fg.hidden_size == 0 && fg.num_heads == 0 && fg.head_dim == 0
	assert fg.num_double_blocks == 0 && fg.num_single_blocks == 0
	assert fg.in_channels == 0 && fg.out_channels == 0
	assert !fg.guidance_embeds && !fg.shared_modulation
	assert fg.lat_h == 0 && fg.lat_w == 0 && fg.txt_len == 0 && fg.bsz == 0
	assert !fg.use_cfg && !fg.pag_perturb_mid
	assert !fg.has_kv_cache
	assert fg.kv_cond_ptr == unsafe { nil } && fg.kv_cond_gen == 0
	assert fg.kv_uncond_ptr == unsafe { nil } && fg.kv_uncond_gen == 0
	assert fg.cond_txt_ptr == unsafe { nil } && fg.uncond_txt_ptr == unsafe { nil }
	assert fg.cond_txt_hash == 0 && fg.uncond_txt_hash == 0
	assert fg.cond_pool_ptr == unsafe { nil } && fg.uncond_pool_ptr == unsafe { nil }
	assert fg.cond_pool_hash == 0 && fg.uncond_pool_hash == 0
	assert fg.lora_epoch == 0
	assert fg.d_nonfinite_ptr == unsafe { nil }
	assert fg.arena_ptr == unsafe { nil } && fg.arena_cap == 0
	assert fg.lat_bytes == 0 && fg.out_bytes == 0
	assert fg.replays == 0

	// Invalid bsz guard rejects before any graph/cfg dereference.
	mut fg2 := gpu_sd_flux.GpuFluxStepGraph{}
	mut w := gpu_weights.GpuModelWeights{}
	mut fs := gpu_sd_flux.FluxScratch{}
	mut cfg := cpu_arch.FluxConfig{}
	mut nf := 0
	mut bsz_msg := ''
	mut bsz_rejected := false
	gpu_sd_flux.gpu_flux_graph_step(mut fg2, mut w, &cfg, mut fs, 3, false, unsafe { nil },
		unsafe { nil }, fake_ptr, 4, 4, fake_ptr, fake_ptr, 4, fake_ptr, fake_ptr, f32(0.5),
		f32(1.0), map[string][]gpu_weights.GpuLoraAdapter{}, fake_ptr, fake_ptr, &nf, nil_stream) or {
		bsz_rejected = true
		bsz_msg = err.msg()
	}
	assert bsz_rejected
	assert bsz_msg.contains('invalid bsz=3')

	// Scratch pre-warm guard rejects before capture when no eager step warmed the arena.
	mut cfg2 := cpu_arch.FluxConfig{
		context_in_dim: 8
		pooled_in_dim:  4
	}
	mut scratch_msg := ''
	mut scratch_rejected := false
	gpu_sd_flux.gpu_flux_graph_step(mut fg2, mut w, &cfg2, mut fs, 1, false, unsafe { nil },
		unsafe { nil }, fake_ptr, 4, 4, fake_ptr, unsafe { nil }, 4, fake_ptr, unsafe { nil },
		f32(0.5), f32(1.0), map[string][]gpu_weights.GpuLoraAdapter{}, fake_ptr, unsafe { nil }, &nf, nil_stream) or {
		scratch_rejected = true
		scratch_msg = err.msg()
	}
	assert scratch_rejected
	assert scratch_msg.contains('scratch.arena must be pre-warmed')
	// Rejected calls must not fabricate a captured graph.
	assert !fg2.captured

	// GpuQwenStepGraph: per-request KV pointers/gens and scratch dims must clear on free().
	mut qg := gpu_qwen.GpuQwenStepGraph{
		captured:         true
		kv_cond_ptr:      fake_ptr
		kv_uncond_ptr:    fake_ptr
		kv_cond_gen:      31
		kv_uncond_gen:    32
		dit_weights_ptr:  fake_ptr
		d_nonfinite_ptr:  fake_ptr
		has_ctrl:         true
		lat_h:            8
		lat_w:            8
		cond_len:         16
		bsz:              2
		lora_epoch:       4
		lat_bytes:        512
		scratch_in_lat:   64
		scratch_out_lat:  64
		scratch_in_p:     16
		scratch_out_p:    16
		scratch_img_tok:  16
		scratch_mlp:      32
		scratch_hidden:   128
		scratch_sinu_dim: 8
		attn_backend:     .fa3_bf16
		use_hadamard:     true
		pag_perturb_blk:  3
		replays:          7
	}
	qg.free()
	assert !qg.captured
	assert qg.kv_cond_ptr == unsafe { nil } && qg.kv_uncond_ptr == unsafe { nil }
	assert qg.kv_cond_gen == 0 && qg.kv_uncond_gen == 0
	assert qg.dit_weights_ptr == unsafe { nil } && qg.d_nonfinite_ptr == unsafe { nil }
	assert !qg.has_ctrl
	assert qg.lat_h == 0 && qg.lat_w == 0 && qg.cond_len == 0 && qg.bsz == 0
	assert qg.lora_epoch == 0 && qg.lat_bytes == 0
	assert qg.scratch_in_lat == 0 && qg.scratch_out_lat == 0
	assert qg.scratch_in_p == 0 && qg.scratch_out_p == 0
	assert qg.scratch_img_tok == 0 && qg.scratch_mlp == 0
	assert qg.scratch_hidden == 0 && qg.scratch_sinu_dim == 0
	assert qg.attn_backend == .fa3_bf16
	assert !qg.use_hadamard
	assert qg.pag_perturb_blk == -1
	assert qg.replays == 0
	// Idempotent second free.
	qg.free()
	assert !qg.captured && qg.replays == 0

	// GpuUnetStepGraph: use_kv_cache and use_micro_cond are part of the key and must reset.
	mut ug := gpu_sd_flux.GpuUnetStepGraph{
		captured:         true
		weights_ptr:      fake_ptr
		weights_epoch:    8
		lora_epoch:       3
		scope_active:     fake_ptr
		scope_capacity:   2048
		d_nonfinite_ptr:  fake_ptr
		cross_kv_ptr:     fake_ptr
		use_kv_cache:     true
		kv_ctx_hash:      41
		kv_lora_epoch:    42
		arch:             .sdxl
		width:            32
		height:           32
		in_ch:            4
		out_ch:           4
		ctx_len:          16
		has_cn:           true
		pag_perturb_mid:  true
		tome_ratio_bits:  1
		freeu_b1_bits:    2
		freeu_b2_bits:    3
		freeu_s1_bits:    4
		freeu_s2_bits:    5
		use_micro_cond:   true
		lat_bytes:        512
		ctx_bytes:        1024
		out_bytes:        512
		t_in_dim:         320
		replays:          6
	}
	ug.free()
	assert !ug.captured
	assert ug.weights_ptr == unsafe { nil } && ug.weights_epoch == 0 && ug.lora_epoch == 0
	assert ug.scope_active == unsafe { nil } && ug.scope_capacity == 0
	assert ug.d_nonfinite_ptr == unsafe { nil }
	assert ug.cross_kv_ptr == unsafe { nil }
	assert !ug.use_kv_cache
	assert ug.kv_ctx_hash == 0 && ug.kv_lora_epoch == 0
	assert ug.arch == .sd15
	assert ug.width == 0 && ug.height == 0 && ug.in_ch == 0 && ug.out_ch == 0
	assert ug.ctx_len == 0
	assert !ug.has_cn && !ug.pag_perturb_mid
	assert ug.tome_ratio_bits == 0
	assert ug.freeu_b1_bits == 0 && ug.freeu_b2_bits == 0
	assert ug.freeu_s1_bits == 0 && ug.freeu_s2_bits == 0
	assert !ug.use_micro_cond
	assert ug.lat_bytes == 0 && ug.ctx_bytes == 0 && ug.out_bytes == 0
	assert ug.t_in_dim == 0 && ug.replays == 0
	ug.free()
	assert !ug.captured && !ug.use_kv_cache && !ug.use_micro_cond
}
