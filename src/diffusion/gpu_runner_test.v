// Scope: CPU-safe validation and fallback tests for the diffusion GPU execution runner.
// Targets: gpu_linear_bf16, gpu_dit_attention_block, gpu_unet_resnet_step, gpu_qwen21_vae_stage,
//          gpu_denoise_step_f32, gpu_preprocess_control, and engine GPU wiring entrypoints.
// Invariants: strict default-DENY on nil/bad dims/missing or ambiguous weights/unsupported dtypes,
//             and exact CPU fallback parity for control preprocessors without CUDA.
module diffusion

import cuda
import math
import os

fn runner_expect_err(ok bool, label string) {
	assert !ok, 'expected error for ${label}'
}

fn test_gpu_runner_default_deny_validation() {
	nil_ptr := unsafe { nil }
	nil_int := unsafe { &int(nil) }
	nil_f32 := unsafe { &f32(nil) }
	stream := cuda.Stream(unsafe { nil })

	mut dummy_u16 := u16(0)
	mut dummy_int := int(0)
	mut dummy_f32 := f32(0.0)
	p := voidptr(&dummy_u16)
	pi := &dummy_int
	pf := &dummy_f32

	mut ws := GpuModelWeights{
		arch:          .qwen_image_21
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
	}
	exl3_valid := GpuExl3Layer{
		name:         'blk0.q'
		trellis:      p
		in_features:  16
		out_features: 16
		bits:         4
	}
	dense_valid := GpuTensorBuf{
		name:    'blk0.q'
		dev_ptr: p
		bytes:   512
		dtype:   'BF16'
	}
	dense_bad_dtype := GpuTensorBuf{
		name:    'blk0.q'
		dev_ptr: p
		bytes:   512
		dtype:   'F64'
	}

	// gpu_linear_bf16
	mut ok := true
	gpu_linear_bf16(nil_ptr, none, dense_valid, p, 2, 16, 16, mut ws, []GpuLoraAdapter{},
		stream) or { ok = false }
	runner_expect_err(ok, 'linear nil x')

	ok = true
	gpu_linear_bf16(p, none, none, p, 2, 16, 16, mut ws, []GpuLoraAdapter{}, stream) or {
		ok = false
	}
	runner_expect_err(ok, 'linear missing weight source')

	ok = true
	gpu_linear_bf16(p, exl3_valid, dense_valid, p, 2, 16, 16, mut ws, []GpuLoraAdapter{},
		stream) or { ok = false }
	runner_expect_err(ok, 'linear ambiguous weight sources')

	ok = true
	gpu_linear_bf16(p, none, dense_valid, p, 0, 16, 16, mut ws, []GpuLoraAdapter{}, stream) or {
		ok = false
	}
	runner_expect_err(ok, 'linear rows=0')

	ok = true
	gpu_linear_bf16(p, none, dense_bad_dtype, p, 2, 16, 16, mut ws, []GpuLoraAdapter{},
		stream) or { ok = false }
	runner_expect_err(ok, 'linear unsupported dtype')

	ok = true
	gpu_linear_bf16(p, exl3_valid, none, p, 2, 32, 16, mut ws, []GpuLoraAdapter{}, stream) or {
		ok = false
	}
	runner_expect_err(ok, 'linear exl3 dim mismatch')

	ok = true
	bad_lora := GpuLoraAdapter{
		a_mat:    p
		b_mat:    p
		in_dim:   8
		out_dim:  16
		rank:     4
		scale:    1.0
		tmp_rank: pf
	}
	gpu_linear_bf16(p, none, dense_valid, p, 2, 16, 16, mut ws, [bad_lora], stream) or {
		ok = false
	}
	runner_expect_err(ok, 'linear lora dim mismatch')

	ok = true
	nan_lora := GpuLoraAdapter{
		a_mat:    p
		b_mat:    p
		in_dim:   16
		out_dim:  16
		rank:     4
		scale:    f32(math.nan())
		tmp_rank: pf
	}
	gpu_linear_bf16(p, none, dense_valid, p, 2, 16, 16, mut ws, [nan_lora], stream) or {
		ok = false
	}
	runner_expect_err(ok, 'linear lora NaN scale')

	// gpu_dit_attention_block
	ok = true
	gpu_dit_attention_block(nil_ptr, p, p, p, p, p, p, p, p, p, pi, false, [4, 6, 6],
		10000.0, 4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	runner_expect_err(ok, 'dit_attn nil x')

	ok = true
	gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, nil_int, true, [4, 4, 4, 4],
		10000.0, 4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	runner_expect_err(ok, 'dit_attn nil pos_buf')

	ok = true
	gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, pi, true, [4, 6, 6], 10000.0,
		4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	runner_expect_err(ok, 'dit_attn 4d wrong rope_dims len')

	ok = true
	gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, pi, false, [4, 4, 4, 4], 10000.0,
		4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	runner_expect_err(ok, 'dit_attn 3d wrong rope_dims len')

	ok = true
	gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, pi, false, [4, 6, 6], 10000.0,
		8, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	runner_expect_err(ok, 'dit_attn kv_len<seq_len')

	// gpu_unet_resnet_step
	ok = true
	gpu_unet_resnet_step(nil_ptr, p, p, p, p, p, p, nil_ptr, nil_ptr, 1, 4, 4, 4, 4,
		2, 1e-5, false, pi, stream) or { ok = false }
	runner_expect_err(ok, 'unet_resnet nil x')

	ok = true
	gpu_unet_resnet_step(p, p, p, p, p, p, p, p, nil_ptr, 1, 4, 4, 4, 4, 2, 1e-5, false,
		pi, stream) or { ok = false }
	runner_expect_err(ok, 'unet_resnet non-nil skip_res')

	ok = true
	gpu_unet_resnet_step(p, p, p, p, p, p, p, nil_ptr, nil_ptr, 1, 4, 4, 4, 4, 2, 1e-5,
		true, pi, stream) or { ok = false }
	runner_expect_err(ok, 'unet_resnet do_upsample nil up_out')

	// gpu_qwen21_vae_stage
	ok = true
	gpu_qwen21_vae_stage(nil_ptr, p, p, p, p, p, pf, pf, nil_ptr, 1, 64, 4, 4, 4, 1e-5,
		true, false, true, pi, stream) or { ok = false }
	runner_expect_err(ok, 'qwen21_vae nil x')

	ok = true
	gpu_qwen21_vae_stage(p, p, p, p, p, p, nil_f32, pf, nil_ptr, 1, 64, 4, 4, 4, 1e-5,
		true, false, true, pi, stream) or { ok = false }
	runner_expect_err(ok, 'qwen21_vae denorm nil mean')

	ok = true
	gpu_qwen21_vae_stage(p, p, p, p, p, p, pf, pf, nil_ptr, 1, 64, 4, 4, 4, 1e-5, true,
		true, false, pi, stream) or { ok = false }
	runner_expect_err(ok, 'qwen21_vae upsample nil up_out')

	// gpu_denoise_step_f32
	ok = true
	gpu_denoise_step_f32(nil_f32, pf, pf, pf, pf, pf, 8, 3.5, 0.0, -0.1, false, 1.0,
		-0.1, 0.0, stream) or { ok = false }
	runner_expect_err(ok, 'denoise nil x')

	ok = true
	gpu_denoise_step_f32(pf, pf, pf, pf, pf, pf, 0, 3.5, 0.0, -0.1, true, 1.0, -0.1,
		0.0, stream) or { ok = false }
	runner_expect_err(ok, 'denoise n=0')

	// engine GPU wiring default-DENY without loaded weights
	mut eng := new_diffusion_engine(DiffusionEngineConfig{})
	ok = true
	wire_gpu_checkpoint_weights(mut eng, '', .qwen_image_21, '/nonexistent', stream) or {
		ok = false
	}
	runner_expect_err(ok, 'wire_gpu empty model_name')

	ok = true
	wire_gpu_checkpoint_weights(mut eng, 'missing', .qwen_image_21, os.join_path(os.temp_dir(),
		'no_such_ckpt_${os.getpid()}'), stream) or { ok = false }
	runner_expect_err(ok, 'wire_gpu missing path')

	ok = true
	eng.run_gpu_stage_step(p, p, p, p, p, nil_ptr, p, p, nil_f32, nil_f32, p, p, p, p,
		p, p, p, p, pi, [4, 4, 4, 4], 10000.0, 1, 4, 2, 2, 4, 2, 16, 1e-5, 0.25, pi,
		stream) or { ok = false }
	runner_expect_err(ok, 'run_gpu_stage_step without active weights')

	ok = true
	eng.run_gpu_linear_and_denoise('blk0.q', p, p, 1, 16, 16, []GpuLoraAdapter{}, pf,
		pf, pf, pf, pf, pf, 0, 1.0, -0.1, false, stream) or { ok = false }
	runner_expect_err(ok, 'run_gpu_linear_and_denoise without active weights')

	ok = true
	eng.run_gpu_stage_diagnostic(GpuStageDiagnosticParams{
		model_name:      ''
		arch:            .qwen_image_21
		checkpoint_path: '/nonexistent'
		run_stage:       false
		stream:          stream
	}) or { ok = false }
	runner_expect_err(ok, 'run_gpu_stage_diagnostic empty model_name')

	ok = true
	eng.run_gpu_stage_diagnostic(GpuStageDiagnosticParams{
		model_name:      'missing'
		arch:            .qwen_image_21
		checkpoint_path: os.join_path(os.temp_dir(), 'no_such_diag_ckpt_${os.getpid()}')
		run_stage:       false
		stream:          stream
	}) or { ok = false }
	runner_expect_err(ok, 'run_gpu_stage_diagnostic missing checkpoint path')
}

fn test_gpu_preprocess_control_fallback_and_validation() {
	stream := cuda.Stream(unsafe { nil })
	h := 8
	w := 8
	mut rgb := []u8{len: h * w * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			base := (y * w + x) * 3
			v := if x >= w / 2 { u8(220) } else { u8(20) }
			rgb[base] = v
			rgb[base + 1] = u8((v + y * 5) & 0xff)
			rgb[base + 2] = u8(255 - v)
		}
	}

	// CPU-only kinds always execute via preprocess_rgb_cpu identically on CPU & GPU builds.
	for kind in [PreprocessorKind.none, .invert, .threshold, .xdog] {
		got := gpu_preprocess_control(kind, rgb, h, w, &PreprocParams{
			threshold: 120
		}, stream) or { panic('gpu_preprocess_control(${kind}) failed: ${err}') }
		ref := preprocess_rgb_cpu(kind, rgb, h, w, &PreprocParams{
			threshold: 120
		}) or { panic(err) }
		assert got == ref, 'mismatch for CPU-fallback kind ${kind}'
	}

	// Invalid dims / length rejected loudly.
	mut ok := true
	gpu_preprocess_control(.canny, rgb, 0, w, &PreprocParams{}, stream) or { ok = false }
	runner_expect_err(ok, 'preprocess h=0')

	ok = true
	gpu_preprocess_control(.tile, [u8(1), 2, 3], h, w, &PreprocParams{}, stream) or {
		ok = false
	}
	runner_expect_err(ok, 'preprocess length mismatch')
}
