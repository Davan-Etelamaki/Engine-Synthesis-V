// Scope: CPU-safe validation and fallback tests for the diffusion GPU execution runner.
// Targets: gpu_linear_bf16, gpu_dit_attention_block, gpu_unet_resnet_step, gpu_qwen21_vae_stage,
//          gpu_denoise_step_f32, gpu_preprocess_control, and engine GPU wiring entrypoints.
// Invariants: strict default-DENY on nil/bad dims/missing or ambiguous weights/unsupported dtypes,
//             and exact CPU fallback parity for control preprocessors without CUDA.
module engine

import cuda
import math
import os
import diffusion.core
import diffusion.gpu_weights
import diffusion.preproc

fn runner_expect_err(ok bool, label string) bool {
	assert !ok, 'expected error for ${label}'
	return !ok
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

	mut ws := gpu_weights.GpuModelWeights{
		arch:          .qwen_image_21
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}
	exl3_valid := gpu_weights.GpuExl3Layer{
		name:         'blk0.q'
		trellis:      p
		in_features:  16
		out_features: 16
		bits:         4
	}
	dense_valid := gpu_weights.GpuTensorBuf{
		name:    'blk0.q'
		dev_ptr: p
		bytes:   512
		dtype:   'BF16'
	}
	dense_bad_dtype := gpu_weights.GpuTensorBuf{
		name:    'blk0.q'
		dev_ptr: p
		bytes:   512
		dtype:   'F64'
	}

	// gpu_linear_bf16
	mut rejected_cases := 0
	mut ok := true
	gpu_weights.gpu_linear_bf16(nil_ptr, none, dense_valid, p, 2, 16, 16, mut ws, []gpu_weights.GpuLoraAdapter{},
		stream) or { ok = false }
	assert runner_expect_err(ok, 'linear nil x')
	rejected_cases++

	ok = true
	gpu_weights.gpu_linear_bf16(p, none, none, p, 2, 16, 16, mut ws, []gpu_weights.GpuLoraAdapter{}, stream) or {
		ok = false
	}
	assert runner_expect_err(ok, 'linear missing weight source')
	rejected_cases++

	ok = true
	gpu_weights.gpu_linear_bf16(p, exl3_valid, dense_valid, p, 2, 16, 16, mut ws, []gpu_weights.GpuLoraAdapter{},
		stream) or { ok = false }
	assert runner_expect_err(ok, 'linear ambiguous weight sources')
	rejected_cases++

	ok = true
	gpu_weights.gpu_linear_bf16(p, none, dense_valid, p, 0, 16, 16, mut ws, []gpu_weights.GpuLoraAdapter{}, stream) or {
		ok = false
	}
	assert runner_expect_err(ok, 'linear rows=0')
	rejected_cases++

	ok = true
	gpu_weights.gpu_linear_bf16(p, none, dense_bad_dtype, p, 2, 16, 16, mut ws, []gpu_weights.GpuLoraAdapter{},
		stream) or { ok = false }
	assert runner_expect_err(ok, 'linear unsupported dtype')
	rejected_cases++

	ok = true
	gpu_weights.gpu_linear_bf16(p, exl3_valid, none, p, 2, 32, 16, mut ws, []gpu_weights.GpuLoraAdapter{}, stream) or {
		ok = false
	}
	assert runner_expect_err(ok, 'linear exl3 dim mismatch')
	rejected_cases++

	ok = true
	bad_lora := gpu_weights.GpuLoraAdapter{
		a_mat:    p
		b_mat:    p
		in_dim:   8
		out_dim:  16
		rank:     4
		scale:    1.0
		tmp_rank: pf
	}
	gpu_weights.gpu_linear_bf16(p, none, dense_valid, p, 2, 16, 16, mut ws, [bad_lora], stream) or {
		ok = false
	}
	assert runner_expect_err(ok, 'linear lora dim mismatch')
	rejected_cases++

	ok = true
	nan_lora := gpu_weights.GpuLoraAdapter{
		a_mat:    p
		b_mat:    p
		in_dim:   16
		out_dim:  16
		rank:     4
		scale:    f32(math.nan())
		tmp_rank: pf
	}
	gpu_weights.gpu_linear_bf16(p, none, dense_valid, p, 2, 16, 16, mut ws, [nan_lora], stream) or {
		ok = false
	}
	assert runner_expect_err(ok, 'linear lora NaN scale')
	rejected_cases++

	// gpu_dit_attention_block
	ok = true
	gpu_weights.gpu_dit_attention_block(nil_ptr, p, p, p, p, p, p, p, p, p, pi, false, [4, 6, 6],
		10000.0, 4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'dit_attn nil x')
	rejected_cases++

	ok = true
	gpu_weights.gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, nil_int, true, [4, 4, 4, 4],
		10000.0, 4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'dit_attn nil pos_buf')
	rejected_cases++

	ok = true
	gpu_weights.gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, pi, true, [4, 6, 6], 10000.0,
		4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'dit_attn 4d wrong rope_dims len')
	rejected_cases++

	ok = true
	gpu_weights.gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, pi, false, [4, 4, 4, 4], 10000.0,
		4, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'dit_attn 3d wrong rope_dims len')
	rejected_cases++

	ok = true
	gpu_weights.gpu_dit_attention_block(p, p, p, p, p, p, p, p, p, p, pi, false, [4, 6, 6], 10000.0,
		8, 4, 2, 16, 0, 1e-5, 0.25, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'dit_attn kv_len<seq_len')
	rejected_cases++

	// gpu_unet_resnet_step
	ok = true
	gpu_weights.gpu_unet_resnet_step(nil_ptr, p, p, p, p, p, p, nil_ptr, nil_ptr, 1, 4, 4, 4, 4,
		2, 1e-5, false, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'unet_resnet nil x')
	rejected_cases++

	ok = true
	gpu_weights.gpu_unet_resnet_step(p, p, p, p, p, p, p, p, nil_ptr, 1, 4, 4, 4, 4, 2, 1e-5, false,
		pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'unet_resnet non-nil skip_res')
	rejected_cases++

	ok = true
	gpu_weights.gpu_unet_resnet_step(p, p, p, p, p, p, p, nil_ptr, nil_ptr, 1, 4, 4, 4, 4, 2, 1e-5,
		true, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'unet_resnet do_upsample nil up_out')
	rejected_cases++

	// gpu_qwen21_vae_stage
	ok = true
	gpu_weights.gpu_qwen21_vae_stage(nil_ptr, p, p, p, p, p, pf, pf, nil_ptr, 1, 64, 4, 4, 4, 1e-5,
		true, false, true, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'qwen21_vae nil x')
	rejected_cases++

	ok = true
	gpu_weights.gpu_qwen21_vae_stage(p, p, p, p, p, p, nil_f32, pf, nil_ptr, 1, 64, 4, 4, 4, 1e-5,
		true, false, true, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'qwen21_vae denorm nil mean')
	rejected_cases++

	ok = true
	gpu_weights.gpu_qwen21_vae_stage(p, p, p, p, p, p, pf, pf, nil_ptr, 1, 64, 4, 4, 4, 1e-5, true,
		true, false, pi, stream) or { ok = false }
	assert runner_expect_err(ok, 'qwen21_vae upsample nil up_out')
	rejected_cases++

	// gpu_denoise_step_f32
	ok = true
	gpu_weights.gpu_denoise_step_f32(nil_f32, pf, pf, pf, pf, pf, 8, 3.5, 0.0, -0.1, false, 1.0,
		-0.1, 0.0, stream) or { ok = false }
	assert runner_expect_err(ok, 'denoise nil x')
	rejected_cases++

	ok = true
	gpu_weights.gpu_denoise_step_f32(pf, pf, pf, pf, pf, pf, 0, 3.5, 0.0, -0.1, true, 1.0, -0.1,
		0.0, stream) or { ok = false }
	assert runner_expect_err(ok, 'denoise n=0')
	rejected_cases++

	// engine GPU wiring default-DENY without loaded weights
	mut eng := new_diffusion_engine(DiffusionEngineConfig{})
	ok = true
	wire_gpu_checkpoint_weights(mut eng, '', .qwen_image_21, '/nonexistent', stream) or {
		ok = false
	}
	assert runner_expect_err(ok, 'wire_gpu empty model_name')
	rejected_cases++

	ok = true
	wire_gpu_checkpoint_weights(mut eng, 'missing', .qwen_image_21, os.join_path(os.temp_dir(),
		'no_such_ckpt_${os.getpid()}'), stream) or { ok = false }
	assert runner_expect_err(ok, 'wire_gpu missing path')
	rejected_cases++

	ok = true
	eng.run_gpu_stage_step(p, p, p, p, p, nil_ptr, p, p, nil_f32, nil_f32, p, p, p, p,
		p, p, p, p, pi, [4, 4, 4, 4], 10000.0, 1, 4, 2, 2, 4, 2, 16, 1e-5, 0.25, pi,
		stream) or { ok = false }
	assert runner_expect_err(ok, 'run_gpu_stage_step without active weights')
	rejected_cases++

	ok = true
	eng.run_gpu_linear_and_denoise('blk0.q', p, p, 1, 16, 16, []gpu_weights.GpuLoraAdapter{}, pf,
		pf, pf, pf, pf, pf, 0, 1.0, -0.1, false, stream) or { ok = false }
	assert runner_expect_err(ok, 'run_gpu_linear_and_denoise without active weights')
	rejected_cases++

	ok = true
	eng.run_gpu_stage_diagnostic(GpuStageDiagnosticParams{
		model_name:      ''
		arch:            .qwen_image_21
		checkpoint_path: '/nonexistent'
		run_stage:       false
		stream:          stream
	}) or { ok = false }
	assert runner_expect_err(ok, 'run_gpu_stage_diagnostic empty model_name')
	rejected_cases++

	ok = true
	eng.run_gpu_stage_diagnostic(GpuStageDiagnosticParams{
		model_name:      'missing'
		arch:            .qwen_image_21
		checkpoint_path: os.join_path(os.temp_dir(), 'no_such_diag_ckpt_${os.getpid()}')
		run_stage:       false
		stream:          stream
	}) or { ok = false }
	assert runner_expect_err(ok, 'run_gpu_stage_diagnostic missing checkpoint path')
	rejected_cases++

	assert rejected_cases == 27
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
	for kind in [core.PreprocessorKind.none, .invert, .threshold, .xdog] {
		got := preproc.gpu_preprocess_control(kind, rgb, h, w, &core.PreprocParams{
			threshold: 120
		}, stream) or { panic('gpu_preprocess_control(${kind}) failed: ${err}') }
		ref := preproc.preprocess_rgb_cpu(kind, rgb, h, w, &core.PreprocParams{
			threshold: 120
		}) or { panic(err) }
		assert got == ref, 'mismatch for CPU-fallback kind ${kind}'
	}

	// Invalid dims / length rejected loudly.
	mut ok := true
	preproc.gpu_preprocess_control(.canny, rgb, 0, w, &core.PreprocParams{}, stream) or { ok = false }
	runner_expect_err(ok, 'preprocess h=0')

	ok = true
	preproc.gpu_preprocess_control(.tile, [u8(1), 2, 3], h, w, &core.PreprocParams{}, stream) or {
		ok = false
	}
	runner_expect_err(ok, 'preprocess length mismatch')
}

fn test_format_gpu_lora_diag() {
	s_zero := gpu_weights.GpuRunStats{
		steps:         1
		linear_calls:  2
		finite_checks: 3
	}
	s_lora := gpu_weights.GpuRunStats{
		steps:         1
		linear_calls:  2
		lora_calls:    1
		finite_checks: 3
	}
	if _ := format_gpu_lora_diag(s_zero, 1) {
		assert false, 'expected none when lora_calls == 0'
	}
	if _ := format_gpu_lora_diag(s_lora, 0) {
		assert false, 'expected none when added == 0'
	}
	got := format_gpu_lora_diag(s_lora, 1) or {
		assert false, 'expected diagnostic string when added > 0 and lora_calls > 0'
		return
	}
	assert got == '[diffusion] gpu_linear_and_denoise steps=1 linear_calls=2 lora_calls=1 finite_checks=3'
}
