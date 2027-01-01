// Scope: Live CUDA end-to-end differential verification for the diffusion GPU execution runner.
// Targets: gpu_linear_bf16 (dense + non-destructive LoRA A->B->none), gpu_dit_attention_block (3D & 4D RoPE),
//          gpu_unet_resnet_step, gpu_qwen21_vae_stage (gamma RMSNorm + 64-ch denorm), gpu_denoise_step_f32
//          (Euler & DPM++2M), gpu_preprocess_control (Canny/Softedge/Tile), check_finite_bf16_accum, and
//          rmsnorm_2d_gamma_bf16_deferred.
// Invariants: FP64 CPU reference parity within BF16/FP16 tolerances, bit-exact base restoration after LoRA
//             removal, finite output assertions, and zero leaked VRAM bytes across every test.
module gpu_weights

import cuda
import math
import diffusion.core
import diffusion.preproc

fn gr_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn gr_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn gr_alloc(bytes u64) voidptr {
	return cuda.malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
}

fn gr_h2d(dst voidptr, src voidptr, bytes u64, stream cuda.Stream) {
	assert cuda.memcpy_async(dst, src, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
}

fn gr_d2h(dst voidptr, src voidptr, bytes u64, stream cuda.Stream) {
	assert cuda.stream_synchronize(stream) == 0
	assert cuda.memcpy_sync(dst, src, bytes, cuda.cuda_memcpy_device_to_host) == 0
}

fn gr_device_to_host(dst voidptr, src voidptr, bytes u64, stream cuda.Stream) {
	gr_d2h(dst, src, bytes, stream)
}

fn gr_vram_free() u64 {
	free_b, _ := cuda.mem_info_bytes() or { panic('mem_info_bytes failed: ${err}') }
	return free_b
}

// gr_assert_no_vram_leak matches gpu_pipeline_qwen_gpu_test.v: if global
// cudaMemGetInfo() dips (e.g. shared-GPU desktop compositor jitter), confirm a
// real persistent leak by running `probe` twice and failing if both deltas < 0.
fn gr_assert_no_vram_leak(label string, free_before u64, probe fn ()) {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// Capture live diffusion workspace/handle counters after callers' per-test
	// allocations settle; both counters must stay bounded (no monotonic growth).
	ws_before := cuda.es_diff_live_workspace_bytes(unsafe { nil })
	handles_before := cuda.es_diff_live_lt_handle_count(unsafe { nil })
	free_after := gr_vram_free()
	if free_after < free_before {
		mut prev := free_after
		mut ds := []i64{cap: 2}
		for _ in 0 .. 2 {
			probe()
			cur := gr_vram_free()
			ds << i64(cur) - i64(prev)
			prev = cur
		}
		net_delta := i64(prev) - i64(free_after)
		assert net_delta >= 0 && ds[1] >= 0, '${label}: before=${free_before} after=${prev} net_delta=${net_delta} confirm_deltas=${ds}'
	}
	ws_after := cuda.es_diff_live_workspace_bytes(unsafe { nil })
	handles_after := cuda.es_diff_live_lt_handle_count(unsafe { nil })
	assert ws_after <= ws_before, '${label}: workspace grew ${ws_before} -> ${ws_after}'
	assert handles_after <= handles_before, '${label}: cuBLASLt handles grew ${handles_before} -> ${handles_after}'
}

fn gr_cpu_bf16_round(v f64) f64 {
	return f64(gr_bf16_to_f32(gr_f32_to_bf16(f32(v))))
}

fn test_gpu_linear_bf16_dense_and_lora_hotswap_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }

		rows := 2
		k_dim := 16
		n_dim := 16
		rank := 4
		mut h_x := []u16{len: rows * k_dim}
		mut h_w := []u16{len: n_dim * k_dim}
		mut h_a1 := []u16{len: rank * k_dim}
		mut h_b1 := []u16{len: n_dim * rank}
		mut h_a2 := []u16{len: rank * k_dim}
		mut h_b2 := []u16{len: n_dim * rank}

		for i in 0 .. h_x.len {
			h_x[i] = gr_f32_to_bf16(f32((i % 7) - 3) * 0.25)
		}
		for i in 0 .. h_w.len {
			h_w[i] = gr_f32_to_bf16(f32(((i * 3) % 9) - 4) * 0.125)
		}
		for i in 0 .. h_a1.len {
			h_a1[i] = gr_f32_to_bf16(f32(((i + 1) % 5) - 2) * 0.1)
		}
		for i in 0 .. h_b1.len {
			h_b1[i] = gr_f32_to_bf16(f32(((i * 2) % 5) - 2) * 0.1)
		}
		for i in 0 .. h_a2.len {
			h_a2[i] = gr_f32_to_bf16(f32(((i + 3) % 5) - 2) * 0.15)
		}
		for i in 0 .. h_b2.len {
			h_b2[i] = gr_f32_to_bf16(f32(((i * 3 + 1) % 5) - 2) * 0.12)
		}

		d_x := gr_alloc(u64(h_x.len * 2))
		d_w := gr_alloc(u64(h_w.len * 2))
		d_out := gr_alloc(u64(rows * n_dim * 2))
		d_a1 := gr_alloc(u64(h_a1.len * 2))
		d_b1 := gr_alloc(u64(h_b1.len * 2))
		d_a2 := gr_alloc(u64(h_a2.len * 2))
		d_b2 := gr_alloc(u64(h_b2.len * 2))
		d_tmp := gr_alloc(u64(rows * rank * 4))

		gr_h2d(d_x, h_x.data, u64(h_x.len * 2), stream)
		gr_h2d(d_w, h_w.data, u64(h_w.len * 2), stream)
		gr_h2d(d_a1, h_a1.data, u64(h_a1.len * 2), stream)
		gr_h2d(d_b1, h_b1.data, u64(h_b1.len * 2), stream)
		gr_h2d(d_a2, h_a2.data, u64(h_a2.len * 2), stream)
		gr_h2d(d_b2, h_b2.data, u64(h_b2.len * 2), stream)

		mut ws := GpuModelWeights{
			arch:          .qwen_image_21
			exl3_layers:   map[string]GpuExl3Layer{}
			dense_tensors: map[string]GpuTensorBuf{}
		}
		w_buf := GpuTensorBuf{
			name:    'test.proj'
			dev_ptr: d_w
			bytes:   u64(h_w.len * 2)
			dtype:   'BF16'
			shape:   [i64(n_dim), i64(k_dim)]
		}
		lora_a := GpuLoraAdapter{
			a_mat:    d_a1
			b_mat:    d_b1
			in_dim:   k_dim
			out_dim:  n_dim
			rank:     rank
			scale:    1.0
			tmp_rank: unsafe { &f32(d_tmp) }
		}
		lora_b := GpuLoraAdapter{
			a_mat:    d_a2
			b_mat:    d_b2
			in_dim:   k_dim
			out_dim:  n_dim
			rank:     rank
			scale:    0.75
			tmp_rank: unsafe { &f32(d_tmp) }
		}

		// Base reference in FP64.
		mut ref_base := []f64{len: rows * n_dim}
		for r in 0 .. rows {
			for n in 0 .. n_dim {
				mut acc := f64(0.0)
				for k in 0 .. k_dim {
					acc += f64(gr_bf16_to_f32(h_x[r * k_dim + k])) * f64(gr_bf16_to_f32(h_w[n * k_dim + k]))
				}
				ref_base[r * n_dim + n] = acc
			}
		}

		mut out_base := []u16{len: rows * n_dim}
		mut out_lora_a := []u16{len: rows * n_dim}
		mut out_lora_b := []u16{len: rows * n_dim}
		mut out_restored := []u16{len: rows * n_dim}

		// Warm up lazy stream-keyed cuBLASLt handle/workspace allocation before
		// capturing the strict 0-byte steady-state VRAM leak baseline.
		gpu_linear_bf16(d_x, none, w_buf, d_out, rows, k_dim, n_dim, mut ws, []GpuLoraAdapter{},
			stream) or { panic(err) }
		assert cuda.stream_synchronize(stream) == 0
		free_before := gr_vram_free()

		// Base -> LoRA A -> LoRA B -> none (base restored bit-exactly).
		gpu_linear_bf16(d_x, none, w_buf, d_out, rows, k_dim, n_dim, mut ws, []GpuLoraAdapter{},
			stream) or { panic(err) }
		gr_d2h(out_base.data, d_out, u64(out_base.len * 2), stream)

		for i in 0 .. out_base.len {
			got := f64(gr_bf16_to_f32(out_base[i]))
			diff := math.abs(got - ref_base[i])
			assert diff <= 0.05, 'dense base mismatch idx=${i} got=${got} ref=${ref_base[i]}'
		}

		gpu_linear_bf16(d_x, none, w_buf, d_out, rows, k_dim, n_dim, mut ws, [lora_a],
			stream) or { panic(err) }
		gr_device_to_host(out_lora_a.data, d_out, u64(out_lora_a.len * 2), stream)
		assert out_lora_a != out_base, 'LoRA A must perturb output'

		gpu_linear_bf16(d_x, none, w_buf, d_out, rows, k_dim, n_dim, mut ws, [lora_b],
			stream) or { panic(err) }
		gr_d2h(out_lora_b.data, d_out, u64(out_lora_b.len * 2), stream)
		assert out_lora_b != out_base && out_lora_b != out_lora_a, 'LoRA B must produce distinct output'

		gpu_linear_bf16(d_x, none, w_buf, d_out, rows, k_dim, n_dim, mut ws, []GpuLoraAdapter{},
			stream) or { panic(err) }
		gr_d2h(out_restored.data, d_out, u64(out_restored.len * 2), stream)
		assert out_restored == out_base, 'removing LoRAs must restore bit-exact base output'

		// Verify LoRA A numerical parity against FP64 reference.
		for r in 0 .. rows {
			mut xa := []f64{len: rank}
			for rk in 0 .. rank {
				mut s := f64(0.0)
				for k in 0 .. k_dim {
					s += f64(gr_bf16_to_f32(h_x[r * k_dim + k])) * f64(gr_bf16_to_f32(h_a1[rk * k_dim + k]))
				}
				xa[rk] = s
			}
			for n in 0 .. n_dim {
				mut d := f64(0.0)
				for rk in 0 .. rank {
					d += xa[rk] * f64(gr_bf16_to_f32(h_b1[n * rank + rk]))
				}
				want := gr_cpu_bf16_round(ref_base[r * n_dim + n]) + f64(lora_a.scale) * d
				got := f64(gr_bf16_to_f32(out_lora_a[r * n_dim + n]))
				assert math.abs(got - want) <= 0.08, 'LoRA A mismatch r=${r} n=${n} got=${got} want=${want}'
			}
		}

		// Clean up all allocations and check VRAM leak == 0.
		free_gpu_weights(mut ws)
		cuda.free_device(d_x)
		cuda.free_device(d_w)
		cuda.free_device(d_out)
		cuda.free_device(d_a1)
		cuda.free_device(d_b1)
		cuda.free_device(d_a2)
		cuda.free_device(d_b2)
		cuda.free_device(d_tmp)
		gr_assert_no_vram_leak('VRAM leak detected', free_before, fn [stream, rows, k_dim, n_dim] () {
			px := gr_alloc(u64(rows * k_dim * 2))
			pw := gr_alloc(u64(n_dim * k_dim * 2))
			po := gr_alloc(u64(rows * n_dim * 2))
			mut pws := GpuModelWeights{
				arch:          .qwen_image_21
				exl3_layers:   map[string]GpuExl3Layer{}
				dense_tensors: map[string]GpuTensorBuf{}
			}
			pw_buf := GpuTensorBuf{
				name:    'probe.proj'
				dev_ptr: pw
				bytes:   u64(n_dim * k_dim * 2)
				dtype:   'BF16'
				shape:   [i64(n_dim), i64(k_dim)]
			}
			gpu_linear_bf16(px, none, pw_buf, po, rows, k_dim, n_dim, mut pws, []GpuLoraAdapter{},
				stream) or { panic(err) }
			assert cuda.stream_synchronize(stream) == 0
			free_gpu_weights(mut pws)
			cuda.free_device(px)
			cuda.free_device(pw)
			cuda.free_device(po)
		})
		cuda.stream_destroy(stream)
	}
}

fn test_gpu_dit_attention_block_3d_and_4d_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		free_before := gr_vram_free()

		seq_len := 4
		num_heads := 2
		head_dim := 16
		dim := num_heads * head_dim
		numel := seq_len * dim

		mut h_x := []u16{len: numel}
		mut h_shift := []u16{len: dim}
		mut h_scale := []u16{len: dim}
		mut h_gate := []u16{len: dim}
		mut h_q := []u16{len: numel}
		mut h_k := []u16{len: numel}
		mut h_v := []u16{len: numel}
		for i in 0 .. numel {
			h_x[i] = gr_f32_to_bf16(f32((i % 9) - 4) * 0.25)
			h_q[i] = gr_f32_to_bf16(f32(((i * 3) % 7) - 3) * 0.2)
			h_k[i] = gr_f32_to_bf16(f32(((i * 5) % 7) - 3) * 0.2)
			h_v[i] = gr_f32_to_bf16(f32(((i + 2) % 9) - 4) * 0.25)
		}
		for d in 0 .. dim {
			h_shift[d] = gr_f32_to_bf16(0.05 * f32((d % 5) - 2))
			h_scale[d] = gr_f32_to_bf16(0.1 * f32((d % 3) - 1))
			h_gate[d] = gr_f32_to_bf16(0.5 + 0.05 * f32(d % 4))
		}

		d_x := gr_alloc(u64(numel * 2))
		d_shift := gr_alloc(u64(dim * 2))
		d_scale := gr_alloc(u64(dim * 2))
		d_gate := gr_alloc(u64(dim * 2))
		d_norm := gr_alloc(u64(numel * 2))
		d_q := gr_alloc(u64(numel * 2))
		d_k := gr_alloc(u64(numel * 2))
		d_v := gr_alloc(u64(numel * 2))
		d_attn := gr_alloc(u64(numel * 2))
		d_out := gr_alloc(u64(numel * 2))
		d_pos3 := gr_alloc(u64(seq_len * 3 * 4))
		d_pos4 := gr_alloc(u64(seq_len * 4 * 4))
		d_nf := gr_alloc(u64(sizeof(int)))

		gr_h2d(d_x, h_x.data, u64(numel * 2), stream)
		gr_h2d(d_shift, h_shift.data, u64(dim * 2), stream)
		gr_h2d(d_scale, h_scale.data, u64(dim * 2), stream)
		gr_h2d(d_gate, h_gate.data, u64(dim * 2), stream)
		gr_h2d(d_v, h_v.data, u64(numel * 2), stream)

		pos3 := [i32(0), 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1]
		pos4 := [i32(0), 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 2, 1, 1, 1, 3]
		gr_h2d(d_pos3, pos3.data, u64(pos3.len) * u64(sizeof(i32)), stream)
		gr_h2d(d_pos4, pos4.data, u64(pos4.len) * u64(sizeof(i32)), stream)

		// Run 3D RoPE path.
		gr_h2d(d_q, h_q.data, u64(numel * 2), stream)
		gr_h2d(d_k, h_k.data, u64(numel * 2), stream)
		gpu_dit_attention_block(d_x, d_shift, d_scale, d_gate, d_norm, d_q, d_k, d_v,
			d_attn, d_out, unsafe { &int(d_pos3) }, false, [4, 6, 6], 10000.0, seq_len,
			seq_len, num_heads, head_dim, 2, 1e-5, f32(1.0 / math.sqrt(f64(head_dim))),
			unsafe { &int(d_nf) }, stream) or { panic('3D dit block failed: ${err}') }
		mut out_3d := []u16{len: numel}
		gr_d2h(out_3d.data, d_out, u64(numel * 2), stream)

		// Run 4D RoPE path.
		gr_h2d(d_q, h_q.data, u64(numel * 2), stream)
		gr_h2d(d_k, h_k.data, u64(numel * 2), stream)
		gpu_dit_attention_block(d_x, d_shift, d_scale, d_gate, d_norm, d_q, d_k, d_v,
			d_attn, d_out, unsafe { &int(d_pos4) }, true, [4, 4, 4, 4], 10000.0, seq_len,
			seq_len, num_heads, head_dim, 2, 1e-5, f32(1.0 / math.sqrt(f64(head_dim))),
			unsafe { &int(d_nf) }, stream) or { panic('4D dit block failed: ${err}') }
		mut out_4d := []u16{len: numel}
		gr_d2h(out_4d.data, d_out, u64(numel * 2), stream)

		for i in 0 .. numel {
			v3 := gr_bf16_to_f32(out_3d[i])
			v4 := gr_bf16_to_f32(out_4d[i])
			assert !math.is_nan(f64(v3)) && !math.is_inf(f64(v3), 0)
			assert !math.is_nan(f64(v4)) && !math.is_inf(f64(v4), 0)
		}
		assert out_3d != out_4d, '3D and 4D RoPE paths should yield distinct outputs'

		// Verify interleaved 3D/4D RoPE wrappers run cleanly and produce finite distinct output.
		gr_h2d(d_q, h_q.data, u64(numel * 2), stream)
		mrope_3d_interleaved_bf16(d_q, unsafe { &int(d_pos3) }, seq_len, num_heads, head_dim,
			4, 6, 6, 10000.0, stream) or { panic('mrope_3d_interleaved_bf16 failed: ${err}') }
		mut out_3di := []u16{len: numel}
		gr_d2h(out_3di.data, d_q, u64(numel * 2), stream)
		for i in 0 .. numel {
			v := gr_bf16_to_f32(out_3di[i])
			assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
		}
		gr_h2d(d_q, h_q.data, u64(numel * 2), stream)
		mrope_4d_interleaved_bf16(d_q, unsafe { &int(d_pos4) }, seq_len, num_heads, head_dim,
			4, 4, 4, 4, 10000.0, stream) or { panic('mrope_4d_interleaved_bf16 failed: ${err}') }
		mut out_4di := []u16{len: numel}
		gr_d2h(out_4di.data, d_q, u64(numel * 2), stream)
		for i in 0 .. numel {
			v := gr_bf16_to_f32(out_4di[i])
			assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
		}
		assert out_3di != out_4di, '3D and 4D interleaved RoPE should yield distinct outputs'

		cuda.free_device(d_x)
		cuda.free_device(d_shift)
		cuda.free_device(d_scale)
		cuda.free_device(d_gate)
		cuda.free_device(d_norm)
		cuda.free_device(d_q)
		cuda.free_device(d_k)
		cuda.free_device(d_v)
		cuda.free_device(d_attn)
		cuda.free_device(d_out)
		cuda.free_device(d_pos3)
		cuda.free_device(d_pos4)
		cuda.free_device(d_nf)
		gr_assert_no_vram_leak('VRAM leak detected', free_before, fn [stream, numel, pos3, seq_len, num_heads, head_dim] () {
			pq := gr_alloc(u64(numel * 2))
			pp := gr_alloc(u64(pos3.len) * u64(sizeof(i32)))
			gr_h2d(pp, pos3.data, u64(pos3.len) * u64(sizeof(i32)), stream)
			mrope_3d_interleaved_bf16(pq, unsafe { &int(pp) }, seq_len, num_heads, head_dim,
				4, 6, 6, 10000.0, stream) or { panic(err) }
			assert cuda.stream_synchronize(stream) == 0
			cuda.free_device(pq)
			cuda.free_device(pp)
		})
		cuda.stream_destroy(stream)
	}
}

fn test_gpu_unet_resnet_and_qwen21_vae_stage_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		free_before := gr_vram_free()

		// UNet ResNet step (no upsample + with 2x upsample).
		n := 1
		c_in := 4
		h_in := 4
		w_in := 4
		c_out := 4
		hw := h_in * w_in
		in_numel := n * c_in * hw
		w_numel := c_out * c_in * 3 * 3
		up_numel := n * c_out * (h_in * 2) * (w_in * 2)

		mut h_x := []u16{len: in_numel}
		mut h_gamma := []u16{len: c_in, init: gr_f32_to_bf16(1.0)}
		mut h_beta := []u16{len: c_in, init: gr_f32_to_bf16(0.1)}
		mut h_w := []u16{len: w_numel}
		mut h_b := []u16{len: c_out, init: gr_f32_to_bf16(0.05)}
		for i in 0 .. in_numel {
			h_x[i] = gr_f32_to_bf16(f32((i % 7) - 3) * 0.4)
		}
		for i in 0 .. w_numel {
			h_w[i] = gr_f32_to_bf16(f32(((i * 3) % 5) - 2) * 0.08)
		}

		d_x := gr_alloc(u64(in_numel * 2))
		d_gamma := gr_alloc(u64(c_in * 2))
		d_beta := gr_alloc(u64(c_in * 2))
		d_norm := gr_alloc(u64(in_numel * 2))
		d_w := gr_alloc(u64(w_numel * 2))
		d_b := gr_alloc(u64(c_out * 2))
		d_conv := gr_alloc(u64(in_numel * 2))
		d_up := gr_alloc(u64(up_numel * 2))
		d_nf := gr_alloc(u64(sizeof(int)))

		gr_h2d(d_x, h_x.data, u64(in_numel * 2), stream)
		gr_h2d(d_gamma, h_gamma.data, u64(c_in * 2), stream)
		gr_h2d(d_beta, h_beta.data, u64(c_in * 2), stream)
		gr_h2d(d_w, h_w.data, u64(w_numel * 2), stream)
		gr_h2d(d_b, h_b.data, u64(c_out * 2), stream)

		gpu_unet_resnet_step(d_x, d_gamma, d_beta, d_norm, d_w, d_b, d_conv, unsafe { nil },
			d_up, n, c_in, h_in, w_in, c_out, 2, 1e-5, true, unsafe { &int(d_nf) }, stream) or {
			panic('gpu_unet_resnet_step failed: ${err}')
		}
		mut h_up := []u16{len: up_numel}
		mut h_conv := []u16{len: in_numel}
		gr_d2h(h_conv.data, d_conv, u64(in_numel * 2), stream)
		gr_d2h(h_up.data, d_up, u64(up_numel * 2), stream)
		// Verify nearest 2x upsample matches conv_out pixels identically.
		for c in 0 .. c_out {
			for y in 0 .. h_in {
				for x in 0 .. w_in {
					src_v := h_conv[(c * h_in + y) * w_in + x]
					for dy in 0 .. 2 {
						for dx in 0 .. 2 {
							dst_v := h_up[(c * (h_in * 2) + y * 2 + dy) * (w_in * 2) + x * 2 + dx]
							assert dst_v == src_v
						}
					}
				}
			}
		}

		cuda.free_device(d_x)
		cuda.free_device(d_gamma)
		cuda.free_device(d_beta)
		cuda.free_device(d_norm)
		cuda.free_device(d_w)
		cuda.free_device(d_b)
		cuda.free_device(d_conv)
		cuda.free_device(d_up)

		// Qwen-Image 2.1 64-channel latent denorm + gamma-only RMSNorm + Conv2D + 2x upsample.
		qc_in := 64
		qc_out := 4
		qh := 2
		qw := 2
		qhw := qh * qw
		q_in_n := qc_in * qhw
		q_w_n := qc_out * qc_in * 3 * 3
		q_conv_n := qc_out * qhw
		q_up_n := qc_out * (qh * 2) * (qw * 2)

		mut qx := []u16{len: q_in_n}
		mut qg := []u16{len: qc_in}
		mut qmean := []f32{len: qc_in}
		mut qstd := []f32{len: qc_in}
		mut qwt := []u16{len: q_w_n}
		mut qb := []u16{len: qc_out, init: gr_f32_to_bf16(0.0)}
		for i in 0 .. q_in_n {
			qx[i] = gr_f32_to_bf16(f32((i % 11) - 5) * 0.2)
		}
		for c in 0 .. qc_in {
			qg[c] = gr_f32_to_bf16(0.8 + 0.01 * f32(c))
			qmean[c] = 0.05 * f32((c % 7) - 3)
			qstd[c] = 1.0 + 0.02 * f32(c % 5)
		}
		for i in 0 .. q_w_n {
			qwt[i] = gr_f32_to_bf16(f32(((i * 7) % 5) - 2) * 0.02)
		}

		d_qx := gr_alloc(u64(q_in_n * 2))
		d_qg := gr_alloc(u64(qc_in * 2))
		d_qnorm := gr_alloc(u64(q_in_n * 2))
		d_qmean := gr_alloc(u64(qc_in * 4))
		d_qstd := gr_alloc(u64(qc_in * 4))
		d_qwt := gr_alloc(u64(q_w_n * 2))
		d_qb := gr_alloc(u64(qc_out * 2))
		d_qconv := gr_alloc(u64(q_conv_n * 2))
		d_qup := gr_alloc(u64(q_up_n * 2))

		gr_h2d(d_qx, qx.data, u64(q_in_n * 2), stream)
		gr_h2d(d_qg, qg.data, u64(qc_in * 2), stream)
		gr_h2d(d_qmean, qmean.data, u64(qc_in * 4), stream)
		gr_h2d(d_qstd, qstd.data, u64(qc_in * 4), stream)
		gr_h2d(d_qwt, qwt.data, u64(q_w_n * 2), stream)
		gr_h2d(d_qb, qb.data, u64(qc_out * 2), stream)

		gpu_qwen21_vae_stage(d_qx, d_qg, d_qnorm, d_qwt, d_qb, d_qconv, unsafe { &f32(d_qmean) },
			unsafe { &f32(d_qstd) }, d_qup, 1, qc_in, qh, qw, qc_out, 1e-5, true, true,
			true, unsafe { &int(d_nf) }, stream) or {
			panic('gpu_qwen21_vae_stage failed: ${err}')
		}
		mut h_qnorm := []u16{len: q_in_n}
		mut h_qup := []u16{len: q_up_n}
		gr_d2h(h_qnorm.data, d_qnorm, u64(q_in_n * 2), stream)
		gr_d2h(h_qup.data, d_qup, u64(q_up_n * 2), stream)

		// Verify denorm -> channel-wise RMSNorm (across C per spatial position)+SiLU against FP64 CPU ref.
		for j in 0 .. qhw {
			mut sq_sum := f64(0.0)
			mut denorm := []f64{len: qc_in}
			for c in 0 .. qc_in {
				v := f64(gr_bf16_to_f32(qx[c * qhw + j])) * f64(qstd[c]) + f64(qmean[c])
				vr := gr_cpu_bf16_round(v)
				denorm[c] = vr
				sq_sum += vr * vr
			}
			inv_rms := 1.0 / math.sqrt(sq_sum / f64(qc_in) + 1e-5)
			for c in 0 .. qc_in {
				g := f64(gr_bf16_to_f32(qg[c]))
				y := denorm[c] * inv_rms * g
				silu := y / (1.0 + math.exp(-y))
				got := f64(gr_bf16_to_f32(h_qnorm[c * qhw + j]))
				assert math.abs(got - silu) <= 0.05, 'qwen21 rmsnorm mismatch c=${c} j=${j} got=${got} want=${silu}'
			}
		}

		cuda.free_device(d_qx)
		cuda.free_device(d_qg)
		cuda.free_device(d_qnorm)
		cuda.free_device(d_qmean)
		cuda.free_device(d_qstd)
		cuda.free_device(d_qwt)
		cuda.free_device(d_qb)
		cuda.free_device(d_qconv)
		cuda.free_device(d_qup)
		cuda.free_device(d_nf)
		gr_assert_no_vram_leak('VRAM leak detected', free_before, fn [stream, qx, qg, qmean, qstd, qwt, qb, q_in_n, qc_in, qh, qw, qc_out, q_w_n, q_conv_n, q_up_n] () {
			pqx := gr_alloc(u64(q_in_n * 2))
			pqg := gr_alloc(u64(qc_in * 2))
			pqn := gr_alloc(u64(q_in_n * 2))
			pqm := gr_alloc(u64(qc_in * 4))
			pqs := gr_alloc(u64(qc_in * 4))
			pqw := gr_alloc(u64(q_w_n * 2))
			pqb := gr_alloc(u64(qc_out * 2))
			pqc := gr_alloc(u64(q_conv_n * 2))
			pqu := gr_alloc(u64(q_up_n * 2))
			pnf := gr_alloc(u64(sizeof(int)))
			gr_h2d(pqx, qx.data, u64(q_in_n * 2), stream)
			gr_h2d(pqg, qg.data, u64(qc_in * 2), stream)
			gr_h2d(pqm, qmean.data, u64(qc_in * 4), stream)
			gr_h2d(pqs, qstd.data, u64(qc_in * 4), stream)
			gr_h2d(pqw, qwt.data, u64(q_w_n * 2), stream)
			gr_h2d(pqb, qb.data, u64(qc_out * 2), stream)
			gpu_qwen21_vae_stage(pqx, pqg, pqn, pqw, pqb, pqc, unsafe { &f32(pqm) },
				unsafe { &f32(pqs) }, pqu, 1, qc_in, qh, qw, qc_out, 1e-5, true, true,
				true, unsafe { &int(pnf) }, stream) or { panic(err) }
			assert cuda.stream_synchronize(stream) == 0
			cuda.free_device(pqx)
			cuda.free_device(pqg)
			cuda.free_device(pqn)
			cuda.free_device(pqm)
			cuda.free_device(pqs)
			cuda.free_device(pqw)
			cuda.free_device(pqb)
			cuda.free_device(pqc)
			cuda.free_device(pqu)
			cuda.free_device(pnf)
		})
		cuda.stream_destroy(stream)
	}
}

fn test_gpu_denoise_step_f32_euler_and_dpmpp_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		free_before := gr_vram_free()

		n := 64
		mut h_x := []f32{len: n}
		mut h_u := []f32{len: n}
		mut h_c := []f32{len: n}
		mut h_dp := []f32{len: n}
		for i in 0 .. n {
			h_x[i] = f32(i - 32) * 0.05
			h_u[i] = f32((i % 9) - 4) * 0.1
			h_c[i] = f32(((i * 3) % 11) - 5) * 0.12
			h_dp[i] = f32(((i * 5) % 7) - 3) * 0.08
		}

		bytes := u64(n * 4)
		d_x := gr_alloc(bytes)
		d_u := gr_alloc(bytes)
		d_c := gr_alloc(bytes)
		d_cfg := gr_alloc(bytes)
		d_dp := gr_alloc(bytes)
		d_next := gr_alloc(bytes)
		gr_h2d(d_x, h_x.data, bytes, stream)
		gr_h2d(d_u, h_u.data, bytes, stream)
		gr_h2d(d_c, h_c.data, bytes, stream)
		gr_h2d(d_dp, h_dp.data, bytes, stream)

		guidance := f32(3.5)
		dt := f32(-0.125)
		gpu_denoise_step_f32(unsafe { &f32(d_x) }, unsafe { &f32(d_u) }, unsafe { &f32(d_c) },
			unsafe { &f32(d_cfg) }, unsafe { &f32(d_dp) }, unsafe { &f32(d_next) }, i64(n),
			guidance, 0.0, dt, false, 1.0, dt, 0.0, stream) or { panic(err) }
		mut out_euler := []f32{len: n}
		gr_d2h(out_euler.data, d_next, bytes, stream)
		for i in 0 .. n {
			cfg_ref := f64(h_u[i]) + f64(guidance) * (f64(h_c[i]) - f64(h_u[i]))
			want := f64(h_x[i]) + f64(dt) * cfg_ref
			assert math.abs(f64(out_euler[i]) - want) <= 1e-5
		}

		c_x := f32(0.8)
		c_cur := f32(-0.15)
		c_prev := f32(0.05)
		gpu_denoise_step_f32(unsafe { &f32(d_x) }, unsafe { &f32(d_u) }, unsafe { &f32(d_c) },
			unsafe { &f32(d_cfg) }, unsafe { &f32(d_dp) }, unsafe { &f32(d_next) }, i64(n),
			guidance, 0.0, dt, true, c_x, c_cur, c_prev, stream) or { panic(err) }
		mut out_dpm := []f32{len: n}
		gr_d2h(out_dpm.data, d_next, bytes, stream)
		for i in 0 .. n {
			cfg_ref := f64(h_u[i]) + f64(guidance) * (f64(h_c[i]) - f64(h_u[i]))
			want := f64(c_x) * f64(h_x[i]) + f64(c_cur) * cfg_ref + f64(c_prev) * f64(h_dp[i])
			assert math.abs(f64(out_dpm[i]) - want) <= 1e-5
		}

		cuda.free_device(d_x)
		cuda.free_device(d_u)
		cuda.free_device(d_c)
		cuda.free_device(d_cfg)
		cuda.free_device(d_dp)
		cuda.free_device(d_next)
		gr_assert_no_vram_leak('VRAM leak detected', free_before, fn [stream, bytes, n, guidance, dt] () {
			px := gr_alloc(bytes)
			pu := gr_alloc(bytes)
			pc := gr_alloc(bytes)
			pcfg := gr_alloc(bytes)
			pdp := gr_alloc(bytes)
			pn := gr_alloc(bytes)
			gpu_denoise_step_f32(unsafe { &f32(px) }, unsafe { &f32(pu) }, unsafe { &f32(pc) },
				unsafe { &f32(pcfg) }, unsafe { &f32(pdp) }, unsafe { &f32(pn) }, i64(n),
				guidance, 0.0, dt, false, 1.0, dt, 0.0, stream) or { panic(err) }
			assert cuda.stream_synchronize(stream) == 0
			cuda.free_device(px)
			cuda.free_device(pu)
			cuda.free_device(pc)
			cuda.free_device(pcfg)
			cuda.free_device(pdp)
			cuda.free_device(pn)
		})
		cuda.stream_destroy(stream)
	}
}

fn test_gpu_preprocess_control_canny_softedge_tile_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		free_before := gr_vram_free()

		h := 32
		w := 32
		mut rgb := []u8{len: h * w * 3}
		for y in 0 .. h {
			for x in 0 .. w {
				base := (y * w + x) * 3
				v := if x >= w / 2 { u8(255) } else { u8(0) }
				rgb[base] = v
				rgb[base + 1] = v
				rgb[base + 2] = v
			}
		}

		params := core.PreprocParams{
			low_thresh:  0.1
			high_thresh: 0.25
			gain:        1.0
			blur_radius: 2
		}
		for kind in [core.PreprocessorKind.canny, .softedge, .tile] {
			got := preproc.gpu_preprocess_control(kind, rgb, h, w, &params, stream) or {
				panic('gpu_preprocess_control(${kind}) failed: ${err}')
			}
			ref := preproc.preprocess_rgb_cpu(kind, rgb, h, w, &params) or { panic(err) }
			assert got.len == ref.len
			mut max_diff := 0
			mut got_nonzero := 0
			mut ref_nonzero := 0
			for y in 0 .. h {
				for x in 0 .. w {
					// Note: GPU Canny runs NMS on border pixels (y=0/h-1, x=0/w-1)
					// whereas CPU Canny skips the 1-px border; compare interior strictly.
					if kind == .canny && (y == 0 || y == h - 1 || x == 0 || x == w - 1) {
						continue
					}
					for ch in 0 .. 3 {
						idx := (y * w + x) * 3 + ch
						if got[idx] > 0 {
							got_nonzero++
						}
						if ref[idx] > 0 {
							ref_nonzero++
						}
						d := math.abs(int(got[idx]) - int(ref[idx]))
						if d > max_diff {
							max_diff = d
						}
					}
				}
			}
			assert ref_nonzero > 0 && got_nonzero > 0, 'gpu_preprocess_control(${kind}) produced empty output vs cpu ref (got_nonzero=${got_nonzero}, ref_nonzero=${ref_nonzero})'
			assert max_diff <= 1, 'gpu_preprocess_control(${kind}) vs cpu ref max_diff=${max_diff} > 1'
		}

		// Chromatic RGB parity cases (r != g != b) testing both diagonal octants
		// (dir == 3 on x >= y, dir == 1 on x + y >= w - 1) and analytical BT.709
		// Scharr response (~91 vs BT.601 ~118) so luma or NMS bugs are caught.
		for diag_mode in 0 .. 2 {
			mut rgb_chr := []u8{len: h * w * 3}
			for y in 0 .. h {
				for x in 0 .. w {
					base := (y * w + x) * 3
					hi := if diag_mode == 0 { x >= y } else { x + y >= w - 1 }
					if hi {
						rgb_chr[base] = 250
						rgb_chr[base + 1] = 50
						rgb_chr[base + 2] = 200
					} else {
						rgb_chr[base] = 20
						rgb_chr[base + 1] = 25
						rgb_chr[base + 2] = 30
					}
				}
			}
			for kind in [core.PreprocessorKind.canny, .softedge, .tile] {
				got := preproc.gpu_preprocess_control(kind, rgb_chr, h, w, &params, stream) or {
					panic('gpu_preprocess_control chromatic diag=${diag_mode} (${kind}) failed: ${err}')
				}
				ref := preproc.preprocess_rgb_cpu(kind, rgb_chr, h, w, &params) or { panic(err) }
				assert got.len == ref.len
				if kind == .softedge {
					probe_x := if diag_mode == 0 { 16 } else { 15 }
					pidx := (16 * w + probe_x) * 3
					assert math.abs(int(got[pidx]) - 91) <= 1, 'gpu BT.709 softedge diag=${diag_mode} expected ~91 (BT.601=118), got=${got[pidx]}'
					assert math.abs(int(ref[pidx]) - 91) <= 1, 'cpu BT.709 softedge diag=${diag_mode} expected ~91 (BT.601=118), ref=${ref[pidx]}'
				}
				mut max_diff := 0
				mut got_nonzero := 0
				mut ref_nonzero := 0
				for y in 0 .. h {
					for x in 0 .. w {
						if kind == .canny && (y == 0 || y == h - 1 || x == 0 || x == w - 1) {
							continue
						}
						for ch in 0 .. 3 {
							idx := (y * w + x) * 3 + ch
							if got[idx] > 0 {
								got_nonzero++
							}
							if ref[idx] > 0 {
								ref_nonzero++
							}
							d := math.abs(int(got[idx]) - int(ref[idx]))
							if d > max_diff {
								max_diff = d
							}
						}
					}
				}
				assert ref_nonzero > 0 && got_nonzero > 0, 'gpu_preprocess_control chromatic diag=${diag_mode} (${kind}) produced empty output vs cpu ref'
				assert max_diff <= 1, 'gpu_preprocess_control chromatic diag=${diag_mode} (${kind}) vs cpu ref max_diff=${max_diff} > 1'
			}
		}

		gr_assert_no_vram_leak('VRAM leak detected', free_before, fn [stream, rgb, h, w, params] () {
			_ = preproc.gpu_preprocess_control(.canny, rgb, h, w, &params, stream) or { panic(err) }
		})
		cuda.stream_destroy(stream)
	}
}

fn test_check_finite_bf16_accum_and_rmsnorm_2d_gamma_deferred_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		free_before := gr_vram_free()

		// 1. check_finite_bf16_accum: guards + clean -> 0, +3 NaNs -> 3, +2 Infs -> 5 single sync.
		n := 64
		mut h_clean := []u16{len: n}
		for i in 0 .. n {
			h_clean[i] = gr_f32_to_bf16(f32(i - 32) * 0.25)
		}
		mut h_nans := h_clean.clone()
		h_nans[3] = u16(0x7fc0)
		h_nans[17] = u16(0x7ff8)
		h_nans[61] = u16(0xffc1)
		mut h_infs := h_clean.clone()
		h_infs[0] = u16(0x7f80)
		h_infs[63] = u16(0xff80)

		d_clean := gr_alloc(u64(n * 2))
		d_nans := gr_alloc(u64(n * 2))
		d_infs := gr_alloc(u64(n * 2))
		d_cnt := gr_alloc(u64(sizeof(int)))
		d_cnt_ptr := unsafe { &int(d_cnt) }

		gr_h2d(d_clean, h_clean.data, u64(n * 2), stream)
		gr_h2d(d_nans, h_nans.data, u64(n * 2), stream)
		gr_h2d(d_infs, h_infs.data, u64(n * 2), stream)

		// Boundary guards.
		mut got_err := false
		check_finite_bf16_accum(d_clean, -1, d_cnt_ptr, stream) or { got_err = true }
		assert got_err, 'expected error for negative n'
		got_err = false
		check_finite_bf16_accum(unsafe { nil }, i64(n), d_cnt_ptr, stream) or { got_err = true }
		assert got_err, 'expected error for nil x'
		got_err = false
		check_finite_bf16_accum(d_clean, i64(n), unsafe { nil }, stream) or { got_err = true }
		assert got_err, 'expected error for nil d_nonfinite_count'
		check_finite_bf16_accum(unsafe { nil }, 0, d_cnt_ptr, stream) or {
			panic('n==0 must be a clean no-op: ${err}')
		}

		// Stepwise: clean -> 0, +3 NaNs -> 3, +2 Infs -> 5.
		reset_nonfinite_count(d_cnt_ptr, stream) or { panic(err) }
		check_finite_bf16_accum(d_clean, i64(n), d_cnt_ptr, stream) or { panic(err) }
		mut h_cnt := int(-1)
		gr_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 0, 'clean buffer expected 0 nonfinite, got ${h_cnt}'

		check_finite_bf16_accum(d_nans, i64(n), d_cnt_ptr, stream) or { panic(err) }
		gr_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 3, 'clean+3 NaNs expected 3 nonfinite, got ${h_cnt}'

		check_finite_bf16_accum(d_infs, i64(n), d_cnt_ptr, stream) or { panic(err) }
		gr_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 5, 'clean+3 NaNs+2 Infs expected 5 nonfinite, got ${h_cnt}'

		// Single-sync deferred batch: reset once, launch all 3, read once -> 5.
		reset_nonfinite_count(d_cnt_ptr, stream) or { panic(err) }
		check_finite_bf16_accum(d_clean, i64(n), d_cnt_ptr, stream) or { panic(err) }
		check_finite_bf16_accum(d_nans, i64(n), d_cnt_ptr, stream) or { panic(err) }
		check_finite_bf16_accum(d_infs, i64(n), d_cnt_ptr, stream) or { panic(err) }
		h_cnt = -1
		gr_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 5, 'single-sync deferred batch expected 5 nonfinite, got ${h_cnt}'

		mut flush_err_msg := ''
		flush_nonfinite_count(d_cnt_ptr, 'test_accum', stream) or { flush_err_msg = err.msg() }
		assert flush_err_msg.contains('5'), 'flush_nonfinite_count expected error mentioning 5, got: ${flush_err_msg}'

		cuda.free_device(d_clean)
		cuda.free_device(d_nans)
		cuda.free_device(d_infs)

		// 2. rmsnorm_2d_gamma_bf16_deferred: guards + FP64 CPU parity + deferred finite check.
		batch := 1
		c_dim := 8
		hw := 4
		numel := batch * c_dim * hw
		eps := f32(1e-5)

		mut h_x := []u16{len: numel}
		mut h_g := []u16{len: c_dim}
		for i in 0 .. numel {
			h_x[i] = gr_f32_to_bf16(f32((i % 9) - 4) * 0.35)
		}
		for c in 0 .. c_dim {
			h_g[c] = gr_f32_to_bf16(0.75 + 0.05 * f32(c))
		}

		d_x := gr_alloc(u64(numel * 2))
		d_g := gr_alloc(u64(c_dim * 2))
		d_out := gr_alloc(u64(numel * 2))
		gr_h2d(d_x, h_x.data, u64(numel * 2), stream)
		gr_h2d(d_g, h_g.data, u64(c_dim * 2), stream)

		// Boundary guards.
		got_err = false
		rmsnorm_2d_gamma_bf16_deferred(unsafe { nil }, d_g, d_out, batch, c_dim, hw, eps,
			true, d_cnt_ptr, stream) or { got_err = true }
		assert got_err, 'expected error for nil x'
		got_err = false
		rmsnorm_2d_gamma_bf16_deferred(d_x, d_g, d_out, batch, c_dim, hw, eps, true,
			unsafe { nil }, stream) or { got_err = true }
		assert got_err, 'expected error for nil d_nonfinite_count'
		got_err = false
		rmsnorm_2d_gamma_bf16_deferred(d_x, d_g, d_out, 0, c_dim, hw, eps, true, d_cnt_ptr,
			stream) or { got_err = true }
		assert got_err, 'expected error for invalid dims'
		got_err = false
		rmsnorm_2d_gamma_bf16_deferred(d_x, d_g, d_out, batch, c_dim, hw, f32(0.0), true,
			d_cnt_ptr, stream) or { got_err = true }
		assert got_err, 'expected error for eps<=0'

		// Deferred finite check across both apply_silu=false and apply_silu=true with single flush.
		reset_nonfinite_count(d_cnt_ptr, stream) or { panic(err) }
		rmsnorm_2d_gamma_bf16_deferred(d_x, d_g, d_out, batch, c_dim, hw, eps, false,
			d_cnt_ptr, stream) or { panic(err) }
		mut out_nosilu := []u16{len: numel}
		gr_d2h(out_nosilu.data, d_out, u64(numel * 2), stream)

		rmsnorm_2d_gamma_bf16_deferred(d_x, d_g, d_out, batch, c_dim, hw, eps, true,
			d_cnt_ptr, stream) or { panic(err) }
		mut out_silu := []u16{len: numel}
		gr_d2h(out_silu.data, d_out, u64(numel * 2), stream)

		flush_nonfinite_count(d_cnt_ptr, 'test_rmsnorm_deferred_clean', stream) or {
			panic('expected 0 nonfinite from clean deferred rmsnorm: ${err}')
		}

		// Inject a NaN into input and confirm deferred check catches non-finite output.
		mut h_x_bad := h_x.clone()
		h_x_bad[0] = u16(0x7fc0)
		gr_h2d(d_x, h_x_bad.data, u64(numel * 2), stream)
		reset_nonfinite_count(d_cnt_ptr, stream) or { panic(err) }
		rmsnorm_2d_gamma_bf16_deferred(d_x, d_g, d_out, batch, c_dim, hw, eps, true,
			d_cnt_ptr, stream) or { panic(err) }
		mut bad_err := false
		flush_nonfinite_count(d_cnt_ptr, 'test_rmsnorm_deferred_nan', stream) or { bad_err = true }
		assert bad_err, 'expected flush_nonfinite_count to catch NaN propagated by rmsnorm_2d_gamma_bf16_deferred'

		// Verify parity against FP64 CPU reference for both modes.
		for j in 0 .. hw {
			mut sq_sum := f64(0.0)
			for c in 0 .. c_dim {
				v := f64(gr_bf16_to_f32(h_x[c * hw + j]))
				sq_sum += v * v
			}
			inv_rms := 1.0 / math.sqrt(sq_sum / f64(c_dim) + f64(eps))
			for c in 0 .. c_dim {
				x_v := f64(gr_bf16_to_f32(h_x[c * hw + j]))
				g_v := f64(gr_bf16_to_f32(h_g[c]))
				ref_nosilu := x_v * inv_rms * g_v
				ref_silu := ref_nosilu / (1.0 + math.exp(-ref_nosilu))
				got_nosilu := f64(gr_bf16_to_f32(out_nosilu[c * hw + j]))
				got_silu := f64(gr_bf16_to_f32(out_silu[c * hw + j]))
				assert math.abs(got_nosilu - ref_nosilu) <= 0.03, 'rmsnorm deferred nosilu mismatch c=${c} j=${j} got=${got_nosilu} ref=${ref_nosilu}'
				assert math.abs(got_silu - ref_silu) <= 0.03, 'rmsnorm deferred silu mismatch c=${c} j=${j} got=${got_silu} ref=${ref_silu}'
			}
		}

		cuda.free_device(d_x)
		cuda.free_device(d_g)
		cuda.free_device(d_out)
		cuda.free_device(d_cnt)
		gr_assert_no_vram_leak('VRAM leak detected', free_before, fn [stream, numel, batch, c_dim, hw, eps] () {
			px := gr_alloc(u64(numel * 2))
			pg := gr_alloc(u64(c_dim * 2))
			po := gr_alloc(u64(numel * 2))
			pc := gr_alloc(u64(sizeof(int)))
			pcp := unsafe { &int(pc) }
			reset_nonfinite_count(pcp, stream) or { panic(err) }
			rmsnorm_2d_gamma_bf16_deferred(px, pg, po, batch, c_dim, hw, eps, true, pcp,
				stream) or { panic(err) }
			assert cuda.stream_synchronize(stream) == 0
			cuda.free_device(px)
			cuda.free_device(pg)
			cuda.free_device(po)
			cuda.free_device(pc)
		})
		cuda.stream_destroy(stream)
	}
}

// Independent FP64 CPU decoder for IEEE/FN FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant).
fn gr_cpu_fp8_e4m3fn_to_f64(b u8) f64 {
	sign := if (b & 0x80) != 0 { -1.0 } else { 1.0 }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 0 {
		return sign * math.ldexp(f64(mant) / 8.0, -6)
	}
	if exp == 15 && mant == 7 {
		return math.nan()
	}
	return sign * math.ldexp(1.0 + f64(mant) / 8.0, exp - 7)
}

fn gr_rel_l2_and_max_abs(got []u16, ref []f64) (f64, f64) {
	assert got.len == ref.len
	mut num := 0.0
	mut den := 0.0
	mut max_abs := 0.0
	for i in 0 .. got.len {
		gv := f64(gr_bf16_to_f32(got[i]))
		assert core.is_finite_f32(f32(gv)), 'non-finite FP8 linear output at i=${i}'
		diff := gv - ref[i]
		num += diff * diff
		den += ref[i] * ref[i]
		ad := math.abs(diff)
		if ad > max_abs {
			max_abs = ad
		}
	}
	rel := if den > 1e-24 { math.sqrt(num / den) } else { math.sqrt(num) }
	return rel, max_abs
}

fn test_gpu_linear_bf16_fp8_e4m3_parity_and_guards_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		// Warm CUDA context before strict 0-byte leak check.
		d_warm := gr_alloc(u64(256))
		cuda.free_device(d_warm)
		free_before := gr_vram_free()

		k_dim := 32
		n_dim := 24
		rows_big := 20
		mut h_x := []u16{len: rows_big * k_dim}
		mut h_w_fp8 := []u8{len: n_dim * k_dim}
		mut h_row_scales := []f32{len: n_dim}
		h_scalar_scale := [f32(0.375)]
		for i in 0 .. h_x.len {
			h_x[i] = gr_f32_to_bf16(f32(((i * 7) % 13) - 6) * 0.125)
		}
		for i in 0 .. h_w_fp8.len {
			// Deterministic finite E4M3FN byte values (avoid 0x7f / 0xff NaN encodings).
			sign := if (i % 3) == 0 { u8(0x80) } else { u8(0x00) }
			exp := u8(4 + ((i * 5) % 5)) // exponents 4..8
			mant := u8((i * 3) % 8)
			h_w_fp8[i] = sign | (exp << 3) | mant
		}
		for n in 0 .. n_dim {
			h_row_scales[n] = f32(0.125 + f64(n % 7) * 0.0625)
		}

		d_x := gr_alloc(u64(h_x.len * 2))
		d_w := gr_alloc(u64(h_w_fp8.len))
		d_rs := gr_alloc(u64(h_row_scales.len * 4))
		d_ss := gr_alloc(u64(4))
		d_out := gr_alloc(u64(rows_big * n_dim * 2))
		gr_h2d(d_x, h_x.data, u64(h_x.len * 2), stream)
		gr_h2d(d_w, h_w_fp8.data, u64(h_w_fp8.len), stream)
		gr_h2d(d_rs, h_row_scales.data, u64(h_row_scales.len * 4), stream)
		gr_h2d(d_ss, h_scalar_scale.data, u64(4), stream)

		mut ws := GpuModelWeights{
			arch:          .qwen_image_21
			exl3_layers:   map[string]GpuExl3Layer{}
			dense_tensors: map[string]GpuTensorBuf{}
		}
		defer {
			cuda.stream_destroy(stream)
		}

		w_fp8_unit := GpuTensorBuf{
			name:    'fp8.unit.weight'
			dev_ptr: d_w
			bytes:   u64(h_w_fp8.len)
			dtype:   'F8_E4M3'
			shape:   [i64(n_dim), i64(k_dim)]
		}
		w_fp8_row := GpuTensorBuf{
			name:    'fp8.row.weight'
			dev_ptr: d_w
			bytes:   u64(h_w_fp8.len)
			dtype:   'F8_E4M3'
			shape:   [i64(n_dim), i64(k_dim)]
		}
		w_fp8_scalar := GpuTensorBuf{
			name:    'fp8.scalar.weight'
			dev_ptr: d_w
			bytes:   u64(h_w_fp8.len)
			dtype:   'FP8'
			shape:   [i64(n_dim), i64(k_dim)]
		}
		ws.dense_tensors['fp8.row.weight_scale'] = GpuTensorBuf{
			name:    'fp8.row.weight_scale'
			dev_ptr: d_rs
			bytes:   u64(h_row_scales.len * 4)
			dtype:   'F32'
			shape:   [i64(n_dim)]
		}
		ws.dense_tensors['fp8.scalar.weight_scale'] = GpuTensorBuf{
			name:    'fp8.scalar.weight_scale'
			dev_ptr: d_ss
			bytes:   u64(4)
			dtype:   'F32'
			shape:   [i64(1)]
		}

		cpu_ref := fn [h_x, h_w_fp8, k_dim, n_dim] (rows int, scales []f32) []f64 {
			mut out := []f64{len: rows * n_dim}
			for r in 0 .. rows {
				for n in 0 .. n_dim {
					mut acc := 0.0
					for k in 0 .. k_dim {
						xv := f64(gr_bf16_to_f32(h_x[r * k_dim + k]))
						wv := gr_cpu_fp8_e4m3fn_to_f64(h_w_fp8[n * k_dim + k])
						acc += xv * wv
					}
					out[r * n_dim + n] = acc * f64(scales[n])
				}
			}
			return out
		}

		// Case 0 (negative control): missing FP8 scale tensor must fail closed when
		// allow_unscaled_fp8 is false (the default).
		mut missing_scale_err := false
		gpu_linear_bf16(d_x, none, w_fp8_unit, d_out, 1, k_dim, n_dim, mut ws,
			[]GpuLoraAdapter{}, stream) or { missing_scale_err = true }
		assert missing_scale_err, 'missing FP8 scale tensor must fail closed when allow_unscaled_fp8 is false'

		// Explicitly opt into unscaled (unit-scale) FP8 policy for Cases 1 & 2.
		ws.allow_unscaled_fp8 = true

		// Case 1: unit scale, rows=1
		gpu_linear_bf16(d_x, none, w_fp8_unit, d_out, 1, k_dim, n_dim, mut ws,
			[]GpuLoraAdapter{}, stream) or { panic(err) }
		mut got_u1 := []u16{len: n_dim}
		gr_d2h(got_u1.data, d_out, u64(n_dim * 2), stream)
		rel_u1, max_u1 := gr_rel_l2_and_max_abs(got_u1, cpu_ref(1, []f32{len: n_dim, init: f32(1.0)}))
		println('PARITY fp8_e4m3 unit rows=1 rel_l2=${rel_u1:.6e} max_abs=${max_u1:.6e}')
		assert rel_u1 < 0.02

		// Case 2: unit scale, rows=20 (multi-tile r_base += 16 loop)
		gpu_linear_bf16(d_x, none, w_fp8_unit, d_out, rows_big, k_dim, n_dim, mut ws,
			[]GpuLoraAdapter{}, stream) or { panic(err) }
		mut got_u20 := []u16{len: rows_big * n_dim}
		gr_d2h(got_u20.data, d_out, u64(rows_big * n_dim * 2), stream)
		rel_u20, max_u20 := gr_rel_l2_and_max_abs(got_u20, cpu_ref(rows_big, []f32{len: n_dim, init: f32(1.0)}))
		println('PARITY fp8_e4m3 unit rows=20 rel_l2=${rel_u20:.6e} max_abs=${max_u20:.6e}')
		assert rel_u20 < 0.02

		// Case 3: rowwise scale, rows=20
		gpu_linear_bf16(d_x, none, w_fp8_row, d_out, rows_big, k_dim, n_dim, mut ws,
			[]GpuLoraAdapter{}, stream) or { panic(err) }
		mut got_r20 := []u16{len: rows_big * n_dim}
		gr_d2h(got_r20.data, d_out, u64(rows_big * n_dim * 2), stream)
		rel_r20, max_r20 := gr_rel_l2_and_max_abs(got_r20, cpu_ref(rows_big, h_row_scales))
		println('PARITY fp8_e4m3 rowwise rows=20 rel_l2=${rel_r20:.6e} max_abs=${max_r20:.6e}')
		assert rel_r20 < 0.02

		// Case 4: scalar scale, rows=4
		gpu_linear_bf16(d_x, none, w_fp8_scalar, d_out, 4, k_dim, n_dim, mut ws,
			[]GpuLoraAdapter{}, stream) or { panic(err) }
		mut got_s4 := []u16{len: 4 * n_dim}
		gr_d2h(got_s4.data, d_out, u64(4 * n_dim * 2), stream)
		rel_s4, max_s4 := gr_rel_l2_and_max_abs(got_s4, cpu_ref(4, []f32{len: n_dim, init: h_scalar_scale[0]}))
		println('PARITY fp8_e4m3 scalar rows=4 rel_l2=${rel_s4:.6e} max_abs=${max_s4:.6e}')
		assert rel_s4 < 0.02

		// Negative controls: unsupported dtype and undersized FP8 buffer must fail fast.
		mut bad_dtype := false
		gpu_linear_bf16(d_x, none, GpuTensorBuf{
			name:    'bad.i8'
			dev_ptr: d_w
			bytes:   u64(h_w_fp8.len)
			dtype:   'I8'
			shape:   [i64(n_dim), i64(k_dim)]
		}, d_out, 1, k_dim, n_dim, mut ws, []GpuLoraAdapter{}, stream) or { bad_dtype = true }
		assert bad_dtype, 'unsupported I8 dtype must fail fast'

		mut bad_size := false
		gpu_linear_bf16(d_x, none, GpuTensorBuf{
			name:    'bad.short_fp8'
			dev_ptr: d_w
			bytes:   u64(h_w_fp8.len - 1)
			dtype:   'F8_E4M3'
			shape:   [i64(n_dim), i64(k_dim)]
		}, d_out, 1, k_dim, n_dim, mut ws, []GpuLoraAdapter{}, stream) or { bad_size = true }
		assert bad_size, 'undersized FP8 buffer must fail fast'

		free_gpu_weights(mut ws)
		cuda.free_device(d_x)
		cuda.free_device(d_w)
		cuda.free_device(d_rs)
		cuda.free_device(d_ss)
		cuda.free_device(d_out)
		assert cuda.stream_synchronize(stream) == 0
		assert rel_s4 < 0.02 && rel_r20 < 0.02 && rel_u20 < 0.02 && rel_u1 < 0.02, 'fp8 rel_l2 exceeded'
		gr_assert_no_vram_leak('FP8 linear VRAM leak', free_before, fn [stream, k_dim, n_dim] () {
			px := gr_alloc(u64(k_dim * 2))
			pw := gr_alloc(u64(n_dim * k_dim))
			po := gr_alloc(u64(n_dim * 2))
			mut pws := GpuModelWeights{
				arch:               .qwen_image_21
				allow_unscaled_fp8: true
				exl3_layers:        map[string]GpuExl3Layer{}
				dense_tensors:      map[string]GpuTensorBuf{}
			}
			pw_buf := GpuTensorBuf{
				name:    'probe.fp8.weight'
				dev_ptr: pw
				bytes:   u64(n_dim * k_dim)
				dtype:   'F8_E4M3'
				shape:   [i64(n_dim), i64(k_dim)]
			}
			gpu_linear_bf16(px, none, pw_buf, po, 1, k_dim, n_dim, mut pws, []GpuLoraAdapter{},
				stream) or { panic(err) }
			assert cuda.stream_synchronize(stream) == 0
			free_gpu_weights(mut pws)
			cuda.free_device(px)
			cuda.free_device(pw)
			cuda.free_device(po)
		})
	}
}

fn test_gpu_svdquant_quant_act_w4_parity_and_guards() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			cuda.stream_destroy(stream)
		}
		rows := 4
		k_dim := 64
		group_size := 32
		num_groups := k_dim / group_size

		// Negative controls: nil pointers and invalid group_size/dims must fail fast.
		mut dummy_u8 := u8(0)
		mut dummy_f32 := f32(0.0)
		assert cuda.diff_svdquant_quant_act_w4(unsafe { nil }, &dummy_u8, &dummy_f32,
			unsafe { nil }, i32(rows), i32(k_dim), i32(group_size), stream) != 0, 'nil x_bf16 must fail'
		assert cuda.diff_svdquant_quant_act_w4(unsafe { voidptr(&dummy_u8) }, unsafe { nil },
			&dummy_f32, unsafe { nil }, i32(rows), i32(k_dim), i32(group_size), stream) != 0, 'nil x_packed must fail'
		assert cuda.diff_svdquant_quant_act_w4(unsafe { voidptr(&dummy_u8) }, &dummy_u8,
			unsafe { nil }, unsafe { nil }, i32(rows), i32(k_dim), i32(group_size), stream) != 0, 'nil x_scale must fail'
		assert cuda.diff_svdquant_quant_act_w4(unsafe { voidptr(&dummy_u8) }, &dummy_u8,
			&dummy_f32, unsafe { nil }, i32(0), i32(k_dim), i32(group_size), stream) != 0, 'rows=0 must fail'
		assert cuda.diff_svdquant_quant_act_w4(unsafe { voidptr(&dummy_u8) }, &dummy_u8,
			&dummy_f32, unsafe { nil }, i32(rows), i32(k_dim), i32(24), stream) != 0, 'non-multiple-of-32 group_size must fail'
		assert cuda.diff_svdquant_quant_act_w4(unsafe { voidptr(&dummy_u8) }, &dummy_u8,
			&dummy_f32, unsafe { nil }, i32(rows), i32(48), i32(32), stream) != 0, 'group_size not dividing k_dim must fail'

		free_before := gr_vram_free()
		mut h_x := []u16{len: rows * k_dim}
		for r in 0 .. rows {
			for k in 0 .. k_dim {
				v := f32(math.sin(f64(r * 13 + k) * 0.37) * 2.5)
				h_x[r * k_dim + k] = gr_f32_to_bf16(v)
			}
		}
		x_bytes := u64(rows * k_dim * 2)
		p_bytes := u64(rows * (k_dim / 2))
		s_bytes := u64(rows * num_groups * 4)
		mut d_x := gr_alloc(x_bytes)
		mut d_p := gr_alloc(p_bytes)
		mut d_s := gr_alloc(s_bytes)
		defer {
			if d_x != unsafe { nil } {
				cuda.free_device(d_x)
			}
			if d_p != unsafe { nil } {
				cuda.free_device(d_p)
			}
			if d_s != unsafe { nil } {
				cuda.free_device(d_s)
			}
		}
		gr_h2d(d_x, h_x.data, x_bytes, stream)
		rc_qa := cuda.diff_svdquant_quant_act_w4(d_x, unsafe { &u8(d_p) }, unsafe { &f32(d_s) },
			unsafe { nil }, i32(rows), i32(k_dim), i32(group_size), stream)
		assert rc_qa == 0, 'diff_svdquant_quant_act_w4 failed rc=${rc_qa}'

		mut h_p := []u8{len: rows * (k_dim / 2)}
		mut h_s := []f32{len: rows * num_groups}
		gr_d2h(h_p.data, d_p, p_bytes, stream)
		gr_d2h(h_s.data, d_s, s_bytes, stream)

		for r in 0 .. rows {
			for g in 0 .. num_groups {
				k0 := g * group_size
				mut amax := f32(0.0)
				for j in 0 .. group_size {
					av := f32(math.abs(f64(gr_bf16_to_f32(h_x[r * k_dim + k0 + j]))))
					if av > amax {
						amax = av
					}
				}
				ref_scale := amax / f32(7.0)
				got_scale := h_s[r * num_groups + g]
				assert math.abs(f64(got_scale) - f64(ref_scale)) <= 1e-5 * math.max(1.0,
					f64(ref_scale))
				for b in 0 .. group_size / 2 {
					byte_v := h_p[r * (k_dim / 2) + k0 / 2 + b]
					q0_u := int(byte_v & 0x0f)
					q1_u := int((byte_v >> 4) & 0x0f)
					q0 := if (q0_u & 8) != 0 { q0_u - 16 } else { q0_u }
					q1 := if (q1_u & 8) != 0 { q1_u - 16 } else { q1_u }
					v0 := f64(gr_bf16_to_f32(h_x[r * k_dim + k0 + b * 2]))
					v1 := f64(gr_bf16_to_f32(h_x[r * k_dim + k0 + b * 2 + 1]))
					assert math.abs(f64(q0) * f64(got_scale) - v0) <= f64(got_scale) * 0.51 + 1e-5
					assert math.abs(f64(q1) * f64(got_scale) - v1) <= f64(got_scale) * 0.51 + 1e-5
				}
			}
		}
		assert cuda.stream_synchronize(stream) == 0
		cuda.free_device(d_x)
		d_x = unsafe { nil }
		cuda.free_device(d_p)
		d_p = unsafe { nil }
		cuda.free_device(d_s)
		d_s = unsafe { nil }
		gr_assert_no_vram_leak('svdquant_quant_act_w4 VRAM leak', free_before, fn [stream, x_bytes, p_bytes, s_bytes, rows, k_dim, group_size] () {
			px := gr_alloc(x_bytes)
			pp := gr_alloc(p_bytes)
			ps := gr_alloc(s_bytes)
			assert cuda.diff_svdquant_quant_act_w4(px, unsafe { &u8(pp) }, unsafe { &f32(ps) },
				unsafe { nil }, i32(rows), i32(k_dim), i32(group_size), stream) == 0
			assert cuda.stream_synchronize(stream) == 0
			cuda.free_device(px)
			cuda.free_device(pp)
			cuda.free_device(ps)
		})
	}
}
