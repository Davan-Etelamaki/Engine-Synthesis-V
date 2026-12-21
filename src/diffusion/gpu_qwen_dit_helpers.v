// Domain helper kernels and utilities for GPU Qwen-Image DiT execution:
//   - device conditioning FNV-1a 64-bit hash (cached once per prompt/upload)
//   - GPU BF16 arbitrary-patch_size patchify & unpatchify (graph-capturable)
//   - fused gated-residual + LayerNorm/AdaLN modulation
//   - pinned-host async sinusoidal timestep embedding writer (zero stream sync)
//   - vectorized device uint16 constant fill
//   - single- and multi-batch SDPA dispatch (FA3 BF16/FP8, SageAttention2, FA2)
module diffusion

import cuda
import time

fn qwen_dit_next_cache_gen(cond_ptr voidptr, cond_hash u64, cond_len int, lora_epoch u64) u64 {
	t := u64(time.sys_mono_now())
	mix := t ^ (cond_hash * u64(0x9E3779B97F4A7C15)) ^ (u64(cond_ptr) * u64(0xBF58476D1CE4E5B9)) ^ (lora_epoch * u64(0x94D049BB133111EB)) ^ (u64(cond_len) << 32)
	return if mix == 0 { u64(1) } else { mix }
}

// qwen_dit_hash_bf16_device computes a deterministic FNV-1a 64-bit hash over
// device-resident BF16 prompt conditioning bytes so equal-length prompts never collide.
// Call once when conditioning is uploaded/produced; cache the 64-bit hash on the caller side.
pub fn qwen_dit_hash_bf16_device(ptr voidptr, bytes u64, stream cuda.Stream) !u64 {
	if ptr == unsafe { nil } || bytes == 0 {
		return error('gpu_qwen_dit: cannot hash nil or empty BF16 buffer')
	}
	mut host := []u8{len: int(bytes)}
	if cuda.stream_synchronize(stream) != 0 {
		return error('gpu_qwen_dit: stream sync failed before hashing conditioning')
	}
	if cuda.memcpy_sync(unsafe { voidptr(host.data) }, ptr, bytes, cuda.cuda_memcpy_device_to_host) != 0 {
		return error('gpu_qwen_dit: D2H copy failed while hashing conditioning')
	}
	mut h := u64(14695981039346656037)
	for b in host {
		h ^= u64(b)
		h *= u64(1099511628211)
	}
	return h
}

fn qwen_dit_sdpa_dispatch(q voidptr, k voidptr, v voidptr, out voidptr, q_len int, kv_len int, num_heads int, head_dim int, causal_prefix_len int, sm_scale f32, backend AttentionBackend, use_hadamard bool, stream cuda.Stream) ! {
	is_causal_exact := causal_prefix_len == q_len && q_len == kv_len
	is_bidir := causal_prefix_len == 0 || (kv_len > q_len && causal_prefix_len == kv_len - q_len)
	can_fast_attn := (head_dim == 64 || head_dim == 128) && (is_causal_exact || is_bidir)
	if can_fast_attn {
		ic := if is_causal_exact { i32(1) } else { i32(0) }
		match backend {
			.fa3_bf16 {
				qwen_dit_checked_ok(cuda.diff_fa3_bf16(out, q, k, v, 1, i32(q_len), i32(kv_len),
					i32(num_heads), i32(num_heads), i32(head_dim), sm_scale, ic, 0, stream),
					'fa3_bf16')!
				return
			}
			.fa3_fp8 {
				uh := if use_hadamard { i32(1) } else { i32(0) }
				qwen_dit_checked_ok(cuda.diff_fa3_fp8(out, q, k, v, 1, i32(q_len), i32(kv_len),
					i32(num_heads), i32(num_heads), i32(head_dim), sm_scale, ic, uh, 0, stream),
					'fa3_fp8')!
				return
			}
			.sage2 {
				qwen_dit_checked_ok(cuda.diff_sage_attn2_bf16(out, q, k, v, 1, i32(q_len),
					i32(kv_len), i32(num_heads), i32(num_heads), i32(head_dim), sm_scale, ic,
					0, stream), 'sage2')!
				return
			}
			.fa2 {}
		}
	}
	causal_mmdit_sdpa_bf16(q, k, v, out, q_len, kv_len, num_heads, head_dim, causal_prefix_len,
		sm_scale, stream)!
}

// qwen_dit_sdpa_dispatch_batched executes bsz=2 attention in a single batched
// kernel launch for FA3 BF16/FP8 and SageAttention2 when K/V are contiguous
// [2, kv_len, num_heads, head_dim], falling back cleanly to 2x bsz=1 for FA2.
fn qwen_dit_sdpa_dispatch_batched(q voidptr, k_b2 voidptr, v_b2 voidptr, out voidptr, batch int, q_len int, kv_len int, num_heads int, head_dim int, causal_prefix_len int, sm_scale f32, backend AttentionBackend, use_hadamard bool, q_batch_bytes u64, kv_batch_bytes u64, stream cuda.Stream) ! {
	is_causal_exact := causal_prefix_len == q_len && q_len == kv_len
	is_bidir := causal_prefix_len == 0 || (kv_len > q_len && causal_prefix_len == kv_len - q_len)
	can_fast_attn := (head_dim == 64 || head_dim == 128) && (is_causal_exact || is_bidir)
	if can_fast_attn && batch > 1 {
		ic := if is_causal_exact { i32(1) } else { i32(0) }
		match backend {
			.fa3_bf16 {
				qwen_dit_checked_ok(cuda.diff_fa3_bf16(out, q, k_b2, v_b2, i32(batch), i32(q_len),
					i32(kv_len), i32(num_heads), i32(num_heads), i32(head_dim), sm_scale, ic, 0,
					stream), 'fa3_bf16_b${batch}')!
				return
			}
			.fa3_fp8 {
				uh := if use_hadamard { i32(1) } else { i32(0) }
				qwen_dit_checked_ok(cuda.diff_fa3_fp8(out, q, k_b2, v_b2, i32(batch), i32(q_len),
					i32(kv_len), i32(num_heads), i32(num_heads), i32(head_dim), sm_scale, ic, uh,
					0, stream), 'fa3_fp8_b${batch}')!
				return
			}
			.sage2 {
				qwen_dit_checked_ok(cuda.diff_sage_attn2_bf16(out, q, k_b2, v_b2, i32(batch),
					i32(q_len), i32(kv_len), i32(num_heads), i32(num_heads), i32(head_dim),
					sm_scale, ic, 0, stream), 'sage2_b${batch}')!
				return
			}
			.fa2 {}
		}
	}
	for b := 0; b < batch; b++ {
		q_off := u64(b) * q_batch_bytes
		kv_off := u64(b) * kv_batch_bytes
		qwen_dit_sdpa_dispatch(gpu_ptr_add(q, q_off), gpu_ptr_add(k_b2, kv_off),
			gpu_ptr_add(v_b2, kv_off), gpu_ptr_add(out, q_off), q_len, kv_len, num_heads,
			head_dim, causal_prefix_len, sm_scale, backend, use_hadamard, stream)!
	}
}

fn qwen_dit_fill_const_u16(d_dst voidptr, val u16, count int, stream cuda.Stream) ! {
	if d_dst == unsafe { nil } || count <= 0 {
		return error('gpu_qwen_dit: invalid const fill ptr or count ${count}')
	}
	qwen_dit_checked_ok(cuda.diff_fill_u16(unsafe { &u16(d_dst) }, val, i64(count), stream),
		'fill_u16')!
}

// qwen_dit_patchify_device converts NCHW BF16 [1, c, h, w] on device to
// row-major token patches [ph * pw, c * p * p] via a single CUDA Graph-capturable
// kernel for any patch_size >= 1.
fn qwen_dit_patchify_device(d_latent_bf16 voidptr, d_tokens_bf16 voidptr, c int, h int, w int, patch_size int, stream cuda.Stream) !(int, int) {
	if c <= 0 || h <= 0 || w <= 0 || patch_size <= 0 {
		return error('gpu_qwen_dit: patchify dims must be positive')
	}
	if h % patch_size != 0 || w % patch_size != 0 {
		return error('gpu_qwen_dit: latent ${w}x${h} not divisible by patch_size=${patch_size}')
	}
	qwen_dit_checked_ok(cuda.diff_patchify_bf16(d_latent_bf16, d_tokens_bf16, 1, i32(c), i32(h),
		i32(w), i32(patch_size), stream), 'patchify_bf16')!
	return w / patch_size, h / patch_size
}

// qwen_dit_unpatchify_device converts token patches [ph * pw, c * p * p] on
// device back to NCHW BF16 [1, c, ph * p, pw * p] via a single CUDA Graph-capturable
// kernel for any patch_size >= 1.
fn qwen_dit_unpatchify_device(d_tokens_bf16 voidptr, d_latent_bf16 voidptr, c int, pw int, ph int, patch_size int, stream cuda.Stream) ! {
	if c <= 0 || pw <= 0 || ph <= 0 || patch_size <= 0 {
		return error('gpu_qwen_dit: unpatchify dims must be positive')
	}
	h := ph * patch_size
	w := pw * patch_size
	qwen_dit_checked_ok(cuda.diff_unpatchify_bf16(d_tokens_bf16, d_latent_bf16, 1, i32(c), i32(h),
		i32(w), i32(patch_size), stream), 'unpatchify_bf16')!
}

// qwen_dit_ln_scale_bf16 computes out = (1 + scale) * LayerNorm(x, eps) matching
// QwenImage21TransformerBlock._modulate and QwenImage21AdaLayerNormContinuous.
fn qwen_dit_ln_scale_bf16(d_x voidptr, d_scale voidptr, d_tmp voidptr, d_out voidptr, rows int, dim int, eps f32, stream cuda.Stream) ! {
	qwen_dit_checked_ok(cuda.diff_layernorm_bf16(d_x, unsafe { nil }, unsafe { nil }, d_tmp,
		rows, dim, eps, stream), 'ln_scale.layernorm')!
	qwen_dit_checked_ok(cuda.diff_gated_residual_bf16(d_tmp, d_tmp, d_scale, d_out, rows, dim,
		stream), 'ln_scale.scale')!
}

// qwen_dit_gated_res_ln_scale_bf16 fuses res_out = residual + gate*x and
// norm_out = (1 + scale) * LayerNorm(res_out, eps) into a single kernel launch
// when rows <= 65535 (falling back cleanly to two ops above grid limit).
fn qwen_dit_gated_res_ln_scale_bf16(residual voidptr, x voidptr, gate voidptr, scale voidptr, res_out voidptr, norm_out voidptr, d_tmp voidptr, rows int, dim int, eps f32, stream cuda.Stream) ! {
	if rows <= 65535 {
		qwen_dit_checked_ok(cuda.diff_gated_res_adaln_bf16(residual, x, gate, unsafe { nil },
			scale, res_out, norm_out, i32(rows), i32(dim), eps, stream), 'gated_res_adaln')!
		return
	}
	gated_residual_bf16(residual, x, gate, res_out, rows, dim, stream)!
	qwen_dit_ln_scale_bf16(res_out, scale, d_tmp, norm_out, rows, dim, eps, stream)!
}

// qwen_dit_tanh_gates_bf16 computes [tanh(gate1), tanh(gate2)] from
// d_mods = [scale1, gate1, scale2, gate2] using exact FP32 tanhf -> BF16
// (zero FP16 dead-zone, zero __restrict__ self-aliasing, CUDA Graph safe).
fn qwen_dit_tanh_gates_bf16(d_mods voidptr, d_gates_tanh voidptr, h int, stream cuda.Stream) ! {
	gate1_src := gpu_ptr_add(d_mods, u64(h * 2))
	gate2_src := gpu_ptr_add(d_mods, u64(3 * h * 2))
	gate2_dst := gpu_ptr_add(d_gates_tanh, u64(h * 2))
	qwen_dit_checked_ok(cuda.diff_tanh_bf16(gate1_src, d_gates_tanh, i64(h), stream),
		'tanh_gates.gate1')!
	qwen_dit_checked_ok(cuda.diff_tanh_bf16(gate2_src, gate2_dst, i64(h), stream),
		'tanh_gates.gate2')!
}

// qwen_dit_rms_modulate_bf16 computes out = (1 + scale) * rmsnorm(x, eps) + shift
// for Qwen-Image v1 compatibility.
fn qwen_dit_rms_modulate_bf16(d_x voidptr, d_shift voidptr, d_scale voidptr, d_tmp voidptr, d_out voidptr, rows int, dim int, eps f32, stream cuda.Stream) ! {
	qwen_dit_checked_ok(cuda.diff_rmsnorm_bf16(d_x, unsafe { nil }, unsafe { nil }, unsafe { nil },
		d_tmp, rows, dim, eps, 0, stream), 'rms_mod.rmsnorm')!
	qwen_dit_checked_ok(cuda.diff_gated_residual_bf16(d_tmp, d_tmp, d_scale, d_out, rows, dim,
		stream), 'rms_mod.scale')!
	qwen_dit_checked_ok(cuda.diff_add_bias_bf16(d_out, d_shift, d_out, rows, dim, 1, 1.0, stream),
		'rms_mod.shift')!
}

// qwen_dit_write_sinu writes sigma * 1000.0 into d_t_val via a stream-ordered
// scalar kernel launch (zero host DMA race or pinned-buffer clobber across
// queued CUDA graph replays) followed by the device sinusoidal embedding kernel.
fn qwen_dit_write_sinu(arch DiffusionArch, sigma f32, d_t_val voidptr, h_t_pinned voidptr, d_sinu voidptr, sinu_dim int, stream cuda.Stream) ! {
	if sinu_dim <= 0 || sinu_dim % 2 != 0 {
		return error('gpu_qwen_dit: invalid timestep sinusoidal dim ${sinu_dim}')
	}
	if d_t_val == unsafe { nil } || d_sinu == unsafe { nil } {
		return error('gpu_qwen_dit: qwen_dit_write_sinu requires non-nil d_t_val and d_sinu')
	}
	t_val := f32(sigma * f32(1000.0))
	_ = h_t_pinned
	qwen_dit_checked_ok(cuda.diff_broadcast_f32(unsafe { &f32(d_t_val) }, t_val, 1, stream),
		'sinu.t_broadcast_f32')!
	denom_minus_one := if arch == .qwen_image_v1 { i32(1) } else { i32(0) }
	qwen_dit_checked_ok(cuda.diff_sinusoidal_embed_ex_bf16(unsafe { &f32(d_t_val) }, d_sinu, 1,
		i32(sinu_dim), f32(10000.0), 1, denom_minus_one, stream), 'sinusoidal_embed_ex')!
}
