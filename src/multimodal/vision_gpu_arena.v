module multimodal

import cuda
import math

struct ArenaSlot {
mut:
	ptr voidptr
	cap u64
}

fn (mut s ArenaSlot) ensure(need u64, stream cuda.Stream, label string) !voidptr {
	if need == 0 {
		return error('VisionGpuArena.ensure(${label}): requested 0 bytes')
	}
	if s.ptr != unsafe { nil } && s.cap >= need {
		return s.ptr
	}
	if s.ptr != unsafe { nil } {
		if stream != unsafe { nil } {
			rc := cuda.stream_synchronize(stream)
			if rc != 0 {
				return error('VisionGpuArena.ensure(${label}): stream_synchronize before grow failed: rc=${rc}')
			}
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
	new_ptr := cuda.malloc_device(need)!
	s.ptr = new_ptr
	s.cap = need
	return new_ptr
}

fn (mut s ArenaSlot) free() {
	if s.ptr != unsafe { nil } {
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
	}
	s.cap = 0
}

// Persistent grow-only GPU scratch arena owned by VisionEncoder.
// All grow/reallocation paths synchronize the owning stream before freeing
// the previous buffer so in-flight kernels never observe a freed pointer.
pub struct VisionGpuArena {
mut:
	d_patches      ArenaSlot
	d_hidden       ArenaSlot
	d_norm         ArenaSlot
	d_qkv          ArenaSlot
	d_q            ArenaSlot
	d_k            ArenaSlot
	d_v            ArenaSlot
	d_attn_out     ArenaSlot
	d_proj_out     ArenaSlot
	d_mlp_gate     ArenaSlot
	d_mlp_up       ArenaSlot
	d_mlp_act      ArenaSlot
	d_mlp_mid      ArenaSlot
	d_work_x       ArenaSlot
	d_inv_freq     ArenaSlot
	d_merger_out   ArenaSlot
	d_merger_f16   ArenaSlot
	d_patches_bf16 ArenaSlot
	ws_w_buf       ArenaSlot
	ws_aux1        ArenaSlot
	ws_aux2        ArenaSlot
	ws             VisionWeightScratch
}

fn (mut a VisionGpuArena) ensure_patches(need u64, stream cuda.Stream) !voidptr {
	return a.d_patches.ensure(need, stream, 'd_patches')
}

fn (mut a VisionGpuArena) ensure_ws(max_w_bytes u64, max_vec_bytes u64, stream cuda.Stream) ! {
	a.ws.w_buf = a.ws_w_buf.ensure(max_w_bytes, stream, 'ws.w_buf')!
	a.ws.w_cap = a.ws_w_buf.cap
	a.ws.aux1 = a.ws_aux1.ensure(max_vec_bytes, stream, 'ws.aux1')!
	a.ws.aux1_cap = a.ws_aux1.cap
	a.ws.aux2 = a.ws_aux2.ensure(max_vec_bytes, stream, 'ws.aux2')!
	a.ws.aux2_cap = a.ws_aux2.cap
}

fn (mut a VisionGpuArena) free_all(stream cuda.Stream) {
	if !cuda.is_cuda_enabled() {
		return
	}
	if stream != unsafe { nil } {
		rc := cuda.stream_synchronize(stream)
		if rc != 0 {
			eprintln('[vision] WARN: stream_synchronize before arena free failed: rc=${rc}')
		}
	}
	a.d_patches.free()
	a.d_hidden.free()
	a.d_norm.free()
	a.d_qkv.free()
	a.d_q.free()
	a.d_k.free()
	a.d_v.free()
	a.d_attn_out.free()
	a.d_proj_out.free()
	a.d_mlp_gate.free()
	a.d_mlp_up.free()
	a.d_mlp_act.free()
	a.d_mlp_mid.free()
	a.d_work_x.free()
	a.d_inv_freq.free()
	a.d_merger_out.free()
	a.d_merger_f16.free()
	a.d_patches_bf16.free()
	a.ws_w_buf.free()
	a.ws_aux1.free()
	a.ws_aux2.free()
	// Clear mirrored pointers before freeing any extra dynamically-grown ws buffers (w_recon, pad_x, pad_y).
	a.ws.w_buf = unsafe { nil }
	a.ws.w_cap = 0
	a.ws.aux1 = unsafe { nil }
	a.ws.aux1_cap = 0
	a.ws.aux2 = unsafe { nil }
	a.ws.aux2_cap = 0
	a.ws.free_all()
}

fn validate_vision_inv_std(image_std [3]f32) ![3]f32 {
	mut inv := [3]f32{}
	for c := 0; c < 3; c++ {
		s := image_std[c]
		sf := f64(s)
		if s == 0.0 || math.is_nan(sf) || math.is_inf(sf, 0) {
			return error('invalid vision image_std[${c}]=${s} (must be finite and non-zero)')
		}
		inv_v := f32(1.0) / s
		if math.is_nan(f64(inv_v)) || math.is_inf(f64(inv_v), 0) {
			return error('invalid vision image_std[${c}]=${s} (inverse overflows)')
		}
		inv[c] = inv_v
	}
	return inv
}

fn validate_vision_geometry(vcfg VisionModelConfig, grid_t int, grid_h int, grid_w int) ! {
	if vcfg.patch_size <= 0 {
		return error('invalid vision patch_size: ${vcfg.patch_size}')
	}
	if vcfg.spatial_merge_size <= 0 {
		return error('invalid vision spatial_merge_size: ${vcfg.spatial_merge_size}')
	}
	if vcfg.num_heads <= 0 {
		return error('invalid vision num_heads: ${vcfg.num_heads}')
	}
	if vcfg.head_dim <= 0 || (vcfg.head_dim % 2) != 0 {
		return error('invalid vision head_dim: ${vcfg.head_dim} (must be >0 and even)')
	}
	if vcfg.hidden_size <= 0 {
		return error('invalid vision hidden_size: ${vcfg.hidden_size}')
	}
	if vcfg.hidden_size != vcfg.num_heads * vcfg.head_dim {
		return error('invalid vision geometry: hidden_size=${vcfg.hidden_size} != num_heads(${vcfg.num_heads}) * head_dim(${vcfg.head_dim})')
	}
	if vcfg.intermediate_size <= 0 {
		return error('invalid vision intermediate_size: ${vcfg.intermediate_size}')
	}
	if vcfg.out_hidden_size <= 0 {
		return error('invalid vision out_hidden_size: ${vcfg.out_hidden_size}')
	}
	if vcfg.depth <= 0 {
		return error('invalid vision depth: ${vcfg.depth}')
	}
	if grid_t <= 0 || grid_h <= 0 || grid_w <= 0 {
		return error('invalid vision grid: ${grid_t}x${grid_h}x${grid_w}')
	}
	merge := vcfg.spatial_merge_size
	if grid_h % merge != 0 || grid_w % merge != 0 {
		return error('invalid vision grid ${grid_h}x${grid_w} for spatial_merge_size=${merge}')
	}
	seq_len := u64(grid_t) * u64(grid_h) * u64(grid_w)
	merge_sq := u64(merge) * u64(merge)
	if seq_len == 0 || seq_len % merge_sq != 0 {
		return error('invalid vision seq_len=${seq_len} for spatial_merge_size=${merge} (must be >0 and divisible by ${merge_sq})')
	}
}
