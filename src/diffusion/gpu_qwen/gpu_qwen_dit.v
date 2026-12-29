module gpu_qwen

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

// GpuQwenPrefixKvCache owns device-resident BF16 causal text-prefix K/V
// projections, pre-populated [prefix ; img] KV buffers, cached 3D image RoPE
// position IDs, and persistent BF16 scratch reused across denoising steps for
// a single prompt request and LoRA epoch. Always release with free().
pub struct GpuQwenPrefixKvCache {
pub mut:
	valid           bool
	cond_ptr        voidptr
	cond_hash       u64
	gen_id          u64
	cond_len        int
	num_layers      int
	hidden_size     int
	lora_epoch      u64
	attn_backend    core.AttentionBackend = .fa3_bf16
	use_hadamard    bool
	pag_perturb_blk int = -1
	k_prefix        []voidptr
	v_prefix        []voidptr
	kv_all_arena    gpu_weights.GpuBufScope
	d_k_all         voidptr
	d_v_all         voidptr
	kv_b2_arena     gpu_weights.GpuBufScope
	d_k_b2_all      voidptr
	d_v_b2_all      voidptr
	b2_uncond_gen   u64
	b2_lat_h        int
	b2_lat_w        int
	b2_patch_size   int
	kv_lat_h        int
	kv_lat_w        int
	kv_patch_size   int
	d_img_pos       voidptr
	d_img_pos_b2    voidptr
	pos_prefix_len  int
	pos_lat_h       int
	pos_lat_w       int
	pos_patch_size  int
	pos_b2_lat_h    int
	pos_b2_lat_w    int
	pos_b2_patch    int
	d_txt_embed     voidptr
	stream          cuda.Stream
	fun_scope       gpu_weights.GpuBufScope
	fun_tc          QwenDitTensorCache
	d_fun_joint_pos voidptr
	fun_pos_cond    int
	fun_pos_lat_h   int
	fun_pos_lat_w   int
	fun_pos_patch   int
	scratch         QwenDitScratch
	tc              QwenDitTensorCache
}

// QwenDitScratch owns reusable BF16 step buffers backed by one GpuBufScope arena
// so denoising steps reuse the exact same VRAM with zero driver alloc/free overhead.
struct QwenDitScratch {
mut:
	arena         gpu_weights.GpuBufScope
	bsz           int
	in_lat        i64
	out_lat       i64
	in_patch      i64
	out_patch     i64
	img_tok       i64
	mlp           i64
	hidden        int
	sinu_dim      int
	blk_mod_cap   int
	d_lat_bf16    voidptr
	d_in_patches  voidptr
	d_out_patches voidptr
	d_out_lat     voidptr
	d_x           voidptr
	d_x_next      voidptr
	d_norm_tmp    voidptr
	d_norm        voidptr
	d_q           voidptr
	d_k_pair      voidptr
	d_v_pair      voidptr
	d_attn        voidptr
	d_proj        voidptr
	d_g           voidptr
	d_p           voidptr
	d_act         voidptr
	d_t_val       voidptr
	h_t_pinned    voidptr
	d_sinu        voidptr
	d_t1          voidptr
	d_t_emb       voidptr
	d_t_silu      voidptr
	d_out_scale   voidptr
	d_mods        voidptr
	d_gates_tanh  voidptr
	d_blk_mods    voidptr
}

pub fn (mut s QwenDitScratch) free() {
	if s.h_t_pinned != unsafe { nil } {
		cuda.free_host_pinned(s.h_t_pinned)
		s.h_t_pinned = unsafe { nil }
	}
	s.arena.free_all()
	s = QwenDitScratch{}
}

fn qwen_dit_arena_bf16(mut arena gpu_weights.GpuBufScope, elems i64) !voidptr {
	if elems <= 0 {
		return error('gpu_qwen_dit: invalid BF16 allocation element count ${elems}')
	}
	bytes := core.checked_mul_u64(u64(elems), u64(2))!
	return arena.alloc(bytes)
}

fn qwen_dit_scratch_bf16_aligned(elems i64) !u64 {
	if elems <= 0 {
		return error('gpu_qwen_dit: invalid BF16 allocation element count ${elems}')
	}
	bytes := core.checked_mul_u64(u64(elems), u64(2))!
	return gpu_weights.gpu_arena_align_up(bytes, gpu_weights.gpu_buf_arena_align)!
}

pub fn qwen_dit_scratch_total_bytes(bsz int, in_lat i64, out_lat i64, in_patch i64, out_patch i64, img_tok i64, mlp i64, hidden int, sinu_dim int, blk_mod_cap int) !u64 {
	img_tok_copies := if bsz == 2 { u64(9) } else { u64(7) }
	mut total := qwen_dit_scratch_bf16_aligned(in_lat)!
	total = core.checked_add_u64(total, qwen_dit_scratch_bf16_aligned(in_patch)!)!
	total = core.checked_add_u64(total, qwen_dit_scratch_bf16_aligned(out_patch)!)!
	total = core.checked_add_u64(total, qwen_dit_scratch_bf16_aligned(out_lat)!)!
	total = core.checked_add_u64(total, core.checked_mul_u64(qwen_dit_scratch_bf16_aligned(img_tok)!,
		img_tok_copies)!)!
	total = core.checked_add_u64(total, core.checked_mul_u64(qwen_dit_scratch_bf16_aligned(mlp)!, u64(3))!)!
	total = core.checked_add_u64(total, gpu_weights.gpu_arena_align_up(u64(sizeof(f32)), gpu_weights.gpu_buf_arena_align)!)!
	total = core.checked_add_u64(total, qwen_dit_scratch_bf16_aligned(i64(sinu_dim))!)!
	total = core.checked_add_u64(total, core.checked_mul_u64(qwen_dit_scratch_bf16_aligned(i64(hidden))!,
		u64(4))!)!
	total = core.checked_add_u64(total, qwen_dit_scratch_bf16_aligned(i64(4) * i64(hidden))!)!
	total = core.checked_add_u64(total, qwen_dit_scratch_bf16_aligned(i64(2) * i64(hidden))!)!
	total = core.checked_add_u64(total, qwen_dit_scratch_bf16_aligned(i64(blk_mod_cap))!)!
	return total
}

fn (mut s QwenDitScratch) ensure(bsz int, in_lat i64, out_lat i64, in_patch i64, out_patch i64, img_tok i64, mlp i64, hidden int, sinu_dim int, blk_mod_cap int, stream cuda.Stream) ! {
	if s.d_lat_bf16 != unsafe { nil } && s.bsz == bsz && s.in_lat == in_lat && s.out_lat == out_lat
		&& s.in_patch == in_patch && s.out_patch == out_patch && s.img_tok == img_tok
		&& s.mlp == mlp && s.hidden == hidden && s.sinu_dim == sinu_dim
		&& s.blk_mod_cap == blk_mod_cap {
		return
	}
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, 'qwen_dit_scratch_realloc')
	}
	s.free()
	mut ok := false
	defer {
		if !ok {
			s.free()
		}
	}
	total_scratch := qwen_dit_scratch_total_bytes(bsz, in_lat, out_lat, in_patch, out_patch,
		img_tok, mlp, hidden, sinu_dim, blk_mod_cap)!
	s.arena.reserve(total_scratch, stream)!
	s.d_lat_bf16 = qwen_dit_arena_bf16(mut s.arena, in_lat)!
	s.d_in_patches = qwen_dit_arena_bf16(mut s.arena, in_patch)!
	s.d_out_patches = qwen_dit_arena_bf16(mut s.arena, out_patch)!
	s.d_out_lat = qwen_dit_arena_bf16(mut s.arena, out_lat)!
	s.d_x = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	s.d_x_next = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	s.d_norm_tmp = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	s.d_norm = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	s.d_q = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	if bsz == 2 {
		s.d_k_pair = qwen_dit_arena_bf16(mut s.arena, img_tok)!
		s.d_v_pair = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	}
	s.d_attn = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	s.d_proj = qwen_dit_arena_bf16(mut s.arena, img_tok)!
	s.d_g = qwen_dit_arena_bf16(mut s.arena, mlp)!
	s.d_p = qwen_dit_arena_bf16(mut s.arena, mlp)!
	s.d_act = qwen_dit_arena_bf16(mut s.arena, mlp)!
	s.d_t_val = s.arena.alloc(u64(sizeof(f32)))!
	s.d_sinu = qwen_dit_arena_bf16(mut s.arena, i64(sinu_dim))!
	s.d_t1 = qwen_dit_arena_bf16(mut s.arena, i64(hidden))!
	s.d_t_emb = qwen_dit_arena_bf16(mut s.arena, i64(hidden))!
	s.d_t_silu = qwen_dit_arena_bf16(mut s.arena, i64(hidden))!
	s.d_out_scale = qwen_dit_arena_bf16(mut s.arena, i64(hidden))!
	s.d_mods = qwen_dit_arena_bf16(mut s.arena, i64(4 * hidden))!
	s.d_gates_tanh = qwen_dit_arena_bf16(mut s.arena, i64(2 * hidden))!
	s.d_blk_mods = qwen_dit_arena_bf16(mut s.arena, i64(blk_mod_cap))!
	s.bsz = bsz
	s.in_lat = in_lat
	s.out_lat = out_lat
	s.in_patch = in_patch
	s.out_patch = out_patch
	s.img_tok = img_tok
	s.mlp = mlp
	s.hidden = hidden
	s.sinu_dim = sinu_dim
	s.blk_mod_cap = blk_mod_cap
	ok = true
}

// free releases every device-resident prefix K/V buffer, pre-populated KV slab,
// cached RoPE position buffer, scratch arena, and BF16 cast cache owned by c.
// Safe to call repeatedly (idempotent).
pub fn (mut c GpuQwenPrefixKvCache) free() {
	if c.stream != unsafe { nil } {
		core.sync_stream_log(c.stream, 'GpuQwenPrefixKvCache.free')
	}
	for ptr in c.k_prefix {
		if ptr != unsafe { nil } {
			cuda.free_device(ptr)
		}
	}
	for ptr in c.v_prefix {
		if ptr != unsafe { nil } {
			cuda.free_device(ptr)
		}
	}
	c.k_prefix.clear()
	c.v_prefix.clear()
	c.kv_all_arena.free_all()
	c.d_k_all = unsafe { nil }
	c.d_v_all = unsafe { nil }
	c.kv_b2_arena.free_all()
	c.d_k_b2_all = unsafe { nil }
	c.d_v_b2_all = unsafe { nil }
	c.b2_uncond_gen = 0
	c.b2_lat_h = 0
	c.b2_lat_w = 0
	c.b2_patch_size = 0
	c.kv_lat_h = 0
	c.kv_lat_w = 0
	c.kv_patch_size = 0
	if c.d_img_pos != unsafe { nil } {
		cuda.free_device(c.d_img_pos)
		c.d_img_pos = unsafe { nil }
	}
	if c.d_img_pos_b2 != unsafe { nil } {
		cuda.free_device(c.d_img_pos_b2)
		c.d_img_pos_b2 = unsafe { nil }
	}
	c.pos_prefix_len = 0
	c.pos_lat_h = 0
	c.pos_lat_w = 0
	c.pos_patch_size = 0
	c.pos_b2_lat_h = 0
	c.pos_b2_lat_w = 0
	c.pos_b2_patch = 0
	if c.d_txt_embed != unsafe { nil } {
		cuda.free_device(c.d_txt_embed)
		c.d_txt_embed = unsafe { nil }
	}
	if c.d_fun_joint_pos != unsafe { nil } {
		cuda.free_device(c.d_fun_joint_pos)
		c.d_fun_joint_pos = unsafe { nil }
	}
	c.fun_pos_cond = 0
	c.fun_pos_lat_h = 0
	c.fun_pos_lat_w = 0
	c.fun_pos_patch = 0
	c.fun_tc.free()
	c.fun_scope.free_all()
	c.scratch.free()
	c.tc.free()
	c.stream = unsafe { nil }
	c.valid = false
	c.cond_ptr = unsafe { nil }
	c.cond_hash = 0
	c.gen_id = 0
	c.cond_len = 0
	c.num_layers = 0
	c.hidden_size = 0
	c.lora_epoch = 0
}

// GpuQwenDitControlInput holds optional device-resident BF16 per-block
// ControlNet residuals ([img_len, hidden_size]) and scalar weights, or
// Qwen-Image 2.1 Fun-ControlNet-Union VACE inputs (fun_ctrl_weights + 129-ch latents).
// Entries that are nil or have weight == 0.0 are skipped identically.
pub struct GpuQwenDitControlInput {
pub:
	block_residuals  []voidptr
	block_weights    []f32
	fun_ctrl_weights &gpu_weights.GpuModelWeights = unsafe { nil }
	fun_control_129  voidptr
}

struct QwenDitTensorCache {
mut:
	owned_ptrs []voidptr
	resolved   map[string]voidptr
}

fn (mut tc QwenDitTensorCache) free() {
	for ptr in tc.owned_ptrs {
		if ptr != unsafe { nil } {
			cuda.free_device(ptr)
		}
	}
	tc.owned_ptrs.clear()
	tc.resolved.clear()
}

pub fn qwen_dit_checked_ok(rc int, label string) ! {
	if rc != 0 {
		return error('gpu_qwen_dit: ${label} failed rc=${rc}')
	}
}

pub fn qwen_dit_alloc_bf16(elems i64) !voidptr {
	if elems <= 0 {
		return error('gpu_qwen_dit: invalid BF16 allocation element count ${elems}')
	}
	bytes := core.checked_mul_u64(u64(elems), u64(2))!
	return cuda.malloc_device(bytes)
}

fn qwen_dit_tensor_to_bf16(mut tc QwenDitTensorCache, buf &gpu_weights.GpuTensorBuf, stream cuda.Stream) !voidptr {
	if ptr := tc.resolved[buf.name] {
		return ptr
	}
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_qwen_dit: tensor ${buf.name} has nil device pointer')
	}
	dtype_up := buf.dtype.trim_space().to_upper()
	if dtype_up == 'BF16' || dtype_up == 'BFLOAT16' {
		tc.resolved[buf.name] = buf.dev_ptr
		return buf.dev_ptr
	}
	elem_bytes := gpu_weights.gpu_dtype_byte_size(dtype_up)!
	if elem_bytes == 0 || buf.bytes % elem_bytes != 0 {
		return error('gpu_qwen_dit: invalid byte size ${buf.bytes} for tensor ${buf.name} (${buf.dtype})')
	}
	elems := i64(buf.bytes / elem_bytes)
	d_bf16 := qwen_dit_alloc_bf16(elems)!
	if dtype_up == 'F16' || dtype_up == 'FP16' || dtype_up == 'FLOAT16' {
		gpu_weights.cast_bf16_f16(buf.dev_ptr, d_bf16, elems, 1, stream) or {
			cuda.free_device(d_bf16)
			return err
		}
	} else if dtype_up == 'F32' || dtype_up == 'FP32' || dtype_up == 'FLOAT32' {
		rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_bf16, elems, 1, stream)
		if rc != 0 {
			cuda.free_device(d_bf16)
			return error('gpu_qwen_dit: F32->BF16 cast failed for ${buf.name}: rc=${rc}')
		}
	} else {
		cuda.free_device(d_bf16)
		return error('gpu_qwen_dit: unsupported dense dtype ${buf.dtype} for ${buf.name}')
	}
	tc.owned_ptrs << d_bf16
	tc.resolved[buf.name] = d_bf16
	return d_bf16
}

fn (mut tc QwenDitTensorCache) get_bf16(w &gpu_weights.GpuModelWeights, exact_keys []string, stream cuda.Stream) !voidptr {
	for k in exact_keys {
		if buf := w.dense_tensors[k] {
			return qwen_dit_tensor_to_bf16(mut tc, &buf, stream)
		}
	}
	return error('gpu_qwen_dit: missing required dense tensor (checked exact keys: ${exact_keys.join(', ')})')
}

fn (mut tc QwenDitTensorCache) get_bf16_opt(w &gpu_weights.GpuModelWeights, exact_keys []string, stream cuda.Stream) !voidptr {
	for k in exact_keys {
		if buf := w.dense_tensors[k] {
			return qwen_dit_tensor_to_bf16(mut tc, &buf, stream)
		}
	}
	return unsafe { nil }
}

fn qwen_dit_validate_shape_2d(buf &gpu_weights.GpuTensorBuf, expected_out int, expected_in int) ! {
	if buf.shape.len < 2 {
		return error('gpu_qwen_dit: tensor ${buf.name} expected rank>=2 shape, got ${buf.shape}')
	}
	if int(buf.shape[0]) != expected_out || int(buf.shape[1]) != expected_in {
		return error('gpu_qwen_dit: tensor ${buf.name} shape ${buf.shape} mismatches expected [${expected_out}, ${expected_in}]')
	}
}

fn qwen_dit_lookup_loras(loras map[string][]gpu_weights.GpuLoraAdapter, keys []string) []gpu_weights.GpuLoraAdapter {
	for k in keys {
		if stack := loras[k] {
			if stack.len > 0 {
				return stack
			}
		}
		if k.ends_with('.weight') {
			base := k.all_before_last('.weight')
			if stack := loras[base] {
				if stack.len > 0 {
					return stack
				}
			}
		}
	}
	return []gpu_weights.GpuLoraAdapter{}
}

fn qwen_dit_apply_lora_stack(x_bf16 voidptr, out_bf16 voidptr, rows int, k_dim int, n_dim int, stack []gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
	for ad in stack {
		if ad.scale == 0.0 {
			continue
		}
		gpu_weights.validate_gpu_lora_adapter(&ad, k_dim, n_dim)!
		if ad.tmp_rank_bytes > 0 {
			rc_l := cuda.diff_lora_apply_bf16_checked(x_bf16, out_bf16, ad.a_mat, ad.b_mat,
				voidptr(ad.tmp_rank), ad.tmp_rank_bytes, i32(rows), i32(k_dim), i32(n_dim),
				i32(ad.rank), ad.scale, stream)
			if rc_l != 0 {
				return error('gpu_qwen_dit: diff_lora_apply_bf16_checked failed rc=${rc_l} (rows=${rows} rank=${ad.rank} tmp_bytes=${ad.tmp_rank_bytes})')
			}
		} else {
			gpu_weights.lora_apply_bf16(x_bf16, out_bf16, ad.a_mat, ad.b_mat, ad.tmp_rank, rows, k_dim, n_dim,
				ad.rank, ad.scale, stream)!
		}
	}
}

// qwen_dit_linear_bf16 executes out = x @ W^T (+ optional bias) for an exact
// canonical layer key from either EXL3 quantized weights or dense BF16/F16/F32
// tensors, followed by exact per-key multi-LoRA accumulation. Default-DENY if
// the requested layer key is absent or its dimensions do not match.
fn qwen_dit_linear_bf16(mut w gpu_weights.GpuModelWeights, mut tc QwenDitTensorCache, exact_keys []string, x_bf16 voidptr, out_bf16 voidptr, rows int, k_dim int, n_dim int, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
	if rows <= 0 || k_dim <= 0 || n_dim <= 0 {
		return error('gpu_qwen_dit: invalid linear dims rows=${rows} k=${k_dim} n=${n_dim}')
	}
	matched_loras := qwen_dit_lookup_loras(loras, exact_keys)
	for key in exact_keys {
		exl3_key := if key.ends_with('.weight') { key.all_before_last('.weight') } else { key }
		if layer := w.exl3_layers[exl3_key] {
			if layer.in_features != k_dim || layer.out_features != n_dim {
				return error('gpu_qwen_dit: EXL3 layer ${exl3_key} dims (${layer.in_features}x${layer.out_features}) != (${k_dim}x${n_dim})')
			}
			gpu_weights.gpu_linear_bf16(x_bf16, layer, none, out_bf16, rows, k_dim, n_dim, mut w,
				matched_loras, stream)!
			bias_ptr := tc.get_bf16_opt(&w, ['${exl3_key}.bias'], stream)!
			if bias_ptr != unsafe { nil } {
				qwen_dit_checked_ok(cuda.diff_add_bias_bf16(out_bf16, bias_ptr, out_bf16, rows,
					n_dim, 1, 1.0, stream), 'add_bias(${exl3_key})')!
			}
			return
		}
	}
	for key in exact_keys {
		w_key := if key.ends_with('.weight') { key } else { '${key}.weight' }
		base_key := if key.ends_with('.weight') { key.all_before_last('.weight') } else { key }
		if buf := w.dense_tensors[w_key] {
			qwen_dit_validate_shape_2d(&buf, n_dim, k_dim)!
			d_w := qwen_dit_tensor_to_bf16(mut tc, &buf, stream)!
			d_bias := tc.get_bf16_opt(&w, ['${base_key}.bias'], stream)!
			qwen_dit_checked_ok(cuda.diff_linear_bf16(x_bf16, d_w, d_bias, out_bf16, rows,
				k_dim, n_dim, stream), 'diff_linear_bf16(${w_key})')!
			qwen_dit_apply_lora_stack(x_bf16, out_bf16, rows, k_dim, n_dim, matched_loras,
				stream)!
			return
		}
	}
	return error('gpu_qwen_dit: missing required layer weight (exact keys: ${exact_keys.join(', ')})')
}

fn qwen_dit_layer_prefix(l int) string {
	return 'transformer_blocks.${l}'
}

fn qwen_dit_norm_q_key(prefix string) string {
	return '${prefix}.attn.norm_q.weight'
}

fn qwen_dit_norm_k_key(prefix string) string {
	return '${prefix}.attn.norm_k.weight'
}

fn qwen_dit_block_keys(arch core.DiffusionArch, layer_idx int, role string) []string {
	prefix := 'transformer_blocks.${layer_idx}'
	return match role {
		'to_q' { ['${prefix}.attn.to_q'] }
		'to_k' { ['${prefix}.attn.to_k'] }
		'to_v' { ['${prefix}.attn.to_v'] }
		'to_out' { ['${prefix}.attn.to_out.0'] }
		'mlp_gate' {
			if arch == .qwen_image_v1 {
				['${prefix}.img_mlp.gate_layer', '${prefix}.img_mlp.net.0.proj']
			} else {
				['${prefix}.img_mlp.gate_layer']
			}
		}
		'mlp_proj' { ['${prefix}.img_mlp.proj'] }
		'mlp_out' {
			if arch == .qwen_image_v1 {
				['${prefix}.img_mlp.out', '${prefix}.img_mlp.net.2']
			} else {
				['${prefix}.img_mlp.out']
			}
		}
		else { []string{} }
	}
}

fn qwen_dit_upload_pos_3d(pos []int, stream cuda.Stream) !voidptr {
	if pos.len == 0 || pos.len % 3 != 0 {
		return error('gpu_qwen_dit: invalid 3D position buffer len ${pos.len}')
	}
	mut pos32 := []i32{len: pos.len}
	for i, v in pos {
		pos32[i] = i32(v)
	}
	bytes := core.checked_mul_u64(u64(pos32.len), u64(sizeof(i32)))!
	d_pos := cuda.malloc_device(bytes)!
	rc := cuda.memcpy_async(d_pos, unsafe { voidptr(pos32.data) }, bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		cuda.free_device(d_pos)
		return error('gpu_qwen_dit: pos_3d H2D copy failed rc=${rc}')
	}
	sync_rc := cuda.stream_synchronize(stream)
	if sync_rc != 0 {
		cuda.free_device(d_pos)
		return error('gpu_qwen_dit: pos_3d stream sync failed rc=${sync_rc}')
	}
	return d_pos
}

fn qwen_dit_build_txt_pos(arch core.DiffusionArch, cond_len int) []int {
	mut pos := []int{len: cond_len * 3}
	for i := 0; i < cond_len; i++ {
		if arch == .qwen_image_21 {
			pos[i * 3] = i
			pos[i * 3 + 1] = i
			pos[i * 3 + 2] = i
		} else {
			pos[i * 3] = 0
			pos[i * 3 + 1] = 0
			pos[i * 3 + 2] = i
		}
	}
	return pos
}

fn qwen_dit_build_img_pos(arch core.DiffusionArch, cond_len int, ph int, pw int) []int {
	mut pos := []int{len: ph * pw * 3}
	h_start := -(ph - ph / 2)
	w_start := -(pw - pw / 2)
	for ty := 0; ty < ph; ty++ {
		for tx := 0; tx < pw; tx++ {
			idx := (ty * pw + tx) * 3
			if arch == .qwen_image_21 {
				pos[idx] = cond_len
				pos[idx + 1] = h_start + ty
				pos[idx + 2] = w_start + tx
			} else {
				pos[idx] = 1
				pos[idx + 1] = ty
				pos[idx + 2] = tx
			}
		}
	}
	return pos
}

// gpu_qwen_dit_build_prefix_kv computes the invariant causal text-prefix path
// (txt_in.{text_norm,in_layer,out_layer} + all num_layers self-attention/MLP
// blocks) once per prompt on device and returns an owned GpuQwenPrefixKvCache.
pub fn gpu_qwen_dit_build_prefix_kv(mut dit_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenDitConfig, d_cond_bf16 voidptr, cond_len int, loras map[string][]gpu_weights.GpuLoraAdapter, lora_epoch u64, d_nonfinite &int, stream cuda.Stream) !GpuQwenPrefixKvCache {
	if cfg == unsafe { nil } {
		return error('gpu_qwen_dit_build_prefix_kv: cfg must be non-nil')
	}
	cfg.validate()!
	if d_cond_bf16 == unsafe { nil } || cond_len <= 0 {
		return error('gpu_qwen_dit_build_prefix_kv: d_cond_bf16 must be non-nil and cond_len > 0')
	}
	if d_nonfinite == unsafe { nil } {
		return error('gpu_qwen_dit_build_prefix_kv: d_nonfinite must be non-nil')
	}
	h := cfg.hidden_size
	ctx_dim := cfg.context_in_dim
	inter := cfg.intermediate_size
	n_h := cfg.num_attention_heads
	hd := cfg.attention_head_dim
	eps := f32(cfg.eps)
	theta := f32(cfg.rope_theta)
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))
	tok_elems := i64(cond_len) * i64(h)
	ctx_elems := i64(cond_len) * i64(ctx_dim)
	mlp_elems := i64(cond_len) * i64(inter)
	tok_bytes := core.checked_mul_u64(u64(tok_elems), u64(2))!

	mut tc := QwenDitTensorCache{}
	defer {
		tc.free()
	}

	cond_bytes := core.checked_mul_u64(u64(ctx_elems), u64(2))!
	cond_hash := gpu_weights.qwen_dit_hash_bf16_device(d_cond_bf16, cond_bytes, stream)!
	mut cache := GpuQwenPrefixKvCache{
		cond_ptr:    d_cond_bf16
		cond_hash:   cond_hash
		gen_id:      gpu_weights.qwen_dit_next_cache_gen(d_cond_bf16, cond_hash, cond_len, lora_epoch)
		cond_len:    cond_len
		num_layers:  cfg.num_layers
		hidden_size: h
		lora_epoch:  lora_epoch
		k_prefix:    []voidptr{cap: cfg.num_layers}
		v_prefix:    []voidptr{cap: cfg.num_layers}
	}
	mut ok := false
	defer {
		if !ok {
			cache.free()
		}
	}

	mut prefix_scope := gpu_weights.GpuBufScope{}
	defer {
		prefix_scope.free_all()
	}
	d_tn := qwen_dit_arena_bf16(mut prefix_scope, ctx_elems)!
	d_t1 := qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
	mut d_txt := qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
	mut d_txt_next := qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
	d_norm := qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
	d_q := qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
	d_attn := qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
	d_proj := qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
	d_g := qwen_dit_arena_bf16(mut prefix_scope, mlp_elems)!
	d_p := qwen_dit_arena_bf16(mut prefix_scope, mlp_elems)!
	d_act := qwen_dit_arena_bf16(mut prefix_scope, mlp_elems)!

	txt_pos := qwen_dit_build_txt_pos(cfg.arch, cond_len)
	d_txt_pos := qwen_dit_upload_pos_3d(txt_pos, stream)!
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_dit_build_prefix_kv.d_txt_pos')
		cuda.free_device(d_txt_pos)
	}

	is_v21 := cfg.arch == .qwen_image_21
	d_txt_norm_w := tc.get_bf16(&dit_weights, ['txt_in.text_norm.weight', 'txt_norm.weight'],
		stream)!
	if is_v21 {
		// QwenImage21ZeroCenterRMSNorm: effective weight is (weight + 1.0).
		d_ones_ctx := qwen_dit_arena_bf16(mut prefix_scope, i64(ctx_dim))!
		qwen_dit_fill_const_u16(d_ones_ctx, u16(0x3F80), ctx_dim, stream)!
		d_txt_norm_eff := qwen_dit_arena_bf16(mut prefix_scope, i64(ctx_dim))!
		qwen_dit_checked_ok(cuda.diff_add_bias_bf16(d_txt_norm_w, d_ones_ctx, d_txt_norm_eff, 1,
			ctx_dim, 0, 1.0, stream), 'txt_in.text_norm_plus1')!
		qwen_dit_checked_ok(cuda.diff_rmsnorm_bf16(d_cond_bf16, d_txt_norm_eff, unsafe { nil },
			unsafe { nil }, d_tn, cond_len, ctx_dim, eps, 0, stream), 'txt_in.text_norm')!
	} else {
		qwen_dit_checked_ok(cuda.diff_rmsnorm_bf16(d_cond_bf16, d_txt_norm_w, unsafe { nil },
			unsafe { nil }, d_tn, cond_len, ctx_dim, eps, 0, stream), 'txt_in.text_norm')!
	}
	qwen_dit_linear_bf16(mut dit_weights, mut tc, ['txt_in.in_layer', 'txt_in'], d_tn, d_t1,
		cond_len, ctx_dim, h, loras, stream)!
	txt_act_kind := if is_v21 { 1 } else { 0 } // 1 = GELU_tanh, 0 = SiLU
	qwen_dit_checked_ok(cuda.diff_act_bf16(d_t1, d_t1, tok_elems, txt_act_kind, stream),
		'txt_in.act')!
	qwen_dit_linear_bf16(mut dit_weights, mut tc, ['txt_in.out_layer'], d_t1, d_txt, cond_len,
		h, h, loras, stream)!
	if is_v21 {
		d_txt_saved := qwen_dit_alloc_bf16(tok_elems)!
		cache.d_txt_embed = d_txt_saved
		qwen_dit_checked_ok(cuda.memcpy_async(d_txt_saved, d_txt, tok_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'txt_in.save_embed')!
	}

	// Qwen-Image 2.1 causal_condition=true modulates prefix tokens from t=0.
	use_pref_mod := is_v21 && cfg.causal_condition
	mut d_p_scale1 := voidptr(unsafe { nil })
	mut d_p_scale2 := voidptr(unsafe { nil })
	mut d_p_gate1 := voidptr(unsafe { nil })
	mut d_p_gate2 := voidptr(unsafe { nil })
	mut d_p_norm_tmp := voidptr(unsafe { nil })
	if use_pref_mod {
		sinu_dim := qwen_dit_sinu_dim(&dit_weights, cfg)
		d_p_t_val := prefix_scope.alloc(u64(sizeof(f32)))!
		d_p_sinu := qwen_dit_arena_bf16(mut prefix_scope, i64(sinu_dim))!
		d_p_t1 := qwen_dit_arena_bf16(mut prefix_scope, i64(h))!
		d_p_t_emb := qwen_dit_arena_bf16(mut prefix_scope, i64(h))!
		d_p_t_silu := qwen_dit_arena_bf16(mut prefix_scope, i64(h))!
		d_p_mods := qwen_dit_arena_bf16(mut prefix_scope, i64(4 * h))!
		d_p_gates_tanh := qwen_dit_arena_bf16(mut prefix_scope, i64(2 * h))!
		d_p_norm_tmp = qwen_dit_arena_bf16(mut prefix_scope, tok_elems)!
		qwen_dit_write_sinu(cfg.arch, 0.0, d_p_t_val, unsafe { nil }, d_p_sinu, sinu_dim,
			stream)!
		qwen_dit_time_mlp_from_sinu(mut dit_weights, mut tc, cfg, sinu_dim, d_p_sinu, d_p_t1,
			d_p_t_emb, d_p_t_silu, loras, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut tc, ['modulation.1'], d_p_t_silu, d_p_mods,
			1, h, 4 * h, loras, stream)!
		qwen_dit_tanh_gates_bf16(d_p_mods, d_p_gates_tanh, h, stream)!
		d_p_scale1 = d_p_mods
		d_p_scale2 = gpu_weights.gpu_ptr_add(d_p_mods, u64(2 * h * 2))
		d_p_gate1 = d_p_gates_tanh
		d_p_gate2 = gpu_weights.gpu_ptr_add(d_p_gates_tanh, u64(h * 2))
	}

	mut cur_ptr := d_txt
	mut nxt_ptr := d_txt_next
	mut nq_keys := []string{len: 1}
	mut nk_keys := []string{len: 1}
	for l := 0; l < cfg.num_layers; l++ {
		prefix := qwen_dit_layer_prefix(l)
		if use_pref_mod {
			qwen_dit_ln_scale_bf16(cur_ptr, d_p_scale1, d_p_norm_tmp, d_norm, cond_len, h,
				eps, stream)!
		} else if is_v21 {
			qwen_dit_checked_ok(cuda.diff_layernorm_bf16(cur_ptr, unsafe { nil }, unsafe { nil },
				d_norm, cond_len, h, eps, stream), 'qwen_dit.txt_norm1')!
		} else {
			qwen_dit_checked_ok(cuda.diff_rmsnorm_bf16(cur_ptr, unsafe { nil }, unsafe { nil },
				unsafe { nil }, d_norm, cond_len, h, eps, 0, stream), 'qwen_dit.txt_norm1')!
		}

		d_kl := qwen_dit_alloc_bf16(tok_elems)!
		cache.k_prefix << d_kl
		d_vl := qwen_dit_alloc_bf16(tok_elems)!
		cache.v_prefix << d_vl

		qwen_dit_linear_bf16(mut dit_weights, mut tc, qwen_dit_block_keys(cfg.arch, l, 'to_q'),
			d_norm, d_q, cond_len, h, h, loras, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut tc, qwen_dit_block_keys(cfg.arch, l, 'to_k'),
			d_norm, d_kl, cond_len, h, h, loras, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut tc, qwen_dit_block_keys(cfg.arch, l, 'to_v'),
			d_norm, d_vl, cond_len, h, h, loras, stream)!

		nq_keys[0] = qwen_dit_norm_q_key(prefix)
		nk_keys[0] = qwen_dit_norm_k_key(prefix)
		d_nq := tc.get_bf16(&dit_weights, nq_keys, stream)!
		d_nk := tc.get_bf16(&dit_weights, nk_keys, stream)!
		qwen_dit_checked_ok(cuda.diff_rmsnorm_per_head_bf16(d_q, d_nq, cond_len, n_h, hd, eps,
			stream), 'qwen_dit.txt_norm_q')!
		qwen_dit_checked_ok(cuda.diff_rmsnorm_per_head_bf16(d_kl, d_nk, cond_len, n_h, hd, eps,
			stream), 'qwen_dit.txt_norm_k')!

		if is_v21 {
			gpu_weights.mrope_3d_interleaved_bf16(d_q, unsafe { &int(d_txt_pos) }, cond_len, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
			gpu_weights.mrope_3d_interleaved_bf16(d_kl, unsafe { &int(d_txt_pos) }, cond_len, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
		} else {
			gpu_weights.mrope_3d_bf16(d_q, unsafe { &int(d_txt_pos) }, cond_len, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
			gpu_weights.mrope_3d_bf16(d_kl, unsafe { &int(d_txt_pos) }, cond_len, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
		}

		qwen_dit_sdpa_dispatch(d_q, d_kl, d_vl, d_attn, cond_len, cond_len, n_h, hd, cond_len,
			sm_scale, cache.attn_backend, cache.use_hadamard, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut tc, qwen_dit_block_keys(cfg.arch, l, 'to_out'),
			d_attn, d_proj, cond_len, h, h, loras, stream)!
		if use_pref_mod {
			gpu_weights.gated_residual_bf16(cur_ptr, d_proj, d_p_gate1, nxt_ptr, cond_len, h, stream)!
		} else {
			qwen_dit_checked_ok(cuda.diff_add_bias_bf16(cur_ptr, d_proj, nxt_ptr, cond_len, h,
				0, 1.0, stream), 'qwen_dit.txt_attn_res')!
		}
		cur_ptr, nxt_ptr = nxt_ptr, cur_ptr

		if use_pref_mod {
			qwen_dit_ln_scale_bf16(cur_ptr, d_p_scale2, d_p_norm_tmp, d_norm, cond_len, h,
				eps, stream)!
		} else if is_v21 {
			qwen_dit_checked_ok(cuda.diff_layernorm_bf16(cur_ptr, unsafe { nil }, unsafe { nil },
				d_norm, cond_len, h, eps, stream), 'qwen_dit.txt_norm2')!
		} else {
			qwen_dit_checked_ok(cuda.diff_rmsnorm_bf16(cur_ptr, unsafe { nil }, unsafe { nil },
				unsafe { nil }, d_norm, cond_len, h, eps, 0, stream), 'qwen_dit.txt_norm2')!
		}
		qwen_dit_linear_bf16(mut dit_weights, mut tc, qwen_dit_block_keys(cfg.arch, l, 'mlp_gate'),
			d_norm, d_g, cond_len, h, inter, loras, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut tc, qwen_dit_block_keys(cfg.arch, l, 'mlp_proj'),
			d_norm, d_p, cond_len, h, inter, loras, stream)!
		qwen_dit_checked_ok(cuda.diff_swiglu_bf16(d_g, d_p, d_act, cond_len, inter, 0, stream),
			'qwen_dit.txt_swiglu')!
		qwen_dit_linear_bf16(mut dit_weights, mut tc, qwen_dit_block_keys(cfg.arch, l, 'mlp_out'),
			d_act, d_proj, cond_len, inter, h, loras, stream)!
		if use_pref_mod {
			gpu_weights.gated_residual_bf16(cur_ptr, d_proj, d_p_gate2, nxt_ptr, cond_len, h, stream)!
		} else {
			qwen_dit_checked_ok(cuda.diff_add_bias_bf16(cur_ptr, d_proj, nxt_ptr, cond_len, h,
				0, 1.0, stream), 'qwen_dit.txt_mlp_res')!
		}
		cur_ptr, nxt_ptr = nxt_ptr, cur_ptr
	}

	gpu_weights.assert_finite_bf16(cache.k_prefix[cfg.num_layers - 1], tok_elems, d_nonfinite, stream)!
	gpu_weights.assert_finite_bf16(cache.v_prefix[cfg.num_layers - 1], tok_elems, d_nonfinite, stream)!
	_ = tok_bytes
	cache.valid = true
	ok = true
	return cache
}

fn qwen_dit_sinu_dim(w &gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenDitConfig) int {
	key := 'time_text_embed.timestep_embedder.linear_1'
	if layer := w.exl3_layers[key] {
		if layer.in_features > 0 {
			return layer.in_features
		}
	}
	if buf := w.dense_tensors['${key}.weight'] {
		if buf.shape.len >= 2 && buf.shape[1] > 0 {
			return int(buf.shape[1])
		}
	}
	if buf := w.dense_tensors[key] {
		if buf.shape.len >= 2 && buf.shape[1] > 0 {
			return int(buf.shape[1])
		}
	}
	return cfg.hidden_size
}

fn qwen_dit_time_mlp_from_sinu(mut dit_weights gpu_weights.GpuModelWeights, mut tc QwenDitTensorCache, cfg &cpu_arch.QwenDitConfig, sinu_dim int, d_sinu voidptr, d_t1 voidptr, d_t_emb voidptr, d_t_silu voidptr, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
	h := cfg.hidden_size
	qwen_dit_linear_bf16(mut dit_weights, mut tc, [
		'time_text_embed.timestep_embedder.linear_1',
	], d_sinu, d_t1, 1, sinu_dim, h, loras, stream)!
	qwen_dit_checked_ok(cuda.diff_act_bf16(d_t1, d_t1, i64(h), 0, stream), 'time_lin1.silu')!
	qwen_dit_linear_bf16(mut dit_weights, mut tc, [
		'time_text_embed.timestep_embedder.linear_2',
	], d_t1, d_t_emb, 1, h, h, loras, stream)!
	qwen_dit_checked_ok(cuda.diff_act_bf16(d_t_emb, d_t_silu, i64(h), 0, stream),
		'time_lin2.silu')!
}

fn qwen_dit_resolve_block_mod_chunks(mut dit_weights gpu_weights.GpuModelWeights, mut tc QwenDitTensorCache, cfg &cpu_arch.QwenDitConfig, l int, d_t_silu voidptr, d_shared_mods voidptr, d_gates_tanh voidptr, d_blk_mods voidptr, blk_mod_cap int, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) !(voidptr, voidptr, voidptr, voidptr, voidptr, voidptr, bool) {
	h := cfg.hidden_size
	if cfg.arch == .qwen_image_21 {
		// Shared modulation order: [scale1, gate1, scale2, gate2] with no shift and tanh(gate).
		return unsafe { nil }, d_shared_mods, d_gates_tanh, unsafe { nil }, gpu_weights.gpu_ptr_add(d_shared_mods,
			u64(2 * h * 2)), gpu_weights.gpu_ptr_add(d_gates_tanh, u64(h * 2)), true
	}
	if cfg.arch == .qwen_image_v1 {
		mod_key := 'transformer_blocks.${l}.img_mod.1.weight'
		if buf := dit_weights.dense_tensors[mod_key] {
			out_dim := if buf.shape.len >= 2 { int(buf.shape[0]) } else { 0 }
			if out_dim == 6 * h && blk_mod_cap >= 6 * h {
				qwen_dit_linear_bf16(mut dit_weights, mut tc, [
					'transformer_blocks.${l}.img_mod.1',
				], d_t_silu, d_blk_mods, 1, h, 6 * h, loras, stream)!
				return d_blk_mods, gpu_weights.gpu_ptr_add(d_blk_mods, u64(h * 2)), gpu_weights.gpu_ptr_add(d_blk_mods,
					u64(2 * h * 2)), gpu_weights.gpu_ptr_add(d_blk_mods, u64(3 * h * 2)), gpu_weights.gpu_ptr_add(d_blk_mods,
					u64(4 * h * 2)), gpu_weights.gpu_ptr_add(d_blk_mods, u64(5 * h * 2)), true
			}
			if out_dim == 4 * h && blk_mod_cap >= 4 * h {
				qwen_dit_linear_bf16(mut dit_weights, mut tc, [
					'transformer_blocks.${l}.img_mod.1',
				], d_t_silu, d_blk_mods, 1, h, 4 * h, loras, stream)!
				return d_blk_mods, gpu_weights.gpu_ptr_add(d_blk_mods, u64(h * 2)), gpu_weights.gpu_ptr_add(d_blk_mods,
					u64(2 * h * 2)), unsafe { nil }, unsafe { nil }, gpu_weights.gpu_ptr_add(d_blk_mods,
					u64(3 * h * 2)), false
			}
		}
	}
	return d_shared_mods, gpu_weights.gpu_ptr_add(d_shared_mods, u64(h * 2)), gpu_weights.gpu_ptr_add(d_shared_mods,
		u64(2 * h * 2)), unsafe { nil }, unsafe { nil }, gpu_weights.gpu_ptr_add(d_shared_mods, u64(3 * h * 2)), false
}

fn (mut c GpuQwenPrefixKvCache) ensure_kv_all(cfg &cpu_arch.QwenDitConfig, lat_h int, lat_w int, pref_bytes u64, img_tok_bytes u64, stream cuda.Stream) ! {
	kv_ok := c.d_k_all != unsafe { nil } && c.d_v_all != unsafe { nil }
		&& c.kv_lat_h == lat_h && c.kv_lat_w == lat_w && c.kv_patch_size == cfg.patch_size
	if kv_ok {
		return
	}
	if c.k_prefix.len != cfg.num_layers || c.v_prefix.len != cfg.num_layers {
		return error('gpu_qwen_dit: prefix KV cache incomplete (${c.k_prefix.len}/${c.v_prefix.len} vs ${cfg.num_layers})')
	}
	for l := 0; l < cfg.num_layers; l++ {
		if c.k_prefix[l] == unsafe { nil } || c.v_prefix[l] == unsafe { nil } {
			return error('gpu_qwen_dit: nil prefix KV pointer at layer ${l}')
		}
	}
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, 'ensure_kv_all.realloc')
	}
	c.kv_all_arena.free_all()
	c.d_k_all = unsafe { nil }
	c.d_v_all = unsafe { nil }
	c.kv_b2_arena.free_all()
	c.d_k_b2_all = unsafe { nil }
	c.d_v_b2_all = unsafe { nil }
	c.b2_uncond_gen = 0
	c.b2_lat_h = 0
	c.b2_lat_w = 0
	c.b2_patch_size = 0
	c.kv_lat_h = 0
	c.kv_lat_w = 0
	c.kv_patch_size = 0
	kv_bytes := core.checked_add_u64(pref_bytes, img_tok_bytes)!
	kv_aligned := gpu_weights.gpu_arena_align_up(kv_bytes, gpu_weights.gpu_buf_arena_align)!
	total_bytes := core.checked_mul_u64(kv_aligned, u64(2))!
	mut kv_ok_build := false
	defer {
		if !kv_ok_build {
			c.kv_all_arena.free_all()
			c.d_k_all = unsafe { nil }
			c.d_v_all = unsafe { nil }
		}
	}
	c.kv_all_arena.reserve(total_bytes, stream)!
	c.d_k_all = c.kv_all_arena.alloc(kv_bytes)!
	c.d_v_all = c.kv_all_arena.alloc(kv_bytes)!
	c.kv_lat_h = lat_h
	c.kv_lat_w = lat_w
	c.kv_patch_size = cfg.patch_size
	kv_ok_build = true
}

fn (mut c GpuQwenPrefixKvCache) ensure_kv_all_b2(cfg &cpu_arch.QwenDitConfig, kv_uncond &GpuQwenPrefixKvCache, lat_h int, lat_w int, pref_bytes u64, img_tok_bytes u64, stream cuda.Stream) ! {
	kv_ok := c.d_k_b2_all != unsafe { nil } && c.d_v_b2_all != unsafe { nil }
		&& c.b2_uncond_gen == kv_uncond.gen_id && c.b2_lat_h == lat_h && c.b2_lat_w == lat_w
		&& c.b2_patch_size == cfg.patch_size
	if kv_ok {
		return
	}
	if c.k_prefix.len != cfg.num_layers || c.v_prefix.len != cfg.num_layers
		|| kv_uncond.k_prefix.len != cfg.num_layers || kv_uncond.v_prefix.len != cfg.num_layers {
		return error('gpu_qwen_dit: bsz=2 prefix KV caches incomplete')
	}
	for l := 0; l < cfg.num_layers; l++ {
		if c.k_prefix[l] == unsafe { nil } || c.v_prefix[l] == unsafe { nil }
			|| kv_uncond.k_prefix[l] == unsafe { nil } || kv_uncond.v_prefix[l] == unsafe { nil } {
			return error('gpu_qwen_dit: nil prefix KV pointer at layer ${l} for bsz=2')
		}
	}
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, 'ensure_kv_all_b2.realloc')
	}
	c.kv_all_arena.free_all()
	c.d_k_all = unsafe { nil }
	c.d_v_all = unsafe { nil }
	c.kv_lat_h = 0
	c.kv_lat_w = 0
	c.kv_patch_size = 0
	c.kv_b2_arena.free_all()
	c.d_k_b2_all = unsafe { nil }
	c.d_v_b2_all = unsafe { nil }
	c.b2_uncond_gen = 0
	c.b2_lat_h = 0
	c.b2_lat_w = 0
	c.b2_patch_size = 0
	kv_bytes := core.checked_add_u64(pref_bytes, img_tok_bytes)!
	kv_b2_bytes := core.checked_mul_u64(kv_bytes, u64(2))!
	kv_b2_aligned := gpu_weights.gpu_arena_align_up(kv_b2_bytes, gpu_weights.gpu_buf_arena_align)!
	total_b2_bytes := core.checked_mul_u64(kv_b2_aligned, u64(2))!
	mut ok_build := false
	defer {
		if !ok_build {
			c.kv_b2_arena.free_all()
			c.d_k_b2_all = unsafe { nil }
			c.d_v_b2_all = unsafe { nil }
		}
	}
	c.kv_b2_arena.reserve(total_b2_bytes, stream)!
	c.d_k_b2_all = c.kv_b2_arena.alloc(kv_b2_bytes)!
	c.d_v_b2_all = c.kv_b2_arena.alloc(kv_b2_bytes)!
	c.b2_uncond_gen = kv_uncond.gen_id
	c.b2_lat_h = lat_h
	c.b2_lat_w = lat_w
	c.b2_patch_size = cfg.patch_size
	ok_build = true
}

fn (mut c GpuQwenPrefixKvCache) ensure_step_buffers(cfg &cpu_arch.QwenDitConfig, bsz int, lat_h int, lat_w int, ph int, pw int, pref_bytes u64, img_tok_bytes u64, in_lat i64, out_lat i64, in_patch i64, out_patch i64, img_tok i64, mlp i64, sinu_dim int, blk_mod_cap int, stream cuda.Stream) ! {
	c.stream = stream
	// Skip allocating unused bsz=1 d_k_all/d_v_all when running batched bsz=2 CFG.
	if bsz != 2 {
		c.ensure_kv_all(cfg, lat_h, lat_w, pref_bytes, img_tok_bytes, stream)!
	}
	pos_ok := c.d_img_pos != unsafe { nil } && c.pos_prefix_len == c.cond_len
		&& c.pos_lat_h == lat_h && c.pos_lat_w == lat_w && c.pos_patch_size == cfg.patch_size
	if !pos_ok {
		if c.d_img_pos != unsafe { nil } {
			if stream != unsafe { nil } {
				core.sync_stream_log(stream, 'ensure_step_buffers.d_img_pos')
			}
			cuda.free_device(c.d_img_pos)
			c.d_img_pos = unsafe { nil }
		}
		c.pos_prefix_len = 0
		c.pos_lat_h = 0
		c.pos_lat_w = 0
		c.pos_patch_size = 0
		img_pos := qwen_dit_build_img_pos(cfg.arch, c.cond_len, ph, pw)
		c.d_img_pos = qwen_dit_upload_pos_3d(img_pos, stream)!
		c.pos_prefix_len = c.cond_len
		c.pos_lat_h = lat_h
		c.pos_lat_w = lat_w
		c.pos_patch_size = cfg.patch_size
	}
	if bsz == 2 {
		pos_b2_ok := c.d_img_pos_b2 != unsafe { nil } && c.pos_b2_lat_h == lat_h
			&& c.pos_b2_lat_w == lat_w && c.pos_b2_patch == cfg.patch_size
		if !pos_b2_ok {
			if c.d_img_pos_b2 != unsafe { nil } {
				if stream != unsafe { nil } {
					core.sync_stream_log(stream, 'ensure_step_buffers.d_img_pos_b2')
				}
				cuda.free_device(c.d_img_pos_b2)
				c.d_img_pos_b2 = unsafe { nil }
			}
			c.pos_b2_lat_h = 0
			c.pos_b2_lat_w = 0
			c.pos_b2_patch = 0
			img_pos := qwen_dit_build_img_pos(cfg.arch, c.cond_len, ph, pw)
			mut img_pos_b2 := []int{cap: img_pos.len * 2}
			img_pos_b2 << img_pos
			img_pos_b2 << img_pos
			c.d_img_pos_b2 = qwen_dit_upload_pos_3d(img_pos_b2, stream)!
			c.pos_b2_lat_h = lat_h
			c.pos_b2_lat_w = lat_w
			c.pos_b2_patch = cfg.patch_size
		}
	}
	c.scratch.ensure(bsz, in_lat, out_lat, in_patch, out_patch, img_tok, mlp, cfg.hidden_size,
		sinu_dim, blk_mod_cap, stream)!
}

// qwen_dit_forward_with_hash avoids any per-step conditioning D2H hash by
// validating against a precomputed 64-bit cond_hash and optionally deferring
// finite-check flushes to end-of-stage.
pub fn qwen_dit_forward_with_hash(mut dit_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenDitConfig, d_latent_f32 voidptr, lat_h int, lat_w int, sigma f32, d_cond_bf16 voidptr, cond_len int, cond_hash u64, mut kv_cache GpuQwenPrefixKvCache, use_prefix_kv bool, defer_finite_flush bool, loras map[string][]gpu_weights.GpuLoraAdapter, lora_epoch u64, ctrl &GpuQwenDitControlInput, d_vel_f32_out voidptr, d_nonfinite &int, stream cuda.Stream) ! {
	if use_prefix_kv {
		if !qwen_dit_cache_matches(&kv_cache, cfg, d_cond_bf16, cond_len, cond_hash, lora_epoch) {
			kv_cache.free()
			kv_cache = gpu_qwen_dit_build_prefix_kv(mut dit_weights, cfg, d_cond_bf16, cond_len,
				loras, lora_epoch, d_nonfinite, stream)!
		}
		qwen_dit_forward_with_cache(mut dit_weights, cfg, d_latent_f32, lat_h, lat_w, sigma,
			cond_len, mut kv_cache, defer_finite_flush, loras, ctrl, d_vel_f32_out, d_nonfinite,
			stream)!
		return
	}
	mut temp_cache := gpu_qwen_dit_build_prefix_kv(mut dit_weights, cfg, d_cond_bf16, cond_len,
		loras, lora_epoch, d_nonfinite, stream)!
	defer {
		temp_cache.free()
	}
	qwen_dit_forward_with_cache(mut dit_weights, cfg, d_latent_f32, lat_h, lat_w, sigma,
		cond_len, mut temp_cache, defer_finite_flush, loras, ctrl, d_vel_f32_out, d_nonfinite,
		stream)!
}

fn qwen_dit_forward_with_cache(mut dit_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenDitConfig, d_latent_f32 voidptr, lat_h int, lat_w int, sigma f32, cond_len int, mut active GpuQwenPrefixKvCache, defer_finite_flush bool, loras map[string][]gpu_weights.GpuLoraAdapter, ctrl &GpuQwenDitControlInput, d_vel_f32_out voidptr, d_nonfinite &int, stream cuda.Stream) ! {
	mut unused_uncond := unsafe { &GpuQwenPrefixKvCache(nil) }
	qwen_dit_forward_core(mut dit_weights, cfg, d_latent_f32, lat_h, lat_w, sigma, cond_len,
		mut active, mut unused_uncond, 1, false, defer_finite_flush, loras, ctrl, d_vel_f32_out,
		unsafe { nil }, d_nonfinite, stream)!
}

// qwen_dit_forward_core is the single canonical forward path for both bsz=1
// (cond only) and bsz=2 (batched cond+uncond sharing all linear weight loads).
// Set skip_sinu=true when d_sinu has already been populated outside CUDA Graph capture.
// Set defer_finite_flush=true to accumulate non-finite counts across a stage and flush once.
fn qwen_dit_forward_core(mut dit_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenDitConfig, d_latent_f32 voidptr, lat_h int, lat_w int, sigma f32, cond_len int, mut kv_cond GpuQwenPrefixKvCache, mut kv_uncond &GpuQwenPrefixKvCache, bsz int, skip_sinu bool, defer_finite_flush bool, loras map[string][]gpu_weights.GpuLoraAdapter, ctrl &GpuQwenDitControlInput, d_cond_vel_out voidptr, d_uncond_vel_out voidptr, d_nonfinite &int, stream cuda.Stream) ! {
	if bsz != 1 && bsz != 2 {
		return error('gpu_qwen_dit: invalid bsz=${bsz} (expected 1 or 2)')
	}
	if bsz == 2 && (kv_uncond == unsafe { nil } || d_uncond_vel_out == unsafe { nil }) {
		return error('gpu_qwen_dit: bsz=2 requires non-nil kv_uncond and d_uncond_vel_out')
	}
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	n_h := cfg.num_attention_heads
	hd := cfg.attention_head_dim
	ps := cfg.patch_size
	ph := lat_h / ps
	pw := lat_w / ps
	img_len := ph * pw
	rows := bsz * img_len
	kv_total := cond_len + img_len
	in_p := cfg.in_channels * ps * ps
	out_p := cfg.out_channels * ps * ps
	eps := f32(cfg.eps)
	theta := f32(cfg.rope_theta)
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))

	in_lat_elems := i64(cfg.in_channels) * i64(lat_h) * i64(lat_w)
	out_lat_elems := i64(cfg.out_channels) * i64(lat_h) * i64(lat_w)
	in_patch_elems := i64(img_len) * i64(in_p)
	out_patch_elems_one := i64(img_len) * i64(out_p)
	img_tok_elems_one := i64(img_len) * i64(h)
	pref_bytes := core.checked_mul_u64(u64(cond_len) * u64(h), u64(2))!
	img_tok_bytes := core.checked_mul_u64(u64(img_tok_elems_one), u64(2))!
	out_patch_bytes_one := core.checked_mul_u64(u64(out_patch_elems_one), u64(2))!
	out_lat_bytes_one := core.checked_mul_u64(u64(out_lat_elems), u64(2))!
	mlp_elems := i64(rows) * i64(inter)
	blk_mod_cap := if cfg.arch == .qwen_image_v1 { 6 * h } else { 4 * h }
	sinu_dim := qwen_dit_sinu_dim(&dit_weights, cfg)

	kv_cond.ensure_step_buffers(cfg, bsz, lat_h, lat_w, ph, pw, pref_bytes, img_tok_bytes,
		in_lat_elems, out_lat_elems * i64(bsz), in_patch_elems, out_patch_elems_one * i64(bsz),
		img_tok_elems_one * i64(bsz), mlp_elems, sinu_dim, blk_mod_cap, stream)!
	kv_batch_bytes := core.checked_add_u64(pref_bytes, img_tok_bytes)!
	if bsz == 2 {
		kv_cond.ensure_kv_all_b2(cfg, kv_uncond, lat_h, lat_w, pref_bytes, img_tok_bytes, stream)!
	}

	d_lat_bf16 := kv_cond.scratch.d_lat_bf16
	d_in_patches := kv_cond.scratch.d_in_patches
	d_out_patches := kv_cond.scratch.d_out_patches
	d_out_lat_bf16 := kv_cond.scratch.d_out_lat
	d_norm_tmp := kv_cond.scratch.d_norm_tmp
	d_norm := kv_cond.scratch.d_norm
	d_q := kv_cond.scratch.d_q
	d_attn := kv_cond.scratch.d_attn
	d_proj := kv_cond.scratch.d_proj
	d_g := kv_cond.scratch.d_g
	d_p := kv_cond.scratch.d_p
	d_act := kv_cond.scratch.d_act
	d_t_val := kv_cond.scratch.d_t_val
	d_sinu := kv_cond.scratch.d_sinu
	d_t1 := kv_cond.scratch.d_t1
	d_t_emb := kv_cond.scratch.d_t_emb
	d_t_silu := kv_cond.scratch.d_t_silu
	d_out_scale := kv_cond.scratch.d_out_scale
	d_mods := kv_cond.scratch.d_mods
	d_gates_tanh := kv_cond.scratch.d_gates_tanh
	d_blk_mods := kv_cond.scratch.d_blk_mods
	d_img_pos_use := if bsz == 2 { kv_cond.d_img_pos_b2 } else { kv_cond.d_img_pos }
	is_v21 := cfg.arch == .qwen_image_21

	// Cast FP32 latent -> BF16 on device, patchify once, project img_in once.
	qwen_dit_checked_ok(cuda.diff_cast_bf16_f32(d_latent_f32, d_lat_bf16, in_lat_elems, 1,
		stream), 'cast_latent_f32_to_bf16')!
	_, _ = qwen_dit_patchify_device(d_lat_bf16, d_in_patches, cfg.in_channels, lat_h, lat_w,
		ps, stream)!
	qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, ['img_in'], d_in_patches,
		kv_cond.scratch.d_x, img_len, in_p, h, loras, stream)!
	if bsz == 2 {
		qwen_dit_checked_ok(cuda.memcpy_async(gpu_weights.gpu_ptr_add(kv_cond.scratch.d_x, img_tok_bytes),
			kv_cond.scratch.d_x, img_tok_bytes, cuda.cuda_memcpy_device_to_device, stream),
			'cfg_b2.dup_img_in')!
	}

	// Sinusoidal timestep embedding (optional skip for CUDA Graph replay) + shared modulation.
	if !skip_sinu {
		qwen_dit_write_sinu(cfg.arch, sigma, d_t_val, kv_cond.scratch.h_t_pinned, d_sinu,
			sinu_dim, stream)!
	}
	qwen_dit_time_mlp_from_sinu(mut dit_weights, mut kv_cond.tc, cfg, sinu_dim, d_sinu, d_t1,
		d_t_emb, d_t_silu, loras, stream)!
	qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, ['modulation.1'], d_t_silu, d_mods,
		1, h, 4 * h, loras, stream)!
	if is_v21 {
		qwen_dit_tanh_gates_bf16(d_mods, d_gates_tanh, h, stream)!
		// Precompute norm_out scale so the final block's MLP residual fuses directly with norm_out LN.
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, ['norm_out.linear'], d_t_silu,
			d_out_scale, 1, h, h, loras, stream)!
	}

	// Reuse hoisted Fun-ControlNet arena, BF16 cast cache, and joint RoPE positions across steps.
	mut fun_hints_b0 := []voidptr{}
	mut fun_hints_b1 := []voidptr{}
	mut has_fun_hints := false
	if is_v21 && ctrl != unsafe { nil } && ctrl.fun_ctrl_weights != unsafe { nil }
		&& ctrl.fun_control_129 != unsafe { nil } {
		mut any_fun_w := false
		for wv in ctrl.block_weights {
			if wv != 0.0 {
				any_fun_w = true
				break
			}
		}
		if any_fun_w {
			if kv_cond.d_txt_embed == unsafe { nil }
				|| (bsz == 2 && kv_uncond.d_txt_embed == unsafe { nil }) {
				return error('gpu_qwen_dit: Fun-ControlNet requires cached kv.d_txt_embed')
			}
			fpos_ok := kv_cond.d_fun_joint_pos != unsafe { nil } && kv_cond.fun_pos_cond == cond_len
				&& kv_cond.fun_pos_lat_h == lat_h && kv_cond.fun_pos_lat_w == lat_w
				&& kv_cond.fun_pos_patch == cfg.patch_size
			if !fpos_ok {
				if kv_cond.d_fun_joint_pos != unsafe { nil } {
					core.sync_stream_log(stream, 'qwen_dit_forward_core.fun_pos_realloc')
					cuda.free_device(kv_cond.d_fun_joint_pos)
					kv_cond.d_fun_joint_pos = unsafe { nil }
				}
				txt_pos_fun := qwen_dit_build_txt_pos(cfg.arch, cond_len)
				img_pos_fun := qwen_dit_build_img_pos(cfg.arch, cond_len, ph, pw)
				mut joint_pos := []int{cap: txt_pos_fun.len + img_pos_fun.len}
				joint_pos << txt_pos_fun
				joint_pos << img_pos_fun
				kv_cond.d_fun_joint_pos = qwen_dit_upload_pos_3d(joint_pos, stream)!
				kv_cond.fun_pos_cond = cond_len
				kv_cond.fun_pos_lat_h = lat_h
				kv_cond.fun_pos_lat_w = lat_w
				kv_cond.fun_pos_patch = cfg.patch_size
			}
			kv_cond.fun_scope.reset()
			mut cn_w := unsafe { ctrl.fun_ctrl_weights }
			f_scale_msa := d_mods
			f_gate_msa := d_gates_tanh
			f_scale_mlp := gpu_weights.gpu_ptr_add(d_mods, u64(2 * h * 2))
			f_gate_mlp := gpu_weights.gpu_ptr_add(d_gates_tanh, u64(h * 2))
			fun_hints_b0 = qwen21_fun_forward_control(mut cn_w, mut kv_cond.fun_tc, cfg,
				kv_cond.d_txt_embed, kv_cond.scratch.d_x, ctrl.fun_control_129, f_scale_msa,
				f_gate_msa, f_scale_mlp, f_gate_mlp, kv_cond.d_fun_joint_pos, cond_len, img_len,
				kv_cond.attn_backend, kv_cond.use_hadamard, loras, mut kv_cond.fun_scope, stream)!
			if bsz == 2 {
				fun_hints_b1 = qwen21_fun_forward_control(mut cn_w, mut kv_cond.fun_tc, cfg,
					kv_uncond.d_txt_embed, gpu_weights.gpu_ptr_add(kv_cond.scratch.d_x, img_tok_bytes),
					ctrl.fun_control_129, f_scale_msa, f_gate_msa, f_scale_mlp, f_gate_mlp,
					kv_cond.d_fun_joint_pos, cond_len, img_len, kv_cond.attn_backend,
					kv_cond.use_hadamard, loras, mut kv_cond.fun_scope, stream)!
			}
			has_fun_hints = true
		}
	}

	mut cur_ptr := kv_cond.scratch.d_x
	mut nxt_ptr := kv_cond.scratch.d_x_next
	mut v21_norm_ready := false
	mut nq_keys := []string{len: 1}
	mut nk_keys := []string{len: 1}
	for l := 0; l < cfg.num_layers; l++ {
		prefix := qwen_dit_layer_prefix(l)
		shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, has_mlp_mod := qwen_dit_resolve_block_mod_chunks(mut dit_weights,
			mut kv_cond.tc, cfg, l, d_t_silu, d_mods, d_gates_tanh, d_blk_mods, blk_mod_cap,
			loras, stream)!

		if is_v21 {
			if !v21_norm_ready {
				qwen_dit_ln_scale_bf16(cur_ptr, scale_msa, d_norm_tmp, d_norm, rows, h, eps,
					stream)!
			}
			v21_norm_ready = false
		} else {
			qwen_dit_rms_modulate_bf16(cur_ptr, shift_msa, scale_msa, d_norm_tmp, d_norm, rows,
				h, eps, stream)!
		}

		d_k_cond_all := if bsz == 2 { kv_cond.d_k_b2_all } else { kv_cond.d_k_all }
		d_v_cond_all := if bsz == 2 { kv_cond.d_v_b2_all } else { kv_cond.d_v_all }
		d_k_cond_img := gpu_weights.gpu_ptr_add(d_k_cond_all, pref_bytes)
		d_v_cond_img := gpu_weights.gpu_ptr_add(d_v_cond_all, pref_bytes)
		d_k_dst := if bsz == 2 { kv_cond.scratch.d_k_pair } else { d_k_cond_img }
		d_v_dst := if bsz == 2 { kv_cond.scratch.d_v_pair } else { d_v_cond_img }

		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, qwen_dit_block_keys(cfg.arch, l,
			'to_q'), d_norm, d_q, rows, h, h, loras, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, qwen_dit_block_keys(cfg.arch, l,
			'to_k'), d_norm, d_k_dst, rows, h, h, loras, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, qwen_dit_block_keys(cfg.arch, l,
			'to_v'), d_norm, d_v_dst, rows, h, h, loras, stream)!

		nq_keys[0] = qwen_dit_norm_q_key(prefix)
		nk_keys[0] = qwen_dit_norm_k_key(prefix)
		d_nq := kv_cond.tc.get_bf16(&dit_weights, nq_keys, stream)!
		d_nk := kv_cond.tc.get_bf16(&dit_weights, nk_keys, stream)!
		qwen_dit_checked_ok(cuda.diff_rmsnorm_per_head_bf16(d_q, d_nq, rows, n_h, hd, eps,
			stream), 'qwen_dit.img_norm_q')!
		qwen_dit_checked_ok(cuda.diff_rmsnorm_per_head_bf16(d_k_dst, d_nk, rows, n_h, hd,
			eps, stream), 'qwen_dit.img_norm_k')!

		if is_v21 {
			gpu_weights.mrope_3d_interleaved_bf16(d_q, unsafe { &int(d_img_pos_use) }, rows, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
			gpu_weights.mrope_3d_interleaved_bf16(d_k_dst, unsafe { &int(d_img_pos_use) }, rows, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
		} else {
			gpu_weights.mrope_3d_bf16(d_q, unsafe { &int(d_img_pos_use) }, rows, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
			gpu_weights.mrope_3d_bf16(d_k_dst, unsafe { &int(d_img_pos_use) }, rows, n_h, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta,
				stream)!
		}

		if bsz == 2 {
			// Seed layer l's prefix K/V into the single shared layer buffer (D2D, CUDA Graph safe).
			qwen_dit_checked_ok(cuda.memcpy_async(d_k_cond_all, kv_cond.k_prefix[l], pref_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'qwen_dit.seed_b2_kc')!
			qwen_dit_checked_ok(cuda.memcpy_async(d_v_cond_all, kv_cond.v_prefix[l], pref_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'qwen_dit.seed_b2_vc')!
			qwen_dit_checked_ok(cuda.memcpy_async(gpu_weights.gpu_ptr_add(d_k_cond_all, kv_batch_bytes),
				kv_uncond.k_prefix[l], pref_bytes, cuda.cuda_memcpy_device_to_device, stream),
				'qwen_dit.seed_b2_ku')!
			qwen_dit_checked_ok(cuda.memcpy_async(gpu_weights.gpu_ptr_add(d_v_cond_all, kv_batch_bytes),
				kv_uncond.v_prefix[l], pref_bytes, cuda.cuda_memcpy_device_to_device, stream),
				'qwen_dit.seed_b2_vu')!
			d_v_unc_all := gpu_weights.gpu_ptr_add(d_v_cond_all, kv_batch_bytes)
			d_v_unc_img := gpu_weights.gpu_ptr_add(d_v_unc_all, pref_bytes)
			qwen_dit_checked_ok(cuda.diff_scatter_kv_pair_bf16(d_k_cond_all, d_v_cond_all,
				d_k_dst, d_v_dst, gpu_weights.gpu_ptr_add(d_k_dst, img_tok_bytes), gpu_weights.gpu_ptr_add(d_v_dst,
					img_tok_bytes), i64(pref_bytes / 2), i64((kv_batch_bytes + pref_bytes) / 2),
				i64(img_tok_bytes / 2), stream), 'qwen_dit.scatter_kv_pair')!
			if kv_cond.pag_perturb_blk == l {
				// PAG identity-attention perturbation: A * V = I * V = V for image tokens.
				qwen_dit_checked_ok(cuda.memcpy_async(d_attn, d_v_cond_img, img_tok_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'qwen_dit.pag_id_cond')!
				qwen_dit_checked_ok(cuda.memcpy_async(gpu_weights.gpu_ptr_add(d_attn, img_tok_bytes),
					d_v_unc_img, img_tok_bytes, cuda.cuda_memcpy_device_to_device, stream),
					'qwen_dit.pag_id_unc')!
			} else {
				qwen_dit_sdpa_dispatch_batched(d_q, d_k_cond_all, d_v_cond_all, d_attn, 2,
					img_len, kv_total, n_h, hd, cond_len, sm_scale, kv_cond.attn_backend,
					kv_cond.use_hadamard, img_tok_bytes, kv_batch_bytes, stream)!
			}
		} else {
			if kv_cond.pag_perturb_blk == l {
				qwen_dit_checked_ok(cuda.memcpy_async(d_attn, d_v_cond_img, img_tok_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'qwen_dit.pag_id_cond')!
			} else {
				qwen_dit_checked_ok(cuda.memcpy_async(d_k_cond_all, kv_cond.k_prefix[l],
					pref_bytes, cuda.cuda_memcpy_device_to_device, stream), 'qwen_dit.seed_kp')!
				qwen_dit_checked_ok(cuda.memcpy_async(d_v_cond_all, kv_cond.v_prefix[l],
					pref_bytes, cuda.cuda_memcpy_device_to_device, stream), 'qwen_dit.seed_vp')!
				qwen_dit_sdpa_dispatch(d_q, d_k_cond_all, d_v_cond_all, d_attn, img_len,
					kv_total, n_h, hd, cond_len, sm_scale, kv_cond.attn_backend,
					kv_cond.use_hadamard, stream)!
			}
		}
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, qwen_dit_block_keys(cfg.arch, l,
			'to_out'), d_attn, d_proj, rows, h, h, loras, stream)!

		if is_v21 {
			// Fused attention residual + MLP LayerNorm modulation.
			qwen_dit_gated_res_ln_scale_bf16(cur_ptr, d_proj, gate_msa, scale_mlp, nxt_ptr,
				d_norm, d_norm_tmp, rows, h, eps, stream)!
			cur_ptr, nxt_ptr = nxt_ptr, cur_ptr
		} else {
			gpu_weights.gated_residual_bf16(cur_ptr, d_proj, gate_msa, nxt_ptr, rows, h, stream)!
			cur_ptr, nxt_ptr = nxt_ptr, cur_ptr
			if has_mlp_mod {
				qwen_dit_rms_modulate_bf16(cur_ptr, shift_mlp, scale_mlp, d_norm_tmp, d_norm,
					rows, h, eps, stream)!
			} else {
				qwen_dit_checked_ok(cuda.diff_rmsnorm_bf16(cur_ptr, unsafe { nil },
					unsafe { nil }, unsafe { nil }, d_norm, rows, h, eps, 0, stream),
					'qwen_dit.img_norm2')!
			}
		}
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, qwen_dit_block_keys(cfg.arch, l,
			'mlp_gate'), d_norm, d_g, rows, h, inter, loras, stream)!
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, qwen_dit_block_keys(cfg.arch, l,
			'mlp_proj'), d_norm, d_p, rows, h, inter, loras, stream)!
		qwen_dit_checked_ok(cuda.diff_swiglu_bf16(d_g, d_p, d_act, rows, inter, 0, stream),
			'qwen_dit.img_swiglu')!
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, qwen_dit_block_keys(cfg.arch, l,
			'mlp_out'), d_act, d_proj, rows, inter, h, loras, stream)!

		// Determine whether ControlNet adds a non-zero residual after this layer.
		mut has_layer_ctrl := false
		mut ctrl_res_ptr := voidptr(unsafe { nil })
		mut ctrl_res_ptr_b1 := voidptr(unsafe { nil })
		mut ctrl_w := f32(0.0)
		if has_fun_hints && l < fun_hints_b0.len && fun_hints_b0[l] != unsafe { nil } {
			if l >= ctrl.block_weights.len {
				return error('gpu_qwen_dit: missing Fun-ControlNet block_weights[${l}] (len=${ctrl.block_weights.len})')
			}
			ctrl_w = ctrl.block_weights[l]
			if !core.is_finite_f32(ctrl_w) {
				return error('gpu_qwen_dit: non-finite Fun-ControlNet block_weights[${l}]=${ctrl_w}')
			}
			if ctrl_w != 0.0 {
				ctrl_res_ptr = fun_hints_b0[l]
				ctrl_res_ptr_b1 = if bsz == 2 && l < fun_hints_b1.len {
					fun_hints_b1[l]
				} else {
					ctrl_res_ptr
				}
				has_layer_ctrl = true
			}
		} else if ctrl != unsafe { nil } && l < ctrl.block_residuals.len {
			ctrl_res_ptr = ctrl.block_residuals[l]
			ctrl_res_ptr_b1 = ctrl_res_ptr
			if ctrl_res_ptr != unsafe { nil } {
				if l >= ctrl.block_weights.len {
					return error('gpu_qwen_dit: missing ControlNet block_weights[${l}] (len=${ctrl.block_weights.len})')
				}
				ctrl_w = ctrl.block_weights[l]
				if !core.is_finite_f32(ctrl_w) {
					return error('gpu_qwen_dit: non-finite ControlNet block_weights[${l}]=${ctrl_w}')
				}
				has_layer_ctrl = ctrl_w != 0.0
			}
		}

		if is_v21 && !has_layer_ctrl {
			if l + 1 < cfg.num_layers {
				// Fuse MLP residual with next layer's shared attention LayerNorm modulation.
				qwen_dit_gated_res_ln_scale_bf16(cur_ptr, d_proj, gate_mlp, scale_msa,
					nxt_ptr, d_norm, d_norm_tmp, rows, h, eps, stream)!
				v21_norm_ready = true
			} else {
				// Fuse final MLP residual directly with norm_out LayerNorm modulation.
				// Write norm_out into d_norm (distinct from d_proj to satisfy __restrict__).
				qwen_dit_gated_res_ln_scale_bf16(cur_ptr, d_proj, gate_mlp, d_out_scale,
					nxt_ptr, d_norm, d_norm_tmp, rows, h, eps, stream)!
				v21_norm_ready = true
			}
			cur_ptr, nxt_ptr = nxt_ptr, cur_ptr
		} else {
			gpu_weights.gated_residual_bf16(cur_ptr, d_proj, gate_mlp, nxt_ptr, rows, h, stream)!
			cur_ptr, nxt_ptr = nxt_ptr, cur_ptr
			if has_layer_ctrl {
				qwen_dit_checked_ok(cuda.diff_add_bias_bf16(cur_ptr, ctrl_res_ptr, nxt_ptr,
					img_len, h, 0, ctrl_w, stream), 'qwen_dit.controlnet_add')!
				if bsz == 2 {
					qwen_dit_checked_ok(cuda.diff_add_bias_bf16(gpu_weights.gpu_ptr_add(cur_ptr,
						img_tok_bytes), ctrl_res_ptr_b1, gpu_weights.gpu_ptr_add(nxt_ptr, img_tok_bytes),
						img_len, h, 0, ctrl_w, stream), 'qwen_dit.controlnet_add_unc')!
				}
				cur_ptr, nxt_ptr = nxt_ptr, cur_ptr
			}
		}
	}

	// Final AdaLayerNormContinuous (scale-only):
	// out_scale = norm_out.linear(silu(temb)); out = proj_out((1 + out_scale) * norm(x)).
	if is_v21 {
		if !v21_norm_ready {
			qwen_dit_ln_scale_bf16(cur_ptr, d_out_scale, d_norm_tmp, d_proj, rows, h, eps,
				stream)!
		}
	} else {
		qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, ['norm_out.linear'], d_t_silu,
			d_out_scale, 1, h, h, loras, stream)!
		qwen_dit_checked_ok(cuda.diff_rmsnorm_bf16(cur_ptr, unsafe { nil }, unsafe { nil },
			unsafe { nil }, d_norm_tmp, rows, h, eps, 0, stream), 'norm_out.rmsnorm')!
		qwen_dit_checked_ok(cuda.diff_gated_residual_bf16(d_norm_tmp, d_norm_tmp, d_out_scale,
			d_proj, rows, h, stream), 'norm_out.scale')!
	}
	d_final_norm := if is_v21 && v21_norm_ready { d_norm } else { d_proj }
	qwen_dit_linear_bf16(mut dit_weights, mut kv_cond.tc, ['proj_out'], d_final_norm,
		d_out_patches, rows, h, out_p, loras, stream)!
	qwen_dit_unpatchify_device(d_out_patches, d_out_lat_bf16, cfg.out_channels, pw, ph, ps,
		stream)!
	if bsz == 2 {
		d_out_patches_unc := gpu_weights.gpu_ptr_add(d_out_patches, out_patch_bytes_one)
		d_out_lat_unc := gpu_weights.gpu_ptr_add(d_out_lat_bf16, out_lat_bytes_one)
		qwen_dit_unpatchify_device(d_out_patches_unc, d_out_lat_unc, cfg.out_channels, pw, ph,
			ps, stream)!
	}
	total_out_lat := out_lat_elems * i64(bsz)
	if defer_finite_flush || skip_sinu {
		gpu_weights.check_finite_bf16_accum(d_out_lat_bf16, total_out_lat, d_nonfinite, stream)!
	} else {
		gpu_weights.assert_finite_bf16(d_out_lat_bf16, total_out_lat, d_nonfinite, stream)!
	}
	qwen_dit_checked_ok(cuda.diff_cast_bf16_f32(d_out_lat_bf16, d_cond_vel_out, out_lat_elems, 0,
		stream), 'cast_vel_bf16_to_f32')!
	if bsz == 2 {
		d_out_lat_unc := gpu_weights.gpu_ptr_add(d_out_lat_bf16, out_lat_bytes_one)
		qwen_dit_checked_ok(cuda.diff_cast_bf16_f32(d_out_lat_unc, d_uncond_vel_out,
			out_lat_elems, 0, stream), 'cast_vel_unc_bf16_to_f32')!
	}
}
