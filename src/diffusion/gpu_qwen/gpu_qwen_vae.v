// Full-graph GPU AutoencoderKLQwenImage21 (and Qwen-Image v1) VAE encode/decode
// over exact named safetensors weights (2D 4D or causal 5D T=1 sliced), supporting
// BF16/F16/F32 tensors, RMSNorm2D (.gamma) and GroupNorm, residual blocks with
// optional shortcut/time_conv, single-head spatial mid-block attention (including
// c > 256 via cuBLAS BF16 GEMM), upsample/downsample stages, and tiled blending.
module gpu_qwen

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_weights

const qvae_default_tile_lat = 64
const qvae_default_overlap_lat = 8
const qvae_max_single_tile_lat_area = 4096

struct QvaeConvView {
	weight    voidptr
	bias      voidptr
	free_w    bool
	free_bias bool
	c_out     int
	c_in      int
	kh        int
	kw        int
	stream    cuda.Stream
}

fn (c &QvaeConvView) free() {
	if (c.free_w && c.weight != unsafe { nil }) || (c.free_bias && c.bias != unsafe { nil }) {
		if c.stream != unsafe { nil } {
			core.sync_stream_log(c.stream, 'QvaeConvView.free')
		}
	}
	if c.free_w && c.weight != unsafe { nil } {
		cuda.free_device(c.weight)
	}
	if c.free_bias && c.bias != unsafe { nil } {
		cuda.free_device(c.bias)
	}
}

struct QvaeNormView {
	gamma     voidptr
	beta      voidptr
	free_g    bool
	free_b    bool
	is_rms    bool
	num_group int
	stream    cuda.Stream
}

fn (n &QvaeNormView) free() {
	if (n.free_g && n.gamma != unsafe { nil }) || (n.free_b && n.beta != unsafe { nil }) {
		if n.stream != unsafe { nil } {
			core.sync_stream_log(n.stream, 'QvaeNormView.free')
		}
	}
	if n.free_g && n.gamma != unsafe { nil } {
		cuda.free_device(n.gamma)
	}
	if n.free_b && n.beta != unsafe { nil } {
		cuda.free_device(n.beta)
	}
}

fn qvae_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

struct QvaeBufSlot {
mut:
	ptr    voidptr
	cap    u64
	stream cuda.Stream
}

fn (mut s QvaeBufSlot) ensure(bytes u64) !voidptr {
	if bytes == 0 {
		return unsafe { nil }
	}
	if s.ptr != unsafe { nil } && s.cap >= bytes {
		return s.ptr
	}
	if s.ptr != unsafe { nil } {
		if s.stream != unsafe { nil } {
			core.sync_stream_log(s.stream, 'QvaeBufSlot.ensure')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
	p := cuda.malloc_device(bytes)!
	s.ptr = p
	s.cap = bytes
	return p
}

fn (mut s QvaeBufSlot) free() {
	if s.ptr != unsafe { nil } {
		if s.stream != unsafe { nil } {
			core.sync_stream_log(s.stream, 'QvaeBufSlot.free')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
}

pub struct QvaeScratch {
pub mut:
	ping        QvaeBufSlot
	pong        QvaeBufSlot
	n1          QvaeBufSlot
	c1          QvaeBufSlot
	n2          QvaeBufSlot
	c2          QvaeBufSlot
	skip        QvaeBufSlot
	tc          QvaeBufSlot
	attn_qkv    QvaeBufSlot
	attn_q      QvaeBufSlot
	attn_k      QvaeBufSlot
	attn_v      QvaeBufSlot
	attn_q_hwc  QvaeBufSlot
	attn_k_hwc  QvaeBufSlot
	attn_v_hwc  QvaeBufSlot
	attn_hwc    QvaeBufSlot
	attn_chw    QvaeBufSlot
	attn_scores QvaeBufSlot
	attn_probs  QvaeBufSlot
}

fn (mut sc QvaeScratch) slot_ensure(idx int, bytes u64) !voidptr {
	if idx == 0 {
		return sc.ping.ensure(bytes)
	}
	return sc.pong.ensure(bytes)
}

pub fn (mut sc QvaeScratch) slot_ptr(idx int) voidptr {
	if idx == 0 {
		return sc.ping.ptr
	}
	return sc.pong.ptr
}

fn (mut sc QvaeScratch) set_stream(stream cuda.Stream) {
	mut slots := [&sc.ping, &sc.pong, &sc.n1, &sc.c1, &sc.n2, &sc.c2, &sc.skip, &sc.tc,
		&sc.attn_qkv, &sc.attn_q, &sc.attn_k, &sc.attn_v, &sc.attn_q_hwc, &sc.attn_k_hwc,
		&sc.attn_v_hwc, &sc.attn_hwc, &sc.attn_chw, &sc.attn_scores, &sc.attn_probs]
	for mut s in slots {
		s.stream = stream
	}
}

pub fn (mut sc QvaeScratch) free() {
	sc.ping.free()
	sc.pong.free()
	sc.n1.free()
	sc.c1.free()
	sc.n2.free()
	sc.c2.free()
	sc.skip.free()
	sc.tc.free()
	sc.attn_qkv.free()
	sc.attn_q.free()
	sc.attn_k.free()
	sc.attn_v.free()
	sc.attn_q_hwc.free()
	sc.attn_k_hwc.free()
	sc.attn_v_hwc.free()
	sc.attn_hwc.free()
	sc.attn_chw.free()
	sc.attn_scores.free()
	sc.attn_probs.free()
}

fn qvae_check_rc(rc int, label string) ! {
	if rc != 0 {
		return error('gpu_qwen_vae: ${label} failed rc=${rc}')
	}
}

fn qvae_elem_count(buf &gpu_weights.GpuTensorBuf) !i64 {
	if buf.shape.len == 0 {
		return error('gpu_qwen_vae: tensor ${buf.name} has empty shape')
	}
	mut total := i64(1)
	for d in buf.shape {
		if d <= 0 {
			return error('gpu_qwen_vae: tensor ${buf.name} invalid dim ${d} in ${buf.shape}')
		}
		if total > max_i64 / d {
			return error('gpu_qwen_vae: tensor ${buf.name} element count overflow')
		}
		total *= d
	}
	return total
}

fn qvae_pick_num_groups(c int) int {
	if c % 32 == 0 {
		return 32
	}
	mut g := if c < 32 { c } else { 32 }
	for g > 1 {
		if c % g == 0 {
			return g
		}
		g--
	}
	return 1
}

fn qvae_d2h_bf16_f32(dev_ptr voidptr, elems i64, stream cuda.Stream) ![]f32 {
	f32_bytes := core.checked_mul_u64(u64(elems), u64(sizeof(f32)))!
	d_f32 := cuda.malloc_device(f32_bytes)!
	defer {
		cuda.free_device(d_f32)
	}
	rc_cast := cuda.diff_cast_bf16_f32(dev_ptr, d_f32, elems, 0, stream)
	qvae_check_rc(rc_cast, 'diff_cast_bf16_f32(output)')!
	rc_sync := cuda.stream_synchronize(stream)
	qvae_check_rc(rc_sync, 'stream_synchronize(output)')!
	mut out := []f32{len: int(elems)}
	rc_d2h := cuda.memcpy_sync(unsafe { voidptr(out.data) }, d_f32, f32_bytes,
		cuda.cuda_memcpy_device_to_host)
	qvae_check_rc(rc_d2h, 'D2H FP32 copy')!
	cpu_arch_te.assert_all_finite_f32(out, 'gpu_qwen_vae_output')!
	return out
}

fn qvae_to_bf16_device(buf &gpu_weights.GpuTensorBuf, stream cuda.Stream) !(voidptr, bool) {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_qwen_vae: tensor ${buf.name} dev_ptr is nil')
	}
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr, false
	}
	elems := qvae_elem_count(buf)!
	bf16_bytes := core.checked_mul_u64(u64(elems), u64(2))!
	d_out := cuda.malloc_device(bf16_bytes)!
	match dt {
		'F16', 'FP16', 'FLOAT16' {
			rc := cuda.diff_cast_bf16_f16(buf.dev_ptr, d_out, elems, 1, stream)
			if rc != 0 {
				cuda.free_device(d_out)
				return error('gpu_qwen_vae: F16->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out, true
		}
		'F32', 'FLOAT32' {
			rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_out, elems, 1, stream)
			if rc != 0 {
				cuda.free_device(d_out)
				return error('gpu_qwen_vae: F32->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out, true
		}
		else {
			cuda.free_device(d_out)
			return error('gpu_qwen_vae: unsupported dtype ${buf.dtype} for ${buf.name}')
		}
	}
}

// qvae_slice_5d_last_t_bf16 extracts the causal last-frame temporal slice
// t = kt - 1 from a 5D [c_out, c_in, kt, kh, kw] tensor into BF16 [c_out, c_in, kh, kw]
// purely on GPU via cuda.memcpy_2d_async (zero D2H+H2D round-trip).
fn qvae_slice_5d_last_t_bf16(buf &gpu_weights.GpuTensorBuf, c_out int, c_in int, kt int, kh int, kw int, stream cuda.Stream) !(voidptr, bool) {
	if kt == 1 {
		// Contiguous in memory: identical layout to [c_out, c_in, kh, kw].
		return qvae_to_bf16_device(buf, stream)
	}
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_qwen_vae: tensor ${buf.name} dev_ptr is nil')
	}
	dt := buf.dtype.trim_space().to_upper()
	elem_bytes := gpu_weights.gpu_dtype_byte_size(dt)!
	spatial := core.checked_mul_u64(u64(kh), u64(kw))!
	rows := core.checked_mul_u64(u64(c_out), u64(c_in))!
	row_slice_bytes := core.checked_mul_u64(spatial, elem_bytes)!
	src_pitch := core.checked_mul_u64(u64(kt), row_slice_bytes)!
	src_offset := core.checked_mul_u64(u64(kt - 1), row_slice_bytes)!
	slice_raw_bytes := core.checked_mul_u64(rows, row_slice_bytes)!
	src_ptr := gpu_weights.gpu_ptr_add(buf.dev_ptr, src_offset)
	out_elems := core.checked_mul_u64(rows, spatial)!
	out_bf16_bytes := core.checked_mul_u64(out_elems, u64(2))!

	d_slice := cuda.malloc_device(slice_raw_bytes)!
	rc_cp := cuda.memcpy_2d_async(d_slice, row_slice_bytes, src_ptr, src_pitch,
		row_slice_bytes, rows, cuda.cuda_memcpy_device_to_device, stream)
	if rc_cp != 0 {
		cuda.free_device(d_slice)
		return error('gpu_qwen_vae: GPU 5D last-t slice failed for ${buf.name} rc=${rc_cp}')
	}
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return d_slice, true
	}
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae.slice_5d_last_t_bf16.d_slice')
		cuda.free_device(d_slice)
	}
	d_out := cuda.malloc_device(out_bf16_bytes)!
	match dt {
		'F16', 'FP16', 'FLOAT16' {
			rc := cuda.diff_cast_bf16_f16(d_slice, d_out, i64(out_elems), 1, stream)
			if rc != 0 {
				cuda.free_device(d_out)
				return error('gpu_qwen_vae: 5D F16->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out, true
		}
		'F32', 'FLOAT32' {
			rc := cuda.diff_cast_bf16_f32(d_slice, d_out, i64(out_elems), 1, stream)
			if rc != 0 {
				cuda.free_device(d_out)
				return error('gpu_qwen_vae: 5D F32->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out, true
		}
		else {
			cuda.free_device(d_out)
			return error('gpu_qwen_vae: unsupported 5D dtype ${buf.dtype} for ${buf.name}')
		}
	}
}

fn qvae_to_bf16_cached(mut w gpu_weights.GpuModelWeights, buf &gpu_weights.GpuTensorBuf, stream cuda.Stream) !(voidptr, bool) {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_qwen_vae: tensor ${buf.name} dev_ptr is nil')
	}
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr, false
	}
	elems := qvae_elem_count(buf)!
	return gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, buf, false, u64(elems), buf.name,
		stream)!, false
}

fn qvae_slice_5d_last_t_bf16_cached(mut w gpu_weights.GpuModelWeights, buf &gpu_weights.GpuTensorBuf, c_out int, c_in int, kt int, kh int, kw int, stream cuda.Stream) !(voidptr, bool) {
	if kt == 1 {
		return qvae_to_bf16_cached(mut w, buf, stream)
	}
	out_elems := core.checked_mul_u64(core.checked_mul_u64(u64(c_out), u64(c_in))!, core.checked_mul_u64(u64(kh),
		u64(kw))!)!
	out_bytes := core.checked_mul_u64(out_elems, u64(2))!
	ckey := '${buf.name}#last_t'
	if cached := w.bf16_cache[ckey] {
		if cached.dev_ptr != unsafe { nil } && cached.bytes >= out_bytes {
			return cached.dev_ptr, false
		}
	}
	d_out, _ := qvae_slice_5d_last_t_bf16(buf, c_out, c_in, kt, kh, kw, stream)!
	if w.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		w.fp8_stream = stream
	}
	if old := w.bf16_cache[ckey] {
		if old.dev_ptr != unsafe { nil } {
			core.sync_stream_log(stream, 'gpu_qwen_vae.bf16_cache.grow_5d')
			cuda.free_device(old.dev_ptr)
			if w.total_vram_bytes >= old.bytes {
				w.total_vram_bytes -= old.bytes
			}
		}
	}
	w.bf16_cache[ckey] = gpu_weights.GpuTensorBuf{
		name:    ckey
		dev_ptr: d_out
		bytes:   out_bytes
		dtype:   'BF16'
		shape:   [i64(c_out), i64(c_in), i64(kh), i64(kw)]
	}
	w.total_vram_bytes = core.checked_add_u64(w.total_vram_bytes, out_bytes) or { w.total_vram_bytes }
	return d_out, false
}

fn qvae_resolve_conv_cached(mut w gpu_weights.GpuModelWeights, base_key string, stream cuda.Stream) !QvaeConvView {
	w_key := '${base_key}.weight'
	w_buf := w.dense_tensors[w_key] or { return error('gpu_qwen_vae: missing ${w_key}') }
	mut c_out, mut c_in, mut kh, mut kw := 0, 0, 0, 0
	mut d_w := voidptr(unsafe { nil })
	if w_buf.shape.len == 4 {
		c_out, c_in, kh, kw = int(w_buf.shape[0]), int(w_buf.shape[1]), int(w_buf.shape[2]), int(w_buf.shape[3])
		d_w, _ = qvae_to_bf16_cached(mut w, &w_buf, stream)!
	} else if w_buf.shape.len == 5 {
		c_out, c_in, kh, kw = int(w_buf.shape[0]), int(w_buf.shape[1]), int(w_buf.shape[3]), int(w_buf.shape[4])
		kt := int(w_buf.shape[2])
		if kt <= 0 || kh <= 0 || kw <= 0 {
			return error('gpu_qwen_vae: invalid 5D shape ${w_buf.shape} for ${w_key}')
		}
		d_w, _ = qvae_slice_5d_last_t_bf16_cached(mut w, &w_buf, c_out, c_in, kt, kh, kw,
			stream)!
	} else {
		return error('gpu_qwen_vae: conv ${w_key} must be 4D/5D, got ${w_buf.shape}')
	}
	if c_out <= 0 || c_in <= 0 || kh <= 0 || kw <= 0 {
		return error('gpu_qwen_vae: non-positive conv dims for ${w_key}: ${w_buf.shape}')
	}
	mut d_bias := voidptr(unsafe { nil })
	if b_buf := w.dense_tensors['${base_key}.bias'] {
		if qvae_elem_count(&b_buf)! != i64(c_out) {
			return error('gpu_qwen_vae: conv bias ${base_key}.bias len != ${c_out}')
		}
		d_bias, _ = qvae_to_bf16_cached(mut w, &b_buf, stream)!
	}
	return QvaeConvView{
		weight: d_w
		bias:   d_bias
		c_out:  c_out
		c_in:   c_in
		kh:     kh
		kw:     kw
		stream: stream
	}
}

fn qvae_resolve_conv(w &gpu_weights.GpuModelWeights, base_key string, stream cuda.Stream) !QvaeConvView {
	w_key := '${base_key}.weight'
	w_buf := w.dense_tensors[w_key] or {
		return error('gpu_qwen_vae: missing required conv weight ${w_key}')
	}
	mut c_out := 0
	mut c_in := 0
	mut kh := 0
	mut kw := 0
	mut d_w := voidptr(unsafe { nil })
	mut free_w := false

	if w_buf.shape.len == 4 {
		c_out, c_in, kh, kw = int(w_buf.shape[0]), int(w_buf.shape[1]), int(w_buf.shape[2]), int(w_buf.shape[3])
		if cached := w.bf16_cache[w_key] {
			d_w = cached.dev_ptr
		}
		if d_w == unsafe { nil } {
			ptr, mf := qvae_to_bf16_device(&w_buf, stream)!
			d_w = ptr
			free_w = mf
		}
	} else if w_buf.shape.len == 5 {
		c_out, c_in, kh, kw = int(w_buf.shape[0]), int(w_buf.shape[1]), int(w_buf.shape[3]), int(w_buf.shape[4])
		kt := int(w_buf.shape[2])
		if kt <= 0 || kh <= 0 || kw <= 0 {
			return error('gpu_qwen_vae: invalid 5D conv kernel shape ${w_buf.shape} for ${w_key}')
		}
		ckey := if kt == 1 { w_key } else { '${w_key}#last_t' }
		if cached := w.bf16_cache[ckey] {
			d_w = cached.dev_ptr
		}
		if d_w == unsafe { nil } {
			ptr, mf := qvae_slice_5d_last_t_bf16(&w_buf, c_out, c_in, kt, kh, kw, stream)!
			d_w = ptr
			free_w = mf
		}
	} else {
		return error('gpu_qwen_vae: conv ${w_key} must be 4D or 5D, got shape ${w_buf.shape}')
	}
	mut conv_ok := false
	defer {
		if !conv_ok && free_w && d_w != unsafe { nil } {
			if stream != unsafe { nil } {
				core.sync_stream_log(stream, 'qvae_resolve_conv.err_d_w')
			}
			cuda.free_device(d_w)
		}
	}
	if c_out <= 0 || c_in <= 0 || kh <= 0 || kw <= 0 {
		return error('gpu_qwen_vae: non-positive conv dims for ${w_key}: ${w_buf.shape}')
	}

	mut d_bias := voidptr(unsafe { nil })
	mut free_bias := false
	b_key := '${base_key}.bias'
	if b_buf := w.dense_tensors[b_key] {
		b_elems := qvae_elem_count(&b_buf)!
		if b_elems != i64(c_out) {
			return error('gpu_qwen_vae: conv bias ${b_key} len mismatch: got ${b_elems}, expected ${c_out}')
		}
		bp, bm := qvae_to_bf16_device(&b_buf, stream)!
		d_bias = bp
		free_bias = bm
	}
	conv_ok = true
	return QvaeConvView{
		weight:    d_w
		bias:      d_bias
		free_w:    free_w
		free_bias: free_bias
		c_out:     c_out
		c_in:      c_in
		kh:        kh
		kw:        kw
		stream:    stream
	}
}

fn qvae_resolve_norm_cached(mut w gpu_weights.GpuModelWeights, base_key string, expected_c int, cfg &cpu_arch.QwenVaeConfig, stream cuda.Stream) !QvaeNormView {
	if g_buf := w.dense_tensors['${base_key}.gamma'] {
		if qvae_elem_count(&g_buf)! != i64(expected_c) {
			return error('gpu_qwen_vae: norm ${base_key}.gamma elems != ${expected_c}')
		}
		gp, _ := qvae_to_bf16_cached(mut w, &g_buf, stream)!
		return QvaeNormView{ gamma: gp, is_rms: true, num_group: 1, stream: stream }
	}
	if w_buf := w.dense_tensors['${base_key}.weight'] {
		if qvae_elem_count(&w_buf)! != i64(expected_c) {
			return error('gpu_qwen_vae: norm ${base_key}.weight elems != ${expected_c}')
		}
		gp, _ := qvae_to_bf16_cached(mut w, &w_buf, stream)!
		if cfg.use_channel_rmsnorm {
			return QvaeNormView{ gamma: gp, is_rms: true, num_group: 1, stream: stream }
		}
		mut bp := voidptr(unsafe { nil })
		if b_buf := w.dense_tensors['${base_key}.bias'] {
			if qvae_elem_count(&b_buf)! != i64(expected_c) {
				return error('gpu_qwen_vae: norm ${base_key}.bias elems != ${expected_c}')
			}
			bp, _ = qvae_to_bf16_cached(mut w, &b_buf, stream)!
		}
		return QvaeNormView{ gamma: gp, beta: bp, num_group: qvae_pick_num_groups(expected_c), stream: stream }
	}
	return error('gpu_qwen_vae: missing required norm tensor ${base_key}.gamma or ${base_key}.weight')
}

fn qvae_resolve_norm(w &gpu_weights.GpuModelWeights, base_key string, expected_c int, cfg &cpu_arch.QwenVaeConfig, stream cuda.Stream) !QvaeNormView {
	if g_buf := w.dense_tensors['${base_key}.gamma'] {
		elems := qvae_elem_count(&g_buf)!
		if elems != i64(expected_c) {
			return error('gpu_qwen_vae: norm ${base_key}.gamma elems ${elems} != ${expected_c}')
		}
		if cached := w.bf16_cache['${base_key}.gamma'] {
			if cached.dev_ptr != unsafe { nil } {
				return QvaeNormView{ gamma: cached.dev_ptr, is_rms: true, num_group: 1, stream: stream }
			}
		}
		gp, gm := qvae_to_bf16_device(&g_buf, stream)!
		return QvaeNormView{
			gamma:     gp
			beta:      unsafe { nil }
			free_g:    gm
			free_b:    false
			is_rms:    true
			num_group: 1
			stream:    stream
		}
	}
	if w_buf := w.dense_tensors['${base_key}.weight'] {
		elems := qvae_elem_count(&w_buf)!
		if elems != i64(expected_c) {
			return error('gpu_qwen_vae: norm ${base_key}.weight elems ${elems} != ${expected_c}')
		}
		gp, gm := qvae_to_bf16_device(&w_buf, stream)!
		if cfg.use_channel_rmsnorm {
			return QvaeNormView{
				gamma:     gp
				beta:      unsafe { nil }
				free_g:    gm
				free_b:    false
				is_rms:    true
				num_group: 1
				stream:    stream
			}
		}
		mut bp := voidptr(unsafe { nil })
		mut bm := false
		if b_buf := w.dense_tensors['${base_key}.bias'] {
			b_elems := qvae_elem_count(&b_buf)!
			if b_elems != i64(expected_c) {
				if gm {
					cuda.free_device(gp)
				}
				return error('gpu_qwen_vae: norm ${base_key}.bias elems ${b_elems} != ${expected_c}')
			}
			bp_t, bm_t := qvae_to_bf16_device(&b_buf, stream) or {
				if gm {
					cuda.free_device(gp)
				}
				return err
			}
			bp = bp_t
			bm = bm_t
		}
		return QvaeNormView{
			gamma:     gp
			beta:      bp
			free_g:    gm
			free_b:    bm
			is_rms:    false
			num_group: qvae_pick_num_groups(expected_c)
			stream:    stream
		}
	}
	return error('gpu_qwen_vae: missing required norm tensor ${base_key}.gamma or ${base_key}.weight')
}

fn qvae_apply_norm(d_in voidptr, d_out voidptr, norm &QvaeNormView, c int, h int, w int, eps f32, apply_silu bool, d_nonfinite &int, stream cuda.Stream) ! {
	hw := h * w
	if norm.is_rms {
		gpu_weights.rmsnorm_2d_gamma_bf16_deferred(d_in, norm.gamma, d_out, 1, c, hw, eps, apply_silu,
			d_nonfinite, stream)!
	} else {
		gpu_weights.groupnorm_silu_bf16(d_in, norm.gamma, norm.beta, d_out, 1, c, hw, norm.num_group,
			eps, apply_silu, stream)!
	}
}

fn qvae_exec_conv_into(conv &QvaeConvView, base_key string, d_in voidptr, c_in int, h_in int, w_in int, stride_h int, stride_w int, mut slot QvaeBufSlot, stream cuda.Stream) !(voidptr, int, int, int) {
	if conv.c_in != c_in {
		return error('gpu_qwen_vae: conv ${base_key} c_in mismatch: got ${conv.c_in}, expected ${c_in}')
	}
	pad_h, pad_w := conv.kh / 2, conv.kw / 2
	h_out := (h_in + 2 * pad_h - conv.kh) / stride_h + 1
	w_out := (w_in + 2 * pad_w - conv.kw) / stride_w + 1
	if h_out <= 0 || w_out <= 0 {
		return error('gpu_qwen_vae: conv ${base_key} produced invalid output dims ${h_out}x${w_out}')
	}
	out_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(conv.c_out), core.checked_mul_u64(u64(h_out),
		u64(w_out))!)!, u64(2))!
	slot.stream = stream
	d_out := slot.ensure(out_bytes)!
	gpu_weights.conv2d_bf16(d_in, conv.weight, conv.bias, d_out, 1, c_in, h_in, w_in, conv.c_out,
		conv.kh, conv.kw, stride_h, stride_w, pad_h, pad_w, stream)!
	return d_out, conv.c_out, h_out, w_out
}

fn qvae_run_conv_into(w &gpu_weights.GpuModelWeights, base_key string, d_in voidptr, c_in int, h_in int, w_in int, stride_h int, stride_w int, mut slot QvaeBufSlot, stream cuda.Stream) !(voidptr, int, int, int) {
	conv := qvae_resolve_conv(w, base_key, stream)!
	defer { conv.free() }
	return qvae_exec_conv_into(&conv, base_key, d_in, c_in, h_in, w_in, stride_h, stride_w,
		mut slot, stream)
}

fn qvae_run_conv_into_cached(mut w gpu_weights.GpuModelWeights, base_key string, d_in voidptr, c_in int, h_in int, w_in int, stride_h int, stride_w int, mut slot QvaeBufSlot, stream cuda.Stream) !(voidptr, int, int, int) {
	conv := qvae_resolve_conv_cached(mut w, base_key, stream)!
	return qvae_exec_conv_into(&conv, base_key, d_in, c_in, h_in, w_in, stride_h, stride_w,
		mut slot, stream)
}

fn qvae_run_conv_alloc(mut w gpu_weights.GpuModelWeights, base_key string, d_in voidptr, c_in int, h_in int, w_in int, stride_h int, stride_w int, stream cuda.Stream) !(voidptr, int, int, int) {
	conv := qvae_resolve_conv_cached(mut w, base_key, stream)!
	if conv.c_in != c_in {
		return error('gpu_qwen_vae: conv ${base_key} c_in mismatch: got ${conv.c_in}, expected ${c_in}')
	}
	pad_h, pad_w := conv.kh / 2, conv.kw / 2
	h_out := (h_in + 2 * pad_h - conv.kh) / stride_h + 1
	w_out := (w_in + 2 * pad_w - conv.kw) / stride_w + 1
	if h_out <= 0 || w_out <= 0 {
		return error('gpu_qwen_vae: conv ${base_key} produced invalid output dims ${h_out}x${w_out}')
	}
	out_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(conv.c_out), core.checked_mul_u64(u64(h_out),
		u64(w_out))!)!, u64(2))!
	d_out := cuda.malloc_device(out_bytes)!
	gpu_weights.conv2d_bf16(d_in, conv.weight, conv.bias, d_out, 1, c_in, h_in, w_in, conv.c_out,
		conv.kh, conv.kw, stride_h, stride_w, pad_h, pad_w, stream) or {
		cuda.free_device(d_out)
		return err
	}
	return d_out, conv.c_out, h_out, w_out
}

fn qvae_run_downsample_asym_pad_into(mut w gpu_weights.GpuModelWeights, base_key string, d_in voidptr, c_in int, h_in int, w_in int, mut pad_slot QvaeBufSlot, mut out_slot QvaeBufSlot, stream cuda.Stream) !(voidptr, int, int, int) {
	conv := qvae_resolve_conv_cached(mut w, base_key, stream)!
	if conv.c_in != c_in {
		return error('gpu_qwen_vae: conv ${base_key} c_in mismatch: got ${conv.c_in}, expected ${c_in}')
	}
	// AutoencoderKLQwenImage21 QwenImageResample(downsample) applies ZeroPad2d((0, 1, 0, 1))
	// (right=1, bottom=1) followed by stride=2, pad=0 convolution.
	ph_in := h_in + 1
	pw_in := w_in + 1
	pad_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(c_in), core.checked_mul_u64(u64(ph_in),
		u64(pw_in))!)!, u64(2))!
	pad_slot.stream = stream
	d_pad := pad_slot.ensure(pad_bytes)!
	qvae_check_rc(cuda.memset_async(d_pad, 0, pad_bytes, stream), 'downsample asym zero pad memset')!
	src_row_bytes := core.checked_mul_u64(u64(w_in), u64(2))!
	dst_row_bytes := core.checked_mul_u64(u64(pw_in), u64(2))!
	src_plane_bytes := core.checked_mul_u64(u64(h_in), src_row_bytes)!
	dst_plane_bytes := core.checked_mul_u64(u64(ph_in), dst_row_bytes)!
	for ch := 0; ch < c_in; ch++ {
		src_p := gpu_weights.gpu_ptr_add(d_in, u64(ch) * src_plane_bytes)
		dst_p := gpu_weights.gpu_ptr_add(d_pad, u64(ch) * dst_plane_bytes)
		qvae_check_rc(cuda.memcpy_2d_async(dst_p, dst_row_bytes, src_p, src_row_bytes,
			src_row_bytes, u64(h_in), cuda.cuda_memcpy_device_to_device, stream),
			'downsample asym zero pad copy ch=${ch}')!
	}
	h_out := (ph_in - conv.kh) / 2 + 1
	w_out := (pw_in - conv.kw) / 2 + 1
	if h_out <= 0 || w_out <= 0 {
		return error('gpu_qwen_vae: downsample conv ${base_key} produced invalid output dims ${h_out}x${w_out}')
	}
	out_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(conv.c_out), core.checked_mul_u64(u64(h_out),
		u64(w_out))!)!, u64(2))!
	out_slot.stream = stream
	d_out := out_slot.ensure(out_bytes)!
	gpu_weights.conv2d_bf16(d_pad, conv.weight, conv.bias, d_out, 1, c_in, ph_in, pw_in, conv.c_out,
		conv.kh, conv.kw, 2, 2, 0, 0, stream)!
	return d_out, conv.c_out, h_out, w_out
}

fn qvae_has_any_suffix(w &gpu_weights.GpuModelWeights, pfx string, suffixes []string) bool {
	for sfx in suffixes {
		if '${pfx}.${sfx}' in w.dense_tensors {
			return true
		}
	}
	return false
}

fn qvae_resolve_resample_prefix(w &gpu_weights.GpuModelWeights, block_base string, singular string, plural string) string {
	suffixes := ['resample.1.weight', 'conv.weight', 'resample.0.weight', 'time_conv.weight']
	s_pfx := '${block_base}.${singular}'
	if qvae_has_any_suffix(w, s_pfx, suffixes) {
		return s_pfx
	}
	p_pfx := '${block_base}.${plural}.0'
	if qvae_has_any_suffix(w, p_pfx, suffixes) {
		return p_pfx
	}
	return s_pfx
}

fn qvae_block_prefix(stage_block string, bi int) string {
	return '${stage_block}.${bi}'
}

fn qvae_resnet_prefix(base string, ri int) string {
	return '${base}.resnets.${ri}'
}

fn qvae_has_resnet_conv1(w &gpu_weights.GpuModelWeights, base string, ri int) bool {
	return '${base}.resnets.${ri}.conv1.weight' in w.dense_tensors
}

fn qvae_has_block_resnet0(w &gpu_weights.GpuModelWeights, stage_block string, bi int) bool {
	return '${stage_block}.${bi}.resnets.0.conv1.weight' in w.dense_tensors
}

fn qvae_alloc_zero_f32(n int) []f32 {
	return []f32{len: n}
}

fn qvae_resolve_resample_conv_key(w &gpu_weights.GpuModelWeights, pfx string) string {
	if '${pfx}.resample.1.weight' in w.dense_tensors {
		return '${pfx}.resample.1'
	}
	if '${pfx}.conv.weight' in w.dense_tensors {
		return '${pfx}.conv'
	}
	if '${pfx}.resample.0.weight' in w.dense_tensors {
		return '${pfx}.resample.0'
	}
	return ''
}

fn qvae_copy_stage_input_bf16(d_src voidptr, c int, h int, wd int, stream cuda.Stream) !voidptr {
	bytes := core.checked_mul_u64(core.checked_mul_u64(u64(c), core.checked_mul_u64(u64(h), u64(wd))!)!, u64(2))!
	d_copy := cuda.malloc_device(bytes)!
	rc := cuda.memcpy_async(d_copy, d_src, bytes, cuda.cuda_memcpy_device_to_device, stream)
	if rc != 0 {
		core.sync_stream_log(stream, 'gpu_qwen_vae.stage_copy_err')
		cuda.free_device(d_copy)
		return error('gpu_qwen_vae: stage residual x_copy D2D failed rc=${rc}')
	}
	return d_copy
}

fn qvae_finish_stage_res_shortcut(d_x_copy voidptr, d_out voidptr, stage_in_c int, cur_c int, stage_in_h int, stage_in_w int, cfg &cpu_arch.QwenVaeConfig, stage_idx int, is_decoder bool, stream cuda.Stream) ! {
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae.stage_res_shortcut.d_x_copy')
		cuda.free_device(d_x_copy)
	}
	ft := cpu_arch.qwen_vae_stage_factor_t(cfg, stage_idx, is_decoder)!
	mode := if is_decoder { 0 } else { 1 }
	rc := cuda.diff_qwen21_res_shortcut_bf16(d_x_copy, d_out, 1, stage_in_c, cur_c, stage_in_h,
		stage_in_w, ft, 2, mode, stream)
	qvae_check_rc(rc, 'diff_qwen21_res_shortcut_bf16(stage=${stage_idx},mode=${mode})')!
}

fn qvae_maybe_apply_time_conv_residual(mut w gpu_weights.GpuModelWeights, base_key string, d_x voidptr, c int, h int, wd int, mut sc QvaeScratch, stream cuda.Stream) ! {
	if '${base_key}.weight' !in w.dense_tensors {
		return
	}
	tc := qvae_resolve_conv_cached(mut w, base_key, stream)!
	// In 3D causal video VAEs, temporal upsampling time_conv maps C->2C and is
	// skipped for single-image T=1 inference; 2D residual time_conv maps C->C.
	if tc.c_in != c || tc.c_out != c {
		return
	}
	pad_h := tc.kh / 2
	pad_w := tc.kw / 2
	hw_u64 := core.checked_mul_u64(u64(h), u64(wd))!
	if hw_u64 > u64(2147483647) {
		return error('gpu_qwen_vae: spatial hw overflow (${h}x${wd})')
	}
	hw := int(hw_u64)
	buf_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(c), hw_u64)!, u64(2))!
	sc.tc.stream = stream
	d_tc := sc.tc.ensure(buf_bytes)!
	gpu_weights.conv2d_bf16(d_x, tc.weight, tc.bias, d_tc, 1, c, h, wd, c, tc.kh, tc.kw, 1, 1, pad_h,
		pad_w, stream)!
	rc := cuda.diff_add_bias_bf16(d_x, d_tc, d_x, c, hw, 0, 1.0, stream)
	qvae_check_rc(rc, 'time_conv residual add ${base_key}')!
}

fn qvae_run_resblock(mut w gpu_weights.GpuModelWeights, prefix string, d_in voidptr, c_in int, h int, wd int, cfg &cpu_arch.QwenVaeConfig, d_nonfinite &int, mut sc QvaeScratch, out_slot int, stream cuda.Stream) !int {
	eps := f32(cfg.eps)
	hw := h * wd
	in_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(c_in), u64(hw))!, u64(2))!

	norm1 := qvae_resolve_norm_cached(mut w, '${prefix}.norm1', c_in, cfg, stream)!
	d_n1 := sc.n1.ensure(in_bytes)!
	qvae_apply_norm(d_in, d_n1, &norm1, c_in, h, wd, eps, true, d_nonfinite, stream)!

	d_c1, c_out, h1, w1 := qvae_run_conv_into_cached(mut w, '${prefix}.conv1', d_n1, c_in,
		h, wd, 1, 1, mut sc.c1, stream)!
	if h1 != h || w1 != wd {
		return error('gpu_qwen_vae: resblock ${prefix}.conv1 changed spatial dims (${h}x${wd} -> ${h1}x${w1})')
	}

	out_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(c_out), u64(hw))!, u64(2))!
	norm2 := qvae_resolve_norm_cached(mut w, '${prefix}.norm2', c_out, cfg, stream)!
	d_n2 := sc.n2.ensure(out_bytes)!
	qvae_apply_norm(d_c1, d_n2, &norm2, c_out, h, wd, eps, true, d_nonfinite, stream)!

	d_c2, c2_out, h2, w2 := qvae_run_conv_into_cached(mut w, '${prefix}.conv2', d_n2, c_out,
		h, wd, 1, 1, mut sc.c2, stream)!
	if c2_out != c_out || h2 != h || w2 != wd {
		return error('gpu_qwen_vae: resblock ${prefix}.conv2 shape mismatch (${c2_out},${h2},${w2}) != (${c_out},${h},${wd})')
	}

	d_out := sc.slot_ensure(out_slot, out_bytes)!
	short_key := if '${prefix}.conv_shortcut.weight' in w.dense_tensors {
		'${prefix}.conv_shortcut'
	} else if '${prefix}.nin_shortcut.weight' in w.dense_tensors {
		'${prefix}.nin_shortcut'
	} else {
		''
	}
	if short_key.len > 0 {
		d_skip, sc_out, sh, sw := qvae_run_conv_into_cached(mut w, short_key, d_in, c_in, h,
			wd, 1, 1, mut sc.skip, stream)!
		if sc_out != c_out || sh != h || sw != wd {
			return error('gpu_qwen_vae: resblock shortcut ${short_key} shape mismatch')
		}
		rc := cuda.diff_add_bias_bf16(d_skip, d_c2, d_out, c_out, hw, 0, 1.0, stream)
		qvae_check_rc(rc, 'resblock shortcut add ${prefix}')!
	} else {
		if c_in != c_out {
			return error('gpu_qwen_vae: resblock ${prefix} changes channels ${c_in}->${c_out} without shortcut conv')
		}
		rc := cuda.diff_add_bias_bf16(d_in, d_c2, d_out, c_out, hw, 0, 1.0, stream)
		qvae_check_rc(rc, 'resblock residual add ${prefix}')!
	}

	qvae_maybe_apply_time_conv_residual(mut w, '${prefix}.time_conv', d_out, c_out, h, wd,
		mut sc, stream)!
	return c_out
}

fn qvae_run_mid_block(mut w gpu_weights.GpuModelWeights, prefix string, cur_slot int, c int, h int, wd int, cfg &cpu_arch.QwenVaeConfig, d_nonfinite &int, mut sc QvaeScratch, stream cuda.Stream) !(int, int) {
	mut slot := cur_slot
	mut cur_c := c

	if '${prefix}.resnets.0.conv1.weight' in w.dense_tensors {
		next_slot := 1 - slot
		next_c := qvae_run_resblock(mut w, '${prefix}.resnets.0', sc.slot_ptr(slot), cur_c, h,
			wd, cfg, d_nonfinite, mut sc, next_slot, stream)!
		slot = next_slot
		cur_c = next_c
	}

	if '${prefix}.attentions.0.norm.gamma' in w.dense_tensors
		|| '${prefix}.attentions.0.norm.weight' in w.dense_tensors {
		next_slot := 1 - slot
		qvae_run_mid_attn(&w, '${prefix}.attentions.0', sc.slot_ptr(slot), cur_c, h, wd, cfg,
			d_nonfinite, mut sc, next_slot, stream)!
		slot = next_slot
	}

	mut ri := 1
	for qvae_has_resnet_conv1(&w, prefix, ri) {
		next_slot := 1 - slot
		next_c := qvae_run_resblock(mut w, qvae_resnet_prefix(prefix, ri), sc.slot_ptr(slot), cur_c,
			h, wd, cfg, d_nonfinite, mut sc, next_slot, stream)!
		slot = next_slot
		cur_c = next_c
		ri++
	}

	return slot, cur_c
}

fn qvae_upload_latents_stats(cfg &cpu_arch.QwenVaeConfig, z_dim int, stream cuda.Stream) !(voidptr, voidptr) {
	if cfg.latents_mean.len != z_dim || cfg.latents_std.len != z_dim {
		return error('gpu_qwen_vae: latents_mean/std len mismatch for z_dim=${z_dim}')
	}
	cpu_arch_te.assert_all_finite_f32(cfg.latents_mean, 'vae.latents_mean')!
	cpu_arch_te.assert_all_finite_f32(cfg.latents_std, 'vae.latents_std')!
	for i := 0; i < z_dim; i++ {
		if cfg.latents_std[i] <= 0.0 {
			return error('gpu_qwen_vae: latents_std[${i}]=${cfg.latents_std[i]} must be > 0')
		}
	}
	stat_bytes := core.checked_mul_u64(u64(z_dim), u64(sizeof(f32)))!
	d_mean := cuda.malloc_device(stat_bytes)!
	d_std := cuda.malloc_device(stat_bytes) or {
		cuda.free_device(d_mean)
		return err
	}
	rc_m := cuda.memcpy_async(d_mean, unsafe { voidptr(cfg.latents_mean.data) }, stat_bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_m != 0 {
		core.sync_stream_log(stream, 'gpu_qwen_vae.latents_mean_err_cleanup')
		cuda.free_device(d_mean)
		cuda.free_device(d_std)
		return error('gpu_qwen_vae: latents_mean H2D failed rc=${rc_m}')
	}
	rc_s := cuda.memcpy_async(d_std, unsafe { voidptr(cfg.latents_std.data) }, stat_bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_s != 0 {
		core.sync_stream_log(stream, 'gpu_qwen_vae.latents_std_err_cleanup')
		cuda.free_device(d_mean)
		cuda.free_device(d_std)
		return error('gpu_qwen_vae: latents_std H2D failed rc=${rc_s}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		cuda.free_device(d_mean)
		cuda.free_device(d_std)
		return error('gpu_qwen_vae: latents stats H2D sync failed rc=${rc_sync}')
	}
	return d_mean, d_std
}

// gpu_qwen_vae_decode_nchw_device executes the full real AutoencoderKLQwenImage21
// decoder graph on a single BF16 latent tile [1, z_dim, lat_h, lat_w] and returns
// an owned device BF16 NCHW pointer plus (c_out, h_out, w_out).
pub fn gpu_qwen_vae_decode_nchw_device(mut vae_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenVaeConfig, d_latent_bf16 voidptr, lat_h int, lat_w int, d_nonfinite &int, stream cuda.Stream) !(voidptr, int, int, int) {
	if d_latent_bf16 == unsafe { nil } || d_nonfinite == unsafe { nil } || stream == unsafe { nil } {
		return error('gpu_qwen_vae_decode: required pointers must be non-nil')
	}
	if lat_h <= 0 || lat_w <= 0 {
		return error('gpu_qwen_vae_decode: invalid latent dims ${lat_h}x${lat_w}')
	}
	cfg.validate()!
	z_dim := cfg.z_dim
	eps := f32(cfg.eps)
	lat_hw_u64 := core.checked_mul_u64(u64(lat_h), u64(lat_w))!
	lat_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(z_dim), lat_hw_u64)!, u64(2))!
	lat_hw := int(lat_hw_u64)

	gpu_weights.reset_nonfinite_count(d_nonfinite, stream)!
	gpu_weights.check_finite_bf16_accum(d_latent_bf16, i64(z_dim) * i64(lat_hw), d_nonfinite, stream)!

	d_mean, d_std := qvae_upload_latents_stats(cfg, z_dim, stream)!
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae_decode.stats')
		cuda.free_device(d_mean)
		cuda.free_device(d_std)
	}

	mut sc := QvaeScratch{}
	sc.set_stream(stream)
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae_decode.sc')
		sc.free()
	}
	mut cur_slot := 0
	mut cur_c := z_dim
	mut cur_h := lat_h
	mut cur_w := lat_w
	d_init := sc.slot_ensure(cur_slot, lat_bytes)!

	gpu_weights.channel_norm_bf16(d_latent_bf16, unsafe { &f32(d_mean) }, unsafe { &f32(d_std) },
		d_init, 1, z_dim, lat_hw, true, stream)!

	if 'post_quant_conv.weight' in vae_weights.dense_tensors {
		next_slot := 1 - cur_slot
		if next_slot == 0 {
			_, nc, nh, nw := qvae_run_conv_into_cached(mut vae_weights, 'post_quant_conv',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.ping, stream)!
			cur_c, cur_h, cur_w = nc, nh, nw
		} else {
			_, nc, nh, nw := qvae_run_conv_into_cached(mut vae_weights, 'post_quant_conv',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.pong, stream)!
			cur_c, cur_h, cur_w = nc, nh, nw
		}
		cur_slot = next_slot
	}

	{
		next_slot := 1 - cur_slot
		if next_slot == 0 {
			_, cin_c, cin_h, cin_w := qvae_run_conv_into_cached(mut vae_weights, 'decoder.conv_in',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.ping, stream)!
			cur_c, cur_h, cur_w = cin_c, cin_h, cin_w
		} else {
			_, cin_c, cin_h, cin_w := qvae_run_conv_into_cached(mut vae_weights, 'decoder.conv_in',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.pong, stream)!
			cur_c, cur_h, cur_w = cin_c, cin_h, cin_w
		}
		cur_slot = next_slot
	}

	cur_slot, cur_c = qvae_run_mid_block(mut vae_weights, 'decoder.mid_block', cur_slot, cur_c,
		cur_h, cur_w, cfg, d_nonfinite, mut sc, stream)!

	if 'decoder.up_blocks.0.resnets.0.conv1.weight' !in vae_weights.dense_tensors {
		return error('gpu_qwen_vae_decode: missing required decoder.up_blocks.0.resnets.0.conv1.weight')
	}
	mut bi := 0
	for qvae_has_block_resnet0(&vae_weights, 'decoder.up_blocks', bi) {
		ubase := qvae_block_prefix('decoder.up_blocks', bi)
		up_prefix := qvae_resolve_resample_prefix(&vae_weights, ubase, 'upsampler', 'upsamplers')
		up_conv_key := qvae_resolve_resample_conv_key(&vae_weights, up_prefix)
		use_res := cfg.is_residual && up_conv_key.len > 0
		stage_in_c := cur_c
		stage_in_h := cur_h
		stage_in_w := cur_w
		mut d_x_copy := voidptr(unsafe { nil })
		if use_res {
			d_x_copy = qvae_copy_stage_input_bf16(sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w,
				stream)!
		}
		mut ri := 0
		for qvae_has_resnet_conv1(&vae_weights, ubase, ri) {
			next_slot := 1 - cur_slot
			next_c := qvae_run_resblock(mut vae_weights, qvae_resnet_prefix(ubase, ri),
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, cfg, d_nonfinite, mut sc,
				next_slot, stream) or {
				if d_x_copy != unsafe { nil } {
					core.sync_stream_log(stream, 'gpu_qwen_vae.dec_stage_res_err')
					cuda.free_device(d_x_copy)
				}
				return err
			}
			cur_slot = next_slot
			cur_c = next_c
			ri++
		}
		if up_conv_key.len > 0 {
			up_h := cur_h * 2
			up_w := cur_w * 2
			up_hw := core.checked_mul_u64(u64(up_h), u64(up_w)) or {
				if d_x_copy != unsafe { nil } {
					core.sync_stream_log(stream, 'gpu_qwen_vae.dec_up_hw_err')
					cuda.free_device(d_x_copy)
				}
				return err
			}
			up_elems := core.checked_mul_u64(u64(cur_c), up_hw) or {
				if d_x_copy != unsafe { nil } {
					core.sync_stream_log(stream, 'gpu_qwen_vae.dec_up_elems_err')
					cuda.free_device(d_x_copy)
				}
				return err
			}
			up_bytes := core.checked_mul_u64(up_elems, u64(2)) or {
				if d_x_copy != unsafe { nil } {
					core.sync_stream_log(stream, 'gpu_qwen_vae.dec_up_bytes_err')
					cuda.free_device(d_x_copy)
				}
				return err
			}
			up_slot := 1 - cur_slot
			d_up := sc.slot_ensure(up_slot, up_bytes) or {
				if d_x_copy != unsafe { nil } {
					core.sync_stream_log(stream, 'gpu_qwen_vae.dec_up_slot_err')
					cuda.free_device(d_x_copy)
				}
				return err
			}
			gpu_weights.upsample2d_nearest_bf16(sc.slot_ptr(cur_slot), d_up, 1, cur_c, cur_h, cur_w,
				2, stream) or {
				if d_x_copy != unsafe { nil } {
					core.sync_stream_log(stream, 'gpu_qwen_vae.dec_up_err')
					cuda.free_device(d_x_copy)
				}
				return err
			}
			cur_slot = up_slot
			cur_h = up_h
			cur_w = up_w
			conv_slot := 1 - cur_slot
			if conv_slot == 0 {
				_, nc, nh, nw := qvae_run_conv_into_cached(mut vae_weights, up_conv_key,
					sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.ping, stream) or {
					if d_x_copy != unsafe { nil } {
						core.sync_stream_log(stream, 'gpu_qwen_vae.dec_up_conv_err')
						cuda.free_device(d_x_copy)
					}
					return err
				}
				cur_c, cur_h, cur_w = nc, nh, nw
			} else {
				_, nc, nh, nw := qvae_run_conv_into_cached(mut vae_weights, up_conv_key,
					sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.pong, stream) or {
					if d_x_copy != unsafe { nil } {
						core.sync_stream_log(stream, 'gpu_qwen_vae.dec_up_conv_err')
						cuda.free_device(d_x_copy)
					}
					return err
				}
				cur_c, cur_h, cur_w = nc, nh, nw
			}
			cur_slot = conv_slot
		}
		if d_x_copy != unsafe { nil } {
			qvae_finish_stage_res_shortcut(d_x_copy, sc.slot_ptr(cur_slot), stage_in_c,
				cur_c, stage_in_h, stage_in_w, cfg, bi, true, stream)!
		}
		// AutoencoderKLQwenImage21 upsampler.time_conv is strictly for multi-frame video
		// temporal upsampling (T > 1) and must be skipped for single-image T=1 decode.
		bi++
	}

	expected_h := lat_h * cfg.scale_factor_spatial
	expected_w := lat_w * cfg.scale_factor_spatial
	if cur_h != expected_h || cur_w != expected_w {
		return error('gpu_qwen_vae_decode: upsampled spatial dims ${cur_h}x${cur_w} != expected ${expected_h}x${expected_w} (lat=${lat_h}x${lat_w}, scale=${cfg.scale_factor_spatial})')
	}

	norm_out := qvae_resolve_norm_cached(mut vae_weights, 'decoder.norm_out', cur_c, cfg,
		stream)!
	cur_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(cur_c), core.checked_mul_u64(u64(cur_h),
		u64(cur_w))!)!, u64(2))!
	sc.n1.stream = stream
	d_norm_out := sc.n1.ensure(cur_bytes)!
	qvae_apply_norm(sc.slot_ptr(cur_slot), d_norm_out, &norm_out, cur_c, cur_h, cur_w, eps,
		true, d_nonfinite, stream)!

	d_final, c_out, h_out, w_out := qvae_run_conv_alloc(mut vae_weights, 'decoder.conv_out',
		d_norm_out, cur_c, cur_h, cur_w, 1, 1, stream)!
	gpu_weights.check_finite_bf16_accum(d_final, i64(c_out) * i64(h_out) * i64(w_out), d_nonfinite,
		stream)!
	gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_qwen_vae_decode', stream) or {
		cuda.free_device(d_final)
		return err
	}
	return d_final, c_out, h_out, w_out
}

// gpu_qwen_vae_decode runs the full real AutoencoderKLQwenImage21 decoder graph
// with automatic cosine-blended latent tiling when lat_h * lat_w > 4096.
// Returns (nchw_f32, c_out, h_out, w_out).
pub fn gpu_qwen_vae_decode(mut vae_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenVaeConfig, d_latent_bf16 voidptr, lat_h int, lat_w int, d_nonfinite &int, stream cuda.Stream) !([]f32, int, int, int) {
	if lat_h <= 0 || lat_w <= 0 {
		return error('gpu_qwen_vae_decode: invalid latent dims ${lat_h}x${lat_w}')
	}
	if lat_h * lat_w <= qvae_max_single_tile_lat_area {
		d_out, c_out, h_out, w_out := gpu_qwen_vae_decode_nchw_device(mut vae_weights,
			cfg, d_latent_bf16, lat_h, lat_w, d_nonfinite, stream)!
		defer {
			cuda.free_device(d_out)
		}
		elems := i64(c_out) * i64(h_out) * i64(w_out)
		nchw := qvae_d2h_bf16_f32(d_out, elems, stream)!
		return nchw, c_out, h_out, w_out
	}

	// Tiled decode path for high-resolution latents exceeding single-tile budget.
	z_dim := cfg.z_dim
	sf := cfg.scale_factor_spatial
	lat_f32 := qvae_d2h_bf16_f32(d_latent_bf16, i64(z_dim) * i64(lat_h) * i64(lat_w),
		stream)!
	ltw := if qvae_default_tile_lat < lat_w { qvae_default_tile_lat } else { lat_w }
	lth := if qvae_default_tile_lat < lat_h { qvae_default_tile_lat } else { lat_h }
	xs := if lat_w <= ltw {
		[0]
	} else {
		cpu_arch.tile_axis_starts_checked(lat_w, ltw, qvae_default_overlap_lat)!
	}
	ys := if lat_h <= lth {
		[0]
	} else {
		cpu_arch.tile_axis_starts_checked(lat_h, lth, qvae_default_overlap_lat)!
	}
	h_out := lat_h * sf
	w_out := lat_w * sf
	mut c_out := cfg.out_channels
	mut acc := []f32{len: c_out * h_out * w_out}
	mut wsum := []f32{len: h_out * w_out}

	patch_elems := core.checked_mul_u64(u64(z_dim), core.checked_mul_u64(u64(lth), u64(ltw))!)!
	patch_bytes := core.checked_mul_u64(patch_elems, u64(2))!
	d_patch := cuda.malloc_device(patch_bytes)!
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae_decode.d_patch')
		cuda.free_device(d_patch)
	}
	mut patch_bf16 := []u16{len: int(patch_elems)}
	for yi, ly0 in ys {
		ov_top_l, ov_bot_l := cpu_arch.tile_overlaps_for_index(yi, ys, lth)
		ov_top := ov_top_l * sf
		ov_bot := ov_bot_l * sf
		for xi, lx0 in xs {
			ov_left_l, ov_right_l := cpu_arch.tile_overlaps_for_index(xi, xs, ltw)
			ov_left := ov_left_l * sf
			ov_right := ov_right_l * sf
			z_patch := cpu_arch.crop_nchw(lat_f32, z_dim, lat_h, lat_w, ly0, lx0, lth, ltw)
			cpu_arch_te.assert_all_finite_f32(z_patch, 'gpu_qwen_vae.h2d_bf16')!
			for pi, pv in z_patch {
				patch_bf16[pi] = qvae_f32_to_bf16(pv)
			}
			qvae_check_rc(cuda.memcpy_async(d_patch, unsafe { voidptr(patch_bf16.data) },
				patch_bytes, cuda.cuda_memcpy_host_to_device, stream), 'tile H2D')!
			qvae_check_rc(cuda.stream_synchronize(stream), 'tile H2D sync')!
			d_tile, tc, pth, ptw := gpu_qwen_vae_decode_nchw_device(mut vae_weights, cfg,
				d_patch, lth, ltw, d_nonfinite, stream)!
			tile_f32 := qvae_d2h_bf16_f32(d_tile, i64(tc) * i64(pth) * i64(ptw), stream) or {
				cuda.free_device(d_tile)
				return err
			}
			cuda.free_device(d_tile)
			if tc != c_out {
				if yi == 0 && xi == 0 {
					c_out = tc
					acc = qvae_alloc_zero_f32(c_out * h_out * w_out)
				} else {
					return error('gpu_qwen_vae_decode: inconsistent tile channel count ${tc} != ${c_out}')
				}
			}
			y0 := ly0 * sf
			x0 := lx0 * sf
			for y := 0; y < pth; y++ {
				wy := cpu_arch.blend_weight_1d(y, pth, ov_top, ov_bot, .cosine)
				for x := 0; x < ptw; x++ {
					wx := cpu_arch.blend_weight_1d(x, ptw, ov_left, ov_right, .cosine)
					wt := wy * wx
					g_idx := (y0 + y) * w_out + (x0 + x)
					wsum[g_idx] += wt
					for ch := 0; ch < c_out; ch++ {
						acc[ch * h_out * w_out + g_idx] += wt * tile_f32[ch * pth * ptw + y * ptw + x]
					}
				}
			}
		}
	}
	for p := 0; p < h_out * w_out; p++ {
		if wsum[p] <= 0.0 {
			return error('gpu_qwen_vae_decode: tiled decode uncovered pixel at ${p}')
		}
		inv := f32(1.0 / f64(wsum[p]))
		for ch := 0; ch < c_out; ch++ {
			acc[ch * h_out * w_out + p] *= inv
		}
	}
	cpu_arch_te.assert_all_finite_f32(acc, 'gpu_qwen_vae_decode_tiled')!
	return acc, c_out, h_out, w_out
}

// gpu_qwen_vae_encode_device executes the full real AutoencoderKLQwenImage21
// encoder graph on DecodedPixels (RGB/RGBA u8 HWC -> normalized [-1, 1] NCHW BF16 ->
// posterior mean slice [0..z_dim] -> channel_norm). Returns an owned device BF16
// pointer [z_dim, lat_h, lat_w] plus (lat_h, lat_w); caller must sync and free.
pub fn gpu_qwen_vae_encode_device(mut vae_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenVaeConfig, img &core.DecodedPixels, d_nonfinite &int, stream cuda.Stream) !(voidptr, int, int) {
	if img == unsafe { nil } || d_nonfinite == unsafe { nil } || stream == unsafe { nil } {
		return error('gpu_qwen_vae_encode: required pointers must be non-nil')
	}
	cfg.validate()!
	if img.width <= 0 || img.height <= 0 {
		return error('gpu_qwen_vae_encode: invalid image dims ${img.width}x${img.height}')
	}
	if img.width % cfg.scale_factor_spatial != 0 || img.height % cfg.scale_factor_spatial != 0 {
		return error('gpu_qwen_vae_encode: image dims ${img.width}x${img.height} must be divisible by scale_factor_spatial=${cfg.scale_factor_spatial}')
	}
	if img.channels != 3 && img.channels != 4 {
		return error('gpu_qwen_vae_encode: unsupported image channels ${img.channels}')
	}
	nchw_f32 := cpu_arch.pixels_u8_to_nchw_f32(img.pixels, img.width, img.height, img.channels,
		cfg.in_channels)!
	eps := f32(cfg.eps)
	z_dim := cfg.z_dim

	gpu_weights.reset_nonfinite_count(d_nonfinite, stream)!

	mut sc := QvaeScratch{}
	sc.set_stream(stream)
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae_encode.sc')
		sc.free()
	}
	mut cur_slot := 0
	mut cur_c := cfg.in_channels
	mut cur_h := img.height
	mut cur_w := img.width
	in_bytes := core.checked_mul_u64(u64(nchw_f32.len), u64(2))!
	mut bf16_in := []u16{len: nchw_f32.len}
	cpu_arch_te.assert_all_finite_f32(nchw_f32, 'gpu_qwen_vae.encode_in')!
	for i, v in nchw_f32 {
		bf16_in[i] = qvae_f32_to_bf16(v)
	}
	d_init := sc.slot_ensure(cur_slot, in_bytes)!
	qvae_check_rc(cuda.memcpy_async(d_init, unsafe { voidptr(bf16_in.data) }, in_bytes,
		cuda.cuda_memcpy_host_to_device, stream), 'encode input H2D')!
	qvae_check_rc(cuda.stream_synchronize(stream), 'encode input H2D sync')!

	{
		next_slot := 1 - cur_slot
		if next_slot == 0 {
			_, cin_c, cin_h, cin_w := qvae_run_conv_into_cached(mut vae_weights, 'encoder.conv_in',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.ping, stream)!
			cur_c, cur_h, cur_w = cin_c, cin_h, cin_w
		} else {
			_, cin_c, cin_h, cin_w := qvae_run_conv_into_cached(mut vae_weights, 'encoder.conv_in',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.pong, stream)!
			cur_c, cur_h, cur_w = cin_c, cin_h, cin_w
		}
		cur_slot = next_slot
	}

	if 'encoder.down_blocks.0.resnets.0.conv1.weight' !in vae_weights.dense_tensors {
		return error('gpu_qwen_vae_encode: missing required encoder.down_blocks.0.resnets.0.conv1.weight')
	}
	mut bi := 0
	for qvae_has_block_resnet0(&vae_weights, 'encoder.down_blocks', bi) {
		dbase := qvae_block_prefix('encoder.down_blocks', bi)
		ds_prefix := qvae_resolve_resample_prefix(&vae_weights, dbase, 'downsampler', 'downsamplers')
		ds_conv_key := qvae_resolve_resample_conv_key(&vae_weights, ds_prefix)
		use_res := cfg.is_residual && ds_conv_key.len > 0
		stage_in_c := cur_c
		stage_in_h := cur_h
		stage_in_w := cur_w
		mut d_x_copy := voidptr(unsafe { nil })
		if use_res {
			d_x_copy = qvae_copy_stage_input_bf16(sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w,
				stream)!
		}
		mut ri := 0
		for qvae_has_resnet_conv1(&vae_weights, dbase, ri) {
			next_slot := 1 - cur_slot
			next_c := qvae_run_resblock(mut vae_weights, qvae_resnet_prefix(dbase, ri),
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, cfg, d_nonfinite, mut sc,
				next_slot, stream) or {
				if d_x_copy != unsafe { nil } {
					core.sync_stream_log(stream, 'gpu_qwen_vae.enc_stage_res_err')
					cuda.free_device(d_x_copy)
				}
				return err
			}
			cur_slot = next_slot
			cur_c = next_c
			ri++
		}
		if ds_conv_key.len > 0 {
			next_slot := 1 - cur_slot
			use_asym_pad := ds_conv_key.contains('.resample.')
			if next_slot == 0 {
				_, nc, nh, nw := if use_asym_pad {
					qvae_run_downsample_asym_pad_into(mut vae_weights, ds_conv_key,
						sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, mut sc.c1, mut sc.ping,
						stream) or {
						if d_x_copy != unsafe { nil } {
							core.sync_stream_log(stream, 'gpu_qwen_vae.enc_ds_err')
							cuda.free_device(d_x_copy)
						}
						return err
					}
				} else {
					qvae_run_conv_into_cached(mut vae_weights, ds_conv_key, sc.slot_ptr(cur_slot),
						cur_c, cur_h, cur_w, 2, 2, mut sc.ping, stream) or {
						if d_x_copy != unsafe { nil } {
							core.sync_stream_log(stream, 'gpu_qwen_vae.enc_ds_err')
							cuda.free_device(d_x_copy)
						}
						return err
					}
				}
				cur_c, cur_h, cur_w = nc, nh, nw
			} else {
				_, nc, nh, nw := if use_asym_pad {
					qvae_run_downsample_asym_pad_into(mut vae_weights, ds_conv_key,
						sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, mut sc.c1, mut sc.pong,
						stream) or {
						if d_x_copy != unsafe { nil } {
							core.sync_stream_log(stream, 'gpu_qwen_vae.enc_ds_err')
							cuda.free_device(d_x_copy)
						}
						return err
					}
				} else {
					qvae_run_conv_into_cached(mut vae_weights, ds_conv_key, sc.slot_ptr(cur_slot),
						cur_c, cur_h, cur_w, 2, 2, mut sc.pong, stream) or {
						if d_x_copy != unsafe { nil } {
							core.sync_stream_log(stream, 'gpu_qwen_vae.enc_ds_err')
							cuda.free_device(d_x_copy)
						}
						return err
					}
				}
				cur_c, cur_h, cur_w = nc, nh, nw
			}
			cur_slot = next_slot
		}
		if d_x_copy != unsafe { nil } {
			qvae_finish_stage_res_shortcut(d_x_copy, sc.slot_ptr(cur_slot), stage_in_c,
				cur_c, stage_in_h, stage_in_w, cfg, bi, false, stream)!
		}
		// AutoencoderKLQwenImage21 downsampler.time_conv is strictly for multi-frame video
		// temporal downsampling (T > 1) and must be skipped for single-image T=1 encode.
		bi++
	}

	expected_lat_h := img.height / cfg.scale_factor_spatial
	expected_lat_w := img.width / cfg.scale_factor_spatial
	if expected_lat_h > 0 && expected_lat_w > 0 && (cur_h != expected_lat_h || cur_w != expected_lat_w) {
		return error('gpu_qwen_vae_encode: downsampled spatial dims ${cur_h}x${cur_w} != expected ${expected_lat_h}x${expected_lat_w} (img=${img.height}x${img.width}, scale=${cfg.scale_factor_spatial})')
	}

	cur_slot, cur_c = qvae_run_mid_block(mut vae_weights, 'encoder.mid_block', cur_slot, cur_c,
		cur_h, cur_w, cfg, d_nonfinite, mut sc, stream)!

	norm_out := qvae_resolve_norm_cached(mut vae_weights, 'encoder.norm_out', cur_c, cfg,
		stream)!
	cur_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(cur_c), core.checked_mul_u64(u64(cur_h),
		u64(cur_w))!)!, u64(2))!
	sc.n1.stream = stream
	d_norm_out := sc.n1.ensure(cur_bytes)!
	qvae_apply_norm(sc.slot_ptr(cur_slot), d_norm_out, &norm_out, cur_c, cur_h, cur_w, eps,
		true, d_nonfinite, stream)!

	{
		next_slot := 1 - cur_slot
		if next_slot == 0 {
			_, cout_c, cout_h, cout_w := qvae_run_conv_into_cached(mut vae_weights, 'encoder.conv_out',
				d_norm_out, cur_c, cur_h, cur_w, 1, 1, mut sc.ping, stream)!
			cur_c, cur_h, cur_w = cout_c, cout_h, cout_w
		} else {
			_, cout_c, cout_h, cout_w := qvae_run_conv_into_cached(mut vae_weights, 'encoder.conv_out',
				d_norm_out, cur_c, cur_h, cur_w, 1, 1, mut sc.pong, stream)!
			cur_c, cur_h, cur_w = cout_c, cout_h, cout_w
		}
		cur_slot = next_slot
	}

	if 'quant_conv.weight' in vae_weights.dense_tensors {
		next_slot := 1 - cur_slot
		if next_slot == 0 {
			_, qc, qh, qw := qvae_run_conv_into_cached(mut vae_weights, 'quant_conv',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.ping, stream)!
			cur_c, cur_h, cur_w = qc, qh, qw
		} else {
			_, qc, qh, qw := qvae_run_conv_into_cached(mut vae_weights, 'quant_conv',
				sc.slot_ptr(cur_slot), cur_c, cur_h, cur_w, 1, 1, mut sc.pong, stream)!
			cur_c, cur_h, cur_w = qc, qh, qw
		}
		cur_slot = next_slot
	}

	if cur_c < z_dim {
		return error('gpu_qwen_vae_encode: moments channels ${cur_c} < z_dim ${z_dim}')
	}
	lat_hw_u64 := core.checked_mul_u64(u64(cur_h), u64(cur_w))!
	z_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(z_dim), lat_hw_u64)!, u64(2))!
	lat_hw := int(lat_hw_u64)
	d_z_norm := cuda.malloc_device(z_bytes)!
	mut keep_out := false
	defer {
		if !keep_out {
			core.sync_stream_log(stream, 'gpu_qwen_vae_encode_device.err_free')
			cuda.free_device(d_z_norm)
		}
	}
	d_mean, d_std := qvae_upload_latents_stats(cfg, z_dim, stream)!
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae_encode_device.stats')
		cuda.free_device(d_mean)
		cuda.free_device(d_std)
	}
	// First z_dim channels represent the posterior mean.
	gpu_weights.channel_norm_bf16(sc.slot_ptr(cur_slot), unsafe { &f32(d_mean) }, unsafe { &f32(d_std) },
		d_z_norm, 1, z_dim, lat_hw, false, stream)!
	gpu_weights.check_finite_bf16_accum(d_z_norm, i64(z_dim) * i64(lat_hw), d_nonfinite, stream)!
	gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_qwen_vae_encode', stream)!
	keep_out = true
	return d_z_norm, cur_h, cur_w
}

// gpu_qwen_vae_encode executes the full real AutoencoderKLQwenImage21 encoder
// graph on DecodedPixels and returns host FP32 NCHW latents (lat_f32, lat_h, lat_w).
pub fn gpu_qwen_vae_encode(mut vae_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenVaeConfig, img &core.DecodedPixels, d_nonfinite &int, stream cuda.Stream) !([]f32, int, int) {
	d_z_norm, cur_h, cur_w := gpu_qwen_vae_encode_device(mut vae_weights, cfg, img,
		d_nonfinite, stream)!
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_vae_encode.d_z_norm')
		cuda.free_device(d_z_norm)
	}
	lat_f32 := qvae_d2h_bf16_f32(d_z_norm, i64(cfg.z_dim) * i64(cur_h) * i64(cur_w), stream)!
	return lat_f32, cur_h, cur_w
}
