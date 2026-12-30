module preproc

import cuda
import math
import diffusion.core
import sys.cpu_ops

// Shared NCHW tensor primitives, finite-value enforcement, and strict safetensors loading.

@[params]
pub struct PreprocCancelOpt {
pub:
	cancel_check fn () bool = unsafe { nil }
}

fn pn_check_cancelled(cancel_check fn () bool, stage string) ! {
	if cancel_check != unsafe { nil } && cancel_check() {
		return error('preprocessing cancelled during ${stage}')
	}
}

pub struct PnGpuScratch {
mut:
	stream cuda.Stream
	d_x    voidptr
	x_cap  u64
	d_w    voidptr
	w_cap  u64
	d_y    voidptr
	y_cap  u64
}

@[params]
pub struct PnGpuScratchOpt {
pub mut:
	scratch &PnGpuScratch = unsafe { nil }
}

fn (mut sc PnGpuScratch) ensure_stream() bool {
	$if cuda ? {
		if sc.stream != unsafe { nil } {
			return true
		}
		if cuda.device_count() > 0 {
			s := cuda.stream_create_non_blocking()
			if s != unsafe { nil } {
				sc.stream = s
				return true
			}
		}
	}
	return false
}

pub fn (mut sc PnGpuScratch) free() {
	$if cuda ? {
		if sc.stream != unsafe { nil } {
			rc := cuda.stream_synchronize(sc.stream)
			if rc != 0 {
				eprintln('[preproc_neural] WARN: cuda.stream_synchronize during free failed: rc=${rc}')
			}
		}
		if sc.d_x != unsafe { nil } {
			cuda.free_device(sc.d_x)
			sc.d_x = unsafe { nil }
			sc.x_cap = 0
		}
		if sc.d_w != unsafe { nil } {
			cuda.free_device(sc.d_w)
			sc.d_w = unsafe { nil }
			sc.w_cap = 0
		}
		if sc.d_y != unsafe { nil } {
			cuda.free_device(sc.d_y)
			sc.d_y = unsafe { nil }
			sc.y_cap = 0
		}
		if sc.stream != unsafe { nil } {
			cuda.stream_destroy(sc.stream)
			sc.stream = unsafe { nil }
		}
	}
}

fn (mut sc PnGpuScratch) ensure_buf(mut ptr &voidptr, mut cap &u64, need u64) bool {
	$if cuda ? {
		if need <= *cap && *ptr != unsafe { nil } {
			return true
		}
		new_ptr := cuda.malloc_device(need) or {
			eprintln('[preproc_neural] WARN: cuda.malloc_device(${need}) failed: ${err}')
			return false
		}
		if *ptr != unsafe { nil } {
			if sc.stream != unsafe { nil } {
				rc := cuda.stream_synchronize(sc.stream)
				if rc != 0 {
					eprintln('[preproc_neural] WARN: cuda.stream_synchronize before realloc free failed: rc=${rc}')
				}
			}
			cuda.free_device(*ptr)
		}
		unsafe {
			*ptr = new_ptr
			*cap = need
		}
		return true
	}
	_ = need
	return false
}

fn (mut sc PnGpuScratch) sgemm_nt(x []f32, rows int, in_dim int, w []f32, out_dim int, upload_w bool, mut out []f32) bool {
	$if cuda ? {
		if rows <= 0 || in_dim <= 0 || out_dim <= 0
			|| i64(rows) * i64(in_dim) * i64(out_dim) < 65536 || cuda.device_count() <= 0
			|| !sc.ensure_stream() {
			return false
		}
		x_bytes := u64(rows) * u64(in_dim) * 4
		w_bytes := u64(out_dim) * u64(in_dim) * 4
		y_bytes := u64(rows) * u64(out_dim) * 4
		if !sc.ensure_buf(mut &sc.d_x, mut &sc.x_cap, x_bytes) {
			return false
		}
		if !sc.ensure_buf(mut &sc.d_w, mut &sc.w_cap, w_bytes) {
			return false
		}
		if !sc.ensure_buf(mut &sc.d_y, mut &sc.y_cap, y_bytes) {
			return false
		}
		if cuda.memcpy_async(sc.d_x, x.data, x_bytes, cuda.cuda_memcpy_host_to_device, sc.stream) != 0 {
			return false
		}
		if upload_w {
			if cuda.memcpy_async(sc.d_w, w.data, w_bytes, cuda.cuda_memcpy_host_to_device,
				sc.stream) != 0 {
				return false
			}
		}
		if cuda.eg2_gemm_f32(sc.d_x, sc.d_w, sc.d_y, rows, in_dim, out_dim, sc.stream) != 0 {
			return false
		}
		if cuda.memcpy_async(out.data, sc.d_y, y_bytes, cuda.cuda_memcpy_device_to_host, sc.stream) != 0 {
			return false
		}
		if cuda.stream_synchronize(sc.stream) != 0 {
			return false
		}
		return true
	}
	_ = x
	_ = rows
	_ = in_dim
	_ = w
	_ = out_dim
	_ = upload_w
	_ = out
	return false
}

pub fn pn_conv2d_nchw(x []f32, c_in int, h int, w int, w_buf []f32, b_buf []f32, c_out int, kh int, kw int, stride int, pad int, groups int, opt PnGpuScratchOpt) !([]f32, int, int) {
	if groups <= 0 || c_in <= 0 || c_out <= 0 || h <= 0 || w <= 0 || kh <= 0 || kw <= 0
		|| c_in % groups != 0 || c_out % groups != 0 || stride <= 0 || pad < 0 {
		return error('pn_conv2d_nchw: invalid shape/params')
	}
	in_g, out_g, nh, nw := c_in / groups, c_out / groups, h + 2 * pad - kh, w + 2 * pad - kw
	if nh < 0 || nw < 0 || x.len != c_in * h * w || w_buf.len != c_out * in_g * kh * kw
		|| (b_buf.len != 0 && b_buf.len != c_out) {
		return error('pn_conv2d_nchw: invalid shape/params')
	}
	oh, ow := nh / stride + 1, nw / stride + 1
	out_hw := oh * ow
	mut out := []f32{len: c_out * out_hw}
	$if cuda ? {
		is_dw := groups == c_in && groups == c_out && !(kh == 1 && kw == 1 && stride == 1 && pad == 0)
		k_dim := in_g * kh * kw
		if !is_dw && i64(c_out) * i64(out_hw) * i64(k_dim) >= 262144 && cuda.device_count() > 0 {
			mut owned_sc := PnGpuScratch{}
			mut sc := if opt.scratch != unsafe { nil } {
				unsafe { opt.scratch }
			} else {
				&owned_sc
			}
			defer {
				if opt.scratch == unsafe { nil } {
					owned_sc.free()
				}
			}
			mut n_chunk := (2 * 1024 * 1024) / (if k_dim > 0 { k_dim } else { 1 })
			if n_chunk < 64 {
				n_chunk = 64
			}
			if n_chunk > out_hw {
				n_chunk = out_hw
			}
			mut col_t := []f32{len: n_chunk * k_dim}
			mut y_t := []f32{len: n_chunk * out_g}
			mut gpu_ok := sc.ensure_stream()
			in_hw := h * w
			for g in 0 .. groups {
				if !gpu_ok {
					break
				}
				w_off := g * out_g * k_dim
				w_g := w_buf[w_off..w_off + out_g * k_dim]
				x_g_ptr := unsafe { &f32(x.data) + g * in_g * in_hw }
				o_g_ptr := unsafe { &f32(out.data) + g * out_g * out_hw }
				b_g_ptr := if b_buf.len > 0 {
					unsafe { &f32(b_buf.data) + g * out_g }
				} else {
					unsafe { &f32(nil) }
				}
				mut w_uploaded := false
				for col0 := 0; col0 < out_hw; col0 += n_chunk {
					nc := if col0 + n_chunk <= out_hw { n_chunk } else { out_hw - col0 }
					if cpu_ops.preproc_im2col_nhwc_f32(x_g_ptr, i32(in_g), i32(h), i32(w), i32(oh),
						i32(ow), i32(kh), i32(kw), i32(stride), i32(pad), i32(col0), i32(nc),
						&f32(col_t.data)) != 0 {
						gpu_ok = false
						break
					}
					if !sc.sgemm_nt(col_t, nc, k_dim, w_g, out_g, !w_uploaded, mut y_t) {
						gpu_ok = false
						break
					}
					w_uploaded = true
					if cpu_ops.preproc_transpose_add_bias_f32(&f32(y_t.data), i32(nc), i32(out_g),
						b_g_ptr, i32(col0), i32(out_hw), o_g_ptr) != 0 {
						gpu_ok = false
						break
					}
				}
				if !gpu_ok {
					break
				}
			}
			if gpu_ok {
				return out, oh, ow
			}
			if opt.scratch == unsafe { nil } {
				owned_sc.free()
			}
		}
	}
	_ = opt
	b_ptr := if b_buf.len > 0 { &f32(b_buf.data) } else { unsafe { &f32(nil) } }
	rc := cpu_ops.preproc_conv2d_nchw_f32(&f32(x.data), i32(c_in), i32(h), i32(w), &f32(w_buf.data),
		b_ptr, i32(c_out), i32(kh), i32(kw), i32(stride), i32(pad), i32(groups), &f32(out.data))
	if rc != 0 {
		return error('pn_conv2d_nchw: kernel failed rc=${rc}')
	}
	return out, oh, ow
}

pub fn pn_conv_transpose2d_nchw(x []f32, c_in int, h int, w int, w_buf []f32, b_buf []f32, c_out int, kh int, kw int, stride int, pad int, opt PnGpuScratchOpt) !([]f32, int, int) {
	oh, ow := (h - 1) * stride - 2 * pad + kh, (w - 1) * stride - 2 * pad + kw
	if stride <= 0 || pad < 0 || kh <= 0 || kw <= 0 || oh <= 0 || ow <= 0 || x.len != c_in * h * w
		|| w_buf.len != c_in * c_out * kh * kw || (b_buf.len != 0 && b_buf.len != c_out) {
		return error('pn_conv_transpose2d_nchw: invalid params/buffers')
	}
	mut out := []f32{len: c_out * oh * ow}
	b_ptr := if b_buf.len > 0 { &f32(b_buf.data) } else { unsafe { &f32(nil) } }
	$if cuda ? {
		m_dim := c_out * kh * kw
		in_hw := h * w
		if i64(m_dim) * i64(in_hw) * i64(c_in) >= 262144 && cuda.device_count() > 0 {
			mut owned_sc := PnGpuScratch{}
			mut sc := if opt.scratch != unsafe { nil } {
				unsafe { opt.scratch }
			} else {
				&owned_sc
			}
			defer {
				if opt.scratch == unsafe { nil } {
					owned_sc.free()
				}
			}
			mut x_t := []f32{len: in_hw * c_in}
			for ic in 0 .. c_in {
				base := ic * in_hw
				for p in 0 .. in_hw {
					x_t[p * c_in + ic] = x[base + p]
				}
			}
			mut w_t := []f32{len: m_dim * c_in}
			for ic in 0 .. c_in {
				base := ic * m_dim
				for m in 0 .. m_dim {
					w_t[m * c_in + ic] = w_buf[base + m]
				}
			}
			mut col_t := []f32{len: in_hw * m_dim}
			if sc.sgemm_nt(x_t, in_hw, c_in, w_t, m_dim, true, mut col_t) {
				if cpu_ops.preproc_col2im_nhwc_f32(&f32(col_t.data), i32(h), i32(w), i32(c_out),
					i32(oh), i32(ow), i32(kh), i32(kw), i32(stride), i32(pad), b_ptr,
					&f32(out.data)) == 0 {
					return out, oh, ow
				}
			}
			if opt.scratch == unsafe { nil } {
				owned_sc.free()
			}
		}
	}
	_ = opt
	rc := cpu_ops.preproc_conv_transpose2d_nchw_f32(&f32(x.data), i32(c_in), i32(h), i32(w),
		&f32(w_buf.data), b_ptr, i32(c_out), i32(kh), i32(kw), i32(stride), i32(pad),
		&f32(out.data))
	if rc != 0 {
		return error('pn_conv_transpose2d_nchw: kernel failed rc=${rc}')
	}
	return out, oh, ow
}

fn pn_interp_coord(o int, in_len int, out_len int, align_corners bool) (int, int, f64) {
	mut s := if out_len <= 1 {
		0.0
	} else if align_corners {
		f64(o) * f64(in_len - 1) / f64(out_len - 1)
	} else {
		(f64(o) + 0.5) * f64(in_len) / f64(out_len) - 0.5
	}
	s = math.max(0.0, math.min(f64(in_len - 1), s))
	i0 := int(math.floor(s))
	return i0, if i0 + 1 < in_len { i0 + 1 } else { i0 }, s - f64(i0)
}

pub fn pn_cubic_weight(x f64) f64 {
	ax := math.abs(x)
	// Keys bicubic kernel (a = -0.75, matching standard bicubic resize).
	if ax <= 1.0 {
		return ((1.25 * ax - 2.25) * ax) * ax + 1.0
	}
	if ax < 2.0 {
		return ((-0.75 * ax + 3.75) * ax - 6.0) * ax + 3.0
	}
	return 0.0
}

fn pn_src_coord(o int, in_len int, out_len int, align_corners bool) f64 {
	if out_len <= 1 {
		return 0.0
	}
	if align_corners {
		return f64(o) * f64(in_len - 1) / f64(out_len - 1)
	}
	return (f64(o) + 0.5) * f64(in_len) / f64(out_len) - 0.5
}

pub fn pn_bicubic_resize_nchw(x []f32, c int, h_in int, w_in int, h_out int, w_out int, align_corners bool) ![]f32 {
	if c <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 || w_out <= 0 || x.len != c * h_in * w_in {
		return error('pn_bicubic_resize_nchw: invalid dims')
	}
	if h_in == h_out && w_in == w_out {
		return x.clone()
	}
	mut out := []f32{len: c * h_out * w_out}
	for oy in 0 .. h_out {
		sy := pn_src_coord(oy, h_in, h_out, align_corners)
		y_base := int(math.floor(sy))
		mut wy := [4]f64{}
		for j in 0 .. 4 {
			wy[j] = pn_cubic_weight(sy - f64(y_base - 1 + j))
		}
		for ox in 0 .. w_out {
			sx := pn_src_coord(ox, w_in, w_out, align_corners)
			x_base := int(math.floor(sx))
			mut wx := [4]f64{}
			for i in 0 .. 4 {
				wx[i] = pn_cubic_weight(sx - f64(x_base - 1 + i))
			}
			for ch in 0 .. c {
				b := ch * h_in * w_in
				mut acc := 0.0
				for j in 0 .. 4 {
					iy := core.clamp_i(y_base - 1 + j, 0, h_in - 1)
					mut row := 0.0
					for i in 0 .. 4 {
						ix := core.clamp_i(x_base - 1 + i, 0, w_in - 1)
						row += wx[i] * f64(x[b + iy * w_in + ix])
					}
					acc += wy[j] * row
				}
				out[ch * h_out * w_out + oy * w_out + ox] = f32(acc)
			}
		}
	}
	return out
}

pub fn pn_bilinear_resize_nchw(x []f32, c int, h_in int, w_in int, h_out int, w_out int, align_corners bool) ![]f32 {
	if c <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 || w_out <= 0 || x.len != c * h_in * w_in {
		return error('pn_bilinear_resize_nchw: invalid dims')
	}
	if h_in == h_out && w_in == w_out {
		return x.clone()
	}
	mut out := []f32{len: c * h_out * w_out}
	for oy in 0 .. h_out {
		y0, y1, wy := pn_interp_coord(oy, h_in, h_out, align_corners)
		for ox in 0 .. w_out {
			x0, x1, wx := pn_interp_coord(ox, w_in, w_out, align_corners)
			for ch in 0 .. c {
				b := ch * h_in * w_in
				v := (f64(x[b + y0 * w_in + x0]) * (1.0 - wx) + f64(x[b + y0 * w_in + x1]) * wx) * (1.0 - wy) +
					(f64(x[b + y1 * w_in + x0]) * (1.0 - wx) + f64(x[b + y1 * w_in + x1]) * wx) * wy
				out[ch * h_out * w_out + oy * w_out + ox] = f32(v)
			}
		}
	}
	return out
}

pub fn pn_adaptive_avg_pool2d(x []f32, c int, h_in int, w_in int, h_out int, w_out int) ![]f32 {
	if c <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 || w_out <= 0 || x.len != c * h_in * w_in {
		return error('pn_adaptive_avg_pool2d: invalid dims')
	}
	mut out := []f32{len: c * h_out * w_out}
	for oy in 0 .. h_out {
		y0, ye := (oy * h_in) / h_out, math.max((oy * h_in) / h_out + 1, ((oy + 1) * h_in + h_out - 1) / h_out)
		for ox in 0 .. w_out {
			x0, xe := (ox * w_in) / w_out, math.max((ox * w_in) / w_out + 1, ((ox + 1) * w_in + w_out - 1) / w_out)
			for ch in 0 .. c {
				mut sum := 0.0
				for iy in y0 .. ye {
					for ix in x0 .. xe {
						sum += f64(x[ch * h_in * w_in + iy * w_in + ix])
					}
				}
				out[ch * h_out * w_out + oy * w_out + ox] = f32(sum / f64((ye - y0) * (xe - x0)))
			}
		}
	}
	return out
}

pub fn pn_layernorm_rows(x []f32, rows int, dim int, gamma []f32, beta []f32, eps f32) ![]f32 {
	if rows <= 0 || dim <= 0 || x.len != rows * dim || gamma.len != dim || beta.len != dim {
		return error('pn_layernorm_rows: invalid shape')
	}
	mut out := []f32{len: x.len}
	for r in 0 .. rows {
		off := r * dim
		mut sum := 0.0
		for i in 0 .. dim {
			sum += f64(x[off + i])
		}
		mean := sum / f64(dim)
		mut vs := 0.0
		for i in 0 .. dim {
			d := f64(x[off + i]) - mean
			vs += d * d
		}
		inv := 1.0 / math.sqrt(vs / f64(dim) + f64(eps))
		for i in 0 .. dim {
			out[off + i] = f32((f64(x[off + i]) - mean) * inv * f64(gamma[i]) + f64(beta[i]))
		}
	}
	return out
}

fn pn_batchnorm2d(x []f32, c int, hw int, gamma []f32, beta []f32, mean []f32, var_buf []f32, eps f32) ![]f32 {
	if c <= 0 || hw <= 0 || x.len != c * hw || gamma.len != c || beta.len != c || mean.len != c
		|| var_buf.len != c {
		return error('pn_batchnorm2d: invalid shape')
	}
	mut out := []f32{len: x.len}
	for ch in 0 .. c {
		if var_buf[ch] < 0.0 {
			return error('pn_batchnorm2d: negative variance at channel ${ch}')
		}
		inv := 1.0 / math.sqrt(f64(var_buf[ch]) + f64(eps))
		for i in 0 .. hw {
			out[ch * hw + i] = f32((f64(x[ch * hw + i]) - f64(mean[ch])) * inv * f64(gamma[ch]) +
				f64(beta[ch]))
		}
	}
	return out
}

fn pn_check_finite(buf []f32, label string) ! {
	for i, v in buf {
		if !core.is_finite_f32(v) { return error('${label}: non-finite ${v} at ${i}') }
	}
}

fn pn_load_tensor(hdr &core.SafetensorsHeader, name string, expected []i64) ![]f32 {
	vals, shape := core.read_safetensors_tensor_f32(hdr, name)!
	if shape != expected {
		return error('tensor ${name}: shape mismatch got=${shape} expected=${expected}')
	}
	pn_check_finite(vals, name)!
	return vals
}

pub fn pn_linear_rows(x []f32, rows int, in_dim int, w_buf []f32, b_buf []f32, out_dim int, opt PnGpuScratchOpt) ![]f32 {
	if rows <= 0 || in_dim <= 0 || out_dim <= 0 || x.len != rows * in_dim
		|| w_buf.len != out_dim * in_dim || (b_buf.len != 0 && b_buf.len != out_dim) {
		return error('pn_linear_rows: invalid shape')
	}
	mut out := []f32{len: rows * out_dim}
	$if cuda ? {
		mut owned_sc := PnGpuScratch{}
		mut sc := if opt.scratch != unsafe { nil } {
			unsafe { opt.scratch }
		} else {
			&owned_sc
		}
		defer {
			if opt.scratch == unsafe { nil } {
				owned_sc.free()
			}
		}
		if sc.sgemm_nt(x, rows, in_dim, w_buf, out_dim, true, mut out) {
			if b_buf.len > 0 {
				for r in 0 .. rows {
					off := r * out_dim
					for o in 0 .. out_dim {
						out[off + o] += b_buf[o]
					}
				}
			}
			return out
		}
		if opt.scratch == unsafe { nil } {
			owned_sc.free()
		}
	}
	_ = opt
	b_ptr := if b_buf.len > 0 { &f32(b_buf.data) } else { unsafe { &f32(nil) } }
	rc := cpu_ops.preproc_linear_f32(&f32(x.data), i32(rows), i32(in_dim), &f32(w_buf.data), b_ptr,
		i32(out_dim), &f32(out.data))
	if rc != 0 {
		return error('pn_linear_rows: kernel failed rc=${rc}')
	}
	return out
}

fn pn_relu_inplace(mut x []f32) {
	for i in 0 .. x.len {
		if x[i] < 0.0 {
			x[i] = 0.0
		}
	}
}

fn pn_gelu_inplace(mut x []f32) {
	inv_s2 := 1.0 / math.sqrt(2.0)
	for i in 0 .. x.len {
		v := f64(x[i])
		x[i] = f32(0.5 * v * (1.0 + math.erf(v * inv_s2)))
	}
}

fn pn_add_inplace(mut a []f32, b []f32) ! {
	if a.len != b.len {
		return error('pn_add_inplace: length mismatch ${a.len} != ${b.len}')
	}
	for i in 0 .. a.len {
		a[i] += b[i]
	}
}

fn pn_concat(tensors [][]f32) []f32 {
	mut out := []f32{}
	for t in tensors {
		out << t
	}
	return out
}

pub struct PnConvLayer {
	weight    []f32
	bias      []f32
	k         int
	stride    int
	pad       int
	groups    int = 1
	transpose bool
pub:
	c_in  int
	c_out int
}

fn pn_load_conv(hdr &core.SafetensorsHeader, prefix string, c_in int, c_out int, k int, stride int, pad int, groups int, with_bias bool, transpose bool) !PnConvLayer {
	w_shape := if transpose {
		[i64(c_in), i64(c_out), i64(k), i64(k)]
	} else {
		[i64(c_out), i64(c_in / groups), i64(k), i64(k)]
	}
	return PnConvLayer{
		weight:    pn_load_tensor(hdr, '${prefix}.weight', w_shape)!
		bias:      if with_bias {
			pn_load_tensor(hdr, '${prefix}.bias', [i64(c_out)])!
		} else {
			[]f32{}
		}
		c_in:      c_in
		c_out:     c_out
		k:         k
		stride:    stride
		pad:       pad
		groups:    groups
		transpose: transpose
	}
}

fn (l &PnConvLayer) forward_sc(x []f32, h int, w int, mut sc PnGpuScratch) !([]f32, int, int) {
	if l.transpose {
		return pn_conv_transpose2d_nchw(x, l.c_in, h, w, l.weight, l.bias, l.c_out, l.k, l.k,
			l.stride, l.pad, scratch: &sc)
	}
	return pn_conv2d_nchw(x, l.c_in, h, w, l.weight, l.bias, l.c_out, l.k, l.k, l.stride, l.pad,
		l.groups, scratch: &sc)
}

fn (l &PnConvLayer) forward(x []f32, h int, w int) !([]f32, int, int) {
	if l.transpose {
		return pn_conv_transpose2d_nchw(x, l.c_in, h, w, l.weight, l.bias, l.c_out, l.k, l.k,
			l.stride, l.pad)
	}
	return pn_conv2d_nchw(x, l.c_in, h, w, l.weight, l.bias, l.c_out, l.k, l.k, l.stride, l.pad,
		l.groups)
}

struct PnConvBn {
	conv    PnConvLayer
	gamma   []f32
	beta    []f32
	mean    []f32
	var_buf []f32
	eps     f32
}

fn pn_load_conv_bn(hdr &core.SafetensorsHeader, prefix string, c_in int, c_out int, k int, stride int, pad int, groups int, eps f32) !PnConvBn {
	return PnConvBn{
		conv:    pn_load_conv(hdr, '${prefix}.conv', c_in, c_out, k, stride, pad, groups, false,
			false)!
		gamma:   pn_load_tensor(hdr, '${prefix}.bn.weight', [i64(c_out)])!
		beta:    pn_load_tensor(hdr, '${prefix}.bn.bias', [i64(c_out)])!
		mean:    pn_load_tensor(hdr, '${prefix}.bn.running_mean', [i64(c_out)])!
		var_buf: pn_load_tensor(hdr, '${prefix}.bn.running_var', [i64(c_out)])!
		eps:     eps
	}
}

fn (cb &PnConvBn) forward(x []f32, h int, w int, use_relu6 bool, use_relu bool) !([]f32, int, int) {
	y, oh, ow := cb.conv.forward(x, h, w)!
	mut bn := pn_batchnorm2d(y, cb.conv.c_out, oh * ow, cb.gamma, cb.beta, cb.mean, cb.var_buf,
		cb.eps)!
	if use_relu6 {
		for i in 0 .. bn.len {
			bn[i] = f32(math.min(6.0, math.max(0.0, f64(bn[i]))))
		}
	} else if use_relu {
		pn_relu_inplace(mut bn)
	}
	return bn, oh, ow
}

// 1. Monocular Depth: Transformer Backbone + Reassemble + Multi-scale Fusion.

// DepthInputNorm selects RGB input standardization for depth ViT preprocessing.
pub enum DepthInputNorm {
	midas
	imagenet
	custom
}

pub struct DepthVitConfig {
pub:
	patch_size      int = 16
	embed_dim       int
	num_heads       int
	mlp_dim         int
	num_layers      int
	hook_layers     [4]int
	reassemble_dims [4]int
	fusion_dim      int
	head_mid_dim    int
	eps             f32    = 1e-6
	readout_mode    string = 'project'
	base_grid_h     int
	base_grid_w     int
	input_norm      DepthInputNorm = .midas
	norm_mean       [3]f32         = [f32(0.5), 0.5, 0.5]!
	norm_std        [3]f32         = [f32(0.5), 0.5, 0.5]!
}

// depth_anything_v2_small_config returns the canonical ViT-S/14 configuration
// for Depth Anything V2 Small (DINOv2-S backbone + DPT head).
pub fn depth_anything_v2_small_config() DepthVitConfig {
	return DepthVitConfig{
		patch_size:      14
		embed_dim:       384
		num_heads:       6
		mlp_dim:         1536
		num_layers:      12
		hook_layers:     [2, 5, 8, 11]!
		reassemble_dims: [48, 96, 192, 384]!
		fusion_dim:      64
		head_mid_dim:    32
		base_grid_h:     37
		base_grid_w:     37
		readout_mode:    'ignore'
		input_norm:      .imagenet
	}
}

pub fn depth_norm_params(cfg &DepthVitConfig) !([3]f32, [3]f32) {
	if cfg.input_norm == .imagenet {
		return [f32(0.485), 0.456, 0.406]!, [f32(0.229), 0.224, 0.225]!
	}
	if cfg.input_norm == .midas {
		return [f32(0.5), 0.5, 0.5]!, [f32(0.5), 0.5, 0.5]!
	}
	for ch in 0 .. 3 {
		if !core.is_finite_f32(cfg.norm_mean[ch]) || !core.is_finite_f32(cfg.norm_std[ch])
			|| cfg.norm_std[ch] <= 0.0 {
			return error('depth_norm_params: invalid custom mean/std at channel ${ch}')
		}
	}
	return cfg.norm_mean, cfg.norm_std
}

pub struct PnPair {
pub:
	w []f32
	b []f32
}

fn pn_load_pair(hdr &core.SafetensorsHeader, p string, w_shape []i64, b_len int) !PnPair {
	return PnPair{pn_load_tensor(hdr, '${p}.weight', w_shape)!, pn_load_tensor(hdr, '${p}.bias', [i64(b_len)])!}
}

fn pn_run_3conv_sc(x []f32, h int, w int, c1 &PnConvLayer, c2 &PnConvLayer, c3 &PnConvLayer, mut sc PnGpuScratch) !([]f32, int, int) {
	mut y1, h1, w1 := c1.forward_sc(x, h, w, mut sc)!
	pn_relu_inplace(mut y1)
	mut y2, h2, w2 := c2.forward_sc(y1, h1, w1, mut sc)!
	pn_relu_inplace(mut y2)
	return c3.forward_sc(y2, h2, w2, mut sc)
}

fn pn_run_3conv(x []f32, h int, w int, c1 &PnConvLayer, c2 &PnConvLayer, c3 &PnConvLayer) !([]f32, int, int) {
	mut sc := PnGpuScratch{}
	defer {
		sc.free()
	}
	return pn_run_3conv_sc(x, h, w, c1, c2, c3, mut sc)
}

pub struct DepthVitBlock {
	ln1  PnPair
	qkv  PnPair
	proj PnPair
	ln2  PnPair
	fc1  PnPair
	fc2  PnPair
pub:
	ls1 []f32
	ls2 []f32
}

struct DepthFusionBlock {
	res      []PnConvLayer
	out_conv PnConvLayer
}

pub struct DepthModelWeights {
	patch_embed   PnConvLayer
	cls_token     []f32
	pos_embed     []f32
	reasm_readout []PnPair
	reasm_proj    []PnConvLayer
	reasm_resize  []PnConvLayer
	layer_rn      []PnConvLayer
	fusions       []DepthFusionBlock
	head_c1       PnConvLayer
pub:
	cfg         DepthVitConfig
	blocks      []DepthVitBlock
	backbone_ln PnPair
	head_c2     PnConvLayer
	head_c3     PnConvLayer
}

// load_depth_weights loads and strictly validates a vision-transformer multi-scale depth model.
pub fn load_depth_weights(path string, cfg &DepthVitConfig) !DepthModelWeights {
	if cfg.patch_size <= 0 || cfg.embed_dim <= 0 || cfg.num_heads <= 0
		|| cfg.embed_dim % cfg.num_heads != 0 || cfg.mlp_dim <= 0 || cfg.num_layers <= 0
		|| cfg.fusion_dim < 4 || cfg.base_grid_h <= 0 || cfg.base_grid_w <= 0
		|| (cfg.readout_mode != 'project' && cfg.readout_mode != 'add' && cfg.readout_mode != 'ignore') {
		return error('load_depth_weights: invalid DepthVitConfig')
	}
	depth_norm_params(cfg)!
	for i in 0 .. 4 {
		if cfg.hook_layers[i] < 0 || cfg.hook_layers[i] >= cfg.num_layers
			|| cfg.reassemble_dims[i] <= 0 {
			return error('load_depth_weights: invalid hook/reassemble config at ${i}')
		}
	}
	hdr := core.read_safetensors_header(path)!
	d, f, ps := cfg.embed_dim, cfg.fusion_dim, cfg.patch_size
	mut blocks := []DepthVitBlock{cap: cfg.num_layers}
	for i in 0 .. cfg.num_layers {
		bp := 'backbone.blocks.${i}'
		ls1 := if '${bp}.ls1.weight' in hdr.tensors {
			pn_load_tensor(&hdr, '${bp}.ls1.weight', [i64(d)])!
		} else {
			[]f32{}
		}
		ls2 := if '${bp}.ls2.weight' in hdr.tensors {
			pn_load_tensor(&hdr, '${bp}.ls2.weight', [i64(d)])!
		} else {
			[]f32{}
		}
		blocks << DepthVitBlock{
			ln1:  pn_load_pair(&hdr, '${bp}.ln1', [i64(d)], d)!
			qkv:  pn_load_pair(&hdr, '${bp}.attn.qkv', [i64(3 * d), i64(d)], 3 * d)!
			proj: pn_load_pair(&hdr, '${bp}.attn.proj', [i64(d), i64(d)], d)!
			ls1:  ls1
			ln2:  pn_load_pair(&hdr, '${bp}.ln2', [i64(d)], d)!
			fc1:  pn_load_pair(&hdr, '${bp}.mlp.fc1', [i64(cfg.mlp_dim), i64(d)], cfg.mlp_dim)!
			fc2:  pn_load_pair(&hdr, '${bp}.mlp.fc2', [i64(d), i64(cfg.mlp_dim)], d)!
			ls2:  ls2
		}
	}
	has_bln_w := 'backbone.layernorm.weight' in hdr.tensors
	has_bln_b := 'backbone.layernorm.bias' in hdr.tensors
	if has_bln_w != has_bln_b {
		return error('load_depth_weights: incomplete backbone.layernorm (weight=${has_bln_w}, bias=${has_bln_b})')
	}
	backbone_ln := if has_bln_w {
		pn_load_pair(&hdr, 'backbone.layernorm', [i64(d)], d)!
	} else {
		PnPair{}
	}
	head_mid := if cfg.head_mid_dim > 0 { cfg.head_mid_dim } else { f / 4 }
	mut readout, mut r_proj, mut r_resize, mut layer_rn, mut fusions := []PnPair{cap: 4}, []PnConvLayer{cap: 4}, []PnConvLayer{cap: 4}, []PnConvLayer{cap: 4}, []DepthFusionBlock{cap: 4}
	for i in 0 .. 4 {
		rd := cfg.reassemble_dims[i]
		readout << if cfg.readout_mode == 'project' {
			pn_load_pair(&hdr, 'reassemble.${i}.readout', [i64(d), i64(2 * d)], d)!
		} else {
			PnPair{}
		}
		r_proj << pn_load_conv(&hdr, 'reassemble.${i}.proj', d, rd, 1, 1, 0, 1, true, false)!
		r_resize << match i {
			0 { pn_load_conv(&hdr, 'reassemble.${i}.resize', rd, rd, 4, 4, 0, 1, true, true)! }
			1 { pn_load_conv(&hdr, 'reassemble.${i}.resize', rd, rd, 2, 2, 0, 1, true, true)! }
			2 { pn_load_conv(&hdr, 'reassemble.${i}.resize', rd, rd, 1, 1, 0, 1, true, false)! }
			else { pn_load_conv(&hdr, 'reassemble.${i}.resize', rd, rd, 3, 2, 1, 1, true, false)! }
		}
		layer_rn << pn_load_conv(&hdr, 'layer_rn.${i}', rd, f, 3, 1, 1, 1, false, false)!
		fp := 'fusion.${i}'
		fusions << DepthFusionBlock{
			res:      [
				pn_load_conv(&hdr, '${fp}.res1.conv1', f, f, 3, 1, 1, 1, true, false)!,
				pn_load_conv(&hdr, '${fp}.res1.conv2', f, f, 3, 1, 1, 1, true, false)!,
				pn_load_conv(&hdr, '${fp}.res2.conv1', f, f, 3, 1, 1, 1, true, false)!,
				pn_load_conv(&hdr, '${fp}.res2.conv2', f, f, 3, 1, 1, 1, true, false)!,
			]
			out_conv: pn_load_conv(&hdr, '${fp}.out_conv', f, f, 1, 1, 0, 1, true, false)!
		}
	}
	return DepthModelWeights{
		cfg:           *cfg
		patch_embed:   pn_load_conv(&hdr, 'backbone.patch_embed', 3, d, ps, ps, 0, 1, true, false)!
		cls_token:     pn_load_tensor(&hdr, 'backbone.cls_token', [i64(1), i64(d)])!
		pos_embed:     pn_load_tensor(&hdr, 'backbone.pos_embed', [
			i64(1 + cfg.base_grid_h * cfg.base_grid_w),
			i64(d),
		])!
		blocks:        blocks
		backbone_ln:   backbone_ln
		reasm_readout: readout
		reasm_proj:    r_proj
		reasm_resize:  r_resize
		layer_rn:      layer_rn
		fusions:       fusions
		head_c1:       pn_load_conv(&hdr, 'head.conv1', f, f / 2, 3, 1, 1, 1, true, false)!
		head_c2:       pn_load_conv(&hdr, 'head.conv2', f / 2, head_mid, 3, 1, 1, 1, true, false)!
		head_c3:       pn_load_conv(&hdr, 'head.conv3', head_mid, 1, 1, 1, 0, 1, true, false)!
	}
}

fn depth_vit_block_forward(tokens []f32, n_tok int, dim int, num_heads int, blk &DepthVitBlock, eps f32, mut sc PnGpuScratch) ![]f32 {
	qkv := pn_linear_rows(pn_layernorm_rows(tokens, n_tok, dim, blk.ln1.w, blk.ln1.b, eps)!, n_tok, dim, blk.qkv.w, blk.qkv.b, 3 * dim, scratch: &sc)!
	mut attn := []f32{len: n_tok * dim}
	q_ptr := &f32(qkv.data)
	k_ptr := unsafe { q_ptr + dim }
	v_ptr := unsafe { q_ptr + 2 * dim }
	rc := cpu_ops.preproc_mhsa_f32(q_ptr, i32(3 * dim), k_ptr, i32(3 * dim), v_ptr, i32(3 * dim),
		i32(n_tok), i32(n_tok), i32(dim), i32(num_heads), &f32(attn.data))
	if rc != 0 {
		return error('depth_vit_block_forward: mhsa failed rc=${rc}')
	}
	mut x := tokens.clone()
	mut attn_out := pn_linear_rows(attn, n_tok, dim, blk.proj.w, blk.proj.b, dim, scratch: &sc)!
	if blk.ls1.len == dim {
		for r in 0 .. n_tok {
			for c in 0 .. dim {
				attn_out[r * dim + c] *= blk.ls1[c]
			}
		}
	}
	pn_add_inplace(mut x, attn_out)!
	mlp_d := blk.fc1.w.len / dim
	mut hid := pn_linear_rows(pn_layernorm_rows(x, n_tok, dim, blk.ln2.w, blk.ln2.b, eps)!, n_tok, dim, blk.fc1.w, blk.fc1.b, mlp_d, scratch: &sc)!
	pn_gelu_inplace(mut hid)
	mut mlp_out := pn_linear_rows(hid, n_tok, mlp_d, blk.fc2.w, blk.fc2.b, dim, scratch: &sc)!
	if blk.ls2.len == dim {
		for r in 0 .. n_tok {
			for c in 0 .. dim {
				mlp_out[r * dim + c] *= blk.ls2[c]
			}
		}
	}
	pn_add_inplace(mut x, mlp_out)!
	return x
}

fn pn_res_unit(x []f32, h int, w int, c1 &PnConvLayer, c2 &PnConvLayer, mut sc PnGpuScratch) ![]f32 {
	mut a := x.clone()
	pn_relu_inplace(mut a)
	mut y, h1, w1 := c1.forward_sc(a, h, w, mut sc)!
	pn_relu_inplace(mut y)
	mut out := x.clone()
	z, _, _ := c2.forward_sc(y, h1, w1, mut sc)!
	pn_add_inplace(mut out, z)!
	return out
}

fn depth_fusion_forward(blk &DepthFusionBlock, feat []f32, skip []f32, c int, h int, w int, th int, tw int, mut sc PnGpuScratch) !([]f32, int, int) {
	mut cur := feat.clone()
	if skip.len > 0 {
		pn_add_inplace(mut cur, pn_res_unit(skip, h, w, &blk.res[0], &blk.res[1], mut sc)!)!
	}
	cur = pn_res_unit(cur, h, w, &blk.res[2], &blk.res[3], mut sc)!
	return blk.out_conv.forward_sc(pn_bilinear_resize_nchw(cur, c, h, w, th, tw, true)!, th, tw, mut sc)
}

fn pn_pad_edge_nchw(x []f32, c int, h int, w int, pad_h int, pad_w int) []f32 {
	if h == pad_h && w == pad_w {
		return x
	}
	mut out := []f32{len: c * pad_h * pad_w}
	for ch in 0 .. c {
		sb, db := ch * h * w, ch * pad_h * pad_w
		for y in 0 .. pad_h {
			sy := if y < h { y } else { h - 1 }
			for xx in 0 .. pad_w {
				sx := if xx < w { xx } else { w - 1 }
				out[db + y * pad_w + xx] = x[sb + sy * w + sx]
			}
		}
	}
	return out
}

// depth_forward_nchw runs the full transformer + reassemble + multi-scale fusion depth graph.
pub fn depth_forward_nchw(model &DepthModelWeights, nchw []f32, h int, w int, opt PreprocCancelOpt) ![]f32 {
	cancel_check := opt.cancel_check
	cfg := &model.cfg
	if h <= 0 || w <= 0 || nchw.len != 3 * h * w {
		return error('depth_forward_nchw: invalid input buffer for ${w}x${h}')
	}
	pn_check_cancelled(cancel_check, 'depth_forward_nchw:init')!
	pn_check_finite(nchw, 'depth_forward_nchw: input')!
	mut sc := PnGpuScratch{}
	defer {
		sc.free()
	}
	ps := cfg.patch_size
	pad_h := ((h + ps - 1) / ps) * ps
	pad_w := ((w + ps - 1) / ps) * ps
	padded := pn_pad_edge_nchw(nchw, 3, h, w, pad_h, pad_w)
	d := cfg.embed_dim
	patches, gh, gw := model.patch_embed.forward_sc(padded, pad_h, pad_w, mut sc)!
	np := gh * gw
	mut tokens := []f32{len: (1 + np) * d}
	for k in 0 .. d {
		tokens[k] = model.cls_token[k] + model.pos_embed[k]
	}
	bhw, mut bp := cfg.base_grid_h * cfg.base_grid_w, []f32{len: d * cfg.base_grid_h * cfg.base_grid_w}
	for idx in 0 .. bhw * d {
		bp[(idx % d) * bhw + idx / d] = model.pos_embed[d + idx]
	}
	pos := pn_bicubic_resize_nchw(bp, d, cfg.base_grid_h, cfg.base_grid_w, gh, gw, false)!
	for idx in 0 .. np * d {
		tokens[d + idx] = patches[(idx % d) * np + idx / d] + pos[(idx % d) * np + idx / d]
	}
	mut hooked := [][]f32{len: 4, init: []f32{len: tokens.len}}
	for li in 0 .. cfg.num_layers {
		pn_check_cancelled(cancel_check, 'depth_forward_nchw:vit_block')!
		tokens = depth_vit_block_forward(tokens, 1 + np, d, cfg.num_heads, &model.blocks[li], cfg.eps, mut sc)!
		for hi in 0 .. 4 {
			if cfg.hook_layers[hi] == li {
				copy(mut hooked[hi], tokens)
			}
		}
	}
	mut rn_f, mut rn_h, mut rn_w := [][]f32{len: 4}, [4]int{}, [4]int{}
	has_bln := model.backbone_ln.w.len == d && model.backbone_ln.b.len == d
	mut grid := []f32{len: d * np}
	mut cat := []f32{len: np * 2 * d}
	for i in 0 .. 4 {
		pn_check_cancelled(cancel_check, 'depth_forward_nchw:reassemble')!
		tk := if has_bln {
			pn_layernorm_rows(hooked[i], 1 + np, d, model.backbone_ln.w, model.backbone_ln.b, cfg.eps)!
		} else {
			hooked[i]
		}
		if cfg.readout_mode == 'project' {
			for idx in 0 .. np * d {
				p, k := idx / d, idx % d
				cat[p * 2 * d + k], cat[p * 2 * d + d + k] = tk[d + idx], tk[k]
			}
			mut proj := pn_linear_rows(cat, np, 2 * d, model.reasm_readout[i].w, model.reasm_readout[i].b, d, scratch: &sc)!
			pn_gelu_inplace(mut proj)
			for idx in 0 .. np * d {
				grid[(idx % d) * np + idx / d] = proj[idx]
			}
		} else {
			cls_scale := if cfg.readout_mode == 'add' { f32(1.0) } else { f32(0.0) }
			for idx in 0 .. np * d {
				grid[(idx % d) * np + idx / d] = tk[d + idx] + cls_scale * tk[idx % d]
			}
		}
		p1, ph1, pw1 := model.reasm_proj[i].forward_sc(grid, gh, gw, mut sc)!
		p2, ph2, pw2 := model.reasm_resize[i].forward_sc(p1, ph1, pw1, mut sc)!
		rn_f[i], rn_h[i], rn_w[i] = model.layer_rn[i].forward_sc(p2, ph2, pw2, mut sc)!
	}
	pn_check_cancelled(cancel_check, 'depth_forward_nchw:fusion_3')!
	mut cur, mut ch, mut cw := depth_fusion_forward(&model.fusions[3], rn_f[3], []f32{}, cfg.fusion_dim, rn_h[3], rn_w[3], rn_h[2], rn_w[2], mut sc)!
	for i in [2, 1, 0] {
		pn_check_cancelled(cancel_check, 'depth_forward_nchw:fusion')!
		th, tw := if i > 0 { rn_h[i - 1] } else { ch * 2 }, if i > 0 { rn_w[i - 1] } else { cw * 2 }
		cur, ch, cw = depth_fusion_forward(&model.fusions[i], cur, rn_f[i], cfg.fusion_dim, ch, cw, th, tw, mut sc)!
	}
	pn_check_cancelled(cancel_check, 'depth_forward_nchw:head')!
	h1, hh1, hw1 := model.head_c1.forward_sc(cur, ch, cw, mut sc)!
	mut h2, hh2, hw2 := model.head_c2.forward_sc(pn_bilinear_resize_nchw(h1, model.head_c1.c_out, hh1, hw1, h, w, true)!, h, w, mut sc)!
	pn_relu_inplace(mut h2)
	mut out, _, _ := model.head_c3.forward_sc(h2, hh2, hw2, mut sc)!
	pn_relu_inplace(mut out)
	pn_check_finite(out, 'depth_forward_nchw: output')!
	return out
}

// normalize_depth_to_rgb maps a scalar depth/disparity field to an 8-bit RGB image safely.
pub fn normalize_depth_to_rgb(depth []f32, h int, w int, invert bool) ![]u8 {
	if h <= 0 || w <= 0 || depth.len != h * w {
		return error('normalize_depth_to_rgb: invalid depth length ${depth.len} for ${w}x${h}')
	}
	pn_check_finite(depth, 'normalize_depth_to_rgb')!
	mut min_v, mut max_v, mut gray := f64(depth[0]), f64(depth[0]), []u8{len: depth.len}
	for v in depth {
		min_v, max_v = math.min(min_v, f64(v)), math.max(max_v, f64(v))
	}
	if max_v - min_v <= 1e-12 {
		return gray_to_rgb(gray)
	}
	for i, v in depth {
		val := (f64(v) - min_v) * (255.0 / (max_v - min_v))
		gray[i] = clamp_u8_f32(f32(if invert { 255.0 - val } else { val }))
	}
	return gray_to_rgb(gray)
}

// depth_preprocess_rgb runs full depth inference on an RGB8 image and normalizes to RGB8.
pub fn depth_preprocess_rgb(model &DepthModelWeights, rgb []u8, h int, w int, invert bool) ![]u8 {
	if h <= 0 || w <= 0 || rgb.len != h * w * 3 {
		return error('depth_preprocess_rgb: invalid RGB buffer for ${w}x${h}')
	}
	hw := h * w
	mean, std := depth_norm_params(&model.cfg)!
	mut nchw := []f32{len: 3 * hw}
	for i in 0 .. hw {
		for ch in 0 .. 3 {
			nchw[ch * hw + i] = (f32(rgb[i * 3 + ch]) / 255.0 - mean[ch]) / std[ch]
		}
	}
	return normalize_depth_to_rgb(depth_forward_nchw(model, nchw, h, w)!, h, w, invert)
}

// depth_preprocess_rgb_resized downscales the input with aspect ratio preserved so
// max(rh, rw) <= max_side, executes depth_forward_nchw, bilinearly resizes the
// scalar depth map back to exact h*w, and returns (normalized_rgb8, scalar_depth_hw).
pub fn depth_preprocess_rgb_resized(model &DepthModelWeights, rgb []u8, h int, w int, max_side int, invert bool, opt PreprocCancelOpt) !([]u8, []f32) {
	cancel_check := opt.cancel_check
	if h <= 0 || w <= 0 || max_side <= 0 || rgb.len != h * w * 3 {
		return error('depth_preprocess_rgb_resized: invalid args (${w}x${h}, max_side=${max_side})')
	}
	pn_check_cancelled(cancel_check, 'depth_preprocess_rgb_resized:init')!
	hw := h * w
	mean, std := depth_norm_params(&model.cfg)!
	mut nchw := []f32{len: 3 * hw}
	for i in 0 .. hw {
		for ch in 0 .. 3 {
			nchw[ch * hw + i] = (f32(rgb[i * 3 + ch]) / 255.0 - mean[ch]) / std[ch]
		}
	}
	mut rh := h
	mut rw := w
	if h > max_side || w > max_side {
		scale := f64(max_side) / f64(if h > w { h } else { w })
		rh = int(math.max(1.0, math.round(f64(h) * scale)))
		rw = int(math.max(1.0, math.round(f64(w) * scale)))
	}
	inp := if rh != h || rw != w {
		pn_bilinear_resize_nchw(nchw, 3, h, w, rh, rw, false)!
	} else {
		nchw
	}
	depth_sm := depth_forward_nchw(model, inp, rh, rw, opt)!
	depth_hw := if rh != h || rw != w {
		pn_bilinear_resize_nchw(depth_sm, 1, rh, rw, h, w, true)!
	} else {
		depth_sm
	}
	rgb_out := normalize_depth_to_rgb(depth_hw, h, w, invert)!
	return rgb_out, depth_hw
}

// 2. Surface Normal: Depth-to-Normal Integrator + Neural Normal Head.

pub enum NormalOperator {
	sobel
	scharr
}

// NormalConvention selects tangent-space green-channel handedness (+Y up vs -Y down).
pub enum NormalConvention {
	opengl
	directx
}

pub struct NormalHeadConfig {
pub:
	in_channels     int              = 4
	hidden_channels int              = 32
	eps             f32              = 1e-6
	convention      NormalConvention = .opengl
}

pub struct NormalHeadWeights {
	cfg NormalHeadConfig
	c1  PnConvLayer
	c2  PnConvLayer
	c3  PnConvLayer
}

// depth_to_normal_rgb converts a scalar depth map to OpenGL (+Y up) tangent-space RGB surface normals.
pub fn depth_to_normal_rgb(depth []f32, h int, w int, strength f32, op NormalOperator) ![]u8 {
	return depth_to_normal_rgb_with_convention(depth, h, w, strength, op, .opengl)
}

// depth_to_normal_rgb_with_convention converts a scalar depth map to tangent-space RGB normals.
pub fn depth_to_normal_rgb_with_convention(depth []f32, h int, w int, strength f32, op NormalOperator, conv NormalConvention) ![]u8 {
	if h <= 0 || w <= 0 || depth.len != h * w || !core.is_finite_f32(strength) || strength < 0.0 {
		return error('depth_to_normal_rgb: invalid args')
	}
	pn_check_finite(depth, 'depth_to_normal_rgb')!
	mut out := []u8{len: h * w * 3}
	denom := if op == .sobel { 8.0 } else { 32.0 }
	st, y_sign := f64(strength), if conv == .directx { -1.0 } else { 1.0 }
	for y in 0 .. h {
		for x in 0 .. w {
			gx, gy := if op == .sobel {
				sobel_at(depth, h, w, y, x)
			} else {
				scharr_at(depth, h, w, y, x)
			}
			nx, ny, base := -st * f64(gx) / denom, y_sign * (-st * f64(gy) / denom), (y * w + x) * 3
			inv := 1.0 / math.sqrt(nx * nx + ny * ny + 1.0)
			out[base], out[base + 1], out[base + 2] = clamp_u8_f32(f32((nx * inv + 1.0) * 127.5)), clamp_u8_f32(f32((ny * inv + 1.0) * 127.5)), clamp_u8_f32(f32((inv + 1.0) * 127.5))
		}
	}
	return out
}

// load_normal_head_weights strictly loads neural normal-estimation head weights from safetensors.
pub fn load_normal_head_weights(path string, cfg NormalHeadConfig) !NormalHeadWeights {
	if cfg.in_channels <= 0 || cfg.hidden_channels <= 0 {
		return error('load_normal_head_weights: invalid channels')
	}
	hdr := core.read_safetensors_header(path)!
	return NormalHeadWeights{
		cfg: cfg
		c1:  pn_load_conv(&hdr, 'normal.conv1', cfg.in_channels, cfg.hidden_channels, 3, 1, 1, 1, true, false)!
		c2:  pn_load_conv(&hdr, 'normal.conv2', cfg.hidden_channels, cfg.hidden_channels, 3, 1, 1, 1, true, false)!
		c3:  pn_load_conv(&hdr, 'normal.conv3', cfg.hidden_channels, 3, 1, 1, 0, 1, true, false)!
	}
}

// normal_head_forward_rgb_with_convention predicts unit surface normals with explicit Y handedness.
pub fn normal_head_forward_rgb_with_convention(model &NormalHeadWeights, feat_nchw []f32, h int, w int, conv NormalConvention) ![]u8 {
	pn_check_finite(feat_nchw, 'normal_head_forward_rgb: input')!
	mut sc := PnGpuScratch{}
	defer {
		sc.free()
	}
	y3, oh, ow := pn_run_3conv_sc(feat_nchw, h, w, &model.c1, &model.c2, &model.c3, mut sc)!
	pn_check_finite(y3, 'normal_head_forward_rgb: output')!
	hw, y_sign := oh * ow, if conv == .directx { -1.0 } else { 1.0 }
	mut out := []u8{len: hw * 3}
	for i in 0 .. hw {
		vx, vy, vz := f64(y3[i]), y_sign * f64(y3[hw + i]), f64(y3[2 * hw + i])
		inv := 1.0 / math.sqrt(vx * vx + vy * vy + vz * vz + f64(model.cfg.eps))
		out[i * 3], out[i * 3 + 1], out[i * 3 + 2] = clamp_u8_f32(f32((vx * inv + 1.0) * 127.5)), clamp_u8_f32(f32((vy * inv + 1.0) * 127.5)), clamp_u8_f32(f32((vz * inv + 1.0) * 127.5))
	}
	return out
}
