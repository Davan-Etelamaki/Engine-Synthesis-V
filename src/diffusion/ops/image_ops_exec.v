// Typed GPU/SIMD image-ops batch executor (tone, fx, selection, warp, draw/retouch).
// Dispatches to CUDA kernels when built with -d cuda and a GPU is present, else AVX2/NEON C.
module ops

import cuda
import math
import diffusion.core
import diffusion.imaging
import sys.cpu_ops

const max_image_ops_dim = 8192
const max_image_ops_pixels = i64(8192) * 8192
const max_image_ops_batch = 128

pub struct ImageOpItem {
pub:
	op            string
	mode          string
	params        map[string]f64
	color         [4]f32
	color2        [4]f32
	points        []f32
	strokes       []f32
	stops         []f32
	curve_r       []f32
	curve_g       []f32
	curve_b       []f32
	mask_b        []u8
	invert        bool
	contiguous    bool = true
	use_selection bool = true
}

pub struct ImageOpBatchRequest {
pub:
	rgba       []u8
	width      int
	height     int
	selection  []u8
	ops        []ImageOpItem
	subject_fn fn ([]u8, int, int) ![]u8 = unsafe { nil }
}

pub struct ImageOpBatchResult {
pub:
	ok                 bool
	error_op_index     int = -1
	error_op           string
	error_reason       string
	rgba               []u8
	width              int
	height             int
	selection          []u8
	selection_active   bool
	selection_coverage f64
	selection_bbox     [4]int
	applied_count      int
}

fn op_err(idx int, op string, reason string) ImageOpBatchResult {
	return ImageOpBatchResult{ ok: false, error_op_index: idx, error_op: op, error_reason: reason }
}

fn has_finite_param(m map[string]f64, key string) bool {
	if v := m[key] {
		return !math.is_nan(v) && !math.is_inf(v, 0)
	}
	return false
}

fn param_f64(m map[string]f64, key string, fallback f64) f64 {
	if v := m[key] {
		if !math.is_nan(v) && !math.is_inf(v, 0) {
			return v
		}
	}
	return fallback
}

fn param_f32(m map[string]f64, key string, fallback f32) f32 {
	return f32(param_f64(m, key, f64(fallback)))
}

fn param_int(m map[string]f64, key string, fallback int) int {
	return int(math.round(param_f64(m, key, f64(fallback))))
}

fn clamp_f32(v f32, lo f32, hi f32) f32 {
	return if v < lo { lo } else if v > hi { hi } else { v }
}

fn clamp_u8_val(v f64) u8 {
	return if math.is_nan(v) || v <= 0.0 { u8(0) } else if v >= 255.0 { u8(255) } else { u8(math.round(v)) }
}

fn has_cuda_gpu() bool {
	$if cuda ? {
		return cuda.device_count() > 0
	}
	return false
}

fn ops_create_stream() !cuda.Stream {
	$if cuda ? {
		s := cuda.stream_create_non_blocking()
		if s == unsafe { nil } {
			return error('failed to create non-blocking CUDA stream for image ops')
		}
		return s
	}
	return unsafe { nil }
}

fn ops_cleanup_gpu(stream cuda.Stream, ptrs []voidptr) {
	$if cuda ? {
		if stream != unsafe { nil } {
			rc := cuda.stream_synchronize(stream)
			if rc != 0 {
				eprintln('[image_ops] WARN: cuda.stream_synchronize during cleanup failed: rc=${rc}')
			}
		}
		for p in ptrs {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		if stream != unsafe { nil } {
			cuda.stream_destroy(stream)
		}
	}
}

fn cuda_upload_on_stream(host_ptr voidptr, bytes u64, stream cuda.Stream) !voidptr {
	if host_ptr == unsafe { nil } || bytes == 0 {
		return unsafe { nil }
	}
	d_ptr := cuda.malloc_device(bytes)!
	if cuda.memcpy_async(d_ptr, host_ptr, bytes, cuda.cuda_memcpy_host_to_device, stream) != 0 {
		if stream != unsafe { nil } {
			rc := cuda.stream_synchronize(stream)
			if rc != 0 {
				eprintln('[image_ops] WARN: cuda.stream_synchronize after H2D error failed: rc=${rc}')
			}
		}
		cuda.free_device(d_ptr)
		return error('cuda H2D copy failed (${bytes} bytes)')
	}
	return d_ptr
}

fn ops_upload_tracked(host_ptr voidptr, bytes u64, stream cuda.Stream, mut d_ptrs []voidptr) !voidptr {
	if host_ptr == unsafe { nil } || bytes == 0 {
		return unsafe { nil }
	}
	p := cuda_upload_on_stream(host_ptr, bytes, stream)!
	d_ptrs << p
	return p
}

fn ops_alloc_tracked(bytes u64, mut d_ptrs []voidptr) !voidptr {
	if bytes == 0 {
		return unsafe { nil }
	}
	p := cuda.malloc_device(bytes)!
	d_ptrs << p
	return p
}

fn ops_d2h_and_sync(dst_ptr voidptr, d_src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	if cuda.memcpy_async(dst_ptr, d_src, bytes, cuda.cuda_memcpy_device_to_host, stream) != 0 {
		return error('${label} cuda D2H failed')
	}
	if cuda.stream_synchronize(stream) != 0 {
		return error('${label} cuda stream sync failed')
	}
}

fn run_tone_kernel(src []u8, mask []u8, w int, h int, params [24]f32, lut []u8) ![]u8 {
	mut dst := []u8{len: src.len}
	n_rgba := u64(w) * u64(h) * 4
	n_mask := u64(w) * u64(h)
	has_mask := mask.len == w * h
	has_lut := lut.len == 768
	$if cuda ? {
		if has_cuda_gpu() {
			stream := ops_create_stream()!
			mut d_ptrs := []voidptr{cap: 5}
			defer { ops_cleanup_gpu(stream, d_ptrs) }
			d_src := ops_upload_tracked(src.data, n_rgba, stream, mut d_ptrs)!
			d_dst := ops_alloc_tracked(n_rgba, mut d_ptrs)!
			d_p := ops_upload_tracked(unsafe { &params[0] }, u64(96), stream, mut d_ptrs)!
			d_m := if has_mask { ops_upload_tracked(mask.data, n_mask, stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			d_l := if has_lut { ops_upload_tracked(lut.data, u64(768), stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			rc := unsafe {
				cuda.diff_img_tone_rgba_u8(&u8(d_src), &u8(d_dst), &u8(d_m), w, h, &f32(d_p),
					&u8(d_l), stream)
			}
			if rc != 0 {
				return error('tone cuda kernel failed: rc=${rc}')
			}
			ops_d2h_and_sync(dst.data, d_dst, n_rgba, stream, 'tone')!
			return dst
		}
	}
	mp := if has_mask { &u8(mask.data) } else { &u8(unsafe { nil }) }
	lp := if has_lut { &u8(lut.data) } else { &u8(unsafe { nil }) }
	rc := cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(dst.data), mp, i32(w), i32(h),
		unsafe { &params[0] }, lp)
	if rc != 0 {
		return error('tone cpu kernel failed: rc=${rc}')
	}
	return dst
}

fn run_blur_sharpen_kernel(src []u8, mask []u8, w int, h int, mode int, radius f32, amount f32, threshold f32, angle_deg f32) ![]u8 {
	mut dst := []u8{len: src.len}
	n_rgba := u64(w) * u64(h) * 4
	n_mask := u64(w) * u64(h)
	has_mask := mask.len == w * h
	$if cuda ? {
		if has_cuda_gpu() {
			stream := ops_create_stream()!
			mut d_ptrs := []voidptr{cap: 3}
			defer { ops_cleanup_gpu(stream, d_ptrs) }
			d_src := ops_upload_tracked(src.data, n_rgba, stream, mut d_ptrs)!
			d_dst := ops_alloc_tracked(n_rgba, mut d_ptrs)!
			d_m := if has_mask { ops_upload_tracked(mask.data, n_mask, stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			rc := unsafe {
				cuda.diff_img_blur_sharpen_rgba_u8(&u8(d_src), &u8(d_dst), &u8(d_m), w, h, mode,
					radius, amount, threshold, angle_deg, stream)
			}
			if rc != 0 {
				return error('blur_sharpen cuda kernel failed: rc=${rc}')
			}
			ops_d2h_and_sync(dst.data, d_dst, n_rgba, stream, 'blur_sharpen')!
			return dst
		}
	}
	mp := if has_mask { &u8(mask.data) } else { &u8(unsafe { nil }) }
	rc := cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(dst.data), mp, i32(w), i32(h),
		i32(mode), radius, amount, threshold, angle_deg)
	if rc != 0 {
		return error('blur_sharpen cpu kernel failed: rc=${rc}')
	}
	return dst
}

fn run_fx_kernel(src []u8, mask []u8, w int, h int, mode int, params [12]f32, lut []u8) ![]u8 {
	mut dst := []u8{len: src.len}
	n_rgba := u64(w) * u64(h) * 4
	n_mask := u64(w) * u64(h)
	has_mask := mask.len == w * h
	has_lut := lut.len == 768
	$if cuda ? {
		if has_cuda_gpu() {
			stream := ops_create_stream()!
			mut d_ptrs := []voidptr{cap: 5}
			defer { ops_cleanup_gpu(stream, d_ptrs) }
			d_src := ops_upload_tracked(src.data, n_rgba, stream, mut d_ptrs)!
			d_dst := ops_alloc_tracked(n_rgba, mut d_ptrs)!
			d_p := ops_upload_tracked(unsafe { &params[0] }, u64(48), stream, mut d_ptrs)!
			d_m := if has_mask { ops_upload_tracked(mask.data, n_mask, stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			d_l := if has_lut { ops_upload_tracked(lut.data, u64(768), stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			rc := unsafe {
				cuda.diff_img_fx_rgba_u8(&u8(d_src), &u8(d_dst), &u8(d_m), w, h, mode, &f32(d_p),
					&u8(d_l), stream)
			}
			if rc != 0 {
				return error('fx cuda kernel failed: rc=${rc}')
			}
			ops_d2h_and_sync(dst.data, d_dst, n_rgba, stream, 'fx')!
			return dst
		}
	}
	mp := if has_mask { &u8(mask.data) } else { &u8(unsafe { nil }) }
	lp := if has_lut { &u8(lut.data) } else { &u8(unsafe { nil }) }
	rc := cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), mp, i32(w), i32(h), i32(mode),
		unsafe { &params[0] }, lp)
	if rc != 0 {
		return error('fx cpu kernel failed: rc=${rc}')
	}
	return dst
}

fn run_warp_kernel(src []u8, w int, h int, mode int, inv_h [9]f32, strokes []f32) ![]u8 {
	mut dst := []u8{len: src.len}
	n_rgba := u64(w) * u64(h) * 4
	num_strokes := strokes.len / 7
	$if cuda ? {
		if has_cuda_gpu() {
			stream := ops_create_stream()!
			mut d_ptrs := []voidptr{cap: 4}
			defer { ops_cleanup_gpu(stream, d_ptrs) }
			d_src := ops_upload_tracked(src.data, n_rgba, stream, mut d_ptrs)!
			d_dst := ops_alloc_tracked(n_rgba, mut d_ptrs)!
			d_h := ops_upload_tracked(unsafe { &inv_h[0] }, u64(36), stream, mut d_ptrs)!
			d_s := if num_strokes > 0 { ops_upload_tracked(strokes.data, u64(num_strokes * 28), stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			rc := unsafe {
				cuda.diff_img_warp_rgba_u8(&u8(d_src), &u8(d_dst), w, h, mode, &f32(d_h),
					&f32(d_s), num_strokes, stream)
			}
			if rc != 0 {
				return error('warp cuda kernel failed: rc=${rc}')
			}
			ops_d2h_and_sync(dst.data, d_dst, n_rgba, stream, 'warp')!
			return dst
		}
	}
	sp := if num_strokes > 0 { &f32(strokes.data) } else { &f32(unsafe { nil }) }
	rc := cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), i32(mode),
		unsafe { &inv_h[0] }, sp, i32(num_strokes))
	if rc != 0 {
		return error('warp cpu kernel failed: rc=${rc}')
	}
	return dst
}

fn run_select_morph_kernel(rgba []u8, mask_a []u8, mask_b []u8, w int, h int, mode int, params [8]f32) ![]u8 {
	mut dst := []u8{len: w * h}
	n_rgba := u64(w) * u64(h) * 4
	n_mask := u64(w) * u64(h)
	has_r := rgba.len == w * h * 4
	has_a := mask_a.len == w * h
	has_b := mask_b.len == w * h
	$if cuda ? {
		if has_cuda_gpu() {
			stream := ops_create_stream()!
			mut d_ptrs := []voidptr{cap: 5}
			defer { ops_cleanup_gpu(stream, d_ptrs) }
			d_r := if has_r { ops_upload_tracked(rgba.data, n_rgba, stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			d_a := if has_a { ops_upload_tracked(mask_a.data, n_mask, stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			d_b := if has_b { ops_upload_tracked(mask_b.data, n_mask, stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			d_dst := ops_alloc_tracked(n_mask, mut d_ptrs)!
			d_p := ops_upload_tracked(unsafe { &params[0] }, u64(32), stream, mut d_ptrs)!
			rc := unsafe {
				cuda.diff_img_select_morph_u8(&u8(d_r), &u8(d_a), &u8(d_b), &u8(d_dst), w, h, mode,
					&f32(d_p), stream)
			}
			if rc != 0 {
				return error('select_morph cuda kernel failed: rc=${rc}')
			}
			ops_d2h_and_sync(dst.data, d_dst, n_mask, stream, 'select_morph')!
			return dst
		}
	}
	rp := if has_r { &u8(rgba.data) } else { &u8(unsafe { nil }) }
	ap := if has_a { &u8(mask_a.data) } else { &u8(unsafe { nil }) }
	bp := if has_b { &u8(mask_b.data) } else { &u8(unsafe { nil }) }
	rc := cpu_ops.img_select_morph_u8(rp, ap, bp, &u8(dst.data), i32(w), i32(h), i32(mode),
		unsafe { &params[0] })
	if rc != 0 {
		return error('select_morph cpu kernel failed: rc=${rc}')
	}
	return dst
}

fn run_retouch_kernel(src []u8, mask []u8, w int, h int, mode int, params [12]f32, pts []f32) ![]u8 {
	mut dst := []u8{len: src.len}
	n_rgba := u64(w) * u64(h) * 4
	n_mask := u64(w) * u64(h)
	has_mask := mask.len == w * h
	num_pts := pts.len / 2
	$if cuda ? {
		if has_cuda_gpu() {
			stream := ops_create_stream()!
			mut d_ptrs := []voidptr{cap: 5}
			defer { ops_cleanup_gpu(stream, d_ptrs) }
			d_src := ops_upload_tracked(src.data, n_rgba, stream, mut d_ptrs)!
			d_dst := ops_alloc_tracked(n_rgba, mut d_ptrs)!
			d_p := ops_upload_tracked(unsafe { &params[0] }, u64(48), stream, mut d_ptrs)!
			d_m := if has_mask { ops_upload_tracked(mask.data, n_mask, stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			d_pts := if num_pts > 0 { ops_upload_tracked(pts.data, u64(num_pts * 8), stream, mut d_ptrs)! } else { voidptr(unsafe { nil }) }
			rc := unsafe {
				cuda.diff_img_retouch_rgba_u8(&u8(d_src), &u8(d_dst), &u8(d_m), w, h, mode,
					&f32(d_p), &f32(d_pts), num_pts, stream)
			}
			if rc != 0 {
				return error('retouch cuda kernel failed: rc=${rc}')
			}
			ops_d2h_and_sync(dst.data, d_dst, n_rgba, stream, 'retouch')!
			return dst
		}
	}
	mp := if has_mask { &u8(mask.data) } else { &u8(unsafe { nil }) }
	pp := if num_pts > 0 { &f32(pts.data) } else { &f32(unsafe { nil }) }
	rc := cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), mp, i32(w), i32(h), i32(mode),
		unsafe { &params[0] }, pp, i32(num_pts))
	if rc != 0 {
		return error('retouch cpu kernel failed: rc=${rc}')
	}
	return dst
}

// fritsch_carlson_limit_pair clamps tangent ratios (a, b) = (mi/di, mi1/di) onto the
// monotonicity disk of radius 3 without overflow for |a|, |b| > 1e154 or underflow.
fn fritsch_carlson_limit_pair(mi f64, mi1 f64, di f64) (f64, f64) {
	if !math.is_finite(mi) || !math.is_finite(mi1) || !math.is_finite(di)
		|| math.abs(di) < 1e-12 {
		return 0.0, 0.0
	}
	a := mi / di
	b := mi1 / di
	s := math.max(math.abs(a), math.abs(b))
	if s == 0.0 {
		return mi, mi1
	}
	if !math.is_finite(s) {
		mag := math.max(math.abs(mi), math.abs(mi1))
		if mag == 0.0 || !math.is_finite(mag) {
			return 0.0, 0.0
		}
		um := mi / mag
		um1 := mi1 / mag
		inv_r := 3.0 / math.sqrt(um * um + um1 * um1)
		abs_di := math.abs(di)
		return (inv_r * um) * abs_di, (inv_r * um1) * abs_di
	}
	ua := a / s
	ub := b / s
	norm_sq := ua * ua + ub * ub
	// When s <= 1.0, a^2 + b^2 <= 2.0 < 9.0, so 3.0/s is only evaluated for s in (1.0, 3.0].
	if s > 3.0 || (s > 1.0 && norm_sq > (3.0 / s) * (3.0 / s)) {
		inv_r := 3.0 / math.sqrt(norm_sq)
		return (inv_r * ua) * di, (inv_r * ub) * di
	}
	return mi, mi1
}

// Monotone cubic Hermite spline (Fritsch-Carlson) -> 256-entry u8 LUT.
fn build_curve_lut_256(raw_pts []f32) [256]u8 {
	mut lut := [256]u8{}
	for i := 0; i < 256; i++ {
		lut[i] = u8(i)
	}
	if raw_pts.len < 4 {
		return lut
	}
	n_raw := raw_pts.len / 2
	mut max_c := 0.0
	for i := 0; i < n_raw * 2; i++ {
		v := f64(raw_pts[i])
		if !math.is_nan(v) && !math.is_inf(v, 0) {
			max_c = math.max(max_c, v)
		}
	}
	sc := if max_c > 1.5 { 1.0 / 255.0 } else { 1.0 }
	mut xs := []f64{cap: n_raw}
	mut ys := []f64{cap: n_raw}
	for i := 0; i < n_raw; i++ {
		rx := f64(raw_pts[i * 2])
		ry := f64(raw_pts[i * 2 + 1])
		if math.is_nan(rx) || math.is_inf(rx, 0) || math.is_nan(ry) || math.is_inf(ry, 0) {
			continue
		}
		xs << core.clamp_f64(rx * sc, 0.0, 1.0)
		ys << core.clamp_f64(ry * sc, 0.0, 1.0)
	}
	for i := 1; i < xs.len; i++ {
		kx := xs[i]
		ky := ys[i]
		mut j := i - 1
		for j >= 0 && xs[j] > kx {
			xs[j + 1] = xs[j]
			ys[j + 1] = ys[j]
			j--
		}
		xs[j + 1] = kx
		ys[j + 1] = ky
	}
	mut ux := []f64{cap: xs.len}
	mut uy := []f64{cap: ys.len}
	for i := 0; i < xs.len; i++ {
		if ux.len > 0 && math.abs(xs[i] - ux[ux.len - 1]) < 1e-6 {
			uy[uy.len - 1] = ys[i]
		} else {
			ux << xs[i]
			uy << ys[i]
		}
	}
	n := ux.len
	if n < 2 {
		return lut
	}
	mut d := []f64{len: n - 1}
	for i := 0; i < n - 1; i++ {
		d[i] = (uy[i + 1] - uy[i]) / (ux[i + 1] - ux[i])
	}
	mut m := []f64{len: n}
	m[0] = d[0]
	m[n - 1] = d[n - 2]
	for i := 1; i < n - 1; i++ {
		m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { 0.5 * (d[i - 1] + d[i]) }
	}
	for i := 0; i < n - 1; i++ {
		m[i], m[i + 1] = fritsch_carlson_limit_pair(m[i], m[i + 1], d[i])
	}
	for i := 0; i < 256; i++ {
		tx := f64(i) / 255.0
		if tx <= ux[0] {
			lut[i] = clamp_u8_val(uy[0] * 255.0)
			continue
		}
		if tx >= ux[n - 1] {
			lut[i] = clamp_u8_val(uy[n - 1] * 255.0)
			continue
		}
		mut seg := 0
		for seg < n - 2 && tx > ux[seg + 1] {
			seg++
		}
		dx := ux[seg + 1] - ux[seg]
		s := (tx - ux[seg]) / dx
		s2 := s * s
		s3 := s2 * s
		val := (2.0 * s3 - 3.0 * s2 + 1.0) * uy[seg] + (s3 - 2.0 * s2 + s) * dx * m[seg] +
			(-2.0 * s3 + 3.0 * s2) * uy[seg + 1] + (s3 - s2) * dx * m[seg + 1]
		lut[i] = clamp_u8_val(val * 255.0)
	}
	return lut
}

fn build_rgb_curve_lut_768(master []f32, cr []f32, cg []f32, cb []f32) []u8 {
	lm := build_curve_lut_256(master)
	lr := build_curve_lut_256(cr)
	lg := build_curve_lut_256(cg)
	lb := build_curve_lut_256(cb)
	mut out := []u8{len: 768}
	for i := 0; i < 256; i++ {
		out[i] = lr[lm[i]]
		out[256 + i] = lg[lm[i]]
		out[512 + i] = lb[lm[i]]
	}
	return out
}

fn build_gradient_lut_768(stops []f32, c1 [4]f32, c2 [4]f32) []u8 {
	mut out := []u8{len: 768}
	s := if stops.len >= 10 {
		stops
	} else {
		[f32(0.0), c1[0], c1[1], c1[2], 255.0, f32(1.0), c2[0], c2[1], c2[2], 255.0]
	}
	n := s.len / 5
	for i := 0; i < 256; i++ {
		t := f32(i) / 255.0
		mut k := 0
		for k < n - 2 && t > s[(k + 1) * 5] {
			k++
		}
		p0 := s[k * 5]
		p1 := s[(k + 1) * 5]
		frac := if p1 > p0 + 1e-6 { clamp_f32((t - p0) / (p1 - p0), 0.0, 1.0) } else { f32(0.0) }
		out[i] = clamp_u8_val(f64(s[k * 5 + 1] + (s[(k + 1) * 5 + 1] - s[k * 5 + 1]) * frac))
		out[256 + i] = clamp_u8_val(f64(s[k * 5 + 2] + (s[(k + 1) * 5 + 2] - s[k * 5 + 2]) * frac))
		out[512 + i] = clamp_u8_val(f64(s[k * 5 + 3] + (s[(k + 1) * 5 + 3] - s[k * 5 + 3]) * frac))
	}
	return out
}

fn default_tone_params() [24]f32 {
	mut p := [24]f32{}
	p[1] = 1.0
	p[2] = 1.0
	p[4] = 1.0
	return p
}

fn solve_8x8(mut a [8][8]f64, mut b [8]f64) ![8]f64 {
	for col := 0; col < 8; col++ {
		mut piv := col
		mut max_v := math.abs(a[col][col])
		for r := col + 1; r < 8; r++ {
			if math.abs(a[r][col]) > max_v {
				max_v = math.abs(a[r][col])
				piv = r
			}
		}
		if max_v < 1e-12 {
			return error('singular homography quad')
		}
		if piv != col {
			for c := col; c < 8; c++ {
				tmp := a[col][c]
				a[col][c] = a[piv][c]
				a[piv][c] = tmp
			}
			tb := b[col]
			b[col] = b[piv]
			b[piv] = tb
		}
		for r := col + 1; r < 8; r++ {
			f := a[r][col] / a[col][col]
			for c := col; c < 8; c++ {
				a[r][c] -= f * a[col][c]
			}
			b[r] -= f * b[col]
		}
	}
	mut x := [8]f64{}
	for r := 7; r >= 0; r-- {
		mut sum := b[r]
		for c := r + 1; c < 8; c++ {
			sum -= a[r][c] * x[c]
		}
		x[r] = sum / a[r][r]
	}
	return x
}

fn solve_perspective_inv_h(quad []f32, w int, h int) ![9]f32 {
	if quad.len < 8 {
		return error('xform.perspective requires 8 floats (4 normalized quad corners)')
	}
	fw := f64(w)
	fh := f64(h)
	du := [0.0, fw, fw, 0.0]
	dv := [0.0, 0.0, fh, fh]
	sx := [f64(quad[0]) * fw, f64(quad[2]) * fw, f64(quad[4]) * fw, f64(quad[6]) * fw]
	sy := [f64(quad[1]) * fh, f64(quad[3]) * fh, f64(quad[5]) * fh, f64(quad[7]) * fh]
	mut a := [8][8]f64{}
	mut b := [8]f64{}
	for i := 0; i < 4; i++ {
		r0 := i * 2
		a[r0][0], a[r0][1], a[r0][2], a[r0][6], a[r0][7], b[r0] = du[i], dv[i], 1.0, -du[i] * sx[i], -dv[i] * sx[i], sx[i]
		a[r0 + 1][3], a[r0 + 1][4], a[r0 + 1][5], a[r0 + 1][6], a[r0 + 1][7], b[r0 + 1] = du[i], dv[i], 1.0, -du[i] * sy[i], -dv[i] * sy[i], sy[i]
	}
	s := solve_8x8(mut a, mut b)!
	return [f32(s[0]), f32(s[1]), f32(s[2]), f32(s[3]), f32(s[4]), f32(s[5]), f32(s[6]), f32(s[7]),
		f32(1.0)]!
}

fn build_affine_inv_h(p map[string]f64, w int, h int) ![9]f32 {
	sx := param_f64(p, 'scale_x', param_f64(p, 'scale', 1.0))
	sy := param_f64(p, 'scale_y', param_f64(p, 'scale', 1.0))
	if math.abs(sx) < 1e-4 || math.abs(sy) < 1e-4 {
		return error('xform.basic scale cannot be zero')
	}
	inv_sx := (if param_f64(p, 'flip_h', 0.0) != 0.0 { -1.0 } else { 1.0 }) / sx
	inv_sy := (if param_f64(p, 'flip_v', 0.0) != 0.0 { -1.0 } else { 1.0 }) / sy
	skew_x_deg := core.clamp_f64(param_f64(p, 'skew_x', param_f64(p, 'skew_x_deg', 0.0)), -80.0, 80.0)
	skew_y_deg := core.clamp_f64(param_f64(p, 'skew_y', param_f64(p, 'skew_y_deg', 0.0)), -80.0, 80.0)
	kx := math.tan(skew_x_deg * math.pi / 180.0)
	ky := math.tan(skew_y_deg * math.pi / 180.0)
	det_k := 1.0 - kx * ky
	if math.abs(det_k) < 1e-4 {
		return error('xform.basic skew matrix is singular')
	}
	inv_det_k := 1.0 / det_k
	rot := param_f64(p, 'rotate_deg', 0.0) * math.pi / 180.0
	cx, cy := f64(w - 1) * 0.5, f64(h - 1) * 0.5
	tx := param_f64(p, 'tx', param_f64(p, 'offset_x', 0.0))
	ty := param_f64(p, 'ty', param_f64(p, 'offset_y', 0.0))
	ox, oy := cx + tx * f64(w), cy + ty * f64(h)
	c, s := math.cos(-rot), math.sin(-rot)
	k00 := (c - kx * s) * inv_det_k
	k01 := (-s - kx * c) * inv_det_k
	k10 := (-ky * c + s) * inv_det_k
	k11 := (ky * s + c) * inv_det_k
	m00, m01, m10, m11 := inv_sx * k00, inv_sx * k01, inv_sy * k10, inv_sy * k11
	return [f32(m00), f32(m01), f32(cx - (m00 * ox + m01 * oy)), f32(m10), f32(m11),
		f32(cy - (m10 * ox + m11 * oy)), f32(0.0), f32(0.0), f32(1.0)]!
}

fn has_nonzero_mask(mask []u8) bool {
	for b in mask {
		if b != 0 {
			return true
		}
	}
	return false
}

fn warp_mask_u8(mask []u8, w int, h int, mode int, inv_h [9]f32, strokes []f32) ![]u8 {
	n := w * h
	if mask.len != n {
		return mask
	}
	mut packed := []u8{len: n * 4}
	for i := 0; i < n; i++ {
		v := mask[i]
		packed[i * 4] = v
		packed[i * 4 + 1] = v
		packed[i * 4 + 2] = v
		packed[i * 4 + 3] = 255
	}
	warped := run_warp_kernel(packed, w, h, mode, inv_h, strokes)!
	mut out := []u8{len: n}
	for i := 0; i < n; i++ {
		out[i] = warped[i * 4]
	}
	return out
}

fn rasterize_shape_mask(w int, h int, mode string, p map[string]f64, pts []f32) ![]u8 {
	mut mask := []u8{len: w * h}
	match mode.trim_space().to_lower() {
		'', 'rect', 'rectangle' {
			has_box := has_finite_param(p, 'x1') && has_finite_param(p, 'y1')
				&& has_finite_param(p, 'x2') && has_finite_param(p, 'y2')
			has_xywh := has_finite_param(p, 'x') && has_finite_param(p, 'y')
				&& (has_finite_param(p, 'w') || has_finite_param(p, 'width'))
				&& (has_finite_param(p, 'h') || has_finite_param(p, 'height'))
			mut nx0, mut ny0, mut nw, mut nh := 0.0, 0.0, 0.0, 0.0
			if has_box {
				mut rx1, mut ry1, mut rx2, mut ry2 := p['x1'], p['y1'], p['x2'], p['y2']
				if math.max(math.max(rx1, rx2), math.max(ry1, ry2)) > 1.0 {
					rx1, rx2 = rx1 / f64(w), rx2 / f64(w)
					ry1, ry2 = ry1 / f64(h), ry2 / f64(h)
				}
				ax, ay := core.clamp_f64(rx1, 0.0, 1.0), core.clamp_f64(ry1, 0.0, 1.0)
				bx, by := core.clamp_f64(rx2, 0.0, 1.0), core.clamp_f64(ry2, 0.0, 1.0)
				nx0, ny0 = math.min(ax, bx), math.min(ay, by)
				nw, nh = math.abs(bx - ax), math.abs(by - ay)
			} else if has_xywh {
				mut rx, mut ry := p['x'], p['y']
				mut rw_raw := param_f64(p, 'w', param_f64(p, 'width', 0.0))
				mut rh_raw := param_f64(p, 'h', param_f64(p, 'height', 0.0))
				if math.max(math.max(rx, ry), math.max(rw_raw, rh_raw)) > 1.0 {
					rx, rw_raw = rx / f64(w), rw_raw / f64(w)
					ry, rh_raw = ry / f64(h), rh_raw / f64(h)
				}
				nx0 = core.clamp_f64(rx, 0.0, 1.0)
				ny0 = core.clamp_f64(ry, 0.0, 1.0)
				nw = core.clamp_f64(rw_raw, 0.0, 1.0)
				nh = core.clamp_f64(rh_raw, 0.0, 1.0)
			} else {
				return error('sel.shape rect requires x1,y1,x2,y2 or x,y,w,h')
			}
			x0 := int(math.floor(nx0 * f64(w)))
			y0 := int(math.floor(ny0 * f64(h)))
			rw := int(math.ceil(nw * f64(w)))
			rh := int(math.ceil(nh * f64(h)))
			x1, y1 := if x0 + rw > w { w } else { x0 + rw }, if y0 + rh > h { h } else { y0 + rh }
			for y := y0; y < y1; y++ {
				for x := x0; x < x1; x++ {
					mask[y * w + x] = 255
				}
			}
		}
		'ellipse', 'circle' {
			has_box := has_finite_param(p, 'x1') && has_finite_param(p, 'y1')
				&& has_finite_param(p, 'x2') && has_finite_param(p, 'y2')
			has_center := (has_finite_param(p, 'cx') || has_finite_param(p, 'x'))
				&& (has_finite_param(p, 'cy') || has_finite_param(p, 'y'))
			has_rx := has_finite_param(p, 'rx') || has_finite_param(p, 'r')
				|| has_finite_param(p, 'w') || has_finite_param(p, 'width')
			has_ry := has_finite_param(p, 'ry') || has_finite_param(p, 'r')
				|| has_finite_param(p, 'h') || has_finite_param(p, 'height')
			mut cx, mut cy, mut rx, mut ry := 0.0, 0.0, 0.0, 0.0
			if has_box {
				mut rx1, mut ry1, mut rx2, mut ry2 := p['x1'], p['y1'], p['x2'], p['y2']
				if math.max(math.max(rx1, rx2), math.max(ry1, ry2)) > 1.0 {
					rx1, rx2 = rx1 / f64(w), rx2 / f64(w)
					ry1, ry2 = ry1 / f64(h), ry2 / f64(h)
				}
				ax, ay := core.clamp_f64(rx1, 0.0, 1.0), core.clamp_f64(ry1, 0.0, 1.0)
				bx, by := core.clamp_f64(rx2, 0.0, 1.0), core.clamp_f64(ry2, 0.0, 1.0)
				cx = (ax + bx) * 0.5 * f64(w)
				cy = (ay + by) * 0.5 * f64(h)
				rx = math.max(math.abs(bx - ax) * 0.5, 1e-3) * f64(w)
				ry = math.max(math.abs(by - ay) * 0.5, 1e-3) * f64(h)
			} else if has_center && has_rx && has_ry {
				mut rcx := param_f64(p, 'cx', param_f64(p, 'x', 0.0))
				mut rcy := param_f64(p, 'cy', param_f64(p, 'y', 0.0))
				mut rrx := param_f64(p, 'rx', param_f64(p, 'r', param_f64(p, 'w', param_f64(p, 'width', 0.0)) * 0.5))
				mut rry := param_f64(p, 'ry', param_f64(p, 'r', param_f64(p, 'h', param_f64(p, 'height', 0.0)) * 0.5))
				if math.max(math.max(rcx, rcy), math.max(rrx, rry)) > 1.0 {
					rcx, rrx = rcx / f64(w), rrx / f64(w)
					rcy, rry = rcy / f64(h), rry / f64(h)
				}
				cx = core.clamp_f64(rcx, 0.0, 1.0) * f64(w)
				cy = core.clamp_f64(rcy, 0.0, 1.0) * f64(h)
				rx = core.clamp_f64(rrx, 1e-3, 0.5) * f64(w)
				ry = core.clamp_f64(rry, 1e-3, 0.5) * f64(h)
			} else {
				return error('sel.shape ellipse requires x1,y1,x2,y2 or cx,cy,rx/r/w,ry/r/h')
			}
			for y := 0; y < h; y++ {
				dy := (f64(y) + 0.5 - cy) / ry
				if dy * dy > 1.0 {
					continue
				}
				for x := 0; x < w; x++ {
					dx := (f64(x) + 0.5 - cx) / rx
					if dx * dx + dy * dy <= 1.0 {
						mask[y * w + x] = 255
					}
				}
			}
		}
		'lasso', 'polygon' {
			n_pts := pts.len / 2
			if n_pts < 3 {
				return error('sel.shape lasso requires >= 3 vertices')
			}
			mut px := []f64{len: n_pts}
			mut py := []f64{len: n_pts}
			mut is_px := false
			for i := 0; i < n_pts * 2; i++ {
				if f64(pts[i]) > 1.0 {
					is_px = true
					break
				}
			}
			for i := 0; i < n_pts; i++ {
				mut nx := f64(pts[i * 2])
				mut ny := f64(pts[i * 2 + 1])
				if is_px {
					nx = core.clamp_f64(nx / f64(w), 0.0, 1.0)
					ny = core.clamp_f64(ny / f64(h), 0.0, 1.0)
				}
				px[i], py[i] = nx * f64(w), ny * f64(h)
			}
			for y := 0; y < h; y++ {
				fy := f64(y) + 0.5
				for x := 0; x < w; x++ {
					fx := f64(x) + 0.5
					mut inside := false
					mut j := n_pts - 1
					for i := 0; i < n_pts; i++ {
						if ((py[i] > fy) != (py[j] > fy))
							&& (fx < (px[j] - px[i]) * (fy - py[i]) / (py[j] - py[i] + 1e-12) + px[i]) {
							inside = !inside
						}
						j = i
					}
					if inside {
						mask[y * w + x] = 255
					}
				}
			}
		}
		else {
			return error('unsupported sel.shape mode: ${mode}')
		}
	}
	return mask
}

fn flood_fill_mask(rgba []u8, w int, h int, nx f64, ny f64, tolerance f64, contiguous bool) []u8 {
	mut out := []u8{len: w * h}
	sx := int(core.clamp_f64(math.floor(nx * f64(w)), 0.0, f64(w - 1)))
	sy := int(core.clamp_f64(math.floor(ny * f64(h)), 0.0, f64(h - 1)))
	si := (sy * w + sx) * 4
	sr, sg, sb := int(rgba[si]), int(rgba[si + 1]), int(rgba[si + 2])
	tol := core.clamp_f64(tolerance, 0.0, 255.0)
	tol_sq := tol * tol * 3.0
	if !contiguous {
		for i := 0; i < w * h; i++ {
			dr, dg, db := f64(int(rgba[i * 4]) - sr), f64(int(rgba[i * 4 + 1]) - sg), f64(int(rgba[i * 4 + 2]) - sb)
			if dr * dr + dg * dg + db * db <= tol_sq {
				out[i] = 255
			}
		}
		return out
	}
	mut visited := []u8{len: w * h}
	mut queue := []int{cap: 1024}
	start := sy * w + sx
	visited[start] = 1
	out[start] = 255
	queue << start
	for head := 0; head < queue.len; head++ {
		cur := queue[head]
		cx, cy := cur % w, cur / w
		for nb in [if cx > 0 { cur - 1 } else { -1 }, if cx + 1 < w { cur + 1 } else { -1 },
			if cy > 0 { cur - w } else { -1 }, if cy + 1 < h { cur + w } else { -1 }] {
			if nb < 0 || visited[nb] != 0 {
				continue
			}
			visited[nb] = 1
			dr, dg, db := f64(int(rgba[nb * 4]) - sr), f64(int(rgba[nb * 4 + 1]) - sg), f64(int(rgba[nb * 4 + 2]) - sb)
			if dr * dr + dg * dg + db * db <= tol_sq {
				out[nb] = 255
				queue << nb
			}
		}
	}
	return out
}

fn compute_selection_stats(sel []u8, w int, h int) (bool, f64, [4]int) {
	if sel.len != w * h || w <= 0 || h <= 0 {
		return false, 0.0, [4]int{}
	}
	mut min_x, mut min_y, mut max_x, mut max_y, mut active_px := w, h, -1, -1, i64(0)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if sel[y * w + x] > 0 {
				active_px++
				if x < min_x { min_x = x }
				if x > max_x { max_x = x }
				if y < min_y { min_y = y }
				if y > max_y { max_y = y }
			}
		}
	}
	if active_px == 0 {
		return false, 0.0, [4]int{}
	}
	return true, f64(active_px) / f64(i64(w) * i64(h)), [min_x, min_y, max_x - min_x + 1,
		max_y - min_y + 1]!
}

fn auto_balance_percentiles(rgba []u8, w int, h int) (f32, f32) {
	mut hist := [256]i64{}
	n := w * h
	for i := 0; i < n; i++ {
		luma := int(0.299 * f64(rgba[i * 4]) + 0.587 * f64(rgba[i * 4 + 1]) + 0.114 * f64(rgba[i * 4 + 2]))
		hist[if luma < 0 { 0 } else if luma > 255 { 255 } else { luma }]++
	}
	lo_t, hi_t := i64(f64(n) * 0.005), i64(f64(n) * 0.995)
	mut acc, mut lo, mut hi := i64(0), 0, 255
	for i := 0; i < 256; i++ {
		acc += hist[i]
		if acc >= lo_t {
			lo = i
			break
		}
	}
	acc = 0
	for i := 0; i < 256; i++ {
		acc += hist[i]
		if acc >= hi_t {
			hi = i
			break
		}
	}
	return if hi <= lo { f32(0.0), f32(1.0) } else { f32(lo) / 255.0, f32(hi) / 255.0 }
}

fn crop_rgba_and_sel(rgba []u8, sel []u8, w int, h int, p map[string]f64) !([]u8, []u8, int, int) {
	rx, ry := param_f64(p, 'x', 0.0), param_f64(p, 'y', 0.0)
	rw, rh := param_f64(p, 'w', param_f64(p, 'width', 1.0)), param_f64(p, 'h', param_f64(p, 'height', 1.0))
	is_norm := if nv := p['normalized'] {
		nv != 0.0
	} else if pv := p['pixel'] {
		pv == 0.0
	} else if pvs := p['pixels'] {
		pvs == 0.0
	} else {
		rx >= 0.0 && ry >= 0.0 && rw > 0.0 && rh > 0.0 && rx <= 1.0 && ry <= 1.0 && rw <= 1.0 && rh <= 1.0
	}
	x0 := if is_norm { int(math.floor(rx * f64(w))) } else { int(math.floor(rx)) }
	y0 := if is_norm { int(math.floor(ry * f64(h))) } else { int(math.floor(ry)) }
	cw := if is_norm { int(math.round(rw * f64(w))) } else { int(math.round(rw)) }
	ch := if is_norm { int(math.round(rh * f64(h))) } else { int(math.round(rh)) }
	if x0 < 0 || y0 < 0 || cw <= 0 || ch <= 0 || x0 + cw > w || y0 + ch > h {
		return error('xform.crop rect (${x0},${y0},${cw},${ch}) out of bounds for ${w}x${h}')
	}
	mut out_rgba := []u8{len: cw * ch * 4}
	mut out_sel := if sel.len == w * h { []u8{len: cw * ch} } else { []u8{} }
	for y := 0; y < ch; y++ {
		for x := 0; x < cw; x++ {
			si, di := ((y0 + y) * w + x0 + x) * 4, (y * cw + x) * 4
			out_rgba[di], out_rgba[di + 1], out_rgba[di + 2], out_rgba[di + 3] = rgba[si], rgba[si + 1], rgba[si + 2], rgba[si + 3]
			if out_sel.len > 0 {
				out_sel[y * cw + x] = sel[(y0 + y) * w + x0 + x]
			}
		}
	}
	return out_rgba, out_sel, cw, ch
}

fn scale_norm_pts(pts []f32, w int, h int) []f32 {
	mut out := []f32{len: pts.len}
	for i := 0; i < pts.len; i += 2 {
		out[i] = pts[i] * f32(w)
		out[i + 1] = pts[i + 1] * f32(h)
	}
	return out
}

fn exec_tone_op(op_name string, item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	mut p := default_tone_params()
	match op_name {
		'tone.levels' {
			p[0] = clamp_f32(param_f32(item.params, 'in_black', 0.0), 0.0, 0.99)
			p[1] = clamp_f32(param_f32(item.params, 'in_white', 1.0), p[0] + 0.01, 1.0)
			p[2] = clamp_f32(param_f32(item.params, 'gamma', 1.0), 0.1, 10.0)
			p[3] = clamp_f32(param_f32(item.params, 'out_black', 0.0), 0.0, 1.0)
			p[4] = clamp_f32(param_f32(item.params, 'out_white', 1.0), 0.0, 1.0)
		}
		'tone.curves' {
			p[22] = 1.0
			lut := build_rgb_curve_lut_768(item.points, item.curve_r, item.curve_g, item.curve_b)
			return run_tone_kernel(rgba, mask, w, h, p, lut)
		}
		'tone.balance' {
			exp_v := clamp_f32(param_f32(item.params, 'exposure', 0.0), -3.0, 3.0)
			brt_v := clamp_f32(param_f32(item.params, 'brightness', 0.0), -1.0, 1.0)
			con_delta := clamp_f32(param_f32(item.params, 'contrast', 0.0), -1.0, 1.0)
			con_v := 1.0 + clamp_f32(con_delta, -0.9, 1.0)
			if math.abs(f64(con_delta)) > 1e-4 {
				if con_v > 1.0 {
					half := clamp_f32(0.5 / con_v, 0.02, 0.49)
					p[0], p[1] = clamp_f32(0.5 - half, 0.0, 0.48), clamp_f32(0.5 + half, 0.52, 1.0)
				} else {
					half := clamp_f32(0.5 * con_v, 0.05, 0.5)
					p[3], p[4] = clamp_f32(0.5 - half, 0.0, 0.45), clamp_f32(0.5 + half, 0.55, 1.0)
				}
			}
			// p[2] maps exposure via pow(2, exposure) gamma for exact parity with CPU tone_worker and CUDA img_tone_kernel.
			p[2] = clamp_f32(f32(math.pow(2.0, f64(exp_v))), 0.1, 10.0)
			p[13], p[14], p[15] = clamp_f32(param_f32(item.params, 'shadows_r', brt_v), -1.0, 1.0), clamp_f32(param_f32(item.params, 'shadows_g', brt_v), -1.0, 1.0), clamp_f32(param_f32(item.params, 'shadows_b', brt_v), -1.0, 1.0)
			p[16], p[17], p[18] = clamp_f32(param_f32(item.params, 'midtones_r', brt_v), -1.0, 1.0), clamp_f32(param_f32(item.params, 'midtones_g', brt_v), -1.0, 1.0), clamp_f32(param_f32(item.params, 'midtones_b', brt_v), -1.0, 1.0)
			p[19], p[20], p[21] = clamp_f32(param_f32(item.params, 'highlights_r', brt_v), -1.0, 1.0), clamp_f32(param_f32(item.params, 'highlights_g', brt_v), -1.0, 1.0), clamp_f32(param_f32(item.params, 'highlights_b', brt_v), -1.0, 1.0)
		}
		'tone.white_balance' {
			p[5] = clamp_f32(param_f32(item.params, 'temp', param_f32(item.params, 'temperature', 0.0)), -1.0, 1.0)
			p[6] = clamp_f32(param_f32(item.params, 'tint', 0.0), -1.0, 1.0)
		}
		'tone.hsl' {
			p[7] = clamp_f32(param_f32(item.params, 'vibrance', 0.0), -1.0, 1.0)
			p[8] = clamp_f32(param_f32(item.params, 'saturation', 0.0), -1.0, 1.0)
			p[9] = clamp_f32(param_f32(item.params, 'hue', 0.0), -180.0, 180.0)
			p[10] = clamp_f32(param_f32(item.params, 'lightness', 0.0), -1.0, 1.0)
		}
		'tone.shadow_highlight' {
			p[11] = clamp_f32(param_f32(item.params, 'shadows', 0.0), -1.0, 1.0)
			p[12] = clamp_f32(param_f32(item.params, 'highlights', 0.0), -1.0, 1.0)
		}
		'tone.colorize' {
			p[8] = clamp_f32(param_f32(item.params, 'saturation', 0.5), 0.0, 1.0)
			p[9] = clamp_f32(param_f32(item.params, 'hue', 0.0), 0.0, 360.0)
			p[10] = clamp_f32(param_f32(item.params, 'lightness', 0.0), -1.0, 1.0)
			p[22] = 2.0
		}
		'tone.gradient_map' {
			lut := build_gradient_lut_768(item.stops, item.color, item.color2)
			return run_fx_kernel(rgba, mask, w, h, 3, [12]f32{}, lut)
		}
		'tone.quantize' {
			p[22] = 8.0
			p[23] = clamp_f32(param_f32(item.params, 'levels', 8.0), 2.0, 64.0)
		}
		'tone.desaturate' {
			dmode := item.mode.trim_space().to_lower()
			match dmode {
				'', 'luma', 'luminance' {
					p[22] = 16.0
				}
				'average', 'avg' {
					return desaturate_rgba_mode(rgba, mask, w, h, true)
				}
				'lightness' {
					return desaturate_rgba_mode(rgba, mask, w, h, false)
				}
				else {
					return error('unsupported desaturate mode: ${item.mode}')
				}
			}
		}
		'tone.scan_cleanup' {
			return exec_scan_cleanup(item, rgba, mask, w, h)
		}
		'tone.auto_balance' {
			p[0], p[1] = auto_balance_percentiles(rgba, w, h)
		}
		else {
			return error('unknown tone op: ${item.op}')
		}
	}
	return run_tone_kernel(rgba, mask, w, h, p, []u8{})
}

fn exec_fx_op(op_name string, item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	match op_name {
		'fx.sharpen' {
			return run_blur_sharpen_kernel(rgba, mask, w, h, 3,
				clamp_f32(param_f32(item.params, 'radius', 1.5), 0.1, 32.0),
				clamp_f32(param_f32(item.params, 'amount', 1.0), 0.0, 5.0),
				clamp_f32(param_f32(item.params, 'threshold', 0.0), 0.0, 255.0), 0.0)
		}
		'fx.blur' {
			bmode := match item.mode.trim_space().to_lower() {
				'', 'gaussian' { 0 }
				'motion' { 1 }
				'surface', 'bilateral' { 2 }
				else { return error('unsupported blur mode: ${item.mode}') }
			}
			return run_blur_sharpen_kernel(rgba, mask, w, h, bmode,
				clamp_f32(param_f32(item.params, 'radius', 3.0), 0.1, 64.0), 1.0,
				clamp_f32(param_f32(item.params, 'threshold', 15.0), 0.0, 255.0),
				param_f32(item.params, 'angle_deg', param_f32(item.params, 'angle', 0.0)))
		}
		'fx.vignette' {
			mut fp := [12]f32{}
			fp[0], fp[1], fp[2] = clamp_f32(param_f32(item.params, 'amount', 0.5), 0.0, 1.0), clamp_f32(param_f32(item.params, 'midpoint', 0.5), 0.05, 1.0), clamp_f32(param_f32(item.params, 'feather', 0.5), 0.05, 1.0)
			fp[3], fp[4], fp[5] = item.color2[0], item.color2[1], item.color2[2]
			return run_fx_kernel(rgba, mask, w, h, 0, fp, []u8{})
		}
		'fx.grain' {
			mut fp := [12]f32{}
			fp[0], fp[1], fp[2] = clamp_f32(param_f32(item.params, 'amount', 0.15), 0.0, 1.0), param_f32(item.params, 'monochrome', 1.0), param_f32(item.params, 'seed', 42.0)
			return run_fx_kernel(rgba, mask, w, h, 1, fp, []u8{})
		}
		'fx.pixelate' {
			mut fp := [12]f32{}
			fp[0] = clamp_f32(param_f32(item.params, 'cell_size', param_f32(item.params, 'size', 8.0)), 1.0, 256.0)
			return run_fx_kernel(rgba, mask, w, h, 2, fp, []u8{})
		}
		'style.set' {
			smode := match item.mode.trim_space().to_lower() {
				'drop_shadow' { 4 }
				'outer_glow' { 5 }
				'stroke' { 6 }
				else { return error('unsupported style.set mode: ${item.mode}') }
			}
			mut fp := [12]f32{}
			rad := clamp_f32(param_f32(item.params, 'radius', param_f32(item.params, 'size', 4.0)), 1.0, 64.0)
			op := clamp_f32(param_f32(item.params, 'opacity', 0.75), 0.0, 1.0)
			if smode == 4 {
				fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6] = param_f32(item.params, 'offset_x', 4.0), param_f32(item.params, 'offset_y', 4.0), rad, item.color[0], item.color[1], item.color[2], op
			} else {
				fp[0], fp[1], fp[2], fp[3], fp[4] = rad, item.color[0], item.color[1], item.color[2], op
			}
			return run_fx_kernel(rgba, mask, w, h, smode, fp, []u8{})
		}
		else {
			return error('unknown fx op: ${item.op}')
		}
	}
}

fn exec_sel_op(op_name string, item &ImageOpItem, rgba []u8, cur_sel []u8, w int, h int, subject_fn fn ([]u8, int, int) ![]u8) ![]u8 {
	mut dst_m := match op_name {
		'sel.shape' {
			m := rasterize_shape_mask(w, h, item.mode, item.params, item.points)!
			feather := param_f32(item.params, 'feather', 0.0)
			if feather > 0.5 {
				mut sp := [8]f32{}
				sp[0] = clamp_f32(feather, 1.0, 64.0)
				run_select_morph_kernel(rgba, m, []u8{}, w, h, 4, sp)!
			} else {
				m.clone()
			}
		}
		'sel.wand' {
			nx := param_f64(item.params, 'x', if item.points.len >= 2 { f64(item.points[0]) } else { 0.5 })
			ny := param_f64(item.params, 'y', if item.points.len >= 2 { f64(item.points[1]) } else { 0.5 })
			flood_fill_mask(rgba, w, h, nx, ny, param_f64(item.params, 'tolerance', 24.0), item.contiguous)
		}
		'sel.color_range' {
			mut sp := [8]f32{}
			sp[0], sp[1], sp[2] = item.color[0], item.color[1], item.color[2]
			mut tol := param_f32(item.params, 'tolerance', 32.0)
			if tol > 0.0 && tol <= 1.0 {
				tol *= 255.0
			}
			sp[3] = clamp_f32(tol, 0.0, 255.0)
			sp[4] = clamp_f32(param_f32(item.params, 'fuzziness', 8.0), 0.0, 255.0)
			run_select_morph_kernel(rgba, cur_sel, []u8{}, w, h, 0, sp)!
		}
		'sel.subject' {
			smode := item.mode.trim_space().to_lower()
			if smode == 'sky' {
				grabcut_select_sky(rgba, w, h)!
			} else if smode == 'grabcut' {
				grabcut_select_subject(rgba, w, h)!
			} else {
				mut sm_out := []u8{}
				if subject_fn != unsafe { nil } {
					if sm := subject_fn(rgba, w, h) {
						if sm.len == w * h {
							sm_out = sm.clone()
						}
					}
				}
				if sm_out.len == w * h {
					sm_out.clone()
				} else if gc_m := grabcut_select_subject(rgba, w, h) {
					gc_m.clone()
				} else {
					px := core.DecodedPixels{ width: w, height: h, channels: 4, pixels: rgba }
					fg := imaging.extract_foreground_alpha(&px, param_int(item.params, 'tolerance', 24), param_int(item.params, 'feather', 1))!
					mut m := []u8{len: w * h}
					for i := 0; i < w * h; i++ {
						m[i] = fg.pixels[i * 4 + 3]
					}
					m.clone()
				}
			}
		}
		'sel.modify' {
			act := item.mode.trim_space().to_lower()
			if act == 'all' {
				[]u8{len: w * h, init: u8(255)}
			} else if act in ['none', 'clear'] {
				[]u8{}
			} else {
				smode := match act {
					'invert' { 1 }
					'grow' { 2 }
					'shrink' { 3 }
					'feather' { 4 }
					'border' { 5 }
					else { return error('unsupported sel.modify mode: ${item.mode}') }
				}
				base := if cur_sel.len == w * h { cur_sel } else { []u8{len: w * h} }
				mut sp := [8]f32{}
				sp[0] = clamp_f32(param_f32(item.params, 'radius', param_f32(item.params, 'px', 2.0)), 1.0, 64.0)
				run_select_morph_kernel(rgba, base, []u8{}, w, h, smode, sp)!
			}
		}
		'sel.bool' {
			bmode := match item.mode.trim_space().to_lower() {
				'union', 'add' { 6 }
				'subtract', 'sub' { 7 }
				'intersect', 'and' { 8 }
				else { return error('unsupported sel.bool mode: ${item.mode}') }
			}
			if item.mask_b.len != w * h {
				return error('sel.bool requires mask_b of length ${w * h}')
			}
			base := if cur_sel.len == w * h { cur_sel } else { []u8{len: w * h} }
			run_select_morph_kernel(rgba, base, item.mask_b, w, h, bmode, [8]f32{})!
		}
		else {
			return error('unknown selection op: ${item.op}')
		}
	}
	if item.invert {
		if dst_m.len == 0 {
			return []u8{len: w * h, init: u8(255)}
		}
		for i := 0; i < dst_m.len; i++ {
			dst_m[i] = u8(255) - dst_m[i]
		}
	}
	return dst_m
}

fn exec_draw_op(op_name string, item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	match op_name {
		'draw.fill' {
			mut fill_mask := mask.clone()
			if item.mode.trim_space().to_lower() == 'flood' {
				nx := param_f64(item.params, 'x', if item.points.len >= 2 { f64(item.points[0]) } else { 0.5 })
				ny := param_f64(item.params, 'y', if item.points.len >= 2 { f64(item.points[1]) } else { 0.5 })
				fmask := flood_fill_mask(rgba, w, h, nx, ny, param_f64(item.params, 'tolerance', 24.0), item.contiguous)
				if fill_mask.len == w * h {
					for i := 0; i < fill_mask.len; i++ {
						if fmask[i] < fill_mask[i] {
							fill_mask[i] = fmask[i]
						}
					}
				} else {
					fill_mask = fmask.clone()
				}
			}
			mut rp := [12]f32{}
			rp[0], rp[1], rp[2], rp[3] = item.color[0], item.color[1], item.color[2], clamp_f32(param_f32(item.params, 'opacity', 1.0), 0.0, 1.0)
			return run_retouch_kernel(rgba, fill_mask, w, h, 7, rp, []f32{})
		}
		'draw.gradient' {
			gkind := match item.mode.trim_space().to_lower() {
				'', 'linear' { f32(0.0) }
				'radial' { f32(1.0) }
				'conic', 'angle' { f32(2.0) }
				else { return error('unsupported draw.gradient mode: ${item.mode}') }
			}
			mut rp := [12]f32{}
			rp[0], rp[1], rp[2], rp[3] = item.color[0], item.color[1], item.color[2], clamp_f32(param_f32(item.params, 'opacity', 1.0), 0.0, 1.0)
			rp[8], rp[9], rp[10], rp[11] = gkind, item.color2[0], item.color2[1], item.color2[2]
			gpts := [param_f32(item.params, 'x0', 0.0) * f32(w), param_f32(item.params, 'y0', 0.0) * f32(h),
				param_f32(item.params, 'x1', 1.0) * f32(w), param_f32(item.params, 'y1', 1.0) * f32(h)]
			return run_retouch_kernel(rgba, mask, w, h, 6, rp, gpts)
		}
		'draw.stroke' {
			rmode := match item.mode.trim_space().to_lower() {
				'', 'brush' { 0 }
				'eraser' { 1 }
				else { return error('unsupported draw.stroke mode: ${item.mode}') }
			}
			if item.points.len < 2 || item.points.len % 2 != 0 {
				return error('draw.stroke requires >= 1 point pair [x, y]')
			}
			mut rp := [12]f32{}
			rp[0], rp[1], rp[2] = item.color[0], item.color[1], item.color[2]
			rp[3] = clamp_f32(param_f32(item.params, 'opacity', 1.0), 0.0, 1.0)
			rp[4] = clamp_f32(param_f32(item.params, 'radius', 8.0) * 2.0, 1.0, 512.0)
			rp[5] = clamp_f32(param_f32(item.params, 'hardness', 0.8), 0.0, 1.0)
			return run_retouch_kernel(rgba, mask, w, h, rmode, rp, scale_norm_pts(item.points, w, h))
		}
		'draw.clone', 'draw.heal' {
			if op_name == 'draw.heal'
				&& (item.mode.trim_space().to_lower() in ['freq_sep', 'frequency']
				|| param_f64(item.params, 'freq_sep', 0.0) != 0.0) {
				dx_n := if item.points.len >= 2 { f64(item.points[0]) } else { param_f64(item.params, 'dst_x', 0.5) }
				dy_n := if item.points.len >= 2 { f64(item.points[1]) } else { param_f64(item.params, 'dst_y', 0.5) }
				return frequency_separated_heal_rgba(rgba, w, h,
					param_f64(item.params, 'src_x', 0.25) * f64(w),
					param_f64(item.params, 'src_y', 0.25) * f64(h), dx_n * f64(w), dy_n * f64(h),
					param_f64(item.params, 'radius', 10.0), param_int(item.params, 'blur_radius', 0),
					param_f64(item.params, 'opacity', 1.0), mask)
			}
			rmode := if op_name == 'draw.clone' { 2 } else { 3 }
			if item.points.len < 2 || item.points.len % 2 != 0 {
				return error('${item.op} requires >= 1 destination point pair [x, y]')
			}
			mut rp := [12]f32{}
			rp[3] = clamp_f32(param_f32(item.params, 'opacity', 1.0), 0.0, 1.0)
			rp[4] = clamp_f32(param_f32(item.params, 'radius', 10.0) * 2.0, 1.0, 512.0)
			rp[5] = clamp_f32(param_f32(item.params, 'hardness', 0.7), 0.0, 1.0)
			rp[6], rp[7] = param_f32(item.params, 'src_x', 0.25) * f32(w), param_f32(item.params, 'src_y', 0.25) * f32(h)
			return run_retouch_kernel(rgba, mask, w, h, rmode, rp, scale_norm_pts(item.points, w, h))
		}
		'draw.dodge_burn' {
			rmode := match item.mode.trim_space().to_lower() {
				'', 'dodge' { 4 }
				'burn' { 5 }
				else { return error('unsupported draw.dodge_burn mode: ${item.mode}') }
			}
			if item.points.len < 2 || item.points.len % 2 != 0 {
				return error('draw.dodge_burn requires >= 1 point pair [x, y]')
			}
			mut rp := [12]f32{}
			rp[3] = clamp_f32(param_f32(item.params, 'exposure', param_f32(item.params, 'strength', 0.4)), 0.0, 1.0)
			rp[4] = clamp_f32(param_f32(item.params, 'radius', 12.0) * 2.0, 1.0, 512.0)
			rp[5] = clamp_f32(param_f32(item.params, 'hardness', 0.5), 0.0, 1.0)
			rp[8] = param_f32(item.params, 'range', 1.0)
			return run_retouch_kernel(rgba, mask, w, h, rmode, rp, scale_norm_pts(item.points, w, h))
		}
		else {
			return error('unknown draw op: ${item.op}')
		}
	}
}

pub fn execute_image_ops_batch(req ImageOpBatchRequest) ImageOpBatchResult {
	if req.width <= 0 || req.height <= 0 || req.width > max_image_ops_dim
		|| req.height > max_image_ops_dim
		|| i64(req.width) * i64(req.height) > max_image_ops_pixels {
		return op_err(-1, '', 'invalid image dimensions ${req.width}x${req.height}')
	}
	if req.rgba.len != req.width * req.height * 4 {
		return op_err(-1, '', 'rgba buffer length ${req.rgba.len} != ${req.width * req.height * 4}')
	}
	if req.selection.len != 0 && req.selection.len != req.width * req.height {
		return op_err(-1, '', 'selection mask length ${req.selection.len} != ${req.width * req.height}')
	}
	if req.ops.len > max_image_ops_batch {
		return op_err(-1, '', 'ops batch size ${req.ops.len} exceeds cap ${max_image_ops_batch}')
	}

	mut cur_w, mut cur_h := req.width, req.height
	mut cur_rgba := req.rgba.clone()
	mut cur_sel := if req.selection.len == cur_w * cur_h { req.selection.clone() } else { []u8{} }
	empty_mask := []u8{}

	for idx, item in req.ops {
		op_name := item.op.trim_space().to_lower()
		mask := if item.use_selection && cur_sel.len == cur_w * cur_h { cur_sel } else { empty_mask }
		if op_name.starts_with('tone.') {
			cur_rgba = exec_tone_op(op_name, &item, cur_rgba, mask, cur_w, cur_h) or {
				return op_err(idx, item.op, err.msg())
			}
		} else if op_name.starts_with('fx.') || op_name == 'style.set' {
			cur_rgba = exec_fx_op(op_name, &item, cur_rgba, mask, cur_w, cur_h) or {
				return op_err(idx, item.op, err.msg())
			}
		} else if op_name.starts_with('sel.') {
			cur_sel = exec_sel_op(op_name, &item, cur_rgba, cur_sel, cur_w, cur_h, req.subject_fn) or {
				return op_err(idx, item.op, err.msg())
			}
		} else if op_name.starts_with('draw.') {
			cur_rgba = exec_draw_op(op_name, &item, cur_rgba, mask, cur_w, cur_h) or {
				return op_err(idx, item.op, err.msg())
			}
		} else if op_name.starts_with('clean.') {
			cur_rgba = exec_clean_filter_or_synth_op(op_name, &item, cur_rgba, mask, cur_w, cur_h) or {
				return op_err(idx, item.op, err.msg())
			}
		} else if op_name == 'mask.geodesic_feather' {
			cur_sel = exec_geodesic_mask_op(&item, cur_rgba, mask, cur_w, cur_h) or {
				return op_err(idx, item.op, err.msg())
			}
		} else if op_name.starts_with('comp.') {
			cur_rgba, cur_sel = exec_synth_comp_op(op_name, &item, cur_rgba, cur_sel, mask, cur_w, cur_h) or {
				return op_err(idx, item.op, err.msg())
			}
		} else if op_name.starts_with('xform.') {
			cur_rgba, cur_sel, cur_w, cur_h = exec_synth_xform_op(op_name, &item, cur_rgba, cur_sel, cur_w, cur_h) or {
				return op_err(idx, item.op, err.msg())
			}
		} else {
			return op_err(idx, item.op, 'unknown image op: ${item.op}')
		}
	}

	sel_active, sel_cov, sel_bbox := compute_selection_stats(cur_sel, cur_w, cur_h)
	return ImageOpBatchResult{
		ok:                 true
		rgba:               cur_rgba
		width:              cur_w
		height:             cur_h
		selection:          cur_sel
		selection_active:   sel_active
		selection_coverage: sel_cov
		selection_bbox:     sel_bbox
		applied_count:      req.ops.len
	}
}
