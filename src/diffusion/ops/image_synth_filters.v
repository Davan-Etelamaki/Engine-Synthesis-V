module ops

import cuda
import math
import diffusion.core

// Classical image filters, exact discrete Gaussian scale-space, premultiplied-alpha
// exact integer area downscaling, and geodesic edge-aware mask feathering.
//
// References:
// - van Herk (1992) / Gil & Werman (1993): O(1)-per-pixel 1D morphological min/max
// - Huang, Yang & Tang (1979): O(r)-per-pixel sliding-histogram 2D median filter
// - Kuwahara et al. (1976): 4-quadrant edge-preserving nonlinear smoothing
// - Lindeberg (1990): Exact discrete Gaussian kernel T(n; t) = exp(-t) * I_n(t)

fn validate_u8_image_dims(pixels []u8, width int, height int, channels int) ! {
	if width <= 0 || height <= 0 {
		return error('image dimensions must be positive, got ${width}x${height}')
	}
	if channels != 1 && channels != 3 && channels != 4 {
		return error('channels must be 1, 3, or 4, got ${channels}')
	}
	expected := i64(width) * i64(height) * i64(channels)
	if i64(pixels.len) != expected {
		return error('pixel buffer length mismatch: got ${pixels.len}, expected ${expected}')
	}
}

// van_herk_1d_u8 computes exact sliding-window min (is_dilate=false) or max (is_dilate=true)
// over window [i - radius, i + radius] with edge-clamped boundaries in O(1) per sample
// (at most 3 comparisons per output element, independent of radius).
fn van_herk_1d_u8(src []u8, mut dst []u8, n int, radius int, is_dilate bool, mut pad []u8, mut g []u8, mut h []u8) {
	if radius <= 0 || n <= 1 {
		for i in 0 .. n {
			dst[i] = src[i]
		}
		return
	}
	k := 2 * radius + 1
	min_len := n + 2 * radius
	num_blocks := (min_len + k - 1) / k
	total_len := num_blocks * k

	for i in 0 .. total_len {
		src_idx := core.clamp_i(i - radius, 0, n - 1)
		pad[i] = src[src_idx]
	}

	if is_dilate {
		for b in 0 .. num_blocks {
			b0 := b * k
			mut cur := pad[b0]
			g[b0] = cur
			for j in 1 .. k {
				v := pad[b0 + j]
				if v > cur {
					cur = v
				}
				g[b0 + j] = cur
			}
			b_end := b0 + k - 1
			cur = pad[b_end]
			h[b_end] = cur
			for j := k - 2; j >= 0; j-- {
				v := pad[b0 + j]
				if v > cur {
					cur = v
				}
				h[b0 + j] = cur
			}
		}
		for x in 0 .. n {
			end := x + k - 1
			if x % k == 0 {
				dst[x] = g[end]
			} else {
				a := h[x]
				b_val := g[end]
				dst[x] = if a > b_val { a } else { b_val }
			}
		}
	} else {
		for b in 0 .. num_blocks {
			b0 := b * k
			mut cur := pad[b0]
			g[b0] = cur
			for j in 1 .. k {
				v := pad[b0 + j]
				if v < cur {
					cur = v
				}
				g[b0 + j] = cur
			}
			b_end := b0 + k - 1
			cur = pad[b_end]
			h[b_end] = cur
			for j := k - 2; j >= 0; j-- {
				v := pad[b0 + j]
				if v < cur {
					cur = v
				}
				h[b0 + j] = cur
			}
		}
		for x in 0 .. n {
			end := x + k - 1
			if x % k == 0 {
				dst[x] = g[end]
			} else {
				a := h[x]
				b_val := g[end]
				dst[x] = if a < b_val { a } else { b_val }
			}
		}
	}
}

fn morph_2d_separable_u8(pixels []u8, width int, height int, channels int, radius int, is_dilate bool) ![]u8 {
	validate_u8_image_dims(pixels, width, height, channels)!
	if radius < 0 {
		return error('morphology radius must be >= 0, got ${radius}')
	}
	if radius == 0 {
		return pixels.clone()
	}
	k := 2 * radius + 1
	max_dim := if width > height { width } else { height }
	min_len := max_dim + 2 * radius
	pad_cap := ((min_len + k - 1) / k) * k

	mut line_in := []u8{len: max_dim}
	mut line_out := []u8{len: max_dim}
	mut pad := []u8{len: pad_cap}
	mut g := []u8{len: pad_cap}
	mut h := []u8{len: pad_cap}

	mut tmp := []u8{len: pixels.len}
	mut out := []u8{len: pixels.len}

	// Horizontal pass
	for c in 0 .. channels {
		for y in 0 .. height {
			row_base := y * width * channels + c
			for x in 0 .. width {
				line_in[x] = pixels[row_base + x * channels]
			}
			van_herk_1d_u8(line_in, mut line_out, width, radius, is_dilate, mut pad, mut g, mut h)
			for x in 0 .. width {
				tmp[row_base + x * channels] = line_out[x]
			}
		}
	}
	// Vertical pass
	for c in 0 .. channels {
		for x in 0 .. width {
			col_base := x * channels + c
			row_stride := width * channels
			for y in 0 .. height {
				line_in[y] = tmp[y * row_stride + col_base]
			}
			van_herk_1d_u8(line_in, mut line_out, height, radius, is_dilate, mut pad, mut g, mut h)
			for y in 0 .. height {
				out[y * row_stride + col_base] = line_out[y]
			}
		}
	}
	return out
}

// morph_erode_u8 performs separable O(1)-per-pixel van Herk / Gil-Werman morphological erosion.
pub fn morph_erode_u8(pixels []u8, width int, height int, channels int, radius int) ![]u8 {
	return morph_2d_separable_u8(pixels, width, height, channels, radius, false)
}

// morph_dilate_u8 performs separable O(1)-per-pixel van Herk / Gil-Werman morphological dilation.
pub fn morph_dilate_u8(pixels []u8, width int, height int, channels int, radius int) ![]u8 {
	return morph_2d_separable_u8(pixels, width, height, channels, radius, true)
}

// morph_open_u8 performs morphological opening (erode followed by dilate).
pub fn morph_open_u8(pixels []u8, width int, height int, channels int, radius int) ![]u8 {
	eroded := morph_erode_u8(pixels, width, height, channels, radius)!
	return morph_dilate_u8(eroded, width, height, channels, radius)
}

// morph_close_u8 performs morphological closing (dilate followed by erode).
pub fn morph_close_u8(pixels []u8, width int, height int, channels int, radius int) ![]u8 {
	dilated := morph_dilate_u8(pixels, width, height, channels, radius)!
	return morph_erode_u8(dilated, width, height, channels, radius)
}

// huang_median_filter_u8 computes the exact 2D (2*radius+1)x(2*radius+1) median filter
// using Huang's O(r)-per-pixel sliding 256-bin histogram with running less-than-median count.
pub fn huang_median_filter_u8(pixels []u8, width int, height int, channels int, radius int) ![]u8 {
	validate_u8_image_dims(pixels, width, height, channels)!
	if radius < 0 {
		return error('median radius must be >= 0, got ${radius}')
	}
	if radius == 0 {
		return pixels.clone()
	}
	win := 2 * radius + 1
	half := (win * win) / 2
	row_stride := width * channels
	mut out := []u8{len: pixels.len}
	mut hist := [256]int{}

	for c in 0 .. channels {
		for y in 0 .. height {
			for i in 0 .. 256 {
				hist[i] = 0
			}
			// Initialize histogram at x = 0
			for dy in -radius .. radius + 1 {
				sy := core.clamp_i(y + dy, 0, height - 1)
				rb := sy * row_stride + c
				for dx in -radius .. radius + 1 {
					sx := core.clamp_i(dx, 0, width - 1)
					v := pixels[rb + sx * channels]
					hist[v]++
				}
			}
			mut med := 0
			mut ltm := 0
			for ltm + hist[med] <= half {
				ltm += hist[med]
				med++
			}
			out[y * row_stride + c] = u8(med)

			// Slide window across row
			for x in 1 .. width {
				x_rem := core.clamp_i(x - 1 - radius, 0, width - 1)
				x_add := core.clamp_i(x + radius, 0, width - 1)
				if x_rem != x_add {
					for dy in -radius .. radius + 1 {
						sy := core.clamp_i(y + dy, 0, height - 1)
						rb := sy * row_stride + c
						v_rem := int(pixels[rb + x_rem * channels])
						hist[v_rem]--
						if v_rem < med {
							ltm--
						}
						v_add := int(pixels[rb + x_add * channels])
						hist[v_add]++
						if v_add < med {
							ltm++
						}
					}
					for ltm > half {
						med--
						ltm -= hist[med]
					}
					for ltm + hist[med] <= half {
						ltm += hist[med]
						med++
					}
				}
				out[y * row_stride + x * channels + c] = u8(med)
			}
		}
	}
	return out
}

// kuwahara_filter_u8 performs O(1)-per-pixel edge-preserving Kuwahara smoothing
// using 2D summed-area tables (integral images) of channel values and squared values.
pub fn kuwahara_filter_u8(pixels []u8, width int, height int, channels int, radius int) ![]u8 {
	validate_u8_image_dims(pixels, width, height, channels)!
	if radius < 0 {
		return error('kuwahara radius must be >= 0, got ${radius}')
	}
	if radius == 0 {
		return pixels.clone()
	}
	sat_w := width + 1
	sat_h := height + 1
	sat_plane := sat_w * sat_h
	mut sat_sum := []f64{len: sat_plane * channels}
	mut sat_sq := []f64{len: sat_plane * channels}

	for c in 0 .. channels {
		p_off := c * sat_plane
		for y in 0 .. height {
			mut row_sum := 0.0
			mut row_sq := 0.0
			row_idx := (y + 1) * sat_w
			prev_idx := y * sat_w
			pix_row := y * width * channels + c
			for x in 0 .. width {
				v := f64(pixels[pix_row + x * channels])
				row_sum += v
				row_sq += v * v
				sat_sum[p_off + row_idx + x + 1] = sat_sum[p_off + prev_idx + x + 1] + row_sum
				sat_sq[p_off + row_idx + x + 1] = sat_sq[p_off + prev_idx + x + 1] + row_sq
			}
		}
	}

	mut out := []u8{len: pixels.len}
	mut q_means := [4]f64{}
	mut best_means := [4]f64{}

	for y in 0 .. height {
		for x in 0 .. width {
			x0_a := core.clamp_i(x - radius, 0, width - 1)
			x1_a := x
			x0_b := x
			x1_b := core.clamp_i(x + radius, 0, width - 1)
			y0_a := core.clamp_i(y - radius, 0, height - 1)
			y1_a := y
			y0_b := y
			y1_b := core.clamp_i(y + radius, 0, height - 1)

			qx0 := [x0_a, x0_b, x0_a, x0_b]
			qx1 := [x1_a, x1_b, x1_a, x1_b]
			qy0 := [y0_a, y0_a, y0_b, y0_b]
			qy1 := [y1_a, y1_a, y1_b, y1_b]

			mut best_var := math.max_f64
			for q in 0 .. 4 {
				ax0 := qx0[q]
				ax1 := qx1[q] + 1
				ay0 := qy0[q]
				ay1 := qy1[q] + 1
				area := f64((ax1 - ax0) * (ay1 - ay0))
				mut total_var := 0.0
				for c in 0 .. channels {
					p_off := c * sat_plane
					s := sat_sum[p_off + ay1 * sat_w + ax1] - sat_sum[p_off + ay0 * sat_w + ax1] - sat_sum[p_off + ay1 * sat_w + ax0] + sat_sum[p_off + ay0 * sat_w + ax0]
					sq := sat_sq[p_off + ay1 * sat_w + ax1] - sat_sq[p_off + ay0 * sat_w + ax1] - sat_sq[p_off + ay1 * sat_w + ax0] + sat_sq[p_off + ay0 * sat_w + ax0]
					mean := s / area
					q_means[c] = mean
					mut v := sq / area - mean * mean
					if v < 0.0 {
						v = 0.0
					}
					total_var += v
				}
				if total_var < best_var {
					best_var = total_var
					for c in 0 .. channels {
						best_means[c] = q_means[c]
					}
				}
			}
			base := (y * width + x) * channels
			for c in 0 .. channels {
				v := int(math.round(best_means[c]))
				out[base + c] = u8(core.clamp_i(v, 0, 255))
			}
		}
	}
	return out
}

// lindeberg_discrete_gaussian_kernel computes Lindeberg's exact discrete Gaussian
// kernel T(n; t) = exp(-t) * I_n(t) where t = sigma^2, using Miller's backward
// recurrence for overflow-free, cancellation-free machine precision across all sigma > 0.
pub fn lindeberg_discrete_gaussian_kernel(sigma f64, max_radius int) ![]f64 {
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || sigma < 0.0 {
		return error('sigma must be finite and >= 0, got ${sigma}')
	}
	if max_radius < 0 {
		return error('max_radius must be >= 0, got ${max_radius}')
	}
	if sigma == 0.0 || max_radius == 0 {
		return [1.0]
	}
	t := sigma * sigma
	if t <= 0.0 {
		return [1.0]
	}
	auto_r := int(math.ceil(6.0 * sigma + 4.0))
	r := if max_radius > 0 && max_radius < auto_r { max_radius } else { auto_r }
	if r <= 0 {
		return [1.0]
	}

	// Start Miller's backward recurrence sufficiently above r and t.
	mut m := r + 40
	t_bound := int(math.ceil(t + 10.0 * math.sqrt(t))) + 40
	if t_bound > m {
		m = t_bound
	}
	mut y := []f64{len: m + 2}
	y[m + 1] = 0.0
	y[m] = 1.0
	inv_t := 1.0 / t
	for n := m; n >= 1; n-- {
		val := (2.0 * f64(n) * inv_t) * y[n] + y[n + 1]
		y[n - 1] = val
		if val > 1.0e100 {
			scale := 1.0e-100
			for j := n - 1; j <= m; j++ {
				y[j] *= scale
			}
		}
	}
	// Exact identity: I_0(t) + 2 * sum_{n>=1} I_n(t) = exp(t)
	mut full_norm := y[0]
	for n in 1 .. m + 1 {
		full_norm += 2.0 * y[n]
	}
	if full_norm <= 0.0 {
		return [1.0]
	}
	mut half := []f64{len: r + 1}
	mut trunc_sum := y[0] / full_norm
	half[0] = trunc_sum
	for n in 1 .. r + 1 {
		w := y[n] / full_norm
		half[n] = w
		trunc_sum += 2.0 * w
	}
	mut kernel := []f64{len: 2 * r + 1}
	for n in 0 .. r + 1 {
		w := half[n] / trunc_sum
		kernel[r - n] = w
		kernel[r + n] = w
	}
	return kernel
}

@[inline]
fn filters_align_256_u64(n u64) !u64 {
	if n > max_u64 - u64(255) {
		return error('filters GPU arena size overflow for ${n} bytes')
	}
	return (n + u64(255)) & ~u64(255)
}

@[inline]
fn filters_add_u64(a u64, b u64) !u64 {
	if a > max_u64 - b {
		return error('filters GPU arena offset overflow (${a} + ${b})')
	}
	return a + b
}

// try_lindeberg_gaussian_blur_gpu dispatches separable discrete scale-space Gaussian blur
// to CUDA when enabled and image size >= 4096 pixels with 1..4 channels.
// Uses a single 256-byte-aligned device arena allocation and propagates all CUDA failures loudly.
fn try_lindeberg_gaussian_blur_gpu(data []f32, width int, height int, channels int, sigma f64, radius int) !(bool, []f32) {
	$if cuda ? {
		n_px := i64(width) * i64(height)
		if n_px < 4096 || channels < 1 || channels > 4 || radius < 0
			|| radius > 64 || cuda.device_count() <= 0 {
			return false, []f32{}
		}
		bytes := u64(n_px) * u64(channels) * 4
		stride := filters_align_256_u64(bytes)!
		tmp_off := stride
		dst_off := filters_add_u64(stride, stride)!
		arena_bytes := filters_add_u64(dst_off, stride)!
		stream := ops_create_stream()!
		mut d_ptrs := []voidptr{cap: 1}
		defer { ops_cleanup_gpu(stream, d_ptrs) }
		d_arena := ops_alloc_tracked(arena_bytes, mut d_ptrs)!
		d_src := d_arena
		d_tmp := unsafe { voidptr(u64(d_arena) + tmp_off) }
		d_dst := unsafe { voidptr(u64(d_arena) + dst_off) }
		h2d_rc := cuda.memcpy_async(d_src, data.data, bytes, cuda.cuda_memcpy_host_to_device, stream)
		if h2d_rc != 0 {
			return error('lindeberg_blur cuda H2D copy failed (${bytes} bytes): rc=${h2d_rc}')
		}
		rc := unsafe {
			cuda.lindeberg_gauss_sep_f32(&f32(d_src), &f32(d_tmp), &f32(d_dst), width,
				height, channels, f32(sigma), radius, stream)
		}
		if rc != 0 {
			return error('lindeberg_blur cuda kernel launch failed: rc=${rc}')
		}
		mut out := []f32{len: data.len}
		d2h_rc := cuda.memcpy_async(out.data, d_dst, bytes, cuda.cuda_memcpy_device_to_host, stream)
		if d2h_rc != 0 {
			return error('lindeberg_blur cuda D2H copy failed (${bytes} bytes): rc=${d2h_rc}')
		}
		sync_rc := cuda.stream_synchronize(stream)
		if sync_rc != 0 {
			return error('lindeberg_blur cuda stream_synchronize failed: rc=${sync_rc}')
		}
		return true, out
	}
	return false, []f32{}
}

// lindeberg_gaussian_blur_f32 applies a separable 2D convolution using Lindeberg's
// exact discrete Gaussian kernel (GPU-accelerated when CUDA is available and w*h >= 4096).
pub fn lindeberg_gaussian_blur_f32(data []f32, width int, height int, channels int, sigma f64) ![]f32 {
	if width <= 0 || height <= 0 || channels <= 0 {
		return error('invalid dimensions ${width}x${height}x${channels}')
	}
	if data.len != width * height * channels {
		return error('data length mismatch: got ${data.len}, expected ${width * height * channels}')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || sigma < 0.0 {
		return error('sigma must be finite and >= 0, got ${sigma}')
	}
	if sigma == 0.0 || sigma * sigma <= 0.0 {
		return data.clone()
	}
	max_r := int(math.ceil(4.0 * sigma + 2.0))
	ran_gpu, gpu_out := try_lindeberg_gaussian_blur_gpu(data, width, height, channels, sigma, max_r)!
	if ran_gpu {
		return gpu_out
	}
	kernel := lindeberg_discrete_gaussian_kernel(sigma, max_r)!
	r := kernel.len / 2
	if r == 0 {
		return data.clone()
	}
	mut tmp := []f32{len: data.len}
	mut out := []f32{len: data.len}
	row_stride := width * channels

	// Horizontal pass
	for y in 0 .. height {
		rb := y * row_stride
		for x in 0 .. width {
			for c in 0 .. channels {
				mut acc := 0.0
				for k in -r .. r + 1 {
					sx := core.clamp_i(x + k, 0, width - 1)
					acc += kernel[k + r] * f64(data[rb + sx * channels + c])
				}
				tmp[rb + x * channels + c] = f32(acc)
			}
		}
	}
	// Vertical pass
	for y in 0 .. height {
		for x in 0 .. width {
			for c in 0 .. channels {
				mut acc := 0.0
				for k in -r .. r + 1 {
					sy := core.clamp_i(y + k, 0, height - 1)
					acc += kernel[k + r] * f64(tmp[sy * row_stride + x * channels + c])
				}
				out[y * row_stride + x * channels + c] = f32(acc)
			}
		}
	}
	return out
}

fn box_blur_1d_f32(src []f32, mut dst []f32, n int, radius int) {
	if radius <= 0 || n <= 1 {
		for i in 0 .. n {
			dst[i] = src[i]
		}
		return
	}
	inv_w := 1.0 / f64(2 * radius + 1)
	mut acc := 0.0
	for k in -radius .. radius + 1 {
		acc += f64(src[core.clamp_i(k, 0, n - 1)])
	}
	dst[0] = f32(acc * inv_w)
	for i in 1 .. n {
		rem := src[core.clamp_i(i - 1 - radius, 0, n - 1)]
		add := src[core.clamp_i(i + radius, 0, n - 1)]
		acc += f64(add) - f64(rem)
		dst[i] = f32(acc * inv_w)
	}
}

// box_blur_3pass_f32 approximates a Gaussian blur of standard deviation sigma using
// 3 separable O(1)-per-pixel box blur passes with optimal Wells-Kovesi integer box widths.
pub fn box_blur_3pass_f32(data []f32, width int, height int, channels int, sigma f64) ![]f32 {
	if width <= 0 || height <= 0 || channels <= 0 {
		return error('invalid dimensions ${width}x${height}x${channels}')
	}
	if data.len != width * height * channels {
		return error('data length mismatch: got ${data.len}, expected ${width * height * channels}')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || sigma < 0.0 {
		return error('sigma must be finite and >= 0, got ${sigma}')
	}
	if sigma == 0.0 {
		return data.clone()
	}
	w_ideal := math.sqrt(4.0 * sigma * sigma + 1.0)
	mut wl := int(math.floor(w_ideal))
	if wl % 2 == 0 {
		wl--
	}
	if wl < 1 {
		wl = 1
	}
	wu := wl + 2
	m_ideal := (12.0 * sigma * sigma - 3.0 * f64(wl * wl) - 12.0 * f64(wl) - 9.0) / (-4.0 * f64(wl) - 4.0)
	m := core.clamp_i(int(math.round(m_ideal)), 0, 3)
	radii := [
		if 0 < m { (wl - 1) / 2 } else { (wu - 1) / 2 },
		if 1 < m { (wl - 1) / 2 } else { (wu - 1) / 2 },
		if 2 < m { (wl - 1) / 2 } else { (wu - 1) / 2 },
	]

	max_dim := if width > height { width } else { height }
	mut line_in := []f32{len: max_dim}
	mut line_out := []f32{len: max_dim}
	mut cur := data.clone()
	mut tmp := []f32{len: data.len}
	row_stride := width * channels

	for r in radii {
		if r <= 0 {
			continue
		}
		// Horizontal
		for c in 0 .. channels {
			for y in 0 .. height {
				rb := y * row_stride + c
				for x in 0 .. width {
					line_in[x] = cur[rb + x * channels]
				}
				box_blur_1d_f32(line_in, mut line_out, width, r)
				for x in 0 .. width {
					tmp[rb + x * channels] = line_out[x]
				}
			}
		}
		// Vertical
		for c in 0 .. channels {
			for x in 0 .. width {
				cb := x * channels + c
				for y in 0 .. height {
					line_in[y] = tmp[y * row_stride + cb]
				}
				box_blur_1d_f32(line_in, mut line_out, height, r)
				for y in 0 .. height {
					cur[y * row_stride + cb] = line_out[y]
				}
			}
		}
	}
	return cur
}

// try_downscale_area_premul_rgba_gpu dispatches premultiplied-alpha exact integer area
// downscaling to CUDA when enabled and src_w * src_h >= 4096.
// Uses a single 256-byte-aligned device arena allocation and propagates all CUDA failures loudly.
fn try_downscale_area_premul_rgba_gpu(pixels []u8, src_w int, src_h int, dst_w int, dst_h int) !(bool, []u8) {
	$if cuda ? {
		if i64(src_w) * i64(src_h) < 4096 || cuda.device_count() <= 0 {
			return false, []u8{}
		}
		src_bytes := u64(pixels.len)
		dst_bytes := u64(dst_w) * u64(dst_h) * 4
		dst_off := filters_align_256_u64(src_bytes)!
		arena_bytes := filters_add_u64(dst_off, filters_align_256_u64(dst_bytes)!)!
		stream := ops_create_stream()!
		mut d_ptrs := []voidptr{cap: 1}
		defer { ops_cleanup_gpu(stream, d_ptrs) }
		d_arena := ops_alloc_tracked(arena_bytes, mut d_ptrs)!
		d_src := d_arena
		d_dst := unsafe { voidptr(u64(d_arena) + dst_off) }
		h2d_rc := cuda.memcpy_async(d_src, pixels.data, src_bytes, cuda.cuda_memcpy_host_to_device, stream)
		if h2d_rc != 0 {
			return error('downscale_area cuda H2D copy failed (${src_bytes} bytes): rc=${h2d_rc}')
		}
		rc := unsafe {
			cuda.premul_area_downscale_u8(&u8(d_src), &u8(d_dst), src_w, src_h, dst_w,
				dst_h, stream)
		}
		if rc != 0 {
			return error('downscale_area cuda kernel launch failed: rc=${rc}')
		}
		mut out := []u8{len: dst_w * dst_h * 4}
		d2h_rc := cuda.memcpy_async(out.data, d_dst, dst_bytes, cuda.cuda_memcpy_device_to_host, stream)
		if d2h_rc != 0 {
			return error('downscale_area cuda D2H copy failed (${dst_bytes} bytes): rc=${d2h_rc}')
		}
		sync_rc := cuda.stream_synchronize(stream)
		if sync_rc != 0 {
			return error('downscale_area cuda stream_synchronize failed: rc=${sync_rc}')
		}
		return true, out
	}
	return false, []u8{}
}

// downscale_area_premul_rgba downscales an RGBA8 image using exact integer fractional-area
// weights in premultiplied-alpha space (zero floating-point drift, zero dark halos at
// transparent boundaries; GPU-accelerated when CUDA is available and src_w*src_h >= 4096).
pub fn downscale_area_premul_rgba(pixels []u8, src_w int, src_h int, dst_w int, dst_h int) ![]u8 {
	validate_u8_image_dims(pixels, src_w, src_h, 4)!
	if dst_w <= 0 || dst_h <= 0 || dst_w > src_w || dst_h > src_h {
		return error('invalid downscale target ${dst_w}x${dst_h} from ${src_w}x${src_h}')
	}
	if dst_w == src_w && dst_h == src_h {
		return pixels.clone()
	}
	ran_gpu, gpu_out := try_downscale_area_premul_rgba_gpu(pixels, src_w, src_h, dst_w, dst_h)!
	if ran_gpu {
		return gpu_out
	}
	mut out := []u8{len: dst_w * dst_h * 4}
	total_area := u64(src_w) * u64(src_h)
	half_area := total_area / 2

	for dy in 0 .. dst_h {
		y0_scaled := dy * src_h
		y1_scaled := (dy + 1) * src_h
		sy_start := y0_scaled / dst_h
		sy_end := (y1_scaled + dst_h - 1) / dst_h

		for dx in 0 .. dst_w {
			x0_scaled := dx * src_w
			x1_scaled := (dx + 1) * src_w
			sx_start := x0_scaled / dst_w
			sx_end := (x1_scaled + dst_w - 1) / dst_w

			mut sum_r := u64(0)
			mut sum_g := u64(0)
			mut sum_b := u64(0)
			mut sum_a := u64(0)

			for sy in sy_start .. sy_end {
				py0 := sy * dst_h
				py1 := (sy + 1) * dst_h
				oy0 := if py0 > y0_scaled { py0 } else { y0_scaled }
				oy1 := if py1 < y1_scaled { py1 } else { y1_scaled }
				wy := u64(oy1 - oy0)
				if wy == 0 {
					continue
				}
				row_base := sy * src_w * 4
				for sx in sx_start .. sx_end {
					px0 := sx * dst_w
					px1 := (sx + 1) * dst_w
					ox0 := if px0 > x0_scaled { px0 } else { x0_scaled }
					ox1 := if px1 < x1_scaled { px1 } else { x1_scaled }
					wx := u64(ox1 - ox0)
					if wx == 0 {
						continue
					}
					w := wx * wy
					idx := row_base + sx * 4
					a := u64(pixels[idx + 3])
					wa := w * a
					sum_r += wa * u64(pixels[idx])
					sum_g += wa * u64(pixels[idx + 1])
					sum_b += wa * u64(pixels[idx + 2])
					sum_a += wa
				}
			}

			out_idx := (dy * dst_w + dx) * 4
			out_a := (sum_a + half_area) / total_area
			out[out_idx + 3] = u8(if out_a > 255 { u64(255) } else { out_a })
			if sum_a == 0 {
				out[out_idx] = 0
				out[out_idx + 1] = 0
				out[out_idx + 2] = 0
			} else {
				half_a := sum_a / 2
				r := (sum_r + half_a) / sum_a
				g := (sum_g + half_a) / sum_a
				b := (sum_b + half_a) / sum_a
				out[out_idx] = u8(if r > 255 { u64(255) } else { r })
				out[out_idx + 1] = u8(if g > 255 { u64(255) } else { g })
				out[out_idx + 2] = u8(if b > 255 { u64(255) } else { b })
			}
		}
	}
	return out
}

fn color_grad_norm(guide_rgb []u8, idx_a int, idx_b int) f32 {
	a := idx_a * 3
	b := idx_b * 3
	dr := f32(int(guide_rgb[a]) - int(guide_rgb[b])) / 255.0
	dg := f32(int(guide_rgb[a + 1]) - int(guide_rgb[b + 1])) / 255.0
	db := f32(int(guide_rgb[a + 2]) - int(guide_rgb[b + 2])) / 255.0
	return f32(math.sqrt(f64(dr * dr + dg * dg + db * db) / 3.0))
}

// try_geodesic_feather_dist_gpu runs parallel gradient-weighted 8-connected geodesic
// distance relaxation on CUDA when enabled and width * height >= 4096.
// Uses a single 256-byte-aligned device arena allocation and propagates all CUDA failures loudly.
fn try_geodesic_feather_dist_gpu(mask []f32, guide_rgb []u8, width int, height int, radius f32, edge_weight f32) !(bool, []f32) {
	$if cuda ? {
		n_px := i64(width) * i64(height)
		if n_px < 4096 || n_px > max_i32 || radius > 62.0 || cuda.device_count() <= 0 {
			return false, []f32{}
		}
		n := int(n_px)
		mut dist_init := []f32{len: n, init: f32(1.0e6)}
		mut seed_mask := []u8{len: n}
		for i in 0 .. n {
			if mask[i] >= 0.5 {
				dist_init[i] = 0.0
				seed_mask[i] = 1
			}
		}
		mut guide_f32 := []f32{len: n * 3}
		for i in 0 .. n * 3 {
			guide_f32[i] = f32(guide_rgb[i]) / 255.0
		}
		dist_bytes := u64(n) * 4
		guide_bytes := u64(n) * 3 * 4
		seed_bytes := u64(n)
		dist_stride := filters_align_256_u64(dist_bytes)!
		guide_stride := filters_align_256_u64(guide_bytes)!
		seed_stride := filters_align_256_u64(seed_bytes)!
		b_off := dist_stride
		guide_off := filters_add_u64(b_off, dist_stride)!
		seed_off := filters_add_u64(guide_off, guide_stride)!
		arena_bytes := filters_add_u64(seed_off, seed_stride)!
		stream := ops_create_stream()!
		mut d_ptrs := []voidptr{cap: 1}
		defer { ops_cleanup_gpu(stream, d_ptrs) }
		d_arena := ops_alloc_tracked(arena_bytes, mut d_ptrs)!
		d_a := d_arena
		d_b := unsafe { voidptr(u64(d_arena) + b_off) }
		d_guide := unsafe { voidptr(u64(d_arena) + guide_off) }
		d_seed := unsafe { voidptr(u64(d_arena) + seed_off) }
		rc_a := cuda.memcpy_async(d_a, dist_init.data, dist_bytes, cuda.cuda_memcpy_host_to_device, stream)
		if rc_a != 0 {
			return error('geodesic_dist cuda H2D d_a failed (${dist_bytes} bytes): rc=${rc_a}')
		}
		rc_g := cuda.memcpy_async(d_guide, guide_f32.data, guide_bytes, cuda.cuda_memcpy_host_to_device, stream)
		if rc_g != 0 {
			return error('geodesic_dist cuda H2D d_guide failed (${guide_bytes} bytes): rc=${rc_g}')
		}
		rc_s := cuda.memcpy_async(d_seed, seed_mask.data, seed_bytes, cuda.cuda_memcpy_host_to_device, stream)
		if rc_s != 0 {
			return error('geodesic_dist cuda H2D d_seed failed (${seed_bytes} bytes): rc=${rc_s}')
		}
		steps := core.clamp_i(int(math.ceil(f64(radius))) + 2, 2, 64)
		// CPU color_grad_norm uses RMS sqrt((dr^2+dg^2+db^2)/3); CUDA kernel uses Euclidean
		// sqrt(dr^2+dg^2+db^2), so scale edge_weight by 1/sqrt(3) for exact GPU/CPU parity.
		gpu_edge_weight := edge_weight / f32(math.sqrt(3.0))
		mut use_a_as_in := true
		for step_idx in 0 .. steps {
			rc := if use_a_as_in {
				unsafe {
					cuda.geodesic_feather_step_f32(&f32(d_a), &f32(d_guide), &u8(d_seed),
						&f32(d_b), width, height, f32(1.0), gpu_edge_weight, stream)
				}
			} else {
				unsafe {
					cuda.geodesic_feather_step_f32(&f32(d_b), &f32(d_guide), &u8(d_seed),
						&f32(d_a), width, height, f32(1.0), gpu_edge_weight, stream)
				}
			}
			if rc != 0 {
				return error('geodesic_dist cuda kernel launch failed at step ${step_idx}: rc=${rc}')
			}
			use_a_as_in = !use_a_as_in
		}
		mut dist_out := []f32{len: n}
		final_ptr := if use_a_as_in { d_a } else { d_b }
		d2h_rc := cuda.memcpy_async(dist_out.data, final_ptr, dist_bytes, cuda.cuda_memcpy_device_to_host, stream)
		if d2h_rc != 0 {
			return error('geodesic_dist cuda D2H failed (${dist_bytes} bytes): rc=${d2h_rc}')
		}
		sync_rc := cuda.stream_synchronize(stream)
		if sync_rc != 0 {
			return error('geodesic_dist cuda stream_synchronize failed: rc=${sync_rc}')
		}
		return true, dist_out
	}
	return false, []f32{}
}

// geodesic_feather_mask feathers a [0, 1] mask outward from foreground (mask >= 0.5) using
// multi-pass raster-scan geodesic distance weighted by guide RGB image gradients so that
// feathering stops cleanly at strong object edges (GPU-accelerated when CUDA is available
// and w*h >= 4096).
pub fn geodesic_feather_mask(mask []f32, guide_rgb []u8, width int, height int, radius f32, edge_weight f32) ![]f32 {
	if width <= 0 || height <= 0 {
		return error('mask dimensions must be positive, got ${width}x${height}')
	}
	n := width * height
	if mask.len != n {
		return error('mask length mismatch: got ${mask.len}, expected ${n}')
	}
	if guide_rgb.len != n * 3 {
		return error('guide_rgb length mismatch: got ${guide_rgb.len}, expected ${n * 3}')
	}
	if math.is_nan(radius) || math.is_inf(radius, 0) || radius < 0.0 {
		return error('radius must be finite and >= 0, got ${radius}')
	}
	if math.is_nan(edge_weight) || math.is_inf(edge_weight, 0) || edge_weight < 0.0 {
		return error('edge_weight must be finite and >= 0, got ${edge_weight}')
	}
	if radius == 0.0 {
		return mask.clone()
	}

	ran_gpu, gpu_dist := try_geodesic_feather_dist_gpu(mask, guide_rgb, width, height, radius,
		edge_weight)!
	dist := if ran_gpu {
		gpu_dist
	} else {
		inf_dist := f32(1.0e9)
		mut cpu_dist := []f32{len: n, init: inf_dist}
		for i in 0 .. n {
			if mask[i] >= 0.5 {
				cpu_dist[i] = 0.0
			}
		}
		diag := f32(1.41421356)
		// 4 alternating forward/backward sweeps (8 half-passes) converge geodesic paths
		// around arbitrary object contours.
		for _ in 0 .. 4 {
			// Forward pass: top-left to bottom-right
			for y in 0 .. height {
				row := y * width
				for x in 0 .. width {
					idx := row + x
					mut d := cpu_dist[idx]
					if x > 0 {
						nb := idx - 1
						cand := cpu_dist[nb] + 1.0 + edge_weight * color_grad_norm(guide_rgb, idx, nb)
						if cand < d {
							d = cand
						}
					}
					if y > 0 {
						nb := idx - width
						cand := cpu_dist[nb] + 1.0 + edge_weight * color_grad_norm(guide_rgb, idx, nb)
						if cand < d {
							d = cand
						}
						if x > 0 {
							nb_tl := idx - width - 1
							cand_tl := cpu_dist[nb_tl] + diag + edge_weight * color_grad_norm(guide_rgb, idx, nb_tl)
							if cand_tl < d {
								d = cand_tl
							}
						}
						if x + 1 < width {
							nb_tr := idx - width + 1
							cand_tr := cpu_dist[nb_tr] + diag + edge_weight * color_grad_norm(guide_rgb, idx, nb_tr)
							if cand_tr < d {
								d = cand_tr
							}
						}
					}
					cpu_dist[idx] = d
				}
			}
			// Backward pass: bottom-right to top-left
			for y := height - 1; y >= 0; y-- {
				row := y * width
				for x := width - 1; x >= 0; x-- {
					idx := row + x
					mut d := cpu_dist[idx]
					if x + 1 < width {
						nb := idx + 1
						cand := cpu_dist[nb] + 1.0 + edge_weight * color_grad_norm(guide_rgb, idx, nb)
						if cand < d {
							d = cand
						}
					}
					if y + 1 < height {
						nb := idx + width
						cand := cpu_dist[nb] + 1.0 + edge_weight * color_grad_norm(guide_rgb, idx, nb)
						if cand < d {
							d = cand
						}
						if x + 1 < width {
							nb_br := idx + width + 1
							cand_br := cpu_dist[nb_br] + diag + edge_weight * color_grad_norm(guide_rgb, idx, nb_br)
							if cand_br < d {
								d = cand_br
							}
						}
						if x > 0 {
							nb_bl := idx + width - 1
							cand_bl := cpu_dist[nb_bl] + diag + edge_weight * color_grad_norm(guide_rgb, idx, nb_bl)
							if cand_bl < d {
								d = cand_bl
							}
						}
					}
					cpu_dist[idx] = d
				}
			}
		}
		cpu_dist
	}

	mut out := []f32{len: n}
	for i in 0 .. n {
		if mask[i] >= 0.5 {
			out[i] = mask[i]
		} else if dist[i] >= radius {
			out[i] = 0.0
		} else {
			t := dist[i] / radius
			smooth := t * t * (3.0 - 2.0 * t)
			v := f32(1.0) - smooth
			out[i] = if v > mask[i] { v } else { mask[i] }
		}
	}
	return out
}
