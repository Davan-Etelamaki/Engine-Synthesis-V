// Scope: GPU FFI numerical parity verification for all 6 diff_img_* RGBA u8 image-ops wrappers.
// Targets: tone, blur_sharpen, fx, warp, select_morph, and retouch C ABI bindings vs CPU oracle.
// Invariants: 0xA5 output poison overwritten, GPU==CPU within <=1 LSB on non-zero patterned inputs,
// non-degenerate transform deltas, and non-zero status on invalid arguments.
module cuda

#flag -I @VMODROOT/kernels/include
#flag @VMODROOT/kernels/cpu/es_image_ops_cpu.c
#include <es_image_ops_cpu.h>

fn C.es_img_tone_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, params_24 &f32, lut_rgb_768 &u8) i32
fn C.es_img_blur_sharpen_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, radius f32, amount f32, threshold f32, angle_deg f32) i32
fn C.es_img_fx_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, lut_rgb_768 &u8) i32
fn C.es_img_warp_rgba_u8(src &u8, dst &u8, w i32, h i32, mode i32, inv_h_9 &f32, strokes_7n &f32, num_strokes i32) i32
fn C.es_img_select_morph_u8(rgba &u8, mask_a &u8, mask_b &u8, dst_mask &u8, w i32, h i32, mode i32, params_8 &f32) i32
fn C.es_img_retouch_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, pts_2n &f32, num_pts i32) i32

fn img_device_to_host(dst voidptr, src voidptr, bytes u64, stream Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn img_assert_u8_parity(label string, gpu []u8, cpu []u8, max_tol int, must_differ_from []u8) {
	assert gpu.len == cpu.len
	assert gpu.len > 0
	mut max_diff := 0
	mut all_poison := true
	mut diff_from_src := 0
	for i in 0 .. gpu.len {
		if gpu[i] != 0xA5 {
			all_poison = false
		}
		d := int(gpu[i]) - int(cpu[i])
		ad := if d < 0 { -d } else { d }
		if ad > max_diff {
			max_diff = ad
		}
		if must_differ_from.len == gpu.len && gpu[i] != must_differ_from[i] {
			diff_from_src++
		}
	}
	assert !all_poison, '${label}: output buffer remained 0xA5 poison'
	assert max_diff <= max_tol, '${label}: GPU vs CPU max_diff=${max_diff} > tol=${max_tol}'
	if must_differ_from.len == gpu.len {
		assert diff_from_src > 0 && diff_from_src <= gpu.len, '${label}: output identical to source or diff out of range (${diff_from_src}/${gpu.len})'
	}
}

fn test_diff_img_ops_ffi_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		w := 16
		h := 16
		rgba_bytes := u64(w * h * 4)
		mask_bytes := u64(w * h)
		d_src := malloc_device(rgba_bytes) or { panic('malloc_device src failed: ${err}') }
		d_dst := malloc_device(rgba_bytes) or { panic('malloc_device dst failed: ${err}') }
		d_m1 := malloc_device(mask_bytes) or { panic('malloc_device m1 failed: ${err}') }
		d_m2 := malloc_device(mask_bytes) or { panic('malloc_device m2 failed: ${err}') }
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
			free_device(d_src)
			free_device(d_dst)
			free_device(d_m1)
			free_device(d_m2)
		}

		// Deterministic non-zero spatial + LCG RGBA pattern and non-uniform mask.
		mut src_host := []u8{len: int(rgba_bytes)}
		mut mask_host := []u8{len: int(mask_bytes)}
		mut seed := u32(0x13572468)
		for y in 0 .. h {
			for x in 0 .. w {
				seed = seed * 1664525 + 1013904223
				pi := y * w + x
				oi := pi * 4
				src_host[oi + 0] = u8((x * 15 + y * 5 + int((seed >> 24) & 31)) % 256)
				src_host[oi + 1] = u8((y * 14 + x * 3 + int((seed >> 16) & 31)) % 256)
				src_host[oi + 2] = u8(((x ^ y) * 17 + 40) % 256)
				src_host[oi + 3] = u8(180 + ((x + y) * 4) % 76)
				mask_host[pi] = if x < 2 && y < 2 {
					u8(0)
				} else if (x + y) % 5 == 0 {
					u8(128)
				} else {
					u8(255)
				}
			}
		}
		assert memcpy_async(d_src, src_host.data, rgba_bytes, cuda_memcpy_host_to_device,
			stream) == 0
		assert memcpy_async(d_m1, mask_host.data, mask_bytes, cuda_memcpy_host_to_device,
			stream) == 0

		p_src := unsafe { &u8(d_src) }
		p_dst := unsafe { &u8(d_dst) }
		p_m1 := unsafe { &u8(d_m1) }
		p_m2 := unsafe { &u8(d_m2) }
		mut gpu_rgba := []u8{len: int(rgba_bytes)}
		mut cpu_rgba := []u8{len: int(rgba_bytes)}
		mut gpu_mask := []u8{len: int(mask_bytes)}
		mut cpu_mask := []u8{len: int(mask_bytes)}

		// Invalid-arg fail-closed check (w == 0).
		mut p24 := []f32{len: 24, init: f32(0.0)}
		p24[0] = 0.05 // exposure/black-level shift
		p24[1] = 0.95 // white level
		p24[2] = 1.2 // gamma
		p24[4] = 1.0 // output white
		assert diff_img_tone_rgba_u8(p_src, p_dst, p_m1, 0, h, &f32(p24.data), unsafe { nil },
			stream) != 0

		// 1. Tone
		assert memset_async(d_dst, 0xA5, rgba_bytes, stream) == 0
		assert diff_img_tone_rgba_u8(p_src, p_dst, p_m1, w, h, &f32(p24.data), unsafe { nil },
			stream) == 0
		img_device_to_host(gpu_rgba.data, d_dst, rgba_bytes, stream)
		for i in 0 .. cpu_rgba.len {
			cpu_rgba[i] = 0xA5
		}
		assert C.es_img_tone_rgba_u8(&u8(src_host.data), &u8(cpu_rgba.data), &u8(mask_host.data),
			i32(w), i32(h), &f32(p24.data), unsafe { nil }) == 0
		assert gpu_rgba.len == int(rgba_bytes) && cpu_rgba.len == gpu_rgba.len
		img_assert_u8_parity('tone', gpu_rgba, cpu_rgba, 1, src_host)

		// 2. Blur (Gaussian mode 0)
		assert memset_async(d_dst, 0xA5, rgba_bytes, stream) == 0
		assert diff_img_blur_sharpen_rgba_u8(p_src, p_dst, p_m1, w, h, 0, 1.5, 0.0, 0.0,
			0.0, stream) == 0
		assert memcpy_async(gpu_rgba.data, d_dst, rgba_bytes, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0
		for i in 0 .. cpu_rgba.len {
			cpu_rgba[i] = 0xA5
		}
		assert C.es_img_blur_sharpen_rgba_u8(&u8(src_host.data), &u8(cpu_rgba.data),
			&u8(mask_host.data), i32(w), i32(h), 0, 1.5, 0.0, 0.0, 0.0) == 0
		img_assert_u8_parity('blur_gaussian', gpu_rgba, cpu_rgba, 1, src_host)

		// 3. FX (Vignette mode 0)
		mut p12 := []f32{len: 12, init: f32(0.0)}
		p12[0] = 0.5
		p12[1] = 0.5
		p12[2] = 0.4
		assert memset_async(d_dst, 0xA5, rgba_bytes, stream) == 0
		assert diff_img_fx_rgba_u8(p_src, p_dst, p_m1, w, h, 0, &f32(p12.data), unsafe { nil },
			stream) == 0
		assert memcpy_async(gpu_rgba.data, d_dst, rgba_bytes, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0
		for i in 0 .. cpu_rgba.len {
			cpu_rgba[i] = 0xA5
		}
		assert C.es_img_fx_rgba_u8(&u8(src_host.data), &u8(cpu_rgba.data), &u8(mask_host.data),
			i32(w), i32(h), 0, &f32(p12.data), unsafe { nil }) == 0
		img_assert_u8_parity('fx_vignette', gpu_rgba, cpu_rgba, 1, src_host)

		// 4. Warp (non-identity translation + slight scale homography)
		inv_h := [f32(0.95), 0.0, 0.75, 0.0, 0.95, 0.5, 0.0, 0.0, 1.0]
		assert memset_async(d_dst, 0xA5, rgba_bytes, stream) == 0
		assert diff_img_warp_rgba_u8(p_src, p_dst, w, h, 0, &f32(inv_h.data), unsafe { nil },
			0, stream) == 0
		assert memcpy_async(gpu_rgba.data, d_dst, rgba_bytes, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0
		for i in 0 .. cpu_rgba.len {
			cpu_rgba[i] = 0xA5
		}
		assert C.es_img_warp_rgba_u8(&u8(src_host.data), &u8(cpu_rgba.data), i32(w), i32(h),
			0, &f32(inv_h.data), unsafe { nil }, 0) == 0
		img_assert_u8_parity('warp_homography', gpu_rgba, cpu_rgba, 1, src_host)

		// 5. Select morph (invert mode 1)
		p8 := []f32{len: 8, init: f32(0.0)}
		assert memset_async(d_m2, 0xA5, mask_bytes, stream) == 0
		assert diff_img_select_morph_u8(p_src, p_m1, unsafe { nil }, p_m2, w, h, 1, &f32(p8.data),
			stream) == 0
		assert memcpy_async(gpu_mask.data, d_m2, mask_bytes, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0
		for i in 0 .. cpu_mask.len {
			cpu_mask[i] = 0xA5
		}
		assert C.es_img_select_morph_u8(&u8(src_host.data), &u8(mask_host.data), unsafe { nil },
			&u8(cpu_mask.data), i32(w), i32(h), 1, &f32(p8.data)) == 0
		img_assert_u8_parity('select_invert', gpu_mask, cpu_mask, 0, mask_host)
		// Exact analytical check: invert(m) == 255 - m.
		for i in 0 .. mask_host.len {
			assert gpu_mask[i] == u8(255 - mask_host[i])
		}

		// 6. Retouch (solid_fill mode 7)
		p12[0] = 200.0
		p12[1] = 80.0
		p12[2] = 40.0
		p12[3] = 0.5
		assert memset_async(d_dst, 0xA5, rgba_bytes, stream) == 0
		assert diff_img_retouch_rgba_u8(p_src, p_dst, p_m1, w, h, 7, &f32(p12.data), unsafe { nil },
			0, stream) == 0
		assert memcpy_async(gpu_rgba.data, d_dst, rgba_bytes, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0
		for i in 0 .. cpu_rgba.len {
			cpu_rgba[i] = 0xA5
		}
		assert C.es_img_retouch_rgba_u8(&u8(src_host.data), &u8(cpu_rgba.data),
			&u8(mask_host.data), i32(w), i32(h), 7, &f32(p12.data), unsafe { nil }, 0) == 0
		img_assert_u8_parity('retouch_solid_fill', gpu_rgba, cpu_rgba, 1, src_host)
	}
}
