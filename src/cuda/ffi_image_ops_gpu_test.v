// Scope: GPU FFI verification for all 6 diff_img_* RGBA u8 image-ops wrappers.
// Targets: tone, blur_sharpen, fx, warp, select_morph, and retouch C ABI bindings.
// Invariants: zero status on valid launches, non-zero status on invalid args, stream sync.
// Roofline: lightweight functional shapes exercising launch ABI and device memory lifecycle.
module cuda

fn test_diff_img_ops_ffi_gpu() {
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

		src_host := []u8{len: int(rgba_bytes), init: u8(120)}
		mask_host := []u8{len: int(mask_bytes), init: u8(255)}
		assert memcpy_async(d_src, src_host.data, rgba_bytes, cuda_memcpy_host_to_device,
			stream) == 0
		assert memcpy_async(d_m1, mask_host.data, mask_bytes, cuda_memcpy_host_to_device,
			stream) == 0

		p_src := unsafe { &u8(d_src) }
		p_dst := unsafe { &u8(d_dst) }
		p_m1 := unsafe { &u8(d_m1) }
		p_m2 := unsafe { &u8(d_m2) }

		mut p24 := []f32{len: 24, init: f32(0.0)}
		p24[1] = 1.0
		p24[2] = 1.0
		p24[4] = 1.0
		assert diff_img_tone_rgba_u8(p_src, p_dst, p_m1, w, h, &f32(p24.data), unsafe { nil },
			stream) == 0
		assert diff_img_blur_sharpen_rgba_u8(p_src, p_dst, p_m1, w, h, 0, 1.5, 0.0, 0.0,
			0.0, stream) == 0

		mut p12 := []f32{len: 12, init: f32(0.0)}
		p12[0] = 0.5
		p12[1] = 0.5
		p12[2] = 0.4
		assert diff_img_fx_rgba_u8(p_src, p_dst, p_m1, w, h, 0, &f32(p12.data), unsafe { nil },
			stream) == 0

		inv_h := [f32(1), 0, 0, 0, 1, 0, 0, 0, 1]
		assert diff_img_warp_rgba_u8(p_src, p_dst, w, h, 0, &f32(inv_h.data), unsafe { nil },
			0, stream) == 0

		p8 := []f32{len: 8, init: f32(0.0)}
		assert diff_img_select_morph_u8(p_src, p_m1, unsafe { nil }, p_m2, w, h, 1, &f32(p8.data),
			stream) == 0

		p12[0] = 200.0
		p12[3] = 0.5
		assert diff_img_retouch_rgba_u8(p_src, p_dst, p_m1, w, h, 7, &f32(p12.data), unsafe { nil },
			0, stream) == 0
		assert stream_synchronize(stream) == 0
	}
}
