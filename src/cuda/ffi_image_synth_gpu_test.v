// Scope: GPU FFI numerical parity verification for all 5 image-synthesis CUDA kernels.
// Targets: patchmatch_vote_f32, jbu_mask_upsample_f32, geodesic_feather_step_f32,
// premul_area_downscale_u8, and lindeberg_gauss_sep_f32 in src/cuda/ffi_image_synth.v.
// Invariants: Fail-closed CUDA device check, output poison overwritten, D2H readback,
// analytical FP64 CPU-reference parity (max_abs <= 1e-4 f32, <= 1 LSB u8), invalid-arg fail-closed.
module cuda

import math

fn img_synth_device_to_host(dst voidptr, src voidptr, bytes u64, stream Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn img_synth_h2d(dst voidptr, src voidptr, bytes u64, stream Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_host_to_device, stream) == 0
}

fn img_synth_clamp_int(v int, lo int, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

fn img_synth_assert_f32_parity(label string, gpu []f32, ref []f32, tol f64) {
	assert gpu.len == ref.len && gpu.len > 0
	mut max_abs := 0.0
	for i in 0 .. gpu.len {
		g := f64(gpu[i])
		r := f64(ref[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), '${label}: non-finite GPU output at ${i}'
		d := math.abs(g - r)
		if d > max_abs {
			max_abs = d
		}
	}
	assert max_abs <= tol, '${label}: max_abs=${max_abs} > tol=${tol}'
}

fn test_image_synth_ops_ffi_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for ffi_image_synth_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled() && device_count() > 0
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		// ====================================================================
		// 1. patchmatch_vote_f32
		// ====================================================================
		{
			w := 16
			h := 16
			r := 2
			sigma := f32(0.5)
			rgb_n := w * h * 3
			nnf_n := w * h * 2
			pix_n := w * h

			mut src_rgb := []f32{len: rgb_n}
			mut nnf_xy := []i32{len: nnf_n}
			mut nnf_dist := []f32{len: pix_n}
			mut mask := []u8{len: pix_n}
			for y in 0 .. h {
				for x in 0 .. w {
					idx := y * w + x
					src_rgb[idx * 3 + 0] = f32(0.1 + 0.8 * f64(x) / f64(w - 1))
					src_rgb[idx * 3 + 1] = f32(0.15 + 0.75 * f64(y) / f64(h - 1))
					src_rgb[idx * 3 + 2] = f32(0.2 + 0.6 * f64((x * 3 + y * 5) % 17) / 16.0)
					sx := (x + 5) % w
					sy := (y + 3) % h
					nnf_xy[idx * 2 + 0] = i32(sx)
					nnf_xy[idx * 2 + 1] = i32(sy)
					nnf_dist[idx] = f32(0.05 + 0.02 * f64((x + y) % 7))
					mask[idx] = if x >= 4 && x < 12 && y >= 4 && y < 12 { u8(255) } else { u8(0) }
				}
			}

			// Independent FP64 CPU reference
			mut ref_rgb := []f32{len: rgb_n}
			inv_2s2 := 1.0 / (2.0 * f64(sigma) * f64(sigma))
			for y in 0 .. h {
				for x in 0 .. w {
					idx := y * w + x
					if mask[idx] == 0 {
						ref_rgb[idx * 3 + 0] = src_rgb[idx * 3 + 0]
						ref_rgb[idx * 3 + 1] = src_rgb[idx * 3 + 1]
						ref_rgb[idx * 3 + 2] = src_rgb[idx * 3 + 2]
						continue
					}
					mut ar := 0.0
					mut ag := 0.0
					mut ab := 0.0
					mut aw := 0.0
					for dy in -r .. r + 1 {
						qy := y + dy
						if qy < 0 || qy >= h {
							continue
						}
						for dx in -r .. r + 1 {
							qx := x + dx
							if qx < 0 || qx >= w {
								continue
							}
							q_idx := qy * w + qx
							px := int(nnf_xy[q_idx * 2 + 0]) - dx
							py := int(nnf_xy[q_idx * 2 + 1]) - dy
							if px < 0 || px >= w || py < 0 || py >= h {
								continue
							}
							wt := math.exp(-f64(nnf_dist[q_idx]) * inv_2s2)
							p_base := (py * w + px) * 3
							ar += wt * f64(src_rgb[p_base + 0])
							ag += wt * f64(src_rgb[p_base + 1])
							ab += wt * f64(src_rgb[p_base + 2])
							aw += wt
						}
					}
					ref_rgb[idx * 3 + 0] = f32(ar / aw)
					ref_rgb[idx * 3 + 1] = f32(ag / aw)
					ref_rgb[idx * 3 + 2] = f32(ab / aw)
				}
			}

			d_src := malloc_device(u64(rgb_n * 4)) or { panic(err) }
			d_nnf := malloc_device(u64(nnf_n * 4)) or { panic(err) }
			d_dist := malloc_device(u64(pix_n * 4)) or { panic(err) }
			d_mask := malloc_device(u64(pix_n)) or { panic(err) }
			d_dst := malloc_device(u64(rgb_n * 4)) or { panic(err) }
			defer {
				free_device(d_src)
				free_device(d_nnf)
				free_device(d_dist)
				free_device(d_mask)
				free_device(d_dst)
			}

			img_synth_h2d(d_src, src_rgb.data, u64(rgb_n * 4), stream)
			img_synth_h2d(d_nnf, nnf_xy.data, u64(nnf_n * 4), stream)
			img_synth_h2d(d_dist, nnf_dist.data, u64(pix_n * 4), stream)
			img_synth_h2d(d_mask, mask.data, u64(pix_n), stream)
			assert memset_async(d_dst, 0xFF, u64(rgb_n * 4), stream) == 0 // NaN poison

			p_src := unsafe { &f32(d_src) }
			p_nnf := unsafe { &i32(d_nnf) }
			p_dist := unsafe { &f32(d_dist) }
			p_mask := unsafe { &u8(d_mask) }
			p_dst := unsafe { &f32(d_dst) }

			// Invalid-arg fail-closed checks
			assert patchmatch_vote_f32(p_src, p_nnf, p_dist, p_mask, p_dst, 0, h, r, sigma,
				stream) != 0
			assert patchmatch_vote_f32(p_src, p_nnf, p_dist, p_mask, p_src, w, h, r, sigma,
				stream) != 0

			assert patchmatch_vote_f32(p_src, p_nnf, p_dist, p_mask, p_dst, w, h, r, sigma,
				stream) == 0
			mut gpu_rgb := []f32{len: rgb_n}
			img_synth_device_to_host(gpu_rgb.data, d_dst, u64(rgb_n * 4), stream)
			img_synth_assert_f32_parity('patchmatch_vote_f32', gpu_rgb, ref_rgb, 1e-4)
		}

		// ====================================================================
		// 2. jbu_mask_upsample_f32
		// ====================================================================
		{
			low_w := 8
			low_h := 8
			high_w := 32
			high_h := 32
			rad := 2
			sig_s := f32(1.25)
			sig_r := f32(0.15)

			mut low_mask := []f32{len: low_w * low_h}
			for y in 0 .. low_h {
				for x in 0 .. low_w {
					low_mask[y * low_w + x] = if x >= 4 { f32(1.0) } else { f32(0.0) }
				}
			}
			mut guide := []f32{len: high_w * high_h * 3}
			for y in 0 .. high_h {
				for x in 0 .. high_w {
					idx := (y * high_w + x) * 3
					if x >= 16 {
						guide[idx + 0] = f32(0.85)
						guide[idx + 1] = f32(0.25)
						guide[idx + 2] = f32(0.15)
					} else {
						guide[idx + 0] = f32(0.10)
						guide[idx + 1] = f32(0.20)
						guide[idx + 2] = f32(0.80)
					}
				}
			}

			// Independent FP64 CPU reference
			mut ref_mask := []f32{len: high_w * high_h}
			inv_2s2 := 1.0 / (2.0 * f64(sig_s) * f64(sig_s))
			inv_2r2 := 1.0 / (2.0 * f64(sig_r) * f64(sig_r))
			sx := f64(low_w) / f64(high_w)
			sy := f64(low_h) / f64(high_h)
			isx := f64(high_w) / f64(low_w)
			isy := f64(high_h) / f64(low_h)
			for hy in 0 .. high_h {
				for hx in 0 .. high_w {
					fx := (f64(hx) + 0.5) * sx - 0.5
					fy := (f64(hy) + 0.5) * sy - 0.5
					cx := int(math.floor(fx + 0.5))
					cy := int(math.floor(fy + 0.5))
					gb := (hy * high_w + hx) * 3
					gr := f64(guide[gb + 0])
					gg := f64(guide[gb + 1])
					gbl := f64(guide[gb + 2])
					mut num := 0.0
					mut den := 0.0
					for dy in -rad .. rad + 1 {
						ly := img_synth_clamp_int(cy + dy, 0, low_h - 1)
						ghy := img_synth_clamp_int(int(math.floor((f64(ly) + 0.5) * isy)), 0,
							high_h - 1)
						for dx in -rad .. rad + 1 {
							lx := img_synth_clamp_int(cx + dx, 0, low_w - 1)
							ghx := img_synth_clamp_int(int(math.floor((f64(lx) + 0.5) * isx)),
								0, high_w - 1)
							nb := (ghy * high_w + ghx) * 3
							dr := gr - f64(guide[nb + 0])
							dg := gg - f64(guide[nb + 1])
							db := gbl - f64(guide[nb + 2])
							ds2 := (f64(lx) - fx) * (f64(lx) - fx) + (f64(ly) - fy) * (f64(ly) - fy)
							dr2 := dr * dr + dg * dg + db * db
							wt := math.exp(-(ds2 * inv_2s2 + dr2 * inv_2r2))
							num += wt * f64(low_mask[ly * low_w + lx])
							den += wt
						}
					}
					ref_mask[hy * high_w + hx] = f32(num / den)
				}
			}

			d_low := malloc_device(u64(low_w * low_h * 4)) or { panic(err) }
			d_guide := malloc_device(u64(high_w * high_h * 3 * 4)) or { panic(err) }
			d_out := malloc_device(u64(high_w * high_h * 4)) or { panic(err) }
			defer {
				free_device(d_low)
				free_device(d_guide)
				free_device(d_out)
			}

			img_synth_h2d(d_low, low_mask.data, u64(low_w * low_h * 4), stream)
			img_synth_h2d(d_guide, guide.data, u64(high_w * high_h * 3 * 4), stream)
			assert memset_async(d_out, 0xFF, u64(high_w * high_h * 4), stream) == 0

			p_low := unsafe { &f32(d_low) }
			p_guide := unsafe { &f32(d_guide) }
			p_out := unsafe { &f32(d_out) }
			assert jbu_mask_upsample_f32(p_low, p_guide, p_out, low_w, low_h, high_w, high_h,
				rad, 0.0, sig_r, stream) != 0
			assert jbu_mask_upsample_f32(p_low, p_guide, p_out, low_w, low_h, high_w, high_h,
				rad, sig_s, sig_r, stream) == 0
			mut gpu_mask := []f32{len: high_w * high_h}
			img_synth_device_to_host(gpu_mask.data, d_out, u64(high_w * high_h * 4), stream)
			img_synth_assert_f32_parity('jbu_mask_upsample_f32', gpu_mask, ref_mask, 1e-4)
			// Verify sharp edge preservation across RGB boundary
			assert gpu_mask[16 * high_w + 15] < 0.05 && gpu_mask[16 * high_w + 16] > 0.95
		}

		// ====================================================================
		// 3. geodesic_feather_step_f32
		// ====================================================================
		{
			w := 16
			h := 16
			spatial_step := f32(1.0)
			color_weight := f32(4.0)
			mut dist_a := []f32{len: w * h, init: f32(1.0e6)}
			mut seed := []u8{len: w * h, init: u8(0)}
			mut guide := []f32{len: w * h * 3}
			for y in 0 .. h {
				for x in 0 .. w {
					idx := y * w + x
					if x < 4 {
						seed[idx] = 1
						dist_a[idx] = 0.0
					}
					g_val := if x >= 6 { f32(0.9) } else { f32(0.1) }
					guide[idx * 3 + 0] = g_val
					guide[idx * 3 + 1] = g_val * 0.5
					guide[idx * 3 + 2] = 1.0 - g_val
				}
			}

			// Independent FP64 CPU reference for 3 Jacobi relaxation steps
			mut cpu_cur := dist_a.clone()
			mut cpu_nxt := []f32{len: w * h}
			for _ in 0 .. 3 {
				for y in 0 .. h {
					for x in 0 .. w {
						idx := y * w + x
						if seed[idx] != 0 {
							cpu_nxt[idx] = 0.0
							continue
						}
						mut best := f64(cpu_cur[idx])
						cr := f64(guide[idx * 3 + 0])
						cg := f64(guide[idx * 3 + 1])
						cb := f64(guide[idx * 3 + 2])
						for oy in -1 .. 2 {
							ny := y + oy
							if ny < 0 || ny >= h {
								continue
							}
							for ox in -1 .. 2 {
								if ox == 0 && oy == 0 {
									continue
								}
								nx := x + ox
								if nx < 0 || nx >= w {
									continue
								}
								nidx := ny * w + nx
								dr := cr - f64(guide[nidx * 3 + 0])
								dg := cg - f64(guide[nidx * 3 + 1])
								db := cb - f64(guide[nidx * 3 + 2])
								dc := math.sqrt(dr * dr + dg * dg + db * db)
								st := if ox != 0 && oy != 0 {
									math.sqrt2 * f64(spatial_step)
								} else {
									f64(spatial_step)
								}
								cand := f64(cpu_cur[nidx]) + st + f64(color_weight) * dc
								if cand < best {
									best = cand
								}
							}
						}
						cpu_nxt[idx] = f32(best)
					}
				}
				cpu_cur = cpu_nxt.clone()
			}

			d_da := malloc_device(u64(w * h * 4)) or { panic(err) }
			d_db := malloc_device(u64(w * h * 4)) or { panic(err) }
			d_g := malloc_device(u64(w * h * 3 * 4)) or { panic(err) }
			d_s := malloc_device(u64(w * h)) or { panic(err) }
			defer {
				free_device(d_da)
				free_device(d_db)
				free_device(d_g)
				free_device(d_s)
			}

			img_synth_h2d(d_da, dist_a.data, u64(w * h * 4), stream)
			img_synth_h2d(d_g, guide.data, u64(w * h * 3 * 4), stream)
			img_synth_h2d(d_s, seed.data, u64(w * h), stream)
			assert memset_async(d_db, 0xFF, u64(w * h * 4), stream) == 0

			p_da := unsafe { &f32(d_da) }
			p_db := unsafe { &f32(d_db) }
			p_g := unsafe { &f32(d_g) }
			p_s := unsafe { &u8(d_s) }

			// Aliasing dist_in == dist_out must fail closed
			assert geodesic_feather_step_f32(p_da, p_g, p_s, p_da, w, h, spatial_step, color_weight,
				stream) != 0

			assert geodesic_feather_step_f32(p_da, p_g, p_s, p_db, w, h, spatial_step, color_weight,
				stream) == 0
			assert geodesic_feather_step_f32(p_db, p_g, p_s, p_da, w, h, spatial_step, color_weight,
				stream) == 0
			assert geodesic_feather_step_f32(p_da, p_g, p_s, p_db, w, h, spatial_step, color_weight,
				stream) == 0

			mut gpu_dist := []f32{len: w * h}
			img_synth_device_to_host(gpu_dist.data, d_db, u64(w * h * 4), stream)
			img_synth_assert_f32_parity('geodesic_feather_step_f32', gpu_dist, cpu_cur, 1e-4)
			// Verify barrier at x=6 adds color penalty over flat step at x=5
			assert gpu_dist[8 * w + 6] - gpu_dist[8 * w + 5] > 3.0
		}

		// ====================================================================
		// 4. premul_area_downscale_u8
		// ====================================================================
		{
			sw := 25
			sh := 19
			dw := 11
			dh := 9
			mut src := []u8{len: sw * sh * 4}
			for y in 0 .. sh {
				for x in 0 .. sw {
					b := (y * sw + x) * 4
					if x < sw / 2 {
						// Transparent black next to opaque red to verify zero black halo bleed
						src[b + 0] = 0
						src[b + 1] = 0
						src[b + 2] = 0
						src[b + 3] = 0
					} else {
						src[b + 0] = 240
						src[b + 1] = u8(40 + (y * 7) % 100)
						src[b + 2] = u8(20 + (x * 5) % 80)
						src[b + 3] = 255
					}
				}
			}

			// Independent FP64 CPU reference
			mut ref := []u8{len: dw * dh * 4}
			scx := f64(sw) / f64(dw)
			scy := f64(sh) / f64(dh)
			for dy in 0 .. dh {
				sy0 := f64(dy) * scy
				sy1 := f64(dy + 1) * scy
				iy0 := img_synth_clamp_int(int(math.floor(sy0)), 0, sh - 1)
				iy1 := img_synth_clamp_int(int(math.ceil(sy1)), 1, sh)
				for dx in 0 .. dw {
					sx0 := f64(dx) * scx
					sx1 := f64(dx + 1) * scx
					ix0 := img_synth_clamp_int(int(math.floor(sx0)), 0, sw - 1)
					ix1 := img_synth_clamp_int(int(math.ceil(sx1)), 1, sw)
					mut spr := 0.0
					mut spg := 0.0
					mut spb := 0.0
					mut sa := 0.0
					mut sarea := 0.0
					for sy in iy0 .. iy1 {
						wy := math.min(f64(sy + 1), sy1) - math.max(f64(sy), sy0)
						if wy <= 0.0 {
							continue
						}
						for sx in ix0 .. ix1 {
							wx := math.min(f64(sx + 1), sx1) - math.max(f64(sx), sx0)
							if wx <= 0.0 {
								continue
							}
							area := wx * wy
							pb := (sy * sw + sx) * 4
							af := f64(src[pb + 3]) / 255.0
							wa := area * af
							spr += wa * f64(src[pb + 0])
							spg += wa * f64(src[pb + 1])
							spb += wa * f64(src[pb + 2])
							sa += wa
							sarea += area
						}
					}
					ob := (dy * dw + dx) * 4
					if sa > 1e-12 {
						ref[ob + 0] = u8(math.floor(math.min(255.0, math.max(0.0, spr / sa)) + 0.5))
						ref[ob + 1] = u8(math.floor(math.min(255.0, math.max(0.0, spg / sa)) + 0.5))
						ref[ob + 2] = u8(math.floor(math.min(255.0, math.max(0.0, spb / sa)) + 0.5))
					}
					out_a := if sarea > 1e-12 { (sa / sarea) * 255.0 } else { 0.0 }
					ref[ob + 3] = u8(math.floor(math.min(255.0, math.max(0.0, out_a)) + 0.5))
				}
			}

			d_src := malloc_device(u64(src.len)) or { panic(err) }
			d_dst := malloc_device(u64(ref.len)) or { panic(err) }
			defer {
				free_device(d_src)
				free_device(d_dst)
			}

			img_synth_h2d(d_src, src.data, u64(src.len), stream)
			assert memset_async(d_dst, 0xA5, u64(ref.len), stream) == 0

			p_src := unsafe { &u8(d_src) }
			p_dst := unsafe { &u8(d_dst) }
			// Upscaling (dst > src) must fail closed
			assert premul_area_downscale_u8(p_src, p_dst, sw, sh, sw + 1, dh, stream) != 0
			assert premul_area_downscale_u8(p_src, p_dst, sw, sh, dw, dh, stream) == 0
			mut gpu := []u8{len: ref.len}
			img_synth_device_to_host(gpu.data, d_dst, u64(ref.len), stream)
			mut max_lsb := 0
			for i in 0 .. ref.len {
				d := int(gpu[i]) - int(ref[i])
				ad := if d < 0 { -d } else { d }
				if ad > max_lsb {
					max_lsb = ad
				}
			}
			assert max_lsb <= 1, 'premul_area_downscale_u8: max_lsb=${max_lsb} > 1'
			// Boundary column (dx=5) has partial alpha but un-premultiplied R stays 240 (zero black bleed)
			mid_b := (4 * dw + 5) * 4
			assert gpu[mid_b + 3] > 0 && gpu[mid_b + 3] < 255
			assert gpu[mid_b + 0] >= 239
		}

		// ====================================================================
		// 5. lindeberg_gauss_sep_f32
		// ====================================================================
		{
			w := 16
			h := 16
			ch := 3
			sigma := f32(1.5)
			rad := 6
			n := w * h * ch
			mut src := []f32{len: n}
			for y in 0 .. h {
				for x in 0 .. w {
					for c in 0 .. ch {
						src[(y * w + x) * ch + c] = f32(0.2 + 0.5 * math.sin(f64(x + c) * 0.4) * math.cos(f64(y) * 0.3))
					}
				}
			}

			// Independent FP64 discrete scale-space kernel T(k; t) via downward recurrence
			t := f64(sigma) * f64(sigma)
			m_start := rad + 52
			mut w64 := []f64{len: rad + 1}
			mut f_next := 0.0
			mut f_curr := 1.0e-30
			for k := m_start; k >= 1; k-- {
				f_prev := (2.0 * f64(k) / t) * f_curr + f_next
				if k <= rad {
					w64[k] = f_curr
				}
				if k == 1 {
					w64[0] = f_prev
				}
				f_next = f_curr
				f_curr = f_prev
				if f_curr > 1.0e100 {
					f_curr *= 1.0e-100
					f_next *= 1.0e-100
					for j in k .. rad + 1 {
						w64[j] *= 1.0e-100
					}
					if k == 1 {
						w64[0] *= 1.0e-100
					}
				}
			}
			mut norm := w64[0]
			for k in 1 .. rad + 1 {
				norm += 2.0 * w64[k]
			}
			for k in 0 .. rad + 1 {
				w64[k] /= norm
			}

			mut tmp_ref := []f64{len: n}
			for y in 0 .. h {
				for x in 0 .. w {
					for c in 0 .. ch {
						mut acc := w64[0] * f64(src[(y * w + x) * ch + c])
						for k in 1 .. rad + 1 {
							xl := img_synth_clamp_int(x - k, 0, w - 1)
							xr := img_synth_clamp_int(x + k, 0, w - 1)
							acc += w64[k] * (f64(src[(y * w + xl) * ch + c]) +
								f64(src[(y * w + xr) * ch + c]))
						}
						tmp_ref[(y * w + x) * ch + c] = acc
					}
				}
			}
			mut ref := []f32{len: n}
			for y in 0 .. h {
				for x in 0 .. w {
					for c in 0 .. ch {
						mut acc := w64[0] * tmp_ref[(y * w + x) * ch + c]
						for k in 1 .. rad + 1 {
							yu := img_synth_clamp_int(y - k, 0, h - 1)
							yd := img_synth_clamp_int(y + k, 0, h - 1)
							acc += w64[k] * (tmp_ref[(yu * w + x) * ch + c] +
								tmp_ref[(yd * w + x) * ch + c])
						}
						ref[(y * w + x) * ch + c] = f32(acc)
					}
				}
			}

			d_src := malloc_device(u64(n * 4)) or { panic(err) }
			d_tmp := malloc_device(u64(n * 4)) or { panic(err) }
			d_dst := malloc_device(u64(n * 4)) or { panic(err) }
			defer {
				free_device(d_src)
				free_device(d_tmp)
				free_device(d_dst)
			}

			img_synth_h2d(d_src, src.data, u64(n * 4), stream)
			assert memset_async(d_tmp, 0xFF, u64(n * 4), stream) == 0
			assert memset_async(d_dst, 0xFF, u64(n * 4), stream) == 0

			p_src := unsafe { &f32(d_src) }
			p_tmp := unsafe { &f32(d_tmp) }
			p_dst := unsafe { &f32(d_dst) }
			// Invalid-arg fail-closed checks
			assert lindeberg_gauss_sep_f32(p_src, p_src, p_dst, w, h, ch, sigma, rad, stream) != 0
			assert lindeberg_gauss_sep_f32(p_src, p_tmp, p_dst, w, h, 5, sigma, rad, stream) != 0

			assert lindeberg_gauss_sep_f32(p_src, p_tmp, p_dst, w, h, ch, sigma, rad, stream) == 0
			mut gpu := []f32{len: n}
			img_synth_device_to_host(gpu.data, d_dst, u64(n * 4), stream)
			img_synth_assert_f32_parity('lindeberg_gauss_sep_f32', gpu, ref, 1e-4)
		}
	}
}
