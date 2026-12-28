module main

import compress.zlib
import encoding.binary
import hash.crc32
import math

fn append_chunk(mut out []u8, ctype string, data []u8) {
	mut lb, mut cb := [4]u8{}, [4]u8{}
	binary.big_endian_put_u32(mut lb[..], u32(data.len))
	out << lb[..]
	mut crc_in := []u8{len: 4 + data.len}
	for i := 0; i < 4; i++ {
		crc_in[i] = ctype[i]
	}
	out << ctype.bytes()
	for i := 0; i < data.len; i++ {
		crc_in[4 + i] = data[i]
	}
	out << data
	binary.big_endian_put_u32(mut cb[..], crc32.sum(crc_in))
	out << cb[..]
}

fn encode_png(pixels []u8, w int, h int, ch int) ![]u8 {
	row := w * ch
	mut raw := []u8{len: h * (row + 1)}
	for y := 0; y < h; y++ {
		for x := 0; x < row; x++ {
			raw[y * (row + 1) + 1 + x] = pixels[y * row + x]
		}
	}
	idat := zlib.compress(raw)!
	mut out := []u8{cap: 64 + idat.len}
	out << png_sig
	mut ihdr := []u8{len: 13}
	binary.big_endian_put_u32(mut ihdr[0..4], u32(w))
	binary.big_endian_put_u32(mut ihdr[4..8], u32(h))
	ihdr[8] = 8
	ihdr[9] = if ch == 4 { u8(6) } else { u8(2) }
	append_chunk(mut out, 'IHDR', ihdr)
	append_chunk(mut out, 'IDAT', idat)
	append_chunk(mut out, 'IEND', []u8{})
	return out
}

fn encode_rgb_png(rgb []u8, w int, h int) ![]u8 {
	return encode_png(rgb, w, h, 3)
}

fn next_rand(s u64) u64 {
	mut v := s
	v ^= v << 13
	v ^= v >> 7
	v ^= v << 17
	return v
}

fn make_nn_noise(w int, h int, block int) []u8 {
	mut s := u64(0x9E3779B97F4A7C15)
	gw := (w + block - 1) / block
	gh := (h + block - 1) / block
	mut grid := []u8{len: gw * gh * 3}
	for i := 0; i < grid.len; i++ {
		s = next_rand(s)
		grid[i] = u8(s & 0xFF)
	}
	mut rgb := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		gy := y / block
		for x := 0; x < w; x++ {
			gx := x / block
			src := (gy * gw + gx) * 3
			dst := (y * w + x) * 3
			rgb[dst] = grid[src]
			rgb[dst + 1] = grid[src + 1]
			rgb[dst + 2] = grid[src + 2]
		}
	}
	return rgb
}

fn clamp_u8(v f64) u8 {
	if v < 0.0 {
		return 0
	}
	if v > 255.0 {
		return 255
	}
	return u8(v)
}

fn make_gaussian_blur(rgb []u8, w int, h int, sigma f64) []u8 {
	rad := int(math.ceil(3.0 * sigma))
	mut k := []f64{len: 2 * rad + 1}
	mut ks := 0.0
	for i := -rad; i <= rad; i++ {
		val := math.exp(-f64(i * i) / (2.0 * sigma * sigma))
		k[i + rad] = val
		ks += val
	}
	for i := 0; i < k.len; i++ {
		k[i] /= ks
	}
	mut tmp := []f64{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			for c := 0; c < 3; c++ {
				mut acc := 0.0
				for i := -rad; i <= rad; i++ {
					mut sx := x + i
					if sx < 0 {
						sx = 0
					} else if sx >= w {
						sx = w - 1
					}
					acc += f64(rgb[(y * w + sx) * 3 + c]) * k[i + rad]
				}
				tmp[(y * w + x) * 3 + c] = acc
			}
		}
	}
	mut out := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			for c := 0; c < 3; c++ {
				mut acc := 0.0
				for i := -rad; i <= rad; i++ {
					mut sy := y + i
					if sy < 0 {
						sy = 0
					} else if sy >= h {
						sy = h - 1
					}
					acc += tmp[(sy * w + x) * 3 + c] * k[i + rad]
				}
				out[(y * w + x) * 3 + c] = clamp_u8(acc)
			}
		}
	}
	return out
}

fn make_oversized_header_png(w int, h int) ![]u8 {
	mut out := []u8{cap: 96}
	out << png_sig
	mut ihdr := []u8{len: 13}
	binary.big_endian_put_u32(mut ihdr[0..4], u32(w))
	binary.big_endian_put_u32(mut ihdr[4..8], u32(h))
	ihdr[8] = 8
	ihdr[9] = 2
	append_chunk(mut out, 'IHDR', ihdr)
	idat := zlib.compress([u8(0)])!
	append_chunk(mut out, 'IDAT', idat)
	append_chunk(mut out, 'IEND', []u8{})
	return out
}

fn make_fixture(kind string) ![]u8 {
	w, h := 64, 64
	if kind == 'tiny_2x2' {
		tiny := []u8{len: 2 * 2 * 3, init: u8(120)}
		return encode_rgb_png(tiny, 2, 2)
	}
	if kind == 'blurred_noise' {
		bw, bh := 128, 128
		mut s := u64(0x9E3779B97F4A7C15)
		mut raw := []u8{len: bw * bh * 3}
		for i := 0; i < raw.len; i++ {
			s = next_rand(s)
			raw[i] = u8(s & 0xFF)
		}
		mut blurred := make_gaussian_blur(raw, bw, bh, 1.8)
		// Contrast-stretch so global std and edges pass simple thresholds.
		for i := 0; i < blurred.len; i++ {
			blurred[i] = clamp_u8(128.0 + (f64(blurred[i]) - 128.0) * 4.5)
		}
		return encode_rgb_png(blurred, bw, bh)
	}
	if kind == 'smudge_strip' {
		sw, sh := 256, 256
		mut srgb := []u8{len: sw * sh * 3}
		mut s := u64(0xCAFEBABE12345678)
		for y := 0; y < sh; y++ {
			fy := f64(y) / f64(sh)
			for x := 0; x < sw; x++ {
				fx := f64(x) / f64(sw)
				off := (y * sw + x) * 3
				if x >= sw - 6 {
					s = next_rand(s)
					srgb[off] = u8(s & 0xFF)
					s = next_rand(s)
					srgb[off + 1] = u8(s & 0xFF)
					s = next_rand(s)
					srgb[off + 2] = u8(s & 0xFF)
				} else {
					v := 130.0 + 18.0 * math.sin(fx * 3.0 + fy * 2.5)
					srgb[off] = clamp_u8(v + 6.0 * fx)
					srgb[off + 1] = clamp_u8(v - 4.0 * fy)
					srgb[off + 2] = clamp_u8(v + 5.0 * (fy - fx))
				}
			}
		}
		return encode_rgb_png(srgb, sw, sh)
	}
	if kind == 'flat_corner_strip' {
		fw, fh := 128, 128
		mut frgb := []u8{len: fw * fh * 3}
		mut s := u64(0xD1B54A32D192ED03)
		for y := 0; y < fh; y++ {
			for x := 0; x < fw; x++ {
				off := (y * fw + x) * 3
				if x < 36 && y < 36 {
					s = next_rand(s)
					frgb[off] = clamp_u8(128.0 + 90.0 * math.sin(f64(x) * 0.4 + f64(y) * 0.3))
					frgb[off + 1] = clamp_u8(128.0 + 90.0 * math.cos(f64(y) * 0.4))
					frgb[off + 2] = clamp_u8(u8(s & 0x7F) + 60)
				} else {
					frgb[off], frgb[off + 1], frgb[off + 2] = 0, 0, 0
				}
			}
		}
		return encode_rgb_png(frgb, fw, fh)
	}
	if kind == 'dead_r_channel' {
		dw, dh := 64, 64
		mut drgb := []u8{len: dw * dh * 3}
		for y := 0; y < dh; y++ {
			for x := 0; x < dw; x++ {
				off := (y * dw + x) * 3
				wave1 := math.sin(f64(x) * 0.21 + f64(y) * 0.13)
				wave2 := math.cos(f64(x) * 0.09 - f64(y) * 0.19)
				drgb[off] = 0
				drgb[off + 1] = clamp_u8(90.0 + f64(y) * 1.8 + 40.0 * wave1)
				drgb[off + 2] = clamp_u8(110.0 + f64(x) * 1.8 + 40.0 * wave2)
			}
		}
		return encode_rgb_png(drgb, dw, dh)
	}
	if kind == 'tile64_seam' {
		tw, th := 256, 256
		mut trgb := []u8{len: tw * th * 3}
		for y := 0; y < th; y++ {
			for x := 0; x < tw; x++ {
				off := (y * tw + x) * 3
				tx, ty := x / 64, y / 64
				bias := if (tx + ty) % 2 == 0 { 55.0 } else { -55.0 }
				wave := 18.0 * math.sin(f64(x) * 0.18 + f64(y) * 0.14)
				trgb[off] = clamp_u8(128.0 + bias + wave + 20.0 * math.cos(f64(x) * 0.07))
				trgb[off + 1] = clamp_u8(128.0 + bias * 0.9 - wave + 20.0 * math.sin(f64(y) * 0.07))
				trgb[off + 2] = clamp_u8(128.0 + bias * 0.8 + wave * 0.8)
			}
		}
		return encode_rgb_png(trgb, tw, th)
	}
	if kind == 'shifted_nn8' {
		sw, sh := 128, 128
		base := make_nn_noise(sw, sh, 8)
		mut shifted := []u8{len: sw * sh * 3}
		for y := 0; y < sh; y++ {
			for x := 0; x < sw; x++ {
				sx := (x + 3) % sw
				sy := (y + 5) % sh
				dst := (y * sw + x) * 3
				src := (sy * sw + sx) * 3
				shifted[dst] = base[src]
				shifted[dst + 1] = base[src + 1]
				shifted[dst + 2] = base[src + 2]
			}
		}
		return encode_rgb_png(shifted, sw, sh)
	}
	if kind == 'axis_1d_bias' {
		aw, ah := 128, 128
		mut argb := []u8{len: aw * ah * 3}
		mut s := u64(0x55AA55AA11223344)
		for y := 0; y < ah; y++ {
			s = next_rand(s)
			rv := f64(s & 0xFF)
			for x := 0; x < aw; x++ {
				off := (y * aw + x) * 3
				argb[off] = clamp_u8(rv)
				argb[off + 1] = clamp_u8(rv * 0.9 + 12.0 * math.sin(f64(x) * 0.1))
				argb[off + 2] = clamp_u8(rv * 0.8 + 15.0 * math.cos(f64(x) * 0.08))
			}
		}
		return encode_rgb_png(argb, aw, ah)
	}
	if kind == 'ghost_alpha' {
		gw, gh := 64, 64
		mut grgba := []u8{len: gw * gh * 4}
		for y := 0; y < gh; y++ {
			for x := 0; x < gw; x++ {
				off := (y * gw + x) * 4
				grgba[off] = clamp_u8(40.0 + f64(x) * 3.0)
				grgba[off + 1] = clamp_u8(60.0 + f64(y) * 2.5)
				grgba[off + 2] = clamp_u8(100.0 + f64(x + y))
				grgba[off + 3] = 1
			}
		}
		return encode_png(grgba, gw, gh, 4)
	}
	if kind == 'braided_stripes' {
		bw, bh := 128, 128
		mut brgb := []u8{len: bw * bh * 3}
		for y := 0; y < bh; y++ {
			for x := 0; x < bw; x++ {
				off := (y * bw + x) * 3
				col := math.sin(f64(x) * 0.25)
				weave := math.sin(f64(y) * (2.0 * math.pi / 16.0) + f64(x / 16) * 0.9)
				v := 128.0 + 55.0 * weave + 30.0 * col + 12.0 * math.cos(f64(x) * 0.08)
				brgb[off] = clamp_u8(v + 20.0 * col)
				brgb[off + 1] = clamp_u8(v)
				brgb[off + 2] = clamp_u8(v - 20.0 * col)
			}
		}
		return encode_rgb_png(brgb, bw, bh)
	}
	if kind == 'blurry_smudge' {
		// 256x256 low-frequency beige drift + faint vertical border band & corner lines
		// matching real collapsed-schedule blurry smudges (passes lag1/std/entropy checks).
		sw, sh := 256, 256
		mut srgb := []u8{len: sw * sh * 3}
		for y := 0; y < sh; y++ {
			fy := f64(y) / f64(sh)
			for x := 0; x < sw; x++ {
				fx := f64(x) / f64(sw)
				off := (y * sw + x) * 3
				band := if fx > 0.80 {
					-38.0 * math.sin((fx - 0.80) / 0.20 * math.pi)
				} else {
					0.0
				}
				drift := 12.0 * math.sin(fx * 3.1 + fy * 2.2) + 8.0 * math.cos(fx * 5.0 - fy * 3.7)
				corner := if fx < 0.14 && fy < 0.14 {
					-22.0 * math.sin((fx + fy) * 40.0) * (1.0 - fx / 0.14) * (1.0 - fy / 0.14)
				} else {
					0.0
				}
				ripple := 1.2 * math.sin(fy * 190.0 + fx * 12.0) + 0.8 * math.cos(fx * 170.0)
				base := drift + band + corner + ripple
				srgb[off] = clamp_u8(158.0 + base + 10.0 * (1.0 - fy))
				srgb[off + 1] = clamp_u8(133.0 + base + 6.0 * fx)
				srgb[off + 2] = clamp_u8(114.0 + base + 14.0 * (fy - fx))
			}
		}
		return encode_rgb_png(srgb, sw, sh)
	}
	if kind == 'portrait_bokeh' || kind == 'portrait_bokeh_alt' {
		// 256x256 soft bokeh background (~85% of area) + crisp foreground subject silhouette & facial detail.
		pw, ph := 256, 256
		is_alt := kind == 'portrait_bokeh_alt'
		mut prgb := []u8{len: pw * ph * 3}
		for y := 0; y < ph; y++ {
			fy := f64(y) / f64(ph)
			for x := 0; x < pw; x++ {
				fx := f64(x) / f64(pw)
				off := (y * pw + x) * 3
				// Soft out-of-focus gradient background.
				mut r := (if is_alt { 118.0 } else { 52.0 }) + 90.0 * fx + 28.0 * math.sin(fx * 4.0 + fy * 3.0)
				mut g := 72.0 + 75.0 * (1.0 - fy) + 22.0 * math.cos(fy * 5.0)
				mut b := (if is_alt { 52.0 } else { 118.0 }) + 65.0 * (1.0 - fx) + 24.0 * math.sin(fx * 3.0 - fy * 4.0)
				// Soft circular bokeh discs.
				b1 := math.hypot(fx - 0.18, fy - 0.24)
				if b1 < 0.11 {
					w1 := 1.0 - (b1 / 0.11) * (b1 / 0.11)
					r += 55.0 * w1
					g += 48.0 * w1
					b += 30.0 * w1
				}
				b2 := math.hypot(fx - 0.82, fy - 0.30)
				if b2 < 0.12 {
					w2 := 1.0 - (b2 / 0.12) * (b2 / 0.12)
					r += 42.0 * w2
					g += 58.0 * w2
					b += 55.0 * w2
				}
				// Sharp foreground head + shoulders silhouette (~20% area) with crisp subject detail.
				hd := math.hypot((fx - 0.50) / 0.15, (fy - 0.44) / 0.19)
				sh_d := math.hypot((fx - 0.50) / 0.28, (fy - 0.84) / 0.25)
				if sh_d <= 1.0 {
					shade := 0.55 + 0.45 * math.cos((fx - 0.50) * 5.0)
					weave := 18.0 * math.sin(f64(x) * 0.85) * math.cos(f64(y) * 0.65)
					r = 38.0 * shade + weave
					g = 46.0 * shade + weave * 0.9
					b = 64.0 * shade + weave * 0.7
					if math.abs(fx - 0.50) < 0.08 && fy < 0.68 {
						r, g, b = 195.0 * shade, 198.0 * shade, 205.0 * shade
					}
				}
				if hd <= 1.0 {
					nz := math.sqrt(math.max(0.0, 1.0 - hd * hd))
					r = 185.0 * (0.45 + 0.55 * nz)
					g = 140.0 * (0.45 + 0.55 * nz)
					b = 112.0 * (0.45 + 0.55 * nz)
					// Textured dark hair cap with individual strand contrast.
					if fy < 0.39 || (math.abs(fx - 0.50) > 0.105 && fy < 0.52) {
						strand := 16.0 * math.sin(f64(x) * 1.15 + math.sin(f64(y) * 0.18) * 2.0)
						r = 46.0 + strand
						g = 30.0 + strand * 0.8
						b = 22.0 + strand * 0.6
					}
					// Crisp eyes, brows & mouth.
					el := math.hypot((fx - 0.45) / 0.022, (fy - 0.42) / 0.014)
					er := math.hypot((fx - 0.55) / 0.022, (fy - 0.42) / 0.014)
					if el <= 1.0 || er <= 1.0 {
						r, g, b = 22.0, 24.0, 30.0
						if el <= 0.4 || er <= 0.4 {
							r, g, b = 235.0, 238.0, 245.0
						}
					}
					if math.abs(fx - 0.45) < 0.028 && math.abs(fy - 0.395) < 0.006 {
						r, g, b = 34.0, 24.0, 18.0
					}
					if math.abs(fx - 0.55) < 0.028 && math.abs(fy - 0.395) < 0.006 {
						r, g, b = 34.0, 24.0, 18.0
					}
					if math.abs(fx - 0.50) < 0.045 && math.abs(fy - 0.525) < 0.008 {
						r, g, b = 128.0, 52.0, 48.0
					}
				}
				prgb[off] = clamp_u8(r)
				prgb[off + 1] = clamp_u8(g)
				prgb[off + 2] = clamp_u8(b)
			}
		}
		return encode_rgb_png(prgb, pw, ph)
	}
	if kind == 'transparent_rgba' {
		mut rgba := []u8{len: w * h * 4}
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				off := (y * w + x) * 4
				rgba[off] = u8(40 + x * 3)
				rgba[off + 1] = u8(50 + y * 3)
				rgba[off + 2] = u8(100 + x + y)
				rgba[off + 3] = 0
			}
		}
		return encode_png(rgba, w, h, 4)
	}
	mut rgb := []u8{len: w * h * 3}
	match kind {
		'noise' {
			mut s := u64(0x9E3779B97F4A7C15)
			for i := 0; i < rgb.len; i++ {
				s = next_rand(s)
				rgb[i] = u8(s & 0xFF)
			}
		}
		'flat' {
			for i := 0; i < rgb.len; i++ {
				rgb[i] = 128
			}
		}
		'nn16_noise' {
			rgb = make_nn_noise(w, h, 16)
		}
		'nn8_noise' {
			rgb = make_nn_noise(w, h, 8)
		}
		'nn4_noise' {
			rgb = make_nn_noise(w, h, 4)
		}
		'nn2_noise' {
			rgb = make_nn_noise(w, h, 2)
		}
		'linear_grad' {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					v := u8(x * 4)
					rgb[off], rgb[off + 1], rgb[off + 2] = v, v, v
				}
			}
		}
		'corner_box' {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					if x < 6 && y < 6 {
						rgb[off], rgb[off + 1], rgb[off + 2] = 255, 255, 255
					} else {
						rgb[off], rgb[off + 1], rgb[off + 2] = 128, 128, 128
					}
				}
			}
		}
		'checker4' {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					v := if ((x / 4) + (y / 4)) % 2 == 0 { u8(30) } else { u8(225) }
					rgb[off], rgb[off + 1], rgb[off + 2] = v, v, v
				}
			}
		}
		'stripes4' {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					v := if (x / 4) % 2 == 0 { u8(20) } else { u8(230) }
					rgb[off], rgb[off + 1], rgb[off + 2] = v, v, v
				}
			}
		}
		'one_channel' {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					rgb[off], rgb[off + 1], rgb[off + 2] = u8(x * 4), 128, 128
				}
			}
		}
		'near_clipped' {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					rgb[off], rgb[off + 1], rgb[off + 2] = 255, 255, 254
				}
			}
		}
		'scene', 'scene_alt' {
			cx := if kind == 'scene' { 32.0 } else { 24.0 }
			cy := if kind == 'scene' { 32.0 } else { 40.0 }
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					dx := f64(x) - cx
					dy := f64(y) - cy
					dist := math.sqrt(dx * dx + dy * dy)
					wave1 := math.sin(f64(x) * 0.21 + f64(y) * 0.13)
					wave2 := math.cos(f64(x) * 0.09 - f64(y) * 0.19)
					if dist <= 18.0 {
						// Shaded sphere with soft specular & directional lighting.
						nz := math.sqrt(math.max(0.0, 1.0 - (dist / 18.0) * (dist / 18.0)))
						shade := math.max(0.15, 0.35 + 0.65 * nz - 0.015 * dx - 0.015 * dy)
						if kind == 'scene' {
							rgb[off] = clamp_u8(230.0 * shade + 12.0 * wave1)
							rgb[off + 1] = clamp_u8(90.0 * shade + 22.0 * nz + 10.0 * wave2)
							rgb[off + 2] = clamp_u8(60.0 * shade + 16.0 * (1.0 - nz))
						} else {
							rgb[off] = clamp_u8(60.0 * shade + 18.0 * wave2)
							rgb[off + 1] = clamp_u8(190.0 * shade + 14.0 * wave1)
							rgb[off + 2] = clamp_u8(215.0 * shade + 20.0 * nz)
						}
					} else {
						// Multi-frequency organic landscape/background texture.
						bg_r := 45.0 + f64(x) * 1.9 + 26.0 * wave1 + 14.0 * math.sin(dist * 0.35)
						bg_g := 65.0 + f64(y) * 1.8 + 24.0 * wave2 + 12.0 * math.cos(dist * 0.28)
						bg_b := 125.0 + f64(x + y) * 0.9 - 22.0 * wave1 + 18.0 * wave2
						rgb[off] = clamp_u8(bg_r)
						rgb[off + 1] = clamp_u8(bg_g)
						rgb[off + 2] = clamp_u8(bg_b)
					}
				}
			}
		}
		else {
			return error('unknown fixture kind: ${kind}')
		}
	}
	return encode_rgb_png(rgb, w, h)
}

fn run_self_test() int {
	bad_kinds := [
		'noise',
		'flat',
		'nn16_noise',
		'nn8_noise',
		'nn4_noise',
		'nn2_noise',
		'linear_grad',
		'corner_box',
		'checker4',
		'stripes4',
		'one_channel',
		'near_clipped',
		'transparent_rgba',
		'tiny_2x2',
		'blurry_smudge',
		'blurred_noise',
		'smudge_strip',
		'flat_corner_strip',
		'dead_r_channel',
		'tile64_seam',
		'shifted_nn8',
		'axis_1d_bias',
		'ghost_alpha',
		'braided_stripes',
	]
	mut ok := true
	for kind in bad_kinds {
		raw := make_fixture(kind) or {
			eprintln('SELF-TEST ERROR generating ${kind}: ${err}')
			return 1
		}
		rep := analyze_png(raw)
		println('${kind}: ${rep.to_json()}')
		if rep.ok {
			eprintln('SELF-TEST FAIL: adversarial fixture ${kind} was NOT rejected RED!')
			ok = false
		}
	}
	scene_raw := make_fixture('scene') or {
		eprintln('SELF-TEST ERROR generating scene: ${err}')
		return 1
	}
	scene_alt_raw := make_fixture('scene_alt') or {
		eprintln('SELF-TEST ERROR generating scene_alt: ${err}')
		return 1
	}
	rs := analyze_png(scene_raw)
	println('scene: ${rs.to_json()}')
	if !rs.ok {
		eprintln('SELF-TEST FAIL: rich scene fixture did not pass GREEN: ${rs.reason}')
		ok = false
	}
	bokeh_raw := make_fixture('portrait_bokeh') or {
		eprintln('SELF-TEST ERROR generating portrait_bokeh: ${err}')
		return 1
	}
	rb := analyze_png(bokeh_raw)
	println('portrait_bokeh: ${rb.to_json()}')
	if !rb.ok {
		eprintln('SELF-TEST FAIL: portrait_bokeh positive fixture did not pass GREEN: ${rb.reason}')
		ok = false
	}
	// Dimension mismatch arm
	rdm := analyze_png_with_dims(scene_raw, 128, 128)
	println('dim_mismatch: ${rdm.to_json()}')
	if rdm.ok {
		eprintln('SELF-TEST FAIL: dimension mismatch did not fail RED')
		ok = false
	}
	// Diff arms (prompt sensitivity)
	dsame := diff_png_bytes(scene_raw, scene_raw, default_min_l1)
	println('diff_same: ${dsame.to_json()}')
	if dsame.ok {
		eprintln('SELF-TEST FAIL: identical diff did not fail RED')
		ok = false
	}
	ddiff := diff_png_bytes(scene_raw, scene_alt_raw, default_min_l1)
	println('diff_alt: ${ddiff.to_json()}')
	if !ddiff.ok {
		eprintln('SELF-TEST FAIL: distinct scene diff did not pass GREEN: ${ddiff.reason}')
		ok = false
	}
	// C2 sabotage arms: NaN min_l1, 0 min_l1, oversized header in diff, trailing stdin bytes.
	dnan := diff_png_bytes(scene_raw, scene_raw, math.nan())
	println('diff_nan_min_l1: ${dnan.to_json()}')
	if dnan.ok {
		eprintln('SELF-TEST FAIL: NaN min_l1 did not fail RED')
		ok = false
	}
	dzero := diff_png_bytes(scene_raw, scene_raw, 0.0)
	println('diff_zero_min_l1: ${dzero.to_json()}')
	if dzero.ok {
		eprintln('SELF-TEST FAIL: zero min_l1 did not fail RED')
		ok = false
	}
	bomb_raw := make_oversized_header_png(16385, 16385) or {
		eprintln('SELF-TEST ERROR generating oversized PNG header: ${err}')
		return 1
	}
	dbomb := diff_png_bytes(bomb_raw, scene_raw, default_min_l1)
	println('diff_oversized_header: ${dbomb.to_json()}')
	if dbomb.ok || !dbomb.reason.contains('out of bounds') {
		eprintln('SELF-TEST FAIL: oversized header PNG in diff did not hit bounds check: ${dbomb.reason}')
		ok = false
	}
	// Trailing bytes check via parse_diff_stdin helper
	mut trail_buf := []u8{}
	mut lb := [4]u8{}
	binary.big_endian_put_u32(mut lb[..], u32(scene_raw.len))
	trail_buf << lb[..]
	trail_buf << scene_raw
	binary.big_endian_put_u32(mut lb[..], u32(scene_alt_raw.len))
	trail_buf << lb[..]
	trail_buf << scene_alt_raw
	trail_buf << u8(0x42)
	_, _, trail_err := parse_diff_stdin(trail_buf)
	if trail_err == '' {
		eprintln('SELF-TEST FAIL: trailing stdin garbage did not fail RED')
		ok = false
	} else {
		println('diff_trailing_stdin: {"ok":false,"reason":"${json_esc(trail_err)}"}')
	}
	// L5 control char escaping check
	esc_ctrl := json_esc('a\x01\tb\x1f')
	if esc_ctrl != 'a\\u0001\\tb\\u001f' {
		eprintln('SELF-TEST FAIL: json_esc control char escaping broken: got ${esc_ctrl}')
		ok = false
	}
	if ok {
		println('VERDICT: SELF-TEST GREEN (${bad_kinds.len} adversarial + dim_mismatch + diff_same + diff_nan + diff_zero + diff_bomb + diff_trailing = RED, scene + portrait_bokeh + diff_alt = GREEN)')
	}
	return if ok { 0 } else { 1 }
}
