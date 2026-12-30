module imaging

import encoding.base64
import math
import diffusion.core

const max_preview_side_hard = 256
const max_preview_arg_side = 512
const max_preview_channels = 256
const max_preview_spatial = 4096

// Canonical zero-weight linear RGB projection matrices for latent previewing.
const latent_rgb_4 = [
	[f32(0.298), 0.187, -0.158, -0.184], // R
	[f32(0.207), 0.286, 0.189, -0.271],  // G
	[f32(0.208), 0.173, 0.264, -0.473],  // B
]

const latent_rgb_16 = [
	[f32(0.32), 0.24, -0.12, -0.22, 0.18, -0.14, 0.26, 0.08, -0.19, 0.11, 0.22, -0.09, 0.15, -0.21, 0.07, 0.16],
	[f32(-0.14), 0.28, 0.25, -0.18, 0.21, 0.19, -0.08, 0.27, 0.12, -0.24, 0.06, 0.23, -0.17, 0.15, 0.20, -0.11],
	[f32(0.19), -0.16, 0.22, 0.29, -0.20, 0.14, 0.11, -0.25, 0.26, 0.18, -0.15, 0.09, 0.24, 0.12, -0.18, 0.21],
]

fn build_latent_rgb_weights(ch int) ([][]f32) {
	if ch == 4 {
		return [latent_rgb_4[0].clone(), latent_rgb_4[1].clone(), latent_rgb_4[2].clone()]
	}
	if ch == 16 {
		return [latent_rgb_16[0].clone(), latent_rgb_16[1].clone(), latent_rgb_16[2].clone()]
	}
	// Deterministic unit-norm sinusoidal basis covering 32, 64, 128, or any channel count.
	mut rows := [][]f32{len: 3}
	phase_offsets := [0.0, 2.0943951023931953, 4.1887902047863905] // 0, 2pi/3, 4pi/3
	freqs := if ch == 32 {
		[1.0, 1.0, 1.0]
	} else if ch == 64 {
		[1.0, 2.0, 3.0]
	} else {
		[1.0, 1.5, 2.5]
	}
	for r := 0; r < 3; r++ {
		mut row := []f32{len: ch}
		mut norm_sq := 0.0
		for c := 0; c < ch; c++ {
			angle := 2.0 * math.pi * freqs[r] * (f64(c) + 0.5) / f64(ch) + phase_offsets[r]
			v := math.cos(angle)
			row[c] = f32(v)
			norm_sq += v * v
		}
		inv_norm := if norm_sq > 1e-12 { f32(1.0 / math.sqrt(norm_sq)) } else { f32(1.0) }
		for c := 0; c < ch; c++ {
			row[c] *= inv_norm
		}
		rows[r] = row
	}
	return rows
}

// LatentPreviewResult carries the encoded preview PNG plus explicit non-finite telemetry.
pub struct LatentPreviewResult {
pub:
	png_b64         string
	has_nonfinite   bool
	nonfinite_count int
}

// clamp_linear_bt709_gamut projects out-of-gamut linear RGB toward Rec. 709 neutral gray
// along the constant-luminance ray so saturated latents avoid per-channel hue shift.
fn clamp_linear_bt709_gamut(r f64, g f64, b f64) (f64, f64, f64) {
	if math.is_nan(r) || math.is_nan(g) || math.is_nan(b) || math.is_inf(r, 0) || math.is_inf(g, 0) || math.is_inf(b, 0) {
		return 0.0, 0.0, 0.0
	}
	if r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && b >= 0.0 && b <= 1.0 {
		return r, g, b
	}
	luma := clamp_f64_01(0.2126 * r + 0.7152 * g + 0.0722 * b)
	mut t := 1.0
	for c in [r, g, b] {
		d := c - luma
		if d > 1e-12 && c > 1.0 {
			cand := (1.0 - luma) / d
			if cand < t {
				t = cand
			}
		} else if d < -1e-12 && c < 0.0 {
			cand := -luma / d
			if cand < t {
				t = cand
			}
		}
	}
	t = clamp_f64_01(t)
	return clamp_f64_01(luma + t * (r - luma)), clamp_f64_01(luma + t * (g - luma)), clamp_f64_01(luma + t * (b - luma))
}

// render_latent_preview_ex projects an NCHW latent tensor [ch, h, w] to an
// RGB preview PNG (base64) using box-area downsampling and records any non-finite elements.
pub fn render_latent_preview_ex(latent []f32, ch int, h int, w int, max_side int) !LatentPreviewResult {
	if ch <= 0 || ch > max_preview_channels {
		return error('render_latent_preview_png_b64: ch=${ch} out of bounds [1, ${max_preview_channels}]')
	}
	if h <= 0 || w <= 0 || h > max_preview_spatial || w > max_preview_spatial {
		return error('render_latent_preview_png_b64: invalid dims ${w}x${h} (expected [1, ${max_preview_spatial}])')
	}
	expected := i64(ch) * i64(h) * i64(w)
	if i64(latent.len) != expected {
		return error('render_latent_preview_png_b64: latent length mismatch (${latent.len} vs ${expected})')
	}
	if max_side <= 0 || max_side > max_preview_arg_side {
		return error('render_latent_preview_png_b64: max_side=${max_side} out of bounds [1, ${max_preview_arg_side}]')
	}
	cap_side := if max_side > max_preview_side_hard { max_preview_side_hard } else { max_side }
	mut out_w := w
	mut out_h := h
	if w > cap_side || h > cap_side {
		if w >= h {
			out_w = cap_side
			out_h = int(math.max(1.0, math.round(f64(h) * f64(cap_side) / f64(w))))
		} else {
			out_h = cap_side
			out_w = int(math.max(1.0, math.round(f64(w) * f64(cap_side) / f64(h))))
		}
	}
	weights := build_latent_rgb_weights(ch)
	wr := weights[0]
	wg := weights[1]
	wb := weights[2]
	hw := h * w
	mut nonfinite_count := 0
	mut rgb := []u8{len: out_w * out_h * 3}
	for oy := 0; oy < out_h; oy++ {
		sy0 := (oy * h) / out_h
		mut sy1 := ((oy + 1) * h) / out_h
		if sy1 <= sy0 {
			sy1 = if sy0 + 1 <= h { sy0 + 1 } else { h }
		}
		dst_row := oy * out_w * 3
		for ox := 0; ox < out_w; ox++ {
			sx0 := (ox * w) / out_w
			mut sx1 := ((ox + 1) * w) / out_w
			if sx1 <= sx0 {
				sx1 = if sx0 + 1 <= w { sx0 + 1 } else { w }
			}
			mut r := 0.0
			mut g := 0.0
			mut b := 0.0
			area := f64((sy1 - sy0) * (sx1 - sx0))
			for sy := sy0; sy < sy1; sy++ {
				row_base := sy * w
				for sx := sx0; sx < sx1; sx++ {
					sp := row_base + sx
					for c := 0; c < ch; c++ {
						v := f64(latent[c * hw + sp])
						if math.is_nan(v) || math.is_inf(v, 0) {
							nonfinite_count++
							continue
						}
						r += f64(wr[c]) * v
						g += f64(wg[c]) * v
						b += f64(wb[c]) * v
					}
				}
			}
			inv_area := 1.0 / area
			cr, cg, cb := clamp_linear_bt709_gamut(r * inv_area * 0.5 + 0.5, g * inv_area * 0.5 + 0.5, b * inv_area * 0.5 + 0.5)
			db := dst_row + ox * 3
			rgb[db] = core.clamp_u8_f64(cr * 255.0)
			rgb[db + 1] = core.clamp_u8_f64(cg * 255.0)
			rgb[db + 2] = core.clamp_u8_f64(cb * 255.0)
		}
	}
	png_bytes := encode_png(rgb, out_w, out_h, 3)!
	return LatentPreviewResult{
		png_b64:         base64.encode(png_bytes)
		has_nonfinite:   nonfinite_count > 0
		nonfinite_count: nonfinite_count
	}
}

// render_latent_preview_png_b64 projects an NCHW latent tensor [ch, h, w] to an
// RGB preview PNG (base64) using fixed zero-weight linear projection matrices.
// Non-finite elements trigger an explicit stderr alarm and are reflected in render_latent_preview_ex.
pub fn render_latent_preview_png_b64(latent []f32, ch int, h int, w int, max_side int) !string {
	res := render_latent_preview_ex(latent, ch, h, w, max_side)!
	if res.has_nonfinite {
		eprintln('ALARM: render_latent_preview_png_b64 detected ${res.nonfinite_count} non-finite latent elements (${ch}x${h}x${w})')
	}
	return res.png_b64
}
