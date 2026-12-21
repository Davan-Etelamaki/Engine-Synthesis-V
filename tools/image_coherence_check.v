// Scope: Stateless anti-noise & anti-artifact PNG pixel coherence gate (Rule 30).
// Decodes RGB/RGBA in RAM via stbi (same decoder as src/diffusion/image_codec.v),
// prints one JSON line, exits 0 iff all coherence, anti-blocking, entropy, channel,
// alpha, dimension, and (optional) prompt-sensitivity diff invariants hold.
// Usage:
//   image_coherence_check [--expect-width W --expect-height H] < img.png
//   image_coherence_check --diff <png_a> <png_b> [--min-l1 F]
//   image_coherence_check --diff-stdin [--min-l1 F] < two_len_prefixed_pngs.bin
//   image_coherence_check --self-test
//   image_coherence_check --emit-fixture <kind>
module main

import compress.zlib
import encoding.binary
import hash.crc32
import math
import os
import stbi

const (
	png_sig            = [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
	max_dim            = 16384
	default_min_dim    = 64
	max_pixels         = i64(64) * 1024 * 1024
	min_lag1           = 0.35
	min_lag2           = 0.15
	min_lag4           = -0.25
	min_std_req        = 8.0
	min_active_ch      = 3
	max_clipped        = 0.90
	min_alpha_nonzero  = 0.05
	min_alpha_level    = u8(16)
	max_zero_grad_frac = 0.90
	max_block_jump     = 2.50
	min_block_bdiff    = 2.0
	max_lag_bounce     = 0.25
	min_macro_ratio    = 0.20
	min_active_quads   = 3
	min_active_cells   = 8
	min_detail_cells   = 4
	min_lum_entropy     = 2.0
	min_grad_entropy    = 2.1
	strong_edge_thresh  = 16.0
	min_edge_p95        = 12.0
	min_strong_edge     = 0.02
	min_laplacian_std   = 4.0
	edge_hist_step      = 0.25
	edge_hist_bins      = 1448
	default_min_l1      = 0.01
	block_sizes         = [2, 4, 8, 16, 32, 64]
	lag_offsets         = [1, 2, 4, 8, 16]
)

struct Report {
	ok                 bool
	width              int
	height             int
	channels           int
	mean               []f64
	std                []f64
	min_std            f64
	max_std            f64
	active_channels    int
	clipped_frac       f64
	near_clipped_frac  f64
	alpha_nonzero_frac f64
	lag1_autocorr      f64
	min_axis_lag1      f64
	max_lag_bounce     f64
	bounce_axis_lag    string
	macro_std_ratio    f64
	active_quadrants   int
	active_cells       int
	detail_cells       int
	lag_autocorr       []f64
	block_jump_ratio   f64
	block_jump_max_b   int
	zero_grad_frac     f64
	lum_entropy        f64
	grad_dir_entropy   f64
	edge_p95           f64
	strong_edge_frac   f64
	laplacian_std      f64
	reason             string
}

struct DiffReport {
	ok        bool
	width     int
	height    int
	l1_norm   f64
	rmse_norm f64
	min_l1    f64
	reason    string
}

fn json_esc(s string) string {
	mut out := []u8{cap: s.len + 8}
	for b in s.bytes() {
		match b {
			`\\` {
				out << `\\`
				out << `\\`
			}
			`"` {
				out << `\\`
				out << `"`
			}
			`\n` {
				out << `\\`
				out << `n`
			}
			`\r` {
				out << `\\`
				out << `r`
			}
			`\t` {
				out << `\\`
				out << `t`
			}
			8 {
				out << `\\`
				out << `b`
			}
			12 {
				out << `\\`
				out << `f`
			}
			else {
				if b < 0x20 {
					hx := '0123456789abcdef'
					out << `\\`
					out << `u`
					out << `0`
					out << `0`
					out << hx[b >> 4]
					out << hx[b & 0x0f]
				} else {
					out << b
				}
			}
		}
	}
	return out.bytestr()
}

fn fmt_json_f64(v f64, decimals int) string {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return 'null'
	}
	return match decimals {
		4 { '${v:.4f}' }
		else { '${v:.6f}' }
	}
}

fn fmt_arr(vals []f64) string {
	mut out := []string{cap: vals.len}
	for v in vals {
		out << fmt_json_f64(v, 4)
	}
	return '[${out.join(',')}]'
}

fn (r Report) to_json() string {
	esc := json_esc(r.reason)
	besc := json_esc(r.bounce_axis_lag)
	return '{"ok":${r.ok},"width":${r.width},"height":${r.height},"channels":${r.channels},"mean":${fmt_arr(r.mean)},"std":${fmt_arr(r.std)},"min_std":${fmt_json_f64(r.min_std, 4)},"max_std":${fmt_json_f64(r.max_std, 4)},"active_channels":${r.active_channels},"clipped_frac":${fmt_json_f64(r.clipped_frac, 6)},"near_clipped_frac":${fmt_json_f64(r.near_clipped_frac, 6)},"alpha_nonzero_frac":${fmt_json_f64(r.alpha_nonzero_frac, 6)},"lag1_autocorr":${fmt_json_f64(r.lag1_autocorr, 6)},"min_axis_lag1":${fmt_json_f64(r.min_axis_lag1, 6)},"max_lag_bounce":${fmt_json_f64(r.max_lag_bounce, 4)},"bounce_axis_lag":"${besc}","macro_std_ratio":${fmt_json_f64(r.macro_std_ratio, 4)},"active_quadrants":${r.active_quadrants},"active_cells":${r.active_cells},"detail_cells":${r.detail_cells},"lag_autocorr":${fmt_arr(r.lag_autocorr)},"block_jump_ratio":${fmt_json_f64(r.block_jump_ratio, 4)},"block_jump_max_b":${r.block_jump_max_b},"zero_grad_frac":${fmt_json_f64(r.zero_grad_frac, 6)},"lum_entropy":${fmt_json_f64(r.lum_entropy, 4)},"grad_dir_entropy":${fmt_json_f64(r.grad_dir_entropy, 4)},"edge_p95":${fmt_json_f64(r.edge_p95, 4)},"strong_edge_frac":${fmt_json_f64(r.strong_edge_frac, 6)},"laplacian_std":${fmt_json_f64(r.laplacian_std, 4)},"reason":"${esc}"}'
}

fn (d DiffReport) to_json() string {
	esc := json_esc(d.reason)
	return '{"ok":${d.ok},"width":${d.width},"height":${d.height},"l1_norm":${fmt_json_f64(d.l1_norm, 6)},"rmse_norm":${fmt_json_f64(d.rmse_norm, 6)},"min_l1":${fmt_json_f64(d.min_l1, 6)},"reason":"${esc}"}'
}

fn fail_rep(reason string) Report {
	return Report{
		ok: false
		mean: []f64{}
		std: []f64{}
		lag_autocorr: []f64{}
		reason: reason
	}
}

fn is_png_sig(raw []u8) bool {
	if raw.len < 8 {
		return false
	}
	for i := 0; i < 8; i++ {
		if raw[i] != png_sig[i] {
			return false
		}
	}
	return true
}

fn pearson_lag_axis(lum []f64, w int, h int, lag int, horiz bool) (f64, bool) {
	if lag <= 0 {
		return 0.0, false
	}
	xe := if horiz { w - lag } else { w }
	ye := if horiz { h } else { h - lag }
	if xe <= 0 || ye <= 0 {
		return 0.0, false
	}
	n := xe * ye
	if n < 2 {
		return 0.0, false
	}
	mut sa, mut sb := 0.0, 0.0
	for y := 0; y < ye; y++ {
		row := y * w
		for x := 0; x < xe; x++ {
			sa += lum[row + x]
			sb += if horiz { lum[row + x + lag] } else { lum[row + lag * w + x] }
		}
	}
	inv_n := 1.0 / f64(n)
	ma, mb := sa * inv_n, sb * inv_n
	mut cov, mut va, mut vb := 0.0, 0.0, 0.0
	for y := 0; y < ye; y++ {
		row := y * w
		for x := 0; x < xe; x++ {
			da := lum[row + x] - ma
			db := (if horiz { lum[row + x + lag] } else { lum[row + lag * w + x] }) - mb
			cov += da * db
			va += da * da
			vb += db * db
		}
	}
	denom := math.sqrt(va * vb)
	if denom <= 1e-12 || math.is_nan(denom) || math.is_inf(denom, 0) {
		return 0.0, true
	}
	r := cov / denom
	if math.is_nan(r) || math.is_inf(r, 0) {
		return 0.0, true
	}
	return r, true
}

fn shannon_entropy_bits(bins []int, total int) f64 {
	if total <= 0 {
		return 0.0
	}
	inv_t := 1.0 / f64(total)
	mut h := 0.0
	for c in bins {
		if c > 0 {
			p := f64(c) * inv_t
			h -= p * math.log2(p)
		}
	}
	return if math.is_nan(h) || math.is_inf(h, 0) { 0.0 } else { h }
}

fn compute_max_lag_bounce(lum []f64, w int, h int) (f64, string) {
	mut max_bounce := 0.0
	mut info := ''
	for ax in [true, false] {
		mut min_r := 1.0
		dim := if ax { w } else { h }
		lim := int(math.min(64, dim / 4))
		for l := 1; l <= lim; l++ {
			r, ok := pearson_lag_axis(lum, w, h, l, ax)
			if !ok {
				continue
			}
			if r < min_r {
				min_r = r
			} else if r - min_r > max_bounce {
				max_bounce = r - min_r
				info = '${if ax { "H" } else { "V" }}@${l}'
			}
		}
	}
	return max_bounce, info
}

fn seam_lines_ratio_check(lum []f64, w int, h int, b int, p int, im f64, horiz bool) bool {
	if b < 16 {
		return true
	}
	// Require the seam to repeat on >= 2 distinct lines (>= 60% of lines at phase p),
	// and for coarse tile sizes (b >= 32) span >= 40% of each hot line so a compact
	// foreground subject edge over soft bokeh does not mimic a full-frame tile seam.
	lim := if horiz { w } else { h }
	mut lines_tot := 0
	mut lines_hot := 0
	thresh := math.max(min_block_bdiff, im * 1.8)
	for pos := (if p == 0 { b } else { p }); pos < lim; pos += b {
		mut s := 0.0
		mut span_hot := 0
		cnt := if horiz { h } else { w }
		if horiz {
			for y := 0; y < h; y++ {
				d := math.abs(lum[y * w + pos] - lum[y * w + pos - 1])
				s += d
				if d >= thresh {
					span_hot++
				}
			}
		} else {
			for x := 0; x < w; x++ {
				d := math.abs(lum[pos * w + x] - lum[(pos - 1) * w + x])
				s += d
				if d >= thresh {
					span_hot++
				}
			}
		}
		lines_tot++
		span_ok := if b >= 32 { span_hot * 5 >= cnt * 2 } else { true }
		if s / f64(cnt) >= thresh && span_ok {
			lines_hot++
		}
	}
	return lines_hot >= 2 && lines_hot * 5 >= lines_tot * 3
}

fn compute_block_jump_ratio(lum []f64, w int, h int) (f64, int) {
	mut worst_ratio := 0.0
	mut worst_b := 0
	for b in block_sizes {
		min_span := if b >= 32 { b * 4 } else { b * 2 }
		if w >= min_span {
			mut dsum := []f64{len: b}
			mut dcnt := []int{len: b}
			mut total_sum := 0.0
			mut total_cnt := 0
			for y := 0; y < h; y++ {
				row := y * w
				for x := 1; x < w; x++ {
					d := math.abs(lum[row + x] - lum[row + x - 1])
					p := x % b
					dsum[p] += d
					dcnt[p]++
					total_sum += d
					total_cnt++
				}
			}
			for p := 0; p < b; p++ {
				rem_cnt := total_cnt - dcnt[p]
				if dcnt[p] > 0 && rem_cnt > 0 {
					bm := dsum[p] / f64(dcnt[p])
					im := (total_sum - dsum[p]) / f64(rem_cnt)
					if bm >= min_block_bdiff {
						ratio := if im <= 1e-6 { 999.0 } else { math.min(bm / im, 999.0) }
						if ratio > worst_ratio && seam_lines_ratio_check(lum, w, h, b, p, im, true) {
							worst_ratio = ratio
							worst_b = b
						}
					}
				}
			}
		}
		if h >= min_span {
			mut dsum := []f64{len: b}
			mut dcnt := []int{len: b}
			mut total_sum := 0.0
			mut total_cnt := 0
			for y := 1; y < h; y++ {
				row := y * w
				prev := (y - 1) * w
				p := y % b
				for x := 0; x < w; x++ {
					d := math.abs(lum[row + x] - lum[prev + x])
					dsum[p] += d
					dcnt[p]++
					total_sum += d
					total_cnt++
				}
			}
			for p := 0; p < b; p++ {
				rem_cnt := total_cnt - dcnt[p]
				if dcnt[p] > 0 && rem_cnt > 0 {
					bm := dsum[p] / f64(dcnt[p])
					im := (total_sum - dsum[p]) / f64(rem_cnt)
					if bm >= min_block_bdiff {
						ratio := if im <= 1e-6 { 999.0 } else { math.min(bm / im, 999.0) }
						if ratio > worst_ratio && seam_lines_ratio_check(lum, w, h, b, p, im, false) {
							worst_ratio = ratio
							worst_b = b
						}
					}
				}
			}
		}
	}
	return worst_ratio, worst_b
}

fn analyze_png_with_dims(raw []u8, expect_w int, expect_h int) Report {
	if !is_png_sig(raw) {
		return fail_rep('invalid PNG signature')
	}
	info := stbi.info_from_memory(raw.data, raw.len) or {
		return fail_rep('PNG header decode failed: ${err}')
	}
	if info.width <= 0 || info.height <= 0 || info.width > max_dim || info.height > max_dim
		|| i64(info.width) * i64(info.height) > max_pixels {
		return fail_rep('PNG dimensions ${info.width}x${info.height} out of bounds')
	}
	if expect_w > 0 && expect_h > 0 && (info.width != expect_w || info.height != expect_h) {
		return fail_rep('PNG dimension mismatch: got ${info.width}x${info.height}, expected ${expect_w}x${expect_h}')
	}
	if expect_w <= 0 && expect_h <= 0 && (info.width < default_min_dim || info.height < default_min_dim) {
		return fail_rep('PNG too small: ${info.width}x${info.height} < ${default_min_dim}x${default_min_dim}')
	}
	ch := if info.nr_channels == 4 { 4 } else { 3 }
	img := stbi.load_from_memory(raw.data, raw.len, stbi.LoadParams{ desired_channels: ch }) or {
		return fail_rep('PNG pixel decode failed: ${err}')
	}
	defer { img.free() }
	if img.data == unsafe { nil } || img.width <= 0 || img.height <= 0 {
		return fail_rep('PNG decoder returned empty buffer')
	}
	w, h := img.width, img.height
	n_px := w * h
	px := unsafe { img.data.vbytes(n_px * ch) }
	mut sums, mut sq := []f64{len: ch}, []f64{len: ch}
	mut lum := []f64{len: n_px}
	mut lum_bins := []int{len: 64}
	mut clipped := 0
	mut near_clipped := 0
	mut alpha_nonzero := 0
	mut lum_sum := 0.0
	mut lum_sq := 0.0
	for i := 0; i < n_px; i++ {
		off := i * ch
		mut r_val := f64(px[off])
		mut g_val := f64(px[off + 1])
		mut b_val := f64(px[off + 2])
		if ch == 4 {
			av := px[off + 3]
			if av >= min_alpha_level {
				alpha_nonzero++
			}
			af := f64(av) / 255.0
			r_val = r_val * af + 128.0 * (1.0 - af)
			g_val = g_val * af + 128.0 * (1.0 - af)
			b_val = b_val * af + 128.0 * (1.0 - af)
			sums[3] += f64(av)
			sq[3] += f64(av) * f64(av)
		}
		rb := clamp_u8(r_val)
		gb := clamp_u8(g_val)
		bb := clamp_u8(b_val)
		if (rb == 0 && gb == 0 && bb == 0) || (rb == 255 && gb == 255 && bb == 255) {
			clipped++
		}
		if (rb <= 1 && gb <= 1 && bb <= 1) || (rb >= 254 && gb >= 254 && bb >= 254) {
			near_clipped++
		}
		lv := 0.299 * r_val + 0.587 * g_val + 0.114 * b_val
		lum[i] = lv
		lum_sum += lv
		lum_sq += lv * lv
		mut bin := int(lv / 4.0)
		if bin < 0 {
			bin = 0
		} else if bin > 63 {
			bin = 63
		}
		lum_bins[bin]++
		sums[0] += r_val
		sq[0] += r_val * r_val
		sums[1] += g_val
		sq[1] += g_val * g_val
		sums[2] += b_val
		sq[2] += b_val * b_val
	}
	inv_n := 1.0 / f64(n_px)
	mut mean, mut std := []f64{len: ch}, []f64{len: ch}
	mut min_std, mut max_std := f64(1e30), f64(0.0)
	mut active_ch := 0
	for c := 0; c < ch; c++ {
		m := sums[c] * inv_n
		v := sq[c] * inv_n - m * m
		s := if v > 0.0 { math.sqrt(v) } else { 0.0 }
		mean[c], std[c] = m, s
		if c < 3 {
			if s < min_std {
				min_std = s
			}
			if s > max_std {
				max_std = s
			}
			if s >= min_std_req {
				active_ch++
			}
		}
	}
	cf := f64(clipped) * inv_n
	ncf := f64(near_clipped) * inv_n
	anf := if ch == 4 { f64(alpha_nonzero) * inv_n } else { 1.0 }

	mut lags := []f64{cap: lag_offsets.len}
	mut lag_h := []f64{cap: lag_offsets.len}
	mut lag_v := []f64{cap: lag_offsets.len}
	mut lag_okh := []bool{cap: lag_offsets.len}
	mut lag_okv := []bool{cap: lag_offsets.len}
	for l in lag_offsets {
		rh, okh := pearson_lag_axis(lum, w, h, l, true)
		rv, okv := pearson_lag_axis(lum, w, h, l, false)
		lag_h << rh
		lag_v << rv
		lag_okh << okh
		lag_okv << okv
		if okh && okv {
			lags << math.min(rh, rv)
		} else if okh {
			lags << rh
		} else if okv {
			lags << rv
		} else {
			lags << 0.0
		}
	}
	min_axis_lag1 := lags[0]
	max_bounce, bounce_info := compute_max_lag_bounce(lum, w, h)
	lag1 := if lag_okh[0] && lag_okv[0] { 0.5 * (lag_h[0] + lag_v[0]) } else { lags[0] }
	lag2 := lags[1]
	lag4 := lags[2]
	lag8 := lags[3]
	axis_osc_h := lag_okh[2] && lag_okh[3] && lag_h[2] < 0.0 && lag_h[3] - lag_h[2] > 0.5
	axis_osc_v := lag_okv[2] && lag_okv[3] && lag_v[2] < 0.0 && lag_v[3] - lag_v[2] > 0.5

	// Spatial distribution checks: 2x2 quadrants + 4x4 grid macro variance & edge coverage.
	gmean := lum_sum * inv_n
	gstd := math.sqrt(math.max(0.0, lum_sq * inv_n - gmean * gmean))
	mut active_quads := 0
	qw, qh := w / 2, h / 2
	if qw > 0 && qh > 0 {
		for qy := 0; qy < 2; qy++ {
			for qx := 0; qx < 2; qx++ {
				mut qs, mut qsq := 0.0, 0.0
				mut qnc := 0
				mut qn := 0
				y0, y1 := qy * qh, if qy == 1 { h } else { (qy + 1) * qh }
				x0, x1 := qx * qw, if qx == 1 { w } else { (qx + 1) * qw }
				for y := y0; y < y1; y++ {
					row := y * w
					for x := x0; x < x1; x++ {
						v := lum[row + x]
						qs += v
						qsq += v * v
						if v <= 1.5 || v >= 253.5 {
							qnc++
						}
						qn++
					}
				}
				if qn > 0 {
					qm := qs / f64(qn)
					qst := math.sqrt(math.max(0.0, qsq / f64(qn) - qm * qm))
					if qst >= 4.0 && f64(qnc) / f64(qn) <= 0.95 {
						active_quads++
					}
				}
			}
		}
	}
	mut cm_sum, mut cm_sq := 0.0, 0.0
	mut cm_cnt := 0
	mut active_cells := 0
	mut detail_cells := 0
	cw, ch_cell := w / 4, h / 4
	if cw > 0 && ch_cell > 0 {
		for cy := 0; cy < 4; cy++ {
			for cx := 0; cx < 4; cx++ {
				mut cs, mut csq := 0.0, 0.0
				mut ec := 0
				mut cn := 0
				y0, y1 := cy * ch_cell, if cy == 3 { h } else { (cy + 1) * ch_cell }
				x0, x1 := cx * cw, if cx == 3 { w } else { (cx + 1) * cw }
				for y := y0; y < y1; y++ {
					row := y * w
					for x := x0; x < x1; x++ {
						v := lum[row + x]
						cs += v
						csq += v * v
						if x > 0 && x < w - 1 && y > 0 && y < h - 1 {
							gx := lum[row + x + 1] - lum[row + x - 1]
							gy := lum[(y + 1) * w + x] - lum[(y - 1) * w + x]
							if math.sqrt(gx * gx + gy * gy) >= strong_edge_thresh {
								ec++
							}
						}
						cn++
					}
				}
				if cn > 0 {
					cm := cs / f64(cn)
					cst := math.sqrt(math.max(0.0, csq / f64(cn) - cm * cm))
					cm_sum += cm
					cm_sq += cm * cm
					cm_cnt++
					if cst >= 3.0 {
						active_cells++
					}
					if f64(ec) / f64(cn) >= min_strong_edge {
						detail_cells++
					}
				}
			}
		}
	}
	mut macro_ratio := 0.0
	if cm_cnt > 0 && gstd > 1e-6 {
		cmm := cm_sum / f64(cm_cnt)
		cms := math.sqrt(math.max(0.0, cm_sq / f64(cm_cnt) - cmm * cmm))
		macro_ratio = cms / gstd
	}

	// Zero-gradient-pair fraction across horizontal and vertical neighbors.
	mut zero_pairs := 0
	mut total_pairs := 0
	for y := 0; y < h; y++ {
		row := y * w
		for x := 1; x < w; x++ {
			total_pairs++
			if math.abs(lum[row + x] - lum[row + x - 1]) < 0.5 {
				zero_pairs++
			}
		}
	}
	for y := 1; y < h; y++ {
		row := y * w
		prev := (y - 1) * w
		for x := 0; x < w; x++ {
			total_pairs++
			if math.abs(lum[row + x] - lum[prev + x]) < 0.5 {
				zero_pairs++
			}
		}
	}
	zgf := if total_pairs > 0 { f64(zero_pairs) / f64(total_pairs) } else { 1.0 }

	// 2D gradient-direction entropy (16 angular bins over [-pi, pi]) and structural sharpness.
	mut grad_bins := []int{len: 16}
	mut grad_cnt := 0
	mut edge_hist := []int{len: edge_hist_bins}
	mut int_cnt := 0
	mut strong_edge_cnt := 0
	mut lap_sum := 0.0
	mut lap_sq := 0.0
	for y := 1; y < h - 1; y++ {
		row := y * w
		up := (y - 1) * w
		dn := (y + 1) * w
		for x := 1; x < w - 1; x++ {
			c := lum[row + x]
			lx := lum[row + x - 1]
			rx := lum[row + x + 1]
			uy := lum[up + x]
			dy := lum[dn + x]
			gx := rx - lx
			gy := dy - uy
			mag := math.sqrt(gx * gx + gy * gy)
			int_cnt++
			mut ebin := int(mag / edge_hist_step)
			if ebin < 0 {
				ebin = 0
			} else if ebin >= edge_hist_bins {
				ebin = edge_hist_bins - 1
			}
			edge_hist[ebin]++
			if mag >= strong_edge_thresh {
				strong_edge_cnt++
			}
			lap := lx + rx + uy + dy - 4.0 * c
			lap_sum += lap
			lap_sq += lap * lap
			if mag > 1.5 {
				ang := math.atan2(gy, gx) + math.pi
				mut gb := int(ang / (2.0 * math.pi) * 16.0)
				if gb < 0 {
					gb = 0
				} else if gb > 15 {
					gb = 15
				}
				grad_bins[gb]++
				grad_cnt++
			}
		}
	}
	mut edge_p95 := 0.0
	mut strong_edge_frac := 0.0
	mut lap_std := 0.0
	if int_cnt > 0 {
		target := int(math.ceil(0.95 * f64(int_cnt)))
		mut cum := 0
		for b_idx, cnt in edge_hist {
			cum += cnt
			if cum >= target {
				edge_p95 = f64(b_idx) * edge_hist_step
				break
			}
		}
		strong_edge_frac = f64(strong_edge_cnt) / f64(int_cnt)
		inv_int := 1.0 / f64(int_cnt)
		lap_mean := lap_sum * inv_int
		lap_var := lap_sq * inv_int - lap_mean * lap_mean
		if lap_var > 0.0 {
			lap_std = math.sqrt(lap_var)
		}
	}
	lum_ent := shannon_entropy_bits(lum_bins, n_px)
	grad_ent := shannon_entropy_bits(grad_bins, grad_cnt)
	bj_ratio, bj_b := compute_block_jump_ratio(lum, w, h)

	mut ok := true
	mut reason := 'coherent'
	if ch == 4 && anf < min_alpha_nonzero {
		ok, reason = false, 'transparent RGBA image: alpha_nonzero_frac=${anf:.4f} < ${min_alpha_nonzero:.2f}'
	} else if max_std < min_std_req {
		ok, reason = false, 'flat image: max_std=${max_std:.4f} < ${min_std_req:.1f}'
	} else if active_ch < min_active_ch {
		ok, reason = false, 'single-channel variance: active_channels=${active_ch} < ${min_active_ch}'
	} else if ncf > max_clipped {
		ok, reason = false, 'saturated/near-clipped image: near_clipped_frac=${ncf:.4f} > ${max_clipped:.2f}'
	} else if zgf > max_zero_grad_frac {
		ok, reason = false, 'flat/blocky image: zero_grad_frac=${zgf:.4f} > ${max_zero_grad_frac:.2f}'
	} else if bj_ratio > max_block_jump {
		ok, reason = false, 'block-boundary artifact (NN upsampling/tiling): b=${bj_b} ratio=${bj_ratio:.2f} > ${max_block_jump:.2f}'
	} else if lag1 < min_lag1 || min_axis_lag1 < min_lag1 {
		ok, reason = false, 'noise/uncorrelated image: lag1_autocorr=${lag1:.4f} min_axis_lag1=${min_axis_lag1:.4f} < ${min_lag1:.2f}'
	} else if max_bounce > max_lag_bounce {
		ok, reason = false, 'periodic/braided artifact: max_lag_bounce=${max_bounce:.3f} (${bounce_info}) > ${max_lag_bounce:.2f}'
	} else if lag2 < min_lag2 || lag4 < min_lag4 || axis_osc_h || axis_osc_v || (lag4 < 0.0 && lag8 - lag4 > 0.5) {
		ok, reason = false, 'periodic/oscillating artifact: lag2=${lag2:.3f} lag4=${lag4:.3f} lag8=${lag8:.3f}'
	} else if macro_ratio < min_macro_ratio {
		ok, reason = false, 'noise/uniform-texture image (no macro structure): macro_std_ratio=${macro_ratio:.3f} < ${min_macro_ratio:.2f}'
	} else if active_quads < min_active_quads || active_cells < min_active_cells {
		ok, reason = false, 'mostly-dead/collapsed canvas: active_quadrants=${active_quads}/4 active_cells=${active_cells}/16'
	} else if detail_cells < min_detail_cells {
		ok, reason = false, 'localized-detail/smudge image: detail_cells=${detail_cells}/16 < ${min_detail_cells}'
	} else if lum_ent < min_lum_entropy {
		ok, reason = false, 'low luminance entropy: lum_entropy=${lum_ent:.3f} < ${min_lum_entropy:.2f}'
	} else if grad_ent < min_grad_entropy {
		ok, reason = false, 'low 2D gradient-direction entropy (1D/striped/box): grad_dir_entropy=${grad_ent:.3f} < ${min_grad_entropy:.2f}'
	} else if edge_p95 < min_edge_p95 || strong_edge_frac < min_strong_edge || lap_std < min_laplacian_std {
		ok, reason = false, 'blurry/low-detail image: edge_p95=${edge_p95:.2f} (min ${min_edge_p95:.2f}) strong_edge_frac=${strong_edge_frac:.4f} (min ${min_strong_edge:.4f}) laplacian_std=${lap_std:.2f} (min ${min_laplacian_std:.2f})'
	}

	return Report{
		ok: ok
		width: w
		height: h
		channels: ch
		mean: mean
		std: std
		min_std: min_std
		max_std: max_std
		active_channels: active_ch
		clipped_frac: cf
		near_clipped_frac: ncf
		alpha_nonzero_frac: anf
		lag1_autocorr: lag1
		min_axis_lag1: min_axis_lag1
		max_lag_bounce: max_bounce
		bounce_axis_lag: bounce_info
		macro_std_ratio: macro_ratio
		active_quadrants: active_quads
		active_cells: active_cells
		detail_cells: detail_cells
		lag_autocorr: lags
		block_jump_ratio: bj_ratio
		block_jump_max_b: bj_b
		zero_grad_frac: zgf
		lum_entropy: lum_ent
		grad_dir_entropy: grad_ent
		edge_p95: edge_p95
		strong_edge_frac: strong_edge_frac
		laplacian_std: lap_std
		reason: reason
	}
}

fn analyze_png(raw []u8) Report {
	return analyze_png_with_dims(raw, 0, 0)
}

fn diff_png_bytes(a_raw []u8, b_raw []u8, min_l1 f64) DiffReport {
	if math.is_nan(min_l1) || math.is_inf(min_l1, 0) || min_l1 <= 0.0 || min_l1 > 1.0 {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'invalid min_l1 threshold: ${min_l1}' }
	}
	if !is_png_sig(a_raw) || !is_png_sig(b_raw) {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'invalid PNG signature in diff input' }
	}
	info_a := stbi.info_from_memory(a_raw.data, a_raw.len) or {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'PNG A header decode failed: ${err}' }
	}
	if info_a.width <= 0 || info_a.height <= 0 || info_a.width > max_dim || info_a.height > max_dim
		|| i64(info_a.width) * i64(info_a.height) > max_pixels {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'PNG A dimensions ${info_a.width}x${info_a.height} out of bounds' }
	}
	info_b := stbi.info_from_memory(b_raw.data, b_raw.len) or {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'PNG B header decode failed: ${err}' }
	}
	if info_b.width <= 0 || info_b.height <= 0 || info_b.width > max_dim || info_b.height > max_dim
		|| i64(info_b.width) * i64(info_b.height) > max_pixels {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'PNG B dimensions ${info_b.width}x${info_b.height} out of bounds' }
	}
	if info_a.width != info_b.width || info_a.height != info_b.height {
		return DiffReport{
			ok: false
			width: info_a.width
			height: info_a.height
			min_l1: min_l1
			reason: 'diff dimension mismatch: ${info_a.width}x${info_a.height} vs ${info_b.width}x${info_b.height}'
		}
	}
	ia := stbi.load_from_memory(a_raw.data, a_raw.len, stbi.LoadParams{ desired_channels: 3 }) or {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'PNG A decode failed: ${err}' }
	}
	defer { ia.free() }
	ib := stbi.load_from_memory(b_raw.data, b_raw.len, stbi.LoadParams{ desired_channels: 3 }) or {
		return DiffReport{ ok: false, min_l1: min_l1, reason: 'PNG B decode failed: ${err}' }
	}
	defer { ib.free() }
	if ia.width != ib.width || ia.height != ib.height || ia.width <= 0 || ia.height <= 0 {
		return DiffReport{
			ok: false
			width: ia.width
			height: ia.height
			min_l1: min_l1
			reason: 'diff dimension mismatch: ${ia.width}x${ia.height} vs ${ib.width}x${ib.height}'
		}
	}
	n := ia.width * ia.height * 3
	pa := unsafe { ia.data.vbytes(n) }
	pb := unsafe { ib.data.vbytes(n) }
	mut l1_sum := 0.0
	mut sq_sum := 0.0
	for i := 0; i < n; i++ {
		d := (f64(pa[i]) - f64(pb[i])) / 255.0
		l1_sum += math.abs(d)
		sq_sum += d * d
	}
	l1 := l1_sum / f64(n)
	rmse := math.sqrt(sq_sum / f64(n))
	if l1 < min_l1 {
		return DiffReport{
			ok: false
			width: ia.width
			height: ia.height
			l1_norm: l1
			rmse_norm: rmse
			min_l1: min_l1
			reason: 'prompt-insensitive/identical output: l1_norm=${l1:.6f} < ${min_l1:.6f}'
		}
	}
	return DiffReport{
		ok: true
		width: ia.width
		height: ia.height
		l1_norm: l1
		rmse_norm: rmse
		min_l1: min_l1
		reason: 'distinct outputs'
	}
}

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

fn validate_min_l1_str(s string) !f64 {
	if s.trim_space() == '' {
		return error('empty --min-l1 value')
	}
	low := s.trim_space().to_lower()
	if low.contains('nan') || low.contains('inf') {
		return error('non-finite --min-l1 value: ${s}')
	}
	val := s.f64()
	if math.is_nan(val) || math.is_inf(val, 0) || val <= 0.0 || val > 1.0 {
		return error('--min-l1 out of (0, 1]: ${s}')
	}
	return val
}

fn parse_diff_stdin(buf []u8) ([]u8, []u8, string) {
	ba, next_off := read_len_prefixed_blob(buf, 0) or {
		return []u8{}, []u8{}, 'stdin blob A error: ${err}'
	}
	bb, end_off := read_len_prefixed_blob(buf, next_off) or {
		return []u8{}, []u8{}, 'stdin blob B error: ${err}'
	}
	if end_off != buf.len {
		return []u8{}, []u8{}, 'unexpected trailing stdin bytes: ${buf.len - end_off} bytes after blob B'
	}
	return ba, bb, ''
}

fn read_len_prefixed_blob(data []u8, offset int) !([]u8, int) {
	if offset + 4 > data.len {
		return error('truncated 4-byte length prefix at offset ${offset}')
	}
	sz := int(binary.big_endian_u32(data[offset..offset + 4]))
	if sz <= 0 || offset + 4 + sz > data.len {
		return error('invalid blob length ${sz} at offset ${offset} (total=${data.len})')
	}
	return data[offset + 4..offset + 4 + sz], offset + 4 + sz
}

fn main() {
	mut expect_w := 0
	mut expect_h := 0
	mut min_l1 := default_min_l1
	mut diff_mode := false
	mut diff_stdin := false
	mut diff_a := ''
	mut diff_b := ''

	mut i := 1
	for i < os.args.len {
		arg := os.args[i]
		match arg {
			'--self-test' {
				exit(run_self_test())
			}
			'--emit-fixture' {
				if i + 1 >= os.args.len {
					eprintln('ERROR: --emit-fixture requires a fixture kind')
					exit(2)
				}
				png := make_fixture(os.args[i + 1]) or {
					eprintln('ERROR: ${err}')
					exit(2)
				}
				mut out := os.stdout()
				out.write(png) or {
					eprintln('ERROR: stdout write failed: ${err}')
					exit(1)
				}
				exit(0)
			}
			'--expect-width' {
				if i + 1 >= os.args.len {
					eprintln('ERROR: --expect-width requires an integer')
					exit(2)
				}
				expect_w = os.args[i + 1].int()
				i += 2
			}
			'--expect-height' {
				if i + 1 >= os.args.len {
					eprintln('ERROR: --expect-height requires an integer')
					exit(2)
				}
				expect_h = os.args[i + 1].int()
				i += 2
			}
			'--min-l1' {
				if i + 1 >= os.args.len {
					eprintln('ERROR: --min-l1 requires a float')
					exit(2)
				}
				min_l1 = validate_min_l1_str(os.args[i + 1]) or {
					eprintln('ERROR: ${err}')
					exit(2)
				}
				i += 2
			}
			'--diff' {
				if i + 2 >= os.args.len {
					eprintln('ERROR: --diff requires <png_a> <png_b>')
					exit(2)
				}
				diff_mode = true
				diff_a = os.args[i + 1]
				diff_b = os.args[i + 2]
				i += 3
			}
			'--diff-stdin' {
				diff_stdin = true
				i++
			}
			else {
				eprintln('Usage: image_coherence_check [--self-test | --emit-fixture <kind> | --expect-width W --expect-height H | --diff <a> <b> [--min-l1 F] | --diff-stdin [--min-l1 F]] < img.png')
				exit(2)
			}
		}
	}

	if diff_mode {
		ba := os.read_bytes(diff_a) or {
			rep := DiffReport{ ok: false, min_l1: min_l1, reason: 'failed to read ${diff_a}: ${err}' }
			println(rep.to_json())
			exit(1)
		}
		bb := os.read_bytes(diff_b) or {
			rep := DiffReport{ ok: false, min_l1: min_l1, reason: 'failed to read ${diff_b}: ${err}' }
			println(rep.to_json())
			exit(1)
		}
		rep := diff_png_bytes(ba, bb, min_l1)
		println(rep.to_json())
		exit(if rep.ok { 0 } else { 1 })
	}

	if diff_stdin {
		buf := os.get_raw_stdin()
		ba, bb, parse_err := parse_diff_stdin(buf)
		if parse_err != '' {
			rep := DiffReport{ ok: false, min_l1: min_l1, reason: parse_err }
			println(rep.to_json())
			exit(1)
		}
		rep := diff_png_bytes(ba, bb, min_l1)
		println(rep.to_json())
		exit(if rep.ok { 0 } else { 1 })
	}

	if (expect_w > 0) != (expect_h > 0) {
		eprintln('ERROR: --expect-width and --expect-height must be specified together')
		exit(2)
	}
	rep := analyze_png_with_dims(os.get_raw_stdin(), expect_w, expect_h)
	println(rep.to_json())
	exit(if rep.ok { 0 } else { 1 })
}
