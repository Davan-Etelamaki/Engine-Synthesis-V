// Multi-scale randomized patch-correspondence inpainting with Gaussian EM patch voting
// and boundary color adaptation for deterministic content-aware fill and pre-inpaint init.
module ops

import cuda
import math
import diffusion.core
import diffusion.imaging

struct PatchMatchRng {
mut:
	state u32
}

fn new_pm_rng(seed u32) PatchMatchRng {
	s := if seed == 0 { u32(0x9e3779b9) } else { seed }
	return PatchMatchRng{
		state: s
	}
}

fn (mut r PatchMatchRng) next_f64() f64 {
	mut x := r.state
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	r.state = x
	return f64(x) / 4294967296.0
}

fn (mut r PatchMatchRng) next_int(limit int) int {
	if limit <= 1 {
		return 0
	}
	v := int(r.next_f64() * f64(limit))
	return if v >= limit { limit - 1 } else if v < 0 { 0 } else { v }
}

// window_sum_u8 computes the per-pixel count of non-zero pixels in the (2r+1)^2 window
// (clamped to image bounds) in O(W*H) time via a 2D integral image.
fn window_sum_u8(a []u8, w int, h int, r int) []int {
	w1 := w + 1
	mut sat := []int{len: w1 * (h + 1)}
	for y := 0; y < h; y++ {
		mut row_acc := 0
		row_off := y * w
		sat_cur := (y + 1) * w1
		sat_prev := y * w1
		for x := 0; x < w; x++ {
			if a[row_off + x] != 0 {
				row_acc++
			}
			sat[sat_cur + x + 1] = sat[sat_prev + x + 1] + row_acc
		}
	}
	mut out := []int{len: w * h}
	for y := 0; y < h; y++ {
		y0 := if y - r > 0 { y - r } else { 0 }
		y1 := if y + r + 1 < h { y + r + 1 } else { h }
		y0w := y0 * w1
		y1w := y1 * w1
		out_row := y * w
		for x := 0; x < w; x++ {
			x0 := if x - r > 0 { x - r } else { 0 }
			x1 := if x + r + 1 < w { x + r + 1 } else { w }
			out[out_row + x] = sat[y1w + x1] - sat[y0w + x1] - sat[y1w + x0] + sat[y0w + x0]
		}
	}
	return out
}

fn dilate_bin_u8(a []u8, w int, h int, r int) []u8 {
	ws := window_sum_u8(a, w, h, r)
	mut out := []u8{len: w * h}
	for i := 0; i < w * h; i++ {
		if ws[i] > 0 {
			out[i] = 1
		}
	}
	return out
}

struct PmRect {
	x int
	y int
	w int
	h int
}

struct PmLevel {
	w int
	h int
mut:
	img  []f32
	hole []u8
}

struct PmField {
	tgt     []int
	t_index []int
	ok      []u8
	list    []int
mut:
	nnf  []int
	dist []f32
}

fn pm_hole_box(hole []u8, w int, h int) ?PmRect {
	mut x0 := w
	mut y0 := h
	mut x1 := -1
	mut y1 := -1
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			if hole[row + x] != 0 {
				if x < x0 {
					x0 = x
				}
				if x > x1 {
					x1 = x
				}
				if y < y0 {
					y0 = y
				}
				if y > y1 {
					y1 = y
				}
			}
		}
	}
	if x1 < 0 {
		return none
	}
	return PmRect{
		x: x0
		y: y0
		w: x1 - x0 + 1
		h: y1 - y0 + 1
	}
}

// Conservative coarse downsampling: any hole pixel marks the coarse 2x2 cell as hole.
fn pm_down_level(l &PmLevel) PmLevel {
	w := (l.w + 1) >> 1
	h := (l.h + 1) >> 1
	mut img := []f32{len: w * h * 4}
	mut hole := []u8{len: w * h}
	mut cnt := []f32{len: w * h}
	for y := 0; y < l.h; y++ {
		cy := y >> 1
		for x := 0; x < l.w; x++ {
			p := y * l.w + x
			q := cy * w + (x >> 1)
			if l.hole[p] != 0 {
				hole[q] = 1
				continue
			}
			cnt[q] += f32(1.0)
			po := p * 4
			qo := q * 4
			img[qo] += l.img[po]
			img[qo + 1] += l.img[po + 1]
			img[qo + 2] += l.img[po + 2]
			img[qo + 3] += l.img[po + 3]
		}
	}
	for q := 0; q < w * h; q++ {
		if cnt[q] > f32(0.0) {
			inv := f32(1.0) / cnt[q]
			qo := q * 4
			img[qo] *= inv
			img[qo + 1] *= inv
			img[qo + 2] *= inv
			img[qo + 3] *= inv
		}
	}
	return PmLevel{
		w:    w
		h:    h
		img:  img
		hole: hole
	}
}

// Finds valid source centers whose entire (2r+1)^2 patch lies inside the image and outside the hole.
fn pm_source_centres(l &PmLevel, r int) ([]u8, []int) {
	bad := window_sum_u8(l.hole, l.w, l.h, r)
	mut ok := []u8{len: l.w * l.h}
	mut n := 0
	for y := r; y < l.h - r; y++ {
		row := y * l.w
		for x := r; x < l.w - r; x++ {
			if bad[row + x] == 0 {
				ok[row + x] = 1
				n++
			}
		}
	}
	mut list := []int{len: n}
	mut k := 0
	for p := 0; p < l.w * l.h; p++ {
		if ok[p] != 0 {
			list[k] = p
			k++
		}
	}
	return ok, list
}

// Early-exit sum of squared RGBA differences between target patch c and source patch s.
fn pm_patch_dist(img []f32, w int, h int, r int, c int, s int, best f32) f32 {
	cx := c % w
	cy := c / w
	sx := s % w
	sy := s / w
	x0 := if -r > -cx { -r } else { -cx }
	x1 := if r < w - 1 - cx { r } else { w - 1 - cx }
	y0 := if -r > -cy { -r } else { -cy }
	y1 := if r < h - 1 - cy { r } else { h - 1 - cy }
	mut d := f32(0.0)
	for dy := y0; dy <= y1; dy++ {
		mut pi := ((cy + dy) * w + cx + x0) * 4
		mut qi := ((sy + dy) * w + sx + x0) * 4
		for dx := x0; dx <= x1; dx++ {
			a := img[pi] - img[qi]
			b := img[pi + 1] - img[qi + 1]
			e := img[pi + 2] - img[qi + 2]
			f := img[pi + 3] - img[qi + 3]
			d += a * a + b * b + e * e + f * f
			pi += 4
			qi += 4
		}
		if d >= best {
			return d
		}
	}
	return d
}

// Coarsest-level initialization: inward 4-neighbor peeling.
fn pm_onion_fill(mut l PmLevel) {
	n := l.w * l.h
	mut known := []u8{len: n}
	for p := 0; p < n; p++ {
		known[p] = if l.hole[p] == 0 { u8(1) } else { u8(0) }
	}
	mut next := []int{cap: n}
	for {
		next.clear()
		for p := 0; p < n; p++ {
			if known[p] != 0 {
				continue
			}
			x := p % l.w
			y := p / l.w
			mut acc0 := f32(0.0)
			mut acc1 := f32(0.0)
			mut acc2 := f32(0.0)
			mut acc3 := f32(0.0)
			mut cnt := 0
			nbs := [
				if x > 0 { p - 1 } else { -1 },
				if x + 1 < l.w { p + 1 } else { -1 },
				if y > 0 { p - l.w } else { -1 },
				if y + 1 < l.h { p + l.w } else { -1 },
			]
			for q in nbs {
				if q < 0 || known[q] == 0 {
					continue
				}
				qo := q * 4
				acc0 += l.img[qo]
				acc1 += l.img[qo + 1]
				acc2 += l.img[qo + 2]
				acc3 += l.img[qo + 3]
				cnt++
			}
			if cnt > 0 {
				inv := f32(1.0) / f32(cnt)
				po := p * 4
				l.img[po] = acc0 * inv
				l.img[po + 1] = acc1 * inv
				l.img[po + 2] = acc2 * inv
				l.img[po + 3] = acc3 * inv
				next << p
			}
		}
		if next.len == 0 {
			break
		}
		for p in next {
			known[p] = 1
		}
	}
}

fn pm_make_field(l &PmLevel, r int) PmField {
	n_px := l.w * l.h
	band := dilate_bin_u8(l.hole, l.w, l.h, r)
	mut t_index := []int{len: n_px, init: -1}
	mut n := 0
	for p := 0; p < n_px; p++ {
		if band[p] != 0 {
			t_index[p] = n
			n++
		}
	}
	mut tgt := []int{len: n}
	for p := 0; p < n_px; p++ {
		if band[p] != 0 {
			tgt[t_index[p]] = p
		}
	}
	ok, list := pm_source_centres(l, r)
	return PmField{
		tgt:     tgt
		t_index: t_index
		nnf:     []int{len: n}
		dist:    []f32{len: n}
		ok:      ok
		list:    list
	}
}

// Alternating forward/backward neighbor propagation + exponentially shrinking random search.
fn pm_pass(l &PmLevel, mut f PmField, r int, forward bool, mut rng PatchMatchRng) {
	w := l.w
	h := l.h
	n := f.tgt.len
	st := if forward { 1 } else { -1 }
	max_dim := if w > h { w } else { h }
	mut k := if forward { 0 } else { n - 1 }
	for k >= 0 && k < n {
		c := f.tgt[k]
		cx := c % w
		cy := c / w
		mut best := f.dist[k]
		mut bs := f.nnf[k]
		if cx - st >= 0 && cx - st < w {
			tx := f.t_index[c - st]
			if tx >= 0 {
				s := f.nnf[tx] + st
				sx := (f.nnf[tx] % w) + st
				if sx >= 0 && sx < w && s >= 0 && s < w * h && f.ok[s] != 0 {
					d := pm_patch_dist(l.img, w, h, r, c, s, best)
					if d < best {
						best = d
						bs = s
					}
				}
			}
		}
		if cy - st >= 0 && cy - st < h {
			ty := f.t_index[c - st * w]
			if ty >= 0 {
				s := f.nnf[ty] + st * w
				if s >= 0 && s < w * h && f.ok[s] != 0 {
					d := pm_patch_dist(l.img, w, h, r, c, s, best)
					if d < best {
						best = d
						bs = s
					}
				}
			}
		}
		mut rad := max_dim
		for rad >= 1 {
			bx := bs % w
			by := bs / w
			dx := int(math.round((rng.next_f64() * 2.0 - 1.0) * f64(rad)))
			dy := int(math.round((rng.next_f64() * 2.0 - 1.0) * f64(rad)))
			sx := imaging.mask_clamp_int(bx + dx, 0, w - 1)
			sy := imaging.mask_clamp_int(by + dy, 0, h - 1)
			s := sy * w + sx
			if s != bs && f.ok[s] != 0 {
				d := pm_patch_dist(l.img, w, h, r, c, s, best)
				if d < best {
					best = d
					bs = s
				}
			}
			rad >>= 1
		}
		f.nnf[k] = bs
		f.dist[k] = best
		k += st
	}
}

// GPU-accelerated gather-based patch voting via cuda.patchmatch_vote_f32 with defer cleanup.
fn pm_vote_gpu(mut l PmLevel, f &PmField, r int, uniform bool, s2 f64) bool {
	$if cuda ? {
		if !has_cuda_gpu() || r > 16 {
			return false
		}
		n := l.w * l.h
		// GPU kernel votes 3-channel RGB only; fall back to 4-channel CPU vote if any pixel is non-opaque.
		for p := 0; p < n; p++ {
			if math.abs(f64(l.img[p * 4 + 3]) - 255.0) > 1e-3 {
				return false
			}
		}
		mut src_rgb := []f32{len: n * 3}
		for p := 0; p < n; p++ {
			src_rgb[p * 3] = l.img[p * 4]
			src_rgb[p * 3 + 1] = l.img[p * 4 + 1]
			src_rgb[p * 3 + 2] = l.img[p * 4 + 2]
		}
		mut nnf_xy := []i32{len: n * 2, init: i32(-1_000_000)}
		mut nnf_dist := []f32{len: n}
		for k := 0; k < f.tgt.len; k++ {
			c := f.tgt[k]
			s := f.nnf[k]
			nnf_xy[c * 2] = i32(s % l.w)
			nnf_xy[c * 2 + 1] = i32(s / l.w)
			nnf_dist[c] = f.dist[k]
		}
		rgb_bytes := u64(n) * 3 * 4
		nnf_bytes := u64(n) * 2 * 4
		dist_bytes := u64(n) * 4
		mask_bytes := u64(n)
		stream := ops_create_stream() or {
			eprintln('[diffusion] patchmatch stream create failed: ${err}')
			return false
		}
		mut d_ptrs := []voidptr{cap: 5}
		defer { ops_cleanup_gpu(stream, d_ptrs) }
		d_src := ops_upload_tracked(src_rgb.data, rgb_bytes, stream, mut d_ptrs) or {
			eprintln('[diffusion] patchmatch upload d_src (${rgb_bytes}) failed: ${err}')
			return false
		}
		d_nnf := ops_upload_tracked(nnf_xy.data, nnf_bytes, stream, mut d_ptrs) or {
			eprintln('[diffusion] patchmatch upload d_nnf (${nnf_bytes}) failed: ${err}')
			return false
		}
		d_dist := ops_upload_tracked(nnf_dist.data, dist_bytes, stream, mut d_ptrs) or {
			eprintln('[diffusion] patchmatch upload d_dist (${dist_bytes}) failed: ${err}')
			return false
		}
		d_mask := ops_upload_tracked(l.hole.data, mask_bytes, stream, mut d_ptrs) or {
			eprintln('[diffusion] patchmatch upload d_mask (${mask_bytes}) failed: ${err}')
			return false
		}
		d_dst := ops_alloc_tracked(rgb_bytes, mut d_ptrs) or {
			eprintln('[diffusion] patchmatch malloc d_dst (${rgb_bytes}) failed: ${err}')
			return false
		}
		weight_sigma := if uniform { f32(0.0) } else { f32(math.sqrt(math.max(1.0, s2))) }
		rc := unsafe {
			cuda.patchmatch_vote_f32(&f32(d_src), &i32(d_nnf), &f32(d_dist), &u8(d_mask),
				&f32(d_dst), l.w, l.h, r, weight_sigma, stream)
		}
		if rc != 0 {
			return false
		}
		mut dst_rgb := []f32{len: n * 3}
		if cuda.memcpy_async(dst_rgb.data, d_dst, rgb_bytes, cuda.cuda_memcpy_device_to_host, stream) != 0 {
			return false
		}
		if cuda.stream_synchronize(stream) != 0 {
			return false
		}
		for p := 0; p < n; p++ {
			if l.hole[p] != 0 {
				l.img[p * 4] = dst_rgb[p * 3]
				l.img[p * 4 + 1] = dst_rgb[p * 3 + 1]
				l.img[p * 4 + 2] = dst_rgb[p * 3 + 2]
				l.img[p * 4 + 3] = f32(255.0)
			}
		}
		return true
	}
	return false
}

// Gaussian EM voting using 75th-percentile NNF distance variance for outlier robustness.
fn pm_vote(mut l PmLevel, f &PmField, r int, uniform bool, box PmRect) {
	w := l.w
	mut s2 := f64(1.0)
	if !uniform && f.dist.len > 0 {
		mut sorted := f.dist.clone()
		sorted.sort()
		q75 := int(f64(sorted.len) * 0.75)
		idx := if q75 >= sorted.len { sorted.len - 1 } else { q75 }
		s2 = math.max(1.0, f64(sorted[idx]))
	}
	if l.w * l.h >= 4096 && pm_vote_gpu(mut l, f, r, uniform, s2) {
		return
	}
	mut acc := []f32{len: box.w * box.h * 5}
	inv_2s2 := 1.0 / (2.0 * s2)
	for k := 0; k < f.tgt.len; k++ {
		c := f.tgt[k]
		s := f.nnf[k]
		cx := c % w
		cy := c / w
		wt := if uniform {
			f32(1.0)
		} else {
			f32(math.max(1e-6, math.exp(-f64(f.dist[k]) * inv_2s2)))
		}
		for dy := -r; dy <= r; dy++ {
			y := cy + dy
			if y < box.y || y >= box.y + box.h {
				continue
			}
			for dx := -r; dx <= r; dx++ {
				x := cx + dx
				if x < box.x || x >= box.x + box.w || l.hole[y * w + x] == 0 {
					continue
				}
				a := ((y - box.y) * box.w + (x - box.x)) * 5
				q := (s + dy * w + dx) * 4
				acc[a] += wt * l.img[q]
				acc[a + 1] += wt * l.img[q + 1]
				acc[a + 2] += wt * l.img[q + 2]
				acc[a + 3] += wt * l.img[q + 3]
				acc[a + 4] += wt
			}
		}
	}
	for y := box.y; y < box.y + box.h; y++ {
		for x := box.x; x < box.x + box.w; x++ {
			p := y * w + x
			a := ((y - box.y) * box.w + (x - box.x)) * 5
			if l.hole[p] != 0 && acc[a + 4] > f32(0.0) {
				inv := f32(1.0) / acc[a + 4]
				po := p * 4
				l.img[po] = acc[a] * inv
				l.img[po + 1] = acc[a + 1] * inv
				l.img[po + 2] = acc[a + 2] * inv
				l.img[po + 3] = acc[a + 3] * inv
			}
		}
	}
}

// Shifts filled hole pixels by the mean RGB delta between known boundary pixels and their matches.
fn pm_adapt_color(mut l PmLevel, f &PmField) {
	mut diff := [3]f64{}
	mut n := 0
	for k := 0; k < f.tgt.len; k++ {
		c := f.tgt[k]
		s := f.nnf[k]
		if l.hole[c] != 0 {
			continue
		}
		co := c * 4
		so := s * 4
		diff[0] += f64(l.img[co] - l.img[so])
		diff[1] += f64(l.img[co + 1] - l.img[so + 1])
		diff[2] += f64(l.img[co + 2] - l.img[so + 2])
		n++
	}
	if n == 0 {
		return
	}
	dr := f32(diff[0] / f64(n))
	dg := f32(diff[1] / f64(n))
	db := f32(diff[2] / f64(n))
	for p := 0; p < l.w * l.h; p++ {
		if l.hole[p] != 0 {
			po := p * 4
			l.img[po] += dr
			l.img[po + 1] += dg
			l.img[po + 2] += db
		}
	}
}

// content_aware_fill_rgba fills pixels where alpha > 0 via multi-scale randomized patch
// correspondence with Gaussian EM voting and optional boundary color adaptation.
pub fn content_aware_fill_rgba(rgba []u8, alpha []u8, w int, h int, patch_size int, color_adapt bool) ![]u8 {
	if w <= 0 || h <= 0 {
		return error('content_aware_fill_rgba: invalid dimensions ${w}x${h}')
	}
	if rgba.len != w * h * 4 {
		return error('content_aware_fill_rgba: rgba length ${rgba.len} != ${w * h * 4}')
	}
	if alpha.len != w * h {
		return error('content_aware_fill_rgba: alpha length ${alpha.len} != ${w * h}')
	}
	hb := pm_hole_box(alpha, w, h) or { return rgba.clone() }
	mut ps := patch_size
	if ps < 3 {
		ps = 3
	}
	if ps > 15 {
		ps = 15
	}
	if ps % 2 == 0 {
		ps++
	}
	r := ps >> 1
	mut rng := new_pm_rng(0x9e3779b9)

	// Working crop: 3x hole context band padded by patch radius.
	pad := r * 2 + 2
	x0 := imaging.mask_clamp_int(if hb.x - hb.w < hb.x - pad { hb.x - hb.w } else { hb.x - pad }, 0, w)
	y0 := imaging.mask_clamp_int(if hb.y - hb.h < hb.y - pad { hb.y - hb.h } else { hb.y - pad }, 0, h)
	x1 := imaging.mask_clamp_int(if hb.x + 2 * hb.w > hb.x + hb.w + pad {
		hb.x + 2 * hb.w
	} else {
		hb.x + hb.w + pad
	}, 0, w)
	y1 := imaging.mask_clamp_int(if hb.y + 2 * hb.h > hb.y + hb.h + pad {
		hb.y + 2 * hb.h
	} else {
		hb.y + hb.h + pad
	}, 0, h)
	cw := x1 - x0
	ch := y1 - y0
	mut l0 := PmLevel{
		w:    cw
		h:    ch
		img:  []f32{len: cw * ch * 4}
		hole: []u8{len: cw * ch}
	}
	for y := 0; y < ch; y++ {
		for x := 0; x < cw; x++ {
			p := y * cw + x
			gp := (y + y0) * w + (x + x0)
			gi := gp * 4
			po := p * 4
			l0.img[po] = f32(rgba[gi])
			l0.img[po + 1] = f32(rgba[gi + 1])
			l0.img[po + 2] = f32(rgba[gi + 2])
			l0.img[po + 3] = f32(rgba[gi + 3])
			l0.hole[p] = if alpha[gp] > 0 { u8(1) } else { u8(0) }
		}
	}

	mut levels := [l0]
	for {
		cur := levels[levels.len - 1]
		b := pm_hole_box(cur.hole, cur.w, cur.h) or { break }
		max_b := if b.w > b.h { b.w } else { b.h }
		min_d := if cur.w < cur.h { cur.w } else { cur.h }
		if max_b <= 4 * r || min_d < 8 * r {
			break
		}
		nxt := pm_down_level(&cur)
		_, nxt_list := pm_source_centres(&nxt, r)
		if nxt_list.len < 64 {
			break
		}
		levels << nxt
	}

	mut fields := []PmField{cap: levels.len}
	for lv in levels {
		fields << pm_make_field(&lv, r)
	}
	if fields[0].list.len == 0 {
		// Fall back to whole image if 3x crop lacked enough hole-free source patches.
		if x0 > 0 || y0 > 0 || x1 < w || y1 < h {
			mut full_l0 := PmLevel{
				w:    w
				h:    h
				img:  []f32{len: w * h * 4}
				hole: []u8{len: w * h}
			}
			for p := 0; p < w * h; p++ {
				po := p * 4
				full_l0.img[po] = f32(rgba[po])
				full_l0.img[po + 1] = f32(rgba[po + 1])
				full_l0.img[po + 2] = f32(rgba[po + 2])
				full_l0.img[po + 3] = f32(rgba[po + 3])
				full_l0.hole[p] = if alpha[p] > 0 { u8(1) } else { u8(0) }
			}
			full_f0 := pm_make_field(&full_l0, r)
			if full_f0.list.len == 0 {
				return error('content_aware_fill_rgba: not enough unmasked pixels to sample from')
			}
			return pm_run_pyramid_and_blend(rgba, alpha, w, 0, 0, [full_l0], [full_f0], r,
				color_adapt, mut rng)
		}
		return error('content_aware_fill_rgba: not enough unmasked pixels to sample from')
	}
	return pm_run_pyramid_and_blend(rgba, alpha, w, x0, y0, levels, fields, r, color_adapt, mut
		rng)
}

fn pm_run_pyramid_and_blend(rgba []u8, alpha []u8, w int, x0 int, y0 int, levels_in []PmLevel, fields_in []PmField, r int, color_adapt bool, mut rng PatchMatchRng) []u8 {
	mut levels := levels_in.clone()
	mut fields := fields_in.clone()
	for li := levels.len - 1; li >= 0; li-- {
		mut lv := levels[li]
		mut fl := fields[li]
		box := pm_hole_box(lv.hole, lv.w, lv.h) or { continue }
		if li == levels.len - 1 {
			pm_onion_fill(mut lv)
			for k := 0; k < fl.tgt.len; k++ {
				fl.nnf[k] = fl.list[rng.next_int(fl.list.len)]
			}
		} else {
			cl := levels[li + 1]
			cf := fields[li + 1]
			for k := 0; k < fl.tgt.len; k++ {
				p := fl.tgt[k]
				x := p % lv.w
				y := p / lv.w
				cy := if (y >> 1) < cl.h { y >> 1 } else { cl.h - 1 }
				cx := if (x >> 1) < cl.w { x >> 1 } else { cl.w - 1 }
				ct := cf.t_index[cy * cl.w + cx]
				mut s := -1
				if ct >= 0 {
					cs := cf.nnf[ct]
					sx := imaging.mask_clamp_int((cs % cl.w) * 2 + (x & 1), 0, lv.w - 1)
					sy := imaging.mask_clamp_int((cs / cl.w) * 2 + (y & 1), 0, lv.h - 1)
					if fl.ok[sy * lv.w + sx] != 0 {
						s = sy * lv.w + sx
					}
				}
				fl.nnf[k] = if s >= 0 { s } else { fl.list[rng.next_int(fl.list.len)] }
			}
			pm_vote(mut lv, &fl, r, true, box)
		}
		iters := if li == 0 {
			2
		} else if 3 + li < 8 {
			3 + li
		} else {
			8
		}
		for it := 0; it < iters; it++ {
			for k := 0; k < fl.tgt.len; k++ {
				fl.dist[k] = pm_patch_dist(lv.img, lv.w, lv.h, r, fl.tgt[k], fl.nnf[k], f32(1e30))
			}
			pm_pass(&lv, mut fl, r, it % 2 == 0, mut rng)
			if li > 0 {
				pm_pass(&lv, mut fl, r, it % 2 != 0, mut rng)
			}
			pm_vote(mut lv, &fl, r, false, box)
		}
		levels[li] = lv
		fields[li] = fl
	}
	mut finest := levels[0]
	finest_field := fields[0]
	if color_adapt {
		pm_adapt_color(mut finest, &finest_field)
	}
	mut out := rgba.clone()
	for y := 0; y < finest.h; y++ {
		for x := 0; x < finest.w; x++ {
			p := y * finest.w + x
			if finest.hole[p] == 0 {
				continue
			}
			gp := (y + y0) * w + (x + x0)
			t := f32(alpha[gp]) / f32(255.0)
			inv_t := f32(1.0) - t
			gi := gp * 4
			po := p * 4
			for c := 0; c < 4; c++ {
				out[gi + c] = imaging.mask_clamp_u8_f32(f32(rgba[gi + c]) * inv_t + finest.img[po + c] * t)
			}
		}
	}
	return out
}

// content_aware_preinpaint_decoded runs multi-scale patch correspondence fill on RGB/RGBA
// DecodedPixels for coherent pre-inpaint pixel initialization before VAE encoding.
fn content_aware_preinpaint_decoded(init_img &core.DecodedPixels, gray_mask []u8) ![]u8 {
	w := init_img.width
	h := init_img.height
	ch := init_img.channels
	n := w * h
	mut rgba := []u8{len: n * 4}
	if ch == 4 {
		unsafe {
			vmemcpy(rgba.data, init_img.pixels.data, n * 4)
		}
	} else {
		for i := 0; i < n; i++ {
			so := i * 3
			do := i * 4
			rgba[do] = init_img.pixels[so]
			rgba[do + 1] = init_img.pixels[so + 1]
			rgba[do + 2] = init_img.pixels[so + 2]
			rgba[do + 3] = 255
		}
	}
	filled_rgba := content_aware_fill_rgba(rgba, gray_mask, w, h, 7, true)!
	if ch == 4 {
		return filled_rgba
	}
	mut out_rgb := []u8{len: n * 3}
	for i := 0; i < n; i++ {
		so := i * 4
		do := i * 3
		out_rgb[do] = filled_rgba[so]
		out_rgb[do + 1] = filled_rgba[so + 1]
		out_rgb[do + 2] = filled_rgba[so + 2]
	}
	return out_rgb
}

// apply_inpaint_fill initializes the masked region of init_img according to mode
// before encoding latents for denoising (original leaves pixels untouched).
pub fn apply_inpaint_fill(init_img &core.DecodedPixels, mask &core.DecodedPixels, mode core.InpaintFillMode, seed i64) !core.DecodedPixels {
	imaging.mask_validate_decoded(init_img, 'init_img')!
	imaging.mask_validate_decoded(mask, 'inpaint mask')!
	if init_img.width != mask.width || init_img.height != mask.height {
		return error('apply_inpaint_fill: mask dims ${mask.width}x${mask.height} != init_img dims ${init_img.width}x${init_img.height}')
	}
	if mode == .original || mode == .latent_noise {
		_ = seed
		return core.DecodedPixels{
			pixels:   init_img.pixels.clone()
			width:    init_img.width
			height:   init_img.height
			channels: init_img.channels
			mime:     init_img.mime
		}
	}
	_ = seed
	w := init_img.width
	h := init_img.height
	ch := init_img.channels
	gray := imaging.mask_extract_gray(mask)
	mut out := init_img.pixels.clone()
	rgb_ch := 3
	if pm_out := content_aware_preinpaint_decoded(init_img, gray) {
		return core.DecodedPixels{
			pixels:   pm_out
			width:    w
			height:   h
			channels: ch
			mime:     init_img.mime
		}
	}
	min_dim := if w < h { w } else { h }
	blur_r := imaging.mask_clamp_int(min_dim / 16, 4, 32)
	blurred := imaging.mask_box_blur_3pass_rgb(init_img.pixels, w, h, ch, blur_r)
	for i := 0; i < w * h; i++ {
		alpha := f32(gray[i]) / f32(255.0)
		if alpha <= 0.0 {
			continue
		}
		inv_a := f32(1.0) - alpha
		base := i * ch
		for c := 0; c < rgb_ch; c++ {
			out[base + c] = imaging.mask_clamp_u8_f32(f32(init_img.pixels[base + c]) * inv_a + f32(blurred[base + c]) * alpha)
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: ch
		mime:     init_img.mime
	}
}

pub fn engine_prepare_mask_and_fill(init_px &core.DecodedPixels, raw_mask &core.DecodedPixels, req &core.ImageEditRequest, stride int, base_seed i64) !(core.DecodedPixels, core.DecodedPixels, imaging.ContextStitchRecord, core.InpaintCropBox, bool) {
	if imaging.uses_context_inpaint_setup(req) {
		return imaging.engine_apply_context_inpaint_setup(init_px, raw_mask, req, stride)
	}
	mut pm := imaging.process_inpaint_mask(raw_mask, req.mask_expand, req.mask_feather, req.invert_mask)!
	if pm.width != init_px.width || pm.height != init_px.height {
		pm = imaging.mask_resize_with_mode(&pm, init_px.width, init_px.height, req.resize_mode)
	}
	filled := apply_inpaint_fill(init_px, &pm, req.inpaint_fill, base_seed)!
	return filled, pm, imaging.ContextStitchRecord{}, core.InpaintCropBox{}, false
}
