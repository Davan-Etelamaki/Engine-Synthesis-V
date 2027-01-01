// Dual-tree max-flow/min-cut GrabCut segmentation with diagonal CIE-Lab GMM
// and window-sum-skipping Joint-Bilateral Mask Upsampling (JBU).
module ops

import cuda
import math
import diffusion.core
import diffusion.imaging

const gc_terminal = -2
const gc_orphan = -3
const gc_none = -1

struct GraphCutSolver {
	n int
mut:
	m     int
	flow  f64
	first []int
	head  []int
	next  []int
	cap   []f64
	tr    []f64
	tree  []u8 // 0 free, 1 source tree, 2 sink tree
}

fn new_graph_cut_solver(n int, max_edges int) GraphCutSolver {
	return GraphCutSolver{
		n:     n
		first: []int{len: n, init: -1}
		head:  []int{len: max_edges * 2}
		next:  []int{len: max_edges * 2}
		cap:   []f64{len: max_edges * 2}
		tr:    []f64{len: n}
		tree:  []u8{len: n}
	}
}

fn (mut g GraphCutSolver) add_edge(i int, j int, c f64, rev f64) {
	e := g.m * 2
	g.m++
	g.head[e] = j
	g.cap[e] = c
	g.next[e] = g.first[i]
	g.first[i] = e
	g.head[e + 1] = i
	g.cap[e + 1] = rev
	g.next[e + 1] = g.first[j]
	g.first[j] = e + 1
}

fn (mut g GraphCutSolver) add_t_weights(i int, cs_in f64, ct_in f64) {
	mut cs := cs_in
	mut ct := ct_in
	d := g.tr[i]
	if d > 0.0 {
		cs += d
	} else {
		ct -= d
	}
	g.flow += if cs < ct { cs } else { ct }
	g.tr[i] = cs - ct
}

fn (g &GraphCutSolver) in_source(i int) bool {
	return g.tree[i] == 1
}

// Dual-tree augmenting-path max-flow with timestamp-memoized orphan adoption.
fn (mut g GraphCutSolver) maxflow() f64 {
	n := g.n
	mut parent := []int{len: n, init: gc_none}
	mut ts := []int{len: n}
	mut dist := []int{len: n}
	mut queue := []int{len: n + 1}
	mut in_q := []u8{len: n}
	mut qh := 0
	mut qt := 0
	mut cur_time := 1

	for i := 0; i < n; i++ {
		if g.tr[i] > 0.0 {
			g.tree[i] = 1
			parent[i] = gc_terminal
			in_q[i] = 1
			queue[qt] = i
			qt = (qt + 1) % (n + 1)
		} else if g.tr[i] < 0.0 {
			g.tree[i] = 2
			parent[i] = gc_terminal
			in_q[i] = 1
			queue[qt] = i
			qt = (qt + 1) % (n + 1)
		}
	}

	mut orphans := []int{cap: 256}
	mut cur_node := -1

	for {
		mut i := cur_node
		cur_node = -1
		if i < 0 || g.tree[i] == 0 {
			if qh == qt {
				break
			}
			i = queue[qh]
			qh = (qh + 1) % (n + 1)
			in_q[i] = 0
			if g.tree[i] == 0 {
				continue
			}
		}
		// Grow tree from i until it meets the opposite tree.
		mut mid := -1
		if g.tree[i] == 1 {
			mut a := g.first[i]
			for a >= 0 {
				if g.cap[a] > 0.0 {
					j := g.head[a]
					if g.tree[j] == 0 {
						g.tree[j] = 1
						parent[j] = a ^ 1
						if in_q[j] == 0 {
							in_q[j] = 1
							queue[qt] = j
							qt = (qt + 1) % (n + 1)
						}
					} else if g.tree[j] == 2 {
						mid = a
						break
					}
				}
				a = g.next[a]
			}
		} else {
			mut a := g.first[i]
			for a >= 0 {
				if g.cap[a ^ 1] > 0.0 {
					j := g.head[a]
					if g.tree[j] == 0 {
						g.tree[j] = 2
						parent[j] = a ^ 1
						if in_q[j] == 0 {
							in_q[j] = 1
							queue[qt] = j
							qt = (qt + 1) % (n + 1)
						}
					} else if g.tree[j] == 1 {
						mid = a ^ 1
						break
					}
				}
				a = g.next[a]
			}
		}
		if mid < 0 {
			continue
		}
		cur_node = i
		cur_time++

		// Augment along source-root .. mid .. sink-root by bottleneck capacity.
		u := g.head[mid ^ 1]
		v := g.head[mid]
		mut b := g.cap[mid]
		mut x := u
		for parent[x] != gc_terminal {
			c_up := g.cap[parent[x] ^ 1]
			if c_up < b {
				b = c_up
			}
			x = g.head[parent[x]]
		}
		if g.tr[x] < b {
			b = g.tr[x]
		}
		x = v
		for parent[x] != gc_terminal {
			c_dn := g.cap[parent[x]]
			if c_dn < b {
				b = c_dn
			}
			x = g.head[parent[x]]
		}
		if -g.tr[x] < b {
			b = -g.tr[x]
		}
		g.cap[mid] -= b
		g.cap[mid ^ 1] += b

		x = u
		for {
			a := parent[x]
			if a == gc_terminal {
				g.tr[x] -= b
				if g.tr[x] <= 0.0 {
					g.tr[x] = 0.0
					parent[x] = gc_orphan
					orphans << x
				}
				break
			}
			g.cap[a] += b
			g.cap[a ^ 1] -= b
			up := g.head[a]
			if g.cap[a ^ 1] <= 0.0 {
				g.cap[a ^ 1] = 0.0
				parent[x] = gc_orphan
				orphans << x
			}
			x = up
		}
		x = v
		for {
			a := parent[x]
			if a == gc_terminal {
				g.tr[x] += b
				if g.tr[x] >= 0.0 {
					g.tr[x] = 0.0
					parent[x] = gc_orphan
					orphans << x
				}
				break
			}
			g.cap[a ^ 1] += b
			g.cap[a] -= b
			up := g.head[a]
			if g.cap[a] <= 0.0 {
				g.cap[a] = 0.0
				parent[x] = gc_orphan
				orphans << x
			}
			x = up
		}
		g.flow += b

		// Orphan adoption: re-attach each orphan to a valid same-tree neighbor or free it.
		for orphans.len > 0 {
			o := orphans.pop()
			t := g.tree[o]
			mut best_a := -1
			mut best_d := 1_000_000_000
			mut a := g.first[o]
			for a >= 0 {
				j := g.head[a]
				has_cap := if t == 1 { g.cap[a ^ 1] > 0.0 } else { g.cap[a] > 0.0 }
				if g.tree[j] == t && has_cap {
					// Timestamp-memoized origin depth check.
					mut d := 0
					mut y := j
					mut valid := true
					for {
						if ts[y] == cur_time {
							d += dist[y]
							break
						}
						pa := parent[y]
						if pa == gc_terminal {
							ts[y] = cur_time
							dist[y] = 1
							d += 1
							break
						}
						if pa < 0 {
							valid = false
							break
						}
						d++
						y = g.head[pa]
					}
					if valid {
						mut y2 := j
						mut dd := d
						for ts[y2] != cur_time {
							ts[y2] = cur_time
							dist[y2] = dd
							dd--
							y2 = g.head[parent[y2]]
						}
						if d < best_d {
							best_d = d
							best_a = a
						}
					}
				}
				a = g.next[a]
			}
			if best_a >= 0 {
				parent[o] = best_a
				ts[o] = cur_time
				dist[o] = best_d + 1
				continue
			}
			a = g.first[o]
			for a >= 0 {
				j := g.head[a]
				if g.tree[j] == t {
					pa := parent[j]
					if pa >= 0 && g.head[pa] == o {
						parent[j] = gc_orphan
						orphans << j
					}
					has_cap := if t == 1 { g.cap[a ^ 1] > 0.0 } else { g.cap[a] > 0.0 }
					if has_cap && in_q[j] == 0 {
						in_q[j] = 1
						queue[qt] = j
						qt = (qt + 1) % (n + 1)
					}
				}
				a = g.next[a]
			}
			g.tree[o] = 0
			parent[o] = gc_none
		}
	}
	return g.flow
}

struct GcSmallGrid {
	w   int
	h   int
	rgb []f32
	lab []f32
}

fn gc_srgb_to_lin(v f64) f64 {
	s := v / 255.0
	return if s <= 0.04045 { s / 12.92 } else { math.pow((s + 0.055) / 1.055, 2.4) }
}

fn gc_lab_f(t f64) f64 {
	return if t > 0.008856 { math.cbrt(t) } else { 7.787 * t + 16.0 / 116.0 }
}

// Box-downscale RGBA so the long side is at most max_side, with a CIE Lab copy.
fn gc_shrink_to_lab(rgba []u8, w_in int, h_in int, max_side int) GcSmallGrid {
	max_d := if w_in > h_in { w_in } else { h_in }
	f := math.max(1.0, f64(max_d) / f64(max_side))
	w := imaging.mask_clamp_int(int(math.round(f64(w_in) / f)), 1, w_in)
	h := imaging.mask_clamp_int(int(math.round(f64(h_in) / f)), 1, h_in)
	mut rgb := []f32{len: w * h * 3}
	mut cnt := []f32{len: w * h}
	for y := 0; y < h_in; y++ {
		sy := imaging.mask_clamp_int((y * h) / h_in, 0, h - 1)
		for x := 0; x < w_in; x++ {
			sx := imaging.mask_clamp_int((x * w) / w_in, 0, w - 1)
			q := sy * w + sx
			i := (y * w_in + x) * 4
			rgb[q * 3] += f32(rgba[i])
			rgb[q * 3 + 1] += f32(rgba[i + 1])
			rgb[q * 3 + 2] += f32(rgba[i + 2])
			cnt[q] += f32(1.0)
		}
	}
	mut lab := []f32{len: w * h * 3}
	for q := 0; q < w * h; q++ {
		inv := if cnt[q] > f32(0.0) { f32(1.0) / cnt[q] } else { f32(1.0) }
		rgb[q * 3] *= inv
		rgb[q * 3 + 1] *= inv
		rgb[q * 3 + 2] *= inv
		r := gc_srgb_to_lin(f64(rgb[q * 3]))
		g := gc_srgb_to_lin(f64(rgb[q * 3 + 1]))
		b := gc_srgb_to_lin(f64(rgb[q * 3 + 2]))
		fx := gc_lab_f((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047)
		fy := gc_lab_f(0.2126 * r + 0.7152 * g + 0.0722 * b)
		fz := gc_lab_f((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883)
		lab[q * 3] = f32(116.0 * fy - 16.0)
		lab[q * 3 + 1] = f32(500.0 * (fx - fy))
		lab[q * 3 + 2] = f32(200.0 * (fy - fz))
	}
	return GcSmallGrid{
		w:   w
		h:   h
		rgb: rgb
		lab: lab
	}
}

struct GcLabGmm {
	k  int
	mu []f64
	iv []f64
	c  []f64
}

// Farthest-point initialized k-means diagonal Gaussian color model in CIE Lab (variance floor >= 9).
fn gc_fit_lab_gmm(lab []f32, idx []int, k_in int) GcLabGmm {
	n := idx.len
	if n == 0 {
		return GcLabGmm{
			k:  1
			mu: [50.0, 0.0, 0.0]
			iv: [1e-3, 1e-3, 1e-3]
			c:  [10.0]
		}
	}
	k := if k_in < n { k_in } else { n }
	mut mu := []f64{len: k * 3}
	mut min_d := []f64{len: n, init: 1e30}
	mut pick := idx[n >> 1]
	for j := 0; j < k; j++ {
		mu[j * 3] = f64(lab[pick * 3])
		mu[j * 3 + 1] = f64(lab[pick * 3 + 1])
		mu[j * 3 + 2] = f64(lab[pick * 3 + 2])
		mut far := -1.0
		for t := 0; t < n; t++ {
			p := idx[t]
			d0 := f64(lab[p * 3]) - mu[j * 3]
			d1 := f64(lab[p * 3 + 1]) - mu[j * 3 + 1]
			d2 := f64(lab[p * 3 + 2]) - mu[j * 3 + 2]
			d := d0 * d0 + d1 * d1 + d2 * d2
			if d < min_d[t] {
				min_d[t] = d
			}
			if min_d[t] > far {
				far = min_d[t]
				pick = p
			}
		}
	}
	mut sum := []f64{len: k * 7}
	for _ in 0 .. 8 {
		for s_i := 0; s_i < sum.len; s_i++ {
			sum[s_i] = 0.0
		}
		for t := 0; t < n; t++ {
			p := idx[t]
			l0 := f64(lab[p * 3])
			l1 := f64(lab[p * 3 + 1])
			l2 := f64(lab[p * 3 + 2])
			mut bj := 0
			mut bd := 1e30
			for j := 0; j < k; j++ {
				d0 := l0 - mu[j * 3]
				d1 := l1 - mu[j * 3 + 1]
				d2 := l2 - mu[j * 3 + 2]
				d := d0 * d0 + d1 * d1 + d2 * d2
				if d < bd {
					bd = d
					bj = j
				}
			}
			bo := bj * 7
			sum[bo] += l0
			sum[bo + 1] += l1
			sum[bo + 2] += l2
			sum[bo + 3] += l0 * l0
			sum[bo + 4] += l1 * l1
			sum[bo + 5] += l2 * l2
			sum[bo + 6] += 1.0
		}
		for j := 0; j < k; j++ {
			cnt := sum[j * 7 + 6]
			if cnt > 0.0 {
				mu[j * 3] = sum[j * 7] / cnt
				mu[j * 3 + 1] = sum[j * 7 + 1] / cnt
				mu[j * 3 + 2] = sum[j * 7 + 2] / cnt
			}
		}
	}
	mut iv := []f64{len: k * 3}
	mut cst := []f64{len: k}
	for j := 0; j < k; j++ {
		m := sum[j * 7 + 6]
		mut log_det := 0.0
		for c := 0; c < 3; c++ {
			raw_v := if m > 0.0 { sum[j * 7 + 3 + c] / m - mu[j * 3 + c] * mu[j * 3 + c] } else { 100.0 }
			v := math.max(9.0, raw_v)
			iv[j * 3 + c] = 1.0 / v
			log_det += math.log(v)
		}
		cst[j] = if m > 0.0 { 0.5 * log_det - math.log(m / f64(n)) } else { 1e30 }
	}
	return GcLabGmm{
		k:  k
		mu: mu
		iv: iv
		c:  cst
	}
}

fn gc_nll(m &GcLabGmm, lab []f32, p int, mahal bool) f64 {
	mut best := 1e30
	l0 := f64(lab[p * 3])
	l1 := f64(lab[p * 3 + 1])
	l2 := f64(lab[p * 3 + 2])
	for j := 0; j < m.k; j++ {
		d0 := l0 - m.mu[j * 3]
		d1 := l1 - m.mu[j * 3 + 1]
		d2 := l2 - m.mu[j * 3 + 2]
		mut d := d0 * d0 * m.iv[j * 3] + d1 * d1 * m.iv[j * 3 + 1] + d2 * d2 * m.iv[j * 3 + 2]
		if !mahal {
			d = 0.5 * d + m.c[j]
		}
		if d < best {
			best = d
		}
	}
	return best
}

fn gc_indices_eq(m []u8, want u8) []int {
	mut out := []int{cap: m.len / 2}
	for p, v in m {
		if v == want {
			out << p
		}
	}
	return out
}

fn gc_lab_d2(lab []f32, p int, q int) f64 {
	d0 := f64(lab[p * 3] - lab[q * 3])
	d1 := f64(lab[p * 3 + 1] - lab[q * 3 + 1])
	d2 := f64(lab[p * 3 + 2] - lab[q * 3 + 2])
	return d0 * d0 + d1 * d1 + d2 * d2
}

// Iterative binary MRF graph-cut with 8-neighbor contrast-sensitive Potts smoothness.
fn gc_run_grabcut(s &GcSmallGrid, init []u8, hard_fg []u8, hard_bg []u8, iters int, extra_fg []f32) []u8 {
	w := s.w
	h := s.h
	n := w * h
	k_hard := 1e6
	gamma := 50.0
	mut mean_d2 := 0.0
	mut cnt := 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			p := y * w + x
			if x + 1 < w {
				mean_d2 += gc_lab_d2(s.lab, p, p + 1)
				cnt++
			}
			if y + 1 < h {
				mean_d2 += gc_lab_d2(s.lab, p, p + w)
				cnt++
			}
		}
	}
	beta := 1.0 / (2.0 * math.max(1e-6, mean_d2 / f64(if cnt > 0 { cnt } else { 1 })))
	has_hfg := hard_fg.len == n
	has_hbg := hard_bg.len == n
	has_extra := extra_fg.len == n
	inv_sqrt2 := 1.0 / math.sqrt(2.0)

	mut labels := init.clone()
	for _ in 0 .. iters {
		fg_idx := gc_indices_eq(labels, 1)
		bg_idx := gc_indices_eq(labels, 0)
		if fg_idx.len == 0 || bg_idx.len == 0 {
			break
		}
		fg_m := gc_fit_lab_gmm(s.lab, fg_idx, 5)
		bg_m := gc_fit_lab_gmm(s.lab, bg_idx, 5)
		mut g := new_graph_cut_solver(n, n * 4)
		for p := 0; p < n; p++ {
			if has_hfg && hard_fg[p] != 0 {
				g.add_t_weights(p, k_hard, 0.0)
			} else if has_hbg && hard_bg[p] != 0 {
				g.add_t_weights(p, 0.0, k_hard)
			} else {
				ex := if has_extra { f64(extra_fg[p]) } else { 0.0 }
				g.add_t_weights(p, gc_nll(&bg_m, s.lab, p, false), gc_nll(&fg_m, s.lab, p, false) + ex)
			}
		}
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				p := y * w + x
				if x + 1 < w {
					wt := gamma * math.exp(-beta * gc_lab_d2(s.lab, p, p + 1))
					g.add_edge(p, p + 1, wt, wt)
				}
				if y + 1 < h {
					wt := gamma * math.exp(-beta * gc_lab_d2(s.lab, p, p + w))
					g.add_edge(p, p + w, wt, wt)
					if x + 1 < w {
						wd := gamma * math.exp(-beta * gc_lab_d2(s.lab, p, p + w + 1)) * inv_sqrt2
						g.add_edge(p, p + w + 1, wd, wd)
					}
					if x > 0 {
						wd := gamma * math.exp(-beta * gc_lab_d2(s.lab, p, p + w - 1)) * inv_sqrt2
						g.add_edge(p, p + w - 1, wd, wd)
					}
				}
			}
		}
		g.maxflow()
		for p := 0; p < n; p++ {
			labels[p] = if g.in_source(p) { u8(1) } else { u8(0) }
		}
	}
	return labels
}

fn gc_components(m []u8, w int, h int, v u8) ([]int, []int) {
	n := w * h
	mut id := []int{len: n, init: -1}
	mut sizes := []int{}
	mut stack := []int{cap: 256}
	for s := 0; s < n; s++ {
		if m[s] != v || id[s] >= 0 {
			continue
		}
		c := sizes.len
		mut sz := 0
		id[s] = c
		stack << s
		for stack.len > 0 {
			p := stack.pop()
			x := p % w
			y := p / w
			sz++
			nbs := [
				if x > 0 { p - 1 } else { -1 },
				if x + 1 < w { p + 1 } else { -1 },
				if y > 0 { p - w } else { -1 },
				if y + 1 < h { p + w } else { -1 },
			]
			for q in nbs {
				if q >= 0 && m[q] == v && id[q] < 0 {
					id[q] = c
					stack << q
				}
			}
		}
		sizes << sz
	}
	return id, sizes
}

fn gc_clean_mask(mut m []u8, w int, h int, min_frac f64, max_hole int) {
	fg_id, fg_sizes := gc_components(m, w, h, 1)
	mut big := 0
	for sz in fg_sizes {
		if sz > big {
			big = sz
		}
	}
	thresh := f64(big) * min_frac
	for p := 0; p < w * h; p++ {
		if fg_id[p] >= 0 && f64(fg_sizes[fg_id[p]]) < thresh {
			m[p] = 0
		}
	}
	bg_id, bg_sizes := gc_components(m, w, h, 0)
	if bg_sizes.len == 0 {
		return
	}
	mut touches := []u8{len: bg_sizes.len}
	for x := 0; x < w; x++ {
		if bg_id[x] >= 0 {
			touches[bg_id[x]] = 1
		}
		if bg_id[(h - 1) * w + x] >= 0 {
			touches[bg_id[(h - 1) * w + x]] = 1
		}
	}
	for y := 0; y < h; y++ {
		if bg_id[y * w] >= 0 {
			touches[bg_id[y * w]] = 1
		}
		if bg_id[y * w + w - 1] >= 0 {
			touches[bg_id[y * w + w - 1]] = 1
		}
	}
	for p := 0; p < w * h; p++ {
		c := bg_id[p]
		if c >= 0 && touches[c] == 0 && (max_hole < 0 || bg_sizes[c] <= max_hole) {
			m[p] = 1
		}
	}
}

fn gc_otsu_threshold(vals []f32) f64 {
	if vals.len == 0 {
		return 0.0
	}
	mut sorted := vals.clone()
	sorted.sort()
	p99 := int(f64(sorted.len) * 0.99)
	hi := math.max(1e-6, f64(sorted[if p99 >= sorted.len { sorted.len - 1 } else { p99 }]))
	mut hist := [256]f64{}
	for x in vals {
		b := imaging.mask_clamp_int(int(math.floor((f64(x) / hi) * 255.0)), 0, 255)
		hist[b] += 1.0
	}
	mut total := 0.0
	mut sum_all := 0.0
	for i := 0; i < 256; i++ {
		total += hist[i]
		sum_all += f64(i) * hist[i]
	}
	mut w_b := 0.0
	mut s_b := 0.0
	mut best := -1.0
	mut at := 0
	for i := 0; i < 256; i++ {
		w_b += hist[i]
		s_b += f64(i) * hist[i]
		w_f := total - w_b
		if w_b <= 0.0 || w_f <= 0.0 {
			continue
		}
		diff := s_b / w_b - (sum_all - s_b) / w_f
		between := w_b * w_f * diff * diff
		if between > best {
			best = between
			at = i
		}
	}
	return ((f64(at) + 0.5) / 255.0) * hi
}

struct JbuAxis {
	idx    []int
	wt     []f32
	centre []int
}

fn jbu_build_axis(n_hi int, n_lo int, r int) JbuAxis {
	t := 2 * r + 1
	mut idx := []int{len: n_hi * t}
	mut wt := []f32{len: n_hi * t}
	mut centre := []int{len: n_hi}
	for x := 0; x < n_hi; x++ {
		f := ((f64(x) + 0.5) * f64(n_lo)) / f64(n_hi) - 0.5
		c := imaging.mask_clamp_int(int(math.round(f)), 0, n_lo - 1)
		centre[x] = c
		for i := 0; i < t; i++ {
			q := c + i - r
			idx[x * t + i] = imaging.mask_clamp_int(q, 0, n_lo - 1)
			dq := f64(q) - f
			wt[x * t + i] = f32(math.exp(-(dq * dq) * 0.5))
		}
	}
	return JbuAxis{
		idx:    idx
		wt:     wt
		centre: centre
	}
}

// GPU-accelerated Joint-Bilateral Mask Upsampling via cuda.jbu_mask_upsample_f32.
fn jbu_upsample_gpu(guide_rgba []u8, hi_w int, hi_h int, lo_mask []u8, lo_w int, lo_h int, is_binary bool) ?[]u8 {
	$if cuda ? {
		if !has_cuda_gpu() {
			return none
		}
		lo_n := lo_w * lo_h
		hi_n := hi_w * hi_h
		mut lo_f := []f32{len: lo_n}
		for i := 0; i < lo_n; i++ {
			lo_f[i] = if is_binary {
				if lo_mask[i] > 0 { f32(1.0) } else { f32(0.0) }
			} else {
				f32(lo_mask[i]) / f32(255.0)
			}
		}
		mut guide_rgb := []f32{len: hi_n * 3}
		for i := 0; i < hi_n; i++ {
			guide_rgb[i * 3] = f32(guide_rgba[i * 4])
			guide_rgb[i * 3 + 1] = f32(guide_rgba[i * 4 + 1])
			guide_rgb[i * 3 + 2] = f32(guide_rgba[i * 4 + 2])
		}
		lo_bytes := u64(lo_n) * 4
		guide_bytes := u64(hi_n) * 3 * 4
		out_bytes := u64(hi_n) * 4
		stream := ops_create_stream() or {
			eprintln('[diffusion] jbu_upsample stream create failed: ${err}')
			return none
		}
		mut d_ptrs := []voidptr{cap: 3}
		defer { ops_cleanup_gpu(stream, d_ptrs) }
		d_lo := ops_upload_tracked(lo_f.data, lo_bytes, stream, mut d_ptrs) or {
			eprintln('[diffusion] jbu_upsample upload d_lo (${lo_bytes}) failed: ${err}')
			return none
		}
		d_guide := ops_upload_tracked(guide_rgb.data, guide_bytes, stream, mut d_ptrs) or {
			eprintln('[diffusion] jbu_upsample upload d_guide (${guide_bytes}) failed: ${err}')
			return none
		}
		d_out := ops_alloc_tracked(out_bytes, mut d_ptrs) or {
			eprintln('[diffusion] jbu_upsample malloc d_out (${out_bytes}) failed: ${err}')
			return none
		}
		rc := unsafe {
			cuda.jbu_mask_upsample_f32(&f32(d_lo), &f32(d_guide), &f32(d_out), lo_w, lo_h, hi_w,
				hi_h, 2, f32(1.0), f32(30.0), stream)
		}
		if rc != 0 {
			return none
		}
		mut out_f := []f32{len: hi_n}
		if cuda.memcpy_async(out_f.data, d_out, out_bytes, cuda.cuda_memcpy_device_to_host, stream) != 0 {
			return none
		}
		if cuda.stream_synchronize(stream) != 0 {
			return none
		}
		mut out := []u8{len: hi_n}
		for i := 0; i < hi_n; i++ {
			st := clamp_f32((out_f[i] - f32(0.3)) / f32(0.4), f32(0.0), f32(1.0))
			out[i] = imaging.mask_clamp_u8_f32(st * st * (f32(3.0) - f32(2.0) * st) * f32(255.0))
		}
		return out
	}
	return none
}

// joint_bilateral_upsample_mask upsamples a low-resolution binary/soft mask (lo_w x lo_h)
// to full resolution (hi_w x hi_h) guided by full-res RGBA, skipping uniform neighborhoods
// via integral-image window sums and applying LUT-accelerated 5x5 JBU on edges.
pub fn joint_bilateral_upsample_mask(guide_rgba []u8, hi_w int, hi_h int, lo_rgb []f32, lo_mask []u8, lo_w int, lo_h int) ![]u8 {
	if hi_w <= 0 || hi_h <= 0 || lo_w <= 0 || lo_h <= 0 {
		return error('joint_bilateral_upsample_mask: invalid dims ${lo_w}x${lo_h} -> ${hi_w}x${hi_h}')
	}
	hi_px := core.checked_mul_u64(u64(hi_w), u64(hi_h))!
	hi_rgba := core.checked_mul_u64(hi_px, 4)!
	lo_px := core.checked_mul_u64(u64(lo_w), u64(lo_h))!
	lo_rgb_len := core.checked_mul_u64(lo_px, 3)!
	if u64(guide_rgba.len) != hi_rgba || u64(lo_rgb.len) != lo_rgb_len
		|| u64(lo_mask.len) != lo_px {
		return error('joint_bilateral_upsample_mask: buffer length mismatch')
	}
	// Normalize lo_mask to binary {0, 1} for windowSum uniform-skip detection.
	mut lo_bin := []u8{len: lo_w * lo_h}
	mut is_binary := true
	for i := 0; i < lo_w * lo_h; i++ {
		v := lo_mask[i]
		if v != 0 && v != 1 && v != 255 {
			is_binary = false
		}
		lo_bin[i] = if v > 0 { u8(1) } else { u8(0) }
	}
	if hi_px >= 4096 {
		if gpu_out := jbu_upsample_gpu(guide_rgba, hi_w, hi_h, lo_mask, lo_w, lo_h, is_binary) {
			return gpu_out
		}
	}
	r := 2
	t := 2 * r + 1
	mut lut := []f32{len: 12300}
	for i := 0; i < lut.len; i++ {
		lut[i] = f32(math.exp(-f64(i * 16) / (2.0 * 30.0 * 30.0)))
	}
	ax := jbu_build_axis(hi_w, lo_w, r)
	ay := jbu_build_axis(hi_h, lo_h, r)
	ws := window_sum_u8(lo_bin, lo_w, lo_h, r)
	mut uniform := []u8{len: lo_w * lo_h}
	if is_binary {
		for y := 0; y < lo_h; y++ {
			y0 := if y - r > 0 { y - r } else { 0 }
			y1 := if y + r < lo_h - 1 { y + r } else { lo_h - 1 }
			for x := 0; x < lo_w; x++ {
				x0 := if x - r > 0 { x - r } else { 0 }
				x1 := if x + r < lo_w - 1 { x + r } else { lo_w - 1 }
				area := (y1 - y0 + 1) * (x1 - x0 + 1)
				s := ws[y * lo_w + x]
				if s == 0 || s == area {
					uniform[y * lo_w + x] = 1
				}
			}
		}
	}

	mut out := []u8{len: hi_w * hi_h}
	for y := 0; y < hi_h; y++ {
		cy := ay.centre[y]
		for x := 0; x < hi_w; x++ {
			p := y * hi_w + x
			cq := cy * lo_w + ax.centre[x]
			if uniform[cq] != 0 {
				out[p] = if lo_bin[cq] != 0 { u8(255) } else { u8(0) }
				continue
			}
			gi := p * 4
			r0 := f32(guide_rgba[gi])
			g0 := f32(guide_rgba[gi + 1])
			b0 := f32(guide_rgba[gi + 2])
			mut acc := f32(0.0)
			mut sum := f32(0.0)
			for j := 0; j < t; j++ {
				row := ay.idx[y * t + j] * lo_w
				wy := ay.wt[y * t + j]
				for k := 0; k < t; k++ {
					q := row + ax.idx[x * t + k]
					dr := r0 - lo_rgb[q * 3]
					dg := g0 - lo_rgb[q * 3 + 1]
					db := b0 - lo_rgb[q * 3 + 2]
					dd := int(dr * dr + dg * dg + db * db) >> 4
					li := if dd < 0 {
						0
					} else if dd >= lut.len {
						lut.len - 1
					} else {
						dd
					}
					wgt := wy * ax.wt[x * t + k] * lut[li]
					mv := if is_binary {
						f32(lo_bin[q])
					} else {
						f32(lo_mask[q]) / f32(255.0)
					}
					acc += wgt * mv
					sum += wgt
				}
			}
			v := if sum > f32(0.0) {
				acc / sum
			} else if is_binary {
				f32(lo_bin[cq])
			} else {
				f32(lo_mask[cq]) / f32(255.0)
			}
			st := clamp_f32((v - f32(0.3)) / f32(0.4), f32(0.0), f32(1.0))
			out[p] = imaging.mask_clamp_u8_f32(st * st * (f32(3.0) - f32(2.0) * st) * f32(255.0))
		}
	}
	return out
}

// grabcut_select_subject segments the foreground subject without ML using a border-sampled
// CIE-Lab GMM (excluding bottom edge), Gaussian center prior, Otsu threshold, 4-iteration
// GrabCut on a <=256px grid, connected-component cleanup, and fast JBU edge-aware upsampling.
pub fn grabcut_select_subject(rgba []u8, w_in int, h_in int) ![]u8 {
	if w_in <= 0 || h_in <= 0 {
		return error('grabcut_select_subject: invalid RGBA input ${w_in}x${h_in}')
	}
	in_px := core.checked_mul_u64(u64(w_in), u64(h_in))!
	in_rgba := core.checked_mul_u64(in_px, 4)!
	if u64(rgba.len) != in_rgba {
		return error('grabcut_select_subject: invalid RGBA input ${w_in}x${h_in}')
	}
	s := gc_shrink_to_lab(rgba, w_in, h_in, 256)
	w := s.w
	h := s.h
	n := w * h
	max_d := if w > h { w } else { h }
	bw := imaging.mask_clamp_int(int(math.round(0.03 * f64(max_d))), 2, if max_d / 3 > 2 { max_d / 3 } else { 2 })
	mut border := []u8{len: n}
	mut prior := []f32{len: n}
	for y := 0; y < h; y++ {
		dy := (f64(y) + 0.5) / f64(h) - 0.5
		for x := 0; x < w; x++ {
			p := y * w + x
			dx := (f64(x) + 0.5) / f64(w) - 0.5
			if x < bw || y < bw || x >= w - bw {
				border[p] = 1
			}
			prior[p] = f32(math.exp(-(dx * dx + dy * dy) / (2.0 * 0.3 * 0.3)))
		}
	}
	bg_m := gc_fit_lab_gmm(s.lab, gc_indices_eq(border, 1), 5)
	mut score := []f32{len: n}
	for p := 0; p < n; p++ {
		score[p] = f32(math.sqrt(math.max(0.0, gc_nll(&bg_m, s.lab, p, true)))) * prior[p]
	}
	thr := gc_otsu_threshold(score)
	mut init := []u8{len: n}
	mut cnt := 0
	for p := 0; p < n; p++ {
		if border[p] == 0 && f64(score[p]) > thr {
			init[p] = 1
			cnt++
		}
	}
	if f64(cnt) < f64(n) * 0.005 {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if x > w / 4 && x < (3 * w) / 4 && y > h / 4 && y < (3 * h) / 4 {
					init[y * w + x] = 1
				}
			}
		}
	}
	mut extra := []f32{len: n}
	for p := 0; p < n; p++ {
		extra[p] = f32(2.0) * (f32(1.0) - prior[p])
	}
	mut labels := gc_run_grabcut(&s, init, []u8{}, border, 4, extra)
	gc_clean_mask(mut labels, w, h, 0.05, -1)
	return joint_bilateral_upsample_mask(rgba, w_in, h_in, s.rgb, labels, w, h)
}

// grabcut_select_sky segments smooth bright/blue top-connected sky regions via texture-penalized
// CIE-Lab GrabCut and fast JBU upsampling. Returns an all-zero mask if no sky is detected.
pub fn grabcut_select_sky(rgba []u8, w_in int, h_in int) ![]u8 {
	if w_in <= 0 || h_in <= 0 {
		return error('grabcut_select_sky: invalid RGBA input ${w_in}x${h_in}')
	}
	in_px := core.checked_mul_u64(u64(w_in), u64(h_in))!
	in_rgba := core.checked_mul_u64(in_px, 4)!
	if u64(rgba.len) != in_rgba {
		return error('grabcut_select_sky: invalid RGBA input ${w_in}x${h_in}')
	}
	s := gc_shrink_to_lab(rgba, w_in, h_in, 256)
	w := s.w
	h := s.h
	n := w * h
	mut gl := []f32{len: n}
	for y := 0; y < h; y++ {
		ym := if y > 0 { y - 1 } else { 0 }
		yp := if y + 1 < h { y + 1 } else { h - 1 }
		for x := 0; x < w; x++ {
			xm := if x > 0 { x - 1 } else { 0 }
			xp := if x + 1 < w { x + 1 } else { w - 1 }
			gx := math.abs(f64(s.lab[(y * w + xp) * 3] - s.lab[(y * w + xm) * 3]))
			gy := math.abs(f64(s.lab[(yp * w + x) * 3] - s.lab[(ym * w + x) * 3]))
			gl[y * w + x] = f32((gx + gy) * 0.5)
		}
	}
	mut tex := []f32{len: n}
	for y := 0; y < h; y++ {
		y0 := if y - 2 > 0 { y - 2 } else { 0 }
		y1 := if y + 2 < h - 1 { y + 2 } else { h - 1 }
		for x := 0; x < w; x++ {
			x0 := if x - 2 > 0 { x - 2 } else { 0 }
			x1 := if x + 2 < w - 1 { x + 2 } else { w - 1 }
			mut sum := f32(0.0)
			mut c := 0
			for j := y0; j <= y1; j++ {
				for i := x0; i <= x1; i++ {
					sum += gl[j * w + i]
					c++
				}
			}
			tex[y * w + x] = sum / f32(c)
		}
	}
	min_band := if h < 2 { h } else { 2 }
	band := imaging.mask_clamp_int(int(math.round(0.06 * f64(h))), min_band, h)
	mut top := []u8{len: n}
	mut mean_l := 0.0
	mut mean_t := 0.0
	for p := 0; p < band * w; p++ {
		top[p] = 1
		mean_l += f64(s.lab[p * 3])
		mean_t += f64(tex[p])
	}
	mean_l /= f64(band * w)
	mean_t /= f64(band * w)
	tex_thr := 4.0
	if mean_t > tex_thr * 1.5 || mean_l < 35.0 {
		return []u8{len: w_in * h_in}
	}
	top_m := gc_fit_lab_gmm(s.lab, gc_indices_eq(top, 1), 3)
	mut cand := []u8{len: n}
	for p := 0; p < n; p++ {
		l_val := f64(s.lab[p * 3])
		b_val := f64(s.lab[p * 3 + 2])
		t_val := f64(tex[p])
		if (t_val < tex_thr * 1.5 && gc_nll(&top_m, s.lab, p, true) < 16.0)
			|| (b_val < -8.0 && l_val > 40.0 && t_val < tex_thr * 2.0) {
			cand[p] = 1
		}
	}
	cid, csizes := gc_components(cand, w, h, 1)
	mut keep := []u8{len: csizes.len}
	for x := 0; x < w; x++ {
		if cid[x] >= 0 {
			keep[cid[x]] = 1
		}
	}
	mut region := []u8{len: n}
	mut cnt := 0
	for p := 0; p < n; p++ {
		if cid[p] >= 0 && keep[cid[p]] != 0 {
			region[p] = 1
			cnt++
		}
	}
	if f64(cnt) < f64(n) * 0.01 {
		return []u8{len: w_in * h_in}
	}
	mut hard_fg := []u8{len: n}
	mut hard_bg := []u8{len: n}
	bottom := imaging.mask_clamp_int(int(math.round(0.05 * f64(h))), min_band, h)
	for p := 0; p < n; p++ {
		y := p / w
		if region[p] != 0 && y < band {
			hard_fg[p] = 1
		}
		if region[p] == 0 && y >= h - bottom {
			hard_bg[p] = 1
		}
	}
	mut extra := []f32{len: n}
	for p := 0; p < n; p++ {
		d := f64(tex[p]) - tex_thr
		extra[p] = if d > 0.0 { f32(d) } else { f32(0.0) }
	}
	mut labels := gc_run_grabcut(&s, region, hard_fg, hard_bg, 2, extra)
	lid, lsizes := gc_components(labels, w, h, 1)
	mut lkeep := []u8{len: lsizes.len}
	for x := 0; x < w; x++ {
		if lid[x] >= 0 {
			lkeep[lid[x]] = 1
		}
	}
	for p := 0; p < n; p++ {
		labels[p] = if lid[p] >= 0 && lkeep[lid[p]] != 0 { u8(1) } else { u8(0) }
	}
	gc_clean_mask(mut labels, w, h, 0.0, int(f64(n) * 0.005))
	return joint_bilateral_upsample_mask(rgba, w_in, h_in, s.rgb, labels, w, h)
}

// grabcut_refine_mask refines an initial selection mask against the RGBA image using
// CIE-Lab GrabCut on a <=256px grid followed by fast Joint-Bilateral Mask Upsampling.
pub fn grabcut_refine_mask(rgba []u8, mask []u8, w_in int, h_in int, iters int) ![]u8 {
	if w_in <= 0 || h_in <= 0 {
		return error('grabcut_refine_mask: invalid dims or buffer lengths')
	}
	in_px := core.checked_mul_u64(u64(w_in), u64(h_in))!
	in_rgba := core.checked_mul_u64(in_px, 4)!
	if u64(rgba.len) != in_rgba || u64(mask.len) != in_px {
		return error('grabcut_refine_mask: invalid dims or buffer lengths')
	}
	s := gc_shrink_to_lab(rgba, w_in, h_in, 256)
	w := s.w
	h := s.h
	mut lo_sum := []f32{len: w * h}
	mut lo_cnt := []f32{len: w * h}
	for y := 0; y < h_in; y++ {
		sy := imaging.mask_clamp_int((y * h) / h_in, 0, h - 1)
		for x := 0; x < w_in; x++ {
			sx := imaging.mask_clamp_int((x * w) / w_in, 0, w - 1)
			q := sy * w + sx
			lo_sum[q] += f32(mask[y * w_in + x])
			lo_cnt[q] += f32(1.0)
		}
	}
	mut init := []u8{len: w * h}
	for q := 0; q < w * h; q++ {
		avg := if lo_cnt[q] > f32(0.0) { lo_sum[q] / lo_cnt[q] } else { f32(0.0) }
		if avg >= f32(127.5) {
			init[q] = 1
		}
	}
	clamped_iters := imaging.mask_clamp_int(iters, 1, 8)
	mut labels := gc_run_grabcut(&s, init, []u8{}, []u8{}, clamped_iters, []f32{})
	gc_clean_mask(mut labels, w, h, 0.02, -1)
	return joint_bilateral_upsample_mask(rgba, w_in, h_in, s.rgb, labels, w, h)
}
