module preproc

import math
import diffusion.core

// 3. Pose Skeleton: Multi-Stage Heatmap + PAF CNN, Association & Rasterizer.

pub struct PoseNetConfig {
pub:
	in_channels      int = 3
	stem_channels    int = 32
	mid_channels     int = 32
	num_stages       int = 2
	num_heatmaps     int = 19
	num_paf_channels int = 38
}

struct PoseStageWeights {
	hm  []PnConvLayer
	paf []PnConvLayer
}

pub struct PoseNetWeights {
	cfg    PoseNetConfig
	stem   []PnConvLayer
	stages []PoseStageWeights
}

pub struct PoseKeypoint {
pub:
	x     f32
	y     f32
	score f32
	id    int
}

pub struct PoseLimbMatch {
pub:
	part_a   int
	part_b   int
	score    f32
	limb_idx int
}

pub struct PosePerson {
pub:
	keypoints   [18]int
	total_score f32
	valid_count int
}

pub const body18_limbs_flat = [u8(1), 2, 1, 5, 2, 3, 3, 4, 5, 6, 6, 7, 1, 8, 8, 9, 9, 10, 1, 11, 11,
	12, 12, 13, 1, 0, 0, 14, 14, 16, 0, 15, 15, 17, 2, 16, 5, 17]
pub const body18_paf_flat = [u8(12), 13, 20, 21, 14, 15, 16, 17, 22, 23, 24, 25, 0, 1, 2, 3, 4, 5,
	6, 7, 8, 9, 10, 11, 28, 29, 30, 31, 34, 35, 32, 33, 36, 37, 18, 19, 26, 27]
pub const body18_colors_rgb = [u32(0xff0000), 0xff5500, 0xffaa00, 0xffff00, 0xaaff00, 0x55ff00, 0x00ff00,
	0x00ff55, 0x00ffaa, 0x00ffff, 0x00aaff, 0x0055ff, 0x0000ff, 0x5500ff, 0xaa00ff, 0xff00ff, 0xff00aa,
	0xff0055, 0xff55aa]

fn pn_unpack_rgb(c u32) [3]u8 {
	return [u8((c >> 16) & 0xff), u8((c >> 8) & 0xff), u8(c & 0xff)]!
}

// load_pose_net_weights strictly loads multi-stage pose heatmap+PAF weights from safetensors.
pub fn load_pose_net_weights(path string, cfg PoseNetConfig) !PoseNetWeights {
	if cfg.in_channels <= 0 || cfg.stem_channels <= 0 || cfg.mid_channels <= 0
		|| cfg.num_stages <= 0 || cfg.num_heatmaps < 18 || cfg.num_paf_channels != 38 {
		return error('load_pose_net_weights: invalid PoseNetConfig')
	}
	hdr := core.read_safetensors_header(path)!
	stem := [
		pn_load_conv(&hdr, 'pose.stem.0', cfg.in_channels, cfg.stem_channels, 3, 1, 1, 1, true, false)!,
		pn_load_conv(&hdr, 'pose.stem.1', cfg.stem_channels, cfg.stem_channels, 3, 1, 1, 1, true, false)!,
	]
	mut stages := []PoseStageWeights{cap: cfg.num_stages}
	for s in 0 .. cfg.num_stages {
		in_c := if s == 0 {
			cfg.stem_channels
		} else {
			cfg.stem_channels + cfg.num_heatmaps + cfg.num_paf_channels
		}
		sp := 'pose.stage.${s}'
		stages << PoseStageWeights{
			hm:  [
				pn_load_conv(&hdr, '${sp}.hm.0', in_c, cfg.mid_channels, 3, 1, 1, 1, true, false)!,
				pn_load_conv(&hdr, '${sp}.hm.1', cfg.mid_channels, cfg.mid_channels, 3, 1, 1, 1, true, false)!,
				pn_load_conv(&hdr, '${sp}.hm.2', cfg.mid_channels, cfg.num_heatmaps, 1, 1, 0, 1, true, false)!,
			]
			paf: [
				pn_load_conv(&hdr, '${sp}.paf.0', in_c, cfg.mid_channels, 3, 1, 1, 1, true, false)!,
				pn_load_conv(&hdr, '${sp}.paf.1', cfg.mid_channels, cfg.mid_channels, 3, 1, 1, 1, true, false)!,
				pn_load_conv(&hdr, '${sp}.paf.2', cfg.mid_channels, cfg.num_paf_channels, 1, 1, 0, 1, true, false)!,
			]
		}
	}
	return PoseNetWeights{ cfg: cfg, stem: stem, stages: stages }
}

// pose_net_forward runs the multi-stage pose CNN returning (heatmaps, pafs, fh, fw).
pub fn pose_net_forward(model &PoseNetWeights, nchw []f32, h int, w int) !([]f32, []f32, int, int) {
	pn_check_finite(nchw, 'pose_net_forward: input')!
	mut feat, mut fh, mut fw := model.stem[0].forward(nchw, h, w)!
	pn_relu_inplace(mut feat)
	feat, fh, fw = model.stem[1].forward(feat, fh, fw)!
	pn_relu_inplace(mut feat)
	mut hm, mut paf := []f32{}, []f32{}
	for s in 0 .. model.cfg.num_stages {
		st := &model.stages[s]
		stage_in := if s == 0 {
			feat
		} else {
			pn_concat([feat, hm, paf])
		}
		hm, _, _ = pn_run_3conv(stage_in, fh, fw, &st.hm[0], &st.hm[1], &st.hm[2])!
		paf, _, _ = pn_run_3conv(stage_in, fh, fw, &st.paf[0], &st.paf[1], &st.paf[2])!
	}
	pn_check_finite(hm, 'pose_net_forward: heatmaps')!
	pn_check_finite(paf, 'pose_net_forward: pafs')!
	return hm, paf, fh, fw
}

// pose_extract_peaks performs 2D local-maxima peak extraction across the 18 body heatmaps.
pub fn pose_extract_peaks(heatmaps []f32, h int, w int, threshold f32) ![][]PoseKeypoint {
	if h <= 0 || w <= 0 || heatmaps.len < 18 * h * w || heatmaps.len % (h * w) != 0 {
		return error('pose_extract_peaks: invalid heatmap buffer for ${w}x${h}')
	}
	pn_check_finite(heatmaps, 'pose_extract_peaks')!
	mut all_peaks, mut next_id, hw := [][]PoseKeypoint{len: 18}, 0, h * w
	for part in 0 .. 18 {
		base := part * hw
		for y in 0 .. h {
			for x in 0 .. w {
				val := heatmaps[base + y * w + x]
				if val <= threshold {
					continue
				}
				left, right := if x > 0 { heatmaps[base + y * w + x - 1] } else { f32(0.0) }, if x + 1 < w {
					heatmaps[base + y * w + x + 1]
				} else {
					f32(0.0)
				}
				up, down := if y > 0 { heatmaps[base + (y - 1) * w + x] } else { f32(0.0) }, if y + 1 < h {
					heatmaps[base + (y + 1) * w + x]
				} else {
					f32(0.0)
				}
				if val >= left && val >= right && val >= up && val >= down && val != left && val != up {
					all_peaks[part] << PoseKeypoint{
						x:     f32(x)
						y:     f32(y)
						score: val
						id:    next_id
					}
					next_id++
				}
			}
		}
	}
	return all_peaks
}

// pose_associate_skeletons performs 10-point PAF line-integral scoring and bipartite grouping.
pub fn pose_associate_skeletons(all_peaks [][]PoseKeypoint, pafs []f32, paf_h int, paf_w int, paf_thresh f32, min_valid_count int, min_total_score f32) !([]PoseKeypoint, []PosePerson) {
	if all_peaks.len != 18 || paf_h <= 0 || paf_w <= 0 || pafs.len != 38 * paf_h * paf_w {
		return error('pose_associate_skeletons: invalid peaks or PAF buffer')
	}
	pn_check_finite(pafs, 'pose_associate_skeletons: pafs')!
	hw := paf_h * paf_w
	mut flat := []PoseKeypoint{}
	for list in all_peaks {
		for kp in list {
			for flat.len <= kp.id {
				flat << PoseKeypoint{}
			}
			flat[kp.id] = kp
		}
	}
	mut conn_all := [][]PoseLimbMatch{len: 19}
	mut cands := []PoseLimbMatch{}
	mut used_a := map[int]bool{}
	mut used_b := map[int]bool{}
	for k in 0 .. 19 {
		ca, cb := all_peaks[int(body18_limbs_flat[k * 2])], all_peaks[int(body18_limbs_flat[k * 2 + 1])]
		if ca.len == 0 || cb.len == 0 {
			continue
		}
		cx, cy := int(body18_paf_flat[k * 2]) * hw, int(body18_paf_flat[k * 2 + 1]) * hw
		cands.clear()
		for a in ca {
			for b in cb {
				dx, dy := f64(b.x - a.x), f64(b.y - a.y)
				norm := math.max(0.001, math.sqrt(dx * dx + dy * dy))
				ux, uy := dx / norm, dy / norm
				mut sum_dot, mut above := 0.0, 0
				for s in 0 .. 10 {
					t := f64(s) / 9.0
					sx := core.clamp_i(int(math.round(f64(a.x) + t * dx)), 0, paf_w - 1)
					sy := core.clamp_i(int(math.round(f64(a.y) + t * dy)), 0, paf_h - 1)
					dot := f64(pafs[cx + sy * paf_w + sx]) * ux + f64(pafs[cy + sy * paf_w + sx]) * uy
					sum_dot += dot
					if dot > f64(paf_thresh) {
						above++
					}
				}
				score := sum_dot / 10.0 + math.min(0.0, 0.5 * f64(paf_h) / norm - 1.0)
				if f64(above) / 10.0 > 0.8 && score > 0.0 {
					cands << PoseLimbMatch{ part_a: a.id, part_b: b.id, score: f32(score), limb_idx: k }
				}
			}
		}
		cands.sort(a.score > b.score)
		used_a.clear()
		used_b.clear()
		max_conn := if ca.len < cb.len { ca.len } else { cb.len }
		for c in cands {
			if !used_a[c.part_a] && !used_b[c.part_b] && conn_all[k].len < max_conn {
				used_a[c.part_a], used_b[c.part_b] = true, true
				conn_all[k] << c
			}
		}
	}
	mut subsets, mut scores, mut counts := [][]int{}, []f32{}, []int{}
	for k in 0 .. 19 {
		ia, ib := int(body18_limbs_flat[k * 2]), int(body18_limbs_flat[k * 2 + 1])
		for m in conn_all[k] {
			mut found, mut s_idx := 0, [-1, -1]!
			for j in 0 .. subsets.len {
				if subsets[j][ia] == m.part_a || subsets[j][ib] == m.part_b {
					if found < 2 {
						s_idx[found] = j
					}
					found++
				}
			}
			if found == 1 {
				j1 := s_idx[0]
				if subsets[j1][ib] == -1 && subsets[j1][ia] == m.part_a {
					subsets[j1][ib], counts[j1], scores[j1] = m.part_b, counts[j1] + 1, scores[j1] + flat[m.part_b].score + m.score
				} else if subsets[j1][ia] == -1 && subsets[j1][ib] == m.part_b {
					subsets[j1][ia], counts[j1], scores[j1] = m.part_a, counts[j1] + 1, scores[j1] + flat[m.part_a].score + m.score
				}
			} else if found == 2 {
				j1, j2 := s_idx[0], s_idx[1]
				mut overlap := false
				for p in 0 .. 18 {
					if subsets[j1][p] >= 0 && subsets[j2][p] >= 0 {
						overlap = true
						break
					}
				}
				if !overlap {
					for p in 0 .. 18 {
						if subsets[j2][p] >= 0 {
							subsets[j1][p] = subsets[j2][p]
						}
					}
					counts[j1], scores[j1] = counts[j1] + counts[j2], scores[j1] + scores[j2] + m.score
					subsets.delete(j2)
					scores.delete(j2)
					counts.delete(j2)
				}
			} else if found == 0 {
				mut row := []int{len: 18, init: -1}
				row[ia], row[ib] = m.part_a, m.part_b
				subsets << row
				counts << 2
				scores << flat[m.part_a].score + flat[m.part_b].score + m.score
			}
		}
	}
	mut persons := []PosePerson{}
	for j in 0 .. subsets.len {
		if counts[j] < min_valid_count || scores[j] / f32(counts[j]) < min_total_score {
			continue
		}
		mut kp_arr := [18]int{}
		for p in 0 .. 18 {
			kp_arr[p] = subsets[j][p]
		}
		persons << PosePerson{ keypoints: kp_arr, total_score: scores[j], valid_count: counts[j] }
	}
	return flat, persons
}

fn pn_draw_capsule(mut rgb []u8, h int, w int, x1 f32, y1 f32, x2 f32, y2 f32, radius int, color [3]u8, alpha f32) {
	vx, vy, len2, r2 := x2 - x1, y2 - y1, (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1), f32(radius * radius)
	x0 := core.clamp_i(int(math.floor(f64(math.min(x1, x2) - f32(radius)))), 0, w - 1)
	xm := core.clamp_i(int(math.ceil(f64(math.max(x1, x2) + f32(radius)))), 0, w - 1)
	y0 := core.clamp_i(int(math.floor(f64(math.min(y1, y2) - f32(radius)))), 0, h - 1)
	ym := core.clamp_i(int(math.ceil(f64(math.max(y1, y2) + f32(radius)))), 0, h - 1)
	for y in y0 .. ym + 1 {
		for x in x0 .. xm + 1 {
			t := math.max(0.0, math.min(1.0, if len2 > 1e-6 {
				f64(((f32(x) - x1) * vx + (f32(y) - y1) * vy) / len2)
			} else {
				0.0
			}))
			dx, dy := f32(x) - (x1 + f32(t) * vx), f32(y) - (y1 + f32(t) * vy)
			if dx * dx + dy * dy <= r2 {
				base := (y * w + x) * 3
				for c in 0 .. 3 {
					rgb[base + c] = clamp_u8_f32(f32(rgb[base + c]) * (1.0 - alpha) + f32(color[c]) * alpha)
				}
			}
		}
	}
}

// pose_rasterize_skeletons renders 18-keypoint colored limbs and joints onto an RGB8 canvas.
pub fn pose_rasterize_skeletons(flat_peaks []PoseKeypoint, persons []PosePerson, canvas_h int, canvas_w int, scale_y f32, scale_x f32, stick_radius int, joint_radius int) ![]u8 {
	if canvas_h <= 0 || canvas_w <= 0 || stick_radius < 0 || joint_radius < 0 {
		return error('pose_rasterize_skeletons: invalid canvas/radius args')
	}
	mut canvas := []u8{len: canvas_h * canvas_w * 3}
	for p in persons {
		for li in 0 .. 19 {
			ia, ib := p.keypoints[int(body18_limbs_flat[li * 2])], p.keypoints[int(body18_limbs_flat[li * 2 + 1])]
			if ia >= 0 && ib >= 0 && ia < flat_peaks.len && ib < flat_peaks.len {
				a, b := flat_peaks[ia], flat_peaks[ib]
				pn_draw_capsule(mut canvas, canvas_h, canvas_w, a.x * scale_x, a.y * scale_y, b.x * scale_x, b.y * scale_y, stick_radius, pn_unpack_rgb(body18_colors_rgb[li]), 0.6)
			}
		}
		for ji in 0 .. 18 {
			idx := p.keypoints[ji]
			if idx >= 0 && idx < flat_peaks.len {
				kp := flat_peaks[idx]
				pn_draw_capsule(mut canvas, canvas_h, canvas_w, kp.x * scale_x, kp.y * scale_y, kp.x * scale_x, kp.y * scale_y, joint_radius, pn_unpack_rgb(body18_colors_rgb[ji]), 1.0)
			}
		}
	}
	return canvas
}

// 4. Line Segment Detection: Inverted-Residual FPN + Gradient-Orientation LSD.

pub struct LineSegConfig {
pub:
	in_channels     int = 3
	stem_channels   int = 16
	hidden_channels int = 32
	expand_ratio    int = 2
	eps             f32 = 1e-5
}

struct PnInvResBlock {
	pw_exp   PnConvBn
	dw       PnConvBn
	pw_proj  PnConvBn
	residual bool
}

pub struct LineSegWeights {
	cfg        LineSegConfig
	stem       PnConvBn
	blocks     []PnInvResBlock
	fpn_lat1   PnConvLayer
	fpn_lat2   PnConvLayer
	head_score PnConvLayer
	head_disp  PnConvLayer
}

pub struct LineSegment {
pub:
	x1    f32
	y1    f32
	x2    f32
	y2    f32
	score f32
}

fn pn_load_inv_res(hdr &core.SafetensorsHeader, prefix string, c_in int, c_out int, stride int, expand_ratio int, eps f32) !PnInvResBlock {
	cm := c_in * expand_ratio
	return PnInvResBlock{
		pw_exp:   pn_load_conv_bn(hdr, '${prefix}.exp', c_in, cm, 1, 1, 0, 1, eps)!
		dw:       pn_load_conv_bn(hdr, '${prefix}.dw', cm, cm, 3, stride, 1, cm, eps)!
		pw_proj:  pn_load_conv_bn(hdr, '${prefix}.proj', cm, c_out, 1, 1, 0, 1, eps)!
		residual: stride == 1 && c_in == c_out
	}
}

fn (b &PnInvResBlock) forward(x []f32, h int, w int) !([]f32, int, int) {
	e, eh, ew := b.pw_exp.forward(x, h, w, true, false)!
	d, dh, dw := b.dw.forward(e, eh, ew, true, false)!
	mut p, ph, pw := b.pw_proj.forward(d, dh, dw, false, false)!
	if b.residual {
		pn_add_inplace(mut p, x)!
	}
	return p, ph, pw
}

// load_line_seg_weights strictly loads inverted-residual FPN line-segment head weights.
pub fn load_line_seg_weights(path string, cfg LineSegConfig) !LineSegWeights {
	if cfg.in_channels <= 0 || cfg.stem_channels <= 0 || cfg.hidden_channels <= 0 || cfg.expand_ratio <= 0 {
		return error('load_line_seg_weights: invalid LineSegConfig')
	}
	hdr := core.read_safetensors_header(path)!
	sc, hc := cfg.stem_channels, cfg.hidden_channels
	return LineSegWeights{
		cfg:        cfg
		stem:       pn_load_conv_bn(&hdr, 'lineseg.stem', cfg.in_channels, sc, 3, 2, 1, 1, cfg.eps)!
		blocks:     [
			pn_load_inv_res(&hdr, 'lineseg.block.0', sc, sc, 1, cfg.expand_ratio, cfg.eps)!,
			pn_load_inv_res(&hdr, 'lineseg.block.1', sc, hc, 2, cfg.expand_ratio, cfg.eps)!,
			pn_load_inv_res(&hdr, 'lineseg.block.2', hc, hc, 1, cfg.expand_ratio, cfg.eps)!,
		]
		fpn_lat1:   pn_load_conv(&hdr, 'lineseg.fpn.lat1', sc, hc, 1, 1, 0, 1, true, false)!
		fpn_lat2:   pn_load_conv(&hdr, 'lineseg.fpn.lat2', hc, hc, 1, 1, 0, 1, true, false)!
		head_score: pn_load_conv(&hdr, 'lineseg.head.score', hc, 1, 1, 1, 0, 1, true, false)!
		head_disp:  pn_load_conv(&hdr, 'lineseg.head.disp', hc, 4, 1, 1, 0, 1, true, false)!
	}
}

// line_seg_head_forward outputs (score_map [1,fh,fw], disp_map [4,fh,fw], fh, fw).
pub fn line_seg_head_forward(model &LineSegWeights, nchw []f32, h int, w int) !([]f32, []f32, int, int) {
	pn_check_finite(nchw, 'line_seg_head_forward: input')!
	s0, h0, w0 := model.stem.forward(nchw, h, w, true, false)!
	b0, h1, w1 := model.blocks[0].forward(s0, h0, w0)!
	b1, h2, w2 := model.blocks[1].forward(b0, h1, w1)!
	b2, h3, w3 := model.blocks[2].forward(b1, h2, w2)!
	mut l1, _, _ := model.fpn_lat1.forward(b0, h1, w1)!
	l2, _, _ := model.fpn_lat2.forward(b2, h3, w3)!
	pn_add_inplace(mut l1, pn_bilinear_resize_nchw(l2, model.cfg.hidden_channels, h3, w3, h1, w1, false)!)!
	mut score, fh, fw := model.head_score.forward(l1, h1, w1)!
	for i in 0 .. score.len {
		score[i] = f32(1.0 / (1.0 + math.exp(-f64(score[i]))))
	}
	disp, _, _ := model.head_disp.forward(l1, h1, w1)!
	pn_check_finite(score, 'line_seg_head_forward: score')!
	pn_check_finite(disp, 'line_seg_head_forward: disp')!
	return score, disp, fh, fw
}

// line_seg_decode_heatmap decodes peak centers and displacements into LineSegment entries.
pub fn line_seg_decode_heatmap(score_map []f32, disp_map []f32, fh int, fw int, score_thresh f32, min_len f32, scale_y f32, scale_x f32) ![]LineSegment {
	hw := fh * fw
	if fh <= 0 || fw <= 0 || score_map.len != hw || disp_map.len != 4 * hw
		|| !core.is_finite_f32(scale_x) || !core.is_finite_f32(scale_y) || scale_x <= 0.0 || scale_y <= 0.0 {
		return error('line_seg_decode_heatmap: invalid map dims/scales')
	}
	pn_check_finite(score_map, 'line_seg_decode_heatmap: score')!
	pn_check_finite(disp_map, 'line_seg_decode_heatmap: disp')!
	max_x := f32(math.max(0.0, f64(fw) * f64(scale_x) - 1.0))
	max_y := f32(math.max(0.0, f64(fh) * f64(scale_y) - 1.0))
	mut segs := []LineSegment{}
	for y in 0 .. fh {
		for x in 0 .. fw {
			idx := y * fw + x
			sc := score_map[idx]
			if sc < score_thresh {
				continue
			}
			mut is_peak := true
			for dy in -1 .. 2 {
				for dx in -1 .. 2 {
					yy, xx := y + dy, x + dx
					if (dx != 0 || dy != 0) && yy >= 0 && yy < fh && xx >= 0 && xx < fw && score_map[yy * fw + xx] > sc {
						is_peak = false
					}
				}
			}
			if !is_peak {
				continue
			}
			x1 := f32(math.max(0.0, math.min(f64(max_x), f64((f32(x) + disp_map[idx]) * scale_x))))
			y1 := f32(math.max(0.0, math.min(f64(max_y), f64((f32(y) + disp_map[hw + idx]) * scale_y))))
			x2 := f32(math.max(0.0, math.min(f64(max_x), f64((f32(x) + disp_map[2 * hw + idx]) * scale_x))))
			y2 := f32(math.max(0.0, math.min(f64(max_y), f64((f32(y) + disp_map[3 * hw + idx]) * scale_y))))
			if math.sqrt(f64((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1))) >= f64(min_len) {
				segs << LineSegment{ x1: x1, y1: y1, x2: x2, y2: y2, score: sc }
			}
		}
	}
	return segs
}

// detect_line_segments_grad runs deterministic gradient-orientation region-growing line detection.
pub fn detect_line_segments_grad(rgb []u8, h int, w int, grad_thresh f32, min_len f32, angle_tol_deg f32) ![]LineSegment {
	if h <= 0 || w <= 0 || rgb.len != h * w * 3 || !core.is_finite_f32(grad_thresh)
		|| !core.is_finite_f32(min_len) || !core.is_finite_f32(angle_tol_deg)
		|| grad_thresh <= 0.0 || min_len <= 0.0 || angle_tol_deg <= 0.0 || angle_tol_deg >= 90.0 {
		return error('detect_line_segments_grad: invalid args')
	}
	gray := build_gray_plane(rgb, h, w)
	hw := h * w
	mut mag := []f32{len: hw}
	mut ang := []f64{len: hw}
	mut order := []int{}
	for y in 0 .. h {
		for x in 0 .. w {
			gx, gy := scharr_at(gray, h, w, y, x)
			idx := y * w + x
			mag[idx], ang[idx] = f32(math.sqrt(f64(gx * gx + gy * gy)) / 32.0), math.atan2(f64(gx), f64(-gy))
			if mag[idx] >= grad_thresh {
				order << idx
			}
		}
	}
	order.sort_with_compare(fn [mag] (a &int, b &int) int {
		return if mag[*a] > mag[*b] {
			-1
		} else if mag[*a] < mag[*b] {
			1
		} else {
			0
		}
	})
	tol := f64(angle_tol_deg) * math.pi / 180.0
	mut used := []bool{len: hw}
	mut segs := []LineSegment{}
	for seed in order {
		if used[seed] {
			continue
		}
		used[seed] = true
		mut region := [seed]
		// Double-angle undirected orientation so 1 deg and 179 deg merge seamlessly.
		mut sum_cos, mut sum_sin := math.cos(2.0 * ang[seed]), math.sin(2.0 * ang[seed])
		for head := 0; head < region.len; head++ {
			cur := region[head]
			cy, cx, reg_ang := cur / w, cur % w, 0.5 * math.atan2(sum_sin, sum_cos)
			for dy in -1 .. 2 {
				for dx in -1 .. 2 {
					yy, xx := cy + dy, cx + dx
					if (dx == 0 && dy == 0) || yy < 0 || yy >= h || xx < 0 || xx >= w {
						continue
					}
					ni := yy * w + xx
					d2 := 2.0 * (ang[ni] - reg_ang)
					if !used[ni] && mag[ni] >= grad_thresh
						&& 0.5 * math.abs(math.atan2(math.sin(d2), math.cos(d2))) <= tol {
						used[ni] = true
						region << ni
						sum_cos += math.cos(2.0 * ang[ni])
						sum_sin += math.sin(2.0 * ang[ni])
					}
				}
			}
		}
		if region.len < 3 {
			continue
		}
		mut sw, mut mx, mut my, mut cxx, mut cyy, mut cxy := 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
		for idx in region {
			wt := f64(mag[idx])
			sw, mx, my = sw + wt, mx + wt * f64(idx % w), my + wt * f64(idx / w)
		}
		mx, my = mx / sw, my / sw
		for idx in region {
			wt, dx, dy := f64(mag[idx]), f64(idx % w) - mx, f64(idx / w) - my
			cxx, cyy, cxy = cxx + wt * dx * dx, cyy + wt * dy * dy, cxy + wt * dx * dy
		}
		theta := 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
		vx, vy := math.cos(theta), math.sin(theta)
		mut t_min, mut t_max := 1e300, -1e300
		for idx in region {
			t := (f64(idx % w) - mx) * vx + (f64(idx / w) - my) * vy
			t_min, t_max = math.min(t_min, t), math.max(t_max, t)
		}
		if t_max - t_min >= f64(min_len) {
			segs << LineSegment{ x1: f32(mx + t_min * vx), y1: f32(my + t_min * vy), x2: f32(mx + t_max * vx), y2: f32(my + t_max * vy), score: f32(sw / f64(region.len)) }
		}
	}
	return segs
}

fn pn_clip_line_liang_barsky(x0 f64, y0 f64, x1 f64, y1 f64, max_x f64, max_y f64) (bool, f64, f64, f64, f64) {
	dx, dy := x1 - x0, y1 - y0
	mut t0, mut t1 := 0.0, 1.0
	ps := [-dx, dx, -dy, dy]!
	qs := [x0, max_x - x0, y0, max_y - y0]!
	for i in 0 .. 4 {
		p, q := ps[i], qs[i]
		if math.abs(p) < 1e-12 {
			if q < 0.0 {
				return false, 0.0, 0.0, 0.0, 0.0
			}
			continue
		}
		r := q / p
		if p < 0.0 {
			if r > t1 { return false, 0.0, 0.0, 0.0, 0.0 }
			if r > t0 { t0 = r }
		} else {
			if r < t0 { return false, 0.0, 0.0, 0.0, 0.0 }
			if r < t1 { t1 = r }
		}
	}
	return true, x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy
}

// rasterize_line_segments renders segments with anti-aliased sub-pixel line rasterization.
pub fn rasterize_line_segments(segments []LineSegment, h int, w int, color [3]u8) ![]u8 {
	if h <= 0 || w <= 0 {
		return error('rasterize_line_segments: invalid canvas dims ${w}x${h}')
	}
	mut out := []u8{len: h * w * 3}
	max_x, max_y := f64(w - 1), f64(h - 1)
	for i, s in segments {
		if !core.is_finite_f32(s.x1) || !core.is_finite_f32(s.y1) || !core.is_finite_f32(s.x2) || !core.is_finite_f32(s.y2) {
			return error('rasterize_line_segments: non-finite segment endpoint at index ${i}')
		}
		ok, cx0, cy0, cx1, cy1 := pn_clip_line_liang_barsky(f64(s.x1), f64(s.y1), f64(s.x2), f64(s.y2), max_x, max_y)
		if !ok {
			continue
		}
		mut x0, mut y0, mut x1, mut y1 := cx0, cy0, cx1, cy1
		steep := math.abs(y1 - y0) > math.abs(x1 - x0)
		if steep {
			x0, y0, x1, y1 = y0, x0, y1, x1
		}
		if x0 > x1 {
			x0, x1, y0, y1 = x1, x0, y1, y0
		}
		grad := if math.abs(x1 - x0) < 1e-6 { 0.0 } else { (y1 - y0) / (x1 - x0) }
		xi0, steps := int(math.floor(x0)), int(math.ceil(x1)) - int(math.floor(x0))
		mut y := y0 + grad * (f64(xi0) - x0)
		for k in 0 .. steps + 1 {
			xi, yi, f := xi0 + k, int(math.floor(y)), y - math.floor(y)
			for off in 0 .. 2 {
				px, py := if steep { yi + off } else { xi }, if steep { xi } else { yi + off }
				alpha := math.min(1.0, if off == 0 { 1.0 - f } else { f })
				if px >= 0 && px < w && py >= 0 && py < h && alpha > 0.0 {
					base := (py * w + px) * 3
					for c in 0 .. 3 {
						v := f64(out[base + c]) * (1.0 - alpha) + f64(color[c]) * alpha
						if v > f64(out[base + c]) {
							out[base + c] = clamp_u8_f32(f32(v))
						}
					}
				}
			}
			y += grad
		}
	}
	return out
}
