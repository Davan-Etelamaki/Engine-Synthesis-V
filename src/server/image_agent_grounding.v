// Grounding, media-budget compaction, and loop-safety helpers for the
// Agentic Image Edit Session (/v1/image/agent/edit).
module server

import crypto.sha256
import json2
import math

const image_agent_max_vision_bytes = 16 * 1024 * 1024
const image_agent_empty_grid_n = 20
const image_agent_empty_busy_ratio = 0.035
const image_agent_empty_channel_diff = 14
const image_agent_tail_scan_bytes = 2400
const image_agent_tail_min_pat = 3
const image_agent_tail_max_pat = 200
const image_agent_tail_min_repeats = 8

struct EmptyRegionResult {
	found    bool
	x0       f64
	y0       f64
	x1       f64
	y1       f64
	area_pct f64
}

fn find_largest_empty_region_rgba(rgba []u8, w int, h int) EmptyRegionResult {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return EmptyRegionResult{}
	}
	total_px := i64(w) * i64(h)
	sample_step := if total_px > 65536 {
		s := int(math.sqrt(f64(total_px) / 65536.0))
		if s < 1 { 1 } else { s }
	} else {
		1
	}
	mut bins := []int{len: 32768}
	mut best_bin := 0
	mut best_cnt := 0
	for y := 0; y < h; y += sample_step {
		row_off := y * w * 4
		for x := 0; x < w; x += sample_step {
			idx := row_off + x * 4
			r5 := int(rgba[idx]) >> 3
			g5 := int(rgba[idx + 1]) >> 3
			b5 := int(rgba[idx + 2]) >> 3
			bin := r5 | (g5 << 5) | (b5 << 10)
			cnt := bins[bin] + 1
			bins[bin] = cnt
			if cnt > best_cnt {
				best_cnt = cnt
				best_bin = bin
			}
		}
	}
	if best_cnt == 0 {
		return EmptyRegionResult{}
	}
	bg_r := ((best_bin & 31) << 3) + 4
	bg_g := (((best_bin >> 5) & 31) << 3) + 4
	bg_b := (((best_bin >> 10) & 31) << 3) + 4

	cell_step := if total_px > 262144 { 2 } else { 1 }
	mut heights := []int{len: image_agent_empty_grid_n}
	mut stack := []int{cap: image_agent_empty_grid_n + 1}
	mut best_score := 0.0
	mut best_x0, mut best_y0, mut best_x1, mut best_y1 := 0, 0, 0, 0
	mut best_cells := 0

	for cy := 0; cy < image_agent_empty_grid_n; cy++ {
		py0 := cy * h / image_agent_empty_grid_n
		mut py1 := (cy + 1) * h / image_agent_empty_grid_n
		if py1 <= py0 {
			py1 = if py0 + 1 <= h { py0 + 1 } else { h }
		}
		for cx := 0; cx < image_agent_empty_grid_n; cx++ {
			px0 := cx * w / image_agent_empty_grid_n
			mut px1 := (cx + 1) * w / image_agent_empty_grid_n
			if px1 <= px0 {
				px1 = if px0 + 1 <= w { px0 + 1 } else { w }
			}
			mut cell_px := 0
			mut busy_px := 0
			for y := py0; y < py1; y += cell_step {
				row_off := y * w * 4
				for x := px0; x < px1; x += cell_step {
					idx := row_off + x * 4
					dr := int(rgba[idx]) - bg_r
					dg := int(rgba[idx + 1]) - bg_g
					db := int(rgba[idx + 2]) - bg_b
					adr := if dr < 0 { -dr } else { dr }
					adg := if dg < 0 { -dg } else { dg }
					adb := if db < 0 { -db } else { db }
					if adr > image_agent_empty_channel_diff
						|| adg > image_agent_empty_channel_diff
						|| adb > image_agent_empty_channel_diff {
						busy_px++
					}
					cell_px++
				}
			}
			is_busy := cell_px == 0 || (f64(busy_px) / f64(cell_px)) > image_agent_empty_busy_ratio
			heights[cx] = if is_busy { 0 } else { heights[cx] + 1 }
		}
		stack.clear()
		for cx := 0; cx <= image_agent_empty_grid_n; cx++ {
			cur_h := if cx == image_agent_empty_grid_n { 0 } else { heights[cx] }
			for stack.len > 0 && cur_h < heights[stack[stack.len - 1]] {
				top_idx := stack.pop()
				rect_h := heights[top_idx]
				left := if stack.len == 0 { 0 } else { stack[stack.len - 1] + 1 }
				rect_w := cx - left
				if rect_w > 0 && rect_h > 0 {
					eff_w := math.min(f64(rect_w), 1.7 * f64(rect_h))
					score := eff_w * f64(rect_h)
					if score > best_score {
						best_score = score
						best_x0 = left
						best_y0 = cy - rect_h + 1
						best_x1 = cx
						best_y1 = cy + 1
						best_cells = rect_w * rect_h
					}
				}
			}
			stack << cx
		}
	}
	if best_score <= 0.0 {
		return EmptyRegionResult{}
	}
	gn := f64(image_agent_empty_grid_n)
	return EmptyRegionResult{
		found:    true
		x0:       f64(best_x0) / gn
		y0:       f64(best_y0) / gn
		x1:       f64(best_x1) / gn
		y1:       f64(best_y1) / gn
		area_pct: f64(best_cells) * 100.0 / (gn * gn)
	}
}

fn detect_and_trim_tail_repetition(text string) (string, bool) {
	if text.len < image_agent_tail_min_pat * image_agent_tail_min_repeats {
		return text, false
	}
	tail_start := if text.len > image_agent_tail_scan_bytes {
		text.len - image_agent_tail_scan_bytes
	} else {
		0
	}
	tail := text[tail_start..]
	max_pat := if tail.len / image_agent_tail_min_repeats < image_agent_tail_max_pat {
		tail.len / image_agent_tail_min_repeats
	} else {
		image_agent_tail_max_pat
	}
	for pat_len := image_agent_tail_min_pat; pat_len <= max_pat; pat_len++ {
		pat := tail[tail.len - pat_len..]
		mut repeats := 1
		mut pos := tail.len - pat_len
		for pos >= pat_len && tail[pos - pat_len..pos] == pat {
			repeats++
			pos -= pat_len
		}
		if repeats >= image_agent_tail_min_repeats {
			mut cut_pos := tail_start + pos
			for cut_pos >= pat_len && text[cut_pos - pat_len..cut_pos] == pat {
				cut_pos -= pat_len
			}
			for cut_pos > 0 && (text[cut_pos] & 0xc0) == 0x80 {
				cut_pos--
			}
			return text[..cut_pos].trim_right(' \t\r\n'), true
		}
	}
	return text, false
}

fn step_down_reasoning_effort(cur string) string {
	return match cur.trim_space().to_lower() {
		'xhigh' { 'high' }
		'high' { 'medium' }
		'medium' { 'low' }
		'low' { 'none' }
		'none' { 'none' }
		else { 'low' }
	}
}

fn build_agent_op_args_sig(args_map map[string]json2.Any, mask_b64 string) string {
	canon := canonical_json_any(json2.Any(args_map))
	mask_tag := if mask_b64.len > 0 { sha256.hexhash(mask_b64)[..16] } else { 'nomask' }
	return sha256.hexhash('${canon}|${mask_tag}')[..24]
}

fn check_and_record_failed_op(mut s ImageAgentSession, tool_name string, args_sig string, failed_or_noop bool) string {
	sig := '${tool_name}@${s.canvas_epoch}:${args_sig}'
	if !failed_or_noop {
		s.last_failed_op_sig = ''
		return ''
	}
	if s.last_failed_op_sig == sig {
		return 'Repeated unchanged failed/no-op ${tool_name} at canvas_v${s.canvas_epoch}: vary parameters, mask, strength, or prompt instead of retrying identically.'
	}
	s.last_failed_op_sig = sig
	return ''
}

struct AgentVisionBudgetPlan {
	orig_msg_idx    int
	orig_img_idx    int
	latest_msg_idx  int
	latest_img_idx  int
	skip_pinned     int
	keep_non_anchor map[u64]bool
}

fn vision_slot_key(mi int, ii int) u64 {
	return (u64(u32(mi)) << 32) | u64(u32(ii))
}

fn plan_agent_vision_budget(s &ImageAgentSession) AgentVisionBudgetPlan {
	orig_b64 := original_anchor_thumb_b64(s)
	latest_b64 := latest_working_image_thumb_b64(s)
	mut orig_msg_idx, mut orig_img_idx := -1, -1
	mut latest_msg_idx, mut latest_img_idx := -1, -1
	for mi, m in s.messages {
		if m.role == 'user' && m.images.len > 0 {
			for ii, img in m.images {
				if img.pinned || img.b64.len == 0 {
					continue
				}
				if orig_msg_idx < 0 && orig_b64.len > 0 && img.b64 == orig_b64 {
					orig_msg_idx = mi
					orig_img_idx = ii
				}
				if latest_b64.len > 0 && latest_b64 != orig_b64 && img.b64 == latest_b64 {
					latest_msg_idx = mi
					latest_img_idx = ii
				}
			}
		}
	}
	mut total_pinned := 0
	mut pinned_sizes := []int{}
	mut non_anchor_keys := []u64{}
	mut non_anchor_sizes := []int{}
	mut used_bytes := i64(0)
	for mi, m in s.messages {
		if m.role == 'user' && m.images.len > 0 {
			for ii, img in m.images {
				if img.b64.len == 0 {
					continue
				}
				if img.pinned {
					total_pinned++
					pinned_sizes << img.b64.len
					continue
				}
				if (mi == orig_msg_idx && ii == orig_img_idx)
					|| (mi == latest_msg_idx && ii == latest_img_idx) {
					used_bytes += i64(img.b64.len)
					continue
				}
				if orig_msg_idx >= 0 && img.b64 == orig_b64 {
					continue
				}
				non_anchor_keys << vision_slot_key(mi, ii)
				non_anchor_sizes << img.b64.len
			}
		}
	}
	skip_pinned := if total_pinned > image_agent_max_ref_attachments {
		total_pinned - image_agent_max_ref_attachments
	} else {
		0
	}
	for i := skip_pinned; i < pinned_sizes.len; i++ {
		used_bytes += i64(pinned_sizes[i])
	}
	anchored_cnt := (if orig_msg_idx >= 0 { 1 } else { 0 }) + (if latest_msg_idx >= 0 { 1 } else { 0 })
	non_anchor_cap := if image_agent_max_kept_vision_frames > anchored_cnt {
		image_agent_max_kept_vision_frames - anchored_cnt
	} else {
		0
	}
	mut keep_non_anchor := map[u64]bool{}
	mut kept_cnt := 0
	for i := non_anchor_keys.len - 1; i >= 0; i-- {
		if kept_cnt >= non_anchor_cap {
			break
		}
		sz := i64(non_anchor_sizes[i])
		if used_bytes + sz > i64(image_agent_max_vision_bytes) {
			continue
		}
		keep_non_anchor[non_anchor_keys[i]] = true
		used_bytes += sz
		kept_cnt++
	}
	return AgentVisionBudgetPlan{
		orig_msg_idx:    orig_msg_idx
		orig_img_idx:    orig_img_idx
		latest_msg_idx:  latest_msg_idx
		latest_img_idx:  latest_img_idx
		skip_pinned:     skip_pinned
		keep_non_anchor: keep_non_anchor
	}
}
