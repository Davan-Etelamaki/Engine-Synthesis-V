module guidance

import math

// RectI represents a half-open integer rectangle [x, x+w) x [y, y+h).
pub struct RectI {
pub:
	x int
	y int
	w int
	h int
}

// EditNodeKind classifies nodes inside a dirty-region tiled edit graph.
enum EditNodeKind {
	source_layer
	adjustment
	mask_ref
	blend_compose
	inpaint_result
}

// EditNode describes a single operation node and its dirty-propagation halo.
pub struct EditNode {
pub:
	id          u64
	kind        EditNodeKind
	parent_id   u64
	op_name     string
	params_hash u64
	enabled     bool = true
	region      RectI
	halo_px     int
}

// TileKey uniquely identifies a cached tile for a node revision and mip level.
pub struct TileKey {
pub:
	node_id   u64
	node_hash u64
	tile_x    int
	tile_y    int
	mip_level int
}

// DirtyTracker accumulates pending dirty rectangles, per-node revision counters,
// and visual edit drift / quantile-clamped parameter state across graph passes.
pub struct DirtyTracker {
pub mut:
	dirty_rects       []RectI
	node_rev          map[u64]u64
	drift_guard       VisualEditDriftGuard
	last_drift_report VisualEditDriftReport
	clamped_strength  f32
	clamped_cfg       f32
	clamped_adjust    f32
}

fn rect_is_empty(r RectI) bool {
	return r.w <= 0 || r.h <= 0
}

fn rect_area_i64(r RectI) i64 {
	if rect_is_empty(r) {
		return 0
	}
	return i64(r.w) * i64(r.h)
}

pub fn intersect_rect(a RectI, b RectI) RectI {
	if rect_is_empty(a) || rect_is_empty(b) {
		return RectI{}
	}
	x0 := math.max(a.x, b.x)
	y0 := math.max(a.y, b.y)
	ax1 := i64(a.x) + i64(a.w)
	bx1 := i64(b.x) + i64(b.w)
	x1 := math.min(ax1, bx1)
	ay1 := i64(a.y) + i64(a.h)
	by1 := i64(b.y) + i64(b.h)
	y1 := math.min(ay1, by1)
	if x1 <= i64(x0) || y1 <= i64(y0) {
		return RectI{}
	}
	return RectI{
		x: x0
		y: y0
		w: int(x1 - i64(x0))
		h: int(y1 - i64(y0))
	}
}

pub fn union_rect(a RectI, b RectI) RectI {
	if rect_is_empty(a) {
		return if rect_is_empty(b) { RectI{} } else { b }
	}
	if rect_is_empty(b) {
		return a
	}
	x0 := math.min(a.x, b.x)
	y0 := math.min(a.y, b.y)
	ax1 := i64(a.x) + i64(a.w)
	bx1 := i64(b.x) + i64(b.w)
	x1 := math.max(ax1, bx1)
	ay1 := i64(a.y) + i64(a.h)
	by1 := i64(b.y) + i64(b.h)
	y1 := math.max(ay1, by1)
	return RectI{
		x: x0
		y: y0
		w: int(x1 - i64(x0))
		h: int(y1 - i64(y0))
	}
}

pub fn rects_overlap(a RectI, b RectI) bool {
	return !rect_is_empty(intersect_rect(a, b))
}

fn rects_touch_or_overlap(a RectI, b RectI) bool {
	if rect_is_empty(a) || rect_is_empty(b) {
		return false
	}
	ax0 := i64(a.x)
	ay0 := i64(a.y)
	ax1 := ax0 + i64(a.w)
	ay1 := ay0 + i64(a.h)
	bx0 := i64(b.x)
	by0 := i64(b.y)
	bx1 := bx0 + i64(b.w)
	by1 := by0 + i64(b.h)
	return ax0 <= bx1 && bx0 <= ax1 && ay0 <= by1 && by0 <= ay1
}

pub fn inflate_rect(r RectI, pad int, bounds RectI) RectI {
	if rect_is_empty(r) || rect_is_empty(bounds) {
		return RectI{}
	}
	p := i64(pad)
	x0 := i64(r.x) - p
	y0 := i64(r.y) - p
	x1 := i64(r.x) + i64(r.w) + p
	y1 := i64(r.y) + i64(r.h) + p
	bx0 := i64(bounds.x)
	by0 := i64(bounds.y)
	bx1 := bx0 + i64(bounds.w)
	by1 := by0 + i64(bounds.h)
	cx0 := math.max(x0, bx0)
	cy0 := math.max(y0, by0)
	cx1 := math.min(x1, bx1)
	cy1 := math.min(y1, by1)
	if cx1 <= cx0 || cy1 <= cy0 {
		return RectI{}
	}
	return RectI{
		x: int(cx0)
		y: int(cy0)
		w: int(cx1 - cx0)
		h: int(cy1 - cy0)
	}
}

pub fn coalesce_dirty_rects(rects []RectI, max_rects int) []RectI {
	mut out := []RectI{cap: rects.len}
	for r in rects {
		if !rect_is_empty(r) {
			out << r
		}
	}
	// Merge all overlapping or touching rectangles to a fixpoint.
	mut merged := true
	for merged {
		merged = false
		mut i := 0
		for i < out.len {
			mut j := i + 1
			for j < out.len {
				if rects_touch_or_overlap(out[i], out[j]) {
					out[i] = union_rect(out[i], out[j])
					out.delete(j)
					merged = true
					continue
				}
				j++
			}
			i++
		}
	}
	// Enforce max_rects cap by greedily merging the pair with minimum area waste.
	if max_rects > 0 {
		for out.len > max_rects {
			mut best_i := 0
			mut best_j := 1
			mut best_waste := i64(0x7fffffffffffffff)
			for i in 0 .. out.len {
				ai := rect_area_i64(out[i])
				for j in i + 1 .. out.len {
					u := union_rect(out[i], out[j])
					waste := rect_area_i64(u) - ai - rect_area_i64(out[j])
					if waste < best_waste {
						best_waste = waste
						best_i = i
						best_j = j
					}
				}
			}
			out[best_i] = union_rect(out[best_i], out[best_j])
			out.delete(best_j)
		}
	}
	return out
}

struct DirtyQueueItem {
	node_id u64
	rect    RectI
}

const max_dirty_tracked_nodes = 4096

fn bump_dirty_node_rev(mut tracker DirtyTracker, id u64) {
	if id !in tracker.node_rev && tracker.node_rev.len >= max_dirty_tracked_nodes {
		tracker.node_rev.clear()
	}
	tracker.node_rev[id] = tracker.node_rev[id] + 1
}

pub fn dirty_propagate(nodes []EditNode, changed_id u64, bounds RectI, mut tracker DirtyTracker) []RectI {
	mut by_id := map[u64]int{}
	mut children := map[u64][]int{}
	for idx, n in nodes {
		by_id[n.id] = idx
		if n.parent_id != 0 {
			mut list := children[n.parent_id]
			list << idx
			children[n.parent_id] = list
		}
	}
	root_idx := by_id[changed_id] or { return []RectI{} }
	root := nodes[root_idx]
	root_halo := if root.halo_px > 0 { root.halo_px } else { 0 }
	root_dirty := inflate_rect(root.region, root_halo, bounds)

	mut visited := map[u64]bool{}
	visited[root.id] = true
	bump_dirty_node_rev(mut tracker, root.id)

	mut propagated := []RectI{}
	if !rect_is_empty(root_dirty) {
		propagated << root_dirty
	}

	mut queue := [DirtyQueueItem{
		node_id: root.id
		rect:    root_dirty
	}]
	mut head := 0
	for head < queue.len {
		item := queue[head]
		head++
		child_indices := children[item.node_id] or { continue }
		for ci in child_indices {
			child := nodes[ci]
			if visited[child.id] {
				continue
			}
			visited[child.id] = true
			bump_dirty_node_rev(mut tracker, child.id)
			child_halo := if child.halo_px > 0 { child.halo_px } else { 0 }
			next_rect := if child.enabled {
				inflate_rect(item.rect, child_halo, bounds)
			} else {
				intersect_rect(item.rect, bounds)
			}
			if !rect_is_empty(next_rect) {
				propagated << next_rect
			}
			queue << DirtyQueueItem{
				node_id: child.id
				rect:    next_rect
			}
		}
	}

	coalesced := coalesce_dirty_rects(propagated, 64)
	for r in coalesced {
		tracker.dirty_rects << r
	}
	next_dirty := coalesce_dirty_rects(tracker.dirty_rects, 64)
	tracker.dirty_rects.clear()
	for r in next_dirty {
		tracker.dirty_rects << r
	}
	if coalesced.len > 0 {
		mut union_dirty := coalesced[0]
		for k := 1; k < coalesced.len; k++ {
			union_dirty = union_rect(union_dirty, coalesced[k])
		}
		// Exact <2, 3, 3> integer transform mapping [x, y, w] -> [x0, y0, x1] for both
		// source (root_dirty) and propagated (union_dirty) boxes without rounding drift.
		box_mat := [i32(root_dirty.x), i32(root_dirty.y), i32(root_dirty.w), i32(union_dirty.x),
			i32(union_dirty.y), i32(union_dirty.w)]
		edge_xform := [i32(1), 0, 1, 0, 1, 0, 0, 0, 1]
		if edges := bilinear_2x_exact_i32(box_mat, edge_xform, 3, 3) {
			bw := f64(bounds.w)
			bh := f64(bounds.h)
			src_desc := [f64(edges[0]) / bw, f64(edges[1]) / bh, f64(edges[2]) / bw,
				f64(root_dirty.h) / bh]
			curr_desc := [f64(edges[3]) / bw, f64(edges[4]) / bh, f64(edges[5]) / bw,
				f64(union_dirty.h) / bh]
			goal_desc := [f64(bounds.x) / bw, f64(bounds.y) / bh,
				f64(bounds.x + bounds.w) / bw, 1.0]
			if !tracker.drift_guard.initialized {
				if guard := new_visual_edit_drift_guard(src_desc, goal_desc, VisualEditDriftConfig{}) {
					tracker.drift_guard = guard
				}
			}
			if tracker.drift_guard.initialized {
				if rep := tracker.drift_guard.evaluate_pass(curr_desc) {
					tracker.last_drift_report = rep
				}
				area_ratio := f32(f64(rect_area_i64(union_dirty)) / f64(rect_area_i64(bounds)))
				base_strength := if tracker.last_drift_report.drift_exceeded {
					area_ratio * f32(0.5)
				} else {
					area_ratio
				}
				if cs, cc, ca := tracker.drift_guard.clamp_edit_params(base_strength, f32(6.5),
					f32(0.0))
				{
					tracker.clamped_strength = cs
					tracker.clamped_cfg = cc
					tracker.clamped_adjust = ca
				}
			}
		}
	}
	return coalesced
}

fn floor_div_i64(a i64, b i64) i64 {
	mut q := a / b
	if (a ^ b) < 0 && a % b != 0 {
		q--
	}
	return q
}

fn ceil_div_i64(a i64, b i64) i64 {
	return -floor_div_i64(-a, b)
}

pub fn tile_keys_for_rect(rect RectI, tile_size int, mip_level int, node_id u64, node_hash u64) []TileKey {
	if rect_is_empty(rect) || tile_size <= 0 || mip_level < 0 || mip_level >= 31 {
		return []TileKey{}
	}
	scale := i64(1) << u64(mip_level)
	mx0 := floor_div_i64(i64(rect.x), scale)
	my0 := floor_div_i64(i64(rect.y), scale)
	mx1 := ceil_div_i64(i64(rect.x) + i64(rect.w), scale)
	my1 := ceil_div_i64(i64(rect.y) + i64(rect.h), scale)
	if mx1 <= mx0 || my1 <= my0 {
		return []TileKey{}
	}
	ts := i64(tile_size)
	tx0 := floor_div_i64(mx0, ts)
	ty0 := floor_div_i64(my0, ts)
	tx1 := floor_div_i64(mx1 - 1, ts)
	ty1 := floor_div_i64(my1 - 1, ts)
	cap := int((tx1 - tx0 + 1) * (ty1 - ty0 + 1))
	mut keys := []TileKey{cap: if cap > 0 { cap } else { 0 }}
	for ty := ty0; ty <= ty1; ty++ {
		for tx := tx0; tx <= tx1; tx++ {
			keys << TileKey{
				node_id:   node_id
				node_hash: node_hash
				tile_x:    int(tx)
				tile_y:    int(ty)
				mip_level: mip_level
			}
		}
	}
	return keys
}
