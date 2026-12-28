module model

import cuda
import os
import x.json2

pub struct EphemeralUnitEdit {
pub:
	layer          int
	unit           int
	class_name     string
	scale_gate     f32 = 1.0
	mix_up_to_gate f32
	scale_down     f32 = 1.0
}

pub struct EphemeralLayerPatch {
pub mut:
	units          []i32
	scale_gate     []f32
	mix_up_to_gate []f32
	scale_down     []f32
	d_units        voidptr
	d_sg           voidptr
	d_mug          voidptr
	d_sd           voidptr
	uploaded       bool
}

pub struct EphemeralWeightPatch {
pub mut:
	active      bool
	last_job_id u64
	layers      map[int]EphemeralLayerPatch
}

fn new_ephemeral_weight_patch(edits []EphemeralUnitEdit) EphemeralWeightPatch {
	mut p := EphemeralWeightPatch{}
	p.set_edits(edits)
	return p
}

pub fn parse_ephemeral_edits_any(raw json2.Any) []EphemeralUnitEdit {
	arr := raw.as_array()
	mut out := []EphemeralUnitEdit{cap: arr.len}
	for item in arr {
		em := item.as_map()
		l := (em['layer'] or { continue }).int()
		u := (em['unit'] or { continue }).int()
		cname := (em['class'] or { json2.Any('') }).str()
		sg := f32((em['scale_gate'] or { json2.Any(1.0) }).f64())
		mug := f32((em['mix_up_to_gate'] or { json2.Any(0.0) }).f64())
		sd := f32((em['scale_down'] or { json2.Any(1.0) }).f64())
		out << EphemeralUnitEdit{
			layer:          l
			unit:           u
			class_name:     cname
			scale_gate:     sg
			mix_up_to_gate: mug
			scale_down:     sd
		}
	}
	return out
}

fn load_ephemeral_weight_patch_json(path string, class_filter string) !EphemeralWeightPatch {
	txt := os.read_file(path)!
	raw := json2.decode[json2.Any](txt)!
	root := raw.as_map()
	edits_any := root['edits'] or { return error('ephemeral_weight_patch: missing "edits" array in ${path}') }
	all_edits := parse_ephemeral_edits_any(edits_any)
	mut filtered := []EphemeralUnitEdit{cap: all_edits.len}
	for e in all_edits {
		if class_filter.len == 0 || e.class_name == class_filter {
			filtered << e
		}
	}
	p := new_ephemeral_weight_patch(filtered)
	if p.total_edits() != filtered.len {
		return error('ephemeral_weight_patch: loaded ${p.total_edits()} edits != expected ${filtered.len} in ${path}')
	}
	return p
}

pub fn (mut p EphemeralWeightPatch) set_edits_for_job(job_id u64, edits []EphemeralUnitEdit) {
	if edits.len == 0 {
		if p.active {
			p.clear()
		}
		p.last_job_id = 0
		return
	}
	if p.active && p.last_job_id == job_id && job_id != 0 {
		return
	}
	p.set_edits(edits)
	p.last_job_id = job_id
}

fn (mut p EphemeralWeightPatch) set_edits(edits []EphemeralUnitEdit) {
	p.clear()
	if edits.len == 0 {
		return
	}
	mut by_layer := map[int]EphemeralLayerPatch{}
	for e in edits {
		mut lp := by_layer[e.layer] or { EphemeralLayerPatch{} }
		lp.units << i32(e.unit)
		lp.scale_gate << e.scale_gate
		lp.mix_up_to_gate << e.mix_up_to_gate
		lp.scale_down << e.scale_down
		by_layer[e.layer] = lp
	}
	p.layers = by_layer.move()
	p.active = p.layers.len > 0
}

// EphemeralWeightPatch does not own CUDA graphs; ensure no in-flight kernel references
// patch device buffers before freeing them.
fn (p &EphemeralWeightPatch) invalidate_captured_before_free() {
	if !cuda.is_cuda_enabled() {
		return
	}
	mut has_dev := false
	for _, lp in p.layers {
		if lp.d_units != unsafe { nil } || lp.d_sg != unsafe { nil }
			|| lp.d_mug != unsafe { nil } || lp.d_sd != unsafe { nil } {
			has_dev = true
			break
		}
	}
	if has_dev {
		rc_sync := cuda.device_synchronize()
		if rc_sync != 0 {
			eprintln('[ephemeral_patch] WARN: device_synchronize before free failed: rc=${rc_sync}')
		}
	}
}

pub fn (mut p EphemeralWeightPatch) clear() {
	p.invalidate_captured_before_free()
	if cuda.is_cuda_enabled() {
		for _, lp in p.layers {
			if lp.d_units != unsafe { nil } {
				cuda.free_device(lp.d_units)
			}
			if lp.d_sg != unsafe { nil } {
				cuda.free_device(lp.d_sg)
			}
			if lp.d_mug != unsafe { nil } {
				cuda.free_device(lp.d_mug)
			}
			if lp.d_sd != unsafe { nil } {
				cuda.free_device(lp.d_sd)
			}
		}
	}
	p.layers = map[int]EphemeralLayerPatch{}
	p.active = false
}

pub fn (p &EphemeralWeightPatch) has_layer(layer_idx int) bool {
	if !p.active {
		return false
	}
	lp := p.layers[layer_idx] or { return false }
	return lp.units.len > 0
}

fn (p &EphemeralWeightPatch) total_edits() int {
	if !p.active {
		return 0
	}
	mut n := 0
	for _, lp in p.layers {
		n += lp.units.len
	}
	return n
}

fn free_ephemeral_layer_dev(p &EphemeralWeightPatch, mut lp EphemeralLayerPatch) {
	p.invalidate_captured_before_free()
	if lp.d_units != unsafe { nil } {
		cuda.free_device(lp.d_units)
		lp.d_units = unsafe { nil }
	}
	if lp.d_sg != unsafe { nil } {
		cuda.free_device(lp.d_sg)
		lp.d_sg = unsafe { nil }
	}
	if lp.d_mug != unsafe { nil } {
		cuda.free_device(lp.d_mug)
		lp.d_mug = unsafe { nil }
	}
	if lp.d_sd != unsafe { nil } {
		cuda.free_device(lp.d_sd)
		lp.d_sd = unsafe { nil }
	}
}

fn upload_ephemeral_layer_dev(p &EphemeralWeightPatch, mut lp EphemeralLayerPatch) bool {
	n := lp.units.len
	sz := u64(n) * 4
	mut ok := false
	defer {
		if !ok {
			free_ephemeral_layer_dev(p, mut lp)
		}
	}
	lp.d_units = cuda.malloc_device(sz) or {
		eprintln('[ephemeral_weight_patch] WARN: malloc_device(d_units, ${sz}) failed: ${err}')
		return false
	}
	lp.d_sg = cuda.malloc_device(sz) or {
		eprintln('[ephemeral_weight_patch] WARN: malloc_device(d_sg, ${sz}) failed: ${err}')
		return false
	}
	lp.d_mug = cuda.malloc_device(sz) or {
		eprintln('[ephemeral_weight_patch] WARN: malloc_device(d_mug, ${sz}) failed: ${err}')
		return false
	}
	lp.d_sd = cuda.malloc_device(sz) or {
		eprintln('[ephemeral_weight_patch] WARN: malloc_device(d_sd, ${sz}) failed: ${err}')
		return false
	}
	if cuda.memcpy_sync(lp.d_units, lp.units.data, sz, cuda.cuda_memcpy_host_to_device) != 0 {
		return false
	}
	if cuda.memcpy_sync(lp.d_sg, lp.scale_gate.data, sz, cuda.cuda_memcpy_host_to_device) != 0 {
		return false
	}
	if cuda.memcpy_sync(lp.d_mug, lp.mix_up_to_gate.data, sz, cuda.cuda_memcpy_host_to_device) != 0 {
		return false
	}
	if cuda.memcpy_sync(lp.d_sd, lp.scale_down.data, sz, cuda.cuda_memcpy_host_to_device) != 0 {
		return false
	}
	ok = true
	return true
}

pub fn (mut p EphemeralWeightPatch) apply_mlp_layer(layer_idx int, gate_buf voidptr, up_buf voidptr, out_buf voidptr, rows int, inter_dim int, stream cuda.Stream) int {
	if !p.active || rows <= 0 {
		return 0
	}
	mut lp := p.layers[layer_idx] or { return 0 }
	if lp.units.len == 0 {
		return 0
	}
	if !cuda.is_cuda_enabled() {
		return 0
	}
	if !lp.uploaded {
		if !upload_ephemeral_layer_dev(&p, mut lp) {
			return -1
		}
		lp.uploaded = true
		p.layers[layer_idx] = lp
	}
	return cuda.swiglu_ephemeral_patch_f16(
		gate_buf,
		up_buf,
		out_buf,
		&i32(lp.d_units),
		&f32(lp.d_sg),
		&f32(lp.d_mug),
		&f32(lp.d_sd),
		i32(rows),
		i32(inter_dim),
		i32(lp.units.len),
		stream,
	)
}
