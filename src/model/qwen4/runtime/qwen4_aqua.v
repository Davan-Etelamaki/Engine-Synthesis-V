module runtime

import cuda
import loader.manifest
import math
import model.adapters
import os

fn load_aqua_f16_tensor(sf manifest.SafetensorsFile, name string) !([]u16, int, int) {
	meta := sf.tensors[name] or { return error('AQUA predictor tensor missing: ${name}') }
	if meta.shape.len != 2 {
		return error('AQUA predictor tensor ${name} must be 2-D, got ${meta.shape.len}D')
	}
	rows := int(meta.shape[0])
	cols := int(meta.shape[1])
	if rows <= 0 || cols <= 0 {
		return error('AQUA predictor tensor ${name} has invalid shape ${meta.shape}')
	}
	if meta.dtype != 'F16' && meta.dtype != 'BF16' {
		return error('AQUA predictor tensor ${name} must be F16/BF16, got ${meta.dtype}')
	}
	loc := manifest.TensorLoc{
		shard_idx:   0
		shard_path:  sf.path
		data_offset: sf.data_offset
		meta:        meta
	}
	raw := manifest.read_tensor_loc_bytes(loc)!
	if raw.len != rows * cols * 2 {
		return error('AQUA predictor tensor ${name} byte length ${raw.len} != ${rows * cols * 2}')
	}
	mut out := []u16{len: rows * cols}
	is_bf16 := meta.dtype == 'BF16'
	for i := 0; i < rows * cols; i++ {
		v := u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
		bits := if is_bf16 { adapters.bf16_to_f16_bits(v) } else { v }
		fv := adapters.f16_bits_to_f32(bits)
		if math.is_nan(fv) || math.is_inf(fv, 0) {
			return error('AQUA predictor tensor ${name} has non-finite value at element ${i}')
		}
		out[i] = bits
	}
	return out, rows, cols
}

fn aqua_scratch_allocated(st &AquaKvRuntimeState) bool {
	return st.scratch_allocs > 0
}

// release_aqua_kv_resources frees every AQUA predictor weight, SGF delta staging
// pointer and reusable scratch buffer owned by the model, synchronizing the
// compute stream first so no live async buffer is freed underneath in-flight
// kernels (Rule 22). Safe to call repeatedly and on reload.
pub fn (mut wl Qwen4WeightLoader) release_aqua_kv_resources() {
	mut m := wl.arenas
	mut st := &wl.aqua_state
	// Any captured graph may reference predictor, SGF or scratch device pointers
	// that are about to be freed; invalidate before the synchronize/free sequence.
	m.graph_runner.invalidate_captured()
	m.mtp_head.step_graph_captured = false
	if cuda.is_cuda_enabled() {
		rc := cuda.stream_synchronize(m.streams.compute)
		if rc != 0 {
			eprintln('[aqua] WARN: stream_synchronize before scratch release failed: rc=${rc}')
		}
	}
	for _, p in st.predictors {
		if p.w_dev != unsafe { nil } {
			cuda.free_device(p.w_dev)
		}
		if p.b_dev != unsafe { nil } {
			cuda.free_device(p.b_dev)
		}
	}
	st.predictors = map[int]AquaPredictorWeights{}
	for _, p in st.fused {
		if p.w_dev != unsafe { nil } {
			cuda.free_device(p.w_dev)
		}
		if p.b_dev != unsafe { nil } {
			cuda.free_device(p.b_dev)
		}
	}
	st.fused = map[int]AquaPredictorWeights{}
	for _, d in st.sgf_delta_dev {
		if d != unsafe { nil } {
			cuda.free_device(d)
		}
	}
	st.sgf_delta_dev = map[u64]voidptr{}
	st.sgf_delta_bytes = map[u64]int{}
	st.sgf_last_pos = map[u64]int{}
	for _, sc in st.scratch {
		if sc.pred_out != unsafe { nil } {
			cuda.free_device(sc.pred_out)
		}
		if sc.codes != unsafe { nil } {
			cuda.free_device(sc.codes)
		}
		if sc.scales != unsafe { nil } {
			cuda.free_device(sc.scales)
		}
		if sc.rec_k != unsafe { nil } {
			cuda.free_device(sc.rec_k)
		}
		if sc.anc_codes != unsafe { nil } {
			cuda.free_device(sc.anc_codes)
		}
		if sc.anc_scales != unsafe { nil } {
			cuda.free_device(sc.anc_scales)
		}
		if sc.anc_mins != unsafe { nil } {
			cuda.free_device(sc.anc_mins)
		}
		if sc.rec_v != unsafe { nil } {
			cuda.free_device(sc.rec_v)
		}
		if sc.fused_v != unsafe { nil } {
			cuda.free_device(sc.fused_v)
		}
		st.scratch_releases++
	}
	st.scratch = map[string]AquaKvScratch{}
	if aqua_scratch_allocated(st) {
		eprintln('[aqua] released scratch allocs=${st.scratch_allocs} releases=${st.scratch_releases}')
	}
	st.loaded = false
}

pub fn (mut wl Qwen4WeightLoader) load_aqua_predictors() ! {
	mut m := wl.arenas
	mut st := &wl.aqua_state
	m.graph_runner.invalidate_captured()
	m.mtp_head.step_graph_captured = false
	if !st.enabled {
		return
	}
	if st.predictor_path.len == 0 {
		return error('ESV_AQUA_KV requires ESV_AQUA_PREDICTOR_PATH pointing to calibrated predictor safetensors')
	}
	if !os.is_file(st.predictor_path) {
		return error('AQUA predictor file not found: ${st.predictor_path}')
	}
	// Reloading must not leak the previous predictor/shared scratch device buffers.
	wl.release_aqua_kv_resources()
	dims := m.model_dims()
	kv_dim := dims.num_kv_heads * dims.head_dim
	sf := manifest.open_safetensors_header(st.predictor_path)!
	mut loaded_layers := 0
	mut completed := false
	defer {
		if !completed {
			wl.release_aqua_kv_resources()
		}
	}
	for lw in m.layer_weights {
		if lw.kind != .qsa_full_attention {
			continue
		}
		w_name := 'layers.${lw.idx}.predict.weight'
		b_name := 'layers.${lw.idx}.predict.bias'
		w, wr, wc := load_aqua_f16_tensor(sf, w_name)!
		b, br, bc := load_aqua_f16_tensor(sf, b_name)!
		if wr != kv_dim || wc != dims.hidden_dim * 2 || bc != kv_dim || br != 1 {
			return error('AQUA predictor layer ${lw.idx} geometry mismatch: weight=${wr}x${wc} bias=${br}x${bc}, expected ${kv_dim}x${dims.hidden_dim * 2} and 1x${kv_dim}')
		}
		fw_name := 'layers.${lw.idx}.fused.weight'
		fb_name := 'layers.${lw.idx}.fused.bias'
		// The execution path always runs the fused predictor for every QSA layer;
		// a file with predict.* but missing fused.* must fail at load, not at the
		// first forward step.
		if _ := sf.tensors[fw_name] {
		} else {
			return error('AQUA fused predictor tensor missing: ${fw_name} (required for layer ${lw.idx})')
		}
		if _ := sf.tensors[fb_name] {
		} else {
			return error('AQUA fused predictor tensor missing: ${fb_name} (required for layer ${lw.idx})')
		}
		fw, fr, fc := load_aqua_f16_tensor(sf, fw_name)!
		fb, fbr, fbc := load_aqua_f16_tensor(sf, fb_name)!
		if fr != kv_dim || fc != dims.hidden_dim || fbc != kv_dim || fbr != 1 {
			return error('AQUA fused predictor layer ${lw.idx} geometry mismatch: weight=${fr}x${fc} bias=${fbr}x${fbc}, expected ${kv_dim}x${dims.hidden_dim} and 1x${kv_dim}')
		}
		w_dev := cuda.malloc_device(u64(w.len) * 2)!
		b_dev := cuda.malloc_device(u64(b.len) * 2) or {
			cuda.free_device(w_dev)
			return err
		}
		rc_w := m.streams.dma_h2d_sync(w_dev, w.data, u64(w.len) * 2)
		if rc_w != 0 {
			cuda.free_device(w_dev)
			cuda.free_device(b_dev)
			return error('AQUA predictor layer ${lw.idx} weight H2D failed: rc=${rc_w}')
		}
		rc_b := m.streams.dma_h2d_sync(b_dev, b.data, u64(b.len) * 2)
		if rc_b != 0 {
			cuda.free_device(w_dev)
			cuda.free_device(b_dev)
			return error('AQUA predictor layer ${lw.idx} bias H2D failed: rc=${rc_b}')
		}
		st.predictors[lw.idx] = AquaPredictorWeights{
			d_in:  dims.hidden_dim * 2
			d_out: kv_dim
			w_dev: w_dev
			b_dev: b_dev
			loaded: true
		}
		fw_dev := cuda.malloc_device(u64(fw.len) * 2)!
		fb_dev := cuda.malloc_device(u64(fb.len) * 2) or {
			cuda.free_device(fw_dev)
			return err
		}
		rc_fw := m.streams.dma_h2d_sync(fw_dev, fw.data, u64(fw.len) * 2)
		if rc_fw != 0 {
			cuda.free_device(fw_dev)
			cuda.free_device(fb_dev)
			return error('AQUA fused predictor layer ${lw.idx} weight H2D failed: rc=${rc_fw}')
		}
		rc_fb := m.streams.dma_h2d_sync(fb_dev, fb.data, u64(fb.len) * 2)
		if rc_fb != 0 {
			cuda.free_device(fw_dev)
			cuda.free_device(fb_dev)
			return error('AQUA fused predictor layer ${lw.idx} bias H2D failed: rc=${rc_fb}')
		}
		st.fused[lw.idx] = AquaPredictorWeights{
			d_in:  dims.hidden_dim
			d_out: kv_dim
			w_dev: fw_dev
			b_dev: fb_dev
			loaded: true
		}
		loaded_layers++
	}
	if loaded_layers == 0 {
		return error('AQUA predictor file has no attention-layer predictors: ${st.predictor_path}')
	}
	st.loaded = true
	completed = true
	println('[aqua] loaded calibrated predictors layers=${loaded_layers} path=${st.predictor_path}')
}

// SgfBatchSegment describes one contiguous run of token rows in the live K
// buffer that belongs to a single sequence slot for SGF rerotation.
pub struct SgfBatchSegment {
pub:
	slot      int
	row_start int
	row_count int
	start_pos int
}

// sgf_plan_segments maps the live K rows [0, rows) onto per-slot segments using
// the same batch-major layout the attention/KV writers consume. With no
// slot_ids (single-sequence legacy callers such as MTP), every row belongs to
// slot0. With bsz > 1 the caller must supply a layout consistent with rows,
// extra_tokens and positions; an inconsistent layout is rejected rather than
// silently reroping the wrong rows.
pub fn sgf_plan_segments(slot0 int, rows int, extra_tokens int, slot_ids []i32, positions []i32, start_pos int) ![]SgfBatchSegment {
	mut segs := []SgfBatchSegment{}
	if rows <= 0 {
		return segs
	}
	bsz := if slot_ids.len > 0 { slot_ids.len } else { 1 }
	if bsz <= 1 {
		sid := if slot_ids.len == 1 { int(slot_ids[0]) } else { slot0 }
		spos := if positions.len > 0 { int(positions[0]) } else { start_pos }
		segs << SgfBatchSegment{
			slot:      sid
			row_start: 0
			row_count: rows
			start_pos: spos
		}
		return segs
	}
	mut stride := 0
	if extra_tokens > 0 && rows == bsz * extra_tokens {
		stride = extra_tokens
	} else if rows == bsz {
		stride = 1
	} else {
		return error('SGF batch layout: rows=${rows} incompatible with bsz=${bsz} extra_tokens=${extra_tokens}')
	}
	for b in 0..bsz {
		sid := int(slot_ids[b])
		for bp in 0..b {
			if int(slot_ids[bp]) == sid {
				return error('SGF batch layout: duplicate slot id ${sid} at batch indices ${bp} and ${b}')
			}
		}
		spos := if positions.len >= (b + 1) * stride {
			int(positions[b * stride])
		} else if positions.len > b {
			int(positions[b])
		} else {
			start_pos
		}
		segs << SgfBatchSegment{
			slot:      sid
			row_start: b * stride
			row_count: stride
			start_pos: spos
		}
	}
	return segs
}

fn sgf_key_slot(key u64) int {
	return int(u32(key & 0xffffffff))
}

// clear_sgf_slot_state invalidates every SGF last-position entry for a slot and
// zeroes its staged per-row delta buffers. State tracking is deliberately NOT
// gated on live feature flags (Rule 22): a slot reset/restore must clear SGF
// state even when SGF is toggled off so a later re-enable cannot observe a
// stale negative delta. Device writes are stream-ordered on the compute stream.
pub fn (mut wl Qwen4WeightLoader) clear_sgf_slot_state(slot int) {
	mut m := wl.arenas
	if slot < 0 {
		return
	}
	mut st := &wl.aqua_state
	mut last_keys := []u64{}
	for k, _ in st.sgf_last_pos {
		if sgf_key_slot(k) == slot {
			last_keys << k
		}
	}
	for k in last_keys {
		st.sgf_last_pos.delete(k)
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		for k, d in st.sgf_delta_dev {
			if sgf_key_slot(k) == slot && d != unsafe { nil } {
				bytes := st.sgf_delta_bytes[k] or { 0 }
				if bytes > 0 {
					rc := cuda.memset_async(d, 0, u64(bytes), m.streams.compute)
					if rc != 0 {
						eprintln('[aqua] WARN: clear_sgf_slot_state slot ${slot} delta clear failed: rc=${rc}')
					}
				}
			}
		}
	}
}

// ensure_aqua_scratch returns the (device, stream)-keyed reusable scratch buffers
// for one AQUA-KV call, growing them transactionally. Old buffers are only freed
// after a stream synchronize, so a live async kernel never references freed
// memory; steady-state calls reuse the same nine device buffers per layer.
pub fn (mut wl Qwen4WeightLoader) ensure_aqua_scratch(layer_idx int, pred_bytes u64, codes_bytes u64, scales_bytes u64, rec_bytes u64) !AquaKvScratch {
	mut m := wl.arenas
	mut st := &wl.aqua_state
	dev_id := cuda.current_device() or {
		return error('AQUA layer ${layer_idx}: current_device failed: ${err}')
	}
	skey := aqua_scratch_key(dev_id, m.streams.compute)
	mut sc := st.scratch[skey] or {
		AquaKvScratch{
			device_id:     dev_id
			stream_handle: u64(m.streams.compute)
		}
	}
	if sc.primed && sc.pred_bytes >= pred_bytes && sc.codes_bytes >= codes_bytes
		&& sc.scales_bytes >= scales_bytes && sc.rec_bytes >= rec_bytes {
		st.scratch_reuses++
		return sc
	}
	// Allocate every replacement buffer before touching the live set.
	np := cuda.malloc_device(pred_bytes) or {
		return error('AQUA layer ${layer_idx}: scratch pred_out alloc failed: ${err}')
	}
	nc := cuda.malloc_device(codes_bytes) or {
		cuda.free_device(np)
		return error('AQUA layer ${layer_idx}: scratch codes alloc failed: ${err}')
	}
	ns := cuda.malloc_device(scales_bytes) or {
		cuda.free_device(np)
		cuda.free_device(nc)
		return error('AQUA layer ${layer_idx}: scratch scales alloc failed: ${err}')
	}
	nrk := cuda.malloc_device(rec_bytes) or {
		cuda.free_device(np)
		cuda.free_device(nc)
		cuda.free_device(ns)
		return error('AQUA layer ${layer_idx}: scratch rec_k alloc failed: ${err}')
	}
	nac := cuda.malloc_device(codes_bytes) or {
		cuda.free_device(np)
		cuda.free_device(nc)
		cuda.free_device(ns)
		cuda.free_device(nrk)
		return error('AQUA layer ${layer_idx}: scratch anc_codes alloc failed: ${err}')
	}
	nas := cuda.malloc_device(scales_bytes) or {
		cuda.free_device(np)
		cuda.free_device(nc)
		cuda.free_device(ns)
		cuda.free_device(nrk)
		cuda.free_device(nac)
		return error('AQUA layer ${layer_idx}: scratch anc_scales alloc failed: ${err}')
	}
	nam := cuda.malloc_device(scales_bytes) or {
		cuda.free_device(np)
		cuda.free_device(nc)
		cuda.free_device(ns)
		cuda.free_device(nrk)
		cuda.free_device(nac)
		cuda.free_device(nas)
		return error('AQUA layer ${layer_idx}: scratch anc_mins alloc failed: ${err}')
	}
	nrv := cuda.malloc_device(rec_bytes) or {
		cuda.free_device(np)
		cuda.free_device(nc)
		cuda.free_device(ns)
		cuda.free_device(nrk)
		cuda.free_device(nac)
		cuda.free_device(nas)
		cuda.free_device(nam)
		return error('AQUA layer ${layer_idx}: scratch rec_v alloc failed: ${err}')
	}
	nfv := cuda.malloc_device(rec_bytes) or {
		cuda.free_device(np)
		cuda.free_device(nc)
		cuda.free_device(ns)
		cuda.free_device(nrk)
		cuda.free_device(nac)
		cuda.free_device(nas)
		cuda.free_device(nam)
		cuda.free_device(nrv)
		return error('AQUA layer ${layer_idx}: scratch fused_v alloc failed: ${err}')
	}
	if sc.primed {
		// Retiring the old scratch set: captured graphs may embed its pointers, so
		// invalidate them before synchronize/free (never free live graph buffers).
		m.graph_runner.invalidate_captured()
		m.mtp_head.step_graph_captured = false
		if cuda.is_cuda_enabled() {
			rc_sync := cuda.stream_synchronize(m.streams.compute)
			if rc_sync != 0 {
				cuda.free_device(np)
				cuda.free_device(nc)
				cuda.free_device(ns)
				cuda.free_device(nrk)
				cuda.free_device(nac)
				cuda.free_device(nas)
				cuda.free_device(nam)
				cuda.free_device(nrv)
				cuda.free_device(nfv)
				return error('AQUA layer ${layer_idx}: scratch retire stream_synchronize failed: rc=${rc_sync}')
			}
		}
		if sc.pred_out != unsafe { nil } {
			cuda.free_device(sc.pred_out)
		}
		if sc.codes != unsafe { nil } {
			cuda.free_device(sc.codes)
		}
		if sc.scales != unsafe { nil } {
			cuda.free_device(sc.scales)
		}
		if sc.rec_k != unsafe { nil } {
			cuda.free_device(sc.rec_k)
		}
		if sc.anc_codes != unsafe { nil } {
			cuda.free_device(sc.anc_codes)
		}
		if sc.anc_scales != unsafe { nil } {
			cuda.free_device(sc.anc_scales)
		}
		if sc.anc_mins != unsafe { nil } {
			cuda.free_device(sc.anc_mins)
		}
		if sc.rec_v != unsafe { nil } {
			cuda.free_device(sc.rec_v)
		}
		if sc.fused_v != unsafe { nil } {
			cuda.free_device(sc.fused_v)
		}
		st.scratch_grows++
	}
	sc.pred_out = np
	sc.codes = nc
	sc.scales = ns
	sc.rec_k = nrk
	sc.anc_codes = nac
	sc.anc_scales = nas
	sc.anc_mins = nam
	sc.rec_v = nrv
	sc.fused_v = nfv
	sc.pred_bytes = pred_bytes
	sc.codes_bytes = codes_bytes
	sc.scales_bytes = scales_bytes
	sc.rec_bytes = rec_bytes
	sc.primed = true
	st.scratch_allocs += 9
	st.scratch[skey] = sc
	return sc
}

// apply_aqua_kv_pipeline runs the configured AQUA-KV predictor/residual codec and
// SGF per-slot rerotation over the live attention K/V buffers for this layer.
pub fn (mut wl Qwen4WeightLoader) apply_aqua_kv_pipeline(layer_idx int, slot0 int, rows int, hidden_dim int, num_kv_heads int, head_dim int, rotary_dim int, theta f32, start_pos int, slot_ids []i32, positions []i32, extra_tokens int) ! {
	mut m := wl.arenas
	m.graph_runner.invalidate_captured()
	m.mtp_head.step_graph_captured = false
	if m.act.k_buf == unsafe { nil } || m.act.v_buf == unsafe { nil } {
		return error('AQUA/SGF layer ${layer_idx}: live k_buf/v_buf buffers are not allocated')
	}
	kv_dim := num_kv_heads * head_dim
	if rows <= 0 || kv_dim <= 0 {
		return
	}
	if wl.aqua_state.enabled {
		if !wl.aqua_state.loaded {
			return error('AQUA/SGF layer ${layer_idx}: predictors not loaded')
		}
		pred := wl.aqua_state.predictors[layer_idx] or {
			return error('AQUA layer ${layer_idx}: no calibrated predictor weights loaded')
		}
		fused := wl.aqua_state.fused[layer_idx] or {
			return error('AQUA layer ${layer_idx}: no calibrated fused predictor weights loaded')
		}
		if m.act.normed == unsafe { nil } {
			return error('AQUA layer ${layer_idx}: live normed input buffer missing')
		}
		group_size := 32
		groups := (kv_dim + group_size - 1) / group_size
		elems := rows * kv_dim
		pred_bytes := u64(elems) * 2
		codes_bytes := u64(elems) // over-allocated upper bound for 2-bit / 4-bit packed codes
		// Uniform 2-bit residual stores (vmin, step) = 2 f32 values per group.
		scales_bytes := u64(rows * groups) * 8
		rec_bytes := u64(elems) * 2
		sc := wl.ensure_aqua_scratch(layer_idx, pred_bytes, codes_bytes, scales_bytes, rec_bytes)!
		x_b := if m.act.hidden != unsafe { nil } { m.act.hidden } else { m.act.normed }
		rc_p := cuda.aqua_kv_predict_f16(m.act.normed, x_b, pred.w_dev, pred.b_dev, sc.pred_out, i32(rows), i32(hidden_dim), i32(hidden_dim), i32(kv_dim), m.streams.compute)
		if rc_p != 0 {
			return error('AQUA layer ${layer_idx}: aqua_kv_predict_f16 failed: rc=${rc_p}')
		}
		// 2-bit residual codec over live K.
		rc_q := cuda.aqua_kv_quant_residual_2bit(m.act.k_buf, sc.pred_out, unsafe { &u8(sc.codes) }, unsafe { &f32(sc.scales) }, sc.rec_k, i32(rows), i32(kv_dim), i32(group_size), false, m.streams.compute)
		if rc_q != 0 {
			return error('AQUA layer ${layer_idx}: aqua_kv_quant_residual_2bit failed: rc=${rc_q}')
		}
		rc_dq := cuda.aqua_kv_dequant_reconstruct_f16(unsafe { &u8(sc.codes) }, unsafe { &f32(sc.scales) }, sc.pred_out, sc.rec_k, i32(rows), i32(kv_dim), i32(group_size), false, m.streams.compute)
		if rc_dq != 0 {
			return error('AQUA layer ${layer_idx}: aqua_kv_dequant_reconstruct_f16 failed: rc=${rc_dq}')
		}
		rc_ck := cuda.memcpy_async(m.act.k_buf, sc.rec_k, rec_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_ck != 0 {
			return error('AQUA layer ${layer_idx}: K reconstruction copy failed: rc=${rc_ck}')
		}
		// Anchor QSA layer uses 4-bit anchor quant+dequant directly on live V;
		// non-anchor QSA layers quantize the 2-bit residual against the fused
		// predictor and reconstruct V in one pass via aqua_kv_fused_predict_dequant_f16.
		mut anchor_layer_idx := 0
		mut found_qsa := false
		for lw in m.layer_weights {
			if lw.kind == .qsa_full_attention {
				anchor_layer_idx = lw.idx
				found_qsa = true
				break
			}
		}
		is_anchor_layer := if found_qsa { layer_idx == anchor_layer_idx } else { layer_idx == 0 }
		if is_anchor_layer {
			rc_aq := cuda.aqua_kv_anchor_4bit_quant_f16(m.act.v_buf, unsafe { &u8(sc.anc_codes) }, unsafe { &f32(sc.anc_scales) }, unsafe { &f32(sc.anc_mins) }, i32(rows), i32(kv_dim), i32(group_size), m.streams.compute)
			if rc_aq != 0 {
				return error('AQUA layer ${layer_idx}: aqua_kv_anchor_4bit_quant_f16 failed: rc=${rc_aq}')
			}
			rc_ad := cuda.aqua_kv_anchor_4bit_dequant_f16(unsafe { &u8(sc.anc_codes) }, unsafe { &f32(sc.anc_scales) }, unsafe { &f32(sc.anc_mins) }, sc.rec_v, i32(rows), i32(kv_dim), i32(group_size), m.streams.compute)
			if rc_ad != 0 {
				return error('AQUA layer ${layer_idx}: aqua_kv_anchor_4bit_dequant_f16 failed: rc=${rc_ad}')
			}
			rc_cv := cuda.memcpy_async(m.act.v_buf, sc.rec_v, rec_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			if rc_cv != 0 {
				return error('AQUA layer ${layer_idx}: anchor V reconstruction copy failed: rc=${rc_cv}')
			}
		} else {
			rc_vp := cuda.aqua_kv_predict_f16(m.act.normed, unsafe { nil }, fused.w_dev, fused.b_dev, sc.pred_out, i32(rows), i32(hidden_dim), 0, i32(kv_dim), m.streams.compute)
			if rc_vp != 0 {
				return error('AQUA layer ${layer_idx}: V aqua_kv_predict_f16 failed: rc=${rc_vp}')
			}
			rc_vq := cuda.aqua_kv_quant_residual_2bit(m.act.v_buf, sc.pred_out, unsafe { &u8(sc.codes) }, unsafe { &f32(sc.scales) }, unsafe { nil }, i32(rows), i32(kv_dim), i32(group_size), false, m.streams.compute)
			if rc_vq != 0 {
				return error('AQUA layer ${layer_idx}: V aqua_kv_quant_residual_2bit failed: rc=${rc_vq}')
			}
			rc_fp := cuda.aqua_kv_fused_predict_dequant_f16(m.act.normed, fused.w_dev, fused.b_dev, unsafe { &u8(sc.codes) }, unsafe { &f32(sc.scales) }, unsafe { nil }, sc.fused_v, i32(rows), i32(hidden_dim), i32(kv_dim), i32(group_size), 0, m.streams.compute)
			if rc_fp != 0 {
				return error('AQUA layer ${layer_idx}: aqua_kv_fused_predict_dequant_f16 failed: rc=${rc_fp}')
			}
			rc_cv := cuda.memcpy_async(m.act.v_buf, sc.fused_v, rec_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			if rc_cv != 0 {
				return error('AQUA layer ${layer_idx}: predicted V reconstruction copy failed: rc=${rc_cv}')
			}
		}
	}
	if wl.aqua_state.sgf_enabled {
		mut st := &wl.aqua_state
		segs := sgf_plan_segments(slot0, rows, extra_tokens, slot_ids, positions, start_pos)!
		mut pending_keys := []u64{}
		mut pending_pos := []int{}
		row_stride_bytes := u64(num_kv_heads) * u64(head_dim) * 2
		mut d_host := []f32{}
		for seg in segs {
			key := sgf_rerope_key(layer_idx, seg.slot)
			prev := st.sgf_last_pos[key] or { -1 }
			delta := if prev >= 0 { f32(seg.start_pos - prev) } else { f32(0.0) }
			delta_bytes := seg.row_count * 4
			mut d_dev := st.sgf_delta_dev[key] or { unsafe { nil } }
			cur_bytes := st.sgf_delta_bytes[key] or { 0 }
			if d_dev == unsafe { nil } || cur_bytes < delta_bytes {
				nd := cuda.malloc_device(u64(delta_bytes)) or {
					return error('SGF layer ${layer_idx} slot ${seg.slot}: delta alloc failed: ${err}')
				}
				if d_dev != unsafe { nil } {
					if cuda.is_cuda_enabled() {
						rc_sync := cuda.stream_synchronize(m.streams.compute)
						if rc_sync != 0 {
							cuda.free_device(nd)
							return error('SGF layer ${layer_idx} slot ${seg.slot}: delta grow synchronize failed: rc=${rc_sync}')
						}
					}
					cuda.free_device(d_dev)
				}
				d_dev = nd
				st.sgf_delta_dev[key] = d_dev
				st.sgf_delta_bytes[key] = delta_bytes
			}
			// Every token row owned by this slot reropes by the slot's delta:
			// stage one delta entry per row and rotate the contiguous row slice.
			d_host.clear()
			for _ in 0 .. seg.row_count {
				d_host << delta
			}
			rc_dh := m.streams.dma_h2d_sync(d_dev, d_host.data, u64(delta_bytes))
			if rc_dh != 0 {
				return error('SGF layer ${layer_idx} slot ${seg.slot}: delta_pos H2D failed: rc=${rc_dh}')
			}
			k_ptr := unsafe { voidptr(u64(m.act.k_buf) + u64(seg.row_start) * row_stride_bytes) }
			rc_s := cuda.sgf_rerope_slots_f16(k_ptr, unsafe { &f32(d_dev) }, i32(seg.row_count), i32(num_kv_heads), i32(head_dim), i32(rotary_dim), theta, f32(1.5), m.streams.compute)
			if rc_s != 0 {
				return error('SGF layer ${layer_idx} slot ${seg.slot}: sgf_rerope_slots_f16 failed: rc=${rc_s}')
			}
			pending_keys << key
			pending_pos << seg.start_pos + seg.row_count
		}
		for i, key in pending_keys {
			st.sgf_last_pos[key] = pending_pos[i]
		}
	}
}
