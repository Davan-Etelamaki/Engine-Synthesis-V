module runtime

import cuda
import loader.exlr8
import loader.fitq
import loader.manifest
import loader.ple
import loader.runtime as loader_rt
import model.adapters
import model.qwen4.infra

// FitqWeightsState holds the validated FITQ container for a .fitq model
// folder. Decoded weights are written into the same device weight arena that
// ShardLoader uses for safetensors checkpoints, and every decoded tensor is
// bound into ShardLoader.device_ptrs before any weight lookup runs.
pub struct FitqWeightsState {
pub mut:
	active    bool
	fitq_file fitq.FitqFile
}

pub fn fitq_align256(n u64) u64 {
	return (n + 255) & ~u64(255)
}

// fitq_decode_engine_f16 decodes a FITQ record to original-basis IEEE f16 bits
// and applies the stacked-expert gate_up/down split when the engine tensor name
// refers to a split projection.
pub fn (mut wl Qwen4WeightLoader) fitq_decode_engine_f16(name string) ![]u16 {
	mut m := wl.arenas
	plan := loader_rt.fitq_decode_plan(&wl.fitq_weights.fitq_file, name)!
	info := fitq.fitq_tensor(&wl.fitq_weights.fitq_file, plan.record) or {
		return error('FITQ record ${plan.record} missing from parser map')
	}
	mut bits := fitq.fitq_decode_tensor_f16_bits(&wl.fitq_weights.fitq_file, plan.record)!
	if info.kind == .exact && info.dtype == 'BF16' {
		bf := fitq.fitq_decode_tensor_bf16_bits(&wl.fitq_weights.fitq_file, plan.record)!
		mut out := []u16{len: bf.len}
		for i, b in bf {
			out[i] = fitq.fitq_f32_to_f16_bits(fitq.fitq_bf16_to_f32(b))
		}
		bits = out.clone()
	}
	if plan.split {
		loc := m.manifest.find_tensor(name) or {
			return error('FITQ split tensor ${name} has no manifest entry')
		}
		if loc.meta.shape.len != 2 {
			return error('FITQ split tensor ${name} has non-2D shape ${loc.meta.shape}')
		}
		row_len := int(loc.meta.shape[1])
		start := plan.first_row * row_len
		count := plan.num_rows * row_len
		if start < 0 || count <= 0 || start + count > bits.len {
			return error('FITQ split tensor ${name}: row range [${plan.first_row}, ${plan.first_row + plan.num_rows}) exceeds decoded rows (${bits.len / row_len})')
		}
		bits = bits[start..start + count].clone()
	}
	if loc := m.manifest.find_tensor(name) {
		if u64(bits.len) * 2 != loc.meta.length {
			return error('FITQ decoded tensor ${name} byte count ${bits.len * 2} != manifest length ${loc.meta.length}')
		}
	}
	return bits
}

// fitq_stage_engine_bytes copies one decoded engine tensor into the weight arena
// and binds its device pointer for ShardLoader lookups. The bytes preserve the
// record's manifest precision exactly (FITQ_DECODED = original-basis F16; exact
// records = their declared dtype).
fn (mut wl Qwen4WeightLoader) fitq_stage_engine_bytes(mut sl loader_rt.ShardLoader, name string, data []u8) !int {
	mut m := wl.arenas
	loc := m.manifest.find_tensor(name) or {
		return error('FITQ engine tensor ${name} missing from manifest')
	}
	if u64(data.len) != loc.meta.length {
		return error('FITQ decoded tensor ${name} byte count ${data.len} != manifest length ${loc.meta.length}')
	}
	aligned := fitq_align256(loc.meta.length)
	if sl.weight_limit > 0 && sl.weight_cursor + aligned > sl.weight_limit {
		return error('weights arena exhausted loading FITQ tensor ${name}')
	}
	dst := unsafe { voidptr(u64(sl.weight_base) + sl.weight_cursor) }
	if !sl.dry_run && data.len > 0 {
		if !cuda.is_cuda_enabled() {
			return error('FITQ weight staging requires CUDA when dry_run=false (tensor ${name}); no host staging path exists for the weight arena')
		}
		rc := m.streams.dma_h2d_sync(dst, data.data, u64(data.len))
		if rc != 0 {
			return error('FITQ H2D copy failed for ${name}: rc=${rc}')
		}
	}
	sl.weight_cursor += aligned
	sl.loaded_bytes += loc.meta.length
	sl.loaded_count++
	sl.device_ptrs[name] = dst
	return 1
}

fn fitq_f16_bits_to_bytes(bits []u16) []u8 {
	mut out := []u8{len: bits.len * 2}
	for i, b in bits {
		out[i * 2] = u8(b & 0xff)
		out[i * 2 + 1] = u8((b >> 8) & 0xff)
	}
	return out
}

// fitq_preload_weights materializes each weight FITQ record exactly once into
// the weight arena matching the normal safetensors staging contract:
//   * FITQ_DECODED records decode to original-basis IEEE f16;
//   * exact BF16 records are converted to IEEE f16 (the kernels consume f16;
//     binding raw BF16 bytes would reinterpret 1.0 as 1.875). This mirrors
//     ShardLoader.stage_loc_to_device, which converts BF16 to F16 on staging;
//   * exact F16/F32/F64/... records copy their exact stored dtype bytes.
// Dense/embedding/head/MTP tensors are staged directly, while routed-expert
// gate_up/down records are split into gate_proj/up_proj/down_proj views.
pub fn (mut wl Qwen4WeightLoader) fitq_preload_weights(mut sl loader_rt.ShardLoader) !int {
	mut m := wl.arenas
	if !wl.fitq_weights.active {
		return error('FITQ preload requested without an opened FITQ container')
	}
	f := &wl.fitq_weights.fitq_file
	exp_mod := f.names.experts
	ple_prefix := ple.fitq_ple_prefix(f)
	mut count := 0
	for rec in fitq.fitq_enumerate(f) {
		info := fitq.fitq_tensor(f, rec) or {
			return error('FITQ record ${rec} missing from parser map')
		}
		if info.kind == .signs {
			continue
		}
		// PLE table records are decoded by PleTable, not the weight arena.
		if ple_prefix.len > 0 && rec.starts_with(ple_prefix + '.') {
			continue
		}
		full := if info.kind == .exact {
			raw := fitq.fitq_read_part(f, rec, 'data')!
			if info.dtype == 'BF16' {
				if raw.len % 2 != 0 {
					return error('FITQ exact BF16 record ${rec} has odd byte length ${raw.len}')
				}
				mut conv := []u8{len: raw.len}
				for bi := 0; bi < raw.len; bi += 2 {
					bits := u16(raw[bi]) | (u16(raw[bi + 1]) << 8)
					f16 := adapters.bf16_to_f16_bits(bits)
					conv[bi] = u8(f16 & 0xff)
					conv[bi + 1] = u8((f16 >> 8) & 0xff)
				}
				conv
			} else {
				raw
			}
		} else {
			bits := fitq.fitq_decode_tensor_f16_bits(f, rec)!
			fitq_f16_bits_to_bytes(bits)
		}
		mut handled := false
		// Direct engine tensor (dense projection, embedding, head, MTP, ...).
		if _ := m.manifest.find_tensor(rec) {
			count += wl.fitq_stage_engine_bytes(mut sl, rec, full)!
			handled = true
		}
		// Routed experts: stacked gate_up -> gate_proj + up_proj; down -> down_proj.
		if exp_mod.len > 0 && rec.contains('.${exp_mod}.') {
			if rec.ends_with('.gate_up') {
				base := rec[..rec.len - '.gate_up'.len]
				if info.shape.len != 2 || info.shape[0] % 2 != 0 {
					return error('FITQ expert record ${rec} is not stacked [2I, D]')
				}
				rows := int(info.shape[0])
				if rows <= 0 || full.len % rows != 0 {
					return error('FITQ expert record ${rec} decoded length ${full.len} not divisible into ${rows} rows')
				}
				row_bytes := full.len / rows
				i_dim := rows / 2
				gate_name := '${base}.gate_proj.weight'
				up_name := '${base}.up_proj.weight'
				if _ := m.manifest.find_tensor(gate_name) {
					count += wl.fitq_stage_engine_bytes(mut sl, gate_name, full[0..i_dim * row_bytes])!
					handled = true
				}
				if _ := m.manifest.find_tensor(up_name) {
					count += wl.fitq_stage_engine_bytes(mut sl, up_name, full[i_dim * row_bytes..2 * i_dim * row_bytes])!
					handled = true
				}
			} else if rec.ends_with('.down') {
				base := rec[..rec.len - '.down'.len]
				down_name := '${base}.down_proj.weight'
				if _ := m.manifest.find_tensor(down_name) {
					count += wl.fitq_stage_engine_bytes(mut sl, down_name, full)!
					handled = true
				}
			}
		}
		if !handled {
			return error('FITQ decoded record ${rec} has no engine manifest tensor binding')
		}
	}
	return count
}

// fitq_host_f16_tensor decodes a tensor for host-side readers (PLE projections,
// embed_host rows, conv weights). The FITQ core decodes any storage kind to
// original-basis f16 bits.
fn (mut wl Qwen4WeightLoader) fitq_host_f16_tensor(base_name string) ![]u16 {
	mut m := wl.arenas
	qdesc := m.manifest.resolve_quant_tensor(base_name) or {
		return error('FITQ host f16 tensor not found: ${base_name}')
	}
	return wl.fitq_decode_engine_f16(qdesc.weight.meta.name)
}

fn (mut wl Qwen4WeightLoader) load_host_f16_tensor_or_fitq(mut sl loader_rt.ShardLoader, base_name string) ![]u16 {
	mut m := wl.arenas
	if wl.fitq_weights.active {
		return wl.fitq_host_f16_tensor(base_name)
	}
	if wl.exlr8.active {
		return wl.exlr8.host_f16_tensor(&m.manifest, base_name)
	}
	return sl.load_host_f16_tensor(base_name)
}

pub fn (mut wl Qwen4WeightLoader) try_load_ptr(mut sl loader_rt.ShardLoader, base string) (voidptr, voidptr, voidptr, voidptr, bool, int, int, f32, int) {
	mut m := wl.arenas
	q := sl.load_quant_tensor(base, &m.streams) or {
		return unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, false, 4, 0, f32(1.0), 0
	}
	mut out_dim := 0
	if q.fmt == .exl3 && q.shape.len >= 2 {
		out_dim = int(q.shape[1]) * 16
	} else if q.shape.len >= 1 {
		mut prod := 1
		for d in q.shape {
			prod *= int(d)
		}
		out_dim = prod
	}
	return q.dev_ptr, q.scale_ptr, q.suh_ptr, q.svh_ptr, q.fmt == .exl3, q.bits, q.codebook, q.global_sc, out_dim
}

pub fn (mut wl Qwen4WeightLoader) try_load_first(mut sl loader_rt.ShardLoader, bases []string) (voidptr, voidptr, voidptr, voidptr, bool, int, int, f32, int) {
	mut m := wl.arenas
	for b in bases {
		if _ := m.manifest.resolve_quant_tensor(b) {
			return wl.try_load_ptr(mut sl, b)
		}
	}
	return unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, false, 4, 0, f32(1.0), 0
}

pub fn (mut wl Qwen4WeightLoader) load_linear_first(mut sl loader_rt.ShardLoader, bases []string) infra.LinearTensor {
	w, sc, suh, svh, is_exl3, bpw, cb, gsc, out_dim := wl.try_load_first(mut sl, bases)
	return infra.LinearTensor{
		w:         w
		sc:        sc
		suh:       suh
		svh:       svh
		is_exl3:   is_exl3
		bpw:       bpw
		cb:        cb
		global_sc: gsc
		out_dim:   out_dim
	}
}

fn (mut wl Qwen4WeightLoader) load_block_weights(mut sl loader_rt.ShardLoader, idx int, kind infra.LayerKind, bases []string, num_experts int) !infra.LayerRuntimeWeights {
	mut m := wl.arenas
	mut q_bases := []string{cap: bases.len}
	mut k_bases := []string{cap: bases.len}
	mut v_bases := []string{cap: bases.len}
	mut o_bases := []string{cap: bases.len}
	mut qn_bases := []string{cap: bases.len}
	mut kn_bases := []string{cap: bases.len}
	mut iq_bases := []string{cap: bases.len * 2}
	mut ik_bases := []string{cap: bases.len}
	mut iqn_bases := []string{cap: bases.len * 2}
	mut ikn_bases := []string{cap: bases.len * 2}
	mut in_bases := []string{cap: bases.len * 2}
	mut pn_bases := []string{cap: bases.len * 2}
	mut gdn_qkv_bases := []string{cap: bases.len * 2}
	mut gdn_z_bases := []string{cap: bases.len}
	mut gdn_a_bases := []string{cap: bases.len}
	mut gdn_b_bases := []string{cap: bases.len}
	mut gdn_cw_bases := []string{cap: bases.len}
	mut gdn_cb_bases := []string{cap: bases.len * 2}
	mut gdn_dt_bases := []string{cap: bases.len}
	mut gdn_al_bases := []string{cap: bases.len}
	mut gdn_nw_bases := []string{cap: bases.len}
	mut gdn_o_bases := []string{cap: bases.len}
	mut mr_bases := []string{cap: bases.len}
	mut me_bases := []string{cap: bases.len * 2}
	mut sg_bases := []string{cap: bases.len * 2}
	mut su_bases := []string{cap: bases.len * 2}
	mut sd_bases := []string{cap: bases.len * 2}
	mut seg_bases := []string{cap: bases.len}
	mut ahc_n := []string{cap: bases.len}
	mut ahc_d := []string{cap: bases.len}
	mut ahc_u := []string{cap: bases.len}
	mut ahc_i := []string{cap: bases.len}
	mut mhc_n := []string{cap: bases.len}
	mut mhc_d := []string{cap: bases.len}
	mut mhc_u := []string{cap: bases.len}
	mut mhc_i := []string{cap: bases.len}

	for p in bases {
		in_bases << '${p}.input_layernorm'
		in_bases << '${p}.attn_hyper_connection.hc_norm'
		pn_bases << '${p}.post_attention_layernorm'
		pn_bases << '${p}.mlp_hyper_connection.hc_norm'
		q_bases << '${p}.self_attn.q_proj'
		k_bases << '${p}.self_attn.k_proj'
		v_bases << '${p}.self_attn.v_proj'
		o_bases << '${p}.self_attn.o_proj'
		qn_bases << '${p}.self_attn.q_norm'
		kn_bases << '${p}.self_attn.k_norm'
		iq_bases << '${p}.self_attn.indexer.index_qk_proj'
		iq_bases << '${p}.self_attn.indexer.wq_b'
		ik_bases << '${p}.self_attn.indexer.wk'
		iqn_bases << '${p}.self_attn.indexer.weights_proj'
		iqn_bases << '${p}.self_attn.indexer.q_layernorm'
		ikn_bases << '${p}.self_attn.indexer.k_norm'
		ikn_bases << '${p}.self_attn.indexer.k_layernorm'
		gdn_qkv_bases << '${p}.linear_attn.in_proj_qkv'
		gdn_qkv_bases << '${p}.linear_attn.in_proj_qkvz'
		gdn_z_bases << '${p}.linear_attn.in_proj_z'
		gdn_a_bases << '${p}.linear_attn.in_proj_a'
		gdn_b_bases << '${p}.linear_attn.in_proj_b'
		gdn_cw_bases << '${p}.linear_attn.conv1d'
		// dt_bias must NOT be a conv-bias candidate: name-wins-with-no-shape-check
		// bound it to lw.gdn_conv_b in checkpoints with no conv1d bias key (Qwen4),
		// feeding a 32-float tensor to a kernel indexing up to 2*dim+cidx (row 1.2
		// defect d). Nil conv_b is the correct resolution — kernel zeroes the bias.
		gdn_cb_bases << '${p}.linear_attn.conv1d_bias'
		gdn_dt_bases << '${p}.linear_attn.dt_bias'
		gdn_al_bases << '${p}.linear_attn.A_log'
		gdn_nw_bases << '${p}.linear_attn.norm'
		gdn_o_bases << '${p}.linear_attn.out_proj'
		mr_bases << '${p}.mlp.gate'
		me_bases << '${p}.mlp.experts.0.gate_proj'
		me_bases << '${p}.mlp.experts'
		sg_bases << '${p}.mlp.shared_expert.gate_proj'
		sg_bases << '${p}.mlp.gate_proj'
		su_bases << '${p}.mlp.shared_expert.up_proj'
		su_bases << '${p}.mlp.up_proj'
		sd_bases << '${p}.mlp.shared_expert.down_proj'
		sd_bases << '${p}.mlp.down_proj'
		seg_bases << '${p}.mlp.shared_expert_gate'
		ahc_n << '${p}.attn_hyper_connection.hc_norm'
		ahc_d << '${p}.attn_hyper_connection.input_mix_weight_down'
		ahc_u << '${p}.attn_hyper_connection.input_mix_weight_up'
		ahc_i << '${p}.attn_hyper_connection.block_inject_weight'
		mhc_n << '${p}.mlp_hyper_connection.hc_norm'
		mhc_d << '${p}.mlp_hyper_connection.input_mix_weight_down'
		mhc_u << '${p}.mlp_hyper_connection.input_mix_weight_up'
		mhc_i << '${p}.mlp_hyper_connection.block_inject_weight'
	}

	in_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, in_bases)
	post_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, pn_bases)
	q_lin := wl.load_linear_first(mut sl, q_bases)
	k_lin := wl.load_linear_first(mut sl, k_bases)
	v_lin := wl.load_linear_first(mut sl, v_bases)
	o_lin := wl.load_linear_first(mut sl, o_bases)
	qn, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, qn_bases)
	kn, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, kn_bases)
	idx_qk_lin := wl.load_linear_first(mut sl, iq_bases)
	ik_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ik_bases)
	iqn, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, iqn_bases)
	ikn, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ikn_bases)
	gdn_lin := wl.load_linear_first(mut sl, gdn_qkv_bases)
	gdn_z_lin := wl.load_linear_first(mut sl, gdn_z_bases)
	gdn_a_lin := wl.load_linear_first(mut sl, gdn_a_bases)
	gdn_b_lin := wl.load_linear_first(mut sl, gdn_b_bases)
	// Boot-time alignment assert (fix-PR follow-up gate (b)): the dense GEMV
	// vector leg reads uint4 (16 B) from these weight bases; stage_loc_to_device
	// pads allocations to 256 B, so anything else here is layout drift.
	if (unsafe { u64(gdn_a_lin.w) } | unsafe { u64(gdn_b_lin.w) }) & 15 != 0 {
		return error('boot alignment assert: gdn in_proj_a/b weight base not 16 B aligned')
	}
	gcw, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, gdn_cw_bases)
	gcb, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, gdn_cb_bases)
	gdt, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, gdn_dt_bases)
	gal, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, gdn_al_bases)
	// Fix-PR (PM spec seq 2752) item 3: widen BF16 A_log/dt_bias to exact f32
	// host-side (lossless bits<<16) and upload per-layer into the act-region
	// f32 bands (slot stride = 64 f32 / 256 B under R-8 item-2, indexed by
	// this absolute layer idx; consumed at gdn_step_v2 instead of the 2-byte
	// staged pointers below).
	if kind == .gated_delta_net && !sl.dry_run && cuda.is_cuda_enabled() {
		if m.gdn_bufs.dt_bias_f32 != unsafe { nil } {
			mut dt_name := ''
			for bn in gdn_dt_bases {
				if _ := m.manifest.resolve_quant_tensor(bn) {
					dt_name = bn
					break
				}
			}
			if dt_name.len > 0 {
				vals := sl.load_widened_f32(dt_name)!
				if vals.len > 64 {
					return error('layer ${idx}: ${vals.len} dt_bias values exceed 64-slot f32 band (num_v_heads geometry drift)')
				}
				rc_dt := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(idx) * 256) }, vals.data, u64(vals.len) * 4)
				if rc_dt != 0 {
					return error('layer ${idx} dt_bias f32 widening upload failed: rc=${rc_dt}')
				}
				if wl.debug_bands && wl.probe_band_cb != unsafe { nil } {
					wl.probe_band_cb('dt_bias', unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(idx) * 256) }, vals, idx)!
				}
			}
		}
		if m.gdn_bufs.a_log_f32 != unsafe { nil } {
			mut al_name := ''
			for bn in gdn_al_bases {
				if _ := m.manifest.resolve_quant_tensor(bn) {
					al_name = bn
					break
				}
			}
			if al_name.len > 0 {
				vals := sl.load_widened_f32(al_name)!
				if vals.len > 64 {
					return error('layer ${idx}: ${vals.len} A_log values exceed 64-slot f32 band (num_v_heads geometry drift)')
				}
				rc_al := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(idx) * 256) }, vals.data, u64(vals.len) * 4)
				if rc_al != 0 {
					return error('layer ${idx} A_log f32 widening upload failed: rc=${rc_al}')
				}
				if wl.debug_bands && wl.probe_band_cb != unsafe { nil } {
					wl.probe_band_cb('a_log', unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(idx) * 256) }, vals, idx)!
				}
			}
		}
		// Fix-PR discriminator (spec item 4): in_proj_a/b must arrive as the
		// bare pattern — w!=nil, !is_exl3, sc==nil — so run_linear routes them
		// to the dense leg. Deviation (unexpected quant wrapper or scale ptr)
		// is a staging/dispatch regression: fail boot, do not mis-feed v2.
		a_bare := gdn_a_lin.w != unsafe { nil } && !gdn_a_lin.is_exl3 && gdn_a_lin.sc == unsafe { nil }
		b_bare := gdn_b_lin.w != unsafe { nil } && !gdn_b_lin.is_exl3 && gdn_b_lin.sc == unsafe { nil }
		if (gdn_a_lin.w != unsafe { nil } && !a_bare) || (gdn_b_lin.w != unsafe { nil } && !b_bare) {
			return error('boot discriminator: layer ${idx} GDN gate projection not bare-pattern (a:{w=${gdn_a_lin.w != unsafe { nil }},exl3=${gdn_a_lin.is_exl3}} b:{w=${gdn_b_lin.w != unsafe { nil }},exl3=${gdn_b_lin.is_exl3}}) — dense-leg dispatch would mis-route')
		}
		println('DISCRIMINATOR_AB layer=${idx} a_bare=${a_bare} b_bare=${b_bare}')
	}
	gnw, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, gdn_nw_bases)
	gdn_out_lin := wl.load_linear_first(mut sl, gdn_o_bases)
	mr, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, mr_bases)
	me, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, me_bases)
	sg_lin := wl.load_linear_first(mut sl, sg_bases)
	su_lin := wl.load_linear_first(mut sl, su_bases)
	sd_lin := wl.load_linear_first(mut sl, sd_bases)
	seg_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, seg_bases)
	ahn, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ahc_n)
	ahd, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ahc_d)
	ahu, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ahc_u)
	ahi, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ahc_i)
	mhn, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, mhc_n)
	mhd, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, mhc_d)
	mhu, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, mhc_u)
	mhi, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, mhc_i)

	mut d_gt := &voidptr(unsafe { nil })
	mut d_gsu := &voidptr(unsafe { nil })
	mut d_gsv := &voidptr(unsafe { nil })
	mut d_ut := &voidptr(unsafe { nil })
	mut d_usu := &voidptr(unsafe { nil })
	mut d_usv := &voidptr(unsafe { nil })
	mut d_dt := &voidptr(unsafe { nil })
	mut d_dsu := &voidptr(unsafe { nil })
	mut d_dsv := &voidptr(unsafe { nil })
	mut d_gb := &u8(unsafe { nil })
	mut d_ub := &u8(unsafe { nil })
	mut d_db := &u8(unsafe { nil })
	mut exp_bpw := 4
	mut exp_gu_bpw := 4
	mut exp_dn_bpw := 4
	mut routed_gu_bpw := 4
	mut routed_dn_bpw := 4
	mut all_gu_234 := false
	mut all_dn_234 := false
	mut routed_gu_234 := false
	mut routed_dn_234 := false
	mut exp_cb := 2
	mut shared_folded := false
	if num_experts > 0 && bases.len > 0 {
		mut exp_prefix := ''
		for p in bases {
			if _ := m.manifest.resolve_quant_tensor('${p}.mlp.experts.0.gate_proj') {
				exp_prefix = p
				break
			}
		}
		if exp_prefix.len > 0 {
			moe_inter_cfg := if m.manifest.cfg.moe_intermediate_size > 0 {
				m.manifest.cfg.moe_intermediate_size
			} else {
				m.manifest.cfg.intermediate_size
			}
			shared_inter_cfg := if m.manifest.cfg.shared_expert_intermediate_size > 0 {
				m.manifest.cfg.shared_expert_intermediate_size
			} else {
				moe_inter_cfg
			}
			can_fold_shared := sg_lin.w != unsafe { nil } && su_lin.w != unsafe { nil } && sd_lin.w != unsafe { nil }
				&& sg_lin.is_exl3 && su_lin.is_exl3 && sd_lin.is_exl3
				&& shared_inter_cfg > 0 && shared_inter_cfg == moe_inter_cfg
				&& seg_w != unsafe { nil }
			table_len := if can_fold_shared { num_experts + 1 } else { num_experts }
			mut gate_t := []voidptr{len: table_len, init: unsafe { nil }}
			mut gate_su := []voidptr{len: table_len, init: unsafe { nil }}
			mut gate_sv := []voidptr{len: table_len, init: unsafe { nil }}
			mut up_t := []voidptr{len: table_len, init: unsafe { nil }}
			mut up_su := []voidptr{len: table_len, init: unsafe { nil }}
			mut up_sv := []voidptr{len: table_len, init: unsafe { nil }}
			mut down_t := []voidptr{len: table_len, init: unsafe { nil }}
			mut down_su := []voidptr{len: table_len, init: unsafe { nil }}
			mut down_sv := []voidptr{len: table_len, init: unsafe { nil }}
			mut gate_bpw := []u8{len: table_len, init: 0}
			mut up_bpw := []u8{len: table_len, init: 0}
			mut down_bpw := []u8{len: table_len, init: 0}
			mut gu_uniform := true
			mut dn_uniform := true
			for e := 0; e < num_experts; e++ {
				ep := '${exp_prefix}.mlp.experts.${e}'
				g := wl.load_linear_first(mut sl, ['${ep}.gate_proj'])
				u := wl.load_linear_first(mut sl, ['${ep}.up_proj'])
				d := wl.load_linear_first(mut sl, ['${ep}.down_proj'])
				if e == 0 {
					exp_bpw = g.bpw
					exp_gu_bpw = g.bpw
					exp_dn_bpw = d.bpw
					exp_cb = g.cb
				}
				if g.bpw != exp_gu_bpw || u.bpw != exp_gu_bpw {
					gu_uniform = false
				}
				if d.bpw != exp_dn_bpw {
					dn_uniform = false
				}
				gate_t[e] = g.w
				gate_su[e] = g.suh
				gate_sv[e] = g.svh
				up_t[e] = u.w
				up_su[e] = u.suh
				up_sv[e] = u.svh
				down_t[e] = d.w
				down_su[e] = d.suh
				down_sv[e] = d.svh
				gate_bpw[e] = u8(g.bpw)
				up_bpw[e] = u8(u.bpw)
				down_bpw[e] = u8(d.bpw)
			}
			routed_gu_bpw = if gu_uniform { exp_gu_bpw } else { 0 }
			routed_dn_bpw = if dn_uniform { exp_dn_bpw } else { 0 }
			mut r_gu_234 := true
			mut r_dn_234 := true
			for e in 0 .. num_experts {
				if ((gate_bpw[e] < 2 || gate_bpw[e] > 4) && gate_bpw[e] != 6)
					|| ((up_bpw[e] < 2 || up_bpw[e] > 4) && up_bpw[e] != 6) {
					r_gu_234 = false
				}
				if (down_bpw[e] < 2 || down_bpw[e] > 4) && down_bpw[e] != 6 {
					r_dn_234 = false
				}
			}
			routed_gu_234 = r_gu_234
			routed_dn_234 = r_dn_234
			all_gu_234 = r_gu_234
			all_dn_234 = r_dn_234
			if can_fold_shared && sg_lin.cb == exp_cb && su_lin.cb == exp_cb && sd_lin.cb == exp_cb {
				gate_t[num_experts] = sg_lin.w
				gate_su[num_experts] = sg_lin.suh
				gate_sv[num_experts] = sg_lin.svh
				up_t[num_experts] = su_lin.w
				up_su[num_experts] = su_lin.suh
				up_sv[num_experts] = su_lin.svh
				down_t[num_experts] = sd_lin.w
				down_su[num_experts] = sd_lin.suh
				down_sv[num_experts] = sd_lin.svh
				gate_bpw[num_experts] = u8(sg_lin.bpw)
				up_bpw[num_experts] = u8(su_lin.bpw)
				down_bpw[num_experts] = u8(sd_lin.bpw)
				if ((sg_lin.bpw < 2 || sg_lin.bpw > 4) && sg_lin.bpw != 6)
					|| ((su_lin.bpw < 2 || su_lin.bpw > 4) && su_lin.bpw != 6) {
					all_gu_234 = false
				}
				if (sd_lin.bpw < 2 || sd_lin.bpw > 4) && sd_lin.bpw != 6 {
					all_dn_234 = false
				}
				if sg_lin.bpw != exp_gu_bpw || su_lin.bpw != exp_gu_bpw {
					gu_uniform = false
				}
				if sd_lin.bpw != exp_dn_bpw {
					dn_uniform = false
				}
				shared_folded = true
			}
			d_gt = sl.alloc_ptr_table(gate_t, &m.streams)!
			d_gsu = sl.alloc_ptr_table(gate_su, &m.streams)!
			d_gsv = sl.alloc_ptr_table(gate_sv, &m.streams)!
			d_ut = sl.alloc_ptr_table(up_t, &m.streams)!
			d_usu = sl.alloc_ptr_table(up_su, &m.streams)!
			d_usv = sl.alloc_ptr_table(up_sv, &m.streams)!
			d_dt = sl.alloc_ptr_table(down_t, &m.streams)!
			d_dsu = sl.alloc_ptr_table(down_su, &m.streams)!
			d_dsv = sl.alloc_ptr_table(down_sv, &m.streams)!
			if !gu_uniform {
				exp_gu_bpw = 0
				d_gb = sl.alloc_u8_table(gate_bpw, &m.streams)!
				d_ub = sl.alloc_u8_table(up_bpw, &m.streams)!
			}
			if !dn_uniform {
				exp_dn_bpw = 0
				d_db = sl.alloc_u8_table(down_bpw, &m.streams)!
			}
		}
	}

	mut pk_w := unsafe { nil }
	mut pv_w := unsafe { nil }
	mut pnk_w := unsafe { nil }
	mut pnq_w := unsafe { nil }
	mut pnc_w := unsafe { nil }
	mut pc_w := unsafe { nil }
	if idx >= 0 && idx < m.layers.len && m.layers[idx].has_ple {
		pp := '${bases[0]}.ple'
		pk_w, _, _, _, _, _, _, _, _ = wl.try_load_first(mut sl, ['${pp}.key_proj'])
		pv_w, _, _, _, _, _, _, _, _ = wl.try_load_first(mut sl, ['${pp}.value_proj'])
		pnk_w, _, _, _, _, _, _, _, _ = wl.try_load_first(mut sl, ['${pp}.norm_key'])
		pnq_w, _, _, _, _, _, _, _, _ = wl.try_load_first(mut sl, ['${pp}.norm_query'])
		pnc_w, _, _, _, _, _, _, _, _ = wl.try_load_first(mut sl, ['${pp}.norm_conv'])
		pc_w, _, _, _, _, _, _, _, _ = wl.try_load_first(mut sl, ['${pp}.conv1d'])
		if !sl.dry_run && pk_w != unsafe { nil } {
			key_proj_f16 := wl.load_host_f16_tensor_or_fitq(mut sl, '${pp}.key_proj') or {
				return error('load_block_weights: failed to load ${pp}.key_proj: ${err}')
			}
			val_proj_f16 := wl.load_host_f16_tensor_or_fitq(mut sl, '${pp}.value_proj') or {
				return error('load_block_weights: failed to load ${pp}.value_proj: ${err}')
			}
			norm_key_f16 := wl.load_host_f16_tensor_or_fitq(mut sl, '${pp}.norm_key') or {
				return error('load_block_weights: failed to load ${pp}.norm_key: ${err}')
			}
			norm_qry_f16 := wl.load_host_f16_tensor_or_fitq(mut sl, '${pp}.norm_query') or {
				return error('load_block_weights: failed to load ${pp}.norm_query: ${err}')
			}
			norm_cnv_f16 := wl.load_host_f16_tensor_or_fitq(mut sl, '${pp}.norm_conv') or {
				return error('load_block_weights: failed to load ${pp}.norm_conv: ${err}')
			}
			conv1d_f16 := wl.load_host_f16_tensor_or_fitq(mut sl, '${pp}.conv1d') or {
				return error('load_block_weights: failed to load ${pp}.conv1d: ${err}')
			}
			m.ple_state.loaded = true
			m.ple_state.gpu_ready = pk_w != unsafe { nil } && pv_w != unsafe { nil } && pnk_w != unsafe { nil } && pnq_w != unsafe { nil } && pnc_w != unsafe { nil } && pc_w != unsafe { nil } && cuda.is_cuda_enabled()
			m.ple_state.layer_idx = idx
			m.ple_state.key_proj_f16 = key_proj_f16
			m.ple_state.val_proj_f16 = val_proj_f16
			m.ple_state.norm_key_f16 = norm_key_f16
			m.ple_state.norm_qry_f16 = norm_qry_f16
			m.ple_state.norm_cnv_f16 = norm_cnv_f16
			m.ple_state.conv1d_f16 = conv1d_f16
		}
	}

	pri := if kind == .qsa_full_attention { q_lin } else { gdn_lin }
	return infra.LayerRuntimeWeights{
		idx:                  idx
		kind:                 kind
		in_norm_w:            in_w
		post_norm_w:          post_w
		q_proj:               q_lin.w
		q_scales:             q_lin.sc
		q_suh:                q_lin.suh
		q_svh:                q_lin.svh
		q_out_dim:            q_lin.out_dim
		k_proj:               k_lin.w
		k_scales:             k_lin.sc
		k_suh:                k_lin.suh
		k_svh:                k_lin.svh
		v_proj:               v_lin.w
		v_scales:             v_lin.sc
		v_suh:                v_lin.suh
		v_svh:                v_lin.svh
		o_proj:               o_lin.w
		o_scales:             o_lin.sc
		o_suh:                o_lin.suh
		o_svh:                o_lin.svh
		q_norm_w:             qn
		k_norm_w:             kn
		idx_q_proj:           idx_qk_lin.w
		idx_k_proj:           ik_w
		idx_qk_lin:           idx_qk_lin
		idx_q_norm_w:         iqn
		idx_k_norm_w:         ikn
		gdn_qkvz:             gdn_lin.w
		gdn_scales:           gdn_lin.sc
		gdn_suh:              gdn_lin.suh
		gdn_svh:              gdn_lin.svh
		gdn_conv_w:           gcw
		gdn_conv_b:           gcb
		gdn_dt_bias:          gdt
		gdn_a_log:            gal
		gdn_norm_w:           gnw
		gdn_out:              gdn_out_lin.w
		gdn_out_scales:       gdn_out_lin.sc
		gdn_out_suh:          gdn_out_lin.suh
		gdn_out_svh:          gdn_out_lin.svh
		moe_router:           mr
		moe_experts:          me
		shared_gate:          sg_lin.w
		shared_up:            su_lin.w
		shared_down:          sd_lin.w
		shared_expert_gate_w: seg_w
		sg_suh:               sg_lin.suh
		sg_svh:               sg_lin.svh
		su_suh:               su_lin.suh
		su_svh:               su_lin.svh
		sd_suh:               sd_lin.suh
		sd_svh:               sd_lin.svh
		hc_proj_h:            ahi
		hc_upx_h:             ahu
		hc_w_h:               ahd
		attn_hc_norm_w:       ahn
		attn_hc_down_w:       ahd
		attn_hc_up_w:         ahu
		attn_hc_inject_w:     ahi
		mlp_hc_norm_w:        mhn
		mlp_hc_down_w:        mhd
		mlp_hc_up_w:          mhu
		mlp_hc_inject_w:      mhi
		ple_key_proj_w:       pk_w
		ple_value_proj_w:     pv_w
		ple_norm_key_w:       pnk_w
		ple_norm_query_w:     pnq_w
		ple_norm_conv_w:      pnc_w
		ple_conv1d_w:         pc_w
		q_lin:                q_lin
		k_lin:                k_lin
		v_lin:                v_lin
		o_lin:                o_lin
		sg_lin:               sg_lin
		su_lin:               su_lin
		sd_lin:               sd_lin
		gdn_lin:              gdn_lin
		gdn_z_lin:            gdn_z_lin
		gdn_a_lin:            gdn_a_lin
		gdn_b_lin:            gdn_b_lin
		gdn_out_lin:          gdn_out_lin
		d_gate_trellis:       d_gt
		d_gate_suh:           d_gsu
		d_gate_svh:           d_gsv
		d_up_trellis:         d_ut
		d_up_suh:             d_usu
		d_up_svh:             d_usv
		d_down_trellis:       d_dt
		d_down_suh:           d_dsu
		d_down_svh:           d_dsv
		d_gate_bpw:           d_gb
		d_up_bpw:             d_ub
		d_down_bpw:           d_db
		expert_bpw:           exp_bpw
		expert_gate_up_bpw:   exp_gu_bpw
		expert_down_bpw:      exp_dn_bpw
		routed_gate_up_bpw:   routed_gu_bpw
		routed_down_bpw:      routed_dn_bpw
		gu_bpw_234:           all_gu_234
		dn_bpw_234:           all_dn_234
		routed_gu_bpw_234:    routed_gu_234
		routed_dn_bpw_234:    routed_dn_234
		expert_cb:            exp_cb
		shared_expert_folded: shared_folded
		use_exl3:             pri.is_exl3
		bpw:                  pri.bpw
		codebook_id:          pri.cb
		global_sc:            pri.global_sc
	}
}

// load_host_embed_rows populates the pinned host embedding table from the real
// checkpoint embed_tokens tensor (F16/BF16 raw rows) and verifies the round-trip
// through gather_rows before the UVA-mapped table is handed to the GPU.
fn (mut wl Qwen4WeightLoader) load_host_embed_rows() ! {
	mut m := wl.arenas
	if !m.host_embed.enabled {
		return
	}
	names := ['model.embed_tokens.weight', 'model.language_model.embed_tokens.weight']
	mut embed_loc := ?manifest.TensorLoc(none)
	for name in names {
		if found := m.manifest.find_tensor(name) {
			embed_loc = found
			break
		}
	}
	loc := embed_loc or {
		return error('embed_host: embed_tokens tensor not found in manifest')
	}
	mut raw := []u8{}
	mut is_bf16 := false
	if wl.fitq_weights.active {
		bits := wl.fitq_decode_engine_f16(loc.meta.name)!
		raw = []u8{len: bits.len * 2}
		for i, b in bits {
			raw[i * 2] = u8(b & 0xff)
			raw[i * 2 + 1] = u8((b >> 8) & 0xff)
		}
	} else if wl.exlr8.active {
		raw = wl.exlr8.decode_engine_manifest_tensor(&m.manifest, loc.meta.name)!
		if loc.meta.dtype != manifest.exlr8_decoded_f16 {
			return error('embed_host: EXLR8 embed_tokens ${loc.meta.name} must decode to f16, got ${loc.meta.dtype}')
		}
	} else {
		if loc.meta.dtype != 'F16' && loc.meta.dtype != 'BF16' {
			eprintln('[weights] WARN: embed_host raw host copy requires F16/BF16 embed_tokens, got ${loc.meta.dtype}; disabling host embed table')
			m.host_embed.free()
			m.host_embed = infra.HostEmbedTable{}
			return
		}
		raw = manifest.read_tensor_loc_bytes(loc)!
		is_bf16 = loc.meta.dtype == 'BF16'
	}
	row_sz := m.host_embed.hidden_size * m.host_embed.elem_bytes
	need := u64(m.host_embed.vocab_size) * u64(row_sz)
	if u64(raw.len) < need {
		return error('embed_host: embed_tokens bytes ${raw.len} < required ${need}')
	}
	// The host embedding table stores IEEE F16 rows. BF16 checkpoints must be
	// widened to F16 bits; copying raw BF16 bytes would corrupt every embedding.
	mut expected := raw[..int(need)].clone()
	if is_bf16 {
		mut conv := []u8{len: int(need)}
		for i := 0; i < int(need); i += 2 {
			bits := u16(raw[i]) | (u16(raw[i + 1]) << 8)
			f16_bits := adapters.bf16_to_f16_bits(bits)
			conv[i] = u8(f16_bits & 0xff)
			conv[i + 1] = u8((f16_bits >> 8) & 0xff)
		}
		expected = conv.clone()
	}
	for tid := 0; tid < m.host_embed.vocab_size; tid++ {
		start := tid * row_sz
		m.host_embed.write_row(tid, expected[start..start + row_sz])!
	}
	probe_ids := [0, m.host_embed.vocab_size - 1]
	probe := m.host_embed.gather_rows(probe_ids)!
	last_off := (m.host_embed.vocab_size - 1) * row_sz
	if probe.len != 2 * row_sz || probe[..row_sz] != expected[..row_sz]
		|| probe[row_sz..] != expected[last_off..last_off + row_sz] {
		return error('embed_host: host table round-trip verification failed')
	}
}

pub fn (mut wl Qwen4WeightLoader) load_weights(dry_run bool) !int {
	mut m := wl.arenas
	if m.active_arch.family == .nemochonk {
		if manifest.fitq_manifest_is_fitq(&m.manifest) && !wl.fitq_weights.active {
			wl.fitq_weights.fitq_file = m.manifest.fitq_open()!
			wl.fitq_weights.active = true
		}
		if exlr8.exlr8_manifest_is_exlr8(&m.manifest) && !wl.exlr8.active {
			wl.exlr8.open_session(&m.manifest)!
		}
		if wl.load_nc_weights_cb != unsafe { nil } {
			return wl.load_nc_weights_cb(dry_run)
		}
		return error('load_weights(nemochonk): load_nc_weights_cb is not wired')
	}
	if m.device_arena.region_ptrs.len == 0 {
		m.init_device_arenas(dry_run)!
	}
	mut sl := loader_rt.new_shard_loader(m.manifest, &m.device_arena, dry_run)
	defer {
		sl.cleanup()
	}
	fitq_active := manifest.fitq_manifest_is_fitq(&m.manifest)
	if fitq_active {
		fitq_file := m.manifest.fitq_open()!
		wl.fitq_weights = FitqWeightsState{
			active:    true
			fitq_file: fitq_file
		}
	}
	exlr8_active := exlr8.exlr8_manifest_is_exlr8(&m.manifest)
	if exlr8_active {
		if fitq_active {
			return error('load_weights: manifest ${m.manifest.dir} is both FITQ and EXLR8; refusing ambiguous format')
		}
		if !wl.exlr8.active {
			wl.exlr8.open_session(&m.manifest)!
		}
	}
	// D4-08: Zero-copy pinned host-RAM embed_tokens via CUDA UVA when --embed-host is active.
	if m.cfg.embed_host && !dry_run {
		vocab_sz := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
		hid_sz := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
		free_b, _ := cuda.mem_info_bytes() or {
			return error('load_weights: failed to query GPU free memory for UVA embed offload: ${err}')
		}
		uva_plan := infra.plan_uva_embed_offload(vocab_sz, hid_sz, 2, free_b, u64(2) * 1024 * 1024 * 1024)
		if tbl := infra.new_host_embed_table_uva(vocab_sz, hid_sz, 2, true, uva_plan.use_uva || m.cfg.embed_host) {
			m.host_embed = tbl
		} else if tbl_host := infra.new_host_embed_table(vocab_sz, hid_sz, 2, true) {
			m.host_embed = tbl_host
		}
		wl.load_host_embed_rows()!
	}
	skip_embed_preload := m.host_embed.enabled && m.host_embed.uva_mapped && m.host_embed.dev_ptr != unsafe { nil }
	if exlr8_active {
		// EXLR8 releases decode into the weight arena through the EXLR8
		// session; the raw shard preload path must never run on one.
		n_decoded := wl.exlr8.preload_weights(&m.manifest, m.streams, mut sl)!
		if n_decoded == 0 {
			return error('load_weights: EXLR8 model ${m.manifest.dir} contains no decodable weight tensors')
		}
	} else if fitq_active {
		// FITQ weights are decoded into the weight arena by the FITQ core;
		// they must not go through the raw-byte savetensors preload path.
		n_decoded := wl.fitq_preload_weights(mut sl)!
		if n_decoded == 0 {
			return error('load_weights: FITQ model ${m.manifest.dir} contains no decodable weight tensors')
		}
	} else if m.device_arena.weights_warm {
		_ = sl.populate_warm_device_ptrs(skip_embed_preload)!
	} else if !dry_run && cuda.is_cuda_enabled() {
		_ = sl.preload_shards_parallel(&m.streams, skip_embed_preload)!
	}
	mut emb_sc := voidptr(unsafe { nil })
	mut emb_suh := voidptr(unsafe { nil })
	mut emb_svh := voidptr(unsafe { nil })
	mut emb_exl3 := false
	mut emb_bpw := 0
	mut emb_cb := 0
	mut emb_gsc := f32(0.0)
	if skip_embed_preload {
		m.act.embed_w = m.host_embed.dev_ptr
	} else {
		emb_w, e_sc, e_suh, e_svh, e_exl3, e_bpw, e_cb, e_gsc, _ := wl.try_load_first(mut sl, [
			'model.embed_tokens',
			'model.language_model.embed_tokens',
		])
		m.act.embed_w = emb_w
		emb_sc = e_sc
		emb_suh = e_suh
		emb_svh = e_svh
		emb_exl3 = e_exl3
		emb_bpw = e_bpw
		emb_cb = e_cb
		emb_gsc = e_gsc
	}
	n_exp := m.manifest.cfg.num_experts
	for i := 0; i < m.layers.len; i++ {
		lm := 'model.language_model.layers.${i}'
		ml := 'model.layers.${i}'
		m.layer_weights[i] = wl.load_block_weights(mut sl, i, m.layers[i].kind, [lm, ml], n_exp)!
	}
	if wl.aqua_state.enabled && !dry_run {
		wl.load_aqua_predictors()!
	}
	fn_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, [
		'model.language_model.norm',
		'model.norm',
	])
	m.act.final_norm_w = fn_w
	fhc_n, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ['model.language_model.hyper_connection_mixer.hc_norm'])
	fhc_d, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ['model.language_model.hyper_connection_mixer.input_mix_weight_down'])
	fhc_u, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ['model.language_model.hyper_connection_mixer.input_mix_weight_up'])
	m.act.final_hc_norm_w = fhc_n
	m.act.final_hc_down_w = fhc_d
	m.act.final_hc_up_w = fhc_u

	lm_w, lm_sc, lm_suh, lm_svh, lm_exl3, lm_bpw, lm_cb, lm_gsc, _ := wl.try_load_ptr(mut sl, 'lm_head')
	if lm_w == unsafe { nil } && m.manifest.cfg.tied_embeddings && m.act.embed_w != unsafe { nil } {
		m.act.lm_head_w = m.act.embed_w
		m.act.lm_head_sc = emb_sc
		m.act.lm_head_suh = emb_suh
		m.act.lm_head_svh = emb_svh
		m.act.lm_head_exl3 = emb_exl3
		m.act.lm_head_bpw = emb_bpw
		m.act.lm_head_cb = emb_cb
		m.act.lm_head_gsc = emb_gsc
	} else {
		m.act.lm_head_w = lm_w
		m.act.lm_head_sc = lm_sc
		m.act.lm_head_suh = lm_suh
		m.act.lm_head_svh = lm_svh
		m.act.lm_head_exl3 = lm_exl3
		m.act.lm_head_bpw = lm_bpw
		m.act.lm_head_cb = lm_cb
		m.act.lm_head_gsc = lm_gsc
	}
	if !dry_run && m.act.lm_head_w == unsafe { nil } {
		return error('load_weights: missing lm_head weight (tied_embeddings=${m.manifest.cfg.tied_embeddings}, embed_w_present=${m.act.embed_w != unsafe { nil }})')
	}
	if m.mtp_head.active {
		pfh, _, _, _, _, _, _, _, pfh_len := wl.try_load_first(mut sl, ['mtp.pre_fc_norm_hidden'])
		pfe, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ['mtp.pre_fc_norm_embedding'])
		fch := wl.load_linear_first(mut sl, ['mtp.fc_hidden', 'mtp.layers.0.eh_proj'])
		fce := wl.load_linear_first(mut sl, ['mtp.fc_embedding'])
		mn_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, [
			'mtp.hyper_connection_mixer.hc_norm',
			'mtp.layers.0.norm',
		])
		md_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ['mtp.hyper_connection_mixer.input_mix_weight_down'])
		mu_w, _, _, _, _, _, _, _, _ := wl.try_load_first(mut sl, ['mtp.hyper_connection_mixer.input_mix_weight_up'])
		m.mtp_head.pre_fc_norm_hidden_w = pfh
		m.mtp_head.pre_fc_norm_hidden_len = pfh_len
		println('[mtp] pre_fc_norm_hidden elems=${pfh_len} (grouped iff == hc_mult * hidden_dim)')
		m.mtp_head.pre_fc_norm_embed_w = pfe
		m.mtp_head.fc_hidden_lin = fch
		m.mtp_head.fc_embed_lin = fce
		m.mtp_head.mixer_hc_norm_w = mn_w
		m.mtp_head.mixer_hc_down_w = md_w
		m.mtp_head.mixer_hc_up_w = mu_w
		m.mtp_head.proj_w = fch.w
		m.mtp_head.norm_w = mn_w
		m.mtp_head.lm_head_w = m.act.lm_head_w
		m.mtp_head.layer0 = wl.load_block_weights(mut sl, 0, .qsa_full_attention, ['mtp.layers.0'], n_exp)!
		// Fix-PR discriminator (spec item 4): mtp.fc_hidden/fc_embedding MUST
		// arrive quantized-exl3 (deterministic name-winners, qwen4_exp assembly
		// above) so the new dense leg in run_linear captures ZERO MTP GEMVs —
		// the MTP decouple depends on this staying false.
		if fch.w == unsafe { nil } && fce.w == unsafe { nil } && m.cfg.draft_mode == 'off' {
			// Checkpoint stripped MTP weights and draft_mode=off: skip MTP head cleanly.
		} else if !fch.is_exl3 || !fce.is_exl3 {
			return error('boot discriminator: mtp fc_hidden/fc_embed not exl3 (hidden_exl3=${fch.is_exl3} embed_exl3=${fce.is_exl3}) — dense leg would hijack the MTP projection')
		} else {
			println('DISCRIMINATOR_MTP fc_hidden_lin<-mtp.fc_hidden is_exl3=true bpw=${fch.bpw} fc_embed_lin<-mtp.fc_embedding is_exl3=true bpw=${fce.bpw}')
		}
	}
	if !dry_run && cuda.is_cuda_enabled() {
		sl.flush_staging(&m.streams)!
		m.streams.record_dma_wait_compute()
		cuda.stream_synchronize(m.streams.dma)
		if m.mtp_head.active {
			mtp_vocab := if m.manifest.cfg.vocab_size > 0 {
				m.manifest.cfg.vocab_size
			} else {
				248320
			}
			if wl.ensure_mtp_hot_blocks_cb != unsafe { nil } {
				_, _ = wl.ensure_mtp_hot_blocks_cb(mtp_vocab)
			}
		}
	}
	if !dry_run && wl.vision_enc != unsafe { nil } {
		wl.vision_enc.set_device_weights(sl.device_ptrs)
	}
	wl.loaded_tensors = sl.loaded_count
	if m.cfg.hc_int8 && !dry_run && cuda.is_cuda_enabled() {
		wl.quantize_hc_int8_weights()!
	}
	if !dry_run && cuda.is_cuda_enabled() {
		// Warm up cuBLAS handles and prefill shapes sized to actual model geometry
		// during boot so Request #1 does not stall on lazy cublasCreate() or algo selection.
		rcap := m.streams_row_capacity()
		warm_m := if rcap > 0 && rcap < 4096 { rcap } else { 4096 }
		warm_hidden := if m.manifest.cfg.hidden_size > 0 {
			m.manifest.cfg.hidden_size
		} else {
			2560
		}
		warm_hc := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
		warm_lr := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
		gdn_kh := if m.manifest.cfg.linear_num_key_heads > 0 {
			m.manifest.cfg.linear_num_key_heads
		} else {
			16
		}
		gdn_kd := if m.manifest.cfg.linear_key_head_dim > 0 {
			m.manifest.cfg.linear_key_head_dim
		} else {
			128
		}
		gdn_vh := if m.manifest.cfg.linear_num_value_heads > 0 {
			m.manifest.cfg.linear_num_value_heads
		} else {
			48
		}
		gdn_vd := if m.manifest.cfg.linear_value_head_dim > 0 {
			m.manifest.cfg.linear_value_head_dim
		} else {
			128
		}
		mut warm_qkv := 2 * gdn_kh * gdn_kd + gdn_vh * gdn_vd
		if warm_qkv <= 0 {
			warm_qkv = warm_hidden * 2
		}
		max_q_n := int(infra.act_q_buf_len / (u64(warm_m) * 2))
		max_w_n := int(infra.act_gate_buf_len / (u64(warm_hidden) * 2))
		if max_q_n > 0 && warm_qkv > max_q_n {
			warm_qkv = max_q_n
		}
		if max_w_n > 0 && warm_qkv > max_w_n {
			warm_qkv = max_w_n
		}
		if m.act.normed != unsafe { nil } && m.act.k_buf != unsafe { nil } && m.act.q_buf != unsafe { nil } {
			rc_gd1 := cuda.gemv_dense(m.act.normed, m.act.k_buf, m.act.q_buf, i32(16), i32(64), i32(64), 0, m.streams.compute)
			if rc_gd1 != 0 {
				return error('qwen4_weights.v: gemv_dense(warmup 16x64x64) failed: rc=${rc_gd1}')
			}
		}
		if m.act.normed != unsafe { nil } && m.act.gate_buf != unsafe { nil } && m.act.q_buf != unsafe { nil } && warm_m > 0 && warm_hidden > 0 && warm_qkv > 0 {
			rc_gd2 := cuda.gemv_dense(m.act.normed, m.act.gate_buf, m.act.q_buf, i32(warm_m), i32(warm_hidden), i32(warm_qkv), 0, m.streams.compute)
			if rc_gd2 != 0 {
				return error('qwen4_weights.v: gemv_dense(warmup prefill) failed: rc=${rc_gd2}')
			}
		}
		if m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.dots_f32 != unsafe { nil }
			&& m.act.k_buf != unsafe { nil } && m.act.v_buf != unsafe { nil } && m.act.normed != unsafe { nil } {
			rc_gr1 := cuda.gr_mix_f32(m.hc_slots.streams_f32, unsafe { nil }, m.act.k_buf, m.act.v_buf, unsafe { nil }, f32(1e-6), unsafe { nil }, m.act.normed, m.hc_slots.dots_f32, i32(16), i32(64), i32(4), i32(32), m.streams.compute)
			if rc_gr1 != 0 {
				return error('qwen4_weights.v: gr_mix_f32(warmup 16x64) failed: rc=${rc_gr1}')
			}
			if m.act.moe_out != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil } && warm_m > 0 {
				// Exercises both OP_T/OP_N (down/inject) and OP_N/OP_N (up) cuBLAS GEMMs at prefill M.
				rc_gr2 := cuda.gr_mix_f32(m.hc_slots.streams_f32, unsafe { nil }, m.act.k_buf, m.act.v_buf, m.act.moe_out, f32(1e-6), m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(warm_m), i32(warm_hidden), i32(warm_hc), i32(warm_lr), m.streams.compute)
				if rc_gr2 != 0 {
					return error('qwen4_weights.v: gr_mix_f32(warmup prefill) failed: rc=${rc_gr2}')
				}
				rc_hc := cuda.hc_collapse_f16(m.hc_slots.streams_f32, unsafe { nil }, m.act.k_buf, m.act.v_buf, f32(1e-6), m.act.normed, i32(warm_m), i32(warm_hidden), i32(warm_hc), i32(warm_lr), m.streams.compute)
				if rc_hc != 0 {
					return error('qwen4_weights.v: hc_collapse_f16(warmup prefill) failed: rc=${rc_hc}')
				}
			}
		}
		cuda.stream_synchronize(m.streams.compute)
	}
	if wl.dflash.active && !wl.dflash.gpu_ready && !dry_run {
		wl.dflash.load_gpu_weights(dry_run)!
	}
	if wl.maybe_load_folded_lora_cb != unsafe { nil } {
		wl.maybe_load_folded_lora_cb(dry_run)!
	}
	return sl.loaded_count
}

pub fn (mut wl Qwen4WeightLoader) quantize_hc_int8_weights() ! {
	mut m := wl.arenas
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
	k_hc := u64(hc_mult) * u64(hidden_dim)
	num_groups := (k_hc + 127) / 128

	down_i8_sz := align_up_256(u64(hc_lowrank) * k_hc)
	down_sc_sz := align_up_256(u64(hc_lowrank) * num_groups * 2)
	up_i8_sz := align_up_256(k_hc * u64(hc_lowrank))
	up_sc_sz := align_up_256(k_hc * 2)
	inj_i8_sz := align_up_256(u64(hc_mult) * k_hc)
	inj_sc_sz := align_up_256(u64(hc_mult) * num_groups * 2)
	want_i4 := hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320
	down_i4_sz := if want_i4 { align_up_256(u64(hc_lowrank) * (k_hc / 2)) } else { u64(0) }
	down_i4_sc_sz := if want_i4 { align_up_256(u64(hc_lowrank) * 8 * 2) } else { u64(0) }
	up_i4_sz := if want_i4 { align_up_256(k_hc * u64(hc_lowrank) / 2) } else { u64(0) }
	up_i4_sc_sz := if want_i4 { align_up_256(k_hc * 2) } else { u64(0) }
	i4_blk_sz := down_i4_sz + down_i4_sc_sz + up_i4_sz + up_i4_sc_sz
	full_blk_sz := down_i8_sz + down_sc_sz + up_i8_sz + up_sc_sz + inj_i8_sz + inj_sc_sz
	layer_blk_sz := full_blk_sz + i4_blk_sz
	collapse_sz := down_i8_sz + down_sc_sz + up_i8_sz + up_sc_sz

	mut total_bytes := u64(0)
	for lw in m.layer_weights {
		if lw.attn_hc_down_w != unsafe { nil } && lw.attn_hc_up_w != unsafe { nil } && lw.attn_hc_inject_w != unsafe { nil } {
			total_bytes += layer_blk_sz
		}
		if lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil } {
			total_bytes += layer_blk_sz
		}
	}
	if m.mtp_head.active {
		if m.mtp_head.layer0.attn_hc_down_w != unsafe { nil } && m.mtp_head.layer0.attn_hc_up_w != unsafe { nil } && m.mtp_head.layer0.attn_hc_inject_w != unsafe { nil } {
			total_bytes += full_blk_sz
		}
		if m.mtp_head.layer0.mlp_hc_down_w != unsafe { nil } && m.mtp_head.layer0.mlp_hc_up_w != unsafe { nil } && m.mtp_head.layer0.mlp_hc_inject_w != unsafe { nil } {
			total_bytes += full_blk_sz
		}
		if m.mtp_head.mixer_hc_down_w != unsafe { nil } && m.mtp_head.mixer_hc_up_w != unsafe { nil } {
			total_bytes += collapse_sz
		}
	}
	if m.act.final_hc_down_w != unsafe { nil } && m.act.final_hc_up_w != unsafe { nil } {
		total_bytes += collapse_sz
	}
	if total_bytes == 0 {
		return
	}
	if m.ptrs.hc_int8_slab != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.ptrs.hc_int8_slab)
		m.ptrs.hc_int8_slab = unsafe { nil }
	}
	slab := cuda.malloc_device(total_bytes)!
	m.ptrs.hc_int8_slab = slab
	mut cur := u64(slab)
	mut rc := 0

	for i := 0; i < m.layer_weights.len; i++ {
		if m.layer_weights[i].attn_hc_down_w != unsafe { nil } && m.layer_weights[i].attn_hc_up_w != unsafe { nil } && m.layer_weights[i].attn_hc_inject_w != unsafe { nil } {
			d_i8 := unsafe { &i8(cur) }
			cur += down_i8_sz
			d_sc := unsafe { voidptr(cur) }
			cur += down_sc_sz
			u_i8 := unsafe { &i8(cur) }
			cur += up_i8_sz
			u_sc := unsafe { voidptr(cur) }
			cur += up_sc_sz
			in_i8 := unsafe { &i8(cur) }
			cur += inj_i8_sz
			in_sc := unsafe { voidptr(cur) }
			cur += inj_sc_sz
			rc = cuda.quant_hc_int8_g128(m.layer_weights[i].attn_hc_down_w, d_i8, d_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('layer ${i} attn_hc down quant_hc_int8_g128 failed: rc=${rc}')
			}
			rc = cuda.quantize_gr_up_repack_i8(m.layer_weights[i].attn_hc_up_w, voidptr(u_i8), u_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
			if rc != 0 {
				return error('layer ${i} attn_hc up quantize_gr_up_repack_i8 failed: rc=${rc}')
			}
			rc = cuda.quant_hc_int8_g128(m.layer_weights[i].attn_hc_inject_w, in_i8, in_sc, i32(hc_mult), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('layer ${i} attn_hc inject quant_hc_int8_g128 failed: rc=${rc}')
			}
			m.layer_weights[i].attn_hc_down_i8 = d_i8
			m.layer_weights[i].attn_hc_down_sc = d_sc
			m.layer_weights[i].attn_hc_up_i8 = u_i8
			m.layer_weights[i].attn_hc_up_sc = u_sc
			m.layer_weights[i].attn_hc_inject_i8 = in_i8
			m.layer_weights[i].attn_hc_inject_sc = in_sc
			if want_i4 {
				d_i4 := unsafe { &u8(cur) }
				cur += down_i4_sz
				d_i4_sc := unsafe { voidptr(cur) }
				cur += down_i4_sc_sz
				u_i4 := unsafe { &u8(cur) }
				cur += up_i4_sz
				u_i4_sc := unsafe { voidptr(cur) }
				cur += up_i4_sc_sz
				rc = cuda.quant_hc_int4_fwht128_down(m.layer_weights[i].attn_hc_down_w, d_i4, d_i4_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
				if rc != 0 {
					return error('layer ${i} attn_hc down quant_hc_int4_fwht128_down failed: rc=${rc}')
				}
				rc = cuda.quantize_gr_up_fwht64_repack_i4(m.layer_weights[i].attn_hc_up_w, voidptr(u_i4), u_i4_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
				if rc != 0 {
					return error('layer ${i} attn_hc up quantize_gr_up_fwht64_repack_i4 failed: rc=${rc}')
				}
				m.layer_weights[i].attn_hc_down_i4 = d_i4
				m.layer_weights[i].attn_hc_down_i4_sc = d_i4_sc
				m.layer_weights[i].attn_hc_up_i4 = u_i4
				m.layer_weights[i].attn_hc_up_i4_sc = u_i4_sc
			}
		}
		if m.layer_weights[i].mlp_hc_down_w != unsafe { nil } && m.layer_weights[i].mlp_hc_up_w != unsafe { nil } && m.layer_weights[i].mlp_hc_inject_w != unsafe { nil } {
			d_i8 := unsafe { &i8(cur) }
			cur += down_i8_sz
			d_sc := unsafe { voidptr(cur) }
			cur += down_sc_sz
			u_i8 := unsafe { &i8(cur) }
			cur += up_i8_sz
			u_sc := unsafe { voidptr(cur) }
			cur += up_sc_sz
			in_i8 := unsafe { &i8(cur) }
			cur += inj_i8_sz
			in_sc := unsafe { voidptr(cur) }
			cur += inj_sc_sz
			rc = cuda.quant_hc_int8_g128(m.layer_weights[i].mlp_hc_down_w, d_i8, d_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('layer ${i} mlp_hc down quant_hc_int8_g128 failed: rc=${rc}')
			}
			rc = cuda.quantize_gr_up_repack_i8(m.layer_weights[i].mlp_hc_up_w, voidptr(u_i8), u_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
			if rc != 0 {
				return error('layer ${i} mlp_hc up quantize_gr_up_repack_i8 failed: rc=${rc}')
			}
			rc = cuda.quant_hc_int8_g128(m.layer_weights[i].mlp_hc_inject_w, in_i8, in_sc, i32(hc_mult), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('layer ${i} mlp_hc inject quant_hc_int8_g128 failed: rc=${rc}')
			}
			m.layer_weights[i].mlp_hc_down_i8 = d_i8
			m.layer_weights[i].mlp_hc_down_sc = d_sc
			m.layer_weights[i].mlp_hc_up_i8 = u_i8
			m.layer_weights[i].mlp_hc_up_sc = u_sc
			m.layer_weights[i].mlp_hc_inject_i8 = in_i8
			m.layer_weights[i].mlp_hc_inject_sc = in_sc
			if want_i4 {
				d_i4 := unsafe { &u8(cur) }
				cur += down_i4_sz
				d_i4_sc := unsafe { voidptr(cur) }
				cur += down_i4_sc_sz
				u_i4 := unsafe { &u8(cur) }
				cur += up_i4_sz
				u_i4_sc := unsafe { voidptr(cur) }
				cur += up_i4_sc_sz
				rc = cuda.quant_hc_int4_fwht128_down(m.layer_weights[i].mlp_hc_down_w, d_i4, d_i4_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
				if rc != 0 {
					return error('layer ${i} mlp_hc down quant_hc_int4_fwht128_down failed: rc=${rc}')
				}
				rc = cuda.quantize_gr_up_fwht64_repack_i4(m.layer_weights[i].mlp_hc_up_w, voidptr(u_i4), u_i4_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
				if rc != 0 {
					return error('layer ${i} mlp_hc up quantize_gr_up_fwht64_repack_i4 failed: rc=${rc}')
				}
				m.layer_weights[i].mlp_hc_down_i4 = d_i4
				m.layer_weights[i].mlp_hc_down_i4_sc = d_i4_sc
				m.layer_weights[i].mlp_hc_up_i4 = u_i4
				m.layer_weights[i].mlp_hc_up_i4_sc = u_i4_sc
			}
		}
	}
	if m.mtp_head.active {
		if m.mtp_head.layer0.attn_hc_down_w != unsafe { nil } && m.mtp_head.layer0.attn_hc_up_w != unsafe { nil } && m.mtp_head.layer0.attn_hc_inject_w != unsafe { nil } {
			d_i8 := unsafe { &i8(cur) }
			cur += down_i8_sz
			d_sc := unsafe { voidptr(cur) }
			cur += down_sc_sz
			u_i8 := unsafe { &i8(cur) }
			cur += up_i8_sz
			u_sc := unsafe { voidptr(cur) }
			cur += up_sc_sz
			in_i8 := unsafe { &i8(cur) }
			cur += inj_i8_sz
			in_sc := unsafe { voidptr(cur) }
			cur += inj_sc_sz
			rc = cuda.quant_hc_int8_g128(m.mtp_head.layer0.attn_hc_down_w, d_i8, d_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('mtp attn_hc down quant_hc_int8_g128 failed: rc=${rc}')
			}
			rc = cuda.quantize_gr_up_repack_i8(m.mtp_head.layer0.attn_hc_up_w, voidptr(u_i8), u_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
			if rc != 0 {
				return error('mtp attn_hc up quantize_gr_up_repack_i8 failed: rc=${rc}')
			}
			rc = cuda.quant_hc_int8_g128(m.mtp_head.layer0.attn_hc_inject_w, in_i8, in_sc, i32(hc_mult), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('mtp attn_hc inject quant_hc_int8_g128 failed: rc=${rc}')
			}
			m.mtp_head.layer0.attn_hc_down_i8 = d_i8
			m.mtp_head.layer0.attn_hc_down_sc = d_sc
			m.mtp_head.layer0.attn_hc_up_i8 = u_i8
			m.mtp_head.layer0.attn_hc_up_sc = u_sc
			m.mtp_head.layer0.attn_hc_inject_i8 = in_i8
			m.mtp_head.layer0.attn_hc_inject_sc = in_sc
		}
		if m.mtp_head.layer0.mlp_hc_down_w != unsafe { nil } && m.mtp_head.layer0.mlp_hc_up_w != unsafe { nil } && m.mtp_head.layer0.mlp_hc_inject_w != unsafe { nil } {
			d_i8 := unsafe { &i8(cur) }
			cur += down_i8_sz
			d_sc := unsafe { voidptr(cur) }
			cur += down_sc_sz
			u_i8 := unsafe { &i8(cur) }
			cur += up_i8_sz
			u_sc := unsafe { voidptr(cur) }
			cur += up_sc_sz
			in_i8 := unsafe { &i8(cur) }
			cur += inj_i8_sz
			in_sc := unsafe { voidptr(cur) }
			cur += inj_sc_sz
			rc = cuda.quant_hc_int8_g128(m.mtp_head.layer0.mlp_hc_down_w, d_i8, d_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('mtp mlp_hc down quant_hc_int8_g128 failed: rc=${rc}')
			}
			rc = cuda.quantize_gr_up_repack_i8(m.mtp_head.layer0.mlp_hc_up_w, voidptr(u_i8), u_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
			if rc != 0 {
				return error('mtp mlp_hc up quantize_gr_up_repack_i8 failed: rc=${rc}')
			}
			rc = cuda.quant_hc_int8_g128(m.mtp_head.layer0.mlp_hc_inject_w, in_i8, in_sc, i32(hc_mult), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('mtp mlp_hc inject quant_hc_int8_g128 failed: rc=${rc}')
			}
			m.mtp_head.layer0.mlp_hc_down_i8 = d_i8
			m.mtp_head.layer0.mlp_hc_down_sc = d_sc
			m.mtp_head.layer0.mlp_hc_up_i8 = u_i8
			m.mtp_head.layer0.mlp_hc_up_sc = u_sc
			m.mtp_head.layer0.mlp_hc_inject_i8 = in_i8
			m.mtp_head.layer0.mlp_hc_inject_sc = in_sc
		}
		if m.mtp_head.mixer_hc_down_w != unsafe { nil } && m.mtp_head.mixer_hc_up_w != unsafe { nil } {
			d_i8 := unsafe { &i8(cur) }
			cur += down_i8_sz
			d_sc := unsafe { voidptr(cur) }
			cur += down_sc_sz
			u_i8 := unsafe { &i8(cur) }
			cur += up_i8_sz
			u_sc := unsafe { voidptr(cur) }
			cur += up_sc_sz
			rc = cuda.quant_hc_int8_g128(m.mtp_head.mixer_hc_down_w, d_i8, d_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
			if rc != 0 {
				return error('mtp mixer_hc down quant_hc_int8_g128 failed: rc=${rc}')
			}
			rc = cuda.quantize_gr_up_repack_i8(m.mtp_head.mixer_hc_up_w, voidptr(u_i8), u_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
			if rc != 0 {
				return error('mtp mixer_hc up quantize_gr_up_repack_i8 failed: rc=${rc}')
			}
			m.mtp_head.mixer_hc_down_i8 = d_i8
			m.mtp_head.mixer_hc_down_sc = d_sc
			m.mtp_head.mixer_hc_up_i8 = u_i8
			m.mtp_head.mixer_hc_up_sc = u_sc
		}
	}
	if m.act.final_hc_down_w != unsafe { nil } && m.act.final_hc_up_w != unsafe { nil } {
		d_i8 := unsafe { &i8(cur) }
		cur += down_i8_sz
		d_sc := unsafe { voidptr(cur) }
		cur += down_sc_sz
		u_i8 := unsafe { &i8(cur) }
		cur += up_i8_sz
		u_sc := unsafe { voidptr(cur) }
		cur += up_sc_sz
		rc = cuda.quant_hc_int8_g128(m.act.final_hc_down_w, d_i8, d_sc, i32(hc_lowrank), i32(k_hc), m.streams.compute)
		if rc != 0 {
			return error('final_hc down quant_hc_int8_g128 failed: rc=${rc}')
		}
		rc = cuda.quantize_gr_up_repack_i8(m.act.final_hc_up_w, voidptr(u_i8), u_sc, i32(hc_mult), i32(hidden_dim), i32(hc_lowrank), m.streams.compute)
		if rc != 0 {
			return error('final_hc up quantize_gr_up_repack_i8 failed: rc=${rc}')
		}
		m.act.final_hc_down_i8 = d_i8
		m.act.final_hc_down_sc = d_sc
		m.act.final_hc_up_i8 = u_i8
		m.act.final_hc_up_sc = u_sc
	}
}


// ---- AQUA-KV predictor storage + SGF per-slot rerotation state ----

pub struct AquaPredictorWeights {
pub mut:
	d_in   int
	d_out  int
	w_dev  voidptr
	b_dev  voidptr
	loaded bool
}

pub struct AquaKvRuntimeState {
pub mut:
	enabled         bool
	sgf_enabled     bool
	predictor_path  string
	loaded          bool
	predictors      map[int]AquaPredictorWeights
	fused           map[int]AquaPredictorWeights
	// SGF rerotation state is keyed by (layer_idx << 32) | uint(slot0): every
	// QSA layer reropes its own K plane once per forward step, so a slot-only
	// key made the second and later layers compute a negative delta and rerope
	// the first layer's tokens again.
	sgf_delta_dev   map[u64]voidptr
	sgf_delta_bytes map[u64]int
	sgf_last_pos    map[u64]int
	// AQUA-KV per-call work buffers, reused across layers/calls instead of
	// malloc/free per layer. Keyed by (device_id << 32) ^ stream handle so two
	// compute streams never share live async scratch (Rule 22).
	scratch               map[string]AquaKvScratch
	scratch_allocs        u64
	scratch_reuses        u64
	scratch_grows         u64
	scratch_releases      u64
}

pub struct AquaKvScratch {
pub mut:
	device_id    int
	stream_handle u64
	primed       bool
	pred_bytes   u64
	codes_bytes  u64
	scales_bytes u64
	rec_bytes    u64
	pred_out     voidptr
	codes        voidptr
	scales       voidptr
	rec_k        voidptr
	anc_codes    voidptr
	anc_scales   voidptr
	anc_mins     voidptr
	rec_v        voidptr
	fused_v      voidptr
}

// sgf_rerope_key binds rerotation state to both the sequence slot and the QSA
// layer that owns the K plane being reroped.
pub fn sgf_rerope_key(layer_idx int, slot int) u64 {
	return (u64(u32(layer_idx)) << 32) | u64(u32(slot))
}

// aqua_scratch_key binds reusable device scratch to the owning device and
// compute stream handle (Rule 22: no cross-stream sharing of live async work).
pub fn aqua_scratch_key(device_id int, stream cuda.Stream) string {
	return 'd${device_id}:s${u64(stream)}'
}
