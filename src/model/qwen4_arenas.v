module model

import config
import cuda
import loader
import math

// Named-region layout inside the 'act_scratch_and_graph_desc' arena band
// (1024 MiB reserved in loader/gpu_loader.v). Band sizes accommodate >= 4,096
// rows at hidden=2560, hc=4, q_dim=6144, qkv_dim=10240, moe_inter=640, top_k=10.
// Forward legs writing more than streams_row_capacity() rows would spill past
// a band boundary; streams_row_capacity() takes the minimum across all critical
// activation bands so no model geometry can overflow a band.
const act_mib = u64(1024 * 1024)
const act_q_buf_len = u64(84) * act_mib
const act_attn_out_len = u64(56) * act_mib
const act_gate_buf_len = u64(104) * act_mib
const act_up_buf_len = u64(56) * act_mib
const act_moe_out_len = u64(32) * act_mib
const act_work_x_len = u64(56) * act_mib
const streams_band_off = u64(520) * act_mib
const streams_band_len = u64(176) * act_mib
const act_moe_scratch_len = u64(64) * act_mib
const act_shared_inter_len = u64(24) * act_mib
const act_shared_out_len = u64(24) * act_mib
const act_gdn_a_off = u64(984) * act_mib
const act_gdn_b_off = u64(1000) * act_mib
const act_gdn_alog_off = u64(1016) * act_mib
const act_gdn_dtbias_off = u64(1020) * act_mib
// Region lengths as RESERVED in loader/gpu_loader.v ('act_scratch_and_graph_desc'):
// 1024 MiB on <48 GiB cards, 2560 MiB on >=48 GiB cards.
const act_region_len = u64(1024) * act_mib
const act_region_large_len = u64(2560) * act_mib

struct ActArenaLayout {
	region_len       u64
	hidden_off       u64
	residual_off     u64
	normed_off       u64
	q_buf_off        u64
	q_buf_len        u64
	k_buf_off        u64
	v_buf_off        u64
	attn_out_off     u64
	attn_out_len     u64
	gate_buf_off     u64
	gate_buf_len     u64
	up_buf_off       u64
	up_buf_len       u64
	moe_out_off      u64
	moe_out_len      u64
	work_x_off       u64
	work_x_len       u64
	streams_off      u64
	streams_len      u64
	moe_scratch_off  u64
	moe_scratch_len  u64
	shared_inter_off u64
	shared_inter_len u64
	shared_out_off   u64
	shared_out_len   u64
	router_off       u64
	scalar_off       u64
	hc_post_a_off    u64
	hc_post_b_off    u64
	hc_dots_off      u64
	kv_meta_off      u64
	mtp_off          u64
	expert_meta_off  u64
	gdn_a_off        u64
	gdn_b_off        u64
	gdn_alog_off     u64
	gdn_dtbias_off   u64
}

fn act_arena_layout(region_size u64) ActArenaLayout {
	if region_size >= act_region_large_len {
		return ActArenaLayout{
			region_len:       act_region_large_len
			hidden_off:       0
			residual_off:     64 * act_mib
			normed_off:       128 * act_mib
			q_buf_off:        192 * act_mib
			q_buf_len:        216 * act_mib
			k_buf_off:        408 * act_mib
			v_buf_off:        468 * act_mib
			attn_out_off:     528 * act_mib
			attn_out_len:     144 * act_mib
			gate_buf_off:     672 * act_mib
			gate_buf_len:     264 * act_mib
			up_buf_off:       936 * act_mib
			up_buf_len:       144 * act_mib
			moe_out_off:      1080 * act_mib
			moe_out_len:      80 * act_mib
			work_x_off:       1160 * act_mib
			work_x_len:       144 * act_mib
			streams_off:      1304 * act_mib
			streams_len:      448 * act_mib
			moe_scratch_off:  1752 * act_mib
			moe_scratch_len:  164 * act_mib
			shared_inter_off: 1916 * act_mib
			shared_inter_len: 60 * act_mib
			shared_out_off:   1976 * act_mib
			shared_out_len:   60 * act_mib
			router_off:       2036 * act_mib
			scalar_off:       2060 * act_mib
			hc_post_a_off:    2068 * act_mib
			hc_post_b_off:    2092 * act_mib
			hc_dots_off:      2116 * act_mib
			kv_meta_off:      2140 * act_mib
			mtp_off:          2180 * act_mib
			expert_meta_off:  2224 * act_mib
			gdn_a_off:        2520 * act_mib
			gdn_b_off:        2536 * act_mib
			gdn_alog_off:     2552 * act_mib
			gdn_dtbias_off:   2556 * act_mib
		}
	}
	return ActArenaLayout{
		region_len:       act_region_len
		hidden_off:       0
		residual_off:     28 * act_mib
		normed_off:       56 * act_mib
		q_buf_off:        84 * act_mib
		q_buf_len:        act_q_buf_len
		k_buf_off:        168 * act_mib
		v_buf_off:        192 * act_mib
		attn_out_off:     216 * act_mib
		attn_out_len:     act_attn_out_len
		gate_buf_off:     272 * act_mib
		gate_buf_len:     act_gate_buf_len
		up_buf_off:       376 * act_mib
		up_buf_len:       act_up_buf_len
		moe_out_off:      432 * act_mib
		moe_out_len:      act_moe_out_len
		work_x_off:       464 * act_mib
		work_x_len:       act_work_x_len
		streams_off:      streams_band_off
		streams_len:      streams_band_len
		moe_scratch_off:  streams_band_off + streams_band_len
		moe_scratch_len:  act_moe_scratch_len
		shared_inter_off: 760 * act_mib
		shared_inter_len: act_shared_inter_len
		shared_out_off:   784 * act_mib
		shared_out_len:   act_shared_out_len
		router_off:       808 * act_mib
		scalar_off:       816 * act_mib
		hc_post_a_off:    824 * act_mib
		hc_post_b_off:    832 * act_mib
		hc_dots_off:      840 * act_mib
		kv_meta_off:      848 * act_mib
		mtp_off:          888 * act_mib
		expert_meta_off:  932 * act_mib
		gdn_a_off:        act_gdn_a_off
		gdn_b_off:        act_gdn_b_off
		gdn_alog_off:     act_gdn_alog_off
		gdn_dtbias_off:   act_gdn_dtbias_off
	}
}

// prefill_head_alias_scratch_bytes returns the bytes of LM-head logits that can
// be aliased into the activation scratch bands: logits_f16 aliases q_buf
// (vocab*2 bytes/row) and logits aliases work_x (vocab*4 bytes/row), so the
// usable f16-logits capacity is min(q_buf_len, work_x_len / 2).
fn prefill_head_alias_scratch_bytes(q_buf_len u64, work_x_len u64) u64 {
	q_cap := if q_buf_len > 0 { q_buf_len } else { u64(0) }
	w_cap := work_x_len / 2
	return if q_cap < w_cap { q_cap } else { w_cap }
}

fn (m &Qwen4ExpModel) act_region_size() u64 {
	for r in m.arena.regions {
		if r.name == 'act_scratch_and_graph_desc' && r.size > 0 {
			return r.size
		}
	}
	for r in m.device_arena.plan.regions {
		if r.name == 'act_scratch_and_graph_desc' && r.size > 0 {
			return r.size
		}
	}
	return act_region_len
}

// streams_row_capacity returns the maximum number of rows safely held across
// ALL critical activation bands in 'act_scratch_and_graph_desc' at the loaded
// geometry (minimum over streams_f32, gate_buf, q_buf, attn_out, up_buf,
// moe_scratch, work_x, shared_out_buf, shared_inter_buf, and moe_out).
// Returns 0 when geometry is unknown (dry/test fixtures); callers treat 0 as
// "no clamp / no assert".
pub fn (m &Qwen4ExpModel) streams_row_capacity() int {
	c := m.manifest.cfg
	if c.hidden_size <= 0 {
		return 0
	}
	hidden := u64(c.hidden_size)
	hc := u64(if c.hc_count > 0 { c.hc_count } else { 4 })
	num_q_heads := u64(if c.num_attention_heads > 0 { c.num_attention_heads } else { 32 })
	head_dim := u64(if c.head_dim > 0 { c.head_dim } else { 128 })
	q_dim := num_q_heads * head_dim
	gdn_k_heads := u64(if c.linear_num_key_heads > 0 { c.linear_num_key_heads } else { 0 })
	gdn_k_dim := u64(if c.linear_key_head_dim > 0 { c.linear_key_head_dim } else { 0 })
	gdn_v_heads := u64(if c.linear_num_value_heads > 0 { c.linear_num_value_heads } else { 0 })
	gdn_v_dim := u64(if c.linear_value_head_dim > 0 { c.linear_value_head_dim } else { 0 })
	qkv_dim := 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
	z_dim := gdn_v_heads * gdn_v_dim
	moe_inter := u64(if c.moe_intermediate_size > 0 {
		c.moe_intermediate_size
	} else if c.intermediate_size > 0 {
		c.intermediate_size
	} else {
		0
	})
	shared_inter := u64(if c.shared_expert_intermediate_size > 0 {
		c.shared_expert_intermediate_size
	} else if c.num_experts > 0 {
		int(moe_inter)
	} else {
		0
	})
	dense_inter := u64(if c.num_experts == 0 && c.intermediate_size > 0 {
		c.intermediate_size
	} else {
		0
	})
	top_k := u64(if c.num_experts_per_tok > 0 { c.num_experts_per_tok } else { 10 })

	lay := act_arena_layout(m.act_region_size())
	mut cap := lay.streams_len / (hc * hidden * 4)

	// gate_buf: gated q_proj (2*q_dim), gdn_z (z_dim), ple_key_proj (hc*hidden), shared/dense gate
	mut gate_elems := 2 * q_dim
	if z_dim > gate_elems {
		gate_elems = z_dim
	}
	if hc * hidden > gate_elems {
		gate_elems = hc * hidden
	}
	if shared_inter > gate_elems {
		gate_elems = shared_inter
	}
	if dense_inter > gate_elems {
		gate_elems = dense_inter
	}
	if gate_elems > 0 {
		c_gate := lay.gate_buf_len / (gate_elems * 2)
		if c_gate < cap {
			cap = c_gate
		}
	}

	// q_buf: QSA q_proj (q_dim) or GDN qkv_proj (qkv_dim)
	q_elems := if qkv_dim > q_dim { qkv_dim } else { q_dim }
	if q_elems > 0 {
		c_q := lay.q_buf_len / (q_elems * 2)
		if c_q < cap {
			cap = c_q
		}
	}

	// attn_out: QSA attn (q_dim) or GDN step output (z_dim)
	attn_elems := if z_dim > q_dim { z_dim } else { q_dim }
	if attn_elems > 0 {
		c_attn := lay.attn_out_len / (attn_elems * 2)
		if c_attn < cap {
			cap = c_attn
		}
	}

	// up_buf: sigmoid gate (q_dim), gdn gated norm (z_dim), shared/dense up, ple value (hidden)
	mut up_elems := attn_elems
	if hidden > up_elems {
		up_elems = hidden
	}
	if shared_inter > up_elems {
		up_elems = shared_inter
	}
	if dense_inter > up_elems {
		up_elems = dense_inter
	}
	if up_elems > 0 {
		c_up := lay.up_buf_len / (up_elems * 2)
		if c_up < cap {
			cap = c_up
		}
	}

	// moe_scratch: (top_k + 1) * moe_inter f16 (MoE models with folded shared expert)
	if c.num_experts > 0 && moe_inter > 0 && top_k > 0 {
		c_moe := lay.moe_scratch_len / ((top_k + 1) * moe_inter * 2)
		if c_moe < cap {
			cap = c_moe
		}
	}

	// work_x: EXL3 Hadamard input scratch (max k_dim across all linears)
	if up_elems > 0 {
		c_wx := lay.work_x_len / (up_elems * 2)
		if c_wx < cap {
			cap = c_wx
		}
	}

	// shared_out_buf (hidden f16) and shared_inter_buf (shared_inter f16)
	c_so := lay.shared_out_len / (hidden * 2)
	if c_so < cap {
		cap = c_so
	}
	if shared_inter > 0 {
		c_si := lay.shared_inter_len / (shared_inter * 2)
		if c_si < cap {
			cap = c_si
		}
	}

	// moe_out: hidden f16 (MoE) or dense_inter f16 (dense SwiGLU)
	moe_out_elems := if dense_inter > hidden { dense_inter } else { hidden }
	c_mo := lay.moe_out_len / (moe_out_elems * 2)
	if c_mo < cap {
		cap = c_mo
	}

	return int(cap)
}

fn align_up_256(n u64) u64 {
	return (n + 255) & ~u64(255)
}

fn (m &Qwen4ExpModel) gdn_strides() (u64, u64) {
	cs, ss_f32 := m.manifest.cfg.gdn_state_strides()
	ss := if m.cfg.gdn_state_f16 { ss_f32 / 2 } else { ss_f32 }
	return cs, ss
}

// should_pin_ssm_l2 decides whether to keep the GDN SSM state pinned in L2
// cache with hysteresis (dwell >= 4 steps) to avoid thrashing CUDA stream
// access policies on transient batch-size spikes.
pub fn should_pin_ssm_l2(active_batch int, currently_pinned bool, dwell int) (bool, int) {
	want_pin := active_batch <= 2
	if want_pin == currently_pinned {
		return currently_pinned, 0
	}
	next_dwell := dwell + 1
	if next_dwell >= 4 {
		return want_pin, 0
	}
	return currently_pinned, next_dwell
}

// apply_l2_persist_mode pins or releases the GDN SSM state L2 persistence window.
pub fn (mut m Qwen4ExpModel) apply_l2_persist_mode(pin_ssm bool) {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	if m.ssm_l2_applied && m.ssm_l2_last_pin == pin_ssm {
		return
	}
	if pin_ssm {
		if m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
			l2_max := u64(40) * 1024 * 1024
			l2_bytes := if m.gdn_bufs.base_ssm_bytes < l2_max {
				m.gdn_bufs.base_ssm_bytes
			} else {
				l2_max
			}
			rc_l2 := cuda.set_l2_persist_window(m.gdn_bufs.base_ssm_state, l2_bytes, f32(1.0),
				m.streams.compute)
			if rc_l2 != 0 {
				eprintln('[gdn] WARN: set_l2_persist_window rc=${rc_l2}')
			} else {
				m.ssm_l2_applied = true
				m.ssm_l2_last_pin = true
			}
		}
	} else {
		rc_l2 := cuda.reset_l2_persist_window(m.streams.compute)
		if rc_l2 != 0 {
			eprintln('[gdn] WARN: reset_l2_persist_window rc=${rc_l2}')
		} else {
			m.ssm_l2_applied = true
			m.ssm_l2_last_pin = false
		}
	}
}

// Reallocate only the dynamic KV / SealKV / GDN arenas in-place without reloading weights.
pub fn (m &Qwen4ExpModel) dynamic_slots_for_reserve(vram_reserve_gib f64, total_kv_tokens i64) int {
	_, total_b := cuda.mem_info_bytes() or { u64(0), u64(0) }
	if total_b == 0 {
		return m.cfg.max_batch_size
	}
	card_gib := f64(total_b) / f64(u64(1) << 30)
	mut n_attn := if m.qsa_layers.len > 0 { m.qsa_layers.len } else { 1 }
	if m.manifest.cfg.has_mtp || m.manifest.cfg.mtp_num_hidden_layers > 0 {
		n_attn += if m.manifest.cfg.mtp_num_hidden_layers > 0 {
			m.manifest.cfg.mtp_num_hidden_layers
		} else {
			1
		}
	}
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	kv_bpt := if m.active_arch.family == .nemochonk {
		mut n_dsa := 0
		for sp in m.manifest.cfg.layer_specs {
			if sp.has_dsa {
				n_dsa++
			}
		}
		dsa_hd := u64(if m.manifest.cfg.dsa_head_dim > 0 {
			m.manifest.cfg.dsa_head_dim
		} else {
			128
		})
		u64(n_dsa) * (u64(kv_h) * u64(hd) * 2 + dsa_hd) * 2
	} else {
		kv_bytes_per_token_for(n_attn, kv_h, hd)
	}
	planned := loader.plan_model_arenas_with_knobs(m.manifest, 1, m.cfg.max_seq_len, kv_bpt, card_gib,
		total_kv_tokens, vram_reserve_gib, m.cfg.gdn_state_f16, m.cfg.hc_int8, m.cfg.gdn_state_int8) or { return m.cfg.max_batch_size }
	return if planned.resolved_max_batch > 0 {
		planned.resolved_max_batch
	} else {
		m.cfg.max_batch_size
	}
}

pub fn (mut m Qwen4ExpModel) reallocate_kv_gdn_arenas(new_max_batch int, new_max_seq int, new_total_kv_tokens i64) ! {
	if new_max_batch <= 0 || new_max_seq <= 0 {
		return error('reallocate_kv_gdn_arenas: invalid capacity max_batch=${new_max_batch} max_seq=${new_max_seq}')
	}
	if m.active_arch.family == .nemochonk {
		if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
			rc := cuda.stream_synchronize(m.streams.compute)
			if rc != 0 {
				return error('reallocate_kv_gdn_arenas(nemochonk): stream_synchronize rc=${rc}')
			}
		}
		max_pos := if m.manifest.cfg.max_position_embeddings > 0 {
			m.manifest.cfg.max_position_embeddings
		} else {
			1048576
		}
		eff_cap := if new_max_seq > max_pos { max_pos } else { new_max_seq }
		for sid, kv_len in m.nc.dsa_kv_lens {
			if kv_len > eff_cap {
				return error('reallocate_kv_gdn_arenas(nemochonk): cannot shrink dsa_kv_cap ${m.nc.dsa_kv_cap} -> ${eff_cap} below live slot ${sid} len=${kv_len}')
			}
		}
		m.resize_nemochonk_slots(new_max_batch)!
		if new_max_batch != m.cfg.max_batch_size || eff_cap != m.nc.dsa_kv_cap {
			if m.nc.decode_graph_captured.len > 0 {
				m.nc.decode_graph.invalidate_captured()
				m.nc.decode_graph_captured.clear()
			}
			if m.nc.verify_graph_captured.len > 0 {
				m.nc.verify_graph.invalidate_captured()
				m.nc.verify_graph_captured.clear()
			}
		}
		m.cfg.max_batch_size = new_max_batch
		m.cfg.max_seq_len = new_max_seq
		m.cfg.total_kv_tokens = new_total_kv_tokens
		m.nc.dsa_kv_cap = eff_cap
		return
	}
	rc_csync := cuda.stream_synchronize(m.streams.compute)
	if rc_csync != 0 {
		return error('reallocate_kv_gdn_arenas: compute stream_synchronize rc=${rc_csync}')
	}
	if m.streams.aux != unsafe { nil } {
		rc_async := cuda.stream_synchronize(m.streams.aux)
		if rc_async != 0 {
			return error('reallocate_kv_gdn_arenas: aux stream_synchronize rc=${rc_async}')
		}
	}
	prev_max_batch := m.cfg.max_batch_size

	mut n_attn := if m.qsa_layers.len > 0 { m.qsa_layers.len } else { 1 }
	if m.manifest.cfg.has_mtp || m.manifest.cfg.mtp_num_hidden_layers > 0 {
		n_attn += if m.manifest.cfg.mtp_num_hidden_layers > 0 {
			m.manifest.cfg.mtp_num_hidden_layers
		} else {
			1
		}
	}
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	kv_bpt := if m.active_arch.family == .nemochonk {
		mut n_dsa := 0
		for sp in m.manifest.cfg.layer_specs {
			if sp.has_dsa {
				n_dsa++
			}
		}
		dsa_hd := u64(if m.manifest.cfg.dsa_head_dim > 0 {
			m.manifest.cfg.dsa_head_dim
		} else {
			128
		})
		u64(n_dsa) * (u64(kv_h) * u64(hd) * 2 + dsa_hd) * 2
	} else {
		kv_bytes_per_token_for(n_attn, kv_h, hd)
	}
	kv_toks := if new_total_kv_tokens > 0 {
		u64(new_total_kv_tokens)
	} else {
		u64(new_max_batch) * u64(new_max_seq)
	}
	kv_sz := kv_toks * kv_bpt

	n_kv_layers := m.manifest.cfg.kv_layer_count()
	sk_sz := u64(new_max_batch) * 3 * 256 * u64(kv_h) * u64(hd) * 4 * u64(n_kv_layers)

	has_gdn := m.manifest.cfg.linear_num_value_heads > 0 || m.manifest.cfg.model_type !in [
		'qwen3',
		'qwen2',
		'llama',
	]
	mut gdn_sz := u64(0)
	if has_gdn {
		n_gdn := u64(m.manifest.cfg.gdn_layer_count())
		cs, ss := m.gdn_strides()
		gdn_sz = n_gdn * u64(new_max_batch) * (cs + ss) * 2
	}

	new_dyn_est := kv_sz + sk_sz + gdn_sz
	if new_dyn_est > m.device_arena.dynamic_size {
		extra := new_dyn_est - m.device_arena.dynamic_size
		if !m.device_arena.can_grow_dynamic_arena(extra) {
			return error('insufficient VRAM headroom to grow dynamic arena by ${extra} B')
		}
	}
	// Transactional staging: allocate, zero/init, and validate side buffers BEFORE
	// replacing the live dynamic arena, freeing old buffers, or mutating m.cfg / pointers.
	has_cuda_live := !m.device_arena.dry_run && cuda.is_cuda_enabled()
	mut staged_cs := unsafe { &f32(nil) }
	mut staged_sh := unsafe { &i32(nil) }
	if has_cuda_live {
		if m.ple_state.conv_state_dev != unsafe { nil } && new_max_batch > m.ple_state.conv_state_slots {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
				m.manifest.cfg.ple_conv_kernel_size
			} else {
				4
			}
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 {
				m.manifest.cfg.hidden_size
			} else {
				4096
			}
			if win > 0 {
				cs_bytes := u64(new_max_batch) * u64(win) * u64(hc_mult * hidden_dim) * 4
				new_cs := cuda.malloc_device(cs_bytes) or {
					return error('reallocate_kv_gdn_arenas: conv_state_dev malloc_device(${cs_bytes} B) failed: ${err}')
				}
				rc_ms := cuda.memset_async(new_cs, 0, cs_bytes, m.streams.compute)
				if rc_ms != 0 {
					cuda.free_device(new_cs)
					return error('reallocate_kv_gdn_arenas: conv_state_dev memset_async rc=${rc_ms}')
				}
				staged_cs = unsafe { &f32(new_cs) }
			}
		}
		if m.ple_state.d_slot_tok_hist != unsafe { nil } && new_max_batch > prev_max_batch {
			if ple := m.ple {
				ctx := if ple.ngram_size > 1 { ple.ngram_size - 1 } else { 0 }
				if ctx > 0 {
					hist_elems := new_max_batch * ctx
					hist_bytes := u64(hist_elems) * 4
					new_sh := cuda.malloc_device(hist_bytes) or {
						if staged_cs != unsafe { nil } {
							rc_sc := cuda.stream_synchronize(m.streams.compute)
							if rc_sc != 0 {
								eprintln('[qwen4] ERROR: reallocate_kv_gdn_arenas cleanup stream_synchronize rc=${rc_sc}')
								return error('reallocate_kv_gdn_arenas: d_slot_tok_hist malloc_device(${hist_bytes} B) failed: ${err} (cleanup stream_synchronize rc=${rc_sc})')
							}
							cuda.free_device(voidptr(staged_cs))
						}
						return error('reallocate_kv_gdn_arenas: d_slot_tok_hist malloc_device(${hist_bytes} B) failed: ${err}')
					}
					mut init_hist := []i32{len: hist_elems, init: i32(ple.eos_token_id)}
					rc_h := cuda.memcpy_sync(new_sh, init_hist.data, hist_bytes, cuda.cuda_memcpy_host_to_device)
					if rc_h != 0 {
						cuda.free_device(new_sh)
						if staged_cs != unsafe { nil } {
							rc_sc := cuda.stream_synchronize(m.streams.compute)
							if rc_sc != 0 {
								eprintln('[qwen4] ERROR: reallocate_kv_gdn_arenas cleanup stream_synchronize rc=${rc_sc}')
								return error('reallocate_kv_gdn_arenas: d_slot_tok_hist init memcpy_sync rc=${rc_h} (cleanup stream_synchronize rc=${rc_sc})')
							}
							cuda.free_device(voidptr(staged_cs))
						}
						return error('reallocate_kv_gdn_arenas: d_slot_tok_hist init memcpy_sync rc=${rc_h}')
					}
					old_elems := prev_max_batch * ctx
					if old_elems > 0 {
						rc_c := cuda.memcpy_sync(new_sh, voidptr(m.ple_state.d_slot_tok_hist), u64(old_elems) * 4, cuda.cuda_memcpy_device_to_device)
						if rc_c != 0 {
							cuda.free_device(new_sh)
							if staged_cs != unsafe { nil } {
								rc_sc := cuda.stream_synchronize(m.streams.compute)
								if rc_sc != 0 {
									eprintln('[qwen4] ERROR: reallocate_kv_gdn_arenas cleanup stream_synchronize rc=${rc_sc}')
									return error('reallocate_kv_gdn_arenas: d_slot_tok_hist preserve memcpy_sync rc=${rc_c} (cleanup stream_synchronize rc=${rc_sc})')
								}
								cuda.free_device(voidptr(staged_cs))
							}
							return error('reallocate_kv_gdn_arenas: d_slot_tok_hist preserve memcpy_sync rc=${rc_c}')
						}
					}
					staged_sh = unsafe { &i32(new_sh) }
				}
			}
		}
	}
	m.device_arena.reallocate_dynamic(kv_sz, sk_sz, gdn_sz) or {
		if staged_cs != unsafe { nil } {
			rc_sc := cuda.stream_synchronize(m.streams.compute)
			if rc_sc != 0 {
				eprintln('[qwen4] ERROR: reallocate_kv_gdn_arenas cleanup stream_synchronize rc=${rc_sc}')
				if staged_sh != unsafe { nil } {
					cuda.free_device(voidptr(staged_sh))
				}
				return error('${err} (cleanup stream_synchronize rc=${rc_sc})')
			}
			cuda.free_device(voidptr(staged_cs))
		}
		if staged_sh != unsafe { nil } {
			cuda.free_device(voidptr(staged_sh))
		}
		return err
	}
	// Commit point: dynamic arena allocation succeeded; invalidate old graphs,
	// swap in staged buffers, update cfg/pointers, and zero new regions loudly.
	m.graph_runner.destroy()
	if m.mtp_head.step_graph != unsafe { nil } || m.mtp_head.step_exec != unsafe { nil } {
		cuda.graph_destroy_pair(m.mtp_head.step_graph, m.mtp_head.step_exec)
		m.mtp_head.step_graph = unsafe { nil }
		m.mtp_head.step_exec = unsafe { nil }
		m.mtp_head.step_graph_captured = false
	}
	m.cfg.max_batch_size = new_max_batch
	m.cfg.max_seq_len = new_max_seq
	m.cfg.total_kv_tokens = new_total_kv_tokens

	if gdn_base := m.device_arena.region_ptr('gdn_base_and_stage') {
		if has_gdn {
			n_gdn := u64(m.manifest.cfg.gdn_layer_count())
			cs, ss := m.gdn_strides()
			slots := u64(new_max_batch)
			conv_plane := n_gdn * slots * cs
			ssm_plane := n_gdn * slots * ss
			plane := conv_plane + ssm_plane
			m.gdn_bufs.base_conv_state = gdn_base
			m.gdn_bufs.base_ssm_state = unsafe { voidptr(u64(gdn_base) + conv_plane) }
			m.gdn_bufs.base_ssm_bytes = ssm_plane
			m.gdn_bufs.stage_conv_state = unsafe { voidptr(u64(gdn_base) + plane) }
			m.gdn_bufs.stage_ssm_state = unsafe { voidptr(u64(gdn_base) + plane + conv_plane) }
		}
	}
	if kv_base := m.device_arena.region_ptr('kv_pool_nvfp4') {
		k_part := ((kv_sz * 38) / 100) & ~u64(255)
		ks_part := ((kv_sz * 6) / 100) & ~u64(255)
		km_part := ((kv_sz * 6) / 100) & ~u64(255)
		v_part := ((kv_sz * 38) / 100) & ~u64(255)
		vs_part := ((kv_sz * 6) / 100) & ~u64(255)
		qsa_part := (kv_sz - (k_part + ks_part + km_part + v_part + vs_part)) & ~u64(255)
		kb := u64(kv_base)
		m.kv_bufs.k_nvfp4 = kv_base
		m.kv_bufs.k_scales_e4m3 = unsafe { voidptr(kb + k_part) }
		m.kv_bufs.k_mean_fp16 = unsafe { voidptr(kb + k_part + ks_part) }
		m.kv_bufs.v_nvfp4 = unsafe { voidptr(kb + k_part + ks_part + km_part) }
		m.kv_bufs.v_scales_e4m3 = unsafe { voidptr(kb + k_part + ks_part + km_part + v_part) }
		m.kv_bufs.qsa_k_pooled = unsafe { voidptr(kb + k_part + ks_part + km_part + v_part + vs_part) }
		m.kv_bufs.kv_num_layers = n_kv_layers
		m.kv_bufs.layer_k_stride = (k_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_ks_stride = (ks_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_km_stride = (km_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_v_stride = (v_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_vs_stride = (vs_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_qsa_stride = (qsa_part / u64(n_kv_layers)) & ~u64(255)
	}
	if sk_base := m.device_arena.region_ptr('sealkv_fp16_sink_tail') {
		m.kv_bufs.sealkv_fp16 = sk_base
		if sk_sz > 0 && n_kv_layers > 0 {
			m.kv_bufs.layer_sk_stride = (sk_sz / u64(n_kv_layers)) & ~u64(255)
		}
	}
	max_pages := if m.cfg.page_size > 0 {
		(new_max_seq + m.cfg.page_size - 1) / m.cfg.page_size
	} else {
		1536
	}
	m.graph_runner = cuda.new_graph_bucket_runner(m.cfg.graph_buckets, max_pages)
	m.graph_runner.attach_streams(m.streams)
	m.kv_bufs.fp16_ring = []i32{len: new_max_batch * 3, init: i32(-1)}
	slab_n := if new_max_batch * 4 > 64 { new_max_batch * 4 } else { 64 }
	m.kv_bufs.fp16_slab = []i32{len: slab_n, init: i32(-1)}
	m.kv_bufs.fp16_slab_pos = 0
	m.kv_bufs.last_md_bsz = 0
	if has_cuda_live {
		if staged_cs != unsafe { nil } {
			if m.ple_state.conv_state_dev != unsafe { nil } {
				cuda.free_device(voidptr(m.ple_state.conv_state_dev))
			}
			m.ple_state.conv_state_dev = staged_cs
			m.ple_state.conv_state_slots = new_max_batch
		}
		if staged_sh != unsafe { nil } {
			if m.ple_state.d_slot_tok_hist != unsafe { nil } {
				cuda.free_device(voidptr(m.ple_state.d_slot_tok_hist))
			}
			m.ple_state.d_slot_tok_hist = staged_sh
		}
		if m.kv_bufs.page_fp16_slot != unsafe { nil } {
			rc_pf := cuda.memset_async(voidptr(m.kv_bufs.page_fp16_slot), 0xff, 4 * 1024 * 1024, m.streams.compute)
			if rc_pf != 0 {
				return error('reallocate_kv_gdn_arenas: page_fp16_slot memset_async rc=${rc_pf}')
			}
		}
		if kv_sz > 0 && m.kv_bufs.k_nvfp4 != unsafe { nil } {
			rc_kv := cuda.memset_async(m.kv_bufs.k_nvfp4, 0, kv_sz, m.streams.compute)
			if rc_kv != 0 {
				return error('reallocate_kv_gdn_arenas: kv_pool memset_async rc=${rc_kv}')
			}
		}
		if sk_sz > 0 && m.kv_bufs.sealkv_fp16 != unsafe { nil } {
			rc_sk := cuda.memset_async(m.kv_bufs.sealkv_fp16, 0, sk_sz, m.streams.compute)
			if rc_sk != 0 {
				return error('reallocate_kv_gdn_arenas: sealkv_fp16 memset_async rc=${rc_sk}')
			}
		}
		if has_gdn && gdn_sz > 0 && m.gdn_bufs.base_conv_state != unsafe { nil } {
			rc_gdn := cuda.memset_async(m.gdn_bufs.base_conv_state, 0, gdn_sz, m.streams.compute)
			if rc_gdn != 0 {
				return error('reallocate_kv_gdn_arenas: gdn_base memset_async rc=${rc_gdn}')
			}
		}
		if has_gdn && m.gdn_bufs.verify_ring_base != unsafe { nil } && m.gdn_bufs.verify_ring_bytes > 0 {
			rc_vr := cuda.memset_async(m.gdn_bufs.verify_ring_base, 0, m.gdn_bufs.verify_ring_bytes, m.streams.compute)
			if rc_vr != 0 {
				return error('reallocate_kv_gdn_arenas: verify_ring memset_async rc=${rc_vr}')
			}
		}
		if m.gdn_bufs.deltalog_base != unsafe { nil } {
			cuda.free_device(m.gdn_bufs.deltalog_base)
			m.gdn_bufs.deltalog_base = unsafe { nil }
			m.gdn_bufs.deltalog_bytes = 0
			m.gdn_bufs.deltalog_slots = 0
			m.gdn_bufs.deltalog_window = 0
			m.gdn_bufs.deltalog_k = unsafe { nil }
			m.gdn_bufs.deltalog_delta = unsafe { nil }
			m.gdn_bufs.deltalog_g = unsafe { nil }
			m.gdn_bufs.deltalog_conv_ring = unsafe { nil }
			m.gdn_bufs.d_log_len = unsafe { nil }
		}
		m.gdn_bufs.host_log_len = []int{len: new_max_batch, init: 0}
		m.gdn_bufs.deltalog_verify_active = false
		m.gdn_bufs.proj_keep_active = false
		if m.gdn_bufs.proj_keep_aux_pending {
			m.streams.join_aux()
			m.gdn_bufs.proj_keep_aux_pending = false
		}
		if m.gdn_bufs.proj_keep_base != unsafe { nil } && new_max_batch != prev_max_batch {
			cuda.free_device(m.gdn_bufs.proj_keep_base)
			m.gdn_bufs.proj_keep_base = unsafe { nil }
			m.gdn_bufs.proj_keep_bytes = 0
			m.gdn_bufs.proj_keep_cap_rows = 0
			m.gdn_bufs.proj_keep_qkv = unsafe { nil }
			m.gdn_bufs.proj_keep_a = unsafe { nil }
			m.gdn_bufs.proj_keep_b = unsafe { nil }
			m.gdn_bufs.proj_keep_conv_hist = unsafe { nil }
			m.gdn_bufs.proj_keep_qkv_stride = 0
			m.gdn_bufs.proj_keep_ab_stride = 0
			m.gdn_bufs.proj_keep_conv_stride = 0
		}
		if m.gdn_bufs.ssm_i8_base != unsafe { nil } {
			cuda.free_device(m.gdn_bufs.ssm_i8_base)
			m.gdn_bufs.ssm_i8_base = unsafe { nil }
			m.gdn_bufs.ssm_i8_bytes = 0
			m.gdn_bufs.ssm_i8_slots = 0
			m.gdn_bufs.base_ssm_i8 = unsafe { nil }
			m.gdn_bufs.base_ssm_scales = unsafe { nil }
			m.gdn_bufs.base_ssm_err_i4 = unsafe { nil }
			m.gdn_bufs.stage_ssm_i8 = unsafe { nil }
			m.gdn_bufs.stage_ssm_scales = unsafe { nil }
			m.gdn_bufs.stage_ssm_err_i4 = unsafe { nil }
		}
		m.gdn_bufs.slot_gdn_is_i8 = []bool{len: new_max_batch, init: false}
		m.gdn_bufs.slot_gdn_is_ef = []bool{len: new_max_batch, init: false}
		if m.gdn_bufs.ssm_fp8s_base != unsafe { nil } {
			m.graph_runner.invalidate_captured()
			cuda.free_device(m.gdn_bufs.ssm_fp8s_base)
			m.gdn_bufs.ssm_fp8s_base = unsafe { nil }
			m.gdn_bufs.ssm_fp8s_bytes = 0
			m.gdn_bufs.ssm_fp8s_slots = 0
			m.gdn_bufs.base_ssm_fp8s = unsafe { nil }
			m.gdn_bufs.base_ssm_fp8s_scales = unsafe { nil }
			m.gdn_bufs.stage_ssm_fp8s = unsafe { nil }
			m.gdn_bufs.stage_ssm_fp8s_scales = unsafe { nil }
		}
		m.gdn_bufs.slot_gdn_is_fp8s = []bool{len: new_max_batch, init: false}
		if m.kv_bufs.hydragen_scratch != unsafe { nil } {
			cuda.free_device(m.kv_bufs.hydragen_scratch)
			m.kv_bufs.hydragen_scratch = unsafe { nil }
			m.kv_bufs.hydragen_scratch_cap = 0
		}
		m.free_async_attn_state()
		if has_gdn && m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
			l2_max := u64(32) * 1024 * 1024
			l2_bytes := if m.gdn_bufs.base_ssm_bytes < l2_max {
				m.gdn_bufs.base_ssm_bytes
			} else {
				l2_max
			}
			rc_l2 := cuda.set_l2_persist_window(m.gdn_bufs.base_ssm_state, l2_bytes, f32(1.0), m.streams.compute)
			if rc_l2 != 0 {
				eprintln('[gdn] WARN: reallocate set_l2_persist_window rc=${rc_l2}')
			}
		}
	}
}

pub fn (mut m Qwen4ExpModel) init_device_arenas(dry_run bool) ! {
	// Capacity auto-expansion is a property of the allocated device arena. A dry-run
	// init allocates no GPU state, so it must not advertise the planned slot count to
	// downstream host-side structures (scheduler slot pools, draft-window rings), which
	// size per-slot state from cfg.max_batch_size.
	if !dry_run && m.arena.resolved_max_batch > 0
		&& (m.arena.resolved_max_batch > m.cfg.max_batch_size
		|| m.active_arch.family == .nemochonk) {
		m.cfg.max_batch_size = m.arena.resolved_max_batch
	}
	mut attached_warm := false
	if !dry_run && cuda.is_cuda_enabled() && m.cfg.weight_keeper_sock.len > 0 {
		if att := loader.try_attach_weight_keeper(m.cfg.weight_keeper_sock, m.manifest, m.cfg.embed_host) {
			m.device_arena = loader.allocate_device_arena_with_external_weights(m.arena, att.va, att.size, att.handle, false)!
			attached_warm = true
			gib_wk := f64(att.size) / (1024.0 * 1024.0 * 1024.0)
			println('[loader] attached warm VRAM weights via weight-keeper (${gib_wk:.2f} GiB, ${att.num_tensors} tensors, 0 disk I/O)')
		} else {
			eprintln('[loader] weight-keeper attach (${m.cfg.weight_keeper_sock}) skipped: ${err}; falling back to parallel NVMe load')
		}
	}
	if !attached_warm {
		m.device_arena = loader.allocate_device_arena(m.arena, dry_run)!
	}
	if m.active_arch.family == .nemochonk {
		if !dry_run && m.cfg.max_batch_size > 0 {
			if m.nc.max_slots == 0 {
				m.nc.max_slots = m.cfg.max_batch_size
			} else if m.nc.max_slots < m.cfg.max_batch_size {
				m.resize_nemochonk_slots(m.cfg.max_batch_size)!
			}
		}
		if !dry_run && cuda.is_cuda_enabled() {
			rc_sync := cuda.stream_synchronize(m.streams.compute)
			if rc_sync != 0 {
				return error('init_device_arenas(nemochonk): stream_synchronize rc=${rc_sync}')
			}
		}
		return
	}
	// Validate the loaded PLE table on the cold init path using the canonical
	// shard-row fetch + trellis dequantization helpers. The hot decode path keeps
	// its allocation-free dequant_shard_row_into loop.
	if mut ple_tbl := m.ple {
		if ple_tbl.metadata_loaded && ple_tbl.total_rows > 0 && ple_tbl.head_dim > 0
			&& ple_tbl.row_bytes > 0 {
			raw_row := ple_tbl.fetch_shard_row(0) or {
				return error('PLE table shard row 0 fetch failed during init: ${err}')
			}
			head_vals := ple_tbl.dequant_trellis_row_f32(raw_row, 0)
			if head_vals.len != ple_tbl.head_dim {
				return error('PLE table row 0 dequantized len ${head_vals.len} != head_dim ${ple_tbl.head_dim}')
			}
			for v in head_vals {
				if math.is_nan(v) || math.is_inf(v, 0) {
					return error('PLE table row 0 dequantized non-finite value')
				}
			}
		}
	}
	// Validate the registered vision tower geometry against the loaded vision
	// config so token-grid budget violations fail at load instead of mid-encode.
	if m.vision_enc != unsafe { nil } && m.vision_tower.family != .unknown {
		vc := m.vision_enc.vcfg
		if vc.patch_size > 0 && m.vision_tower.patch_size > 0
			&& vc.patch_size != m.vision_tower.patch_size {
			return error('vision patch_size mismatch: config=${vc.patch_size} registry=${m.vision_tower.patch_size}')
		}
		if vc.spatial_merge_size > 0 && m.vision_tower.spatial_merge > 0
			&& vc.spatial_merge_size != m.vision_tower.spatial_merge {
			return error('vision spatial_merge mismatch: config=${vc.spatial_merge_size} registry=${m.vision_tower.spatial_merge}')
		}
		img_dim := if m.vision_tower.default_image_size > 0 { m.vision_tower.default_image_size } else { 448 }
		_, vh, vw, vtotal := compute_vision_grid_tokens(&m.vision_tower, img_dim, img_dim, 1) or {
			return error('vision tower grid validation failed: ${err}')
		}
		if vh <= 0 || vw <= 0 || vtotal <= 0 {
			return error('vision tower grid tokens invalid: merged=${vh}x${vw} total=${vtotal}')
		}
	}
	if !dry_run {
		_ = m.ext_init_warmup()
		if cuda.is_cuda_enabled() && m.ple_state.cast_done_ev == unsafe { nil } {
			m.ple_state.cast_done_ev = cuda.event_create()
			m.ple_state.cast_done_armed = false
		}
		if cuda.is_cuda_enabled() {
			for si := 0; si < 2; si++ {
				if m.ple_state.ple_dma_slot_ev[si] == unsafe { nil } {
					m.ple_state.ple_dma_slot_ev[si] = cuda.event_create()
					m.ple_state.ple_dma_slot_in_flight[si] = false
				}
			}
			m.ple_state.ple_dma_next_slot = 0
		}
	}
	act_sz := m.act_region_size()
	lay := act_arena_layout(act_sz)
	vocab_sz := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
	// Resolve the prefill LM-head aliasing plan against the real activation scratch
	// bands: prefill logits_f16 lives in q_buf and prefill logits (f32) lives in
	// work_x. One logits row costs vocab*2 bytes in q_buf and vocab*4 bytes in
	// work_x, so the usable f16-logits alias capacity is
	// min(q_buf_len, work_x_len / 2). The plan uses the real per-pass prefill row
	// count (max_batch_size) so head_logits_bytes/vram_saved_bytes are exact and
	// aliased is only true when the complete prefill logits fit the scratch bands.
	prefill_rows := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	alias_scratch_bytes := prefill_head_alias_scratch_bytes(lay.q_buf_len, lay.work_x_len)
	m.prefill_head_alias_plan = plan_prefill_head_alias(m.cfg.prefill_head_alias, prefill_rows,
		vocab_sz, 2, alias_scratch_bytes, false)
	if act_base := m.device_arena.region_ptr('act_scratch_and_graph_desc') {
		if act_sz > 0 {
			m.vram_arena.begin_measure()
			_ = m.vram_arena.measure_aligned('act_scratch_and_graph_desc', act_sz, 256)!
			_ = m.vram_arena.finalize_measure()!
			m.vram_arena.begin_bind(act_base)!
			_ = m.vram_arena.bind_aligned('act_scratch_and_graph_desc', act_sz, 256)!
			m.vram_arena.assert_exact_fill()!
		}
		b := u64(act_base)
		// Contiguous non-overlapping layout inside act_scratch_and_graph_desc
		// (1024 MiB on <48 GiB cards, 2560 MiB on >=48 GiB cards).
		m.act.hidden = unsafe { voidptr(b + lay.hidden_off) }
		m.act.residual = unsafe { voidptr(b + lay.residual_off) }
		m.act.normed = unsafe { voidptr(b + lay.normed_off) }
		m.act.q_buf = unsafe { voidptr(b + lay.q_buf_off) }
		m.act.logits_f16 = unsafe { voidptr(b + lay.q_buf_off) }
		m.act.k_buf = unsafe { voidptr(b + lay.k_buf_off) }
		m.act.v_buf = unsafe { voidptr(b + lay.v_buf_off) }
		m.act.attn_out = unsafe { voidptr(b + lay.attn_out_off) }
		m.act.gate_buf = unsafe { voidptr(b + lay.gate_buf_off) }
		m.act.up_buf = unsafe { voidptr(b + lay.up_buf_off) }
		m.act.moe_out = unsafe { voidptr(b + lay.moe_out_off) }
		m.act.logits = unsafe { &f32(b + lay.work_x_off) }
		m.act.work_x = unsafe { voidptr(b + lay.work_x_off) }
		m.hc_slots.streams_f32 = unsafe { &f32(b + lay.streams_off) }
		m.act.moe_scratch = unsafe { voidptr(b + lay.moe_scratch_off) }
		m.act.shared_inter_buf = unsafe { voidptr(b + lay.shared_inter_off) }
		m.act.shared_out_buf = unsafe { voidptr(b + lay.shared_out_off) }
		m.act.router_logits = unsafe { voidptr(b + lay.router_off) }
		m.act.d_out_tokens = unsafe { &i32(b + lay.scalar_off) }
		m.act.d_token_ids = unsafe { &i32(b + lay.scalar_off + 2 * act_mib) }
		m.act.d_out_logprob = unsafe { &f32(b + lay.scalar_off + 4 * act_mib) }
		m.hc_slots.post_a = unsafe { voidptr(b + lay.hc_post_a_off) }
		m.hc_slots.post_b = unsafe { voidptr(b + lay.hc_post_b_off) }
		m.hc_slots.dots = unsafe { voidptr(b + lay.hc_dots_off) }
		m.hc_slots.post_a_f32 = unsafe { &f32(b + lay.hc_post_a_off) }
		m.hc_slots.post_b_f32 = unsafe { &f32(b + lay.hc_post_b_off) }
		m.hc_slots.dots_f32 = unsafe { &f32(b + lay.hc_dots_off) }
		m.hc_slots.proj_m = if m.manifest.cfg.hc_lowrank > 0 {
			m.manifest.cfg.hc_lowrank + m.manifest.cfg.hc_count
		} else {
			324
		}
		m.kv_bufs.d_positions = unsafe { &i32(b + lay.kv_meta_off) }
		m.kv_bufs.d_rope_positions = unsafe { &i32(b + lay.kv_meta_off + 2 * act_mib) }
		m.kv_bufs.d_seqlens = unsafe { &i32(b + lay.kv_meta_off + 4 * act_mib) }
		m.kv_bufs.d_block_table = unsafe { &i32(b + lay.kv_meta_off + 8 * act_mib) }
		m.kv_bufs.d_slots = unsafe { &i32(b + lay.kv_meta_off + 16 * act_mib) }
		m.kv_bufs.page_fp16_slot = unsafe { &i32(b + lay.kv_meta_off + 20 * act_mib) }
		m.kv_bufs.qsa_topk_indices = unsafe { &i32(b + lay.kv_meta_off + 24 * act_mib) }
		// Place d_seal_ids in a dedicated 1 MiB slice at the end of the 40 MiB
		// kv_meta band (+39 MiB, strictly before mtp_off at +40 MiB) so
		// d_block_table (+8..+16 MiB) can never overlap d_seal_ids or d_slots.
		m.kv_bufs.d_seal_ids = unsafe { &i32(b + lay.kv_meta_off + 39 * act_mib) }
		m.kv_bufs.qsa_cr = if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
		if m.manifest.cfg.indexer_budget > 0 {
			ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
			pages := (m.manifest.cfg.indexer_budget + ps - 1) / ps
			m.kv_bufs.qsa_topk = if pages > 16 { pages } else { 16 }
		}
		m.mtp_head.next_hidden = unsafe { voidptr(b + lay.mtp_off) }
		m.mtp_head.normed_streams_f16 = unsafe { voidptr(b + lay.mtp_off + 8 * act_mib) } // upper 4 MiB of next_hidden band
		m.mtp_head.logits_buf = unsafe { &f32(b + lay.mtp_off + 12 * act_mib) }
		m.mtp_head.draft_tok_buf = unsafe { &i32(b + lay.mtp_off + 30 * act_mib) }
		m.mtp_head.streams_f32 = unsafe { &f32(b + lay.mtp_off + 32 * act_mib) }
		m.mtp_head.tok_emb_buf = unsafe { voidptr(b + lay.mtp_off + 36 * act_mib) }
		m.mtp_head.ones_f32 = unsafe { &f32(b + lay.mtp_off + 40 * act_mib) }
		m.mtp_head.d_tok_buf = unsafe { &i32(b + lay.mtp_off + 42 * act_mib) }
		m.act.d_expert_ids = unsafe { &i32(b + lay.expert_meta_off) }
		m.act.d_expert_weights = unsafe { &f32(b + lay.expert_meta_off + 2 * act_mib) }
		m.act.d_shared_gate = unsafe { &f32(b + lay.expert_meta_off + 4 * act_mib) }
		// Gate-projection planes (16 MiB each for up to 64 v-heads x 131,072 rows)
		// followed by 4 MiB each for absolute-layer-indexed f32 GDN param bands.
		m.act.gdn_a_buf = unsafe { voidptr(b + lay.gdn_a_off) }
		m.act.gdn_b_buf = unsafe { voidptr(b + lay.gdn_b_off) }
		m.gdn_bufs.a_log_f32 = unsafe { voidptr(b + lay.gdn_alog_off) }
		m.gdn_bufs.dt_bias_f32 = unsafe { voidptr(b + lay.gdn_dtbias_off) }
		// Boot-time alignment assert: every pointer feeding dense/vector kernels
		// must be 16 B aligned by construction.
		align_mask := (u64(m.act.hidden) | u64(m.act.q_buf) | u64(m.act.attn_out) |
			u64(m.act.gate_buf) | u64(m.act.up_buf) | u64(m.act.work_x) |
			u64(m.hc_slots.streams_f32) | u64(m.act.moe_scratch) |
			u64(m.act.shared_inter_buf) | u64(m.act.shared_out_buf) |
			u64(m.act.gdn_a_buf) | u64(m.act.gdn_b_buf) |
			u64(m.gdn_bufs.a_log_f32) | u64(m.gdn_bufs.dt_bias_f32)) & u64(15)
		if align_mask != 0 {
			return error('boot alignment assert: activation carve not 16 B aligned (mask=${align_mask})')
		}
		eprintln('[align] gdn tail carve + f32 bands 16B-aligned: OK')
		// Tail-fit asserts: verify GDN gate planes, f32 param bands, and streams
		// plane stay non-overlapping and within lay.region_len.
		tail_rows_cap := u64(if m.cfg.max_seq_len > 0 && m.cfg.max_seq_len < 131072 {
			m.cfg.max_seq_len
		} else {
			131072
		})
		tail_slot := tail_rows_cap * 64 * 2
		if lay.shared_out_off + lay.shared_out_len > lay.router_off || lay.expert_meta_off + 6 * act_mib > lay.gdn_a_off {
			return error("boot capacity assert: 'act_scratch_and_graph_desc' metadata/shared bands extend into gdn_a_buf")
		}
		if lay.gdn_a_off + tail_slot > lay.gdn_b_off {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc.gdn_a_buf' extends into gdn_b_buf band (rows_cap=${tail_rows_cap} -> ${tail_slot} B > 16 MiB)")
		}
		if lay.gdn_b_off + tail_slot > lay.gdn_alog_off {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc.gdn_b_buf' extends into gdn f32 param bands (${tail_slot} B > 16 MiB)")
		}
		param_span := u64(if m.manifest.cfg.num_hidden_layers > 0 {
			m.manifest.cfg.num_hidden_layers
		} else {
			64
		}) * 256
		if lay.gdn_alog_off + param_span > lay.gdn_dtbias_off || lay.gdn_dtbias_off + param_span > lay.region_len {
			return error('boot capacity assert: gdn f32 param bands exceed their 4 MiB tail (layers=${m.manifest.cfg.num_hidden_layers})')
		}
		// Boot-time capacity asserts: illegal band/chunk combos fail loud here.
		if lay.streams_off + lay.streams_len + lay.moe_scratch_len > lay.region_len {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc' layout drift (streams+moe end ${lay.streams_off + lay.streams_len + lay.moe_scratch_len} B > ${lay.region_len} B)")
		}
		row_cap := m.streams_row_capacity()
		if row_cap > 0 && row_cap < m.cfg.page_size {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc' holds ${row_cap} rows < page_size ${m.cfg.page_size} (hidden=${m.manifest.cfg.hidden_size} hc=${m.manifest.cfg.hc_count})")
		}
	}
	if gdn_base := m.device_arena.region_ptr('gdn_base_and_stage') {
		// GDN ABI v2 (Phase-1 item 4): the four pointers below are PLANES of the
		// per-(layer, slot) state region, sized by the same ModelConfig helpers
		// the loader used (loader/gpu_loader.v). Kernel derives (layer_idx, slot)
		// addresses internally; formerly one aliased pointer quad shared every
		// GDN layer's conv+ssm state (registry row 1.2 root cause).
		n_gdn := u64(m.manifest.cfg.gdn_layer_count())
		cs, ss := m.gdn_strides()
		slots := u64(m.cfg.max_batch_size)
		conv_plane := n_gdn * slots * cs
		ssm_plane := n_gdn * slots * ss
		plane := conv_plane + ssm_plane
		mut gdn_region_sz := u64(0)
		for r in m.arena.regions {
			if r.name == 'gdn_base_and_stage' {
				gdn_region_sz = r.size
				break
			}
		}
		if gdn_region_sz > 0 && 2 * plane > gdn_region_sz {
			return error("boot capacity assert: named region 'gdn_base_and_stage' size ${gdn_region_sz} < 2 * plane ${2 * plane} (slots=${slots}, n_gdn=${n_gdn}, cs=${cs}, ss=${ss})")
		}
		m.gdn_bufs.base_conv_state = gdn_base
		m.gdn_bufs.base_ssm_state = unsafe { voidptr(u64(gdn_base) + conv_plane) }
		m.gdn_bufs.base_ssm_bytes = ssm_plane
		m.gdn_bufs.stage_conv_state = unsafe { voidptr(u64(gdn_base) + plane) }
		m.gdn_bufs.stage_ssm_state = unsafe { voidptr(u64(gdn_base) + plane + conv_plane) }
	}
	if kv_base := m.device_arena.region_ptr('kv_pool_nvfp4') {
		mut kv_sz := u64(0)
		for r in m.arena.regions {
			if r.name == 'kv_pool_nvfp4' {
				kv_sz = r.size
				break
			}
		}
		k_part := ((kv_sz * 38) / 100) & ~u64(255)
		ks_part := ((kv_sz * 6) / 100) & ~u64(255)
		km_part := ((kv_sz * 6) / 100) & ~u64(255)
		v_part := ((kv_sz * 38) / 100) & ~u64(255)
		vs_part := ((kv_sz * 6) / 100) & ~u64(255)
		kb := u64(kv_base)
		m.kv_bufs.k_nvfp4 = kv_base
		m.kv_bufs.k_scales_e4m3 = unsafe { voidptr(kb + k_part) }
		m.kv_bufs.k_mean_fp16 = unsafe { voidptr(kb + k_part + ks_part) }
		m.kv_bufs.v_nvfp4 = unsafe { voidptr(kb + k_part + ks_part + km_part) }
		m.kv_bufs.v_scales_e4m3 = unsafe { voidptr(kb + k_part + ks_part + km_part + v_part) }
		m.kv_bufs.qsa_k_pooled = unsafe { voidptr(kb + k_part + ks_part + km_part + v_part + vs_part) }
		n_kv_layers := m.manifest.cfg.kv_layer_count()
		m.kv_bufs.kv_num_layers = n_kv_layers
		m.kv_bufs.layer_k_stride = (k_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_ks_stride = (ks_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_km_stride = (km_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_v_stride = (v_part / u64(n_kv_layers)) & ~u64(255)
		m.kv_bufs.layer_vs_stride = (vs_part / u64(n_kv_layers)) & ~u64(255)
		qsa_part := (kv_sz - (k_part + ks_part + km_part + v_part + vs_part)) & ~u64(255)
		m.kv_bufs.layer_qsa_stride = (qsa_part / u64(n_kv_layers)) & ~u64(255)
	}
	if sk_base := m.device_arena.region_ptr('sealkv_fp16_sink_tail') {
		m.kv_bufs.sealkv_fp16 = sk_base
		// Per-layer FP16 open tails (Phase-1 item 1): the region was formerly treated
		// as one buffer shared by every layer, aliasing each layer's tail onto the
		// same slots. Slot numbering stays global (page_fp16_slot maps phys -> slot);
		// consumers index base + kv_idx * layer_sk_stride, mirroring the NVFP4 planes.
		mut sk_sz := u64(0)
		for r in m.arena.regions {
			if r.name == 'sealkv_fp16_sink_tail' {
				sk_sz = r.size
				break
			}
		}
		n_kv := m.manifest.cfg.kv_layer_count()
		if sk_sz > 0 && n_kv > 0 {
			m.kv_bufs.layer_sk_stride = (sk_sz / u64(n_kv)) & ~u64(255)
		}
	}
	if !dry_run && cuda.is_cuda_enabled() {
		if m.act.hidden != unsafe { nil } {
			cuda.memset_async(m.act.hidden, 0, lay.region_len, m.streams.compute)
			// Synchronize before DMA-initializing sub-bands inside the activation arena
			// (e.g. mtp_head.ones_f32) so the async memset on compute cannot race and
			// overwrite them back to zero.
			cuda.stream_synchronize(m.streams.compute)
		}
		if m.mtp_head.ones_f32 != unsafe { nil } {
			// Fill 262,144 floats (1 MiB, fits within the 2 MiB [40..42 MiB] mtp_off slot)
			// so prefill_mtp_kv works up to 65,536 tokens x 4 streams without reading zeros.
			ones := []f32{len: 262144, init: f32(1.0)}
			m.streams.dma_h2d_sync(voidptr(m.mtp_head.ones_f32), ones.data, u64(ones.len) * 4)
		}
		if m.kv_bufs.page_fp16_slot != unsafe { nil } {
			cuda.memset_async(voidptr(m.kv_bufs.page_fp16_slot), 0xff, 4 * 1024 * 1024, m.streams.compute)
			// Host mirror starts in the same state as the memset-1 table: nothing assigned.
			m.kv_bufs.fp16_ring = []i32{len: m.cfg.max_batch_size * 3, init: i32(-1)}
			slab_n := if m.cfg.max_batch_size * 4 > 64 { m.cfg.max_batch_size * 4 } else { 64 }
			m.kv_bufs.fp16_slab = []i32{len: slab_n, init: i32(-1)}
			m.kv_bufs.fp16_slab_pos = 0
		}
		if m.kv_bufs.sealkv_fp16 != unsafe { nil } {
			for r in m.arena.regions {
				if r.name == 'sealkv_fp16_sink_tail' && r.size > 0 {
					cuda.memset_async(m.kv_bufs.sealkv_fp16, 0, r.size, m.streams.compute)
				}
				if r.name == 'kv_pool_nvfp4' && r.size > 0 && m.kv_bufs.k_nvfp4 != unsafe { nil } {
					cuda.memset_async(m.kv_bufs.k_nvfp4, 0, r.size, m.streams.compute)
				}
			}
		}
		if m.gdn_bufs.base_conv_state != unsafe { nil } {
			for r in m.arena.regions {
				if r.name == 'gdn_base_and_stage' && r.size > 0 {
					cuda.memset_async(m.gdn_bufs.base_conv_state, 0, r.size, m.streams.compute)
				}
			}
			if m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
				l2_max := u64(32) * 1024 * 1024
				l2_bytes := if m.gdn_bufs.base_ssm_bytes < l2_max {
					m.gdn_bufs.base_ssm_bytes
				} else {
					l2_max
				}
				rc_l2 := cuda.set_l2_persist_window(m.gdn_bufs.base_ssm_state, l2_bytes, f32(1.0), m.streams.compute)
				if rc_l2 != 0 {
					eprintln('[gdn] WARN: init set_l2_persist_window rc=${rc_l2}')
				}
			}
		}
		// Pre-allocate PLE verify and MoE workspaces so CUDA graph capture up to 256 rows never allocates.
		boot_hidden := if m.manifest.cfg.hidden_size > 0 {
			m.manifest.cfg.hidden_size
		} else {
			2048
		}
		boot_hc := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
		boot_topk := if m.manifest.cfg.num_experts_per_tok > 0 {
			m.manifest.cfg.num_experts_per_tok
		} else {
			10
		}
		boot_prealloc_rows := i32(512)
		rc_ple := cuda.ple_prealloc_verify(i32(1024), i32(boot_hc * boot_hidden), m.streams.compute)
		if rc_ple != 0 {
			return error('init_device_arenas: ple_prealloc_verify rc=${rc_ple}')
		}
		if m.manifest.cfg.num_experts > 0 {
			rc_moe := cuda.moe_prealloc_workspace(boot_prealloc_rows, i32(boot_hidden), i32(boot_topk + 1), m.streams.compute)
			if rc_moe != 0 {
				return error('init_device_arenas: moe_prealloc_workspace rc=${rc_moe}')
			}
		}
		// Pre-allocate LoopCD reference hidden buffer so CUDA Graph capture never hits lazy cudaMalloc.
		if (m.cfg.loopcd_omega > 0.0 || m.cfg.loop_recur_gate > 0.0 || m.cfg.loop_cd_enabled) && m.cfg.loop_passes > 1 {
			is_dense_boot := m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
				'qwen3',
				'qwen2',
				'llama',
			]
			lcd_rows := if m.cfg.max_batch_size > 16 { m.cfg.max_batch_size } else { 16 }
			lcd_ref_bytes := if !is_dense_boot {
				u64(lcd_rows) * u64(boot_hc) * u64(boot_hidden) * 4
			} else {
				u64(lcd_rows) * u64(boot_hidden) * 2
			}
			lcd_bytes := ((lcd_ref_bytes + 3) & ~u64(3)) + 4
			if m.loopcd_ref_hidden == unsafe { nil } || m.loopcd_ref_cap < lcd_bytes {
				if m.loopcd_ref_hidden != unsafe { nil } {
					cuda.stream_synchronize(m.streams.compute)
					m.graph_runner.invalidate_captured()
					cuda.free_device(m.loopcd_ref_hidden)
					m.loopcd_ref_hidden = unsafe { nil }
					m.loopcd_ref_cap = 0
				}
				if lptr := cuda.malloc_device(lcd_bytes) {
					m.loopcd_ref_hidden = lptr
					m.loopcd_ref_cap = lcd_bytes
				}
			}
		}
		// Plan VRAM-resident vs host-staged PLE gather from live GPU free/total VRAM.
		free_b_ple, total_b_ple := cuda.mem_info_bytes() or { u64(0), u64(0) }
		gpu_vram_gib := int(total_b_ple / (u64(1024) * 1024 * 1024))
		ple_tbl_bytes := if ple := m.ple {
			if ple.total_rows > 0 && ple.head_dim > 0 {
				u64(ple.total_rows) * u64(ple.head_dim) * 2
			} else if ple.num_heads > 0 && ple.head_dim > 0 && m.manifest.cfg.vocab_size > 0 {
				u64(m.manifest.cfg.vocab_size) * u64(ple.num_heads * ple.head_dim) * 2
			} else {
				ple.mmap_len
			}
		} else {
			u64(0)
		}
		m.ple_gather_cfg = plan_ple_gather(gpu_vram_gib, ple_tbl_bytes, free_b_ple)
		cuda.set_prefill_nvfp4_enabled(if m.cfg.prefill_nvfp4_enabled { 1 } else { 0 })
		cuda.set_moe_ballot_verify_enabled(if m.cfg.moe_ballot_verify_enabled { 1 } else { 0 })
		cuda.set_nvfp4_4over6_enabled(if m.cfg.nvfp4_4over6_enabled { 1 } else { 0 })
		cuda.set_moe_lda_enabled(if m.cfg.moe_lda_enabled { 1 } else { 0 })
		cuda.set_pdl_enabled(if m.cfg.pdl_enabled { 1 } else { 0 })
		cuda.set_sealkv_max_splits(config.effective_sealkv_max_splits(m.cfg))
		// Pre-allocate flat KV buffers on >=48 GiB cards to avoid cold-prefill cudaFree/cudaMalloc stalls.
		if lay.region_len >= act_region_large_len && m.kv_bufs.flat_kv_cap == 0 {
			kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
				m.manifest.cfg.num_key_value_heads
			} else {
				4
			}
			hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
			flat_bytes := u64(16384) * u64(kv_h) * u64(hd) * 2
			if flat_bytes > 0 {
				if kb := cuda.malloc_device(flat_bytes) {
					if vb := cuda.malloc_device(flat_bytes) {
						m.kv_bufs.flat_kv_k_buf = kb
						m.kv_bufs.flat_kv_v_buf = vb
						m.kv_bufs.flat_kv_cap = flat_bytes
					} else {
						cuda.free_device(kb)
					}
				}
			}
		}
		// Pre-size PLE device and double-buffered pinned host buffers for decode stability.
		if ple := m.ple {
			if ple.metadata_loaded {
				ple_dim := ple.num_heads * ple.head_dim
				if ple_dim > 0 {
					pre_rows := if m.cfg.max_batch_size > 256 { m.cfg.max_batch_size } else { 256 }
					ple_bytes := u64(pre_rows) * u64(ple_dim) * 2
					if m.ple_state.emb_f16_dev == unsafe { nil } || m.ple_state.emb_f16_cap < ple_bytes {
						if m.ple_state.emb_f16_dev != unsafe { nil } {
							cuda.stream_synchronize(m.streams.compute)
							m.graph_runner.invalidate_captured()
							cuda.free_device(m.ple_state.emb_f16_dev)
							m.ple_state.emb_f16_dev = unsafe { nil }
							m.ple_state.emb_f16_cap = 0
						}
						if eb := cuda.malloc_device(ple_bytes) {
							m.ple_state.emb_f16_dev = eb
							m.ple_state.emb_f16_cap = ple_bytes
						}
					}
					if ple.raw_bf16 && (m.ple_state.emb_bf16_dev == unsafe { nil } || m.ple_state.emb_bf16_cap < ple_bytes) {
						if m.ple_state.emb_bf16_dev != unsafe { nil } {
							cuda.stream_synchronize(m.streams.compute)
							m.graph_runner.invalidate_captured()
							cuda.free_device(m.ple_state.emb_bf16_dev)
							m.ple_state.emb_bf16_dev = unsafe { nil }
							m.ple_state.emb_bf16_cap = 0
						}
						if ebb := cuda.malloc_device(ple_bytes) {
							m.ple_state.emb_bf16_dev = ebb
							m.ple_state.emb_bf16_cap = ple_bytes
						}
					}
					ple_host_bytes := ple_bytes * 2
					if m.ple_state.ple_host_pinned == unsafe { nil } || m.ple_state.ple_host_cap < ple_host_bytes {
						if m.ple_state.ple_host_pinned != unsafe { nil } {
							cuda.free_host_pinned(m.ple_state.ple_host_pinned)
							m.ple_state.ple_host_pinned = unsafe { nil }
							m.ple_state.ple_host_cap = 0
						}
						if hp := cuda.malloc_host_pinned(ple_host_bytes) {
							m.ple_state.ple_host_pinned = hp
							m.ple_state.ple_host_cap = ple_host_bytes
						}
					}
					if m.cfg.ple_gpu_resident && m.ple_gather_cfg.device_resident && ple.raw_bf16
						&& ple.mmap_ptr != unsafe { nil } && ple.shards.len > 0 && ple.total_rows > 0
						&& ple.rows_per_shard > 0 && ple.head_dim > 0 && ple.row_bytes == ple.head_dim * 2
						&& ple.head_offsets.len >= ple.num_heads && ple.head_vocab_sizes.len >= ple.num_heads
						&& ple.layer_multipliers.len >= ple.ngram_size && ple.ngram_size >= 2
						&& !m.ple_state.gpu_table_ready {
						tbl_bytes := u64(ple.total_rows) * u64(ple.head_dim) * 2
						ho_bytes := u64(ple.head_offsets.len) * 8
						hv_bytes := u64(ple.head_vocab_sizes.len) * 8
						lm_bytes := u64(ple.layer_multipliers.len) * 8
						max_slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
						ctx := ple.ngram_size - 1
						hist_elems := max_slots * ctx
						hist_bytes := u64(hist_elems) * 4
						if tb := cuda.malloc_device(tbl_bytes) {
							if ho := cuda.malloc_device(ho_bytes) {
								if hv := cuda.malloc_device(hv_bytes) {
									if lm := cuda.malloc_device(lm_bytes) {
										if sh_buf := cuda.malloc_device(hist_bytes) {
											mut upload_ok := true
											row_b := u64(ple.row_bytes)
											for s_idx, sh in ple.shards {
												if sh.num_rows <= 0 {
													continue
												}
												src_off := ple.data_offset + sh.offset
												sh_bytes := u64(sh.num_rows) * row_b
												dst_row := u64(s_idx) * u64(ple.rows_per_shard)
												dst_off := dst_row * row_b
												if src_off + sh_bytes > ple.mmap_len || dst_off + sh_bytes > tbl_bytes {
													upload_ok = false
													break
												}
												src_ptr := unsafe { voidptr(u64(ple.mmap_ptr) + src_off) }
												dst_ptr := unsafe { voidptr(u64(tb) + dst_off) }
												if cuda.memcpy_sync(dst_ptr, src_ptr, sh_bytes, cuda.cuda_memcpy_host_to_device) != 0 {
													upload_ok = false
													break
												}
											}
											if upload_ok {
												mut init_hist := []i32{len: hist_elems, init: i32(ple.eos_token_id)}
												ok_ho := cuda.memcpy_sync(ho, ple.head_offsets.data, ho_bytes, cuda.cuda_memcpy_host_to_device)
												ok_hv := cuda.memcpy_sync(hv, ple.head_vocab_sizes.data, hv_bytes, cuda.cuda_memcpy_host_to_device)
												ok_lm := cuda.memcpy_sync(lm, ple.layer_multipliers.data, lm_bytes, cuda.cuda_memcpy_host_to_device)
												ok_hi := cuda.memcpy_sync(sh_buf, init_hist.data, hist_bytes, cuda.cuda_memcpy_host_to_device)
												if ok_ho == 0 && ok_hv == 0 && ok_lm == 0 && ok_hi == 0 {
													m.ple_state.table_bf16_dev = tb
													m.ple_state.d_head_offsets = unsafe { &i64(ho) }
													m.ple_state.d_head_vocab_sizes = unsafe { &i64(hv) }
													m.ple_state.d_layer_multipliers = unsafe { &i64(lm) }
													m.ple_state.d_slot_tok_hist = unsafe { &i32(sh_buf) }
													m.ple_state.gpu_table_ready = true
												} else {
													upload_ok = false
												}
											}
											if !upload_ok {
												cuda.free_device(sh_buf)
												cuda.free_device(lm)
												cuda.free_device(hv)
												cuda.free_device(ho)
												cuda.free_device(tb)
											}
										} else {
											cuda.free_device(lm)
											cuda.free_device(hv)
											cuda.free_device(ho)
											cuda.free_device(tb)
										}
									} else {
										cuda.free_device(hv)
										cuda.free_device(ho)
										cuda.free_device(tb)
									}
								} else {
									cuda.free_device(ho)
									cuda.free_device(tb)
								}
							} else {
								cuda.free_device(tb)
							}
						}
					}
					free_gib_ple := f64(free_b_ple) / (1024.0 * 1024.0 * 1024.0)
					ple_tbl_gib := f64(ple_tbl_bytes) / (1024.0 * 1024.0 * 1024.0)
					if m.ple_state.gpu_table_ready {
						mib_ple := f64(u64(ple.total_rows) * u64(ple.head_dim) * 2) / (1024.0 * 1024.0)
						println('[ple] gpu_resident=true (rows=${ple.total_rows}, head_dim=${ple.head_dim}, ${mib_ple:.1f} MiB, gpu_vram_gib=${gpu_vram_gib}, free_gib=${free_gib_ple:.2f}, ple_tbl_gib=${ple_tbl_gib:.2f}, warm_attach=${attached_warm})')
					} else {
						ple_reason := if !m.cfg.ple_gpu_resident {
							'cfg.ple_gpu_resident=false'
						} else if !m.ple_gather_cfg.device_resident {
							'ple_gather_cfg.device_resident=false'
						} else if !ple.raw_bf16 {
							'not_raw_bf16'
						} else if ple.mmap_ptr == unsafe { nil } {
							'mmap_nil'
						} else if ple.shards.len == 0 || ple.total_rows <= 0 || ple.rows_per_shard <= 0 || ple.head_dim <= 0 || ple.row_bytes != ple.head_dim * 2 {
							'invalid_layout'
						} else {
							'alloc_or_upload_failed'
						}
						println('[ple] gpu_resident=false (reason=${ple_reason}, gpu_vram_gib=${gpu_vram_gib}, free_gib=${free_gib_ple:.2f}, ple_tbl_gib=${ple_tbl_gib:.2f}, warm_attach=${attached_warm})')
					}
				}
			}
		}
		cuda.stream_synchronize(m.streams.compute)
	}
}
