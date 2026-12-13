module model

import config
import cuda
import loader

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
pub fn (m &Qwen4ExpModel) apply_l2_persist_mode(pin_ssm bool) {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	if pin_ssm {
		if m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
			l2_max := u64(32) * 1024 * 1024
			l2_bytes := if m.gdn_bufs.base_ssm_bytes < l2_max {
				m.gdn_bufs.base_ssm_bytes
			} else {
				l2_max
			}
			_ = cuda.set_l2_persist_window(m.gdn_bufs.base_ssm_state, l2_bytes, f32(1.0),
				m.streams.compute)
		}
	} else {
		_ = cuda.reset_l2_persist_window(m.streams.compute)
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
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 1 }
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	kv_bpt := kv_bytes_per_token_for(n_attn, kv_h, hd)
	planned := loader.plan_model_arenas_with_opts(m.manifest, 1, m.cfg.max_seq_len, kv_bpt, card_gib,
		total_kv_tokens, vram_reserve_gib, m.cfg.gdn_state_f16, m.cfg.hc_int8) or { return m.cfg.max_batch_size }
	return if planned.resolved_max_batch > 0 { planned.resolved_max_batch } else { m.cfg.max_batch_size }
}

pub fn (mut m Qwen4ExpModel) reallocate_kv_gdn_arenas(new_max_batch int, new_max_seq int, new_total_kv_tokens i64) ! {
	if new_max_batch <= 0 || new_max_seq <= 0 {
		return error('reallocate_kv_gdn_arenas: invalid capacity max_batch=${new_max_batch} max_seq=${new_max_seq}')
	}
	cuda.stream_synchronize(m.streams.compute)
	m.graph_runner.destroy()
	if m.mtp_head.step_graph != unsafe { nil } || m.mtp_head.step_exec != unsafe { nil } {
		cuda.graph_destroy_pair(m.mtp_head.step_graph, m.mtp_head.step_exec)
		m.mtp_head.step_graph = unsafe { nil }
		m.mtp_head.step_exec = unsafe { nil }
		m.mtp_head.step_graph_captured = false
	}

	mut n_attn := if m.qsa_layers.len > 0 { m.qsa_layers.len } else { 1 }
	if m.manifest.cfg.has_mtp || m.manifest.cfg.mtp_num_hidden_layers > 0 {
		n_attn += if m.manifest.cfg.mtp_num_hidden_layers > 0 {
			m.manifest.cfg.mtp_num_hidden_layers
		} else {
			1
		}
	}
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 1 }
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	kv_bpt := kv_bytes_per_token_for(n_attn, kv_h, hd)
	kv_toks := if new_total_kv_tokens > 0 { u64(new_total_kv_tokens) } else { u64(new_max_batch) * u64(new_max_seq) }
	kv_sz := kv_toks * kv_bpt

	n_kv_layers := m.manifest.cfg.kv_layer_count()
	sk_sz := u64(new_max_batch) * 2 * 256 * u64(kv_h) * u64(hd) * 4 * u64(n_kv_layers)

	has_gdn := m.manifest.cfg.linear_num_value_heads > 0 || m.manifest.cfg.model_type !in ['qwen3', 'qwen2', 'llama']
	mut gdn_sz := u64(0)
	if has_gdn {
		n_gdn := u64(m.manifest.cfg.gdn_layer_count())
		cs, ss := m.gdn_strides()
		gdn_sz = n_gdn * u64(new_max_batch) * (cs + ss) * 2
	}

	m.device_arena.reallocate_dynamic(kv_sz, sk_sz, gdn_sz)!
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
	m.kv_bufs.fp16_ring = []i32{len: new_max_batch * 2, init: i32(-1)}
	slab_n := if new_max_batch * 4 > 64 { new_max_batch * 4 } else { 64 }
	m.kv_bufs.fp16_slab = []i32{len: slab_n, init: i32(-1)}
	m.kv_bufs.fp16_slab_pos = 0
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if m.ple_state.conv_state_dev != unsafe { nil } && new_max_batch > m.ple_state.conv_state_slots {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 { m.manifest.cfg.ple_conv_kernel_size } else { 4 }
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 4096 }
			if win > 0 {
				cs_bytes := u64(new_max_batch) * u64(win) * u64(hc_mult * hidden_dim) * 4
				new_cs := unsafe { &f32(cuda.malloc_device(cs_bytes)!) }
				cuda.free_device(voidptr(m.ple_state.conv_state_dev))
				m.ple_state.conv_state_dev = new_cs
				m.ple_state.conv_state_slots = new_max_batch
				cuda.memset_async(voidptr(m.ple_state.conv_state_dev), 0, cs_bytes, m.streams.compute)
			}
		}
		if m.kv_bufs.page_fp16_slot != unsafe { nil } {
			cuda.memset_async(voidptr(m.kv_bufs.page_fp16_slot), 0xff, 4 * 1024 * 1024, m.streams.compute)
		}
		if kv_sz > 0 && m.kv_bufs.k_nvfp4 != unsafe { nil } {
			cuda.memset_async(m.kv_bufs.k_nvfp4, 0, kv_sz, m.streams.compute)
		}
		if sk_sz > 0 && m.kv_bufs.sealkv_fp16 != unsafe { nil } {
			cuda.memset_async(m.kv_bufs.sealkv_fp16, 0, sk_sz, m.streams.compute)
		}
		if has_gdn && gdn_sz > 0 && m.gdn_bufs.base_conv_state != unsafe { nil } {
			cuda.memset_async(m.gdn_bufs.base_conv_state, 0, gdn_sz, m.streams.compute)
		}
		if has_gdn && m.gdn_bufs.verify_ring_base != unsafe { nil } && m.gdn_bufs.verify_ring_bytes > 0 {
			cuda.memset_async(m.gdn_bufs.verify_ring_base, 0, m.gdn_bufs.verify_ring_bytes, m.streams.compute)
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
			l2_bytes := if m.gdn_bufs.base_ssm_bytes < l2_max { m.gdn_bufs.base_ssm_bytes } else { l2_max }
			_ = cuda.set_l2_persist_window(m.gdn_bufs.base_ssm_state, l2_bytes, f32(1.0), m.streams.compute)
		}
	}
}

pub fn (mut m Qwen4ExpModel) init_device_arenas(dry_run bool) ! {
	if m.arena.resolved_max_batch > m.cfg.max_batch_size {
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
	if !dry_run {
		_ = m.ext_init_warmup()
	}
	act_sz := m.act_region_size()
	lay := act_arena_layout(act_sz)
	vocab_sz := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
	_ = plan_prefill_head_alias(m.cfg.prefill_head_alias, 1, vocab_sz, 2, act_sz, false)
	if act_base := m.device_arena.region_ptr('act_scratch_and_graph_desc') {
		if act_sz > 0 {
			m.vram_arena.begin_measure()
			_ = m.vram_arena.measure_aligned('act_scratch_and_graph_desc', act_sz, 256) or { u64(0) }
			_ = m.vram_arena.finalize_measure() or { u64(0) }
			m.vram_arena.begin_bind(act_base) or {}
			_ = m.vram_arena.bind_aligned('act_scratch_and_graph_desc', act_sz, 256) or { act_base }
			m.vram_arena.assert_exact_fill() or {}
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
		// seal-page id staging carved from the tail of the 8 MiB d_block_table
		// reservation (max_blocks 4096 ints = 16 KiB live; 64 KiB offset clears
		// every legitimate table with 48 KiB slack).
		m.kv_bufs.d_seal_ids = unsafe { &i32(b + lay.kv_meta_off + 8 * act_mib + 64 * 1024) }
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
			m.kv_bufs.fp16_ring = []i32{len: m.cfg.max_batch_size * 2, init: i32(-1)}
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
				l2_bytes := if m.gdn_bufs.base_ssm_bytes < l2_max { m.gdn_bufs.base_ssm_bytes } else { l2_max }
				_ = cuda.set_l2_persist_window(m.gdn_bufs.base_ssm_state, l2_bytes, f32(1.0), m.streams.compute)
			}
		}
		// Pre-allocate PLE verify and MoE workspaces so CUDA graph capture up to 256 rows never allocates.
		boot_hidden := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
		boot_hc := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
		boot_topk := if m.manifest.cfg.num_experts_per_tok > 0 { m.manifest.cfg.num_experts_per_tok } else { 10 }
		boot_prealloc_rows := i32(512)
		_ = cuda.ple_prealloc_verify(boot_prealloc_rows, i32(boot_hc * boot_hidden), m.streams.compute)
		if m.manifest.cfg.num_experts > 0 {
			_ = cuda.moe_prealloc_workspace(boot_prealloc_rows, i32(boot_hidden), i32(boot_topk + 1), m.streams.compute)
		}
		// Pre-allocate LoopCD reference hidden buffer so CUDA Graph capture never hits lazy cudaMalloc.
		if m.cfg.loopcd_omega > 0.0 && m.cfg.loop_passes > 1 {
			lcd_rows := if m.cfg.max_batch_size > 16 { m.cfg.max_batch_size } else { 16 }
			lcd_bytes := u64(lcd_rows) * u64(boot_hidden) * 2
			if m.loopcd_ref_hidden == unsafe { nil } || m.loopcd_ref_cap < lcd_bytes {
				if m.loopcd_ref_hidden != unsafe { nil } {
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
			if ple.mmap_len > 0 { ple.mmap_len } else { u64(m.manifest.cfg.vocab_size) * u64(ple.num_heads * ple.head_dim) * 2 }
		} else {
			u64(0)
		}
		m.ple_gather_cfg = plan_ple_gather(gpu_vram_gib, ple_tbl_bytes, free_b_ple)
		cuda.set_prefill_nvfp4_enabled(if m.cfg.prefill_nvfp4_enabled { 1 } else { 0 })
		cuda.set_moe_ballot_verify_enabled(if m.cfg.moe_ballot_verify_enabled { 1 } else { 0 })
		cuda.set_nvfp4_4over6_enabled(if m.cfg.nvfp4_4over6_enabled { 1 } else { 0 })
		cuda.set_moe_lda_enabled(if m.cfg.moe_lda_enabled { 1 } else { 0 })
		cuda.set_sealkv_max_splits(config.effective_sealkv_max_splits(m.cfg))
		// Pre-allocate flat KV buffers on >=48 GiB cards to avoid cold-prefill cudaFree/cudaMalloc stalls.
		if lay.region_len >= act_region_large_len && m.kv_bufs.flat_kv_cap == 0 {
			kv_h := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 4 }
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
				}
			}
		}
		cuda.stream_synchronize(m.streams.compute)
	}
}

// Sacred runtime VRAM floor (1.5 GiB) that optional post-arena accelerator
// caches must leave free for CUDA context, cuBLASLt, MoE/PLE scratch, graphs,
// flat FA2 KV buffers (up to 131k tokens), and Vision temporary buffers.
fn (m &Qwen4ExpModel) optional_vram_floor_bytes() u64 {
	return u64(1536) * 1024 * 1024
}

// Allocate mandatory runtime device memory; on OOM, reclaim optional caches
// (flat KV, PHOTON coarse buffers, captured CUDA graphs, deltalog) and retry.
fn (mut m Qwen4ExpModel) malloc_device_reclaim(bytes u64) !voidptr {
	if ptr := cuda.malloc_device(bytes) {
		return ptr
	}
	cuda.stream_synchronize(m.streams.compute)
	m.graph_runner.invalidate_captured()
	if m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_k_buf)
		m.kv_bufs.flat_kv_k_buf = unsafe { nil }
	}
	if m.kv_bufs.flat_kv_v_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_v_buf)
		m.kv_bufs.flat_kv_v_buf = unsafe { nil }
	}
	m.kv_bufs.flat_kv_cap = 0
	if m.kv_bufs.photon_k_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_k_coarse)
		m.kv_bufs.photon_k_coarse = unsafe { nil }
	}
	if m.kv_bufs.photon_v_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_v_coarse)
		m.kv_bufs.photon_v_coarse = unsafe { nil }
	}
	m.kv_bufs.photon_coarse_cap = 0
	m.kv_bufs.photon_coarse_stride = 0
	if m.gdn_bufs.deltalog_base != unsafe { nil } {
		for s := 0; s < m.gdn_bufs.host_log_len.len; s++ {
			if m.gdn_bufs.host_log_len[s] > 0 {
				m.flush_gdn_deltalog(s) or {}
			}
		}
		cuda.stream_synchronize(m.streams.compute)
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
		m.gdn_bufs.deltalog_verify_active = false
	}
	if m.gdn_bufs.proj_keep_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		if m.streams.aux != unsafe { nil } {
			cuda.stream_synchronize(m.streams.aux)
		}
		m.graph_runner.invalidate_captured()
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
		m.gdn_bufs.proj_keep_active = false
		m.gdn_bufs.proj_keep_aux_pending = false
	}
	return cuda.malloc_device(bytes)!
}

fn (mut m Qwen4ExpModel) ensure_verify_ring() {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.verify_ring_base != unsafe { nil } {
		return
	}
	if m.gdn_bufs.base_conv_state == unsafe { nil } {
		return
	}
	n_gdn_v := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn_v == 0 {
		return
	}
	cs_v, ss_v := m.gdn_strides()
	conv_ring_sz := u64(gdn_max_verify_steps) * n_gdn_v * cs_v
	ssm_ring_sz := u64(gdn_max_verify_steps) * n_gdn_v * ss_v
	total_ring_sz := align_up_256(conv_ring_sz) + align_up_256(ssm_ring_sz)
	if total_ring_sz > 0 {
		free_b, _ := cuda.mem_info_bytes() or { return }
		if free_b <= total_ring_sz + u64(1024) * 1024 * 1024 {
			return
		}
		if vbase := cuda.malloc_device(total_ring_sz) {
			m.gdn_bufs.verify_ring_base = vbase
			m.gdn_bufs.verify_ring_bytes = total_ring_sz
			m.gdn_bufs.verify_conv_ring = vbase
			m.gdn_bufs.verify_ssm_ring = unsafe { voidptr(u64(vbase) + align_up_256(conv_ring_sz)) }
			cuda.memset_async(vbase, 0, total_ring_sz, m.streams.compute)
		}
	}
}

fn (mut m Qwen4ExpModel) ensure_proj_keep_arena(req_rows int) {
	if req_rows <= 0 || req_rows > gdn_proj_keep_max_rows || m.device_arena.dry_run
		|| !cuda.is_cuda_enabled() {
		return
	}
	if m.gdn_bufs.base_conv_state == unsafe { nil } || m.gdn_bufs.base_ssm_state == unsafe { nil }
		|| m.gdn_bufs.stage_conv_state == unsafe { nil }
		|| m.gdn_bufs.stage_ssm_state == unsafe { nil } {
		return
	}
	if m.gdn_bufs.proj_keep_base != unsafe { nil } && m.gdn_bufs.proj_keep_cap_rows >= req_rows {
		return
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return
	}
	cap_rows := if req_rows <= 32 { 32 } else if req_rows <= 64 { 64 } else if req_rows <= 128 { 128 } else if req_rows <= 256 { 256 } else if req_rows <= 512 { 512 } else { gdn_proj_keep_max_rows }
	kh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
	dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	conv_dim := u64(2 * kh * dk + vh * dv)
	if conv_dim == 0 || vh <= 0 {
		return
	}
	qkv_stride := align_up_256(u64(cap_rows) * conv_dim * 2)
	ab_stride := align_up_256(u64(cap_rows) * u64(vh) * 2)
	conv_stride := align_up_256(conv_dim * 6)
	qkv_total := align_up_256(n_gdn * qkv_stride)
	a_total := align_up_256(n_gdn * ab_stride)
	b_total := align_up_256(n_gdn * ab_stride)
	conv_total := align_up_256(n_gdn * conv_stride)
	total_sz := qkv_total + a_total + b_total + conv_total
	if total_sz == 0 {
		return
	}
	free_b, _ := cuda.mem_info_bytes() or { return }
	if free_b <= total_sz + u64(256) * 1024 * 1024 {
		return
	}
	if m.gdn_bufs.proj_keep_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		if m.streams.aux != unsafe { nil } {
			cuda.stream_synchronize(m.streams.aux)
		}
		m.graph_runner.invalidate_captured()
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
		m.gdn_bufs.proj_keep_aux_pending = false
	}
	if pbase := cuda.malloc_device(total_sz) {
		m.gdn_bufs.proj_keep_base = pbase
		m.gdn_bufs.proj_keep_bytes = total_sz
		m.gdn_bufs.proj_keep_cap_rows = cap_rows
		m.gdn_bufs.proj_keep_qkv = pbase
		m.gdn_bufs.proj_keep_a = unsafe { voidptr(u64(pbase) + qkv_total) }
		m.gdn_bufs.proj_keep_b = unsafe { voidptr(u64(pbase) + qkv_total + a_total) }
		m.gdn_bufs.proj_keep_conv_hist = unsafe { voidptr(u64(pbase) + qkv_total + a_total + b_total) }
		m.gdn_bufs.proj_keep_qkv_stride = qkv_stride
		m.gdn_bufs.proj_keep_ab_stride = ab_stride
		m.gdn_bufs.proj_keep_conv_stride = conv_stride
		cuda.memset_async(pbase, 0, total_sz, m.streams.compute)
		m.graph_runner.invalidate_captured()
	}
}

fn (mut m Qwen4ExpModel) ensure_deltalog_buffers(window_w int) {
	if window_w <= 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	if m.gdn_bufs.base_conv_state == unsafe { nil } || m.gdn_bufs.base_ssm_state == unsafe { nil } {
		return
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if m.gdn_bufs.deltalog_base != unsafe { nil } && m.gdn_bufs.deltalog_window == window_w
		&& m.gdn_bufs.deltalog_slots == slots {
		if m.gdn_bufs.host_log_len.len < slots {
			for m.gdn_bufs.host_log_len.len < slots {
				m.gdn_bufs.host_log_len << 0
			}
		}
		return
	}
	if m.gdn_bufs.deltalog_base != unsafe { nil } {
		for s := 0; s < m.gdn_bufs.host_log_len.len; s++ {
			if m.gdn_bufs.host_log_len[s] > 0 {
				m.flush_gdn_deltalog(s) or {}
			}
		}
		cuda.stream_synchronize(m.streams.compute)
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
		m.graph_runner.invalidate_captured()
	}
	kh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
	vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	cs, _ := m.gdn_strides()
	total_ls := n_gdn * u64(slots)
	w := u64(window_w)
	k_sz := align_up_256(total_ls * w * u64(kh) * u64(dk) * 2)
	d_sz := align_up_256(total_ls * w * u64(vh) * u64(dv) * 4)
	g_sz := align_up_256(total_ls * w * u64(vh) * 4)
	c_sz := align_up_256(total_ls * w * cs)
	l_sz := align_up_256(u64(slots) * 4)
	total_sz := k_sz + d_sz + g_sz + c_sz + l_sz
	if total_sz > 0 {
		free_b, _ := cuda.mem_info_bytes() or { return }
		if free_b <= total_sz + m.optional_vram_floor_bytes() {
			return
		}
		if dbase := cuda.malloc_device(total_sz) {
			b := u64(dbase)
			m.gdn_bufs.deltalog_base = dbase
			m.gdn_bufs.deltalog_bytes = total_sz
			m.gdn_bufs.deltalog_slots = slots
			m.gdn_bufs.deltalog_window = window_w
			m.gdn_bufs.deltalog_k = dbase
			m.gdn_bufs.deltalog_delta = unsafe { voidptr(b + k_sz) }
			m.gdn_bufs.deltalog_g = unsafe { voidptr(b + k_sz + d_sz) }
			m.gdn_bufs.deltalog_conv_ring = unsafe { voidptr(b + k_sz + d_sz + g_sz) }
			m.gdn_bufs.d_log_len = unsafe { &i32(b + k_sz + d_sz + g_sz + c_sz) }
			m.gdn_bufs.host_log_len = []int{len: slots, init: 0}
			cuda.memset_async(dbase, 0, total_sz, m.streams.compute)
		}
	}
}

fn (mut m Qwen4ExpModel) ensure_lm_head_screen(hidden_dim int, vocab_size int) bool {
	if m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil }
		&& m.act.lm_head_screen_w == m.act.lm_head_w {
		return true
	}
	if !m.cfg.lm_head_screen_enabled || !m.act.lm_head_exl3 || m.act.lm_head_w == unsafe { nil }
		|| m.act.lm_head_screen_tried || !cuda.is_cuda_enabled() || m.device_arena.dry_run
		|| hidden_dim <= 0 || vocab_size <= 0 || (hidden_dim & 127) != 0 || (vocab_size & 127) != 0 {
		return false
	}
	m.act.lm_head_screen_tried = true
	hi_bytes := u64(vocab_size) * u64(hidden_dim / 2)
	sc_bytes := u64(vocab_size) * u64(hidden_dim / 128) * 2
	need := hi_bytes + sc_bytes
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	hi_ptr := cuda.malloc_device(hi_bytes) or { return false }
	sc_ptr := cuda.malloc_device(sc_bytes) or {
		cuda.free_device(hi_ptr)
		return false
	}
	rc := cuda.build_lm_head_screen_4bit_exl3(
		m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh,
		unsafe { &u8(hi_ptr) }, sc_ptr,
		i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb),
		m.streams.compute)
	if rc != 0 {
		cuda.free_device(sc_ptr)
		cuda.free_device(hi_ptr)
		return false
	}
	m.act.lm_head_screen_hi = unsafe { &u8(hi_ptr) }
	m.act.lm_head_screen_sc = sc_ptr
	m.act.lm_head_screen_w = m.act.lm_head_w
	return true
}

fn (mut m Qwen4ExpModel) ensure_gdn_i8_buffers() bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.base_conv_state == unsafe { nil } {
		return false
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return false
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if m.gdn_bufs.ssm_i8_base != unsafe { nil } && m.gdn_bufs.ssm_i8_slots == slots {
		for m.gdn_bufs.slot_gdn_is_i8.len < slots {
			m.gdn_bufs.slot_gdn_is_i8 << false
		}
		for m.gdn_bufs.slot_gdn_is_ef.len < slots {
			m.gdn_bufs.slot_gdn_is_ef << false
		}
		return true
	}
	vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	if dk != dv || (dv & 63) != 0 {
		return false
	}
	total_ls := n_gdn * u64(slots)
	ssm_per_ls := u64(vh) * u64(dk) * u64(dv)
	sc_per_ls := u64(vh) * u64(dk) * u64(dv / 64) * 4
	err_per_ls := ssm_per_ls / 2
	i8_plane := align_up_256(total_ls * ssm_per_ls)
	sc_plane := align_up_256(total_ls * sc_per_ls)
	err_plane := if m.cfg.gdn_state_ef_enabled { align_up_256(total_ls * err_per_ls) } else { u64(0) }
	half_sz := i8_plane + sc_plane + err_plane
	total_sz := half_sz * 2
	if total_sz == 0 {
		return false
	}
	if m.gdn_bufs.ssm_i8_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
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
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= total_sz + m.optional_vram_floor_bytes() {
		return false
	}
	dbase := cuda.malloc_device(total_sz) or { return false }
	b := u64(dbase)
	m.gdn_bufs.ssm_i8_base = dbase
	m.gdn_bufs.ssm_i8_bytes = total_sz
	m.gdn_bufs.ssm_i8_slots = slots
	m.gdn_bufs.base_ssm_i8 = unsafe { &i8(b) }
	m.gdn_bufs.base_ssm_scales = unsafe { &f32(b + i8_plane) }
	m.gdn_bufs.base_ssm_err_i4 = if err_plane > 0 { unsafe { &u8(b + i8_plane + sc_plane) } } else { unsafe { &u8(nil) } }
	m.gdn_bufs.stage_ssm_i8 = unsafe { &i8(b + half_sz) }
	m.gdn_bufs.stage_ssm_scales = unsafe { &f32(b + half_sz + i8_plane) }
	m.gdn_bufs.stage_ssm_err_i4 = if err_plane > 0 { unsafe { &u8(b + half_sz + i8_plane + sc_plane) } } else { unsafe { &u8(nil) } }
	m.gdn_bufs.slot_gdn_is_i8 = []bool{len: slots, init: false}
	m.gdn_bufs.slot_gdn_is_ef = []bool{len: slots, init: false}
	cuda.memset_async(dbase, 0, total_sz, m.streams.compute)
	return true
}

pub fn (mut m Qwen4ExpModel) ensure_gdn_fp8s_buffers() bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.base_conv_state == unsafe { nil } {
		return false
	}
	if m.cfg.gdn_state_fp8s_mode <= 0 {
		return false
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return false
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if m.gdn_bufs.ssm_fp8s_base != unsafe { nil } && m.gdn_bufs.ssm_fp8s_slots == slots {
		for m.gdn_bufs.slot_gdn_is_fp8s.len < slots {
			m.gdn_bufs.slot_gdn_is_fp8s << false
		}
		return true
	}
	vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	total_ls := n_gdn * u64(slots)
	ssm_per_ls := u64(vh) * u64(dk) * u64(dv)
	sc_per_ls := u64(vh) * u64(dk) * 4
	fp8_plane := align_up_256(total_ls * ssm_per_ls)
	sc_plane := align_up_256(total_ls * sc_per_ls)
	half_sz := fp8_plane + sc_plane
	total_sz := half_sz * 2
	if total_sz == 0 {
		return false
	}
	if m.gdn_bufs.ssm_fp8s_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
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
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= total_sz + m.optional_vram_floor_bytes() {
		return false
	}
	dbase := cuda.malloc_device(total_sz) or { return false }
	m.graph_runner.invalidate_captured()
	b := u64(dbase)
	m.gdn_bufs.ssm_fp8s_base = dbase
	m.gdn_bufs.ssm_fp8s_bytes = total_sz
	m.gdn_bufs.ssm_fp8s_slots = slots
	m.gdn_bufs.base_ssm_fp8s = unsafe { voidptr(b) }
	m.gdn_bufs.base_ssm_fp8s_scales = unsafe { voidptr(b + fp8_plane) }
	m.gdn_bufs.stage_ssm_fp8s = unsafe { voidptr(b + half_sz) }
	m.gdn_bufs.stage_ssm_fp8s_scales = unsafe { voidptr(b + half_sz + fp8_plane) }
	m.gdn_bufs.slot_gdn_is_fp8s = []bool{len: slots, init: false}
	cuda.memset_async(dbase, 0, total_sz, m.streams.compute)
	return true
}

pub fn (mut m Qwen4ExpModel) ensure_dflash_runtime_buffers() ! {
	if !m.dflash.active || !m.dflash.gpu_ready {
		return
	}
	was_ready := m.dflash.scratch_ready
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	m.dflash.ensure_runtime_buffers(slots, dflash_max_batch)!
	if !was_ready && m.dflash.scratch_ready {
		m.graph_runner.invalidate_captured()
	}
}

fn (mut m Qwen4ExpModel) ensure_hydragen_scratch(bsz int, num_q_heads int, head_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || bsz <= 0 || num_q_heads <= 0 || head_dim <= 0 {
		return false
	}
	o_bytes := align_up_256(u64(bsz) * u64(num_q_heads) * u64(head_dim) * 2)
	lse_bytes := align_up_256(u64(bsz) * u64(num_q_heads) * 4)
	need := (o_bytes + lse_bytes) * 2
	if m.kv_bufs.hydragen_scratch != unsafe { nil } && m.kv_bufs.hydragen_scratch_cap >= need {
		return true
	}
	if m.kv_bufs.hydragen_scratch != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		cuda.free_device(m.kv_bufs.hydragen_scratch)
		m.kv_bufs.hydragen_scratch = unsafe { nil }
		m.kv_bufs.hydragen_scratch_cap = 0
	}
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + u64(512) * 1024 * 1024 {
		return false
	}
	ptr := cuda.malloc_device(need) or { return false }
	m.kv_bufs.hydragen_scratch = ptr
	m.kv_bufs.hydragen_scratch_cap = need
	return true
}

fn (mut m Qwen4ExpModel) ensure_async_attn_state(hidden_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || !m.cfg.async_attn_enabled || hidden_dim <= 0 {
		return false
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	n_qsa := if m.qsa_layers.len > 0 { m.qsa_layers.len } else { 1 }
	if m.async_attn.buf_base != unsafe { nil } && m.async_attn.max_slots >= slots
		&& m.async_attn.num_qsa == n_qsa && m.async_attn.hidden_dim == hidden_dim {
		return true
	}
	m.free_async_attn_state()
	n_pairs := slots * n_qsa
	total_bytes := u64(n_pairs) * 2 * u64(hidden_dim) * 2
	if total_bytes == 0 {
		return false
	}
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= total_bytes + u64(512) * 1024 * 1024 {
		return false
	}
	ptr := cuda.malloc_device(total_bytes) or { return false }
	cuda.memset_async(ptr, 0, total_bytes, m.streams.compute)
	m.async_attn.buf_base = ptr
	m.async_attn.buf_bytes = total_bytes
	m.async_attn.max_slots = slots
	m.async_attn.num_qsa = n_qsa
	m.async_attn.hidden_dim = hidden_dim
	m.async_attn.ev = []cuda.Event{len: n_pairs * 2, init: unsafe { nil }}
	m.async_attn.ev_armed = []bool{len: n_pairs * 2, init: false}
	m.async_attn.parity = []int{len: n_pairs, init: 0}
	m.async_attn.valid = []bool{len: n_pairs, init: false}
	m.async_attn.aux_in_flight = false
	return true
}

fn (m &Qwen4ExpModel) async_attn_y_buf(slot int, qsa_idx int, p int) voidptr {
	buf_idx := (slot * m.async_attn.num_qsa + qsa_idx) * 2 + (p & 1)
	return unsafe { voidptr(u64(m.async_attn.buf_base) + u64(buf_idx) * u64(m.async_attn.hidden_dim) * 2) }
}

fn (mut m Qwen4ExpModel) reset_async_attn_slot(slot int) {
	if m.async_attn.num_qsa <= 0 || slot < 0 || slot >= m.async_attn.max_slots {
		return
	}
	for q := 0; q < m.async_attn.num_qsa; q++ {
		idx := slot * m.async_attn.num_qsa + q
		if idx < m.async_attn.valid.len {
			m.async_attn.valid[idx] = false
		}
		if idx < m.async_attn.parity.len {
			m.async_attn.parity[idx] = 0
		}
		for p := 0; p < 2; p++ {
			eidx := idx * 2 + p
			if eidx < m.async_attn.ev_armed.len && m.async_attn.ev_armed[eidx] {
				if eidx < m.async_attn.ev.len && m.async_attn.ev[eidx] != unsafe { nil } {
					_ = cuda.event_synchronize(m.async_attn.ev[eidx])
				}
				m.async_attn.ev_armed[eidx] = false
			}
		}
	}
	m.async_attn.aux_in_flight = false
}

fn (mut m Qwen4ExpModel) free_async_attn_state() {
	if m.async_attn.buf_base != unsafe { nil } {
		if m.streams.aux != unsafe { nil } {
			cuda.stream_synchronize(m.streams.aux)
		}
		cuda.stream_synchronize(m.streams.compute)
		cuda.free_device(m.async_attn.buf_base)
		m.async_attn.buf_base = unsafe { nil }
	}
	for i := 0; i < m.async_attn.ev.len; i++ {
		if m.async_attn.ev[i] != unsafe { nil } {
			cuda.event_destroy(m.async_attn.ev[i])
			m.async_attn.ev[i] = unsafe { nil }
		}
	}
	m.async_attn.buf_bytes = 0
	m.async_attn.max_slots = 0
	m.async_attn.num_qsa = 0
	m.async_attn.hidden_dim = 0
	m.async_attn.ev = []cuda.Event{}
	m.async_attn.ev_armed = []bool{}
	m.async_attn.parity = []int{}
	m.async_attn.valid = []bool{}
	m.async_attn.aux_in_flight = false
}

fn (mut m Qwen4ExpModel) acquire_step_meta_pinned(need_bytes u64) !(voidptr, int) {
	need_pair := need_bytes * 2
	if need_pair > 0 {
		if m.step_meta_pinned == unsafe { nil } || m.step_meta_cap < need_pair {
			if m.step_meta_pinned != unsafe { nil } {
				cuda.stream_synchronize(m.streams.compute)
				cuda.free_host_pinned(m.step_meta_pinned)
				m.step_meta_pinned = unsafe { nil }
				m.step_meta_cap = 0
			}
			slot_b := if need_bytes < u64(4096) { u64(4096) } else { need_bytes }
			cap_b := slot_b * 2
			m.step_meta_pinned = cuda.malloc_host_pinned(cap_b)!
			m.step_meta_cap = cap_b
			m.step_meta_ev_armed[0] = false
			m.step_meta_ev_armed[1] = false
		}
	}
	half := m.step_meta_parity & 1
	m.step_meta_parity ^= 1
	if m.step_meta_ev[half] == unsafe { nil } {
		m.step_meta_ev[half] = cuda.event_create()
	}
	if m.step_meta_ev_armed[half] {
		_ = cuda.event_synchronize(m.step_meta_ev[half])
		m.step_meta_ev_armed[half] = false
	}
	base := if half == 1 && m.step_meta_cap >= need_pair {
		unsafe { voidptr(u64(m.step_meta_pinned) + m.step_meta_cap / 2) }
	} else {
		m.step_meta_pinned
	}
	return base, half
}

fn (mut m Qwen4ExpModel) release_step_meta_pinned(half int) {
	h := half & 1
	if m.step_meta_ev[h] == unsafe { nil } {
		m.step_meta_ev[h] = cuda.event_create()
	}
	if m.step_meta_ev[h] != unsafe { nil } {
		_ = cuda.event_record(m.step_meta_ev[h], m.streams.compute)
		m.step_meta_ev_armed[h] = true
	}
}

fn (mut m Qwen4ExpModel) mark_compute_stream_synced() {
	m.step_meta_ev_armed[0] = false
	m.step_meta_ev_armed[1] = false
	m.aux_h2d_ev_armed = false
}

fn (mut m Qwen4ExpModel) stage_aux_h2d_async(dst voidptr, src voidptr, bytes u64) ! {
	if bytes == 0 || dst == unsafe { nil } || src == unsafe { nil } {
		return
	}
	if m.aux_h2d_ev == unsafe { nil } {
		m.aux_h2d_ev = cuda.event_create()
	}
	if m.aux_h2d_ev_armed {
		_ = cuda.event_synchronize(m.aux_h2d_ev)
		m.aux_h2d_ev_armed = false
	}
	if m.aux_h2d_pinned == unsafe { nil } || m.aux_h2d_cap < bytes {
		if m.aux_h2d_pinned != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			cuda.free_host_pinned(m.aux_h2d_pinned)
			m.aux_h2d_pinned = unsafe { nil }
			m.aux_h2d_cap = 0
		}
		cap_b := if bytes < u64(4096) { u64(4096) } else { bytes }
		m.aux_h2d_pinned = cuda.malloc_host_pinned(cap_b)!
		m.aux_h2d_cap = cap_b
	}
	unsafe { C.memcpy(m.aux_h2d_pinned, src, int(bytes)) }
	cuda.memcpy_async(dst, m.aux_h2d_pinned, bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	if m.aux_h2d_ev != unsafe { nil } {
		_ = cuda.event_record(m.aux_h2d_ev, m.streams.compute)
		m.aux_h2d_ev_armed = true
	}
}

fn (mut m Qwen4ExpModel) ensure_qsa_indexer_buffers(num_blocks int, idx_heads int, idx_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_blocks <= 0 || idx_heads <= 0 || idx_dim <= 0 {
		return false
	}
	if m.kv_bufs.qsa_idx_k_blocks != unsafe { nil } && m.kv_bufs.qsa_idx_max_blocks >= num_blocks {
		return true
	}
	blk_bytes := align_up_256(u64(num_blocks) * u64(idx_heads) * u64(idx_dim) * 2)
	sc_bytes := align_up_256(u64(num_blocks) * 4)
	rec_bytes := align_up_256(u64(num_blocks) * 4)
	need := blk_bytes + sc_bytes + rec_bytes
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.kv_bufs.qsa_idx_k_blocks != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.kv_bufs.qsa_idx_k_blocks)
		m.kv_bufs.qsa_idx_k_blocks = unsafe { nil }
		m.kv_bufs.qsa_idx_scores = unsafe { nil }
		m.kv_bufs.qsa_idx_recency = unsafe { nil }
		m.kv_bufs.qsa_idx_cap = 0
		m.kv_bufs.qsa_idx_max_blocks = 0
	}
	ptr := cuda.malloc_device(need) or { return false }
	m.graph_runner.invalidate_captured()
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	base := u64(ptr)
	m.kv_bufs.qsa_idx_k_blocks = ptr
	m.kv_bufs.qsa_idx_scores = unsafe { &f32(base + blk_bytes) }
	m.kv_bufs.qsa_idx_recency = unsafe { &i32(base + blk_bytes + sc_bytes) }
	m.kv_bufs.qsa_idx_cap = need
	m.kv_bufs.qsa_idx_max_blocks = num_blocks
	return true
}

fn (mut m Qwen4ExpModel) ensure_specache_buffers(num_pages int, num_kv_heads int, head_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_pages <= 0 || num_kv_heads <= 0 || head_dim <= 0 {
		return false
	}
	if m.kv_bufs.specache_codes_2bit != unsafe { nil } && m.kv_bufs.specache_cap_pages >= num_pages {
		return true
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	max_seq_p := if m.cfg.max_seq_len > 0 { (m.cfg.max_seq_len + ps - 1) / ps } else { num_pages }
	alloc_pages := if max_seq_p > num_pages { max_seq_p } else { num_pages }
	codes_bytes := align_up_256((u64(alloc_pages) * u64(num_kv_heads) * u64(head_dim) + 3) / 4)
	sz_bytes := align_up_256(u64(alloc_pages) * u64(num_kv_heads) * 4)
	sc_bytes := align_up_256(u64(alloc_pages) * 4)
	need := codes_bytes + sz_bytes + sc_bytes
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.kv_bufs.specache_codes_2bit != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(m.kv_bufs.specache_codes_2bit))
		m.kv_bufs.specache_codes_2bit = unsafe { nil }
		m.kv_bufs.specache_scale_zero = unsafe { nil }
		m.kv_bufs.specache_scores = unsafe { nil }
		m.kv_bufs.specache_cap_pages = 0
	}
	ptr := cuda.malloc_device(need) or { return false }
	m.graph_runner.invalidate_captured()
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	base := u64(ptr)
	m.kv_bufs.specache_codes_2bit = unsafe { &u8(ptr) }
	m.kv_bufs.specache_scale_zero = unsafe { voidptr(base + codes_bytes) }
	m.kv_bufs.specache_scores = unsafe { &f32(base + codes_bytes + sz_bytes) }
	m.kv_bufs.specache_cap_pages = alloc_pages
	return true
}

fn (mut m Qwen4ExpModel) ensure_photon_fine_ring(tail_cap int, num_kv_heads int, head_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || tail_cap <= 0 || num_kv_heads <= 0 || head_dim <= 0 {
		return false
	}
	plane := align_up_256(u64(tail_cap) * u64(num_kv_heads) * u64(head_dim) * 2)
	need := plane * 2
	if m.kv_bufs.photon_fine_k_ring != unsafe { nil } && m.kv_bufs.photon_fine_cap >= need {
		return true
	}
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.kv_bufs.photon_fine_k_ring != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.kv_bufs.photon_fine_k_ring)
		m.kv_bufs.photon_fine_k_ring = unsafe { nil }
		m.kv_bufs.photon_fine_v_ring = unsafe { nil }
		m.kv_bufs.photon_fine_cap = 0
		m.kv_bufs.photon_tail_cap = 0
	}
	ptr := cuda.malloc_device(need) or { return false }
	m.graph_runner.invalidate_captured()
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	m.kv_bufs.photon_fine_k_ring = ptr
	m.kv_bufs.photon_fine_v_ring = unsafe { voidptr(u64(ptr) + plane) }
	m.kv_bufs.photon_fine_cap = need
	m.kv_bufs.photon_tail_cap = tail_cap
	return true
}

fn (mut m Qwen4ExpModel) ensure_pillar_buffers(num_pages int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_pages <= 0 {
		return false
	}
	if m.kv_bufs.pillar_ema_scores != unsafe { nil } && m.kv_bufs.pillar_cap_pages >= num_pages {
		return true
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	max_seq_p := if m.cfg.max_seq_len > 0 { (m.cfg.max_seq_len + ps - 1) / ps } else { num_pages }
	alloc_pages := if max_seq_p > num_pages { max_seq_p } else { num_pages }
	sc_bytes := align_up_256(u64(alloc_pages) * 4)
	idx_bytes := align_up_256(u64(alloc_pages) * 4)
	need := sc_bytes + idx_bytes
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.kv_bufs.pillar_ema_scores != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(m.kv_bufs.pillar_ema_scores))
		m.kv_bufs.pillar_ema_scores = unsafe { nil }
		m.kv_bufs.pillar_topk_pages = unsafe { nil }
		m.kv_bufs.pillar_cap_pages = 0
	}
	ptr := cuda.malloc_device(need) or { return false }
	m.graph_runner.invalidate_captured()
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	m.kv_bufs.pillar_ema_scores = unsafe { &f32(ptr) }
	m.kv_bufs.pillar_topk_pages = unsafe { &i32(u64(ptr) + sc_bytes) }
	m.kv_bufs.pillar_cap_pages = alloc_pages
	return true
}

fn (mut m Qwen4ExpModel) init_green_context_pair(decode_sms int, prefill_sms int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || decode_sms <= 0 || prefill_sms <= 0 {
		return false
	}
	if m.green_ctx_active {
		return true
	}
	mut d_stream := voidptr(unsafe { nil })
	mut p_stream := voidptr(unsafe { nil })
	mut active := i32(0)
	rc := cuda.green_ctx_create_pair(decode_sms, prefill_sms, &d_stream, &p_stream, &active)
	if rc == 0 && active != 0 && d_stream != unsafe { nil } && p_stream != unsafe { nil } {
		m.green_decode_stream = d_stream
		m.green_prefill_stream = p_stream
		m.green_ctx_active = true
		return true
	}
	return false
}

fn (mut m Qwen4ExpModel) ensure_srh_scores_buffer(num_q_heads int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_q_heads <= 0 {
		return false
	}
	if m.kv_bufs.srh_head_scores != unsafe { nil } && m.kv_bufs.srh_cap >= num_q_heads {
		return true
	}
	need := align_up_256(u64(num_q_heads) * 4)
	ptr := cuda.malloc_device(need) or { return false }
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	if m.kv_bufs.srh_head_scores != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(m.kv_bufs.srh_head_scores))
	}
	m.graph_runner.invalidate_captured()
	m.kv_bufs.srh_head_scores = unsafe { &f32(ptr) }
	m.kv_bufs.srh_cap = num_q_heads
	return true
}

fn (mut m Qwen4ExpModel) ensure_spec_bucket_buffers() bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return false
	}
	if m.d_spec_bucket != unsafe { nil } && m.d_spec_conf != unsafe { nil } {
		return true
	}
	need := u64(512)
	ptr := cuda.malloc_device(need) or { return false }
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	m.d_spec_bucket = unsafe { &i32(ptr) }
	m.d_spec_conf = unsafe { &f32(u64(ptr) + 256) }
	return true
}

fn (mut m Qwen4ExpModel) ensure_screen_batch_buffers(rows int, top_k int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || rows <= 0 || top_k <= 0 {
		return false
	}
	if m.d_screen_ids != unsafe { nil } && m.screen_cap_rows >= rows {
		return true
	}
	ids_b := align_up_256(u64(rows) * u64(top_k) * 4)
	log_b := align_up_256(u64(rows) * u64(top_k) * 4)
	need := ids_b + log_b
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.d_screen_ids != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		cuda.free_device(voidptr(m.d_screen_ids))
		m.d_screen_ids = unsafe { nil }
		m.d_screen_logits = unsafe { nil }
		m.screen_cap_rows = 0
	}
	ptr := cuda.malloc_device(need) or { return false }
	m.d_screen_ids = unsafe { &i32(ptr) }
	m.d_screen_logits = unsafe { &f32(u64(ptr) + ids_b) }
	m.screen_cap_rows = rows
	return true
}

fn (mut m Qwen4ExpModel) ensure_gdn_unwrite_buffers(nh_v int, dk int, dv int, rank int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || nh_v <= 0 || dk <= 0 || dv <= 0 || rank <= 0 {
		return false
	}
	u_b := align_up_256(u64(nh_v) * u64(dk) * u64(rank) * 4)
	v_b := align_up_256(u64(nh_v) * u64(dv) * u64(rank) * 4)
	need := u_b + v_b
	if m.d_gdn_unwrite_u != unsafe { nil } && m.gdn_unwrite_cap >= need {
		return true
	}
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.d_gdn_unwrite_u != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		cuda.free_device(m.d_gdn_unwrite_u)
		m.d_gdn_unwrite_u = unsafe { nil }
		m.d_gdn_unwrite_v = unsafe { nil }
		m.gdn_unwrite_cap = 0
	}
	ptr := cuda.malloc_device(need) or { return false }
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	m.d_gdn_unwrite_u = ptr
	m.d_gdn_unwrite_v = unsafe { voidptr(u64(ptr) + u_b) }
	m.gdn_unwrite_cap = need
	return true
}

fn (mut m Qwen4ExpModel) ensure_gdn_bf16_buffer(bytes u64) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || bytes == 0 {
		return false
	}
	if m.d_gdn_bf16_state != unsafe { nil } && m.gdn_bf16_cap >= bytes {
		return true
	}
	free_b, _ := cuda.mem_info_bytes() or { return false }
	if free_b <= bytes + m.optional_vram_floor_bytes() {
		return false
	}
	if m.d_gdn_bf16_state != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		cuda.free_device(m.d_gdn_bf16_state)
		m.d_gdn_bf16_state = unsafe { nil }
		m.gdn_bf16_cap = 0
	}
	ptr := cuda.malloc_device(bytes) or { return false }
	m.d_gdn_bf16_state = ptr
	m.gdn_bf16_cap = bytes
	return true
}

pub fn (mut m Qwen4ExpModel) close() {
	if mut p := m.ple {
		p.close()
	}
	if m.ple_state.emb_f16_dev != unsafe { nil } {
		cuda.free_device(m.ple_state.emb_f16_dev)
		m.ple_state.emb_f16_dev = unsafe { nil }
		m.ple_state.emb_f16_cap = 0
	}
	if m.ple_state.emb_bf16_dev != unsafe { nil } {
		cuda.free_device(m.ple_state.emb_bf16_dev)
		m.ple_state.emb_bf16_dev = unsafe { nil }
		m.ple_state.emb_bf16_cap = 0
	}
	if m.ple_state.ple_host_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.ple_state.ple_host_pinned)
		m.ple_state.ple_host_pinned = unsafe { nil }
		m.ple_state.ple_host_cap = 0
	}
	if m.step_meta_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.step_meta_pinned)
		m.step_meta_pinned = unsafe { nil }
		m.step_meta_cap = 0
	}
	for hi := 0; hi < 2; hi++ {
		if m.step_meta_ev[hi] != unsafe { nil } {
			cuda.event_destroy(m.step_meta_ev[hi])
			m.step_meta_ev[hi] = unsafe { nil }
			m.step_meta_ev_armed[hi] = false
		}
	}
	if m.aux_h2d_ev != unsafe { nil } {
		cuda.event_destroy(m.aux_h2d_ev)
		m.aux_h2d_ev = unsafe { nil }
		m.aux_h2d_ev_armed = false
	}
	if m.aux_h2d_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.aux_h2d_pinned)
		m.aux_h2d_pinned = unsafe { nil }
		m.aux_h2d_cap = 0
	}
	if m.logit_bias_ids_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.logit_bias_ids_pinned)
		m.logit_bias_ids_pinned = unsafe { nil }
	}
	if m.logit_bias_deltas_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.logit_bias_deltas_pinned)
		m.logit_bias_deltas_pinned = unsafe { nil }
	}
	if m.logit_bias_d_ids != unsafe { nil } {
		cuda.free_device(voidptr(m.logit_bias_d_ids))
		m.logit_bias_d_ids = unsafe { nil }
	}
	if m.logit_bias_d_deltas != unsafe { nil } {
		cuda.free_device(voidptr(m.logit_bias_d_deltas))
		m.logit_bias_d_deltas = unsafe { nil }
	}
	m.logit_bias_cap = 0
	if m.mtp_hot_cache.d_hot_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_hot_cache.d_hot_blocks))
		m.mtp_hot_cache.d_hot_blocks = unsafe { nil }
		m.mtp_hot_cache.num_hot = 0
	}
	if m.mtp_hot_cache.d_block_proto != unsafe { nil } {
		cuda.free_device(m.mtp_hot_cache.d_block_proto)
		m.mtp_hot_cache.d_block_proto = unsafe { nil }
	}
	if m.mtp_hot_cache.d_pinned_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_hot_cache.d_pinned_blocks))
		m.mtp_hot_cache.d_pinned_blocks = unsafe { nil }
		m.mtp_hot_cache.num_pinned = 0
	}
	if m.mtp_hot_cache.d_dyn_hot_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_hot_cache.d_dyn_hot_blocks))
		m.mtp_hot_cache.d_dyn_hot_blocks = unsafe { nil }
	}
	for si := 0; si < 2; si++ {
		if m.mtp_pop_pinned.slots[si].ptr != unsafe { nil } {
			cuda.free_host_pinned(m.mtp_pop_pinned.slots[si].ptr)
			m.mtp_pop_pinned.slots[si].ptr = unsafe { nil }
			m.mtp_pop_pinned.slots[si].cap = 0
		}
	}
	if m.sample_out_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.sample_out_pinned)
		m.sample_out_pinned = unsafe { nil }
		m.sample_out_cap = 0
	}
	if m.kv_bufs.photon_k_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_k_coarse)
		m.kv_bufs.photon_k_coarse = unsafe { nil }
	}
	if m.kv_bufs.photon_v_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_v_coarse)
		m.kv_bufs.photon_v_coarse = unsafe { nil }
	}
	if m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_k_buf)
		m.kv_bufs.flat_kv_k_buf = unsafe { nil }
	}
	if m.kv_bufs.flat_kv_v_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_v_buf)
		m.kv_bufs.flat_kv_v_buf = unsafe { nil }
	}
	if m.kv_bufs.d_uniprefill_scores != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.d_uniprefill_scores))
		m.kv_bufs.d_uniprefill_scores = unsafe { nil }
		m.kv_bufs.uniprefill_scores_cap = 0
	}
	m.kv_bufs.flat_kv_cap = 0
	m.kv_bufs.photon_coarse_cap = 0
	m.kv_bufs.photon_coarse_stride = 0
	if m.ple_state.conv_state_dev != unsafe { nil } {
		cuda.free_device(voidptr(m.ple_state.conv_state_dev))
		m.ple_state.conv_state_dev = unsafe { nil }
		m.ple_state.conv_state_slots = 0
	}
	for p in m.ple_state.stage_conv_state_dev {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	m.ple_state.stage_conv_state_dev = []voidptr{}
	m.ple_state.stage_conv_bytes = []u64{}
	for p in m.mtp_head.prev_trunk_streams {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	m.mtp_head.prev_trunk_streams = []voidptr{}
	if m.hc_int8_slab != unsafe { nil } {
		cuda.free_device(m.hc_int8_slab)
		m.hc_int8_slab = unsafe { nil }
	}
	if m.d_bitmask != unsafe { nil } {
		cuda.free_device(voidptr(m.d_bitmask))
		m.d_bitmask = unsafe { nil }
		m.d_bitmask_cap = 0
	}
	if m.d_history != unsafe { nil } {
		cuda.free_device(voidptr(m.d_history))
		m.d_history = unsafe { nil }
		m.d_history_cap = 0
	}
	if m.d_hist_lens != unsafe { nil } {
		cuda.free_device(voidptr(m.d_hist_lens))
		m.d_hist_lens = unsafe { nil }
		m.d_hist_lens_cap = 0
	}
	if m.d_lev_draft != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_draft))
		m.d_lev_draft = unsafe { nil }
		m.lev_draft_cap = 0
	}
	if m.d_lev_acc != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_acc))
		m.d_lev_acc = unsafe { nil }
	}
	if m.gdn_bufs.verify_ring_base != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.verify_ring_base)
		m.gdn_bufs.verify_ring_base = unsafe { nil }
		m.gdn_bufs.verify_conv_ring = unsafe { nil }
		m.gdn_bufs.verify_ssm_ring = unsafe { nil }
		m.gdn_bufs.verify_ring_bytes = 0
	}
	if m.gdn_bufs.proj_keep_base != unsafe { nil } {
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
		m.gdn_bufs.proj_keep_active = false
		m.gdn_bufs.proj_keep_aux_pending = false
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
		m.gdn_bufs.host_log_len = []int{}
	}
	if m.gdn_bufs.d_parent_idx != unsafe { nil } {
		cuda.free_device(voidptr(m.gdn_bufs.d_parent_idx))
		m.gdn_bufs.d_parent_idx = unsafe { nil }
	}
	if m.gdn_bufs.d_tree_mask != unsafe { nil } {
		cuda.free_device(voidptr(m.gdn_bufs.d_tree_mask))
		m.gdn_bufs.d_tree_mask = unsafe { nil }
	}
	if m.gdn_bufs.d_accept_path != unsafe { nil } {
		cuda.free_device(voidptr(m.gdn_bufs.d_accept_path))
		m.gdn_bufs.d_accept_path = unsafe { nil }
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
		m.gdn_bufs.slot_gdn_is_i8 = []bool{}
		m.gdn_bufs.slot_gdn_is_ef = []bool{}
	}
	if m.gdn_bufs.ssm_fp8s_base != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.ssm_fp8s_base)
		m.gdn_bufs.ssm_fp8s_base = unsafe { nil }
		m.gdn_bufs.ssm_fp8s_bytes = 0
		m.gdn_bufs.ssm_fp8s_slots = 0
		m.gdn_bufs.base_ssm_fp8s = unsafe { nil }
		m.gdn_bufs.base_ssm_fp8s_scales = unsafe { nil }
		m.gdn_bufs.stage_ssm_fp8s = unsafe { nil }
		m.gdn_bufs.stage_ssm_fp8s_scales = unsafe { nil }
		m.gdn_bufs.slot_gdn_is_fp8s = []bool{}
	}
	if m.kv_bufs.hydragen_scratch != unsafe { nil } {
		cuda.free_device(m.kv_bufs.hydragen_scratch)
		m.kv_bufs.hydragen_scratch = unsafe { nil }
		m.kv_bufs.hydragen_scratch_cap = 0
	}
	m.free_async_attn_state()
	if m.act.lm_head_screen_hi != unsafe { nil } {
		cuda.free_device(voidptr(m.act.lm_head_screen_hi))
		m.act.lm_head_screen_hi = unsafe { nil }
	}
	if m.act.lm_head_screen_sc != unsafe { nil } {
		cuda.free_device(m.act.lm_head_screen_sc)
		m.act.lm_head_screen_sc = unsafe { nil }
	}
	m.act.lm_head_screen_w = unsafe { nil }
	m.act.lm_head_screen_tried = false
	if m.mtp_head.draft_lm32k_w_i8 != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_head.draft_lm32k_w_i8))
		m.mtp_head.draft_lm32k_w_i8 = unsafe { nil }
	}
	if m.mtp_head.draft_lm32k_sc_f16 != unsafe { nil } {
		cuda.free_device(m.mtp_head.draft_lm32k_sc_f16)
		m.mtp_head.draft_lm32k_sc_f16 = unsafe { nil }
	}
	if m.mtp_head.draft_lm32k_ids != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_head.draft_lm32k_ids))
		m.mtp_head.draft_lm32k_ids = unsafe { nil }
	}
	m.mtp_head.draft_lm32k_n = 0
	m.mtp_head.draft_lm32k_lm_w = unsafe { nil }
	m.mtp_head.draft_lm32k_tried = false
	for p in m.mtp_head.d_supp_ids {
		if p != unsafe { nil } {
			cuda.free_device(voidptr(p))
		}
	}
	if m.mtp_head.d_supp_blocks_active != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_head.d_supp_blocks_active))
		m.mtp_head.d_supp_blocks_active = unsafe { nil }
	}
	if m.mtp_head.d_num_supp_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_head.d_num_supp_blocks))
		m.mtp_head.d_num_supp_blocks = unsafe { nil }
	}
	m.mtp_head.supp_active_slot = -1
	m.mtp_head.supp_active_count = -1
	m.mtp_head.d_supp_ids = []&i32{}
	m.mtp_head.supp_ids_host = [][]i32{}
	m.mtp_head.supp_ids_set = []map[i32]bool{}
	m.mtp_head.supp_dirty = []bool{}
	if m.mtp_head.step_graph != unsafe { nil } || m.mtp_head.step_exec != unsafe { nil } {
		cuda.graph_destroy_pair(m.mtp_head.step_graph, m.mtp_head.step_exec)
		m.mtp_head.step_graph = unsafe { nil }
		m.mtp_head.step_exec = unsafe { nil }
		m.mtp_head.step_graph_captured = false
	}
	m.lora_stack.close()
	m.dflash.close()
	if m.loopcd_ref_hidden != unsafe { nil } {
		cuda.free_device(m.loopcd_ref_hidden)
		m.loopcd_ref_hidden = unsafe { nil }
		m.loopcd_ref_cap = 0
	}
	if m.kv_bufs.qsa_idx_k_blocks != unsafe { nil } {
		cuda.free_device(m.kv_bufs.qsa_idx_k_blocks)
		m.kv_bufs.qsa_idx_k_blocks = unsafe { nil }
		m.kv_bufs.qsa_idx_scores = unsafe { nil }
		m.kv_bufs.qsa_idx_recency = unsafe { nil }
		m.kv_bufs.qsa_idx_cap = 0
		m.kv_bufs.qsa_idx_max_blocks = 0
	}
	if m.kv_bufs.specache_codes_2bit != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.specache_codes_2bit))
		m.kv_bufs.specache_codes_2bit = unsafe { nil }
		m.kv_bufs.specache_scale_zero = unsafe { nil }
		m.kv_bufs.specache_scores = unsafe { nil }
		m.kv_bufs.specache_cap_pages = 0
	}
	if m.kv_bufs.photon_fine_k_ring != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_fine_k_ring)
		m.kv_bufs.photon_fine_k_ring = unsafe { nil }
		m.kv_bufs.photon_fine_v_ring = unsafe { nil }
		m.kv_bufs.photon_fine_cap = 0
		m.kv_bufs.photon_tail_cap = 0
	}
	if m.kv_bufs.pillar_ema_scores != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.pillar_ema_scores))
		m.kv_bufs.pillar_ema_scores = unsafe { nil }
		m.kv_bufs.pillar_topk_pages = unsafe { nil }
		m.kv_bufs.pillar_cap_pages = 0
	}
	if m.kv_bufs.srh_head_scores != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.srh_head_scores))
		m.kv_bufs.srh_head_scores = unsafe { nil }
		m.kv_bufs.srh_cap = 0
	}
	if m.d_spec_bucket != unsafe { nil } {
		cuda.free_device(voidptr(m.d_spec_bucket))
		m.d_spec_bucket = unsafe { nil }
		m.d_spec_conf = unsafe { nil }
	}
	if m.d_screen_ids != unsafe { nil } {
		cuda.free_device(voidptr(m.d_screen_ids))
		m.d_screen_ids = unsafe { nil }
		m.d_screen_logits = unsafe { nil }
		m.screen_cap_rows = 0
	}
	if m.d_gdn_unwrite_u != unsafe { nil } {
		cuda.free_device(m.d_gdn_unwrite_u)
		m.d_gdn_unwrite_u = unsafe { nil }
		m.d_gdn_unwrite_v = unsafe { nil }
		m.gdn_unwrite_cap = 0
	}
	if m.d_gdn_bf16_state != unsafe { nil } {
		cuda.free_device(m.d_gdn_bf16_state)
		m.d_gdn_bf16_state = unsafe { nil }
		m.gdn_bf16_cap = 0
	}
	if m.d_lev_probs != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_probs))
		m.d_lev_probs = unsafe { nil }
	}
	if m.d_lev_bonus != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_bonus))
		m.d_lev_bonus = unsafe { nil }
	}
	if m.green_ctx_active {
		_ = cuda.green_ctx_destroy_pair(m.green_decode_stream, m.green_prefill_stream)
		m.green_decode_stream = unsafe { nil }
		m.green_prefill_stream = unsafe { nil }
		m.green_ctx_active = false
	}
	if m.vision_enc != unsafe { nil } {
		m.vision_enc.close()
	}
	m.host_embed.free()
	m.weight_arena.free_all()
	m.graph_runner.destroy()
	m.device_arena.free()
	m.streams.destroy()
}

// ---- D4-13: Two-Pass Single-cudaMalloc VRAMArena (assert_exact_fill) & 64 MiB Chunked WeightArena ----

pub enum VramArenaPass {
	measure
	bind
}

pub struct VramArenaSlice {
pub:
	name   string
	offset u64
	bytes  u64
	align  u64
}

pub struct TwoPassVramArena {
pub mut:
	pass           VramArenaPass = .measure
	cursor         u64
	measured_bytes u64
	base_ptr       voidptr
	slices         []VramArenaSlice
	bind_idx       int
	bound_cursor   u64
	exact_verified bool
}

pub fn new_two_pass_vram_arena() TwoPassVramArena {
	return TwoPassVramArena{
		pass:   .measure
		slices: []VramArenaSlice{}
	}
}

pub fn (mut a TwoPassVramArena) begin_measure() {
	a.pass = .measure
	a.cursor = 0
	a.measured_bytes = 0
	a.base_ptr = unsafe { nil }
	a.slices = []VramArenaSlice{}
	a.bind_idx = 0
	a.bound_cursor = 0
	a.exact_verified = false
}

pub fn (mut a TwoPassVramArena) measure_aligned(name string, bytes u64, align u64) !u64 {
	if a.pass != .measure {
		return error('measure_aligned called outside measure pass for ${name}')
	}
	if bytes == 0 {
		return error('measure_aligned requires bytes > 0 for ${name}')
	}
	eff_align := if align > 0 && (align & (align - 1)) == 0 { align } else { u64(256) }
	off := loader.align_up(a.cursor, eff_align)
	a.cursor = off + bytes
	a.slices << VramArenaSlice{
		name:   name
		offset: off
		bytes:  bytes
		align:  eff_align
	}
	return off
}

pub fn (mut a TwoPassVramArena) finalize_measure() !u64 {
	if a.pass != .measure {
		return error('finalize_measure called outside measure pass')
	}
	a.measured_bytes = loader.align_up(a.cursor, u64(256))
	return a.measured_bytes
}

pub fn (mut a TwoPassVramArena) begin_bind(base_ptr voidptr) ! {
	if a.measured_bytes == 0 && a.slices.len > 0 {
		a.measured_bytes = loader.align_up(a.cursor, u64(256))
	}
	if base_ptr == unsafe { nil } && a.measured_bytes > 0 {
		return error('begin_bind requires non-nil base_ptr for ${a.measured_bytes} B arena')
	}
	a.pass = .bind
	a.base_ptr = base_ptr
	a.bind_idx = 0
	a.bound_cursor = 0
	a.exact_verified = false
}

pub fn (mut a TwoPassVramArena) bind_aligned(name string, bytes u64, align u64) !voidptr {
	if a.pass != .bind {
		return error('bind_aligned called outside bind pass for ${name}')
	}
	if a.bind_idx >= a.slices.len {
		return error('bind_aligned overflow: extra allocation ${name} beyond ${a.slices.len} measured slices')
	}
	eff_align := if align > 0 && (align & (align - 1)) == 0 { align } else { u64(256) }
	expected := a.slices[a.bind_idx]
	off := loader.align_up(a.bound_cursor, eff_align)
	if expected.name != name || expected.bytes != bytes || expected.offset != off {
		return error('bind_aligned drift at slice ${a.bind_idx}: expected (${expected.name}, off=${expected.offset}, len=${expected.bytes}), got (${name}, off=${off}, len=${bytes})')
	}
	a.bound_cursor = off + bytes
	a.bind_idx++
	return unsafe { voidptr(u64(a.base_ptr) + off) }
}

pub fn (mut a TwoPassVramArena) assert_exact_fill() ! {
	if a.pass != .bind {
		return error('assert_exact_fill called before bind pass')
	}
	if a.bind_idx != a.slices.len {
		return error('VRAMArena slice count mismatch: bound ${a.bind_idx} != measured ${a.slices.len}')
	}
	aligned_bound := loader.align_up(a.bound_cursor, u64(256))
	if aligned_bound != a.measured_bytes {
		return error('VRAMArena fill mismatch: bound ${aligned_bound} B != measured ${a.measured_bytes} B')
	}
	a.exact_verified = true
}

pub const default_weight_arena_chunk_bytes = u64(64 * 1024 * 1024)

pub struct WeightArenaChunk {
pub:
	chunk_id int
	capacity u64
	is_gpu   bool
pub mut:
	base_ptr voidptr
	used     u64
}

pub struct ChunkedWeightArena {
pub:
	chunk_bytes u64 = default_weight_arena_chunk_bytes
	align_bytes u64 = 256
	dry_run     bool
pub mut:
	chunks        []WeightArenaChunk
	total_alloced u64
	total_used    u64
	alloc_count   int
}

pub fn new_chunked_weight_arena(chunk_bytes u64, dry_run bool) ChunkedWeightArena {
	cb := if chunk_bytes >= 4096 { chunk_bytes } else { default_weight_arena_chunk_bytes }
	return ChunkedWeightArena{
		chunk_bytes: cb
		align_bytes: 256
		dry_run:     dry_run
		chunks:      []WeightArenaChunk{}
	}
}

pub fn (mut wa ChunkedWeightArena) alloc(bytes u64) !(int, u64, voidptr) {
	if bytes == 0 {
		return error('ChunkedWeightArena.alloc requires bytes > 0')
	}
	// Try fitting into the active (last) chunk first.
	if wa.chunks.len > 0 {
		last_idx := wa.chunks.len - 1
		off := loader.align_up(wa.chunks[last_idx].used, wa.align_bytes)
		if off + bytes <= wa.chunks[last_idx].capacity {
			wa.chunks[last_idx].used = off + bytes
			wa.total_used += bytes
			wa.alloc_count++
			ptr := unsafe { voidptr(u64(wa.chunks[last_idx].base_ptr) + off) }
			return last_idx, off, ptr
		}
	}
	// Allocate a new chunk (at least chunk_bytes, or aligned bytes for oversized tensors).
	cap_bytes := if bytes > wa.chunk_bytes { loader.align_up(bytes, wa.align_bytes) } else { wa.chunk_bytes }
	cid := wa.chunks.len
	mut base := voidptr(unsafe { nil })
	mut is_gpu := false
	if wa.dry_run || !cuda.is_cuda_enabled() {
		// Deterministic synthetic non-nil virtual address in dry-run/CPU mode.
		base = unsafe { voidptr(u64(0x10000000) + u64(cid) * u64(0x10000000)) }
	} else {
		base = cuda.malloc_device(cap_bytes)!
		is_gpu = true
	}
	wa.chunks << WeightArenaChunk{
		chunk_id: cid
		capacity: cap_bytes
		is_gpu:   is_gpu
		base_ptr: base
		used:     bytes
	}
	wa.total_alloced += cap_bytes
	wa.total_used += bytes
	wa.alloc_count++
	return cid, u64(0), base
}

pub fn (wa &ChunkedWeightArena) utilization() f64 {
	if wa.total_alloced == 0 {
		return 0.0
	}
	return f64(wa.total_used) / f64(wa.total_alloced)
}

pub fn (mut wa ChunkedWeightArena) free_all() {
	for i := 0; i < wa.chunks.len; i++ {
		if wa.chunks[i].is_gpu && wa.chunks[i].base_ptr != unsafe { nil } {
			cuda.free_device(wa.chunks[i].base_ptr)
		}
		wa.chunks[i].base_ptr = unsafe { nil }
		wa.chunks[i].used = 0
	}
	wa.chunks.clear()
	wa.total_alloced = 0
	wa.total_used = 0
	wa.alloc_count = 0
}
