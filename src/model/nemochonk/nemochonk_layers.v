// NemoChonk single-layer execution across GDP, DSA, dense FFN, and MoE blocks.
module nemochonk

import cuda
import loader.manifest
import math

@[unsafe]
fn (m &NemoChonkEngine) nc_spec_read_params(spec &manifest.LayerSpec) (&f32, voidptr) {
	lw := m.nc.weights.layers[spec.weight_layer_idx]
	if spec.has_gdp || spec.has_dsa {
		return lw.attn_conn.read_logit, lw.attention_norm
	}
	if spec.has_dense_ffn || spec.has_moe {
		return lw.ffn_conn.read_logit, lw.ffn_norm
	}
	return unsafe { nil }, unsafe { nil }
}

fn (mut m NemoChonkEngine) run_nemochonk_layer(spec &manifest.LayerSpec, rows i32, slot_ids []int, stride i32, use_dpos bool, record_verify bool, record_proj_keep bool, skip_read bool, next_read_logit &f32, next_norm_w voidptr, stream cuda.Stream) ! {
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	num_res := i32(if cfg.wide_residual_num_residuals > 0 {
		cfg.wide_residual_num_residuals
	} else {
		3
	})
	max_forget := if cfg.wide_residual_max_forget > 0.0 {
		cfg.wide_residual_max_forget
	} else {
		f32(0.5)
	}
	rms_eps := if cfg.rms_norm_eps > 0.0 { cfg.rms_norm_eps } else { f32(1e-5) }
	clamp_scale := if cfg.squared_relu_tanh_clamp_scale > 0.0 {
		cfg.squared_relu_tanh_clamp_scale
	} else {
		f32(25.0)
	}
	lw := m.nc.weights.layers[spec.weight_layer_idx]
	bsz := slot_ids.len

	if spec.has_gdp {
		gdp_hv := i32(if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 })
		gdp_dk := i32(if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 })
		gdp_dv := i32(if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 })
		n_hh := i32(if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 })
		if !skip_read {
			nc_check(cuda.nc_wide_res_read_rmsnorm_f16(m.nc.scratch.wide_res_state, lw.attn_conn.read_logit,
				lw.attention_norm, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_read_rmsnorm_f16(gdp)')!
			if m.nc.telemetry.prof.active {
				m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
			}
		}
		gdp_q_dim := gdp_hv * gdp_dk
		gdp_k_dim := gdp_hv * n_hh * gdp_dk
		gdp_v_dim := gdp_hv * n_hh * gdp_dv
		gdp_g_dim := gdp_hv * gdp_dv
		if rows >= 1 && rows <= 8 && (h & 127) == 0 && nc_is_gemv_4b6b(&lw.gdp_wq, h, gdp_q_dim)
			&& nc_is_gemv_4b6b(&lw.gdp_wk, h, gdp_k_dim) && nc_is_gemv_4b6b(&lw.gdp_wv, h, gdp_v_dim)
			&& nc_is_gemv_4b6b(&lw.gdp_wo_gate, h, gdp_g_dim) {
			if lw.gdp_wq.suh == lw.gdp_wk.suh && lw.gdp_wq.suh == lw.gdp_wv.suh
				&& lw.gdp_wq.suh == lw.gdp_wo_gate.suh {
				nc_check(cuda.nc_gemv_4b6b_qkvgate_f16(m.nc.scratch.norm_buf, lw.gdp_wq.suh,
					lw.gdp_wq.w, lw.gdp_wq.svh, m.nc.scratch.q_buf, gdp_q_dim, i32(lw.gdp_wq.bpw),
					lw.gdp_wk.w, lw.gdp_wk.svh, m.nc.scratch.k_buf, gdp_k_dim, i32(lw.gdp_wk.bpw),
					lw.gdp_wv.w, lw.gdp_wv.svh, m.nc.scratch.v_buf, gdp_v_dim, i32(lw.gdp_wv.bpw),
					lw.gdp_wo_gate.w, lw.gdp_wo_gate.svh, m.nc.scratch.gdp_gate_buf, gdp_g_dim,
					i32(lw.gdp_wo_gate.bpw), unsafe { nil }, rows, h, stream),
					'nc_gemv_4b6b_qkvgate_f16(gdp_qkvo)')!
			} else {
				projs := [nc_make_gemv_proj(&lw.gdp_wq, m.nc.scratch.q_buf, gdp_q_dim),
					nc_make_gemv_proj(&lw.gdp_wk, m.nc.scratch.k_buf, gdp_k_dim),
					nc_make_gemv_proj(&lw.gdp_wv, m.nc.scratch.v_buf, gdp_v_dim),
					nc_make_gemv_proj(&lw.gdp_wo_gate, m.nc.scratch.gdp_gate_buf, gdp_g_dim)]
				nc_check(cuda.nc_gemv_4b6b_fused_f16(m.nc.scratch.norm_buf, &projs[0], 4, rows, h, 0, stream),
					'nc_gemv_4b6b_fused_f16(gdp_qkvo)')!
			}
		} else {
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.gdp_wq, m.nc.scratch.q_buf, m.nc.scratch.exl3_work_x, rows, h,
				gdp_q_dim, stream), 'nc_linear_proj(gdp_wq)')!
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.gdp_wk, m.nc.scratch.k_buf, m.nc.scratch.exl3_work_x, rows, h,
				gdp_k_dim, stream), 'nc_linear_proj(gdp_wk)')!
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.gdp_wv, m.nc.scratch.v_buf, m.nc.scratch.exl3_work_x, rows, h,
				gdp_v_dim, stream), 'nc_linear_proj(gdp_wv)')!
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.gdp_wo_gate, m.nc.scratch.gdp_gate_buf,
				m.nc.scratch.exl3_work_x, rows, h, gdp_g_dim, stream), 'nc_linear_proj(gdp_wo_gate)')!
		}
		if rows >= 1 && rows <= 8 && !lw.gdp_w_decay.is_exl3 && lw.gdp_w_decay.sc == unsafe { nil }
			&& !lw.gdp_w_beta.is_exl3 && lw.gdp_w_beta.sc == unsafe { nil } {
			nc_check(cuda.nc_gemv_dense_pair_f16(m.nc.scratch.norm_buf, lw.gdp_w_decay.w, m.nc.scratch.gdp_decay_buf,
				gdp_hv, lw.gdp_w_beta.w, m.nc.scratch.gdp_beta_buf, gdp_hv * n_hh, rows, h, stream),
				'nc_gemv_dense_pair_f16(gdp_decay_beta)')!
		} else {
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.gdp_w_decay, m.nc.scratch.gdp_decay_buf, m.nc.scratch.exl3_work_x,
				rows, h, gdp_hv, stream), 'nc_linear_proj(gdp_w_decay)')!
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.gdp_w_beta, m.nc.scratch.gdp_beta_buf, m.nc.scratch.exl3_work_x,
				rows, h, gdp_hv * n_hh, stream), 'nc_linear_proj(gdp_w_beta)')!
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.gdp_proj_ms += m.nc.telemetry.prof.tick(stream)!
		}
		gidx := spec.gdp_layer_idx
		if stride == 1 && use_dpos {
			nc_check(cuda.nc_gdp_step_batched_f16(m.nc.scratch.q_buf, m.nc.scratch.k_buf, m.nc.scratch.v_buf,
				m.nc.scratch.gdp_beta_buf, m.nc.scratch.gdp_decay_buf, m.nc.scratch.gdp_gate_buf, lw.gdp_q_conv1d,
				lw.gdp_k_conv1d, lw.gdp_v_conv1d, lw.gdp_a_log, lw.gdp_dt_bias, lw.gdp_o_norm,
				m.nc.gdp.d_gdp_conv_q_ptrs[gidx], m.nc.gdp.d_gdp_conv_k_ptrs[gidx],
				m.nc.gdp.d_gdp_conv_v_ptrs[gidx], m.nc.gdp.d_gdp_ssm_ptrs[gidx], m.nc.scratch.attn_out_buf,
				m.nc.io.d_slot_ids, i32(bsz), gdp_hv, gdp_dk, gdp_dv, stream),
				'nc_gdp_step_batched_f16')!
		} else if record_verify && use_dpos && stride > 1 && stride <= 8 {
			if bsz == 1 {
				nc_check(cuda.nc_gdp_step_verify_dpos_f16(m.nc.scratch.q_buf, m.nc.scratch.k_buf, m.nc.scratch.v_buf,
					m.nc.scratch.gdp_beta_buf, m.nc.scratch.gdp_decay_buf, m.nc.scratch.gdp_gate_buf, lw.gdp_q_conv1d,
					lw.gdp_k_conv1d, lw.gdp_v_conv1d, lw.gdp_a_log, lw.gdp_dt_bias, lw.gdp_o_norm,
					m.nc.gdp.d_gdp_conv_q_ptrs[gidx], m.nc.gdp.d_gdp_conv_k_ptrs[gidx],
					m.nc.gdp.d_gdp_conv_v_ptrs[gidx], m.nc.gdp.d_gdp_ssm_ptrs[gidx],
					m.nc.gdp.d_verify_gdp_conv_q_ptrs[gidx], m.nc.gdp.d_verify_gdp_conv_k_ptrs[gidx],
					m.nc.gdp.d_verify_gdp_conv_v_ptrs[gidx], m.nc.gdp.d_verify_gdp_ssm_ptrs[gidx],
					m.nc.scratch.attn_out_buf, m.nc.io.d_slot_ids, stride, gdp_hv, gdp_dk, gdp_dv, stream),
					'nc_gdp_step_verify_dpos_f16')!
			} else {
				slot_id_stride := i32(1)
				nc_check(cuda.nc_gdp_step_verify_dpos_batched_f16(m.nc.scratch.q_buf, m.nc.scratch.k_buf,
					m.nc.scratch.v_buf, m.nc.scratch.gdp_beta_buf, m.nc.scratch.gdp_decay_buf, m.nc.scratch.gdp_gate_buf,
					lw.gdp_q_conv1d, lw.gdp_k_conv1d, lw.gdp_v_conv1d, lw.gdp_a_log, lw.gdp_dt_bias,
					lw.gdp_o_norm, m.nc.gdp.d_gdp_conv_q_ptrs[gidx], m.nc.gdp.d_gdp_conv_k_ptrs[gidx],
					m.nc.gdp.d_gdp_conv_v_ptrs[gidx], m.nc.gdp.d_gdp_ssm_ptrs[gidx],
					m.nc.gdp.d_verify_gdp_conv_q_ptrs[gidx], m.nc.gdp.d_verify_gdp_conv_k_ptrs[gidx],
					m.nc.gdp.d_verify_gdp_conv_v_ptrs[gidx], m.nc.gdp.d_verify_gdp_ssm_ptrs[gidx],
					m.nc.scratch.attn_out_buf, m.nc.io.d_slot_ids, i32(bsz), slot_id_stride, stride, gdp_hv,
					gdp_dk, gdp_dv, stream), 'nc_gdp_step_verify_dpos_batched_f16')!
			}
		} else if record_verify && bsz == 1 && stride > 1 && stride <= 8 {
			sid := slot_ids[0]
			gdp_q_row_bytes := u64(gdp_q_dim) * 2
			gdp_k_row_bytes := u64(gdp_k_dim) * 2
			gdp_v_row_bytes := u64(gdp_v_dim) * 2
			gdp_g_row_bytes := u64(gdp_g_dim) * 2
			gdp_decay_row_bytes := u64(gdp_hv) * 2
			gdp_beta_row_bytes := u64(gdp_hv) * u64(n_hh) * 2
			gdp_k := i32(if cfg.gdp_conv_kernel_size > 0 { cfg.gdp_conv_kernel_size } else { 4 })
			conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_k) * 2
			conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(gdp_k) * 2
			conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(gdp_k) * 2
			ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
			for t := 0; t < int(stride); t++ {
				row_off := u64(t)
				q_ptr := unsafe { voidptr(u64(m.nc.scratch.q_buf) + row_off * gdp_q_row_bytes) }
				k_ptr := unsafe { voidptr(u64(m.nc.scratch.k_buf) + row_off * gdp_k_row_bytes) }
				v_ptr := unsafe { voidptr(u64(m.nc.scratch.v_buf) + row_off * gdp_v_row_bytes) }
				beta_ptr := unsafe { voidptr(u64(m.nc.scratch.gdp_beta_buf) + row_off * gdp_beta_row_bytes) }
				decay_ptr := unsafe { voidptr(u64(m.nc.scratch.gdp_decay_buf) + row_off * gdp_decay_row_bytes) }
				gate_ptr := unsafe { voidptr(u64(m.nc.scratch.gdp_gate_buf) + row_off * gdp_g_row_bytes) }
				out_ptr := unsafe { voidptr(u64(m.nc.scratch.attn_out_buf) + row_off * gdp_g_row_bytes) }
				nc_check(cuda.nc_gdp_step_f16(q_ptr, k_ptr, v_ptr, beta_ptr, decay_ptr, gate_ptr,
					lw.gdp_q_conv1d, lw.gdp_k_conv1d, lw.gdp_v_conv1d, lw.gdp_a_log, lw.gdp_dt_bias,
					lw.gdp_o_norm, m.nc.gdp.gdp_conv_q[sid][gidx], m.nc.gdp.gdp_conv_k[sid][gidx],
					m.nc.gdp.gdp_conv_v[sid][gidx], m.nc.gdp.gdp_ssm_state[sid][gidx], out_ptr, 1, 1,
					gdp_hv, gdp_dk, gdp_dv, stream), 'nc_gdp_step_f16(verify)')!
				nc_check(cuda.memcpy_async(m.nc.slots.verify_gdp_conv_q[sid][t][gidx],
					m.nc.gdp.gdp_conv_q[sid][gidx], conv_q_bytes, cuda.cuda_memcpy_device_to_device,
					stream), 'verify_ckpt(gdp_conv_q)')!
				nc_check(cuda.memcpy_async(m.nc.slots.verify_gdp_conv_k[sid][t][gidx],
					m.nc.gdp.gdp_conv_k[sid][gidx], conv_k_bytes, cuda.cuda_memcpy_device_to_device,
					stream), 'verify_ckpt(gdp_conv_k)')!
				nc_check(cuda.memcpy_async(m.nc.slots.verify_gdp_conv_v[sid][t][gidx],
					m.nc.gdp.gdp_conv_v[sid][gidx], conv_v_bytes, cuda.cuda_memcpy_device_to_device,
					stream), 'verify_ckpt(gdp_conv_v)')!
				nc_check(cuda.memcpy_async(voidptr(m.nc.slots.verify_gdp_ssm_state[sid][t][gidx]),
					voidptr(m.nc.gdp.gdp_ssm_state[sid][gidx]), ssm_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'verify_ckpt(gdp_ssm_state)')!
			}
		} else {
			gdp_q_row_bytes := u64(gdp_q_dim) * 2
			gdp_k_row_bytes := u64(gdp_k_dim) * 2
			gdp_v_row_bytes := u64(gdp_v_dim) * 2
			gdp_g_row_bytes := u64(gdp_g_dim) * 2
			gdp_decay_row_bytes := u64(gdp_hv) * 2
			gdp_beta_row_bytes := u64(gdp_hv) * u64(n_hh) * 2
			for b := 0; b < bsz; b++ {
				sid := slot_ids[b]
				row_off := u64(b) * u64(stride)
				q_ptr := unsafe { voidptr(u64(m.nc.scratch.q_buf) + row_off * gdp_q_row_bytes) }
				k_ptr := unsafe { voidptr(u64(m.nc.scratch.k_buf) + row_off * gdp_k_row_bytes) }
				v_ptr := unsafe { voidptr(u64(m.nc.scratch.v_buf) + row_off * gdp_v_row_bytes) }
				beta_ptr := unsafe { voidptr(u64(m.nc.scratch.gdp_beta_buf) + row_off * gdp_beta_row_bytes) }
				decay_ptr := unsafe { voidptr(u64(m.nc.scratch.gdp_decay_buf) + row_off * gdp_decay_row_bytes) }
				gate_ptr := unsafe { voidptr(u64(m.nc.scratch.gdp_gate_buf) + row_off * gdp_g_row_bytes) }
				out_ptr := unsafe { voidptr(u64(m.nc.scratch.attn_out_buf) + row_off * gdp_g_row_bytes) }
				if record_proj_keep && bsz == 1 && stride > 1 && stride <= nc_proj_keep_max_stride {
					m.save_nemochonk_proj_keep_gdp(sid, gidx, stride, gdp_hv, gdp_dk, gdp_dv, n_hh,
						stream)!
				}
				nc_check(cuda.nc_gdp_step_f16(q_ptr, k_ptr, v_ptr, beta_ptr, decay_ptr, gate_ptr,
					lw.gdp_q_conv1d, lw.gdp_k_conv1d, lw.gdp_v_conv1d, lw.gdp_a_log, lw.gdp_dt_bias,
					lw.gdp_o_norm, m.nc.gdp.gdp_conv_q[sid][gidx], m.nc.gdp.gdp_conv_k[sid][gidx],
					m.nc.gdp.gdp_conv_v[sid][gidx], m.nc.gdp.gdp_ssm_state[sid][gidx], out_ptr, 1, stride,
					gdp_hv, gdp_dk, gdp_dv, stream), 'nc_gdp_step_f16')!
			}
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.gdp_step_ms += m.nc.telemetry.prof.tick(stream)!
		}
		nc_check(nc_linear_proj(m.nc.scratch.attn_out_buf, &lw.gdp_wo, m.nc.scratch.sub_out_buf, m.nc.scratch.exl3_work_x,
			rows, gdp_hv * gdp_dv, h, stream), 'nc_linear_proj(gdp_wo)')!
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.gdp_proj_ms += m.nc.telemetry.prof.tick(stream)!
		}
		if lw.shortcut_moe_reader_logit != unsafe { nil }
			&& lw.shortcut_moe_pre_norm != unsafe { nil } {
			has_next := next_read_logit != unsafe { nil } && next_norm_w != unsafe { nil }
			nr := if has_next { next_read_logit } else { unsafe { &f32(nil) } }
			nn := if has_next { next_norm_w } else { unsafe { nil } }
			no := if has_next { m.nc.scratch.norm_buf } else { unsafe { nil } }
			nc_check(cuda.nc_wide_res_write_read_shortcut_rmsnorm_f16(m.nc.scratch.wide_res_state,
				m.nc.scratch.sub_out_buf, lw.attn_conn.write_logit, lw.attn_conn.retention_logit,
				max_forget, lw.shortcut_moe_reader_logit, lw.shortcut_moe_pre_norm,
				m.nc.scratch.shortcut_norm_buf, nr, nn, no, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_write_read_shortcut_rmsnorm_f16(gdp)')!
		} else if next_read_logit != unsafe { nil } && next_norm_w != unsafe { nil } {
			nc_check(cuda.nc_wide_res_write_read_rmsnorm_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf,
				lw.attn_conn.write_logit, lw.attn_conn.retention_logit, max_forget, next_read_logit,
				next_norm_w, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_write_read_rmsnorm_f16(gdp)')!
		} else {
			nc_check(cuda.nc_wide_res_write_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf, lw.attn_conn.write_logit,
				lw.attn_conn.retention_logit, max_forget, rows, num_res, h, stream),
				'nc_wide_res_write_f16(gdp)')!
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
		}
		return
	}

	if spec.has_dsa {
		q_heads := i32(if cfg.num_attention_heads > 0 { cfg.num_attention_heads } else { 32 })
		kv_heads := i32(if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 })
		hd := i32(if cfg.head_dim > 0 { cfg.head_dim } else { 256 })
		dsa_nh := i32(if cfg.dsa_n_heads > 0 { cfg.dsa_n_heads } else { 16 })
		dsa_hd := i32(if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 })
		dsa_topk := i32(if cfg.dsa_topk > 0 { cfg.dsa_topk } else { 2048 })
		dsa_eps := if cfg.dsa_norm_eps > 0.0 { cfg.dsa_norm_eps } else { rms_eps }
		kv_idx := spec.kv_layer_idx

		if !skip_read {
			nc_check(cuda.nc_wide_res_read_rmsnorm_f16(m.nc.scratch.wide_res_state, lw.attn_conn.read_logit,
				lw.attention_norm, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_read_rmsnorm_f16(dsa)')!
			if m.nc.telemetry.prof.active {
				m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
			}
		}
		// NoPE MQA projections (head_dim=256, no RoPE)
		dsa_q_dim := q_heads * hd
		dsa_kv_dim := kv_heads * hd
		mut idx_wk_fused := false
		if rows >= 1 && rows <= 8 && (h & 127) == 0 && nc_is_gemv_4b6b(&lw.dsa_wq, h, dsa_q_dim)
			&& nc_is_gemv_4b6b(&lw.dsa_wk, h, dsa_kv_dim) && nc_is_gemv_4b6b(&lw.dsa_wv, h, dsa_kv_dim) {
			if lw.dsa_idx_wk.w != unsafe { nil } && nc_is_gemv_4b6b(&lw.dsa_idx_wk, h, dsa_hd) {
				projs := [nc_make_gemv_proj(&lw.dsa_wq, m.nc.scratch.q_buf, dsa_q_dim),
					nc_make_gemv_proj(&lw.dsa_wk, m.nc.scratch.k_buf, dsa_kv_dim),
					nc_make_gemv_proj(&lw.dsa_wv, m.nc.scratch.v_buf, dsa_kv_dim),
					nc_make_gemv_proj(&lw.dsa_idx_wk, m.nc.scratch.idx_k_buf, dsa_hd)]
				nc_check(cuda.nc_gemv_4b6b_fused_f16(m.nc.scratch.norm_buf, &projs[0], 4, rows, h, 0, stream),
					'nc_gemv_4b6b_fused_f16(dsa_qkv_idxk)')!
				idx_wk_fused = true
			} else {
				projs := [nc_make_gemv_proj(&lw.dsa_wq, m.nc.scratch.q_buf, dsa_q_dim),
					nc_make_gemv_proj(&lw.dsa_wk, m.nc.scratch.k_buf, dsa_kv_dim),
					nc_make_gemv_proj(&lw.dsa_wv, m.nc.scratch.v_buf, dsa_kv_dim)]
				nc_check(cuda.nc_gemv_4b6b_fused_f16(m.nc.scratch.norm_buf, &projs[0], 3, rows, h, 0, stream),
					'nc_gemv_4b6b_fused_f16(dsa_qkv)')!
			}
		} else {
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.dsa_wq, m.nc.scratch.q_buf, m.nc.scratch.exl3_work_x, rows, h,
				dsa_q_dim, stream), 'nc_linear_proj(dsa_wq)')!
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.dsa_wk, m.nc.scratch.k_buf, m.nc.scratch.exl3_work_x, rows, h,
				dsa_kv_dim, stream), 'nc_linear_proj(dsa_wk)')!
			nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.dsa_wv, m.nc.scratch.v_buf, m.nc.scratch.exl3_work_x, rows, h,
				dsa_kv_dim, stream), 'nc_linear_proj(dsa_wv)')!
		}

		kv_row_bytes := u64(dsa_kv_dim) * 2
		if !use_dpos && !m.nc.dsa.dsa_use_fp8 {
			for b := 0; b < bsz; b++ {
				sid := slot_ids[b]
				pos := i32(m.nc.dsa.dsa_kv_lens[sid])
				row_off := u64(b) * u64(stride)
				src_k := unsafe { voidptr(u64(m.nc.scratch.k_buf) + row_off * kv_row_bytes) }
				src_v := unsafe { voidptr(u64(m.nc.scratch.v_buf) + row_off * kv_row_bytes) }
				dst_k := unsafe { voidptr(u64(m.nc.dsa.dsa_k_cache[sid][kv_idx]) + u64(pos) * kv_row_bytes) }
				dst_v := unsafe { voidptr(u64(m.nc.dsa.dsa_v_cache[sid][kv_idx]) + u64(pos) * kv_row_bytes) }
				nc_check(cuda.memcpy_async(dst_k, src_k, u64(stride) * kv_row_bytes, 3, stream),
					'memcpy_async(dsa_k_cache)')!
				nc_check(cuda.memcpy_async(dst_v, src_v, u64(stride) * kv_row_bytes, 3, stream),
					'memcpy_async(dsa_v_cache)')!
			}
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.dsa_proj_ms += m.nc.telemetry.prof.tick(stream)!
		}

		// DSA indexer (LayerNorm with bias + TopK)
		if lw.dsa_idx_wq_b.w != unsafe { nil } && lw.dsa_idx_wk.w != unsafe { nil } {
			mut q_in_ptr := m.nc.scratch.norm_buf
			if lw.dsa_idx_q_input_norm != unsafe { nil } {
				if lw.dsa_idx_q_input_norm_b != unsafe { nil } {
					nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.norm_buf, lw.dsa_idx_q_input_norm,
						lw.dsa_idx_q_input_norm_b, m.nc.scratch.ffn_h_buf, rows, h, dsa_eps, stream),
						'nc_layernorm_bias_f16(dsa_idx_q_input_norm)')!
				} else {
					nc_check(cuda.rmsnorm_f16(m.nc.scratch.norm_buf, lw.dsa_idx_q_input_norm, unsafe { nil },
						m.nc.scratch.ffn_h_buf, rows, h, dsa_eps, 0, 0, stream),
						'rmsnorm_f16(dsa_idx_q_input_norm)')!
				}
				q_in_ptr = m.nc.scratch.ffn_h_buf
			}
			nc_check(nc_linear_proj(q_in_ptr, &lw.dsa_idx_wq_b, m.nc.scratch.idx_q_buf, m.nc.scratch.exl3_work_x,
				rows, h, dsa_nh * dsa_hd, stream), 'nc_linear_proj(dsa_idx_wq_b)')!
			if !idx_wk_fused && rows >= 1 && rows <= 8
				&& !lw.dsa_idx_wk.is_exl3 && lw.dsa_idx_wk.sc == unsafe { nil }
				&& lw.dsa_idx_weights_proj.w != unsafe { nil }
				&& !lw.dsa_idx_weights_proj.is_exl3 && lw.dsa_idx_weights_proj.sc == unsafe { nil } {
				nc_check(cuda.nc_gemv_dense_pair_f16(m.nc.scratch.norm_buf, lw.dsa_idx_wk.w, m.nc.scratch.idx_k_buf,
					dsa_hd, lw.dsa_idx_weights_proj.w, m.nc.scratch.idx_w_buf, dsa_nh, rows, h, stream),
					'nc_gemv_dense_pair_f16(dsa_idx_wk_wproj)')!
				if lw.dsa_idx_k_norm_w != unsafe { nil } {
					nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.idx_k_buf, lw.dsa_idx_k_norm_w,
						lw.dsa_idx_k_norm_b, m.nc.scratch.idx_k_buf, rows, dsa_hd, dsa_eps, stream),
						'nc_layernorm_bias_f16(dsa_idx_k_norm)')!
				}
			} else {
				if !idx_wk_fused {
					nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.dsa_idx_wk, m.nc.scratch.idx_k_buf,
						m.nc.scratch.exl3_work_x, rows, h, dsa_hd, stream), 'nc_linear_proj(dsa_idx_wk)')!
				}
				if lw.dsa_idx_k_norm_w != unsafe { nil } {
					nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.idx_k_buf, lw.dsa_idx_k_norm_w,
						lw.dsa_idx_k_norm_b, m.nc.scratch.idx_k_buf, rows, dsa_hd, dsa_eps, stream),
						'nc_layernorm_bias_f16(dsa_idx_k_norm)')!
				}
				if lw.dsa_idx_weights_proj.w == unsafe { nil } {
					return error('nemochonk DSA indexer missing dsa_idx_weights_proj.w')
				}
				nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.dsa_idx_weights_proj, m.nc.scratch.idx_w_buf,
					m.nc.scratch.exl3_work_x, rows, h, dsa_nh, stream),
					'nc_linear_proj(dsa_idx_weights_proj)')!
			}
			if use_dpos {
				if m.nc.dsa.dsa_use_fp8 {
					nc_check(cuda.nc_dsa_kv_append_batched_dpos_fp8(m.nc.scratch.k_buf, m.nc.scratch.v_buf,
						m.nc.scratch.idx_k_buf, m.nc.dsa.d_dsa_k_ptrs[kv_idx], m.nc.dsa.d_dsa_k_scale_ptrs[kv_idx],
						m.nc.dsa.d_dsa_v_ptrs[kv_idx], m.nc.dsa.d_dsa_v_scale_ptrs[kv_idx],
						m.nc.dsa.d_dsa_idx_k_ptrs[kv_idx], m.nc.dsa.d_dsa_idx_k_scale_ptrs[kv_idx],
						m.nc.io.d_slot_ids, m.nc.io.d_positions, rows, kv_heads, hd, dsa_hd,
						i32(m.nc.dsa.dsa_kv_cap), stream), 'nc_dsa_kv_append_batched_dpos_fp8')!
					nc_check(cuda.nc_dsa_indexer_topk_batched_dpos_fp8(m.nc.scratch.idx_q_buf,
						m.nc.dsa.d_dsa_idx_k_ptrs[kv_idx], m.nc.dsa.d_dsa_idx_k_scale_ptrs[kv_idx],
						m.nc.scratch.idx_w_buf, m.nc.scratch.idx_topk_buf, m.nc.io.d_slot_ids, m.nc.io.d_positions,
						rows, dsa_nh, dsa_hd, dsa_topk, stream),
						'nc_dsa_indexer_topk_batched_dpos_fp8')!
				} else {
					nc_check(cuda.nc_dsa_kv_append_batched_dpos_f16(m.nc.scratch.k_buf, m.nc.scratch.v_buf,
						m.nc.scratch.idx_k_buf, m.nc.dsa.d_dsa_k_ptrs[kv_idx], m.nc.dsa.d_dsa_v_ptrs[kv_idx],
						m.nc.dsa.d_dsa_idx_k_ptrs[kv_idx], m.nc.io.d_slot_ids, m.nc.io.d_positions, rows,
						dsa_kv_dim, dsa_hd, i32(m.nc.dsa.dsa_kv_cap), stream),
						'nc_dsa_kv_append_batched_dpos_f16')!
					nc_check(cuda.nc_dsa_indexer_topk_batched_dpos_f16(m.nc.scratch.idx_q_buf,
						m.nc.dsa.d_dsa_idx_k_ptrs[kv_idx], m.nc.scratch.idx_w_buf, m.nc.scratch.idx_topk_buf,
						m.nc.io.d_slot_ids, m.nc.io.d_positions, rows, dsa_nh, dsa_hd, dsa_topk,
						stream), 'nc_dsa_indexer_topk_batched_dpos_f16')!
				}
			} else {
				idx_k_row_bytes := u64(dsa_hd) * 2
				idx_q_row_bytes := u64(dsa_nh * dsa_hd) * 2
				idx_w_row_bytes := u64(dsa_nh) * 2
				for b := 0; b < bsz; b++ {
					sid := slot_ids[b]
					pos := i32(m.nc.dsa.dsa_kv_lens[sid])
					kv_len := pos + stride
					row_off := u64(b) * u64(stride)
					src_ik := unsafe { voidptr(u64(m.nc.scratch.idx_k_buf) + row_off * idx_k_row_bytes) }
					iq_ptr := unsafe { voidptr(u64(m.nc.scratch.idx_q_buf) + row_off * idx_q_row_bytes) }
					iw_ptr := unsafe { voidptr(u64(m.nc.scratch.idx_w_buf) + row_off * idx_w_row_bytes) }
					topk_ptr := unsafe { &i32(u64(m.nc.scratch.idx_topk_buf) + row_off * u64(dsa_topk) * 4) }
					if m.nc.dsa.dsa_use_fp8 {
						src_k := unsafe { voidptr(u64(m.nc.scratch.k_buf) + row_off * kv_row_bytes) }
						src_v := unsafe { voidptr(u64(m.nc.scratch.v_buf) + row_off * kv_row_bytes) }
						nc_check(cuda.nc_dsa_kv_quant_append_fp8(src_k, src_v, src_ik,
							m.nc.dsa.dsa_k_cache[sid][kv_idx],
							unsafe { &f32(m.nc.dsa.dsa_k_scale[sid][kv_idx]) },
							m.nc.dsa.dsa_v_cache[sid][kv_idx],
							unsafe { &f32(m.nc.dsa.dsa_v_scale[sid][kv_idx]) },
							m.nc.dsa.dsa_idx_k_cache[sid][kv_idx],
							unsafe { &f32(m.nc.dsa.dsa_idx_k_scale[sid][kv_idx]) },
							stride, pos, kv_heads, hd, dsa_hd, i32(m.nc.dsa.dsa_slot_caps[sid]),
							stream), 'nc_dsa_kv_quant_append_fp8')!
						nc_check(cuda.nc_dsa_indexer_topk_fp8(iq_ptr,
							m.nc.dsa.dsa_idx_k_cache[sid][kv_idx],
							unsafe { &f32(m.nc.dsa.dsa_idx_k_scale[sid][kv_idx]) },
							iw_ptr, topk_ptr, stride, kv_len, pos, dsa_nh, dsa_hd, dsa_topk,
							stream), 'nc_dsa_indexer_topk_fp8')!
					} else {
						dst_ik := unsafe { voidptr(u64(m.nc.dsa.dsa_idx_k_cache[sid][kv_idx]) + u64(pos) * idx_k_row_bytes) }
						nc_check(cuda.memcpy_async(dst_ik, src_ik, u64(stride) * idx_k_row_bytes, 3, stream),
							'memcpy_async(dsa_idx_k_cache)')!
						nc_check(cuda.nc_dsa_indexer_topk_f16(iq_ptr, m.nc.dsa.dsa_idx_k_cache[sid][kv_idx],
							iw_ptr, topk_ptr, stride, kv_len, pos, dsa_nh, dsa_hd, dsa_topk, stream),
							'nc_dsa_indexer_topk_f16')!
					}
				}
			}
			if m.nc.telemetry.prof.active {
				m.nc.telemetry.prof.dsa_idx_ms += m.nc.telemetry.prof.tick(stream)!
			}
		} else if use_dpos {
			if m.nc.dsa.dsa_use_fp8 {
				nc_check(cuda.nc_dsa_kv_append_batched_dpos_fp8(m.nc.scratch.k_buf, m.nc.scratch.v_buf,
					unsafe { nil }, m.nc.dsa.d_dsa_k_ptrs[kv_idx], m.nc.dsa.d_dsa_k_scale_ptrs[kv_idx],
					m.nc.dsa.d_dsa_v_ptrs[kv_idx], m.nc.dsa.d_dsa_v_scale_ptrs[kv_idx], unsafe { nil },
					unsafe { nil }, m.nc.io.d_slot_ids, m.nc.io.d_positions, rows, kv_heads, hd, 0,
					i32(m.nc.dsa.dsa_kv_cap), stream), 'nc_dsa_kv_append_batched_dpos_fp8')!
			} else {
				nc_check(cuda.nc_dsa_kv_append_batched_dpos_f16(m.nc.scratch.k_buf, m.nc.scratch.v_buf, unsafe { nil },
					m.nc.dsa.d_dsa_k_ptrs[kv_idx], m.nc.dsa.d_dsa_v_ptrs[kv_idx], unsafe { nil },
					m.nc.io.d_slot_ids, m.nc.io.d_positions, rows, dsa_kv_dim, 0, i32(m.nc.dsa.dsa_kv_cap),
					stream), 'nc_dsa_kv_append_batched_dpos_f16')!
			}
		} else if m.nc.dsa.dsa_use_fp8 {
			for b := 0; b < bsz; b++ {
				sid := slot_ids[b]
				pos := i32(m.nc.dsa.dsa_kv_lens[sid])
				row_off := u64(b) * u64(stride)
				src_k := unsafe { voidptr(u64(m.nc.scratch.k_buf) + row_off * kv_row_bytes) }
				src_v := unsafe { voidptr(u64(m.nc.scratch.v_buf) + row_off * kv_row_bytes) }
				nc_check(cuda.nc_dsa_kv_quant_append_fp8(src_k, src_v, unsafe { nil },
					m.nc.dsa.dsa_k_cache[sid][kv_idx], unsafe { &f32(m.nc.dsa.dsa_k_scale[sid][kv_idx]) },
					m.nc.dsa.dsa_v_cache[sid][kv_idx], unsafe { &f32(m.nc.dsa.dsa_v_scale[sid][kv_idx]) },
					unsafe { nil }, unsafe { nil }, stride, pos, kv_heads, hd, 0,
					i32(m.nc.dsa.dsa_slot_caps[sid]), stream), 'nc_dsa_kv_quant_append_fp8')!
			}
		}

		sm_scale := f32(1.0 / math.sqrt(f64(hd)))
		if use_dpos {
			if m.nc.dsa.dsa_use_fp8 {
				nc_check(cuda.nc_dsa_sparse_attn_batched_dpos_fp8(m.nc.scratch.q_buf,
					m.nc.dsa.d_dsa_k_ptrs[kv_idx], m.nc.dsa.d_dsa_k_scale_ptrs[kv_idx],
					m.nc.dsa.d_dsa_v_ptrs[kv_idx], m.nc.dsa.d_dsa_v_scale_ptrs[kv_idx],
					m.nc.scratch.idx_topk_buf, m.nc.scratch.attn_out_buf, m.nc.io.d_slot_ids, m.nc.io.d_positions,
					rows, q_heads, kv_heads, hd, dsa_topk, sm_scale, stream),
					'nc_dsa_sparse_attn_batched_dpos_fp8')!
			} else {
				nc_check(cuda.nc_dsa_sparse_attn_batched_dpos_f16(m.nc.scratch.q_buf, m.nc.dsa.d_dsa_k_ptrs[kv_idx],
					m.nc.dsa.d_dsa_v_ptrs[kv_idx], m.nc.scratch.idx_topk_buf, m.nc.scratch.attn_out_buf, m.nc.io.d_slot_ids,
					m.nc.io.d_positions, rows, q_heads, kv_heads, hd, dsa_topk, sm_scale, stream),
					'nc_dsa_sparse_attn_batched_dpos_f16')!
			}
		} else {
			dsa_q_row_bytes := u64(dsa_q_dim) * 2
			for b := 0; b < bsz; b++ {
				sid := slot_ids[b]
				pos := i32(m.nc.dsa.dsa_kv_lens[sid])
				kv_len := pos + stride
				row_off := u64(b) * u64(stride)
				q_ptr := unsafe { voidptr(u64(m.nc.scratch.q_buf) + row_off * dsa_q_row_bytes) }
				topk_ptr := unsafe { &i32(u64(m.nc.scratch.idx_topk_buf) + row_off * u64(dsa_topk) * 4) }
				out_ptr := unsafe { voidptr(u64(m.nc.scratch.attn_out_buf) + row_off * dsa_q_row_bytes) }
				if m.nc.dsa.dsa_use_fp8 {
					nc_check(cuda.nc_dsa_sparse_attn_fp8(q_ptr, m.nc.dsa.dsa_k_cache[sid][kv_idx],
						unsafe { &f32(m.nc.dsa.dsa_k_scale[sid][kv_idx]) },
						m.nc.dsa.dsa_v_cache[sid][kv_idx],
						unsafe { &f32(m.nc.dsa.dsa_v_scale[sid][kv_idx]) }, topk_ptr, out_ptr, stride,
						kv_len, q_heads, kv_heads, hd, dsa_topk, sm_scale, pos, stream),
						'nc_dsa_sparse_attn_fp8')!
				} else {
					nc_check(cuda.nc_dsa_sparse_attn_f16(q_ptr, m.nc.dsa.dsa_k_cache[sid][kv_idx],
						m.nc.dsa.dsa_v_cache[sid][kv_idx], topk_ptr, out_ptr, stride, kv_len, q_heads,
						kv_heads, hd, dsa_topk, sm_scale, pos, stream), 'nc_dsa_sparse_attn_f16')!
				}
			}
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.dsa_attn_ms += m.nc.telemetry.prof.tick(stream)!
		}
		nc_check(nc_linear_proj(m.nc.scratch.attn_out_buf, &lw.dsa_wo, m.nc.scratch.sub_out_buf, m.nc.scratch.exl3_work_x,
			rows, q_heads * hd, h, stream), 'nc_linear_proj(dsa_wo)')!
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.dsa_proj_ms += m.nc.telemetry.prof.tick(stream)!
		}
		if lw.shortcut_moe_reader_logit != unsafe { nil }
			&& lw.shortcut_moe_pre_norm != unsafe { nil } {
			has_next := next_read_logit != unsafe { nil } && next_norm_w != unsafe { nil }
			nr := if has_next { next_read_logit } else { unsafe { &f32(nil) } }
			nn := if has_next { next_norm_w } else { unsafe { nil } }
			no := if has_next { m.nc.scratch.norm_buf } else { unsafe { nil } }
			nc_check(cuda.nc_wide_res_write_read_shortcut_rmsnorm_f16(m.nc.scratch.wide_res_state,
				m.nc.scratch.sub_out_buf, lw.attn_conn.write_logit, lw.attn_conn.retention_logit,
				max_forget, lw.shortcut_moe_reader_logit, lw.shortcut_moe_pre_norm,
				m.nc.scratch.shortcut_norm_buf, nr, nn, no, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_write_read_shortcut_rmsnorm_f16(dsa)')!
		} else if next_read_logit != unsafe { nil } && next_norm_w != unsafe { nil } {
			nc_check(cuda.nc_wide_res_write_read_rmsnorm_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf,
				lw.attn_conn.write_logit, lw.attn_conn.retention_logit, max_forget, next_read_logit,
				next_norm_w, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_write_read_rmsnorm_f16(dsa)')!
		} else {
			nc_check(cuda.nc_wide_res_write_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf, lw.attn_conn.write_logit,
				lw.attn_conn.retention_logit, max_forget, rows, num_res, h, stream),
				'nc_wide_res_write_f16(dsa)')!
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
		}
		return
	}

	if spec.has_dense_ffn {
		inter := i32(cfg.intermediate_size)
		if !skip_read {
			nc_check(cuda.nc_wide_res_read_rmsnorm_f16(m.nc.scratch.wide_res_state, lw.ffn_conn.read_logit,
				lw.ffn_norm, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_read_rmsnorm_f16(dense_ffn)')!
			if m.nc.telemetry.prof.active {
				m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
			}
		}
		nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.dense_w1, m.nc.scratch.ffn_h_buf, m.nc.scratch.exl3_work_x, rows,
			h, inter, stream), 'nc_linear_proj(dense_w1)')!
		nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf, i64(rows) * i64(inter),
			clamp_scale, stream), 'nc_clamped_squared_relu_f16(dense_ffn)')!
		nc_check(nc_linear_proj(m.nc.scratch.ffn_act_buf, &lw.dense_w2, m.nc.scratch.sub_out_buf, m.nc.scratch.exl3_work_x,
			rows, inter, h, stream), 'nc_linear_proj(dense_w2)')!
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.dense_ffn_ms += m.nc.telemetry.prof.tick(stream)!
		}
		if next_read_logit != unsafe { nil } && next_norm_w != unsafe { nil } {
			nc_check(cuda.nc_wide_res_write_read_rmsnorm_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf,
				lw.ffn_conn.write_logit, lw.ffn_conn.retention_logit, max_forget, next_read_logit,
				next_norm_w, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_write_read_rmsnorm_f16(dense_ffn)')!
		} else {
			nc_check(cuda.nc_wide_res_write_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf, lw.ffn_conn.write_logit,
				lw.ffn_conn.retention_logit, max_forget, rows, num_res, h, stream),
				'nc_wide_res_write_f16(dense_ffn)')!
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
		}
		return
	}

	if spec.has_moe {
		n_exp := i32(cfg.num_experts)
		top_k := i32(cfg.num_experts_per_tok)
		routed_scale := if cfg.moe_routed_scale > 0.0 { cfg.moe_routed_scale } else { f32(1.0) }
		latent_dim := i32(if cfg.moe_expert_latent_dim > 0 {
			cfg.moe_expert_latent_dim
		} else {
			int(h)
		})
		moe_inter := i32(cfg.moe_intermediate_size)
		shared_inter := i32(if cfg.shared_expert_intermediate_size > 0 {
			cfg.shared_expert_intermediate_size
		} else {
			cfg.moe_intermediate_size
		})

		if !skip_read {
			nc_check(cuda.nc_wide_res_read_rmsnorm_f16(m.nc.scratch.wide_res_state, lw.ffn_conn.read_logit,
				lw.ffn_norm, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_read_rmsnorm_f16(moe)')!
			if m.nc.telemetry.prof.active {
				m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
			}
		}
		routed_in := if spec.shortcut_moe && lw.shortcut_moe_reader_logit != unsafe { nil }
			&& lw.shortcut_moe_pre_norm != unsafe { nil } {
			m.nc.scratch.shortcut_norm_buf
		} else {
			m.nc.scratch.norm_buf
		}
		nc_check(cuda.nc_router_norm_sigmoid_topk_f32(routed_in, lw.moe_gate, lw.moe_router_biases,
			m.nc.scratch.moe_ids_buf, m.nc.scratch.moe_weights_buf, rows, h, n_exp, top_k, routed_scale, stream),
			'nc_router_norm_sigmoid_topk_f32')!

		can_overlap_moe := rows >= 1 && rows <= 8
			&& lw.moe_use_gpu_mxfp4 && !m.nc.telemetry.prof.active && stream == m.streams.compute
			&& m.streams.aux != unsafe { nil } && m.streams.aux_fork_ev != unsafe { nil }
			&& m.streams.aux_join_ev != unsafe { nil }
			&& nc_is_gemv_4b6b(&lw.routed_expert_down_proj, h, latent_dim)
			&& nc_is_gemv_4b6b(&lw.shared_w1, h, shared_inter)
			&& nc_is_gemv_4b6b(&lw.shared_w2, shared_inter, h)
			&& nc_is_gemv_4b6b(&lw.routed_expert_up_proj, latent_dim, h)
		can_overlap_prefill_moe := rows > 8
			&& (lw.moe_use_gpu_mxfp4
				|| (lw.moe_use_gpu_batched && (latent_dim & 127) == 0 && (moe_inter & 127) == 0))
			&& !m.nc.telemetry.prof.active && stream == m.streams.compute
			&& m.streams.aux != unsafe { nil } && m.streams.aux_fork_ev != unsafe { nil }
			&& m.streams.aux_join_ev != unsafe { nil }
			&& m.nc.scratch.exl3_work_x_aux != unsafe { nil }
			&& lw.shared_w1.w != unsafe { nil } && lw.shared_w2.w != unsafe { nil }
		if can_overlap_moe {
			mut aux_err := ''
			mut main_rc := 0
			mut main_err := ''
			if routed_in == m.nc.scratch.norm_buf {
				projs := [
					nc_make_gemv_proj(&lw.routed_expert_down_proj, m.nc.scratch.moe_latent_buf, latent_dim),
					nc_make_gemv_proj(&lw.shared_w1, m.nc.scratch.ffn_h_buf, shared_inter),
				]
				nc_check(cuda.nc_gemv_4b6b_fused_f16(m.nc.scratch.norm_buf, &projs[0], 2, rows, h, 0, stream),
					'nc_gemv_4b6b_fused_f16(moe_down_shared_w1)')!
				m.streams.fork_aux()
				m.run_nc_moe_aux_branch(&lw, rows, top_k, n_exp, latent_dim, moe_inter, h, clamp_scale,
					rms_eps, m.streams.aux) or { aux_err = err.msg() }
			} else {
				// shortcut_moe uses distinct routed/shared inputs: fork/join via CUDA events (graph-safe).
				m.streams.fork_aux()
				down_rc := cuda.nc_gemv_4b6b_f16(routed_in, lw.routed_expert_down_proj.w,
					lw.routed_expert_down_proj.suh, lw.routed_expert_down_proj.svh,
					m.nc.scratch.moe_latent_buf, rows, h, latent_dim, i32(lw.routed_expert_down_proj.bpw),
					1, m.streams.aux)
				if down_rc != 0 {
					aux_err = 'nc_gemv_4b6b_f16(routed_expert_down_proj_aux) rc=${down_rc}'
				} else {
					m.run_nc_moe_aux_branch(&lw, rows, top_k, n_exp, latent_dim, moe_inter, h,
						clamp_scale, rms_eps, m.streams.aux) or { aux_err = err.msg() }
				}
				main_rc = cuda.nc_gemv_4b6b_f16(m.nc.scratch.norm_buf, lw.shared_w1.w, lw.shared_w1.suh,
					lw.shared_w1.svh, m.nc.scratch.ffn_h_buf, rows, h, shared_inter,
					i32(lw.shared_w1.bpw), 0, stream)
				if main_rc != 0 {
					main_err = 'nc_gemv_4b6b_f16(shared_w1_main) rc=${main_rc}'
				}
			}
			if main_rc == 0 {
				main_rc = cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf,
					i64(rows) * i64(shared_inter), clamp_scale, stream)
				if main_rc != 0 {
					main_err = 'nc_clamped_squared_relu_f16(shared_ffn_main) rc=${main_rc}'
				}
			}
			if main_rc == 0 {
				main_rc = cuda.nc_gemv_4b6b_f16(m.nc.scratch.ffn_act_buf, lw.shared_w2.w, lw.shared_w2.suh,
					lw.shared_w2.svh, m.nc.scratch.moe_exp_out_buf, rows, shared_inter, h,
					i32(lw.shared_w2.bpw), 0, stream)
				if main_rc != 0 { main_err = 'nc_gemv_4b6b_f16(shared_w2_main) rc=${main_rc}' }
			}
			m.streams.join_aux()
			if aux_err != '' { return error(aux_err) }
			if main_err != '' { return error(main_err) }
			nc_check(cuda.residual_add_f16(m.nc.scratch.sub_out_buf, m.nc.scratch.moe_exp_out_buf, rows * h, stream),
				'residual_add_f16(shared_ffn)')!
		} else if can_overlap_prefill_moe {
			aux := m.streams.aux
			m.streams.fork_aux()
			mut aux_err := ''
			mut aux_rc := 0
			mut latent_in := voidptr(routed_in)
			if lw.routed_expert_down_proj.w != unsafe { nil } {
				aux_rc = nc_linear_proj(routed_in, &lw.routed_expert_down_proj, m.nc.scratch.moe_latent_buf,
					m.nc.scratch.exl3_work_x_aux, rows, h, latent_dim, aux)
				if aux_rc != 0 {
					aux_err = 'nc_linear_proj(routed_expert_down_proj_aux) rc=${aux_rc}'
				}
				latent_in = m.nc.scratch.moe_latent_buf
			}
			if aux_rc == 0 {
				if lw.moe_use_gpu_mxfp4 {
					aux_rc = cuda.nc_moe_mxfp4_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf,
						lw.d_w1_trellis, lw.d_w1_sc, m.nc.scratch.moe_batched_h_buf, rows, top_k, n_exp,
						latent_dim, moe_inter, clamp_scale, aux)
					if aux_rc != 0 {
						aux_err = 'nc_moe_mxfp4_w1_act_f16(aux) rc=${aux_rc}'
					} else {
						aux_rc = cuda.nc_moe_mxfp4_w2_accum_f16(m.nc.scratch.moe_batched_h_buf,
							m.nc.scratch.moe_ids_buf, m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_sc,
							m.nc.scratch.moe_sum_buf, rows, top_k, n_exp, moe_inter, latent_dim, aux)
						if aux_rc != 0 {
							aux_err = 'nc_moe_mxfp4_w2_accum_f16(aux) rc=${aux_rc}'
						}
					}
				} else {
					aux_rc = cuda.nc_moe_mul24_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf,
						lw.d_w1_trellis, lw.d_w1_suh, lw.d_w1_svh, m.nc.scratch.moe_batched_h_buf, rows,
						top_k, n_exp, latent_dim, moe_inter, clamp_scale, aux)
					if aux_rc != 0 {
						aux_err = 'nc_moe_mul24_w1_act_f16(aux) rc=${aux_rc}'
					} else {
						aux_rc = cuda.nc_moe_mul24_w2_accum_f16(m.nc.scratch.moe_batched_h_buf,
							m.nc.scratch.moe_ids_buf, m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_suh,
							lw.d_w2_svh, m.nc.scratch.moe_sum_buf, rows, top_k, n_exp, moe_inter,
							latent_dim, aux)
						if aux_rc != 0 {
							aux_err = 'nc_moe_mul24_w2_accum_f16(aux) rc=${aux_rc}'
						}
					}
				}
			}
			mut up_in := m.nc.scratch.moe_sum_buf
			if aux_rc == 0 && lw.routed_expert_norm != unsafe { nil } {
				aux_rc = cuda.rmsnorm_f16(m.nc.scratch.moe_sum_buf, lw.routed_expert_norm, unsafe { nil },
					m.nc.scratch.moe_norm_buf, rows, latent_dim, rms_eps, 0, 0, aux)
				if aux_rc != 0 {
					aux_err = 'rmsnorm_f16(routed_expert_norm_aux) rc=${aux_rc}'
				}
				up_in = m.nc.scratch.moe_norm_buf
			}
			if aux_rc == 0 {
				if lw.routed_expert_up_proj.w != unsafe { nil } {
					aux_rc = nc_linear_proj(up_in, &lw.routed_expert_up_proj, m.nc.scratch.sub_out_buf,
						m.nc.scratch.exl3_work_x_aux, rows, latent_dim, h, aux)
					if aux_rc != 0 {
						aux_err = 'nc_linear_proj(routed_expert_up_proj_aux) rc=${aux_rc}'
					}
				} else {
					aux_rc = cuda.memcpy_async(m.nc.scratch.sub_out_buf, up_in, u64(rows) * u64(h) * 2,
						cuda.cuda_memcpy_device_to_device, aux)
					if aux_rc != 0 {
						aux_err = 'memcpy_async(moe_sub_out_buf_aux) rc=${aux_rc}'
					}
				}
			}
			mut main_rc := nc_linear_proj(m.nc.scratch.norm_buf, &lw.shared_w1, m.nc.scratch.ffn_h_buf,
				m.nc.scratch.exl3_work_x, rows, h, shared_inter, stream)
			mut main_err := if main_rc != 0 {
				'nc_linear_proj(shared_w1_main) rc=${main_rc}'
			} else {
				''
			}
			if main_rc == 0 {
				main_rc = cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf,
					i64(rows) * i64(shared_inter), clamp_scale, stream)
				if main_rc != 0 {
					main_err = 'nc_clamped_squared_relu_f16(shared_ffn_main) rc=${main_rc}'
				}
			}
			if main_rc == 0 {
				main_rc = nc_linear_proj(m.nc.scratch.ffn_act_buf, &lw.shared_w2, m.nc.scratch.moe_exp_out_buf,
					m.nc.scratch.exl3_work_x, rows, shared_inter, h, stream)
				if main_rc != 0 {
					main_err = 'nc_linear_proj(shared_w2_main) rc=${main_rc}'
				}
			}
			m.streams.join_aux()
			if aux_err != '' {
				return error(aux_err)
			}
			if main_err != '' {
				return error(main_err)
			}
			nc_check(cuda.residual_add_f16(m.nc.scratch.sub_out_buf, m.nc.scratch.moe_exp_out_buf, rows * h, stream),
				'residual_add_f16(shared_ffn)')!
		} else {
			mut latent_in := voidptr(routed_in)
			if lw.routed_expert_down_proj.w != unsafe { nil } {
				nc_check(nc_linear_proj(routed_in, &lw.routed_expert_down_proj, m.nc.scratch.moe_latent_buf,
					m.nc.scratch.exl3_work_x, rows, h, latent_dim, stream),
					'nc_linear_proj(routed_expert_down_proj)')!
				latent_in = m.nc.scratch.moe_latent_buf
			}
			if m.nc.telemetry.prof.active {
				m.nc.telemetry.prof.moe_router_ms += m.nc.telemetry.prof.tick(stream)!
			}
			if lw.moe_use_gpu_mxfp4 {
				nc_check(cuda.nc_moe_mxfp4_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf, lw.d_w1_trellis,
					lw.d_w1_sc, m.nc.scratch.moe_batched_h_buf, rows, top_k, n_exp, latent_dim, moe_inter,
					clamp_scale, stream), 'nc_moe_mxfp4_w1_act_f16')!
				if m.nc.telemetry.prof.active {
					m.nc.telemetry.prof.moe_w1_ms += m.nc.telemetry.prof.tick(stream)!
				}
				nc_check(cuda.nc_moe_mxfp4_w2_accum_f16(m.nc.scratch.moe_batched_h_buf, m.nc.scratch.moe_ids_buf,
					m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_sc, m.nc.scratch.moe_sum_buf, rows, top_k,
					n_exp, moe_inter, latent_dim, stream), 'nc_moe_mxfp4_w2_accum_f16')!
				if m.nc.telemetry.prof.active {
					m.nc.telemetry.prof.moe_w2_ms += m.nc.telemetry.prof.tick(stream)!
				}
			} else if lw.moe_use_gpu_batched && (latent_dim & 127) == 0 && (moe_inter & 127) == 0 {
				nc_check(cuda.nc_moe_mul24_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf, lw.d_w1_trellis,
					lw.d_w1_suh, lw.d_w1_svh, m.nc.scratch.moe_batched_h_buf, rows, top_k, n_exp, latent_dim,
					moe_inter, clamp_scale, stream), 'nc_moe_mul24_w1_act_f16')!
				if m.nc.telemetry.prof.active {
					m.nc.telemetry.prof.moe_w1_ms += m.nc.telemetry.prof.tick(stream)!
				}
				nc_check(cuda.nc_moe_mul24_w2_accum_f16(m.nc.scratch.moe_batched_h_buf, m.nc.scratch.moe_ids_buf,
					m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_suh, lw.d_w2_svh, m.nc.scratch.moe_sum_buf,
					rows, top_k, n_exp, moe_inter, latent_dim, stream), 'nc_moe_mul24_w2_accum_f16')!
				if m.nc.telemetry.prof.active {
					m.nc.telemetry.prof.moe_w2_ms += m.nc.telemetry.prof.tick(stream)!
				}
			} else {
				// Fallback when dims are not 128-aligned (required by nc_moe_mul24_* FWHT-128)
				// and weights are not MXFP4. Uses persistent pinned staging to avoid per-layer
				// heap allocations; eliminating this single D2H sync requires a generic unaligned
				// indirect-expert CUDA kernel.
				nc_check(cuda.memset_async(m.nc.scratch.moe_sum_buf, 0, u64(rows) * u64(latent_dim) * 2, stream),
					'memset_async(moe_sum_buf)')!
				need_ids := int(rows * top_k)
				if m.nc.scratch.moe_ids_pinned == unsafe { nil } || m.nc.scratch.moe_ids_pinned_cap < need_ids {
					if m.nc.scratch.moe_ids_pinned != unsafe { nil } {
						nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(moe_ids_pinned_grow)')!
						cuda.free_host_pinned(m.nc.scratch.moe_ids_pinned)
						m.nc.scratch.moe_ids_pinned = unsafe { nil }
						m.nc.scratch.moe_ids_pinned_cap = 0
					}
					cap_ids := if need_ids < 256 { 256 } else { need_ids }
					m.nc.scratch.moe_ids_pinned = cuda.malloc_host_pinned(u64(cap_ids) * 4)!
					m.nc.scratch.moe_ids_pinned_cap = cap_ids
				}
				nc_check(cuda.memcpy_async(m.nc.scratch.moe_ids_pinned, voidptr(m.nc.scratch.moe_ids_buf),
					u64(need_ids) * 4, cuda.cuda_memcpy_device_to_host, stream), 'memcpy_async(moe_ids_buf)')!
				nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(moe_router)')!
				h_ids := unsafe { &i32(m.nc.scratch.moe_ids_pinned) }

				for r := 0; r < int(rows); r++ {
					row_in := unsafe { voidptr(u64(latent_in) + u64(r) * u64(latent_dim) * 2) }
					row_sum := unsafe { voidptr(u64(m.nc.scratch.moe_sum_buf) + u64(r) * u64(latent_dim) * 2) }
					for k := 0; k < int(top_k); k++ {
						eid := int(unsafe { h_ids[r * int(top_k) + k] })
						if eid < 0 || eid >= lw.experts.len {
							continue
						}
						exp := lw.experts[eid]
						nc_check(nc_linear_proj(row_in, &exp.w1, m.nc.scratch.moe_exp_h_buf, m.nc.scratch.exl3_work_x, 1,
							latent_dim, moe_inter, stream), 'nc_linear_proj(moe_expert_w1)')!
						nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.moe_exp_h_buf, m.nc.scratch.moe_exp_act_buf,
							i64(moe_inter), clamp_scale, stream), 'nc_clamped_squared_relu_f16(moe_expert)')!
						nc_check(nc_linear_proj(m.nc.scratch.moe_exp_act_buf, &exp.w2, m.nc.scratch.moe_exp_out_buf,
							m.nc.scratch.exl3_work_x, 1, moe_inter, latent_dim, stream),
							'nc_linear_proj(moe_expert_w2)')!
						w_dev := unsafe { &f32(u64(m.nc.scratch.moe_weights_buf) + u64(r * int(top_k) + k) * 4) }
						nc_check(cuda.gate_scaled_residual_add_f16(row_sum, m.nc.scratch.moe_exp_out_buf, w_dev,
							1, latent_dim, stream), 'gate_scaled_residual_add_f16(moe_expert)')!
					}
				}
				if m.nc.telemetry.prof.active {
					m.nc.telemetry.prof.moe_w1_ms += m.nc.telemetry.prof.tick(stream)!
				}
			}

			// Exact routed_expert_norm AFTER expert sum and BEFORE routed_expert_up_proj
			mut up_in := m.nc.scratch.moe_sum_buf
			if lw.routed_expert_norm != unsafe { nil } {
				nc_check(cuda.rmsnorm_f16(m.nc.scratch.moe_sum_buf, lw.routed_expert_norm, unsafe { nil },
					m.nc.scratch.moe_norm_buf, rows, latent_dim, rms_eps, 0, 0, stream),
					'rmsnorm_f16(routed_expert_norm)')!
				up_in = m.nc.scratch.moe_norm_buf
			}
			if lw.routed_expert_up_proj.w != unsafe { nil } {
				nc_check(nc_linear_proj(up_in, &lw.routed_expert_up_proj, m.nc.scratch.sub_out_buf, m.nc.scratch.exl3_work_x,
					rows, latent_dim, h, stream), 'nc_linear_proj(routed_expert_up_proj)')!
			} else {
				nc_check(cuda.memcpy_async(m.nc.scratch.sub_out_buf, up_in, u64(rows) * u64(h) * 2, 3, stream),
					'memcpy_async(moe_sub_out_buf)')!
			}
			if m.nc.telemetry.prof.active {
				m.nc.telemetry.prof.moe_w2_ms += m.nc.telemetry.prof.tick(stream)!
			}

			if lw.shared_w1.w != unsafe { nil } && lw.shared_w2.w != unsafe { nil } {
				nc_check(nc_linear_proj(m.nc.scratch.norm_buf, &lw.shared_w1, m.nc.scratch.ffn_h_buf, m.nc.scratch.exl3_work_x,
					rows, h, shared_inter, stream), 'nc_linear_proj(shared_w1)')!
				nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf,
					i64(rows) * i64(shared_inter), clamp_scale, stream),
					'nc_clamped_squared_relu_f16(shared_ffn)')!
				nc_check(nc_linear_proj(m.nc.scratch.ffn_act_buf, &lw.shared_w2, m.nc.scratch.moe_exp_out_buf,
					m.nc.scratch.exl3_work_x, rows, shared_inter, h, stream), 'nc_linear_proj(shared_w2)')!
				nc_check(cuda.residual_add_f16(m.nc.scratch.sub_out_buf, m.nc.scratch.moe_exp_out_buf, rows * h, stream),
					'residual_add_f16(shared_ffn)')!
				if m.nc.telemetry.prof.active {
					m.nc.telemetry.prof.moe_shared_ms += m.nc.telemetry.prof.tick(stream)!
				}
			}
		}

		if next_read_logit != unsafe { nil } && next_norm_w != unsafe { nil } {
			nc_check(cuda.nc_wide_res_write_read_rmsnorm_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf,
				lw.ffn_conn.write_logit, lw.ffn_conn.retention_logit, max_forget, next_read_logit,
				next_norm_w, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
				'nc_wide_res_write_read_rmsnorm_f16(moe)')!
		} else {
			nc_check(cuda.nc_wide_res_write_f16(m.nc.scratch.wide_res_state, m.nc.scratch.sub_out_buf, lw.ffn_conn.write_logit,
				lw.ffn_conn.retention_logit, max_forget, rows, num_res, h, stream),
				'nc_wide_res_write_f16(moe)')!
		}
		if m.nc.telemetry.prof.active {
			m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
		}
	}
}
