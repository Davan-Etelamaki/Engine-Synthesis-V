// NemoChonk weight structs, loaders, linear projection helper, and weight validation.
module model

import cuda
import loader
import os
import strconv
import time

struct NemoChonkStageProf {
mut:
	active        bool
	last_ns       i64
	embed_ms      f64
	gdp_proj_ms   f64
	gdp_step_ms   f64
	dsa_proj_ms   f64
	dsa_idx_ms    f64
	dsa_attn_ms   f64
	dense_ffn_ms  f64
	moe_router_ms f64
	moe_w1_ms     f64
	moe_w2_ms     f64
	moe_shared_ms f64
	wide_res_ms   f64
	lm_head_ms    f64
}

pub struct NemoChonkConnectionWeights {
pub mut:
	read_logit      &f32 = unsafe { nil }
	write_logit     &f32 = unsafe { nil }
	retention_logit &f32 = unsafe { nil }
}

pub struct NemoChonkExpertWeights {
pub mut:
	w1 LinearTensor
	w2 LinearTensor
}

pub struct NemoChonkLayerWeights {
pub mut:
	container_idx             int
	attn_conn                 NemoChonkConnectionWeights
	ffn_conn                  NemoChonkConnectionWeights
	attention_norm            voidptr
	ffn_norm                  voidptr
	gdp_wq                    LinearTensor
	gdp_wk                    LinearTensor
	gdp_wv                    LinearTensor
	gdp_wo_gate               LinearTensor
	gdp_w_decay               LinearTensor
	gdp_w_beta                LinearTensor
	gdp_q_conv1d              voidptr
	gdp_k_conv1d              voidptr
	gdp_v_conv1d              voidptr
	gdp_a_log                 &f32 = unsafe { nil }
	gdp_dt_bias               &f32 = unsafe { nil }
	gdp_o_norm                voidptr
	gdp_wo                    LinearTensor
	dsa_wq                    LinearTensor
	dsa_wk                    LinearTensor
	dsa_wv                    LinearTensor
	dsa_wo                    LinearTensor
	dsa_idx_q_input_norm      voidptr
	dsa_idx_q_input_norm_b    voidptr
	dsa_idx_wq_b              LinearTensor
	dsa_idx_wk                LinearTensor
	dsa_idx_k_norm_w          voidptr
	dsa_idx_k_norm_b          voidptr
	dsa_idx_weights_proj      LinearTensor
	dense_w1                  LinearTensor
	dense_w2                  LinearTensor
	shortcut_moe_reader_logit &f32 = unsafe { nil }
	shortcut_moe_pre_norm     voidptr
	moe_gate                  voidptr
	moe_router_biases         &f32 = unsafe { nil }
	routed_expert_down_proj   LinearTensor
	routed_expert_norm        voidptr
	routed_expert_up_proj     LinearTensor
	experts                   []NemoChonkExpertWeights
	d_w1_trellis              &voidptr = unsafe { nil }
	d_w1_suh                  &voidptr = unsafe { nil }
	d_w1_svh                  &voidptr = unsafe { nil }
	d_w1_sc                   &voidptr = unsafe { nil }
	d_w2_trellis              &voidptr = unsafe { nil }
	d_w2_suh                  &voidptr = unsafe { nil }
	d_w2_svh                  &voidptr = unsafe { nil }
	d_w2_sc                   &voidptr = unsafe { nil }
	moe_exp_w1_bpw            i32
	moe_exp_w1_cb             i32
	moe_exp_w2_bpw            i32
	moe_exp_w2_cb             i32
	moe_use_gpu_batched       bool
	moe_use_gpu_mxfp4         bool
	shared_w1                 LinearTensor
	shared_w2                 LinearTensor
}

pub struct NemoChonkMtpWeights {
pub mut:
	active     bool
	fp8_active bool
	fp8_scales map[u64]&f32
	mtp_norm_h voidptr
	mtp_norm_e voidptr
	mtp_linear LinearTensor
	mtp_norm   voidptr
	layer      NemoChonkLayerWeights
}

pub struct NemoChonkMtpSubvocabState {
pub mut:
	disabled         bool
	shadow_ready     bool
	bank_ready       bool
	vocab_size       int
	k_dim            int
	active_cap       int
	core_count       int
	fifo_cursor      int
	shadow_w_i8      []i8
	shadow_scales    []f32
	active_ids       []i32
	token_to_slot    map[i32]int
	d_w_i8           voidptr
	d_scales         &f32 = unsafe { nil }
	d_tok_ids        &i32 = unsafe { nil }
	d_sl_vals        &f32 = unsafe { nil }
	d_sl_ids         &i32 = unsafe { nil }
	h_stage_w        voidptr
	h_stage_sc       &f32 = unsafe { nil }
	h_stage_ids      &i32 = unsafe { nil }
	stage_cap        int
	stage_done_ev    cuda.Event
	stage_done_armed bool
}

pub struct NemoChonkRuntimeState {
pub mut:
	loaded                         bool
	tok_embeddings                 voidptr
	tok_embeddings_lin             LinearTensor
	final_norm                     voidptr
	output_lin                     LinearTensor
	wide_res_readout_logit         &f32 = unsafe { nil }
	layers                         []NemoChonkLayerWeights
	mtp                            NemoChonkMtpWeights
	max_slots                      int
	gdp_conv_q                     [][]voidptr
	gdp_conv_k                     [][]voidptr
	gdp_conv_v                     [][]voidptr
	gdp_ssm_state                  [][]&f32
	dsa_use_fp8                    bool
	dsa_k_cache                    [][]voidptr
	dsa_v_cache                    [][]voidptr
	dsa_idx_k_cache                [][]voidptr
	dsa_k_scale                    [][]voidptr
	dsa_v_scale                    [][]voidptr
	dsa_idx_k_scale                [][]voidptr
	d_gdp_conv_q_ptrs              []&voidptr
	d_gdp_conv_k_ptrs              []&voidptr
	d_gdp_conv_v_ptrs              []&voidptr
	d_gdp_ssm_ptrs                 []&voidptr
	d_gdp_conv_q_layer_ptrs        &voidptr = unsafe { nil }
	d_gdp_conv_k_layer_ptrs        &voidptr = unsafe { nil }
	d_gdp_conv_v_layer_ptrs        &voidptr = unsafe { nil }
	d_gdp_ssm_layer_ptrs           &voidptr = unsafe { nil }
	d_verify_gdp_conv_q_ptrs       []&voidptr
	d_verify_gdp_conv_k_ptrs       []&voidptr
	d_verify_gdp_conv_v_ptrs       []&voidptr
	d_verify_gdp_ssm_ptrs          []&voidptr
	d_verify_gdp_conv_q_layer_ptrs &voidptr = unsafe { nil }
	d_verify_gdp_conv_k_layer_ptrs &voidptr = unsafe { nil }
	d_verify_gdp_conv_v_layer_ptrs &voidptr = unsafe { nil }
	d_verify_gdp_ssm_layer_ptrs    &voidptr = unsafe { nil }
	d_stage_gdp_conv_q_ptrs        []&voidptr
	d_stage_gdp_conv_k_ptrs        []&voidptr
	d_stage_gdp_conv_v_ptrs        []&voidptr
	d_stage_gdp_ssm_ptrs           []&voidptr
	d_stage_gdp_conv_q_layer_ptrs  &voidptr = unsafe { nil }
	d_stage_gdp_conv_k_layer_ptrs  &voidptr = unsafe { nil }
	d_stage_gdp_conv_v_layer_ptrs  &voidptr = unsafe { nil }
	d_stage_gdp_ssm_layer_ptrs     &voidptr = unsafe { nil }
	d_dsa_k_ptrs                   []&voidptr
	d_dsa_v_ptrs                   []&voidptr
	d_dsa_idx_k_ptrs               []&voidptr
	d_dsa_k_scale_ptrs             []&voidptr
	d_dsa_v_scale_ptrs             []&voidptr
	d_dsa_idx_k_scale_ptrs         []&voidptr
	dsa_kv_cap                     int
	dsa_slot_caps                  []int
	dsa_kv_lens                    []int
	dsa_page_cache                 map[int][]u8
	mtp_dsa_k_cache                []voidptr
	mtp_dsa_v_cache                []voidptr
	mtp_dsa_idx_k_cache            []voidptr
	mtp_dsa_k_scale                []voidptr
	mtp_dsa_v_scale                []voidptr
	mtp_dsa_idx_k_scale            []voidptr
	d_mtp_dsa_k_ptrs               &voidptr = unsafe { nil }
	d_mtp_dsa_v_ptrs               &voidptr = unsafe { nil }
	d_mtp_dsa_idx_k_ptrs           &voidptr = unsafe { nil }
	d_mtp_dsa_k_scale_ptrs         &voidptr = unsafe { nil }
	d_mtp_dsa_v_scale_ptrs         &voidptr = unsafe { nil }
	d_mtp_dsa_idx_k_scale_ptrs     &voidptr = unsafe { nil }
	mtp_dsa_slot_caps              []int
	mtp_dsa_kv_lens                []int
	saved_mtp_dsa_kv_lens          []int
	mtp_desync_skips               u64
	stage_gdp_conv_q               [][]voidptr
	stage_gdp_conv_k               [][]voidptr
	stage_gdp_conv_v               [][]voidptr
	stage_gdp_ssm_state            [][]&f32
	saved_dsa_kv_lens              []int
	stage_slot_allocated           []bool
	stage_slot_valid               []bool
	verify_gdp_conv_q              [][][]voidptr
	verify_gdp_conv_k              [][][]voidptr
	verify_gdp_conv_v              [][][]voidptr
	verify_gdp_ssm_state           [][][]&f32
	verify_hidden_f16              []voidptr
	verify_hidden_caps             []int
	verify_hidden_large_f16        []voidptr
	verify_hidden_staging_f16      voidptr
	verify_slot_allocated          []bool
	verify_slot_stride             []int
	verify_slot_toks               [][]u32
	owned_dev_ptrs                 []voidptr
	pending_mtp_h                  []voidptr
	pending_mtp_valid              []bool
	pending_mtp_pos                []int
	wide_res_state                 voidptr
	norm_buf                       voidptr
	shortcut_norm_buf              voidptr
	sub_out_buf                    voidptr
	q_buf                          voidptr
	k_buf                          voidptr
	v_buf                          voidptr
	attn_out_buf                   voidptr
	gdp_gate_buf                   voidptr
	gdp_decay_buf                  voidptr
	gdp_beta_buf                   voidptr
	idx_q_buf                      voidptr
	idx_k_buf                      voidptr
	idx_w_buf                      voidptr
	idx_topk_buf                   &i32 = unsafe { nil }
	ffn_h_buf                      voidptr
	ffn_act_buf                    voidptr
	moe_ids_buf                    &i32 = unsafe { nil }
	moe_ids_pinned                 voidptr
	moe_ids_pinned_cap             int
	moe_weights_buf                &f32 = unsafe { nil }
	moe_latent_buf                 voidptr
	moe_sum_buf                    voidptr
	moe_norm_buf                   voidptr
	moe_exp_h_buf                  voidptr
	moe_exp_act_buf                voidptr
	moe_exp_out_buf                voidptr
	moe_batched_h_buf              voidptr
	moe_scalar_w_buf               &f32 = unsafe { nil }
	exl3_work_x                    voidptr
	exl3_work_x_aux                voidptr
	logits_f16_buf                 voidptr
	logits_f32_buf                 &f32 = unsafe { nil }
	d_token_ids                    &i32 = unsafe { nil }
	d_logprobs                     &f32 = unsafe { nil }
	d_pos                          &i32 = unsafe { nil }
	d_slot_ids                     &i32 = unsafe { nil }
	d_positions                    &i32 = unsafe { nil }
	h_pinned_meta                  &i32 = unsafe { nil }
	h_pinned_out                   &i32 = unsafe { nil }
	h_pinned_mtp_toks              &i32 = unsafe { nil }
	d_mtp_out_ids                  &i32 = unsafe { nil }
	h_pinned_mtp_meta              &i32 = unsafe { nil }
	h_pinned_mtp_out               &i32 = unsafe { nil }
	mtp_shortlist_disabled         bool
	mtp_shortlist_num_blocks       int
	d_mtp_shortlist_blocks         &i32 = unsafe { nil }
	d_mtp_sl_vals                  &f32 = unsafe { nil }
	d_mtp_sl_ids                   &i32 = unsafe { nil }
	mtp_subvocab                   NemoChonkMtpSubvocabState
	mtp_ring_enabled               bool
	mtp_coprune_enabled            bool
	mtp_coprune_k_min              int
	mtp_coprune_window             []i32
	mtp_coprune_reused             u64
	lmhead_pruned_disabled         bool
	lmhead_pruned_planes           voidptr
	lmhead_pruned_scales           voidptr
	lmhead_pruned_num_planes       i32
	lmhead_pruned_topk_ids         &i32 = unsafe { nil }
	lmhead_pruned_topk_vals        &f32 = unsafe { nil }
	lmhead_pruned_survivors        &i32 = unsafe { nil }
	lmhead_pruned_logits_f32       &f32 = unsafe { nil }
	treewy_enabled                 bool
	treewy_ready                   bool
	treewy_q_norm                  voidptr
	treewy_k_norm                  voidptr
	treewy_v_in                    voidptr
	treewy_beta_in                 voidptr
	treewy_g_step                  &f32 = unsafe { nil }
	treewy_parent_idx              &i32 = unsafe { nil }
	treewy_out_raw                 voidptr
	treewy_out_states              &f32 = unsafe { nil }
	treewy_last_used_branch        bool
	unwrite_enabled                bool
	unwrite_u_log                  [][]&f32
	unwrite_k_log                  [][]&f32
	unwrite_gamma_log              [][]&f32
	unwrite_fallback_flags         [][]&i32
	unwrite_slot_m                 []int
	unwrite_slot_ready             []bool
	decode_graph                   cuda.GraphBucketRunner
	decode_graph_captured          map[int]bool
	verify_graph                   cuda.GraphBucketRunner
	verify_graph_captured          map[int]bool
	mtp_graph                      cuda.GraphBucketRunner
	mtp_graph_captured             map[int]bool
	proj_keep_q                    [][]voidptr
	proj_keep_k                    [][]voidptr
	proj_keep_v                    [][]voidptr
	proj_keep_beta                 [][]voidptr
	proj_keep_decay                [][]voidptr
	proj_keep_slot_stride          []int
	proj_keep_slot_cap             []int
	mtp_e_buf                      voidptr
	mtp_h_buf                      voidptr
	mtp_cat_buf                    voidptr
	mtp_proj_buf                   voidptr
	last_hidden_f16                voidptr
	scratch_rows_cap               int
	prof_checked                   bool
	prof_enabled                   bool
	prof_decode_printed            int
	prof                           NemoChonkStageProf
}

fn nc_check(rc int, op string) ! {
	if rc != 0 {
		return error('nemochonk cuda error in ${op}: rc=${rc}')
	}
}

fn nc_alloc_ptr_table(ptrs []voidptr) !&voidptr {
	nbytes := u64(ptrs.len) * u64(sizeof(voidptr))
	dev_ptr := cuda.malloc_device(nbytes)!
	rc := cuda.memcpy_sync(dev_ptr, ptrs.data, nbytes, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(dev_ptr)
		nc_check(rc, 'memcpy_sync(nc_ptr_table)')!
	}
	return unsafe { &voidptr(dev_ptr) }
}

fn (mut p NemoChonkStageProf) tick(stream cuda.Stream) !f64 {
	if !p.active {
		return 0.0
	}
	nc_check(cuda.stream_synchronize(stream), 'prof_sync')!
	now_ns := time.now().unix_nano()
	dt := f64(now_ns - p.last_ns) / 1e6
	p.last_ns = now_ns
	return dt
}

fn nc_is_gemv_4b6b(lin &LinearTensor, k_dim i32, n_dim i32) bool {
	return lin.w != unsafe { nil } && lin.is_exl3 && lin.cb == 5
		&& (lin.bpw == 4 || lin.bpw == 6) && (k_dim & 127) == 0 && (n_dim & 127) == 0
}

fn nc_make_gemv_proj(lin &LinearTensor, y voidptr, n_dim i32) cuda.NcGemvProj {
	return cuda.NcGemvProj{
		trellis: lin.w
		suh_f16: lin.suh
		svh_f16: lin.svh
		y_f16:   y
		n_dim:   n_dim
		bpw:     i32(lin.bpw)
	}
}

fn nc_linear_proj(x voidptr, lin &LinearTensor, y voidptr, work_x voidptr, rows i32, k_dim i32, n_dim i32, stream cuda.Stream) int {
	if lin.w == unsafe { nil } {
		return -1
	}
	if rows >= 1 && rows <= 8 && nc_is_gemv_4b6b(lin, k_dim, n_dim) {
		return cuda.nc_gemv_4b6b_f16(x, lin.w, lin.suh, lin.svh, y, rows, k_dim, n_dim,
			i32(lin.bpw), 0, stream)
	}
	if rows > 8 && nc_is_gemv_4b6b(lin, k_dim, n_dim) {
		return cuda.nc_gemm_4b6b_prefill_f16(x, lin.w, lin.suh, lin.svh, work_x, y, rows, k_dim,
			n_dim, i32(lin.bpw), stream)
	}
	if lin.is_exl3 {
		if rows == 1 && lin.cb == 5 && lin.bpw >= 3 && lin.bpw <= 8 && lin.bpw != 7
			&& (k_dim & 127) == 0 && (n_dim & 127) == 0 {
			return cuda.nc_gemv_exl3_mul24_decode_f16(x, lin.w, lin.suh, lin.svh, y, k_dim,
				n_dim, i32(lin.bpw), stream)
		}
		return cuda.gemv_exl3_had(x, lin.w, lin.suh, lin.svh, work_x, y, rows, k_dim,
			n_dim, i32(lin.bpw), i32(lin.cb), stream)
	}
	if lin.sc != unsafe { nil } {
		return cuda.nc_gemv_int8_w32_f16(x, lin.w, lin.sc, y, rows, k_dim, n_dim, stream)
	}
	return cuda.gemv_dense(x, lin.w, y, rows, k_dim, n_dim, 0, stream)
}

fn nc_parse_clamped_env(key string, def_val int, lo int, hi int) !int {
	raw := os.getenv(key).trim_space()
	if raw == '' {
		return def_val
	}
	v := strconv.atoi(raw) or {
		return error('invalid integer env ${key}="${raw}": ${err}')
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

fn (m &Qwen4ExpModel) nc_has_pruned_lmhead(rows i32, vocab i32, k_dim i32) bool {
	if m.nc.lmhead_pruned_disabled || !cuda.is_cuda_enabled() {
		return false
	}
	if m.nc.lmhead_pruned_planes == unsafe { nil } || m.nc.lmhead_pruned_scales == unsafe { nil } {
		return false
	}
	if m.nc.lmhead_pruned_num_planes != 4 && m.nc.lmhead_pruned_num_planes != 6 {
		return false
	}
	if m.nc.lmhead_pruned_topk_ids == unsafe { nil }
		|| m.nc.lmhead_pruned_topk_vals == unsafe { nil }
		|| m.nc.lmhead_pruned_logits_f32 == unsafe { nil } {
		return false
	}
	return rows >= 1 && rows <= 16 && vocab > 0 && k_dim > 0 && (k_dim & 31) == 0
}

fn (mut m Qwen4ExpModel) ensure_nc_lmhead_pruned_scratch(max_rows int, vocab int, top_k int) ! {
	if max_rows <= 0 || vocab <= 0 || top_k <= 0 {
		return
	}
	mut new_logits := unsafe { nil }
	mut new_ids := unsafe { nil }
	mut new_vals := unsafe { nil }
	mut new_surv := unsafe { nil }
	mut committed := false
	defer {
		if !committed {
			m.invalidate_nc_graphs_before_free('ensure_nc_lmhead_pruned_scratch_rollback') or {
				m.graph_runner.invalidate_captured()
			}
			if new_surv != unsafe { nil } {
				cuda.free_device(new_surv)
			}
			if new_vals != unsafe { nil } {
				cuda.free_device(new_vals)
			}
			if new_ids != unsafe { nil } {
				cuda.free_device(new_ids)
			}
			if new_logits != unsafe { nil } {
				cuda.free_device(new_logits)
			}
		}
	}
	if m.nc.lmhead_pruned_logits_f32 == unsafe { nil } {
		new_logits = cuda.malloc_device(u64(max_rows) * u64(vocab) * 4)!
	}
	if m.nc.lmhead_pruned_topk_ids == unsafe { nil } {
		new_ids = cuda.malloc_device(u64(max_rows) * u64(top_k) * 4)!
	}
	if m.nc.lmhead_pruned_topk_vals == unsafe { nil } {
		new_vals = cuda.malloc_device(u64(max_rows) * u64(top_k) * 4)!
	}
	if m.nc.lmhead_pruned_survivors == unsafe { nil } {
		new_surv = cuda.malloc_device(u64(max_rows) * 4)!
	}
	if new_logits != unsafe { nil } {
		m.nc.lmhead_pruned_logits_f32 = unsafe { &f32(new_logits) }
		m.nc.owned_dev_ptrs << new_logits
	}
	if new_ids != unsafe { nil } {
		m.nc.lmhead_pruned_topk_ids = unsafe { &i32(new_ids) }
		m.nc.owned_dev_ptrs << new_ids
	}
	if new_vals != unsafe { nil } {
		m.nc.lmhead_pruned_topk_vals = unsafe { &f32(new_vals) }
		m.nc.owned_dev_ptrs << new_vals
	}
	if new_surv != unsafe { nil } {
		m.nc.lmhead_pruned_survivors = unsafe { &i32(new_surv) }
		m.nc.owned_dev_ptrs << new_surv
	}
	committed = true
}

fn (m &Qwen4ExpModel) run_nc_lmhead_pruned_topk(x_f16 voidptr, rows i32, k_dim i32, vocab i32, top_k i32, softcap f32, stream cuda.Stream) int {
	return cuda.nc_gemv_lmhead_pruned_f16(x_f16, m.nc.lmhead_pruned_planes,
		m.nc.lmhead_pruned_scales, m.nc.lmhead_pruned_logits_f32, m.nc.lmhead_pruned_topk_ids,
		m.nc.lmhead_pruned_topk_vals, m.nc.lmhead_pruned_survivors, rows, vocab, k_dim,
		m.nc.lmhead_pruned_num_planes, top_k, softcap, 0, stream)
}

fn nc_lmhead_proj(x voidptr, lin &LinearTensor, y voidptr, work_x voidptr, rows i32, k_dim i32, n_dim i32, stream cuda.Stream) int {
	if rows >= 1 && rows <= 8 && lin.bpw == 6 && nc_is_gemv_4b6b(lin, k_dim, n_dim) {
		return cuda.nc_gemv_6b_lmhead_persistent_f16(x, lin.w, lin.suh, lin.svh, y, rows,
			k_dim, n_dim, 0, stream)
	}
	return nc_linear_proj(x, lin, y, work_x, rows, k_dim, n_dim, stream)
}

fn nc_mtp_linear_proj(mtp &NemoChonkMtpWeights, x voidptr, lin &LinearTensor, y voidptr, work_x voidptr, rows i32, k_dim i32, n_dim i32, stream cuda.Stream) int {
	if mtp.fp8_active && lin.w != unsafe { nil } && rows >= 1 && rows <= 8 {
		if sc := mtp.fp8_scales[u64(lin.w)] {
			return cuda.nc_gemv_fp8_e4m3_rowwise_f16(x, lin.w, sc, y, rows, k_dim, n_dim,
				stream)
		}
	}
	return nc_linear_proj(x, lin, y, work_x, rows, k_dim, n_dim, stream)
}

fn (m &Qwen4ExpModel) nc_can_use_mtp_shortlist(h i32, vocab i32) (bool, i32) {
	if m.nc.mtp_shortlist_disabled || !cuda.is_cuda_enabled() {
		return false, 0
	}
	if m.nc.d_mtp_sl_vals == unsafe { nil } || m.nc.d_mtp_sl_ids == unsafe { nil } {
		return false, 0
	}
	if m.nc.output_lin.bpw != 6 || !nc_is_gemv_4b6b(&m.nc.output_lin, h, vocab) {
		return false, 0
	}
	n_blocks := vocab >> 7
	if n_blocks <= 0 {
		return false, 0
	}
	mut sl_blocks := if m.nc.mtp_shortlist_num_blocks > 0 {
		i32(m.nc.mtp_shortlist_num_blocks)
	} else {
		i32(256)
	}
	if sl_blocks > 256 {
		sl_blocks = 256
	}
	if sl_blocks > n_blocks {
		sl_blocks = n_blocks
	}
	return sl_blocks > 0, sl_blocks
}

fn (mut m Qwen4ExpModel) quantize_nc_mtp_proj_fp8(lin &LinearTensor, in_dim int, out_dim int, mut scales map[u64]&f32, stream cuda.Stream) !LinearTensor {
	if lin.w == unsafe { nil } || lin.is_exl3 || lin.sc != unsafe { nil } || in_dim <= 0
		|| out_dim <= 0 {
		return *lin
	}
	w_bytes := u64(out_dim) * u64(in_dim)
	sc_bytes := u64(out_dim) * 4
	w_fp8 := cuda.malloc_device(w_bytes)!
	sc_dev := cuda.malloc_device(sc_bytes) or {
		cuda.free_device(w_fp8)
		return err
	}
	rc := cuda.nc_quant_f16_to_fp8_e4m3_rowwise(lin.w, w_fp8, unsafe { &f32(sc_dev) },
		i32(out_dim), i32(in_dim), stream)
	if rc != 0 {
		cuda.free_device(sc_dev)
		cuda.free_device(w_fp8)
		return error('quantize_nc_mtp_proj_fp8 failed (in=${in_dim}, out=${out_dim}, rc=${rc})')
	}
	m.nc.owned_dev_ptrs << w_fp8
	m.nc.owned_dev_ptrs << sc_dev
	scales[u64(w_fp8)] = unsafe { &f32(sc_dev) }
	return LinearTensor{
		w:         w_fp8
		sc:        sc_dev
		suh:       lin.suh
		svh:       lin.svh
		is_exl3:   false
		bpw:       8
		cb:        lin.cb
		global_sc: lin.global_sc
		out_dim:   lin.out_dim
	}
}

fn (mut m Qwen4ExpModel) quantize_nc_mtp_weights_fp8(mut mtp NemoChonkMtpWeights) ! {
	if !mtp.active || !cuda.is_cuda_enabled() || !cuda.supports_fp8_tc() {
		return
	}
	if os.getenv('ES_NC_MTP_FP8') == '0' {
		return
	}
	cfg := m.manifest.cfg
	h := cfg.hidden_size
	if h <= 0 {
		return
	}
	q_heads := if cfg.num_attention_heads > 0 { cfg.num_attention_heads } else { 32 }
	kv_heads := if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 }
	hd := if cfg.head_dim > 0 { cfg.head_dim } else { 256 }
	dsa_nh := if cfg.dsa_n_heads > 0 { cfg.dsa_n_heads } else { 16 }
	dsa_hd := if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 }
	latent_dim := if cfg.moe_expert_latent_dim > 0 { cfg.moe_expert_latent_dim } else { h }
	shared_inter := if cfg.shared_expert_intermediate_size > 0 {
		cfg.shared_expert_intermediate_size
	} else {
		cfg.moe_intermediate_size
	}
	dense_inter := cfg.intermediate_size
	mut scales := map[u64]&f32{}
	stream := m.streams.compute
	mtp.mtp_linear = m.quantize_nc_mtp_proj_fp8(&mtp.mtp_linear, h * 2, h, mut scales, stream)!
	mtp.layer.dsa_wq = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dsa_wq, h, q_heads * hd, mut scales, stream)!
	mtp.layer.dsa_wk = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dsa_wk, h, kv_heads * hd, mut scales, stream)!
	mtp.layer.dsa_wv = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dsa_wv, h, kv_heads * hd, mut scales, stream)!
	mtp.layer.dsa_wo = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dsa_wo, q_heads * hd, h, mut scales, stream)!
	mtp.layer.dsa_idx_wq_b = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dsa_idx_wq_b, h, dsa_nh * dsa_hd, mut scales, stream)!
	mtp.layer.dsa_idx_wk = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dsa_idx_wk, h, dsa_hd, mut scales, stream)!
	mtp.layer.dsa_idx_weights_proj = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dsa_idx_weights_proj, h, dsa_nh, mut scales, stream)!
	mtp.layer.routed_expert_down_proj = m.quantize_nc_mtp_proj_fp8(&mtp.layer.routed_expert_down_proj, h, latent_dim, mut scales, stream)!
	mtp.layer.routed_expert_up_proj = m.quantize_nc_mtp_proj_fp8(&mtp.layer.routed_expert_up_proj, latent_dim, h, mut scales, stream)!
	mtp.layer.shared_w1 = m.quantize_nc_mtp_proj_fp8(&mtp.layer.shared_w1, h, shared_inter, mut scales, stream)!
	mtp.layer.shared_w2 = m.quantize_nc_mtp_proj_fp8(&mtp.layer.shared_w2, shared_inter, h, mut scales, stream)!
	mtp.layer.dense_w1 = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dense_w1, h, dense_inter, mut scales, stream)!
	mtp.layer.dense_w2 = m.quantize_nc_mtp_proj_fp8(&mtp.layer.dense_w2, dense_inter, h, mut scales, stream)!
	if scales.len > 0 {
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(mtp_fp8_quant)')!
		mtp.fp8_scales = scales
		mtp.fp8_active = true
	}
}

fn (m &Qwen4ExpModel) run_nc_moe_aux_branch(lw &NemoChonkLayerWeights, rows i32, top_k i32, n_exp i32, latent_dim i32, moe_inter i32, h i32, clamp_scale f32, rms_eps f32, aux cuda.Stream) ! {
	nc_check(cuda.nc_moe_mxfp4_w1_act_f16(m.nc.moe_latent_buf, m.nc.moe_ids_buf, lw.d_w1_trellis,
		lw.d_w1_sc, m.nc.moe_batched_h_buf, rows, top_k, n_exp, latent_dim, moe_inter, clamp_scale, aux),
		'nc_moe_mxfp4_w1_act_f16(aux)')!
	nc_check(cuda.nc_moe_mxfp4_w2_accum_f16(m.nc.moe_batched_h_buf, m.nc.moe_ids_buf,
		m.nc.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_sc, m.nc.moe_sum_buf, rows, top_k, n_exp,
		moe_inter, latent_dim, aux), 'nc_moe_mxfp4_w2_accum_f16(aux)')!
	mut up_in := m.nc.moe_sum_buf
	if lw.routed_expert_norm != unsafe { nil } {
		nc_check(cuda.rmsnorm_f16(m.nc.moe_sum_buf, lw.routed_expert_norm, unsafe { nil },
			m.nc.moe_norm_buf, rows, latent_dim, rms_eps, 0, 0, aux), 'rmsnorm_f16(routed_expert_norm_aux)')!
		up_in = m.nc.moe_norm_buf
	}
	nc_check(cuda.nc_gemv_4b6b_f16(up_in, lw.routed_expert_up_proj.w, lw.routed_expert_up_proj.suh,
		lw.routed_expert_up_proj.svh, m.nc.sub_out_buf, rows, latent_dim, h,
		i32(lw.routed_expert_up_proj.bpw), 1, aux), 'nc_gemv_4b6b_f16(routed_expert_up_proj_aux)')!
}

fn (m &Qwen4ExpModel) prewarm_nc_graph_scratch(max_rows i32, has_mxfp4_moe bool, latent_dim i32, stream cuda.Stream) ! {
	cfg := m.manifest.cfg
	pw_rows := if max_rows > 0 { max_rows } else { i32(8) }
	gemv_rows := if pw_rows > 8 { i32(8) } else { pw_rows }
	q_heads_pw := i32(if cfg.num_attention_heads > 0 { cfg.num_attention_heads } else { 32 })
	hd_pw := i32(if cfg.head_dim > 0 { cfg.head_dim } else { 256 })
	if has_mxfp4_moe {
		nc_check(cuda.nc_moe_mxfp4_prewarm_scratch(pw_rows, latent_dim, stream), 'nc_moe_mxfp4_prewarm_scratch')!
	}
	nc_check(cuda.nc_dsa_indexer_prewarm_scratch(pw_rows, stream), 'nc_dsa_indexer_prewarm_scratch')!
	nc_check(cuda.nc_dsa_indexer_fp8_prewarm_scratch(pw_rows, stream),
		'nc_dsa_indexer_fp8_prewarm_scratch')!
	if q_heads_pw > 0 && q_heads_pw <= 128 && (hd_pw == 128 || hd_pw == 256) {
		nc_check(cuda.nc_dsa_attn_prewarm_scratch(pw_rows, q_heads_pw, hd_pw, stream),
			'nc_dsa_attn_prewarm_scratch')!
		nc_check(cuda.nc_dsa_attn_mqa_prewarm_scratch(pw_rows, q_heads_pw, hd_pw, stream),
			'nc_dsa_attn_mqa_prewarm_scratch')!
	}
	nc_check(cuda.nc_gemv_4b6b_prewarm_scratch(gemv_rows, 18432, 16, stream), 'nc_gemv_4b6b_prewarm_scratch')!
}

@[unsafe]
fn (mut m Qwen4ExpModel) load_nc_f32_first(mut sl loader.ShardLoader, bases []string, dry_run bool) !&f32 {
	for b in bases {
		if _ := m.manifest.resolve_quant_tensor(b) {
			if dry_run || !cuda.is_cuda_enabled() {
				ptr, _, _, _, _, _, _, _, _ := m.try_load_ptr(mut sl, b)
				return unsafe { &f32(ptr) }
			}
			mut vals := []f32{}
			qdesc := m.manifest.resolve_quant_tensor(b) or {
				return error('NemoChonk host f32 tensor not found: ${b}')
			}
			if m.fitq_weights.active && qdesc.weight.meta.dtype == loader.fitq_decoded_dtype {
				bits := m.fitq_decode_engine_f16(qdesc.weight.meta.name)!
				vals = []f32{len: bits.len}
				for i, b16 in bits {
					vals[i] = loader.fitq_f16_to_f32(b16)
				}
			} else if m.exlr8_weights.active
				&& (qdesc.weight.meta.dtype == loader.exlr8_decoded_f16
				|| qdesc.weight.meta.dtype == loader.exlr8_decoded_f32) {
				vals = m.exlr8_host_f32_tensor(b)!
			} else {
				vals = sl.load_widened_f32(b)!
			}
			if vals.len == 0 {
				return unsafe { nil }
			}
			nbytes := u64(vals.len) * 4
			dev_ptr := cuda.malloc_device(nbytes)!
			rc := m.streams.dma_h2d_sync(dev_ptr, vals.data, nbytes)
			if rc != 0 {
				cuda.free_device(dev_ptr)
				nc_check(rc, 'dma_h2d_sync(${b})')!
			}
			m.nc.owned_dev_ptrs << dev_ptr
			return unsafe { &f32(dev_ptr) }
		}
	}
	return unsafe { nil }
}

fn (mut m Qwen4ExpModel) load_nc_conn(mut sl loader.ShardLoader, prefix string, dry_run bool) !NemoChonkConnectionWeights {
	r_ptr := unsafe {
		m.load_nc_f32_first(mut sl, [
			'${prefix}.reader.read_logit',
			'${prefix}.read_logit',
			'${prefix}.read_logits',
		], dry_run)!
	}
	w_ptr := unsafe {
		m.load_nc_f32_first(mut sl, [
			'${prefix}.writer.write_logit',
			'${prefix}.write_logit',
			'${prefix}.write_logits',
		], dry_run)!
	}
	ret_ptr := unsafe {
		m.load_nc_f32_first(mut sl, [
			'${prefix}.writer.discount.retention_logit',
			'${prefix}.retention_logit',
			'${prefix}.retention_logits',
		], dry_run)!
	}
	return NemoChonkConnectionWeights{
		read_logit:      r_ptr
		write_logit:     w_ptr
		retention_logit: ret_ptr
	}
}

fn (mut m Qwen4ExpModel) load_nc_layer_container(mut sl loader.ShardLoader, prefix string, container_idx int, num_experts int, dry_run bool) !NemoChonkLayerWeights {
	attn_conn := m.load_nc_conn(mut sl, '${prefix}.attention_connection', dry_run)!
	ffn_conn := m.load_nc_conn(mut sl, '${prefix}.ffn_connection', dry_run)!
	attn_norm, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention_norm',
	])
	ffn_norm, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.ffn_norm',
	])

	// GDP projections and parameters
	gdp_wq := m.load_linear_first(mut sl, ['${prefix}.attention.wq', '${prefix}.gdp.wq',
		'${prefix}.wq'])
	gdp_wk := m.load_linear_first(mut sl, ['${prefix}.attention.wk', '${prefix}.gdp.wk',
		'${prefix}.wk'])
	gdp_wv := m.load_linear_first(mut sl, ['${prefix}.attention.wv', '${prefix}.gdp.wv',
		'${prefix}.wv'])
	gdp_wo_gate := m.load_linear_first(mut sl, ['${prefix}.attention.wo_gate', '${prefix}.gdp.wo_gate',
		'${prefix}.wo_gate'])
	gdp_w_decay := m.load_linear_first(mut sl, ['${prefix}.attention.w_decay', '${prefix}.gdp.w_decay',
		'${prefix}.w_decay'])
	gdp_w_beta := m.load_linear_first(mut sl, ['${prefix}.attention.w_beta', '${prefix}.gdp.w_beta',
		'${prefix}.w_beta'])
	gdp_q_conv, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.q_conv1d',
		'${prefix}.gdp.q_conv1d',
		'${prefix}.q_conv1d',
	])
	gdp_k_conv, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.k_conv1d',
		'${prefix}.gdp.k_conv1d',
		'${prefix}.k_conv1d',
	])
	gdp_v_conv, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.v_conv1d',
		'${prefix}.gdp.v_conv1d',
		'${prefix}.v_conv1d',
	])
	gdp_a_log := unsafe {
		m.load_nc_f32_first(mut sl, ['${prefix}.attention.decay.A_log',
			'${prefix}.gdp.decay.A_log', '${prefix}.decay.A_log'], dry_run)!
	}
	gdp_dt_bias := unsafe {
		m.load_nc_f32_first(mut sl, ['${prefix}.attention.decay.dt_bias',
			'${prefix}.gdp.decay.dt_bias', '${prefix}.decay.dt_bias'], dry_run)!
	}
	gdp_o_norm, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.o_norm',
		'${prefix}.gdp.o_norm',
		'${prefix}.o_norm',
	])
	gdp_wo := m.load_linear_first(mut sl, ['${prefix}.attention.wo', '${prefix}.gdp.wo',
		'${prefix}.wo'])

	// DSA projections and indexer
	dsa_wq := gdp_wq
	dsa_wk := gdp_wk
	dsa_wv := gdp_wv
	dsa_wo := gdp_wo
	idx_qin, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.indexer.q_input_norm',
		'${prefix}.indexer.q_input_norm',
	])
	idx_qin_b, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.indexer.q_input_norm.bias',
		'${prefix}.indexer.q_input_norm.bias',
	])
	idx_wq_b := m.load_linear_first(mut sl, [
		'${prefix}.attention.indexer.wq_b',
		'${prefix}.indexer.wq_b',
	])
	idx_wk := m.load_linear_first(mut sl, [
		'${prefix}.attention.indexer.wk',
		'${prefix}.indexer.wk',
	])
	idx_kn_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.indexer.k_norm',
		'${prefix}.indexer.k_norm',
	])
	idx_kn_b, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.attention.indexer.k_norm.bias',
		'${prefix}.indexer.k_norm.bias',
	])
	idx_wp := m.load_linear_first(mut sl, [
		'${prefix}.attention.indexer.weights_proj',
		'${prefix}.indexer.weights_proj',
	])

	// Dense FFN
	dense_w1 := m.load_linear_first(mut sl, ['${prefix}.ffn.ffn.w1', '${prefix}.feed_forward.w1',
		'${prefix}.ffn.w1'])
	dense_w2 := m.load_linear_first(mut sl, ['${prefix}.ffn.ffn.w2', '${prefix}.feed_forward.w2',
		'${prefix}.ffn.w2'])

	// Latent Shortcut MoE
	sc_reader := unsafe {
		m.load_nc_f32_first(mut sl, [
			'${prefix}.shortcut_moe_reader.read_logit',
			'${prefix}.ffn.shortcut_moe_reader.read_logit',
		], dry_run)!
	}
	sc_pre_norm, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.shortcut_moe_pre_norm',
		'${prefix}.ffn.shortcut_moe_pre_norm',
	])
	moe_gate, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.ffn.gate',
		'${prefix}.feed_forward.gate',
		'${prefix}.gate',
	])
	moe_rb := unsafe {
		m.load_nc_f32_first(mut sl, [
			'${prefix}.ffn.router_biases',
			'${prefix}.feed_forward.router_biases',
			'${prefix}.router_biases',
		], dry_run)!
	}
	routed_down := m.load_linear_first(mut sl, [
		'${prefix}.ffn.routed_expert_down_proj',
		'${prefix}.feed_forward.routed_expert_down_proj',
		'${prefix}.routed_expert_down_proj',
	])
	routed_norm, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'${prefix}.ffn.routed_expert_norm',
		'${prefix}.feed_forward.routed_expert_norm',
		'${prefix}.routed_expert_norm',
	])
	routed_up := m.load_linear_first(mut sl, [
		'${prefix}.ffn.routed_expert_up_proj',
		'${prefix}.feed_forward.routed_expert_up_proj',
		'${prefix}.routed_expert_up_proj',
	])
	mut experts := []NemoChonkExpertWeights{}
	if moe_gate != unsafe { nil } && num_experts > 0 {
		experts = []NemoChonkExpertWeights{cap: num_experts}
		for e := 0; e < num_experts; e++ {
			ew1 := m.load_linear_first(mut sl, [
				'${prefix}.ffn.experts.${e}.w1',
				'${prefix}.feed_forward.experts.${e}.w1',
				'${prefix}.experts.${e}.w1',
			])
			ew2 := m.load_linear_first(mut sl, [
				'${prefix}.ffn.experts.${e}.w2',
				'${prefix}.feed_forward.experts.${e}.w2',
				'${prefix}.experts.${e}.w2',
			])
			experts << NemoChonkExpertWeights{
				w1: ew1
				w2: ew2
			}
		}
	}
	mut d_w1_trellis := unsafe { &voidptr(nil) }
	mut d_w1_suh := unsafe { &voidptr(nil) }
	mut d_w1_svh := unsafe { &voidptr(nil) }
	mut d_w1_sc := unsafe { &voidptr(nil) }
	mut d_w2_trellis := unsafe { &voidptr(nil) }
	mut d_w2_suh := unsafe { &voidptr(nil) }
	mut d_w2_svh := unsafe { &voidptr(nil) }
	mut d_w2_sc := unsafe { &voidptr(nil) }
	mut moe_exp_w1_bpw := i32(0)
	mut moe_exp_w1_cb := i32(0)
	mut moe_exp_w2_bpw := i32(0)
	mut moe_exp_w2_cb := i32(0)
	mut moe_use_gpu_batched := false
	mut moe_use_gpu_mxfp4 := false
	if !dry_run && experts.len > 0 {
		mut all_uniform_mul24 := true
		for e in experts {
			if !e.w1.is_exl3 || e.w1.bpw != 3 || e.w1.cb != 5 || !e.w2.is_exl3
				|| e.w2.bpw != 107 || e.w2.cb != 5 {
				all_uniform_mul24 = false
				break
			}
		}
		if all_uniform_mul24 {
			mut w1_t := []voidptr{cap: experts.len}
			mut w1_su := []voidptr{cap: experts.len}
			mut w1_sv := []voidptr{cap: experts.len}
			mut w2_t := []voidptr{cap: experts.len}
			mut w2_su := []voidptr{cap: experts.len}
			mut w2_sv := []voidptr{cap: experts.len}
			for e in experts {
				w1_t << e.w1.w
				w1_su << e.w1.suh
				w1_sv << e.w1.svh
				w2_t << e.w2.w
				w2_su << e.w2.suh
				w2_sv << e.w2.svh
			}
			d_w1_trellis = sl.alloc_ptr_table(w1_t, &m.streams)!
			d_w1_suh = sl.alloc_ptr_table(w1_su, &m.streams)!
			d_w1_svh = sl.alloc_ptr_table(w1_sv, &m.streams)!
			d_w2_trellis = sl.alloc_ptr_table(w2_t, &m.streams)!
			d_w2_suh = sl.alloc_ptr_table(w2_su, &m.streams)!
			d_w2_svh = sl.alloc_ptr_table(w2_sv, &m.streams)!
			moe_exp_w1_bpw = 3
			moe_exp_w1_cb = 5
			moe_exp_w2_bpw = 107
			moe_exp_w2_cb = 5
			moe_use_gpu_batched = true
		} else {
			mut all_mxfp4 := true
			for e in experts {
				if e.w1.is_exl3 || e.w1.w == unsafe { nil } || e.w1.sc == unsafe { nil }
					|| e.w2.is_exl3 || e.w2.w == unsafe { nil } || e.w2.sc == unsafe { nil } {
					all_mxfp4 = false
					break
				}
			}
			if all_mxfp4 {
				mut w1_t := []voidptr{cap: experts.len}
				mut w1_s := []voidptr{cap: experts.len}
				mut w2_t := []voidptr{cap: experts.len}
				mut w2_s := []voidptr{cap: experts.len}
				for e in experts {
					w1_t << e.w1.w
					w1_s << e.w1.sc
					w2_t << e.w2.w
					w2_s << e.w2.sc
				}
				d_w1_trellis = sl.alloc_ptr_table(w1_t, &m.streams)!
				d_w1_sc = sl.alloc_ptr_table(w1_s, &m.streams)!
				d_w2_trellis = sl.alloc_ptr_table(w2_t, &m.streams)!
				d_w2_sc = sl.alloc_ptr_table(w2_s, &m.streams)!
				moe_use_gpu_mxfp4 = true
			}
		}
	}

	shared_w1 := m.load_linear_first(mut sl, [
		'${prefix}.ffn.shared_experts.w1',
		'${prefix}.feed_forward.shared_experts.w1',
		'${prefix}.shared_experts.w1',
	])
	shared_w2 := m.load_linear_first(mut sl, [
		'${prefix}.ffn.shared_experts.w2',
		'${prefix}.feed_forward.shared_experts.w2',
		'${prefix}.shared_experts.w2',
	])

	return NemoChonkLayerWeights{
		container_idx:             container_idx
		attn_conn:                 attn_conn
		ffn_conn:                  ffn_conn
		attention_norm:            attn_norm
		ffn_norm:                  ffn_norm
		gdp_wq:                    gdp_wq
		gdp_wk:                    gdp_wk
		gdp_wv:                    gdp_wv
		gdp_wo_gate:               gdp_wo_gate
		gdp_w_decay:               gdp_w_decay
		gdp_w_beta:                gdp_w_beta
		gdp_q_conv1d:              gdp_q_conv
		gdp_k_conv1d:              gdp_k_conv
		gdp_v_conv1d:              gdp_v_conv
		gdp_a_log:                 gdp_a_log
		gdp_dt_bias:               gdp_dt_bias
		gdp_o_norm:                gdp_o_norm
		gdp_wo:                    gdp_wo
		dsa_wq:                    dsa_wq
		dsa_wk:                    dsa_wk
		dsa_wv:                    dsa_wv
		dsa_wo:                    dsa_wo
		dsa_idx_q_input_norm:      idx_qin
		dsa_idx_q_input_norm_b:    idx_qin_b
		dsa_idx_wq_b:              idx_wq_b
		dsa_idx_wk:                idx_wk
		dsa_idx_k_norm_w:          idx_kn_w
		dsa_idx_k_norm_b:          idx_kn_b
		dsa_idx_weights_proj:      idx_wp
		dense_w1:                  dense_w1
		dense_w2:                  dense_w2
		shortcut_moe_reader_logit: sc_reader
		shortcut_moe_pre_norm:     sc_pre_norm
		moe_gate:                  moe_gate
		moe_router_biases:         moe_rb
		routed_expert_down_proj:   routed_down
		routed_expert_norm:        routed_norm
		routed_expert_up_proj:     routed_up
		experts:                   experts
		d_w1_trellis:              d_w1_trellis
		d_w1_suh:                  d_w1_suh
		d_w1_svh:                  d_w1_svh
		d_w1_sc:                   d_w1_sc
		d_w2_trellis:              d_w2_trellis
		d_w2_suh:                  d_w2_suh
		d_w2_svh:                  d_w2_svh
		d_w2_sc:                   d_w2_sc
		moe_exp_w1_bpw:            moe_exp_w1_bpw
		moe_exp_w1_cb:             moe_exp_w1_cb
		moe_exp_w2_bpw:            moe_exp_w2_bpw
		moe_exp_w2_cb:             moe_exp_w2_cb
		moe_use_gpu_batched:       moe_use_gpu_batched
		moe_use_gpu_mxfp4:         moe_use_gpu_mxfp4
		shared_w1:                 shared_w1
		shared_w2:                 shared_w2
	}
}

fn (mut m Qwen4ExpModel) load_nemochonk_weights(dry_run bool) !int {
	if m.nc.loaded {
		m.free_nemochonk_resources()
	}
	if m.device_arena.region_ptrs.len == 0 {
		m.init_device_arenas(dry_run)!
	}
	if loader.exlr8_manifest_is_exlr8(&m.manifest) && !m.exlr8_weights.active {
		m.exlr8_open_session()!
	}
	mut sl := loader.new_shard_loader(m.manifest, &m.device_arena, dry_run)
	defer {
		sl.cleanup()
	}
	if m.exlr8_weights.active && m.fitq_weights.active {
		return error('load_nemochonk_weights: manifest ${m.manifest.dir} is both FITQ and EXLR8; refusing ambiguous format')
	}
	if m.exlr8_weights.active {
		// EXLR8: decode every release tensor once into the weight arena; never
		// run the raw shard preload path on an EXLR8 release folder.
		decoded := m.exlr8_preload_weights(mut sl)!
		if decoded <= 0 {
			return error('load_nemochonk_weights: EXLR8 release ${m.manifest.dir} decoded no loadable tensors')
		}
	} else if m.fitq_weights.active {
		// FITQ: decode every non-exact record once into the weight arena; never
		// run the raw shard preload path on an encoded .fitq container.
		decoded := m.fitq_preload_weights(mut sl)!
		if decoded <= 0 {
			return error('load_nemochonk_weights: FITQ container ${m.fitq_weights.fitq_file.path} decoded no loadable tensors')
		}
	} else if m.device_arena.weights_warm {
		warm_n := sl.populate_warm_device_ptrs(false)!
		if warm_n <= 0 {
			return error('load_nemochonk_weights: weights_warm=true populated 0 warm device tensors')
		}
	} else if !dry_run && cuda.is_cuda_enabled() {
		pre_n := sl.preload_shards_parallel(&m.streams, false)!
		if pre_n <= 0 {
			return error('load_nemochonk_weights: preload_shards_parallel loaded 0 tensors')
		}
	}

	tok_embeddings_lin := m.load_linear_first(mut sl, [
		'tok_embeddings',
		'model.embed_tokens',
		'model.language_model.embed_tokens',
	])
	emb_w := tok_embeddings_lin.w
	norm_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'norm',
		'model.norm',
		'model.language_model.norm',
	])
	mut out_lin := m.load_linear_first(mut sl, ['output', 'lm_head'])
	if out_lin.w == unsafe { nil } && m.manifest.cfg.tied_embeddings {
		out_lin = tok_embeddings_lin
	}
	pruned_planes, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'output.w_planes',
		'lm_head.w_planes',
	])
	pruned_scales, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'output.row_scales',
		'lm_head.row_scales',
	])
	pruned_num_planes := if pruned_planes != unsafe { nil } && pruned_scales != unsafe { nil } {
		i32(if out_lin.bpw == 4 { 4 } else { 6 })
	} else {
		i32(0)
	}
	ro_logit := unsafe {
		m.load_nc_f32_first(mut sl, [
			'wide_residual_readout.read_logit',
			'wide_residual_readout.read_logits',
		], dry_run)!
	}

	n_containers := if m.manifest.cfg.num_weight_layers > 0 {
		m.manifest.cfg.num_weight_layers
	} else if m.manifest.cfg.num_hidden_layers > 0 {
		m.manifest.cfg.num_hidden_layers
	} else {
		44
	}
	mut container_for_weight := []int{len: n_containers, init: -1}
	for sp in m.manifest.cfg.layer_specs {
		if sp.weight_layer_idx >= 0 && sp.weight_layer_idx < n_containers
			&& container_for_weight[sp.weight_layer_idx] < 0 {
			container_for_weight[sp.weight_layer_idx] = sp.container_idx
		}
	}
	n_exp := m.manifest.cfg.num_experts
	mut layers := []NemoChonkLayerWeights{cap: n_containers}
	for i := 0; i < n_containers; i++ {
		cidx := if container_for_weight[i] >= 0 { container_for_weight[i] } else { i }
		layers << m.load_nc_layer_container(mut sl, 'layers.${cidx}', cidx, n_exp, dry_run)!
	}

	// MTP weights
	mtp_nh, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp_norm_h'])
	mtp_ne, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp_norm_e'])
	mtp_lin := m.load_linear_first(mut sl, ['mtp_linear'])
	mtp_n, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp_norm'])
	mtp_active := m.manifest.cfg.mtp_depth > 0 || mtp_lin.w != unsafe { nil }
	mtp_layer := if mtp_active {
		m.load_nc_layer_container(mut sl, 'mtp_layers.0', 0, n_exp, dry_run)!
	} else {
		NemoChonkLayerWeights{}
	}
	mut mtp_weights := NemoChonkMtpWeights{
		active:     mtp_active
		mtp_norm_h: mtp_nh
		mtp_norm_e: mtp_ne
		mtp_linear: mtp_lin
		mtp_norm:   mtp_n
		layer:      mtp_layer
	}
	if !dry_run && mtp_active {
		m.quantize_nc_mtp_weights_fp8(mut mtp_weights)!
	}

	m.nc = NemoChonkRuntimeState{
		loaded:                   true
		tok_embeddings:           emb_w
		tok_embeddings_lin:       tok_embeddings_lin
		final_norm:               norm_w
		output_lin:               out_lin
		wide_res_readout_logit:   ro_logit
		layers:                   layers
		owned_dev_ptrs:           m.nc.owned_dev_ptrs
		mtp_shortlist_disabled:   os.getenv('ES_NC_MTP_SHORTLIST') == '0'
		mtp_subvocab:             NemoChonkMtpSubvocabState{
			disabled:   os.getenv('ES_NC_MTP_SUBVOCAB') == '0'
			active_cap: nc_parse_clamped_env('ES_NC_MTP_SUBVOCAB_CAP', 3072, 512, 8192)!
		}
		mtp_ring_enabled:         os.getenv('ES_NC_MTP_SINK_RING') != '0'
		mtp_coprune_enabled:      os.getenv('ES_NC_MTP_COPRUNE') != '0'
		mtp_coprune_k_min:        nc_parse_clamped_env('ES_NC_MTP_COPRUNE_KMIN', 4, 1, 16)!
		lmhead_pruned_disabled:   os.getenv('ES_NC_LMHEAD_PRUNED') == '0'
		lmhead_pruned_planes:     pruned_planes
		lmhead_pruned_scales:     pruned_scales
		lmhead_pruned_num_planes: pruned_num_planes
		treewy_enabled:           os.getenv('ES_NC_TREEWY') != '0'
		unwrite_enabled:          os.getenv('ES_NC_UNWRITE') != '0'
		mtp:                      mtp_weights
	}
	if !dry_run && pruned_num_planes > 0 && !m.nc.lmhead_pruned_disabled {
		m.ensure_nc_lmhead_pruned_scratch(16, m.manifest.cfg.vocab_size, 1)!
	}
	if !dry_run {
		m.validate_nemochonk_weights()!
		if m.vision_enc != unsafe { nil } {
			m.vision_enc.set_device_weights(sl.device_ptrs)
		}
	}
	m.loaded_tensors = sl.loaded_count
	return m.loaded_tensors
}

fn (m &Qwen4ExpModel) validate_nemochonk_weights() ! {
	if m.manifest.cfg.layer_specs.len == 0 {
		return error('nemochonk weight validation failed: layer_specs is empty')
	}
	if m.nc.tok_embeddings == unsafe { nil } {
		return error('nemochonk weight validation failed: tok_embeddings is nil')
	}
	if m.nc.final_norm == unsafe { nil } {
		return error('nemochonk weight validation failed: final_norm is nil')
	}
	if m.nc.output_lin.w == unsafe { nil } {
		return error('nemochonk weight validation failed: output_lin.w is nil')
	}
	if m.nc.wide_res_readout_logit == unsafe { nil } {
		return error('nemochonk weight validation failed: wide_res_readout_logit is nil')
	}
	n_exp := m.manifest.cfg.num_experts
	for idx, sp in m.manifest.cfg.layer_specs {
		if sp.weight_layer_idx < 0 || sp.weight_layer_idx >= m.nc.layers.len {
			return error('nemochonk weight validation failed: layer_spec[${idx}] weight_layer_idx=${sp.weight_layer_idx} out of range (len=${m.nc.layers.len})')
		}
		lw := m.nc.layers[sp.weight_layer_idx]
		if sp.has_gdp {
			if lw.attn_conn.read_logit == unsafe { nil } || lw.attn_conn.write_logit == unsafe { nil }
				|| lw.attn_conn.retention_logit == unsafe { nil } {
				return error('nemochonk weight validation failed: GDP layer ${sp.container_idx} missing attn_conn logits')
			}
			if lw.attention_norm == unsafe { nil } || lw.gdp_o_norm == unsafe { nil } {
				return error('nemochonk weight validation failed: GDP layer ${sp.container_idx} missing norm weights')
			}
			if lw.gdp_wq.w == unsafe { nil } || lw.gdp_wk.w == unsafe { nil }
				|| lw.gdp_wv.w == unsafe { nil } || lw.gdp_wo_gate.w == unsafe { nil }
				|| lw.gdp_w_decay.w == unsafe { nil } || lw.gdp_w_beta.w == unsafe { nil }
				|| lw.gdp_wo.w == unsafe { nil } {
				return error('nemochonk weight validation failed: GDP layer ${sp.container_idx} missing linear projections')
			}
			if lw.gdp_q_conv1d == unsafe { nil } || lw.gdp_k_conv1d == unsafe { nil }
				|| lw.gdp_v_conv1d == unsafe { nil } || lw.gdp_a_log == unsafe { nil }
				|| lw.gdp_dt_bias == unsafe { nil } {
				return error('nemochonk weight validation failed: GDP layer ${sp.container_idx} missing conv/decay params')
			}
		}
		if sp.has_dsa {
			if lw.attn_conn.read_logit == unsafe { nil } || lw.attn_conn.write_logit == unsafe { nil }
				|| lw.attn_conn.retention_logit == unsafe { nil } {
				return error('nemochonk weight validation failed: DSA layer ${sp.container_idx} missing attn_conn logits')
			}
			if lw.attention_norm == unsafe { nil } {
				return error('nemochonk weight validation failed: DSA layer ${sp.container_idx} missing attention_norm')
			}
			if lw.dsa_wq.w == unsafe { nil } || lw.dsa_wk.w == unsafe { nil }
				|| lw.dsa_wv.w == unsafe { nil } || lw.dsa_wo.w == unsafe { nil } {
				return error('nemochonk weight validation failed: DSA layer ${sp.container_idx} missing attention projections')
			}
			if lw.dsa_idx_q_input_norm == unsafe { nil } || lw.dsa_idx_k_norm_w == unsafe { nil } {
				return error('nemochonk weight validation failed: DSA layer ${sp.container_idx} missing indexer norm weights')
			}
			if lw.dsa_idx_wq_b.w == unsafe { nil } || lw.dsa_idx_wk.w == unsafe { nil }
				|| lw.dsa_idx_weights_proj.w == unsafe { nil } {
				return error('nemochonk weight validation failed: DSA layer ${sp.container_idx} missing indexer projections')
			}
		}
		if sp.has_dense_ffn {
			if lw.ffn_conn.read_logit == unsafe { nil } || lw.ffn_conn.write_logit == unsafe { nil }
				|| lw.ffn_conn.retention_logit == unsafe { nil } {
				return error('nemochonk weight validation failed: dense FFN layer ${sp.container_idx} missing ffn_conn logits')
			}
			if lw.ffn_norm == unsafe { nil } || lw.dense_w1.w == unsafe { nil }
				|| lw.dense_w2.w == unsafe { nil } {
				return error('nemochonk weight validation failed: dense FFN layer ${sp.container_idx} missing norm/weights')
			}
		}
		if sp.has_moe {
			if lw.ffn_conn.write_logit == unsafe { nil }
				|| lw.ffn_conn.retention_logit == unsafe { nil } {
				return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} missing ffn_conn write/retention logits')
			}
			if lw.shortcut_moe_reader_logit == unsafe { nil } && lw.ffn_conn.read_logit == unsafe { nil } {
				return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} missing reader logit')
			}
			if lw.shortcut_moe_pre_norm == unsafe { nil } && lw.ffn_norm == unsafe { nil } {
				return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} missing pre-norm')
			}
			if lw.moe_gate == unsafe { nil } || lw.moe_router_biases == unsafe { nil } {
				return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} missing router weights')
			}
			if lw.routed_expert_down_proj.w == unsafe { nil } || lw.routed_expert_norm == unsafe { nil }
				|| lw.routed_expert_up_proj.w == unsafe { nil } {
				return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} missing routed_expert_* weights')
			}
			if lw.shared_w1.w == unsafe { nil } || lw.shared_w2.w == unsafe { nil } {
				return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} missing shared_w1/shared_w2 weights')
			}
			if n_exp <= 0 || lw.experts.len < n_exp {
				return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} has ${lw.experts.len} experts, need ${n_exp}')
			}
			for e := 0; e < n_exp; e++ {
				if lw.experts[e].w1.w == unsafe { nil } || lw.experts[e].w2.w == unsafe { nil } {
					return error('nemochonk weight validation failed: MoE layer ${sp.container_idx} expert ${e} missing w1/w2')
				}
			}
		}
	}
	if m.nc.mtp.active {
		mtp := m.nc.mtp
		if mtp.mtp_norm_h == unsafe { nil } || mtp.mtp_norm_e == unsafe { nil }
			|| mtp.mtp_linear.w == unsafe { nil } || mtp.mtp_norm == unsafe { nil } {
			return error('nemochonk weight validation failed: MTP head missing norm or linear weights')
		}
		mlw := mtp.layer
		if mlw.attention_norm == unsafe { nil } || mlw.dsa_wq.w == unsafe { nil }
			|| mlw.dsa_wk.w == unsafe { nil } || mlw.dsa_wv.w == unsafe { nil }
			|| mlw.dsa_wo.w == unsafe { nil } {
			return error('nemochonk weight validation failed: MTP layer missing DSA attention weights')
		}
		if mlw.dsa_idx_q_input_norm == unsafe { nil } || mlw.dsa_idx_k_norm_w == unsafe { nil }
			|| mlw.dsa_idx_wq_b.w == unsafe { nil } || mlw.dsa_idx_wk.w == unsafe { nil }
			|| mlw.dsa_idx_weights_proj.w == unsafe { nil } {
			return error('nemochonk weight validation failed: MTP layer missing DSA indexer weights')
		}
		if mlw.ffn_norm == unsafe { nil } {
			return error('nemochonk weight validation failed: MTP layer missing ffn_norm')
		}
		if mlw.moe_gate != unsafe { nil } {
			if mlw.moe_router_biases == unsafe { nil } {
				return error('nemochonk weight validation failed: MTP MoE layer missing moe_router_biases')
			}
			if mlw.routed_expert_down_proj.w == unsafe { nil }
				|| mlw.routed_expert_norm == unsafe { nil }
				|| mlw.routed_expert_up_proj.w == unsafe { nil } {
				return error('nemochonk weight validation failed: MTP MoE layer missing routed_expert_* weights')
			}
			if mlw.shared_w1.w == unsafe { nil } || mlw.shared_w2.w == unsafe { nil } {
				return error('nemochonk weight validation failed: MTP MoE layer missing shared_w1/shared_w2 weights')
			}
			if n_exp <= 0 || mlw.experts.len < n_exp {
				return error('nemochonk weight validation failed: MTP MoE layer has ${mlw.experts.len} experts, need ${n_exp}')
			}
			for e := 0; e < n_exp; e++ {
				if mlw.experts[e].w1.w == unsafe { nil } || mlw.experts[e].w2.w == unsafe { nil } {
					return error('nemochonk weight validation failed: MTP MoE layer expert ${e} missing w1/w2')
				}
			}
		} else if mlw.dense_w1.w == unsafe { nil } || mlw.dense_w2.w == unsafe { nil } {
			return error('nemochonk weight validation failed: MTP layer missing dense_w1/dense_w2')
		}
	}
}
