module model

import config
import cuda
import loader
import multimodal

pub enum LayerKind {
	gated_delta_net
	qsa_full_attention
}

pub struct LayerSpec {
pub:
	idx         int
	kind        LayerKind
	has_qsa     bool
	has_moe     bool
	has_hc_mix  bool
	post_slot_b bool
}

pub struct LayerRuntimeWeights {
pub:
	idx         int
	kind        LayerKind
	in_norm_w   voidptr
	post_norm_w voidptr
	q_proj      voidptr
	q_scales    voidptr
	k_proj      voidptr
	k_scales    voidptr
	v_proj      voidptr
	v_scales    voidptr
	o_proj      voidptr
	o_scales    voidptr
	q_norm_w    voidptr
	k_norm_w    voidptr
	idx_q_proj  voidptr
	idx_k_proj  voidptr
	gdn_qkvz    voidptr
	gdn_scales  voidptr
	gdn_conv_w  voidptr
	gdn_conv_b  voidptr
	gdn_out     voidptr
	moe_router  voidptr
	moe_experts voidptr
	shared_gate voidptr
	shared_up   voidptr
	shared_down voidptr
	hc_proj_h   voidptr
	hc_upx_h    voidptr
	hc_w_h      voidptr
	use_exl3    bool
	bpw         int = 4
	codebook_id int = 1
	global_sc   f32 = 1.0
}

pub struct HyperConnectionSlots {
pub mut:
	post_a voidptr
	post_b voidptr
	dots   voidptr
	proj_m int = 4
}

pub struct GdnRuntimeBuffers {
pub mut:
	base_conv_state  voidptr
	base_ssm_state   voidptr
	stage_conv_state voidptr
	stage_ssm_state  voidptr
}

pub struct KvRuntimeBuffers {
pub mut:
	k_nvfp4          voidptr
	k_scales_e4m3    voidptr
	k_mean_fp16      voidptr
	v_nvfp4          voidptr
	v_scales_e4m3    voidptr
	sealkv_fp16      voidptr
	qsa_k_pooled     voidptr
	qsa_topk_indices &i32 = unsafe { nil }
	page_fp16_slot   &i32 = unsafe { nil }
	d_positions      &i32 = unsafe { nil }
	d_seqlens        &i32 = unsafe { nil }
	d_block_table    &i32 = unsafe { nil }
	d_slots          &i32 = unsafe { nil }
	max_blocks       int = 4096
	qsa_cr           int = 16
	qsa_topk         int = 64
}

pub struct ActivationScratch {
pub mut:
	hidden        voidptr
	residual      voidptr
	normed        voidptr
	q_buf         voidptr
	k_buf         voidptr
	v_buf         voidptr
	attn_out      voidptr
	gate_buf      voidptr
	up_buf        voidptr
	moe_out       voidptr
	router_logits voidptr
	logits        &f32 = unsafe { nil }
	d_out_tokens  &i32 = unsafe { nil }
	d_out_logprob &f32 = unsafe { nil }
	lm_head_w     voidptr
	final_norm_w  voidptr
}

pub struct LoraPassOverlay {
pub:
	pass_idx int
	active   bool
	rank     int
	alpha    f32 = 1.0
pub mut:
	a_ptrs map[string]voidptr
	b_ptrs map[string]voidptr
}

pub struct LoopPassState {
pub mut:
	configured_passes int = 1
	current_pass      int
	overlays          []LoraPassOverlay
}

pub struct MtpHeadDesc {
pub mut:
	active        bool
	num_heads     int = 1
	proj_w        voidptr
	norm_w        voidptr
	lm_head_w     voidptr
	next_hidden   voidptr
	logits_buf    &f32 = unsafe { nil }
	draft_tok_buf &i32 = unsafe { nil }
}

pub struct ForwardBatch {
pub:
	token_ids       []u32
	positions       []i32
	seq_lens        []i32
	block_table     []i32
	slot_ids        []i32
	page_fp16_slots []i32
	extra_tokens    int = 1
	is_prefill      bool
	staged_gdn      bool
	loop_passes     int
	temperature     f32 = 0.7
	top_k           int = 20
	top_p           f32 = 0.9
	rep_penalty     f32 = 1.05
	freq_penalty    f32
	pres_penalty    f32
	rng_seed        u64 = 1
	dry_run         bool
	use_cuda_graph  bool = true
}

pub struct ForwardResult {
pub:
	next_tokens     []i32
	logprobs        []f32
	layers_executed int
	gdn_steps       int
	qsa_steps       int
	moe_steps       int
	gr_mix_steps    int
	loop_passes_run int
	graph_bucket    int
	graph_replayed  bool
	ple_hits        u64
	ple_reads       u64
	trace_ops       []string
}

pub struct MtpDraftResult {
pub:
	draft_tokens []i32
	steps_run    int
	trace_ops    []string
}

pub struct Qwen4ExpModel {
pub:
	cfg        config.RuntimeConfig
	manifest   loader.ModelManifest
	arena      loader.ArenaAllocator
	layers     []LayerSpec
	gdn_layers []int
	qsa_layers []int
	streams    cuda.StreamPair
	vision_idx multimodal.VisionTensorIndex
	yarn_fac   f32 = 1.5
pub mut:
	device_arena   loader.DeviceArena
	layer_weights  []LayerRuntimeWeights
	loaded_tensors int
	ple            ?loader.PleTable
	ple_row_bytes  int = 256
	hc_slots       HyperConnectionSlots
	gdn_bufs       GdnRuntimeBuffers
	kv_bufs        KvRuntimeBuffers
	act            ActivationScratch
	loop_state     LoopPassState
	mtp_head       MtpHeadDesc
	graph_runner   cuda.GraphBucketRunner
}

pub fn build_qwen4_exp(cfg config.RuntimeConfig, manifest loader.ModelManifest, card_gib f64) !Qwen4ExpModel {
	n_layers := if manifest.cfg.num_hidden_layers > 0 { manifest.cfg.num_hidden_layers } else { 48 }
	interval := if manifest.cfg.full_attention_interval > 0 { manifest.cfg.full_attention_interval } else { 4 }
	mut layers := []LayerSpec{cap: n_layers}
	mut gdn_layers := []int{}
	mut qsa_layers := []int{}
	mut lw := []LayerRuntimeWeights{cap: n_layers}

	is_dense_attn := manifest.cfg.linear_num_value_heads == 0 && manifest.cfg.model_type in ['qwen3', 'qwen2', 'llama']
	for i := 0; i < n_layers; i++ {
		// Qwen4Exp full_attention_interval=4 (layers 3, 7, ..., 47 are full QSA attention); dense Qwen3 is all attention.
		is_full := is_dense_attn || ((i + 1) % interval == 0)
		kind := if is_full { LayerKind.qsa_full_attention } else { LayerKind.gated_delta_net }
		if is_full {
			qsa_layers << i
		} else {
			gdn_layers << i
		}
		layers << LayerSpec{
			idx: i
			kind: kind
			has_qsa: !is_dense_attn && is_full
			has_moe: manifest.cfg.num_experts > 0 || !is_dense_attn
			has_hc_mix: !is_dense_attn
			post_slot_b: (i % 2) == 1
		}
		lw << LayerRuntimeWeights{
			idx: i
			kind: kind
		}
	}

	arena := loader.plan_model_arenas(manifest, cfg.max_batch_size, cfg.max_seq_len, 12480, card_gib)!
	max_pages := if cfg.page_size > 0 { (cfg.max_seq_len + cfg.page_size - 1) / cfg.page_size } else { 1536 }

	mut ple_opt := ?loader.PleTable(none)
	if manifest.ple_path.len > 0 {
		mut ple_off := u64(0)
		for s in manifest.shards {
			if s.path == manifest.ple_path {
				ple_off = s.data_offset
				break
			}
		}
		ple_opt = loader.new_ple_table(manifest.ple_path, ple_off, cfg.ple_hot_rows, cfg.ple_markov_pref)
	}

	mut overlays := []LoraPassOverlay{cap: 2}
	overlays << LoraPassOverlay{
		pass_idx: 0
		active: false
	}
	overlays << LoraPassOverlay{
		pass_idx: 1
		active: cfg.loop_passes >= 2
		rank: 16
		alpha: 1.0
	}

	return Qwen4ExpModel{
		cfg: cfg
		manifest: manifest
		arena: arena
		layers: layers
		gdn_layers: gdn_layers
		qsa_layers: qsa_layers
		streams: cuda.new_stream_pair()
		vision_idx: multimodal.build_vision_tensor_index(manifest)
		layer_weights: lw
		ple: ple_opt
		loop_state: LoopPassState{
			configured_passes: if cfg.loop_passes > 1 { cfg.loop_passes } else { 1 }
			overlays: overlays
		}
		mtp_head: MtpHeadDesc{
			active: manifest.cfg.mtp_num_hidden_layers > 0
			num_heads: if manifest.cfg.mtp_num_hidden_layers > 0 { manifest.cfg.mtp_num_hidden_layers } else { 1 }
		}
		graph_runner: cuda.new_graph_bucket_runner(cfg.graph_buckets, max_pages)
	}
}

pub fn (mut m Qwen4ExpModel) init_device_arenas(dry_run bool) ! {
	m.device_arena = loader.allocate_device_arena(m.arena, dry_run)!
	if act_base := m.device_arena.region_ptr('act_scratch_and_graph_desc') {
		b := u64(act_base)
		m.act.hidden = unsafe { voidptr(b) }
		m.act.residual = unsafe { voidptr(b + 16 * 1024 * 1024) }
		m.act.normed = unsafe { voidptr(b + 32 * 1024 * 1024) }
		m.act.q_buf = unsafe { voidptr(b + 48 * 1024 * 1024) }
		m.act.k_buf = unsafe { voidptr(b + 64 * 1024 * 1024) }
		m.act.v_buf = unsafe { voidptr(b + 80 * 1024 * 1024) }
		m.act.attn_out = unsafe { voidptr(b + 96 * 1024 * 1024) }
		m.act.gate_buf = unsafe { voidptr(b + 112 * 1024 * 1024) }
		m.act.up_buf = unsafe { voidptr(b + 128 * 1024 * 1024) }
		m.act.moe_out = unsafe { voidptr(b + 144 * 1024 * 1024) }
		m.act.router_logits = unsafe { voidptr(b + 160 * 1024 * 1024) }
		m.act.logits = unsafe { &f32(b + 168 * 1024 * 1024) }
		m.act.d_out_tokens = unsafe { &i32(b + 200 * 1024 * 1024) }
		m.act.d_out_logprob = unsafe { &f32(b + 204 * 1024 * 1024) }
		m.hc_slots.post_a = unsafe { voidptr(b + 208 * 1024 * 1024) }
		m.hc_slots.post_b = unsafe { voidptr(b + 224 * 1024 * 1024) }
		m.hc_slots.dots = unsafe { voidptr(b + 240 * 1024 * 1024) }
		m.kv_bufs.d_positions = unsafe { &i32(b + 248 * 1024 * 1024) }
		m.kv_bufs.d_seqlens = unsafe { &i32(b + 252 * 1024 * 1024) }
		m.kv_bufs.d_block_table = unsafe { &i32(b + 256 * 1024 * 1024) }
		m.kv_bufs.d_slots = unsafe { &i32(b + 264 * 1024 * 1024) }
		m.kv_bufs.page_fp16_slot = unsafe { &i32(b + 268 * 1024 * 1024) }
		m.kv_bufs.qsa_topk_indices = unsafe { &i32(b + 272 * 1024 * 1024) }
		m.mtp_head.next_hidden = unsafe { voidptr(b + 288 * 1024 * 1024) }
		m.mtp_head.logits_buf = unsafe { &f32(b + 300 * 1024 * 1024) }
		m.mtp_head.draft_tok_buf = unsafe { &i32(b + 318 * 1024 * 1024) }
	}
	if gdn_base := m.device_arena.region_ptr('gdn_base_and_stage') {
		m.gdn_bufs.base_conv_state = gdn_base
		m.gdn_bufs.base_ssm_state = unsafe { voidptr(u64(gdn_base) + 32 * 1024 * 1024) }
		m.gdn_bufs.stage_conv_state = unsafe { voidptr(u64(gdn_base) + 256 * 1024 * 1024) }
		m.gdn_bufs.stage_ssm_state = unsafe { voidptr(u64(gdn_base) + 288 * 1024 * 1024) }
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
	}
	if sk_base := m.device_arena.region_ptr('sealkv_fp16_sink_tail') {
		m.kv_bufs.sealkv_fp16 = sk_base
	}
	if !dry_run && cuda.is_cuda_enabled() {
		if m.act.hidden != unsafe { nil } {
			cuda.memset_async(m.act.hidden, 0, 320 * 1024 * 1024, m.streams.compute)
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
		}
		cuda.stream_synchronize(m.streams.compute)
	}
}

fn (mut m Qwen4ExpModel) try_load_ptr(mut sl loader.ShardLoader, base string) (voidptr, voidptr, bool, int, int, f32) {
	q := sl.load_quant_tensor(base, &m.streams) or {
		return unsafe { nil }, unsafe { nil }, false, 4, 1, f32(1.0)
	}
	return q.dev_ptr, q.scale_ptr, q.fmt == .exl3, q.bits, q.codebook, q.global_sc
}

fn (mut m Qwen4ExpModel) try_load_first(mut sl loader.ShardLoader, bases []string) (voidptr, voidptr, bool, int, int, f32) {
	for b in bases {
		if _ := m.manifest.resolve_quant_tensor(b) {
			return m.try_load_ptr(mut sl, b)
		}
	}
	return unsafe { nil }, unsafe { nil }, false, 4, 1, f32(1.0)
}

pub fn (mut m Qwen4ExpModel) load_weights(dry_run bool) !int {
	if m.device_arena.region_ptrs.len == 0 {
		m.init_device_arenas(dry_run)!
	}
	mut sl := loader.new_shard_loader(m.manifest, &m.device_arena, dry_run)
	for i := 0; i < m.layers.len; i++ {
		lm := 'model.language_model.layers.${i}'
		ml := 'model.layers.${i}'
		kind := m.layers[i].kind
		in_w, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.input_layernorm', '${lm}.attn_hyper_connection.hc_norm', '${ml}.input_layernorm', '${ml}.attn_hyper_connection.hc_norm'])
		post_w, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.post_attention_layernorm', '${lm}.mlp_hyper_connection.hc_norm', '${ml}.post_attention_layernorm', '${ml}.mlp_hyper_connection.hc_norm'])
		qw, qs, q_exl3, q_bpw, q_cb, q_gsc := m.try_load_first(mut sl, ['${lm}.self_attn.q_proj', '${ml}.self_attn.q_proj'])
		kw, ks, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.self_attn.k_proj', '${ml}.self_attn.k_proj'])
		vw, vs, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.self_attn.v_proj', '${ml}.self_attn.v_proj'])
		ow, os_p, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.self_attn.o_proj', '${ml}.self_attn.o_proj'])
		qn, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.self_attn.q_norm', '${ml}.self_attn.q_norm'])
		kn, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.self_attn.k_norm', '${ml}.self_attn.k_norm'])
		iq, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.self_attn.indexer.index_qk_proj', '${lm}.self_attn.indexer.wq_b', '${ml}.self_attn.indexer.wq_b'])
		ik, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.self_attn.indexer.k_layernorm', '${lm}.self_attn.indexer.wk', '${ml}.self_attn.indexer.wk'])
		gq, gqs, g_exl3, g_bpw, g_cb, g_gsc := m.try_load_first(mut sl, ['${lm}.linear_attn.in_proj_qkv', '${lm}.linear_attn.in_proj_qkvz', '${ml}.linear_attn.in_proj_qkvz'])
		gcw, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.linear_attn.conv1d', '${ml}.linear_attn.conv1d'])
		gcb, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.linear_attn.dt_bias', '${lm}.linear_attn.conv1d_bias', '${ml}.linear_attn.conv1d_bias'])
		go_p, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.linear_attn.out_proj', '${ml}.linear_attn.out_proj'])
		mr, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.mlp.gate', '${ml}.mlp.gate'])
		me, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.mlp.experts.0.gate_proj', '${lm}.mlp.experts', '${ml}.mlp.experts'])
		sg, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.mlp.shared_expert.gate_proj', '${lm}.mlp.gate_proj', '${ml}.mlp.shared_expert.gate_proj', '${ml}.mlp.gate_proj'])
		su, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.mlp.shared_expert.up_proj', '${lm}.mlp.up_proj', '${ml}.mlp.shared_expert.up_proj', '${ml}.mlp.up_proj'])
		sd, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.mlp.shared_expert.down_proj', '${lm}.mlp.down_proj', '${ml}.mlp.shared_expert.down_proj', '${ml}.mlp.down_proj'])
		hp, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.attn_hyper_connection.block_inject_weight', '${lm}.hc.proj_h', '${ml}.hc.proj_h'])
		hu, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.attn_hyper_connection.input_mix_weight_up', '${lm}.hc.upx_h', '${ml}.hc.upx_h'])
		hw, _, _, _, _, _ := m.try_load_first(mut sl, ['${lm}.attn_hyper_connection.input_mix_weight_down', '${lm}.hc.w_h', '${ml}.hc.w_h'])
		m.layer_weights[i] = LayerRuntimeWeights{
			idx: i
			kind: kind
			in_norm_w: in_w
			post_norm_w: post_w
			q_proj: qw
			q_scales: qs
			k_proj: kw
			k_scales: ks
			v_proj: vw
			v_scales: vs
			o_proj: ow
			o_scales: os_p
			q_norm_w: qn
			k_norm_w: kn
			idx_q_proj: iq
			idx_k_proj: ik
			gdn_qkvz: gq
			gdn_scales: gqs
			gdn_conv_w: gcw
			gdn_conv_b: gcb
			gdn_out: go_p
			moe_router: mr
			moe_experts: me
			shared_gate: sg
			shared_up: su
			shared_down: sd
			hc_proj_h: hp
			hc_upx_h: hu
			hc_w_h: hw
			use_exl3: if kind == .qsa_full_attention { q_exl3 } else { g_exl3 }
			bpw: if kind == .qsa_full_attention { q_bpw } else { g_bpw }
			codebook_id: if kind == .qsa_full_attention { q_cb } else { g_cb }
			global_sc: if kind == .qsa_full_attention { q_gsc } else { g_gsc }
		}
	}
	fn_w, _, _, _, _, _ := m.try_load_first(mut sl, ['model.language_model.norm', 'model.norm'])
	m.act.final_norm_w = fn_w
	lm_w, _, _, _, _, _ := m.try_load_ptr(mut sl, 'lm_head')
	m.act.lm_head_w = lm_w
	if m.mtp_head.active {
		mp_w, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp.fc_hidden', 'mtp.layers.0.eh_proj'])
		mn_w, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp.hyper_connection_mixer.hc_norm', 'mtp.layers.0.norm'])
		m.mtp_head.proj_w = mp_w
		m.mtp_head.norm_w = mn_w
		m.mtp_head.lm_head_w = lm_w
	}
	m.loaded_tensors = sl.loaded_count
	return sl.loaded_count
}

pub fn (mut m Qwen4ExpModel) close() {
	if mut p := m.ple {
		p.close()
	}
	m.graph_runner.destroy()
	m.device_arena.free()
	m.streams.destroy()
}

fn (m &Qwen4ExpModel) run_linear(x voidptr, w voidptr, sc voidptr, y voidptr, rows int, k_dim int, n_dim int, lw LayerRuntimeWeights) int {
	if lw.use_exl3 {
		return cuda.gemv_exl3(x, w, sc, y, i32(rows), i32(k_dim), i32(n_dim), i32(lw.bpw), i32(lw.codebook_id), m.streams.compute)
	}
	return cuda.gemv_nvfp4(x, w, sc, lw.global_sc, y, i32(rows), i32(k_dim), i32(n_dim), m.streams.compute)
}

fn (mut m Qwen4ExpModel) execute_layer_pipeline(batch ForwardBatch, bsz int, rows int, hidden_dim int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, num_experts int, top_k int, desc_ptr &C.EsGraphDesc, mut trace []string) !(int, int, int, int) {
	mut gdn_n := 0
	mut qsa_n := 0
	mut moe_n := 0
	mut gr_n := 0
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.max_position_embeddings > 0 { m.manifest.cfg.max_position_embeddings } else { 32768 }
	theta := if m.manifest.cfg.rope_theta > 1.0 { m.manifest.cfg.rope_theta } else { f32(1000000.0) }
	sm_scale := f32(1.0 / 11.3137085) // 1/sqrt(128) fallback when head_dim=128

	for i, l in m.layers {
		lw := if i < m.layer_weights.len { m.layer_weights[i] } else { LayerRuntimeWeights{ idx: i, kind: l.kind } }
		unit_bias := if l.kind == .qsa_full_attention { i32(1) } else { i32(0) }

		if batch.dry_run {
			trace << 'L${l.idx}:es_rmsnorm_f16(rows=${rows},dim=${hidden_dim},unit_offset=${unit_bias})'
		} else if m.act.hidden != unsafe { nil } && m.act.normed != unsafe { nil } && lw.in_norm_w != unsafe { nil } {
			rc := cuda.rmsnorm_f16(m.act.hidden, lw.in_norm_w, m.act.residual, m.act.normed, i32(rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
			if rc != 0 {
				return error('layer ${l.idx} rmsnorm failed: rc=${rc}')
			}
		}

		if l.kind == .gated_delta_net {
			gdn_n++
			staged_mode := if batch.staged_gdn && m.cfg.gdn_staged { i32(1) } else { i32(0) }
			if batch.dry_run {
				trace << 'L${l.idx}:es_gdn_step_staged(bsz=${bsz},staged=${staged_mode})'
			} else if lw.gdn_qkvz != unsafe { nil } && lw.gdn_conv_w != unsafe { nil } && m.act.attn_out != unsafe { nil } {
				m.run_linear(m.act.normed, lw.gdn_qkvz, lw.gdn_scales, m.act.q_buf, rows, hidden_dim, 4 * num_q_heads * head_dim, lw)
				rc := cuda.gdn_step_staged(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(batch.extra_tokens), i32(num_q_heads), i32(head_dim), staged_mode, m.streams.compute)
				if rc != 0 {
					return error('layer ${l.idx} gdn_step_staged failed: rc=${rc}')
				}
			}
		} else {
			qsa_n++
			if batch.dry_run {
				trace << 'L${l.idx}:es_rope_yarn_f16(rotary=${rotary_dim},yarn=${m.yarn_fac})+es_qsa_stage_and_pool+es_qsa_topk+es_nvfp4_paged_attn'
			} else if m.act.q_buf != unsafe { nil } && m.act.attn_out != unsafe { nil } && lw.q_proj != unsafe { nil } && lw.k_proj != unsafe { nil } && lw.v_proj != unsafe { nil } {
				m.run_linear(m.act.normed, lw.q_proj, lw.q_scales, m.act.q_buf, rows, hidden_dim, num_q_heads * head_dim, lw)
				m.run_linear(m.act.normed, lw.k_proj, lw.k_scales, m.act.k_buf, rows, hidden_dim, num_kv_heads * head_dim, lw)
				m.run_linear(m.act.normed, lw.v_proj, lw.v_scales, m.act.v_buf, rows, hidden_dim, num_kv_heads * head_dim, lw)
				cuda.rope_yarn_f16(m.act.q_buf, m.act.k_buf, m.kv_bufs.d_positions, i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(rotary_dim), theta, m.yarn_fac, 1.0, 32.0, 1.0, i32(orig_max), m.streams.compute)
				if l.has_qsa && m.kv_bufs.qsa_k_pooled != unsafe { nil } {
					cuda.qsa_stage_and_pool(m.act.k_buf, m.kv_bufs.k_nvfp4, m.kv_bufs.k_scales_e4m3, m.kv_bufs.qsa_k_pooled, m.kv_bufs.d_seqlens, m.kv_bufs.d_block_table, i32(bsz), i32(batch.extra_tokens), i32(m.graph_runner.max_seq_pages), i32(m.kv_bufs.max_blocks), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), i32(m.kv_bufs.qsa_cr), m.streams.compute)
					cuda.qsa_topk(m.act.q_buf, m.kv_bufs.qsa_k_pooled, m.kv_bufs.d_seqlens, m.kv_bufs.qsa_topk_indices, i32(bsz), i32(m.kv_bufs.qsa_topk), i32(m.cfg.page_size), m.streams.compute)
				}
				if m.cfg.sealkv_enabled && m.kv_bufs.sealkv_fp16 != unsafe { nil } {
					cuda.kv_append_fp16(m.act.k_buf, m.act.v_buf, m.kv_bufs.sealkv_fp16, m.kv_bufs.page_fp16_slot, desc_ptr, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
				} else if m.kv_bufs.k_nvfp4 != unsafe { nil } {
					cuda.kv_append_nvfp4(m.act.k_buf, m.act.v_buf, m.kv_bufs.k_nvfp4, m.kv_bufs.k_scales_e4m3, m.kv_bufs.k_mean_fp16, m.kv_bufs.v_nvfp4, m.kv_bufs.v_scales_e4m3, desc_ptr, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
				}
				if batch.is_prefill {
					cuda.nvfp4_paged_attn_prefill(m.act.q_buf, m.kv_bufs.k_nvfp4, m.kv_bufs.k_scales_e4m3, m.kv_bufs.k_mean_fp16, m.kv_bufs.v_nvfp4, m.kv_bufs.v_scales_e4m3, desc_ptr, m.act.attn_out, i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, m.streams.compute)
				} else {
					cuda.nvfp4_paged_attn_decode(m.act.q_buf, m.kv_bufs.k_nvfp4, m.kv_bufs.k_scales_e4m3, m.kv_bufs.k_mean_fp16, m.kv_bufs.v_nvfp4, m.kv_bufs.v_scales_e4m3, m.kv_bufs.sealkv_fp16, m.kv_bufs.page_fp16_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, m.streams.compute)
				}
			}
		}

		if l.has_hc_mix {
			gr_n++
			post_prev := if l.post_slot_b { m.hc_slots.post_a } else { m.hc_slots.post_b }
			post_out := if l.post_slot_b { m.hc_slots.post_b } else { m.hc_slots.post_a }
			if !batch.dry_run && post_out != unsafe { nil } && post_out == post_prev {
				return error('hyperconnection ping-pong alias fault at layer ${l.idx}')
			}
			if batch.dry_run {
				slot_tag := if l.post_slot_b { 'A->B' } else { 'B->A' }
				trace << 'L${l.idx}:es_gr_mix(pingpong=${slot_tag})'
			} else if m.act.attn_out != unsafe { nil } && lw.hc_proj_h != unsafe { nil } && lw.hc_upx_h != unsafe { nil } && lw.hc_w_h != unsafe { nil } {
				cuda.gr_mix(m.act.attn_out, lw.hc_proj_h, lw.hc_upx_h, lw.hc_w_h, eps, m.hc_slots.dots, post_out, m.act.hidden, m.act.residual, post_prev, i32(rows), i32(hidden_dim), i32(m.hc_slots.proj_m), m.streams.compute)
			}
		}

		if l.has_moe {
			moe_n++
			prune := if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }
			if batch.dry_run {
				trace << 'L${l.idx}:es_moe_route_and_gemv(experts=${num_experts},topk=${top_k},prune=${prune})+es_swiglu_f16'
			} else if m.act.normed != unsafe { nil } && m.act.moe_out != unsafe { nil } {
				if lw.post_norm_w != unsafe { nil } {
					cuda.rmsnorm_f16(m.act.hidden, lw.post_norm_w, unsafe { nil }, m.act.normed, i32(rows), i32(hidden_dim), eps, 0, 0, m.streams.compute)
				}
				if lw.moe_experts != unsafe { nil } {
					cuda.moe_route_and_gemv(m.act.normed, m.act.router_logits, lw.moe_experts, m.act.moe_out, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), prune, m.streams.compute)
				}
				if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } {
					cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.moe_out, i32(rows), i32(hidden_dim), m.streams.compute)
				}
			}
		}
	}
	return gdn_n, qsa_n, moe_n, gr_n
}

pub fn (mut m Qwen4ExpModel) forward_step(batch ForwardBatch) !ForwardResult {
	if batch.token_ids.len == 0 {
		return error('forward_step requires at least 1 token')
	}
	bsz := if batch.seq_lens.len > 0 { batch.seq_lens.len } else { 1 }
	rows := batch.token_ids.len
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	num_q_heads := if m.manifest.cfg.num_attention_heads > 0 { m.manifest.cfg.num_attention_heads } else { 16 }
	num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 4 }
	head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	num_experts := if m.manifest.cfg.num_experts > 0 { m.manifest.cfg.num_experts } else { 128 }
	top_k := if m.manifest.cfg.num_experts_per_tok > 0 { m.manifest.cfg.num_experts_per_tok } else { 8 }
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
	passes := if batch.loop_passes > 0 { batch.loop_passes } else { m.loop_state.configured_passes }

	mut trace := []string{}
	if mut ple := m.ple {
		for idx, tok in batch.token_ids {
			if ple.file_open {
				_ = ple.fetch_token_row(tok, m.ple_row_bytes) or { []u8{} }
				if idx > 0 {
					ple.update_markov(batch.token_ids[idx - 1], tok)
				}
				_ = ple.prefetch_next(tok, m.ple_row_bytes)
			}
		}
	}

	bucket := if !batch.is_prefill { m.graph_runner.select_bucket(rows) } else { 0 }
	gkey := cuda.GraphBucketKey{
		bucket_rows: if bucket > 0 { bucket } else { rows }
		max_seq_pages: m.graph_runner.max_seq_pages
	}
	mut entry := m.graph_runner.get_or_alloc(gkey)!
	if !batch.dry_run && cuda.is_cuda_enabled() {
		mut pos_host := if batch.positions.len > 0 { batch.positions.clone() } else { []i32{len: rows, init: i32(index)} }
		mut seq_host := if batch.seq_lens.len > 0 { batch.seq_lens.clone() } else { []i32{len: bsz, init: i32(rows)} }
		mut bt_host := if batch.block_table.len > 0 { batch.block_table.clone() } else { []i32{len: bsz, init: i32(index)} }
		mut slot_host := if batch.slot_ids.len > 0 { batch.slot_ids.clone() } else { []i32{len: bsz, init: i32(0)} }
		entry.desc.active_rows = i32(bsz)
		entry.desc.extra_tokens = i32(batch.extra_tokens)
		if entry.desc.d_cache_seqlens != unsafe { nil } && seq_host.len > 0 {
			cuda.memcpy_async(voidptr(entry.desc.d_cache_seqlens), seq_host.data, u64(seq_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if entry.desc.d_block_table != unsafe { nil } && bt_host.len > 0 {
			cuda.memcpy_async(voidptr(entry.desc.d_block_table), bt_host.data, u64(bt_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if entry.desc.d_row_ids != unsafe { nil } && slot_host.len > 0 {
			cuda.memcpy_async(voidptr(entry.desc.d_row_ids), slot_host.data, u64(slot_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if m.kv_bufs.d_positions != unsafe { nil } && pos_host.len > 0 {
			cuda.memcpy_async(voidptr(m.kv_bufs.d_positions), pos_host.data, u64(pos_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if m.kv_bufs.d_seqlens != unsafe { nil } && seq_host.len > 0 {
			cuda.memcpy_async(voidptr(m.kv_bufs.d_seqlens), seq_host.data, u64(seq_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if m.kv_bufs.d_block_table != unsafe { nil } && bt_host.len > 0 {
			cuda.memcpy_async(voidptr(m.kv_bufs.d_block_table), bt_host.data, u64(bt_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if m.kv_bufs.d_slots != unsafe { nil } && slot_host.len > 0 {
			cuda.memcpy_async(voidptr(m.kv_bufs.d_slots), slot_host.data, u64(slot_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
	}

	mut total_gdn := 0
	mut total_qsa := 0
	mut total_moe := 0
	mut total_gr := 0
	mut replayed := false

	for pass_i := 0; pass_i < passes; pass_i++ {
		m.loop_state.current_pass = pass_i
		has_lora := pass_i < m.loop_state.overlays.len && m.loop_state.overlays[pass_i].active
		if batch.dry_run {
			trace << 'pass=${pass_i}(lora=${has_lora})'
		}
		if !batch.dry_run && batch.use_cuda_graph && !batch.is_prefill && bucket > 0 {
			if entry.captured {
				replayed = m.graph_runner.update_and_launch(gkey, bsz, batch.extra_tokens, batch.seq_lens, batch.block_table, batch.slot_ids, &m.streams)!
				if replayed {
					total_gdn += m.gdn_layers.len
					total_qsa += m.qsa_layers.len
					total_moe += m.layers.len
					total_gr += m.layers.len
					continue
				}
			} else {
				m.graph_runner.begin_capture(gkey, m.streams.compute)!
				g, q, mo, gr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, num_experts, top_k, &entry.desc, mut trace)!
				m.graph_runner.end_capture_and_instantiate(gkey, m.streams.compute)!
				replayed = m.graph_runner.update_and_launch(gkey, bsz, batch.extra_tokens, batch.seq_lens, batch.block_table, batch.slot_ids, &m.streams)!
				total_gdn += g
				total_qsa += q
				total_moe += mo
				total_gr += gr
				continue
			}
		}
		g, q, mo, gr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, num_experts, top_k, &entry.desc, mut trace)!
		total_gdn += g
		total_qsa += q
		total_moe += mo
		total_gr += gr
	}

	mut out_toks := []i32{len: bsz, init: i32(0)}
	mut out_lps := []f32{len: bsz, init: f32(0.0)}
	if batch.dry_run {
		trace << 'final:es_rmsnorm_f16+es_sample_top_k_p(vocab=${vocab_size},top_k=${batch.top_k},top_p=${batch.top_p})'
	} else if m.act.logits != unsafe { nil } && m.act.d_out_tokens != unsafe { nil } {
		final_eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
		if m.act.final_norm_w != unsafe { nil } {
			cuda.rmsnorm_f16(m.act.hidden, m.act.final_norm_w, unsafe { nil }, m.act.normed, i32(rows), i32(hidden_dim), final_eps, 0, 0, m.streams.compute)
		}
		cuda.sample_top_k_p(m.act.logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, i32(bsz), i32(vocab_size), 0, batch.temperature, i32(batch.top_k), batch.top_p, batch.rep_penalty, batch.freq_penalty, batch.pres_penalty, batch.rng_seed, m.streams.compute)
		m.streams.dma_d2h_sync(out_toks.data, m.act.d_out_tokens, u64(bsz) * 4)
		if m.act.d_out_logprob != unsafe { nil } {
			m.streams.dma_d2h_sync(out_lps.data, m.act.d_out_logprob, u64(bsz) * 4)
		}
	}

	mut ple_hits := u64(0)
	mut ple_reads := u64(0)
	if ple := m.ple {
		ple_hits = ple.hot_hits
		ple_reads = ple.disk_reads
	}

	return ForwardResult{
		next_tokens: out_toks
		logprobs: out_lps
		layers_executed: m.layers.len * passes
		gdn_steps: total_gdn
		qsa_steps: total_qsa
		moe_steps: total_moe
		gr_mix_steps: total_gr
		loop_passes_run: passes
		graph_bucket: bucket
		graph_replayed: replayed
		ple_hits: ple_hits
		ple_reads: ple_reads
		trace_ops: trace
	}
}

pub fn (mut m Qwen4ExpModel) forward_mtp_draft(hidden_ptr voidptr, prev_tokens []u32, num_drafts int, dry_run bool) !MtpDraftResult {
	if num_drafts <= 0 {
		return MtpDraftResult{}
	}
	bsz := if prev_tokens.len > 0 { prev_tokens.len } else { 1 }
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }

	mut drafts := []i32{len: num_drafts * bsz}
	mut trace := []string{cap: num_drafts}
	mut cur_hidden := voidptr(unsafe { hidden_ptr })

	for s := 0; s < num_drafts; s++ {
		if dry_run {
			trace << 'mtp_step=${s}:es_mtp_draft_step(bsz=${bsz},dim=${hidden_dim},vocab=${vocab_size})'
			continue
		}
		if !m.mtp_head.active || cur_hidden == unsafe { nil } || m.mtp_head.proj_w == unsafe { nil } || m.mtp_head.next_hidden == unsafe { nil } {
			return error('MTP draft head buffers not initialized')
		}
		rc := cuda.mtp_draft_step(cur_hidden, m.act.normed, m.mtp_head.proj_w, m.mtp_head.norm_w, m.mtp_head.lm_head_w, m.mtp_head.next_hidden, m.mtp_head.logits_buf, m.mtp_head.draft_tok_buf, i32(bsz), i32(hidden_dim), i32(vocab_size), eps, m.streams.compute)
		if rc != 0 {
			return error('es_mtp_draft_step failed at step ${s}: rc=${rc}')
		}
		if m.mtp_head.draft_tok_buf != unsafe { nil } {
			mut step_toks := []i32{len: bsz}
			m.streams.dma_d2h_sync(step_toks.data, m.mtp_head.draft_tok_buf, u64(bsz) * 4)
			for b := 0; b < bsz; b++ {
				drafts[s * bsz + b] = step_toks[b]
			}
		}
		cur_hidden = m.mtp_head.next_hidden
	}

	return MtpDraftResult{
		draft_tokens: drafts
		steps_run: num_drafts
		trace_ops: trace
	}
}

pub fn (mut m Qwen4ExpModel) commit_gdn_stage(bsz int, dry_run bool) ! {
	if dry_run {
		return
	}
	num_heads := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 16 }
	head_dim := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	rc := cuda.gdn_step_staged(unsafe { nil }, unsafe { nil }, unsafe { nil }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.kv_bufs.d_slots, unsafe { nil }, i32(bsz), 0, i32(num_heads), i32(head_dim), 3, m.streams.compute)
	if rc != 0 {
		return error('commit_gdn_stage failed: rc=${rc}')
	}
}

pub fn (m &Qwen4ExpModel) trace_layers() {
	mut gdn_n := 0
	mut attn_n := 0
	for l in m.layers {
		if l.kind == .gated_delta_net {
			gdn_n++
		} else {
			attn_n++
		}
	}
	total_gib := f64(m.arena.cursor) / f64(u64(1) << 30)
	println('[trace] Qwen4ExpModel layers=${m.layers.len} (gdn=${gdn_n}, qsa_attn=${attn_n}) yarn=${m.yarn_fac}x loop_passes=${m.cfg.loop_passes}')
	for r in m.arena.regions {
		off_m := f64(r.offset) / f64(u64(1) << 20)
		sz_m := f64(r.size) / f64(u64(1) << 20)
		println('[trace]   arena ${r.name:-28s} off=${off_m:8.1f} MiB  size=${sz_m:8.1f} MiB')
	}
	println('[trace] total_arena=${total_gib:.2f} GiB / ${f64(m.arena.total_budget) / f64(u64(1) << 30):.2f} GiB')
}
