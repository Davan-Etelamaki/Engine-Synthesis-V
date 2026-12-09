module model

import config
import cuda
import encoding.binary
import loader
import math
import multimodal
import os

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
	has_ple     bool
	post_slot_b bool
}

pub struct LinearTensor {
pub:
	w         voidptr
	sc        voidptr
	suh       voidptr
	svh       voidptr
	is_exl3   bool
	bpw       int = 4
	cb        int
	global_sc f32 = 1.0
	out_dim   int
}

pub struct LayerRuntimeWeights {
pub:
	idx                  int
	kind                 LayerKind
	in_norm_w            voidptr
	post_norm_w          voidptr
	q_proj               voidptr
	q_scales             voidptr
	q_suh                voidptr
	q_svh                voidptr
	q_out_dim            int
	k_proj               voidptr
	k_scales             voidptr
	k_suh                voidptr
	k_svh                voidptr
	v_proj               voidptr
	v_scales             voidptr
	v_suh                voidptr
	v_svh                voidptr
	o_proj               voidptr
	o_scales             voidptr
	o_suh                voidptr
	o_svh                voidptr
	q_norm_w             voidptr
	k_norm_w             voidptr
	idx_q_proj           voidptr
	idx_k_proj           voidptr
	idx_qk_lin           LinearTensor
	idx_q_norm_w         voidptr
	idx_k_norm_w         voidptr
	gdn_qkvz             voidptr
	gdn_scales           voidptr
	gdn_suh              voidptr
	gdn_svh              voidptr
	gdn_conv_w           voidptr
	gdn_conv_b           voidptr
	gdn_dt_bias          voidptr
	gdn_a_log            voidptr
	gdn_norm_w           voidptr
	gdn_out              voidptr
	gdn_out_scales       voidptr
	gdn_out_suh          voidptr
	gdn_out_svh          voidptr
	moe_router           voidptr
	moe_experts          voidptr
	shared_gate          voidptr
	shared_up            voidptr
	shared_down          voidptr
	shared_expert_gate_w voidptr
	sg_suh               voidptr
	sg_svh               voidptr
	su_suh               voidptr
	su_svh               voidptr
	sd_suh               voidptr
	sd_svh               voidptr
	hc_proj_h            voidptr
	hc_upx_h             voidptr
	hc_w_h               voidptr
	attn_hc_norm_w       voidptr
	attn_hc_down_w       voidptr
	attn_hc_up_w         voidptr
	attn_hc_inject_w     voidptr
	mlp_hc_norm_w        voidptr
	mlp_hc_down_w        voidptr
	mlp_hc_up_w          voidptr
	mlp_hc_inject_w      voidptr
	ple_key_proj_w       voidptr
	ple_value_proj_w     voidptr
	ple_norm_key_w       voidptr
	ple_norm_query_w     voidptr
	ple_norm_conv_w      voidptr
	ple_conv1d_w         voidptr
	q_lin                LinearTensor
	k_lin                LinearTensor
	v_lin                LinearTensor
	o_lin                LinearTensor
	sg_lin               LinearTensor
	su_lin               LinearTensor
	sd_lin               LinearTensor
	gdn_lin              LinearTensor
	gdn_z_lin            LinearTensor
	gdn_a_lin            LinearTensor
	gdn_b_lin            LinearTensor
	gdn_out_lin          LinearTensor
	d_gate_trellis       &voidptr = unsafe { nil }
	d_gate_suh           &voidptr = unsafe { nil }
	d_gate_svh           &voidptr = unsafe { nil }
	d_up_trellis         &voidptr = unsafe { nil }
	d_up_suh             &voidptr = unsafe { nil }
	d_up_svh             &voidptr = unsafe { nil }
	d_down_trellis       &voidptr = unsafe { nil }
	d_down_suh           &voidptr = unsafe { nil }
	d_down_svh           &voidptr = unsafe { nil }
	expert_bpw           int      = 4
	expert_cb            int      = 2
	use_exl3             bool
	bpw                  int = 4
	codebook_id          int = 1
	global_sc            f32 = 1.0
}

pub struct HyperConnectionSlots {
pub mut:
	post_a      voidptr
	post_b      voidptr
	dots        voidptr
	post_a_f32  &f32 = unsafe { nil }
	post_b_f32  &f32 = unsafe { nil }
	dots_f32    &f32 = unsafe { nil }
	streams_f32 &f32 = unsafe { nil }
	last_offset int
	proj_m      int = 4
}

// GdnRuntimeBuffers holds the four PLANE bases of the GDN ABI v2 state region
// (Phase-1 item 4): each plane spans num_gdn_layers * max_batch (slots),
// layer-major then slot-major; the kernel derives per-(layer, slot) pointers
// from its scalar geometry args. See ModelConfig::gdn_state_strides for the
// binding layout contract and es_kernels.h es_gdn_step_v2.
pub struct GdnRuntimeBuffers {
pub mut:
	base_conv_state  voidptr
	base_ssm_state   voidptr
	stage_conv_state voidptr
	stage_ssm_state  voidptr
	// Fix-PR (PM spec seq 2752) item 3: exact-f32 A_log/dt_bias bands for GDN
	// ABI v2 (`const float*`). Checkpoint stores them BF16 [num_v_heads]; the
	// staged 2-byte pointers (lw.gdn_a_log/gdn_dt_bias) would be garbage read
	// as f32. Bands are indexed by ABSOLUTE layer idx, 32 f32 (128 B) per row;
	// placed in the tail of 'act_scratch_and_graph_desc' (448 MiB reserved,
	// gpu_loader.v) and filled by loader.load_widened_f32 at weight-load time.
	a_log_f32   voidptr
	dt_bias_f32 voidptr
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
	fp16_ring        []i32 // host mirror of per-row 2-slot open-tail ring, idx = row*2 + (page&1); -1 = unassigned
	fp16_slab        []i32 // staging values for ring H2D copies (rotating slots avoid cross-copy races)
	fp16_slab_pos    int
	d_seal_ids       &i32 = unsafe { nil } // device page-id staging for sealkv_seal_page (cold path)
	// Frontier mirror (Finding A fix): armed by the slot-ring block exactly when a
	// physical page first receives its FP16 slot; consumed at the top of each pass by
	// mirroring the page's already-resident tokens from the per-layer NVFP4 planes into
	// that slot's K/V planes (pre-fill/replay-agnostic). Cleared at ring-entry each step.
	mut     mirror_pending bool
	mut     mirror_page    int  = -1
	mut     mirror_phys    int  = -1
	mut     mirror_slot    int  = -1
	d_positions            &i32 = unsafe { nil }
	d_seqlens              &i32 = unsafe { nil }
	d_block_table          &i32 = unsafe { nil }
	d_slots                &i32 = unsafe { nil }
	max_blocks             int  = 4096
	qsa_cr                 int  = 16
	qsa_topk               int  = 64
	kv_num_layers          int  = 1
	layer_k_stride         u64
	layer_ks_stride        u64
	layer_km_stride        u64
	layer_v_stride         u64
	layer_vs_stride        u64
	// Per-layer base stride into the FP16 open-tail region (see sealkv_fp16).
	// Slot space stays global (page_fp16_slot maps phys page -> slot); each layer
	// reads/writes its own planes at base + kv_idx * layer_sk_stride.
	layer_sk_stride u64
	// R-8 item-4 (QSA indexer wiring): per-layer base stride into qsa_k_pooled.
	// Before this stride existed every QSA layer pooled into one shared base and
	// stomped the other layers' indexer views; striding mirrors the NVFP4 planes
	// above (safe_kv_idx * layer_qsa_stride).
	// qsa_indexer_ready is the load-time geometry/capacity gate stamped in the
	// kv_pool init block: true only when the manifest indexer layout matches the
	// pooled row width the top-k kernel assumes and the per-layer band fits the
	// worst-case pool. false keeps the legacy main feed (warning printed once at
	// load) — a gate miss must never become a broken read.
	layer_qsa_stride  u64
	qsa_indexer_ready bool
}

pub struct ActivationScratch {
pub mut:
	hidden           voidptr
	residual         voidptr
	normed           voidptr
	q_buf            voidptr
	k_buf            voidptr
	v_buf            voidptr
	attn_out         voidptr
	gate_buf         voidptr
	up_buf           voidptr
	moe_out          voidptr
	router_logits    voidptr
	work_x           voidptr
	logits_f16       voidptr
	logits           &f32 = unsafe { nil }
	d_out_tokens     &i32 = unsafe { nil }
	d_token_ids      &i32 = unsafe { nil }
	d_out_logprob    &f32 = unsafe { nil }
	embed_w          voidptr
	lm_head_w        voidptr
	lm_head_sc       voidptr
	lm_head_suh      voidptr
	lm_head_svh      voidptr
	lm_head_exl3     bool
	lm_head_bpw      int = 6
	lm_head_cb       int
	lm_head_gsc      f32 = 1.0
	final_norm_w     voidptr
	final_hc_norm_w  voidptr
	final_hc_down_w  voidptr
	final_hc_up_w    voidptr
	moe_scratch      voidptr
	d_expert_ids     &i32 = unsafe { nil }
	d_expert_weights &f32 = unsafe { nil }
	d_shared_gate    &f32 = unsafe { nil }
	shared_inter_buf voidptr
	shared_out_buf   voidptr
	gdn_a_buf        voidptr // GDN ABI v2 decay gate: run_linear(gdn_a_lin) -> rows x num_v_heads f16
	gdn_b_buf        voidptr // GDN ABI v2 beta gate: run_linear(gdn_b_lin) -> rows x num_v_heads f16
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
	active                 bool
	num_heads              int = 1
	proj_w                 voidptr
	norm_w                 voidptr
	lm_head_w              voidptr
	next_hidden            voidptr
	logits_buf             &f32 = unsafe { nil }
	draft_tok_buf          &i32 = unsafe { nil }
	pre_fc_norm_hidden_w   voidptr
	pre_fc_norm_hidden_len int     // elems as loaded (hc_mult * hidden => grouped product geometry)
	normed_streams_f16     voidptr // staging: grouped-norm f16 [bsz * hc_mult, hidden]
	pre_fc_norm_embed_w    voidptr
	fc_hidden_lin          LinearTensor
	fc_embed_lin           LinearTensor
	mixer_hc_norm_w        voidptr
	mixer_hc_down_w        voidptr
	mixer_hc_up_w          voidptr
	layer0                 LayerRuntimeWeights
	streams_f32            &f32 = unsafe { nil }
	tok_emb_buf            voidptr
	ones_f32               &f32 = unsafe { nil }
	d_tok_buf              &i32 = unsafe { nil }
	kv_layer_idx           int
}

pub struct PleRuntimeState {
pub mut:
	loaded       bool
	layer_idx    int = -1
	key_proj_f16 []u16
	val_proj_f16 []u16
	norm_key_f16 []u16
	norm_qry_f16 []u16
	norm_cnv_f16 []u16
	conv1d_f16   []u16
	slot_id_hist map[int][]i64
	slot_conv_st map[int][]f32
	// R-10(1) fused-GPU injection state (es_ple_inject_f32). The d_*_proj/*
	// weight pointers ALIAS the loader-arena f16 tensors returned by
	// try_load_first at load time (zero uploads; never freed here, same
	// lifetime as the model). Scratch + rolling-state arenas are owned here,
	// allocated ONCE at first eligible forward from frozen geometry so
	// CUDA-graph captures embed stable pointers.
	d_key_proj     voidptr = unsafe { nil }
	d_val_proj     voidptr = unsafe { nil }
	d_norm_key     voidptr = unsafe { nil }
	d_norm_qry     voidptr = unsafe { nil }
	d_norm_cnv     voidptr = unsafe { nil }
	d_conv1d       voidptr = unsafe { nil }
	d_tmp          voidptr = unsafe { nil } // [tmp_key | tmp_val | tmp_gated | ple_emb] f32
	d_tmp_key      voidptr = unsafe { nil }
	d_tmp_val      voidptr = unsafe { nil }
	d_tmp_gated    voidptr = unsafe { nil }
	d_ple_emb      voidptr = unsafe { nil }
	d_state        voidptr = unsafe { nil } // [ple_slots_cap][win][hc_hidden] f32, zero-init
	d_state_next   voidptr = unsafe { nil }
	d_slot_ids     voidptr = unsafe { nil } // [ple_slots_cap] i32, restaged per forward
	ple_slots_cap  int     = 64
	ple_gpu        bool // CUDA build + weights device-side + geometry sane
	scratch_rows   int  // rows baked into d_tmp (0 = not allocated yet)
	geom_ple_dim   int  // frozen at bake (mismatch => decline / raise)
	geom_hidden    int
	geom_hc_mult   int
	geom_win       int
	staged_rows    int // rows staged for the current forward (0 = none)
	staged_nseg    int
	staged_rps     int
	staged_ple_dim int
	gpu_ready      bool // staging valid for this forward; dispatcher may use GPU
	engaged        bool // GPU injection has run at least once (sticky: conv state lives in d_state)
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
	sample_last_n   int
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
	dev_extents     bool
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
	ple_state      PleRuntimeState
	ple_row_bytes  int = 256
	hc_slots       HyperConnectionSlots
	gdn_bufs       GdnRuntimeBuffers
	kv_bufs        KvRuntimeBuffers
	act            ActivationScratch
	loop_state     LoopPassState
	mtp_head       MtpHeadDesc
	graph_runner   cuda.GraphBucketRunner
	// ES_DEBUG_TAPS dump seam (PB-2 per-layer receipts). Unset env => zero
	// executable-line change: every tap site is behind `m.tap_dir.len > 0`.
	tap_dir     string
	tap_sel     []string // stage-name globs ('*' prefix/suffix); empty when tap_all
	tap_all     bool
	tap_checked bool
	tap_step    int
	// Era-3 (all-`!`) boot #4 probes: one-shot logits finiteness/argmax receipt.
	logit_probe_done bool
}

pub fn build_qwen4_exp(cfg config.RuntimeConfig, manifest loader.ModelManifest, card_gib f64) !Qwen4ExpModel {
	n_layers := if manifest.cfg.num_hidden_layers > 0 { manifest.cfg.num_hidden_layers } else { 48 }
	interval := if manifest.cfg.full_attention_interval > 0 {
		manifest.cfg.full_attention_interval
	} else {
		4
	}
	mut layers := []LayerSpec{cap: n_layers}
	mut gdn_layers := []int{}
	mut qsa_layers := []int{}
	mut lw := []LayerRuntimeWeights{cap: n_layers}

	is_dense_attn := manifest.cfg.linear_num_value_heads == 0 && manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	for i := 0; i < n_layers; i++ {
		mut is_full := is_dense_attn || ((i + 1) % interval == 0)
		if !is_dense_attn && i < manifest.cfg.layer_types.len {
			is_full = manifest.cfg.layer_types[i] == 'full_attention'
		}
		kind := if is_full { LayerKind.qsa_full_attention } else { LayerKind.gated_delta_net }
		if is_full {
			qsa_layers << i
		} else {
			gdn_layers << i
		}
		has_ple := !is_dense_attn && ((i + 1) in manifest.cfg.ple_layer_ids)
		layers << LayerSpec{
			idx:         i
			kind:        kind
			has_qsa:     !is_dense_attn && is_full
			has_moe:     manifest.cfg.num_experts > 0 || !is_dense_attn
			has_hc_mix:  !is_dense_attn
			has_ple:     has_ple
			post_slot_b: (i % 2) == 1
		}
		lw << LayerRuntimeWeights{
			idx:  i
			kind: kind
		}
	}

	mut n_attn := if qsa_layers.len > 0 { qsa_layers.len } else { 1 }
	if !is_dense_attn && manifest.cfg.mtp_num_hidden_layers > 0 {
		n_attn += manifest.cfg.mtp_num_hidden_layers
	}
	kv_heads := if manifest.cfg.num_key_value_heads > 0 {
		manifest.cfg.num_key_value_heads
	} else {
		4
	}
	h_dim := if manifest.cfg.head_dim > 0 { manifest.cfg.head_dim } else { 128 }
	// Ensure 35% of kv_bytes_per_tok fits n_attn layers of K_nvfp4 (and 35% fits V_nvfp4, 6% fits scales).
	per_tok_k_bytes := u64(n_attn) * u64(kv_heads) * u64(h_dim / 2)
	needed_bpt := (per_tok_k_bytes * 100) / 35
	kv_bpt := if needed_bpt > u64(12480) { needed_bpt } else { u64(12480) }
	arena := loader.plan_model_arenas(manifest, cfg.max_batch_size, cfg.max_seq_len, kv_bpt, card_gib)!
	max_pages := if cfg.page_size > 0 {
		(cfg.max_seq_len + cfg.page_size - 1) / cfg.page_size
	} else {
		1536
	}
	yarn_fac := if manifest.cfg.rope_factor > 1.0 {
		manifest.cfg.rope_factor
	} else if is_dense_attn {
		f32(1.0)
	} else {
		f32(1.5)
	}

	mut ple_opt := ?loader.PleTable(none)
	mut ple_row_bytes := 256
	if manifest.ple_path.len > 0 {
		mut ple_off := u64(0)
		for s in manifest.shards {
			if s.path == manifest.ple_path {
				ple_off = s.data_offset
				break
			}
		}
		mut ple_tbl := loader.new_ple_table(manifest.ple_path, ple_off, cfg.ple_hot_rows, cfg.ple_markov_pref)
		ple_dim := if manifest.cfg.ple_embed_dim > 0 {
			manifest.cfg.ple_embed_dim
		} else {
			manifest.cfg.hidden_size
		}
		if _ := ple_tbl.load_ple_metadata(&manifest, manifest.cfg.ngram_size, manifest.cfg.heads_per_ngram, ple_dim, manifest.cfg.eos_token_id) {
			ple_row_bytes = ple_tbl.row_bytes
		}
		ple_opt = ple_tbl
	}

	mut overlays := []LoraPassOverlay{cap: 2}
	overlays << LoraPassOverlay{
		pass_idx: 0
		active:   false
	}
	overlays << LoraPassOverlay{
		pass_idx: 1
		active:   cfg.loop_passes >= 2
		rank:     16
		alpha:    1.0
	}

	return Qwen4ExpModel{
		cfg:           cfg
		manifest:      manifest
		arena:         arena
		layers:        layers
		gdn_layers:    gdn_layers
		qsa_layers:    qsa_layers
		streams:       cuda.new_stream_pair()
		vision_idx:    multimodal.build_vision_tensor_index(manifest)
		yarn_fac:      yarn_fac
		layer_weights: lw
		ple:           ple_opt
		ple_row_bytes: ple_row_bytes
		loop_state:    LoopPassState{
			configured_passes: if cfg.loop_passes > 1 { cfg.loop_passes } else { 1 }
			overlays:          overlays
		}
		mtp_head:      MtpHeadDesc{
			active:       manifest.cfg.mtp_num_hidden_layers > 0
			num_heads:    if manifest.cfg.mtp_num_hidden_layers > 0 {
				manifest.cfg.mtp_num_hidden_layers
			} else {
				1
			}
			kv_layer_idx: qsa_layers.len
		}
		graph_runner:  cuda.new_graph_bucket_runner(cfg.graph_buckets, max_pages)
	}
}

// Named-region layout inside the 'act_scratch_and_graph_desc' arena band
// (registry 1.3b): the hyper-connection streams plane occupies
// [streams_band_off, +streams_band_len) and moe_scratch begins right after.
// Forward legs writing more than streams_row_capacity() rows spill past the
// band end into the moe/expert bands (long-prompt corruption defect).
const streams_band_off = u64(320) * 1024 * 1024
const streams_band_len = u64(32) * 1024 * 1024
// Region length as RESERVED in loader/gpu_loader.v ('act_scratch_and_graph_desc',
// 448 MiB since the ABI v2 tail-slot growth, 456 MiB since the R-8 item-2
// widening; memset below uses this constant so it can never desync). Was 416 —
// stale against the reservation and misled the 416/424 layout audit (JA
// re-verification + PM addendum, 2026-12-09).
const act_region_len = u64(456) * 1024 * 1024

// streams_row_capacity is how many rows the named streams band
// ('act_scratch_and_graph_desc.streams_f32') safely holds at the loaded
// geometry (registry 1.3b): a row is hc_hidden f32, hc_hidden =
// hc_count × hidden_size (matches the dma byte math in execute_ple_injection).
// Returns 0 when geometry is unknown (dry/test fixtures); callers treat 0 as
// "no clamp / no assert".
pub fn (m &Qwen4ExpModel) streams_row_capacity() int {
	hc := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	row_bytes := u64(hc) * u64(m.manifest.cfg.hidden_size) * 4
	if row_bytes == 0 {
		return 0
	}
	mut cap := int(streams_band_len / row_bytes)
	// Grading fixture (R-8 item-5): ES_TEST_STREAMS_ROW_CAP lowers the cap to
	// exercise the chunker at a prescribed geometry (e.g. 2048-tok prefill at
	// row-cap 512) on any build. Unset/0/>=cap keeps the real-geometry cap;
	// test-only, never set in prod configs. Single choke point: the http.v fwd
	// closure and set_streams_row_cap (http.v :177) both read through here.
	ov_s := os.getenv('ES_TEST_STREAMS_ROW_CAP')
	if ov_s.len > 0 {
		ov := ov_s.int()
		if ov > 0 && ov < cap {
			cap = ov
		}
	}
	return cap
}

// ---- R-10(1) fused-GPU PLE injection -------------------------------------

// ple_gpu_active reports whether fused-GPU PLE injection is eligible at all:
// weights device-side, CUDA enabled, override env clear. Per-forward staging
// (gpu_ready) is checked separately by the dispatcher. ES_PLE_CPU=1 forces
// the legacy CPU path for grading and A-B evidence; GPU is the default.
pub fn (m &Qwen4ExpModel) ple_gpu_active() bool {
	if !m.ple_state.loaded || !m.ple_state.ple_gpu || !cuda.is_cuda_enabled() {
		return false
	}
	if os.getenv('ES_PLE_CPU') == '1' {
		return false
	}
	return true
}

// ple_ensure_scratch allocates the fused-injection arenas exactly once.
// Geometry (ple_dim / hidden / hc_mult / conv window) is a property of the
// loaded config and freezes at first allocation; a later call with different
// geometry declines, and raises once the GPU path is engaged (conv history
// lives in d_state, so switching mid-run would inject stale windows). Row
// capacity comes from the streams clamp so no healthy forward outgrows the
// baked arenas — CUDA graphs embed these pointers and must never observe a
// reallocation. Returns true when the arenas serve `rows` rows.
pub fn (mut m Qwen4ExpModel) ple_ensure_scratch(rows int, ple_dim int, hidden_dim int, hc_mult int, win int) !bool {
	hc_hidden := hc_mult * hidden_dim
	if m.ple_state.scratch_rows > 0 && (m.ple_state.geom_ple_dim != ple_dim || m.ple_state.geom_hidden != hidden_dim
		|| m.ple_state.geom_hc_mult != hc_mult || m.ple_state.geom_win != win) {
		if m.ple_state.engaged {
			return error('ple gpu geometry changed mid-run (${m.ple_state.geom_ple_dim}/${m.ple_state.geom_hidden}/${m.ple_state.geom_hc_mult}/${m.ple_state.geom_win} -> ${ple_dim}/${hidden_dim}/${hc_mult}/${win})')
		}
		return false
	}
	if rows <= 0 || ple_dim <= 0 || hc_hidden <= 0 {
		return false
	}
	if m.ple_state.scratch_rows == 0 {
		mut cap_rows := m.streams_row_capacity()
		if cap_rows < rows {
			cap_rows = rows
		}
		if cap_rows <= 0 {
			return false // unknown row clamp: stay on the CPU path
		}
		align256 := fn (x u64) u64 { return (x + 255) / 256 * 256 }
		key_bytes := u64(cap_rows) * u64(hc_hidden) * 4
		val_bytes := u64(cap_rows) * u64(hidden_dim) * 4
		gated_bytes := u64(cap_rows) * u64(hc_hidden) * 4
		emb_bytes := u64(cap_rows) * u64(ple_dim) * 4
		off_key := u64(0)
		off_val := align256(key_bytes)
		off_gated := off_val + align256(val_bytes)
		off_emb := off_gated + align256(gated_bytes)
		tmp_bytes := off_emb + align256(emb_bytes)
		d_tmp := cuda.malloc_device(tmp_bytes)!
		slots := u64(m.ple_state.ple_slots_cap)
		state_bytes := slots * u64(win) * u64(hc_hidden) * 4
		mut d_state := unsafe { voidptr(nil) }
		mut d_state_next := unsafe { voidptr(nil) }
		if win > 0 {
			d_state = cuda.malloc_device(state_bytes)!
			d_state_next = cuda.malloc_device(state_bytes)!
			rc_z1 := cuda.memset_async(d_state, 0, state_bytes, m.streams.compute)
			rc_z2 := cuda.memset_async(d_state_next, 0, state_bytes, m.streams.compute)
			if rc_z1 != 0 || rc_z2 != 0 {
				return error('ple gpu state zero-init failed (${rc_z1}/${rc_z2})')
			}
		}
		d_slot_ids := cuda.malloc_device(slots * 4)!
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('ple gpu scratch sync failed (${rc_sync})')
		}
		m.ple_state.d_tmp = d_tmp
		m.ple_state.d_tmp_key = unsafe { voidptr(u64(d_tmp) + off_key) }
		m.ple_state.d_tmp_val = unsafe { voidptr(u64(d_tmp) + off_val) }
		m.ple_state.d_tmp_gated = unsafe { voidptr(u64(d_tmp) + off_gated) }
		m.ple_state.d_ple_emb = unsafe { voidptr(u64(d_tmp) + off_emb) }
		m.ple_state.d_state = d_state
		m.ple_state.d_state_next = d_state_next
		m.ple_state.d_slot_ids = d_slot_ids
		m.ple_state.scratch_rows = cap_rows
		m.ple_state.geom_ple_dim = ple_dim
		m.ple_state.geom_hidden = hidden_dim
		m.ple_state.geom_hc_mult = hc_mult
		m.ple_state.geom_win = win
	}
	if rows > m.ple_state.scratch_rows {
		if m.ple_state.engaged {
			return error('ple gpu rows ${rows} exceed baked capacity ${m.ple_state.scratch_rows}')
		}
		return false
	}
	return true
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
		m.act.work_x = unsafe { voidptr(b + 168 * 1024 * 1024) }
		m.act.logits_f16 = unsafe { voidptr(b + 48 * 1024 * 1024) }
		m.act.d_out_tokens = unsafe { &i32(b + 200 * 1024 * 1024) }
		m.act.d_token_ids = unsafe { &i32(b + 202 * 1024 * 1024) }
		m.act.d_out_logprob = unsafe { &f32(b + 204 * 1024 * 1024) }
		m.hc_slots.post_a = unsafe { voidptr(b + 208 * 1024 * 1024) }
		m.hc_slots.post_b = unsafe { voidptr(b + 224 * 1024 * 1024) }
		m.hc_slots.dots = unsafe { voidptr(b + 240 * 1024 * 1024) }
		m.hc_slots.post_a_f32 = unsafe { &f32(b + 208 * 1024 * 1024) }
		m.hc_slots.post_b_f32 = unsafe { &f32(b + 224 * 1024 * 1024) }
		m.hc_slots.dots_f32 = unsafe { &f32(b + 240 * 1024 * 1024) }
		m.hc_slots.proj_m = if m.manifest.cfg.hc_lowrank > 0 {
			m.manifest.cfg.hc_lowrank + m.manifest.cfg.hc_count
		} else {
			324
		}
		m.kv_bufs.d_positions = unsafe { &i32(b + 248 * 1024 * 1024) }
		m.kv_bufs.d_seqlens = unsafe { &i32(b + 252 * 1024 * 1024) }
		m.kv_bufs.d_block_table = unsafe { &i32(b + 256 * 1024 * 1024) }
		m.kv_bufs.d_slots = unsafe { &i32(b + 264 * 1024 * 1024) }
		m.kv_bufs.page_fp16_slot = unsafe { &i32(b + 268 * 1024 * 1024) }
		m.kv_bufs.qsa_topk_indices = unsafe { &i32(b + 272 * 1024 * 1024) }
		// seal-page id staging carved from the tail of the 8 MiB d_block_table
		// reservation (max_blocks 4096 ints = 16 KiB live; 64 KiB offset clears
		// every legitimate table with 48 KiB slack).
		m.kv_bufs.d_seal_ids = unsafe { &i32(b + 256 * 1024 * 1024 + 64 * 1024) }
		if m.manifest.cfg.indexer_compress_ratio > 0 {
			m.kv_bufs.qsa_cr = m.manifest.cfg.indexer_compress_ratio
		}
		if m.manifest.cfg.indexer_budget > 0 && m.kv_bufs.qsa_cr > 0 {
			m.kv_bufs.qsa_topk = m.manifest.cfg.indexer_budget / m.kv_bufs.qsa_cr
		}
		m.mtp_head.next_hidden = unsafe { voidptr(b + 288 * 1024 * 1024) }
		m.mtp_head.logits_buf = unsafe { &f32(b + 300 * 1024 * 1024) }
		m.mtp_head.draft_tok_buf = unsafe { &i32(b + 318 * 1024 * 1024) }
		m.hc_slots.streams_f32 = unsafe { &f32(b + streams_band_off) }
		m.act.moe_scratch = unsafe { voidptr(b + streams_band_off + streams_band_len) }
		m.act.d_expert_ids = unsafe { &i32(b + 384 * 1024 * 1024) }
		m.act.d_expert_weights = unsafe { &f32(b + 386 * 1024 * 1024) }
		m.act.d_shared_gate = unsafe { &f32(b + 388 * 1024 * 1024) }
		m.act.shared_inter_buf = unsafe { voidptr(b + 390 * 1024 * 1024) }
		m.act.shared_out_buf = unsafe { voidptr(b + 396 * 1024 * 1024) }
		// R-8 item-2: gate-projection planes widened 8→16 MiB for 64 v-heads
		// (128 B/pos, rows capped 131 072); gdn_b moves 424→432 to back-to-back.
		m.act.gdn_a_buf = unsafe { voidptr(b + 416 * 1024 * 1024) }
		m.act.gdn_b_buf = unsafe { voidptr(b + 432 * 1024 * 1024) }
		// Fix-PR item 3 f32 param bands (see GdnRuntimeBuffers): absolute-layer-
		// indexed, 256 B/slot (64 f32, R-8 item-2 widening from 32), four-MiB
		// bands at 448/452 — tail of the 456 MiB act reservation.
		m.gdn_bufs.a_log_f32 = unsafe { voidptr(b + 448 * 1024 * 1024) }
		m.gdn_bufs.dt_bias_f32 = unsafe { voidptr(b + 452 * 1024 * 1024) }
		// Boot-time alignment asserts (fix-PR follow-up gate (b), boot #2
		// postmortem): every pointer feeding the dense/vector kernels must be
		// 16 B aligned by construction; drift in the carve trips this, not a
		// misaligned-address fault mid-decode.
		align_mask := (u64(m.act.gdn_a_buf) | u64(m.act.gdn_b_buf) |
			u64(m.gdn_bufs.a_log_f32) | u64(m.gdn_bufs.dt_bias_f32)) & u64(15)
		if align_mask != 0 {
			return error('boot alignment assert: GDN tail carve not 16 B aligned (mask=${align_mask})')
		}
		eprintln('[align] gdn tail carve + f32 bands 16B-aligned: OK')
		// Layout audit (PM addendum, 2026-12-09; R-8 item-2 re-carve): the
		// 416/432 tail bands ARE owned by 'act_scratch_and_graph_desc'
		// (reserved 456 MiB at gpu_loader.v + memset below); bound their
		// worst-case extent so any future band growth trips the same
		// class-error assert as the streams plane. gdn_a/b hold rows x
		// num_v_heads(64 worst-case) f16 = 128 B/pos; the conservative rows
		// cap is 131 072 (full context up to that ceiling — prefill clamp
		// binds tighter at runtime), which exactly fills each 16 MiB band and
		// leaves 65 536 with 2x margin.
		tail_rows_cap := u64(if m.cfg.max_seq_len > 0 && m.cfg.max_seq_len < 131072 {
			m.cfg.max_seq_len
		} else {
			131072
		})
		tail_slot := tail_rows_cap * 64 * 2
		if u64(416) * 1024 * 1024 + tail_slot > u64(432) * 1024 * 1024 {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc.gdn_a_buf' extends into gdn_b_buf band (rows_cap=${tail_rows_cap} -> ${tail_slot} B > 16 MiB)")
		}
		if u64(432) * 1024 * 1024 + tail_slot > u64(448) * 1024 * 1024 {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc.gdn_b_buf' extends into gdn f32 param bands (${tail_slot} B > 16 MiB)")
		}
		param_span := u64(if m.manifest.cfg.num_hidden_layers > 0 {
			m.manifest.cfg.num_hidden_layers
		} else {
			64
		}) * 256
		if param_span > u64(4) * 1024 * 1024 {
			return error('boot capacity assert: gdn f32 param bands exceed their 4 MiB tail (layers=${m.manifest.cfg.num_hidden_layers})')
		}
		m.mtp_head.streams_f32 = unsafe { &f32(b + 402 * 1024 * 1024) }
		m.mtp_head.normed_streams_f16 = unsafe { voidptr(b + 296 * 1024 * 1024) } // inside next_hidden band (288-300 MiB), far above its use
		m.mtp_head.tok_emb_buf = unsafe { voidptr(b + 406 * 1024 * 1024) }
		m.mtp_head.ones_f32 = unsafe { &f32(b + 410 * 1024 * 1024) }
		m.mtp_head.d_tok_buf = unsafe { &i32(b + 412 * 1024 * 1024) }
		// Boot-time capacity asserts (registry 1.3b/1.4): illegal band/chunk
		// combos fail loud here, not as silent long-prompt corruption later.
		if streams_band_off + streams_band_len > act_region_len {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc' layout drift (streams band end ${streams_band_off + streams_band_len} B > ${act_region_len} B)")
		}
		row_cap := m.streams_row_capacity()
		if row_cap > 0 && row_cap < m.cfg.page_size {
			return error("boot capacity assert: named region 'act_scratch_and_graph_desc.streams_f32' holds ${row_cap} rows < page_size ${m.cfg.page_size} (hidden=${m.manifest.cfg.hidden_size} hc=${m.manifest.cfg.hc_count})")
		}
	}
	if gdn_base := m.device_arena.region_ptr('gdn_base_and_stage') {
		// GDN ABI v2 (Phase-1 item 4): the four pointers below are PLANES of the
		// per-(layer, slot) state region, sized by the same ModelConfig helpers
		// the loader used (loader/gpu_loader.v). Kernel derives (layer_idx, slot)
		// addresses internally; formerly one aliased pointer quad shared every
		// GDN layer's conv+ssm state (registry row 1.2 root cause).
		n_gdn := u64(m.manifest.cfg.gdn_layer_count())
		cs, ss := m.manifest.cfg.gdn_state_strides()
		slots := u64(m.cfg.max_batch_size)
		conv_plane := n_gdn * slots * cs
		plane := conv_plane + n_gdn * slots * ss
		m.gdn_bufs.base_conv_state = gdn_base
		m.gdn_bufs.base_ssm_state = unsafe { voidptr(u64(gdn_base) + conv_plane) }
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
		// R-8 item-4: indexer pooled band = region remainder after the five NVFP4
		// parts (38+6+6+38+6 percent leaves ~6 percent), strided like the planes above.
		qsa_band := kv_sz - (k_part + ks_part + km_part + v_part + vs_part)
		if n_kv_layers > 0 && qsa_band >= 256 {
			m.kv_bufs.layer_qsa_stride = (qsa_band / u64(n_kv_layers)) & ~u64(255)
		}
		// Load-time indexer geometry witness + readiness gate (prints once per load).
		// The top-k kernel reads the pooled band as one indexer kv-head row of
		// cuda.qsa_idx_dim bytes (pinned by static_assert in es_qsa_topk.cu). Any
		// mismatch (foreign manifest geometry, undersized band) leaves
		// qsa_indexer_ready false and run_qsa_attention_step keeps the legacy main
		// feed — a gate miss must never become a broken read.
		gate_idx_h := if m.manifest.cfg.indexer_n_heads > 0 {
			m.manifest.cfg.indexer_n_heads
		} else {
			4
		}
		gate_idx_kvh := if m.manifest.cfg.indexer_kv_heads > 0 {
			m.manifest.cfg.indexer_kv_heads
		} else {
			1
		}
		gate_idx_hd := if m.manifest.cfg.indexer_head_dim > 0 {
			m.manifest.cfg.indexer_head_dim
		} else {
			128
		}
		gate_ps_src := if m.cfg.page_size > 0 { m.cfg.page_size } else { 0 }
		gate_ps := u64(gate_ps_src)
		gate_cr_src := if m.kv_bufs.qsa_cr > 0 { m.kv_bufs.qsa_cr } else { 1 }
		gate_cr := u64(gate_cr_src)
		// Pooled bytes per layer: max_batch x max_blocks blocks x ceil(page_size/cr)
		// pooled rows x idx_kvh * idx_hd e4m3 bytes per row (kernel indexes
		// (b * max_blocks + blk), so the batch axis bounds the band walk too).
		rows_per_page := (gate_ps + gate_cr - 1) / gate_cr
		qsa_need := u64(m.cfg.max_batch_size) * u64(m.kv_bufs.max_blocks) * rows_per_page * u64(gate_idx_kvh) * u64(gate_idx_hd)
		qsa_geo_ok := gate_ps > 0 && gate_idx_kvh == 1 && gate_idx_hd == cuda.qsa_idx_dim
		qsa_ready := qsa_geo_ok && m.kv_bufs.layer_qsa_stride >= qsa_need
		println('[qsa] idx_h=${gate_idx_h} idx_kvh=${gate_idx_kvh} idx_hd=${gate_idx_hd} band=${m.kv_bufs.layer_qsa_stride} need=${qsa_need} ready=${qsa_ready}')
		if !qsa_ready {
			println('[qsa] WARNING: indexer feed gate closed (geometry needs idx_kvh==1 && idx_hd==${cuda.qsa_idx_dim}, band >= need); legacy main feed retained')
		}
		m.kv_bufs.qsa_indexer_ready = qsa_ready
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
			cuda.memset_async(m.act.hidden, 0, act_region_len, m.streams.compute)
		}
		if m.mtp_head.ones_f32 != unsafe { nil } {
			ones := []f32{len: 256, init: f32(1.0)}
			m.streams.dma_h2d_sync(voidptr(m.mtp_head.ones_f32), ones.data, u64(ones.len) * 4)
		}
		if m.kv_bufs.page_fp16_slot != unsafe { nil } {
			cuda.memset_async(voidptr(m.kv_bufs.page_fp16_slot), 0xff, 4 * 1024 * 1024, m.streams.compute)
			// Host mirror starts in the same state as the memset-1 table: nothing assigned.
			m.kv_bufs.fp16_ring = []i32{len: m.cfg.max_batch_size * 2, init: i32(-1)}
			m.kv_bufs.fp16_slab = []i32{len: 64, init: i32(-1)}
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
		}
		cuda.stream_synchronize(m.streams.compute)
	}
}

fn (mut m Qwen4ExpModel) try_load_ptr(mut sl loader.ShardLoader, base string) (voidptr, voidptr, voidptr, voidptr, bool, int, int, f32, int) {
	q := sl.load_quant_tensor(base, &m.streams) or {
		return unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, false, 4, 0, f32(1.0), 0
	}
	out_dim := if q.fmt == .exl3 && q.shape.len >= 2 {
		int(q.shape[1]) * 16
	} else if q.shape.len >= 1 {
		int(q.shape[0])
	} else {
		0
	}
	return q.dev_ptr, q.scale_ptr, q.suh_ptr, q.svh_ptr, q.fmt == .exl3, q.bits, q.codebook, q.global_sc, out_dim
}

fn (mut m Qwen4ExpModel) try_load_first(mut sl loader.ShardLoader, bases []string) (voidptr, voidptr, voidptr, voidptr, bool, int, int, f32, int) {
	for b in bases {
		if _ := m.manifest.resolve_quant_tensor(b) {
			return m.try_load_ptr(mut sl, b)
		}
	}
	return unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, false, 4, 0, f32(1.0), 0
}

fn (mut m Qwen4ExpModel) load_linear_first(mut sl loader.ShardLoader, bases []string) LinearTensor {
	w, sc, suh, svh, is_exl3, bpw, cb, gsc, out_dim := m.try_load_first(mut sl, bases)
	return LinearTensor{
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

fn (mut m Qwen4ExpModel) load_block_weights(mut sl loader.ShardLoader, idx int, kind LayerKind, bases []string, num_experts int) !LayerRuntimeWeights {
	mut q_bases := []string{cap: bases.len}
	mut k_bases := []string{cap: bases.len}
	mut v_bases := []string{cap: bases.len}
	mut o_bases := []string{cap: bases.len}
	mut qn_bases := []string{cap: bases.len}
	mut kn_bases := []string{cap: bases.len}
	mut iq_bases := []string{cap: bases.len * 2}
	mut iqn_bases := []string{cap: bases.len}
	mut ikn_bases := []string{cap: bases.len}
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
		iqn_bases << '${p}.self_attn.indexer.q_layernorm'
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

	in_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, in_bases)
	post_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, pn_bases)
	q_lin := m.load_linear_first(mut sl, q_bases)
	k_lin := m.load_linear_first(mut sl, k_bases)
	v_lin := m.load_linear_first(mut sl, v_bases)
	o_lin := m.load_linear_first(mut sl, o_bases)
	qn, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, qn_bases)
	kn, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, kn_bases)
	idx_qk_lin := m.load_linear_first(mut sl, iq_bases)
	iqn, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, iqn_bases)
	ikn, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ikn_bases)
	gdn_lin := m.load_linear_first(mut sl, gdn_qkv_bases)
	gdn_z_lin := m.load_linear_first(mut sl, gdn_z_bases)
	gdn_a_lin := m.load_linear_first(mut sl, gdn_a_bases)
	gdn_b_lin := m.load_linear_first(mut sl, gdn_b_bases)
	// Boot-time alignment assert (fix-PR follow-up gate (b)): the dense GEMV
	// vector leg reads uint4 (16 B) from these weight bases; stage_loc_to_device
	// pads allocations to 256 B, so anything else here is layout drift.
	if (unsafe { u64(gdn_a_lin.w) } | unsafe { u64(gdn_b_lin.w) }) & 15 != 0 {
		return error('boot alignment assert: gdn in_proj_a/b weight base not 16 B aligned')
	}
	gcw, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, gdn_cw_bases)
	gcb, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, gdn_cb_bases)
	gdt, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, gdn_dt_bases)
	gal, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, gdn_al_bases)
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
				m.probe_band('dt_bias', unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(idx) * 256) }, vals, idx)!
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
				m.probe_band('a_log', unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(idx) * 256) }, vals, idx)!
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
	gnw, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, gdn_nw_bases)
	gdn_out_lin := m.load_linear_first(mut sl, gdn_o_bases)
	mr, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, mr_bases)
	me, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, me_bases)
	sg_lin := m.load_linear_first(mut sl, sg_bases)
	su_lin := m.load_linear_first(mut sl, su_bases)
	sd_lin := m.load_linear_first(mut sl, sd_bases)
	seg_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, seg_bases)
	ahn, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ahc_n)
	ahd, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ahc_d)
	ahu, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ahc_u)
	ahi, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ahc_i)
	mhn, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, mhc_n)
	mhd, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, mhc_d)
	mhu, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, mhc_u)
	mhi, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, mhc_i)

	mut d_gt := &voidptr(unsafe { nil })
	mut d_gsu := &voidptr(unsafe { nil })
	mut d_gsv := &voidptr(unsafe { nil })
	mut d_ut := &voidptr(unsafe { nil })
	mut d_usu := &voidptr(unsafe { nil })
	mut d_usv := &voidptr(unsafe { nil })
	mut d_dt := &voidptr(unsafe { nil })
	mut d_dsu := &voidptr(unsafe { nil })
	mut d_dsv := &voidptr(unsafe { nil })
	mut exp_bpw := 4
	mut exp_cb := 2
	if num_experts > 0 && bases.len > 0 {
		mut exp_prefix := ''
		for p in bases {
			if _ := m.manifest.resolve_quant_tensor('${p}.mlp.experts.0.gate_proj') {
				exp_prefix = p
				break
			}
		}
		if exp_prefix.len > 0 {
			mut gate_t := []voidptr{len: num_experts, init: unsafe { nil }}
			mut gate_su := []voidptr{len: num_experts, init: unsafe { nil }}
			mut gate_sv := []voidptr{len: num_experts, init: unsafe { nil }}
			mut up_t := []voidptr{len: num_experts, init: unsafe { nil }}
			mut up_su := []voidptr{len: num_experts, init: unsafe { nil }}
			mut up_sv := []voidptr{len: num_experts, init: unsafe { nil }}
			mut down_t := []voidptr{len: num_experts, init: unsafe { nil }}
			mut down_su := []voidptr{len: num_experts, init: unsafe { nil }}
			mut down_sv := []voidptr{len: num_experts, init: unsafe { nil }}
			for e := 0; e < num_experts; e++ {
				ep := '${exp_prefix}.mlp.experts.${e}'
				g := m.load_linear_first(mut sl, ['${ep}.gate_proj'])
				u := m.load_linear_first(mut sl, ['${ep}.up_proj'])
				d := m.load_linear_first(mut sl, ['${ep}.down_proj'])
				if e == 0 {
					exp_bpw = g.bpw
					exp_cb = g.cb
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
		pk_w, _, _, _, _, _, _, _, _ = m.try_load_first(mut sl, ['${pp}.key_proj'])
		pv_w, _, _, _, _, _, _, _, _ = m.try_load_first(mut sl, ['${pp}.value_proj'])
		pnk_w, _, _, _, _, _, _, _, _ = m.try_load_first(mut sl, ['${pp}.norm_key'])
		pnq_w, _, _, _, _, _, _, _, _ = m.try_load_first(mut sl, ['${pp}.norm_query'])
		pnc_w, _, _, _, _, _, _, _, _ = m.try_load_first(mut sl, ['${pp}.norm_conv'])
		pc_w, _, _, _, _, _, _, _, _ = m.try_load_first(mut sl, ['${pp}.conv1d'])
		if !sl.dry_run && pk_w != unsafe { nil } {
			m.ple_state.loaded = true
			m.ple_state.layer_idx = idx
			m.ple_state.key_proj_f16 = sl.load_host_f16_tensor('${pp}.key_proj') or { []u16{} }
			m.ple_state.val_proj_f16 = sl.load_host_f16_tensor('${pp}.value_proj') or { []u16{} }
			m.ple_state.norm_key_f16 = sl.load_host_f16_tensor('${pp}.norm_key') or { []u16{} }
			m.ple_state.norm_qry_f16 = sl.load_host_f16_tensor('${pp}.norm_query') or { []u16{} }
			m.ple_state.norm_cnv_f16 = sl.load_host_f16_tensor('${pp}.norm_conv') or { []u16{} }
			m.ple_state.conv1d_f16 = sl.load_host_f16_tensor('${pp}.conv1d') or { []u16{} }
			// R-10(1): the try_load_first handles above ARE the device-side f16
			// weight tensors (loader arena, lives as long as the model). Keep
			// them so injection runs as fused kernels with zero uploads. Host
			// slices stay loaded above: they define the per-element norm bounds
			// the kernels respect and back the CPU fallback.
			$if cuda ? {
				if pv_w != unsafe { nil } && pnk_w != unsafe { nil } && pnq_w != unsafe { nil } && pnc_w != unsafe { nil } && pc_w != unsafe { nil } {
					m.ple_state.d_key_proj = pk_w
					m.ple_state.d_val_proj = pv_w
					m.ple_state.d_norm_key = pnk_w
					m.ple_state.d_norm_qry = pnq_w
					m.ple_state.d_norm_cnv = pnc_w
					m.ple_state.d_conv1d = pc_w
					m.ple_state.ple_gpu = true
				}
			}
		}
	}

	pri := if kind == .qsa_full_attention { q_lin } else { gdn_lin }
	return LayerRuntimeWeights{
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
		idx_k_proj:           ikn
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
		expert_bpw:           exp_bpw
		expert_cb:            exp_cb
		use_exl3:             pri.is_exl3
		bpw:                  pri.bpw
		codebook_id:          pri.cb
		global_sc:            pri.global_sc
	}
}

pub fn (mut m Qwen4ExpModel) load_weights(dry_run bool) !int {
	if m.device_arena.region_ptrs.len == 0 {
		m.init_device_arenas(dry_run)!
	}
	mut sl := loader.new_shard_loader(m.manifest, &m.device_arena, dry_run)
	defer {
		sl.cleanup()
	}
	emb_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['model.embed_tokens',
		'model.language_model.embed_tokens'])
	m.act.embed_w = emb_w
	n_exp := m.manifest.cfg.num_experts
	for i := 0; i < m.layers.len; i++ {
		lm := 'model.language_model.layers.${i}'
		ml := 'model.layers.${i}'
		m.layer_weights[i] = m.load_block_weights(mut sl, i, m.layers[i].kind, [lm, ml], n_exp)!
	}
	fn_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
		'model.language_model.norm',
		'model.norm',
	])
	m.act.final_norm_w = fn_w
	fhc_n, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['model.language_model.hyper_connection_mixer.hc_norm'])
	fhc_d, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['model.language_model.hyper_connection_mixer.input_mix_weight_down'])
	fhc_u, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['model.language_model.hyper_connection_mixer.input_mix_weight_up'])
	m.act.final_hc_norm_w = fhc_n
	m.act.final_hc_down_w = fhc_d
	m.act.final_hc_up_w = fhc_u

	lm_w, lm_sc, lm_suh, lm_svh, lm_exl3, lm_bpw, lm_cb, lm_gsc, _ := m.try_load_ptr(mut sl, 'lm_head')
	m.act.lm_head_w = lm_w
	m.act.lm_head_sc = lm_sc
	m.act.lm_head_suh = lm_suh
	m.act.lm_head_svh = lm_svh
	m.act.lm_head_exl3 = lm_exl3
	m.act.lm_head_bpw = lm_bpw
	m.act.lm_head_cb = lm_cb
	m.act.lm_head_gsc = lm_gsc
	if m.mtp_head.active {
		pfh, _, _, _, _, _, _, _, pfh_len := m.try_load_first(mut sl, ['mtp.pre_fc_norm_hidden'])
		pfe, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp.pre_fc_norm_embedding'])
		fch := m.load_linear_first(mut sl, ['mtp.fc_hidden', 'mtp.layers.0.eh_proj'])
		fce := m.load_linear_first(mut sl, ['mtp.fc_embedding'])
		mn_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, [
			'mtp.hyper_connection_mixer.hc_norm',
			'mtp.layers.0.norm',
		])
		md_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp.hyper_connection_mixer.input_mix_weight_down'])
		mu_w, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['mtp.hyper_connection_mixer.input_mix_weight_up'])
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
		m.mtp_head.lm_head_w = lm_w
		m.mtp_head.layer0 = m.load_block_weights(mut sl, 0, .qsa_full_attention, ['mtp.layers.0'], n_exp)!
		// Fix-PR discriminator (spec item 4): mtp.fc_hidden/fc_embedding MUST
		// arrive quantized-exl3 (deterministic name-winners, qwen4_exp assembly
		// above) so the new dense leg in run_linear captures ZERO MTP GEMVs —
		// the MTP decouple depends on this staying false.
		if !fch.is_exl3 || !fce.is_exl3 {
			return error('boot discriminator: mtp fc_hidden/fc_embed not exl3 (hidden_exl3=${fch.is_exl3} embed_exl3=${fce.is_exl3}) — dense leg would hijack the MTP projection')
		}
		println('DISCRIMINATOR_MTP fc_hidden_lin<-mtp.fc_hidden is_exl3=true bpw=${fch.bpw} fc_embed_lin<-mtp.fc_embedding is_exl3=true bpw=${fce.bpw}')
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

fn (m &Qwen4ExpModel) run_linear(x voidptr, t LinearTensor, y voidptr, rows int, k_dim int, n_dim int) int {
	if t.w == unsafe { nil } {
		return cuda.es_err_invalid_arg
	}
	if t.is_exl3 {
		return cuda.gemv_exl3_had(x, t.w, t.suh, t.svh, m.act.work_x, y, i32(rows), i32(k_dim), i32(n_dim), i32(t.bpw), i32(t.cb), m.streams.compute)
	}
	// Dense leg for bare (unquantized) weights — registry fix-PR, PM ratified
	// fix-law seq 2682: generic dispatch, no GDN special case. Every exl3 AND
	// nvfp4 tensor carries a scale pointer, so !is_exl3 && sc==nil is
	// unreachable on all previously-live paths (zero behavior change there);
	// today this leg captures exactly the bare-F16 GDN in_proj_a/b (the
	// rc=1 boot failure: they fell into es_gemv_nvfp4, whose entry guard on
	// !w_scales_e4m3 returned ES_ERR_INVALID_ARG). Device dtype is f16 for
	// every storable bare format (BF16 staging converts to f16 bits), so the
	// dtype arg is 0; kernel-reserved dtype 1 awaits native BF16 storage (R4).
	if t.sc == unsafe { nil } {
		return cuda.gemv_dense(x, t.w, y, i32(rows), i32(k_dim), i32(n_dim), 0, m.streams.compute)
	}
	return cuda.gemv_nvfp4(x, t.w, t.sc, t.global_sc, y, i32(rows), i32(k_dim), i32(n_dim), m.streams.compute)
}

fn f16_u16_to_f32(h u16) f32 {
	sign := (u32(h) & 0x8000) << 16
	exp := (u32(h) >> 10) & 0x1F
	mant := u32(h) & 0x3FF
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign
		} else {
			mut m := mant
			mut e := u32(127 - 14)
			for (m & 0x400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x3FF
			bits = sign | (e << 23) | (m << 13)
		}
	} else if exp == 31 {
		bits = sign | 0x7F800000 | (mant << 13)
	} else {
		bits = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return *unsafe { &f32(&bits) }
}

// execute_ple_injection injects PLE contributions into the streams plane for
// a flat rows-major batch. R-8 item-5: `slots` carries one slot id per
// sequence (ForwardBatch.slot_ids convention — uniform rows per sequence,
// rows % slots.len == 0). Conv state is keyed PER SLOT so concurrent
// sequences never bleed context through each other's window; empty/misaligned
// vectors fall back to the legacy whole-batch slot-0 behavior bit-for-bit.
fn (mut m Qwen4ExpModel) execute_ple_injection(slots []i32, rows int, hidden_dim int, hc_mult int, ple_emb []f32) ! {
	if !m.ple_state.loaded || ple_emb.len == 0 || m.hc_slots.streams_f32 == unsafe { nil } {
		return
	}
	hc_hidden := hc_mult * hidden_dim
	ple_dim := ple_emb.len / rows
	if ple_dim <= 0 || m.ple_state.key_proj_f16.len < hc_hidden * ple_dim || m.ple_state.val_proj_f16.len < hidden_dim * ple_dim {
		return
	}
	bytes := u64(rows) * u64(hc_hidden) * 4
	mut streams := []f32{len: rows * hc_hidden}
	rc_d2h := m.streams.dma_d2h_sync(streams.data, voidptr(m.hc_slots.streams_f32), bytes)
	if rc_d2h != 0 {
		return error('ple streams d2h failed: rc=${rc_d2h}')
	}

	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	gate_scale := f32(1.0 / math.sqrt(f64(hidden_dim)))
	dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
	k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
		m.manifest.cfg.ple_conv_kernel_size
	} else {
		4
	}
	win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }

	mut key := []f32{len: hc_hidden}
	mut val := []f32{len: hidden_dim}
	mut q_normed := []f32{len: hidden_dim}
	mut k_normed := []f32{len: hidden_dim}

	// Uniform segmentation per ForwardBatch convention: slot_ids carries one
	// id per sequence and rows divide evenly across sequences. Legacy callers
	// (empty slots) collapse to a single slot-0 segment — bit-for-bit former
	// behavior.
	nseg := if slots.len > 0 && rows % slots.len == 0 {
		slots.len
	} else {
		1
	}
	rps := rows / nseg
	for si := 0; si < nseg; si++ {
		slot := if slots.len > 0 {
			slots[si]
		} else {
			0
		}
		mut conv_st := m.ple_state.slot_conv_st[slot] or { []f32{len: win * hc_hidden} }
		if conv_st.len < win * hc_hidden {
			conv_st = []f32{len: win * hc_hidden}
		}
		mut gated_hist := []f32{len: (win + rps) * hc_hidden}
		for t := 0; t < win; t++ {
			for c := 0; c < hc_hidden; c++ {
				gated_hist[t * hc_hidden + c] = conv_st[t * hc_hidden + c]
			}
		}

		for lr := 0; lr < rps; lr++ {
			r_abs := si * rps + lr
			emb_off := r_abs * ple_dim
			for out_i := 0; out_i < hc_hidden; out_i++ {
				mut acc := f32(0.0)
				w_off := out_i * ple_dim
				for k := 0; k < ple_dim; k++ {
					acc += ple_emb[emb_off + k] * f16_u16_to_f32(m.ple_state.key_proj_f16[w_off + k])
				}
				key[out_i] = acc
			}
			for out_i := 0; out_i < hidden_dim; out_i++ {
				mut acc := f32(0.0)
				w_off := out_i * ple_dim
				for k := 0; k < ple_dim; k++ {
					acc += ple_emb[emb_off + k] * f16_u16_to_f32(m.ple_state.val_proj_f16[w_off + k])
				}
				val[out_i] = acc
			}
			for h := 0; h < hc_mult; h++ {
				base := h * hidden_dim
				s_base := r_abs * hc_hidden + base
				mut sq_k := f32(0.0)
				mut sq_q := f32(0.0)
				for d := 0; d < hidden_dim; d++ {
					kv := key[base + d]
					qv := streams[s_base + d]
					sq_k += kv * kv
					sq_q += qv * qv
				}
				inv_k := f32(1.0 / math.sqrt(f64(sq_k / f32(hidden_dim) + eps)))
				inv_q := f32(1.0 / math.sqrt(f64(sq_q / f32(hidden_dim) + eps)))
				mut dot := f32(0.0)
				for d := 0; d < hidden_dim; d++ {
					nk_w := if base + d < m.ple_state.norm_key_f16.len {
						f32(1.0) + f16_u16_to_f32(m.ple_state.norm_key_f16[base + d])
					} else {
						f32(1.0)
					}
					nq_w := if base + d < m.ple_state.norm_qry_f16.len {
						f32(1.0) + f16_u16_to_f32(m.ple_state.norm_qry_f16[base + d])
					} else {
						f32(1.0)
					}
					kn := key[base + d] * inv_k * nk_w
					qn := streams[s_base + d] * inv_q * nq_w
					k_normed[d] = kn
					q_normed[d] = qn
					dot += qn * kn
				}
				g := dot * gate_scale
				ag := if g < 0 { -g } else { g }
				sq_g := f32(math.sqrt(f64(if ag > f32(1e-6) { ag } else { f32(1e-6) })))
				ss := if g > 0 {
					sq_g
				} else if g < 0 {
					-sq_g
				} else {
					f32(0.0)
				}
				sig := f32(1.0 / (1.0 + math.exp(f64(-ss))))
				mut sq_c := f32(0.0)
				for d := 0; d < hidden_dim; d++ {
					gv := sig * val[d]
					streams[s_base + d] += gv
					sq_c += gv * gv
				}
				inv_c := f32(1.0 / math.sqrt(f64(sq_c / f32(hidden_dim) + eps)))
				for d := 0; d < hidden_dim; d++ {
					gv := sig * val[d]
					nc_w := if base + d < m.ple_state.norm_cnv_f16.len {
						f32(1.0) + f16_u16_to_f32(m.ple_state.norm_cnv_f16[base + d])
					} else {
						f32(1.0)
					}
					gated_hist[(win + lr) * hc_hidden + base + d] = gv * inv_c * nc_w
				}
			}
			if k_sz > 0 && m.ple_state.conv1d_f16.len >= hc_hidden * k_sz {
				for c := 0; c < hc_hidden; c++ {
					mut conv_sum := f32(0.0)
					for tap := 0; tap < k_sz; tap++ {
						src_t := (win + lr) - (k_sz - 1 - tap) * dilation
						if src_t >= 0 {
							conv_sum += gated_hist[src_t * hc_hidden + c] * f16_u16_to_f32(m.ple_state.conv1d_f16[c * k_sz + tap])
						}
					}
					silu_c := conv_sum / f32(1.0 + math.exp(f64(-conv_sum)))
					streams[r_abs * hc_hidden + c] += silu_c
				}
			}
		}
		if win > 0 {
			for t := 0; t < win; t++ {
				src_t := rps + t
				for c := 0; c < hc_hidden; c++ {
					conv_st[t * hc_hidden + c] = gated_hist[src_t * hc_hidden + c]
				}
			}
			m.ple_state.slot_conv_st[slot] = conv_st
		}
	}
	rc_h2d := m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), streams.data, bytes)
	if rc_h2d != 0 {
		return error('ple streams h2d failed: rc=${rc_h2d}')
	}
}

// ES_DEBUG_TAPS=<dir>: eager-leg activation dumps for PB-2 per-layer receipts.
// ES_DEBUG_TAP_STAGES=<comma globs> selects stages (single-'*' prefix/suffix/
// infix globs, e.g. `L*:boundary_hidden,final:*,mtp${s}:in`; default 'all').
// Raw little-endian .bin per (step, stage) + taps.csv index.
// Graph-captured steps never enter the pipeline (can_graph), so taps are
// eager-only by construction. Zero effect when ES_DEBUG_TAPS is unset.
// Era-3 boot #4 probes (PM seq 2979 band probe; QA band contract seq 3063:
// bit-exact, no epsilon — hence raw 32-value vectors on one line per slot).
fn (m &Qwen4ExpModel) probe_band(tag string, slot voidptr, vals &[]f32, idx int) ! {
	if slot == unsafe { nil } || vals.len == 0 {
		return
	}
	nbytes := u64(vals.len) * 4
	mut rb := []u8{len: int(nbytes)}
	rc := m.streams.dma_d2h_sync(rb.data, slot, nbytes)
	if rc != 0 {
		return error('layer ${idx} ${tag} band readback failed: rc=${rc}')
	}
	mut diffs := 0
	mut out := ''
	for j in 0 .. vals.len {
		got := math.f32_from_bits(binary.little_endian_u32(rb[j * 4..j * 4 + 4]))
		if got != vals[j] {
			diffs += 1
		}
		if j > 0 {
			out += ' '
		}
		out += got.str()
	}
	println('[bands] layer=${idx} ${tag} diffs=${diffs}/${vals.len} vals=${out}')
}

fn (mut m Qwen4ExpModel) probe_logits(logits voidptr, vocab int) {
	if m.logit_probe_done || logits == unsafe { nil } || vocab <= 0 {
		return
	}
	m.logit_probe_done = true
	mut buf := []u8{len: vocab * 4}
	rc := m.streams.dma_d2h_sync(buf.data, logits, u64(vocab) * 4)
	if rc != 0 {
		println('[logits] probe d2h failed rc=${rc}')
		return
	}
	mut nonfinite := 0
	mut amax := f32(0)
	mut amax_i := 0
	for j in 0 .. vocab {
		bits := binary.little_endian_u32(buf[j * 4..j * 4 + 4])
		// exponent all-ones ⇒ NaN or Inf (bit-exact finiteness test, no libm dep)
		if (bits & 0x7F800000) == 0x7F800000 {
			nonfinite += 1
			continue
		}
		v := math.f32_from_bits(bits)
		if j == 0 || v > amax {
			amax = v
			amax_i = j
		}
	}
	println('[logits] row0 vocab=${vocab} nonfinite=${nonfinite} argmax=${amax_i} argmax_val=${amax}')
}

fn (mut m Qwen4ExpModel) ensure_taps() {
	if m.tap_checked {
		return
	}
	m.tap_checked = true
	dir := os.getenv_opt('ES_DEBUG_TAPS') or { '' }
	if dir.len == 0 {
		return
	}
	m.tap_dir = dir
	os.mkdir_all(dir) or {}
	sel := os.getenv_opt('ES_DEBUG_TAP_STAGES') or { 'all' }
	if sel == 'all' {
		m.tap_all = true
		return
	}
	for pat in sel.split(',') {
		p := pat.trim_space()
		if p.len > 0 {
			m.tap_sel << p
		}
	}
	mut fh := os.create('${dir}/taps.csv') or { return }
	fh.writeln('stage,step,file,rows,dtype') or {}
	fh.close()
}

fn (m &Qwen4ExpModel) tap_selected(stage string) bool {
	if m.tap_all {
		return true
	}
	for pat in m.tap_sel {
		if pat == stage {
			return true
		}
		// General single-'*' glob: `prefix*suffix` (covers leading/trailing-only
		// wildcards too, e.g. `L*:boundary_hidden` for whole-population bisection).
		mut si := -1
		for i in 0 .. pat.len {
			if pat[i] == u8(`*`) {
				si = i
				break
			}
		}
		if si >= 0 {
			prefix := pat[..si]
			suffix := pat[si + 1..]
			if stage.len >= prefix.len + suffix.len && stage.starts_with(prefix) && stage.ends_with(suffix) {
				return true
			}
			continue
		}
	}
	return false
}

fn (mut m Qwen4ExpModel) tap_stage(stage string, src voidptr, rows int, dim int, is_f32 bool) ! {
	if m.tap_dir.len == 0 || src == unsafe { nil } || rows <= 0 || dim <= 0 || !m.tap_selected(stage) {
		return
	}
	elem_sz := if is_f32 { 4 } else { 2 }
	nbytes := u64(rows) * u64(dim) * u64(elem_sz)
	mut buf := []u8{len: int(nbytes)}
	rc := m.streams.dma_d2h_sync(buf.data, src, nbytes)
	if rc != 0 {
		return error('tap d2h for ${stage} failed: rc=${rc}')
	}
	slug := stage.replace(':', '_')
	fname := '${m.tap_dir}/${m.tap_step}_${slug}.bin'
	os.write_bytes(fname, buf) or { return error('tap write ${fname} failed') }
	mut cf := os.open_append('${m.tap_dir}/taps.csv') or {
		return
	}
	dt := if is_f32 { 'f32' } else { 'f16' }
	cf.writeln('${stage},${m.tap_step},${m.tap_step}_${slug}.bin,${rows},${dt}') or {}
	cf.close()
}

fn (m &Qwen4ExpModel) write_fp16_slot(phys int, val int, stage int) {
	// Directed 4-byte H2D into the global (phys-indexed) page_fp16_slot table;
	// a contiguous overwrite cannot scatter it, so each assignment is its own copy.
	// Staging slot `stage` is rotated by the caller so queued copies never race a
	// shared buffer; served steps sync per response, so the window cannot lapse.
	if m.kv_bufs.page_fp16_slot == unsafe { nil } || m.kv_bufs.fp16_slab.len == 0 {
		return
	}
	i := stage % m.kv_bufs.fp16_slab.len
	unsafe {
		pslab := &m.kv_bufs.fp16_slab[i]
		pslab[0] = i32(val)
		cuda.memcpy_async(voidptr(&m.kv_bufs.page_fp16_slot[phys]), voidptr(pslab), u64(4),
			cuda.cuda_memcpy_host_to_device, m.streams.compute)
	}
}

fn (m &Qwen4ExpModel) seal_fp16_page(phys int, num_kv_heads int, head_dim int) ! {
	// Seal a fully-resident open-tail page into the per-layer NVFP4 planes with its
	// per-page K channel means written to k_mean_fp16 (es_sealkv_seal_page). Cold
	// path: fires once per page rotation out of the ring, one page per call. The
	// caller invokes this while page_fp16_slot[phys] still maps the FP16 plane,
	// which the kernel uses as the source locator. Stream order puts every prior
	// append into the snapshot; the unmap is queued only after this returns.
	if m.kv_bufs.sealkv_fp16 == unsafe { nil } || m.kv_bufs.k_nvfp4 == unsafe { nil }
		|| m.kv_bufs.page_fp16_slot == unsafe { nil } || m.kv_bufs.d_seal_ids == unsafe { nil }
		|| m.kv_bufs.layer_sk_stride == 0 {
		return
	}
	// Blocking single-int upload: synchronous, so a stack buffer is safe and no
	// rotating staging slot is consumed (write_fp16_slot's async batch needs those).
	mut idv := i32(phys)
	if m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_seal_ids), voidptr(&idv), u64(4)) != 0 {
		return error('sealkv seal ids upload failed (phys ${phys})')
	}
	for ki := 0; ki < m.qsa_layers.len; ki++ {
		mk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(ki) * m.kv_bufs.layer_k_stride) }
		mk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(ki) * m.kv_bufs.layer_ks_stride) }
		mk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(ki) * m.kv_bufs.layer_km_stride) }
		mv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(ki) * m.kv_bufs.layer_v_stride) }
		mv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(ki) * m.kv_bufs.layer_vs_stride) }
		mk_fp16 := unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(ki) * m.kv_bufs.layer_sk_stride) }
		rc_sp := cuda.sealkv_seal_page(mk_fp16, m.kv_bufs.page_fp16_slot, mk_nvfp4, mk_scales, mk_mean, mv_nvfp4, mv_scales, i32(1), i32(m.cfg.page_size), i32(num_kv_heads), i32(head_dim), m.kv_bufs.d_seal_ids, m.streams.compute)
		if rc_sp != 0 {
			return error('sealkv seal failed (kv layer ${ki}, phys ${phys}): rc=${rc_sp}')
		}
	}
}

fn (m &Qwen4ExpModel) run_qsa_attention_step(lw LayerRuntimeWeights, layer_label string, has_qsa bool, kv_idx int, bsz int, rows int, extra_tokens int, hidden_dim int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, eps f32, theta f32, orig_max int, sm_scale f32, unit_bias i32, is_prefill bool, desc_ptr &C.EsGraphDesc, out_buf voidptr) ! {
	if m.act.q_buf == unsafe { nil } || m.act.attn_out == unsafe { nil } || lw.q_proj == unsafe { nil } || lw.k_proj == unsafe { nil } || lw.v_proj == unsafe { nil } {
		return
	}
	q_dim := num_q_heads * head_dim
	kv_dim := num_kv_heads * head_dim
	has_sigmoid_gate := lw.q_out_dim == 2 * q_dim || m.manifest.cfg.output_gate_type == 'sigmoid'
	if has_sigmoid_gate && lw.q_out_dim == 2 * q_dim {
		rc_q := m.run_linear(m.act.normed, lw.q_lin, m.act.gate_buf, rows, hidden_dim, 2 * q_dim)
		if rc_q != 0 {
			return error('${layer_label} q_proj(gated) failed: rc=${rc_q}')
		}
		row_head_bytes := u64(head_dim) * 2
		for r := 0; r < rows; r++ {
			for h := 0; h < num_q_heads; h++ {
				dst_off := u64(r * num_q_heads + h) * row_head_bytes
				src_off := u64(r * num_q_heads + h) * 2 * row_head_bytes
				cuda.memcpy_async(unsafe { voidptr(u64(m.act.q_buf) + dst_off) }, unsafe { voidptr(u64(m.act.gate_buf) + src_off) }, row_head_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
		}
	} else {
		rc_q := m.run_linear(m.act.normed, lw.q_lin, m.act.q_buf, rows, hidden_dim, q_dim)
		if rc_q != 0 {
			return error('${layer_label} q_proj failed: rc=${rc_q}')
		}
	}
	rc_k := m.run_linear(m.act.normed, lw.k_lin, m.act.k_buf, rows, hidden_dim, kv_dim)
	if rc_k != 0 {
		return error('${layer_label} k_proj failed: rc=${rc_k}')
	}
	rc_v := m.run_linear(m.act.normed, lw.v_lin, m.act.v_buf, rows, hidden_dim, kv_dim)
	if rc_v != 0 {
		return error('${layer_label} v_proj failed: rc=${rc_v}')
	}
	if lw.q_norm_w != unsafe { nil } {
		rc_qn := cuda.rmsnorm_per_head_f16(m.act.q_buf, lw.q_norm_w, i32(rows), i32(num_q_heads), i32(head_dim), eps, unit_bias, m.streams.compute)
		if rc_qn != 0 {
			return error('${layer_label} q_norm failed: rc=${rc_qn}')
		}
	}
	if lw.k_norm_w != unsafe { nil } {
		rc_kn := cuda.rmsnorm_per_head_f16(m.act.k_buf, lw.k_norm_w, i32(rows), i32(num_kv_heads), i32(head_dim), eps, unit_bias, m.streams.compute)
		if rc_kn != 0 {
			return error('${layer_label} k_norm failed: rc=${rc_kn}')
		}
	}
	rc_rope := cuda.rope_yarn_f16(m.act.q_buf, m.act.k_buf, m.kv_bufs.d_positions, i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(rotary_dim), theta, m.yarn_fac, 1.0, 32.0, 1.0, i32(orig_max), m.streams.compute)
	if rc_rope != 0 {
		return error('${layer_label} rope_yarn_f16 failed: rc=${rc_rope}')
	}
	safe_kv_idx := if kv_idx < m.kv_bufs.kv_num_layers { kv_idx } else { 0 }
	lk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_k_stride) }
	lk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_ks_stride) }
	lk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_km_stride) }
	lv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_v_stride) }
	lv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_vs_stride) }
	// Per-layer FP16 open-tail base (Phase-1 item 1): same safe_kv_idx striding as the
	// NVFP4 planes above. Nil when SealKV is off or buffers are absent, which every
	// consumer below treats as "no tail path, NVFP4 only".
	mut l_sk := voidptr(0)
	if m.cfg.sealkv_enabled && m.kv_bufs.sealkv_fp16 != unsafe { nil } && m.kv_bufs.layer_sk_stride > 0 {
		l_sk = unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_sk_stride) }
	}
	// R-8 item-4 (score-input wiring). Two defects fixed here:
	//  (a) the indexer projection was computed into up_buf, normalized, and then
	//      DISCARDED — the stage/topk pair was fed MAIN attention q_buf/k_buf
	//      (head_dim 128) instead of the 64-wide indexer slices;
	//  (b) every QSA layer pooled into one shared qsa_k_pooled base, so layers
	//      stomped each other's pooled views. Now each layer writes its own
	//      band (safe_kv_idx * layer_qsa_stride), and when the load-time gate
	//      (qsa_indexer_ready, stamped in the kv_pool init block) says the
	//      manifest indexer geometry matches the pooled row width the top-k
	//      kernel assumes, stage/topk consume the real idx_q/idx_k slices:
	//      projected -> per-head RMSNorm -> same RoPE as main K (positions come
	//      from d_positions; the projector is position-less without it).
	//      Gate-closed layouts keep the legacy main-q/k feed, now band-isolated.
	// Attention itself still consumes the MAIN kv planes; qsa_topk_indices is
	// read by the sparse-attention path (separate sub-item, cadence-safe).
	if has_qsa && m.kv_bufs.qsa_k_pooled != unsafe { nil } && m.kv_bufs.layer_qsa_stride > 0 {
		lqsa := unsafe { voidptr(u64(m.kv_bufs.qsa_k_pooled) + u64(safe_kv_idx) * m.kv_bufs.layer_qsa_stride) }
		mut fed := false
		if m.kv_bufs.qsa_indexer_ready && lw.idx_qk_lin.w != unsafe { nil } {
			idx_h := if m.manifest.cfg.indexer_n_heads > 0 {
				m.manifest.cfg.indexer_n_heads
			} else {
				4
			}
			idx_kvh := if m.manifest.cfg.indexer_kv_heads > 0 {
				m.manifest.cfg.indexer_kv_heads
			} else {
				1
			}
			idx_hd := if m.manifest.cfg.indexer_head_dim > 0 {
				m.manifest.cfg.indexer_head_dim
			} else {
				cuda.qsa_idx_dim // gate guarantees this equals the kernel's QSA_IDX_DIM
			}
			idx_out := (idx_h + idx_kvh) * idx_hd
			rc_idx := m.run_linear(m.act.normed, lw.idx_qk_lin, m.act.up_buf, rows, hidden_dim, idx_out)
			if rc_idx != 0 {
				return error('${layer_label} idx_qk projection failed: rc=${rc_idx}')
			}
			// Per-head RMSNorm on the projected indexer Q slice (weights: idx_q_norm_w
			// confirmed present in LayerRuntimeWeights).
			if lw.idx_q_norm_w != unsafe { nil } {
				_ = cuda.rmsnorm_per_head_f16(m.act.up_buf, lw.idx_q_norm_w, i32(rows), i32(idx_h), i32(idx_hd), eps, 1, m.streams.compute)
			}
			// The indexer K slice sits right after the idx_h Q heads in up_buf.
			idx_k_slice := unsafe { voidptr(u64(m.act.up_buf) + u64(rows * idx_h * idx_hd) * 2) }
			if lw.idx_k_norm_w != unsafe { nil } {
				_ = cuda.rmsnorm_per_head_f16(idx_k_slice, lw.idx_k_norm_w, i32(rows), i32(idx_kvh), i32(idx_hd), eps, 1, m.streams.compute)
			}
			// Same YaRN RoPE as main K so dot-product locality survives compression.
			rc_irope := cuda.rope_yarn_f16(m.act.up_buf, idx_k_slice, m.kv_bufs.d_positions, i32(rows), i32(idx_h), i32(idx_kvh), i32(idx_hd), i32(idx_hd), theta, m.yarn_fac, 1.0, 32.0, 1.0, i32(orig_max), m.streams.compute)
			if rc_irope != 0 {
				return error('${layer_label} indexer rope failed: rc=${rc_irope}')
			}
			// Stage-only mode: nil NVFP4 planes skip raw staging, pooled e4m3
			// accumulate runs on the indexer slice into this layer's band.
			cuda.qsa_stage_and_pool(idx_k_slice, nil, nil, lqsa, m.kv_bufs.d_seqlens, m.kv_bufs.d_block_table, i32(bsz), i32(extra_tokens), i32(m.graph_runner.max_seq_pages), i32(m.kv_bufs.max_blocks), i32(idx_kvh), i32(idx_hd), i32(m.cfg.page_size), i32(m.kv_bufs.qsa_cr), m.streams.compute)
			cuda.qsa_topk(m.act.up_buf, lqsa, m.kv_bufs.d_seqlens, m.kv_bufs.qsa_topk_indices, i32(bsz), i32(m.kv_bufs.qsa_topk), i32(m.cfg.page_size), m.streams.compute)
			fed = true
		}
		if !fed {
			// Legacy main-q/k feed (gate-closed geometry or missing projector),
			// now isolated per layer. rc-drop policy is deliberate: the CPU stub
			// path in test-v must not regress; the pooled view stays best-effort.
			cuda.qsa_stage_and_pool(m.act.k_buf, lk_nvfp4, lk_scales, lqsa, m.kv_bufs.d_seqlens, m.kv_bufs.d_block_table, i32(bsz), i32(extra_tokens), i32(m.graph_runner.max_seq_pages), i32(m.kv_bufs.max_blocks), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), i32(m.kv_bufs.qsa_cr), m.streams.compute)
			cuda.qsa_topk(m.act.q_buf, lqsa, m.kv_bufs.d_seqlens, m.kv_bufs.qsa_topk_indices, i32(bsz), i32(m.kv_bufs.qsa_topk), i32(m.cfg.page_size), m.streams.compute)
		}
	}
	if m.kv_bufs.k_nvfp4 != unsafe { nil } {
		rc_kva := cuda.kv_append_nvfp4(m.act.k_buf, m.act.v_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, desc_ptr, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
		if rc_kva != 0 {
			return error('${layer_label} kv_append_nvfp4 failed: rc=${rc_kva}')
		}
	}
	if m.cfg.sealkv_enabled && l_sk != unsafe { nil } {
		cuda.kv_append_fp16(m.act.k_buf, m.act.v_buf, l_sk, m.kv_bufs.page_fp16_slot, desc_ptr, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
	}
	if is_prefill || rows > bsz {
		// Prefill must honor the same FP16 open-tail path as decode: the just-appended
		// tokens live in the FP16 sink until their page seals, and reading them from
		// NVFP4 instead desyncs prefill vs decode attention (Phase-1 item 1).
		// Slot table is meaningful only when this layer owns an FP16 sink plane;
		// pass nil otherwise so every page reads NVFP4 (same guard as the decode
		// branch below — passing the raw table with l_sk nil let the kernel consult
		// slots for a plane that does not exist).
		mut sk_slot_pf := m.kv_bufs.page_fp16_slot
		if l_sk == unsafe { nil } || sk_slot_pf == unsafe { nil } {
			sk_slot_pf = unsafe { nil }
		}
		rc_pa := cuda.nvfp4_paged_attn_prefill(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot_pf, desc_ptr, m.act.attn_out, i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, m.streams.compute)
		if rc_pa != 0 {
			return error('${layer_label} paged_attn_prefill failed: rc=${rc_pa}')
		}
	} else {
		// SealKV FP16 open-tail: decode reads the per-layer FP16 sink tail written by
		// kv_append_fp16 above (l_sk is nil unless the tail path is active, in which
		// case the kernel falls back to NVFP4 for every page).
		mut sk_slot := m.kv_bufs.page_fp16_slot
		if l_sk == unsafe { nil } || sk_slot == unsafe { nil } {
			sk_slot = unsafe { nil }
		}
		rc_da := cuda.nvfp4_paged_attn_decode(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, m.streams.compute)
		if rc_da != 0 {
			return error('${layer_label} paged_attn_decode failed: rc=${rc_da}')
		}
	}
	mut o_in := m.act.attn_out
	if has_sigmoid_gate && lw.q_out_dim == 2 * q_dim {
		rc_sg := cuda.attn_sigmoid_gate_f16(m.act.gate_buf, m.act.attn_out, m.act.up_buf, i32(rows), i32(num_q_heads), i32(head_dim), m.streams.compute)
		if rc_sg != 0 {
			return error('${layer_label} attn_sigmoid_gate_f16 failed: rc=${rc_sg}')
		}
		o_in = m.act.up_buf
	}
	if lw.o_proj != unsafe { nil } {
		rc_o := m.run_linear(o_in, lw.o_lin, out_buf, rows, q_dim, hidden_dim)
		if rc_o != 0 {
			return error('${layer_label} o_proj failed: rc=${rc_o}')
		}
	}
}

fn (m &Qwen4ExpModel) run_moe_exl3_block(lw LayerRuntimeWeights, layer_label string, rows int, hidden_dim int, moe_inter_dim int, shared_inter_dim int, num_experts int, top_k int, prune f32) ! {
	if m.act.normed == unsafe { nil } || m.act.moe_out == unsafe { nil } {
		return
	}
	if lw.d_gate_trellis != unsafe { nil } && lw.moe_router != unsafe { nil } && m.act.d_expert_ids != unsafe { nil } && m.act.d_expert_weights != unsafe { nil } {
		rc_tk := cuda.moe_topk_f32(m.act.normed, lw.moe_router, m.act.d_expert_ids, m.act.d_expert_weights, m.act.d_shared_gate, lw.shared_expert_gate_w, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), prune, m.streams.compute)
		if rc_tk != 0 {
			return error('${layer_label} moe_topk_f32 failed: rc=${rc_tk}')
		}
		rc_ex := cuda.moe_experts_exl3(m.act.normed, m.act.d_expert_ids, m.act.d_expert_weights, lw.d_gate_trellis, lw.d_gate_suh, lw.d_gate_svh, lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, m.act.moe_scratch, m.act.moe_out, i32(rows), i32(hidden_dim), i32(moe_inter_dim), i32(top_k), i32(lw.expert_bpw), i32(lw.expert_cb), m.streams.compute)
		if rc_ex != 0 {
			return error('${layer_label} moe_experts_exl3 failed: rc=${rc_ex}')
		}
		if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } && lw.shared_down != unsafe { nil } && m.act.shared_inter_buf != unsafe { nil } && m.act.shared_out_buf != unsafe { nil } {
			rc_sg := m.run_linear(m.act.normed, lw.sg_lin, m.act.gate_buf, rows, hidden_dim, shared_inter_dim)
			if rc_sg != 0 {
				return error('${layer_label} shared_expert.gate_proj failed: rc=${rc_sg}')
			}
			rc_su := m.run_linear(m.act.normed, lw.su_lin, m.act.up_buf, rows, hidden_dim, shared_inter_dim)
			if rc_su != 0 {
				return error('${layer_label} shared_expert.up_proj failed: rc=${rc_su}')
			}
			rc_sw := cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.shared_inter_buf, i32(rows), i32(shared_inter_dim), m.streams.compute)
			if rc_sw != 0 {
				return error('${layer_label} shared_expert swiglu_f16 failed: rc=${rc_sw}')
			}
			rc_sd := m.run_linear(m.act.shared_inter_buf, lw.sd_lin, m.act.shared_out_buf, rows, shared_inter_dim, hidden_dim)
			if rc_sd != 0 {
				return error('${layer_label} shared_expert.down_proj failed: rc=${rc_sd}')
			}
			// Multiply shared expert output by the router's per-row sigmoid gate
			// (d_shared_gate, final value from es_moe_route — do NOT re-sigmoid).
			rc_add := cuda.gate_scaled_residual_add_f16(m.act.moe_out, m.act.shared_out_buf, m.act.d_shared_gate, i32(rows), i32(hidden_dim), m.streams.compute)
			if rc_add != 0 {
				return error('${layer_label} shared_expert gate_scaled_residual_add failed: rc=${rc_add}')
			}
		}
		return
	}
	if lw.moe_experts != unsafe { nil } {
		cuda.moe_route_and_gemv(m.act.normed, m.act.router_logits, lw.moe_experts, m.act.moe_out, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), prune, m.streams.compute)
	}
	if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } {
		cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.moe_out, i32(rows), i32(hidden_dim), m.streams.compute)
	}
}

fn (mut m Qwen4ExpModel) execute_layer_pipeline(batch ForwardBatch, bsz int, rows int, hidden_dim int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, inter_dim int, num_experts int, top_k int, ple_emb []f32, desc_ptr &C.EsGraphDesc, mut trace []string) !(int, int, int, int) {
	mut gdn_n := 0
	mut qsa_n := 0
	mut moe_n := 0
	mut gr_n := 0
	mut qsa_layer_idx := 0
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 {
		m.manifest.cfg.original_max_position_embeddings
	} else if m.manifest.cfg.max_position_embeddings > 0 {
		m.manifest.cfg.max_position_embeddings
	} else {
		32768
	}
	theta := if m.manifest.cfg.rope_theta > 1.0 {
		m.manifest.cfg.rope_theta
	} else {
		f32(1000000.0)
	}
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	is_dense_arch := m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
	moe_inter_dim := if m.manifest.cfg.moe_intermediate_size > 0 {
		m.manifest.cfg.moe_intermediate_size
	} else {
		inter_dim
	}
	shared_inter_dim := if m.manifest.cfg.shared_expert_intermediate_size > 0 {
		m.manifest.cfg.shared_expert_intermediate_size
	} else {
		moe_inter_dim
	}
	gdn_k_heads := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	gdn_v_heads := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	gdn_k_dim := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	gdn_v_dim := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	gdn_is_sig := if m.manifest.cfg.output_gate_type == 'sigmoid' { i32(1) } else { i32(0) }
	gdn_total := m.manifest.cfg.gdn_layer_count() // ABI v2: layer-term modulus for state strides
	gdn_group := if gdn_k_heads > 0 && gdn_v_heads % gdn_k_heads == 0 {
		gdn_v_heads / gdn_k_heads
	} else {
		-1
	}
	for i, l in m.layers {
		lw := if i < m.layer_weights.len {
			m.layer_weights[i]
		} else {
			LayerRuntimeWeights{ idx: i, kind: l.kind }
		}
		unit_bias := if !is_dense_arch && l.kind == .qsa_full_attention { i32(1) } else { i32(0) }

		// Boot #6 intra-layer HC-chain taps (JA, PM dispatch R-0): full
		// streams_f32 producer chain per layer, selectable via
		// ES_DEBUG_TAP_STAGES=`L19:hc.*,L20:hc.*`. Chain order per iteration:
		// streams_pre_ple -> [ple inject] -> streams_in -> gr_mix(attn) ->
		// normed_attn -> attn (attn_out/gdn_out taps exist) -> gr_apply(attn) ->
		// streams_after_attn -> gr_mix(mlp) -> normed_mlp -> moe (moe_out tap
		// exists) -> gr_apply(mlp) -> streams_after_mlp -> collapse (boundary
		// tap exists). The first NaN-bearing stage localizes the kernel.
		if !batch.dry_run && m.tap_dir.len > 0 && l.has_hc_mix && !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
			m.tap_stage('L${l.idx}:hc.streams_pre_ple', m.hc_slots.streams_f32, rows, hc_mult * hidden_dim, true)!
		}
		if l.has_ple {
			if batch.dry_run {
				trace << 'L${l.idx}:ple_inject(rows=${rows},ngram=${m.manifest.cfg.ngram_size})'
			} else {
				m.execute_ple_injection(batch.slot_ids, rows, hidden_dim, hc_mult, ple_emb)!
				if m.tap_dir.len > 0 && l.has_hc_mix && !is_dense_arch && lw.attn_hc_norm_w != unsafe { nil } && m.hc_slots.streams_f32 != unsafe { nil } && m.act.residual != unsafe { nil } {
					rc_tp := cuda.hc_collapse_f16(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, eps, m.act.residual, i32(rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					if rc_tp != 0 {
						return error('layer ${l.idx} tap ple collapse failed: rc=${rc_tp}')
					}
					m.tap_stage('L${l.idx}:ple_injected', m.act.residual, rows, hidden_dim, false)!
				}
			}
		}

		if !batch.dry_run && m.tap_dir.len > 0 && l.has_hc_mix && !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
			m.tap_stage('L${l.idx}:hc.streams_in', m.hc_slots.streams_f32, rows, hc_mult * hidden_dim, true)!
		}
		if l.has_hc_mix && !is_dense_arch {
			if batch.dry_run {
				trace << 'L${l.idx}:gr_mix_f32(attn,hc_mult=${hc_mult},lowrank=${hc_lowrank})'
			} else if m.hc_slots.streams_f32 != unsafe { nil } && lw.attn_hc_norm_w != unsafe { nil } && lw.attn_hc_down_w != unsafe { nil } && lw.attn_hc_up_w != unsafe { nil } && lw.attn_hc_inject_w != unsafe { nil } {
				rc_gm := cuda.gr_mix_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_gm != 0 {
					return error('layer ${l.idx} attn gr_mix_f32 failed: rc=${rc_gm}')
				}
				m.tap_stage('L${l.idx}:hc.normed_attn', m.act.normed, rows, hidden_dim, false)!
			}
		} else {
			if batch.dry_run {
				trace << 'L${l.idx}:es_rmsnorm_f16(rows=${rows},dim=${hidden_dim},unit_offset=${unit_bias})'
			} else if m.act.hidden != unsafe { nil } && m.act.normed != unsafe { nil } && lw.in_norm_w != unsafe { nil } {
				rc := cuda.rmsnorm_f16(m.act.hidden, lw.in_norm_w, unsafe { nil }, m.act.normed, i32(rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
				if rc != 0 {
					return error('layer ${l.idx} rmsnorm failed: rc=${rc}')
				}
			}
		}

		if !batch.dry_run {
			m.tap_stage('L${l.idx}:in_norm', m.act.normed, rows, hidden_dim, false)!
		}
		if l.kind == .gated_delta_net {
			gdn_n++
			staged_mode := if batch.staged_gdn && m.cfg.gdn_staged { i32(1) } else { i32(0) }
			if batch.dry_run {
				trace << 'L${l.idx}:es_gdn_step_v2(bsz=${bsz},staged=${staged_mode})+gdn_gated_rmsnorm_f16'
			} else if lw.gdn_qkvz != unsafe { nil } && lw.gdn_conv_w != unsafe { nil } && m.act.attn_out != unsafe { nil } {
				qkv_dim := 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
				z_dim := gdn_v_heads * gdn_v_dim
				rc_gdn_proj := m.run_linear(m.act.normed, lw.gdn_lin, m.act.q_buf, rows, hidden_dim, qkv_dim)
				if rc_gdn_proj != 0 {
					return error('layer ${l.idx} gdn_qkv_proj failed: rc=${rc_gdn_proj}')
				}
				if lw.gdn_z_lin.w != unsafe { nil } {
					rc_z := m.run_linear(m.act.normed, lw.gdn_z_lin, m.act.gate_buf, rows, hidden_dim, z_dim)
					if rc_z != 0 {
						return error('layer ${l.idx} gdn_z_proj failed: rc=${rc_z}')
					}
				}
				cuda.memset_async(m.act.attn_out, 0, u64(rows) * u64(z_dim) * 2, m.streams.compute)
				// ABI v2: decay/beta gates are PROJECTED activations, computed here
				// (hidden_dim -> num_v_heads per row) and passed as f16 scratch rows;
				// the kernel consumes them directly instead of fabricating scalars from
				// the z-gate mean (defect 1.2a).
				if m.gdn_bufs.a_log_f32 == unsafe { nil } || m.gdn_bufs.dt_bias_f32 == unsafe { nil } {
					return error('layer ${l.idx}: gdn f32 param bands absent (ABI v2 requires widened A_log/dt_bias)')
				}
				rc_a := m.run_linear(m.act.normed, lw.gdn_a_lin, m.act.gdn_a_buf, rows, hidden_dim, gdn_v_heads)
				if rc_a != 0 {
					return error('layer ${l.idx} gdn_a_proj failed: rc=${rc_a}')
				}
				rc_b := m.run_linear(m.act.normed, lw.gdn_b_lin, m.act.gdn_b_buf, rows, hidden_dim, gdn_v_heads)
				if rc_b != 0 {
					return error('layer ${l.idx} gdn_b_proj failed: rc=${rc_b}')
				}
				// Boot #4 G-T1 input-side seam (LA preferred path): tap the exact
				// tensors fed to the v2 step kernel so gold reconstructs gdn_out
				// host-side from boot #4's own bins (selector L*:*, eager-only).
				m.tap_stage('L${l.idx}:gdn_qkv', m.act.q_buf, rows, qkv_dim, false)!
				m.tap_stage('L${l.idx}:gdn_a', m.act.gdn_a_buf, rows, gdn_v_heads, false)!
				m.tap_stage('L${l.idx}:gdn_b', m.act.gdn_b_buf, rows, gdn_v_heads, false)!
				if lw.gdn_z_lin.w != unsafe { nil } {
					m.tap_stage('L${l.idx}:gdn_z', m.act.gate_buf, rows, z_dim, false)!
				}
				// conv1d weights are load-time constants (qkv_dim x GDN_K=4, f16,
				// row-major per kernel indexing) — one receipt per selected layer.
				m.tap_stage('L${l.idx}:gdn_conv_w', lw.gdn_conv_w, qkv_dim, 4, false)!
				if lw.gdn_conv_b != unsafe { nil } {
					m.tap_stage('L${l.idx}:gdn_conv_b', lw.gdn_conv_b, qkv_dim, 1, false)!
				}
				rc := cuda.gdn_step_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(batch.extra_tokens), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_n - 1), staged_mode, m.streams.compute)
				if rc != 0 {
					return error('layer ${l.idx} gdn_step_v2 failed: rc=${rc}')
				}
				if !batch.dry_run {
					// Raw v2 kernel output (pre z-gate/norm/out_proj): isolates
					// kernel numerics from the consumer chain in the frontier scan.
					m.tap_stage('L${l.idx}:gdn_raw', m.act.attn_out, rows, z_dim, false)!
				}
				mut o_in := m.act.attn_out
				if lw.gdn_norm_w != unsafe { nil } && lw.gdn_z_lin.w != unsafe { nil } {
					rc_gn := cuda.gdn_gated_rmsnorm_f16(m.act.attn_out, lw.gdn_norm_w, m.act.gate_buf, m.act.up_buf, i32(rows), i32(gdn_v_heads), i32(gdn_v_dim), eps, 0, gdn_is_sig, m.streams.compute)
					if rc_gn != 0 {
						return error('layer ${l.idx} gdn_gated_rmsnorm_f16 failed: rc=${rc_gn}')
					}
					o_in = m.act.up_buf
				}
				if lw.gdn_out_lin.w != unsafe { nil } {
					rc_go := m.run_linear(o_in, lw.gdn_out_lin, m.act.normed, rows, z_dim, hidden_dim)
					if rc_go != 0 {
						return error('layer ${l.idx} gdn out_proj failed: rc=${rc_go}')
					}
				}
			}
		} else {
			qsa_n++
			if batch.dry_run {
				trace << 'L${l.idx}:es_rope_yarn_f16(rotary=${rotary_dim},yarn=${m.yarn_fac})+es_qsa_stage_and_pool+es_qsa_topk+es_nvfp4_paged_attn'
			} else {
				m.run_qsa_attention_step(lw, 'layer ${l.idx}', l.has_qsa, qsa_layer_idx, bsz, rows, batch.extra_tokens, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, eps, theta, orig_max, sm_scale, unit_bias, batch.is_prefill, desc_ptr, m.act.normed)!
			}
			qsa_layer_idx++
		}

		if !batch.dry_run {
			if l.kind == .gated_delta_net {
				m.tap_stage('L${l.idx}:gdn_out', m.act.normed, rows, hidden_dim, false)!
			} else {
				m.tap_stage('L${l.idx}:attn_out', m.act.normed, rows, hidden_dim, false)!
			}
		}
		if l.has_hc_mix && !is_dense_arch {
			gr_n++
			if batch.dry_run {
				trace << 'L${l.idx}:gr_apply_f32(attn)'
			} else if m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil } && lw.attn_hc_norm_w != unsafe { nil } {
				rc_ga := cuda.gr_apply_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, i32(rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_ga != 0 {
					return error('layer ${l.idx} attn gr_apply_f32 failed: rc=${rc_ga}')
				}
				m.tap_stage('L${l.idx}:hc.streams_after_attn', m.hc_slots.streams_f32, rows, hc_mult * hidden_dim, true)!
			}
			if batch.dry_run {
				trace << 'L${l.idx}:gr_mix_f32(mlp,hc_mult=${hc_mult},lowrank=${hc_lowrank})'
			} else if m.hc_slots.streams_f32 != unsafe { nil } && lw.mlp_hc_norm_w != unsafe { nil } && lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil } {
				rc_gm := cuda.gr_mix_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_gm != 0 {
					return error('layer ${l.idx} mlp gr_mix_f32 failed: rc=${rc_gm}')
				}
				m.tap_stage('L${l.idx}:hc.normed_mlp', m.act.normed, rows, hidden_dim, false)!
			}
		} else if is_dense_arch && lw.o_proj != unsafe { nil } {
			if !batch.dry_run {
				rc_ra := cuda.residual_add_f16(m.act.hidden, m.act.normed, i32(rows * hidden_dim), m.streams.compute)
				if rc_ra != 0 {
					return error('layer ${l.idx} attn residual_add failed: rc=${rc_ra}')
				}
			}
		}

		if l.has_moe {
			moe_n++
			prune := if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }
			if batch.dry_run {
				trace << 'L${l.idx}:moe_topk_f32+moe_experts_exl3(experts=${num_experts},topk=${top_k},prune=${prune})+shared_expert'
			} else {
				if is_dense_arch && lw.post_norm_w != unsafe { nil } {
					cuda.rmsnorm_f16(m.act.hidden, lw.post_norm_w, unsafe { nil }, m.act.normed, i32(rows), i32(hidden_dim), eps, 0, 0, m.streams.compute)
				}
				m.run_moe_exl3_block(lw, 'layer ${l.idx}', rows, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune)!
				if !batch.dry_run {
					m.tap_stage('L${l.idx}:moe_out', m.act.moe_out, rows, hidden_dim, false)!
				}
			}
			if l.has_hc_mix && !is_dense_arch {
				if batch.dry_run {
					trace << 'L${l.idx}:gr_apply_f32(mlp)'
				} else if m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_b_f32 != unsafe { nil } && lw.mlp_hc_norm_w != unsafe { nil } {
					rc_ga := cuda.gr_apply_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, i32(rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
					if rc_ga != 0 {
						return error('layer ${l.idx} mlp gr_apply_f32 failed: rc=${rc_ga}')
					}
					m.tap_stage('L${l.idx}:hc.streams_after_mlp', m.hc_slots.streams_f32, rows, hc_mult * hidden_dim, true)!
				}
			}
		} else if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } && lw.shared_down != unsafe { nil } {
			if batch.dry_run {
				trace << 'L${l.idx}:es_rmsnorm_f16+mlp_swiglu(inter=${inter_dim})'
			} else if m.act.normed != unsafe { nil } && m.act.gate_buf != unsafe { nil } && m.act.up_buf != unsafe { nil } && m.act.moe_out != unsafe { nil } {
				if lw.post_norm_w != unsafe { nil } {
					rc_pn := cuda.rmsnorm_f16(m.act.hidden, lw.post_norm_w, unsafe { nil }, m.act.normed, i32(rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
					if rc_pn != 0 {
						return error('layer ${l.idx} post_norm failed: rc=${rc_pn}')
					}
				}
				rc_sg := m.run_linear(m.act.normed, lw.sg_lin, m.act.gate_buf, rows, hidden_dim, inter_dim)
				if rc_sg != 0 {
					return error('layer ${l.idx} gate_proj failed: rc=${rc_sg}')
				}
				rc_su := m.run_linear(m.act.normed, lw.su_lin, m.act.up_buf, rows, hidden_dim, inter_dim)
				if rc_su != 0 {
					return error('layer ${l.idx} up_proj failed: rc=${rc_su}')
				}
				rc_sw := cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.moe_out, i32(rows), i32(inter_dim), m.streams.compute)
				if rc_sw != 0 {
					return error('layer ${l.idx} swiglu_f16 failed: rc=${rc_sw}')
				}
				rc_sd := m.run_linear(m.act.moe_out, lw.sd_lin, m.act.normed, rows, inter_dim, hidden_dim)
				if rc_sd != 0 {
					return error('layer ${l.idx} down_proj failed: rc=${rc_sd}')
				}
				rc_rm := cuda.residual_add_f16(m.act.hidden, m.act.normed, i32(rows * hidden_dim), m.streams.compute)
				if rc_rm != 0 {
					return error('layer ${l.idx} mlp residual_add failed: rc=${rc_rm}')
				}
			}
		}
		if !batch.dry_run && m.tap_dir.len > 0 {
			if l.has_hc_mix && !is_dense_arch && lw.attn_hc_norm_w != unsafe { nil } && m.act.residual != unsafe { nil } {
				rc_tb := cuda.hc_collapse_f16(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, eps, m.act.residual, i32(rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_tb != 0 {
					return error('layer ${l.idx} tap boundary collapse failed: rc=${rc_tb}')
				}
				m.tap_stage('L${l.idx}:boundary_hidden', m.act.residual, rows, hidden_dim, false)!
			} else {
				m.tap_stage('L${l.idx}:boundary_hidden', m.act.hidden, rows, hidden_dim, false)!
			}
		}
	}
	return gdn_n, qsa_n, moe_n, gr_n
}

pub fn (mut m Qwen4ExpModel) forward_step(batch ForwardBatch) !ForwardResult {
	m.ensure_taps()
	if m.tap_dir.len > 0 {
		m.tap_step++
	}
	if batch.token_ids.len == 0 {
		return error('forward_step requires at least 1 token')
	}
	bsz := if batch.seq_lens.len > 0 { batch.seq_lens.len } else { 1 }
	rows := batch.token_ids.len
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	num_q_heads := if m.manifest.cfg.num_attention_heads > 0 {
		m.manifest.cfg.num_attention_heads
	} else {
		16
	}
	num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		4
	}
	head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	inter_dim := if m.manifest.cfg.intermediate_size > 0 {
		m.manifest.cfg.intermediate_size
	} else {
		hidden_dim * 3
	}
	num_experts := if m.manifest.cfg.num_experts > 0 { m.manifest.cfg.num_experts } else { 128 }
	top_k := if m.manifest.cfg.num_experts_per_tok > 0 {
		m.manifest.cfg.num_experts_per_tok
	} else {
		8
	}
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
	passes := if batch.loop_passes > 0 { batch.loop_passes } else { m.loop_state.configured_passes }
	is_dense_arch := m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }

	mut trace := []string{}
	mut ple_emb := []f32{}
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			ple_dim := ple.num_heads * ple.head_dim
			ple_emb = []f32{len: rows * ple_dim}
			mm_tok := i64(m.manifest.cfg.image_token_id)
			// R-8 item-5: per-sequence ngram context. Rows divide uniformly
			// across batch.slot_ids sequences (empty vector = legacy single
			// slot-0 batch: identical op-order, zero drift).
			nseg := if batch.slot_ids.len > 0 && rows % batch.slot_ids.len == 0 {
				batch.slot_ids.len
			} else {
				1
			}
			rps := rows / nseg
			for si := 0; si < nseg; si++ {
				slot := if batch.slot_ids.len > 0 {
					batch.slot_ids[si]
				} else {
					0
				}
				mut hist := []i64{len: ctx + rps}
				prev := m.ple_state.slot_id_hist[slot] or { []i64{len: ctx, init: ple.eos_token_id} }
				for c := 0; c < ctx; c++ {
					hist[c] = if c < prev.len { prev[c] } else { ple.eos_token_id }
				}
				base := si * rps
				for k := 0; k < rps; k++ {
					tok := batch.token_ids[base + k]
					hist[ctx + k] = if tok >= 10_000_000 { mm_tok } else { i64(tok) }
				}
				row_ids := ple.compute_ngram_row_ids(hist)
				if ple.file_open {
					for t := 0; t < rps; t++ {
						for h := 0; h < ple.num_heads; h++ {
							gid := row_ids[t * ple.num_heads + h]
							packed := ple.fetch_shard_row(gid) or { []u8{} }
							if packed.len >= ple.row_bytes {
								decoded := ple.dequant_trellis_row_f32(packed, h)
								dst_base := (base + t) * ple_dim + h * ple.head_dim
								for d := 0; d < ple.head_dim; d++ {
									ple_emb[dst_base + d] = decoded[d]
								}
							}
						}
					}
				}
				if ctx > 0 {
					mut next_prev := []i64{len: ctx}
					for c := 0; c < ctx; c++ {
						next_prev[c] = hist[rps + c]
					}
					m.ple_state.slot_id_hist[slot] = next_prev
				}
			}
		} else {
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
	}

	bucket := if !batch.is_prefill { m.graph_runner.select_bucket(rows) } else { 0 }
	gkey := cuda.GraphBucketKey{
		bucket_rows:   if bucket > 0 { bucket } else { rows }
		max_seq_pages: m.graph_runner.max_seq_pages
		rows:          if batch.dev_extents && rows > 1 { rows } else { 0 }
	}
	mut entry := m.graph_runner.get_or_alloc(gkey)!
	mut seq_host := if batch.seq_lens.len > 0 {
		batch.seq_lens.clone()
	} else {
		[]i32{len: bsz, init: i32(rows)}
	}
	mut bt_host := if batch.block_table.len > 0 {
		batch.block_table.clone()
	} else {
		[]i32{len: bsz, init: i32(index)}
	}
	mut slot_host := if batch.slot_ids.len > 0 {
		batch.slot_ids.clone()
	} else {
		[]i32{len: bsz, init: i32(0)}
	}
	if !batch.dry_run && cuda.is_cuda_enabled() {
		mut pos_host := if batch.positions.len > 0 {
			batch.positions.clone()
		} else {
			[]i32{len: rows, init: i32(index)}
		}
		mut tok_host := []i32{len: rows, init: i32(batch.token_ids[index])}
		entry.desc.active_rows = i32(bsz)
		entry.desc.extra_tokens = i32(batch.extra_tokens)
		if m.act.d_token_ids != unsafe { nil } {
			cuda.memcpy_async(voidptr(m.act.d_token_ids), tok_host.data, u64(rows) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			if m.act.embed_w != unsafe { nil } && m.act.hidden != unsafe { nil } {
				rc_emb := cuda.embed_lookup_f16(m.act.d_token_ids, m.act.embed_w, m.act.hidden, i32(rows), i32(hidden_dim), i32(vocab_size), m.streams.compute)
				if rc_emb != 0 {
					return error('embed_lookup_f16 failed: rc=${rc_emb}')
				}
				if !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
					rc_ex := cuda.hc_expand_f32(m.act.hidden, m.hc_slots.streams_f32, i32(rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
					if rc_ex != 0 {
						return error('hc_expand_f32 failed: rc=${rc_ex}')
					}
				}
			}
		}
		if entry.desc.d_cache_seqlens != unsafe { nil } && seq_host.len > 0 {
			cuda.memcpy_async(voidptr(entry.desc.d_cache_seqlens), seq_host.data, u64(seq_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if entry.desc.d_block_table != unsafe { nil } && bt_host.len > 0 {
			max_bt := int(entry.desc.bucket_rows) * int(entry.desc.max_seq_pages)
			bt_copy := if bt_host.len < max_bt { bt_host.len } else { max_bt }
			if bt_copy > 0 {
				cuda.memcpy_async(voidptr(entry.desc.d_block_table), bt_host.data, u64(bt_copy) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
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
		// SealKV open-tail slot ring (P0 part 2). Sole writer of the global
		// page_fp16_slot table; assigns exactly the decode-ring layout both readers
		// expect: plane = slot*2 + {0=k,1=v} at stride page_size*num_kv_heads*head_dim
		// (es_kv_ops.cu:60-61 append == es_nvfp4_sealkv.cu:190,200-201 decode).
		// Decode-scoped only: prefill never assigns (architect's asymmetry ruling),
		// leaving slot=-1 -> per-token NVFP4 fallback. Steady-state decodes assign
		// nothing; copies fire only on page-boundary / context transitions.
		if m.cfg.sealkv_enabled && m.kv_bufs.page_fp16_slot != unsafe { nil } && m.kv_bufs.fp16_ring.len >= 2
			&& m.cfg.page_size > 0 && m.cfg.page_size <= 256 {
			m.kv_bufs.mirror_pending = false
			mut frontier_ok := !batch.is_prefill && bsz == 1 && rows == bsz && batch.block_table.len > 0
			mut p_last := 0
			mut phys_last := -1
			if frontier_ok {
				// Descending scan must be a C-style loop: V's `a .. b` range ascends
				// and is end-exclusive, so `len - 1 .. 0` ran ZERO times — phys_last
				// stayed -1, frontier_ok collapsed every step, and the open-tail ring
				// was torn down each decode (P0 dead loop, review Package 1).
				for q := batch.block_table.len - 1; q >= 0; q -= 1 {
					if batch.block_table[q] >= 0 {
						p_last = q
						phys_last = batch.block_table[q]
						break
					}
				}
				frontier_ok = phys_last >= 0
			}
			mut stage := m.kv_bufs.fp16_slab_pos
			if !frontier_ok {
				// Transition out of single-sequence decode (prefill, restart,
				// batched/verify step): drop all claimed slots so no plane survives
				// into a step whose layout we do not track.
				for i in 0 .. m.kv_bufs.fp16_ring.len {
					if m.kv_bufs.fp16_ring[i] >= 0 {
						m.write_fp16_slot(m.kv_bufs.fp16_ring[i], -1, stage)
						stage += 1
						m.kv_bufs.fp16_ring[i] = -1
					}
				}
			} else {
				// bsz==1 => row 0; ring index = row*2 + (page parity).
				tail_slot := p_last & 1
				if m.kv_bufs.fp16_ring[tail_slot] != phys_last {
					m.write_fp16_slot(phys_last, tail_slot, stage)
					stage += 1
					m.kv_bufs.fp16_ring[tail_slot] = phys_last
					// Finding A: tokens already resident in this page (prefill-era or
					// boundary-crossing) never mirrored into the plane; arm a one-shot
					// full-page mirror consumed at the top of every pass below.
					m.kv_bufs.mirror_pending = true
					m.kv_bufs.mirror_page = p_last
					m.kv_bufs.mirror_phys = phys_last
					m.kv_bufs.mirror_slot = tail_slot
				}
				// Other-parity plane is kept only for the immediately previous page
				// (legit rewind-revival; phys equality also covers prefix-sharing).
				// Anything else is stale (possibly newer-parity page's data or a
				// recycled phys) -> clear so readers fall back to NVFP4.
				other_slot := (p_last + 1) & 1
				phys_prev := if p_last >= 1 { batch.block_table[p_last - 1] } else { -1 }
				if m.kv_bufs.fp16_ring[other_slot] >= 0 && m.kv_bufs.fp16_ring[other_slot] != phys_prev {
					// Rotate-out: this plane's page is no longer the frontier nor its
					// immediate predecessor, so it is fully resident. Seal it into the
					// NVFP4 planes (populating k_mean_fp16) BEFORE dropping the slot,
					// while page_fp16_slot[phys] still locates the plane — readers then
					// fall back to an honest page-mean quantization instead of the
					// zero-mean per-token append (review Package 1, seal wiring).
					m.seal_fp16_page(m.kv_bufs.fp16_ring[other_slot], num_kv_heads, head_dim)!
					m.write_fp16_slot(m.kv_bufs.fp16_ring[other_slot], -1, stage)
					stage += 1
					m.kv_bufs.fp16_ring[other_slot] = -1
				}
			}
			m.kv_bufs.fp16_slab_pos = stage % 1024
		}
	} else if batch.dry_run {
		trace << 'embed:es_embed_lookup_f16(rows=${rows},dim=${hidden_dim},vocab=${vocab_size})'
		if !is_dense_arch {
			trace << 'hc_expand:hc_expand_f32(rows=${rows},dim=${hidden_dim},hc_mult=${hc_mult})'
		}
	}

	mut total_gdn := 0
	mut total_qsa := 0
	mut total_moe := 0
	mut total_gr := 0
	mut replayed := false
	can_graph := !batch.dry_run && batch.use_cuda_graph && !batch.is_prefill && bucket > 0 && !m.ple_state.loaded && ((rows == bsz && rows == 1) || (batch.dev_extents && bsz == 1 && rows > 1 && rows <= bucket))

	for pass_i := 0; pass_i < passes; pass_i++ {
		m.loop_state.current_pass = pass_i
		// Finding A fix: on the frontier-assignment step mirror the whole page from
		// the per-layer NVFP4 planes into its freshly claimed FP16 slot before this
		// step's attention runs — eager, capture, or replay alike. Stream order puts
		// the exact-FP16 appends (and replayed graph) after this kernel.
		if !batch.is_prefill && !batch.dry_run && m.cfg.sealkv_enabled && m.kv_bufs.mirror_pending
			&& m.kv_bufs.sealkv_fp16 != unsafe { nil } && m.kv_bufs.layer_sk_stride > 0 && m.kv_bufs.mirror_phys >= 0 {
			for ki := 0; ki < m.qsa_layers.len; ki++ {
				mk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(ki) * m.kv_bufs.layer_k_stride) }
				mk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(ki) * m.kv_bufs.layer_ks_stride) }
				mk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(ki) * m.kv_bufs.layer_km_stride) }
				mv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(ki) * m.kv_bufs.layer_v_stride) }
				mv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(ki) * m.kv_bufs.layer_vs_stride) }
				mk_fp16 := unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(ki) * m.kv_bufs.layer_sk_stride) }
				rc_mp := cuda.nvfp4_mirror_page(mk_nvfp4, mk_scales, mk_mean, mv_nvfp4, mv_scales, mk_fp16, &entry.desc, i32(m.kv_bufs.mirror_page), i32(m.kv_bufs.mirror_phys), i32(m.kv_bufs.mirror_slot), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
				if rc_mp != 0 {
					return error('sealkv frontier mirror failed (kv layer ${ki}): rc=${rc_mp}')
				}
			}
		}
		has_lora := pass_i < m.loop_state.overlays.len && m.loop_state.overlays[pass_i].active
		if batch.dry_run {
			trace << 'pass=${pass_i}(lora=${has_lora})'
		}
		if can_graph {
			if entry.captured {
				replayed = m.graph_runner.update_and_launch(gkey, bsz, batch.extra_tokens, seq_host, bt_host, slot_host, &m.streams)!
				if replayed {
					total_gdn += m.gdn_layers.len
					total_qsa += m.qsa_layers.len
					total_moe += m.layers.len
					total_gr += m.layers.len
					continue
				}
			} else {
				m.graph_runner.begin_capture(gkey, m.streams.compute)!
				g, q, mo, gr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, inter_dim, num_experts, top_k, ple_emb, &entry.desc, mut trace)!
				m.graph_runner.end_capture_and_instantiate(gkey, m.streams.compute)!
				replayed = m.graph_runner.update_and_launch(gkey, bsz, batch.extra_tokens, seq_host, bt_host, slot_host, &m.streams)!
				total_gdn += g
				total_qsa += q
				total_moe += mo
				total_gr += gr
				continue
			}
		}
		g, q, mo, gr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, inter_dim, num_experts, top_k, ple_emb, &entry.desc, mut trace)!
		total_gdn += g
		total_qsa += q
		total_moe += mo
		total_gr += gr
	}

	req_sample := if batch.sample_last_n > 0 {
		batch.sample_last_n
	} else if batch.is_prefill {
		bsz
	} else {
		rows
	}
	max_logit_rows := if vocab_size > 0 { (32 * 1024 * 1024) / (vocab_size * 4) } else { 1 }
	mut sample_rows := if req_sample < rows { req_sample } else { rows }
	if max_logit_rows > 0 && sample_rows > max_logit_rows {
		sample_rows = max_logit_rows
	}
	if sample_rows < 1 {
		sample_rows = 1
	}
	sample_start := rows - sample_rows
	m.hc_slots.last_offset = rows - bsz

	mut out_toks := []i32{len: sample_rows, init: i32(0)}
	mut out_lps := []f32{len: sample_rows, init: f32(0.0)}
	if batch.dry_run {
		if !is_dense_arch {
			trace << 'final:hc_collapse_f16+lm_head+cast_f16_to_f32+es_sample_top_k_p(rows=${sample_rows},vocab=${vocab_size},top_k=${batch.top_k},top_p=${batch.top_p})'
		} else {
			trace << 'final:es_rmsnorm_f16+lm_head+cast_f16_to_f32+es_sample_top_k_p(rows=${sample_rows},vocab=${vocab_size},top_k=${batch.top_k},top_p=${batch.top_p})'
		}
	} else if m.act.logits != unsafe { nil } && m.act.d_out_tokens != unsafe { nil } {
		final_eps := if m.manifest.cfg.rms_norm_eps > 0 {
			m.manifest.cfg.rms_norm_eps
		} else {
			f32(1e-6)
		}
		last_hidden := unsafe { voidptr(u64(m.act.hidden) + u64(sample_start) * u64(hidden_dim) * 2) }
		mut head_in := voidptr(last_hidden)
		// Boot-#5 bisect: trunk-end hidden feeding the final norm (QA required
		// trunk-end/lm_head-input taps; binary dumps, bsz-tier rows × 2048 f16).
		m.tap_stage('final:hidden_pre', last_hidden, sample_rows, hidden_dim, false)!
		if !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } && m.act.final_hc_norm_w != unsafe { nil } {
			streams_tail := unsafe { &f32(u64(m.hc_slots.streams_f32) + u64(sample_start) * u64(hc_mult) * u64(hidden_dim) * 4) }
			rc_col := cuda.hc_collapse_f16(streams_tail, m.act.final_hc_norm_w, m.act.final_hc_down_w, m.act.final_hc_up_w, final_eps, m.act.normed, i32(sample_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
			if rc_col != 0 {
				return error('final hc_collapse_f16 failed: rc=${rc_col}')
			}
			head_in = m.act.normed
			// Save last collapsed hidden state at m.act.hidden[0..bsz*hidden] for fallback taps
			last_normed := unsafe { voidptr(u64(m.act.normed) + u64(sample_rows - bsz) * u64(hidden_dim) * 2) }
			cuda.memcpy_async(m.act.hidden, last_normed, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		} else if m.act.final_norm_w != unsafe { nil } {
			rc_fn := cuda.rmsnorm_f16(last_hidden, m.act.final_norm_w, unsafe { nil }, m.act.normed, i32(sample_rows), i32(hidden_dim), final_eps, 0, 0, m.streams.compute)
			if rc_fn != 0 {
				return error('final rmsnorm failed: rc=${rc_fn}')
			}
			head_in = m.act.normed
		}
		// Boot-#5 bisect: tensor actually fed to lm_head (final-norm/collapse out).
		m.tap_stage('final:head_in', head_in, sample_rows, hidden_dim, false)!
		if m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } {
			lm_lin := LinearTensor{
				w:         m.act.lm_head_w
				sc:        m.act.lm_head_sc
				suh:       m.act.lm_head_suh
				svh:       m.act.lm_head_svh
				is_exl3:   m.act.lm_head_exl3
				bpw:       m.act.lm_head_bpw
				cb:        m.act.lm_head_cb
				global_sc: m.act.lm_head_gsc
			}
			rc_lm := m.run_linear(head_in, lm_lin, m.act.logits_f16, sample_rows, hidden_dim, vocab_size)
			if rc_lm != 0 {
				return error('lm_head linear failed: rc=${rc_lm}')
			}
			rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(sample_rows * vocab_size), m.streams.compute)
			if rc_cast != 0 {
				return error('cast_f16_to_f32 failed: rc=${rc_cast}')
			}
			// Boot-#5: full lm_head output row in f16 (pre-cast) — lets payload
			// forensics compare f16 NaN pattern vs the f32 `0x7FFFFFFF` seen in
			// [logits]/taps (cast-canonicalization question, JA/QA).
			m.tap_stage('final:logits_f16', m.act.logits_f16, sample_rows, vocab_size, false)!
			// Era-3 probe (JA seq 2986): one-shot finiteness/argmax receipt of the
			// real lm_head logits before sampling — separates garbage-from-upstream
			// from a dead lm_head read on the all-`!` face.
			m.probe_logits(m.act.logits, i32(vocab_size))
		}
		rc_samp := cuda.sample_top_k_p(m.act.logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, i32(sample_rows), i32(vocab_size), 0, batch.temperature, i32(batch.top_k), batch.top_p, batch.rep_penalty, batch.freq_penalty, batch.pres_penalty, batch.rng_seed, m.streams.compute)
		if rc_samp != 0 {
			return error('sample_top_k_p failed: rc=${rc_samp}')
		}
		m.streams.dma_d2h_sync(out_toks.data, m.act.d_out_tokens, u64(sample_rows) * 4)
		if m.act.d_out_logprob != unsafe { nil } {
			m.streams.dma_d2h_sync(out_lps.data, m.act.d_out_logprob, u64(sample_rows) * 4)
		}
	}

	mut ple_hits := u64(0)
	mut ple_reads := u64(0)
	if ple := m.ple {
		ple_hits = ple.hot_hits
		ple_reads = ple.disk_reads
	}

	return ForwardResult{
		next_tokens:     out_toks
		logprobs:        out_lps
		layers_executed: m.layers.len * passes
		gdn_steps:       total_gdn
		qsa_steps:       total_qsa
		moe_steps:       total_moe
		gr_mix_steps:    total_gr
		loop_passes_run: passes
		graph_bucket:    bucket
		graph_replayed:  replayed
		ple_hits:        ple_hits
		ple_reads:       ple_reads
		trace_ops:       trace
	}
}

pub fn (mut m Qwen4ExpModel) forward_mtp_draft(hidden_ptr voidptr, prev_tokens []u32, num_drafts int, dry_run bool) !MtpDraftResult {
	if num_drafts <= 0 {
		return MtpDraftResult{}
	}
	bsz := if prev_tokens.len > 0 { prev_tokens.len } else { 1 }
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	num_q_heads := if m.manifest.cfg.num_attention_heads > 0 {
		m.manifest.cfg.num_attention_heads
	} else {
		16
	}
	num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		4
	}
	head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	moe_inter_dim := if m.manifest.cfg.moe_intermediate_size > 0 {
		m.manifest.cfg.moe_intermediate_size
	} else {
		640
	}
	shared_inter_dim := if m.manifest.cfg.shared_expert_intermediate_size > 0 {
		m.manifest.cfg.shared_expert_intermediate_size
	} else {
		moe_inter_dim
	}
	num_experts := if m.manifest.cfg.num_experts > 0 { m.manifest.cfg.num_experts } else { 512 }
	top_k := if m.manifest.cfg.num_experts_per_tok > 0 {
		m.manifest.cfg.num_experts_per_tok
	} else {
		10
	}
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 248320 }
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 {
		m.manifest.cfg.original_max_position_embeddings
	} else if m.manifest.cfg.max_position_embeddings > 0 {
		m.manifest.cfg.max_position_embeddings
	} else {
		32768
	}
	theta := if m.manifest.cfg.rope_theta > 1.0 {
		m.manifest.cfg.rope_theta
	} else {
		f32(10000000.0)
	}
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
	prune := if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }

	mut drafts := []i32{len: num_drafts * bsz}
	mut trace := []string{cap: num_drafts}
	mut cur_hidden := voidptr(unsafe { hidden_ptr })
	mut cur_toks := []i32{len: bsz}
	for b := 0; b < bsz; b++ {
		cur_toks[b] = if b < prev_tokens.len { i32(prev_tokens[b]) } else { i32(0) }
	}

	gkey := cuda.GraphBucketKey{
		bucket_rows:   m.graph_runner.select_bucket(bsz)
		max_seq_pages: m.graph_runner.max_seq_pages
	}
	mut desc_val := C.EsGraphDesc{
		active_rows:     i32(bsz)
		bucket_rows:     i32(if gkey.bucket_rows > 0 { gkey.bucket_rows } else { bsz })
		max_seq_pages:   i32(m.graph_runner.max_seq_pages)
		extra_tokens:    1
		d_cache_seqlens: m.kv_bufs.d_seqlens
		d_block_table:   m.kv_bufs.d_block_table
		d_row_ids:       m.kv_bufs.d_slots
	}
	if entry := m.graph_runner.entries[gkey.str_key()] {
		desc_val = entry.desc
		desc_val.active_rows = i32(bsz)
		desc_val.extra_tokens = 1
	}

	is_full_mtp := !dry_run && m.mtp_head.active && m.mtp_head.fc_hidden_lin.w != unsafe { nil }
		&& m.mtp_head.fc_embed_lin.w != unsafe { nil } && m.mtp_head.layer0.q_proj != unsafe { nil }

	if is_full_mtp && m.hc_slots.streams_f32 != unsafe { nil } && m.mtp_head.streams_f32 != unsafe { nil } {
		src_streams := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(m.hc_slots.last_offset) * u64(hc_mult) * u64(hidden_dim) * 4) }
		cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), src_streams, u64(bsz) * u64(hc_mult) * u64(hidden_dim) * 4, cuda.cuda_memcpy_device_to_device, m.streams.compute)
	}

	// MTP-P1 (registry 1.3a): the draft loop must not RoPE at the trunk row or
	// rewrite one KV slot. Trunk forward uploads seq_lens = the per-row position
	// of the token it just processed (forward() :1849-1854; callers pass
	// positions == seq_lens == append index, http.v :249-250), so after that
	// append the next token lives at base+1 and draft step s at base+1+s.
	// Read the trunk values back once; the loop bumps positions + seqlens per step.
	mut mtp_base_len := []i32{len: bsz}
	mut mtp_pos := []i32{len: bsz}
	mut mtp_len := []i32{len: bsz}
	if !dry_run && is_full_mtp && m.kv_bufs.d_seqlens != unsafe { nil } {
		m.streams.dma_d2h_sync(mtp_base_len.data, m.kv_bufs.d_seqlens, u64(bsz) * 4)
	}

	for s := 0; s < num_drafts; s++ {
		if dry_run {
			trace << 'mtp_step=${s}:es_mtp_draft_step(bsz=${bsz},dim=${hidden_dim},vocab=${vocab_size})'
			continue
		}
		if !m.mtp_head.active {
			return error('MTP draft head not active')
		}
		if is_full_mtp {
			// Boot-#5 bisect (JB loop-top refinement): raw draft-feed input before
			// any draft-head transform. At s=0 this is the untouched trunk feed, so
			// finite s=0 + NaN s>0 localizes origin inside the draft path; NaN s=0
			// proves trunk-origin. Rows/dtype mirror `mtp${s}:hidden`.
			m.tap_stage('mtp${s}:in', cur_hidden, bsz, hidden_dim, false)!
			// MTP-P1 (registry 1.3a): advance cache position per draft step.
			// RoPE reads m.kv_bufs.d_positions (run_qsa_attention_step), the
			// QSA indexer reads m.kv_bufs.d_seqlens, and kv_append/attention
			// read desc.d_cache_seqlens — graph-bucket entries carry a private
			// seqlens buffer (ffi.v get_or_alloc), so bump it independently.
			// Same-stream async H2D keeps these ordered ahead of the step's kernels.
			for b := 0; b < bsz; b++ {
				mtp_pos[b] = mtp_base_len[b] + i32(s) + 1
				mtp_len[b] = mtp_pos[b]
			}
			if m.kv_bufs.d_positions != unsafe { nil } {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_positions), mtp_pos.data, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if m.kv_bufs.d_seqlens != unsafe { nil } {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_seqlens), mtp_len.data, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if desc_val.d_cache_seqlens != unsafe { nil } && voidptr(desc_val.d_cache_seqlens) != voidptr(m.kv_bufs.d_seqlens) {
				cuda.memcpy_async(voidptr(desc_val.d_cache_seqlens), mtp_len.data, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			// 1. Embed cur_toks -> pre_fc_norm_embedding (unit_offset=1) -> fc_embedding
			if m.mtp_head.d_tok_buf == unsafe { nil } || m.mtp_head.tok_emb_buf == unsafe { nil } || m.act.embed_w == unsafe { nil } {
				return error('MTP embedding buffers not initialized')
			}
			cuda.memcpy_async(voidptr(m.mtp_head.d_tok_buf), cur_toks.data, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			rc_emb := cuda.embed_lookup_f16(m.mtp_head.d_tok_buf, m.act.embed_w, m.mtp_head.tok_emb_buf, i32(bsz), i32(hidden_dim), i32(vocab_size), m.streams.compute)
			if rc_emb != 0 {
				return error('mtp embed_lookup_f16 failed: rc=${rc_emb}')
			}
			if m.mtp_head.pre_fc_norm_embed_w != unsafe { nil } {
				rc_ne := cuda.rmsnorm_f16(m.mtp_head.tok_emb_buf, m.mtp_head.pre_fc_norm_embed_w, unsafe { nil }, m.act.normed, i32(bsz), i32(hidden_dim), eps, 0, 1, m.streams.compute)
				if rc_ne != 0 {
					return error('mtp pre_fc_norm_embedding failed: rc=${rc_ne}')
				}
			} else {
				cuda.memcpy_async(m.act.normed, m.mtp_head.tok_emb_buf, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
			rc_fe := m.run_linear(m.act.normed, m.mtp_head.fc_embed_lin, m.mtp_head.tok_emb_buf, bsz, hidden_dim, hidden_dim)
			if rc_fe != 0 {
				return error('mtp fc_embedding failed: rc=${rc_fe}')
			}

			// 2. Collapse mtp_streams_f32 (or trunk stream tap) -> pre_fc_norm_hidden -> fc_hidden -> expand + add fc_embedding
			// Product geometry (pre_fc_norm_hidden carries hc_mult * hidden weights): grouped
			// per-stream RMSNorm directly on streams_f32 (f16 cast fused), fc_hidden over all
			// bsz * hc_mult stream rows, broadcast fc_embedding add per stream. No collapse/expand.
			grouped_pfh := m.mtp_head.pre_fc_norm_hidden_len > 0 && m.mtp_head.pre_fc_norm_hidden_len == hc_mult * hidden_dim && m.mtp_head.streams_f32 != unsafe { nil } && m.mtp_head.normed_streams_f16 != unsafe { nil } && m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil }
			if grouped_pfh {
				rc_ng := cuda.rmsnorm_grouped_f32_f16(m.mtp_head.streams_f32, m.mtp_head.pre_fc_norm_hidden_w, m.mtp_head.normed_streams_f16, i32(bsz * hc_mult), i32(hc_mult), i32(hidden_dim), eps, 1, m.streams.compute)
				if rc_ng != 0 {
					return error('mtp grouped pre_fc_norm_hidden failed: rc=${rc_ng}')
				}
				rc_fh_g := m.run_linear(m.mtp_head.normed_streams_f16, m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, bsz * hc_mult, hidden_dim, hidden_dim)
				if rc_fh_g != 0 {
					return error('mtp grouped fc_hidden failed: rc=${rc_fh_g}')
				}
				rc_ct := cuda.cast_f16_to_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(bsz * hc_mult * hidden_dim), m.streams.compute)
				if rc_ct != 0 {
					return error('mtp grouped fc cast failed: rc=${rc_ct}')
				}
				rc_add_g := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_add_g != 0 {
					return error('mtp grouped stream embed add failed: rc=${rc_add_g}')
				}
			}
			mut h_in := cur_hidden
			if !grouped_pfh && m.mtp_head.mixer_hc_norm_w != unsafe { nil } && m.mtp_head.streams_f32 != unsafe { nil } {
				rc_col := cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_w, m.mtp_head.mixer_hc_up_w, eps, m.act.residual, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_col == 0 {
					h_in = m.act.residual
				}
			}
			if !grouped_pfh {
				if m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil } && h_in != unsafe { nil } {
					rc_nh := cuda.rmsnorm_f16(h_in, m.mtp_head.pre_fc_norm_hidden_w, unsafe { nil }, m.act.normed, i32(bsz), i32(hidden_dim), eps, 0, 1, m.streams.compute)
					if rc_nh != 0 {
						return error('mtp pre_fc_norm_hidden failed: rc=${rc_nh}')
					}
				} else if h_in != unsafe { nil } {
					cuda.memcpy_async(m.act.normed, h_in, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
				}
				rc_fh := m.run_linear(m.act.normed, m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, bsz, hidden_dim, hidden_dim)
				if rc_fh != 0 {
					return error('mtp fc_hidden failed: rc=${rc_fh}')
				}
				rc_ex := cuda.hc_expand_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_ex != 0 {
					return error('mtp hc_expand_f32 failed: rc=${rc_ex}')
				}
				rc_add_e := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_add_e != 0 {
					return error('mtp stream embed add failed: rc=${rc_add_e}')
				}
			}

			// 3. Execute mtp.layers.0 (4-stream HC -> QSA full attention + sigmoid gate -> HC apply -> HC mix -> 512-expert MoE + shared -> HC apply)
			lw := m.mtp_head.layer0
			if lw.attn_hc_norm_w != unsafe { nil } {
				rc_gm := cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_gm != 0 {
					return error('mtp attn gr_mix_f32 failed: rc=${rc_gm}')
				}
			}
			m.run_qsa_attention_step(lw, 'mtp.layers.0', true, m.mtp_head.kv_layer_idx, bsz, bsz, 1, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, eps, theta, orig_max, sm_scale, 1, false, &desc_val, m.act.normed)!
			if lw.attn_hc_norm_w != unsafe { nil } {
				rc_ga := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.act.normed, m.hc_slots.post_a_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_ga != 0 {
					return error('mtp attn gr_apply_f32 failed: rc=${rc_ga}')
				}
			}
			if lw.mlp_hc_norm_w != unsafe { nil } {
				rc_gm := cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_gm != 0 {
					return error('mtp mlp gr_mix_f32 failed: rc=${rc_gm}')
				}
			}
			m.run_moe_exl3_block(lw, 'mtp.layers.0', bsz, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune)!
			if lw.mlp_hc_norm_w != unsafe { nil } {
				rc_ga := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_ga != 0 {
					return error('mtp mlp gr_apply_f32 failed: rc=${rc_ga}')
				}
			}

			// 4. mtp.hyper_connection_mixer collapse -> shared lm_head -> greedy argmax
			if m.mtp_head.mixer_hc_norm_w != unsafe { nil } {
				rc_col := cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_w, m.mtp_head.mixer_hc_up_w, eps, m.mtp_head.next_hidden, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_col != 0 {
					return error('mtp mixer hc_collapse_f16 failed: rc=${rc_col}')
				}
			}
			if m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } && m.mtp_head.logits_buf != unsafe { nil } && m.mtp_head.draft_tok_buf != unsafe { nil } {
				lm_lin := LinearTensor{
					w:         m.act.lm_head_w
					sc:        m.act.lm_head_sc
					suh:       m.act.lm_head_suh
					svh:       m.act.lm_head_svh
					is_exl3:   m.act.lm_head_exl3
					bpw:       m.act.lm_head_bpw
					cb:        m.act.lm_head_cb
					global_sc: m.act.lm_head_gsc
				}
				if !dry_run {
					m.tap_stage('mtp${s}:hidden', m.mtp_head.next_hidden, bsz, hidden_dim, false)!
				}
				rc_lm := m.run_linear(m.mtp_head.next_hidden, lm_lin, m.act.logits_f16, bsz, hidden_dim, vocab_size)
				if rc_lm != 0 {
					return error('mtp lm_head failed: rc=${rc_lm}')
				}
				rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.mtp_head.logits_buf, i32(bsz * vocab_size), m.streams.compute)
				if rc_cast != 0 {
					return error('mtp cast_f16_to_f32 failed: rc=${rc_cast}')
				}
				if !dry_run {
					m.tap_stage('mtp${s}:logits', m.mtp_head.logits_buf, bsz, vocab_size, true)!
				}
				rc_samp := cuda.sample_top_k_p(m.mtp_head.logits_buf, unsafe { nil }, unsafe { nil }, m.mtp_head.draft_tok_buf, unsafe { nil }, i32(bsz), i32(vocab_size), 0, f32(0.0), i32(1), f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(s + 1), m.streams.compute)
				if rc_samp != 0 {
					return error('mtp sample_top_k_p failed: rc=${rc_samp}')
				}
				mut step_toks := []i32{len: bsz}
				m.streams.dma_d2h_sync(step_toks.data, m.mtp_head.draft_tok_buf, u64(bsz) * 4)
				for b := 0; b < bsz; b++ {
					drafts[s * bsz + b] = step_toks[b]
					cur_toks[b] = step_toks[b]
				}
			}
			cur_hidden = m.mtp_head.next_hidden
			continue
		}

		if cur_hidden == unsafe { nil } || m.mtp_head.proj_w == unsafe { nil } || m.mtp_head.next_hidden == unsafe { nil } {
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
		steps_run:    num_drafts
		trace_ops:    trace
	}
}

pub fn (mut m Qwen4ExpModel) commit_gdn_stage(bsz int, dry_run bool) ! {
	if dry_run {
		return
	}
	lkh := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	lvh := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	hkd := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	hvd := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	group := if lkh > 0 && lvh % lkh == 0 { lvh / lkh } else { -1 }
	// ABI v2 mode 3: stage->base commit over all (layer, slot) pairs internally;
	// qkv/out/gate pointers are unused and validated nullable in this mode.
	rc := cuda.gdn_step_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, m.kv_bufs.d_slots, unsafe { nil }, i32(bsz), 0, i32(lkh), i32(hkd), i32(lvh), i32(hvd), i32(m.manifest.cfg.gdn_layer_count()), i32(m.cfg.max_batch_size), i32(group), 0, 3, m.streams.compute)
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
