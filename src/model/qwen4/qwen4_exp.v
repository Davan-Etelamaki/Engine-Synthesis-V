// Qwen4ExpModel composes NemoChonkEngine, Qwen4Arenas, Qwen4MtpRuntime,
// Qwen4SlotBank, Qwen4WeightLoader, HostKvStager, Exlr8WeightsState,
// ExpertOffloadRuntime, MoeHeatRing, and optional StepObserver (acyclic DAG).
module qwen4

import config
import cuda
import kv.codecs
import kv.core
import loader.exlr8
import loader.manifest as loader_manifest
import loader.ple
import loader.runtime as loader_rt
import model.adapters
import model.dflash
import model.nemochonk
import model.qwen4.dispatch
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import multimodal
import os

@[heap]
pub struct Qwen4ExpModel {
pub:
	manifest   loader_manifest.ModelManifest
	arena      loader_rt.ArenaAllocator
	layers     []infra.LayerSpec
	gdn_layers []int
	qsa_layers []int
	streams    cuda.StreamPair
	vision_idx multimodal.VisionTensorIndex
	yarn_fac   f32 = 1.5
pub mut:
	cfg              config.RuntimeConfig
	env              infra.Qwen4EnvConfig
	device_arena     loader_rt.DeviceArena
	layer_weights    []infra.LayerRuntimeWeights
	ple              ?ple.PleTable
	ple_state        infra.PleRuntimeState
	ple_row_bytes    int = 256
	hc_slots         infra.HyperConnectionSlots
	gdn_bufs         infra.GdnRuntimeBuffers
	kv_bufs          infra.KvRuntimeBuffers
	async_attn       infra.AsyncAttnState
	act              infra.ActivationScratch
	loop_state       infra.LoopPassState
	mtp_head         infra.MtpHeadDesc
	graph_runner     cuda.GraphBucketRunner
	tomography_rt    core.RadixTree
	tomography_step  int
	logit_probe_done bool
	// Composed subpackage owners (pointer/ref-backed per Rule 22).
	arenas           &q4rt.Qwen4Arenas            = unsafe { nil }
	mtp_rt           &q4rt.Qwen4MtpRuntime        = unsafe { nil }
	slot_bank        &q4rt.Qwen4SlotBank          = unsafe { nil }
	weight_loader    &q4rt.Qwen4WeightLoader      = unsafe { nil }
	host_kv_stager   &q4rt.HostKvStager           = unsafe { nil }
	nc_engine        &nemochonk.NemoChonkEngine   = unsafe { nil }
	exlr8_weights    &infra.Exlr8WeightsState     = &infra.Exlr8WeightsState{}
	expert_offload   &infra.ExpertOffloadRuntime  = &infra.ExpertOffloadRuntime{}
	moe_heat_ring    &infra.MoeHeatRing           = &infra.MoeHeatRing{}
	fused_lora       &dispatch.FoldedLoraState    = &dispatch.FoldedLoraState{}
	mhc_state        infra.MhcState
	depth_attn_state infra.DepthAttnState
	vision_enc       &multimodal.VisionEncoder    = unsafe { nil }
	vision_enc_box   []multimodal.VisionEncoder
	vision_tower     infra.VisionTowerSpec
	arch_registry    infra.ArchRegistry
	active_arch      infra.ArchFamilyDescriptor
	lora_stack       adapters.LoraStack
	ephemeral_patch  adapters.EphemeralWeightPatch
	dflash           dflash.DFlashDrafter
	loop_adapter     adapters.LoopAdapterRuntime
	steering         adapters.SteeringRuntime
	last_routed_experts []int
	prof_starts      [10]i64
	obs              ?infra.StepObserver
}

pub fn (m &Qwen4ExpModel) model_dims() infra.ModelDims {
	if m.arenas != unsafe { nil } {
		return m.arenas.model_dims()
	}
	tmp := q4rt.Qwen4Arenas{
		cfg:      m.cfg
		manifest: m.manifest
	}
	return tmp.model_dims()
}

pub fn (mut m Qwen4ExpModel) dispatch_ctx() dispatch.DispatchCtx {
	return dispatch.DispatchCtx{
		cfg:             m.cfg
		dims:            m.model_dims()
		streams:         m.streams
		act:             m.act
		kv_bufs:         m.kv_bufs
		gdn_bufs:        m.gdn_bufs
		act_region_size: if m.arenas != unsafe { nil } { m.arenas.act_region_size() } else { infra.act_region_len }
		capture_locked:  m.graph_runner.capture_locked
		dry_run:         m.device_arena.dry_run
		fused_lora:      m.fused_lora
		is_dense_arch:   infra.is_dense_arch_manifest(m.manifest.cfg.model_type, m.manifest.cfg.linear_num_value_heads)
		streams_row_cap: if m.arenas != unsafe { nil } { m.arenas.streams_row_capacity() } else { 1 }
		layer0:          if m.layer_weights.len > 0 { m.layer_weights[0] } else { infra.LayerRuntimeWeights{} }
		has_layer0:      m.layer_weights.len > 0
		invalidate_cb:   fn [mut m] () {
			m.graph_runner.invalidate_captured()
		}
	}
}

fn resolve_qwen4_arch_family(model_type string, arch string) !infra.ArchFamilyDescriptor {
	arch_reg := infra.new_default_arch_registry()
	if model_type.len == 0 && arch.len == 0 {
		return arch_reg.resolve_by_hf_arch('qwen4_exp')!
	}
	return arch_reg.resolve_by_hf_arch(model_type) or {
		arch_reg.resolve_by_hf_arch(arch) or {
			arch_reg.resolve_by_gguf_arch(arch) or {
				arch_reg.resolve_by_gguf_arch(model_type) or {
					return error('ESV_UNSUPPORTED_ARCH: unsupported architecture model_type="${model_type}" arch="${arch}" (supported: ${arch_reg.supported_family_ids()})')
				}
			}
		}
	}
}

pub fn build_qwen4_exp(cfg config.RuntimeConfig, manifest loader_manifest.ModelManifest, card_gib f64) !&Qwen4ExpModel {
	return build_qwen4_exp_with_env(cfg, manifest, card_gib, infra.Qwen4EnvConfig{
		profile_stages: cfg.profile_stages
	}, infra.NemoChonkEnvConfig{})
}

pub fn build_qwen4_exp_with_env(cfg config.RuntimeConfig, manifest loader_manifest.ModelManifest, card_gib f64, env infra.Qwen4EnvConfig, nc_env infra.NemoChonkEnvConfig) !&Qwen4ExpModel {
	n_layers := if manifest.cfg.num_hidden_layers > 0 { manifest.cfg.num_hidden_layers } else { 48 }
	interval := if manifest.cfg.full_attention_interval > 0 {
		manifest.cfg.full_attention_interval
	} else {
		4
	}
	mut layers := []infra.LayerSpec{cap: n_layers}
	mut gdn_layers := []int{}
	mut qsa_layers := []int{}
	mut lw := []infra.LayerRuntimeWeights{cap: n_layers}
	is_dense_attn := infra.is_dense_arch_manifest(manifest.cfg.model_type, manifest.cfg.linear_num_value_heads)
	for i := 0; i < n_layers; i++ {
		mut is_full := is_dense_attn || ((i + 1) % interval == 0)
		if !is_dense_attn && i < manifest.cfg.layer_types.len {
			is_full = manifest.cfg.layer_types[i] == 'full_attention'
		}
		kind := if is_full { infra.LayerKind.qsa_full_attention } else { infra.LayerKind.gated_delta_net }
		if is_full {
			qsa_layers << i
		} else {
			gdn_layers << i
		}
		has_ple := !is_dense_attn && ((i + 1) in manifest.cfg.ple_layer_ids)
		layers << infra.LayerSpec{
			idx:         i
			kind:        kind
			has_qsa:     !is_dense_attn && is_full
			has_moe:     manifest.cfg.num_experts > 0 || !is_dense_attn
			has_hc_mix:  !is_dense_attn
			has_ple:     has_ple
			post_slot_b: (i % 2) == 1
		}
		lw << infra.LayerRuntimeWeights{
			idx:  i
			kind: kind
		}
	}
	mut n_attn := if qsa_layers.len > 0 { qsa_layers.len } else { 1 }
	if manifest.cfg.has_mtp || manifest.cfg.mtp_num_hidden_layers > 0 {
		n_attn += if manifest.cfg.mtp_num_hidden_layers > 0 {
			manifest.cfg.mtp_num_hidden_layers
		} else {
			1
		}
	}
	kv_heads := if manifest.cfg.num_key_value_heads > 0 {
		manifest.cfg.num_key_value_heads
	} else {
		4
	}
	h_dim := if manifest.cfg.head_dim > 0 { manifest.cfg.head_dim } else { 128 }
	kv_bpt := infra.kv_bytes_per_token_for(n_attn, kv_heads, h_dim)
	arena := loader_rt.plan_model_arenas_with_knobs(manifest, cfg.max_batch_size, cfg.max_seq_len, kv_bpt, card_gib, cfg.total_kv_tokens, cfg.vram_reserve_gib, cfg.gdn_state_f16, cfg.hc_int8, cfg.gdn_state_int8)!
	mhc_sinkhorn_iters := infra.validate_mhc_iters(env.mhc_sinkhorn_iters)!
	depth_attn_enabled, depth_attn_temp := infra.validate_depth_attn_cfg(env.depth_attnres, env.depth_attnres_temp)!
	expert_offload_on := env.moe_offload
	moe_reorder_on := env.moe_reorder
	moe_reorder_prefix := if env.moe_reorder_hot_prefix < 0 { 0 } else { env.moe_reorder_hot_prefix }
	moe_reorder_min_steps := if env.moe_reorder_min_steps < 1 { 1 } else { env.moe_reorder_min_steps }
	aqua_kv_on := env.aqua_kv
	aqua_sgf_on := env.sgf_rerope
	aqua_predictor_path := env.aqua_predictor_path
	ple_clock_on := env.ple_clock_cache
	gdn_milestone_slots := env.gdn_milestone_slots
	host_embed_uva_on := env.host_embed_uva
	if (mhc_sinkhorn_iters > 0 || depth_attn_enabled || expert_offload_on || moe_reorder_on || aqua_kv_on || aqua_sgf_on) && !cuda.is_cuda_enabled() {
		return error('model feature config (mHC Sinkhorn / Block AttnRes / expert offload / expert reorder) requires CUDA runtime')
	}
	mut eff_cfg := cfg
	if mhc_sinkhorn_iters > 0 || depth_attn_enabled || expert_offload_on || moe_reorder_on || aqua_kv_on || aqua_sgf_on {
		eff_cfg.graph_buckets = []int{}
	}
	for r in arena.regions {
		if r.name == 'kv_pool_nvfp4' && kv_bpt > 0 {
			actual_kv_toks := i64(r.size / kv_bpt)
			if actual_kv_toks > 0 && (eff_cfg.total_kv_tokens <= 0 || actual_kv_toks < eff_cfg.total_kv_tokens) {
				eff_cfg.total_kv_tokens = actual_kv_toks
			}
			break
		}
	}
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
	mut ple_opt := ?ple.PleTable(none)
	mut ple_row_bytes := 256
	if manifest.ple_path.len == 0 && manifest.cfg.ple_layer_ids.len > 0
		&& exlr8.exlr8_manifest_is_exlr8(&manifest) {
		return error('EXLR8 release ${manifest.dir} configures PLE layers (${manifest.cfg.ple_layer_ids}) but carries no PLE table; refusing silent PLE-less load')
	}
	if manifest.ple_path.len > 0 {
		ple_dim := if manifest.cfg.ple_embed_dim > 0 { manifest.cfg.ple_embed_dim } else { manifest.cfg.hidden_size }
		if loader_manifest.fitq_manifest_is_fitq(&manifest) {
			mut fitq_ple := manifest.fitq_open()!
			mut ple_tbl := ple.new_ple_table('', 0, cfg.ple_hot_rows, cfg.ple_markov_pref)
			ple_tbl.load_ple_metadata_fitq(&fitq_ple, manifest.cfg.ngram_size, manifest.cfg.heads_per_ngram, ple_dim, manifest.cfg.eos_token_id) or {
				return error('FITQ PLE load failed: ${err}')
			}
			ple_row_bytes = ple_tbl.row_bytes
			ple_opt = ple_tbl
		} else {
			mut ple_off := u64(0)
			for s in manifest.shards {
				if s.path == manifest.ple_path {
					ple_off = s.data_offset
					break
				}
			}
			mut ple_tbl := ple.new_ple_table(manifest.ple_path, ple_off, cfg.ple_hot_rows, cfg.ple_markov_pref)
			ple_tbl.load_ple_metadata(&manifest, manifest.cfg.ngram_size, manifest.cfg.heads_per_ngram, ple_dim, manifest.cfg.eos_token_id) or {
				return error('PLE load failed: ${err}')
			}
			ple_row_bytes = ple_tbl.row_bytes
			if cfg.ngram_ram {
				_ = ple_tbl.preload_ram()
			}
			ple_opt = ple_tbl
		}
	}
	mut ple_clock_path := ''
	if ple_clock_on {
		if ple_tbl := ple_opt {
			if !ple_tbl.raw_bf16 || ple_tbl.shards.len != 1 || manifest.ple_path.len == 0 {
				return error('ESV_PLE_CLOCK_CACHE requires a single-shard raw_bf16 PLE table on disk')
			}
			ple_clock_path = manifest.ple_path
		} else {
			return error('ESV_PLE_CLOCK_CACHE enabled but model has no PLE table')
		}
	}
	if gdn_milestone_slots > 0 {
		if gdn_layers.len == 0 || cfg.gdn_state_f16 || cfg.kv_codec == 'gdn_bf16'
			|| cfg.kv_codec == 'gdn_fold_bg' {
			return error('ESV_GDN_MILESTONE_UVA_SLOTS requires GDN layers with FP32 SSM state')
		}
	}
	mut host_embed_uva_bytes := u64(0)
	if host_embed_uva_on {
		if manifest.cfg.vocab_size <= 0 || manifest.cfg.hidden_size <= 0 {
			return error('ESV_HOST_EMBED_UVA requires positive vocab_size and hidden_size')
		}
		vocab_u := u64(manifest.cfg.vocab_size)
		hid_u := u64(manifest.cfg.hidden_size)
		max_u64 := u64(0xffffffffffffffff)
		if vocab_u > max_u64 / hid_u || (vocab_u * hid_u) > max_u64 / u64(2) {
			return error('ESV_HOST_EMBED_UVA byte size overflow')
		}
		host_embed_uva_bytes = vocab_u * hid_u * u64(2)
	}
	vision_tower := infra.detect_vision_tower_family(manifest.cfg.model_type, []string{})
	mut vision_manifest := manifest
	mut vision_idx := multimodal.build_vision_tensor_index(loader_manifest.new_manifest_vision_source(vision_manifest))
	if cfg.vision_enabled && !vision_idx.has_vision() && vision_tower.family != .unknown {
		stem := os.file_name(cfg.model_dir)
		if cand := infra.discover_sibling_mmproj(cfg.model_dir, stem, vision_tower.family) {
			if cand.is_safetensors {
				mut already_listed := false
				for sh in vision_manifest.shards {
					if sh.path == cand.path {
						already_listed = true
						break
					}
				}
				if !already_listed {
					st := loader_manifest.open_safetensors_header(cand.path)!
					mut shards := vision_manifest.shards.clone()
					shards << st
					vm_base := loader_manifest.ModelManifest{
						dir:          vision_manifest.dir
						cfg:          vision_manifest.cfg
						shards:       shards
						total_bytes:  vision_manifest.total_bytes + os.file_size(cand.path)
						ple_path:     vision_manifest.ple_path
						tensor_index: map[string]loader_manifest.TensorLoc{}
					}
					vision_manifest = loader_manifest.ModelManifest{
						dir:          vm_base.dir
						cfg:          vm_base.cfg
						shards:       vm_base.shards
						total_bytes:  vm_base.total_bytes
						ple_path:     vm_base.ple_path
						tensor_index: vm_base.build_tensor_index()
					}
					vision_idx = multimodal.build_vision_tensor_index(loader_manifest.new_manifest_vision_source(vision_manifest))
				}
			} else {
				eprintln('[model] WARN: sibling mmproj ${cand.path} is GGUF; vision projectors load from safetensors shards only')
			}
		}
	}
	mut vision_enc_box := []multimodal.VisionEncoder{cap: 1}
	mut vision_enc := &multimodal.VisionEncoder(unsafe { nil })
	if cfg.vision_enabled && vision_idx.has_vision() {
		// Box VisionEncoder on the heap (slice backing array) so VisionEncoder pointer
		// survives beyond this constructor frame without relying on stack escape.
		vision_enc_box << multimodal.new_vision_encoder(cfg.model_dir, loader_manifest.new_manifest_vision_source(vision_manifest), vision_idx, manifest.cfg.hidden_size, cfg.sysmem_multimodal_mb)
		vision_enc = unsafe { &vision_enc_box[0] }
	}
	mut overlays := []infra.LoraPassOverlay{cap: 2}
	overlays << infra.LoraPassOverlay{ pass_idx: 0, active: false }
	overlays << infra.LoraPassOverlay{ pass_idx: 1, active: cfg.loop_passes >= 2, rank: 16, alpha: 1.0 }
	cuda.set_prefill_nvfp4_enabled(if eff_cfg.prefill_nvfp4_enabled { 1 } else { 0 })
	cuda.set_moe_ballot_verify_enabled(if eff_cfg.moe_ballot_verify_enabled { 1 } else { 0 })
	cuda.set_nvfp4_4over6_enabled(if eff_cfg.nvfp4_4over6_enabled { 1 } else { 0 })
	cuda.set_moe_lda_enabled(if eff_cfg.moe_lda_enabled { 1 } else { 0 })
	cuda.set_pdl_enabled(if eff_cfg.pdl_enabled { 1 } else { 0 })
	cuda.set_sealkv_max_splits(config.effective_sealkv_max_splits(eff_cfg))
	arch_reg := infra.new_default_arch_registry()
	active_arch := resolve_qwen4_arch_family(manifest.cfg.model_type, manifest.cfg.arch)!
	caps := infra.detect_backend_capabilities()
	if caps.len == 0 {
		return error('no compute backend runtime detected for ${active_arch.id}')
	}
	if cuda.is_cuda_enabled() && cuda.device_count() > 0 {
		decision := infra.validate_backend_startup(infra.BackendStartupRequest{
			requested_backend: 'cuda'
		}, card_gib)!
		if decision.selected.backend != .cuda {
			return error('backend startup resolved ${decision.selected.backend} instead of cuda')
		}
	}
	if depth_attn_enabled && !active_arch.caps.has_block_attnres {
		return error('ESV_DEPTH_ATTNRES requires a Block AttnRes architecture (resolved family=${active_arch.id})')
	}
	loop_passes_eff := if cfg.loop_passes > 1 { cfg.loop_passes } else { 1 }
	hidden_eff := if manifest.cfg.hidden_size > 0 { manifest.cfg.hidden_size } else { 2048 }
	streams := cuda.new_stream_pair()
	mut graph_runner := cuda.new_graph_bucket_runner(eff_cfg.graph_buckets, max_pages)
	mut mtp_head := infra.MtpHeadDesc{
		active:       manifest.cfg.has_mtp || manifest.cfg.mtp_num_hidden_layers > 0
		num_heads:    if manifest.cfg.mtp_num_hidden_layers > 0 { manifest.cfg.mtp_num_hidden_layers } else { 1 }
		kv_layer_idx: qsa_layers.len
	}
	mut arenas := &q4rt.Qwen4Arenas{
		cfg:                  eff_cfg
		manifest:             manifest
		arena:                arena
		streams:              streams
		layers:               layers
		gdn_layers:           gdn_layers
		qsa_layers:           qsa_layers
		layer_weights:        lw
		active_arch:          active_arch
		vision_tower:         vision_tower
		ple:                  ple_opt
		ple_row_bytes:        ple_row_bytes
		ple_clock_path:       ple_clock_path
		gdn_milestone_slots:  gdn_milestone_slots
		host_embed_uva_bytes: host_embed_uva_bytes
		mtp_head:             mtp_head
		graph_runner:         graph_runner
		vision_enc:           vision_enc,
		photon_hier:          codecs.new_photon_hierarchy(codecs.PhotonConfig{ enabled: cfg.photon_enabled })
		vram_arena:           q4rt.new_two_pass_vram_arena()
		weight_arena:         q4rt.new_chunked_weight_arena(q4rt.default_weight_arena_chunk_bytes, false)
	}
	mut exlr8_w := &infra.Exlr8WeightsState{}
	mut expert_rt := infra.new_expert_offload_runtime(manifest.cfg.num_experts, manifest.cfg.num_hidden_layers, expert_offload_on, moe_reorder_on, moe_reorder_prefix, moe_reorder_min_steps)
	mut obs := new_step_observer(env, streams)
	mut wl := &q4rt.Qwen4WeightLoader{
		arenas:      arenas
		exlr8:       exlr8_w
		vision_enc:  vision_enc
		debug_bands: env.debug_bands
		aqua_state:  q4rt.AquaKvRuntimeState{
			enabled:        aqua_kv_on
			sgf_enabled:    aqua_sgf_on
			predictor_path: aqua_predictor_path
		}
	}
	mut nc_eng := &nemochonk.NemoChonkEngine{
		env:           nc_env
		active_arch:   active_arch
		arenas:        arenas
		weight_loader: wl
		exlr8:         exlr8_w
		vision_enc:    vision_enc
		aux_ring:      arenas.aux_ring
		bias:          arenas.bias
		ptrs:          arenas.ptrs
		streams:       streams
		manifest:      manifest
		cfg:           eff_cfg
		device_arena:  &arenas.device_arena
		graph_runner:  &arenas.graph_runner
		obs:           obs
	}
	mut mtp_rt := &q4rt.Qwen4MtpRuntime{
		arenas:         arenas
		hot_blocks_cfg: env.mtp_hot_blocks
		aqua_enabled:   aqua_kv_on
		sgf_enabled:    aqua_sgf_on
		obs:            obs
	}
	mut slot_bank := &q4rt.Qwen4SlotBank{
		arenas:   arenas
		mtp_rt:   mtp_rt
		yarn_fac: yarn_fac
	}
	mtp_rt.slot_bank = slot_bank
	mut host_stager := &q4rt.HostKvStager{
		arenas: arenas
	}
	mut mdl := &Qwen4ExpModel{
		manifest:         manifest
		arena:            arena
		layers:           layers
		gdn_layers:       gdn_layers
		qsa_layers:       qsa_layers
		streams:          streams
		vision_idx:       vision_idx
		yarn_fac:         yarn_fac
		cfg:              eff_cfg
		env:              env
		layer_weights:    lw
		ple:              ple_opt
		ple_row_bytes:    ple_row_bytes
		loop_state:       infra.LoopPassState{ configured_passes: loop_passes_eff, overlays: overlays }
		mtp_head:         mtp_head
		graph_runner:     graph_runner
		tomography_rt:    core.new_radix_tree()
		arenas:           arenas
		mtp_rt:           mtp_rt
		slot_bank:        slot_bank
		weight_loader:    wl
		host_kv_stager:   host_stager
		nc_engine:        nc_eng
		exlr8_weights:    exlr8_w
		expert_offload:   &expert_rt
		mhc_state:        infra.MhcState{ sinkhorn_iters: mhc_sinkhorn_iters }
		depth_attn_state: infra.DepthAttnState{ enabled: depth_attn_enabled, temp: depth_attn_temp }
		vision_enc:       vision_enc
		vision_enc_box:   vision_enc_box
		vision_tower:     vision_tower
		arch_registry:    arch_reg
		active_arch:      active_arch
		loop_adapter:     adapters.new_loop_adapter_runtime(if cfg.max_batch_size > 0 { cfg.max_batch_size } else { 1 }, loop_passes_eff, hidden_eff, cfg.loopcd_omega)
		obs:              obs
	}
	mdl.wire_internal_hooks()
	return mdl
}

fn (mut m Qwen4ExpModel) wire_internal_hooks() {
	m.arenas.nc_hooks = infra.NcArenaHooks{
		is_loaded:         fn [m] () bool { return m.nc_engine.is_loaded() }
		max_slots:         fn [m] () int { return m.nc_engine.max_slots() }
		set_max_slots:     fn [mut m] (n int) { m.nc_engine.set_max_slots(n) }
		dsa_kv_cap:        fn [m] () int { return m.nc_engine.dsa_kv_cap() }
		dsa_kv_lens:       fn [m] () []int { return m.nc_engine.dsa_kv_lens() }
		set_dsa_kv_cap:    fn [mut m] (c int) { m.nc_engine.set_dsa_kv_cap(c) }
		invalidate_graphs: fn [mut m] () { m.nc_engine.invalidate_main_graphs() }
		invalidate_mtp:    fn [mut m] () { m.nc_engine.invalidate_nc_mtp_graph() }
	}
	m.arenas.nc_resize_slots_cb = fn [mut m] (n int) ! { m.nc_engine.resize_nemochonk_slots(n)! }
	m.arenas.nc_close_cb = fn [mut m] () { m.nc_engine.free_nemochonk_resources() }
	m.arenas.lora_close_cb = fn [mut m] () { m.lora_stack.close() }
	m.arenas.ephemeral_clear_cb = fn [mut m] () { m.ephemeral_patch.clear() }
	m.arenas.dflash_close_cb = fn [mut m] () { m.dflash.close() }
	m.arenas.vision_close_cb = fn [mut m] () {
		if m.vision_enc != unsafe { nil } {
			m.vision_enc.close()
		}
	}
	m.arenas.reordered_clear_cb = fn [mut m] () {
		m.expert_offload.clear_reorder_state()
	}
	m.arenas.fused_lora_free_cb = fn [mut m] () {
		if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.streams.compute != unsafe { nil } {
			rc_sync := cuda.stream_synchronize(m.streams.compute)
			if rc_sync != 0 {
				eprintln('[model] WARN: fused_lora_free_cb stream_synchronize failed: rc=${rc_sync}')
			}
		}
		m.arenas.graph_runner.invalidate_captured()
		if m.fused_lora.w_folded != unsafe { nil } {
			cuda.free_device(m.fused_lora.w_folded)
			m.fused_lora.w_folded = unsafe { nil }
		}
		if m.fused_lora.workspace != unsafe { nil } {
			cuda.free_device(voidptr(m.fused_lora.workspace))
			m.fused_lora.workspace = unsafe { nil }
		}
		if m.fused_lora.done_counter != unsafe { nil } {
			cuda.free_device(voidptr(m.fused_lora.done_counter))
			m.fused_lora.done_counter = unsafe { nil }
		}
		m.fused_lora.epoch = 0
	}
	m.arenas.flush_moe_heat_cb = fn [mut m] () { m.flush_moe_heat_ring() }
	m.arenas.close_moe_heat_cb = fn [mut m] () { m.close_moe_heat_ring() }
	m.arenas.ext_init_warmup_cb = fn [mut m] () { _ = m.ext_init_warmup() }
	m.arenas.flush_gdn_deltalog_cb = fn [mut m] (s int) ! { m.slot_bank.flush_gdn_deltalog(s)! }
	m.arenas.mtp_hot_cache_free_cb = fn [mut m] () { m.mtp_rt.free_hot_cache() }
	m.arenas.mtp_pop_pinned_free_cb = fn [mut m] () { m.mtp_rt.free_pop_pinned() }
	m.arenas.dflash = &m.dflash
	m.weight_loader.dflash = &m.dflash
	m.weight_loader.load_nc_weights_cb = fn [mut m] (d bool) !int { return m.nc_engine.load_nemochonk_weights(d) }
	m.weight_loader.maybe_load_folded_lora_cb = fn [mut m] (d bool) ! {
		ctx := m.dispatch_ctx()
		dispatch.maybe_load_folded_norm_lora_at_boot(&ctx, mut m.fused_lora, d)!
	}
	m.weight_loader.probe_band_cb = fn [m] (tag string, ptr voidptr, vals []f32, idx int) ! { m.probe_band(tag, ptr, &vals, idx)! }
	m.weight_loader.ensure_mtp_hot_blocks_cb = fn [mut m] (v int) (&u16, int) { return unsafe { m.mtp_rt.ensure_mtp_hot_blocks(v) } }
	m.slot_bank.dflash = &m.dflash
	m.slot_bank.dflash_ready_cb = fn [m] () bool { return m.dflash_ready() }
	m.slot_bank.forward_step_cb = fn [mut m] (b &infra.ForwardBatch) !infra.ForwardResult { return m.forward_step(b) }
	m.slot_bank.clear_sgf_slot_cb = fn [mut m] (s int) { m.weight_loader.clear_sgf_slot_state(s) }
	m.slot_bank.nc_hooks = infra.NcSlotHooks{
		is_loaded:          fn [m] () bool { return m.nc_engine.is_loaded() }
		max_slots:          fn [m] () int { return m.nc_engine.max_slots() }
		stage_valid_lens:   fn [m] () (int, int) { return m.nc_engine.stage_valid_lens() }
		is_slot_staged:     fn [m] (s int) bool { return m.nc_engine.is_slot_staged(s) }
		is_slot_strided:    fn [m] (s int) bool { return m.nc_engine.is_slot_strided(s) }
		saved_dsa_kv_len:   fn [m] (s int) int { return m.nc_engine.saved_dsa_kv_len(s) }
		commit_verify_slot: fn [mut m] (s int, k int, p int) ! { m.nc_engine.commit_nemochonk_verify_slot(s, k, p)! }
	}
	m.slot_bank.nc_reset_slot_cb = fn [mut m] (s int) ! { m.nc_engine.reset_nemochonk_slot(s)! }
	m.slot_bank.nc_commit_stage_cb = fn [mut m] (sids []int) { m.nc_engine.commit_nemochonk_stage_slots(sids) }
	m.slot_bank.nc_restore_slot_cb = fn [mut m] (s int) ! { m.nc_engine.restore_nemochonk_slot(s)! }
	m.slot_bank.nc_gdp_milestone_bytes_cb = fn [m] () u64 { return m.nc_engine.nc_gdp_milestone_bytes() }
	m.slot_bank.nc_snapshot_milestone_cb = fn [mut m] (s int, d voidptr) !([]i64, int) { return m.nc_engine.snapshot_nc_slot_milestone(s, d) }
	m.slot_bank.nc_restore_milestone_cb = fn [mut m] (s int, d voidptr, h []i64, p int) ! { m.nc_engine.restore_nc_slot_milestone(s, d, h, p)! }
	m.mtp_rt.dflash = &m.dflash
	m.mtp_rt.lora_stack = &m.lora_stack
	m.mtp_rt.dflash_ready_cb = fn [m] () bool { return m.dflash_ready() }
	m.mtp_rt.forward_step_cb = fn [mut m] (b &infra.ForwardBatch) !infra.ForwardResult { return m.forward_step(b) }
	m.mtp_rt.run_qsa_attn_cb = fn [mut m] (lw &infra.LayerRuntimeWeights, lbl string, hq bool, ki int, qn int, s0 int, b int, r int, ex int, kl int, sp int, hd int, nqh int, nkh int, hdd int, rd int, eps f32, th f32, om int, sc f32, ub i32, ip bool, uik bool, up bool, dm &u16, dp voidptr, ob voidptr, si []i32, ps []i32) ! {
		m.run_qsa_attention_step(lw, lbl, hq, ki, qn, s0, b, r, ex, kl, sp, hd, nqh, nkh, hdd, rd, eps, th, om, sc, ub, ip, uik, up, dm, unsafe { &cuda.EsGraphDesc(dp) }, ob, si, ps)!
	}
	m.mtp_rt.run_moe_exl3_cb = fn [mut m] (lw &infra.LayerRuntimeWeights, lbl string, r int, hd int, mi int, si int, ne int, tk int, pr f32, ip bool) ! {
		m.run_moe_exl3_block(lw, lbl, r, r, hd, mi, si, ne, tk, pr, ip)!
	}
	m.mtp_rt.yarn_attn_factor_cb = fn [m] () f32 { return m.yarn_attn_factor() }
	m.nc_engine.forward_step_cb = fn [mut m] (b &infra.ForwardBatch) !infra.ForwardResult { return m.forward_step(b) }
}

// ---- Thin 1-line pub delegators preserving external API (ZERO pub -> private downgrades) ----
pub fn (mut m Qwen4ExpModel) block_factor_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) { ctx := m.dispatch_ctx(); dispatch.block_factor_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run) }
pub fn (mut m Qwen4ExpModel) codec_sealkv_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) { ctx := m.dispatch_ctx(); dispatch.codec_sealkv_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run) }
pub fn (mut m Qwen4ExpModel) ext_init_warmup() dispatch.ExtRuntimePlan { ctx := m.dispatch_ctx(); return dispatch.ext_init_warmup(&ctx) }
pub fn (mut m Qwen4ExpModel) ext_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) ! { ctx := m.dispatch_ctx(); dispatch.ext_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run)! }
pub fn (mut m Qwen4ExpModel) fused_ops_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) { ctx := m.dispatch_ctx(); dispatch.fused_ops_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run) }
pub fn (mut m Qwen4ExpModel) givens_reservoir_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) { ctx := m.dispatch_ctx(); dispatch.givens_reservoir_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run) }
pub fn (mut m Qwen4ExpModel) mxfp4_splitd_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) { ctx := m.dispatch_ctx(); dispatch.mxfp4_splitd_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run) }
pub fn (mut m Qwen4ExpModel) streamk_scan_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) { ctx := m.dispatch_ctx(); dispatch.streamk_scan_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run) }
pub fn (mut m Qwen4ExpModel) synth_kernels_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) ! { ctx := m.dispatch_ctx(); dispatch.synth_kernels_step_dispatch(&ctx, rows, seq_len, is_prefill, dry_run)! }

pub fn (mut m Qwen4ExpModel) resize_nemochonk_slots(new_max_batch int) ! { if m.nc_engine == unsafe { nil } { return error('resize_nemochonk_slots: nc_engine not initialized') }; m.nc_engine.resize_nemochonk_slots(new_max_batch)! }
pub fn (mut m Qwen4ExpModel) clamp_nemochonk_boot_slots(lean_cap int) !int { if m.nc_engine == unsafe { nil } { return error('clamp_nemochonk_boot_slots: nc_engine not initialized') }; return m.nc_engine.clamp_nemochonk_boot_slots(lean_cap) }
pub fn (mut m Qwen4ExpModel) release_nemochonk_slot(sid int) { if m.nc_engine == unsafe { nil } { return }; m.nc_engine.release_nemochonk_slot(sid) }
pub fn (mut m Qwen4ExpModel) propose_nemochonk_mtp_draft(next_tok u32, num_drafts int, slot_id int) ![]u32 { if m.nc_engine == unsafe { nil } { return error('propose_nemochonk_mtp_draft: nc_engine not initialized') }; return m.nc_engine.propose_nemochonk_mtp_draft(next_tok, num_drafts, slot_id) }
pub fn (mut m Qwen4ExpModel) commit_nemochonk_verify_slot(sid int, keep_n int, base_pos int) ! { if m.nc_engine == unsafe { nil } { return error('commit_nemochonk_verify_slot: nc_engine not initialized') }; m.nc_engine.commit_nemochonk_verify_slot(sid, keep_n, base_pos)! }
pub fn (mut m Qwen4ExpModel) capture_nc_prefix_pages(sid int, page_ids []int, page_size int) ! { if m.nc_engine == unsafe { nil } { return error('capture_nc_prefix_pages: nc_engine not initialized') }; m.nc_engine.capture_nc_prefix_pages(sid, page_ids, page_size)! }
pub fn (mut m Qwen4ExpModel) restore_nc_prefix_pages(sid int, page_ids []int, page_size int) ! { if m.nc_engine == unsafe { nil } { return error('restore_nc_prefix_pages: nc_engine not initialized') }; m.nc_engine.restore_nc_prefix_pages(sid, page_ids, page_size)! }
pub fn (mut m Qwen4ExpModel) evict_nc_kv_page(pid int) { if m.nc_engine == unsafe { nil } { return }; m.nc_engine.evict_nc_kv_page(pid) }
pub fn (mut m Qwen4ExpModel) restore_nemochonk_slot(sid int) ! { if m.nc_engine == unsafe { nil } { return error('restore_nemochonk_slot: nc_engine not initialized') }; m.nc_engine.restore_nemochonk_slot(sid)! }

pub fn (m &Qwen4ExpModel) sync_to_arenas() {
	if m.arenas == unsafe { nil } {
		return
	}
	mut a := unsafe { m.arenas }
	a.cfg = m.cfg
	a.device_arena = m.device_arena
	a.layer_weights = m.layer_weights
	a.ple = m.ple
	a.ple_state = m.ple_state
	a.ple_row_bytes = m.ple_row_bytes
	a.hc_slots = m.hc_slots
	a.gdn_bufs = m.gdn_bufs
	a.kv_bufs = m.kv_bufs
	a.async_attn = m.async_attn
	a.act = m.act
	a.mtp_head = m.mtp_head
	a.graph_runner = m.graph_runner
	a.active_arch = m.active_arch
	a.vision_tower = m.vision_tower
	if m.nc_engine != unsafe { nil } {
		mut nc := unsafe { m.nc_engine }
		nc.cfg = m.cfg
		nc.obs = m.obs
	}
	if m.mtp_rt != unsafe { nil } {
		mut rt := unsafe { m.mtp_rt }
		rt.obs = m.obs
	}
	a.dflash = unsafe { &m.dflash }
	a.vision_enc = m.vision_enc
	if m.weight_loader != unsafe { nil } {
		mut wl := unsafe { m.weight_loader }
		wl.dflash = unsafe { &m.dflash }
		wl.vision_enc = m.vision_enc
	}
	if m.slot_bank != unsafe { nil } {
		mut sb := unsafe { m.slot_bank }
		sb.dflash = unsafe { &m.dflash }
	}
	if m.mtp_rt != unsafe { nil } {
		mut rt := unsafe { m.mtp_rt }
		rt.dflash = unsafe { &m.dflash }
		rt.lora_stack = unsafe { &m.lora_stack }
	}
}

pub fn (mut m Qwen4ExpModel) sync_from_arenas() {
	if m.arenas == unsafe { nil } {
		return
	}
	m.cfg = m.arenas.cfg
	m.device_arena = m.arenas.device_arena
	m.layer_weights = m.arenas.layer_weights
	m.ple = m.arenas.ple
	m.ple_state = m.arenas.ple_state
	m.ple_row_bytes = m.arenas.ple_row_bytes
	m.hc_slots = m.arenas.hc_slots
	m.gdn_bufs = m.arenas.gdn_bufs
	m.kv_bufs = m.arenas.kv_bufs
	m.async_attn = m.arenas.async_attn
	m.act = m.arenas.act
	m.mtp_head = m.arenas.mtp_head
	m.graph_runner = m.arenas.graph_runner
	m.active_arch = m.arenas.active_arch
	m.vision_tower = m.arenas.vision_tower
	m.vision_enc = m.arenas.vision_enc
}

pub fn (mut m Qwen4ExpModel) close() { if m.arenas == unsafe { nil } { return }; m.sync_to_arenas(); m.arenas.close(); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) load_weights(dry_run bool) !int { if m.arenas == unsafe { nil } || m.weight_loader == unsafe { nil } { return error('load_weights: model runtime not initialized') }; m.sync_to_arenas(); n := m.weight_loader.load_weights(dry_run)!; m.sync_from_arenas(); return n }
pub fn (mut m Qwen4ExpModel) init_device_arenas(dry_run bool) ! { if m.arenas == unsafe { nil } { return error('init_device_arenas: arenas not initialized') }; m.sync_to_arenas(); m.arenas.init_device_arenas(dry_run)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) reallocate_kv_gdn_arenas(new_max_batch int, new_max_seq int, new_total_kv_tokens i64) ! { if m.arenas == unsafe { nil } { return error('reallocate_kv_gdn_arenas: arenas not initialized') }; m.sync_to_arenas(); m.arenas.reallocate_kv_gdn_arenas(new_max_batch, new_max_seq, new_total_kv_tokens)!; m.sync_from_arenas() }
pub fn (m &Qwen4ExpModel) dynamic_slots_for_reserve(vram_reserve_gib f64, total_kv_tokens i64) int { if m.arenas == unsafe { nil } { return 0 }; return m.arenas.dynamic_slots_for_reserve(vram_reserve_gib, total_kv_tokens) }
pub fn (m &Qwen4ExpModel) streams_row_capacity() int { if m.arenas == unsafe { nil } { return 0 }; return m.arenas.streams_row_capacity() }
pub fn (m &Qwen4ExpModel) weight_arena_stats() (int, u64, u64, f64) { if m.arenas == unsafe { nil } { return 0, 0, 0, 0.0 }; return m.arenas.weight_arena_stats() }
pub fn (mut m Qwen4ExpModel) apply_l2_persist_mode(pin_ssm bool) { if m.arenas == unsafe { nil } { return }; m.sync_to_arenas(); m.arenas.apply_l2_persist_mode(pin_ssm); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) ensure_gdn_fp8s_buffers() bool { if m.arenas == unsafe { nil } { return false }; m.sync_to_arenas(); ok := m.arenas.ensure_gdn_fp8s_buffers(); m.sync_from_arenas(); return ok }
pub fn (mut m Qwen4ExpModel) ensure_dflash_runtime_buffers() ! { if m.arenas == unsafe { nil } { return error('ensure_dflash_runtime_buffers: arenas not initialized') }; m.sync_to_arenas(); m.arenas.ensure_dflash_runtime_buffers()!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) clear_sgf_slot_state(slot int) { if m.arenas == unsafe { nil } || m.weight_loader == unsafe { nil } { return }; m.sync_to_arenas(); m.weight_loader.clear_sgf_slot_state(slot); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) host_kv_page_stage_prepare() !(voidptr, cuda.Stream) { if m.arenas == unsafe { nil } || m.host_kv_stager == unsafe { nil } { return error('host_kv_page_stage_prepare: model runtime not initialized') }; m.sync_to_arenas(); ptr, stream := m.host_kv_stager.host_kv_page_stage_prepare()!; m.sync_from_arenas(); return ptr, stream }
pub fn (mut m Qwen4ExpModel) host_kv_page_stage_finish(pid int, nbytes u64) ! { if m.arenas == unsafe { nil } || m.host_kv_stager == unsafe { nil } { return error('host_kv_page_stage_finish: model runtime not initialized') }; m.sync_to_arenas(); m.host_kv_stager.host_kv_page_stage_finish(pid, nbytes)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) reset_mtp_kv(slot int) { if m.arenas == unsafe { nil } || m.mtp_rt == unsafe { nil } { return }; m.sync_to_arenas(); m.mtp_rt.reset_mtp_kv(slot); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) reset_dflash2_kv(slot int) { if m.arenas == unsafe { nil } || m.mtp_rt == unsafe { nil } { return }; m.sync_to_arenas(); m.mtp_rt.reset_dflash2_kv(slot); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) prefill_mtp_kv(slot int, token_ids []u32, positions []i32, block_table []i32, start_pos int, dry_run bool) ! { if m.arenas == unsafe { nil } || m.mtp_rt == unsafe { nil } { return error('prefill_mtp_kv: model runtime not initialized') }; m.sync_to_arenas(); m.mtp_rt.prefill_mtp_kv(slot, token_ids, positions, block_table, start_pos, dry_run)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) resync_mtp_kv(slot int, accepted int, accepted_toks []u32, base_pos int, block_table []i32, dry_run bool) ! { if m.arenas == unsafe { nil } || m.mtp_rt == unsafe { nil } { return error('resync_mtp_kv: model runtime not initialized') }; m.sync_to_arenas(); m.mtp_rt.resync_mtp_kv(slot, accepted, accepted_toks, base_pos, block_table, dry_run)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) forward_mtp_draft(hidden_ptr voidptr, prev_tokens []u32, num_drafts int, dry_run bool, base_pos_opt ...int) !infra.MtpDraftResult { if m.arenas == unsafe { nil } || m.mtp_rt == unsafe { nil } { return error('forward_mtp_draft: model runtime not initialized') }; m.sync_to_arenas(); r := m.mtp_rt.forward_mtp_draft(hidden_ptr, prev_tokens, num_drafts, dry_run, ...base_pos_opt)!; m.sync_from_arenas(); return r }
pub fn (mut m Qwen4ExpModel) run_verify_mtp(prompt_toks []u32) ! { if m.arenas == unsafe { nil } || m.mtp_rt == unsafe { nil } { return error('run_verify_mtp: model runtime not initialized') }; m.sync_to_arenas(); m.mtp_rt.run_verify_mtp(prompt_toks)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) reset_slot_state(slot int) { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return }; m.sync_to_arenas(); m.slot_bank.reset_slot_state(slot); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) snapshot_ple_slot(slot int) { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return }; m.sync_to_arenas(); m.slot_bank.snapshot_ple_slot(slot); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) restore_ple_slot(slot int) { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return }; m.sync_to_arenas(); m.slot_bank.restore_ple_slot(slot); m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) flush_gdn_deltalog(slot int) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('flush_gdn_deltalog: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.flush_gdn_deltalog(slot)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) quant_slot_gdn_to_i8(slot int) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('quant_slot_gdn_to_i8: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.quant_slot_gdn_to_i8(slot)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) dequant_slot_gdn_from_i8(slot int) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('dequant_slot_gdn_from_i8: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.dequant_slot_gdn_from_i8(slot)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) commit_gdn_stage(bsz int, dry_run bool) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('commit_gdn_stage: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.commit_gdn_stage(bsz, dry_run)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) join_proj_keep_aux() { if m.slot_bank == unsafe { nil } { return }; m.slot_bank.join_proj_keep_aux() }
pub fn (mut m Qwen4ExpModel) commit_or_replay_proj_keep_slot(slot int, keep_end int, full_accept bool) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('commit_or_replay_proj_keep_slot: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.commit_or_replay_proj_keep_slot(slot, keep_end, full_accept)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) replay_proj_keep_many_slots(slot_ids []i32, keep_counts []i32, lane_proj_stride int) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('replay_proj_keep_many_slots: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.replay_proj_keep_many_slots(slot_ids, keep_counts, lane_proj_stride)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) append_dflash2_context_kv(slot_ids []i32, ring_pos []i32, n_new int) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('append_dflash2_context_kv: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.append_dflash2_context_kv(slot_ids, ring_pos, n_new)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) commit_ple_verify_slot(slot int, keep_n int, accepted_row int, accepted_toks []u32) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('commit_ple_verify_slot: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.commit_ple_verify_slot(slot, keep_n, accepted_row, accepted_toks)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) commit_ple_verify_slot_offset(slot int, keep_n int, accepted_row int, row_offset int, accepted_toks []u32) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('commit_ple_verify_slot_offset: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.commit_ple_verify_slot_offset(slot, keep_n, accepted_row, row_offset, accepted_toks)!; m.sync_from_arenas() }
pub fn (mut m Qwen4ExpModel) commit_verify_state_slot(slot int, keep_n int, accepted_row int, accepted_toks []u32) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('commit_verify_state_slot: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.commit_verify_state_slot(slot, keep_n, accepted_row, accepted_toks)!; m.sync_from_arenas() }
pub fn (m &Qwen4ExpModel) gdn_milestone_bytes() (u64, u64) { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return 0, 0 }; m.sync_to_arenas(); return m.slot_bank.gdn_milestone_bytes() }
pub fn (mut m Qwen4ExpModel) snapshot_slot_milestone(slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('snapshot_slot_milestone: model runtime not initialized') }; m.sync_to_arenas(); h, p := m.slot_bank.snapshot_slot_milestone(slot, gdn_dst, ple_dst)!; m.sync_from_arenas(); return h, p }
pub fn (mut m Qwen4ExpModel) restore_slot_milestone(slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_coarse_len int) ! { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('restore_slot_milestone: model runtime not initialized') }; m.sync_to_arenas(); m.slot_bank.restore_slot_milestone(slot, gdn_src, ple_src, hist, photon_coarse_len)!; m.sync_from_arenas() }
pub fn (m &Qwen4ExpModel) trace_layers() { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return }; m.sync_to_arenas(); m.slot_bank.trace_layers() }
pub fn (mut m Qwen4ExpModel) set_dflash2_presence_penalty(gen_tokens []u32, pres_penalty f32) { if m.slot_bank == unsafe { nil } { return }; m.slot_bank.set_dflash2_presence_penalty(gen_tokens, pres_penalty) }
pub fn (mut m Qwen4ExpModel) propose_dflash2_block(root_tokens []i32, slot_ids []i32, ctx_lens []i32, base_pos []i32) !dflash.DFlashChainResult { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('propose_dflash2_block: model runtime not initialized') }; m.sync_to_arenas(); return m.slot_bank.propose_dflash2_block(root_tokens, slot_ids, ctx_lens, base_pos) }
pub fn (mut m Qwen4ExpModel) propose_dflash2_append_and_block(root_token i32, slot_id i32, ring_pos i32, n_new int, ctx_len i32, base_pos i32) !dflash.DFlashChainResult { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('propose_dflash2_append_and_block: model runtime not initialized') }; m.sync_to_arenas(); return m.slot_bank.propose_dflash2_append_and_block(root_token, slot_id, ring_pos, n_new, ctx_len, base_pos) }
pub fn (mut m Qwen4ExpModel) propose_dflash2_tree(root_token i32, slot_id i32, ctx_len i32, base_pos i32, max_nodes int, branch_factor int) !dflash.DFlashTreeResult { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('propose_dflash2_tree: model runtime not initialized') }; m.sync_to_arenas(); return m.slot_bank.propose_dflash2_tree(root_token, slot_id, ctx_len, base_pos, max_nodes, branch_factor) }
pub fn (mut m Qwen4ExpModel) verify_dflash_tree_step(slot int, root_tok u32, draft_toks []u32, draft_parents []i32, base_pos int, block_table []i32, dry_run bool) !([]u32, u32, []i32) { if m.arenas == unsafe { nil } || m.slot_bank == unsafe { nil } { return error('verify_dflash_tree_step: model runtime not initialized') }; m.sync_to_arenas(); a, b, c := m.slot_bank.verify_dflash_tree_step(slot, root_tok, draft_toks, draft_parents, base_pos, block_table, dry_run)!; m.sync_from_arenas(); return a, b, c }

pub fn (mut m Qwen4ExpModel) resolve_sink_ring_step(layer_kind infra.LayerKind, logical_positions []int, kv_bytes_per_slot u64) !([]int, []int) {
	if m.host_kv_stager == unsafe { nil } {
		return error('resolve_sink_ring_step: host_kv_stager not initialized')
	}
	if layer_kind == .gated_delta_net || !m.host_kv_stager.main_sink_ring.enabled {
		return []int{}, logical_positions.clone()
	}
	cap := infra.validate_main_sink_ring_config(m.host_kv_stager.main_sink_ring)!
	if kv_bytes_per_slot == 0 || u64(cap) > u64(0xffffffffffffffff) / kv_bytes_per_slot {
		return error('main_sink_ring: invalid kv_bytes_per_slot (${kv_bytes_per_slot}) for cap=${cap}')
	}
	if m.host_kv_stager.main_sink_ring_state.active_cap == 0 {
		m.host_kv_stager.main_sink_ring_state.active_cap = cap
		m.host_kv_stager.main_sink_ring_state.sink_slots = m.host_kv_stager.main_sink_ring.sink_slots
		m.host_kv_stager.main_sink_ring_state.ring_slots = m.host_kv_stager.main_sink_ring.window_slots + m.host_kv_stager.main_sink_ring.rollback_slack
		m.host_kv_stager.main_sink_ring_state.allocated_bytes = u64(cap) * kv_bytes_per_slot
	} else if m.host_kv_stager.main_sink_ring_state.active_cap != cap {
		return error('main_sink_ring: capacity changed after allocation (${m.host_kv_stager.main_sink_ring_state.active_cap} != ${cap})')
	}
	mut phys := []int{cap: logical_positions.len}
	mut rope := []int{cap: logical_positions.len}
	mut prev := -1
	for pos in logical_positions {
		if pos < 0 || (prev >= 0 && pos <= prev) {
			return error('main_sink_ring: logical positions must be non-negative and strictly monotonic (got ${pos} after ${prev})')
		}
		phys << core.kv_sink_ring_phys_slot(pos, m.host_kv_stager.main_sink_ring.sink_slots,
			m.host_kv_stager.main_sink_ring.window_slots, m.host_kv_stager.main_sink_ring.rollback_slack)!
		rope << pos
		prev = pos
	}
	if logical_positions.len > 0 {
		m.host_kv_stager.main_sink_ring_state.logical_cursor = logical_positions[logical_positions.len - 1] + 1
	}
	return phys, rope
}

pub fn (mut m Qwen4ExpModel) rollback_sink_ring(k int) !int {
	if m.host_kv_stager == unsafe { nil } {
		return error('rollback_sink_ring: host_kv_stager not initialized')
	}
	if !m.host_kv_stager.main_sink_ring.enabled {
		return m.host_kv_stager.main_sink_ring_state.logical_cursor
	}
	if k < 0 || k >= m.host_kv_stager.main_sink_ring.rollback_slack {
		return error('main_sink_ring: rollback k=${k} must be in [0, ${m.host_kv_stager.main_sink_ring.rollback_slack - 1}]')
	}
	if k > m.host_kv_stager.main_sink_ring_state.logical_cursor {
		return error('main_sink_ring: rollback k=${k} exceeds cursor=${m.host_kv_stager.main_sink_ring_state.logical_cursor}')
	}
	m.host_kv_stager.main_sink_ring_state.logical_cursor -= k
	return m.host_kv_stager.main_sink_ring_state.logical_cursor
}
