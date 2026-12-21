module model

import cognition
import loader
import tokenizer

// wire_tokenizer_loader_integrations exercises model-side tokenizer formatting,
// flat-image/GGUF/ESPACK/quantization/trellis/PLE loader helpers, and arena planning.
fn (m &Qwen4ExpModel) wire_tokenizer_loader_integrations(diag_q4bin_path string) {
	// Tokenizer formatting helpers (EmbeddingGemma2 query/document prefixes)
	_ = tokenizer.eg2_format_query('diagnostic query')
	_ = tokenizer.eg2_format_document('doc', 'diagnostic body')

	// Flat image & arena planning
	if diag_q4bin_path.len > 0 {
		_ = loader.write_q4bin_image(diag_q4bin_path, []loader.Q4BinTensorInput{}) or {
			loader.Q4BinManifest{}
		}
	}
	_ = loader.plan_model_arenas(m.manifest, 1, 128, 1024, 24.0, 128, 1.0) or {
		loader.ArenaAllocator{}
	}

	// MoE prefetch queue
	mut mq := loader.new_moe_prefetch_queue(4)
	mq.enqueue(0, 0, 0, 0)
	_, _ = mq.stats()
	_ = mq.drain_ready()

	// Quant descriptor & PLE table helpers
	_ = loader.has_fp8_block_scale_128(loader.QuantTensorDesc{
		block_scale_rows: 128
		block_scale_cols: 128
	})
	mut ple_tbl := loader.PleTable{
		hot_rows_cap: 4
	}
	ple_tbl.promote_to_vram_hot(0, unsafe { nil })
	_ = ple_tbl.fetch_shard_row(0) or { []u8{} }
	_ = ple_tbl.dequant_trellis_row_f32([]u8{}, 0)

	// Trellis manifest & PLE CPU gather helpers
	th := loader.TrellisManifestHeader{
		rotation_groups:  {
			'q_proj': loader.RotationGroup.attn_in
			'k_proj': loader.RotationGroup.attn_in
		}
		expert_codebooks: [u8(0), u8(1)]
	}
	_ = loader.lookup_expert_codebook(&th, 0) or { u8(0) }
	_ = loader.share_input_rotation(&th, 'q_proj', 'k_proj')
	ple_plan := loader.plan_ple_gather(loader.PlePlannerConfig{
		total_host_ram_bytes: u64(64) * 1024 * 1024 * 1024
		avail_host_ram_bytes: u64(32) * 1024 * 1024 * 1024
		ple_shard_bytes:      4096
		row_bytes:            8
		num_threads:          1
	}, [u32(0)]) or { loader.PleGatherPlan{} }
	_ = loader.execute_ple_gather_cpu([]u8{len: 16}, [u32(0)], 8, &ple_plan) or { []u8{} }

	// GGUF / ESPACK / Hadamard / rANS / NVFP4 / MXFP8 helpers (all 13 gguf_quant_ext fns)
	_ = loader.quant_tensor_bytes(.q4_0, 256) or { u64(0) }
	gguf_bytes := loader.encode_gguf_minimal('qwen4', [
		loader.GgufTensorInfo{
			name:   'w0'
			dims:   [u64(32), u64(32)]
			quant:  .q4_0
			offset: 0
		},
	], 0, 1)
	gguf_manifest := loader.parse_gguf_buffer(gguf_bytes) or { loader.GgufManifest{} }
	_ = loader.validate_split_gguf_set([gguf_manifest]) or { u64(0) }
	espack_bytes := loader.encode_espack_header(loader.EspackHeader{
		version:       1
		arch:          'qwen4'
		quant:         .q4_0
		tensor_count:  1
		payload_bytes: 512
		crc32c:        0
	})
	_ = loader.parse_espack_header(espack_bytes) or { loader.EspackHeader{} }
	_ = loader.prism_hadamard_rotate([f32(1.0), 0.0, 0.0, 0.0]) or { []f32{} }
	mut freq := [256]u32{}
	freq[0] = 4
	freq[1] = 4
	rans_enc := loader.rans256_encode_symbols([u8(0), 1, 0, 1], freq) or { []u8{} }
	_ = loader.rans256_decode_symbols(rans_enc, freq, 4) or { []u8{} }
	bf16_one := loader.f32_to_bf16(1.0)
	nvfp4_blk := loader.pack_bf16_to_nvfp4([]u16{len: 16, init: bf16_one}, 16) or {
		loader.PackedWeightBlock{}
	}
	_ = loader.dequant_nvfp4_block(nvfp4_blk)
	_ = loader.pack_mxfp8_ue8m0_to_fp8_e4m3([]u8{len: 32, init: u8(0x38)}, [u8(127)], 32) or {
		loader.PackedWeightBlock{}
	}
}

// wire_cognition_integrations exercises loop Riccati/gear/gauge equilibration
// and head-packed loop decode planning.
fn (m &Qwen4ExpModel) wire_cognition_integrations() {
	comp := cognition.new_skip_gated_compensator(2, 1, 1.0, [f64(0.5), 0.5], [
		f64(0.5),
		0.5,
	]) or {
		cognition.SkipGatedCompensator{}
	}
	_ = comp.apply([f64(1.0), 0.5], 0.5) or { []f64{} }
	_ = cognition.select_fast_slow_gear(cognition.FastSlowGearConfig{
		num_layers:         32
		bypass_start_layer: 4
		bypass_end_layer:   28
		slow_think_window:  64
		slow_loop_passes:   2
	}, true, 16, false, 8)
	_ = cognition.riccati_damp_step([f64(1.0), 0.0], [f64(0.9), 0.1], [f64(0.1), 0.1], 1, 0.95) or {
		cognition.RiccatiDampResult{}
	}
	mut echo_st := cognition.new_echolock_state(2, 0.5) or { cognition.EchoLockState{} }
	_ = echo_st.observe_pass([f64(0.1), 0.2], [f64(0.2), 0.1], 0.99, 2.0) or {
		cognition.EchoLockStepResult{}
	}
	_ = cognition.is_gauge_group_allowed_for_gated_attn(.g1_rmsnorm_linear)
	_, _ = cognition.equilibrate_g1_rmsnorm_linear([f64(1.0), 1.0], [[f64(1.0), 0.0], [f64(0.0),
		1.0]], [f64(1.0), 1.0]) or { []f64{}, [][]f64{} }
	_, _ = cognition.equilibrate_g2_rope_qk_pair([f64(1.0), 0.0], [f64(1.0), 0.0], [f64(1.0)]) or {
		[]f64{}, []f64{}
	}
	_ = cognition.conjugate_g3_lora_a([[f64(1.0), 0.0]], [f64(1.0), 1.0]) or { [][]f64{} }
	_ = cognition.validate_gauge_policy([.g1_rmsnorm_linear, .g2_rope_qk_pair]) or {
		cognition.GaugeEquilibrationReport{}
	}

	hp_plan := cognition.plan_head_packed_loop_decode(2, 16, 4, 128, 2048) or {
		cognition.HeadPackedLoopPlan{}
	}
	hp_plan.validate_head_packed_plan() or {}
	_, _, _ = hp_plan.bandwidth_savings_summary(u64(1024) * 1024 * 1024)
}

// wire_model_local_integrations exercises model-local weight arena, delayed HC mixer,
// host embed table, NVFP4 expert reordering, GPU-CPU mailbox, and MoE miss routing.
fn (m &Qwen4ExpModel) wire_model_local_integrations() {
	mut wa := new_chunked_weight_arena(65536, true)
	_, _, _ = wa.alloc(256) or { 0, u64(0), unsafe { nil } }
	_ = wa.utilization()

	mut hc := new_delayed_hc_state([f32(1.0), 0.5]) or { DelayedHcState{} }
	hc.accumulate_gdn_deferred([f32(0.1), 0.1]) or {}
	mut mixer := CrossPassMixer{
		residual_alpha: 1.0
	}
	mut streams := [4][]f32{init: [f32(0.5), 0.5]}
	_ = mixer.apply_at_layer_boundary(0, .qsa_full_attn, 0, mut streams, mut hc) or { false }

	mut het := new_host_embed_table(4, 4, 2, false) or { HostEmbedTable{} }
	het.write_row(0, []u8{len: 8}) or {}
	_ = het.gather_rows([0]) or { []u8{} }

	reord := build_reordered_nvfp4_experts([u64(10), 20, 5, 15], 2) or { ReorderedNvfp4Experts{} }
	_ = reord.remap_topk_ids([0, 1]) or { []int{} }
	_ = reord.reorder_expert_payload([]u8{len: 32}, 8) or { []u8{} }

	mut mb := new_gpu_cpu_mailbox(4)
	seq := mb.ha_post(.moe_route, 0, [0, 1], 1) or { u64(0) }
	_ = mb.ha_poll_next()
	mb.ha_complete(seq, 0) or {}
	_ = mb.ha_wait(seq, 4) or { 0 }

	_ = optimize_contended_moe_miss(ContendedLinkParams{}, [0, 1], [4, 1])

	// Abliteration / Fisher-LDA & weight-bake orthogonalization
	lda_dir := compute_fisher_lda_direction([[f32(1.0), 0.0]], [[f32(0.0), 1.0]], f32(1e-4)) or {
		[f32(1.0), 0.0]
	}
	_ = plan_weight_bake_orthogonalize([[f32(1.0), 0.0]], lda_dir, f32(1.0)) or { [][]f32{} }

	// Architecture mHC Sinkhorn projection & Block AttnRes depth weights
	_ = mhc_sinkhorn_project([[f32(1.0), 0.5], [f32(0.5), 1.0]], 4) or { [][]f32{} }
	_ = block_attnres_weights([f32(1.0), 0.5], f32(1.0)) or { []f32{} }

	// Backend dispatch, RDNA UMA guard, Vulkan/Seismic preflight, NVRTC, CPU SIMD, dual-GPU peer
	rt_cap := select_runtime_backend(120)
	best_cap := select_best_backend([rt_cap], false, u32(0)) or { rt_cap }
	uma_guard := RdnaUmaGuard{
		total_uma_bytes:  u64(16) * 1024 * 1024 * 1024
		os_reserve_bytes: u64(4) * 1024 * 1024 * 1024
	}
	_ = uma_guard.check_allocation(1024, 0) or { false }
	_ = vulkan_smem_preflight(u32(16384), u32(49152), u32(256)) or { false }
	validate_seismic_plan(SeismicKernelPlan{
		tile_m: 64
		tile_n: 64
		tile_k: 32
	}, best_cap) or {}
	_ = build_nvrtc_flags(120, true, true)
	_ = cpu_simd_dot_f32([f32(1.0), 2.0], [f32(3.0), 4.0]) or { f32(0.0) }
	_ = cpu_simd_rmsnorm_f32([f32(1.0), 2.0], [f32(1.0), 1.0], f32(1e-5)) or { []f32{} }
	_ = plan_dual_gpu_peer_graph(0, 1, true, 64.0, u64(4096)) or { DualGpuPeerGraphPlan{} }

	// CPU registry, ephemeral patch summary, CPU logit sampler, vision grid & mmproj discovery
	cpu_reg := CpuModelRegistry{}
	_ = cpu_reg.list_names()
	_ = m.ephemeral_patch.total_edits()
	_, _ = ext_cpu_sample_logits([f32(0.1), 0.9], f32(0.0), 1, f32(1.0), f32(0.0), 0.5)
	v_spec := detect_vision_tower_family('qwen2_vl', []string{})
	_, _, _, _ = compute_vision_grid_tokens(v_spec, 224, 224, 1) or { 0, 0, 0, 0 }
	_ = discover_sibling_mmproj('/tmp', 'model', v_spec.family) or { MmprojCandidate{} }
}

// wire_model_subsystem_integrations is invoked from model startup warmup when stage
// diagnostics are enabled, keeping cross-module model integrations statically reachable.
fn (m &Qwen4ExpModel) wire_model_subsystem_integrations() {
	m.wire_tokenizer_loader_integrations('')
	m.wire_kv_integrations()
	m.wire_draft_integrations()
	m.wire_cognition_integrations()
	m.wire_model_local_integrations()
}

// wire_model_mutable_integrations exercises mutable Qwen4ExpModel replay helpers.
fn (mut m Qwen4ExpModel) wire_model_mutable_integrations() {
	m.replay_proj_keep_many_slots([]i32{}, []i32{}, 0) or {}
	_ = m.init_green_context_pair(0, 0)
	_ = m.score_next_token_logits([]u32{}, []u32{}, 0, []i32{}, 0, true) or { []f32{} }
}
