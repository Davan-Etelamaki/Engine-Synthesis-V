// Scope: DFlash2 config geometries, CUDA graph 2-tier LRU runner, VRAM reserve, and manifest validation.
// Targets: path traversal guards, codec startup validation, RoPE helpers, draft vocab map, and width floors.
// Invariants: manifest checks fail closed on mismatch and Replay/EV caps never truncate DFlash2 width.
module integration

import config
import cuda
import draft.store
import kv.core as kv_core
import loader.manifest
import loader.ple
import loader.runtime
import math
import model.dflash
import model.qwen4
import scheduler.core as sched_core

fn test_dflash2_config_parsing_both_geometries() {
	// Geometry A: d=2560, target_layer_ids=[5,15,25,35,45]
	cfg_a_json := '{
		"architectures": ["DFlash2DraftModel"],
		"model_type": "dflash2",
		"num_hidden_layers": 5,
		"hidden_size": 2560,
		"intermediate_size": 7680,
		"num_attention_heads": 20,
		"num_key_value_heads": 4,
		"head_dim": 128,
		"sliding_window": 2048,
		"rope_theta": 10000.0,
		"rms_norm_eps": 1e-6,
		"block_size": 8,
		"conv_group_size": 16,
		"conv_kernel_size": 2,
		"mask_token_id": 248077,
		"selector_rank": 256,
		"selector_top_k": 16,
		"vocab_size": 248320,
		"target_layer_ids": [5, 15, 25, 35, 45]
	}'
	cfg_a := dflash.parse_dflash_config_json(cfg_a_json, true) or {
		assert false, 'failed parsing d=2560 config: ${err}'
		return
	}
	assert cfg_a.active
	assert cfg_a.kind == 'dflash2'
	assert cfg_a.num_hidden_layers == 5
	assert cfg_a.hidden_size == 2560
	assert cfg_a.intermediate_size == 7680
	assert cfg_a.num_attention_heads == 20
	assert cfg_a.num_key_value_heads == 4
	assert cfg_a.head_dim == 128
	assert cfg_a.sliding_window == 2048
	assert math.abs(f64(cfg_a.rope_theta) - 10000.0) < 1e-3
	assert math.abs(f64(cfg_a.rms_norm_eps) - 1e-6) < 1e-9
	assert cfg_a.block_size == 8
	assert cfg_a.conv_group_size == 16
	assert cfg_a.conv_kernel_size == 2
	assert cfg_a.mask_token_id == 248077
	assert cfg_a.selector_rank == 256
	assert cfg_a.selector_top_k == 16
	assert cfg_a.target_layer_ids == [5, 15, 25, 35, 45]
	assert cfg_a.host_pinned_codebooks == true

	// Geometry B: d=2048, target_layer_ids=[19,23,27,31,35] (nested under dflash_config)
	cfg_b_json := '{
		"architectures": ["DFlash2DraftModel"],
		"dflash_config": {
			"num_hidden_layers": 5,
			"hidden_size": 2048,
			"intermediate_size": 6144,
			"num_attention_heads": 16,
			"num_key_value_heads": 4,
			"head_dim": 128,
			"sliding_window": 2048,
			"rope_theta": 10000.0,
			"rms_norm_eps": 1e-6,
			"block_size": 8,
			"conv_group_size": 16,
			"conv_kernel_size": 2,
			"mask_token_id": 248077,
			"selector_rank": 256,
			"selector_top_k": 16,
			"target_layer_ids": [19, 23, 27, 31, 35]
		}
	}'
	cfg_b := dflash.parse_dflash_config_json(cfg_b_json, false) or {
		assert false, 'failed parsing d=2048 config: ${err}'
		return
	}
	assert cfg_b.active
	assert cfg_b.hidden_size == 2048
	assert cfg_b.intermediate_size == 6144
	assert cfg_b.num_attention_heads == 16
	assert cfg_b.num_key_value_heads == 4
	assert cfg_b.target_layer_ids == [19, 23, 27, 31, 35]
	assert cfg_b.host_pinned_codebooks == false

	// Tree node bucket quantization into {3, 5, 7, 11, 15}
	assert dflash.dflash_tree_bucket(1) == 3
	assert dflash.dflash_tree_bucket(3) == 3
	assert dflash.dflash_tree_bucket(4) == 5
	assert dflash.dflash_tree_bucket(6) == 7
	assert dflash.dflash_tree_bucket(9) == 11
	assert dflash.dflash_tree_bucket(14) == 15
	assert dflash.dflash_tree_bucket(20) == 15
}

fn test_graph_bucket_runner_2tier_lru_sighting_and_exec_update() {
	mut r := cuda.new_graph_bucket_runner([1, 2, 4, 8], 64)
	assert r.tier_ways == 4
	assert r.sighting_need == 2

	// 1. Sighting gate: small decode/verify shapes (rows <= 16 && bsz <= 8) fast-path at 1 sighting,
	// while non-bucket-aligned larger shapes require sighting_need=2 sightings before capturing.
	k_small := cuda.GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 64
		rows:          4
		slot_id:       0
	}
	assert r.should_capture(k_small) == true

	k0 := cuda.GraphBucketKey{
		bucket_rows:   32
		max_seq_pages: 64
		rows:          20
		slot_id:       0
	}
	assert r.should_capture(k0) == false
	assert r.should_capture(k0) == true

	// 2. Capture 4 moving variants of the same shape (slots 0..3) + 1 variant of a second shape.
	other_shape := cuda.GraphBucketKey{
		bucket_rows:   8
		max_seq_pages: 64
		rows:          8
		slot_id:       0
	}
	_ = r.update_or_instantiate_cpu(other_shape, true) or {
		assert false, 'other_shape capture failed: ${err}'
		return
	}
	for sl in 0 .. 4 {
		k := cuda.GraphBucketKey{
			bucket_rows:   4
			max_seq_pages: 64
			rows:          4
			slot_id:       sl
		}
		_ = r.update_or_instantiate_cpu(k, true) or {
			assert false, 'slot ${sl} capture failed: ${err}'
			return
		}
	}
	assert r.tier_evictions == 0

	// 3. Capturing a 5th moving variant (slot 4) for the same shape evicts the oldest
	//    moving variant (slot 0) in that shape tier while preserving other_shape!
	k4 := cuda.GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 64
		rows:          4
		slot_id:       4
	}
	_ = r.update_or_instantiate_cpu(k4, true) or {
		assert false, 'slot 4 capture failed: ${err}'
		return
	}
	assert r.tier_evictions == 1
	e0 := r.entries[k0.str_key()] or { cuda.GraphBucketEntry{} }
	e4 := r.entries[k4.str_key()] or { cuda.GraphBucketEntry{} }
	eo := r.entries[other_shape.str_key()] or { cuda.GraphBucketEntry{} }
	assert e0.captured == false
	assert e4.captured == true
	assert eo.captured == true

	// 4. In-place cudaGraphExecUpdate hit vs fallback semantics on an existing captured entry.
	hit := r.update_or_instantiate_cpu(k4, true) or {
		assert false, 'in-place update hit failed: ${err}'
		return
	}
	assert hit == true
	assert r.exec_update_hits == 1
	assert r.exec_update_fallbacks == 0

	fb := r.update_or_instantiate_cpu(k4, false) or {
		assert false, 'in-place update fallback failed: ${err}'
		return
	}
	assert fb == false
	assert r.exec_update_hits == 1
	assert r.exec_update_fallbacks == 1
	r.destroy()
}

fn test_proportional_vram_reserve_and_explicit_override() {
	// 96 GiB -> 96 / 32 = 3.0 GiB
	r96_cfg := config.effective_vram_reserve_gib(0.0, 96.0)
	r96_ldr := runtime.default_vram_reserve_gib(0.0, 96.0)
	assert math.abs(r96_cfg - 3.0) < 1e-9
	assert math.abs(r96_ldr - 3.0) < 1e-9

	// 24 GiB -> max(1.5, 24 / 32 = 0.75) = 1.5 GiB
	r24_cfg := config.effective_vram_reserve_gib(0.0, 24.0)
	r24_ldr := runtime.default_vram_reserve_gib(0.0, 24.0)
	assert math.abs(r24_cfg - 1.5) < 1e-9
	assert math.abs(r24_ldr - 1.5) < 1e-9

	// Explicit --vram-reserve-gib override must be honored verbatim.
	r_exp := runtime.default_vram_reserve_gib(8.5, 96.0)
	assert math.abs(r_exp - 8.5) < 1e-9
}

fn test_shard_basename_path_traversal_guard_and_ple_admit() {
	// Valid basenames pass.
	for ok_name in ['model.safetensors', 'model-00001-of-00004.safetensors', 'ngram_embedding.safetensors'] {
		manifest.validate_shard_basename(ok_name) or {
			assert false, 'valid shard basename ${ok_name} was rejected: ${err}'
		}
	}

	// Path traversal / nested / empty names are rejected.
	for bad_name in ['', '../secret.safetensors', 'sub/model.safetensors', '/etc/passwd',
		'a\\b.safetensors', 'model..safetensors'] {
		mut rejected := false
		manifest.validate_shard_basename(bad_name) or { rejected = true }
		assert rejected, 'unsafe shard basename "${bad_name}" should have been rejected'
	}

	// PLE resident admission respects headroom floor.
	gib := u64(1) << 30
	assert ple.ple_resident_admit(4 * gib, 8 * gib, 1 * gib) == true
	assert ple.ple_resident_admit(8 * gib, 8 * gib, 1 * gib) == false
	assert ple.ple_resident_admit(0, 8 * gib, 1 * gib) == false
}

fn test_startup_kv_codec_validation_and_new_knobs() {
	// Implemented GPU paged KV codecs pass startup validation.
	for ok_codec in ['nvfp4', 'fp16', 'NVFP4', 'FP16'] {
		config.validate_startup_kv_codec(ok_codec) or {
			assert false, 'supported kv_codec ${ok_codec} rejected at startup: ${err}'
		}
	}

	// Unimplemented / unsupported codecs are rejected loudly at startup.
	for bad_codec in ['fp8', 'fp8_e4m3', 'q8', 'k8v8', 'k8v4', 'k4v4', 'turbo4', 'tq3', 'tq4', 'bogus'] {
		mut rejected := false
		config.validate_startup_kv_codec(bad_codec) or { rejected = true }
		assert rejected, 'unimplemented kv_codec "${bad_codec}" should be rejected at startup'
	}

	// New runtime knobs: hot-apply and boot-hard enforcement.
	mut cs := config.new_config_store(config.RuntimeConfig{})
	_ = cs.update_knobs({
		'gdn_state_fp32_mask': '0xff'
		'gdn_state_fp8s_mode': '2'
		'prefix_wait_ms':      '15'
		'cjk_head_block':      'true'
	}) or {
		assert false, 'hot-apply of new runtime knobs failed: ${err}'
		return
	}
	snap := cs.snapshot()
	assert snap.gdn_state_fp32_mask == u64(0xff)
	assert snap.gdn_state_fp8s_mode == 2
	assert snap.prefix_wait_ms == 15
	assert snap.cjk_head_block == true

	mut hard_rejected := false
	_ = cs.set_knob('dflash_model_dir', '/tmp/dflash') or {
		hard_rejected = true
		u64(0)
	}
	assert hard_rejected
}

fn test_dflash2_real_model_configs_rope_theta_and_helpers() {
	// Qwen3.8-Flash-Next-DFlash2: rope_theta nested under rope_parameters
	q38_json := '{
		"architectures": ["DFlash2DraftModel"],
		"model_type": "dflash2",
		"num_hidden_layers": 5,
		"hidden_size": 2560,
		"intermediate_size": 7680,
		"num_attention_heads": 20,
		"num_key_value_heads": 4,
		"head_dim": 128,
		"sliding_window": 2048,
		"rope_parameters": {
			"rope_theta": 10000
		},
		"rms_norm_eps": 1e-6,
		"block_size": 8,
		"conv_group_size": 16,
		"conv_kernel_size": 2,
		"mask_token_id": 248077,
		"selector_rank": 256,
		"selector_top_k": 16,
		"vocab_size": 248320,
		"target_layer_ids": [5, 15, 25, 35, 45]
	}'
	cfg_q38 := dflash.parse_dflash_config_json(q38_json, false) or {
		assert false, 'failed parsing Qwen3.8-Flash-Next-DFlash2 config: ${err}'
		return
	}
	assert math.abs(f64(cfg_q38.rope_theta) - 10000.0) < 1e-3
	assert cfg_q38.num_key_value_heads == 4

	// Qwen4-35B-A3B-DFlash2: rope_theta = 10000000, num_key_value_heads = 2
	q4_json := '{
		"architectures": ["DFlash2DraftModel"],
		"model_type": "dflash2",
		"num_hidden_layers": 5,
		"hidden_size": 2048,
		"intermediate_size": 6144,
		"num_attention_heads": 16,
		"num_key_value_heads": 2,
		"head_dim": 128,
		"sliding_window": 2048,
		"rope_theta": 10000000,
		"rms_norm_eps": 1e-6,
		"block_size": 8,
		"conv_group_size": 16,
		"conv_kernel_size": 2,
		"mask_token_id": 248077,
		"selector_rank": 256,
		"selector_top_k": 16,
		"vocab_size": 248320,
		"target_layer_ids": [19, 23, 27, 31, 35]
	}'
	cfg_q4 := dflash.parse_dflash_config_json(q4_json, true) or {
		assert false, 'failed parsing Qwen4-35B-A3B-DFlash2 config: ${err}'
		return
	}
	assert math.abs(f64(cfg_q4.rope_theta) - 10000000.0) < 1.0
	assert cfg_q4.num_key_value_heads == 2

	// Also verify rope_scaling.rope_theta fallback
	rs_json := '{"model_type":"dflash2","rope_scaling":{"rope_theta":500000}}'
	cfg_rs := dflash.parse_dflash_config_json(rs_json, false) or {
		assert false, 'failed parsing rope_scaling config: ${err}'
		return
	}
	assert math.abs(f64(cfg_rs.rope_theta) - 500000.0) < 1e-1

	// Pure helper formulas
	assert dflash.dflash_conv_dyn_dim(2560, 16, 2) == 640
	assert dflash.dflash_conv_dyn_dim(2048, 16, 2) == 512
	eff_rows, skip, ring_start := dflash.dflash_prefill_ring_window(0, 1200, 64)
	assert eff_rows == 64
	assert skip == 1136
	assert ring_start == 1136
	eff2, skip2, ring2 := dflash.dflash_prefill_ring_window(100, 32, 64)
	assert eff2 == 32
	assert skip2 == 0
	assert ring2 == 100
}

fn build_valid_dflash2_tensor_index(n_layers int) map[string]manifest.TensorLoc {
	mut idx := map[string]manifest.TensorLoc{}
	base_names := [
		'fc.weight',
		'hidden_norm.weight',
		'norm.weight',
		'candidate_selector.hidden_projection.weight',
		'candidate_selector.predecessor_codebook',
		'candidate_selector.successor_codebook',
	]
	for n in base_names {
		idx[n] = manifest.TensorLoc{}
	}
	for li in 0 .. n_layers {
		p := 'layers.${li}'
		layer_names := [
			'${p}.input_layernorm.weight',
			'${p}.post_attention_layernorm.weight',
			'${p}.self_attn.q_proj.weight',
			'${p}.self_attn.k_proj.weight',
			'${p}.self_attn.v_proj.weight',
			'${p}.self_attn.o_proj.weight',
			'${p}.self_attn.q_norm.weight',
			'${p}.self_attn.k_norm.weight',
			'${p}.attention_conv.base_kernel',
			'${p}.attention_conv.kernel_projection.weight',
			'${p}.mlp_conv.base_kernel',
			'${p}.mlp_conv.kernel_projection.weight',
			'${p}.mlp.gate_proj.weight',
			'${p}.mlp.up_proj.weight',
			'${p}.mlp.down_proj.weight',
		]
		for ln in layer_names {
			idx[ln] = manifest.TensorLoc{}
		}
	}
	return idx
}

fn test_dflash2_validate_manifest_bindings_green_and_red() {
	cfg := dflash.DFlashConfig{
		active:            true
		num_hidden_layers: 2
	}
	// GREEN: complete DFlash2 manifest
	ok_idx := build_valid_dflash2_tensor_index(2)
	df_ok := dflash.DFlashDrafter{
		cfg:      cfg
		manifest: manifest.ModelManifest{
			tensor_index: ok_idx
		}
	}
	df_ok.validate_manifest_bindings() or {
		assert false, 'valid DFlash2 manifest failed validation: ${err}'
		return
	}

	// RED: missing required tensor
	mut miss_idx := build_valid_dflash2_tensor_index(2)
	miss_idx.delete('layers.1.mlp_conv.kernel_projection.weight')
	df_miss := dflash.DFlashDrafter{
		cfg:      cfg
		manifest: manifest.ModelManifest{
			tensor_index: miss_idx
		}
	}
	mut miss_failed := false
	df_miss.validate_manifest_bindings() or { miss_failed = true }
	assert miss_failed, 'missing required tensor must fail validate_manifest_bindings'

	// RED: unknown / misnamed tensor (layers.0.dynamic_conv.base_kernel)
	mut bad_idx := build_valid_dflash2_tensor_index(2)
	bad_idx['layers.0.dynamic_conv.base_kernel'] = manifest.TensorLoc{}
	df_bad := dflash.DFlashDrafter{
		cfg:      cfg
		manifest: manifest.ModelManifest{
			tensor_index: bad_idx
		}
	}
	mut bad_failed := false
	df_bad.validate_manifest_bindings() or { bad_failed = true }
	assert bad_failed, 'unknown/misnamed tensor layers.0.dynamic_conv.base_kernel must fail validate_manifest_bindings'
}

struct DFlashWidthProbe {
mut:
	draft_lens []int
}

fn test_dflash2_width_not_truncated_by_ev_draft_or_adapt_k() {
	// DFlash2 mode: 6-token parallel block proposal must NOT be chopped to 1 by ev_draft/adapt_k/smart_tree.
	mut cs_df := config.new_config_store(config.RuntimeConfig{
		draft_mode:        'dflash'
		draft_tokens:      7
		mtp_draft_tokens:  4
		ev_draft_enabled:  true
		spec_adapt_k:      true
		spec_tree_enabled: true
		page_size:         16
		chunk_size:        64
		max_batch_size:    4
	})
	mut pt_df := kv_core.new_page_table(64, 16, false, false)
	mut st_df := store.new_mmap_store('', 1024)
	mut sa_df := sched_core.new_scheduler(cs_df, unsafe { &st_df }, &pt_df)
	mut df_probe := &DFlashWidthProbe{}
	sa_df.set_forward_fn(fn [mut df_probe] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		if inp.is_prefill {
			return sched_core.ForwardVerifyOutput{
				next_token: u32(500)
				mtp_tokens: [u32(501), 502, 503, 504, 505, 506]
			}
		}
		df_probe.draft_lens << inp.draft_tokens.len
		return sched_core.ForwardVerifyOutput{
			accepted_count: inp.draft_tokens.len
			next_token:     u32(600)
			mtp_tokens:     [u32(601), 602, 603, 604, 605, 606]
		}
	})
	_ = sa_df.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13, 14, 15, 16, 17]
		max_new_tokens: 32
	}) or {
		assert false, 'dflash submit failed: ${err}'
		return
	}
	_ = sa_df.step_batch() or {
		assert false, 'dflash prefill step failed: ${err}'
		return
	}
	_ = sa_df.step_batch() or {
		assert false, 'dflash decode step 1 failed: ${err}'
		return
	}
	_ = sa_df.step_batch() or {
		assert false, 'dflash decode step 2 failed: ${err}'
		return
	}
	assert df_probe.draft_lens.len == 2
	assert df_probe.draft_lens[1] == 6, 'expected full 6-token DFlash2 proposal on decode step 2, got ${df_probe.draft_lens[1]}'

	// Control: MTP mode with ev_draft_enabled + spec_adapt_k still applies width throttling.
	mut cs_mtp := config.new_config_store(config.RuntimeConfig{
		draft_mode:        'mtp'
		draft_tokens:      7
		mtp_draft_tokens:  6
		ev_draft_enabled:  true
		spec_adapt_k:      true
		spec_tree_enabled: true
		page_size:         16
		chunk_size:        64
		max_batch_size:    4
	})
	mut pt_mtp := kv_core.new_page_table(64, 16, false, false)
	mut st_mtp := store.new_mmap_store('', 1024)
	mut sa_mtp := sched_core.new_scheduler(cs_mtp, unsafe { &st_mtp }, &pt_mtp)
	mut mtp_probe := &DFlashWidthProbe{}
	sa_mtp.set_forward_fn(fn [mut mtp_probe] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		if inp.is_prefill {
			return sched_core.ForwardVerifyOutput{
				next_token: u32(500)
				mtp_tokens: [u32(501), 502, 503, 504, 505, 506]
			}
		}
		mtp_probe.draft_lens << inp.draft_tokens.len
		return sched_core.ForwardVerifyOutput{
			accepted_count: inp.draft_tokens.len
			next_token:     u32(600)
			mtp_tokens:     [u32(601), 602, 603, 604, 605, 606]
		}
	})
	_ = sa_mtp.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13, 14, 15, 16, 17]
		max_new_tokens: 32
	}) or {
		assert false, 'mtp submit failed: ${err}'
		return
	}
	_ = sa_mtp.step_batch() or {
		assert false, 'mtp prefill step failed: ${err}'
		return
	}
	_ = sa_mtp.step_batch() or {
		assert false, 'mtp decode step 1 failed: ${err}'
		return
	}
	_ = sa_mtp.step_batch() or {
		assert false, 'mtp decode step 2 failed: ${err}'
		return
	}
	assert mtp_probe.draft_lens.len == 2
	assert mtp_probe.draft_lens[1] < 6, 'expected MTP mode to remain throttled by ev_draft/adapt_k, got ${mtp_probe.draft_lens[1]}'
}

fn test_reset_dflash2_kv_safe_noop() {
	mut m := qwen4.Qwen4ExpModel{}
	m.reset_dflash2_kv(-1)
	m.reset_dflash2_kv(0)
	assert !m.dflash.loaded
}

fn test_dflash2_draft_vocab_map_state_and_fallback() {
	mut d := dflash.DFlashDrafter{}
	mut dummy_map := [i32(10), 20, 30, 40]
	d.set_draft_vocab_map(32768, unsafe { &i32(dummy_map.data) })
	assert d.draft_short_vocab == 32768
	assert d.draft_vocab_map == unsafe { &i32(dummy_map.data) }

	// Changing short_vocab invalidates cached chain & tree graph state so they re-capture cleanly.
	for bi in 0 .. 2 {
		d.graph_chain_ready[0][bi] = true
		d.graph_chain_warmed[0][bi] = true
		d.graph_chain_short_vocab[0][bi] = 32768
		d.graph_tree_ready[bi] = true
		d.graph_tree_warmed[bi] = true
		d.graph_tree_short_vocab[bi] = 32768
	}
	d.set_draft_vocab_map(0, unsafe { nil })
	assert d.draft_short_vocab == 0
	assert d.draft_vocab_map == unsafe { nil }
	for bi in 0 .. 2 {
		assert !d.graph_chain_ready[0][bi]
		assert !d.graph_chain_warmed[0][bi]
		assert !d.graph_tree_ready[bi]
		assert !d.graph_tree_warmed[bi]
	}

	// Keeping the same short_vocab preserves graph readiness.
	for bi in 0 .. 2 {
		d.graph_chain_ready[0][bi] = true
		d.graph_chain_short_vocab[0][bi] = 0
		d.graph_tree_ready[bi] = true
		d.graph_tree_short_vocab[bi] = 0
	}
	d.set_draft_vocab_map(0, unsafe { nil })
	for bi in 0 .. 2 {
		assert d.graph_chain_ready[0][bi]
		assert d.graph_tree_ready[bi]
	}
}
