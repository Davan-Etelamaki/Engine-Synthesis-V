// Scope: Multimodal M-RoPE 3D positioning, vision towers, arch registry, and quantized packer utilities.
// Targets: image/video deltas, milestone clamps, leave-out eviction, GGUF quants, abliteration, and vendor guards.
// Invariants: exact cumulative RoPE deltas, cache bypass on non-causal spans, and delta preservation on eviction.
module qwen4

import contracts
import cuda
import loader.manifest
import loader.runtime
import math
import model.adapters
import model.cpu
import model.qwen4.dispatch
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import multimodal
import os

fn test_mrope_sections_qwen4_and_variants() {
	// Qwen4-VL: rot_dim = 64 -> half_rot = 32 -> [11, 11, 10]
	st, sh, sw := compute_mrope_sections(64)
	assert st == 11 && sh == 11 && sw == 10
	assert st + sh + sw == 32

	// Qwen2.5-VL: rot_dim = 128 -> half_rot = 64 -> [22, 21, 21]
	st2, sh2, sw2 := compute_mrope_sections(128)
	assert st2 == 22 && sh2 == 21 && sw2 == 21
	assert st2 + sh2 + sw2 == 64

	// Exact multiple of 3: rot_dim = 96 -> half_rot = 48 -> [16, 16, 16]
	st3, sh3, sw3 := compute_mrope_sections(96)
	assert st3 == 16 && sh3 == 16 && sw3 == 16
}

fn test_mrope_3d_positions_single_image_and_rope_delta() {
	// Prefix: 5 tokens (0..4)
	// Image: start_pos=5, grid=(t=1, h=3, w=4), num_tokens=12 (positions 5..16)
	// Suffix: 4 tokens (17..20)
	// Expected:
	//   prefix r=0..4 -> (r, r, r)
	//   image idx=0..11 -> t=5, h=5 + idx/4, w=5 + idx%4
	//   max_dim = max(1, 3, 4) = 4 -> delta = 4 - 12 = -8
	//   suffix r=17..20 -> (r - 8, r - 8, r - 8) = 9, 10, 11, 12
	seq_len := 21
	mut positions := []i32{len: seq_len}
	for i := 0; i < seq_len; i++ {
		positions[i] = i32(i)
	}
	spans := [
		infra.ImageEmbedSpan{
			start_pos:  5
			num_tokens: 12
			grid_t:     1
			grid_h:     3
			grid_w:     4
		},
	]
	pt, ph, pw, total_delta := compute_mrope_3d_positions(seq_len, positions, spans)
	assert total_delta == -8
	for i := 0; i < 5; i++ {
		assert pt[i] == i32(i) && ph[i] == i32(i) && pw[i] == i32(i)
	}
	for idx := 0; idx < 12; idx++ {
		r := 5 + idx
		assert pt[r] == 5
		assert ph[r] == i32(5 + idx / 4)
		assert pw[r] == i32(5 + idx % 4)
	}
	for r := 17; r < 21; r++ {
		expected := i32(r - 8)
		assert pt[r] == expected && ph[r] == expected && pw[r] == expected
	}
}

fn test_mrope_3d_positions_multi_image_unsorted_and_cumulative_delta() {
	// Text 0..2 (3 toks)
	// Image A at start=3: grid=(1, 2, 6), num=12 -> max_dim=6, delta_a = 6 - 12 = -6
	// Text 15..16 (2 toks) -> adj pos = 9, 10
	// Image B at start=17: grid=(1, 4, 3), num=12 -> base_p = 17 - 6 = 11; max_dim=4, delta_b = 4 - 12 = -8
	// Text 29..30 (2 toks) -> total_delta = -14 -> adj pos = 15, 16
	seq_len := 31
	mut positions := []i32{len: seq_len}
	for i := 0; i < seq_len; i++ {
		positions[i] = i32(i)
	}
	// Intentionally pass spans out of order to verify sorting!
	spans := [
		infra.ImageEmbedSpan{
			start_pos:  17
			num_tokens: 12
			grid_t:     1
			grid_h:     4
			grid_w:     3
		},
		infra.ImageEmbedSpan{
			start_pos:  3
			num_tokens: 12
			grid_t:     1
			grid_h:     2
			grid_w:     6
		},
	]
	pt, ph, pw, total_delta := compute_mrope_3d_positions(seq_len, positions, spans)
	assert total_delta == -14
	// Mid text between images
	assert pt[15] == 9 && ph[15] == 9 && pw[15] == 9
	assert pt[16] == 10 && ph[16] == 10 && pw[16] == 10
	// Image B first & last token (base_p = 11, gh=4, gw=3)
	assert pt[17] == 11 && ph[17] == 11 && pw[17] == 11
	assert pt[28] == 11 && ph[28] == 14 && pw[28] == 13
	// Post-image B text starts at 11 + max(1, 4, 3) = 15
	assert pt[29] == 15 && ph[29] == 15 && pw[29] == 15
	assert pt[30] == 16 && ph[30] == 16 && pw[30] == 16
}

fn test_mrope_3d_positions_video_temporal_grid() {
	// Prefix: 2 tokens (0..1)
	// Video: start=2, grid=(t=4, h=3, w=5), num=60 (positions 2..61)
	// Suffix: 3 tokens (62..64)
	// max_dim = max(4, 3, 5) = 5 -> delta = 5 - 60 = -55 -> suffix starts at 2 + 5 = 7
	seq_len := 65
	mut positions := []i32{len: seq_len}
	for i := 0; i < seq_len; i++ {
		positions[i] = i32(i)
	}
	spans := [
		infra.ImageEmbedSpan{
			start_pos:  2
			num_tokens: 60
			grid_t:     4
			grid_h:     3
			grid_w:     5
		},
	]
	pt, ph, pw, total_delta := compute_mrope_3d_positions(seq_len, positions, spans)
	assert total_delta == -55
	for t := 0; t < 4; t++ {
		for h := 0; h < 3; h++ {
			for w := 0; w < 5; w++ {
				idx := t * 15 + h * 5 + w
				r := 2 + idx
				assert pt[r] == i32(2 + t)
				assert ph[r] == i32(2 + h)
				assert pw[r] == i32(2 + w)
			}
		}
	}
	assert pt[62] == 7 && ph[62] == 7 && pw[62] == 7
	assert pt[64] == 9 && ph[64] == 9 && pw[64] == 9
}

fn test_mrope_kv_slot_and_rope_position_separation() {
	// Post-image decode at start_pos=947 with 900-token 30x30 image (delta = 30 - 900 = -870):
	// Physical KV slot position MUST remain 947 (>= start_pos) so KV append never overwrites image page 0,
	// while separate RoPE position is shifted to 947 - 870 = 77.
	spans := [
		infra.ImageEmbedSpan{
			start_pos:  16
			num_tokens: 900
			grid_t:     1
			grid_h:     30
			grid_w:     30
		},
	]
	mut positions := []i32{len: 948}
	for i := 0; i < 948; i++ {
		positions[i] = i32(i)
	}
	_, _, _, total_delta := compute_mrope_3d_positions(948, positions, spans)
	assert total_delta == -870
	kv_pos := i32(947)
	rope_pos := i32(947 + total_delta)
	assert kv_pos == 947 && rope_pos == 77 && kv_pos != rope_pos

	// GraphBucketKey must separate standard fused text graphs from separate-RoPE multimodal decode graphs.
	k_std := cuda.GraphBucketKey{
		bucket_rows:   1
		max_seq_pages: 64
		rope_pos_active: false
	}
	k_rp := cuda.GraphBucketKey{
		bucket_rows:   1
		max_seq_pages: 64
		rope_pos_active: true
	}
	assert k_std.str_key() != k_rp.str_key()
	assert k_rp.str_key().ends_with(':rp')
}

fn test_restore_slot_milestone_clamps_photon_coarse_len() {
	mut ar := &q4rt.Qwen4Arenas{}
	mut rt := &q4rt.Qwen4MtpRuntime{
		arenas:          ar
		dflash_ready_cb: fn () bool { return false }
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: ar
		mtp_rt: rt
	}
	sb.clear_sgf_slot_cb = fn (_ int) {}
	mut m := Qwen4ExpModel{
		arenas:       ar
		mtp_rt:       rt
		slot_bank:    sb
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
		manifest:     manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				num_key_value_heads: 2
				head_dim:            256
			}
		}
	}
	// Case 1: photon_k_coarse == nil -> restored photon_coarse_len must be reset to 0.
	m.kv_bufs.photon_owner_slot = 0
	m.restore_slot_milestone(0, unsafe { nil }, unsafe { nil }, []i64{}, 605) or { panic(err) }
	assert m.slot_bank.photon_coarse_len_for(0) == 0

	// Case 2: even when photon_k_coarse is non-nil with matching owner slot,
	// restoring a Radix milestone MUST invalidate photon_coarse_len to 0 so stale
	// coarse keys from a prior request/image on this slot are never reused.
	dummy_buf := u64(0x1000)
	m.kv_bufs.photon_k_coarse = unsafe { voidptr(dummy_buf) }
	m.kv_bufs.photon_coarse_stride = u64(100) * u64(2) * u64(256) * 2
	m.slot_bank.set_photon_coarse_len(0, 42)
	m.restore_slot_milestone(0, unsafe { nil }, unsafe { nil }, []i64{}, 605) or { panic(err) }
	assert m.slot_bank.photon_coarse_len_for(0) == 0

	// Case 3: different owner slot -> restored photon_coarse_len must also be 0.
	m.kv_bufs.photon_owner_slot = 1
	m.restore_slot_milestone(0, unsafe { nil }, unsafe { nil }, []i64{}, 80) or { panic(err) }
	assert m.slot_bank.photon_coarse_len_for(0) == 0
}

fn test_restore_slot_milestone_invalidates_qsa_pooled_and_reset_restores() {
	mut ar := &q4rt.Qwen4Arenas{}
	mut rt := &q4rt.Qwen4MtpRuntime{
		arenas:          ar
		dflash_ready_cb: fn () bool { return false }
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: ar
		mtp_rt: rt
	}
	sb.clear_sgf_slot_cb = fn (_ int) {}
	mut m := Qwen4ExpModel{
		arenas:       ar
		mtp_rt:       rt
		slot_bank:    sb
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
		manifest:     manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				num_key_value_heads: 2
				head_dim:            256
			}
		}
	}
	m.slot_bank.set_photon_coarse_len(0, 64)
	m.kv_bufs.qsa_pooled_valid = [true, true]

	m.restore_slot_milestone(0, unsafe { nil }, unsafe { nil }, []i64{}, 128) or { panic(err) }
	assert m.slot_bank.photon_coarse_len_for(0) == 0
	assert m.kv_bufs.qsa_pooled_valid[0] == false
	assert m.kv_bufs.qsa_pooled_valid[1] == true

	m.reset_slot_state(0)
	assert m.slot_bank.photon_coarse_len_for(0) == 0
	assert m.kv_bufs.qsa_pooled_valid[0] == true
	assert m.kv_bufs.qsa_pooled_valid[1] == true
}

fn test_mrope_non_causal_span_split_and_cache_bypass_integration() {
	// Sequence: 4 text (0..3) + Image A [4..16) (grid 1x3x4, 12 toks) + 4 text (16..19)
	//         + Image B [20..36) (grid 1x4x4, 16 toks) + 4 text (36..39)
	seq_len := 40
	mut positions := []i32{len: seq_len}
	for i := 0; i < seq_len; i++ {
		positions[i] = i32(i)
	}
	spans := [
		infra.ImageEmbedSpan{start_pos: 4, num_tokens: 12, grid_t: 1, grid_h: 3, grid_w: 4, img_hash: 11},
		infra.ImageEmbedSpan{start_pos: 20, num_tokens: 16, grid_t: 1, grid_h: 4, grid_w: 4, img_hash: 22},
	]
	meta := [
		multimodal.ImageSpanMeta{start_pos: 4, num_tokens: 12, grid_t: 1, grid_h: 3, grid_w: 4, img_hash: 11, attn_mode: .bidirectional, allow_split: false, bypass_kv_cache: false},
		multimodal.ImageSpanMeta{start_pos: 20, num_tokens: 16, grid_t: 1, grid_h: 4, grid_w: 4, img_hash: 22, attn_mode: .bidirectional, allow_split: false, bypass_kv_cache: true},
	]

	// Chunked prefill with chunk_size=10 must never tear either M-RoPE 3D image grid
	mut pos := 0
	mut chunk_bounds := []int{}
	for pos < seq_len {
		proposed := if pos + 10 < seq_len { pos + 10 } else { seq_len }
		end := multimodal.adjust_chunk_end_for_image_spans(pos, proposed, seq_len, meta)
		assert end > pos
		for sp in spans {
			sp_end := sp.start_pos + sp.num_tokens
			assert !(sp.start_pos < end && end < sp_end), 'M-RoPE image span [${sp.start_pos},${sp_end}) split at ${end}'
		}
		chunk_bounds << end
		pos = end
	}
	// Expected atomic boundaries: [0,4), [4,16), [16,20), [20,36), [36,40)
	assert chunk_bounds == [4, 16, 20, 36, 40]

	// Verify M-RoPE 3D positions & cumulative delta: (4-12) + (4-16) = -20
	pt, ph, pw, delta := compute_mrope_3d_positions(seq_len, positions, spans)
	assert delta == -20
	assert pt[36] == 16 && ph[36] == 16 && pw[36] == 16

	// Cache-bypass guard triggers because Image B has bypass_kv_cache=true
	assert multimodal.should_bypass_prefix_cache(meta, false)
	assert !multimodal.should_bypass_prefix_cache([meta[0]], false)
	assert multimodal.should_bypass_prefix_cache([meta[0]], true)
}

fn test_mrope_leave_out_eviction_preserves_remaining_mrope_deltas() {
	// 3 images in conversation; evict oldest to fit max_images=2 via D2-05 leave_out
	entries := [
		contracts.ImageEvictionEntry{index: 0, img_hash: 101, num_tokens: 12},
		contracts.ImageEvictionEntry{index: 1, img_hash: 202, num_tokens: 9},
		contracts.ImageEvictionEntry{index: 2, img_hash: 303, num_tokens: 16},
	]
	plan := contracts.plan_leave_out_oldest_images(entries, 2, 0)
	assert plan.evicted_indices == [0]
	assert plan.kept_indices == [1, 2]

	// Build M-RoPE spans for kept images [1 (3x3=9), 2 (4x4=16)]
	seq_len := 30
	mut positions := []i32{len: seq_len}
	for i := 0; i < seq_len; i++ {
		positions[i] = i32(i)
	}
	kept_spans := [
		infra.ImageEmbedSpan{start_pos: 2, num_tokens: 9, grid_t: 1, grid_h: 3, grid_w: 3, img_hash: 202},
		infra.ImageEmbedSpan{start_pos: 12, num_tokens: 16, grid_t: 1, grid_h: 4, grid_w: 4, img_hash: 303},
	]
	// delta = (3 - 9) + (4 - 16) = -6 + -12 = -18 -> pos 28 maps to 10
	pt, ph, pw, delta := compute_mrope_3d_positions(seq_len, positions, kept_spans)
	assert delta == -18
	assert pt[28] == 10 && ph[28] == 10 && pw[28] == 10
}

fn test_ext_runtime_plan_and_cpu_sampler() {
	plan := dispatch.ext_select_runtime_plan(12, 0, 170, 4096, 128)
	assert plan.sm_arch == 120
	assert plan.supports_pdl
	assert plan.decode_wave_target >= 192
	assert plan.swa_4warp_smem_bytes > 0 && plan.swa_4warp_smem_bytes <= 38144

	// Non-sm_120 SKUs must resolve to their actual SM architecture (never sm_120).
	plan_89 := dispatch.ext_select_runtime_plan(8, 9, 128, 4096, 128)
	assert plan_89.sm_arch == 89 && plan_89.sm_arch < 120
	plan_87 := dispatch.ext_select_runtime_plan(8, 7, 16, 4096, 128)
	assert plan_87.sm_arch == 87 && plan_87.sm_arch < 120

	// Live compute-capability query rejects negative device IDs and matches build mode.
	if _, _ := cuda.device_compute_capability(-1) {
		assert false, 'device_compute_capability(-1) must fail closed'
	}
	if cuda.is_cuda_enabled() {
		sm_maj, sm_min := cuda.device_compute_capability(0) or {
			panic('device_compute_capability(0) failed: ${err}')
		}
		assert sm_maj > 0 && sm_min >= 0
	} else {
		if _, _ := cuda.device_compute_capability(0) {
			assert false, 'device_compute_capability(0) must fail closed when CUDA is disabled'
		}
	}

	logits := [f32(0.5), 2.25, -1.0, 1.75]
	tok_greedy, score := cpu.ext_cpu_sample_logits(logits, 0.0, 0, 1.0, 0.0, 0.5)
	assert tok_greedy == 1
	assert score > 2.0

	tok_nuc, prob := cpu.ext_cpu_sample_logits(logits, 0.8, 4, 0.9, 0.0, 0.5)
	if cuda.is_cuda_enabled() {
		assert tok_nuc >= 0 && tok_nuc < logits.len
		assert prob > 0.0
	} else {
		// Stub build fails closed with ES_ERR_UNSUPPORTED instead of collapsing to argmax.
		assert tok_nuc == -1
		assert prob == 0.0
	}
}

// ============================================================================
// Extended Vision, Architecture Registry, Loader, and Abliteration Proofs
// ============================================================================

fn test_d2_14_multi_family_vision_towers_and_mmproj_discovery() {
	specs := infra.all_vision_tower_specs()
	assert specs.len >= 11

	// Logic correctness: detect by model_type AND by tensor prefix fallback across families.
	assert infra.detect_vision_tower_family('deepseek_v41', []string{}).family == .deepseek_v41
	assert infra.detect_vision_tower_family('hy4_flash', []string{}).family == .hy4f
	assert infra.detect_vision_tower_family('nemotron_h', []string{}).family == .c_radio_nemotron_h
	assert infra.detect_vision_tower_family('gemma4_v', []string{}).family == .gemma4_v
	assert infra.detect_vision_tower_family('glm53', []string{}).family == .glm53_v
	assert infra.detect_vision_tower_family('looped_vit', []string{}).family == .looped_vit
	assert infra.detect_vision_tower_family('mimo_vl', []string{}).family == .mimo_v
	assert infra.detect_vision_tower_family('mistral_large4', []string{}).family == .mistral_large4
	assert infra.detect_vision_tower_family('lfm3_omni', []string{}).family == .lfm3_v
	assert infra.detect_vision_tower_family('', ['radio_model.blocks.0.weight']).family == .c_radio_nemotron_h
	assert infra.detect_vision_tower_family('', ['pixtral.patch_conv.weight']).family == .mistral_large4
	// Unknown family must return .unknown instead of silently defaulting to qwen_vl (P3-A-14).
	assert infra.detect_vision_tower_family('totally_unknown_arch', []string{}).family == .unknown
	assert infra.detect_vision_tower_family('', ['unrelated.weight']).family == .unknown
	assert infra.vision_tower_spec_for(.unknown).family == .unknown

	// Invariant: grid_t * merged_h * merged_w == total_tokens and respects max_grid_tokens.
	qspec := infra.vision_tower_spec_for(.qwen_vl)
	gt, gh, gw, tot := infra.compute_vision_grid_tokens(&qspec, 448, 448, 1) or { panic('${err}') }
	assert gt == 1 && gh == 16 && gw == 16 && tot == gt * gh * gw

	// Adversarial/sabotage: zero dims & exceeding max_grid_tokens must fail.
	if _, _, _, _ := infra.compute_vision_grid_tokens(&qspec, 0, 448, 1) {
		assert false, 'zero width must fail'
	}
	g4_spec := infra.vision_tower_spec_for(.gemma4_v)
	if _, _, _, _ := infra.compute_vision_grid_tokens(&g4_spec, 8192, 8192, 4) {
		assert false, 'exceeding max_grid_tokens must fail'
	}

	// Sibling mmproj auto-discovery: scoring, precision preference, & path traversal sabotage.
	tmp := os.join_path(os.temp_dir(), 'esv_d2_14_mmproj_test')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}
	os.write_file(os.join_path(tmp, 'mmproj-gemma4_v-q4_0.gguf'), 'q4') or { panic('${err}') }
	os.write_file(os.join_path(tmp, 'mmproj-gemma4_v-bf16.gguf'), 'bf16') or { panic('${err}') }
	os.write_file(os.join_path(tmp, 'unrelated_weights.safetensors'), 'w') or { panic('${err}') }
	best := infra.discover_sibling_mmproj(tmp, 'gemma4_v', .gemma4_v) or { panic('${err}') }
	assert best.filename == 'mmproj-gemma4_v-bf16.gguf'
	assert best.precision_rank == 30 && best.is_gguf

	// Sabotage: path traversal and empty dir must be rejected.
	if _ := infra.discover_sibling_mmproj('../escape', 'gemma4_v', .gemma4_v) {
		assert false, 'path traversal in model_dir must fail'
	}
	empty_dir := os.join_path(tmp, 'empty')
	os.mkdir_all(empty_dir) or { panic('${err}') }
	if _ := infra.discover_sibling_mmproj(empty_dir, 'gemma4_v', .gemma4_v) {
		assert false, 'empty dir with no mmproj must fail'
	}
	if _ := infra.discover_sibling_mmproj(tmp, 'unknown', .unknown) {
		assert false, 'unknown vision family must fail closed'
	}
}

fn test_d4_14_four_stream_loop_adapter_mixer_and_sidecar() {
	mut mixer := adapters.CrossPassMixer{
		mix_weights: [
			[f32(4.0), 1.0, 0.5, 0.5]!,
			[f32(1.0), 3.0, 1.0, 0.2]!,
			[f32(0.5), 1.0, 5.0, 0.8]!,
			[f32(0.2), 0.4, 0.8, 6.0]!,
		]!
		residual_alpha: 1.0
	}
	// Sabotage before normalization: unnormalized matrix with row sums > 1 must fail stability check.
	if _ := mixer.validate_stability(1e-3) {
		assert false, 'unnormalized exploding CrossPassMixer must fail validate_stability'
	}

	// Sinkhorn projection: doubly-stochastic invariant (row sums == 1, col sums == 1 within 1e-4).
	mixer.sinkhorn_normalize(32) or { panic('sinkhorn failed: ${err}') }
	mixer.validate_stability(1e-3) or { panic('normalized mixer must be stable: ${err}') }
	for i := 0; i < 4; i++ {
		mut rs := f32(0.0)
		mut cs := f32(0.0)
		for j := 0; j < 4; j++ {
			rs += mixer.mix_weights[i][j]
			cs += mixer.mix_weights[j][i]
		}
		assert math.abs(rs - 1.0) < 1e-4
		assert math.abs(cs - 1.0) < 1e-4
	}

	// Mathematical invariant: doubly-stochastic mixing is non-expansive in L2 energy ||Mx||^2 <= ||x||^2.
	mut streams := [
		[f32(1.0), -2.0, 3.0, 0.5],
		[f32(-1.5), 0.5, 2.0, -1.0],
		[f32(2.5), 1.0, -0.5, 1.5],
		[f32(0.0), -1.0, 1.0, 2.0],
	]!
	mut energy_before := f64(0.0)
	for s := 0; s < 4; s++ {
		for v in streams[s] {
			energy_before += f64(v) * f64(v)
		}
	}
	mixer.apply_mix(mut streams) or { panic('apply_mix failed: ${err}') }
	mut energy_after := f64(0.0)
	for s := 0; s < 4; s++ {
		for v in streams[s] {
			energy_after += f64(v) * f64(v)
		}
	}
	assert energy_after <= energy_before + 1e-5

	// Sidecar encode/parse round-trip + corruption sabotage.
	sc := adapters.LoopAdapterMlxSidecar{ version: 1, num_streams: 4, num_passes: 3, hidden_dim: 2048 }
	raw := adapters.encode_loop_adapter_sidecar_header(sc)
	parsed := adapters.parse_loop_adapter_sidecar_header(raw) or { panic('parse sidecar failed: ${err}') }
	assert parsed.num_streams == 4 && parsed.num_passes == 3 && parsed.hidden_dim == 2048
	mut bad := raw.clone()
	bad[30] ^= u8(0xff)
	if _ := adapters.parse_loop_adapter_sidecar_header(bad) {
		assert false, 'tampered loop_adapter_mlx SHA-256 must fail'
	}
	mut rt := adapters.new_loop_adapter_runtime(2, 3, 2048, 0.5)
	rt.prepare_pass(1, 3)
	assert rt.enabled && rt.passes_run == 1 && rt.cache_key != 0
}

fn test_d4_15_pluggable_multi_arch_registry_and_primitives() {
	mut reg := infra.new_default_arch_registry()
	fams := reg.list_families()
	assert fams.len >= 20

	// Resolve representative families by HF & GGUF architecture names.
	ds := reg.resolve_by_hf_arch('DeepseekV41ForCausalLM') or { panic('${err}') }
	assert ds.family == .deepseek_v41 && ds.caps.has_mla && ds.caps.has_engram
	nem := reg.resolve_by_gguf_arch('nemotron_h') or { panic('${err}') }
	assert nem.family == .nemotron_h && nem.caps.has_mamba2_ssm
	g4 := reg.resolve_by_gguf_arch('gemma4') or { panic('${err}') }
	assert g4.caps.has_shared_kv && g4.kv_head_sharing_ratio == 2
	loop_arch := reg.resolve_by_hf_arch('LoopedBlockAttnResForCausalLM') or { panic('${err}') }
	assert loop_arch.caps.has_looped_core && loop_arch.caps.has_block_attnres

	// Pluggable registration + duplicate-ID sabotage rejection.
	reg.register(infra.ArchFamilyDescriptor{
		family:           .custom_plugin
		id:               'acme_custom_v1'
		hf_architectures: ['AcmeCustomForCausalLM']
		gguf_arch:        'acme_v1'
	}) or { panic('custom register failed: ${err}') }
	assert (reg.resolve_by_hf_arch('AcmeCustomForCausalLM') or { panic('${err}') }).id == 'acme_custom_v1'
	if _ := reg.register(infra.ArchFamilyDescriptor{ family: .custom_plugin, id: 'acme_custom_v1' }) {
		assert false, 'duplicate architecture id must be rejected'
	}

	// GLM-5.3 mHC Sinkhorn doubly-stochastic proof.
	proj := infra.mhc_sinkhorn_project([
		[f32(1.0), -0.5, 0.2],
		[f32(0.0), 2.0, -1.0],
		[f32(-0.3), 0.4, 1.5],
	], 30) or { panic('${err}') }
	for i := 0; i < 3; i++ {
		mut rs := f32(0.0)
		mut cs := f32(0.0)
		for j := 0; j < 3; j++ {
			rs += proj[i][j]
			cs += proj[j][i]
		}
		assert math.abs(rs - 1.0) < 1e-4 && math.abs(cs - 1.0) < 1e-4
	}

	// Block AttnRes partition-of-unity & monotonicity proof + sabotage.
	w := infra.block_attnres_weights([f32(0.1), 1.2, 2.5, -0.4], 1.0) or { panic('${err}') }
	mut wsum := f32(0.0)
	for v in w {
		assert v > 0.0
		wsum += v
	}
	assert math.abs(wsum - 1.0) < 1e-5
	assert w[2] > w[1] && w[1] > w[0] && w[0] > w[3]
	if _ := infra.block_attnres_weights([f32(1.0)], 0.0) {
		assert false, 'non-positive temperature must fail'
	}
}

fn test_gguf_espack_37_quants_hadamard_rans_packer() {
	// 1. All 37 quant formats present with valid byte calculations.
	specs := runtime.all_quant_format_specs()
	assert specs.len == 37
	for s in specs {
		b := runtime.quant_tensor_bytes(s.format, u64(s.block_size) * 4) or {
			panic('quant_tensor_bytes failed for ${s.name}: ${err}')
		}
		assert b == u64(s.type_bytes) * 4
	}
	if _ := runtime.quant_tensor_bytes(.q4_k, 100) {
		assert false, 'non-divisible nelements must fail'
	}

	// 2. Native GGUF v3 + Split-GGUF validation & sabotage.
	raw0 := runtime.encode_gguf_minimal('qwen4', [
		runtime.GgufTensorInfo{ name: 'blk.0.attn_q.weight', dims: [u64(2048), 2048], quant: .q4_k, offset: 0 },
	], 0, 2)
	raw1 := runtime.encode_gguf_minimal('qwen4', [
		runtime.GgufTensorInfo{ name: 'blk.1.attn_q.weight', dims: [u64(2048), 2048], quant: .mxfp8_ue8m0, offset: 0 },
	], 1, 2)
	m0 := runtime.parse_gguf_buffer(raw0) or { panic('parse gguf 0 failed: ${err}') }
	m1 := runtime.parse_gguf_buffer(raw1) or { panic('parse gguf 1 failed: ${err}') }
	tot_t := runtime.validate_split_gguf_set([m0, m1]) or { panic('split gguf failed: ${err}') }
	assert tot_t == 2 && m0.arch == 'qwen4' && m1.tensors[0].quant == .mxfp8_ue8m0
	// Sabotage: duplicate tensor across shards must fail.
	if _ := runtime.validate_split_gguf_set([m0, m0]) {
		assert false, 'duplicate split shard index/tensors must fail'
	}

	// 3. .espack container header round-trip + CRC32C sabotage.
	sh_raw := runtime.encode_espack_header(runtime.EspackHeader{
		version: 1, arch: 'deepseek4', quant: .vq1_g64, tensor_count: 128, payload_bytes: 1048576
	})
	sh := runtime.parse_espack_header(sh_raw) or { panic('parse espack failed: ${err}') }
	assert sh.arch == 'deepseek4' && sh.quant == .vq1_g64 && sh.tensor_count == 128
	mut sh_bad := sh_raw.clone()
	sh_bad[10] ^= u8(0x01)
	if _ := runtime.parse_espack_header(sh_bad) {
		assert false, 'corrupt .espack CRC32C must fail'
	}

	// 4. Prism Hadamard rotation: exact involution H(H(x)) == x & L2 norm preservation ||Hx|| == ||x||.
	x := [f32(1.5), -2.25, 0.75, 4.0, -1.0, 3.5, 0.25, -0.5]
	hx := runtime.prism_hadamard_rotate(x) or { panic('${err}') }
	hhx := runtime.prism_hadamard_rotate(hx) or { panic('${err}') }
	mut nx := f64(0.0)
	mut nhx := f64(0.0)
	for i := 0; i < x.len; i++ {
		nx += f64(x[i]) * f64(x[i])
		nhx += f64(hx[i]) * f64(hx[i])
		assert math.abs(hhx[i] - x[i]) < 1e-5
	}
	assert math.abs(nx - nhx) < 1e-4
	if _ := runtime.prism_hadamard_rotate([f32(1.0), 2.0, 3.0]) {
		assert false, 'non-power-of-2 Hadamard must fail'
	}

	// 5. 256-stream rANS exact lossless round-trip + corrupt stream rejection.
	syms := [u8(0), 1, 1, 2, 2, 2, 3, 1, 0, 2, 2, 1, 4, 2, 2, 1, 0, 3, 2, 1]
	mut freq := [256]u32{}
	for s in syms {
		freq[int(s)]++
	}
	enc := runtime.rans256_encode_symbols(syms, freq) or { panic('rans encode failed: ${err}') }
	dec := runtime.rans256_decode_symbols(enc, freq, syms.len) or { panic('rans decode failed: ${err}') }
	assert dec == syms
	if _ := runtime.rans256_decode_symbols([u8(1), 0, 0, 0], freq, 4) {
		assert false, 'corrupt rANS state < L must fail'
	}

	// 6. Load-time BF16->NVFP4 & MXFP8(UE8M0)->FP8_E4M3 packer reconstruction proof.
	mut bf16 := []u16{cap: 16}
	vals := [f32(0.0), 0.5, -1.0, 1.5, 2.0, -3.0, 4.0, -6.0, 0.5, -0.5, 1.0, -1.5, 2.0, 3.0, -4.0, 6.0]
	for v in vals {
		bf16 << runtime.f32_to_bf16(v)
	}
	blk := runtime.pack_bf16_to_nvfp4(bf16, 16) or { panic('pack nvfp4 failed: ${err}') }
	assert blk.packed_bytes.len == 8 && blk.scales.len == 1
	deq := runtime.dequant_nvfp4_block(blk)
	for i, v in vals {
		assert math.abs(deq[i] - v) < 1e-2
	}
	mxfp := runtime.pack_mxfp8_ue8m0_to_fp8_e4m3([]u8{len: 32, init: u8(0x38)}, [u8(128)], 32) or {
		panic('pack mxfp8 failed: ${err}')
	}
	assert math.abs(mxfp.scales[0] - 2.0) < 1e-6
	assert runtime.detect_container_format('model.gguf') == .gguf
	assert runtime.detect_container_format('model.espack') == .espack
}

fn test_d4_17_abliteration_fisher_lda_bake_and_cvec_steering() {
	// 1. Fisher-LDA direction separates pos vs neg with unit-norm invariant.
	pos := [
		[f32(3.0), 0.2, -0.1, 0.0],
		[f32(3.4), -0.1, 0.2, 0.1],
		[f32(2.8), 0.0, 0.1, -0.1],
	]
	neg := [
		[f32(-3.0), 0.1, 0.0, 0.2],
		[f32(-2.6), -0.2, 0.1, -0.1],
		[f32(-3.2), 0.0, -0.1, 0.0],
	]
	lda := adapters.compute_fisher_lda_direction(pos, neg, 1e-4) or { panic('fisher lda failed: ${err}') }
	mut l2 := f64(0.0)
	for v in lda {
		l2 += f64(v) * f64(v)
	}
	assert math.abs(math.sqrt(l2) - 1.0) < 1e-5
	assert lda[0] > 0.9

	// 2. Dual-direction abliteration with non-orthogonal u1, u2: exact orthogonality x'.u1 == 0 AND x'.u2 == 0!
	u1 := [f32(1.0), 0.0, 0.0, 0.0]
	u2 := [f32(0.6), 0.8, 0.0, 0.0] // intentionally non-orthogonal to u1
	mut x := [f32(2.0), 3.0, 4.0, -5.0]
	orig_norm := math.sqrt(4.0 + 9.0 + 16.0 + 25.0)
	adapters.apply_dual_abliteration(mut x, adapters.AbliterationDirection{
		layer_idx: 0, primary_dir: u1, secondary_dir: u2, alpha_primary: 1.0, alpha_secondary: 1.0
	}) or { panic('dual abliteration failed: ${err}') }
	dot1 := x[0] * u1[0] + x[1] * u1[1] + x[2] * u1[2] + x[3] * u1[3]
	dot2 := x[0] * u2[0] + x[1] * u2[1] + x[2] * u2[2] + x[3] * u2[3]
	assert math.abs(dot1) < 1e-5
	assert math.abs(dot2) < 1e-5
	new_norm := math.sqrt(f64(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]))
	assert new_norm <= orig_norm + 1e-5

	// 3. Offline weight bake orthogonalization: W' u == 0 for every output row.
	w := [
		[f32(1.0), 2.0, 3.0, 4.0],
		[f32(-2.0), 0.5, 1.5, -1.0],
	]
	wb := adapters.plan_weight_bake_orthogonalize(w, lda, 1.0) or { panic('bake failed: ${err}') }
	for r in wb {
		mut proj := f64(0.0)
		for i := 0; i < 4; i++ {
			proj += f64(r[i]) * f64(lda[i])
		}
		assert math.abs(proj) < 1e-5
	}

	// 4. Control vector (cvec) norm preservation + sabotage (zero-norm vector).
	mut rt := adapters.SteeringRuntime{
		enabled: true
		cvecs: [
			adapters.ControlVectorLayer{ layer_idx: 3, vec: [f32(0.0), 0.0, 1.0, 0.0], scale: 2.0, norm_preserve: true },
		]
	}
	mut h := [f32(3.0), 4.0, 0.0, 0.0] // norm = 5.0
	applied := rt.apply_layer(3, mut h) or { panic('cvec apply failed: ${err}') }
	assert applied == 1 && rt.is_active()
	h_norm := math.sqrt(f64(h[0] * h[0] + h[1] * h[1] + h[2] * h[2] + h[3] * h[3]))
	assert math.abs(h_norm - 5.0) < 1e-4
	if _ := adapters.apply_dual_abliteration(mut h, adapters.AbliterationDirection{ primary_dir: [f32(0.0), 0.0, 0.0, 0.0] }) {
		assert false, 'zero-norm abliteration vector must fail'
	}
}

fn test_d5_18_multi_vendor_backends_guards_simd_and_peer_graphs() {
	cat := infra.default_backend_catalog()
	assert cat.len == 10

	// Backend selection respects FP8 & SMEM constraints.
	best_fp8 := infra.select_best_backend(cat, true, 65536) or { panic('${err}') }
	assert best_fp8.backend == .cuda
	cpu_only := cat.filter(it.vendor == 'cpu')
	best_cpu := infra.select_best_backend(cpu_only, false, 16384) or { panic('${err}') }
	assert best_cpu.backend == .cpu_avx512
	if _ := infra.select_best_backend(cpu_only, true, 16384) {
		assert false, 'CPU backends do not support native FP8'
	}

	// RDNA UMA guard: allows within headroom, blocks OS-starving allocation.
	uma := infra.RdnaUmaGuard{
		total_uma_bytes:    u64(16) * 1024 * 1024 * 1024
		os_reserve_bytes:   u64(4) * 1024 * 1024 * 1024
		max_alloc_fraction: 0.85
	}
	assert uma.check_allocation(u64(8) * 1024 * 1024 * 1024, u64(2) * 1024 * 1024 * 1024) or { false }
	if _ := uma.check_allocation(u64(11) * 1024 * 1024 * 1024, u64(2) * 1024 * 1024 * 1024) {
		assert false, 'RDNA UMA guard must block OS-starving allocation'
	}

	// Vulkan static SMEM preflight + sabotage overflow rejection.
	assert infra.vulkan_smem_preflight(32768, 49152, 256) or { false }
	if _ := infra.vulkan_smem_preflight(65536, 49152, 256) {
		assert false, 'Vulkan SMEM overflow must fail preflight'
	}

	// Seismic plan validation & NVRTC flags.
	sm120 := infra.select_runtime_backend(120)
	infra.validate_seismic_plan(infra.SeismicKernelPlan{
		op: .gemv_quant, tile_m: 16, tile_n: 8, tile_k: 64, smem_bytes: 65536, requires_fp8: true, requires_nvfp4: true
	}, &sm120) or { panic('valid sm120 seismic plan failed: ${err}') }
	sm89 := infra.select_runtime_backend(89)
	if _ := infra.validate_seismic_plan(infra.SeismicKernelPlan{
		op: .gemv_quant, tile_m: 16, tile_n: 8, tile_k: 64, smem_bytes: 65536, requires_nvfp4: true
	}, &sm89) {
		assert false, 'NVFP4 Seismic plan must be rejected on sm_89'
	}
	flags := infra.build_nvrtc_flags(120, true, true) or { panic(err) }
	assert '--gpu-architecture=compute_120a' in flags && '-DES_ENABLE_FP8=1' in flags

	// CPU SIMD dot & RMSNorm mathematical invariants.
	dot := infra.cpu_simd_dot_f32([f32(1.0), 2.0, 3.0, 4.0, 5.0], [f32(2.0), -1.0, 0.5, 1.0, 2.0]) or { panic('${err}') }
	assert math.abs(dot - 15.5) < 1e-5
	rn := infra.cpu_simd_rmsnorm_f32([f32(3.0), 4.0, 3.0, 4.0], [f32(1.0), 1.0, 1.0, 1.0], 1e-6) or { panic('${err}') }
	mut rms_out := f64(0.0)
	for v in rn {
		rms_out += f64(v) * f64(v)
	}
	assert math.abs(math.sqrt(rms_out / 4.0) - 1.0) < 1e-4

	// Dual-GPU peer CUDA graph plan + self-link sabotage rejection.
	p2p := infra.plan_dual_gpu_peer_graph(0, 1, true, 400.0, 16 * 1024 * 1024) or { panic('${err}') }
	assert p2p.use_direct_p2p && p2p.use_peer_cuda_graph && !p2p.requires_host_staging && p2p.est_transfer_us > 0.0
	staged := infra.plan_dual_gpu_peer_graph(0, 1, false, 0.0, 16 * 1024 * 1024) or { panic('${err}') }
	assert !staged.use_direct_p2p && staged.requires_host_staging && staged.est_transfer_us > p2p.est_transfer_us
	if _ := infra.plan_dual_gpu_peer_graph(0, 0, true, 400.0, 4096) {
		assert false, 'self-peer GPU link must fail'
	}
}

fn test_encode_image_url_with_max_pixels_fails_without_vision_encoder() {
	mut mdl := Qwen4ExpModel{}
	if _ := mdl.encode_image_url_with_max_pixels('data:image/png;base64,AA==', 1024) {
		assert false, 'expected error when vision_enc is nil'
	} else {
		assert err.msg().contains('vision encoder is not initialized')
	}
}
