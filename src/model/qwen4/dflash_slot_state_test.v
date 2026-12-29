// Scope: Unit tests for DFlash2 drafter state/guards, Qwen4 slot/PLE commit helpers, ephemeral weight patch lifecycle, pixtral break config, and CPU chat error handling.
// Targets: vision_pixtral_break_config, set_edits_for_job, apply_mlp_layer, set_mlp_fp8_enabled, stage_presence_penalty, prewarm_fused_chain_graphs, forward_append_and_draft_block, set_dflash2_presence_penalty, propose_dflash2_append_and_block, commit_ple_verify_slot_offset, run_cpu_chat.
// Invariants: nil/inactive guards fail cleanly without UB; idempotent job edits preserve active patch; PLE history maps multimodal IDs >= 10M to image_token_id; fp8 flag change invalidates only mismatched graph entries.
// Roofline: O(1) guard/config transitions and bounded O(edits) map updates.
module qwen4

import loader.manifest
import loader.ple
import loader.runtime
import model.adapters
import model.cpu
import model.dflash
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import multimodal

fn test_vision_pixtral_break_config() {
	mut m := Qwen4ExpModel{}
	is_px, brk := m.vision_pixtral_break_config()
	assert !is_px
	assert brk == u32(0)

	mut ve := multimodal.VisionEncoder{
		vcfg: multimodal.VisionModelConfig{
			is_pixtral:           true
			image_break_token_id: 12
		}
	}
	m.vision_enc = &ve
	is_px2, brk2 := m.vision_pixtral_break_config()
	assert is_px2
	assert brk2 == u32(12)
}

fn test_ephemeral_weight_patch_set_edits_for_job_and_apply() {
	mut p := adapters.EphemeralWeightPatch{}
	// Inactive apply_mlp_layer returns 0.
	assert p.apply_mlp_layer(0, unsafe { nil }, unsafe { nil }, unsafe { nil }, 1, 8, unsafe { nil }) == 0

	edits_a := [
		adapters.EphemeralUnitEdit{ layer: 2, unit: 5, scale_gate: 1.5, mix_up_to_gate: 0.25, scale_down: 0.8 },
	]
	p.set_edits_for_job(101, edits_a)
	assert p.active
	assert p.last_job_id == 101
	assert p.has_layer(2)
	assert !p.has_layer(3)

	// Same non-zero job_id is an idempotent no-op (retains layer 2 even if caller passes different edits).
	edits_b := [
		adapters.EphemeralUnitEdit{ layer: 4, unit: 9, scale_gate: 2.0 },
	]
	p.set_edits_for_job(101, edits_b)
	assert p.has_layer(2)
	assert !p.has_layer(4)

	// New job_id replaces active edits.
	p.set_edits_for_job(202, edits_b)
	assert p.last_job_id == 202
	assert !p.has_layer(2)
	assert p.has_layer(4)

	// Missing layer / non-positive rows return 0.
	assert p.apply_mlp_layer(99, unsafe { nil }, unsafe { nil }, unsafe { nil }, 1, 8, unsafe { nil }) == 0
	assert p.apply_mlp_layer(4, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 8, unsafe { nil }) == 0
	$if !cuda ? {
		// On non-CUDA builds, valid active layer returns 0 without touching device memory.
		assert p.apply_mlp_layer(4, unsafe { nil }, unsafe { nil }, unsafe { nil }, 1, 8, unsafe { nil }) == 0
	}

	// Empty edits clear active patch and reset last_job_id.
	p.set_edits_for_job(202, []adapters.EphemeralUnitEdit{})
	assert !p.active
	assert p.last_job_id == 0
}

fn test_dflash_set_mlp_fp8_enabled_and_guards() {
	mut d := dflash.DFlashDrafter{}
	// Mark mismatched and matching graph entries (with nil handles so destroy is skipped cleanly).
	d.graph_chain_ready[0][0] = true
	d.graph_chain_mlp_fp8[0][0] = false
	d.graph_chain_ready[1][0] = true
	d.graph_chain_mlp_fp8[1][0] = true
	d.graph_fused_chain_ok[0][1] = true
	d.graph_fused_chain_mlp_fp8[0][1] = false
	d.graph_fused_chain_prewarmed[1] = true
	d.graph_tree_ready[0] = true
	d.graph_tree_mlp_fp8[0] = false

	d.set_mlp_fp8_enabled(true)
	assert d.mlp_fp8_enabled
	assert !d.graph_chain_ready[0][0]
	assert d.graph_chain_ready[1][0]
	assert !d.graph_fused_chain_ok[0][1]
	assert !d.graph_fused_chain_prewarmed[1]
	assert !d.graph_tree_ready[0]

	// prewarm_fused_chain_graphs exits cleanly on invalid bi or unready state.
	noop_lm := fn (_ voidptr, _ voidptr, _ int) ! {}
	d.prewarm_fused_chain_graphs(unsafe { nil }, noop_lm, -1, unsafe { nil })
	d.prewarm_fused_chain_graphs(unsafe { nil }, noop_lm, 2, unsafe { nil })
	d.prewarm_fused_chain_graphs(unsafe { nil }, noop_lm, 0, unsafe { nil })
	assert !d.graph_fused_chain_prewarmed[0]

	// stage_presence_penalty exits cleanly when scratch_ready is false.
	d.stage_presence_penalty([i32(1), 2], f32(0.5), unsafe { nil })
	assert d.pres_penalty_cleared

	// forward_append_and_draft_block rejects inactive drafter, out-of-range n_new, and nil buffers.
	if _ := d.forward_append_and_draft_block(1, 0, 0, 1, 1, 0, unsafe { nil }, noop_lm, unsafe { nil }) {
		assert false, 'expected error when drafter is inactive'
	}
	d.active = true
	d.gpu_ready = true
	d.scratch_ready = true
	d.scratch_bsz = 1
	d.tap_cap_rows = 8
	if _ := d.forward_append_and_draft_block(1, 0, 0, 0, 1, 0, unsafe { nil }, noop_lm, unsafe { nil }) {
		assert false, 'expected error when n_new < 1'
	}
	if _ := d.forward_append_and_draft_block(1, 0, 0, 2, 1, 0, unsafe { nil }, noop_lm, unsafe { nil }) {
		assert false, 'expected error when pack buffers are nil'
	}
}

fn test_qwen4_dflash2_slot_wrappers_and_ple_commit_offset() {
	man := manifest.ModelManifest{
		cfg: manifest.ModelConfig{
			image_token_id: 248056
		}
	}
	mut ar := &q4rt.Qwen4Arenas{
		manifest: man
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: ar
	}
	sb.clear_sgf_slot_cb = fn (_ int) {}
	mut m := Qwen4ExpModel{
		arenas:       ar
		slot_bank:    sb
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
		active_arch:  infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		manifest:     man
	}
	sb.dflash_ready_cb = fn [m] () bool { return m.dflash_ready() }

	// Not ready: set_dflash2_presence_penalty is a clean no-op; propose errors clearly.
	m.set_dflash2_presence_penalty([u32(1), 1, 2], f32(0.4))
	if _ := m.propose_dflash2_append_and_block(1, 0, 0, 1, 1, 0) {
		assert false, 'expected error when dflash is not ready'
	}

	// Ready with disabled pres penalty and missing pack buffers tests wrapper forwarding.
	m.dflash.active = true
	m.dflash.gpu_ready = true
	m.dflash.scratch_ready = true
	m.dflash.scratch_bsz = 1
	m.cfg.dflash_pres_penalty_enabled = true
	m.set_dflash2_presence_penalty([u32(5), 5, 7], f32(0.3))
	if _ := m.propose_dflash2_append_and_block(1, 0, 0, 1, 1, 0) {
		assert false, 'expected error when dflash pack buffers are nil'
	}

	// commit_ple_verify_slot_offset: negative slot and nemochonk arch return cleanly.
	m.commit_ple_verify_slot_offset(-1, 1, 0, 0, [u32(9)]) or { panic(err) }
	m.commit_ple_verify_slot_offset(0, 1, 0, 0, [u32(9)]) or { panic(err) }

	// Non-nemochonk dry-run updates slot_id_hist and maps multimodal IDs >= 10_000_000 to image_token_id.
	m.active_arch = infra.ArchFamilyDescriptor{
		family: .qwen4_exp
	}
	m.ple = ple.PleTable{
		metadata_loaded: true
		ngram_size:      3
		eos_token_id:    2
	}
	m.commit_ple_verify_slot_offset(0, 2, 1, 1, [u32(42), u32(10_000_007)]) or { panic(err) }
	assert m.ple_state.slot_id_hist[0] == [i64(42), i64(248056)]
	assert m.hc_slots.last_offset == 2

	// Multi-lane bsz>=2: lane 0 (row_offset=0, accepted_row=2) -> 2;
	// lane 1 (row_offset=4, accepted_row=1) -> 5; negative accepted_row -> row_offset.
	m.commit_ple_verify_slot_offset(0, 3, 2, 0, [u32(1), 2, 3]) or { panic(err) }
	assert m.hc_slots.last_offset == 2
	m.commit_ple_verify_slot_offset(0, 2, 1, 4, [u32(4), 5]) or { panic(err) }
	assert m.hc_slots.last_offset == 5
	m.commit_ple_verify_slot_offset(0, 1, -1, 8, [u32(6)]) or { panic(err) }
	assert m.hc_slots.last_offset == 8
}

fn test_run_cpu_chat_missing_dir_errors() {
	if _ := cpu.run_cpu_chat('/nonexistent/esv_missing_model_dir', '/nonexistent/weights.safetensors', 'hi', 4, '') {
		assert false, 'expected error for missing model directory'
	}
}

fn test_dflash_mlp_fp8_resolved_encoding_keys_and_mismatch_guard() {
	mut d := dflash.DFlashDrafter{}
	// Default encoding is INT8 and is resolved lazily (env is read once at load).
	assert d.mlp_fp8_encoding == .int8
	assert !d.mlp_fp8_encoding_resolved
	d.mlp_fp8_enabled = true
	d.mlp_fp8_encoding = .int8
	d.mlp_fp8_encoding_resolved = true
	d.graph_chain_ready[0][0] = true
	d.graph_chain_mlp_fp8[0][0] = true
	d.graph_chain_mlp_enc[0][0] = .int8
	d.graph_fused_chain_ok[3][1] = true
	d.graph_fused_chain_mlp_fp8[3][1] = true
	d.graph_fused_chain_mlp_enc[3][1] = .int8
	d.graph_tree_ready[1] = true
	d.graph_tree_mlp_fp8[1] = true
	d.graph_tree_mlp_enc[1] = .int8

	// Same encoding keeps every matching graph key intact.
	d.set_mlp_fp8_encoding(.int8) or { panic(err) }
	assert d.mlp_fp8_encoding == .int8
	assert d.graph_chain_ready[0][0]
	assert d.graph_fused_chain_ok[3][1]
	assert d.graph_tree_ready[1]

	// Changing the encoding invalidates every graph captured under the old one.
	d.set_mlp_fp8_encoding(.e4m3) or { panic(err) }
	assert d.mlp_fp8_encoding == .e4m3
	assert !d.graph_chain_ready[0][0]
	assert !d.graph_fused_chain_ok[3][1]
	assert !d.graph_tree_ready[1]

	// The enabled toggle compares encoding keys too, even for the same bool value.
	d.mlp_fp8_enabled = false
	d.graph_chain_ready[1][0] = true
	d.graph_chain_mlp_fp8[1][0] = false
	d.graph_chain_mlp_enc[1][0] = .int8
	d.set_mlp_fp8_enabled(false)
	assert !d.graph_chain_ready[1][0]

	// Quantized weights pin the encoding: changing it afterwards fails closed.
	d.mlp_fp8_weights_quantized = true
	d.mlp_fp8_weight_encoding = .e4m3
	mut rejected := false
	d.set_mlp_fp8_encoding(.int8) or { rejected = true }
	assert rejected
	assert d.mlp_fp8_encoding == .e4m3

	// Forward rejects a forward encoding that differs from the quantized weights.
	noop_lm := fn (_ voidptr, _ voidptr, _ int) ! {}
	mut fwd_rejected := false
	d.run_backbone_gpu(1, unsafe { nil }, noop_lm, false, false, unsafe { nil }) or {
		fwd_rejected = true
	}
	assert fwd_rejected
}

fn test_resolve_kv_page_size_boundary() {
	assert resolve_kv_page_size(0) == 256
	assert resolve_kv_page_size(-1) == 256
	assert resolve_kv_page_size(128) == 128
	assert resolve_kv_page_size(256) == 256
	check_kv_xfer_rc('export_kv_page_bytes', 'v_scales_e4m3 D2H', 0, 0) or {
		assert false, 'rc=0 must succeed: ${err}'
	}
	mut failed := false
	check_kv_xfer_rc('import_kv_page_bytes', 'page_fp16_slot memset', 2, 7) or {
		failed = err.msg().contains('import_kv_page_bytes')
			&& err.msg().contains('page_fp16_slot memset')
			&& err.msg().contains('layer 2')
			&& err.msg().contains('rc=7')
	}
	assert failed
}
