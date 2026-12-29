// Scope: Unit tests for lifted pure L0 server domain DTOs, enums, constants, and helpers.
// Targets: SamplerParams, normalize_sampler_params, resolve_effective_sampling, effort_to_budget_tokens,
//          effective_answer_token_limit, verify_rejected_optimizations_off, validate_media_role,
//          plan_leave_out_oldest_images, split_bled_call_id_suffix, repair_latex_json_escapes, ArchFamily.
// Invariants: NaN/Inf/negative clamping, role fail-closed rejection, eviction ordering, and LaTeX escape repair.
module contracts

import math

struct FakeSecretScrubber {
mut:
	items []string
}

fn (f &FakeSecretScrubber) scrub(text string) string {
	mut out := text
	for s in f.items {
		out = out.replace(s, '[REDACTED]')
	}
	return out
}

fn (mut f FakeSecretScrubber) remember_secret(secret string) {
	f.items << secret
}

fn test_normalize_sampler_params_clamps_invalid_values() {
	raw := SamplerParams{
		temperature:        f32(math.nan())
		top_p:              f32(1.5)
		top_k:              -7
		min_p:              f32(-0.3)
		repetition_penalty: f32(math.inf(1))
		presence_penalty:   f32(math.nan())
		frequency_penalty:  f32(math.inf(-1))
		max_tokens:         0
	}
	got := normalize_sampler_params(raw)
	assert math.abs(f64(got.temperature) - 0.8) < 1e-6
	assert math.abs(f64(got.top_p) - 1.0) < 1e-6
	assert got.top_k == 0
	assert math.abs(f64(got.min_p) - 0.0) < 1e-6
	assert math.abs(f64(got.repetition_penalty) - 1.0) < 1e-6
	assert math.abs(f64(got.presence_penalty) - 0.0) < 1e-6
	assert math.abs(f64(got.frequency_penalty) - 0.0) < 1e-6
	assert got.max_tokens == 1
	assert normalize_sampler_params(SamplerParams{
		temperature: -2.0
		min_p:       2.0
		max_tokens:  64
	}).temperature == 0.0
	assert normalize_sampler_params(SamplerParams{
		min_p:      2.0
		max_tokens: 64
	}).min_p == 1.0
}

fn test_resolve_effective_sampling_and_policy_helpers() {
	eff := resolve_effective_sampling(SamplerParams{
		temperature: 0.25
		max_tokens:  512
	}, true, false, false, false, 'qwen4-exp', false, SamplerParams{})
	assert math.abs(f64(eff.temperature) - 0.25) < 1e-6
	assert math.abs(f64(eff.top_p) - 0.95) < 1e-6
	assert eff.top_k == 20
	assert eff.max_tokens == 512

	forced := resolve_effective_sampling(SamplerParams{
		temperature: 0.25
	}, true, false, false, false, 'qwen4-exp', true, SamplerParams{
		temperature: 0.9
		top_k:       12
		max_tokens:  128
	})
	assert math.abs(f64(forced.temperature) - 0.9) < 1e-6
	assert forced.top_k == 12
	assert forced.max_tokens == 128

	b_none, ok_none := effort_to_budget_tokens('none')
	assert ok_none && b_none == 0
	b_high, ok_high := effort_to_budget_tokens('HIGH')
	assert ok_high && b_high == 12288
	b_bad, ok_bad := effort_to_budget_tokens('bogus')
	assert !ok_bad && b_bad == -1

	assert effective_answer_token_limit(4096, 1024) == 3072
	assert effective_answer_token_limit(100, 200) == 0
	assert verify_rejected_optimizations_off(-1.0, '')
	assert verify_rejected_optimizations_off(1.0, '  ')
	assert !verify_rejected_optimizations_off(0.7, '')
	assert !verify_rejected_optimizations_off(-1.0, '0.9')

	cfg := LoopLatentConfig{
		share_base_kv: true
	}
	assert !cfg.should_reuse_base_kv(0)
	assert cfg.should_reuse_base_kv(1)
}

fn test_media_role_and_leave_out_oldest_images() {
	validate_media_role(' User ') or { assert false }
	mut failed := false
	validate_media_role('assistant') or { failed = true }
	assert failed

	plan := plan_leave_out_oldest_images([
		ImageEvictionEntry{
			index:      0
			num_tokens: 100
			pinned:     true
		},
		ImageEvictionEntry{
			index:      1
			num_tokens: 200
			pinned:     false
		},
		ImageEvictionEntry{
			index:      2
			num_tokens: 150
			pinned:     false
		},
	], 2, 300)
	assert plan.evicted_indices == [1]
	assert plan.kept_indices == [0, 2]
	assert plan.kept_tokens == 250
	assert plan.evicted_tokens == 200
}

fn test_split_bled_call_id_suffix_and_repair_latex() {
	known := ['inspect_result', 'run_diffusion_edit']
	n1, id1 := split_bled_call_id_suffix('inspect_resultorec00000019', known)
	assert n1 == 'inspect_result' && id1 == 'c00000019'
	n2, id2 := split_bled_call_id_suffix('run_diffusion_edit_yu00000011', known)
	assert n2 == 'run_diffusion_edit' && id2 == 'yu00000011'
	n3, id3 := split_bled_call_id_suffix('unknown_toolc00000019', known)
	assert n3 == 'unknown_toolc00000019' && id3 == ''
	n4, id4 := split_bled_call_id_suffix('inspect_result', known)
	assert n4 == 'inspect_result' && id4 == ''

	repaired := repair_latex_json_escapes(r'{"expr":"\frac{1}{2} + \alpha\n","hex":"\u0041"}')
	assert repaired == r'{"expr":"\\frac{1}{2} + \\alpha\n","hex":"\u0041"}'
	assert repair_latex_json_escapes(r'{"ok":"\\frac{1}{2}"}') == r'{"ok":"\\frac{1}{2}"}'
}

fn test_lifted_enums_consts_and_port_interface_binding() {
	assert default_scrubber_max_secrets == 500
	assert default_scrubber_min_secret_len == 6
	assert eg2_mrl_dims == [128, 256, 512, 768]
	assert dflash_max_batch == 8
	assert guest_mode_max_spill_bytes == u64(90) * 1024 * 1024
	assert max_http_image_bytes == 32 * 1024 * 1024
	assert ArchFamily.qwen4_exp != ArchFamily.nemochonk
	tf := TemplateField{
		const_value: 'v1'
	}
	assert tf.is_const()

	mut fake := &FakeSecretScrubber{}
	mut port := SecretScrubberPort(fake)
	port.remember_secret('tok_secret_123')
	assert port.scrub('hdr tok_secret_123 ok') == 'hdr [REDACTED] ok'
	zero_snap := DFlashMetricsSnapshot{}
	assert zero_snap.total_drafts == 0 && zero_snap.trimmed_tokens == 0
		&& zero_snap.ctx_kv_appends == 0 && zero_snap.draft_short_vocab == 0
		&& zero_snap.total_block2_chains == 0 && zero_snap.total_draft_us == 0.0
	snap := DFlashMetricsSnapshot{
		total_drafts:        10
		trimmed_tokens:      3
		ctx_kv_appends:      7
		draft_short_vocab:   32000
		total_block2_chains: 4
		total_draft_us:      125.5
	}
	assert snap.total_drafts == 10 && snap.trimmed_tokens == 3 && snap.ctx_kv_appends == 7
		&& snap.draft_short_vocab == 32000 && snap.total_block2_chains == 4
		&& math.abs(snap.total_draft_us - 125.5) < 1e-6

	csr_fn := CsrSearchBackendFn(fn (q string, passages []string, top_k int, dim int) (string, bool) {
		return '${q}:${passages.len}:${top_k}:${dim}', true
	})
	csr_res, csr_ok := csr_fn('find', ['a', 'b'], 2, 256)
	assert csr_ok && csr_res == 'find:2:2:256'

	cog_hooks := CognitionProtocolHooks{}
	assert cog_hooks.evaluate_lexical_consensus == unsafe { nil }
	assert cog_hooks.select_best_candidate_quorum_or_mbr == unsafe { nil }
	assert cog_hooks.json_object_gbnf_src == unsafe { nil }
	assert cog_hooks.estimate_image_tokens_from_url == unsafe { nil }
	assert cog_hooks.split_tool_media_to_synthetic_user == unsafe { nil }

	comp_hooks := CompactionOpsHooks{}
	assert comp_hooks.apply_watermark_compaction == unsafe { nil }
	assert comp_hooks.compact_stale_reasoning_210k == unsafe { nil }
	assert comp_hooks.plan_overflow_recovery == unsafe { nil }
	assert comp_hooks.clear_global_mask_cache == unsafe { nil }
	env := GrammarValidationError{
		code:    'bad'
		param:   'schema'
		message: 'line1\n"q"'
	}.format_error_envelope()
	assert env == '{"error":{"type":"invalid_request_error","code":"bad","param":"schema","message":"line1\\n\\"q\\""}}'
}
