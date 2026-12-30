// Scope: Strict closed-vocabulary validation of /v1/telemetry JSON payloads.
// Targets: canonical_telemetry_schema, validate_telemetry_json, validate_canonical_telemetry_json.
// Invariants: accepts valid full payloads and nullable gpu_health; rejects unknown keys, missing required keys, type mismatches, out-of-bounds numbers, and invalid enum tokens.
module contracts

fn valid_telemetry_sample() string {
	return '{' +
		'"served_name":"engine-synthesis",' +
		'"epoch":1,' +
		'"active_slots":[],' +
		'"active_slot_count":0,' +
		'"active_jobs":0,' +
		'"sm_count":188,' +
		'"prefill_jobs":0,' +
		'"decode_jobs":0,' +
		'"requests_total":5,' +
		'"prompt_tokens_total":120,' +
		'"completion_tokens_total":40,' +
		'"last_decode_tps":95.5,' +
		'"last_prefill_tps":1800.0,' +
		'"last_ttft_ms":12.3,' +
		'"hardware":{"process_rss_bytes":4096,"rss_anon_bytes":3072,"rss_non_gc_anon_bytes":2048,"gc_heap_bytes":1024,"gc_free_bytes":256,"gc_unmapped_bytes":512},' +
		'"kv_tiers":{"vram_pages_used":4,"vram_pages_total":64,"ram_pages":0,"disk_pages":0,"disk_tier_bytes":0,"radix_prefix_hits":2,"prefix_ram_hits":0,"prefix_disk_hits":0,"kv_vram_bytes":0,"radix_index_bytes":0,"evicted_pages":0,"dropped_tokens":0,"xpool_evictions":0,"page_size":256,"disk_encrypted":false},' +
		'"vision_encoder_cache":{"entries":0},' +
		'"xgrammar_cache":{"hits":1,"misses":0},' +
		'"buffer_pool":{"acquires":10,"hits":8,"releases":10,"pooled":2},' +
		'"branch_memo":{"hits":0,"misses":0,"evictions":0,"size":0},' +
		'"request_log":{"enabled":false,"written_count":0,"rotation_count":0},' +
		'"expert_heat":{"top_k_count":8,"layer0_entropy":1.25,"sampling_mode":"per_layer_d2h"},' +
		'"nvtx_folded":{},' +
		'"nvml":{"available":false,"gated_reason":"nvml_unavailable","gpu_util_pct":0,"mem_util_pct":0,"temp_c":0,"power_w":0.0,"power_limit_w":0.0,"sm_clock_mhz":0,"vram_used_mib":0,"vram_total_mib":0,"throttle_mask":0,"cuda_vram_used_bytes":0,"cuda_vram_total_bytes":0},' +
		'"gpu_health":null,' +
		'"api_monitor":{},' +
		'"ecu":{"mode":"auto","throttle_level":0,"target_max_batch":6,"chunk_size_scale":1.0,"reason":"ok"},' +
		'"shm_path":"esv_shm",' +
		'"shm_ok":true,' +
		'"recent_requests":[]' +
		'}'
}

fn test_canonical_telemetry_schema_accepts_valid_payload() {
	validate_canonical_telemetry_json(valid_telemetry_sample()) or {
		panic('expected valid telemetry payload to pass: ${err}')
	}
	// Non-null gpu_health object is also valid.
	with_gh := valid_telemetry_sample().replace('"gpu_health":null', '"gpu_health":{"healthy":true}')
	validate_canonical_telemetry_json(with_gh) or {
		panic('expected valid gpu_health object to pass: ${err}')
	}
}

fn test_canonical_telemetry_schema_sabotage_rejects_violations() {
	base := valid_telemetry_sample()
	cases := [
		// Empty and malformed JSON
		'',
		'[]',
		'{bad',
		// Unknown top-level key
		base.replace('"epoch":1,', '"epoch":1,"unexpected_key":123,'),
		// Unknown nested key
		base.replace('"disk_encrypted":false}', '"disk_encrypted":false,"rogue_tier":1}'),
		// Hardware missing required child, unknown child, and negative value
		base.replace(',"gc_unmapped_bytes":512', ''),
		base.replace('"gc_unmapped_bytes":512}', '"gc_unmapped_bytes":512,"extra_hw":1}'),
		base.replace('"rss_non_gc_anon_bytes":2048', '"rss_non_gc_anon_bytes":-1'),
		// Invalid sampling_mode enum
		base.replace('"sampling_mode":"per_layer_d2h"', '"sampling_mode":"fake_mode"'),
		// Negative sm_count
		base.replace('"sm_count":188', '"sm_count":-1'),
		// Missing required top-level key
		base.replace('"served_name":"engine-synthesis",', ''),
		// Missing required nested key
		base.replace('"reason":"ok"', ''),
		// Invalid enum value
		base.replace('"mode":"auto"', '"mode":"turbo"'),
		// Type mismatch (string instead of int, int instead of bool, float instead of int)
		base.replace('"active_jobs":0', '"active_jobs":"0"'),
		base.replace('"shm_ok":true', '"shm_ok":1'),
		base.replace('"epoch":1,', '"epoch":1.5,'),
		// Negative out-of-bounds value
		base.replace('"last_decode_tps":95.5', '"last_decode_tps":-0.1'),
		// Null on non-nullable required field
		base.replace('"served_name":"engine-synthesis"', '"served_name":null'),
	]
	for bad in cases {
		if _ := validate_canonical_telemetry_json(bad) {
			assert false, 'expected telemetry validator to reject payload: ${bad}'
		}
	}
}

fn test_direct_canonical_schema_and_validate_telemetry_json() {
	schema := canonical_telemetry_schema()
	assert schema.version == '1'
	assert schema.fields.len >= 12
	mut saw_served := false
	mut saw_kv_tiers := false
	mut saw_ecu := false
	for f in schema.fields {
		if f.key == 'served_name' && f.required && f.typ == .t_string {
			saw_served = true
		} else if f.key == 'kv_tiers' && f.required && f.typ == .t_object && f.children.len >= 8 {
			saw_kv_tiers = true
		} else if f.key == 'ecu' && f.required && f.typ == .t_object && f.children.len >= 5 {
			saw_ecu = true
		}
	}
	assert saw_served && saw_kv_tiers && saw_ecu

	// Direct validate_telemetry_json positive check against canonical schema.
	validate_telemetry_json(valid_telemetry_sample(), &schema) or {
		panic('expected validate_telemetry_json(canonical) to pass: ${err}')
	}

	// Custom closed schema: positive + sabotage checks.
	custom := TelemetrySchema{
		version: '1'
		fields:  [
			TelemetrySchemaField{ key: 'mode', typ: .t_string, required: true, enum_values: ['on', 'off'] },
			TelemetrySchemaField{ key: 'ratio', typ: .t_float, required: true, min_f64: 0.0, max_f64: 1.0, has_bounds: true },
		]
	}
	validate_telemetry_json('{"mode":"on","ratio":0.5}', &custom) or {
		panic('expected custom schema payload to pass: ${err}')
	}
	for bad in [
		'{"mode":"on","ratio":0.5,"extra":1}',
		'{"mode":"on"}',
		'{"mode":"maybe","ratio":0.5}',
		'{"mode":"on","ratio":1.5}',
	] {
		if _ := validate_telemetry_json(bad, &custom) {
			assert false, 'expected custom validate_telemetry_json to reject: ${bad}'
		}
	}
}
