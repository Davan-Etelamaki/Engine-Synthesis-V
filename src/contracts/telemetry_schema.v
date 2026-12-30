// Strict closed-vocabulary telemetry schema validator for /v1/telemetry payloads.
// Rejects unknown top-level/nested keys, missing required fields, type mismatches,
// non-finite numbers, out-of-range values, and unknown enum tokens loudly.
module contracts

import json2
import math

pub enum TelemetryFieldType {
	t_int
	t_float
	t_bool
	t_string
	t_array
	t_object
}

pub struct TelemetrySchemaField {
pub:
	key         string
	typ         TelemetryFieldType
	required    bool
	nullable    bool
	enum_values []string
	min_f64     f64
	max_f64     f64
	has_bounds  bool
	children    []TelemetrySchemaField
}

pub struct TelemetrySchema {
pub:
	version string
	fields  []TelemetrySchemaField
}

// canonical_telemetry_schema defines the closed vocabulary matching /v1/telemetry.
pub fn canonical_telemetry_schema() TelemetrySchema {
	return TelemetrySchema{
		version: '1'
		fields:  [
			TelemetrySchemaField{ key: 'served_name', typ: .t_string, required: true },
			TelemetrySchemaField{ key: 'epoch', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
			TelemetrySchemaField{ key: 'active_slots', typ: .t_array, required: true },
			TelemetrySchemaField{ key: 'active_slot_count', typ: .t_int, required: true, min_f64: 0.0, max_f64: 65536.0, has_bounds: true },
			TelemetrySchemaField{ key: 'active_jobs', typ: .t_int, required: true, min_f64: 0.0, max_f64: 65536.0, has_bounds: true },
			TelemetrySchemaField{ key: 'sm_count', typ: .t_int, required: true, min_f64: 0.0, max_f64: 65536.0, has_bounds: true },
			TelemetrySchemaField{ key: 'prefill_jobs', typ: .t_int, required: true, min_f64: 0.0, max_f64: 65536.0, has_bounds: true },
			TelemetrySchemaField{ key: 'decode_jobs', typ: .t_int, required: true, min_f64: 0.0, max_f64: 65536.0, has_bounds: true },
			TelemetrySchemaField{ key: 'requests_total', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
			TelemetrySchemaField{ key: 'prompt_tokens_total', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
			TelemetrySchemaField{ key: 'completion_tokens_total', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
			TelemetrySchemaField{ key: 'last_decode_tps', typ: .t_float, required: true, min_f64: 0.0, max_f64: 1_000_000.0, has_bounds: true },
			TelemetrySchemaField{ key: 'last_prefill_tps', typ: .t_float, required: true, min_f64: 0.0, max_f64: 10_000_000.0, has_bounds: true },
			TelemetrySchemaField{ key: 'last_ttft_ms', typ: .t_float, required: true, min_f64: 0.0, max_f64: 86_400_000.0, has_bounds: true },
			TelemetrySchemaField{
				key:      'hardware'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'process_rss_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'rss_anon_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'rss_non_gc_anon_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'gc_heap_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'gc_free_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'gc_unmapped_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
				]
			},
			TelemetrySchemaField{
				key:      'kv_tiers'
				typ:      .t_object
				required: true
				children: [
					TelemetrySchemaField{ key: 'vram_pages_used', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100_000_000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'vram_pages_total', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100_000_000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'ram_pages', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100_000_000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'disk_pages', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100_000_000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'disk_tier_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'radix_prefix_hits', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'prefix_ram_hits', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'prefix_disk_hits', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'kv_vram_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'radix_index_bytes', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'evicted_pages', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'dropped_tokens', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'xpool_evictions', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'page_size', typ: .t_int, required: true, min_f64: 0.0, max_f64: 1_048_576.0, has_bounds: true },
					TelemetrySchemaField{ key: 'disk_encrypted', typ: .t_bool, required: true },
				]
			},
			TelemetrySchemaField{
				key:      'vision_encoder_cache'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'entries', typ: .t_int, required: true, min_f64: 0.0, max_f64: 1_000_000.0, has_bounds: true },
				]
			},
			TelemetrySchemaField{
				key:      'xgrammar_cache'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'hits', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'misses', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
				]
			},
			TelemetrySchemaField{
				key:      'buffer_pool'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'acquires', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'hits', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'releases', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'pooled', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
				]
			},
			TelemetrySchemaField{
				key:      'branch_memo'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'hits', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'misses', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'evictions', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'size', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
				]
			},
			TelemetrySchemaField{
				key:      'request_log'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'enabled', typ: .t_bool, required: true },
					TelemetrySchemaField{ key: 'written_count', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'rotation_count', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
				]
			},
			TelemetrySchemaField{
				key:      'expert_heat'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'top_k_count', typ: .t_int, required: true, min_f64: 0.0, max_f64: 4096.0, has_bounds: true },
					TelemetrySchemaField{ key: 'layer0_entropy', typ: .t_float, required: true, min_f64: 0.0, max_f64: 64.0, has_bounds: true },
					TelemetrySchemaField{ key: 'sampling_mode', typ: .t_string, required: true, enum_values: ['per_layer_d2h', 'layer0_eager_fallback', 'graph_replay_no_d2h', 'unavailable'] },
					TelemetrySchemaField{ key: 'qmc_mode', typ: .t_string, required: false },
				]
			},
			TelemetrySchemaField{ key: 'nvtx_folded', typ: .t_object, required: false },
			TelemetrySchemaField{
				key:      'nvml'
				typ:      .t_object
				required: false
				children: [
					TelemetrySchemaField{ key: 'available', typ: .t_bool, required: true },
					TelemetrySchemaField{ key: 'gated_reason', typ: .t_string, required: true },
					TelemetrySchemaField{ key: 'gpu_util_pct', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100.0, has_bounds: true },
					TelemetrySchemaField{ key: 'mem_util_pct', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100.0, has_bounds: true },
					TelemetrySchemaField{ key: 'temp_c', typ: .t_int, required: true, min_f64: 0.0, max_f64: 200.0, has_bounds: true },
					TelemetrySchemaField{ key: 'power_w', typ: .t_float, required: true, min_f64: 0.0, max_f64: 10000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'power_limit_w', typ: .t_float, required: true, min_f64: 0.0, max_f64: 10000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'sm_clock_mhz', typ: .t_int, required: true, min_f64: 0.0, max_f64: 10000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'vram_used_mib', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100_000_000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'vram_total_mib', typ: .t_int, required: true, min_f64: 0.0, max_f64: 100_000_000.0, has_bounds: true },
					TelemetrySchemaField{ key: 'throttle_mask', typ: .t_int, required: true, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'cuda_vram_used_bytes', typ: .t_int, required: false, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
					TelemetrySchemaField{ key: 'cuda_vram_total_bytes', typ: .t_int, required: false, min_f64: 0.0, max_f64: 9007199254740991.0, has_bounds: true },
				]
			},
			TelemetrySchemaField{ key: 'gpu_health', typ: .t_object, required: false, nullable: true },
			TelemetrySchemaField{ key: 'api_monitor', typ: .t_object, required: false },
			TelemetrySchemaField{
				key:      'ecu'
				typ:      .t_object
				required: true
				children: [
					TelemetrySchemaField{ key: 'mode', typ: .t_string, required: true, enum_values: ['full', 'auto', 'eco'] },
					TelemetrySchemaField{ key: 'throttle_level', typ: .t_int, required: true, min_f64: 0.0, max_f64: 16.0, has_bounds: true },
					TelemetrySchemaField{ key: 'target_max_batch', typ: .t_int, required: true, min_f64: 0.0, max_f64: 4096.0, has_bounds: true },
					TelemetrySchemaField{ key: 'chunk_size_scale', typ: .t_float, required: true, min_f64: 0.0, max_f64: 4.0, has_bounds: true },
					TelemetrySchemaField{ key: 'reason', typ: .t_string, required: true },
				]
			},
			TelemetrySchemaField{ key: 'shm_path', typ: .t_string, required: false },
			TelemetrySchemaField{ key: 'shm_ok', typ: .t_bool, required: false },
			TelemetrySchemaField{ key: 'recent_latency_max_ms', typ: .t_float, required: false, min_f64: 0.0, max_f64: 86_400_000.0, has_bounds: true },
			TelemetrySchemaField{ key: 'recent_latency_asap_window', typ: .t_int, required: false, min_f64: 0.0, max_f64: 65536.0, has_bounds: true },
			TelemetrySchemaField{ key: 'recent_latency_asap', typ: .t_array, required: false },
			TelemetrySchemaField{ key: 'recent_requests', typ: .t_array, required: false },
		]
	}
}

fn validate_telemetry_value(val json2.Any, f &TelemetrySchemaField, path string) ! {
	if val is json2.Null {
		if f.nullable {
			return
		}
		return error('telemetry_schema: field "${path}" cannot be null')
	}
	match f.typ {
		.t_int {
			num := match val {
				i64 { f64(val) }
				u64 { f64(val) }
				int { f64(val) }
				i8 { f64(val) }
				i16 { f64(val) }
				i32 { f64(val) }
				u8 { f64(val) }
				u16 { f64(val) }
				u32 { f64(val) }
				f64 {
					if math.is_nan(val) || math.is_inf(val, 0) || math.trunc(val) != val {
						return error('telemetry_schema: field "${path}" expected integer')
					}
					val
				}
				f32 {
					fv := f64(val)
					if math.is_nan(fv) || math.is_inf(fv, 0) || math.trunc(fv) != fv {
						return error('telemetry_schema: field "${path}" expected integer')
					}
					fv
				}
				else { return error('telemetry_schema: field "${path}" expected integer') }
			}
			if math.is_nan(num) || math.is_inf(num, 0) {
				return error('telemetry_schema: field "${path}" must be finite')
			}
			if f.has_bounds && (num < f.min_f64 || num > f.max_f64) {
				return error('telemetry_schema: field "${path}" value ${num} outside [${f.min_f64}, ${f.max_f64}]')
			}
		}
		.t_float {
			num := match val {
				f64 { val }
				f32 { f64(val) }
				i64 { f64(val) }
				u64 { f64(val) }
				int { f64(val) }
				i32 { f64(val) }
				u32 { f64(val) }
				else { return error('telemetry_schema: field "${path}" expected number') }
			}
			if math.is_nan(num) || math.is_inf(num, 0) {
				return error('telemetry_schema: field "${path}" must be finite')
			}
			if f.has_bounds && (num < f.min_f64 || num > f.max_f64) {
				return error('telemetry_schema: field "${path}" value ${num} outside [${f.min_f64}, ${f.max_f64}]')
			}
		}
		.t_bool {
			if val !is bool {
				return error('telemetry_schema: field "${path}" expected boolean')
			}
		}
		.t_string {
			if val !is string {
				return error('telemetry_schema: field "${path}" expected string')
			}
			sv := val as string
			if f.enum_values.len > 0 && sv !in f.enum_values {
				return error('telemetry_schema: field "${path}" invalid enum value "${sv}" (allowed: ${f.enum_values.join('|')})')
			}
		}
		.t_array {
			if val !is []json2.Any {
				return error('telemetry_schema: field "${path}" expected array')
			}
		}
		.t_object {
			if val !is map[string]json2.Any {
				return error('telemetry_schema: field "${path}" expected object')
			}
			if f.children.len > 0 {
				obj := val as map[string]json2.Any
				validate_telemetry_object(obj, f.children, path)!
			}
		}
	}
}

fn validate_telemetry_object(obj map[string]json2.Any, fields []TelemetrySchemaField, prefix string) ! {
	mut allowed := map[string]TelemetrySchemaField{}
	for f in fields {
		allowed[f.key] = f
	}
	for k, v in obj {
		f := allowed[k] or {
			full := if prefix.len > 0 { '${prefix}.${k}' } else { k }
			return error('telemetry_schema: unknown key "${full}"')
		}
		full := if prefix.len > 0 { '${prefix}.${k}' } else { k }
		validate_telemetry_value(v, &f, full)!
	}
	for f in fields {
		if f.required && f.key !in obj {
			full := if prefix.len > 0 { '${prefix}.${f.key}' } else { f.key }
			return error('telemetry_schema: missing required key "${full}"')
		}
	}
}

// validate_telemetry_json validates a JSON telemetry payload against a closed-vocabulary schema.
pub fn validate_telemetry_json(raw string, schema &TelemetrySchema) ! {
	if raw.trim_space().len == 0 {
		return error('telemetry_schema: empty JSON payload')
	}
	decoded := json2.decode[json2.Any](raw) or {
		return error('telemetry_schema: malformed JSON: ${err}')
	}
	if decoded !is map[string]json2.Any {
		return error('telemetry_schema: root payload must be a JSON object')
	}
	obj := decoded as map[string]json2.Any
	validate_telemetry_object(obj, schema.fields, '')!
}

// validate_canonical_telemetry_json validates against canonical_telemetry_schema().
pub fn validate_canonical_telemetry_json(raw string) ! {
	schema := canonical_telemetry_schema()
	validate_telemetry_json(raw, &schema)!
}
