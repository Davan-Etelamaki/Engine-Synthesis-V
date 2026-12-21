// Scope: Unit tests for JSON non-null string conversion and structured logger configuration.
// Targets: json_any_non_null_str, configure_structured_log.
// Invariants: Null maps to empty string; strings pass verbatim; format/level config applies cleanly under lock.
// Roofline: O(1) string/mutex configuration path.
module server

import config
import json2
import kv

fn test_json_any_non_null_str() {
	assert json_any_non_null_str(json2.Any(json2.Null{})) == ''
	assert json_any_non_null_str(json2.Any('hello')) == 'hello'
	assert json_any_non_null_str(json2.Any('')) == ''
	assert json_any_non_null_str(json2.Any(42)) == '42'
	assert json_any_non_null_str(json2.Any(true)) == 'true'
}

fn test_configure_structured_log_modes_and_levels() {
	mut box := unsafe { req_id_state_box }
	box.st.mu.@lock()
	orig_fmt := box.st.log_format
	orig_lvl := box.st.log_level
	orig_cfg := box.st.log_configured
	box.st.mu.unlock()
	defer {
		box.st.mu.@lock()
		box.st.log_format = orig_fmt
		box.st.log_level = orig_lvl
		box.st.log_configured = orig_cfg
		box.st.mu.unlock()
	}

	configure_structured_log('text', 'warn')
	box.st.mu.@lock()
	assert box.st.log_format == 'text'
	assert box.st.log_level == 2
	assert box.st.log_configured == true
	box.st.mu.unlock()

	// Emit with text format and verify formatted bracket tag.
	txt_line := log_structured_event(StructuredLogEvent{
		level:      'error'
		event:      'unit_probe'
		request_id: 'req-txt'
		method:     'GET'
		path:       '/health'
		status:     500
		latency_ms: 1.5
	})
	assert txt_line.contains('req-txt')
	assert !txt_line.starts_with('{')

	configure_structured_log('JSON', 'debug')
	box.st.mu.@lock()
	assert box.st.log_format == 'json'
	assert box.st.log_level == 0
	assert box.st.log_configured == true
	box.st.mu.unlock()

	json_line := log_structured_event(StructuredLogEvent{
		level:      'debug'
		event:      'unit_probe'
		request_id: 'req-json'
		method:     'GET'
		path:       '/health'
		status:     200
		latency_ms: 0.5
	})
	decoded := json2.decode[json2.Any](json_line) or { panic('expected valid JSON: ${err}') }
	m := decoded.as_map()
	assert (m['request_id'] or { json2.Any('') }).str() == 'req-json'
}

fn test_telemetry_snapshot_bus_escape_csprng_and_close() {
	mut bus := new_telemetry_snapshot_bus()
	assert bus.read() == none
	bus.publish(TelemetrySnapshot{
		used_pages:  3
		total_pages: 16
	})
	got := bus.read() or {
		assert false, 'expected published telemetry snapshot'
		return
	}
	assert got.used_pages == 3 && got.total_pages == 16

	assert prometheus_escape_label('plain-label') == 'plain-label'
	assert prometheus_escape_label('a\\b"c\nd') == 'a\\\\b\\"c\\nd'

	assert read_csprng_bytes(0).len == 0
	assert read_csprng_bytes(-5).len == 0
	rb := read_csprng_bytes(32)
	assert rb.len == 32
	mut non_zero := false
	for b in rb {
		if b != 0 {
			non_zero = true
			break
		}
	}
	assert non_zero

	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'snap-test'
	})
	mut pt := kv.new_page_table(8, 16, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{})
	defer {
		h.close_resources()
	}
	h.refresh_telemetry_snapshot()
	snap := h.get_telemetry_snapshot()
	assert snap.total_pages == 8
	assert snap.used_pages == 0
}
