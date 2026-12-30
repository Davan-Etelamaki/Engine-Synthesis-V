// Bounded API monitor ring buffer with credential/secret header redaction.
// Extracted from ui_desktop_tui.v so L5 server.infra depends only on L1 sys.
module telemetry

import strings
import sync

fn escape_api_monitor_json(s string) string {
	return s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
}

pub struct ApiMonitorRecord {
pub:
	request_id string
	method     string
	path       string
	status     int
	latency_ms f64
	tokens     int
	ts_unix    i64
	headers    map[string]string
}

pub struct ApiMonitorRing {
mut:
	mu   &sync.Mutex = sync.new_mutex()
	head int
pub mut:
	capacity int = 128
	records  []ApiMonitorRecord
	dropped  u64
}

pub fn new_api_monitor_ring(capacity int) ApiMonitorRing {
	cap := if capacity > 0 { capacity } else { 128 }
	return ApiMonitorRing{
		mu:       sync.new_mutex()
		capacity: cap
		records:  []ApiMonitorRecord{cap: cap}
	}
}

pub fn sanitize_monitor_headers(raw map[string]string) map[string]string {
	if raw.len == 0 {
		return raw
	}
	mut clean := map[string]string{}
	for k, v in raw {
		kl := k.to_lower().trim_space()
		if kl in ['authorization', 'cookie', 'set-cookie', 'x-api-key', 'proxy-authorization', 'x-metrics-token'] {
			clean[k] = '[REDACTED]'
		} else {
			clean[k] = v
		}
	}
	return clean
}

pub fn (mut r ApiMonitorRing) record(rec ApiMonitorRecord) {
	sanitized := ApiMonitorRecord{
		request_id: rec.request_id
		method:     rec.method
		path:       rec.path
		status:     rec.status
		latency_ms: rec.latency_ms
		tokens:     rec.tokens
		ts_unix:    rec.ts_unix
		headers:    sanitize_monitor_headers(rec.headers)
	}
	mut mu := r.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
	cap := if r.capacity > 0 { r.capacity } else { 128 }
	r.capacity = cap
	if r.records.len < cap {
		r.records << sanitized
		return
	}
	idx := if r.head >= 0 && r.head < r.records.len { r.head } else { 0 }
	r.records[idx] = sanitized
	r.head = (idx + 1) % r.records.len
	r.dropped++
}

pub fn (r &ApiMonitorRing) to_json() string {
	mut mu := r.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
	mut sb := strings.new_builder(256)
	sb.write_string('{"capacity":${r.capacity},"dropped":${r.dropped},"records":[')
	n := r.records.len
	start := if n > 0 && n >= r.capacity && r.head >= 0 && r.head < n { r.head } else { 0 }
	for i := 0; i < n; i++ {
		if i > 0 {
			sb.write_u8(`,`)
		}
		rec := r.records[(start + i) % n]
		sb.write_string('{"id":"${escape_api_monitor_json(rec.request_id)}","method":"${escape_api_monitor_json(rec.method)}","path":"${escape_api_monitor_json(rec.path)}","status":${rec.status},"latency_ms":${rec.latency_ms:.2f},"tokens":${rec.tokens},"ts":${rec.ts_unix}}')
	}
	sb.write_string(']}')
	return sb.str()
}
