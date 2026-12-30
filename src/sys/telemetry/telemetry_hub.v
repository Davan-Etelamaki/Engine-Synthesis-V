module telemetry

import math
import os
import strings
import sync
import sync.stdatomic
import sys

// D10-05: Multi-node telemetry/replay/alert hub, OTLP JSON exporter, Grafana bundle,
// RAPL+NVML /power efficiency, live /experts MoE heatmap, ptrace-free stack_sampler,
// and persistent atomic usage.json ledger.

pub struct NodeTelemetrySample {
pub:
	node_id      string
	ts_unix      i64
	tps          f64
	vram_pct     f64
	kv_util_pct  f64
	gpu_temp_c   int
	power_watts  f64
	active_reqs  int
}

pub struct AlertRule {
pub:
	name       string
	metric     string // 'gpu_temp_c' | 'vram_pct' | 'kv_util_pct' | 'tps_min'
	threshold  f64
	cooldown_s i64 = 60
	severity   string = 'warning'
}

pub struct AlertEvent {
pub:
	rule_name string
	node_id   string
	metric    string
	value     f64
	threshold f64
	severity  string
	ts_unix   i64
}

pub const telemetry_hub_default_max_alerts = 1024

pub struct TelemetryHub {
mut:
	mu &sync.Mutex = sync.new_mutex()
pub mut:
	max_samples int = 1024
	max_alerts  int = telemetry_hub_default_max_alerts
	samples     []NodeTelemetrySample
	rules       []AlertRule
	last_fired  map[string]i64
	alerts      []AlertEvent
}

pub fn new_telemetry_hub(max_samples int, rules []AlertRule) TelemetryHub {
	cap := if max_samples > 0 { max_samples } else { 1024 }
	return TelemetryHub{
		mu:          sync.new_mutex()
		max_samples: cap
		max_alerts:  telemetry_hub_default_max_alerts
		samples:     []NodeTelemetrySample{cap: cap}
		rules:       rules
		last_fired:  map[string]i64{}
		alerts:      []AlertEvent{}
	}
}

pub fn (mut h TelemetryHub) ingest(s NodeTelemetrySample) []AlertEvent {
	mut mu := h.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
	if h.samples.len >= h.max_samples {
		h.samples.delete(0)
	}
	h.samples << s
	mut fired_now := []AlertEvent{}
	for rule in h.rules {
		val, triggered := evaluate_alert_rule(rule, s)
		if !triggered {
			continue
		}
		key := '${rule.name}@${s.node_id}'
		if prev_ts := h.last_fired[key] {
			if s.ts_unix - prev_ts < rule.cooldown_s {
				continue
			}
		}
		if key !in h.last_fired && h.last_fired.len >= 4096 {
			mut oldest_k := ''
			mut oldest_ts := i64(0x7fffffffffffffff)
			for lk, lts in h.last_fired {
				if oldest_k.len == 0 || lts < oldest_ts {
					oldest_k = lk
					oldest_ts = lts
				}
			}
			if oldest_k.len > 0 {
				h.last_fired.delete(oldest_k)
			}
		}
		h.last_fired[key] = s.ts_unix
		ev := AlertEvent{
			rule_name: rule.name
			node_id:   s.node_id
			metric:    rule.metric
			value:     val
			threshold: rule.threshold
			severity:  rule.severity
			ts_unix:   s.ts_unix
		}
		max_a := if h.max_alerts > 0 { h.max_alerts } else { telemetry_hub_default_max_alerts }
		for h.alerts.len >= max_a {
			h.alerts.delete(0)
		}
		h.alerts << ev
		fired_now << ev
	}
	return fired_now
}

fn evaluate_alert_rule(rule AlertRule, s NodeTelemetrySample) (f64, bool) {
	return match rule.metric {
		'gpu_temp_c' { f64(s.gpu_temp_c), f64(s.gpu_temp_c) >= rule.threshold }
		'vram_pct' { s.vram_pct, s.vram_pct >= rule.threshold }
		'kv_util_pct' { s.kv_util_pct, s.kv_util_pct >= rule.threshold }
		'tps_min' { s.tps, s.tps <= rule.threshold }
		else { 0.0, false }
	}
}

pub fn (h &TelemetryHub) replay_node(node_id string, since_ts i64) []NodeTelemetrySample {
	mut mu := h.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
	mut out := []NodeTelemetrySample{}
	for s in h.samples {
		if s.node_id == node_id && s.ts_unix >= since_ts {
			out << s
		}
	}
	return out
}

pub struct OtlpSpan {
pub:
	trace_id       string // 32 hex chars
	span_id        string // 16 hex chars
	name           string
	start_unix_ns  i64
	end_unix_ns    i64
	status_ok      bool = true
}

pub fn is_valid_hex_id(s string, expected_len int) bool {
	if s.len != expected_len {
		return false
	}
	mut all_zero := true
	for ch in s {
		is_hex := (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`) || (ch >= `A` && ch <= `F`)
		if !is_hex {
			return false
		}
		if ch != `0` {
			all_zero = false
		}
	}
	return !all_zero
}

pub fn format_otlp_json_batch(spans []OtlpSpan, service_name string) !string {
	mut sb := strings.new_builder(256)
	sb.write_string('{"resourceSpans":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"${escape_hub_json(service_name)}"}}]},"scopeSpans":[{"scope":{"name":"engine-synthesis-v"},"spans":[' )
	for i, sp in spans {
		if !is_valid_hex_id(sp.trace_id, 32) {
			return error('invalid OTLP trace_id: ${sp.trace_id}')
		}
		if !is_valid_hex_id(sp.span_id, 16) {
			return error('invalid OTLP span_id: ${sp.span_id}')
		}
		if sp.end_unix_ns < sp.start_unix_ns {
			return error('OTLP span end_unix_ns < start_unix_ns')
		}
		if i > 0 {
			sb.write_u8(`,`)
		}
		code := if sp.status_ok { 1 } else { 2 }
		sb.write_string('{"traceId":"${sp.trace_id}","spanId":"${sp.span_id}","name":"${escape_hub_json(sp.name)}","startTimeUnixNano":"${sp.start_unix_ns}","endTimeUnixNano":"${sp.end_unix_ns}","status":{"code":${code}}}')
	}
	sb.write_string(']}]}]}')
	return sb.str()
}

pub struct PowerSample {
pub:
	nvml_gpu_watts  f64
	rapl_pkg_watts  f64
	rapl_dram_watts f64
}

pub struct PowerEfficiencyReport {
pub:
	total_watts    f64
	tokens_per_sec f64
	joules_per_tok f64
	tok_per_watt   f64
}

pub fn compute_power_efficiency(s PowerSample, tokens_per_sec f64) PowerEfficiencyReport {
	gpu := if s.nvml_gpu_watts > 0.0 { s.nvml_gpu_watts } else { 0.0 }
	pkg := if s.rapl_pkg_watts > 0.0 { s.rapl_pkg_watts } else { 0.0 }
	dram := if s.rapl_dram_watts > 0.0 { s.rapl_dram_watts } else { 0.0 }
	total := gpu + pkg + dram
	tps := if tokens_per_sec > 0.0 { tokens_per_sec } else { 0.0 }
	jpt := if tps > 0.0 { total / tps } else { 0.0 }
	tpw := if total > 0.0 { tps / total } else { 0.0 }
	return PowerEfficiencyReport{
		total_watts:    total
		tokens_per_sec: tps
		joules_per_tok: jpt
		tok_per_watt:   tpw
	}
}

pub struct ExpertHeatmap {
mut:
	mu          sync.Mutex
	version_seq u64
pub mut:
	num_layers  int
	num_experts int
	counts      []u64
}

pub fn new_expert_heatmap(num_layers int, num_experts int) ExpertHeatmap {
	nl := if num_layers > 0 { num_layers } else { 1 }
	ne := if num_experts > 0 { num_experts } else { 1 }
	return ExpertHeatmap{
		num_layers:  nl
		num_experts: ne
		counts:      []u64{len: nl * ne}
	}
}

pub fn (mut h ExpertHeatmap) record_route(layer int, expert int, count u64) bool {
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	if layer < 0 || layer >= h.num_layers || expert < 0 || expert >= h.num_experts {
		return false
	}
	h.counts[layer * h.num_experts + expert] += count
	stdatomic.add_u64(&h.version_seq, 1)
	return true
}

pub fn (h &ExpertHeatmap) version() u64 {
	return stdatomic.load_u64(&h.version_seq)
}

pub fn (h &ExpertHeatmap) layer_imbalance_ratio(layer int) f64 {
	mut m := unsafe { h }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	if layer < 0 || layer >= h.num_layers || h.num_experts <= 0 {
		return 0.0
	}
	base := layer * h.num_experts
	mut sum := u64(0)
	mut max_c := u64(0)
	for e := 0; e < h.num_experts; e++ {
		c := h.counts[base + e]
		sum += c
		if c > max_c {
			max_c = c
		}
	}
	if sum == 0 {
		return 1.0
	}
	mean := f64(sum) / f64(h.num_experts)
	return f64(max_c) / mean
}

pub fn (h &ExpertHeatmap) layer_entropy_norm(layer int) f64 {
	mut m := unsafe { h }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	if layer < 0 || layer >= h.num_layers || h.num_experts <= 1 {
		return 0.0
	}
	base := layer * h.num_experts
	mut sum := u64(0)
	for e := 0; e < h.num_experts; e++ {
		sum += h.counts[base + e]
	}
	if sum == 0 {
		return 0.0
	}
	mut ent := 0.0
	for e := 0; e < h.num_experts; e++ {
		c := h.counts[base + e]
		if c > 0 {
			p := f64(c) / f64(sum)
			ent -= p * math.log(p)
		}
	}
	return ent / math.log(f64(h.num_experts))
}

pub struct StackFrameSample {
pub:
	frames []string
	weight u64 = 1
}

pub fn fold_stack_samples(samples []StackFrameSample) map[string]u64 {
	mut folded := map[string]u64{}
	for s in samples {
		if s.frames.len == 0 || s.weight == 0 {
			continue
		}
		key := s.frames.join(';')
		folded[key] = folded[key] + s.weight
	}
	return folded
}

pub struct UsageLedger {
pub mut:
	prompt_tokens     u64
	completion_tokens u64
	cached_tokens     u64
	requests          u64
	uptime_s          u64
}

pub fn persist_usage_json(path string, u UsageLedger) ! {
	if path.len == 0 {
		return error('empty usage.json path')
	}
	payload := '{"prompt_tokens":${u.prompt_tokens},"completion_tokens":${u.completion_tokens},"cached_tokens":${u.cached_tokens},"requests":${u.requests},"uptime_s":${u.uptime_s}}\n'
	sys.write_atomic_exclusive(path, payload.bytes(), 'telemetry_hub.usage_json')!
}

pub fn load_usage_json(path string) !UsageLedger {
	raw := os.read_file(path)!
	return UsageLedger{
		prompt_tokens:     extract_u64_field(raw, 'prompt_tokens')
		completion_tokens: extract_u64_field(raw, 'completion_tokens')
		cached_tokens:     extract_u64_field(raw, 'cached_tokens')
		requests:          extract_u64_field(raw, 'requests')
		uptime_s:          extract_u64_field(raw, 'uptime_s')
	}
}

pub fn generate_grafana_dashboard_json(service_name string) string {
	sn := escape_hub_json(service_name)
	return '{"title":"${sn} Observability","schemaVersion":39,"panels":[{"id":1,"type":"timeseries","title":"Decode TPS","targets":[{"expr":"es_decode_tps"}]},{"id":2,"type":"gauge","title":"VRAM Utilization","targets":[{"expr":"es_vram_util_pct"}]},{"id":3,"type":"timeseries","title":"Power (NVML+RAPL)","targets":[{"expr":"es_power_watts"}]}]}'
}

fn extract_u64_field(raw string, key string) u64 {
	pat := '"${key}":'
	idx := raw.index(pat) or { return 0 }
	rest := raw[idx + pat.len..].trim_space()
	mut end := 0
	for end < rest.len && rest[end] >= `0` && rest[end] <= `9` {
		end++
	}
	if end == 0 {
		return 0
	}
	return rest[..end].u64()
}

fn escape_hub_json(s string) string {
	mut sb := strings.new_builder(s.len + 8)
	for ch in s {
		match ch {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else { sb.write_u8(ch) }
		}
	}
	return sb.str()
}
