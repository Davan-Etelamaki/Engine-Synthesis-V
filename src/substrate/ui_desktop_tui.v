module substrate

import math
import strings

// Full-featured Chat/Playground/Monitor Web UI + Memory Map + Desktop/Agent Launcher.
// Interactive terminal TUI launcher & live monitor (ANSI sparklines + 24-bit Sixel).

pub struct UiBundleConfig {
pub:
	offline_katex    bool   = true
	indexeddb_store  bool   = true
	code_preview     bool   = true
	svelte_fleet_ui  bool   = true
	memory_map       bool   = true
	api_monitor      bool   = true
	locale           string = 'en'
	api_base_url     string = 'http://127.0.0.1:8888'
	served_model     string = 'engine-synthesis'
	desktop_app_name string = 'EngineSynthesisDesktop'
}

pub struct MemoryMapRegion {
pub:
	name       string
	mb         f64
	x_norm     f64
	width_norm f64
	color_hex  string
	overflow   bool
}

// Computes normalized [0.0, 1.0] non-overlapping horizontal regions for the interactive
// Canvas Memory Map. Guarantees sum(width_norm) <= 1.0 + 1e-9 and non-overlapping layout.
pub fn compute_memory_map_layout(vram_total_mb f64, weights_mb f64, kv_mb f64, activations_mb f64, overhead_mb f64) []MemoryMapRegion {
	if vram_total_mb <= 0.0 {
		return []MemoryMapRegion{}
	}
	w := if weights_mb > 0.0 { weights_mb } else { 0.0 }
	k := if kv_mb > 0.0 { kv_mb } else { 0.0 }
	a := if activations_mb > 0.0 { activations_mb } else { 0.0 }
	o := if overhead_mb > 0.0 { overhead_mb } else { 0.0 }

	used := w + k + a + o
	overflow := used > vram_total_mb
	denom := if overflow { used } else { vram_total_mb }

	names := ['weights', 'kv_cache', 'activations', 'overhead']
	vals := [w, k, a, o]
	colors := ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']

	mut regions := []MemoryMapRegion{cap: 5}
	mut cursor := 0.0
	for i := 0; i < names.len; i++ {
		if vals[i] <= 0.0 {
			continue
		}
		wn := vals[i] / denom
		regions << MemoryMapRegion{
			name:       names[i]
			mb:         vals[i]
			x_norm:     cursor
			width_norm: wn
			color_hex:  colors[i]
			overflow:   overflow
		}
		cursor += wn
	}
	if !overflow && vram_total_mb > used {
		free_mb := vram_total_mb - used
		wn := free_mb / denom
		regions << MemoryMapRegion{
			name:       'free'
			mb:         free_mb
			x_norm:     cursor
			width_norm: wn
			color_hex:  '#334155'
			overflow:   false
		}
	}
	return regions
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
pub mut:
	capacity int = 128
	records  []ApiMonitorRecord
	dropped  u64
}

pub fn new_api_monitor_ring(capacity int) ApiMonitorRing {
	cap := if capacity > 0 { capacity } else { 128 }
	return ApiMonitorRing{
		capacity: cap
		records:  []ApiMonitorRecord{cap: cap}
	}
}

pub fn sanitize_monitor_headers(raw map[string]string) map[string]string {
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
	if r.records.len >= r.capacity {
		r.records.delete(0)
		r.dropped++
	}
	r.records << sanitized
}

pub fn (r &ApiMonitorRing) to_json() string {
	mut sb := strings.new_builder(256)
	sb.write_string('{"capacity":${r.capacity},"dropped":${r.dropped},"records":[')
	for i, rec in r.records {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('{"id":"${escape_ui_json(rec.request_id)}","method":"${escape_ui_json(rec.method)}","path":"${escape_ui_json(rec.path)}","status":${rec.status},"latency_ms":${rec.latency_ms:.2f},"tokens":${rec.tokens},"ts":${rec.ts_unix}}')
	}
	sb.write_string(']}')
	return sb.str()
}

pub fn i18n_lookup(locale string, key string) string {
	loc := locale.trim_space().to_lower()
	table_en := {
		'ui.title':       'Engine Synthesis Playground'
		'ui.send':        'Send'
		'ui.stop':        'Stop'
		'ui.memmap':      'Memory Map'
		'ui.monitor':     'API Monitor'
		'ui.status.live': 'Live'
	}
	table_es := {
		'ui.title':       'Laboratorio Engine Synthesis'
		'ui.send':        'Enviar'
		'ui.stop':        'Detener'
		'ui.memmap':      'Mapa de Memoria'
		'ui.monitor':     'Monitor de API'
		'ui.status.live': 'En linea'
	}
	table_de := {
		'ui.title':       'Engine Synthesis Spielplatz'
		'ui.send':        'Senden'
		'ui.stop':        'Stopp'
		'ui.memmap':      'Speicherkarte'
		'ui.monitor':     'API-Monitor'
		'ui.status.live': 'Aktiv'
	}
	table_fr := {
		'ui.title':       'Atelier Engine Synthesis'
		'ui.send':        'Envoyer'
		'ui.stop':        'Arreter'
		'ui.memmap':      'Carte Memoire'
		'ui.monitor':     'Moniteur API'
		'ui.status.live': 'Actif'
	}
	table_ja := {
		'ui.title':       'Engine Synthesis Playground (JA)'
		'ui.send':        'Send (JA)'
		'ui.stop':        'Stop (JA)'
		'ui.memmap':      'Memory Map (JA)'
		'ui.monitor':     'API Monitor (JA)'
		'ui.status.live': 'Online (JA)'
	}
	selected := match loc {
		'es' { table_es }
		'de' { table_de }
		'fr' { table_fr }
		'ja' { table_ja }
		else { table_en }
	}
	if v := selected[key] {
		return v
	}
	if v := table_en[key] {
		return v
	}
	return key
}

pub fn render_playground_manifest(cfg UiBundleConfig) string {
	return '{"app":"${escape_ui_json(cfg.desktop_app_name)}","locale":"${escape_ui_json(cfg.locale)}","title":"${escape_ui_json(i18n_lookup(cfg.locale, 'ui.title'))}","api_base":"${escape_ui_json(cfg.api_base_url)}","model":"${escape_ui_json(cfg.served_model)}","features":{"offline_katex":${cfg.offline_katex},"indexeddb":${cfg.indexeddb_store},"code_preview":${cfg.code_preview},"svelte5_fleet":${cfg.svelte_fleet_ui},"memory_map":${cfg.memory_map},"api_monitor":${cfg.api_monitor}}}'
}

pub fn render_tauri_desktop_config(cfg UiBundleConfig) string {
	return '{"productName":"${escape_ui_json(cfg.desktop_app_name)}","identifier":"org.enginesynthesis.desktop","app":{"windows":[{"title":"${escape_ui_json(i18n_lookup(cfg.locale, 'ui.title'))}","width":1280,"height":820,"resizable":true}]},"build":{"frontendDist":"../web"}}'
}

pub fn build_agent_launch_env(agent_kind string, base_url string, model string, api_key string) !map[string]string {
	kind := agent_kind.trim_space().to_lower()
	if kind !in ['codex', 'claude', 'aider', 'opencode'] {
		return error('unsupported agent kind: ${agent_kind}')
	}
	for s in [base_url, model, api_key] {
		for ch in s {
			if ch == `\n` || ch == `\r` || ch == 0 {
				return error('control character rejected in agent launch env')
			}
		}
	}
	if !base_url.starts_with('http://') && !base_url.starts_with('https://') {
		return error('invalid base_url scheme: ${base_url}')
	}
	mut env := map[string]string{}
	env['OPENAI_BASE_URL'] = base_url
	env['OPENAI_API_KEY'] = if api_key.len > 0 { api_key } else { 'local-esv' }
	env['ESV_AGENT_KIND'] = kind
	env['ESV_MODEL'] = model
	if kind == 'claude' {
		env['ANTHROPIC_BASE_URL'] = base_url
		env['ANTHROPIC_MODEL'] = model
	}
	return env
}

// ---------------- D10-04: Terminal TUI Launcher & Live Monitor ----------------

pub struct TuiMetricsSnapshot {
pub:
	model_name     string
	tps            f64
	ttft_ms        f64
	itl_ms         f64
	vram_used_gib  f64
	vram_total_gib f64
	gpu_temp_c     int
	gpu_power_w    f64
	active_reqs    int
	kv_util_pct    f64
	history_tps    []f64
}

pub enum TuiKeyAction {
	none_action
	quit
	refresh
	toggle_pause
	next_tab
	prev_tab
	scroll_up
	scroll_down
}

pub fn decode_tui_key(seq []u8) TuiKeyAction {
	if seq.len == 0 {
		return .none_action
	}
	if seq.len == 1 {
		return match seq[0] {
			`q`, `Q`, 3 { .quit } // q, Q, Ctrl+C
			`r`, `R` { .refresh }
			`p`, `P`, ` ` { .toggle_pause }
			`\t` { .next_tab }
			`k` { .scroll_up }
			`j` { .scroll_down }
			else { .none_action }
		}
	}
	// ANSI CSI sequences: ESC [ A/B/Z
	if seq.len >= 3 && seq[0] == 0x1b && seq[1] == `[` {
		return match seq[2] {
			`A` { .scroll_up }
			`B` { .scroll_down }
			`Z` { .prev_tab }
			else { .none_action }
		}
	}
	return .none_action
}

pub fn render_ansi_sparkline(values []f64, width int) string {
	if width <= 0 || values.len == 0 {
		return ''
	}
	blocks := ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█']
	start := if values.len > width { values.len - width } else { 0 }
	slice := values[start..]
	mut lo := math.inf(1)
	mut hi := math.inf(-1)
	for v in slice {
		if math.is_nan(v) || math.is_inf(v, 0) {
			continue
		}
		if v < lo {
			lo = v
		}
		if v > hi {
			hi = v
		}
	}
	if math.is_inf(lo, 0) || math.is_inf(hi, 0) {
		return blocks[0].repeat(slice.len)
	}
	span := hi - lo
	mut sb := strings.new_builder(slice.len * 3)
	for v in slice {
		if math.is_nan(v) || math.is_inf(v, 0) {
			sb.write_string(blocks[0])
			continue
		}
		idx := if span <= 1e-12 {
			3
		} else {
			mut norm := (v - lo) / span
			if norm < 0.0 {
				norm = 0.0
			} else if norm > 1.0 {
				norm = 1.0
			}
			int(math.floor(norm * 7.0 + 0.5))
		}
		clamped := if idx < 0 { 0 } else if idx > 7 { 7 } else { idx }
		sb.write_string(blocks[clamped])
	}
	return sb.str()
}

// Renders a valid DEC Sixel DCS horizontal gauge bar (\x1bPq ... \x1b\\)
// with 24-bit RGB palette registers (#0 track, #1 active fill).
pub fn render_sixel_bar(pct f64, width_px int, height_px int) string {
	w := if width_px < 1 { 1 } else if width_px > 1024 { 1024 } else { width_px }
	h := if height_px < 6 { 6 } else if height_px > 60 { 60 } else { height_px }
	p := if math.is_nan(pct) || pct < 0.0 {
		0.0
	} else if pct > 100.0 {
		100.0
	} else {
		pct
	}
	filled := int(math.floor(f64(w) * (p / 100.0) + 0.5))
	rem := w - filled
	bands := (h + 5) / 6
	mut sb := strings.new_builder(128)
	// DCS Sixel header + RGB palette (0..100 scale)
	sb.write_string('\x1bPq#0;2;20;24;32#1;2;16;85;55')
	for b := 0; b < bands; b++ {
		if b > 0 {
			sb.write_u8(`-`)
		}
		if filled > 0 {
			sb.write_string('#1!${filled}~')
		}
		if rem > 0 {
			sb.write_string('#0!${rem}~')
		}
	}
	sb.write_string('\x1b\\')
	return sb.str()
}

pub fn render_tui_dashboard(snap TuiMetricsSnapshot, cols int, rows int, use_sixel bool) string {
	w := if cols < 40 { 40 } else { cols }
	vram_pct := if snap.vram_total_gib > 0.0 {
		(snap.vram_used_gib / snap.vram_total_gib) * 100.0
	} else {
		0.0
	}
	spark_w := if w > 24 { w - 20 } else { 16 }
	spark := render_ansi_sparkline(snap.history_tps, spark_w)
	mut lines := []string{}
	lines << '=== Engine-Synthesis-V TUI (${snap.model_name}) ==='
	lines << 'TPS: ${snap.tps:.1f} tok/s | TTFT: ${snap.ttft_ms:.1f} ms | ITL: ${snap.itl_ms:.1f} ms | Reqs: ${snap.active_reqs}'
	lines << 'VRAM: ${snap.vram_used_gib:.1f}/${snap.vram_total_gib:.1f} GiB (${vram_pct:.1f}%) | KV: ${snap.kv_util_pct:.1f}% | Temp: ${snap.gpu_temp_c}C | Power: ${snap.gpu_power_w:.0f}W'
	lines << 'History: ${spark}'
	if use_sixel {
		lines << 'KV-Gauge: ' + render_sixel_bar(snap.kv_util_pct, 120, 6)
	} else {
		bar_w := 24
		fill := int(math.floor(f64(bar_w) * math.min(math.max(snap.kv_util_pct, 0.0), 100.0) / 100.0 + 0.5))
		lines << 'KV-Gauge: [' + '#'.repeat(fill) + '.'.repeat(bar_w - fill) + ']'
	}
	lines << '[q] Quit  [r] Refresh  [p] Pause  [Tab] Next Tab'
	max_lines := if rows > 0 && rows < lines.len { rows } else { lines.len }
	return lines[..max_lines].join('\n')
}

fn escape_ui_json(s string) string {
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
