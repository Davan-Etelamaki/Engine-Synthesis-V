// Pure leaf HTTP, JSON, escaping, numeric parsing, and response codec helpers
// shared across all server subpackages without cycles, globals, or os.getenv.
module infra

import config
import json2
import contracts
import math
import net
import net.http
import server.security
import server.wire
import strconv
import strings
import sync
import sync.stdatomic
import sys
import sys.telemetry
import tokenizer

pub fn jstr(s string) string {
	return wire.jstr(s)
}

pub fn write_json_escaped(mut sb strings.Builder, s string) {
	wire.write_json_escaped(mut sb, s)
}

pub fn json_resp(status http.Status, body string) http.Response {
	return wire.json_resp(status, body)
}

pub fn text_resp(status http.Status, content_type string, body string) http.Response {
	return wire.text_resp(status, content_type, body)
}

pub type ApiError = wire.ApiError

pub fn err_resp(status http.Status, msg string, code string) http.Response {
	return wire.err_resp(status, msg, code)
}

pub fn image_json_resp(status http.Status, body string) http.Response {
	mut resp := json_resp(status, body)
	resp.header.set(.cache_control, 'no-store')
	header_set_custom_logged(mut resp.header, 'X-Image-Stateless', 'true')
	return resp
}

pub fn image_err_resp(status http.Status, msg string, code string) http.Response {
	mut resp := err_resp(status, msg, code)
	resp.header.set(.cache_control, 'no-store')
	header_set_custom_logged(mut resp.header, 'X-Image-Stateless', 'true')
	return resp
}

pub fn decode_json_object(raw string) !map[string]json2.Any {
	return wire.decode_json_object(raw)
}

pub fn json_is_numeric(v json2.Any) bool {
	return v is i64 || v is int || v is f64 || v is f32 || v is u64 || v is u32 || v is i32
		|| v is i16 || v is u16 || v is i8 || v is u8
}

pub fn json_any_is_num(v json2.Any) bool {
	return json_is_numeric(v)
}

pub fn canonical_json_any(v json2.Any) string {
	if v is map[string]json2.Any {
		m := v.as_map()
		mut keys := m.keys()
		keys.sort()
		mut parts := []string{cap: keys.len}
		for k in keys {
			parts << '${jstr(k)}:${canonical_json_any(m[k] or { json2.Null{} })}'
		}
		return '{${parts.join(',')}}'
	}
	if v is []json2.Any {
		arr := v.as_array()
		mut parts := []string{cap: arr.len}
		for item in arr {
			parts << canonical_json_any(item)
		}
		return '[${parts.join(',')}]'
	}
	return v.json_str()
}

pub fn sanitize_agent_history_text(raw string, max_chars int) string {
	tr := raw.trim_space()
	if tr.len == 0 || max_chars <= 0 {
		return ''
	}
	if tr.len <= max_chars {
		return tr
	}
	mut end := max_chars
	for end > 0 && (tr[end] & 0xc0) == 0x80 {
		end--
	}
	return tr[..end].trim_space()
}

pub fn sanitize_agent_error_detail(raw string, fallback string) string {
	tr := raw.trim_space()
	if tr.len == 0 {
		return fallback
	}
	low := tr.to_lower()
	if low.contains('data:image') || low.contains('base64,') || low.contains('bearer ')
		|| low.contains('authorization:') || low.contains('api_key') || low.contains('api-key')
		|| low.contains('x-api-key') || low.contains('sk-') || low.contains('secret=')
		|| low.contains('password=') || low.contains('cookie:') || low.contains('prompt=')
		|| low.contains('user_feedback') || low.contains('raw=') {
		return fallback
	}
	mut out := []u8{cap: if tr.len < 240 { tr.len } else { 240 }}
	for b in tr.bytes() {
		if out.len >= 240 {
			break
		}
		if b >= 0x20 && b != 0x7f {
			out << b
		} else {
			out << ` `
		}
	}
	cleaned := out.bytestr().trim_space()
	return if cleaned.len > 0 { cleaned } else { fallback }
}

@[inline]
pub fn sanitize_f64(v f64) f64 {
	return wire.sanitize_f64(v)
}

@[inline]
pub fn sanitize_f32(v f32) f32 {
	return wire.sanitize_f32(v)
}

pub fn is_strict_float_str(s string) bool {
	if s.len == 0 {
		return false
	}
	mut i := if s[0] == `+` || s[0] == `-` { 1 } else { 0 }
	if i >= s.len {
		return false
	}
	mut digits := 0
	for i < s.len && s[i] >= `0` && s[i] <= `9` {
		digits++
		i++
	}
	if i < s.len && s[i] == `.` {
		i++
		for i < s.len && s[i] >= `0` && s[i] <= `9` {
			digits++
			i++
		}
	}
	if digits == 0 {
		return false
	}
	if i < s.len && (s[i] == `e` || s[i] == `E`) {
		i++
		if i < s.len && (s[i] == `+` || s[i] == `-`) {
			i++
		}
		mut ed := 0
		for i < s.len && s[i] >= `0` && s[i] <= `9` {
			ed++
			i++
		}
		if ed == 0 {
			return false
		}
	}
	return i == s.len
}

pub fn parse_finite_f32_any(v json2.Any) ?f32 {
	match v {
		int { return f32(v) }
		i64 { return f32(v) }
		f32 { return if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) { none } else { v } }
		f64 { return if math.is_nan(v) || math.is_inf(v, 0) { none } else { f32(v) } }
		string {
			s := v.trim_space()
			low := s.to_lower()
			if s.len == 0 || low in ['nan', '+nan', '-nan', 'inf', '+inf', '-inf', 'infinity',
				'+infinity', '-infinity'] || !is_strict_float_str(s) {
				return none
			}
			parsed := strconv.atof64(s) or {
				eprintln('[server] err=strict_float_parse_failed len=${s.len}')
				return none
			}
			return if math.is_nan(parsed) || math.is_inf(parsed, 0) { none } else { f32(parsed) }
		}
		else { return none }
	}
}

pub fn parse_strict_i64_any(v json2.Any) ?i64 {
	match v {
		int { return i64(v) }
		i64 { return v }
		f64 {
			return if math.is_nan(v) || math.is_inf(v, 0) || math.floor(v) != v {
				none
			} else {
				i64(v)
			}
		}
		f32 {
			vf := f64(v)
			return if math.is_nan(vf) || math.is_inf(vf, 0) || math.floor(vf) != vf {
				none
			} else {
				i64(vf)
			}
		}
		string {
			s := v.trim_space()
			if s.len == 0 {
				return none
			}
			mut i := if s[0] == `+` || s[0] == `-` { 1 } else { 0 }
			if i >= s.len {
				return none
			}
			for i < s.len {
				if s[i] < `0` || s[i] > `9` {
					return none
				}
				i++
			}
			return strconv.parse_int(s, 10, 64) or {
				eprintln('[server] err=strict_int_parse_failed len=${s.len}')
				return none
			}
		}
		else { return none }
	}
}

pub fn parse_strict_int_any(v json2.Any) ?int {
	n := parse_strict_i64_any(v) or { return none }
	return if n < -2147483648 || n > 2147483647 { none } else { int(n) }
}

pub fn unpack_extra_body(raw map[string]json2.Any) map[string]json2.Any {
	eb_any := raw['extra_body'] or { return raw }
	if eb_any !is map[string]json2.Any {
		return raw
	}
	mut out := raw.clone()
	for k, v in eb_any as map[string]json2.Any {
		if k == 'chat_template_kwargs' && v is map[string]json2.Any {
			if existing := out['chat_template_kwargs'] {
				if existing is map[string]json2.Any {
					mut merged := (existing as map[string]json2.Any).clone()
					for ck, cv in v as map[string]json2.Any {
						if ck !in merged || merged[ck] or { json2.Any(json2.Null{}) } is json2.Null {
							merged[ck] = cv
						}
					}
					out['chat_template_kwargs'] = json2.Any(merged)
					continue
				}
			}
		}
		if k !in out || out[k] or { json2.Any(json2.Null{}) } is json2.Null {
			out[k] = v
		}
	}
	return out
}

pub fn sse_named_event(mut sb strings.Builder, event string, data string) {
	sb.write_string('event: ${event}\ndata: ${data}\n\n')
}

pub fn header_get_opt(h http.Header, key http.CommonHeader) string {
	return wire.header_get_opt(h, key)
}

pub fn header_get_custom_opt(h http.Header, name string) string {
	return wire.header_get_custom_opt(h, name)
}

pub fn header_set_custom_logged(mut h http.Header, name string, val string) {
	wire.header_set_custom_logged(mut h, name, val)
}

pub fn header_add_custom_logged(mut h http.Header, name string, val string) {
	wire.header_add_custom_logged(mut h, name, val)
}

pub fn write_http_response_logged(mut conn net.TcpConn, resp http.Response, keep_alive bool, ctx string) {
	write_http_response(unsafe { nil }, mut conn, resp, keep_alive) or {
		eprintln('[server] warning: ${ctx} write_http_response failed: ${err}')
	}
}

pub fn write_sse_headers_logged(mut conn net.TcpConn, ctx string) bool {
	write_sse_headers(unsafe { nil }, mut conn) or {
		eprintln('[server] warning: ${ctx} write_sse_headers failed: ${err}')
		return false
	}
	return true
}

pub fn write_sse_chunk_logged(mut conn net.TcpConn, chunk string, ctx string) bool {
	write_sse_chunk(unsafe { nil }, mut conn, chunk) or {
		eprintln('[server] warning: ${ctx} write_sse_chunk failed: ${err}')
		return false
	}
	return true
}

pub fn write_sse_end_logged(mut conn net.TcpConn, ctx string) {
	write_sse_end(unsafe { nil }, mut conn) or {
		eprintln('[server] warning: ${ctx} write_sse_end failed: ${err}')
	}
}

// ServerBufferPool reuses bounded response byte buffers across HTTP writes.
@[heap]
pub struct ServerBufferPool {
pub mut:
	mu          sync.Mutex
	pool        [][]u8
	max_entries int = 32
	max_buf_cap int = 262144
	acquires    u64
	hits        u64
	releases    u64
	drops       u64
}

pub fn new_server_buffer_pool() &ServerBufferPool {
	return &ServerBufferPool{
		pool:        [][]u8{cap: 32}
		max_entries: 32
		max_buf_cap: 262144
	}
}

pub fn (mut p ServerBufferPool) acquire(min_cap int) []u8 {
	want := if min_cap > 256 { min_cap } else { 256 }
	p.mu.@lock()
	p.acquires++
	if p.pool.len > 0 {
		mut buf := p.pool.pop()
		p.hits++
		p.mu.unlock()
		buf.clear()
		if buf.cap < want {
			buf.ensure_cap(want)
		}
		return buf
	}
	p.mu.unlock()
	return []u8{cap: want}
}

pub fn (mut p ServerBufferPool) release(mut buf []u8) {
	if buf.cap == 0 || buf.cap > p.max_buf_cap {
		p.mu.@lock()
		p.drops++
		p.mu.unlock()
		buf = []u8{}
		return
	}
	buf.clear()
	mut stored := buf
	buf = []u8{}
	p.mu.@lock()
	if p.pool.len < p.max_entries {
		p.pool << stored
		p.releases++
	} else {
		p.drops++
	}
	p.mu.unlock()
}

pub fn (mut p ServerBufferPool) stats() (u64, u64, u64, int) {
	p.mu.@lock()
	acq := p.acquires
	h := p.hits
	rel := p.releases
	cur := p.pool.len
	p.mu.unlock()
	return acq, h, rel, cur
}

// ActiveSlotTelemetry mirrors active scheduler slot telemetry inside TelemetrySnapshot.
pub struct ActiveSlotTelemetry {
pub:
	job_id           int
	phase            string
	seq_len          int
	prompt_left      int
	generated_tokens int
	gdn_slot         int
	pages            int
}

// TelemetrySnapshotBus double-buffers immutable TelemetrySnapshot values for lock-free reads.
@[heap]
pub struct TelemetrySnapshotBus {
mut:
	mu          sync.Mutex
	active      u64
	publish_seq u64
	slots       [2]TelemetrySnapshot
	has_data    i64
}

pub fn new_telemetry_snapshot_bus() &TelemetrySnapshotBus {
	return &TelemetrySnapshotBus{}
}

pub fn (b &TelemetrySnapshotBus) seq() u64 {
	return stdatomic.load_u64(&b.publish_seq)
}

pub fn (mut b TelemetrySnapshotBus) publish(snap &TelemetrySnapshot) {
	b.mu.@lock()
	next_seq := stdatomic.load_u64(&b.publish_seq) + 1
	next_idx := int((stdatomic.load_u64(&b.active) + 1) & 1)
	b.slots[next_idx] = TelemetrySnapshot{
		...(*snap)
		seq: next_seq
	}
	stdatomic.store_u64(&b.active, u64(next_idx))
	stdatomic.store_u64(&b.publish_seq, next_seq)
	stdatomic.store_i64(&b.has_data, 1)
	b.mu.unlock()
}

pub fn (mut b TelemetrySnapshotBus) read() ?TelemetrySnapshot {
	if stdatomic.load_i64(&b.has_data) == 0 {
		return none
	}
	b.mu.@lock()
	defer {
		b.mu.unlock()
	}
	if stdatomic.load_i64(&b.has_data) == 0 {
		return none
	}
	idx := int(stdatomic.load_u64(&b.active) & 1)
	return b.slots[idx]
}

// ---- Composed ServerInfraState & Config DTOs (merged for <=15 file headroom) ----
// Pure OHS+ACL config DTOs and composed ServerInfraState owning all server
// infrastructure subsystems without process-global singletons or os.getenv reads.


// LogConfig carries pre-resolved logging knobs injected by the composition root.
pub struct LogConfig {
pub:
	mode   string = 'auto'
	format string = 'auto'
	level  string = 'info'
	is_tty bool
}

// TransportConfig carries pre-resolved HTTP socket deadlines injected by main.
pub struct TransportConfig {
pub:
	read_deadline_sec  int = 30
	write_timeout_sec  int = 30
	sse_keepalive_sec  int = 15
	cors_origin        string
	prompt_lp_chunk_sz int = 128
	rate_limit_rps     i64
	draft_confidence   string
}

// ServerToolConfig carries pre-resolved external tool endpoints and binary paths.
pub struct ServerToolConfig {
pub:
	searxng_url    string
	allowed_nets   string
	obscura_bin    string
	enable_obscura bool
	home_dir       string
	tz             string = 'UTC'
	no_proxy       string
}

// RecentRequestEntry mirrors recent completed request telemetry for OTLP export.
pub struct RecentRequestEntry {
pub:
	timestamp_ms      i64
	prompt_tokens     int
	completion_tokens int
	ttft_ms           f64
	decode_tps        f64
	finish_reason     string
}

// ServerMetricsSnapshot is a lock-free immutable copy of ServerMetrics counters.
pub struct ServerMetricsSnapshot {
pub:
	requests_total              u64
	active_jobs                 int
	prompt_tokens_total         u64
	completion_tokens_total     u64
	hook_accepted_draft         u64
	hook_proposed_draft         u64
	hook_gs_hits                u64
	hook_gs_lookups             u64
	hook_gdn_discards           u64
	ttft_ms_sum                 f64
	ttft_samples                u64
	decode_ms_sum               f64
	disk_tier_bytes             u64
	last_prefill_tokens         int
	last_prefill_ms             f64
	last_prefill_tps            f64
	last_decode_tokens          int
	last_decode_ms              f64
	last_decode_tps             f64
	last_ttft_ms                f64
	tpl_ff_chunks               u64
	tpl_ff_tokens               u64
	dflash_drafts_total         u64
	dflash_trimmed_tokens_total u64
	dflash_ctx_kv_appends_total u64
	dflash_avg_draft_us         f64
	dflash_lm32k_active         int
	dflash_block2_chains_total  u64
	step_fwd_us                 f64
	step_commit_us              f64
	step_aux_us                 f64
	step_draft_us               f64
}

// ServerMetrics tracks HTTP/infra-layer counters read by admin events and OTLP export.
@[heap]
pub struct ServerMetrics {
pub mut:
	gh_sync_mu                  sync.Mutex
	mu                          sync.Mutex
	requests_total              u64
	active_jobs                 int
	prompt_tokens_total         u64
	completion_tokens_total     u64
	hook_accepted_draft         u64
	hook_proposed_draft         u64
	hook_gs_hits                u64
	hook_gs_lookups             u64
	hook_gdn_discards           u64
	ttft_ms_sum                 f64
	ttft_samples                u64
	decode_ms_sum               f64
	disk_tier_bytes             u64
	last_prefill_tokens         int
	last_prefill_ms             f64
	last_prefill_tps            f64
	last_decode_tokens          int
	last_decode_ms              f64
	last_decode_tps             f64
	last_ttft_ms                f64
	tpl_ff_chunks               u64
	tpl_ff_tokens               u64
	dflash_drafts_total         u64
	dflash_trimmed_tokens_total u64
	dflash_ctx_kv_appends_total u64
	dflash_avg_draft_us         f64
	dflash_lm32k_active         int
	dflash_block2_chains_total  u64
	step_fwd_us                 f64
	step_commit_us              f64
	step_aux_us                 f64
	step_draft_us               f64
	gpu_health                  &contracts.GpuHealthProbePort = unsafe { nil }
	alarm_logged                map[string]bool
mut:
	snap_active u64
	snap_slots  [2]ServerMetricsSnapshot
}

pub fn (mut m ServerMetrics) publish_snapshot_locked() {
	next_idx := int((stdatomic.load_u64(&m.snap_active) + 1) & 1)
	m.snap_slots[next_idx] = ServerMetricsSnapshot{
		requests_total:              m.requests_total
		active_jobs:                 m.active_jobs
		prompt_tokens_total:         m.prompt_tokens_total
		completion_tokens_total:     m.completion_tokens_total
		hook_accepted_draft:         m.hook_accepted_draft
		hook_proposed_draft:         m.hook_proposed_draft
		hook_gs_hits:                m.hook_gs_hits
		hook_gs_lookups:             m.hook_gs_lookups
		hook_gdn_discards:           m.hook_gdn_discards
		ttft_ms_sum:                 m.ttft_ms_sum
		ttft_samples:                m.ttft_samples
		decode_ms_sum:               m.decode_ms_sum
		disk_tier_bytes:             m.disk_tier_bytes
		last_prefill_tokens:         m.last_prefill_tokens
		last_prefill_ms:             m.last_prefill_ms
		last_prefill_tps:            m.last_prefill_tps
		last_decode_tokens:          m.last_decode_tokens
		last_decode_ms:              m.last_decode_ms
		last_decode_tps:             m.last_decode_tps
		last_ttft_ms:                m.last_ttft_ms
		tpl_ff_chunks:               m.tpl_ff_chunks
		tpl_ff_tokens:               m.tpl_ff_tokens
		dflash_drafts_total:         m.dflash_drafts_total
		dflash_trimmed_tokens_total: m.dflash_trimmed_tokens_total
		dflash_ctx_kv_appends_total: m.dflash_ctx_kv_appends_total
		dflash_avg_draft_us:         m.dflash_avg_draft_us
		dflash_lm32k_active:         m.dflash_lm32k_active
		dflash_block2_chains_total:  m.dflash_block2_chains_total
		step_fwd_us:                 m.step_fwd_us
		step_commit_us:              m.step_commit_us
		step_aux_us:                 m.step_aux_us
		step_draft_us:               m.step_draft_us
	}
	stdatomic.store_u64(&m.snap_active, u64(next_idx))
}

pub fn (m &ServerMetrics) read_snapshot() ServerMetricsSnapshot {
	if m == unsafe { nil } {
		return ServerMetricsSnapshot{}
	}
	idx := int(stdatomic.load_u64(&m.snap_active) & 1)
	return m.snap_slots[idx]
}

// InfraSchedMetrics carries scheduler counters without importing scheduler.
pub struct InfraSchedMetrics {
pub:
	active_jobs         int
	prefill_jobs        int
	decode_jobs         int
	completed_jobs      u64
	cancelled_jobs      u64
	faulted_jobs        u64
	preemptions         u64
	total_decode_tokens u64
	acc_a               u64
	acc_w               u64
	draft_accept_rate   f64
	gs_hits             u64
	gs_misses           u64
	replay_hits         u64
	rewinds             u64
	mtp_skipped_steps   u64
	last_graph_bucket   int
	radix_prefix_hits   u64
	radix_prefix_tokens u64
	radix_cached_pages  int
	prefix_ram_pages    int
	prefix_disk_pages   int
	prefix_ram_hits     u64
	prefix_disk_hits    u64
}

// InfraSchedSnapshot carries read-only scheduler and recovery diagnostics.
pub struct InfraSchedSnapshot {
pub:
	attached                  bool
	metrics                   InfraSchedMetrics
	total_faults              int
	quarantined_jobs          int
	graph_resets              int
	eager_fallback            bool
	active_in_flight_prefixes int
	radix_prefix_tokens       u64
}

// InfraOwnerSnapshot carries owner-loop diagnostics and optional preempt outcome.
pub struct InfraOwnerSnapshot {
pub:
	attached         bool
	owner_mode       string
	preemption_debt  int
	preempted_job_id int
	ctrl_exec        int
	step_index       int
	overlap_rounds   u64
	bubbles_avoided  u64
}

// InfraStoreSnapshot carries greedy-speculative mmap store stats and epoch.
pub struct InfraStoreSnapshot {
pub:
	attached    bool
	gs_hit_rate f64
	gs_hits     u64
	gs_misses   u64
	gs_tokens   u64
	epoch       u16
}

// InfraKvSnapshot carries page-table, host-KV pool, photon, and guest-guard stats.
pub struct InfraKvSnapshot {
pub:
	pt_attached              bool
	guest_guard_attached     bool
	total_pages              int
	free_pages               int
	page_size                int
	ram_prefix_pages         int
	disk_prefix_pages        int
	host_kv_resident_pages   int
	host_kv_stored_pages     int
	host_kv_used_bytes       u64
	host_kv_max_bytes        u64
	host_kv_puts             u64
	host_kv_hits             u64
	host_kv_misses           u64
	host_kv_restores         u64
	host_kv_gdsf_evictions   u64
	photon_effective_tokens  int
	photon_bandwidth_savings f32
	pinned_ok                bool
	free_boundary            int
}

// InfraDiskSnapshot carries NVMe/disk-tier KV cache stats.
pub struct InfraDiskSnapshot {
pub:
	attached                bool
	total_pages             int
	used_bytes              u64
	max_bytes               u64
	segment_count           int
	hits                    u64
	misses                  u64
	writes                  u64
	evictions               u64
	flushes                 u64
	admit_after             int
	admission_admitted      u64
	admission_rejected      u64
	branch_anchor_admits    u64
	io_uring_reads          u64
	io_uring_fallbacks      u64
}

// InfraMultimodalSnapshot carries vision encoder cache stats without importing model.
pub struct InfraMultimodalSnapshot {
pub:
	model_attached  bool
	vision_attached bool
	mm_enabled      bool
	mm_cache_mb     int
	mm_used_bytes   u64
	cached_images   int
	cached_embeds   int
	cached_videos   int
	ve_entries      int
	ve_max_entries  int
	ve_used_bytes   u64
	ve_max_bytes    u64
	ve_hits         u64
	ve_misses       u64
	ve_evictions    u64
	is_pixtral      bool
	patch_size      int
	max_pixels      int
	max_tokens      int
}

// TelemetrySnapshot carries the narrow telemetry snapshot consumed by admin/infra.
pub struct TelemetrySnapshot {
pub:
	seq                   u64
	sched_m               InfraSchedMetrics
	rider_prom            string
	used_pages            int
	total_pages           int
	ram_pages             int
	disk_pages            int
	disk_bytes            u64
	eager_fallback        bool
	mtp_desync_skips      u64
	stage_breakdown       contracts.StageBreakdownDto
	active_slots          []ActiveSlotTelemetry
	sm_count              int
	cuda_vram_used_bytes  u64
	cuda_vram_total_bytes u64
	kv_vram_bytes         u64
	radix_index_bytes     u64
	evicted_pages         u64
	dropped_tokens        u64
	xpool_evictions       u64
	page_size             int
	disk_encrypted        bool
	expert_heat_mode      string = 'unavailable'
	vision_cache_entries  int
}

// StreamServerToolBuf buffers streamed server-executed tool calls across chunks.
@[heap]
pub struct StreamServerToolBuf {
pub mut:
	tcs                 []contracts.ParsedToolCall
	client_tool_emitted bool
}

// RequestForwardExtras carries per-request budget and scheduling metadata across infra callbacks.
pub struct RequestForwardExtras {
pub:
	logit_bias             map[int]f32
	want_logprobs          bool
	top_logprobs           int
	prompt_logprobs_n      int
	candidate_token_ids    []u32
	min_tokens             int
	n_branches             int = 1
	best_of                int = 1
	decode_mode            string
	thinking_budget_tokens int
	reasoning_effort       string
	is_decision_only       bool
	is_extraction          bool
	extraction_fields      int
	prefilled_tpl_prefix   string
	grammar_src            string
	checkpoint_positions   []int
	image_spans            []contracts.ImageEmbedSpan
	weight_edits           []contracts.EphemeralUnitEdit
	override_prompt_ids    []u32
	has_loopcd_omega       bool
	loopcd_omega           f32
	has_loopcd_ref         bool
	loopcd_ref             int
	return_progress        bool
	return_timings         bool
	cancel_epoch           i64
	capture                voidptr = unsafe { nil }
pub mut:
	request_id        string
	is_disconnected   ?fn () bool
	on_keepalive      ?fn () bool
	on_progress       ?fn (int, int, int) bool
	guest_request     bool
	sys_stash_key     string
	sys_prompt_tokens int
}

// InfraRequestBudget carries computed context-budget response header fields.
pub struct InfraRequestBudget {
pub:
	max_context_tokens int
	reserved_pages     int
}

// InfraPreparedResponsesRequest carries prepared prompt fields returned via callback.
pub struct InfraPreparedResponsesRequest {
pub:
	prompt        string
	msgs          []tokenizer.ChatMessage
	media         []MediaAttachment
	params        contracts.SamplerParams
	enable_think  bool
	fwd_extras    RequestForwardExtras
	metadata_json string = '{}'
}

// EmptyVocabPrefixTree is the default inert VocabPrefixTreePort until live trie wiring completes.
pub struct EmptyVocabPrefixTree {}

pub fn (_ &EmptyVocabPrefixTree) child_for_byte(_ int, _ u8) int {
	return -1
}

pub fn (_ &EmptyVocabPrefixTree) node_token_ids(_ int) []u32 {
	return []u32{}
}

pub fn (_ &EmptyVocabPrefixTree) intersect_byte_mask(_ int, _ [4]u64) [4]u64 {
	return [4]u64{}
}

pub fn (_ &EmptyVocabPrefixTree) forced_tokens_from_bytes(_ []u8, _ int) []int {
	return []int{}
}

// UnwiredLoopBreaker is the default inert LoopBreakerPort until live breaker wiring completes.
pub struct UnwiredLoopBreaker {}

pub fn (mut _ UnwiredLoopBreaker) evaluate_request(_ []contracts.LoopTurnMsg) contracts.LoopBreakerDecision {
	return contracts.LoopBreakerDecision{
		action: 'pass'
		reason: 'loop_breaker_unwired'
	}
}

pub fn (mut _ UnwiredLoopBreaker) check_with_session(_ string, _ []contracts.LoopTurnMsg) contracts.LoopBreakerDecision {
	return contracts.LoopBreakerDecision{
		action: 'pass'
		reason: 'loop_breaker_unwired'
	}
}

// ServerInfraState owns all per-server infrastructure handles, pools, and logs.
@[heap]
pub struct ServerInfraState {
pub mut:
	tel_snap_mu                 sync.Mutex
	mu                          sync.Mutex
	admin_events                &AdminEventHub              = &AdminEventHub{}
	live_trace                  &LiveTraceCollector         = new_live_trace_collector()
	req_id_state                &RequestIdStateBox          = &RequestIdStateBox{}
	http_bytes_pool             &HttpBytesPool              = &HttpBytesPool{}
	outbound_conn_pool          &OutboundConnPool           = &OutboundConnPool{}
	outbound_dns_policy         &DnsPolicyCache             = &DnsPolicyCache{}
	outbound_robots_cache       &RobotsTxtCache             = &RobotsTxtCache{}
	async_close_queue           &AsyncCloseQueue            = &AsyncCloseQueue{}
	buf_pool                    &ServerBufferPool           = new_server_buffer_pool()
	cancel_pipe                 &CancelPipe                 = unsafe { nil }
	lane_admission              &LaneAdmissionController    = new_lane_admission_controller()
	tel_bus                     &TelemetrySnapshotBus       = new_telemetry_snapshot_bus()
	draft_windows_close_fn      fn ()                                                                                                                        = unsafe { nil }
	runtime_cognition_fn        fn (req http.Request) http.Response                                                                                          = unsafe { nil }
	runtime_parser_splade_fn    fn (req http.Request) http.Response                                                                                          = unsafe { nil }
	cognition_ops               contracts.CognitionProtocolHooks
	canonicalize_tools_fn       fn ([]tokenizer.ChatTool) []tokenizer.ChatTool                                                                               = unsafe { nil }
	resp_store                  &ResponseStateStore         = new_response_state_store()
	req_logger                  &telemetry.RotatingRequestLogger  = unsafe { nil }
	metrics                     &ServerMetrics              = unsafe { nil }
	recent_reqs                 []RecentRequestEntry
	kernel_watchdog             &sys.KernelCoverageWatchdog = unsafe { nil }
	expert_heat                 &sys.ExpertHeatTracker      = unsafe { nil }
	nvml_probe                  &sys.NvmlProbe              = unsafe { nil }
	ecu                         &sys.AdaptiveEcu            = unsafe { nil }
	scoped_auth                 security.ScopedApiKeyStore
	cidr_rules                  []security.CidrRule
	trusted_proxies             []security.CidrRule
	tenant_quotas               security.MultiKeyQuotaRegistry = security.new_multi_key_quota_registry()
	compaction_secret           []u8
	owner_mode                  string
	tok                         ?tokenizer.BpeTokenizer
	vocab_strs                  []string
	vocab_sig                   u64
	vocab_trie                  contracts.VocabPrefixTreePort = contracts.VocabPrefixTreePort(&EmptyVocabPrefixTree{})
	stop_ids                    []u32
	api_monitor_mu              sync.Mutex
	api_monitor                 telemetry.ApiMonitorRing = telemetry.new_api_monitor_ring(128)
	conn_fds_mu                 sync.Mutex
	conn_fds                    map[u64]int
	shutdown_flag               i64
	cjk_head_block_enabled      bool
	drain_ch                    chan bool = chan bool{cap: 1}
	log_cfg                     LogConfig
	transport_cfg               TransportConfig
	tool_cfg                    ServerToolConfig
	tool_parser_hooks           ToolParserHooks
	vision_cfg                  contracts.VisionModelConfig
	cfg_store                   &config.ConfigStore          = unsafe { nil }
	loop_breaker                contracts.LoopBreakerPort     = contracts.LoopBreakerPort(&UnwiredLoopBreaker{})
	answer_now                  &AnswerNowRegistry           = new_answer_now_registry(default_answer_now_max_entries)
	check_loopback_fn                  fn (http.Request, string) bool                                                                                               = unsafe { nil }
	check_scoped_auth_fn               fn (http.Request, string) (bool, http.Status, string)                                                                        = unsafe { nil }
	check_supervisor_inference_gate_fn fn (string) ?http.Response                                                                                                   = unsafe { nil }
	live_cidr_rules_fn          fn () []security.CidrRule                                                                                                    = unsafe { nil }
	serve_prefill_ws_fn         fn (http.Request, voidptr, mut net.TcpConn)                                                                                  = unsafe { nil }
	serve_responses_ws_fn       fn (http.Request, voidptr, mut net.TcpConn)                                                                                  = unsafe { nil }
	dispatch_sse_fn             fn (http.Request, string, map[string]json2.Any, mut net.TcpConn)                                                             = unsafe { nil }
	handle_request_fn           fn (http.Request, string, bool) http.Response                                                                                = unsafe { nil }
	get_telemetry_snapshot_fn   fn () TelemetrySnapshot                                                                                                      = unsafe { nil }
	collect_wiring_alarms_fn    fn (&config.RuntimeConfig, &InfraSchedMetrics, u64, u64, u64, u64, u64, bool) []string                                       = unsafe { nil }
	owner_run_barrier_fn        fn (fn ())                                                                                                                   = unsafe { nil }
	owner_snapshot_fn           fn (int) InfraOwnerSnapshot                                                                                                  = unsafe { nil }
	sched_snapshot_fn           fn () InfraSchedSnapshot                                                                                                     = unsafe { nil }
	store_snapshot_fn           fn (bool) InfraStoreSnapshot                                                                                                 = unsafe { nil }
	kv_snapshot_fn              fn (string) InfraKvSnapshot                                                                                                  = unsafe { nil }
	disk_snapshot_fn            fn () InfraDiskSnapshot                                                                                                      = unsafe { nil }
	multimodal_snapshot_fn      fn () InfraMultimodalSnapshot                                                                                                = unsafe { nil }
	encode_prompt_fn            fn (string) []u32                                                                                                            = unsafe { nil }
	prepare_responses_prompt_fn fn (http.Request, map[string]json2.Any, bool) !InfraPreparedResponsesRequest                                                 = unsafe { nil }
	compute_budget_fn           fn (int, &contracts.SamplerParams, bool, &RequestForwardExtras) InfraRequestBudget                                           = unsafe { nil }
	prepare_server_tools_fn     fn (mut map[string]json2.Any, string, string)                                                                                = unsafe { nil }
	default_chat_template_fn    fn (string) string                                                                                                           = unsafe { nil }
	run_scheduled_request_fn    fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) = unsafe { nil }
	rate_limiter                   &security.RateLimiter                                                                                                      = security.new_rate_limiter()
	rate_limit_rps                 i64
	effective_compaction_secret_fn fn () []u8                                                                                                                 = unsafe { nil }
	parse_anthropic_messages_fn    fn (map[string]json2.Any) !([]tokenizer.ChatMessage, []MediaAttachment, []int)                                             = unsafe { nil }
	parse_anthropic_tools_fn       fn (map[string]json2.Any) []tokenizer.ChatTool                                                                             = unsafe { nil }
	next_hex_id_fn                 fn (string) !string                                                                                                        = unsafe { nil }
	parse_request_budget_extras_fn fn (map[string]json2.Any, map[int]f32, bool, int) !RequestForwardExtras                                                    = unsafe { nil }
}

pub fn new_server_infra_state(log_cfg LogConfig, transport_cfg TransportConfig, tool_cfg ServerToolConfig, req_logger &telemetry.RotatingRequestLogger) &ServerInfraState {
	close_q := &AsyncCloseQueue{}
	mut st := &ServerInfraState{
		admin_events:          new_admin_event_hub()
		live_trace:            new_live_trace_collector()
		req_id_state:          new_request_id_state_box()
		http_bytes_pool:       new_http_bytes_pool()
		outbound_conn_pool:    &OutboundConnPool{
			async_close_queue: close_q
		}
		outbound_dns_policy:   &DnsPolicyCache{}
		outbound_robots_cache: &RobotsTxtCache{}
		async_close_queue:     close_q
		buf_pool:              new_server_buffer_pool()
		cancel_pipe:           unsafe { nil }
		lane_admission:        new_lane_admission_controller()
		tel_bus:               new_telemetry_snapshot_bus()
		resp_store:            new_response_state_store()
		req_logger:            unsafe { req_logger }
		recent_reqs:           []RecentRequestEntry{}
		rate_limiter:          security.new_rate_limiter()
		tenant_quotas:         security.new_multi_key_quota_registry()
		api_monitor:           telemetry.new_api_monitor_ring(128)
		conn_fds:              map[u64]int{}
		drain_ch:              chan bool{cap: 1}
		log_cfg:               log_cfg
		transport_cfg:         transport_cfg
		tool_cfg:              tool_cfg
	}
	st.configure_log(log_cfg)
	return st
}

pub fn (mut st ServerInfraState) register_conn_fd(conn_id u64, fd int) {
	st.conn_fds_mu.@lock()
	st.conn_fds[conn_id] = fd
	st.conn_fds_mu.unlock()
}

pub fn (mut st ServerInfraState) unregister_conn_fd(conn_id u64) {
	st.conn_fds_mu.@lock()
	st.conn_fds.delete(conn_id)
	st.conn_fds_mu.unlock()
}

pub fn (mut st ServerInfraState) read_deadline_ns() u64 {
	return http_read_deadline_ns_from_sec(st.transport_cfg.read_deadline_sec)
}

pub fn (st &ServerInfraState) write_timeout_sec() int {
	return if st.transport_cfg.write_timeout_sec > 0 && st.transport_cfg.write_timeout_sec <= 600 {
		st.transport_cfg.write_timeout_sec
	} else {
		30
	}
}

pub fn (st &ServerInfraState) sse_keepalive_ns() u64 {
	sec := if st.transport_cfg.sse_keepalive_sec >= 1 && st.transport_cfg.sse_keepalive_sec <= 120 {
		st.transport_cfg.sse_keepalive_sec
	} else {
		15
	}
	return u64(sec) * u64(1_000_000_000)
}

pub fn (st &ServerInfraState) prompt_logprobs_chunk_sz() int {
	sz := st.transport_cfg.prompt_lp_chunk_sz
	return if sz >= 1 && sz <= 1024 { sz } else { 128 }
}

pub fn (mut st ServerInfraState) close_all() {
	if st.cancel_pipe != unsafe { nil } {
		st.cancel_pipe.close()
	}
	if st.outbound_conn_pool != unsafe { nil } {
		st.outbound_conn_pool.close_all()
	}
	if st.async_close_queue != unsafe { nil } {
		st.async_close_queue.drain_due(0, true)
	}
	if st.draft_windows_close_fn != unsafe { nil } {
		st.draft_windows_close_fn()
		st.draft_windows_close_fn = unsafe { nil }
	}
}

pub fn (mut st ServerInfraState) record_api_monitor(rec telemetry.ApiMonitorRecord) {
	st.api_monitor_mu.@lock()
	st.api_monitor.record(rec)
	st.api_monitor_mu.unlock()
}

pub fn (mut st ServerInfraState) api_monitor_json() string {
	st.api_monitor_mu.@lock()
	defer {
		st.api_monitor_mu.unlock()
	}
	return st.api_monitor.to_json()
}

pub fn (st &ServerInfraState) record_conn_write_error(mut conn net.TcpConn, ctx string) {
	_ = ctx
	set_conn_sse_outcome_box(st.req_id_state, conn.handle, 499, 'sse_write_failed')
}

pub fn (st &ServerInfraState) infra_telemetry_ports() contracts.InfraTelemetryCounts {
	if st.buf_pool == unsafe { nil } {
		return contracts.InfraTelemetryCounts{}
	}
	mut pool := unsafe { st.buf_pool }
	buf_acq, buf_hits, buf_rel, buf_cur := pool.stats()
	return contracts.InfraTelemetryCounts{
		buffer_acquires: buf_acq
		buffer_hits:     buf_hits
		buffer_releases: buf_rel
		buffer_pooled:   buf_cur
	}
}

pub fn (mut m ServerMetrics) sync_gpu_health_active_requests() {
	m.gh_sync_mu.@lock()
	defer {
		m.gh_sync_mu.unlock()
	}
	m.mu.@lock()
	active := m.active_jobs
	mut gh_ptr := m.gpu_health
	m.mu.unlock()
	if gh_ptr != unsafe { nil } {
		gh_ptr.set_active_requests(active)
	}
}

pub fn (mut st ServerInfraState) record_recent_request(entry RecentRequestEntry) {
	st.mu.@lock()
	if st.recent_reqs.len >= 32 {
		st.recent_reqs.delete(0)
	}
	st.recent_reqs << entry
	st.mu.unlock()
}

pub fn (mut st ServerInfraState) snapshot_recent_requests() []RecentRequestEntry {
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	return st.recent_reqs.clone()
}

pub fn (mut st ServerInfraState) ensure_cancel_pipe(ctx string) &CancelPipe {
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if st.cancel_pipe == unsafe { nil } {
		eprintln('[infra] WARN: cancel_pipe was nil (ctx=${ctx}); initializing lazily')
		st.cancel_pipe = new_cancel_pipe()
	}
	return st.cancel_pipe
}

pub struct MediaAttachment {
pub:
	kind       string // 'image' | 'video'
	url        string
	frame_urls []string
	fps        f32 = 2.0
	detail     string
}
