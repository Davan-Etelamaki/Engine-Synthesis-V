module infra

import config
import net.http
import strings
import sync
import time

pub const admin_event_ring_cap = 64

pub struct AdminEventEntry {
pub:
	seq     u64
	kind    string
	payload string
	ts_unix i64
}

@[heap]
pub struct AdminEventHub {
pub mut:
	mu  sync.Mutex
	seq u64
mut:
	ring             []AdminEventEntry
	last_state_sig   string
	last_served_name string
	last_faulted     u64
	last_alarms      int
}

pub fn new_admin_event_hub() &AdminEventHub {
	return &AdminEventHub{}
}

fn normalize_admin_event_kind(kind string) string {
	return match kind {
		'hello', 'changed', 'index', 'degraded', 'resync' { kind }
		else { 'changed' }
	}
}

fn publish_admin_event_locked(mut hub AdminEventHub, kind string, payload_json string) u64 {
	norm_kind := normalize_admin_event_kind(kind)
	payload := if payload_json.trim_space().len > 0 { payload_json } else { '{}' }
	hub.seq++
	seq := hub.seq
	if hub.ring.len >= admin_event_ring_cap {
		hub.ring.delete(0)
	}
	hub.ring << AdminEventEntry{
		seq:     seq
		kind:    norm_kind
		payload: payload
		ts_unix: time.now().unix()
	}
	return seq
}

pub fn publish_admin_event_to(mut hub AdminEventHub, kind string, payload_json string) u64 {
	hub.mu.@lock()
	defer {
		hub.mu.unlock()
	}
	return publish_admin_event_locked(mut hub, kind, payload_json)
}

fn observe_live_admin_events(mut infra_st ServerInfraState, epoch u64, served_name string, req_tot u64, active_jobs int, prompt_tot u64, comp_tot u64, faulted_jobs u64, alarms_count int) {
	sig := '${epoch}|${served_name}|${req_tot}|${active_jobs}|${prompt_tot}|${comp_tot}|${faulted_jobs}|${alarms_count}'
	mut hub := infra_st.admin_events
	hub.mu.@lock()
	defer {
		hub.mu.unlock()
	}
	first := hub.last_state_sig.len == 0
	prev_sig := hub.last_state_sig
	prev_name := hub.last_served_name
	prev_faulted := hub.last_faulted
	prev_alarms := hub.last_alarms
	if sig == prev_sig {
		return
	}
	hub.last_state_sig = sig
	hub.last_served_name = served_name
	hub.last_faulted = faulted_jobs
	hub.last_alarms = alarms_count
	if first {
		return
	}
	if prev_name.len > 0 && served_name != prev_name {
		_ = publish_admin_event_locked(mut hub, 'index', '{"topic":"models","served_name":${jstr(served_name)},"epoch":${epoch}}')
	} else if faulted_jobs > prev_faulted {
		_ = publish_admin_event_locked(mut hub, 'degraded', '{"reason":"faulted_job","faulted_jobs":${faulted_jobs},"wiring_alarms_total":${alarms_count},"epoch":${epoch}}')
	} else if alarms_count > prev_alarms {
		_ = publish_admin_event_locked(mut hub, 'degraded', '{"reason":"wiring_alarm","faulted_jobs":${faulted_jobs},"wiring_alarms_total":${alarms_count},"epoch":${epoch}}')
	} else {
		_ = publish_admin_event_locked(mut hub, 'changed', '{"topic":"metrics","epoch":${epoch},"requests_total":${req_tot},"active_jobs":${active_jobs},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot}}')
	}
}

pub fn admin_events_since(mut infra_st ServerInfraState, since_seq u64, has_cursor bool) (u64, u64, bool, []AdminEventEntry) {
	mut hub := infra_st.admin_events
	hub.mu.@lock()
	defer {
		hub.mu.unlock()
	}
	oldest_seq := if hub.ring.len > 0 { hub.ring[0].seq } else { hub.seq }
	gap := has_cursor && hub.ring.len > 0 && oldest_seq > 1 && since_seq < oldest_seq - 1
	mut out := []AdminEventEntry{}
	for ev in hub.ring {
		if ev.seq > since_seq {
			out << ev
		}
	}
	return hub.seq, oldest_seq, gap, out
}

pub fn format_sse_frame(kind string, data_json string, id u64) string {
	safe_kind := kind.replace('\r', ' ').replace('\n', ' ')
	safe_data := data_json.replace('\r', ' ').replace('\n', ' ')
	return 'id: ${id}\nevent: ${safe_kind}\ndata: ${safe_data}\n\n'
}

fn parse_strict_sse_seq(raw string) !u64 {
	s := raw.trim_space()
	if s.len == 0 {
		return u64(0)
	}
	mut val := u64(0)
	for i := 0; i < s.len; i++ {
		c := s[i]
		if c < `0` || c > `9` {
			return error('invalid non-digit event cursor')
		}
		d := u64(c - `0`)
		if val > (max_u64 - d) / 10 {
			return error('event cursor overflow')
		}
		val = val * 10 + d
	}
	return val
}

fn has_forbidden_query_token(query map[string]string) bool {
	for k in ['token', 'api_key', 'access_token', 'bearer', 'authorization'] {
		if k in query {
			return true
		}
	}
	return false
}

fn (infra_st &ServerInfraState) get_telemetry_snapshot() !TelemetrySnapshot {
	if infra_st.get_telemetry_snapshot_fn == unsafe { nil } {
		return error('telemetry snapshot callback is not wired')
	}
	return infra_st.get_telemetry_snapshot_fn()
}

fn (infra_st &ServerInfraState) collect_wiring_alarms(cfg &config.RuntimeConfig, sched_m &InfraSchedMetrics, req_tot u64, acc_tot u64, prop_tot u64, dflash_drafts u64, dflash_ctx_appends u64, eager_fb bool) ![]string {
	if infra_st.collect_wiring_alarms_fn == unsafe { nil } {
		return error('wiring alarms callback is not wired')
	}
	return infra_st.collect_wiring_alarms_fn(cfg, sched_m, req_tot, acc_tot, prop_tot, dflash_drafts,
		dflash_ctx_appends, eager_fb)
}

pub fn (mut infra_st ServerInfraState) handle_api_events(req http.Request, query map[string]string) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /api/events', 'method_not_allowed')
	}
	if has_forbidden_query_token(query) {
		return err_resp(.bad_request, 'Authentication tokens are forbidden in URL query parameters',
			'query_token_forbidden')
	}
	mut since_seq := u64(0)
	mut has_cursor := false
	if lid := req.header.get_custom('Last-Event-ID') {
		parsed := parse_strict_sse_seq(lid) or {
			return err_resp(.bad_request, 'Invalid Last-Event-ID cursor', 'invalid_event_cursor')
		}
		if lid.trim_space().len > 0 {
			has_cursor = true
		}
		if parsed > since_seq {
			since_seq = parsed
		}
	}
	if raw_since := query['since'] {
		parsed := parse_strict_sse_seq(raw_since) or {
			return err_resp(.bad_request, 'Invalid since event cursor', 'invalid_event_cursor')
		}
		if raw_since.trim_space().len > 0 {
			has_cursor = true
		}
		if parsed > since_seq {
			since_seq = parsed
		}
	}
	if infra_st.cfg_store == unsafe { nil } || infra_st.metrics == unsafe { nil }
		|| infra_st.admin_events == unsafe { nil } {
		return err_resp(.service_unavailable, 'admin events state is unavailable', 'admin_events_unwired')
	}
	cfg := infra_st.cfg_store.snapshot()
	infra_st.metrics.mu.@lock()
	ev_req_tot := infra_st.metrics.requests_total
	ev_active := infra_st.metrics.active_jobs
	ev_prompt_tot := infra_st.metrics.prompt_tokens_total
	ev_comp_tot := infra_st.metrics.completion_tokens_total
	ev_hook_acc := infra_st.metrics.hook_accepted_draft
	ev_hook_prop := infra_st.metrics.hook_proposed_draft
	ev_df_drafts := infra_st.metrics.dflash_drafts_total
	ev_df_ctx := infra_st.metrics.dflash_ctx_kv_appends_total
	infra_st.metrics.mu.unlock()
	ev_tel := infra_st.get_telemetry_snapshot() or {
		return err_resp(.service_unavailable, err.msg(), 'telemetry_unwired')
	}
	ev_sched_m := ev_tel.sched_m
	ev_alarms := infra_st.collect_wiring_alarms(&cfg, &ev_sched_m, ev_req_tot,
		ev_hook_acc + ev_sched_m.acc_a, ev_hook_prop + ev_sched_m.acc_w, ev_df_drafts,
		ev_df_ctx, ev_tel.eager_fallback) or {
		return err_resp(.service_unavailable, err.msg(), 'wiring_alarms_unwired')
	}
	observe_live_admin_events(mut infra_st, cfg.epoch, cfg.served_name, ev_req_tot, ev_active,
		ev_prompt_tot, ev_comp_tot, ev_sched_m.faulted_jobs, ev_alarms.len)
	cur_seq, oldest_seq, gap, pending := admin_events_since(mut infra_st, since_seq, has_cursor)
	mut sb := strings.new_builder(256 + pending.len * 128)
	hello_payload := '{"seq":${cur_seq},"epoch":${cfg.epoch},"served_name":${jstr(cfg.served_name)},"status":"ok","keepalive_s":25}'
	sb.write_string(format_sse_frame('hello', hello_payload, cur_seq))
	if gap {
		resync_payload := '{"reason":"cursor_expired","requested_since":${since_seq},"oldest_seq":${oldest_seq},"current_seq":${cur_seq},"gap":true}'
		sb.write_string(format_sse_frame('resync', resync_payload, oldest_seq))
	}
	for ev in pending {
		sb.write_string(format_sse_frame(ev.kind, ev.payload, ev.seq))
	}
	sb.write_string(': keep-alive\n\n')
	body := sb.str()
	mut hdr := http.new_header()
	hdr.set(.content_type, 'text/event-stream; charset=utf-8')
	hdr.set(.cache_control, 'no-cache, no-store, must-revalidate')
	hdr.add_custom('X-Accel-Buffering', 'no') or {
		eprintln('[server] warn=set_sse_header_failed err=${err}')
	}
	return http.new_response(
		status: .ok
		header: hdr
		body:   body
	)
}
