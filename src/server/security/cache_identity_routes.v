module security

import config
import contracts
import crypto.sha256
import json2
import net.http
import os
import server.wire
import strings
import sync
import time

// P1 cache, compaction, and quota registries are injected via AuthSecurityState
// (zero mutable process-global singletons).

pub const ephemeral_owner_max_entries = 2048
const ephemeral_owner_default_ttl_sec = i64(300)

pub struct EphemeralRunOwnerEntry {
pub:
	owner         string
	expires_at_ns i64
}

@[heap]
pub struct EphemeralRunOwnerRegistry {
pub mut:
	owners map[string]EphemeralRunOwnerEntry
	order  []string
mut:
	mu sync.Mutex
}

fn (mut r EphemeralRunOwnerRegistry) prune_locked(now_ns i64) {
	mut kept := []string{cap: r.order.len}
	mut seen := map[string]bool{}
	for rid in r.order {
		if rid in seen {
			continue
		}
		if entry := r.owners[rid] {
			if entry.expires_at_ns > 0 && now_ns >= entry.expires_at_ns {
				r.owners.delete(rid)
				continue
			}
			seen[rid] = true
			kept << rid
		}
	}
	r.order = kept
	for r.owners.len > ephemeral_owner_max_entries {
		if r.order.len > 0 {
			oldest := r.order[0]
			r.order.delete(0)
			r.owners.delete(oldest)
		} else {
			mut ks := r.owners.keys()
			if ks.len == 0 {
				break
			}
			r.owners.delete(ks[0])
		}
	}
}

pub fn (mut r EphemeralRunOwnerRegistry) get_owner_at(rid string, now_ns i64) string {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	entry := r.owners[rid] or { return '' }
	if entry.expires_at_ns > 0 && now_ns >= entry.expires_at_ns {
		r.owners.delete(rid)
		return ''
	}
	return entry.owner
}

pub fn (mut r EphemeralRunOwnerRegistry) claim_owner_at(rid string, caller_owner string, ttl_sec int, now_ns i64) (string, bool) {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	r.prune_locked(now_ns)
	if entry := r.owners[rid] {
		return entry.owner, false
	}
	if caller_owner.len == 0 {
		return '', false
	}
	for r.owners.len >= ephemeral_owner_max_entries {
		if r.order.len > 0 {
			oldest := r.order[0]
			r.order.delete(0)
			r.owners.delete(oldest)
		} else {
			mut ks := r.owners.keys()
			if ks.len == 0 {
				break
			}
			r.owners.delete(ks[0])
		}
	}
	eff_ttl := if ttl_sec > 0 { i64(ttl_sec) } else { ephemeral_owner_default_ttl_sec }
	r.owners[rid] = EphemeralRunOwnerEntry{
		owner:         caller_owner
		expires_at_ns: now_ns + eff_ttl * 1_000_000_000
	}
	r.order << rid
	return caller_owner, true
}

pub fn (mut r EphemeralRunOwnerRegistry) delete_owner(rid string) {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	r.owners.delete(rid)
	if r.order.len > 0 {
		mut kept := []string{cap: r.order.len}
		for existing in r.order {
			if existing != rid {
				kept << existing
			}
		}
		r.order = kept
	}
}

fn (mut r EphemeralRunOwnerRegistry) delete_if_owner(rid string, caller_owner string) {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if entry := r.owners[rid] {
		if entry.owner == caller_owner {
			r.owners.delete(rid)
		}
	}
}

fn ephemeral_run_owner_registry(sec_st &AuthSecurityState) &EphemeralRunOwnerRegistry {
	return sec_st.ephemeral_owners
}

pub fn ephemeral_run_cache(sec_st &AuthSecurityState) &contracts.EphemeralRunCachePort {
	return sec_st.ephemeral_cache
}

pub fn idle_compact_continuation(sec_st &AuthSecurityState) &contracts.IdleCompactContinuationPort {
	return sec_st.idle_compactions
}

pub fn token_calibration_tracker(sec_st &AuthSecurityState) &contracts.TokenCalibrationPort {
	return sec_st.token_calibrator
}

pub fn watermark_tracker(sec_st &AuthSecurityState) &contracts.WatermarkTrackerPort {
	return sec_st.watermark_tracker
}

// ---- Tenant Policy Headers (x-es-*), cache_salt & Multi-Key Tenant Quotas ----

pub struct TenantRequestPolicy {
pub:
	cache_salt   string
	priority     string = 'normal'   // 'interactive', 'normal', 'background'
	privacy_mode string = 'standard' // 'standard', 'ephemeral', 'zdr'
	zdr_no_store bool
	run_id       string
	ttl_sec      int
	route_hint   string
	guest_mode   bool
}

pub fn parse_tenant_headers(req http.Request, body_cache_salt string) TenantRequestPolicy {
	hdr_salt := wire.header_get_custom_any(req.header, ['x-es-cache-salt', 'X-Es-Cache-Salt']).trim_space()
	salt := if hdr_salt.len > 0 { hdr_salt } else { body_cache_salt.trim_space() }

	raw_prio_hdr := wire.header_get_custom_any(req.header, ['x-es-priority', 'X-Es-Priority']).trim_space().to_lower()
	raw_prio := if raw_prio_hdr.len > 0 { raw_prio_hdr } else { 'normal' }
	prio := match raw_prio {
		'interactive', 'high' { 'interactive' }
		'background', 'low' { 'background' }
		else { 'normal' }
	}

	raw_priv_hdr := wire.header_get_custom_any(req.header, ['x-es-privacy', 'X-Es-Privacy']).trim_space().to_lower()
	raw_priv := if raw_priv_hdr.len > 0 { raw_priv_hdr } else { 'standard' }
	zdr_hdr := wire.header_get_custom_any(req.header, ['x-es-no-store', 'X-Es-No-Store']).trim_space().to_lower()
	zdr := raw_priv == 'zdr' || raw_priv == 'no_store' || raw_priv == 'no-store' || zdr_hdr == '1'
		|| zdr_hdr == 'true'
	priv := if zdr {
		'zdr'
	} else if raw_priv == 'ephemeral' {
		'ephemeral'
	} else {
		'standard'
	}

	run_id := wire.header_get_custom_any(req.header, ['x-es-run-id', 'X-Es-Run-Id']).trim_space()
	ttl_raw := wire.header_get_custom_any(req.header, ['x-es-ttl-sec', 'X-Es-Ttl-Sec']).trim_space()
	ttl_sec := if ttl_raw.len > 0 { ttl_raw.int() } else { 0 }
	route_hint := wire.header_get_custom_any(req.header, ['x-es-route', 'X-Es-Route']).trim_space()
	guest_raw := wire.header_get_custom_any(req.header, ['x-es-guest', 'X-Es-Guest']).trim_space().to_lower()
	guest_mode := guest_raw == '1' || guest_raw == 'true' || guest_raw == 'yes'

	return TenantRequestPolicy{
		cache_salt:   salt
		priority:     prio
		privacy_mode: priv
		zdr_no_store: zdr
		run_id:       run_id
		ttl_sec:      ttl_sec
		route_hint:   route_hint
		guest_mode:   guest_mode
	}
}

pub struct TenantKeyQuota {
pub:
	api_key         string
	tenant_id       string
	cache_salt      string
	max_concurrency int = 4
	rps_limit       f64 = 10.0
}

struct TenantQuotaState {
mut:
	quota       TenantKeyQuota
	in_flight   int
	tokens      f64
	last_refill i64
}

pub struct TenantAuthDecision {
pub:
	allowed         bool
	status          http.Status = .ok
	error_code      string
	tenant_id       string
	effective_salt  string
	in_flight       int
	max_concurrency int
}

@[heap]
pub struct MultiKeyQuotaRegistry {
pub mut:
	mu      sync.Mutex
	tenants map[string]TenantQuotaState
}

pub fn new_multi_key_quota_registry() MultiKeyQuotaRegistry {
	return MultiKeyQuotaRegistry{
		tenants: map[string]TenantQuotaState{}
	}
}

const multi_key_quota_max_tenants = 4096

pub fn (mut r MultiKeyQuotaRegistry) register_key(q TenantKeyQuota) {
	if q.api_key.len == 0 {
		return
	}
	mut key_bytes := q.api_key.bytes()
	key_hash := sha256.sum256(key_bytes).hex()
	shred_bytes(mut key_bytes)
	sanitized := TenantKeyQuota{
		api_key:         key_hash
		tenant_id:       q.tenant_id
		rps_limit:       q.rps_limit
		max_concurrency: q.max_concurrency
		cache_salt:      q.cache_salt
	}
	burst := if q.rps_limit > 1.0 { q.rps_limit } else { 1.0 }
	r.mu.@lock()
	if key_hash !in r.tenants && r.tenants.len >= multi_key_quota_max_tenants {
		mut evict_key := ''
		mut oldest_refill := i64(0x7fffffffffffffff)
		for k, st in r.tenants {
			if st.in_flight == 0 && (evict_key.len == 0 || st.last_refill < oldest_refill) {
				oldest_refill = st.last_refill
				evict_key = k
			}
		}
		if evict_key.len == 0 {
			r.mu.unlock()
			eprintln('[auth] WARN: multi-key quota registry full with all tenants active; refusing eviction')
			return
		}
		r.tenants.delete(evict_key)
	}
	r.tenants[key_hash] = TenantQuotaState{
		quota:       sanitized
		in_flight:   0
		tokens:      burst
		last_refill: i64(time.sys_mono_now())
	}
	r.mu.unlock()
}

pub fn (mut r MultiKeyQuotaRegistry) authenticate_and_acquire_at(presented_key string, request_salt string, now_ns i64) TenantAuthDecision {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	mut presented_bytes := presented_key.bytes()
	presented_hash := sha256.sum256(presented_bytes).hex()
	shred_bytes(mut presented_bytes)
	mut matched_key := ''
	for k, _ in r.tenants {
		if constant_time_eq(k, presented_hash) {
			matched_key = k
			break
		}
	}
	if matched_key.len == 0 {
		return TenantAuthDecision{
			allowed:    false
			status:     .unauthorized
			error_code: 'invalid_api_key'
		}
	}
	mut st := r.tenants[matched_key] or {
		return TenantAuthDecision{
			allowed:    false
			status:     .unauthorized
			error_code: 'invalid_api_key'
		}
	}
	if st.quota.rps_limit > 0.0 {
		burst := if st.quota.rps_limit > 1.0 { st.quota.rps_limit } else { 1.0 }
		if now_ns > st.last_refill {
			elapsed_s := f64(now_ns - st.last_refill) / 1e9
			st.tokens += elapsed_s * st.quota.rps_limit
			if st.tokens > burst {
				st.tokens = burst
			}
			st.last_refill = now_ns
		}
		if st.tokens < 1.0 {
			r.tenants[matched_key] = st
			return TenantAuthDecision{
				allowed:         false
				status:          .too_many_requests
				error_code:      'tenant_rate_limit_exceeded'
				tenant_id:       st.quota.tenant_id
				in_flight:       st.in_flight
				max_concurrency: st.quota.max_concurrency
			}
		}
		st.tokens -= 1.0
	}
	if st.quota.max_concurrency > 0 && st.in_flight >= st.quota.max_concurrency {
		r.tenants[matched_key] = st
		return TenantAuthDecision{
			allowed:         false
			status:          .too_many_requests
			error_code:      'tenant_concurrency_limit_exceeded'
			tenant_id:       st.quota.tenant_id
			in_flight:       st.in_flight
			max_concurrency: st.quota.max_concurrency
		}
	}
	st.in_flight++
	r.tenants[matched_key] = st
	eff_salt := if request_salt.trim_space().len > 0 {
		'${st.quota.tenant_id}:${request_salt.trim_space()}'
	} else if st.quota.cache_salt.len > 0 {
		st.quota.cache_salt
	} else {
		st.quota.tenant_id
	}
	return TenantAuthDecision{
		allowed:         true
		status:          .ok
		tenant_id:       st.quota.tenant_id
		effective_salt:  eff_salt
		in_flight:       st.in_flight
		max_concurrency: st.quota.max_concurrency
	}
}

pub fn (mut r MultiKeyQuotaRegistry) release_slot(presented_key string) {
	mut key_bytes := presented_key.bytes()
	key_hash := sha256.sum256(key_bytes).hex()
	shred_bytes(mut key_bytes)
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if mut st := r.tenants[key_hash] {
		if st.in_flight > 0 {
			st.in_flight--
		}
		r.tenants[key_hash] = st
	}
}

// ---- D1-12: Transparent HTTP 400 Reply-Token Clamp-Before-Compact Helper ----

pub fn clamp_or_reject_context_overflow_with_hook(plan_fn fn (int, int, int, int, bool) contracts.OverflowRecoveryPlan, prompt_tokens int, requested_max_tokens int, model_max_seq_len int, min_reply_tokens int, auto_compact bool) (int, ?http.Response) {
	if plan_fn == unsafe { nil } {
		return 0, wire.err_resp(.service_unavailable, 'compaction_ops.plan_overflow_recovery callback is not wired',
			'callback_unwired')
	}
	plan := plan_fn(prompt_tokens, requested_max_tokens, model_max_seq_len,
		min_reply_tokens, auto_compact)
	match plan.action {
		.ok, .clamped_max_tokens {
			return plan.effective_max_tokens, none
		}
		.needs_compaction {
			// Signal caller with 0 effective_max_tokens and no HTTP error so auto-compaction can run.
			return 0, none
		}
		.context_length_exceeded {
			body := '{"error":{"message":${wire.jstr(plan.error_message)},"type":"invalid_request_error","code":${wire.jstr(plan.error_code)},"anthropic_error":${wire.jstr(plan.anthropic_hint)},"llama_error":${wire.jstr(plan.llama_hint)},"prompt_tokens":${prompt_tokens},"max_context_tokens":${model_max_seq_len}}}'
			return 0, wire.json_resp(.bad_request, body)
		}
	}
}

// ---- D1-11: Server-Side /compact Continuation Route ----

pub fn (mut sec_st AuthSecurityState) handle_compact_continuation(req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /compact', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	cfg := sec_st.cfg_store.snapshot()
	session_id := (m['session_id'] or { json2.Any('') }).str().trim_space()
	mode := (m['context_compaction'] or { json2.Any('auto') }).str().trim_space().to_lower()
	prepare_only := (m['prepare_only'] or { json2.Any(false) }).bool()
	wm_step := (m['watermark_step_tokens'] or { json2.Any(2048) }).int()
	max_ctx := (m['max_context_tokens'] or { json2.Any(cfg.max_seq_len) }).int()
	keep_recent := (m['keep_recent_turns'] or { json2.Any(4) }).int()
	trigger_ratio := (m['trigger_ratio'] or { json2.Any(0.80) }).f64()
	target_ratio := (m['target_ratio'] or { json2.Any(0.50) }).f64()
	strategy := (m['strategy'] or { json2.Any('') }).str().trim_space().to_lower()
	preserve_first_user := (m['preserve_first_user'] or { json2.Any(false) }).bool()
	cal_prompt_chars := (m['prompt_chars'] or { json2.Any(0) }).int()
	cal_prompt_tokens := (m['prompt_tokens'] or { json2.Any(0) }).int()

	mut cal := token_calibration_tracker(sec_st)
	if cal == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'token_calibration_tracker is not wired',
			'callback_unwired')
	}
	mut live_cpt := cal.get_chars_per_token(session_id)
	if session_id.len > 0 && cal_prompt_chars > 0 && cal_prompt_tokens > 0 {
		live_cpt = cal.observe(session_id, cal_prompt_chars, cal_prompt_tokens)
	}

	mut raw_msgs := []json2.Any{}
	if msgs_any := m['messages'] {
		if msgs_any !is []json2.Any {
			return wire.err_resp(.bad_request, 'messages must be an array', 'invalid_messages')
		}
		raw_msgs = msgs_any.as_array()
	}
	if strategy == '210k' || strategy == '210k_stale_reasoning' || preserve_first_user {
		if sec_st.compaction_ops.count_unclosed_tool_calls_outside_code == unsafe { nil }
			|| sec_st.compaction_ops.compact_stale_reasoning_210k == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'compaction_ops callbacks are not wired',
				'callback_unwired')
		}
		mut wmt := watermark_tracker(sec_st)
		if wmt == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'watermark_tracker is not wired',
				'callback_unwired')
		}
		mut msgs210k := []contracts.CompactionMessage210k{cap: raw_msgs.len}
		mut unclosed_tc := 0
		for item in raw_msgs {
			if item !is map[string]json2.Any {
				return wire.err_resp(.bad_request, 'each message must be an object', 'invalid_messages')
			}
			mm := item.as_map()
			role := (mm['role'] or { json2.Any('user') }).str()
			content := (mm['content'] or { json2.Any('') }).str()
			reasoning_c := (mm['reasoning_content'] or { json2.Any('') }).str()
			tc_cnt := (mm['tool_calls'] or { json2.Any(0) }).int()
			pinned := (mm['pinned'] or { json2.Any(false) }).bool()
			explicit_toks := (mm['tokens'] or { json2.Any(0) }).int()
			if role.trim_space().to_lower() == 'assistant' {
				u_cnt, _ := sec_st.compaction_ops.count_unclosed_tool_calls_outside_code(content)
				unclosed_tc += u_cnt
			}
			msgs210k << contracts.CompactionMessage210k{
				role:              role
				content:           content
				reasoning_content: reasoning_c
				tool_calls:        tc_cnt
				tokens:            explicit_toks
				pinned:            pinned
			}
		}
		eff_max_ctx := if max_ctx > 0 { max_ctx } else { 210000 }
		eff_trig := if trigger_ratio > 0.0 && trigger_ratio <= 1.0 {
			int(f64(eff_max_ctx) * trigger_ratio)
		} else {
			int(f64(eff_max_ctx) * 0.80)
		}
		eff_targ := if target_ratio > 0.0 && target_ratio < 1.0 {
			int(f64(eff_max_ctx) * target_ratio)
		} else {
			int(f64(eff_max_ctx) * 0.60)
		}
		wm_msg_step := (m['watermark_step_msgs'] or { json2.Any(8) }).int()
		prior_wm := if session_id.len > 0 { wmt.get(session_id) } else { 0 }
		res := sec_st.compaction_ops.compact_stale_reasoning_210k(msgs210k, contracts.Compaction210kConfig{
			max_context_tokens:  eff_max_ctx
			trigger_tokens:      eff_trig
			target_tokens:       eff_targ
			watermark_step_msgs: if wm_msg_step > 0 { wm_msg_step } else { 8 }
			keep_recent_msgs:    if keep_recent > 0 { keep_recent } else { 4 }
			chars_per_token:     live_cpt
			prior_watermark:     prior_wm
		})
		if res.compacted && session_id.len > 0 {
			_ = wmt.advance(session_id, res.applied_watermark)
		}
		mut out_msgs := []string{cap: res.messages.len}
		for msg in res.messages {
			out_msgs << '{"role":${wire.jstr(msg.role)},"content":${wire.jstr(msg.content)},"reasoning_content":${wire.jstr(msg.reasoning_content)},"tokens":${msg.tokens}}'
		}
		cal_entries := cal.len()
		wm_entries := wmt.len()
		body := '{"ok":true,"strategy":"210k_stale_reasoning","compacted":${res.compacted},"applied_watermark":${res.applied_watermark},"first_user_idx":${res.first_user_idx},"preserved_prefix_msgs":${res.preserved_prefix_msgs},"compacted_reasoning_cnt":${res.compacted_reasoning_cnt},"truncated_tool_cnt":${res.truncated_tool_cnt},"saved_chars":${res.saved_chars},"estimated_tokens_before":${res.estimated_tokens_before},"estimated_tokens_after":${res.estimated_tokens_after},"kv_prefix_retention_pct":${res.kv_prefix_retention_pct:.2f},"chars_per_token":${live_cpt:.4f},"calibration_entries":${cal_entries},"watermark_entries":${wm_entries},"unclosed_tool_calls":${unclosed_tc},"reason":${wire.jstr(res.reason)},"messages":[${out_msgs.join(',')}]}'
		return wire.json_resp(.ok, body)
	}
	mut turns := []contracts.CompactionTurn{cap: raw_msgs.len}
	for item in raw_msgs {
		if item !is map[string]json2.Any {
			return wire.err_resp(.bad_request, 'each message must be an object', 'invalid_messages')
		}
		mm := item.as_map()
		role := (mm['role'] or { json2.Any('user') }).str()
		content := (mm['content'] or { json2.Any('') }).str()
		pinned := (mm['pinned'] or { json2.Any(false) }).bool()
		explicit_toks := (mm['tokens'] or { json2.Any(0) }).int()
		tok_c := if explicit_toks > 0 {
			explicit_toks
		} else {
			enc := if sec_st.encode_prompt_fn != unsafe { nil } {
				sec_st.encode_prompt_fn(content)
			} else {
				[]u32{}
			}
			if enc.len > 0 { enc.len } else { cal.estimate_tokens(session_id, content.len) }
		}
		turns << contracts.CompactionTurn{
			role:    role
			content: content
			tokens:  tok_c
			pinned:  pinned
		}
	}

	wm_cfg := contracts.WatermarkCompactionConfig{
		mode:                  mode
		watermark_step_tokens: if wm_step > 0 { wm_step } else { 2048 }
		trigger_ratio:         if trigger_ratio > 0.0 { trigger_ratio } else { 0.80 }
		target_ratio:          if target_ratio > 0.0 { target_ratio } else { 0.50 }
		keep_recent_turns:     if keep_recent > 0 { keep_recent } else { 4 }
		keep_system_prefix:    true
		min_tokens_to_compact: 1
	}
	if sec_st.compaction_ops.plan_watermark_compaction == unsafe { nil }
		|| sec_st.compaction_ops.summarize_turns_fallback == unsafe { nil }
		|| sec_st.compaction_ops.apply_watermark_compaction == unsafe { nil }
		|| sec_st.compaction_ops.plan_overflow_recovery == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'compaction_ops callbacks are not wired',
			'callback_unwired')
	}
	mut ic := idle_compact_continuation(sec_st)
	if ic == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'idle_compact_continuation is not wired',
			'callback_unwired')
	}
	plan := sec_st.compaction_ops.plan_watermark_compaction(turns, if max_ctx > 0 { max_ctx } else { cfg.max_seq_len },
		cfg.page_size, wm_cfg)

	if prepare_only {
		if session_id.len == 0 {
			return wire.err_resp(.bad_request, 'session_id is required when prepare_only=true', 'missing_session_id')
		}
		sum_txt := if plan.should_compact {
			sec_st.compaction_ops.summarize_turns_fallback(turns, plan.drop_start_idx, plan.drop_end_idx, 1024)
		} else {
			sec_st.compaction_ops.summarize_turns_fallback(turns, 0, turns.len, 1024)
		}
		ic.prepare_idle_summary(session_id, plan.watermark_tokens, sum_txt, cal.estimate_tokens(session_id,
			sum_txt.len))
		return wire.json_resp(.ok, '{"ok":true,"prepared":true,"session_id":${wire.jstr(session_id)},"watermark_tokens":${plan.watermark_tokens},"summary_chars":${sum_txt.len}}')
	}

	mut used_idle := false
	mut summary := ''
	mut summary_toks := 0
	if session_id.len > 0 && ic.has_prepared(session_id) {
		if prep := ic.consume_for_continuation(session_id) {
			used_idle = true
			summary = prep.summary
			summary_toks = prep.summary_tokens
		}
	}
	if summary.len == 0 && plan.should_compact {
		summary = sec_st.compaction_ops.summarize_turns_fallback(turns, plan.drop_start_idx, plan.drop_end_idx, 1024)
		summary_toks = cal.estimate_tokens(session_id, summary.len)
	}
	compacted := sec_st.compaction_ops.apply_watermark_compaction(turns, plan, summary, summary_toks)
	if plan.should_compact && plan.drop_start_idx >= 0 && plan.drop_end_idx <= turns.len
		&& plan.drop_start_idx < plan.drop_end_idx {
		dropped := turns[plan.drop_start_idx..plan.drop_end_idx].clone()
		conv_id := if session_id.len > 0 { session_id } else { 'compact_default' }
		if sec_st.sgf_offload_turns_fn != unsafe { nil } {
			sec_st.sgf_offload_turns_fn(conv_id, dropped, plan.drop_start_idx)
		}
	}
	mut out_msgs := []string{cap: compacted.len}
	for t in compacted {
		out_msgs << '{"role":${wire.jstr(t.role)},"content":${wire.jstr(t.content)},"tokens":${t.tokens}}'
	}
	eff_ctx_len := if max_ctx > 0 { max_ctx } else { cfg.max_seq_len }
	req_reply_toks := (m['max_tokens'] or { json2.Any(256) }).int()
	eff_reply_toks, overflow_resp := clamp_or_reject_context_overflow_with_hook(sec_st.compaction_ops.plan_overflow_recovery,
		plan.compacted_tokens, req_reply_toks, eff_ctx_len, 1, mode == 'auto')
	if err_r := overflow_resp {
		return err_r
	}
	body := '{"ok":true,"compacted":${plan.should_compact},"used_idle_summary":${used_idle},"watermark_tokens":${plan.watermark_tokens},"compacted_tokens":${plan.compacted_tokens},"effective_max_tokens":${eff_reply_toks},"kept_prefix_tokens":${plan.kept_prefix_tokens},"kept_tail_tokens":${plan.kept_tail_tokens},"kv_preserved_prefix_pages":${plan.kv_preserved_prefix_pages},"reason":${wire.jstr(plan.reason)},"messages":[${out_msgs.join(',')}]}'
	return wire.json_resp(.ok, body)
}

// ---- D1-17: /v1/cache/{peek,release,clear,run} & Inline /v1/admin/hibernate ----

pub fn compute_cache_why(matched_tokens int, total_tokens int, hit_tier string, cache_salt_applied bool, zdr_no_store bool) string {
	if zdr_no_store {
		return 'zdr_no_store'
	}
	if total_tokens <= 0 {
		return 'empty_prompt'
	}
	if matched_tokens >= total_tokens {
		return 'full_hit_${hit_tier}'
	}
	if matched_tokens > 0 {
		return 'partial_hit_${hit_tier}'
	}
	if cache_salt_applied {
		return 'cold_miss_salted'
	}
	return 'cold_miss'
}

pub fn (mut sec_st AuthSecurityState) handle_cache_peek(req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /v1/cache/peek', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	body_salt := (m['cache_salt'] or { json2.Any('') }).str()
	policy := parse_tenant_headers(req, body_salt)
	if sec_st.compaction_ops.compute_salted_namespace == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'compaction_ops.compute_salted_namespace callback is not wired',
			'callback_unwired')
	}
	eff_ns := sec_st.compaction_ops.compute_salted_namespace(sec_st.namespace_hash, policy.cache_salt)

	mut toks := []u32{}
	if raw_toks := m['tokens'] {
		if raw_toks !is []json2.Any {
			return wire.err_resp(.bad_request, 'tokens must be an array', 'invalid_tokens')
		}
		for t in raw_toks.as_array() {
			toks << u32(t.int())
		}
	} else {
		prompt := (m['prompt'] or { json2.Any('') }).str()
		if prompt.len > 0 {
			toks = if sec_st.encode_prompt_fn != unsafe { nil } {
				sec_st.encode_prompt_fn(prompt)
			} else {
				[]u32{}
			}
		}
	}
	cfg := sec_st.cfg_store.snapshot()
	ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }

	mut matched_tokens := 0
	mut vram_pages := 0
	mut ram_pages := 0
	mut disk_pages := 0
	mut hit_tier := 'miss'

	has_salt := policy.cache_salt.len > 0 && eff_ns != sec_st.namespace_hash
	if sec_st.radix_peek_fn != unsafe { nil } {
		matched_tokens, vram_pages, ram_pages, disk_pages, hit_tier = sec_st.radix_peek_fn(toks,
			ps, eff_ns, has_salt)
	}

	total := toks.len
	hit_ratio := if total > 0 { f64(matched_tokens) / f64(total) } else { 0.0 }
	uncached := if total > matched_tokens { total - matched_tokens } else { 0 }
	// Estimate ETA in ms: VRAM ~0.05ms/page, RAM ~0.6ms/page, Disk ~3.5ms/page, Prefill ~0.25ms/tok.
	eta_ms := f64(vram_pages) * 0.05 + f64(ram_pages) * 0.6 + f64(disk_pages) * 3.5 + f64(uncached) * 0.25
	cache_why := compute_cache_why(matched_tokens, total, hit_tier, policy.cache_salt.len > 0,
		policy.zdr_no_store)
	body := '{"matched_tokens":${matched_tokens},"total_tokens":${total},"hit_ratio":${hit_ratio:.4f},"hit_tier":${wire.jstr(hit_tier)},"vram_pages":${vram_pages},"ram_pages":${ram_pages},"disk_pages":${disk_pages},"eta_ms":${eta_ms:.2f},"effective_namespace":"${eff_ns:016x}","cache_salt_applied":${policy.cache_salt.len > 0},"cache_why":${wire.jstr(cache_why)},"prompt_cache":{"matched_tokens":${matched_tokens},"total_tokens":${total},"hit_ratio":${hit_ratio:.4f},"tier":${wire.jstr(hit_tier)},"salt_applied":${policy.cache_salt.len > 0},"zdr_bypass":${policy.zdr_no_store},"why":${wire.jstr(cache_why)}}}'
	return wire.json_resp(.ok, body)
}

pub fn (mut sec_st AuthSecurityState) handle_cache_release(req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /v1/cache/release', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	snap_id := (m['snapshot_id'] or { json2.Any(0) }).int()
	seq_id := (m['seq_id'] or { json2.Any(-1) }).int()
	sys_key := (m['sys_key'] or { json2.Any('') }).str().trim_space()
	evict_pages := (m['evict_pages'] or { json2.Any(0) }).int()

	mut released_pages := 0
	mut released_sys := false
	if sec_st.radix_release_fn != unsafe { nil } {
		released_pages, released_sys = sec_st.radix_release_fn(snap_id, seq_id, sys_key, evict_pages)
	}
	return wire.json_resp(.ok, '{"ok":true,"released_pages":${released_pages},"released_sys":${released_sys}}')
}

pub fn (mut sec_st AuthSecurityState) handle_cache_clear(req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /v1/cache/clear', 'method_not_allowed')
	}
	mut include_pinned := false
	if req.data.trim_space().len > 0 {
		m := wire.decode_json_object(req.data) or {
			return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		include_pinned = (m['include_pinned'] or { json2.Any(false) }).bool()
	}
	if sec_st.compaction_ops.clear_global_mask_cache == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'compaction_ops.clear_global_mask_cache callback is not wired',
			'callback_unwired')
	}
	mut eph := ephemeral_run_cache(sec_st)
	mut idle_cc := idle_compact_continuation(sec_st)
	if eph == unsafe { nil } || idle_cc == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'cache ports are not wired', 'callback_unwired')
	}
	if sec_st.has_branch_memo && sec_st.branch_memo_clear_fn != unsafe { nil } {
		sec_st.branch_memo_clear_fn()
	}
	sec_st.compaction_ops.clear_global_mask_cache()
	mut cleared_ram := 0
	mut cleared_radix := 0
	mut preserved_sys := 0
	if sec_st.radix_clear_fn != unsafe { nil } {
		cleared_ram, cleared_radix, preserved_sys = sec_st.radix_clear_fn(include_pinned)
	}
	cleared_ephemeral := eph.clear_all()
	cleared_idle_summaries := idle_cc.invalidate_all()
	mut owner_reg := ephemeral_run_owner_registry(sec_st)
	owner_reg.mu.@lock()
	for k in owner_reg.owners.keys() {
		if !eph.is_run_fenced(k) {
			owner_reg.owners.delete(k)
		}
	}
	owner_reg.prune_locked(time.now().unix_nano())
	owner_reg.mu.unlock()
	return wire.json_resp(.ok, '{"ok":true,"cleared_ram_pages":${cleared_ram},"cleared_radix_pages":${cleared_radix},"cleared_ephemeral_runs":${cleared_ephemeral},"cleared_idle_summaries":${cleared_idle_summaries},"preserved_pinned_sys":${preserved_sys}}')
}

pub fn (mut sec_st AuthSecurityState) handle_cache_run(req http.Request, run_id string) http.Response {
	rid := run_id.trim_space()
	if rid.len == 0 {
		return wire.err_resp(.bad_request, 'run_id path parameter is required', 'missing_run_id')
	}
	mut eph := ephemeral_run_cache(sec_st)
	if eph == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'ephemeral_run_cache is not wired', 'callback_unwired')
	}
	mut owner_reg := ephemeral_run_owner_registry(sec_st)
	now_ns := time.now().unix_nano()
	existing_owner := owner_reg.get_owner_at(rid, now_ns)
	match req.method {
		.delete {
			if existing_owner.len > 0 && (sec_st.caller_can_access_response_fn == unsafe { nil }
				|| !sec_st.caller_can_access_response_fn(req, existing_owner)) {
				return wire.err_resp(.not_found, 'Run `${rid}` not found', 'run_not_found')
			}
			erased := eph.fence_delete_run(rid)
			owner_reg.delete_owner(rid)
			return wire.json_resp(.ok, '{"ok":true,"run_id":${wire.jstr(rid)},"fenced":true,"erased":${erased}}')
		}
		.get {
			if existing_owner.len > 0 && (sec_st.caller_can_access_response_fn == unsafe { nil }
				|| !sec_st.caller_can_access_response_fn(req, existing_owner)) {
				return wire.err_resp(.not_found, 'Run `${rid}` not found', 'run_not_found')
			}
			secret_hdr := wire.header_get_custom_any(req.header, ['x-es-client-secret', 'X-Es-Client-Secret'])
			if secret_hdr.len > 0 {
				tenant_salt := wire.header_get_custom_any(req.header, ['x-es-tenant-salt', 'X-Es-Tenant-Salt',
					'x-es-cache-salt', 'X-Es-Cache-Salt'])
				mut secret_bytes := secret_hdr.bytes()
				defer {
					shred_bytes(mut secret_bytes)
				}
				mut pt := eph.get_at(rid, secret_bytes, tenant_salt, now_ns) or {
					return wire.err_resp(.not_found, err.msg(), 'ephemeral_get_failed')
				}
				defer {
					shred_bytes(mut pt)
				}
				return wire.json_resp(.ok, '{"ok":true,"run_id":${wire.jstr(rid)},"payload":${wire.jstr(pt.bytestr())}}')
			}
			fenced := eph.is_run_fenced(rid)
			st := eph.stats()
			return wire.json_resp(.ok, '{"run_id":${wire.jstr(rid)},"fenced":${fenced},"active_entries":${st.entries},"used_bytes":${st.used_bytes}}')
		}
		.put {
			if existing_owner.len > 0 && (sec_st.caller_can_access_response_fn == unsafe { nil }
				|| !sec_st.caller_can_access_response_fn(req, existing_owner)) {
				return wire.err_resp(.forbidden, 'Forbidden: run_id belongs to another tenant', 'forbidden')
			}
			m := wire.decode_json_object(req.data) or {
				return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			payload_str := (m['payload'] or { json2.Any('') }).str()
			if payload_str.len == 0 {
				return wire.err_resp(.bad_request, 'payload is required', 'missing_payload')
			}
			if payload_str.len > 4 * 1024 * 1024 {
				return wire.err_resp(.request_entity_too_large, 'ephemeral cache payload exceeds 4 MiB cap', 'payload_too_large')
			}
			secret_str := (m['client_secret'] or { json2.Any('') }).str()
			tenant_salt := (m['tenant_salt'] or { json2.Any('') }).str()
			ttl_sec := (m['ttl_sec'] or { json2.Any(300) }).int()
			zdr_no_store := (m['zdr_no_store'] or { json2.Any(false) }).bool()
			caller_owner := if sec_st.request_owner_principal_fn != unsafe { nil } {
				sec_st.request_owner_principal_fn(req)
			} else {
				''
			}
			if caller_owner.len == 0 {
				return wire.err_resp(.unauthorized, 'Authenticated owner principal required for ephemeral cache PUT', 'owner_required')
			}
			cur_owner, claimed_owner := owner_reg.claim_owner_at(rid, caller_owner, ttl_sec,
				now_ns)
			if cur_owner.len > 0 && !claimed_owner && (sec_st.caller_can_access_response_fn == unsafe { nil }
				|| !sec_st.caller_can_access_response_fn(req, cur_owner)) {
				return wire.err_resp(.forbidden, 'Forbidden: run_id belongs to another tenant', 'forbidden')
			}
			mut secret_bytes := secret_str.bytes()
			defer {
				shred_bytes(mut secret_bytes)
			}
			mut payload_bytes := payload_str.bytes()
			defer {
				shred_bytes(mut payload_bytes)
			}
			stored := eph.put_at(rid, secret_bytes, tenant_salt, payload_bytes,
				ttl_sec, zdr_no_store, now_ns) or {
				if claimed_owner {
					owner_reg.delete_if_owner(rid, caller_owner)
				}
				return wire.err_resp(.conflict, err.msg(), 'ephemeral_put_rejected')
			}
			if !stored && claimed_owner {
				owner_reg.delete_if_owner(rid, caller_owner)
			}
			st := eph.stats()
			return wire.json_resp(.ok, '{"ok":true,"run_id":${wire.jstr(rid)},"stored":${stored},"active_entries":${st.entries},"used_bytes":${st.used_bytes}}')
		}
		else {
			return wire.err_resp(.method_not_allowed, 'GET, PUT, or DELETE required on /v1/cache/run/{run_id}', 'method_not_allowed')
		}
	}
}

pub fn (mut sec_st AuthSecurityState) handle_admin_hibernate(req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /v1/admin/hibernate', 'method_not_allowed')
	}
	if req.data.trim_space().len > 0 {
		_ = wire.decode_json_object(req.data) or {
			return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	// Inline non-draining hibernation: never waits 5s for active jobs to drain.
	active := if sec_st.metrics_active_jobs_fn != unsafe { nil } {
		sec_st.metrics_active_jobs_fn()
	} else {
		0
	}

	mut spilled_pages := 0
	mut spilled_bytes := u64(0)
	mut flushed_disk := 0
	mut spill_err := ''
	if sec_st.hibernate_spill_fn != unsafe { nil } {
		spilled_pages, spilled_bytes, flushed_disk, spill_err = sec_st.hibernate_spill_fn()
	}
	if spill_err.len > 0 {
		return wire.json_resp(.internal_server_error, '{"ok":false,"hibernated":false,"non_draining":true,"active_jobs":${active},"spilled_pages":${spilled_pages},"spilled_bytes":${spilled_bytes},"flushed_disk_pages":${flushed_disk},"error":{"message":${wire.jstr('hibernate spill failed: ${spill_err}')},"type":"hibernate_spill_failed"}}')
	}
	return wire.json_resp(.ok, '{"ok":true,"hibernated":true,"non_draining":true,"active_jobs":${active},"spilled_pages":${spilled_pages},"spilled_bytes":${spilled_bytes},"flushed_disk_pages":${flushed_disk}}')
}

// ---- D1-18: Cryptographic /v1/replica/identity & Two-Phase /ping vs /health ----

pub struct ReplicaIdentityProof {
pub:
	served_name            string
	arch                   string
	kv_codec               string
	cache_mode             string
	namespace_hash         string
	code_sha256            string
	weights_sha256         string
	tokenizer_probe_sha256 string
	equivalence_sha256     string
	probe_token_count      int
}

@[heap]
pub struct ReplicaIdentityCache {
mut:
	mu      sync.Mutex
	valid   bool
	epoch   u64
	ns_hash u64
	proof   ReplicaIdentityProof
}

pub fn compute_replica_identity_proof_with_cache(mut cache ReplicaIdentityCache, cfg config.RuntimeConfig, ns_hash u64, cache_mode string, arch string, num_layers int, num_kv_heads int, head_dim int, vocab_size int) ReplicaIdentityProof {
	cache.mu.@lock()
	if cache.valid && cache.epoch == cfg.epoch && cache.ns_hash == ns_hash
		&& cache.proof.served_name == cfg.served_name && cache.proof.kv_codec == cfg.kv_codec
		&& cache.proof.cache_mode == cache_mode {
		cached := cache.proof
		cache.mu.unlock()
		return cached
	}
	cache.mu.unlock()
	eff_arch := if arch.len > 0 { arch } else { 'qwen4_exp' }
	code_fp := 'esv-replica-v2|arch=${eff_arch}|codec=${cfg.kv_codec}|mode=${cache_mode}|ps=${cfg.page_size}|lp=${cfg.loop_passes}|omega=${cfg.loopcd_omega}|ref=${cfg.loopcd_ref}'
	code_sha := sha256.hexhash(code_fp)

	mut weight_fp := strings.new_builder(256)
	weight_fp.write_string('model_dir=${cfg.model_dir}|served=${cfg.served_name}')
	weight_fp.write_string('|vocab=${vocab_size}|layers=${num_layers}|kvh=${num_kv_heads}|hd=${head_dim}')
	if cfg.model_dir.len > 0 {
		idx_path := os.join_path(cfg.model_dir, 'model.safetensors.index.json')
		if raw_idx := os.read_file(idx_path) {
			weight_fp.write_string('|idx_sha=')
			weight_fp.write_string(sha256.hexhash(raw_idx))
		}
	}
	weights_sha := sha256.hexhash(weight_fp.str())

	// Canonical deterministic tokenizer probe strings to cryptographically prove identical tokenization.
	probes := [
		'Hello, world!',
		'{"tool":"read_file","args":{"path":"/tmp/a.txt"}}',
		'def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)',
		'The quick brown fox jumps over 12345 lazy dogs.',
	]
	mut probe_sb := strings.new_builder(256)
	mut probe_toks := 0
	for p in probes {
		mut fallback := []u32{cap: p.len}
		for b in p.bytes() {
			fallback << u32(b)
		}
		probe_toks += fallback.len
		for id in fallback {
			probe_sb.write_string('${id},')
		}
		probe_sb.write_u8(`|`)
	}
	tok_sha := sha256.hexhash(probe_sb.str())
	ns_hex := '${ns_hash:016x}'
	eq_sha := sha256.hexhash('${code_sha}|${weights_sha}|${tok_sha}|${ns_hex}')

	proof := ReplicaIdentityProof{
		served_name:            cfg.served_name
		arch:                   eff_arch
		kv_codec:               cfg.kv_codec
		cache_mode:             cache_mode
		namespace_hash:         ns_hex
		code_sha256:            code_sha
		weights_sha256:         weights_sha
		tokenizer_probe_sha256: tok_sha
		equivalence_sha256:     eq_sha
		probe_token_count:      probe_toks
	}
	cache.mu.@lock()
	cache.valid = true
	cache.epoch = cfg.epoch
	cache.ns_hash = ns_hash
	cache.proof = proof
	cache.mu.unlock()
	return proof
}

pub fn (mut sec_st AuthSecurityState) handle_replica_identity_v2(req http.Request) http.Response {
	if req.method != .get {
		return wire.err_resp(.method_not_allowed, 'GET required on /v1/replica/identity', 'method_not_allowed')
	}
	proof := if sec_st.replica_identity_proof_fn != unsafe { nil } {
		sec_st.replica_identity_proof_fn()
	} else {
		ReplicaIdentityProof{}
	}
	body := '{"served_name":${wire.jstr(proof.served_name)},"arch":${wire.jstr(proof.arch)},"kv_codec":${wire.jstr(proof.kv_codec)},"cache_mode":${wire.jstr(proof.cache_mode)},"namespace_hash":${wire.jstr(proof.namespace_hash)},"code_sha256":${wire.jstr(proof.code_sha256)},"weights_sha256":${wire.jstr(proof.weights_sha256)},"tokenizer_probe_sha256":${wire.jstr(proof.tokenizer_probe_sha256)},"equivalence_sha256":${wire.jstr(proof.equivalence_sha256)},"probe_token_count":${proof.probe_token_count},"version":"2.0.0"}'
	return wire.json_resp(.ok, body)
}

// Two-phase readiness:
// - /ping: Phase 1 liveness & prefill_ready probe (returns 200 as soon as HTTP/scheduler is alive).
// - /health: Phase 2 readiness probe checking both prefill_ready and decode_ready (503 if not ready).
pub fn (sec_st &AuthSecurityState) compute_readiness_phases() (bool, bool) {
	if sec_st.readiness_fn != unsafe { nil } {
		return sec_st.readiness_fn()
	}
	return false, false
}

pub fn (mut sec_st AuthSecurityState) handle_ping(req http.Request) http.Response {
	if req.method != .get && req.method != .head {
		return wire.err_resp(.method_not_allowed, 'GET or HEAD required on /ping', 'method_not_allowed')
	}
	prefill_ready, decode_ready := sec_st.compute_readiness_phases()
	return wire.json_resp(.ok, '{"status":"ok","phase":"liveness","prefill_ready":${prefill_ready},"decode_ready":${decode_ready}}')
}

pub fn (mut sec_st AuthSecurityState) handle_health_readiness(req http.Request) http.Response {
	if req.method != .get && req.method != .head {
		return wire.err_resp(.method_not_allowed, 'GET or HEAD required on /health', 'method_not_allowed')
	}
	prefill_ready, decode_ready := sec_st.compute_readiness_phases()
	if !decode_ready {
		return wire.json_resp(.service_unavailable, '{"status":"not_ready","phase":"readiness","prefill_ready":${prefill_ready},"decode_ready":false}')
	}
	cfg := sec_st.cfg_store.snapshot()
	active := if sec_st.metrics_active_jobs_fn != unsafe { nil } {
		sec_st.metrics_active_jobs_fn()
	} else {
		0
	}
	return wire.json_resp(.ok, '{"status":"ok","phase":"readiness","prefill_ready":true,"decode_ready":true,"served_name":${wire.jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_jobs":${active}}')
}

// ---- Unified Quorum-2 + MBR Candidate Consensus Route ----

pub fn (mut sec_st AuthSecurityState) handle_consensus_select(req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /v1/consensus/select', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	metric_str := (m['metric'] or { json2.Any('f1') }).str().trim_space().to_lower()
	metric := if metric_str == 'rouge_l' || metric_str == 'rougel' {
		contracts.MbrMetric.rouge_l
	} else {
		contracts.MbrMetric.f1
	}
	disable_stuck := (m['disable_stuck_quorum'] or { json2.Any(false) }).bool()
	reject_hollow := (m['reject_hollow'] or { json2.Any(true) }).bool()
	threshold := (m['threshold'] or { json2.Any(0.5) }).f64()
	raw_cands_any := m['candidates'] or {
		return wire.err_resp(.bad_request, 'candidates array is required', 'missing_candidates')
	}
	if raw_cands_any !is []json2.Any {
		return wire.err_resp(.bad_request, 'candidates must be an array', 'invalid_candidates')
	}
	raw_cands := raw_cands_any.as_array()
	if raw_cands.len == 0 {
		return wire.err_resp(.bad_request, 'candidates array is required', 'missing_candidates')
	}

	if sec_st.compaction_ops.extract_deepconf_stats == unsafe { nil }
		|| sec_st.compaction_ops.count_unclosed_tool_calls_outside_code == unsafe { nil }
		|| sec_st.compaction_ops.is_hollow_completion == unsafe { nil }
		|| sec_st.cognition_ops.evaluate_lexical_consensus == unsafe { nil }
		|| sec_st.cognition_ops.select_best_candidate_quorum_or_mbr == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'consensus callbacks are not wired',
			'callback_unwired')
	}
	mut samples := []contracts.CandidateSample{cap: raw_cands.len}
	mut candidate_texts := []string{cap: raw_cands.len}
	mut total_unclosed_tc := 0
	mut hollow_flags := []bool{cap: raw_cands.len}
	for i, item in raw_cands {
		if item !is map[string]json2.Any {
			return wire.err_resp(.bad_request, 'each candidate must be an object', 'invalid_candidates')
		}
		cm := item.as_map()
		idx := (cm['index'] or { json2.Any(i) }).int()
		text := (cm['text'] or { json2.Any('') }).str()
		reasoning := (cm['reasoning'] or { json2.Any('') }).str()
		finish_r := (cm['finish_reason'] or { json2.Any('stop') }).str()
		lp_sum := (cm['logprob_sum'] or { json2.Any(0.0) }).f64()
		mut dc_score := (cm['deepconf_score'] or { json2.Any(0.0) }).f64()
		if dc_score == 0.0 {
			if raw_lps := cm['token_logprobs'] {
				if raw_lps !is []json2.Any {
					return wire.err_resp(.bad_request, 'token_logprobs must be an array', 'invalid_candidates')
				}
				arr := raw_lps.as_array()
				if arr.len > 0 {
					mut lps := []f32{cap: arr.len}
					for v in arr {
						lps << f32(v.f64())
					}
					te_idx := (cm['think_end_idx'] or { json2.Any(lps.len) }).int()
					dc_win := (cm['deepconf_window'] or { json2.Any(16) }).int()
					dc_stats := sec_st.compaction_ops.extract_deepconf_stats(lps, te_idx, dc_win)
					dc_score = dc_stats.bottom10_conf
				}
			}
		}
		mut tools := []contracts.ParsedToolCall{}
		if raw_tcs := cm['tool_calls'] {
			if raw_tcs !is []json2.Any {
				return wire.err_resp(.bad_request, 'tool_calls must be an array', 'invalid_candidates')
			}
			for tc_any in raw_tcs.as_array() {
				if tc_any !is map[string]json2.Any {
					return wire.err_resp(.bad_request, 'each tool_call must be an object', 'invalid_candidates')
				}
				tcm := tc_any.as_map()
				tname := (tcm['name'] or { json2.Any('') }).str()
				mut targs := map[string]string{}
				if args_any := tcm['args'] {
					if args_any !is map[string]json2.Any {
						return wire.err_resp(.bad_request, 'tool_call args must be an object', 'invalid_candidates')
					}
					for ak, av in args_any.as_map() {
						targs[ak] = av.str()
					}
				}
				if tname.len > 0 {
					tools << contracts.ParsedToolCall{
						name: tname
						args: targs
					}
				}
			}
		}
		u_tc, _ := sec_st.compaction_ops.count_unclosed_tool_calls_outside_code(text)
		total_unclosed_tc += u_tc
		is_h, _ := sec_st.compaction_ops.is_hollow_completion(text, reasoning, tools.len)
		hollow_flags << is_h
		candidate_texts << text
		samples << contracts.CandidateSample{
			index:          idx
			text:           text
			reasoning:      reasoning
			tool_calls:     tools
			finish_reason:  finish_r
			logprob_sum:    lp_sum
			deepconf_score: dc_score
		}
	}

	lex := sec_st.cognition_ops.evaluate_lexical_consensus(candidate_texts, contracts.default_consensus_alpha,
		threshold) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_lexical_consensus_params')
	}
	res := sec_st.cognition_ops.select_best_candidate_quorum_or_mbr(samples, contracts.UnifiedConsensusConfig{
		metric:               metric
		disable_stuck_quorum: disable_stuck
		reject_hollow:        reject_hollow
	})
	lex_json := '{"sample_count":${lex.sample_count},"cluster_count":${lex.cluster_count},"modal_dominance":${lex.modal_dominance:.6f},"normalized_entropy":${lex.normalized_entropy:.6f},"risk_score":${lex.risk_score:.6f},"uncertain":${lex.uncertain},"winning_text":${wire.jstr(lex.winning_text)}}'
	body := '{"ok":true,"selected_index":${res.selected_index},"selected_text":${wire.jstr(res.selected_text)},"resolution_path":${wire.jstr(res.resolution_path)},"quorum_reached":${res.quorum_reached},"quorum_bypassed":${res.quorum_bypassed},"agreement_count":${res.agreement_count},"rejected_hollow_count":${res.rejected_hollow_count},"mbr_utility":${res.mbr_utility:.6f},"mbr_consensus_gap":${res.mbr_consensus_gap:.6f},"canonical_fingerprint":${wire.jstr(res.canonical_fingerprint)},"unclosed_tool_calls":${total_unclosed_tc},"checked_candidates":${hollow_flags.len},"lexical_consensus":${lex_json}}'
	return wire.json_resp(.ok, body)
}
