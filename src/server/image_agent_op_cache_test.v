// Scope: Unit and boundary tests for alpha-equivalent ID-renaming op cache with
//        bytes > budget/2 admission cap, isolated savepoints, stale-render tracker,
//        scratch-verified op repair, sinceSeq SSE ring buffer, and steering queue.
// Targets: AgentOpKeyBuilder, AgentOpCache, capture_agent_savepoint, restore_agent_savepoint,
//          AgentStaleRenderTracker, repair_agent_ops_on_scratch, AgentSseEventRing, AgentSteeringHub.
module server

import config
import diffusion
import draft
import json2
import kv
import net
import net.http
import scheduler
import storage
import substrate

fn test_alpha_equivalent_op_key_renaming_and_budget_cap() {
	mut kb1 := AgentOpKeyBuilder{}
	assert kb1.op_id('') == 0
	assert kb1.op_id('S1') == 1
	assert kb1.op_id('S2') == 2
	assert kb1.op_id('S1') == 1
	kb1.field('op', 'tone.invert')
	k1 := kb1.finish()

	// Completely different transient session layer IDs produce identical 128-bit alpha-equiv key!
	mut kb2 := AgentOpKeyBuilder{}
	assert kb2.op_id('') == 0
	assert kb2.op_id('S99') == 1
	assert kb2.op_id('S100') == 2
	assert kb2.op_id('S99') == 1
	kb2.field('op', 'tone.invert')
	k2 := kb2.finish()
	assert k1 == k2

	mut cache := AgentOpCache{
		budget_bytes: 100
	}
	// Admission cap: bytes > budget / 2 (51 > 50) MUST be rejected.
	big := []u8{len: 51}
	assert !cache.put(k1, big, 4, 4, 1)
	assert cache.rejected_oversize == 1
	assert cache.used_bytes == 0

	// Valid entry (40 bytes <= 50) admitted and renames stored ID back to current session ID ('S99').
	ok_buf := []u8{len: 40, init: u8(7)}
	assert cache.put(k1, ok_buf, 2, 5, 1)
	ent, renamed := cache.get(k2, ['S99', 'S100']) or { panic('expected alpha-equiv cache hit') }
	assert renamed == 'S99'
	assert ent.result_rgba.len == 40
	assert cache.hits == 1

	// Default budget is 32 MiB.
	assert agent_op_cache_default_budget_bytes == i64(32) * 1024 * 1024

	// Eviction respects LRU order refreshed by get(): k1 was accessed after kb3, so kb3 is evicted first.
	mut kb3 := AgentOpKeyBuilder{}
	kb3.field('op', 'b')
	k3 := kb3.finish()
	mut kb4 := AgentOpKeyBuilder{}
	kb4.field('op', 'c')
	k4 := kb4.finish()
	assert cache.put(k3, ok_buf, 2, 5, 1)
	// Access k1 again so k1 becomes MRU and k3 becomes LRU.
	_, _ = cache.get(k1, ['S99']) or { panic('expected k1 hit before eviction') }
	assert cache.put(k4, ok_buf, 2, 5, 1)
	assert cache.used_bytes <= 100
	assert cache.evictions >= 1
	// k1 should still be resident (refreshed by get), while k3 was evicted.
	_, _ = cache.get(k1, ['S99']) or { panic('k1 should survive LRU eviction after get() refresh') }
	if _, _ := cache.get(k3, ['S99']) {
		assert false, 'k3 should have been evicted as LRU'
	}
}

fn test_isolated_savepoint_and_stale_render_tracker() {
	mut sess := ImageAgentSession{
		session_id:         'sp-1'
		canvas_epoch:       3
		staged_seq:         2
		staged_bytes:       100
		selection_b64:      'SEL_ORIG'
		selection_coverage: 0.42
		mask_b64:           'MASK_ORIG'
		staged:             [ImageAgentStagedLayer{ layer_id: 'S1' }]
	}
	sp := capture_agent_savepoint(&sess)
	sess.canvas_epoch = 5
	sess.staged << ImageAgentStagedLayer{ layer_id: 'S2' }
	sess.staged_bytes = 250
	sess.selection_b64 = ''
	restore_agent_savepoint(mut sess, &sp)
	assert sess.canvas_epoch == 3
	assert sess.staged.len == 1
	assert sess.staged_bytes == 100
	assert sess.selection_b64 == 'SEL_ORIG'
	assert sess.mask_b64 == 'MASK_ORIG'

	mut tr := AgentStaleRenderTracker{}
	assert !tr.is_render_stale() && !tr.is_export_stale()
	tr.mark_mutated(2)
	assert tr.is_render_stale() && tr.is_export_stale()
	tr.mark_rendered(2)
	assert !tr.is_render_stale() && tr.is_export_stale()
	tr.mark_exported(2)
	assert !tr.is_render_stale() && !tr.is_export_stale()
}

fn test_scratch_verified_op_repair_synonyms() {
	raw := (json2.decode[json2.Any]('[{"op":"brightness","gamma":"1.2"},{"op":"blur","radius":"2"},{"op":"totally_nonexistent_op_xyz"}]') or {
		panic(err)
	}).as_array()
	rep := repair_agent_ops_on_scratch(raw, 64, 64)
	assert rep.repaired
	assert rep.fixed_count == 2
	assert rep.diagnostic.contains('brightness->tone.levels')
	assert rep.diagnostic.contains('blur->fx.blur')
	assert !rep.diagnostic.contains('totally_nonexistent_op_xyz')

	// No-op rewrite with unrecognized target param (brightness with amount=0.2) must NOT emit tone.levels hint.
	noop_raw := (json2.decode[json2.Any]('[{"op":"brightness","amount":0.2}]') or { panic(err) }).as_array()
	rep_noop := repair_agent_ops_on_scratch(noop_raw, 64, 64)
	assert !rep_noop.repaired
	assert !rep_noop.diagnostic.contains('brightness->tone.levels')
}

fn test_sse_event_ring_since_seq_and_steering_queue() {
	mut ring := AgentSseEventRing{
		cap: 3
	}
	s1 := ring.push('session', '{"a":1}')
	s2 := ring.push('tool_start', '{"a":2}')
	s3 := ring.push('tool_result', '{"a":3}')
	assert s1 == 1 && s2 == 2 && s3 == 3

	// Exact delta replay when since_seq is covered by the ring.
	delta, need_snap := ring.replay_since(1)
	assert !need_snap
	assert delta.len == 2
	assert delta[0].seq == 2 && delta[1].seq == 3

	// Overflowing ring triggers need_snapshot=true for stale since_seq=1.
	_ = ring.push('done', '{"a":4}')
	_ = ring.push('done', '{"a":5}')
	_, need_snap2 := ring.replay_since(1)
	assert need_snap2

	// Mid-run steering queue enqueue, has_pending, capacity cap (16), and draft-return drain.
	sid := 'steer-test-session-1'
	_ = agent_steering_drain(sid)
	assert !agent_steering_has_pending(sid)
	assert agent_steering_enqueue(sid, 'Make sky warmer')
	assert agent_steering_enqueue(sid, 'Keep foreground sharp')
	assert agent_steering_has_pending(sid)
	drafts := agent_steering_drain(sid)
	assert drafts == ['Make sky warmer', 'Keep foreground sharp']
	assert !agent_steering_has_pending(sid)

	// R2-3: enqueue returns false once queue reaches 16 items + /v1/image/agent/steer route contract.
	sid_cap := 'steer-cap-session'
	_ = agent_steering_drain(sid_cap)
	for i := 0; i < 16; i++ {
		assert agent_steering_enqueue(sid_cap, 'msg_${i}')
	}
	assert !agent_steering_enqueue(sid_cap, 'msg_overflow')
	_ = agent_steering_drain(sid_cap)

	assert substrate.required_scope_for_route('POST', '/v1/image/agent/steer') == .inference
	mut h := Handler{
		cfg_store: &config.ConfigStore(unsafe { nil })
		pt:        &kv.PageTable(unsafe { nil })
		sched:     &scheduler.Scheduler(unsafe { nil })
		store:     &draft.MmapStore(unsafe { nil })
		disk:      &storage.DiskTier(unsafe { nil })
		metrics:   &ServerMetrics(unsafe { nil })
	}
	r_get := h.handle_image_agent_steer(http.Request{ method: .get })
	assert r_get.status_code == 405
	r_bad := h.handle_image_agent_steer(http.Request{ method: .post, data: '{"session_id":"s1"}' })
	assert r_bad.status_code == 400
	r_ok := h.handle_image_agent_steer(http.Request{
		method: .post
		data:   '{"session_id":"steer-route-1","message":"Focus on portrait"}'
	})
	assert r_ok.status_code == 200 && r_ok.body.contains('"queued":true')
	assert agent_steering_drain('steer-route-1') == ['Focus on portrait']
}

fn test_r2_audit_regressions_op_key_dims_strict_num_and_sse_id_replay() {
	// R2-7: same bytes with different dims (4x2 vs 2x4) must produce distinct op cache keys.
	buf := []u8{len: 32, init: u8(42)}
	am := map[string]json2.Any{}
	k_4x2, _ := build_alpha_equiv_ops_key(buf, 4, 2, '', 'S1', am)
	k_2x4, _ := build_alpha_equiv_ops_key(buf, 2, 4, '', 'S1', am)
	assert k_4x2 != k_2x4

	// R2-8: strict numeric validation rejects "12px" and "-auto"; only canonical numeric_params coerced.
	assert is_strict_json_number_str('42')
	assert is_strict_json_number_str('-0.5')
	assert is_strict_json_number_str('1e-3')
	assert !is_strict_json_number_str('12px')
	assert !is_strict_json_number_str('-auto')
	assert !is_strict_json_number_str('1.2.3')
	assert !is_strict_json_number_str('')
	bad_num := (json2.decode[json2.Any]('[{"op":"blur","radius":"12px","mode":"-auto"}]') or {
		panic(err)
	}).as_array()
	rep_bad := repair_agent_ops_on_scratch(bad_num, 64, 64)
	assert !rep_bad.repaired || !rep_bad.repaired_json.contains('12.0')

	// R2-4: emit_agent_sse_with_ring writes id: <seq> and replay_agent_sse_since_seq replays with id.
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or {}
	}
	addr := ln.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	defer {
		cli.close() or {}
	}
	mut srv := ln.accept() or { panic(err) }
	defer {
		srv.close() or {}
	}
	ring := agent_sse_ring_for_session('sse-id-test-1')
	emit_agent_sse_with_ring(mut srv, ring, 'session', '{"s":1}')
	emit_agent_sse_with_ring(mut srv, ring, 'tool_result', '{"s":2}')
	srv.close() or {}
	mut rbuf := []u8{len: 2048}
	n := cli.read(mut rbuf) or { 0 }
	wire := rbuf[..n].bytestr()
	assert wire.contains('id: 1\nevent: session\n')
	assert wire.contains('id: 2\nevent: tool_result\n')

	// resolve_agent_tool_call_slot checks redirected slot (not raw_idx) on subsequent tool conflicts.
	mut builders := {
		0: AgentToolCallBuilder{ id: 'c0', name: 'inspect_result' }
		1: AgentToolCallBuilder{ id: 'c1', name: 'run_deterministic_ops' }
	}
	mut redirects := {
		0: 1
	}
	// raw_idx=0 is redirected to slot 1 (run_deterministic_ops); a new inspect_result with empty id
	// must conflict with slot 1 and allocate slot 2 (NOT match slot 0!).
	slot := resolve_agent_tool_call_slot(builders, mut redirects, true, 0, '', 'inspect_result')
	assert slot == 2
	assert redirects[0] == 2
}

fn test_savepoint_preserves_has_controlnets_override_state() {
	// Populated override: has_controlnets=true with 1 unit must survive capture/restore.
	mut s1 := ImageAgentSession{
		session_id: 'sp-cn-populated-1'
	}
	set_agent_studio_controlnets(s1.session_id, [
		diffusion.ControlNetUnit{
			enabled:      true
			model:        'cn_canny'
			preprocessor: .canny
			weight:       0.75
		},
	])
	sp1 := capture_agent_savepoint(&s1)
	assert sp1.has_studio_overrides && sp1.studio_overrides.has_controlnets
	assert sp1.studio_overrides.controlnets.len == 1
	set_agent_studio_controlnets(s1.session_id, []diffusion.ControlNetUnit{})
	assert get_agent_studio_overrides(s1.session_id).controlnets.len == 0
	restore_agent_savepoint(mut s1, &sp1)
	restored1 := get_agent_studio_overrides(s1.session_id)
	assert restored1.has_controlnets && restored1.controlnets.len == 1
	assert restored1.controlnets[0].model == 'cn_canny'

	// Explicitly cleared override: has_controlnets=true with empty slice must stay cleared after restore.
	mut s2 := ImageAgentSession{
		session_id: 'sp-cn-cleared-1'
	}
	set_agent_studio_controlnets(s2.session_id, []diffusion.ControlNetUnit{})
	sp2 := capture_agent_savepoint(&s2)
	assert sp2.has_studio_overrides && sp2.studio_overrides.has_controlnets
	assert sp2.studio_overrides.controlnets.len == 0
	set_agent_studio_controlnets(s2.session_id, [
		diffusion.ControlNetUnit{
			enabled:      true
			model:        'cn_depth'
			preprocessor: .depth
			weight:       0.9
		},
	])
	restore_agent_savepoint(mut s2, &sp2)
	restored2 := get_agent_studio_overrides(s2.session_id)
	assert restored2.has_controlnets && restored2.controlnets.len == 0
}
