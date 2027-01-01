// Scope: Prompt-vs-output token penalty history splitting, HTTP/SSE auth/security guards, and resource lifecycle.
// Targets: split history slicing, two-pass penalty scoring, duplicate Host/Origin DNS-rebinding rejection, fast_trace_route_label, empty live_cidr_rules, check_memory_pressure_admission_at, hw_snapshot_fn, HTTP/SSE 503 wire contract, emergency under-load watchdog, Handler.close_resources ephemeral_cache teardown, and MCP per-tool scope enforcement.
// Invariants: prompt-only tokens receive repetition penalty only while output tokens receive all three; closed EphemeralRunCache rejects put_at/get_at; /mcp tools enforce exact per-tool scopes and deny unknown scopes.
module http

import config
import contracts
import json2
import kv.core as kv_core
import math
import net
import net.http as nhttp
import scheduler
import scheduler.core as sched_core
import server.admin
import server.infra
import server.security
import server.web_tools
import sys
import time

fn apply_penalties_ref(mut logits []f32, history []u32, rep_pen f32, freq_pen f32, pres_pen f32) {
	mut counts := map[u32]int{}
	for tok in history {
		counts[tok] = counts[tok] + 1
	}
	for tok, cnt in counts {
		idx := int(tok)
		if idx < 0 || idx >= logits.len {
			continue
		}
		mut v := logits[idx]
		if rep_pen > 0.0 && rep_pen != 1.0 {
			if v > 0.0 {
				v /= rep_pen
			} else {
				v *= rep_pen
			}
		}
		if freq_pen != 0.0 {
			v -= freq_pen * f32(cnt)
		}
		if pres_pen != 0.0 {
			v -= pres_pen
		}
		logits[idx] = v
	}
}

fn test_penalty_split_slices_prompt_vs_output() {
	// Prompt tokens: [10, 20, 30], generated output tokens: [30, 40, 40]
	prefix := [u32(10), u32(20), u32(30), u32(30), u32(40), u32(40)]
	prompt_len := 3

	// Case 1: rep_penalty + freq/pres active => split history.
	hist := web_tools.penalty_history_slice(prefix, prompt_len, f32(1.2))
	gen_hist := web_tools.penalty_gen_history_slice(prefix, prompt_len, f32(1.2), f32(0.5), f32(0.3))
	assert hist == prefix
	assert gen_hist == [u32(30), u32(40), u32(40)]

	// Case 2: No output tokens yet => hist has prompt, gen_hist is empty.
	prompt_only := [u32(10), u32(20), u32(30)]
	assert web_tools.penalty_history_slice(prompt_only, 3, f32(1.2)) == prompt_only
	assert web_tools.penalty_gen_history_slice(prompt_only, 3, f32(1.2), f32(0.5), f32(0.3)).len == 0

	// Case 3: rep_penalty inactive (1.0), freq/pres active => hist is output-only, gen_hist empty.
	assert web_tools.penalty_history_slice(prefix, prompt_len, f32(1.0)) == [u32(30), u32(40),
		u32(40)]
	assert web_tools.penalty_gen_history_slice(prefix, prompt_len, f32(1.0), f32(0.5), f32(0.3)).len == 0

	// Case 4: rep_penalty active, freq/pres both 0 => hist is full prefix, gen_hist empty.
	assert web_tools.penalty_history_slice(prefix, prompt_len, f32(1.2)) == prefix
	assert web_tools.penalty_gen_history_slice(prefix, prompt_len, f32(1.2), f32(0.0), f32(0.0)).len == 0
}

fn test_penalty_split_prompt_gets_rep_only_output_gets_all_three() {
	// Token 1: prompt-only
	// Token 2: in both prompt and output (once in prompt, once in output)
	// Token 3: output-only (twice in output)
	// Token 4: neither
	prefix := [u32(1), u32(2), u32(2), u32(3), u32(3)]
	prompt_len := 2
	rep_pen := f32(2.0)
	freq_pen := f32(0.5)
	pres_pen := f32(0.25)

	hist := web_tools.penalty_history_slice(prefix, prompt_len, rep_pen)
	gen_hist := web_tools.penalty_gen_history_slice(prefix, prompt_len, rep_pen, freq_pen, pres_pen)

	mut logits := [f32(0.0), f32(4.0), f32(4.0), f32(4.0), f32(4.0)]
	// Pass 1 (matching qwen4_forward.v split path): rep_penalty on hist, freq=0, pres=0.
	apply_penalties_ref(mut logits, hist, rep_pen, f32(0.0), f32(0.0))
	// Pass 2: rep=1.0, freq_pen & pres_pen on gen_hist.
	apply_penalties_ref(mut logits, gen_hist, f32(1.0), freq_pen, pres_pen)

	// Token 1 (prompt-only): 4.0 / 2.0 = 2.0 (rep_penalty ONLY, zero freq/pres).
	assert math.abs(f64(logits[1]) - 2.0) < 1e-6
	// Token 2 (prompt + 1x output): 4.0 / 2.0 - 0.5*1 - 0.25 = 1.25.
	assert math.abs(f64(logits[2]) - 1.25) < 1e-6
	// Token 3 (output-only, 2x): 4.0 / 2.0 - 0.5*2 - 0.25 = 0.75.
	assert math.abs(f64(logits[3]) - 0.75) < 1e-6
	// Token 4 (absent): untouched 4.0.
	assert math.abs(f64(logits[4]) - 4.0) < 1e-6
}

fn test_http_misc_helpers_and_delegators() {
	assert resolve_cors_origin(nhttp.Request{
		header: nhttp.new_header(key: .origin, value: 'https://unlisted.example')
	}) == ''
	extras := parse_request_budget_extras_with_draft_confidence(map[string]json2.Any{}, map[int]f32{},
		false, 0, '') or { panic(err) }
	assert extras.n_branches == 1

	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut h := Handler{
		cfg_store:    cs
		sched:        unsafe { nil }
		metrics:      &infra.ServerMetrics{}
		loop_breaker: contracts.LoopBreakerPort(&infra.UnwiredLoopBreaker{})
	}
	h.openai_st.cfg_store = cs
	assert h.infra_st.sse_keepalive_ns() == u64(15_000_000_000)
	h.ensure_callbacks_bound()
	assert h.callbacks_bound_ptr == voidptr(&h)
	assert h.infra_st.check_loopback_fn != unsafe { nil }
	h.ensure_callbacks_bound()
	assert h.callbacks_bound_ptr == voidptr(&h)
	h.callbacks_bound_ptr = unsafe { nil }
	h.bind_handler_callbacks()
	assert h.callbacks_bound_ptr == voidptr(&h)
	mut nr := HttpNonceReplayState{}
	now_s := i64(1_700_000_000)
	assert security.check_http_nonce_replay_with_ts(mut nr, 'http-r1', '${now_s}', now_s, security.default_anti_replay_ttl_s)
	assert !security.check_http_nonce_replay_with_ts(mut nr, 'http-r1', '${now_s}', now_s, security.default_anti_replay_ttl_s)
	assert !security.check_http_nonce_replay_with_ts(mut nr, 'http-r2', '${now_s - security.default_anti_replay_ttl_s - 1}', now_s, security.default_anti_replay_ttl_s)
	assert h.get_thread_conn_fd() == -1
	mut ran := [false]
	h.run_serialized(fn [mut ran] () { ran[0] = true })
	assert ran[0]
	cfg_snap := cs.snapshot()
	sm := scheduler.SchedulerMetrics{}
	assert h.collect_wiring_alarms(&cfg_snap, &sm, 0, 0, 0, 0, 0, false).len == 0
	assert h.handle_admin_trace_activity(nhttp.Request{ method: .get }, map[string]string{}).status_code == 200
	assert h.handle_admin_trace_treemap(nhttp.Request{ method: .get }, map[string]string{}).status_code == 200
	assert h.handle_admin_trace_account(nhttp.Request{ method: .get }, map[string]string{}).status_code == 200
	assert h.handle_admin_trace_export(nhttp.Request{ method: .get }, map[string]string{}).status_code == 200
	assert h.handle_admin_trace_toggle(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_answer_now(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_anthropic_messages(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_api_events(nhttp.Request{ method: .post }, map[string]string{}).status_code == 405
	assert h.handle_apply_template(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_cache_memory(nhttp.Request{ method: .post }).status_code == 405
	assert h.handle_detokenize(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_kv_export(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_kv_import(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_kv_pivot(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_openai_decisions(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_prewarm(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_responses_compact(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_sleep(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_slots_action(nhttp.Request{ method: .get }, '0', map[string]string{}).status_code == 405
	assert h.handle_slots_list(nhttp.Request{ method: .post }).status_code == 405
	assert h.handle_snapshots(nhttp.Request{ method: .put }, map[string]string{}).status_code == 405
	assert h.handle_system_one(nhttp.Request{ method: .get }).status_code == 405
	assert h.handle_system_one_config(nhttp.Request{ method: .get }).status_code >= 200
	assert h.handle_wake(nhttp.Request{ method: .get }).status_code == 405
}

fn test_refresh_telemetry_snapshot_binds_callbacks_for_non_loopback_serve() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut h := Handler{
		cfg_store:    cs
		sched:        unsafe { nil }
		metrics:      &infra.ServerMetrics{}
		loop_breaker: contracts.LoopBreakerPort(&infra.UnwiredLoopBreaker{})
		opts:         ServerOptions{
			host: '0.0.0.0'
		}
	}
	h.infra_st.tel_bus = infra.new_telemetry_snapshot_bus()
	h.openai_st.cfg_store = cs
	assert h.infra_st.check_loopback_fn == unsafe { nil }
	h.refresh_telemetry_snapshot()
	assert h.callbacks_bound_ptr == voidptr(&h)
	assert h.infra_st.check_loopback_fn != unsafe { nil }
	assert h.infra_st.check_scoped_auth_fn != unsafe { nil }
	assert h.infra_st.handle_request_fn != unsafe { nil }
	assert h.infra_st.dispatch_sse_fn != unsafe { nil }
	assert h.infra_st.check_loopback_fn(nhttp.Request{
		header: nhttp.new_header(key: .host, value: '127.0.0.1:8888')
	}, '/health')

	// Fresh Handler passed directly to serve_tcp_conn must bind callbacks and serve HTTP 200 /health.
	mut h_tcp := Handler{
		cfg_store:    cs
		sched:        unsafe { nil }
		metrics:      &infra.ServerMetrics{}
		loop_breaker: contracts.LoopBreakerPort(&infra.UnwiredLoopBreaker{})
		opts:         ServerOptions{
			host: '0.0.0.0'
		}
	}
	h_tcp.infra_st.tel_bus = infra.new_telemetry_snapshot_bus()
	h_tcp.openai_st.cfg_store = cs
	mut h_tcp_ptr := &h_tcp
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or { panic(err) }
	}
	addr := ln.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	t := spawn fn [mut h_tcp_ptr, mut ln] () {
		mut sconn := ln.accept() or { return }
		h_tcp_ptr.serve_tcp_conn(mut sconn)
	}()
	mut c := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		c.close() or {}
	}
	c.write_string('GET /health HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\n\r\n') or {
		panic(err)
	}
	mut raw_bytes := []u8{}
	mut buf := []u8{len: 2048}
	for {
		n := c.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		raw_bytes << buf[..n]
	}
	t.wait()
	raw := raw_bytes.bytestr()
	assert raw.starts_with('HTTP/1.1 200'), 'expected HTTP 200 from serve_tcp_conn, got: ${raw}'
	assert raw.contains('"status":"ok"'), 'expected status ok in /health response, got: ${raw}'
	assert h_tcp.callbacks_bound_ptr == voidptr(&h_tcp)
}

fn test_handle_sleep_preempts_only_when_sleep_spill_fn_wired() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(8, 16, false, false)
	mut sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	sched.jobs << sched_core.Job{
		id: 77
	}
	mut ol := scheduler.new_owner_loop(&sched, .continuous)
	ol.start()
	defer {
		ol.stop()
	}
	mut h := Handler{
		cfg_store:    cs
		sched:        &sched
		owner:        ol
		metrics:      &infra.ServerMetrics{}
		loop_breaker: contracts.LoopBreakerPort(&infra.UnwiredLoopBreaker{})
	}
	h.admin_st.has_guest_guard = true
	h.admin_st.sleep_spill_fn = unsafe { nil }
	r_nil := h.handle_sleep(nhttp.Request{ method: .post })
	assert r_nil.status_code == 500
	sched_ref := &sched
	mut nil_box := []int{len: 2}
	ol.run_barrier(fn [sched_ref, mut nil_box] () {
		nil_box[0] = sched_ref.jobs.len
		nil_box[1] = sched_ref.preempted_jobs.len
	})
	assert nil_box[0] == 1 && nil_box[1] == 0

	h.admin_st.sleep_spill_fn = fn () (int, u64, bool) {
		return 0, u64(0), false
	}
	r_ok := h.handle_sleep(nhttp.Request{ method: .post })
	assert r_ok.status_code == 200
	mut ok_box := []int{len: 1}
	ol.run_barrier(fn [sched_ref, mut ok_box] () {
		ok_box[0] = sched_ref.preempted_jobs.len
	})
	assert ok_box[0] == 1
}

fn test_http_handler_pointer_capture_and_flat_gc_heap() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(8, 16, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		host:    '0.0.0.0'
		dry_run: true
	})
	h.ensure_callbacks_bound()
	bound_ptr := h.callbacks_bound_ptr
	assert bound_ptr == voidptr(&h)
	handle_fn_ptr := voidptr(h.infra_st.handle_request_fn)
	assert handle_fn_ptr != unsafe { nil }
	assert h.infra_st.live_cidr_rules_fn != unsafe { nil }

	// Verify callbacks capture &h by pointer (mutation visible on original h).
	seq_before := h.req_seq
	rid := h.openai_st.next_req_id_fn('ptrchk')
	assert rid.starts_with('ptrchk-')
	assert h.req_seq == seq_before + 1
	assert h.infra_st.check_loopback_fn(nhttp.Request{
		header: nhttp.new_header(key: .host, value: 'example.com')
	}, '/health')
	h.opts.host = '127.0.0.1:8888'
	assert !h.infra_st.check_loopback_fn(nhttp.Request{
		header: nhttp.new_header(key: .host, value: 'example.com')
	}, '/health')
	h.opts.host = '0.0.0.0'

	mcp_req := nhttp.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
	}
	health_req := nhttp.Request{
		method: .get
		url:    '/health'
	}
	models_req := nhttp.Request{
		method: .get
		url:    '/v1/models'
	}
	// Warm up one-time allocations before taking the baseline heap snapshot.
	for _ in 0 .. 20 {
		assert h.infra_st.handle_request_fn(health_req, '127.0.0.1', true).status_code == 200
		assert h.infra_st.handle_request_fn(models_req, '127.0.0.1', true).status_code == 200
		assert h.handle_mcp(mcp_req).status_code == 200
	}
	_ = sys.trigger_host_gc_unmap()
	gc_before := sys.read_host_gc_usage()
	live_before := if gc_before.heap_bytes >= gc_before.free_bytes {
		gc_before.heap_bytes - gc_before.free_bytes
	} else {
		u64(0)
	}
	for i in 0 .. 1000 {
		req := if i % 2 == 0 { health_req } else { models_req }
		r := h.infra_st.handle_request_fn(req, '127.0.0.1', true)
		assert r.status_code == 200
		if i < 200 {
			rm := h.handle_mcp(mcp_req)
			assert rm.status_code == 200
		}
	}
	assert h.callbacks_bound_ptr == voidptr(&h)
	assert h.callbacks_bound_ptr == bound_ptr
	assert voidptr(h.infra_st.handle_request_fn) == handle_fn_ptr
	_ = sys.trigger_host_gc_unmap()
	gc_after := sys.read_host_gc_usage()
	if gc_after.heap_bytes > 0 {
		live_after := if gc_after.heap_bytes >= gc_after.free_bytes {
			gc_after.heap_bytes - gc_after.free_bytes
		} else {
			u64(0)
		}
		growth := if live_after > live_before { live_after - live_before } else { u64(0) }
		assert growth < u64(1024 * 1024), 'heap grew by ${growth} B over 1000 requests + 200 /mcp calls'
	}
}

fn test_invalidate_evicted_dsa_pages_clears_radix_gdn_ring_and_unpinned_pages() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(8, 4, false, false)
	mut sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	p0 := pt.alloc_page(false) or { panic('alloc p0 failed') }
	p1 := pt.alloc_page(false) or { panic('alloc p1 failed') }
	p2 := pt.alloc_page(false) or { panic('alloc p2 failed') }
	p3 := pt.alloc_page(false) or { panic('alloc p3 failed') }
	p_keep := pt.alloc_page(false) or { panic('alloc p_keep failed') }
	p_pin := pt.alloc_page(false) or { panic('alloc p_pin failed') }
	// Branch A: [1,2,3,4] -> p0, [5,6,7,8] -> p1 (evicted!), [9,10,11,12] -> p2 (descendant with ckpt 11).
	sched.radix_tree.insert_prefix_with_state([u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
		[p0, p1, p2], 4, 11, 0)
	// Branch B: [20,21,22,23] -> p_keep (must survive intact).
	sched.radix_tree.insert_prefix_with_state([u32(20), 21, 22, 23], [p_keep], 4, 22, 0)
	// Branch C: [30,31,32,33] -> p_pin (pinned in PageTable, evicted from DSA).
	sched.radix_tree.insert_prefix_with_state([u32(30), 31, 32, 33], [p_pin], 4, 33, 0)
	pt.pinned_sys_pages[p_pin] = 1
	// Also test compacted_page_ids matching on Branch A's surviving ancestor or standalone node.
	comp_idx := sched.radix_tree.insert_prefix_with_state([u32(40), 41, 42, 43], [p3], 4, -1, 0)
	sched.radix_tree.nodes[comp_idx].compacted_page_ids = [p1]
	// Seed GDN milestone + prefix ring record for ckpt 11 (unpinned) and ckpt 33 (pinned).
	_ = sched.gdn_milestones.save_with_id(11, [f32(1.0)], [f32(2.0)], 12, unsafe { nil }, false)
	sid, dhi, dlo := pt.prefix_ring.pack_all_layers([u32(1), 2, 3, 4], 0, [[u8(7)]], [][]u8{}) or {
		panic('pack failed: ${err}')
	}
	sched.prefix_ring_records[11] = sched_core.PrefixRingRecord{
		slot_id:   sid
		digest_hi: dhi
		digest_lo: dlo
	}
	// Clear owner_count/ref_count so p1, p2, p3 simulate radix-only pages (not live seq pages).
	for pid in [p0, p1, p2, p3, p_keep] {
		pt.pages[pid].owner_count = 0
		pt.pages[pid].ref_count = 1
	}
	inv_n := admin.invalidate_evicted_dsa_pages(mut &pt, mut &sched, [p1, p_pin])
	assert inv_n == 4, 'expected 4 invalidated nodes (p1, p2 descendant, compacted p3, p_pin), got ${inv_n}'
	// Evicted branch stops before p1; dependent descendant and ckpt 11 are completely gone.
	m_ev := sched.radix_tree.match_prefix_full([u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4)
	assert m_ev.matched_tokens == 4
	assert m_ev.page_ids == [p0]
	assert m_ev.gdn_checkpoint_id == -1
	assert 11 !in sched.prefix_ring_records
	assert !pt.prefix_ring.slots[sid].in_flight
	// Compacted node referencing p1 is gone.
	m_comp := sched.radix_tree.match_prefix_full([u32(40), 41, 42, 43], 4)
	assert m_comp.matched_tokens == 0
	// Unpinned evicted/dependent pages freed; pinned p_pin invalidated in radix but NOT freed in PageTable.
	assert pt.pages[p1].state == .free_page
	assert pt.pages[p2].state == .free_page
	assert pt.pages[p3].state == .free_page
	assert pt.pages[p_pin].state != .free_page
	m_pin := sched.radix_tree.match_prefix_full([u32(30), 31, 32, 33], 4)
	assert m_pin.matched_tokens == 0
	// Unrelated Branch B and ancestor p0 survive untouched.
	m_keep := sched.radix_tree.match_prefix_full([u32(20), 21, 22, 23], 4)
	assert m_keep.matched_tokens == 4
	assert m_keep.page_ids == [p_keep]
	assert m_keep.gdn_checkpoint_id == 22
	assert pt.pages[p0].state != .free_page
	assert pt.pages[p_keep].state != .free_page
	// Ensure zero live radix nodes reference p1 or p_pin.
	for i := 1; i < sched.radix_tree.nodes.len; i++ {
		n := sched.radix_tree.nodes[i]
		if !n.alive {
			continue
		}
		assert n.page_id != p1 && n.page_id != p_pin
		assert p1 !in n.compacted_page_ids && p_pin !in n.compacted_page_ids
		assert !(n.page_id < 0 && n.compacted_page_ids.len == 0 && n.children.len == 0), 'hollow zombie radix node left alive at idx=${i}'
	}

	// Passing both ancestor and descendant explicitly must still unlink deepest-first
	// with zero alive hollow zombie nodes regardless of map iteration order.
	mut pt2 := kv_core.new_page_table(8, 4, false, false)
	mut sched2 := scheduler.new_scheduler(cs, unsafe { nil }, &pt2)
	a0 := pt2.alloc_page(false) or { panic('alloc a0 failed') }
	a1 := pt2.alloc_page(false) or { panic('alloc a1 failed') }
	a2 := pt2.alloc_page(false) or { panic('alloc a2 failed') }
	a3 := pt2.alloc_page(false) or { panic('alloc a3 failed') }
	sched2.radix_tree.insert_prefix_with_state([u32(100), 101, 102, 103, 104, 105, 106, 107, 108,
		109, 110, 111, 112, 113, 114, 115],
		[a0, a1, a2, a3], 4, -1, 0)
	for pid in [a0, a1, a2, a3] {
		pt2.pages[pid].owner_count = 0
		pt2.pages[pid].ref_count = 1
	}
	inv2 := admin.invalidate_evicted_dsa_pages(mut &pt2, mut &sched2, [a1, a2, a3])
	assert inv2 == 3, 'expected 3 invalidated nodes (a1, a2, a3), got ${inv2}'
	m2 := sched2.radix_tree.match_prefix_full([u32(100), 101, 102, 103, 104, 105, 106, 107, 108,
		109, 110, 111, 112, 113, 114, 115], 4)
	assert m2.matched_tokens == 4 && m2.page_ids == [a0]
	assert pt2.pages[a0].state != .free_page
	assert pt2.pages[a1].state == .free_page
	assert pt2.pages[a2].state == .free_page
	assert pt2.pages[a3].state == .free_page
	for i := 1; i < sched2.radix_tree.nodes.len; i++ {
		n := sched2.radix_tree.nodes[i]
		if !n.alive {
			continue
		}
		assert n.page_id != a1 && n.page_id != a2 && n.page_id != a3
		assert !(n.page_id < 0 && n.compacted_page_ids.len == 0 && n.children.len == 0), 'hollow zombie radix node left alive at idx=${i}'
	}
}

fn test_recent_reqs_unified_lock_and_watchdog_nil_metrics_guard() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(4, 4, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		host:    '0.0.0.0'
		dry_run: true
	})
	h.ensure_callbacks_bound()
	// new_handler must leave callbacks unbound until caller invokes at its final address.
	mut h_raw := new_handler(mut cs, mut pt, ServerOptions{
		host:    '0.0.0.0'
		dry_run: true
	})
	assert h_raw.callbacks_bound_ptr == unsafe { nil }

	// Concurrent writers and readers on recent_reqs share ServerInfraState.mu cleanly.
	mut h_ptr := &h
	mut w_threads := []thread{}
	for wi in 0 .. 4 {
		w_threads << spawn fn [mut h_ptr, wi] () {
			for i in 0 .. 40 {
				h_ptr.record_recent_request(wi * 100 + i, i, 1.5, 42.0, 'stop')
			}
		}()
	}
	mut r_threads := []thread{}
	for _ in 0 .. 4 {
		r_threads << spawn fn [mut h_ptr] () {
			for _ in 0 .. 40 {
				snap := h_ptr.infra_st.snapshot_recent_requests()
				assert snap.len <= 32
				adm := h_ptr.admin_st.recent_reqs_fn()
				assert adm.len <= 32
				for e in snap {
					assert e.finish_reason == 'stop'
				}
			}
		}()
	}
	for t in w_threads {
		t.wait()
	}
	for t in r_threads {
		t.wait()
	}
	final_snap := h.infra_st.snapshot_recent_requests()
	assert final_snap.len == 32

	// Watchdog must treat nil metrics as NOT idle (fail-closed).
	mut h_nil := Handler{
		cfg_store:    cs
		sched:        unsafe { nil }
		metrics:      unsafe { nil }
		loop_breaker: contracts.LoopBreakerPort(&infra.UnwiredLoopBreaker{})
	}
	assert !h_nil.is_rss_watchdog_idle()
	assert !h_nil.check_host_rss_watchdog_at(100_000, u64(64) * 1024 * 1024 * 1024)

	// Telemetry fallback returns explicit 'unavailable' marker when refs are nil (no silent zero-fab).
	mut h_unw := new_handler(mut cs, mut pt, ServerOptions{ dry_run: true })
	mut empty_infra := infra.ServerInfraState{
		tel_bus: unsafe { nil }
	}
	h_unw.infra_st = &empty_infra
	mut m := infra.ServerMetrics{}
	m.active_jobs = 2
	m.sync_gpu_health_active_requests()
	assert h_unw.infra_st.cancel_pipe == unsafe { nil }
	cp := h_unw.infra_st.ensure_cancel_pipe('unit_test')
	assert cp != unsafe { nil }
	h_unw.infra_st.close_all()

	// Verify telemetry probes are wired live by new_handler and reported by telemetry_probe_status.
	heat_st, vis_st := h.sched.telemetry_probe_status()
	assert heat_st == .active && vis_st == .active
	assert h.sched.expert_heat_sampling_mode() == 'sampled'
	assert h.get_telemetry_snapshot().expert_heat_mode == 'sampled'
	assert h.get_telemetry_snapshot().vision_cache_entries == 0
}

fn test_extract_candidate_logits_for_ids_full_vocab_and_packed() {
	mut full := []f32{len: 262144, init: f32(-9.5)}
	full[0] = f32(-777.0)
	full[1] = f32(-888.0)
	full[12345] = f32(3.25)
	full[200001] = f32(-1.75)
	req_ids := [u32(12345), u32(200001)]
	idx_map := {
		u32(12345):  0
		u32(200001): 1
	}

	// (a) Full-vocab vector (is_full_vocab=true) always indexes by token ID, even when len == requested_ids.len.
	got_single := extract_candidate_logits_for_ids(full, req_ids, map[u32]int{}, 0, true) or {
		panic('full-vocab single extract failed: ${err}')
	}
	assert got_single == [f32(3.25), f32(-1.75)]
	got_batch_full := extract_candidate_logits_for_ids(full, req_ids, idx_map, 2, true) or {
		panic('full-vocab batch extract failed: ${err}')
	}
	assert got_batch_full == [f32(3.25), f32(-1.75)]
	got_perm := extract_candidate_logits_for_ids([f32(11.0), f32(22.0)], [u32(1), u32(0)],
		map[u32]int{}, 0, true) or { panic('full-vocab permutation failed: ${err}') }
	assert got_perm == [f32(22.0), f32(11.0)]
	got_dup_full := extract_candidate_logits_for_ids(full, [u32(12345), u32(12345)],
		map[u32]int{}, 0, true) or { panic('full-vocab duplicate failed: ${err}') }
	assert got_dup_full == [f32(3.25), f32(3.25)]

	// (b) Packed vector (is_full_vocab=false, len == packed_len == 2) gathers via packed_idx_map and fails closed on missing/OOB entries.
	packed := [f32(10.5), f32(-4.25)]
	swapped_map := {
		u32(12345):  1
		u32(200001): 0
	}
	got_packed := extract_candidate_logits_for_ids(packed, req_ids, swapped_map, 2, false) or {
		panic('packed extract failed: ${err}')
	}
	assert got_packed == [f32(-4.25), f32(10.5)]
	got_packed_direct := extract_candidate_logits_for_ids(packed, req_ids, map[u32]int{}, 0, false) or {
		panic('packed direct extract failed: ${err}')
	}
	assert got_packed_direct == [f32(10.5), f32(-4.25)]
	got_dup_packed := extract_candidate_logits_for_ids(packed, [u32(12345), u32(12345)],
		swapped_map, 2, false) or { panic('packed duplicate failed: ${err}') }
	assert got_dup_packed == [f32(-4.25), f32(-4.25)]
	mut missing_key_failed := false
	_ = extract_candidate_logits_for_ids(packed, req_ids, {
		u32(12345): 1
	}, 2, false) or {
		missing_key_failed = true
		[]f32{}
	}
	assert missing_key_failed
	mut neg_uidx_failed := false
	_ = extract_candidate_logits_for_ids(packed, req_ids, {
		u32(12345):  -1
		u32(200001): 0
	}, 2, false) or {
		neg_uidx_failed = true
		[]f32{}
	}
	assert neg_uidx_failed
	mut oob_uidx_failed := false
	_ = extract_candidate_logits_for_ids(packed, req_ids, {
		u32(12345):  2
		u32(200001): 0
	}, 2, false) or {
		oob_uidx_failed = true
		[]f32{}
	}
	assert oob_uidx_failed
	mut wrong_mode_failed := false
	_ = extract_candidate_logits_for_ids(full, req_ids, idx_map, 2, false) or {
		wrong_mode_failed = true
		[]f32{}
	}
	assert wrong_mode_failed

	// (c) OOB token IDs (including u32 >= 2^31 signed overflow) fail closed in extraction and pre-forward validation.
	mut oob_failed := false
	_ = extract_candidate_logits_for_ids(full, [u32(262144)], map[u32]int{}, 0, true) or {
		oob_failed = true
		[]f32{}
	}
	assert oob_failed
	mut overflow_failed := false
	_ = extract_candidate_logits_for_ids(full, [u32(0x8000_0000)], map[u32]int{}, 0, true) or {
		overflow_failed = true
		[]f32{}
	}
	assert overflow_failed
	admin.validate_candidate_token_ids([u32(262143)], 262144) or { panic(err) }
	mut pre_oob_failed := false
	admin.validate_candidate_token_ids([u32(262144)], 262144) or { pre_oob_failed = true }
	assert pre_oob_failed

	// (d) Empty raw_logits and empty requested_ids fail closed.
	mut empty_raw_failed := false
	_ = extract_candidate_logits_for_ids([]f32{}, req_ids, idx_map, 2, true) or {
		empty_raw_failed = true
		[]f32{}
	}
	assert empty_raw_failed
	mut empty_req_failed := false
	_ = extract_candidate_logits_for_ids(full, []u32{}, map[u32]int{}, 0, true) or {
		empty_req_failed = true
		[]f32{}
	}
	assert empty_req_failed

	// (e) Guard remapping: non-candidate token 1 must NOT alias candidate slot 1 (tid 200001).
	mut unaliased := got_batch_full.clone()
	st_noncand := JobForwardState{
		candidate_token_ids: req_ids
		params:              contracts.SamplerParams{
			repetition_penalty: f32(2.0)
			frequency_penalty:  f32(0.0)
			presence_penalty:   f32(0.0)
		}
		logit_bias:          {
			1: f32(0.5)
		}
	}
	apply_host_candidate_logit_guards(mut unaliased, [u32(10), u32(1), u32(1)], &st_noncand,
		f32(0.0))
	assert unaliased == [f32(3.25), f32(-1.75)]

	// Matching candidate token 200001 (even with prefix.len == 1) DOES modify slot 1: -1.75 * 2.0 + 0.5 = -3.0.
	mut matched := got_batch_full.clone()
	st_cand := JobForwardState{
		candidate_token_ids: req_ids
		params:              contracts.SamplerParams{
			repetition_penalty: f32(2.0)
			frequency_penalty:  f32(0.0)
			presence_penalty:   f32(0.0)
		}
		logit_bias:          {
			200001: f32(0.5)
		}
	}
	apply_host_candidate_logit_guards(mut matched, [u32(200001)], &st_cand, f32(0.0))
	assert matched.len == req_ids.len
	assert math.abs(f64(matched[0]) - 3.25) < 1e-6
	assert math.abs(f64(matched[1]) - (-3.0)) < 1e-6

	// Frequency/presence penalties fire even when repetition_penalty == 1.0.
	mut fp_only := got_batch_full.clone()
	st_fp := JobForwardState{
		candidate_token_ids: req_ids
		params:              contracts.SamplerParams{
			repetition_penalty: f32(1.0)
			frequency_penalty:  f32(0.5)
			presence_penalty:   f32(0.25)
		}
	}
	apply_host_candidate_logit_guards(mut fp_only, [u32(12345), u32(12345)], &st_fp, f32(0.0))
	assert math.abs(f64(fp_only[0]) - 2.0) < 1e-6
	assert math.abs(f64(fp_only[1]) - (-1.75)) < 1e-6

	// Duplicate requested_ids receive exact penalty (no double-count) and bias in all matching slots.
	mut dup_guarded := [f32(3.25), f32(3.25)]
	st_dup := JobForwardState{
		candidate_token_ids: [u32(12345), u32(12345)]
		params:              contracts.SamplerParams{
			repetition_penalty: f32(1.0)
			frequency_penalty:  f32(0.5)
			presence_penalty:   f32(0.0)
		}
		logit_bias:          {
			12345: f32(0.25)
		}
	}
	apply_host_candidate_logit_guards(mut dup_guarded, [u32(12345)], &st_dup, f32(0.0))
	assert math.abs(f64(dup_guarded[0]) - 3.0) < 1e-6
	assert math.abs(f64(dup_guarded[1]) - 3.0) < 1e-6
}

fn send_raw_http_over_loopback(mut h Handler, raw_req string) string {
	h.ensure_callbacks_bound()
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or { panic(err) }
	}
	addr := ln.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	mut infra_ref := h.infra_st
	srv_t := spawn fn [mut ln, mut infra_ref] () {
		mut sconn := ln.accept() or { return }
		_ = infra.serve_tcp_conn_status(mut infra_ref, mut sconn)
	}()
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli.close() or { panic(err) }
	}
	cli.write_string(raw_req) or { panic(err) }
	mut buf := [4096]u8{}
	mut resp := ''
	for {
		n := cli.read(mut buf[..]) or { break }
		if n <= 0 {
			break
		}
		resp += buf[..n].bytestr()
	}
	srv_t.wait()
	return resp
}

fn test_w6c2_02_duplicate_host_origin_smuggling_and_trace_label() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'dup-host-test'
	})
	mut pt := kv_core.new_page_table(16, 256, true, true)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		host: '127.0.0.1:8889'
	})
	defer {
		h.close_resources()
	}

	// Valid single loopback Host + Origin (IPv4 and IPv6) succeed on wire.
	ok_wire := send_raw_http_over_loopback(mut h, 'GET /health/live HTTP/1.1\r\nHost: 127.0.0.1:8889\r\nOrigin: http://localhost:8889\r\nConnection: close\r\n\r\n')
	assert ok_wire.starts_with('HTTP/1.1 200 '), 'expected 200 for valid loopback request, got: ${ok_wire}'
	ok_v6 := send_raw_http_over_loopback(mut h, 'GET /health/live HTTP/1.1\r\nHost: [::1]:8889\r\nOrigin: http://[::1]:8889\r\nConnection: close\r\n\r\n')
	assert ok_v6.starts_with('HTTP/1.1 200 '), 'expected 200 for valid IPv6 loopback request, got: ${ok_v6}'

	// Duplicate, missing, and comma-joined Host / Origin variants MUST fail closed with 403 dns_rebinding_blocked.
	bad_reqs := [
		'GET /health/live HTTP/1.1\r\nConnection: close\r\n\r\n',
		'GET /health/live HTTP/1.1\r\nHost: 127.0.0.1:8889, evil.com:8889\r\nConnection: close\r\n\r\n',
		'GET /health/live HTTP/1.1\r\nHost: 127.0.0.1:8889, 127.0.0.1:8889\r\nConnection: close\r\n\r\n',
		'GET /health/live HTTP/1.1\r\nHost: 127.0.0.1:8889\r\nHost: evil.com:8889\r\nConnection: close\r\n\r\n',
		'GET /health/live HTTP/1.1\r\nHost: evil.com:8889\r\nHost: 127.0.0.1:8889\r\nConnection: close\r\n\r\n',
		'GET /health/live HTTP/1.1\r\nHost: 127.0.0.1:8889\r\nhost: 127.0.0.1:8889\r\nConnection: close\r\n\r\n',
		'GET /health/live HTTP/1.1\r\nHost: 127.0.0.1:8889\r\nOrigin: http://127.0.0.1:8889\r\nOrigin: http://evil.com:8889\r\nConnection: close\r\n\r\n',
		'GET /health/live HTTP/1.1\r\nHost: 127.0.0.1:8889\r\nOrigin: http://localhost:8889\r\norigin: http://localhost:8889\r\nConnection: close\r\n\r\n',
	]
	for raw in bad_reqs {
		resp := send_raw_http_over_loopback(mut h, raw)
		assert resp.starts_with('HTTP/1.1 403 '), 'expected 403 for smuggled request, got: ${resp}'
		assert resp.contains('dns_rebinding_blocked'), 'missing dns_rebinding_blocked: ${resp}'
	}

	// fast_trace_route_label returns static literals for GET readonly poll paths.
	assert admin.fast_trace_route_label(.get, '/health') == 'GET /health'
	assert admin.fast_trace_route_label(.get, '/health/live') == 'GET /health/live'
	assert admin.fast_trace_route_label(.get, '/health/startup') == 'GET /health/startup'
	assert admin.fast_trace_route_label(.get, '/metrics') == 'GET /metrics'
	assert admin.fast_trace_route_label(.get, '/v1/telemetry') == 'GET /v1/telemetry'
	assert admin.fast_trace_route_label(.post, '/v1/models/foo') == 'POST /v1/models/:id'

	// Empty live_cidr_rules skips cloning and returns empty slice.
	assert h.live_cidr_rules().len == 0
}

fn test_w8c2_03_parse_scoped_api_keys_env_colons_dedup_and_cap() {
	// Keys with ':' preserve full entropy; narrowing revokes .admin immediately.
	s := parse_scoped_api_keys_env('ops:admin:sec:ret:with:colons,ro:read:rkey:1:2') or { panic(err) }
	rec_a, ok_a := s.authorize_status('sec:ret:with:colons', .admin)
	rec_trunc, _ := s.authorize_status('sec', .admin)
	rec_r, ok_r := s.authorize_status('rkey:1:2', .read)
	_, ok_r_adm := s.authorize_status('rkey:1:2', .admin)
	assert rec_a && ok_a && !rec_trunc && rec_r && ok_r && !ok_r_adm
	s_narrow := parse_scoped_api_keys_env('a:admin:dup:key,b:read:dup:key') or { panic(err) }
	rec_n, ok_n_read := s_narrow.authorize_status('dup:key', .read)
	_, ok_n_adm := s_narrow.authorize_status('dup:key', .admin)
	assert s_narrow.keys.len == 1 && rec_n && ok_n_read && !ok_n_adm
	// Key #1025 fails closed instead of silently evicting key #0.
	mut entries := []string{cap: security.max_scoped_api_keys + 1}
	for i in 0 .. security.max_scoped_api_keys + 1 {
		entries << 'k${i}:read:secret-${i}'
	}
	if _ := parse_scoped_api_keys_env(entries.join(',')) {
		assert false, 'parse_scoped_api_keys_env must reject key #1025'
	}
}

fn test_r2_soft_trim_decoupling_override_guard_and_draft_mode_cache_invalidation() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'r2-proof'
		max_seq_len:       4096
		chunk_size:        4096
		page_size:         256
		draft_mode:        'hybrid'
		host_ram_limit_mb: 1024
	})
	mut pt := kv_core.new_page_table(16, 256, true, true)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run: true
		api_key: 'r2-secret'
	})
	defer {
		h.close_resources()
	}

	// 1. Minimal unauthenticated /health omits draft_mode; authenticated /health and /v1/status reflect live updates.
	unauth := h.handle(nhttp.Request{
		method: .get
		url:    '/health'
	})
	assert unauth.status_code == 200 && unauth.body == '{"status":"ok"}'
	assert !unauth.body.contains('draft_mode')
	h1 := h.cached_health_full_resp()
	s1 := h.cached_props_status_resp(nhttp.Request{
		method: .get
		url:    '/v1/status'
	})
	assert h1.status_code == 200 && h1.body.contains('"draft_mode":"hybrid"')
	assert s1.status_code == 200 && s1.body.contains('"draft_mode":"hybrid"')
	cs.set_knob('draft_mode', 'off') or { panic(err) }
	h2 := h.cached_health_full_resp()
	s2 := h.cached_props_status_resp(nhttp.Request{
		method: .get
		url:    '/v1/status'
	})
	assert h2.status_code == 200 && h2.body.contains('"draft_mode":"off"')
	assert s2.status_code == 200 && s2.body.contains('"draft_mode":"off"')
	// Also confirm direct draft_mode change at identical epoch invalidates poll cache key via poll_mix_str.
	mut raw_cfg := cs.snapshot()
	raw_cfg.draft_mode = 'mtp'
	cs_mtp := config.new_config_store(raw_cfg)
	h.cfg_store = cs_mtp
	h.openai_st.cfg_store = cs_mtp
	h3 := h.cached_health_full_resp()
	s3 := h.cached_props_status_resp(nhttp.Request{
		method: .get
		url:    '/v1/status'
	})
	assert h3.status_code == 200 && h3.body.contains('"draft_mode":"mtp"')
	assert s3.status_code == 200 && s3.body.contains('"draft_mode":"mtp"')
	h.cfg_store = cs
	h.openai_st.cfg_store = cs

	// 2. Sample RSS after handler/section-1 allocations for dual-sided margins, then verify
	//    below-threshold rss_override > 0 never triggers soft-trim or mutates timestamps.
	fresh_rss := admin.read_process_rss_plus_swap_bytes()
	fresh_mem := sys.read_host_memory_breakdown()
	assert fresh_rss > 0 && fresh_mem.rss_anon_bytes > 0
	// wm = 3/8 * threshold (9/32 * limit), while psi_trigger fires at rss >= 1/2 * threshold
	// (3/8 * limit). Prefer soft_limit_mb in (8/3 * fresh_rss, 32/9 * rss_anon] so
	// fresh_rss < threshold / 2 keeps psi_trigger false deterministically even under host PSI.
	min_lim := int((fresh_rss * 4) / (3 * 1024 * 1024)) + 64
	min_lim_no_psi := int((fresh_rss * 8) / (3 * 1024 * 1024)) + 16
	max_wm_lim := int((fresh_mem.rss_anon_bytes * 32) / (9 * 1024 * 1024))
	used_no_psi := max_wm_lim > min_lim_no_psi
	soft_limit_mb := if used_no_psi {
		min_lim_no_psi + (max_wm_lim - min_lim_no_psi) / 2
	} else {
		min_lim
	}
	mut soft_cfg := cs.snapshot()
	soft_cfg.host_ram_limit_mb = soft_limit_mb
	cs_soft := config.new_config_store(soft_cfg)
	h.cfg_store = cs_soft
	h.openai_st.cfg_store = cs_soft
	prev_hw_fn := h.hw_snapshot_fn
	// Pin a fresh hardware/PSI snapshot in both branches so the test checks and
	// watchdog observe the identical snapshot without a 2s cache-expiry race.
	hw_pre := sys.probe_hardware_resources('/')
	h.hw_snapshot_fn = fn [hw_pre] () sys.HardwareResourceSnapshot {
		return hw_pre
	}
	defer {
		h.cfg_store = cs
		h.openai_st.cfg_store = cs
		h.hw_snapshot_fn = prev_hw_fn
	}
	h.last_rss_gc_ms = 55_555
	h.last_rss_soft_trim_ms = 0
	h.last_rss_soft_gc_heap = 0
	threshold := host_rss_high_water_bytes_with_cgroup(soft_limit_mb, hw_pre.cgroup_high_bytes,
		hw_pre.cgroup_max_bytes)
	wm := admin.host_rss_soft_trim_watermark_bytes(threshold)
	if used_no_psi && threshold == host_rss_high_water_bytes(soft_limit_mb) {
		assert fresh_rss < threshold / 2
	}
	assert !h.check_host_rss_watchdog_at(100_000, wm)
	assert h.last_rss_soft_trim_ms == 0
	assert h.last_rss_soft_gc_heap == 0
	assert h.last_rss_gc_ms == 55_555

	// 3. Stopping flag leaves last_rss_watchdog_ms unchanged; real soft-trim (rss_override=0) decouples timestamps.
	h.rss_watchdog_stopping = 1
	assert !h.check_host_rss_watchdog_at(120_000, 0)
	assert h.last_rss_watchdog_ms == 100_000
	h.rss_watchdog_stopping = 0
	psi_hot := hw_pre.psi_memory.available
		&& (hw_pre.psi_memory.some_avg10 >= 10.0 || hw_pre.psi_memory.full_avg10 >= 1.0)
		&& fresh_rss >= threshold / 2
	em_psi := hw_pre.psi_memory.available && hw_pre.psi_memory.full_avg10 >= 5.0
	hard_preempt := psi_hot || em_psi
	if fresh_mem.rss_anon_bytes >= wm {
		assert fresh_rss <= threshold
		assert h.check_host_rss_watchdog_at(200_000, 0)
		if hard_preempt {
			// Active host PSI (threshold/2 trigger or emergency full_avg10 >= 5.0): hard watchdog preempts soft-trim.
			assert h.last_rss_gc_ms == 200_000
			assert h.last_rss_soft_trim_ms == 0
		} else {
			assert h.last_rss_soft_trim_ms == 200_000
			$if gcboehm ? {
				assert h.last_rss_soft_gc_heap > 0
			} $else {
				assert h.last_rss_soft_gc_heap == 0
			}
			assert h.last_rss_gc_ms == 55_555
			// Immediate repeat inside 60s cooldown is suppressed without touching last_rss_gc_ms.
			assert !h.check_host_rss_watchdog_at(220_000, 0)
			assert h.last_rss_soft_trim_ms == 200_000
			assert h.last_rss_gc_ms == 55_555
		}
	} else {
		// File-backed-heavy host where fresh_rss_anon < watermark: must stay fail-closed with zero soft-trim.
		assert fresh_rss <= threshold
		if hard_preempt {
			assert h.check_host_rss_watchdog_at(200_000, 0)
			assert h.last_rss_gc_ms == 200_000
			assert h.last_rss_soft_trim_ms == 0
		} else {
			assert !h.check_host_rss_watchdog_at(200_000, 0)
			assert h.last_rss_soft_trim_ms == 0
			assert h.last_rss_gc_ms == 55_555
		}
	}
}

fn test_memory_pressure_shedding_and_under_load_emergency_watchdog() {
	cfg := config.RuntimeConfig{
		served_name:       'shed-test'
		max_batch_size:    4
		host_ram_limit_mb: 16384
	}
	mut cs := config.new_config_store(cfg)
	mut pt := kv_core.new_page_table(16, 4, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run: true
	})
	defer {
		h.close_resources()
	}
	gib := u64(1024 * 1024 * 1024)
	cg_high := u64(16) * gib
	shed_lim := admin.percent_of_u64(cg_high, admin.host_rss_shed_cgroup_pct)
	em_lim := admin.percent_of_u64(cg_high, admin.host_rss_emergency_cgroup_pct)

	// (a) cgroup_high == 0 never sheds; < 88% * cgroup_high admits inference routes.
	assert h.check_memory_pressure_admission_at('/v1/chat/completions', 100_000, u64(100) * gib, 0) == none
	for p in ['/v1/chat/completions', '/v1/completions', '/v1/messages', '/v1/responses'] {
		assert h.check_memory_pressure_admission_at(p, 100_000, shed_lim - 1, cg_high) == none
	}
	// Router POST dispatch skips memory shedding when LLM backend is unavailable even under active pressure.
	mut cs_no_llm := config.new_config_store(cfg)
	mut pt_no_llm := kv_core.new_page_table(8, 4, false, false)
	mut h_no_llm := new_handler(mut cs_no_llm, mut pt_no_llm, ServerOptions{
		dry_run: false
	})
	defer {
		h_no_llm.close_resources()
	}
	no_llm_rss := admin.read_process_rss_plus_swap_bytes()
	assert no_llm_rss > 0
	h_no_llm.hw_snapshot_fn = fn [no_llm_rss] () sys.HardwareResourceSnapshot {
		return sys.HardwareResourceSnapshot{
			cgroup_high_bytes: no_llm_rss
		}
	}
	no_llm_resp := h_no_llm.handle(nhttp.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{}'
	})
	assert no_llm_resp.status_code == 503 && no_llm_resp.body.contains('llm_backend_unavailable')

	// (c) /health*, /metrics, /v1/status, /v1/models, /admin* are never shed even at 99% * cgroup_high.
	for p in ['/health', '/health/live', '/health/ready', '/health/startup', '/metrics', '/v1/status',
		'/v1/models', '/admin', '/admin/hosts'] {
		assert h.check_memory_pressure_admission_at(p, 100_000, cg_high, cg_high) == none
	}

	// (b) & (d) >= 88% * cgroup_high while active_jobs > 0 runs non-blocking emergency reclaim
	//     (evicting self-locked caches, preserving owner-thread pt.response_cache) and sheds
	//     inference routes with HTTP 503 + Retry-After: 5 + canonical JSON error body.
	h.metrics.mu.@lock()
	h.metrics.active_jobs = 1
	h.metrics.mu.unlock()
	mut hc := h.web_tools_st.http_fetch_cache
	hc.put(&web_tools.HttpCacheEntry{
		url:       'https://em-shed.example/item'
		body:      'cached'
		byte_size: 64
		protected: false
	})
	h.branch_memo.put(infra.Digest128{
		hi: 99
		lo: 1
	}, infra.BranchReadoutValue{
		payload:       'memo'
		input_tokens:  1
		output_tokens: 1
	})
	h.pt.response_cache.entries[u64(123)] = contracts.ResponseCacheEntry{}
	assert em_lim < shed_lim
	for p in ['/v1/chat/completions', '/v1/completions', '/v1/messages', '/v1/v1/messages',
		'/v1/responses'] {
		resp := h.check_memory_pressure_admission_at(p, 120_000, shed_lim, cg_high) or {
			panic('expected 503 shed response for ${p}')
		}
		assert resp.status_code == 503
		assert infra.header_get_opt(resp.header, .retry_after) == '5'
		assert resp.body == '{"error":{"type":"server_overloaded","code":"memory_pressure_high","message":"Server under memory pressure; retry shortly"}}'
	}
	// Emergency reclaim ran during active_jobs=1 without touching owner-thread pt.response_cache.
	assert hc.get('https://em-shed.example/item') == none
	assert h.branch_memo.stats().size == 0
	assert u64(123) in h.pt.response_cache.entries
	// Live post_gc_bytes fell below 85% * 16 GiB, so emergency streak resets to 0.
	assert h.rss_emergency_streak == 0
	assert h.last_rss_gc_ms == 120_000

	// Exponential backoff (5 -> 15 -> 30 -> 60s) + GC growth hysteresis (< +256 MiB & < 30s skips STW GC).
	h.rss_emergency_streak = 1
	h.last_rss_post_gc_bytes = shed_lim
	h.last_rss_watchdog_ms = 120_000
	h.last_rss_gc_ms = 120_000
	hc.put(&web_tools.HttpCacheEntry{
		url:       'https://em-backoff.example/item'
		body:      'cached'
		byte_size: 64
		protected: false
	})
	assert !h.run_host_rss_watchdog_core(125_000, shed_lim, cg_high)
	assert hc.get('https://em-backoff.example/item') != none
	// At +15s (streak 1 cooldown elapsed), flat RSS and < 30s since GC => cache-only tick, no STW GC.
	assert !h.run_host_rss_watchdog_core(135_000, shed_lim, cg_high)
	assert hc.get('https://em-backoff.example/item') == none
	assert h.last_rss_gc_ms == 120_000
	assert h.rss_emergency_streak == 2
	// Streak 2 cooldown requires +30s (165_000).
	assert !h.run_host_rss_watchdog_core(150_000, shed_lim, cg_high)
	assert h.run_host_rss_watchdog_core(165_000, shed_lim, cg_high)
	assert h.last_rss_gc_ms == 165_000
	// Streak 3 caps at 60s cooldown.
	h.rss_emergency_streak = 3
	h.last_rss_watchdog_ms = 165_000
	assert !h.run_host_rss_watchdog_core(224_999, shed_lim, cg_high)
	// Dropping below 85% resets streak to 0; +256 MiB spike re-triggers GC after 5s cooldown.
	assert !h.run_host_rss_watchdog_core(225_000, em_lim - 1, cg_high)
	assert h.rss_emergency_streak == 0
	h.last_rss_post_gc_bytes = shed_lim
	h.last_rss_gc_ms = 220_000 // < 30s ago so only +256 MiB growth triggers GC
	assert h.run_host_rss_watchdog_core(230_000, shed_lim + admin.host_rss_emergency_gc_growth_step_bytes,
		cg_high)
	assert h.last_rss_gc_ms == 230_000

	// Mutex-backed RSS+swap cache honors 250ms TTL hit, expires at >= 250ms, and bumps gen on invalidate.
	h.rss_swap_cache_mu.@lock()
	h.rss_swap_cached_bytes = u64(123456)
	h.rss_swap_cached_ms = 200_000
	gen_before := h.rss_swap_cache_gen
	h.rss_swap_cache_mu.unlock()
	assert h.read_rss_swap_cached_at(200_249, admin.host_rss_cached_read_ttl_ms) == u64(123456)
	refreshed := h.read_rss_swap_cached_at(200_250, admin.host_rss_cached_read_ttl_ms)
	assert refreshed > 0 && refreshed != u64(123456)
	assert h.rss_swap_cached_bytes == refreshed && h.rss_swap_cached_ms == 200_250
	h.invalidate_rss_swap_cache()
	assert h.rss_swap_cached_bytes == 0 && h.rss_swap_cached_ms == 0
	assert h.rss_swap_cache_gen == gen_before + 1
}

fn test_memory_pressure_live_wire_contract_http_and_sse() {
	cfg := config.RuntimeConfig{
		served_name:       'wire-shed-test'
		max_batch_size:    4
		host_ram_limit_mb: 16384
	}
	mut cs := config.new_config_store(cfg)
	mut pt := kv_core.new_page_table(16, 4, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run:       true
		transport_cfg: infra.TransportConfig{
			cors_origin: 'http://127.0.0.1'
		}
	})
	defer {
		h.close_resources()
	}
	live_rss := admin.read_process_rss_plus_swap_bytes()
	assert live_rss > 0
	// Force real OS RSS+swap read to exceed 88% * cgroup_high via production hw_snapshot_fn hook.
	h.hw_snapshot_fn = fn [live_rss] () sys.HardwareResourceSnapshot {
		return sys.HardwareResourceSnapshot{
			cgroup_high_bytes: live_rss
			cgroup_max_bytes:  live_rss * 2
		}
	}
	h.bind_handler_callbacks()
	want_body := '{"error":{"type":"server_overloaded","code":"memory_pressure_high","message":"Server under memory pressure; retry shortly"}}'

	// 1. Live POST /v1/chat/completions through router_dispatch.v -> handle_with_peer_admitted.
	mut post_hdr := nhttp.new_header()
	post_hdr.set(.origin, 'http://127.0.0.1')
	post_resp := h.handle(nhttp.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: post_hdr
		data:   '{"model":"wire-shed-test","messages":[{"role":"user","content":"secret-prompt"}]}'
	})
	assert post_resp.status_code == 503
	assert infra.header_get_opt(post_resp.header, .retry_after) == '5'
	assert infra.header_get_opt(post_resp.header, .access_control_allow_origin) == 'http://127.0.0.1'
	assert infra.header_get_opt(post_resp.header, .vary) == 'Origin'
	assert infra.header_get_opt(post_resp.header, .x_content_type_options) == 'nosniff'
	assert infra.header_get_opt(post_resp.header, .x_frame_options) == 'DENY'
	assert infra.header_get_opt(post_resp.header, .content_security_policy).len > 0
	assert post_resp.body == want_body
	assert !post_resp.body.contains('secret-prompt')

	// 2. Live SSE dispatch_sse_fn through http_wiring.v over loopback TCP socket.
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or { panic(err) }
	}
	addr := ln.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	mut sse_hdr := nhttp.new_header()
	sse_hdr.set(.origin, 'http://127.0.0.1')
	sse_req := nhttp.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: sse_hdr
		data:   '{"stream":true,"messages":[{"role":"user","content":"secret-sse"}]}'
	}
	mut h_ptr := &h
	mut sse_status := 0
	mut sse_detail := ''
	mut st_box := &sse_status
	mut det_box := &sse_detail
	srv_t := spawn fn [mut ln, mut h_ptr, sse_req, mut st_box, mut det_box] () {
		mut sconn := ln.accept() or { return }
		defer {
			infra.clear_conn_request_id(h_ptr.infra_st.req_id_state, sconn.handle)
			sconn.close() or { eprintln('sconn close failed: ${err}') }
		}
		infra.set_conn_request_context(h_ptr.infra_st.req_id_state, sconn.handle, 'req-sse-shed',
			sse_req)
		h_ptr.infra_st.dispatch_sse_fn(sse_req, '/v1/chat/completions', map[string]json2.Any{}, mut
			sconn)
		st, det := infra.get_conn_sse_outcome(h_ptr.infra_st.req_id_state, sconn.handle)
		unsafe {
			*st_box = st
			*det_box = det
		}
	}()
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli.close() or { panic(err) }
	}
	mut buf := [4096]u8{}
	mut raw_sse := ''
	for {
		n := cli.read(mut buf[..]) or { break }
		if n <= 0 {
			break
		}
		raw_sse += buf[..n].bytestr()
	}
	srv_t.wait()
	assert sse_status == 503 && sse_detail == 'memory_pressure_high'
	assert raw_sse.contains('503 Service Unavailable')
	assert raw_sse.contains('Retry-After: 5')
	assert raw_sse.contains('Access-Control-Allow-Origin: http://127.0.0.1')
	assert raw_sse.contains('Vary: Origin')
	assert raw_sse.contains('X-Content-Type-Options: nosniff')
	assert raw_sse.contains('X-Frame-Options: DENY')
	assert raw_sse.contains('Content-Security-Policy:')
	assert raw_sse.ends_with(want_body)
	assert !raw_sse.contains('secret-sse')

	// 3. Under identical active pressure, /health and /metrics still return 200 with consistent fields.
	health_resp := h.handle(nhttp.Request{
		method: .get
		url:    '/health'
	})
	assert health_resp.status_code == 200
	h_obj := infra.decode_json_object(health_resp.body) or {
		panic('invalid /health JSON: ${err}')
	}
	hw := (h_obj['hardware'] or { panic('missing hardware in /health') }).as_map()
	assert (hw['process_rss_bytes'] or { panic('missing process_rss_bytes') }).i64() > 0
	assert 'gc_heap_bytes' in hw && 'gc_free_bytes' in hw && 'gc_unmapped_bytes' in hw
	assert 'cgroup_high_bytes' in hw && 'cgroup_max_bytes' in hw

	metrics_resp := h.handle(nhttp.Request{
		method: .get
		url:    '/metrics'
	})
	assert metrics_resp.status_code == 200
	for metric_name in ['es_gc_heap_bytes', 'es_gc_free_bytes', 'es_gc_unmapped_bytes',
		'es_rss_anon_bytes', 'es_rss_non_gc_anon_bytes'] {
		assert metrics_resp.body.contains(metric_name), 'missing ${metric_name} in /metrics'
	}

	// 4. PSI full_avg10 >= 5.0 with cgroup_high == 0 unlocks emergency eviction while active_jobs = 1.
	h.metrics.mu.@lock()
	h.metrics.active_jobs = 1
	h.metrics.mu.unlock()
	h.last_rss_watchdog_ms = 0
	h.last_rss_gc_ms = 0
	h.last_rss_post_gc_bytes = 0
	h.rss_emergency_streak = 0
	h.hw_snapshot_fn = fn () sys.HardwareResourceSnapshot {
		return sys.HardwareResourceSnapshot{
			cgroup_high_bytes: 0
			psi_memory:        sys.PsiPressure{
				available:  true
				full_avg10: 5.0
			}
		}
	}
	mut hc := h.web_tools_st.http_fetch_cache
	hc.put(&web_tools.HttpCacheEntry{
		url:       'https://psi-em.example/item'
		body:      'cached'
		byte_size: 64
		protected: false
	})
	h.pt.response_cache.entries[u64(456)] = contracts.ResponseCacheEntry{}
	assert h.run_host_rss_watchdog_core(300_000, 0, 0)
	assert hc.get('https://psi-em.example/item') == none
	assert u64(456) in h.pt.response_cache.entries
	assert h.rss_emergency_streak == 1
}

fn test_handler_close_resources_closes_ephemeral_cache() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'eph-close-test'
		max_seq_len: 1024
	})
	mut pt := kv_core.new_page_table(8, 16, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run: true
	})
	assert h.security_st.ephemeral_cache != unsafe { nil }
	mut eph := h.security_st.ephemeral_cache
	secret := []u8{len: 32, init: u8(index + 1)}
	now_ns := i64(time.sys_mono_now())
	stored := eph.put_at('run-close-1', secret, 'tenant-a', 'ephemeral-body'.bytes(), 60, false,
		now_ns) or { panic('expected put_at to succeed before close: ${err}') }
	assert stored
	h.close_resources()
	assert h.security_st.ephemeral_cache == unsafe { nil }
	if _ := eph.put_at('run-close-2', secret, 'tenant-a', 'after-close'.bytes(), 60, false,
		now_ns + 1)
	{
		assert false, 'put_at must fail after close_resources'
	} else {
		assert err.msg().contains('closed')
	}
	if _ := eph.get_at('run-close-1', secret, 'tenant-a', now_ns + 1) {
		assert false, 'get_at must fail after close_resources'
	} else {
		assert err.msg().contains('closed')
	}
	h.close_resources()
	assert h.security_st.ephemeral_cache == unsafe { nil }
}

fn test_mcp_tools_call_per_tool_scope_and_unknown_scope() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'mcp-scope-test'
		max_seq_len: 16384
		loop_passes: 1
	})
	mut pt := kv_core.new_page_table(8, 16, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run: true
	})
	defer {
		h.close_resources()
	}
	read_key := 'rk-mcp-0123456789abcdef0123456789'
	inf_key := 'ik-mcp-0123456789abcdef0123456789'
	adm_key := 'ak-mcp-0123456789abcdef0123456789'
	h.security_st.scoped_auth.register_key(read_key, [.read], 'ro')
	h.security_st.scoped_auth.register_key(inf_key, [.inference], 'inf')
	h.security_st.scoped_auth.register_key(adm_key, [.admin], 'adm')
	make_mcp_req := fn (key string, body string) nhttp.Request {
		mut hdr := nhttp.new_header()
		hdr.set(.content_type, 'application/json')
		hdr.set_custom('X-API-Key', key) or { panic(err) }
		return nhttp.Request{
			method: .post
			url:    '/mcp'
			header: hdr
			data:   body
		}
	}
	status_body := '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"esv_status","arguments":{}}}'
	prewarm_body := '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"esv_prewarm","arguments":{"prompt":"hello"}}}'
	knobs_body := '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"esv_knobs_set","arguments":{"knobs":{"loop_passes":"1"}}}}'

	// .read key allows esv_status and denies esv_prewarm and esv_knobs_set.
	r_ro_status := h.handle(make_mcp_req(read_key, status_body))
	assert r_ro_status.status_code == 200 && r_ro_status.body.contains('"result"')
		&& !r_ro_status.body.contains('-32001')
	r_ro_prewarm := h.handle(make_mcp_req(read_key, prewarm_body))
	assert r_ro_prewarm.status_code == 200 && r_ro_prewarm.body.contains('-32001')
		&& r_ro_prewarm.body.contains('insufficient_scope')
	r_ro_knobs := h.handle(make_mcp_req(read_key, knobs_body))
	assert r_ro_knobs.status_code == 200 && r_ro_knobs.body.contains('-32001')
		&& r_ro_knobs.body.contains('insufficient_scope')

	// .inference key allows esv_prewarm and denies esv_knobs_set.
	r_inf_prewarm := h.handle(make_mcp_req(inf_key, prewarm_body))
	assert r_inf_prewarm.status_code == 200 && r_inf_prewarm.body.contains('"result"')
		&& !r_inf_prewarm.body.contains('-32001')
	r_inf_knobs := h.handle(make_mcp_req(inf_key, knobs_body))
	assert r_inf_knobs.status_code == 200 && r_inf_knobs.body.contains('-32001')
		&& r_inf_knobs.body.contains('insufficient_scope')

	// .admin key allows esv_knobs_set.
	r_adm_knobs := h.handle(make_mcp_req(adm_key, knobs_body))
	assert r_adm_knobs.status_code == 200 && r_adm_knobs.body.contains('"result"')
		&& !r_adm_knobs.body.contains('-32001')

	// Unknown or empty scope strings fail closed with unknown_scope.
	adm_req := make_mcp_req(adm_key, knobs_body)
	ok_unk, msg_unk := h.mcp_ctx_tmpl.authorize_scope(adm_req, 'bogus_scope')
	assert !ok_unk && msg_unk == 'unknown_scope'
	ok_empty, msg_empty := h.mcp_ctx_tmpl.authorize_scope(adm_req, '')
	assert !ok_empty && msg_empty == 'unknown_scope'
}
