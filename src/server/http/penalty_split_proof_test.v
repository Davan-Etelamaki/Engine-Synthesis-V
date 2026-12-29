// Scope: Prompt-vs-output token penalty history splitting and application semantics.
// Targets: split history slicing and two-pass penalty scoring against a reference implementation.
// Invariants: prompt-only tokens receive repetition penalty only while output tokens receive all three.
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
import server.infra
import server.web_tools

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
	assert web_tools.penalty_history_slice(prefix, prompt_len, f32(1.0)) == [u32(30), u32(40), u32(40)]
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
	assert check_http_nonce_replay_with_state(mut nr, 'http-r1')
	assert !check_http_nonce_replay_with_state(mut nr, 'http-r1')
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
		ln.close() or {}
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
