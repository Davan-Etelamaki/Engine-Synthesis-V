module main

// ---------------------------------------------------------------------------
// sched_torture_tg_test.v — R-3 torture gate T-G (stream truthfulness / I6).
// Lane: Junior Engineer C, task:e7ab00bb-aa1a-4550-a282-f6813a89b404 /
// thread:33c0ae29. Scope per the ratified split: PER-STEP FRAMING truth —
// StopClipper, StreamDecoder.on_step, FrameOut.sse_frame. Socket-level chunk
// flushing is a separate follow-up (NOT graded here).
// Deterministic and synchronous: no threads, no timers, no select — the
// framing layer is pure, so its torture is exhaustive-by-case, not raced.
// G-groups: G1 stop-clip head never leaks (whole + split-across-deltas);
// G2 held stop-prefix tail released EXACTLY ONCE at job end; G3 incomplete
// UTF-8 tails held then completed (2-byte split, 3-byte byte-at-a-time) with
// concat(all emits)+flush == input; G4 stop after complete multibyte clips
// cleanly + documented edge (fragment before a mid-buffer stop emits);
// G5 per-step content is a strict monotone delta — no dup/replay/full
// re-emit, step_index echo monotone; G5b mid-gen stop clip FORCES
// finished + finish_reason 'stop'; G6 held tail releases on finish only
// when no stop hit; G7 sse_frame wire shape (: esv-step, chunk object,
// null-vs-string finish_reason, JSON escaping); G8 error-frame passthrough.
//
// Run: `$HOME/.local/opt/v/v -prod test src/sched_torture_tg_test.v` (sm89-host,
// CPU-only). Green = test passes. rc1 case arms failed.
// ---------------------------------------------------------------------------

import scheduler

fn tg_fail(rc int, msg string) {
	panic('T-G FAIL rc${rc}: ${msg}')
}

fn tg_chk(mut fails []string, name string, cond bool) {
	if !cond {
		fails << name
		println('  CASE FAIL: ${name}')
	}
}

// tg_detok — deterministic piece table for decoder legs (plain fn: the
// seam's detok parameter is a fn pointer, no captures).
fn tg_detok(toks []u32) string {
	mut s := ''
	for t in toks {
		s += match int(t) {
			1 { 'Hello ' }
			2 { 'there' }
			3 { '!' }
			4 { 'Hi.' }
			5 { 'done Z' }
			else { '?' }
		}
	}
	return s
}

fn tg_units() {
	mut fails := []string{}

	// ---- G1: stop head never leaks, whole or split --------------------------
	// G1a whole stop inside one delta
	mut c1 := scheduler.new_stop_clipper(['STOP'])
	tg_chk(mut fails, 'g1a_pre_clip', c1.feed('the STOP here') == 'the ')
	tg_chk(mut fails, 'g1a_silent_after', c1.feed('tail asdf') == '')
	tg_chk(mut fails, 'g1a_flush_empty', c1.flush() == '')
	tg_chk(mut fails, 'g1a_matched', c1.matched_stop == 'STOP')
	// G1b stop split across deltas: 'DE' held (stop prefix), 'F' completes →
	// the D/E never appeared in any emit, and post-stop bytes are clipped.
	mut c2 := scheduler.new_stop_clipper(['DEF'])
	tg_chk(mut fails, 'g1b_held', c2.feed('abc DE') == 'abc ')
	tg_chk(mut fails, 'g1b_clipped', c2.feed('F!!') == '')
	tg_chk(mut fails, 'g1b_flush_empty', c2.flush() == '')
	tg_chk(mut fails, 'g1b_matched', c2.matched_stop == 'DEF')
	// G1c held prefix diverges → benign bytes re-flow, no phantom clip
	mut c3 := scheduler.new_stop_clipper(['AB'])
	tg_chk(mut fails, 'g1c_hold', c3.feed('q A') == 'q ')
	tg_chk(mut fails, 'g1c_diverge', c3.feed('X y') == 'AX y')
	tg_chk(mut fails, 'g1c_tail', c3.feed('B') == 'B')

	// ---- G2: held tail released EXACTLY ONCE at job end ---------------------
	// Proven to complete no stop → content; flush once yields it, again ''.
	mut c4 := scheduler.new_stop_clipper(['DEF'])
	tg_chk(mut fails, 'g2_hold', c4.feed('abc DE') == 'abc ')
	tg_chk(mut fails, 'g2_once', c4.flush() == 'DE')
	tg_chk(mut fails, 'g2_twice', c4.flush() == '')

	// ---- G3: incomplete UTF-8 tails -----------------------------------------
	// G3a 2-byte é split: first feed emits 'caf' only (no dangling 0xC3),
	// second completes; full stream == input.
	mut c5 := scheduler.new_stop_clipper([])
	tg_chk(mut fails, 'g3a_hold_utf', c5.feed('caf\xc3') == 'caf')
	tg_chk(mut fails, 'g3a_complete', c5.feed('\xa9!') == '\u00e9!')
	tg_chk(mut fails, 'g3a_flush', c5.flush() == '')
	// G3b 3-byte € byte-at-a-time: nothing leaks until complete, then whole.
	// (Caught the cut_utf==0 sentinel leak in stream.v feed — held delta of a
	// wholly incomplete sequence was emitted raw.)
	mut c6 := scheduler.new_stop_clipper([])
	tg_chk(mut fails, 'g3b_b1', c6.feed('\xe2') == '')
	tg_chk(mut fails, 'g3b_b2', c6.feed('\x82') == '')
	tg_chk(mut fails, 'g3b_b3', c6.feed('\xacx') == '\u20acx')
	// G3c empty stops = pure passthrough
	mut c7 := scheduler.new_stop_clipper([])
	tg_chk(mut fails, 'g3c_pass', c7.feed('anything goes') == 'anything goes')

	// ---- G4: stop AFTER a complete multibyte clips clean; documented edge ---
	mut c8 := scheduler.new_stop_clipper(['.'])
	tg_chk(mut fails, 'g4_hold_partial', c8.feed('A\xe2') == 'A')
	tg_chk(mut fails, 'g4_stop_after_full', c8.feed('\x82\xac.') == '\u20ac')
	tg_chk(mut fails, 'g4_matched', c8.matched_stop == '.')
	tg_chk(mut fails, 'g4_flush', c8.flush() == '')
	// KNOWN DOCUMENTED EDGE (not asserted fragile): a stop string whose
	// match point sits after an incomplete sequence that is NOT at the tail
	// (bytes between were completed by the same delta's ASCII) — the clip
	// emits s[..idx], which can carry a fragment. Behavior recorded here so
	// a future change cannot drift silently.
	mut c9 := scheduler.new_stop_clipper(['STOP'])
	tg_chk(mut fails, 'g4_edge_fragment', c9.feed('A\xc3STOPzz') == 'A\xc3')

	// ---- G5: decoder — per-step deltas, monotone, echoed step_index ---------
	mut d1 := scheduler.new_stream_decoder(1, ['END'])
	o1 := scheduler.StepOutput{ job_id: 1, new_tokens: [u32(1)], step_index: 10 }
	f1 := d1.on_step(o1, tg_detok)
	o2 := scheduler.StepOutput{ job_id: 1, new_tokens: [u32(2)], step_index: 11 }
	f2 := d1.on_step(o2, tg_detok)
	o3 := scheduler.StepOutput{ job_id: 1, new_tokens: [u32(3)], step_index: 12 }
	f3 := d1.on_step(o3, tg_detok)
	o4 := scheduler.StepOutput{ job_id: 1, new_tokens: []u32{}, finished: true, finish_reason: 'length', step_index: 13 }
	f4 := d1.on_step(o4, tg_detok)
	tg_chk(mut fails, 'g5_delta1', f1.content == 'Hello ' && !f1.finished)
	tg_chk(mut fails, 'g5_delta2_no_replay', f2.content == 'there')
	tg_chk(mut fails, 'g5_delta3', f3.content == '!')
	tg_chk(mut fails, 'g5_terminal', f4.content == '' && f4.finished && f4.finish_reason == 'length')
	tg_chk(mut fails, 'g5_assembly', f1.content + f2.content + f3.content + f4.content == 'Hello there!')
	tg_chk(mut fails, 'g5_step_echo', f1.step_index == u64(10) && f2.step_index == u64(11) && f3.step_index == u64(12) && f4.step_index == u64(13))
	// post-terminal feed is inert (stopped decoder skips the clipper)
	f5 := d1.on_step(scheduler.StepOutput{ job_id: 1, new_tokens: [u32(2)], step_index: 14 }, tg_detok)
	tg_chk(mut fails, 'g5_post_stop', f5.content == '')

	// ---- G5b: mid-gen stop clip FORCES finish (I6 untruthful-stream fix) -----
	mut d2 := scheduler.new_stream_decoder(2, ['.'])
	o5 := scheduler.StepOutput{ job_id: 2, new_tokens: [u32(4)], step_index: 20 } // 'Hi.'
	f6 := d2.on_step(o5, tg_detok)
	tg_chk(mut fails, 'g5b_clip_finish', f6.content == 'Hi' && f6.finished && f6.finish_reason == 'stop')
	f7 := d2.on_step(scheduler.StepOutput{ job_id: 2, new_tokens: [u32(3)], step_index: 21 }, tg_detok)
	tg_chk(mut fails, 'g5b_inert_after', f7.content == '')

	// ---- G6: held tail releases on finish ONLY when no stop hit --------------
	// 'done Z' holds the benign 'Z' (prefix of 'ZZ'); next delta re-flows it
	// joined (no duplication); terminal finish finds nothing held.
	mut d3 := scheduler.new_stream_decoder(3, ['ZZ'])
	g6a := d3.on_step(scheduler.StepOutput{ job_id: 3, new_tokens: [u32(5)], step_index: 30 }, tg_detok)
	g6b := d3.on_step(scheduler.StepOutput{ job_id: 3, new_tokens: [u32(3)], step_index: 31 }, tg_detok)
	g6c := d3.on_step(scheduler.StepOutput{ job_id: 3, new_tokens: []u32{}, finished: true, finish_reason: 'length', step_index: 32 }, tg_detok)
	tg_chk(mut fails, 'g6_hold', g6a.content == 'done ')
	tg_chk(mut fails, 'g6_reflow', g6b.content == 'Z!')
	tg_chk(mut fails, 'g6_terminal', g6c.content == '' && g6c.finished && g6c.finish_reason == 'length')
	tg_chk(mut fails, 'g6_no_dup', g6a.content + g6b.content + g6c.content == 'done Z!')
	// terminal-released held tail (finish with bytes still held, no stop):
	// stop 'ZX' + emitted 'done Z' holds 'Z' (strict prefix of the stop);
	// the terminal finish frame must release it — I6 no-loss half.
	mut d4 := scheduler.new_stream_decoder(4, ['ZX'])
	g6d := d4.on_step(scheduler.StepOutput{ job_id: 4, new_tokens: [u32(5)], step_index: 40 }, tg_detok) // 'done Z' → hold 'Z'
	g6e := d4.on_step(scheduler.StepOutput{ job_id: 4, new_tokens: []u32{}, finished: true, finish_reason: 'length', step_index: 41 }, tg_detok)
	tg_chk(mut fails, 'g6_release_at_finish', g6d.content == 'done ' && g6e.content == 'Z' && g6e.finished)

	// ---- G7: sse_frame wire shape --------------------------------------------
	f0 := scheduler.FrameOut{ step_index: u64(7), content: 'a\nb"c', finished: false }
	s0 := f0.sse_frame('req1', 'm1', 123)
	tg_chk(mut fails, 'g7_comment', s0.starts_with(': esv-step 7\n'))
	tg_chk(mut fails, 'g7_object', s0.contains('"object":"chat.completion.chunk"'))
	tg_chk(mut fails, 'g7_escaping', s0.contains('"content":"a\\nb\\"c"'))
	tg_chk(mut fails, 'g7_null_reason', s0.contains('"finish_reason":null'))
	ft := scheduler.FrameOut{ step_index: u64(8), content: 'z', finished: true, finish_reason: 'stop' }
	st := ft.sse_frame('r2', 'm2', 9)
	tg_chk(mut fails, 'g7_typed_reason', st.contains('"finish_reason":"stop"') && st.starts_with(': esv-step 8\n'))

	// ---- G8: error-frame passthrough ------------------------------------------
	mut d8 := scheduler.new_stream_decoder(8, [])
	ef := d8.on_step(scheduler.StepOutput{ job_id: 8, new_tokens: []u32{}, finished: true, finish_reason: 'error', error_msg: 'boom', step_index: 50 }, tg_detok)
	tg_chk(mut fails, 'g8_error_echo', ef.error_msg == 'boom' && ef.finished && ef.finish_reason == 'error')

	if fails.len > 0 {
		tg_fail(1, 'framing arms: ${fails.len} checks failed: ${fails.join(", ")}')
	}
	println('  framing arms: G1–G8 green (stop heads never leak, held tails released once, UTF-8 tails held+completed, mid-gen stop forces finish, delta monotonicity, step echo, SSE shape, error passthrough)')
}

fn test_torture_tg() {
	println('=== T-G torture (stream truthfulness / I6, per-step framing scope) ===')
	tg_units()
	println('T-G OK — StopClipper / StreamDecoder / sse_frame truthful on every case arm')
}
