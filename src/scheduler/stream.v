module scheduler

// R-3 lane (Junior Engineer C): truthful incremental SSE per
// SCHEDULER_CONTRACT.md §3 / I6.
//
// Seam per claim adjudication (message:4d41bb0b, @Junior Engineer D):
//   - Downstream of the spine's per-job out-channels: one channel recv =
//     one step = one flush (I6). Frames never flush mid-step; the decoder
//     state machine here is per-job (contract §6 BPE rule: immutable
//     tokenizer cache, per-adapter decoder state — mirrors cognition.
//     StreamParser's job-owned design).
//   - Reads scheduler.StepOutput only (no redefinition). step_index is
//     added to StepOutput by the spine; until it lands, the local
//     STEP_INDEX_PENDING_SPINE marker below marks the single read site.
//   - Stop-string clip with partial-suffix holdback: a stop string split
//     across step boundaries must not leak its head to the client before the
//     clip decision, and must not be lost when the next frame completes it.
//   - x-esv-step-index is emitted per flush from the frame's step_index.
//
// Toggle-off by construction: http.v does not import this until the owner
// path is live; today's byte-compatible path stays untouched.
//
// String indexing convention in this V build: `s[i]` and `a..b` ranges are
// BYTES; `s[i..j]` is runes. All slicing below is byte-ranged.

import json2

// StopClipper holds per-job text state for stop-string matching across
// step-boundary frames. feed() returns the text safe to emit now; held
// tail is re-prepended on the next feed (it may complete a stop string).
pub struct StopClipper {
mut:
	held  string
	stops []string
	// stop_hit: a stop string was matched; everything after the earliest
	// match is clipped and the clipper is terminal (no more emissions).
	stop_hit bool
	// matched_stop records which stop string fired (finish_reason truth,
	// I6: the frame that clips must say why).
pub mut:
	matched_stop string
}

pub fn new_stop_clipper(stops []string) StopClipper {
	return StopClipper{ stops: stops }
}

// earliest_stop finds the earliest occurrence of any stop string in sb
// (byte offsets). Mirrors http.v apply_stop_strings semantics, kept local
// so the incremental path does not depend on the handler's helper.
fn earliest_stop(sb []u8, stops []string) (int, string) {
	mut best := -1
	mut hit := ''
	for st in stops {
		if st.len == 0 {
			continue
		}
		stb := st.bytes()
		for i := 0; i + stb.len <= sb.len; i++ {
			mut ok := true
			for j := 0; j < stb.len; j++ {
				if sb[i + j] != stb[j] {
					ok = false
					break
				}
			}
			if ok && (best < 0 || i < best) {
				best = i
				hit = st
				break // earliest position for this stop; other stops still checked
			}
		}
	}
	return best, hit
}

// suffix_stop_prefix_len returns the length (bytes) of the longest suffix of
// sb that is a strict prefix of any stop string — the holdback window. A
// stop string split across frames lands entirely inside this window (its
// head is a prefix of the stop, its tail arrives next frame), so holding
// exactly this suffix is sufficient and never holds more than one
// stop-length of text.
fn suffix_stop_prefix_len(sb []u8, stops []string) int {
	mut best := 0
	for st in stops {
		stb := st.bytes()
		if stb.len == 0 {
			continue
		}
		max_k := if stb.len - 1 < sb.len { stb.len - 1 } else { sb.len }
		for k := max_k; k > 0; k-- {
			mut ok := true
			for j := 0; j < k; j++ {
				if sb[sb.len - k + j] != stb[j] {
					ok = false
					break
				}
			}
			if ok {
				if k > best {
					best = k
				}
				break
			}
		}
	}
	return best
}

fn incomplete_utf8_tail_start(sb []u8) int {
	if sb.len == 0 {
		return -1
	}
	last := sb.len - 1
	mut i := last
	for i > 0 && (sb[i] & 0xC0) == 0x80 {
		i--
	}
	lead := sb[i]
	mut need := 0
	if lead & 0x80 == 0 {
		need = 1
	} else if lead & 0xE0 == 0xC0 {
		need = 2
	} else if lead & 0xF0 == 0xE0 {
		need = 3
	} else if lead & 0xF8 == 0xF0 {
		need = 4
	}
	if last - i + 1 < need {
		return i
	}
	return -1
}

// feed ingests one step-boundary delta (decoded text for tokens emitted in
// that step) and returns the text safe to emit in the SSE frame for this
// step. Multi-byte UTF-8 split across token boundaries is held too: a
// trailing incomplete sequence is never emitted (truthful frames).
pub fn (mut c StopClipper) feed(delta string) string {
	if c.stop_hit {
		return ''
	}
	mut s := c.held + delta
	c.held = ''
	mut sb := s.bytes()

	// 1. hold back an incomplete UTF-8 tail (up to 3 bytes)
	cut_utf := incomplete_utf8_tail_start(sb)

	// 2. stop-string match over the full buffer (held + delta)
	idx, st := earliest_stop(sb, c.stops)
	if idx >= 0 {
		c.stop_hit = true
		c.matched_stop = st
		mut out := s[..idx]
		// cut_utf < idx means an incomplete UTF-8 tail sits before the match;
		// hold the bytes between it and the clip point.
		if cut_utf >= 0 && cut_utf < idx {
			out = s[..cut_utf]
			c.held = s[cut_utf..idx]
		}
		return out
	}

	// 3. no match: emit everything except the holdback window.
	// Review fix (Package 2, 2026-12-09): cut_utf is a *start index*, not a
	// suffix length — the bytes to hold behind it are sb.len - cut_utf. The
	// window is the max of the stop-prefix holdback and the UTF-8 tail hold.
	mut hold := suffix_stop_prefix_len(sb, c.stops)
	if cut_utf >= 0 {
		uh := sb.len - cut_utf
		if uh > hold {
			hold = uh
		}
	}
	if hold >= sb.len {
		c.held = s
		return ''
	}
	out := s[..sb.len - hold]
	c.held = s[sb.len - hold..]
	return out
}

// flush releases any held tail at job end (finish/cancel): the
// held bytes were proven to complete no stop string, so they are content.
pub fn (mut c StopClipper) flush() string {
	out := c.held
	c.held = ''
	return out
}

// flush_complete_utf8 releases held bytes at length-truncated job end,
// dropping any incomplete trailing UTF-8 byte sequence so max_tokens
// cutting mid-codepoint never emits trailing U+FFFD.
pub fn (mut c StopClipper) flush_complete_utf8() string {
	out := c.held
	c.held = ''
	if out.len == 0 {
		return ''
	}
	cut := incomplete_utf8_tail_start(out.bytes())
	if cut >= 0 {
		return out[..cut]
	}
	return out
}

// FrameOut is one client-visible SSE frame produced from one StepOutput.
// One recv = one step = one flush (I6).
pub struct FrameOut {
pub:
	step_index    u64
	content       string // clipped delta (empty when everything was held)
	finished      bool
	finish_reason string
	// raw_new_tokens echoes the frame's token ids for the non-text paths.
	raw_new_tokens []u32
	error_msg      string
}

// StreamDecoder is the per-job incremental SSE state machine. The http
// handler creates one per streaming request and feeds it every StepOutput
// arriving on that job's out-channel; nothing here touches the scheduler.
pub struct StreamDecoder {
pub mut:
	job_id  int
	clipper StopClipper
	stopped bool
}

pub fn new_stream_decoder(job_id int, stops []string) StreamDecoder {
	return StreamDecoder{
		job_id:  job_id
		clipper: new_stop_clipper(stops)
	}
}

// on_step converts one StepOutput frame into one FrameOut. Text is decoded
// via the wired detok fn (per-step delta only — never the full sequence),
// clipped through the stop state machine, and flushed at this boundary
// only. finished/error pass through verbatim (I6 truthfulness).
pub fn (mut d StreamDecoder) on_step(o StepOutput, detok fn (toks []u32) string) FrameOut {
	mut content := ''
	if !d.stopped {
		delta := detok(o.new_tokens)
		content = d.clipper.feed(delta)
	}
	mut reason := o.finish_reason
	mut fin := o.finished || d.stopped
	if d.clipper.stop_hit {
		// A stop-string clip is always a client-visible termination, even if
		// o.finished arrived on the same step with another reason (e.g. length).
		fin = true
		reason = 'stop'
		d.stopped = true
	}
	if fin {
		// release held tail unless a stop clip already terminated the text
		if !d.stopped && !d.clipper.stop_hit {
			if reason == 'length' {
				content += d.clipper.flush_complete_utf8()
			} else {
				content += d.clipper.flush()
			}
		}
		d.stopped = true
	}
	// Seam ruling 1: StepOutput.step_index is stamped loop-side by the
	// spine (owner_loop.v) at every out-channel send.
	return FrameOut{
		step_index:     u64(o.step_index)
		content:        content
		finished:       fin
		finish_reason:  reason
		raw_new_tokens: o.new_tokens
		error_msg:      o.error_msg
	}
}

// sse_frame renders one FrameOut as an OpenAI chat.completion.chunk SSE
// frame body (delta.content only; role frame and usage frame stay in the
// handler, which owns request metadata). x-esv-step-index is the HTTP
// header the handler sets from step_index — SSE itself carries the number
// in the frame comment line for client-side ordering checks.
fn (f &FrameOut) sse_frame(req_id string, model string, created i64) string {
	mut fr := ': esv-step ${f.step_index}\n'
	fr += 'data: {"id":${jstr_escape(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr_escape(model)},"choices":[{"index":0,"delta":{"content":${jstr_escape(f.content)}},"finish_reason":${if f.finished { jstr_escape(f.finish_reason) } else { 'null' }}}]}\n\n'
	return fr
}

fn jstr_escape(s string) string {
	// Same semantics as http.v jstr (json2.encode) — kept local so the
	// scheduler module does not depend on the server package.
	return json2.encode(s)
}
