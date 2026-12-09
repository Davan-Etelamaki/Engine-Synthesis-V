module server

import cognition
import config
import draft
import json2
import kv
import model
import multimodal
import net.http
import os
import scheduler
import storage
import strings
import sync
import time
import tokenizer

pub struct ServerOptions {
pub mut:
	host       string = '0.0.0.0'
	api_key    string
	cache_mode string = 'NVFP4'
	dry_run    bool
	infer_fn   ?InferenceHook
	forward_fn ?scheduler.ForwardFn
	model      &model.Qwen4ExpModel = unsafe { nil }
}

pub struct InferenceResult {
pub:
	chunks            []string
	completion_tokens int
	accepted_draft    int
	proposed_draft    int
	gs_hits           int
	gs_lookups        int
	gdn_discards      int
	finish_reason     string = 'stop'
}

pub type InferenceHook = fn (prompt_tokens []u32, params cognition.SamplerParams, loop_dec cognition.LoopDecision) InferenceResult

// Server-side (HTTP-layer) counters. The `hook_*` fields are the LEDGER FOR THE
// INJECTION SEAM ONLY: `ServerOptions.infer_fn` produces an InferenceResult
// without ever touching the scheduler, so those draft / greedy-speculative / GDN
// events exist nowhere else. On the real scheduler paths the same events are
// counted once, engine-wide, by `Scheduler.acc_a/acc_w/rewinds` and
// `draft.MmapStore.gs_stats()`, and are NOT added here — previously they were
// accumulated per request from InferenceResult and then ADDED to the scheduler
// figures in handle_metrics, double-counting every event (and the owner-loop
// path populated only one of the two ledgers). handle_metrics therefore sums two
// disjoint populations: scheduler-global + injection-seam.
pub struct ServerMetrics {
pub mut:
	mu                      sync.Mutex
	requests_total          u64
	active_jobs             int
	prompt_tokens_total     u64
	completion_tokens_total u64
	hook_accepted_draft     u64
	hook_proposed_draft     u64
	hook_gs_hits            u64
	hook_gs_lookups         u64
	hook_gdn_discards       u64
	ttft_ms_sum             f64
	ttft_samples            u64
	decode_ms_sum           f64
	disk_tier_bytes         u64
}

pub struct ApiServer {
pub mut:
	cfg_store &config.ConfigStore
	pt        &kv.PageTable
	opts      ServerOptions
}

struct JobForwardState {
pub mut:
	kv_synced_len int
	params        cognition.SamplerParams
	rng_step      u64 = 1
}

@[heap]
struct LiveForwardState {
pub mut:
	jobs map[int]JobForwardState
	// R-3 §7.2 seam: once the owner loop is armed, forward_fn executes on
	// the owner thread (outside h.mu) while request threads register and
	// retire per-job rows, so the map needs its own lock. Lock order is
	// always h.mu -> fwd_state.mu; nothing takes them in reverse.
	mu sync.Mutex
}

pub struct Handler {
pub mut:
	cfg_store &config.ConfigStore
	pt        &kv.PageTable
	sched     &scheduler.Scheduler
	store     &draft.MmapStore
	disk      &storage.DiskTier
	tok       ?tokenizer.BpeTokenizer
	opts      ServerOptions
	metrics   &ServerMetrics
	fwd_state &LiveForwardState = &LiveForwardState{}
	next_job  int = 1
	req_seq   u64 = 1
	mu        sync.Mutex
	// R-3 §7.2 handler seam — the single scheduler-owner thread, constructed
	// only when ESV_SCHED_OWNER arms it (unset/0 = toggle-off spine default,
	// where the handler thread keeps driving step_batch in-process and this
	// stays nil). Non-nil means: this thread never mutates `sched` (I1); it
	// submits through the inbox and consumes frames off the job's
	// out-channel, one frame per step boundary (I6).
	owner      &scheduler.OwnerLoop = unsafe {
		nil
	}
	owner_mode scheduler.SchedMode = .off
}

// sched_owner_mode_from_env — R-3 §7.2 toggle reader.
// unset | '' | '0' | 'off'  -> .off   (handler-driven path, today's semantics)
// '1' | 'on' | 'serial'      -> .serial (owner thread, one forward per active row)
// 'continuous'               -> .continuous (batched mixed-row forward, §I4,
//                                             gated behind the R-0 boot gate)
// Anything else is treated as off so a typo can never silently change engine
// behaviour on a prod boot.
fn sched_owner_mode_from_env() scheduler.SchedMode {
	env := os.getenv('ESV_SCHED_OWNER')
	match env.to_lower() {
		'1', 'on', 'true', 'serial' {
			return .serial
		}
		'continuous' {
			return .continuous
		}
		else {
			return .off
		}
	}
}

fn resolve_stop_tokens_from_tok(tok_opt ?tokenizer.BpeTokenizer) []u32 {
	mut stops := [u32(151643), u32(151645)]
	if tok := tok_opt {
		for name in ['<|endoftext|>', '<|im_end|>'] {
			if id := tok.added_tokens[name] {
				if id !in stops {
					stops << id
				}
			} else if id := tok.vocab[name] {
				if id !in stops {
					stops << id
				}
			}
		}
	}
	return stops
}

pub fn new_handler(mut cfg_store config.ConfigStore, mut pt kv.PageTable, opts ServerOptions) Handler {
	cfg := cfg_store.snapshot()
	mut tok_opt := ?tokenizer.BpeTokenizer(none)
	if cfg.model_dir.len > 0 {
		tok_path := os.join_path(cfg.model_dir, 'tokenizer.json')
		if os.is_file(tok_path) {
			if loaded := tokenizer.load_bpe_tokenizer(tok_path) {
				tok_opt = loaded
			}
		}
	}
	stop_ids := resolve_stop_tokens_from_tok(tok_opt)
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut store := if cfg.gs_mmap_path.len > 0 {
		draft.open_mmap_file(cfg.gs_mmap_path, 4096) or { draft.new_mmap_store('', 4096) }
	} else {
		draft.new_mmap_store('', 4096)
	}
	store_ptr := &store
	mut sched := scheduler.new_scheduler(cfg_store, store_ptr, pt)
	if opts.model != unsafe { nil } {
		// Registry 1.3b: clamp pure-prefill batch rows to the named streams
		// band capacity the model reports (0 = unset keeps legacy behavior).
		sched.set_streams_row_cap(opts.model.streams_row_capacity())
	}
	sched_ptr := &sched
	if f := opts.forward_fn {
		sched.set_forward_fn(f)
	} else if opts.model != unsafe { nil } {
		mut mdl := opts.model
		mut pt_ref := pt
		is_dry := opts.dry_run
		// R-9: the forward path reads the LIVE config instead of the boot-time copy.
		// Capturing the store by reference (not the snapshot) keeps every knob change
		// made through ConfigStore.update_knobs -- zero restart -- visible to the next
		// forward boundary, while each invocation still runs against one coherent
		// snapshot taken at its own top (I2: knobs never tear mid-step).
		cs_ref := &cfg_store
		fwd := fn [mut mdl, mut pt_ref, mut fwd_state, cs_ref, is_dry, stop_ids] (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
			// Seeded state is registered by the submitting handler thread;
			// under the armed owner loop this read runs on the owner thread,
			// so the map access is its own critical section (not h.mu).
			fwd_state.mu.@lock()
			mut st := fwd_state.jobs[inp.job_id] or { JobForwardState{} }
			fwd_state.mu.unlock()
			// Per-boundary knob snapshot: gdn_staged / dev_extents / graph_buckets /
			// mtp_draft_tokens below all reflect the config as of THIS forward pass.
			cfg := cs_ref.snapshot()
			if st.kv_synced_len > inp.prefix.len {
				st.kv_synced_len = 0
			}
			is_first_prefill := st.kv_synced_len == 0 && inp.prefix.len > 1
			unsynced := if st.kv_synced_len < inp.prefix.len {
				inp.prefix[st.kv_synced_len..]
			} else {
				[]u32{}
			}
			mut batch_toks := []u32{cap: unsynced.len + inp.draft_tokens.len}
			batch_toks << unsynced
			batch_toks << inp.draft_tokens
			if batch_toks.len == 0 {
				if inp.prefix.len > 0 {
					batch_toks << inp.prefix[inp.prefix.len - 1]
				} else {
					batch_toks << u32(0)
				}
			}
			start_pos := st.kv_synced_len
			mut positions := []i32{cap: batch_toks.len}
			for k := 0; k < batch_toks.len; k++ {
				positions << i32(start_pos + k)
			}
			page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
			mut block_table := []i32{cap: page_ids.len}
			for pid in page_ids {
				block_table << i32(pid)
			}
			sample_n := 1 + inp.draft_tokens.len
			seed_base := if st.params.seed >= 0 { u64(st.params.seed) } else { u64(1) }
			step_seed := seed_base ^ (u64(inp.job_id) * 0x9E3779B97F4A7C15) ^ st.rng_step
			st.rng_step++
			res := mdl.forward_step(model.ForwardBatch{
				token_ids:      batch_toks
				positions:      positions
				seq_lens:       [i32(start_pos)]
				block_table:    block_table
				extra_tokens:   batch_toks.len
				sample_last_n:  sample_n
				is_prefill:     is_first_prefill || inp.is_prefill
				staged_gdn:     cfg.gdn_staged
				loop_passes:    inp.loop_passes
				temperature:    st.params.temperature
				top_k:          st.params.top_k
				top_p:          st.params.top_p
				rep_penalty:    st.params.repetition_penalty
				freq_penalty:   st.params.frequency_penalty
				pres_penalty:   st.params.presence_penalty
				rng_seed:       step_seed
				dry_run:        is_dry
				// I-1 phase-1: with EXL3_DEV_EXTENTS armed, single-stream
				// draft-verify batches (bsz==1, rows>1) become graph candidates;
				// the model-side can_graph still vets shape and buckets.
				dev_extents:    cfg.dev_extents
				use_cuda_graph: cfg.graph_buckets.len > 0 && (batch_toks.len == 1 || cfg.dev_extents) && !is_first_prefill && !inp.is_prefill
			})!
			mut accepted := 0
			mut stop_hit := false
			for k := 0; k < inp.draft_tokens.len && k < res.next_tokens.len; k++ {
				if res.next_tokens[k] >= 0 && u32(res.next_tokens[k]) == inp.draft_tokens[k] {
					accepted++
					if inp.draft_tokens[k] in stop_ids {
						stop_hit = true
						break
					}
				} else {
					break
				}
			}
			// Verify-batch logits are trusted only for the accept/reject k-prefix.
			// The emitted post-accept token is recomputed below by a canonical rows==1
			// forward so greedy output is invariant to the speculative batch shape
			// (matching the pure-greedy single-row path, as in the reference fork).
			mut next_tok := if accepted < res.next_tokens.len && res.next_tokens[accepted] >= 0 {
				u32(res.next_tokens[accepted])
			} else if res.next_tokens.len > 0 && res.next_tokens[0] >= 0 {
				u32(res.next_tokens[0])
			} else {
				u32(0)
			}
			// Canonical bonus forward: only needed when the verify pass was a
			// multi-row batch; a rows==1 verify batch already is the canonical pass.
			if !is_dry && batch_toks.len > 1 {
				seed_i := unsynced.len - 1 + accepted
				mut seed_tok := u32(0)
				mut seed_pos := 0
				mut seed_ok := false
				if seed_i >= 0 && seed_i < batch_toks.len {
					seed_tok = batch_toks[seed_i]
					seed_pos = start_pos + seed_i
					seed_ok = true
				} else if inp.prefix.len > 0 {
					seed_tok = inp.prefix[inp.prefix.len - 1]
					seed_pos = inp.prefix.len - 1
					seed_ok = true
				}
				if seed_ok {
					canon_seed := seed_base ^ (u64(inp.job_id) * 0x9E3779B97F4A7C15) ^ (st.rng_step
						+ 0xA5A5A5A5A5A5A5A5)
					st.rng_step++
					if canon := mdl.forward_step(model.ForwardBatch{
						token_ids:      [seed_tok]
						positions:      [i32(seed_pos)]
						seq_lens:       [i32(seed_pos)]
						block_table:    block_table
						extra_tokens:   1
						sample_last_n:  1
						is_prefill:     false
						staged_gdn:     cfg.gdn_staged
						loop_passes:    inp.loop_passes
						temperature:    st.params.temperature
						top_k:          st.params.top_k
						top_p:          st.params.top_p
						rep_penalty:    st.params.repetition_penalty
						freq_penalty:   st.params.frequency_penalty
						pres_penalty:   st.params.presence_penalty
						rng_seed:       canon_seed
						dry_run:        false
						// Latent-guard fix (Architect booking, PM-approved): graph launch here
						// lacked the batch_toks.len == 1 conjunct its sibling verify call (:197)
						// enforces — canonical bonus forward after a multi-row verify runs eager.
						use_cuda_graph: cfg.graph_buckets.len > 0 && batch_toks.len == 1
					}) {
						if canon.next_tokens.len > 0 && canon.next_tokens[0] >= 0 {
							next_tok = u32(canon.next_tokens[0])
						}
					}
				}
			}
			if next_tok in stop_ids {
				stop_hit = true
			}
			st.kv_synced_len = inp.prefix.len + accepted
			fwd_state.mu.@lock()
			fwd_state.jobs[inp.job_id] = st
			fwd_state.mu.unlock()
			mut mtp_toks := []u32{}
			if mdl.mtp_head.active && cfg.mtp_draft_tokens > 0 && mdl.act.hidden != unsafe { nil } {
				if mtp_res := mdl.forward_mtp_draft(mdl.act.hidden, [next_tok], cfg.mtp_draft_tokens,
					is_dry) {
					for dt in mtp_res.draft_tokens {
						if dt >= 0 {
							mtp_toks << u32(dt)
						}
					}
				}
			}
			return scheduler.ForwardVerifyOutput{
				accepted_count: accepted
				next_token:     next_tok
				mtp_tokens:     mtp_toks
				finished:       stop_hit
			}
		}
		sched.set_forward_fn(fwd)
	}
	disk_dir := if cfg.disk_tier_path.len > 0 {
		cfg.disk_tier_path
	} else {
		os.join_path(os.temp_dir(), 'es_disk_tier')
	}
	mut disk := storage.new_disk_tier(disk_dir, cfg.disk_cache_mb)
	disk_ptr := &disk
	pt.attach_disk_tier(disk_ptr)
	pt.set_sealkv_tail_pages(cfg.sealkv_tail_pages)
	pt.set_cow_snapshots(cfg.cow_snapshots)
	mut h_ret := Handler{
		cfg_store: cfg_store
		pt:        pt
		sched:     sched_ptr
		store:     store_ptr
		disk:      disk_ptr
		tok:       tok_opt
		opts:      opts
		metrics:   &ServerMetrics{}
		fwd_state: fwd_state
	}
	// R-3 §7.2 seam — the single scheduler-owner thread is constructed and
	// started ONLY when ESV_SCHED_OWNER arms it. Unset (the spine default and
	// the flip-build default until the go packet signs it off) leaves this
	// handler-driven path byte-for-byte compatible with today's behaviour: no
	// thread is spawned, no scheduler mutation moves off the request thread.
	owner_mode := sched_owner_mode_from_env()
	if owner_mode != .off {
		mut lp := scheduler.new_owner_loop(sched_ptr, owner_mode)
		lp.start()
		h_ret.owner = lp
		h_ret.owner_mode = owner_mode
		println('[engine-synthesis] R-3 scheduler owner loop armed (mode=${owner_mode.mode_str()})')
	}
	return h_ret
}

@[inline]
fn jstr(s string) string {
	return json2.encode(s)
}

fn json_resp(status http.Status, body string) http.Response {
	return http.new_response(
		status: status
		header: http.new_header(key: .content_type, value: 'application/json')
		body:   body
	)
}

fn text_resp(status http.Status, content_type string, body string) http.Response {
	return http.new_response(
		status: status
		header: http.new_header(key: .content_type, value: content_type)
		body:   body
	)
}

fn err_resp(status http.Status, msg string, code string) http.Response {
	return json_resp(status, '{"error":{"message":${jstr(msg)},"type":"invalid_request_error","code":${jstr(code)}}}')
}

// knob_err_resp — structured knob-rejection 400 (thread:6afb3cd1 rubric,
// message:7c7da2fb): violations tagged server-side in config carry param +
// a machine-readable constraint so the console attributes without prose
// parsing and esctl can branch on code+param. Untagged (legacy) messages
// keep the plain envelope; the message text is verbatim either way so the
// admin_surface substring pins stay byte-passing. One error grammar with
// D-5's sealed envelope shape.
fn knob_err_resp(err string) http.Response {
	msg, tagged, v := config.split_violation('${err}')
	if !tagged {
		return err_resp(.bad_request, msg, 'invalid_knob')
	}
	constraint := if v.constraint.len > 0 { v.constraint } else { '{}' }
	return json_resp(.bad_request, '{"error":{"message":${jstr(msg)},"type":"invalid_request_error","code":"invalid_knob","reason":${jstr(v.code)},"param":${jstr(v.param)},"constraint":${constraint}}}')
}

fn parse_query_params(raw_url string) map[string]string {
	mut out := map[string]string{}
	if !raw_url.contains('?') {
		return out
	}
	qs := raw_url.all_after('?')
	for pair in qs.split('&') {
		if pair.len == 0 {
			continue
		}
		if pair.contains('=') {
			out[pair.all_before('=')] = pair.all_after('=')
		} else {
			out[pair] = ''
		}
	}
	return out
}

fn (mut h Handler) active_api_key() string {
	cfg := h.cfg_store.snapshot()
	if cfg.api_key.len > 0 {
		return cfg.api_key
	}
	return h.opts.api_key
}

fn (mut h Handler) check_auth(req http.Request, path string) bool {
	expected := h.active_api_key()
	if expected.len == 0 || path == '/health' {
		return true
	}
	// Static console assets are shell-only (no engine data); data endpoints stay guarded.
	if req.method == .get && (path == '/admin' || path == '/admin/app.js') {
		return true
	}
	auth := req.header.get(.authorization) or { return false }
	if auth.len <= 7 || auth[..7].to_lower() != 'bearer ' {
		return false
	}
	return auth[7..].trim_space() == expected
}

fn parse_tools(req_map map[string]json2.Any) []tokenizer.ChatTool {
	mut out := []tokenizer.ChatTool{}
	tools_any := req_map['tools'] or { return out }
	for item in tools_any.as_array() {
		tm := item.as_map()
		ttype := (tm['type'] or { json2.Any('function') }).str()
		fn_map := (tm['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		name := (fn_map['name'] or { json2.Any('') }).str()
		if name.len == 0 {
			continue
		}
		desc := (fn_map['description'] or { json2.Any('') }).str()
		params_str := if p := fn_map['parameters'] { p.json_str() } else { '{}' }
		out << tokenizer.ChatTool{
			tool_type: ttype
			function:  tokenizer.ChatToolFunction{
				name:        name
				description: desc
				parameters:  params_str
			}
		}
	}
	return out
}

fn ingest_chat_image(url string) tokenizer.ChatImage {
	if url.len == 0 {
		return tokenizer.ChatImage{
			format: 'empty'
		}
	}
	if img := multimodal.decode_data_uri(url) {
		return tokenizer.ChatImage{
			format: 'png_rgb'
			width:  img.width
			height: img.height
			rgb:    img.rgb
		}
	} else {
		eprintln('[http] image_url passthrough: ${err}')
		mark := if url.starts_with('data:') {
			comma := url.index(',') or { -1 }
			if comma > 5 { url[5 .. comma] } else { 'data' }
		} else {
			'remote_url'
		}
		return tokenizer.ChatImage{
			format: mark
		}
	}
}

fn parse_messages(req_map map[string]json2.Any) []tokenizer.ChatMessage {
	msgs_any := (req_map['messages'] or { json2.Any([]json2.Any{}) }).as_array()
	mut msgs := []tokenizer.ChatMessage{cap: msgs_any.len}
	for item in msgs_any {
		mm := item.as_map()
		mut tcalls := []tokenizer.ChatToolCall{}
		if tcs := mm['tool_calls'] {
			for tc_any in tcs.as_array() {
				tcm := tc_any.as_map()
				fnm := (tcm['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
				args_val := fnm['arguments'] or { json2.Any('') }
				args_str := match args_val {
					string { args_val }
					else { args_val.json_str() }
				}
				tcalls << tokenizer.ChatToolCall{
					id:        (tcm['id'] or { json2.Any('') }).str()
					call_type: (tcm['type'] or { json2.Any('function') }).str()
					name:      (fnm['name'] or { json2.Any('') }).str()
					arguments: args_str
				}
			}
		}
		// OpenAI-style content: plain string, or a parts array with
		// {type:text} + {type:image_url} parts. Text parts are concatenated
		// (newline-separated) so the prompt text survives rendering; image
		// parts are decoded best-effort and ride along on the message.
		cval := mm['content'] or { json2.Any('') }
		mut content_str := ''
		mut images := []tokenizer.ChatImage{}
		match cval {
			string { content_str = cval }
			[]json2.Any {
				for part in cval {
					pmap := part.as_map()
					pkind := (pmap['type'] or { json2.Any('') }).str()
					match pkind {
						'text' {
							txt := (pmap['text'] or { json2.Any('') }).str()
							if content_str.len > 0 && txt.len > 0 {
								content_str += '\n'
							}
							content_str += txt
						}
						'image_url' {
							iv := pmap['image_url'] or { json2.Any(map[string]json2.Any{}) }
							url_s := match iv {
								map[string]json2.Any { (iv['url'] or { json2.Any('') }).str() }
								string { iv }
								else { '' }
							}
							images << ingest_chat_image(url_s)
						}
						else {}
					}
				}
			}
			else { content_str = cval.str() }
		}
		msgs << tokenizer.ChatMessage{
			role:              (mm['role'] or { json2.Any('user') }).str()
			content:           content_str
			reasoning_content: (mm['reasoning_content'] or { json2.Any('') }).str()
			tool_calls:        tcalls
			tool_call_id:      (mm['tool_call_id'] or { json2.Any('') }).str()
			name:              (mm['name'] or { json2.Any('') }).str()
			images:            images
		}
	}
	return msgs
}

fn parse_sampler_params(req_map map[string]json2.Any) cognition.SamplerParams {
	mut p := cognition.SamplerParams{}
	if v := req_map['temperature'] {
		p.temperature = v.f32()
	}
	if v := req_map['top_p'] {
		p.top_p = v.f32()
	}
	if v := req_map['top_k'] {
		p.top_k = v.int()
	}
	if v := req_map['min_p'] {
		p.min_p = v.f32()
	}
	if v := req_map['repetition_penalty'] {
		p.repetition_penalty = v.f32()
	}
	if v := req_map['presence_penalty'] {
		p.presence_penalty = v.f32()
	}
	if v := req_map['frequency_penalty'] {
		p.frequency_penalty = v.f32()
	}
	if v := req_map['seed'] {
		p.seed = v.i64()
	}
	if v := req_map['max_tokens'] {
		p.max_tokens = v.int()
	} else if v2 := req_map['max_completion_tokens'] {
		p.max_tokens = v2.int()
	}
	if s := req_map['stop'] {
		match s {
			string {
				if s.len > 0 {
					p.stop = [s]
				}
			}
			[]json2.Any {
				for item in s {
					st := item.str()
					if st.len > 0 {
						p.stop << st
					}
				}
			}
			else {}
		}
	}
	return cognition.normalize_sampler_params(p)
}

fn (mut h Handler) encode_prompt(prompt string) []u32 {
	if tok := h.tok {
		// R-9: the request path must never mutate the tokenizer. `word_cache` lives
		// inside the shared BpeTokenizer (every `?BpeTokenizer` copy aliases the same
		// map), and `encode` writes into it, so two request threads — or a request
		// thread and the owner loop's lane — encoding concurrently raced on an
		// unsynchronised map. `encode_readonly` runs the same BPE walk and reads the
		// cache without writing it, which makes the tokenizer immutable after
		// `new_handler` boot for every threaded path. Consequence priced in: the memo
		// stays cold in server mode, so a cold-word prompt pays the merge work it
		// would have cached. If a profile ever puts tokenisation on the critical
		// path, the fix is a boot-warmed or per-thread cache, not a lock here.
		ids := tok.encode_readonly(prompt)
		if ids.len > 0 {
			return ids
		}
	}
	// Fallback deterministic byte-ID mapping when no tokenizer.json is loaded.
	mut ids := []u32{cap: prompt.len}
	for b in prompt.bytes() {
		ids << u32(b) + 1
	}
	return ids
}

fn encode_tool_call_json(tc cognition.ParsedToolCall, idx int, call_id string) string {
	mut arg_keys := tc.args.keys()
	arg_keys.sort()
	mut args_sb := strings.new_builder(128)
	args_sb.write_string('{')
	for i, k in arg_keys {
		if i > 0 {
			args_sb.write_string(',')
		}
		v := tc.args[k] or { '' }
		args_sb.write_string('${jstr(k)}:${jstr(v)}')
	}
	args_sb.write_string('}')
	return '{"index":${idx},"id":${jstr(call_id)},"type":"function","function":{"name":${jstr(tc.name)},"arguments":${jstr(args_sb.str())}}}'
}

fn apply_stop_strings(text string, stops []string) (string, bool) {
	if stops.len == 0 || text.len == 0 {
		return text, false
	}
	mut earliest := text.len
	mut hit := false
	for st in stops {
		if st.len == 0 {
			continue
		}
		if idx := text.index(st) {
			if idx < earliest {
				earliest = idx
				hit = true
			}
		}
	}
	return if hit { text[..earliest] } else { text }, hit
}

// Adapter over Scheduler (submit_request / step_batch / cancel_request) + LoopCD + StreamParser.
fn (mut h Handler) run_scheduled_request(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision) ([]cognition.StreamDelta, int, int, int, int, string, int) {
	t_start := time.sys_mono_now()
	prompt_ids := h.encode_prompt(prompt)

	h.metrics.mu.@lock()
	h.metrics.requests_total++
	h.metrics.active_jobs++
	h.metrics.prompt_tokens_total += u64(prompt_ids.len)
	h.metrics.mu.unlock()

	defer {
		h.metrics.mu.@lock()
		if h.metrics.active_jobs > 0 {
			h.metrics.active_jobs--
		}
		h.metrics.mu.unlock()
	}

	stop_ids := resolve_stop_tokens_from_tok(h.tok)
	// R-3 §7.2 seam: armed = the owner thread owns every scheduler mutation
	// (I1), so this thread posts a submit command and consumes frames off the
	// job's out-channel; off = today's in-process submit/step_batch path.
	via_owner := h.owner != unsafe { nil }
	mut esv_step := -1 // last step boundary observed for this request (I6)
	mut owner_ch := chan scheduler.StepOutput{}
	h.mu.@lock()
	has_sched_fwd := h.sched.forward_fn != none
	mut req := scheduler.SubmitReq{
		prompt_tokens:   prompt_ids
		max_new_tokens:  params.max_tokens
		temperature:     params.temperature
		top_p:           params.top_p
		rep_penalty:     params.repetition_penalty
		stop_tokens:     stop_ids
		enable_thinking: loop_dec.enable_thinking
		loop_passes:     loop_dec.passes
	}
	mut job_id := -1
	if via_owner {
		if ack := h.owner.submit_ack(req) {
			owner_ch = ack.ch
			job_id = ack.job_id
			// Seed per-job forward state before the loop's NEXT boundary can
			// run the row; the loop's forward_fn reads it under fwd_state.mu.
			h.fwd_state.mu.@lock()
			h.fwd_state.jobs[job_id] = JobForwardState{
				kv_synced_len: 0
				params:        params
				rng_step:      1
			}
			h.fwd_state.mu.unlock()
		} else {
			job_id = -1
		}
	} else {
		job_id = h.sched.submit_request(req) or { -1 }
		if job_id >= 0 {
			h.fwd_state.jobs[job_id] = JobForwardState{
				kv_synced_len: 0
				params:        params
				rng_step:      1
			}
		}
	}
	h.mu.unlock()

	defer {
		if job_id >= 0 {
			if via_owner {
				// Out-channel close is owner-side (I3); this thread only asks
				// the loop to retire the row. Reached only after the frame
				// loop has drained the channel to close (or seen the finished
				// frame), so the inbox post can never wedge against an
				// undelivered frame send.
				h.owner.cancel(job_id)
			} else {
				h.mu.@lock()
				h.sched.cancel_request(job_id)
				h.mu.unlock()
			}
			h.fwd_state.mu.@lock()
			h.fwd_state.jobs.delete(job_id)
			h.fwd_state.mu.unlock()
		}
	}

	// Prefill steps through Scheduler.step_batch() — handler-driven path
	// only; with the owner loop armed, prefill happens on the owner thread
	// and surfaces as frames on the out-channel.
	if job_id >= 0 && !via_owner {
		for {
			h.mu.@lock()
			mut still_prefill := false
			for j in h.sched.jobs {
				if j.id == job_id && j.prompt_left > 0 {
					still_prefill = true
					break
				}
			}
			if still_prefill {
				_ = h.sched.step_batch() or { []scheduler.StepOutput{} }
			}
			h.mu.unlock()
			if !still_prefill {
				break
			}
		}
	}

	// Measurement points are set by the branch that produces tokens: the
	// owner path records TTFT at the first token-bearing frame (prefill has
	// already happened on the owner thread by then); the handler-driven path
	// keeps today's post-prefill point so its numbers stay comparable.
	mut ttft_ms := f64(time.sys_mono_now() - t_start) / 1e6
	mut t_dec_start := time.sys_mono_now()

	// Which ledger owns the speculative counters on `res`: the injection seam
	// produced them (nowhere else they can be counted), or the scheduler did
	// (already counted engine-wide, so they must NOT be added again here).
	mut res_from_hook := false
	mut res := InferenceResult{
		chunks:            []string{}
		completion_tokens: 0
		finish_reason:     'stop'
	}
	if hook := h.opts.infer_fn {
		res = hook(prompt_ids, params, loop_dec)
		res_from_hook = true
	} else if via_owner && job_id >= 0 {
		// R-3 §3/I6: truthful incremental consumption. The loop publishes one
		// frame per step boundary; every frame goes through this job's own
		// StreamDecoder (stop-clip + UTF-8 partial holdback in
		// scheduler/stream.v) and its clipped text is appended per boundary,
		// so deltas stay per-step instead of one blob at the end.
		//
		// The channel is drained to close (or to the finished frame) and is
		// never abandoned mid-stream: the owner thread can block delivering
		// the next frame, and a wedged distribution stops the whole engine.
		// Length limits are therefore enforced engine-side (SubmitReq
		// .max_new_tokens); once we are past the cap we keep draining but
		// stop forwarding content to the client.
		mut emitted_cnt := 0
		mut acc_sum := 0
		mut prop_sum := 0
		mut rew_sum := 0
		mut fin_reason := 'stop'
		mut owner_chunks := []string{}
		mut first_tok_seen := false
		mut capped := false
		tok_cp := h.tok
		detok := fn [tok_cp] (toks []u32) string {
			if tk := tok_cp {
				return tk.decode(toks)
			}
			return ''
		}
		mut dec := scheduler.new_stream_decoder(job_id, params.stop)
		for {
			frame := <-owner_ch or {
				break // loop closed the channel (finish / cancel / shutdown)
			}
			if frame.job_id != job_id {
				continue
			}
			if frame.step_index > esv_step {
				esv_step = frame.step_index
			}
			if frame.new_tokens.len > 0 && !first_tok_seen {
				first_tok_seen = true
				ttft_ms = f64(time.sys_mono_now() - t_start) / 1e6
				t_dec_start = time.sys_mono_now()
			}
			fo := dec.on_step(frame, detok)
			if fo.error_msg.len > 0 {
				eprintln('[engine-synthesis] job=${job_id} stream frame error: ${fo.error_msg}')
			}
			if fo.content.len > 0 && !capped {
				owner_chunks << fo.content
			}
			emitted_cnt += frame.new_tokens.len
			acc_sum += frame.accepted_drafts
			prop_sum += frame.proposed_drafts
			rew_sum += frame.rewound_toks
			if params.max_tokens > 0 && emitted_cnt >= params.max_tokens {
				capped = true
			}
			if fo.finished {
				if frame.error_msg.len > 0 {
					eprintln('[engine-synthesis] job=${job_id} finished=${fo.finish_reason}: ${frame.error_msg}')
				}
				if fo.finish_reason.len > 0 {
					fin_reason = fo.finish_reason
				}
				if frame.finished {
					break // loop closes + retires the row at this same boundary
				}
				// stop-string clip: client-visible end, engine still running
				// the row — keep draining so the owner thread never stalls.
			}
		}
		res = InferenceResult{
			chunks:            owner_chunks
			completion_tokens: emitted_cnt
			accepted_draft:    acc_sum
			proposed_draft:    prop_sum
			gdn_discards:      rew_sum
			finish_reason:     fin_reason
		}
	} else if has_sched_fwd && job_id >= 0 {
		mut gen_toks := []u32{}
		mut emitted_cnt := 0
		mut acc_sum := 0
		mut prop_sum := 0
		mut rew_sum := 0
		mut fin_reason := 'stop'
		mut miss_spins := 0
		for {
			h.mu.@lock()
			outs := h.sched.step_batch() or { []scheduler.StepOutput{} }
			h.mu.unlock()
			mut found := false
			mut done := false
			for o in outs {
				if o.job_id == job_id {
					found = true
					emitted_cnt += o.new_tokens.len
					for nt in o.new_tokens {
						if nt !in stop_ids {
							gen_toks << nt
						}
					}
					acc_sum += o.accepted_drafts
					prop_sum += o.proposed_drafts
					rew_sum += o.rewound_toks
					if o.finished {
						done = true
						if o.error_msg.len > 0 {
							eprintln('[engine-synthesis] job=${job_id} finished=${o.finish_reason}: ${o.error_msg}')
						}
						if o.finish_reason.len > 0 {
							fin_reason = o.finish_reason
						}
					}
					break
				}
			}
			if done || emitted_cnt >= params.max_tokens {
				break
			}
			if !found {
				// Toggle-off race this seam fixes: with the shared scheduler
				// another request thread's step_batch can carry this job's
				// frame, so a missing frame is NOT an end of stream. Keep
				// stepping (each spin advances the shared batch, so it is not
				// an idle wait) and end only when the job really disappeared.
				h.mu.@lock()
				mut alive := false
				for j in h.sched.jobs {
					if j.id == job_id {
						alive = true
						break
					}
				}
				h.mu.unlock()
				if !alive {
					break // retired elsewhere: the stream ended truthfully
				}
				miss_spins++
				if miss_spins > 1000000 {
					break // guard: job alive but emitting nothing
				}
			} else {
				miss_spins = 0
			}
		}
		decoded := if tok := h.tok { tok.decode(gen_toks) } else { '' }
		res = InferenceResult{
			chunks:            if decoded.len > 0 { [decoded] } else { []string{} }
			completion_tokens: emitted_cnt
			accepted_draft:    acc_sum
			proposed_draft:    prop_sum
			gdn_discards:      rew_sum
			finish_reason:     fin_reason
		}
	}

	// Verify LoopCD convergence gate
	router := cognition.new_loop_router(loop_dec.passes, loop_dec.passes > 1)
	mut cd := router.new_cd_state(loop_dec)
	for pass_i := 0; pass_i < loop_dec.passes; pass_i++ {
		if !cd.should_continue(pass_i, 0.01, 0.95) {
			break
		}
	}

	mut parser := cognition.StreamParser{}
	mut deltas := []cognition.StreamDelta{}
	mut stop_hit := false
	for ch in res.chunks {
		clipped, hit := apply_stop_strings(ch, params.stop)
		if clipped.len > 0 {
			deltas << parser.feed(clipped)
		}
		if hit {
			stop_hit = true
			break
		}
	}
	deltas << parser.flush()

	comp_toks := if res.completion_tokens > 0 {
		res.completion_tokens
	} else {
		mut n := 0
		for d in deltas {
			if d.content.len > 0 {
				n += h.encode_prompt(d.content).len
			}
			if d.reasoning.len > 0 {
				n += h.encode_prompt(d.reasoning).len
			}
		}
		n
	}
	dec_ms := f64(time.sys_mono_now() - t_dec_start) / 1e6
	rejected := if res.proposed_draft > res.accepted_draft {
		res.proposed_draft - res.accepted_draft
	} else {
		0
	}

	// Completion/latency series are request-level truth. The speculative series
	// are folded in ONLY for injection-seam results, where the scheduler ledger
	// is empty by construction; on the real paths they would double-count the
	// scheduler's own engine-wide totals (see ServerMetrics).
	h.metrics.mu.@lock()
	h.metrics.completion_tokens_total += u64(comp_toks)
	h.metrics.ttft_ms_sum += ttft_ms
	h.metrics.ttft_samples++
	h.metrics.decode_ms_sum += dec_ms
	if res_from_hook {
		h.metrics.hook_accepted_draft += u64(res.accepted_draft)
		h.metrics.hook_proposed_draft += u64(res.proposed_draft)
		h.metrics.hook_gs_hits += u64(res.gs_hits)
		h.metrics.hook_gs_lookups += u64(res.gs_lookups)
		h.metrics.hook_gdn_discards += u64(res.gdn_discards)
	}
	h.metrics.mu.unlock()

	mut has_tools := false
	for d in deltas {
		if _ := d.tool_call {
			has_tools = true
			break
		}
	}
	finish_reason := if has_tools {
		'tool_calls'
	} else if stop_hit {
		'stop'
	} else if comp_toks >= params.max_tokens && params.max_tokens > 0 {
		'length'
	} else {
		res.finish_reason
	}
	return deltas, prompt_ids.len, comp_toks, res.accepted_draft, rejected, finish_reason, esv_step
}

// with_step_header attaches x-esv-step-index: the last step boundary this
// response's output came from (§3/I6 truthful incremental). It is omitted
// when the owner-loop seam is off — no loop-side boundary numbering exists
// then, and a fabricated index would be untruthful.
fn with_step_header(resp http.Response, esv_step int) http.Response {
	if esv_step < 0 {
		return resp
	}
	mut r := resp
	r.header.set_custom('x-esv-step-index', esv_step.str()) or {}
	return r
}

fn (mut h Handler) next_req_id(prefix string) string {
	h.mu.@lock()
	seq := h.req_seq
	h.req_seq++
	h.mu.unlock()
	return '${prefix}-${seq}'
}

fn (mut h Handler) handle_chat_completions(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	req_map := (json2.decode[json2.Any](req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}).as_map()

	stream := (req_map['stream'] or { json2.Any(false) }).bool()
	enable_think := (req_map['enable_thinking'] or { json2.Any(true) }).bool()
	preserve_think := (req_map['preserve_thinking'] or { json2.Any(false) }).bool()
	custom_tpl := (req_map['chat_template'] or { json2.Any('') }).str()
	req_loops := (req_map['loop_passes'] or { json2.Any(0) }).int()
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		req_cd = v.bool()
	}

	msgs := parse_messages(req_map)
	tools := parse_tools(req_map)
	params := parse_sampler_params(req_map)
	prompt := tokenizer.render_chat_prompt(msgs, tools, enable_think, preserve_think, custom_tpl)

	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, req_loops, req_cd)

	deltas, prompt_toks, comp_toks, acc_pred, rej_pred, finish_reason, esv_step := h.run_scheduled_request(prompt,
		params, loop_dec)

	req_id := h.next_req_id('chatcmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()

	if stream {
		mut sb := strings.new_builder(512)
		sb.write_string('data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n')
		mut tool_idx := 0
		for d in deltas {
			if d.reasoning.len > 0 {
				sb.write_string('data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"delta":{"reasoning_content":${jstr(d.reasoning)}},"finish_reason":null}]}\n\n')
			}
			if d.content.len > 0 {
				sb.write_string('data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"delta":{"content":${jstr(d.content)}},"finish_reason":null}]}\n\n')
			}
			if tc := d.tool_call {
				call_id := 'call_${req_id}_${tool_idx}'
				tc_json := encode_tool_call_json(tc, tool_idx, call_id)
				sb.write_string('data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"delta":{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n')
				tool_idx++
			}
		}
		sb.write_string('data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"delta":{},"finish_reason":${jstr(finish_reason)}}]}\n\n')
		total_toks := prompt_toks + comp_toks
		sb.write_string('data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[],"usage":{"prompt_tokens":${prompt_toks},"completion_tokens":${comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${acc_pred},"rejected_prediction_tokens":${rej_pred},"loop_passes":${loop_dec.passes}}}\n\n')
		sb.write_string('data: [DONE]\n\n')
		return with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), esv_step)
	}

	mut content_sb := strings.new_builder(256)
	mut reason_sb := strings.new_builder(256)
	mut tc_json_list := []string{}
	for d in deltas {
		if d.content.len > 0 {
			content_sb.write_string(d.content)
		}
		if d.reasoning.len > 0 {
			reason_sb.write_string(d.reasoning)
		}
		if tc := d.tool_call {
			idx := tc_json_list.len
			tc_json_list << encode_tool_call_json(tc, idx, 'call_${req_id}_${idx}')
		}
	}
	mut msg_sb := strings.new_builder(256)
	msg_sb.write_string('{"role":"assistant","content":${jstr(content_sb.str())}')
	if reason_sb.len > 0 {
		msg_sb.write_string(',"reasoning_content":${jstr(reason_sb.str())}')
	}
	if tc_json_list.len > 0 {
		msg_sb.write_string(',"tool_calls":[${tc_json_list.join(',')}]')
	}
	msg_sb.write_string('}')
	total_toks := prompt_toks + comp_toks
	body := '{"id":${jstr(req_id)},"object":"chat.completion","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"message":${msg_sb.str()},"finish_reason":${jstr(finish_reason)}}],"usage":{"prompt_tokens":${prompt_toks},"completion_tokens":${comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${acc_pred},"rejected_prediction_tokens":${rej_pred},"loop_passes":${loop_dec.passes}}}'
	return with_step_header(json_resp(.ok, body), esv_step)
}

fn (mut h Handler) handle_completions(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	req_map := (json2.decode[json2.Any](req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}).as_map()

	stream := (req_map['stream'] or { json2.Any(false) }).bool()
	req_loops := (req_map['loop_passes'] or { json2.Any(0) }).int()
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		req_cd = v.bool()
	}
	mut prompt := ''
	if p_any := req_map['prompt'] {
		match p_any {
			string {
				prompt = p_any
			}
			[]json2.Any {
				if p_any.len > 0 {
					prompt = p_any[0].str()
				}
			}
			else {
				prompt = p_any.str()
			}
		}
	}
	params := parse_sampler_params(req_map)
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(false, req_loops, req_cd)

	deltas, prompt_toks, comp_toks, acc_pred, rej_pred, finish_reason, esv_step := h.run_scheduled_request(prompt,
		params, loop_dec)

	req_id := h.next_req_id('cmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	total_toks := prompt_toks + comp_toks

	if stream {
		mut sb := strings.new_builder(512)
		for d in deltas {
			chunk_txt := d.reasoning + d.content
			if chunk_txt.len > 0 {
				sb.write_string('data: {"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"text":${jstr(chunk_txt)},"finish_reason":null}]}\n\n')
			}
		}
		sb.write_string('data: {"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"text":"","finish_reason":${jstr(finish_reason)}}],"usage":{"prompt_tokens":${prompt_toks},"completion_tokens":${comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${acc_pred},"rejected_prediction_tokens":${rej_pred}}}\n\n')
		sb.write_string('data: [DONE]\n\n')
		return with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), esv_step)
	}

	mut txt_sb := strings.new_builder(256)
	for d in deltas {
		txt_sb.write_string(d.reasoning)
		txt_sb.write_string(d.content)
	}
	body := '{"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"text":${jstr(txt_sb.str())},"finish_reason":${jstr(finish_reason)}}],"usage":{"prompt_tokens":${prompt_toks},"completion_tokens":${comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${acc_pred},"rejected_prediction_tokens":${rej_pred}}}'
	return with_step_header(json_resp(.ok, body), esv_step)
}

// ===== R-4 /v1/responses — thin adapter over the shared request core =====
// Contract: LA adjudication thread:d6a06556 (2026-12-09). Semantic parity with
// /v1/chat/completions is by construction: same ChatML render, same scheduler
// core (run_scheduled_request), same usage counters. Deferred surface features
// return a typed 400 (code unsupported_feature) at the seam — never silent
// semantic drift. Items/parts are an open typed union; tonight exactly one
// message item with one output_text part is emitted.

fn responses_err(status http.Status, msg string, etype string, param string, code string) http.Response {
	mut pb := 'null'
	if param.len > 0 {
		pb = jstr(param)
	}
	return json_resp(status, '{"error":{"message":${jstr(msg)},"type":${jstr(etype)},"param":${pb},"code":${jstr(code)}}}')
}

fn responses_err_from(err_str string, fallback_param string) http.Response {
	parts := err_str.split('|')
	if parts.len == 3 {
		return responses_err(.bad_request, parts[2], 'invalid_request_error', parts[0], parts[1])
	}
	return responses_err(.bad_request, err_str, 'invalid_request_error', fallback_param, 'invalid_input')
}

// unsupported_from_raw probes the UNDECODED body for deferred surface
// features (mandated ordering, review round 1): when json2.decode failed,
// a body that still names a deferred feature must surface that feature as
// the typed 400 instead of generic invalid_json. Presence-only heuristic —
// value-sensitive checks run after a successful decode. Returns the
// `param|code|message` sentinel or ''.
fn unsupported_from_raw(raw string) string {
	if raw.contains('"previous_response_id"') {
		return 'previous_response_id|unsupported_feature|`previous_response_id` chaining is not supported yet (lands with R-5 server-side state).'
	}
	if raw.contains('"background"') {
		return 'background|unsupported_feature|`background` mode is not supported yet.'
	}
	if raw.contains('"store"') {
		return 'store|unsupported_feature|`store`: only `false` is supported (server-side storage lands with R-5).'
	}
	if raw.contains('"tools"') {
		return 'tools|unsupported_feature|`tools` (function calling) is not supported on this surface yet.'
	}
	if raw.contains('"json_schema"') {
		return 'text.format.type|unsupported_feature|`text.format.type` json_schema is not supported yet (json_schema ships with D-5 constrained decoding).'
	}
	return ''
}

fn (mut h Handler) next_hex_id(prefix string) string {
	h.mu.@lock()
	h.req_seq++
	seq := h.req_seq
	h.mu.unlock()
	mut v := seq * u64(0x9E3779B97F4A7C15) ^ u64(time.now().unix_nano())
	hexd := "0123456789abcdef"
	mut out := '${prefix}_'
	for i := 0; i < 24; i++ {
		v ^= v << 13
		v ^= v >> 7
		v ^= v << 17
		ix := int(v & 15)
		out += hexd[ix..ix + 1]
	}
	return out
}

// parse_responses_input maps `input` (string | typed items with string or
// input_text-parts content) onto the same ChatMessage vector the chat path
// renders. Propagated errors are shaped `param|code|message`.
fn parse_responses_input(m map[string]json2.Any) ![]tokenizer.ChatMessage {
	mut msgs := []tokenizer.ChatMessage{}
	roles_ok := ['system', 'developer', 'user', 'assistant']
	inp := m['input'] or {
		return error('input|missing_required_parameter|Missing required parameter: `input`.')
	}
	match inp {
		string {
			if inp.len == 0 {
				return error('input|invalid_input|`input` must be a non-empty string or a non-empty array of message items.')
			}
			msgs << tokenizer.ChatMessage{ role: 'user', content: inp }
		}
		[]json2.Any {
			if inp.len == 0 {
				return error('input|invalid_input|`input` must be a non-empty string or a non-empty array of message items.')
			}
			for item in inp {
				im := match item {
					map[string]json2.Any { item }
					else {
						return error('input|invalid_input|Every `input` item must be an object with `role` and `content`.')
					}
				}
				role_any := im['role'] or {
					return error('input|invalid_input|Every `input` item must carry a string `role`.')
				}
				role := match role_any {
					string { role_any }
					else {
						return error('input|invalid_input|`role` must be a string.')
					}
				}
				if !roles_ok.contains(role) {
					return error('input|invalid_input|Unsupported role `${role}` in `input` item (allowed: system|developer|user|assistant).')
				}
				cont_any := im['content'] or {
					return error('input|invalid_input|Every `input` item must carry `content`.')
				}
				mut text := ''
				match cont_any {
					string { text = cont_any }
					[]json2.Any {
						for part in cont_any {
							pm := match part {
								map[string]json2.Any { part }
								else {
									return error('input|invalid_input|`content` parts must be objects of shape {type:"input_text",text}.')
								}
							}
							ptype_any := pm['type'] or {
								json2.Any('')
							}
							ptype := match ptype_any {
								string { ptype_any }
								else {
									''
								}
							}
							if ptype != 'input_text' {
								return error('input|unsupported_feature|Only `input_text` content parts are supported (got `${ptype}`).')
							}
							ptext_any := pm['text'] or {
								json2.Any('')
							}
							ptext := match ptext_any {
								string { ptext_any }
								else {
									return error('input|invalid_input|`text` inside an input_text part must be a string.')
								}
							}
							text += ptext
						}
					}
					else {
						return error('input|invalid_input|`content` must be a string or an array of {type:"input_text",text} parts.')
					}
				}
				msgs << tokenizer.ChatMessage{ role: role, content: text }
			}
		}
		else {
			return error('input|invalid_input|`input` must be a string or an array of message items.')
		}
	}
	if msgs.len == 0 {
		return error('input|invalid_input|`input` produced no messages.')
	}
	return msgs
}

fn resp_usage_json(prompt_toks int, comp_toks int) string {
	return '{"input_tokens":${prompt_toks},"output_tokens":${comp_toks},"total_tokens":${prompt_toks + comp_toks}}'
}

fn resp_item_json(msg_id string, status string, text string) string {
	return '{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":${jstr(status)},"content":[{"type":"output_text","text":${jstr(text)},"annotations":[]}]}'
}

fn resp_object_json(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, item_json string, usage_json string) string {
	mut sb := strings.new_builder(512)
	sb.write_string('{"id":${jstr(id)},"object":"response","created":${created},"model":${jstr(srv_model)},"status":${jstr(status)}')
	if inc_reason.len > 0 {
		sb.write_string(',"incomplete_details":{"reason":${jstr(inc_reason)}}')
	}
	if err_msg.len > 0 {
		sb.write_string(',"error":{"type":"error","message":${jstr(err_msg)}}')
	}
	sb.write_string(',"output":[${item_json}],"usage":${usage_json}}')
	return sb.str()
}

fn sse_named_event(mut sb strings.Builder, event string, data string) {
	sb.write_string('event: ${event}\ndata: ${data}\n\n')
}

fn (mut h Handler) handle_responses(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	mut m := (json2.decode[json2.Any](req.data) or {
		// Review round 1 mandate: a malformed body that still names a deferred
		// surface feature surfaces that feature as the typed error instead of
		// generic invalid_json. Presence-only probe (values unavailable here).
		enc := unsupported_from_raw(req.data)
		if enc.len > 0 {
			return responses_err_from(enc, '')
		}
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}).as_map()

	// Unknown extra fields: ignore + log (client compatibility per the ruling).
	known_fields := ['model', 'input', 'instructions', 'stream', 'temperature', 'top_p', 'max_output_tokens', 'stop', 'store', 'previous_response_id', 'tools', 'background', 'text', 'enable_thinking', 'preserve_thinking', 'chat_template', 'seed', 'top_k', 'min_p', 'repetition_penalty', 'presence_penalty', 'frequency_penalty']
	mut unk := []string{}
	for k, v in m {
		_ = v
		if !known_fields.contains(k) {
			unk << k
		}
	}
	if unk.len > 0 {
		eprintln('[responses] ignoring unknown field(s): ${unk.join(",")}')
	}
	// Chat-specific aliases are not part of this surface: retire them so the
	// shared sampler parser cannot silently consume them (canonical knob is
	// max_output_tokens; canonical message carrier is input).
	m.delete('max_tokens')
	m.delete('max_completion_tokens')
	m.delete('messages')

	// model: optional; when present must be a string and name the served model.
	mut model_name := cfg.served_name
	if mo := m['model'] {
		match mo {
			string {
				if mo != cfg.served_name {
					return responses_err(.not_found, 'Model `${mo}` not found', 'invalid_request_error', 'model', 'model_not_found')
				}
				model_name = mo
			}
			else {
				return responses_err(.bad_request, '`model` must be a string.', 'invalid_request_error', 'model', 'invalid_input')
			}
		}
	}

	// instructions: optional system prompt carried into the same ChatML render.
	mut sys_instructions := ''
	if ins := m['instructions'] {
		match ins {
			string { sys_instructions = ins }
			else {
				return responses_err(.bad_request, '`instructions` must be a string.', 'invalid_request_error', 'instructions', 'invalid_input')
			}
		}
	}

	mut stream := false
	if st := m['stream'] {
		match st {
			bool { stream = st }
			else {
				return responses_err(.bad_request, '`stream` must be a boolean.', 'invalid_request_error', 'stream', 'invalid_input')
			}
		}
	}

	// Deferred features — honest typed 400 at the seam.
	if 'previous_response_id' in m {
		return responses_err(.bad_request, '`previous_response_id` chaining is not supported yet (lands with R-5 server-side state).', 'invalid_request_error', 'previous_response_id', 'unsupported_feature')
	}
	if bg := m['background'] {
		match bg {
			bool {
				if bg {
					return responses_err(.bad_request, '`background` mode is not supported yet.', 'invalid_request_error', 'background', 'unsupported_feature')
				}
			}
			else {
				return responses_err(.bad_request, '`background` must be a boolean.', 'invalid_request_error', 'background', 'invalid_input')
			}
		}
	}
	if sto := m['store'] {
		match sto {
			bool {
				if sto {
					return responses_err(.bad_request, '`store`: only `false` is supported (server-side storage lands with R-5).', 'invalid_request_error', 'store', 'unsupported_feature')
				}
			}
			else {
				return responses_err(.bad_request, '`store` must be a boolean.', 'invalid_request_error', 'store', 'invalid_input')
			}
		}
	}
	if ta := m['tools'] {
		match ta {
			[]json2.Any {
				if ta.len > 0 {
					return responses_err(.bad_request, '`tools` (function calling) is not supported on this surface yet.', 'invalid_request_error', 'tools', 'unsupported_feature')
				}
			}
			else {
				return responses_err(.bad_request, '`tools` must be an array.', 'invalid_request_error', 'tools', 'invalid_input')
			}
		}
	}
	if tx := m['text'] {
		tm := match tx {
			map[string]json2.Any { tx }
			else {
				return responses_err(.bad_request, '`text` must be an object.', 'invalid_request_error', 'text', 'invalid_input')
			}
		}
		fv := tm['format'] or { json2.Any(map[string]json2.Any{}) }
		fm := match fv {
			map[string]json2.Any { fv }
			else {
				return responses_err(.bad_request, '`text.format` must be an object.', 'invalid_request_error', 'text.format', 'invalid_input')
			}
		}
		ftype_any := fm['type'] or {
			json2.Any('auto')
		}
		ftype := match ftype_any {
			string { ftype_any }
			else {
				'auto'
			}
		}
		if ftype != 'auto' && ftype != 'text' {
			return responses_err(.bad_request, '`text.format.type` `${ftype}` is not supported yet (json_schema ships with D-5 constrained decoding).', 'invalid_request_error', 'text.format.type', 'unsupported_feature')
		}
	}

	// Knob type/range validation before the shared sampler parser.
	if tp := m['temperature'] {
		mut tv := 0.0
		match tp {
			int { tv = f64(tp) }
			f64 { tv = tp }
			else {
				return responses_err(.bad_request, '`temperature` must be a number.', 'invalid_request_error', 'temperature', 'invalid_input')
			}
		}
		if tv < 0 || tv > 2 {
			return responses_err(.bad_request, '`temperature` must be between 0 and 2.', 'invalid_request_error', 'temperature', 'out_of_range')
		}
	}
	if pp := m['top_p'] {
		mut pv := 0.0
		match pp {
			int { pv = f64(pp) }
			f64 { pv = pp }
			else {
				return responses_err(.bad_request, '`top_p` must be a number.', 'invalid_request_error', 'top_p', 'invalid_input')
			}
		}
		if pv <= 0 || pv > 1 {
			return responses_err(.bad_request, '`top_p` must be between 0 (exclusive) and 1.', 'invalid_request_error', 'top_p', 'out_of_range')
		}
	}
	if sp := m['stop'] {
		match sp {
			string {}
			[]json2.Any {
				for it in sp {
					match it {
						string {}
						else {
							return responses_err(.bad_request, '`stop` must be a string or an array of strings.', 'invalid_request_error', 'stop', 'invalid_input')
						}
					}
				}
			}
			else {
				return responses_err(.bad_request, '`stop` must be a string or an array of strings.', 'invalid_request_error', 'stop', 'invalid_input')
			}
		}
	}

	mut msgs := parse_responses_input(m) or {
		return responses_err_from('${err}', 'input')
	}
	if sys_instructions.len > 0 {
		msgs.insert(0, tokenizer.ChatMessage{ role: 'system', content: sys_instructions })
	}

	mut params := parse_sampler_params(m)
	if mt_opt := m['max_output_tokens'] {
		// json2 decodes every JSON number as the f64 variant; `match .. { int }` never
		// binds a decoded number, so the old int-only arm rejected every valid cap
		// (launch-review Package 3 / AC2). Validate the f64 variant; reject non-numeric
		// and non-integral values with the same taxonomy.
		if !(mt_opt is f64) {
			return responses_err(.bad_request, '`max_output_tokens` must be an integer.', 'invalid_request_error', 'max_output_tokens', 'invalid_input')
		}
		nf := mt_opt.f64()
		if nf - f64(int(nf)) != 0.0 {
			return responses_err(.bad_request, '`max_output_tokens` must be an integer.', 'invalid_request_error', 'max_output_tokens', 'invalid_input')
		}
		mut n := int(nf)
		if n <= 0 {
			return responses_err(.bad_request, '`max_output_tokens` must be a positive integer.', 'invalid_request_error', 'max_output_tokens', 'out_of_range')
		}
		params.max_tokens = n
		params = cognition.normalize_sampler_params(params)
	}

	// Same core as chat: same render, same loop-router defaults, same runner.
	// Same core as chat: identical render incl. the extended-knob passthrough
	// (keys mirror /v1/chat/completions exactly), identical loop-router path.
	enable_think := (m['enable_thinking'] or { json2.Any(true) }).bool()
	preserve_think := (m['preserve_thinking'] or { json2.Any(false) }).bool()
	custom_tpl := (m['chat_template'] or { json2.Any('') }).str()
	prompt := tokenizer.render_chat_prompt(msgs, []tokenizer.ChatTool{}, enable_think, preserve_think, custom_tpl)
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, 0, ?bool(none))
	deltas, prompt_toks, comp_toks, _acc_pred, _rej_pred, finish_reason, esv_step := h.run_scheduled_request(prompt, params, loop_dec)

	mut text_sb := strings.new_builder(256)
	for d in deltas {
		if d.content.len > 0 {
			text_sb.write_string(d.content)
		}
	}
	text := text_sb.str()

	resp_id := h.next_hex_id('resp')
	msg_id := h.next_hex_id('msg')
	created := time.now().unix()
	usage_json := resp_usage_json(prompt_toks, comp_toks)

	mut status := 'completed'
	mut inc_reason := ''
	mut err_msg := ''
	if finish_reason == 'length' {
		status = 'incomplete'
		inc_reason = 'max_output_tokens'
	} else if finish_reason == 'error' || finish_reason == 'fault' {
		status = 'failed'
		err_msg = 'generation failed upstream'
	}

	if !stream {
		if status == 'failed' {
			return with_step_header(json_resp(.ok, resp_object_json(resp_id, created, model_name, status, '', err_msg, '', usage_json)), esv_step)
		}
		item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
		item_json := resp_item_json(msg_id, item_status, text)
		return with_step_header(json_resp(.ok, resp_object_json(resp_id, created, model_name, status, inc_reason, '', item_json, usage_json)), esv_step)
	}

	// SSE: named-event ladder per contract §I6. Frame cadence mirrors the chat
	// path at this revision (deltas from the scheduler core, flushed per step).
	mut sb := strings.new_builder(4096)
	mut sn := 0
	sse_named_event(mut sb, 'response.created', '{"type":"response.created","sequence_number":${sn},"response":{"id":${jstr(resp_id)},"object":"response","created":${created},"model":${jstr(model_name)},"status":"in_progress","output":[]}}')
	sn++
	sse_named_event(mut sb, 'response.output_item.added', '{"type":"response.output_item.added","sequence_number":${sn},"item_id":${jstr(msg_id)},"output_index":0,"item":{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}}')
	sn++
	sse_named_event(mut sb, 'response.content_part.added', '{"type":"response.content_part.added","sequence_number":${sn},"item_id":${jstr(msg_id)},"output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}')
	sn++
	for d in deltas {
		if d.content.len > 0 {
			sse_named_event(mut sb, 'response.output_text.delta', '{"type":"response.output_text.delta","sequence_number":${sn},"item_id":${jstr(msg_id)},"output_index":0,"content_index":0,"delta":${jstr(d.content)}}')
	sn++
		}
	}
	if status == 'failed' {
		sse_named_event(mut sb, 'response.failed', '{"type":"response.failed","sequence_number":${sn},"error":{"type":"error","message":${jstr(err_msg)},"code":"server_error"},"response":${resp_object_json(resp_id, created, model_name, status, "", err_msg, "", usage_json)}}')
	sn++
		sb.write_string('data: [DONE]\n\n')
		return with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), esv_step)
	}
	item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
	sse_named_event(mut sb, 'response.output_text.done', '{"type":"response.output_text.done","sequence_number":${sn},"item_id":${jstr(msg_id)},"output_index":0,"content_index":0,"text":${jstr(text)}}')
	sn++
	sse_named_event(mut sb, 'response.content_part.done', '{"type":"response.content_part.done","sequence_number":${sn},"item_id":${jstr(msg_id)},"output_index":0,"content_index":0,"part":{"type":"output_text","text":${jstr(text)},"annotations":[]}}')
	sn++
	sse_named_event(mut sb, 'response.output_item.done', '{"type":"response.output_item.done","sequence_number":${sn},"item_id":${jstr(msg_id)},"output_index":0,"item":${resp_item_json(msg_id, item_status, text)}}')
	sn++
	item_json := resp_item_json(msg_id, item_status, text)
	sse_named_event(mut sb, 'response.completed', '{"type":"response.completed","sequence_number":${sn},"response":${resp_object_json(resp_id, created, model_name, status, inc_reason, "", item_json, usage_json)}}')
	sn++
	sb.write_string('data: [DONE]\n\n')
	return with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), esv_step)
}

fn (mut h Handler) handle_snapshots(req http.Request, query map[string]string) http.Response {
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	if req.method == .post {
		mut page_ids := []int{}
		mut num_toks := 0
		mut gdn_slot := -1
		if req.data.trim_space().len > 0 {
			m := (json2.decode[json2.Any](req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}).as_map()
			if pids := m['page_ids'] {
				for p in pids.as_array() {
					pid := p.int()
					if pid < 0 || pid >= h.pt.pages.len {
						return err_resp(.bad_request, 'Invalid page_id ${pid}', 'invalid_page_id')
					}
					page_ids << pid
				}
			}
			num_toks = (m['num_toks'] or { json2.Any(0) }).int()
			gdn_slot = (m['gdn_slot'] or { json2.Any(-1) }).int()
		}
		snap_id := h.pt.create_snapshot(page_ids, num_toks, gdn_slot)
		return json_resp(.ok, '{"snapshot_id":${snap_id},"num_toks":${num_toks},"page_count":${page_ids.len},"active_snapshots":${h.pt.snapshots.len}}')
	}
	if req.method == .delete {
		mut sid := 0
		if sid_q := query['snapshot_id'] {
			sid = sid_q.int()
		} else if req.data.trim_space().len > 0 {
			m := (json2.decode[json2.Any](req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}).as_map()
			sid = (m['snapshot_id'] or { json2.Any(0) }).int()
		}
		if sid !in h.pt.snapshots {
			return err_resp(.not_found, 'Snapshot ${sid} not found', 'snapshot_not_found')
		}
		h.pt.release_snapshot(sid)
		return json_resp(.ok, '{"released":${sid},"active_snapshots":${h.pt.snapshots.len}}')
	}
	if req.method != .get {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	mut items := []string{}
	mut keys := h.pt.snapshots.keys()
	keys.sort()
	for sid in keys {
		snap := h.pt.snapshots[sid] or { continue }
		mut pids_s := []string{cap: snap.page_ids.len}
		for pid in snap.page_ids {
			pids_s << pid.str()
		}
		items << '{"id":${snap.id},"num_toks":${snap.num_toks},"gdn_slot":${snap.gdn_slot},"page_ids":[${pids_s.join(',')}]}'
	}
	return json_resp(.ok, '{"active_snapshots":${h.pt.snapshots.len},"snapshots":[${items.join(',')}]}')
}

fn (mut h Handler) handle_metrics(req http.Request, query map[string]string) http.Response {
	cfg := h.cfg_store.snapshot()
	h.mu.@lock()
	mut used_pages := 0
	for p in h.pt.pages {
		if p.state != .free_page {
			used_pages++
		}
	}
	mut disk_bytes := h.disk.used_bytes
	if disk_bytes == 0 {
		disk_bytes = h.disk.cur_seg_off
	}
	sched_m := h.sched.metrics()
	// I-5 rider: scheduler-global totals appended below (same snapshot lock, no new locks).
	rider_txt := h.sched.export_prometheus()
	h.mu.unlock()

	h.metrics.mu.@lock()
	req_tot := h.metrics.requests_total
	comp_toks := h.metrics.completion_tokens_total
	dec_ms := h.metrics.decode_ms_sum
	ttft_ms := if h.metrics.ttft_samples > 0 {
		h.metrics.ttft_ms_sum / f64(h.metrics.ttft_samples)
	} else {
		0.0
	}
	hook_acc := h.metrics.hook_accepted_draft
	hook_prop := h.metrics.hook_proposed_draft
	hook_gs_h := h.metrics.hook_gs_hits
	hook_gs_l := h.metrics.hook_gs_lookups
	hook_gdn := h.metrics.hook_gdn_discards
	h.metrics.mu.unlock()

	// Two DISJOINT populations are summed, never two views of one event: the
	// scheduler's engine-wide ledger (`sched_m`, snapshotted under h.mu above)
	// plus the injection-seam ledger (results produced by ServerOptions.infer_fn,
	// which the scheduler never observed). On any real path the seam ledger is
	// zero, so these legacy gauges now equal the appended rider series by
	// construction — es_draft_accepted_total / es_draft_proposed_total /
	// es_gs_lookup_hits_total / es_gs_misses_total / es_rewinds_total — instead
	// of sitting exactly one duplicate above them.
	acc_tot := hook_acc + sched_m.acc_a
	prop_tot := hook_prop + sched_m.acc_w
	acc_rate := if prop_tot > 0 {
		f64(acc_tot) / f64(prop_tot)
	} else {
		0.0
	}
	gs_h_tot := hook_gs_h + sched_m.gs_hits
	gs_l_tot := hook_gs_l + sched_m.gs_hits + sched_m.gs_misses
	gs_rate := if gs_l_tot > 0 {
		f64(gs_h_tot) / f64(gs_l_tot)
	} else {
		0.0
	}
	gdn_discards := hook_gdn + sched_m.rewinds
	// Active-jobs gauge = the scheduler's own live job set, which is the truth
	// under the owner loop (requests may be queued ahead of admission).
	// h.metrics.active_jobs stays exactly what /health has always reported:
	// in-flight HTTP requests.
	active_j := sched_m.active_jobs

	tok_per_sec := if dec_ms > 0.0 { f64(comp_toks) / (dec_ms / 1000.0) } else { 0.0 }
	accept_hdr := req.header.get(.accept) or { '' }
	want_json := (query['format'] or { '' }) == 'json' || accept_hdr.contains('application/json')
	if want_json {
		return json_resp(.ok, '{"epoch":${cfg.epoch},"requests_total":${req_tot},"tok_per_sec":${tok_per_sec:.3f},"ttft_ms":${ttft_ms:.3f},"draft_acc_rate":${acc_rate:.4f},"gs_hit_rate":${gs_rate:.4f},"active_jobs":${active_j},"xpool_pages":${used_pages},"disk_tier_bytes":${disk_bytes},"gdn_staged_discards":${gdn_discards}}')
	}
	mut sb := strings.new_builder(512)
	sb.write_string('# HELP es_tok_per_sec Decode throughput in tokens per second\n')
	sb.write_string('# TYPE es_tok_per_sec gauge\n')
	sb.write_string('es_tok_per_sec ${tok_per_sec:.3f}\n')
	sb.write_string('# HELP es_ttft_ms Mean time to first token in milliseconds\n')
	sb.write_string('# TYPE es_ttft_ms gauge\n')
	sb.write_string('es_ttft_ms ${ttft_ms:.3f}\n')
	sb.write_string('# HELP es_draft_acc_rate Speculative draft acceptance rate\n')
	sb.write_string('# TYPE es_draft_acc_rate gauge\n')
	sb.write_string('es_draft_acc_rate ${acc_rate:.4f}\n')
	sb.write_string('# HELP es_gs_hit_rate DEPRECATED legacy n-gram aggregate — superseded by es_gs_lookup_hit_rate / es_gs_lookup_hits_total / es_gs_chain_tokens_total (rider truth set); never for new claims.\n')
	sb.write_string('# TYPE es_gs_hit_rate gauge\n')
	sb.write_string('es_gs_hit_rate ${gs_rate:.4f}\n')
	sb.write_string('# HELP es_active_jobs Currently active scheduler jobs\n')
	sb.write_string('# TYPE es_active_jobs gauge\n')
	sb.write_string('es_active_jobs ${active_j}\n')
	sb.write_string('# HELP es_xpool_pages Allocated XPool KV pages\n')
	sb.write_string('# TYPE es_xpool_pages gauge\n')
	sb.write_string('es_xpool_pages ${used_pages}\n')
	sb.write_string('# HELP es_disk_tier_bytes Bytes written to NVMe DiskTier\n')
	sb.write_string('# TYPE es_disk_tier_bytes counter\n')
	sb.write_string('es_disk_tier_bytes ${disk_bytes}\n')
	sb.write_string('# HELP es_gdn_staged_discards Speculative GDN stage discards\n')
	sb.write_string('# TYPE es_gdn_staged_discards counter\n')
	sb.write_string('es_gdn_staged_discards ${gdn_discards}\n')
	sb.write_string('# HELP es_config_epoch Live RuntimeConfig epoch\n')
	sb.write_string('# TYPE es_config_epoch counter\n')
	sb.write_string('es_config_epoch ${cfg.epoch}\n')
	sb.write_string('# BEGIN scheduler-global totals (export_prometheus)\n')
	sb.write_string(rider_txt)
	sb.write_string('# END scheduler-global totals\n')
	return text_resp(.ok, 'text/plain; version=0.0.4; charset=utf-8', sb.str())
}

pub fn (mut h Handler) handle(req http.Request) http.Response {
	path := req.url.all_before('?')
	query := parse_query_params(req.url)
	if !h.check_auth(req, path) {
		return err_resp(.unauthorized, 'Unauthorized', 'unauthorized')
	}
	match path {
		'/health' {
			cfg := h.cfg_store.snapshot()
			h.metrics.mu.@lock()
			active := h.metrics.active_jobs
			h.metrics.mu.unlock()
			return json_resp(.ok, '{"status":"ok","served_name":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_jobs":${active},"sched_owner":"${h.owner_mode.mode_str()}"}')
		}
		'/v1/model' {
			cfg := h.cfg_store.snapshot()
			return json_resp(.ok, '{"id":${jstr(cfg.served_name)},"object":"model","owned_by":"engine-synthesis","parameters":{"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"cache_mode":${jstr(h.opts.cache_mode)},"page_size":${cfg.page_size},"chunk_size":${cfg.chunk_size},"draft_tokens":${cfg.draft_tokens},"hybrid_tokens":${cfg.hybrid_tokens},"loop_passes":${cfg.loop_passes},"sealkv_enabled":${cfg.sealkv_enabled},"xpool_reclaim":${cfg.xpool_reclaim},"cow_snapshots":${cfg.cow_snapshots},"gdn_staged":${cfg.gdn_staged}}}')
		}
		'/v1/models' {
			cfg := h.cfg_store.snapshot()
			created := time.now().unix()
			return json_resp(.ok, '{"object":"list","data":[{"id":${jstr(cfg.served_name)},"object":"model","created":${created},"owned_by":"engine-synthesis","max_model_len":${cfg.max_seq_len},"parameters":{"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"cache_mode":${jstr(h.opts.cache_mode)},"loop_passes":${cfg.loop_passes},"draft_tokens":${cfg.draft_tokens},"hybrid_tokens":${cfg.hybrid_tokens}}}]}')
		}
		'/v1/chat/completions' {
			return h.handle_chat_completions(req)
		}
		'/v1/completions' {
			return h.handle_completions(req)
		}
		'/v1/responses' {
			return h.handle_responses(req)
		}
		'/v1/snapshots' {
			return h.handle_snapshots(req, query)
		}
		'/admin/knobs' {
			if req.method == .post {
				m := (json2.decode[json2.Any](req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}).as_map()
				mut updates := map[string]string{}
				for k, v in m {
					updates[k] = v.str()
				}
				ep := h.cfg_store.update_knobs(updates) or {
					return knob_err_resp('${err}')
				}
				return json_resp(.ok, '{"ok":true,"epoch":${ep}}')
			}
			cfg := h.cfg_store.snapshot()
			mut gb_csv := ''
			for b in cfg.graph_buckets {
				if gb_csv.len > 0 {
					gb_csv += ','
				}
				gb_csv += b.str()
			}
			return json_resp(.ok, '{"epoch":${cfg.epoch},"port":${cfg.port},"served_name":${jstr(cfg.served_name)},"max_batch_size":${cfg.max_batch_size},"contexts":${cfg.contexts},"max_seq_len":${cfg.max_seq_len},"chunk_size":${cfg.chunk_size},"shared_chunk_size":${cfg.shared_chunk_size},"draft_tokens":${cfg.draft_tokens},"hybrid_tokens":${cfg.hybrid_tokens},"gs_mmap_enabled":${cfg.gs_mmap_enabled},"gs_mtp_ride":${cfg.gs_mtp_ride},"gs_union":${cfg.gs_union},"min_gs_draft_len":${cfg.min_gs_draft_len},"replay_max_tokens":${cfg.replay_max_tokens},"replay_gate_rounds":${cfg.replay_gate_rounds},"replay_relax_veto":${cfg.replay_relax_veto},"replay_skip_mtp":${cfg.replay_skip_mtp},"replay_batch_cap":${cfg.replay_batch_cap},"dev_extents":${cfg.dev_extents},"graph_buckets_empty":${cfg.graph_buckets.len == 0},"replay_ramp_cap":${cfg.replay_ramp_cap},"moe_conf_topk":${cfg.moe_conf_topk},"moe_conf_thresh":${cfg.moe_conf_thresh:.3f},"nvfp4_online":${cfg.nvfp4_online},"loop_passes":${cfg.loop_passes},"sealkv_enabled":${cfg.sealkv_enabled},"sealkv_tail_pages":${cfg.sealkv_tail_pages},"xpool_reclaim":${cfg.xpool_reclaim},"cow_snapshots":${cfg.cow_snapshots},"gdn_staged":${cfg.gdn_staged},"mtp_draft_tokens":${cfg.mtp_draft_tokens},"dual_stream_dma":${cfg.dual_stream_dma},"ple_markov_pref":${cfg.ple_markov_pref},"nvfp4_fast_q":${cfg.nvfp4_fast_q},"nvfp4_fast_dq":${cfg.nvfp4_fast_dq},"graph_buckets":${jstr(gb_csv)},"disk_tier_limit_gb":${cfg.disk_tier_limit_gb},"disk_cache_mb":${cfg.disk_cache_mb},"descriptors":${config.knob_descriptors_json()}}')
		}
		'/admin/loop_count' {
			if req.method == .post {
				m := (json2.decode[json2.Any](req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}).as_map()
				n := (m['loop_count'] or { m['loop_passes'] or { json2.Any(1) } }).str()
				ep := h.cfg_store.set_knob('loop_passes', n) or {
					return knob_err_resp('${err}')
				}
				return json_resp(.ok, '{"ok":true,"loop_passes":${n.int()},"epoch":${ep}}')
			}
			return json_resp(.ok, '{"loop_passes":${h.cfg_store.snapshot().loop_passes}}')
		}
		'/metrics' {
			return h.handle_metrics(req, query)
		}
		'/admin' {
			if req.method == .get {
				return text_resp(.ok, 'text/html; charset=utf-8', admin_html())
			}
			return err_resp(.bad_request, 'method not allowed on /admin', 'method_not_allowed')
		}
		'/admin/app.js' {
			if req.method == .get {
				return text_resp(.ok, 'application/javascript; charset=utf-8', admin_js())
			}
			return err_resp(.bad_request, 'method not allowed on /admin/app.js', 'method_not_allowed')
		}
		else {
			if path.all_after('/v1/responses/') != path && path.starts_with('/v1/responses/') {
				id := path.all_after('/v1/responses/')
				if req.method == .get || req.method == .delete {
					return responses_err(.not_found, 'Response `${id}` not found (server-side response storage lands with R-5).', 'invalid_request_error', '', 'resource_not_found')
				}
				return responses_err(.method_not_allowed, 'Only GET and DELETE are defined for /v1/responses/{{id}}.', 'invalid_request_error', '', 'method_not_allowed')
			}
			return err_resp(.not_found, 'Unknown endpoint ${path}', 'not_found')
		}
	}
}

pub fn start_server_with_opts(mut cfg_store config.ConfigStore, mut pt kv.PageTable, opts ServerOptions) ! {
	cfg := cfg_store.snapshot()
	mut handler := new_handler(mut cfg_store, mut pt, opts)
	bind_addr := '${opts.host}:${cfg.port}'
	mut srv := http.Server{
		addr:    bind_addr
		handler: &handler
	}
	println('[engine-synthesis] HTTP server listening on ${bind_addr} (served=${cfg.served_name}, cache_mode=${opts.cache_mode}, auth=${opts.api_key.len > 0})')
	srv.listen_and_serve()
}

pub fn start_server(mut cfg_store config.ConfigStore, mut pt kv.PageTable) ! {
	start_server_with_opts(mut cfg_store, mut pt, ServerOptions{})!
}
