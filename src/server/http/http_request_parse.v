module http

import json2
import net.http as nhttp
import scheduler
import contracts
import server.infra
import server.protocols.anthropic
import server.security
import server.wire
import sync.stdatomic
import sys
import time

const image_detail_low_max_pixels = 512 * 512

pub type MediaAttachment = infra.MediaAttachment

pub fn build_image_tokens_and_spans(enc &contracts.EncodedImageTokens, v_start u32, v_end u32, merge int, is_pixtral bool, img_break u32, base_pos int) ([]u32, []contracts.ImageEmbedSpan) {
	mut out_ids := []u32{}
	mut spans := []contracts.ImageEmbedSpan{}
	if v_start != 0 {
		out_ids << v_start
	}
	mh := if merge > 1 && enc.grid_h >= merge && (enc.grid_h / merge) * (enc.grid_w / merge) * enc.grid_t == enc.num_tokens {
		enc.grid_h / merge
	} else {
		enc.grid_h
	}
	mw := if merge > 1 && enc.grid_w >= merge && (enc.grid_h / merge) * (enc.grid_w / merge) * enc.grid_t == enc.num_tokens {
		enc.grid_w / merge
	} else {
		enc.grid_w
	}
	all_syn := scheduler.image_synthetic_token_ids(enc.img_hash, enc.num_tokens)
	if is_pixtral && img_break > 0 && mh > 1 && mw > 0 && mh * mw == enc.num_tokens && enc.hidden_size > 0 && enc.embeds_f16.len >= enc.num_tokens * enc.hidden_size {
		row_elems := mw * enc.hidden_size
		for r := 0; r < mh; r++ {
			span_start := base_pos + out_ids.len
			tok_lo := r * mw
			tok_hi := tok_lo + mw
			out_ids << all_syn[tok_lo..tok_hi]
			emb_lo := r * row_elems
			emb_hi := emb_lo + row_elems
			spans << contracts.ImageEmbedSpan{
				start_pos:  span_start
				num_tokens: mw
				grid_t:     enc.grid_t
				grid_h:     1
				grid_w:     mw
				embeds_f16: enc.embeds_f16[emb_lo..emb_hi].clone()
				img_hash:   enc.img_hash
			}
			if r + 1 < mh {
				out_ids << img_break
			}
		}
	} else {
		span_start := base_pos + out_ids.len
		out_ids << all_syn
		spans << contracts.ImageEmbedSpan{
			start_pos:  span_start
			num_tokens: enc.num_tokens
			grid_t:     enc.grid_t
			grid_h:     mh
			grid_w:     mw
			embeds_f16: enc.embeds_f16
			img_hash:   enc.img_hash
		}
	}
	out_ids << v_end
	return out_ids, spans
}

pub fn (mut h Handler) prepare_multimodal_tokens(prompt string, media []infra.MediaAttachment) !([]u32, []contracts.ImageEmbedSpan) {
	if media.len == 0 {
		return h.encode_prompt(prompt), []contracts.ImageEmbedSpan{}
	}
	if h.opts.model == unsafe { nil } || !h.opts.model.has_vision_encoder() {
		return error('Vision input provided, but this model has no active vision encoder')
	}
	v_start, _v_img, v_end := h.opts.model.vision_token_ids()
	merge := h.opts.model.vision_spatial_merge_size()
	is_pixtral, img_break := h.opts.model.vision_pixtral_break_config()
	mut out_ids := []u32{}
	mut spans := []contracts.ImageEmbedSpan{}
	mut cursor := 0
	for idx, att in media {
		if att.url.len == 0 && att.frame_urls.len == 0 {
			return error('Empty ${att.kind} URL at attachment index ${idx}')
		}
		marker := '<|esv_media_${idx}|>'
		if pos := prompt.index_after(marker, cursor) {
			if pos > cursor {
				out_ids << h.encode_prompt(prompt[cursor..pos])
			}
			cursor = pos + marker.len
		}
		if att.kind == 'video' {
			v_urls := if att.frame_urls.len > 0 { att.frame_urls } else { [att.url] }
			v_fps := if att.fps > 0.0 { att.fps } else { f32(2.0) }
			venc := h.opts.model.encode_video_frames_gpu(v_urls, v_fps)!
			if h.admin_st.kernel_watchdog != unsafe { nil } {
				h.admin_st.kernel_watchdog.record_vision_call()
			}
			for f_idx, frame in venc.frames {
				if f_idx < venc.timestamp_tags.len && venc.timestamp_tags[f_idx].len > 0 {
					out_ids << h.encode_prompt(venc.timestamp_tags[f_idx])
				}
				frame_ids, frame_spans := build_image_tokens_and_spans(&frame, v_start, v_end, merge, is_pixtral, img_break, out_ids.len)
				out_ids << frame_ids
				spans << frame_spans
			}
		} else {
			// The encoder fetches/decodes the URL once and registers the resulting
			// embedding + SHA-256 cache entry itself (insert_embeds_with_sha256). Raw-cache
			// insertion is intentionally not required here: it duplicated the base64
			// fetch/decode and made auxiliary cache capacity a fatal request error.
			mut low_cap := 0
			if att.detail == 'low' && h.opts.model.vision_enc != unsafe { nil } {
				prev_max_px := h.opts.model.vision_enc.vcfg.max_pixels
				cand_cap := if h.opts.model.vision_enc.vcfg.min_pixels > image_detail_low_max_pixels {
					h.opts.model.vision_enc.vcfg.min_pixels
				} else {
					image_detail_low_max_pixels
				}
				if prev_max_px == 0 || prev_max_px > cand_cap {
					low_cap = cand_cap
				}
			}
			enc := if low_cap > 0 {
				h.opts.model.encode_image_url_with_max_pixels(att.url, low_cap)!
			} else {
				h.opts.model.encode_image_url(att.url)!
			}
			if h.admin_st.kernel_watchdog != unsafe { nil } {
				h.admin_st.kernel_watchdog.record_vision_call()
			}
			img_ids, img_spans := build_image_tokens_and_spans(&enc, v_start, v_end, merge, is_pixtral, img_break, out_ids.len)
			out_ids << img_ids
			spans << img_spans
		}
	}
	if cursor < prompt.len {
		out_ids << h.encode_prompt(prompt[cursor..])
	}
	cfg := h.cfg_store.snapshot()
	if spans.len > 0 && cfg.max_seq_len > 0 && out_ids.len > cfg.max_seq_len {
		return anthropic.apply_leave_out_image_eviction_with_start(out_ids, spans, 0, cfg.max_seq_len, v_start != 0)
	}
	return out_ids, spans
}

pub fn extract_grammar_spec(req_map map[string]json2.Any) !string {
	if g := req_map['grammar'] {
		s := g.str().trim_space()
		if s.len > 0 {
			return s
		}
	}
	if gg := req_map['guided_grammar'] {
		s := gg.str().trim_space()
		if s.len > 0 {
			return s
		}
	}
	if gc := req_map['guided_choice'] {
		arr := gc.as_array()
		if arr.len > 0 {
			mut alts := []string{cap: arr.len}
			for item in arr {
				alts << wire.jstr(item.str())
			}
			return 'root ::= ${alts.join(' | ')}'
		}
	}
	if gr := req_map['guided_regex'] {
		s := gr.str().trim_space()
		if s.len > 0 {
			return scheduler.regex_to_gbnf(s)!
		}
	}
	if so := req_map['structured_outputs'] {
		sm := so.as_map()
		if sg := sm['grammar'] {
			s := sg.str().trim_space()
			if s.len > 0 {
				return s
			}
		}
		if sc := sm['choice'] {
			arr := sc.as_array()
			if arr.len > 0 {
				mut alts := []string{cap: arr.len}
				for item in arr {
					alts << wire.jstr(item.str())
				}
				return 'root ::= ${alts.join(' | ')}'
			}
		}
		if sr := sm['regex'] {
			s := sr.str().trim_space()
			if s.len > 0 {
				return scheduler.regex_to_gbnf(s)!
			}
		}
	}
	return ''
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

pub fn parse_logit_bias(req_map map[string]json2.Any) map[int]f32 {
	return infra.parse_logit_bias(req_map)
}

fn parse_logit_bias_with_text_for_vocab(vocab_strs []string, req_map map[string]json2.Any) map[int]f32 {
	mut out := parse_logit_bias(req_map)
	if vocab_strs.len == 0 {
		return out
	}
	if lb := req_map['logit_bias'] {
		mut text_bias := map[string]f32{}
		for k, v in lb.as_map() {
			ks := k.trim_space()
			if ks.len == 0 {
				continue
			}
			mut all_digits := true
			for ch in ks.bytes() {
				if ch < `0` || ch > `9` {
					all_digits = false
					break
				}
			}
			if !all_digits {
				text_bias[ks] = v.f32()
			}
		}
		if text_bias.len > 0 {
			for rb in scheduler.resolve_text_logit_bias(text_bias, vocab_strs, f32(100.0)) {
				out[rb.token_id] = rb.bias
			}
		}
	}
	return out
}

pub fn (h &Handler) parse_logit_bias_with_text(req_map map[string]json2.Any) map[int]f32 {
	return parse_logit_bias_with_text_for_vocab(h.vocab_strs, req_map)
}

fn parse_weight_edits_from_req(req_map map[string]json2.Any) []contracts.EphemeralUnitEdit {
	if we := req_map['weight_edits'] {
		return scheduler.parse_ephemeral_edits_any(we)
	}
	return []contracts.EphemeralUnitEdit{}
}

fn build_template_controller(tools_json string, response_format_json string, enable_thinking bool) ?scheduler.DynamicTemplateController {
	if tools_json.len == 0 && response_format_json.len == 0 {
		return none
	}
	mut ctrl := scheduler.new_dynamic_template_controller(map[string]contracts.ResponseTemplate{})
	mut added := 0
	if tools_json.len > 0 {
		added += ctrl.register_from_json(tools_json)
	}
	mut auto_schema_name := ''
	if response_format_json.len > 0 {
		rf_templates := scheduler.parse_tools_to_templates(response_format_json)
		for k, v in rf_templates {
			ctrl.register(v)
			added++
			if auto_schema_name.len == 0 && response_format_json.contains('"json_schema"') {
				auto_schema_name = k
			}
		}
	}
	if added == 0 {
		return none
	}
	ctrl.set_thinking_enabled(enable_thinking)
	if auto_schema_name.len > 0 {
		ctrl.set_auto_activate(auto_schema_name)
		if !enable_thinking {
			ctrl.activate(auto_schema_name)
		}
	}
	return ctrl
}

fn (mut h Handler) advance_template_fast_forward(mut tpl_ctrl scheduler.DynamicTemplateController, delta string) (string, []u32) {
	if delta.len == 0 {
		return '', []u32{}
	}
	if tpl_ctrl.active {
		tpl_ctrl.advance_after_model_token(delta)
	} else {
		_ = tpl_ctrl.on_text_emitted(delta)
	}
	if tpl_ctrl.active {
		ff := tpl_ctrl.next_fast_forward_chunk()
		if ff.len > 0 {
			ff_toks := h.encode_prompt(ff)
			return ff, ff_toks
		}
	}
	return '', []u32{}
}

pub fn parse_decode_mode_opt(req_map map[string]json2.Any) !string {
	return infra.parse_decode_mode_opt(req_map)
}

pub fn parse_request_budget_extras_with_draft_confidence(req_map map[string]json2.Any, logit_bias map[int]f32, want_logprobs bool, top_logprobs int, draft_confidence string) !infra.RequestForwardExtras {
	decode_mode := parse_decode_mode_opt(req_map)!
	mut min_toks := 0
	if mv := req_map['min_tokens'] {
		if !(mv is json2.Null) {
			min_toks = infra.parse_strict_int_any(mv) or {
				return error('min_tokens must be an integer')
			}
		}
	}
	if min_toks < 0 {
		min_toks = 0
	}
	mut n_branches := 1
	if nv := req_map['n'] {
		if !(nv is json2.Null) {
			n_branches = infra.parse_strict_int_any(nv) or {
				return error('n must be an integer')
			}
		}
	}
	if n_branches < 1 {
		n_branches = 1
	}
	mut best_of := 1
	if bv := req_map['best_of'] {
		if !(bv is json2.Null) {
			best_of = infra.parse_strict_int_any(bv) or {
				return error('best_of must be an integer')
			}
		}
	}
	if best_of < 1 {
		best_of = 1
	}
	mut effort := infra.parse_reasoning_effort_opt(req_map)
	mut think_budget := 0
	if tb_any := req_map['thinking_budget_tokens'] {
		if !(tb_any is json2.Null) {
			think_budget = infra.parse_strict_int_any(tb_any) or {
				return error('thinking_budget_tokens must be an integer')
			}
			if think_budget < 0 {
				return error('thinking_budget_tokens must be non-negative')
			}
		}
	}
	if think_budget == 0 {
		parsed_tb := scheduler.parse_thinking_budget_request(json2.Any(req_map).json_str(), 0, 0)
		if parsed_tb.budget_tokens > 0 {
			think_budget = parsed_tb.budget_tokens
		}
		if effort.len == 0 && parsed_tb.effort.len > 0 {
			effort = parsed_tb.effort
		}
		if !contracts.verify_rejected_optimizations_off(parsed_tb.answer_temperature,
			draft_confidence) {
			eprintln('[server] warn=rejected_optimization_enabled answer_temp=${parsed_tb.answer_temperature}')
		}
	}
	if th_any := req_map['thinking'] {
		if !(th_any is json2.Null) {
			thm := th_any.as_map()
			if bt := thm['budget_tokens'] {
				if !(bt is json2.Null) {
					think_budget = infra.parse_strict_int_any(bt) or {
						return error('thinking.budget_tokens must be an integer')
					}
					if think_budget < 0 {
						return error('thinking.budget_tokens must be non-negative')
					}
				}
			}
		}
	}
	grammar_src := extract_grammar_spec(req_map)!
	prompt_lp_n := parse_prompt_logprobs_opt(req_map)
	ret_prog := parse_return_progress_opt(req_map, '')
	ret_tim := parse_timings_opt(req_map)
	has_l_omega, l_omega, has_l_ref, l_ref := parse_loopcd_overrides(req_map)!
	return infra.RequestForwardExtras{
		logit_bias:             logit_bias
		want_logprobs:          want_logprobs
		top_logprobs:           top_logprobs
		prompt_logprobs_n:      prompt_lp_n
		min_tokens:             min_toks
		n_branches:             n_branches
		best_of:                best_of
		decode_mode:            decode_mode
		thinking_budget_tokens: think_budget
		reasoning_effort:       effort
		grammar_src:            grammar_src
		has_loopcd_omega:       has_l_omega
		loopcd_omega:           l_omega
		weight_edits:           parse_weight_edits_from_req(req_map)
		has_loopcd_ref:         has_l_ref
		loopcd_ref:             l_ref
		return_progress:        ret_prog
		return_timings:         ret_tim
	}
}

pub fn (mut h Handler) compute_budget_for_request(prompt_toks int, params &contracts.SamplerParams, enable_thinking bool, extras &infra.RequestForwardExtras) scheduler.RequestContextBudget {
	cfg := h.cfg_store.snapshot()
	return scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:          prompt_toks
		max_tokens:             params.max_tokens
		min_tokens:             extras.min_tokens
		n:                      extras.n_branches
		best_of:                extras.best_of
		enable_thinking:        enable_thinking
		thinking_budget_tokens: extras.thinking_budget_tokens
		reasoning_effort:       extras.reasoning_effort
		is_decision_only:       extras.is_decision_only
		is_extraction:          extras.is_extraction
		extraction_fields:      extras.extraction_fields
		draft_tokens:           cfg.draft_tokens
		page_size:              cfg.page_size
		model_max_seq_len:      cfg.max_seq_len
	})
}

pub fn (mut h Handler) next_req_id(prefix string) string {
	seq := stdatomic.add_i64(&h.req_seq, 1)
	return '${prefix}-${seq}'
}

// guest_header_requested reports an explicit x-es-guest client header on a live request.
fn guest_header_requested(req nhttp.Request) bool {
	raw := wire.header_get_custom_any(req.header, ['x-es-guest', 'X-Es-Guest']).trim_space().to_lower()
	return raw == '1' || raw == 'true' || raw == 'yes'
}

// authenticated_session_stash_key derives the pinned-system-prompt stash key from a
// verified request credential (signed session cookie, master API key, or recognized
// scoped API key) and never from arbitrary client-supplied session/run headers. An
// unauthenticated caller receives no stash key and therefore cannot grow or replace
// another session's pinned KV pages.
fn (mut h Handler) authenticated_session_stash_key(req nhttp.Request) string {
	validate_localhost_origin_csrf(req, true) or {
		eprintln('[server] warn=session_stash_csrf_rejected')
		return ''
	}
	cookie := extract_session_cookie(req)
	if cookie.len > 0 && h.security_st.cookie_signer.verify_session(cookie, time.now().unix()) {
		return 'session:${security.sha256_hex_str(cookie)}'
	}
	presented := extract_presented_api_key(req)
	if presented.len == 0 {
		return ''
	}
	expected := h.active_api_key()
	if expected.len > 0 && security.constant_time_eq(presented, expected) {
		return 'apikey:${security.sha256_hex_str(presented)}'
	}
	if h.security_st.scoped_auth.is_configured() {
		recognized, _ := h.security_st.scoped_auth.authorize_status(presented, .inference)
		if recognized {
			return 'scoped:${security.sha256_hex_str(presented)}'
		}
	}
	return ''
}

// guest_mode_decision evaluates the live guest-mode trigger against active resident
// sessions in the scheduler (longest resident context) and the request's prompt size.
fn (mut h Handler) guest_mode_decision(req nhttp.Request, prompt_tokens int, is_utility_route bool) bool {
	cfg := h.cfg_store.snapshot()
	mut resident := 0
	if h.owner != unsafe { nil } && h.sched != unsafe { nil } {
		mut sched_ref := h.sched
		mut out_ref := &resident
		h.owner.run_barrier(fn [sched_ref, mut out_ref] () {
			mut max_len := 0
			for j in sched_ref.jobs {
				if !j.finished && !j.cancelled && !j.faulted && j.seq_len > max_len {
					max_len = j.seq_len
				}
			}
			unsafe {
				*out_ref = max_len
			}
		})
	} else if h.sched != unsafe { nil } {
		h.mu.@lock()
		for j in h.sched.jobs {
			if !j.finished && !j.cancelled && !j.faulted && j.seq_len > resident {
				resident = j.seq_len
			}
		}
		h.mu.unlock()
	}
	return scheduler.should_run_as_guest(contracts.GuestModeTriggerInput{
		prompt_tokens:             prompt_tokens
		active_resident_tokens:    resident
		max_context_tokens:        cfg.max_seq_len
		is_utility_route:          is_utility_route
		has_explicit_guest_header: guest_header_requested(req)
	})
}

// apply_request_guest_and_sys_policy stamps guest-mode and pinned-system-prompt policy
// onto live request extras before dispatch.
fn (mut h Handler) apply_request_guest_and_sys_policy(mut extras infra.RequestForwardExtras, req nhttp.Request, prompt_tokens int, sys_tokens int, is_utility_route bool) {
	if h.guest_mode_decision(req, prompt_tokens, is_utility_route) {
		extras.guest_request = true
	}
	key := h.authenticated_session_stash_key(req)
	if key.len > 0 && sys_tokens > 0 {
		extras.sys_stash_key = 'sys:${key}'
		extras.sys_prompt_tokens = sys_tokens
	}
}

// pin_multimodal_request_rows pins live VisionEncoderCache rows for the request so
// chunked prefill cannot evict an image entry before its visual tokens are consumed.
fn (mut h Handler) pin_multimodal_request_rows(image_spans []contracts.ImageEmbedSpan, req_id u64) bool {
	if req_id == 0 || image_spans.len == 0 {
		return image_spans.len == 0
	}
	if h.opts.model == unsafe { nil } || h.opts.model.vision_enc == unsafe { nil } {
		eprintln('[engine-synthesis] multimodal pin failed: model/vision cache unavailable (req=${req_id})')
		return false
	}
	mut per_image := map[u64]int{}
	for sp in image_spans {
		if sp.img_hash == 0 || sp.num_tokens <= 0 {
			continue
		}
		per_image[sp.img_hash] = (per_image[sp.img_hash] or { 0 }) + sp.num_tokens
	}
	if per_image.len == 0 {
		return true
	}
	mut venc := h.opts.model.vision_enc
	mut ec := &venc.encoder_cache
	for hash, rows in per_image {
		if !ec.pin_rows_for_image(hash, req_id, rows) {
			eprintln('[engine-synthesis] multimodal pin failed: image ${hash:x} not resident in VisionEncoderCache (req=${req_id})')
			ec.release_request(req_id)
			return false
		}
		if !ec.is_image_pinned(hash) {
			eprintln('[engine-synthesis] multimodal pin failed: image ${hash:x} pin not reflected (req=${req_id})')
			ec.release_request(req_id)
			return false
		}
	}
	return true
}

// consume_multimodal_rows_progress releases visual rows as chunked prefill advances.
fn (mut h Handler) consume_multimodal_rows_progress(image_spans []contracts.ImageEmbedSpan, req_id u64, processed int, mut consumed map[int]int) bool {
	if req_id == 0 || image_spans.len == 0 {
		return true
	}
	if h.opts.model == unsafe { nil } || h.opts.model.vision_enc == unsafe { nil } {
		eprintln('[engine-synthesis] multimodal consume failed: model/vision cache unavailable (req=${req_id})')
		return false
	}
	mut venc := h.opts.model.vision_enc
	mut ec := &venc.encoder_cache
	for i, sp in image_spans {
		if sp.img_hash == 0 || sp.num_tokens <= 0 {
			continue
		}
		span_end := sp.start_pos + sp.num_tokens
		target := if processed >= span_end {
			sp.num_tokens
		} else if processed > sp.start_pos {
			processed - sp.start_pos
		} else {
			0
		}
		prev := consumed[i] or { 0 }
		if target > prev {
			rem := ec.consume_rows_for_image(sp.img_hash, req_id, target - prev) or {
				eprintln('[engine-synthesis] multimodal consume failed req=${req_id} image=${sp.img_hash:x}: ${err.msg()}')
				return false
			}
			consumed[i] = target
			mut expected_rem := 0
			for j, other in image_spans {
				if other.img_hash == sp.img_hash {
					expected_rem += other.num_tokens - (consumed[j] or { 0 })
				}
			}
			if rem != expected_rem {
				eprintln('[engine-synthesis] multimodal consume mismatch req=${req_id} image=${sp.img_hash:x}: remaining=${rem} expected=${expected_rem}')
				return false
			}
		}
	}
	return true
}

// release_multimodal_request_rows drops every remaining pin held by a finished request.
fn (mut h Handler) release_multimodal_request_rows(req_id u64) {
	if h.opts.model == unsafe { nil } || h.opts.model.vision_enc == unsafe { nil } {
		return
	}
	mut venc := h.opts.model.vision_enc
	mut ec := &venc.encoder_cache
	ec.release_request(req_id)
}

// register_pinned_sys_pages stores the live prompt's leading system-prompt KV pages in
// the PageTable sys stash keyed by the caller's session stash key.
fn (mut h Handler) register_pinned_sys_pages(job_id int, prompt_ids []u32, extras &infra.RequestForwardExtras) {
	if job_id < 0 || extras.sys_stash_key.len == 0 || extras.sys_prompt_tokens <= 0
		|| h.pt == unsafe { nil } {
		return
	}
	mut pt_ref := h.pt
	mut sched_ref := h.sched
	key := extras.sys_stash_key
	sys_toks := extras.sys_prompt_tokens
	h.run_serialized(fn [mut pt_ref, mut sched_ref, job_id, key, sys_toks, prompt_ids] () {
		pids := pt_ref.seq_pages[job_id] or { return }
		if pids.len == 0 {
			return
		}
		ps := if pt_ref.page_size > 0 { pt_ref.page_size } else { 256 }
		mut n_pages := (sys_toks + ps - 1) / ps
		if n_pages < 1 {
			n_pages = 1
		}
		if n_pages > pids.len {
			n_pages = pids.len
		}
		mut tok_n := n_pages * ps
		if tok_n > prompt_ids.len {
			tok_n = prompt_ids.len
		}
		if n_pages == 1 && tok_n > sys_toks {
			tok_n = sys_toks
		}
		if tok_n < 1 {
			return
		}
		mut gdn_slot := -1
		for j in sched_ref.jobs {
			if j.id == job_id {
				gdn_slot = j.gdn_slot
				break
			}
		}
		_ = pt_ref.stash_pinned_sys(key, pids[..n_pages], prompt_ids[..tok_n], gdn_slot) or {
			key_scope := if colon := key.index(':') { key[..colon] } else { 'unknown' }
			eprintln('[engine-synthesis] warning: pinned sys stash failed for scope=${key_scope} key_len=${key.len}: ${err.msg()}')
			contracts.PinnedSysEntry{}
		}
	})
}

// ============================================================================
// Bounded Streaming HTTP Header Reader + Localhost Origin-Header CSRF Block
// ============================================================================

pub const http_max_header_line_bytes = wire.http_max_header_line_bytes
pub const http_max_header_block_bytes = wire.http_max_header_block_bytes
pub const http_max_header_count = wire.http_max_header_count

fn is_loopback_origin_host(host string) bool {
	return is_loopback_host(host)
}

// validate_localhost_origin_csrf blocks cross-origin browser CSRF requests
// targeting loopback-bound endpoints by inspecting Origin and Sec-Fetch-Site.
pub fn validate_localhost_origin_csrf(req nhttp.Request, bound_is_loopback bool) ! {
	if !bound_is_loopback {
		return
	}
	origin_raw := wire.header_get_custom_any(req.header, ['origin', 'Origin']).trim_space()
	if origin_raw.len > 0 {
		ol := origin_raw.to_lower()
		if ol == 'null' {
			return error('csrf_origin_blocked: null Origin header rejected on localhost endpoint')
		}
		scheme_end := origin_raw.index('://') or {
			return error('csrf_origin_blocked: malformed Origin header on localhost endpoint')
		}
		scheme := origin_raw[..scheme_end].to_lower()
		if scheme != 'http' && scheme != 'https' {
			return error('csrf_origin_blocked: unsupported Origin scheme on localhost endpoint')
		}
		rest := origin_raw[scheme_end + 3..]
		mut host_end := rest.len
		for i, ch in rest.bytes() {
			if ch == `/` || ch == `?` || ch == `#` {
				host_end = i
				break
			}
		}
		authority := rest[..host_end]
		if authority.contains('@') {
			return error('csrf_origin_blocked: userinfo rejected in Origin header')
		}
		mut host := ''
		if authority.starts_with('[') {
			close_idx := authority.index(']') or {
				return error('csrf_origin_blocked: malformed IPv6 Origin host')
			}
			host = authority[1..close_idx]
			after := authority[close_idx + 1..]
			if after.len > 0 {
				if !after.starts_with(':') {
					return error('csrf_origin_blocked: invalid IPv6 Origin authority suffix')
				}
				sys.parse_strict_port(after[1..]) or {
					return error('csrf_origin_blocked: invalid IPv6 Origin port')
				}
			}
		} else if colon_idx := authority.last_index(':') {
			host = authority[..colon_idx]
			sys.parse_strict_port(authority[colon_idx + 1..]) or {
				return error('csrf_origin_blocked: invalid Origin port')
			}
		} else {
			host = authority
		}
		if !is_loopback_origin_host(host) {
			return error('csrf_origin_blocked: non-loopback Origin rejected on localhost endpoint')
		}
	}
	sfs := wire.header_get_custom_any(req.header, ['sec-fetch-site', 'Sec-Fetch-Site']).trim_space().to_lower()
	if sfs == 'cross-site' && req.method in [.post, .put, .delete, .patch] {
		return error('csrf_origin_blocked: cross-site Sec-Fetch-Site rejected on localhost mutating endpoint')
	}
}
