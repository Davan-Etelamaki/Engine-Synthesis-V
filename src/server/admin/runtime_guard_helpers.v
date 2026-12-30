// Pure runtime guard, grammar/GBNF stepping, MRoPE/multimodal token span,
// candidate-logit validation/extraction, radix-prefix key, template-controller,
// and prompt/step logprob helpers shared between server/admin and server/http.
module admin

import contracts
import json2
import math
import scheduler
import server.infra
import tokenizer

pub fn to_server_top_logprobs(src []contracts.ModelTopLogprob) []infra.TopLogprobEntry {
	if src.len == 0 {
		return []infra.TopLogprobEntry{}
	}
	mut out := []infra.TopLogprobEntry{cap: src.len}
	for e in src {
		out << infra.TopLogprobEntry{
			token_id: e.token_id
			logprob:  e.logprob
		}
	}
	return out
}

// compute_step_rng_seed derives the per-step RNG seed. When an explicit seed >= 0
// is supplied, it is deterministic across different job_id values and depends only
// on (seed, rng_step). When unseeded (seed < 0), job_id mixes distinct streams.
pub fn compute_step_rng_seed(temperature f32, seed i64, job_id int, rng_step u64) u64 {
	if temperature <= 0.0 {
		return u64(0)
	}
	s := if seed >= 0 {
		u64(seed) ^ (rng_step * 0x9E3779B97F4A7C15)
	} else {
		u64(1) ^ (u64(job_id) * 0x9E3779B97F4A7C15) ^ rng_step
	}
	return if s == 0 { u64(1) } else { s }
}

// effective_logit_bias_with_min_tokens masks stop/EOS token IDs while fewer than
// min_tokens have been decoded, returning base unmodified once satisfied.
pub fn effective_logit_bias_with_min_tokens(base map[int]f32, min_tokens int, decoded_tokens int, stop_ids []u32) map[int]f32 {
	if min_tokens <= 0 || decoded_tokens >= min_tokens || stop_ids.len == 0 {
		return base
	}
	mut out := base.clone()
	for sid in stop_ids {
		out[int(sid)] = f32(-1e9)
	}
	return out
}

fn arch_uses_mrope(family contracts.ArchFamily) bool {
	return family in [.qwen4_exp, .hy4_flash, .glm53, .looped_attnres, .mimo_vl]
}

pub fn compute_mrope_pos_delta_for_arch(spans []contracts.ImageEmbedSpan, family contracts.ArchFamily) int {
	if !arch_uses_mrope(family) {
		return 0
	}
	return compute_mrope_pos_delta(spans)
}

pub fn compute_mrope_pos_delta(spans []contracts.ImageEmbedSpan) int {
	mut mdelta := 0
	for sp in spans {
		gt := if sp.grid_t > 0 { sp.grid_t } else { 1 }
		gh := if sp.grid_h > 0 { sp.grid_h } else { 1 }
		gw := if sp.grid_w > 0 { sp.grid_w } else { 1 }
		max_d := if gt >= gh && gt >= gw {
			gt
		} else if gh >= gw {
			gh
		} else {
			gw
		}
		mdelta += max_d - sp.num_tokens
	}
	return mdelta
}

// filter_draft_tokens_by_grammar walks the active GBNF grammar across `draft_tokens`
// and returns the longest grammar-conforming prefix so speculative decoding remains
// active during JSON schema and tool-call generation.
pub fn filter_draft_tokens_by_grammar(g &scheduler.GbnfGrammar, st scheduler.GbnfState, draft_tokens []u32, vocab_strs []string) []u32 {
	if draft_tokens.len == 0 || vocab_strs.len == 0 || st.stacks.len == 0 {
		return []u32{}
	}
	mut draft_ints := []int{cap: draft_tokens.len}
	for dt in draft_tokens {
		draft_ints << int(dt)
	}
	acc, _ := g.preview_draft_tokens(st, draft_ints, vocab_strs)
	if acc <= 0 {
		return []u32{}
	}
	return draft_tokens[..acc].clone()
}

// filter_draft_tokens_by_mask keeps the leading draft prefix whose first token is
// admitted by `mask_words` (32-bit packed vocabulary bitmask).
pub fn filter_draft_tokens_by_mask(draft_tokens []u32, mask_words []u32) []u32 {
	if draft_tokens.len == 0 || mask_words.len == 0 {
		return draft_tokens.clone()
	}
	first := int(draft_tokens[0])
	w_idx := first >> 5
	bit := u32(1) << u32(first & 31)
	if w_idx < 0 || w_idx >= mask_words.len || (mask_words[w_idx] & bit) == 0 {
		return []u32{}
	}
	return draft_tokens[..1].clone()
}

// advance_gbnf_utf8_buffered feeds raw bytes into a GBNF state while holding back
// incomplete multi-byte UTF-8 trailing sequences in `utf8_buf` across token boundaries.
pub fn advance_gbnf_utf8_buffered(g &scheduler.GbnfGrammar, mut st scheduler.GbnfState, mut utf8_buf []u8, raw_bytes []u8) bool {
	if raw_bytes.len > 0 {
		utf8_buf << raw_bytes
	}
	if utf8_buf.len == 0 {
		return true
	}
	complete_len := infra.raw_utf8_complete_len(utf8_buf)
	if complete_len == 0 {
		return true
	}
	mut probe := st
	for i := 0; i < complete_len; i++ {
		nxt := g.advance_byte(probe, utf8_buf[i]) or {
			utf8_buf.clear()
			return false
		}
		probe = nxt
	}
	st = probe
	if complete_len < utf8_buf.len {
		utf8_buf = utf8_buf[complete_len..].clone()
	} else {
		utf8_buf.clear()
	}
	return true
}

// advance_gbnf_tokens_buffered decodes newly committed tokens with contextual
// multi-token buffering so split multi-byte UTF-8 sequences never emit U+FFFD into
// the GBNF parser state.
pub fn advance_gbnf_tokens_buffered(g &scheduler.GbnfGrammar, mut st scheduler.GbnfState, mut pending_toks []u32, mut utf8_buf []u8, step_toks []u32, tok_opt ?tokenizer.BpeTokenizer) bool {
	if step_toks.len == 0 {
		return true
	}
	tk := tok_opt or { return true }
	pending_toks << step_toks
	decoded := tk.decode(pending_toks)
	if decoded.ends_with('\uFFFD') && pending_toks.len < 4 {
		return true
	}
	pending_toks.clear()
	if decoded.len == 0 {
		return true
	}
	return advance_gbnf_utf8_buffered(g, mut st, mut utf8_buf, decoded.bytes())
}

// advance_trigger_grammar_with_spec advances TriggerGrammarFsm across a speculative
// verify step (draft_tokens, accepted, next_tok), calling trigger_fsm.rollback() on
// speculative rejection and only feeding bytes to `g` once the trigger is engaged.
// Returns false if the grammar rejected a committed byte.
pub fn advance_trigger_grammar_with_spec(mut trigger_fsm scheduler.TriggerGrammarFsm, g &scheduler.GbnfGrammar, mut g_state scheduler.GbnfState, mut state_hist []scheduler.GbnfState, mut pending_toks []u32, mut utf8_buf []u8, draft_tokens []u32, accepted int, next_tok u32, tok_opt ?tokenizer.BpeTokenizer) bool {
	// Speculatively advance across all proposed draft tokens so rollback across the
	// trigger boundary is exact when accepted < draft_tokens.len.
	mut committed_failed := false
	if draft_tokens.len > 0 {
		mut first_fail_idx := -1
		for i, dt in draft_tokens {
			if trigger_fsm.accept_token(int(dt)) {
				state_hist << g_state
				if !advance_gbnf_tokens_buffered(g, mut g_state, mut pending_toks, mut utf8_buf,
					[dt], tok_opt) && first_fail_idx < 0 {
					first_fail_idx = i
				}
			}
		}
		committed_failed = first_fail_idx >= 0 && first_fail_idx < accepted
		rejected := draft_tokens.len - accepted
		if rejected > 0 {
			gr_rollbacks := trigger_fsm.rollback(rejected) or {
				eprintln('[server] warning: trigger_fsm.rollback(${rejected}) failed: ${err}')
				0
			}
			for _ in 0 .. gr_rollbacks {
				if state_hist.len > 0 {
					g_state = state_hist.pop()
				}
			}
			if gr_rollbacks > 0 {
				pending_toks.clear()
				utf8_buf.clear()
			}
		}
	}
	if committed_failed {
		return false
	}
	if trigger_fsm.accept_token(int(next_tok)) {
		state_hist << g_state
		if state_hist.len > 64 {
			state_hist.delete(0)
		}
		return advance_gbnf_tokens_buffered(g, mut g_state, mut pending_toks, mut utf8_buf,
			[next_tok], tok_opt)
	}
	return true
}

// gather_prompt_logprobs_from_logits computes exact log P(prompt_ids[start_pos+k+1] | prompt_ids[0..start_pos+k])
// and top_k highest-probability entries from per-position logits rows.
pub fn gather_prompt_logprobs_from_logits(prompt_ids []u32, start_pos int, row_logits [][]f32, top_k int) []infra.TokenLogprob {
	mut out := []infra.TokenLogprob{cap: row_logits.len + 1}
	if start_pos == 0 && prompt_ids.len > 0 {
		out << infra.TokenLogprob{
			token_id: prompt_ids[0]
			logprob:  f32(0.0)
			rank:     1
		}
	}
	k_lim := if top_k > 0 { top_k } else { 1 }
	for k, logits in row_logits {
		target_pos := start_pos + k + 1
		if target_pos >= prompt_ids.len || logits.len == 0 {
			break
		}
		target_tok := prompt_ids[target_pos]
		mut max_v := logits[0]
		for v in logits {
			if v > max_v {
				max_v = v
			}
		}
		mut sum_exp := f64(0.0)
		for v in logits {
			sum_exp += math.exp(f64(v - max_v))
		}
		lse := f64(max_v) + math.log(if sum_exp > 0.0 { sum_exp } else { 1.0 })
		target_lp := if int(target_tok) >= 0 && int(target_tok) < logits.len {
			f32(f64(logits[int(target_tok)]) - lse)
		} else {
			f32(-100.0)
		}
		mut rank := 1
		if int(target_tok) >= 0 && int(target_tok) < logits.len {
			t_val := logits[int(target_tok)]
			for v in logits {
				if v > t_val {
					rank++
				}
			}
		}
		// Collect top_k entries descending by logit.
		mut tops := []infra.TopLogprobEntry{cap: k_lim}
		mut used := map[int]bool{}
		eff_k := if k_lim < logits.len { k_lim } else { logits.len }
		for _ in 0 .. eff_k {
			mut best_i := -1
			mut best_v := f32(-1e30)
			for i, v in logits {
				if i !in used && v > best_v {
					best_v = v
					best_i = i
				}
			}
			if best_i < 0 {
				break
			}
			used[best_i] = true
			tops << infra.TopLogprobEntry{
				token_id: u32(best_i)
				logprob:  f32(f64(best_v) - lse)
			}
		}
		out << infra.TokenLogprob{
			token_id:   target_tok
			logprob:    target_lp
			rank:       rank
			top_tokens: tops
		}
	}
	return out
}

pub fn extract_chunked_prompt_logprobs(prompt_ids []u32, chunk_size int, eval_chunk fn (chunk_toks []u32, start_pos int) []f32) []infra.TokenLogprob {
	if prompt_ids.len == 0 {
		return []infra.TokenLogprob{}
	}
	cs := if chunk_size > 0 { chunk_size } else { 128 }
	mut out := []infra.TokenLogprob{cap: prompt_ids.len}
	out << infra.TokenLogprob{
		token_id: prompt_ids[0]
		logprob:  f32(0.0)
	}
	mut pos := 0
	for pos < prompt_ids.len - 1 {
		end := if pos + cs < prompt_ids.len - 1 { pos + cs } else { prompt_ids.len - 1 }
		chunk := prompt_ids[pos..end]
		lps := eval_chunk(chunk, pos)
		for i := 0; i < chunk.len; i++ {
			lp_val := if i < lps.len { infra.sanitize_f32(lps[i]) } else { f32(0.0) }
			out << infra.TokenLogprob{
				token_id: prompt_ids[pos + i + 1]
				logprob:  lp_val
			}
		}
		pos = end
	}
	return out
}

fn to_radix_image_spans(image_spans []contracts.ImageEmbedSpan) []contracts.RadixImageSpan {
	if image_spans.len == 0 {
		return []contracts.RadixImageSpan{}
	}
	mut spans := []contracts.RadixImageSpan{cap: image_spans.len}
	for sp in image_spans {
		spans << contracts.RadixImageSpan{
			start_pos:  sp.start_pos
			num_tokens: sp.num_tokens
			grid_t:     sp.grid_t
			grid_h:     sp.grid_h
			grid_w:     sp.grid_w
			img_hash:   sp.img_hash
			embeds_f16: sp.embeds_f16
		}
	}
	return spans
}

pub fn build_request_radix_tokens(prompt_ids []u32, image_spans []contracts.ImageEmbedSpan) []u32 {
	if image_spans.len == 0 {
		return prompt_ids
	}
	return scheduler.build_multimodal_radix_tokens(prompt_ids, to_radix_image_spans(image_spans))
}

pub fn build_request_radix_keys_u64(prompt_ids []u32, image_spans []contracts.ImageEmbedSpan) []u64 {
	return scheduler.build_multimodal_radix_keys_u64(prompt_ids, to_radix_image_spans(image_spans))
}

pub fn should_bypass_prefix_cache_for_model(spans []contracts.ImageEmbedSpan, mdl &scheduler.Qwen4ExpModel) bool {
	if spans.len == 0 {
		return false
	}
	force_bypass := mdl != unsafe { nil } && mdl.vision_enc != unsafe { nil }
		&& mdl.vision_enc.vcfg.bypass_prefix_cache
	mut metas := []contracts.ImageSpanMeta{cap: spans.len}
	for sp in spans {
		metas << contracts.ImageSpanMeta{
			start_pos:       sp.start_pos
			num_tokens:      sp.num_tokens
			grid_t:          sp.grid_t
			grid_h:          sp.grid_h
			grid_w:          sp.grid_w
			img_hash:        sp.img_hash
			bypass_kv_cache: force_bypass
		}
	}
	return scheduler.should_bypass_prefix_cache(metas, force_bypass)
}

// offer_reply_prefix_to_radix_multimodal registers a cleanly completed reply's full token prefix
// and KV pages back into the RadixTree prefix cache so multi-turn follow-ups hit warm KV.
pub fn offer_reply_prefix_to_radix_multimodal(mut sched scheduler.Scheduler, mut pt scheduler.PageTable, job_id int, full_tokens []u32, image_spans []contracts.ImageEmbedSpan, gdn_slot int, page_size int) int {
	ps := if page_size > 0 { page_size } else { 256 }
	radix_tokens := build_request_radix_tokens(full_tokens, image_spans)
	if radix_tokens.len < ps {
		return 0
	}
	page_ids := pt.seq_pages[job_id] or { return 0 }
	full_pages := radix_tokens.len / ps
	n_pages := if full_pages < page_ids.len { full_pages } else { page_ids.len }
	if n_pages <= 0 {
		return 0
	}
	if cap_fn := sched.on_capture_prefix_pages {
		if gdn_slot < 0 {
			return 0
		}
		cap_fn(gdn_slot, page_ids[..n_pages], ps) or {
			eprintln('[server] warn=radix_prefix_capture_failed slot=${gdn_slot} pages=${n_pages}')
			return 0
		}
	}
	_, newly_inserted := sched.radix_tree.insert_prefix_with_state_tracked(radix_tokens[..n_pages * ps],
		page_ids[..n_pages], ps, -1, 0)
	if newly_inserted.len > 0 {
		pt.pin_pages(newly_inserted)
	}
	return n_pages
}

// Compute live uncertainty signals (conf, chosen_nll) for AdaptiveThinkState from
// bounded-vocab candidate logits (with strict `in_cand` guard) or chosen logprob.
pub fn compute_live_signal_from_step(next_tok u32, cand_ids []u32, cand_logits []f32, step_logprob f32, has_logprob bool) (f32, bool, f32, bool) {
	if cand_ids.len > 0 && cand_logits.len == cand_ids.len {
		mut in_cand := false
		mut chosen_logit := f32(0.0)
		for ci, tid in cand_ids {
			if tid == next_tok {
				in_cand = true
				chosen_logit = cand_logits[ci]
				break
			}
		}
		nll, ok := scheduler.compute_chosen_token_nll(chosen_logit, cand_logits, in_cand)
		if ok {
			conf := f32(math.exp(-f64(nll)))
			return conf, true, nll, true
		}
		return f32(0.0), false, f32(0.0), false
	}
	if has_logprob {
		lp := f64(step_logprob)
		if !math.is_nan(lp) && !math.is_inf(lp, 0) && lp <= 0.0 {
			nll := f32(-lp)
			conf := f32(math.exp(lp))
			return conf, true, nll, true
		}
	}
	return f32(0.0), false, f32(0.0), false
}

// Validate requested candidate token IDs fit within vocab_size when vocab_size > 0.
pub fn validate_candidate_token_ids(candidate_token_ids []u32, vocab_size int) ! {
	if vocab_size <= 0 {
		return
	}
	for tid in candidate_token_ids {
		if u64(tid) >= u64(vocab_size) {
			return error('candidate token id ${tid} out of range for vocab size ${vocab_size}')
		}
	}
}

pub fn ensure_finite_candidate_logits(vals []f32, requested_ids []u32) ![]f32 {
	mut out := []f32{len: vals.len}
	for i, v in vals {
		vf := f64(v)
		if math.is_nan(vf) || math.is_inf(vf, 0) {
			tid := if i < requested_ids.len { requested_ids[i] } else { u32(i) }
			return error('candidate logit for token id ${tid} is non-finite')
		}
		out[i] = v
	}
	return out
}

// Extract logits for requested_ids (full-vocab or packed), failing closed on OOB/non-finite.
pub fn extract_candidate_logits_for_ids(raw_logits []f32, requested_ids []u32, packed_idx_map map[u32]int, packed_len int, is_full_vocab bool) ![]f32 {
	if requested_ids.len == 0 {
		return error('candidate_token_ids must not be empty')
	}
	if raw_logits.len == 0 {
		return error('candidate logits unavailable (got 0, want ${requested_ids.len})')
	}
	if is_full_vocab {
		mut out := []f32{len: requested_ids.len}
		for ci, tid in requested_ids {
			if u64(tid) >= u64(raw_logits.len) {
				return error('candidate token id ${tid} out of range for logits len ${raw_logits.len}')
			}
			v := raw_logits[int(tid)]
			vf := f64(v)
			if math.is_nan(vf) || math.is_inf(vf, 0) {
				return error('candidate logit for token id ${tid} is non-finite')
			}
			out[ci] = v
		}
		return out
	}
	if packed_len > 0 && raw_logits.len == packed_len {
		if packed_idx_map.len > 0 {
			mut out := []f32{len: requested_ids.len}
			for ci, tid in requested_ids {
				uidx := packed_idx_map[tid] or {
					return error('candidate token id ${tid} missing from packed_idx_map')
				}
				if uidx < 0 || uidx >= raw_logits.len {
					return error('candidate token id ${tid} mapped to out-of-range packed idx ${uidx} (len ${raw_logits.len})')
				}
				v := raw_logits[uidx]
				vf := f64(v)
				if math.is_nan(vf) || math.is_inf(vf, 0) {
					return error('candidate logit for token id ${tid} is non-finite')
				}
				out[ci] = v
			}
			return out
		}
		if raw_logits.len == requested_ids.len {
			return ensure_finite_candidate_logits(raw_logits, requested_ids)
		}
	}
	if packed_len == 0 && packed_idx_map.len == 0 && raw_logits.len == requested_ids.len {
		return ensure_finite_candidate_logits(raw_logits, requested_ids)
	}
	return error('candidate logits unavailable (got ${raw_logits.len}, want ${requested_ids.len})')
}

// Resolve single-lane candidate logits; batch row is authoritative, NemoChonk requires full-vocab len.
pub fn resolve_single_candidate_logits(res_cand []f32, res_batch [][]f32, req_ids []u32, is_nemochonk bool, vocab_size int) ![]f32 {
	if req_ids.len == 0 {
		return error('candidate_token_ids must not be empty')
	}
	if res_batch.len > 0 {
		if res_batch[0].len != req_ids.len {
			return error('batch candidate logits row len mismatch (got ${res_batch[0].len}, want ${req_ids.len})')
		}
		return extract_candidate_logits_for_ids(res_batch[0], req_ids, map[u32]int{}, 0, false)
	}
	if is_nemochonk && res_cand.len > 0 {
		if vocab_size <= 0 || res_cand.len != vocab_size {
			return error('nemochonk candidate logits len ${res_cand.len} does not match vocab size ${vocab_size}')
		}
		return extract_candidate_logits_for_ids(res_cand, req_ids, map[u32]int{}, 0, true)
	}
	return extract_candidate_logits_for_ids(res_cand, req_ids, map[u32]int{}, 0, false)
}

pub fn prefill_chunk_forward_len(unsynced_len int, has_more bool) int {
	if unsynced_len <= 0 {
		return 0
	}
	if has_more {
		return unsynced_len
	}
	return unsynced_len - 1
}

// record_forward_hidden_taps stamps logical position start_pos+k for rows 0..row_count-1.
pub fn record_forward_hidden_taps(mut dw &scheduler.DraftWindowRuntime, mdl &scheduler.Qwen4ExpModel, slot int, start_pos i64, row_count int) {
	if dw == unsafe { nil } || slot < 0 || row_count <= 0 || start_pos < 0 {
		return
	}
	for row_idx in 0 .. row_count {
		dw.record_hidden_tap(mdl, slot, start_pos + i64(row_idx), row_idx)
	}
}

// lm_head_logits_chunk_cap mirrors scheduler.Qwen4ExpModel.forward_step's LM-head
// chunk capacity bound so callers never index past the single-chunk logits buffer
// when a prefill spans multiple LM-head chunks.
pub fn lm_head_logits_chunk_cap(mdl &scheduler.Qwen4ExpModel, vocab_size int) int {
	if vocab_size <= 0 {
		return 0
	}
	mut chunk_cap := (32 * 1024 * 1024) / (vocab_size * 4)
	if chunk_cap < 1 {
		chunk_cap = 1
	}
	if mdl != unsafe { nil } && mdl.arenas != unsafe { nil } && mdl.arenas.prefill_head_alias_plan.enabled
		&& mdl.arenas.prefill_head_alias_plan.aliased {
		alias_rows := int(mdl.arenas.prefill_head_alias_plan.scratch_bytes / (u64(vocab_size) * 2 + 1))
		if alias_rows > 0 && alias_rows < chunk_cap {
			chunk_cap = alias_rows
		}
	}
	return chunk_cap
}

// can_read_full_prompt_logits_row returns true iff row k of mdl.act.logits holds
// the live, non-overwritten f32 logits for prefill position start_pos + k.
pub fn can_read_full_prompt_logits_row(is_dry bool, cuda_enabled bool, logits_ptr voidptr, stream voidptr, vocab_size int, pre_toks_len int, chunk_cap int, start_pos int, k int) bool {
	if is_dry || !cuda_enabled || logits_ptr == unsafe { nil } || stream == unsafe { nil } {
		return false
	}
	if vocab_size <= 0 || chunk_cap <= 0 || pre_toks_len <= 0 || pre_toks_len > chunk_cap {
		return false
	}
	if k < 0 || k >= pre_toks_len || start_pos + k < 0 {
		return false
	}
	return true
}

// allow_stop_tokens_if_gbnf_complete enables EOS/stop token IDs once a GBNF state
// is accepting (e.g. trailing optional whitespace after `}` in JSON grammars),
// cloning `mask` before setting bits so cached bitmask slices remain immutable.
pub fn allow_stop_tokens_if_gbnf_complete(mask []u32, g &scheduler.GbnfGrammar, st scheduler.GbnfState, stop_ids []u32, vocab_len int) []u32 {
	if mask.len == 0 || stop_ids.len == 0 || vocab_len <= 0 || g == unsafe { nil }
		|| !g.is_complete(st) {
		return mask
	}
	mut out := mask.clone()
	for sid in stop_ids {
		if sid < u32(vocab_len) {
			idx := int(sid)
			word_idx := idx >> 5
			if word_idx < out.len {
				out[word_idx] |= u32(1) << u32(idx & 31)
			}
		}
	}
	return out
}

pub fn verify_batch_spec_lane(res_tokens []i32, lane_idx int, stride int, drafts []u32, min_draft int, stop_ids []u32) (int, u32, bool, i32) {
	base := lane_idx * stride
	mut accepted := 0
	mut stop_hit := false
	for k := 0; k < min_draft && k < drafts.len && base + k < res_tokens.len; k++ {
		if res_tokens[base + k] >= 0 && u32(res_tokens[base + k]) == drafts[k] {
			accepted++
			if drafts[k] in stop_ids {
				stop_hit = true
				break
			}
		} else {
			break
		}
	}
	next_tok := if base + accepted < res_tokens.len && res_tokens[base + accepted] >= 0 {
		u32(res_tokens[base + accepted])
	} else if base < res_tokens.len && res_tokens[base] >= 0 {
		u32(res_tokens[base])
	} else {
		u32(0)
	}
	if next_tok in stop_ids {
		stop_hit = true
	}
	return accepted, next_tok, stop_hit, i32(1 + accepted)
}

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

pub fn parse_weight_edits_from_req(req_map map[string]json2.Any) []contracts.EphemeralUnitEdit {
	if we := req_map['weight_edits'] {
		return scheduler.parse_ephemeral_edits_any(we)
	}
	return []contracts.EphemeralUnitEdit{}
}

pub fn build_template_controller(tools_json string, response_format_json string, enable_thinking bool) ?scheduler.DynamicTemplateController {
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
