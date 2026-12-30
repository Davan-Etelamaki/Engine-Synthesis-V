module http

import cognition.consensus
import config
import crypto.sha256
import encoding.binary
import kv.codecs as kv_codecs
import math
import os
import scheduler
import strconv
import strings
import contracts
import server.admin
import server.image_agent
import server.image_routes
import server.infra
import server.prompt_assist
import server.protocols.anthropic
import server.protocols.mcp
import server.protocols.openai
import server.security
import server.web_tools
import sys
import sys.telemetry
import sync
import tokenizer

@[heap]
struct IdleCompactContinuationAdapter {
mut:
	inner &kv_codecs.IdleCompactContinuation
}

fn (mut a IdleCompactContinuationAdapter) prepare_idle_summary(session_id string, watermark_tokens int, summary string, summary_tokens int) {
	a.inner.prepare_idle_summary(session_id, watermark_tokens, summary, summary_tokens)
}

fn (mut a IdleCompactContinuationAdapter) has_prepared(session_id string) bool {
	return a.inner.has_prepared(session_id)
}

fn (mut a IdleCompactContinuationAdapter) consume_for_continuation(session_id string) ?contracts.PreparedCompactSummary {
	s := a.inner.consume_for_continuation(session_id) or { return none }
	return contracts.PreparedCompactSummary{
		session_id:       s.session_id
		watermark_tokens: s.watermark_tokens
		summary:          s.summary
		summary_tokens:   s.summary_tokens
		prepared_at_ns:   s.prepared_at_ns
		consumed:         s.consumed
	}
}

fn (mut a IdleCompactContinuationAdapter) invalidate(session_id string) {
	a.inner.invalidate(session_id)
}

fn (mut a IdleCompactContinuationAdapter) invalidate_all() int {
	return a.inner.invalidate_all()
}

@[heap]
struct SecurityPortBoxes {
mut:
	eph  contracts.EphemeralRunCachePort
	icc  contracts.IdleCompactContinuationPort
	tcal contracts.TokenCalibrationPort
	wm   contracts.WatermarkTrackerPort
}

fn apply_think_action(mut st JobForwardState, act contracts.ThinkingAction, tok_opt ?&tokenizer.BpeTokenizer, mut extra []u32) bool {
	match act {
		.inject_soft_warn {
			record_forced_intervention(mut st, st.decoded_tokens)
			if tk := tok_opt { extra << tk.encode_readonly(st.think_ctrl.soft_warn_text()) }
		}
		.force_close_think {
			record_forced_intervention(mut st, st.decoded_tokens)
			if tk := tok_opt { extra << tk.encode_readonly(st.think_ctrl.force_close_text()) }
		}
		.loop_abort {
			record_forced_intervention(mut st, st.decoded_tokens)
			return true
		}
		.continue_gen {}
	}
	return false
}

pub fn resolve_guard_special_tokens(mut st JobForwardState, tok_opt ?&tokenizer.BpeTokenizer) {
	if st.guard_toks_resolved {
		return
	}
	st.guard_toks_resolved = true
	if tk := tok_opt {
		otc := tk.encode_readonly('<tool_call>')
		if otc.len == 1 {
			st.tok_open_tool_call = otc[0]
			st.has_tok_open_tool_call = true
		}
		ctc := tk.encode_readonly('</tool_call>')
		if ctc.len == 1 {
			st.tok_close_tool_call = ctc[0]
			st.has_tok_close_tool_call = true
		}
		oth := tk.encode_readonly('<think>')
		if oth.len == 1 {
			st.tok_open_think = oth[0]
			st.has_tok_open_think = true
		} else {
			oth_br := tk.encode_readonly('[THINK]')
			if oth_br.len == 1 {
				st.tok_open_think = oth_br[0]
				st.has_tok_open_think = true
			}
		}
		cth := tk.encode_readonly('</think>')
		if cth.len == 1 {
			st.tok_close_think = cth[0]
			st.has_tok_close_think = true
		} else {
			cth_br := tk.encode_readonly('[/THINK]')
			if cth_br.len == 1 {
				st.tok_close_think = cth_br[0]
				st.has_tok_close_think = true
			}
		}
		st.guard_toks_single = st.has_tok_open_tool_call && st.has_tok_close_tool_call
			&& st.has_tok_open_think && st.has_tok_close_think
	}
}

pub fn update_guard_tags_from_text(mut st JobForwardState, text string) {
	if text.len == 0 {
		return
	}
	if !st.has_tok_open_tool_call || !st.has_tok_close_tool_call {
		if otc := text.last_index('<tool_call>') {
			st.in_tool_call = otc > (text.last_index('</tool_call>') or { -1 })
		} else if text.contains('</tool_call>') {
			st.in_tool_call = false
		}
	}
	if !st.has_tok_open_think || !st.has_tok_close_think {
		ot_xml := text.last_index('<think>') or { -1 }
		ot_br := text.last_index('[THINK]') or { -1 }
		oth := if ot_br > ot_xml { ot_br } else { ot_xml }
		ct_xml := text.last_index('</think>') or { -1 }
		ct_br := text.last_index('[/THINK]') or { -1 }
		cth := if ct_br > ct_xml { ct_br } else { ct_xml }
		if oth >= 0 {
			st.in_think = oth > cth
		} else if cth >= 0 {
			st.in_think = false
		}
	}
}

fn record_loop_guard_text_hit(mut st JobForwardState, text string) {
	if text.len == 0 {
		return
	}
	dos_hit := security.detect_repetition_dos_loop(text)
	if (st.loop_guard.push_text_and_check(text) || dos_hit.detected) && !st.loop_detected
		&& !st.in_tool_call {
		st.loop_detected = true
		st.loop_cause = if st.loop_guard.last_cause.len > 0 {
			st.loop_guard.last_cause
		} else if dos_hit.detected {
			dos_hit.reason
		} else {
			'text_repeat'
		}
		if st.capture != unsafe { nil } {
			st.capture.loop_detected = true
			st.capture.loop_cause = st.loop_cause
		}
	}
}

pub fn flush_step_guards(mut st JobForwardState, tok_ptr &tokenizer.BpeTokenizer) {
	if st.loop_pending_toks.len > 0 {
		chunk := if tok_ptr != unsafe { nil } { tok_ptr.decode(st.loop_pending_toks) } else { '' }
		if !st.guard_toks_single {
			update_guard_tags_from_text(mut st, chunk)
		}
		record_loop_guard_text_hit(mut st, chunk)
		st.loop_pending_toks.clear()
		st.loop_text_toks = 0
	} else if st.loop_text_buf.len > 0 || st.loop_text_sb.len > 0 {
		chunk := if st.loop_text_buf.len > 0 {
			st.loop_text_buf
		} else {
			st.loop_text_sb.str()
		}
		record_loop_guard_text_hit(mut st, chunk)
		st.loop_text_buf = ''
		st.loop_text_sb = strings.new_builder(128)
		st.loop_scan_tail = ''
		st.loop_scan_off = 0
		st.loop_text_toks = 0
	}
}

pub fn observe_step_guards(mut st JobForwardState, draft_toks []u32, accepted int, next_tok u32, step_lp f32, has_step_lp bool, tok_ptr &tokenizer.BpeTokenizer, mut extra []u32) bool {
	tok_ref := if tok_ptr != unsafe { nil } {
		?&tokenizer.BpeTokenizer(tok_ptr)
	} else {
		?&tokenizer.BpeTokenizer(none)
	}
	resolve_guard_special_tokens(mut st, tok_ref)
	lim := if accepted > 0 && accepted <= draft_toks.len { accepted } else { 0 }
	total := lim + 1
	for idx := 0; idx < total; idx++ {
		tok := if idx < lim { draft_toks[idx] } else { next_tok }
		is_bonus := idx == lim
		if st.has_tok_open_tool_call && tok == st.tok_open_tool_call {
			st.in_tool_call = true
		} else if st.has_tok_close_tool_call && tok == st.tok_close_tool_call {
			st.in_tool_call = false
		}
		if st.has_tok_open_think && tok == st.tok_open_think {
			st.in_think = true
		} else if st.has_tok_close_think && tok == st.tok_close_think {
			st.in_think = false
		}
		if st.answer_now != unsafe { nil } && st.request_id.len > 0
			&& st.answer_now.consume_signal(st.request_id) {
			if st.in_think || (st.has_think_ctrl && st.think_ctrl.in_thinking) {
				if st.has_tok_close_think {
					extra << st.tok_close_think
				} else if tok_ptr != unsafe { nil } {
					extra << tok_ptr.encode_readonly('</think>')
				}
				st.in_think = false
				if st.has_think_ctrl {
					st.think_ctrl.in_thinking = false
				}
				record_forced_intervention(mut st, st.decoded_tokens + idx)
			}
		}
		if st.has_think_ctrl {
			tok_s := if tok_ptr != unsafe { nil } { tok_ptr.decode([tok]) } else { '' }
			if tok_s.len > 0 {
				st.loop_text_sb.write_string(tok_s)
				if !st.guard_toks_single {
					scan_win := st.loop_scan_tail + tok_s
					update_guard_tags_from_text(mut st, scan_win)
					st.loop_scan_tail = if scan_win.len > 12 {
						scan_win[scan_win.len - 12..].clone()
					} else {
						scan_win.clone()
					}
					st.loop_scan_off = st.loop_text_sb.len
				}
			}
			mut sig_conf, mut has_sig_conf, mut sig_nll, mut sig_nll_ok := f32(0.0), false, f32(0.0), false
			if is_bonus {
				sig_conf, has_sig_conf, sig_nll, sig_nll_ok = compute_live_signal_from_step(next_tok,
					st.candidate_token_ids, st.candidate_logits, step_lp, has_step_lp)
			}
			think_act := st.think_ctrl.observe_token_with_signals(tok_s, !is_bonus || accepted > 0,
				sig_conf, has_sig_conf, sig_nll, sig_nll_ok)
			if apply_think_action(mut st, think_act, tok_ref, mut extra) { return true }
		} else {
			if st.loop_pending_toks.cap < 32 {
				mut buf := []u32{cap: 32}
				buf << st.loop_pending_toks
				st.loop_pending_toks = buf
			}
			st.loop_pending_toks << tok
		}
		st.loop_text_toks++
		mut loop_hit := st.loop_guard.push_and_check(tok)
		mut abort_text := ''
		if st.loop_text_toks >= 32 {
			if st.has_think_ctrl {
				chunk := st.loop_text_sb.str()
				if !loop_hit {
					abort_text = chunk
					loop_hit = st.loop_guard.push_text_and_check(chunk)
				} else if !st.in_tool_call {
					abort_text = chunk
				}
				st.loop_text_buf = ''
				st.loop_text_sb = strings.new_builder(128)
				st.loop_scan_tail = ''
				st.loop_scan_off = 0
			} else {
				if !loop_hit || !st.guard_toks_single {
					chunk := if tok_ptr != unsafe { nil } { tok_ptr.decode(st.loop_pending_toks) } else { '' }
					abort_text = chunk
					if !st.guard_toks_single {
						update_guard_tags_from_text(mut st, chunk)
					}
					if !loop_hit && chunk.len > 0 {
						loop_hit = st.loop_guard.push_text_and_check(chunk)
					}
				}
				st.loop_pending_toks.clear()
			}
			st.loop_text_toks = 0
		}
		if loop_hit {
			if abort_text.len == 0 && !st.in_tool_call && st.has_think_ctrl
				&& st.loop_text_sb.len > 0 {
				abort_text = st.loop_text_sb.str()
			}
			if !st.has_think_ctrl && !st.guard_toks_single && st.loop_pending_toks.len > 0 {
				chunk := if tok_ptr != unsafe { nil } { tok_ptr.decode(st.loop_pending_toks) } else { '' }
				abort_text = chunk
				update_guard_tags_from_text(mut st, chunk)
				st.loop_pending_toks.clear()
				st.loop_text_toks = 0
			}
			if !st.in_tool_call {
				if st.in_think || (st.has_think_ctrl && st.think_ctrl.in_thinking) {
					if st.has_tok_close_think {
						extra << st.tok_close_think
					} else if tok_ptr != unsafe { nil } {
						br_close := tok_ptr.encode_readonly('[/THINK]')
						xml_close := tok_ptr.encode_readonly('</think>')
						mut br_pos := abort_text.last_index('[THINK]') or { -1 }
						mut xml_pos := abort_text.last_index('<think>') or { -1 }
						if br_pos < 0 && xml_pos < 0 {
							br_pos = st.loop_guard.text_tail.last_index('[THINK]') or { -1 }
							xml_pos = st.loop_guard.text_tail.last_index('<think>') or { -1 }
						}
						if (br_close.len == 1 && xml_close.len != 1)
							|| (br_pos > xml_pos && br_close.len > 0) {
							extra << br_close
						} else {
							extra << xml_close
						}
					}
					st.in_think = false
				}
				st.loop_detected = true
				st.loop_cause = if st.loop_guard.last_cause.len > 0 {
					st.loop_guard.last_cause
				} else {
					'token_repeat'
				}
				if st.capture != unsafe { nil } {
					st.capture.loop_detected = true
					st.capture.loop_cause = st.loop_cause
				}
				record_forced_intervention(mut st, st.decoded_tokens + idx)
				return true
			}
		}
	}
	return false
}

fn lookup_or_encode_ff_tokens(mut fs LiveForwardState, ff string, tok_opt ?&tokenizer.BpeTokenizer) []u32 {
	fs.mu.@lock()
	cached := fs.ff_tok_cache[ff] or { []u32{} }
	fs.mu.unlock()
	if cached.len > 0 {
		return cached.clone()
	}
	enc := if tk := tok_opt { tk.encode_readonly(ff) } else { []u32{} }
	if enc.len > 0 {
		fs.mu.@lock()
		if fs.ff_tok_cache.len >= 1024 {
			fs.ff_tok_cache.clear()
		}
		fs.ff_tok_cache[ff] = enc.clone()
		fs.mu.unlock()
	}
	return enc
}

pub fn compute_batch_spec_draft_width(draft_lens []int, max_logit_rows int) int {
	bsz := draft_lens.len
	if bsz < 2 || bsz > 8 {
		return 0
	}
	mut min_d := 7
	for dl in draft_lens {
		if dl <= 0 {
			return 0
		}
		if dl < min_d {
			min_d = dl
		}
	}
	moe_cap := 3
	if min_d > moe_cap {
		min_d = moe_cap
	}
	row_cap := if max_logit_rows > 0 && max_logit_rows < 64 { max_logit_rows } else { 64 }
	max_stride := row_cap / bsz
	if max_stride < 2 {
		return 0
	}
	return if min_d > max_stride - 1 { max_stride - 1 } else { min_d }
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

pub type HttpRouter = Handler

@[heap]
pub struct Handler {
pub mut:
	cfg_store              &config.ConfigStore
	sched                  &scheduler.Scheduler
	security_st            &security.AuthSecurityState       = &security.AuthSecurityState{}
	infra_st               &infra.ServerInfraState           = &infra.ServerInfraState{}
	image_st               &image_routes.ImageRoutesHandler  = &image_routes.ImageRoutesHandler{}
	image_agent_st         &image_agent.ImageAgentRouteState = unsafe { nil }
	prompt_assist_st       &prompt_assist.PromptAssistState  = unsafe { nil }
	admin_st               &admin.AdminHandler               = &admin.AdminHandler{}
	web_tools_st           &web_tools.WebToolsState          = web_tools.new_web_tools_state()
	openai_st              &openai.OpenAiProtocolState       = openai.new_openai_protocol_state()
	anthropic_st           &anthropic.AnthropicCtx           = &anthropic.AnthropicCtx{}
	pt                     &scheduler.PageTable              = unsafe { nil }
	spill_vault            &scheduler.SessionSpillVault      = unsafe { nil }
	has_disk               bool
	guest_guard_active_fn  fn () bool = unsafe { nil }
	tok                    ?tokenizer.BpeTokenizer
	vocab_strs             []string
	vocab_sig              u64
	stop_ids               []u32
	opts                   ServerOptions
	metrics                &infra.ServerMetrics
	fwd_state              &LiveForwardState          = &LiveForwardState{}
	s1_idem                &openai.SystemOneIdemStore = unsafe { nil }
	tool_ctx_mu            sync.Mutex
	tool_ctx               &web_tools.ServerToolContext = unsafe { nil }
	next_job               int = 1
	req_seq                i64 = 1
	mu                     sync.Mutex
	owner                  &scheduler.OwnerLoop          = unsafe { nil }
	owner_mode             scheduler.SchedMode           = .off
	draft_windows          &scheduler.DraftWindowRuntime = unsafe { nil }
	eg2_model_path         string
	namespace_hash         u64
	recent_reqs            []infra.RecentRequestEntry
	last_rss_watchdog_ms   u64
	last_rss_post_gc_bytes u64
	last_rss_gc_ms         u64
	last_rss_soft_trim_ms  u64
	last_rss_soft_gc_heap  u64
	rss_watchdog_inflight  u64
	rss_watchdog_stopping  u64
	rss_wake_ch            chan bool = chan bool{cap: 1}
	loop_breaker           contracts.LoopBreakerPort
	answer_now             &infra.AnswerNowRegistry = infra.new_answer_now_registry(infra.default_answer_now_max_entries)
	branch_memo            &infra.BranchReadoutMemo = infra.new_branch_readout_memo(infra.default_branch_memo_cap)
	poll_cache             &admin.AdminPollCache    = admin.new_admin_poll_cache()
	mcp_ctx_tmpl           mcp.McpCtx
	bind_mu                sync.Mutex
	callbacks_bound_ptr    voidptr
}

pub fn parse_tenant_quotas_env(raw_tq string) ![]security.TenantKeyQuota {
	mut out := []security.TenantKeyQuota{}
	for entry in raw_tq.split(',') {
		trimmed := entry.trim_space()
		if trimmed.len == 0 {
			continue
		}
		parts := trimmed.split(':')
		if parts.len < 2 || parts.len > 4 {
			return error('malformed entry (expected tenant_id:api_key[:max_concurrency[:rps_limit]])')
		}
		tenant_id := parts[0].trim_space()
		api_key := parts[1].trim_space()
		if tenant_id.len == 0 || api_key.len == 0 {
			return error('malformed entry (empty tenant_id or api_key)')
		}
		mut max_c := 4
		if parts.len >= 3 {
			mc_str := parts[2].trim_space()
			if mc_str.len == 0 {
				return error('malformed entry (empty max_concurrency)')
			}
			mc := strconv.atoi(mc_str) or {
				return error('malformed entry (invalid max_concurrency "${mc_str}")')
			}
			if mc <= 0 {
				return error('malformed entry (max_concurrency must be > 0)')
			}
			max_c = mc
		}
		mut rps := 10.0
		if parts.len >= 4 {
			rps_str := parts[3].trim_space()
			if rps_str.len == 0 {
				return error('malformed entry (empty rps_limit)')
			}
			int_rps := security.parse_rate_limit_rps_int(rps_str)
			if int_rps > 0 {
				rps = f64(int_rps)
			} else {
				r := strconv.atof64(rps_str) or {
					return error('malformed entry (invalid rps_limit "${rps_str}")')
				}
				if math.is_nan(r) || math.is_inf(r, 0) || r <= 0.0 {
					return error('malformed entry (rps_limit must be finite and > 0)')
				}
				rps = r
			}
		}
		out << security.TenantKeyQuota{
			tenant_id:       tenant_id
			api_key:         api_key
			max_concurrency: max_c
			rps_limit:       rps
		}
	}
	return out
}

fn parse_scoped_api_keys_env(raw_sk string) !security.ScopedApiKeyStore {
	mut store := security.ScopedApiKeyStore{}
	for entry in raw_sk.split(',') {
		trimmed := entry.trim_space()
		if trimmed.len == 0 {
			continue
		}
		parts := trimmed.split_nth(':', 3)
		if parts.len < 3 {
			return error('malformed entry (expected label:scope:key)')
		}
		label := parts[0].trim_space()
		scope_raw := parts[1].trim_space().to_lower()
		key := parts[2].trim_space()
		if label.len == 0 || key.len == 0 {
			return error('malformed entry (empty label or key)')
		}
		scope := match scope_raw {
			'admin' { security.ApiKeyScope.admin }
			'inference' { security.ApiKeyScope.inference }
			'read' { security.ApiKeyScope.read }
			else { return error('unknown_scope (expected admin|inference|read)') }
		}
		if store.keys.len >= security.max_scoped_api_keys {
			recognized, _ := store.authorize_status(key, .read)
			if !recognized {
				return error('scoped API key store full (max ${security.max_scoped_api_keys})')
			}
		}
		store.register_key(key, [scope], label)
	}
	return store
}

pub fn new_handler(mut cfg_store config.ConfigStore, mut pt scheduler.PageTable, opts ServerOptions) Handler {
	mut cfg := cfg_store.snapshot()
	if opts.model != unsafe { nil } && opts.model.cfg.max_batch_size > cfg.max_batch_size {
		keep_kv := if opts.model.cfg.total_kv_tokens > cfg.total_kv_tokens {
			opts.model.cfg.total_kv_tokens
		} else if cfg.total_kv_tokens > 0 {
			cfg.total_kv_tokens
		} else {
			i64(-1)
		}
		if next_cfg := cfg_store.reallocate_capacity(opts.model.cfg.max_batch_size, cfg.max_seq_len, keep_kv) {
			cfg = next_cfg
		}
	}
	mut tok_opt := ?tokenizer.BpeTokenizer(none)
	if cfg.model_dir.len > 0 {
		if loaded := tokenizer.load_bpe_tokenizer(cfg.model_dir) {
			tok_opt = loaded
		} else {
			if !opts.dry_run && opts.model != unsafe { nil } {
				panic('[engine-synthesis] fatal: failed to load BPE tokenizer from ${cfg.model_dir}: ${err}')
			}
			eprintln('[engine-synthesis] warning: failed to load BPE tokenizer from ${cfg.model_dir}: ${err}')
		}
	} else if !opts.dry_run && opts.model != unsafe { nil } {
		panic('[engine-synthesis] fatal: model_dir is empty; cannot load BPE tokenizer for live serving')
	}
	model_eos_id := if opts.model != unsafe { nil } {
		opts.model.manifest.cfg.eos_token_id
	} else {
		-1
	}
	tok_ref := if tk := tok_opt {
		?&tokenizer.BpeTokenizer(&tokenizer.BpeTokenizer{
			...tk
		})
	} else {
		?&tokenizer.BpeTokenizer(none)
	}
	mut stop_ids := resolve_stop_tokens_from_tok_and_eos(tok_ref, model_eos_id)
	if cfg.model_dir.len > 0 {
		gen_cfg := tokenizer.load_generation_config(cfg.model_dir)
		for eid in gen_cfg.eos_token_ids {
			if eid !in stop_ids {
				stop_ids << eid
			}
		}
	}
	mut vocab_strs := []string{}
	if tok := tok_opt {
		mut max_id := u32(0)
		for id, _ in tok.id_to_token {
			if id > max_id {
				max_id = id
			}
		}
		if tok.id_to_token.len > 0 {
			mut target_vocab_len := int(max_id) + 1
			if opts.model != unsafe { nil } && opts.model.manifest.cfg.vocab_size > target_vocab_len {
				target_vocab_len = opts.model.manifest.cfg.vocab_size
			}
			vocab_strs = []string{len: target_vocab_len}
			for id, _ in tok.id_to_token {
				vocab_strs[int(id)] = tok.decode([id])
			}
		}
	}
	vocab_sig := scheduler.compute_vocab_signature(vocab_strs)
	vocab_trie := scheduler.new_tokenizer_prefix_tree(vocab_strs)
	vocab_trie_ref := &scheduler.TokenizerPrefixTree{
		vocab_size:  vocab_trie.vocab_size
		nodes:       vocab_trie.nodes
		token_ids:   vocab_trie.token_ids
		child_nodes: vocab_trie.child_nodes
	}
	vocab_trie_port := contracts.VocabPrefixTreePort(vocab_trie_ref)
	lb_raw := consensus.new_loop_breaker_table()
	mut loop_breaker_val := &scheduler.LoopBreakerTable{
		...lb_raw
	}
	if opts.set_cjk_head_block_vocab_fn != unsafe { nil } {
		opts.set_cjk_head_block_vocab_fn(vocab_strs, opts.cjk_head_block_raw)
	}
	compaction_secret := read_csprng_bytes(32)
	cookie_signer := security.HmacCookieSigner{
		secret: compaction_secret.bytestr()
	}
	mut metrics_ptr := &infra.ServerMetrics{}
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut store := if cfg.gs_mmap_path.len > 0 {
		scheduler.open_mmap_file(cfg.gs_mmap_path, 4096) or {
			eprintln('[engine-synthesis] warning: failed to open gs_mmap_path=${cfg.gs_mmap_path}: ${err}')
			scheduler.new_mmap_store('', 4096)
		}
	} else {
		scheduler.new_mmap_store('', 4096)
	}
	store_ptr := &store
	// Construct DiskTier BEFORE scheduler so 3-tier prefix cache + GDN milestones attach cleanly.
	disk_dir := if cfg.disk_tier_path.len > 0 {
		cfg.disk_tier_path
	} else {
		os.join_path(config.private_cache_base_dir(), 'es_disk_tier')
	}
	mut disk := scheduler.new_disk_tier(disk_dir, cfg.disk_cache_mb)
	disk_admit_after := if cfg.disk_cache_mb > 0 && cfg.disk_cache_mb < 4096 { 1 } else { 2 }
	disk.set_admit_after(disk_admit_after)
	resolved_model_dir := if cfg.model_dir.len > 0 && os.exists(cfg.model_dir) {
		os.real_path(cfg.model_dir)
	} else {
		cfg.model_dir
	}
	mut ns_str := '${resolved_model_dir}|${cfg.kv_codec}|${opts.cache_mode}|ps=${cfg.page_size}|msl=${cfg.max_seq_len}|mrope=v3|lp=${cfg.loop_passes}|lcd_w=${cfg.loopcd_omega}|lcd_r=${cfg.loopcd_ref}|lo=${cfg.loop_overlay_path}|lora=${cfg.lora_spec}|abl=${cfg.abl_proj_path}|gdn_fp8s=${cfg.gdn_state_fp8s_mode}|gdn_fp32m=${cfg.gdn_state_fp32_mask}'
	if opts.model != unsafe { nil } {
		mc := opts.model.manifest.cfg
		ns_str += '|arch=${opts.model.active_arch.family}|h=${mc.num_key_value_heads}|d=${mc.head_dim}|l=${mc.num_hidden_layers}|v=${mc.vocab_size}'
		if opts.model.vision_enc != unsafe { nil } {
			vc := opts.model.vision_enc.vcfg
			ns_str += '|vis=1|pix=${int(vc.is_pixtral)}|vp=${vc.patch_size}|mp=${vc.max_pixels}|mt=${vc.max_tokens}|m0=${vc.image_mean[0]:.4f}|m1=${vc.image_mean[1]:.4f}|m2=${vc.image_mean[2]:.4f}|s0=${vc.image_std[0]:.4f}|s1=${vc.image_std[1]:.4f}|s2=${vc.image_std[2]:.4f}'
		}
	}
	ns_digest := sha256.sum256(ns_str.bytes())
	ns_hash := binary.big_endian_u64(ns_digest[0..8])
	disk.set_namespace_hash(ns_hash)
	spill_dir := os.join_path(disk_dir, 'session_spill')
	mut spill_vault := scheduler.new_session_spill_vault(spill_dir)
	model_fp := '${ns_hash:016x}'
	restored_sessions := spill_vault.auto_restore_on_boot(model_fp) or {
		eprintln('[engine-synthesis] error: session spill vault boot restore failed (dir=${spill_dir}): ${err}')
		[]contracts.SessionSpillRecord{}
	}
	mut boot_prefix_hashes := []u64{}
	for rec in restored_sessions {
		for h in rec.block_hashes {
			boot_prefix_hashes << h
		}
	}
	warmed_prefixes := disk.replay_harness_prefixes_on_boot(boot_prefix_hashes)
	if restored_sessions.len > 0 || warmed_prefixes > 0 {
		println('[engine-synthesis] boot prefix restore: sessions=${restored_sessions.len} warmed_pages=${warmed_prefixes}')
	}
	spill_vault_ptr := &spill_vault
	disk_ptr := &disk
	pt.set_ram_budget_mb(cfg.sysmem_kv_mb)
	pt.attach_disk_tier(disk_ptr)
	pt.set_sealkv_tail_pages(cfg.sealkv_tail_pages)
	pt.set_cow_snapshots(cfg.cow_snapshots)
	pt.apply_kv_policy_config(cfg)

	mut nvml_probe := &telemetry.NvmlProbe{}
	if !nvml_probe.init(0) {
		nvml_reason := nvml_probe.sample().gated_reason
		reason := if nvml_reason.len > 0 { nvml_reason } else { 'unknown' }
		hint := if reason == 'desktop_safe' { ' (set ESV_ENABLE_NVML=1 to override)' } else { '' }
		eprintln('[engine-synthesis] info: NVML unavailable for /v1/vram probe on device 0 (reason=${reason})${hint}')
	}
	mut ecu := &telemetry.AdaptiveEcu{
		mode: telemetry.parse_power_mode(cfg.power_mode)
	}
	n_heat_layers := if opts.model != unsafe { nil } && opts.model.layers.len > 0 {
		opts.model.layers.len
	} else {
		48
	}
	n_heat_experts := if opts.model != unsafe { nil } && opts.model.manifest.cfg.num_experts > 0 {
		opts.model.manifest.cfg.num_experts
	} else {
		128
	}
	mut expert_heat_val := telemetry.new_expert_heat_tracker(n_heat_layers, n_heat_experts)
	mut expert_heat := &expert_heat_val
	mut expert_heat_map_val := telemetry.new_expert_heatmap(n_heat_layers, n_heat_experts)
	mut expert_heat_map := &expert_heat_map_val
	mut kernel_watchdog := &telemetry.KernelCoverageWatchdog{}
	guest_guard_val := scheduler.new_guest_mode_guard(contracts.guest_mode_max_spill_bytes)
	mut guest_guard := &scheduler.GuestModeGuard{
		max_spill_bytes: guest_guard_val.max_spill_bytes
		active:          guest_guard_val.active
		spilled_bytes:   guest_guard_val.spilled_bytes
		slices:          guest_guard_val.slices
	}
	mut buf_pool := infra.new_server_buffer_pool()
	mut cancel_pipe := infra.new_cancel_pipe()
	mut tenant_quotas := security.new_multi_key_quota_registry()
	raw_tq := opts.auth_cfg.tenant_quotas_raw.trim_space()
	if raw_tq.len > 0 {
		parsed_tq := parse_tenant_quotas_env(raw_tq) or {
			panic('[engine-synthesis] invalid tenant_quotas_raw: ${err.msg()}')
		}
		for q in parsed_tq {
			tenant_quotas.register_key(q)
		}
	}
	mut scoped_auth := opts.scoped_auth
	if !scoped_auth.is_configured() {
		raw_sk := opts.auth_cfg.scoped_api_keys_raw.trim_space()
		if raw_sk.len > 0 {
			scoped_auth = parse_scoped_api_keys_env(raw_sk) or {
				panic('[engine-synthesis] invalid scoped_api_keys_raw: ${err.msg()}')
			}
		}
	}
	mut lane_admission := infra.new_lane_admission_controller()
	lane_cap := u64(if cfg.max_batch_size > 0 { cfg.max_batch_size * 4 } else { 32 })
	lane_admission.configure_lane('inference', lane_cap, false)

	mut sched := scheduler.new_scheduler(cfg_store, store_ptr, pt)
	kv_codec_salt := if opts.cache_mode.len > 0 {
		'${cfg.kv_codec}:${opts.cache_mode}'
	} else {
		cfg.kv_codec
	}
	sched.radix_tree.set_cache_salt(ns_hash, cfg.lora_spec, kv_codec_salt)
	if vocab_strs.len > 0 {
		sched.set_digit_vocab_map(scheduler.build_digit_vocab_map_from_vocab_strs(vocab_strs))
	}
	sched.gdn_milestones.attach_disk_tier(disk_ptr)
	if opts.model != unsafe { nil } {
		// Registry 1.3b: clamp pure-prefill batch rows to the named streams
		// band capacity the model reports (0 = unset keeps legacy behavior).
		sched.set_streams_row_cap(opts.model.streams_row_capacity())
		mdl_mtp := opts.model
		sched.on_mtp_desync_skips = fn [mdl_mtp] () u64 {
			return mdl_mtp.mtp_desync_skips()
		}
		if !opts.dry_run {
			mut mdl_ms := opts.model
			gdn_b, ple_b := mdl_ms.gdn_milestone_bytes()
			if gdn_b > 0 || ple_b > 0 {
				snap_fn := fn [mut mdl_ms] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
					return mdl_ms.snapshot_slot_milestone(slot, gdn_dst, ple_dst)!
				}
				rest_fn := fn [mut mdl_ms, mut kernel_watchdog] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
					kernel_watchdog.record_disk_restore()
					mdl_ms.restore_slot_milestone(slot, gdn_src, ple_src, hist, photon_len)!
				}
				per_slot_bytes := gdn_b + ple_b
				mut ms_slots := 16
				if cfg.sysmem_recurrent_mb > 0 && per_slot_bytes > 0 {
					budget_b := u64(cfg.sysmem_recurrent_mb) * 1024 * 1024
					calc := int(budget_b / per_slot_bytes)
					if calc > ms_slots {
						ms_slots = if calc > 2048 { 2048 } else { calc }
					}
				}
				sched.set_milestone_hooks(snap_fn, rest_fn, ms_slots, gdn_b, ple_b)
				sched.gdn_milestones.attach_disk_tier(disk_ptr)
				if mdl_ms.active_arch.family == .nemochonk {
					mut mdl_pg := opts.model
					cap_pg_fn := fn [mut mdl_pg] (slot int, page_ids []int, page_size int) ! {
						mdl_pg.capture_nc_prefix_pages(slot, page_ids, page_size)!
					}
					rest_pg_fn := fn [mut mdl_pg] (slot int, page_ids []int, page_size int) ! {
						mdl_pg.restore_nc_prefix_pages(slot, page_ids, page_size)!
					}
					sched.set_prefix_page_hooks(cap_pg_fn, rest_pg_fn)
				}
			}
			if mdl_ms.active_arch.family == .nemochonk && pt != unsafe { nil } {
				mut mdl_pg := opts.model
				pt.on_free_page = fn [mut mdl_pg] (pid int) {
					mdl_pg.evict_nc_kv_page(pid)
				}
			}
			mut mdl_io := opts.model
			exp_fn := fn [mut mdl_io] (pid int) ![]u8 {
				return mdl_io.export_kv_page_bytes(pid)!
			}
			imp_fn := fn [mut mdl_io, mut kernel_watchdog] (pid int, data []u8) ! {
				kernel_watchdog.record_disk_restore()
				mdl_io.import_kv_page_bytes(pid, data)!
			}
			sched.set_kv_page_io_hooks(exp_fn, imp_fn)
			// Host-KV async stage hooks are only valid for model families whose
			// page restore path uses the staged device buffer. NemoChonk DSA pages
			// use the slice import path and reject these hooks, so leave them
			// uninstalled there (the scheduler then uses the synchronous restore).
			if opts.model.active_arch.family != .nemochonk {
				mut mdl_host := opts.model
				host_prep_fn := fn [mut mdl_host] () !scheduler.HostKvStage {
					dev, stream := mdl_host.host_kv_page_stage_prepare()!
					return scheduler.HostKvStage{
						dev:    dev
						stream: stream
					}
				}
				host_fin_fn := fn [mut mdl_host] (pid int, nbytes u64) ! {
					mdl_host.host_kv_page_stage_finish(pid, nbytes)!
				}
				sched.set_kv_host_stage_hooks(host_prep_fn, host_fin_fn)
			}
		}
	}
	mut tel_bus := infra.new_telemetry_snapshot_bus()
	mut sched_ptr := &sched
	mut draft_windows_val := &scheduler.DraftWindowRuntime(unsafe { nil })
	if opts.model != unsafe { nil } {
		if dw := scheduler.new_draft_window_runtime_with_cuda(opts.model, &cfg, sched.gdn_mgr.max_slots,
			scheduler.gpu_is_cuda_enabled()) {
			draft_windows_val = dw
			fwd_state.draft_windows = draft_windows_val
		} else {
			eprintln('[engine-synthesis] warning: draft window pool unavailable: ${err.msg()}')
		}
	}
	mut admin_st := admin.new_admin_handler(nvml_probe, ecu, expert_heat, expert_heat_map,
		kernel_watchdog)
	admin_st.slot_save_base_dir = disk_dir
	if f := opts.forward_fn {
		sched.set_forward_fn(f)
	} else if opts.model != unsafe { nil } {
		mut mdl := opts.model
		mut pt_ref := &pt
		is_dry := opts.dry_run
		// R-9: the forward path reads the LIVE config instead of the boot-time copy.
		// Capturing the store by reference (not the snapshot) keeps every knob change
		// made through ConfigStore.update_knobs -- zero restart -- visible to the next
		// forward boundary, while each invocation still runs against one coherent
		// snapshot taken at its own top (I2: knobs never tear mid-step).
		cs_ref := &cfg_store
		mut sched_ref_fwd := sched_ptr
		fwd := build_single_forward_fn(mdl, mut pt_ref, sched_ref_fwd, fwd_state, metrics_ptr, kernel_watchdog, expert_heat, expert_heat_map, admin_st, cancel_pipe, cs_ref, is_dry, stop_ids, tok_ref, vocab_strs, vocab_sig, vocab_trie)
		sched.set_forward_fn(fwd)
		fwd_batch := build_batch_forward_fn(mdl, mut pt_ref, sched_ptr, fwd_state, kernel_watchdog, expert_heat, expert_heat_map, metrics_ptr, tel_bus, disk_ptr, cancel_pipe, cs_ref, is_dry, stop_ids, tok_ref, fwd)
		sched.set_forward_batch_fn(fwd_batch)
	}
	mut security_st := security.new_auth_security_state(opts.auth_cfg, scoped_auth, opts.token_store,
		opts.cidr_rules, opts.trusted_proxies, opts.cookie_secure, compaction_secret,
		opts.transport_cfg.rate_limit_rps)
	security_st.cookie_signer = cookie_signer
	eph_ref := kv_codecs.new_ephemeral_run_cache(u64(64 * 1024 * 1024), 300)
	icc_raw := kv_codecs.new_idle_compact_continuation()
	icc_ref := &IdleCompactContinuationAdapter{
		inner: &kv_codecs.IdleCompactContinuation{
			...icc_raw
		}
	}
	tcal_raw := kv_codecs.new_bounded_token_calibration_tracker(256)
	tcal_ref := &kv_codecs.BoundedTokenCalibrationTracker{
		...tcal_raw
	}
	wm_raw := kv_codecs.new_bounded_watermark_tracker(256)
	wm_ref := &kv_codecs.BoundedWatermarkTracker{
		...wm_raw
	}
	mut sec_ports := &SecurityPortBoxes{
		eph:  contracts.EphemeralRunCachePort(eph_ref)
		icc:  contracts.IdleCompactContinuationPort(icc_ref)
		tcal: contracts.TokenCalibrationPort(tcal_ref)
		wm:   contracts.WatermarkTrackerPort(wm_ref)
	}
	security_st.ephemeral_cache = &sec_ports.eph
	security_st.idle_compactions = &sec_ports.icc
	security_st.token_calibrator = &sec_ports.tcal
	security_st.watermark_tracker = &sec_ports.wm
	mut infra_st := infra.new_server_infra_state(opts.log_cfg, opts.transport_cfg, opts.tool_cfg,
		opts.req_logger)
	infra_st.buf_pool = buf_pool
	infra_st.cancel_pipe = cancel_pipe
	infra_st.lane_admission = lane_admission
	infra_st.tel_bus = tel_bus
	mut dw_ref := draft_windows_val
	infra_st.draft_windows_close_fn = fn [mut dw_ref] () {
		if dw_ref != unsafe { nil } {
			dw_ref.close()
		}
	}
	infra_st.metrics = metrics_ptr
	infra_st.kernel_watchdog = kernel_watchdog
	infra_st.expert_heat = expert_heat
	infra_st.nvml_probe = nvml_probe
	infra_st.ecu = ecu
	infra_st.scoped_auth = scoped_auth
	infra_st.cidr_rules = opts.cidr_rules.clone()
	infra_st.trusted_proxies = opts.trusted_proxies.clone()
	infra_st.tenant_quotas = tenant_quotas
	infra_st.compaction_secret = compaction_secret.clone()
	infra_st.owner_mode = opts.sched_owner_mode
	infra_st.tok = tok_opt
	infra_st.vocab_strs = vocab_strs
	infra_st.vocab_sig = vocab_sig
	infra_st.vocab_trie = vocab_trie_port
	infra_st.loop_breaker = loop_breaker_val
	infra_st.stop_ids = stop_ids
	infra_st.cfg_store = &cfg_store
	mut img_st := image_routes.new_image_routes_handler(opts.image_opts, opts.skills_cfg)
	img_st.infra_st = infra_st
	img_st.image_state.free_disk_bytes_fn = fn (dir string) u64 {
		gib := telemetry.probe_nvme_free_gib(dir)
		if gib <= 0.0 {
			return 0
		}
		return u64(gib * f64(u64(1) << 30))
	}
	mut pa_st := img_st.prompt_assist_st
	mut img_ref := img_st
	mut agent_st := &image_agent.ImageAgentRouteState{
		infra_st:               infra_st
		agent_overrides:        img_st.agent_overrides
		agent_steering:         img_st.agent_steering
		agent_skills_lk:        img_st.agent_skills_lk
		upstream_breaker:       img_st.upstream_breaker
		skills_cfg:             opts.skills_cfg
		blob_offload_dir:       cfg.image_agent_blob_offload_dir
		neural_subject_mask_fn: fn [mut img_ref] (rgba []u8, w int, h int) ![]u8 {
			return image_routes.try_neural_subject_mask(mut img_ref, rgba, w, h)
		}
	}
	mut wt_st := web_tools.new_web_tools_state()
	mut oai_st := openai.new_openai_protocol_state()
	mut anth_st := &anthropic.AnthropicCtx{}
	mut bm_val := infra.new_branch_readout_memo(infra.default_branch_memo_cap)
	bind_heap_component_callbacks(mut security_st, mut infra_st, mut admin_st, mut img_st, mut agent_st,
		mut pa_st, mut wt_st, mut oai_st, mut anth_st, mut cfg_store, mut pt, mut sched_ptr,
		mut metrics_ptr, mut fwd_state, mut guest_guard, mut bm_val, ns_hash, opts, tok_opt,
		vocab_strs, vocab_trie_ref, opts.sched_owner_mode)
	mut gg_bind := guest_guard
	mut h_ret := Handler{
		cfg_store:             &cfg_store
		sched:                 sched_ptr
		security_st:           security_st
		infra_st:              infra_st
		image_st:              img_st
		image_agent_st:        agent_st
		prompt_assist_st:      pa_st
		admin_st:              admin_st
		web_tools_st:          wt_st
		openai_st:             oai_st
		anthropic_st:          anth_st
		pt:                    pt
		spill_vault:           spill_vault_ptr
		has_disk:              disk_ptr != unsafe { nil }
		guest_guard_active_fn: fn [gg_bind] () bool {
			return gg_bind != unsafe { nil } && gg_bind.active
		}
		tok:                   tok_opt
		vocab_strs:            vocab_strs
		vocab_sig:             vocab_sig
		loop_breaker:          loop_breaker_val
		draft_windows:         draft_windows_val
		stop_ids:              stop_ids
		opts:                  opts
		metrics:               metrics_ptr
		fwd_state:             fwd_state
		s1_idem:               oai_st.s1_idem
		namespace_hash:        ns_hash
		recent_reqs:           []infra.RecentRequestEntry{}
		answer_now:            infra_st.answer_now
		branch_memo:           bm_val
		poll_cache:            admin.new_admin_poll_cache()
	}
	h_ret.admin_st.has_disk = h_ret.has_disk
	if opts.gpu_health != unsafe { nil } {
		metrics_ptr.gpu_health = opts.gpu_health
	}
	// Configure Boehm GC heap hygiene (free_space_divisor=3, force_unmap_on_gcollect=1) once at startup.
	sys.configure_host_gc_hygiene()
	// Prime the telemetry snapshot bus without binding closures to local h_ret.
	h_ret.prime_telemetry_snapshot()
	// R-3 §7.2 seam — the single scheduler-owner thread is constructed and
	// started ONLY when ESV_SCHED_OWNER arms it. Unset (the spine default and
	// the flip-build default until the go packet signs it off) leaves this
	// handler-driven path byte-for-byte compatible with today's behaviour: no
	// thread is spawned, no scheduler mutation moves off the request thread.
	owner_mode := sched_owner_mode_from_opt(opts.sched_owner_mode)
	if owner_mode != .off {
		mut lp := scheduler.new_owner_loop(sched_ptr, owner_mode)
		mut fs_retire := fwd_state
		mut tel_retire := tel_bus
		sched_retire := sched_ptr
		cs_retire := &cfg_store
		lp.set_on_retire(fn [mut fs_retire, mut tel_retire, sched_retire, cs_retire] (retired_id int) {
			fs_retire.mu.@lock()
			fs_retire.jobs.delete(retired_id)
			fs_retire.mu.unlock()
			admin.refresh_telemetry_bus_from_refs(mut tel_retire, sched_retire, cs_retire)
		})
		lp.start()
		h_ret.owner = lp
		h_ret.owner_mode = owner_mode
		println('[engine-synthesis] R-3 scheduler owner loop armed (mode=${owner_mode.mode_str()})')
	}
	return h_ret
}
