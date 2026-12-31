module openai

import config
import contracts
import json2
import math
import net.http
import server.infra
import server.wire
import strings
import sync
import sync.stdatomic
import time
import tokenizer

pub const s1_max_body_bytes = 65536
const s1_max_json_depth = 32
const s1_max_questions = 32
const s1_max_choice_options = 255
const s1_min_choice_options = 2
const s1_min_score_levels = 2
const s1_max_score_levels = 10
const s1_max_question_name_len = 100
const s1_max_extraction_fields = 64
const s1_idem_ttl_sec = i64(86400)
const s1_idem_max_entries = 16384
const s1_idem_max_bytes = 64 * 1024 * 1024
const s1_expose_headers = 'X-Request-Id, X-Upstream-Request-Id, X-TypeSafe-Request-Id, X-System-One-Credits, X-Idempotency-Replayed, X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset, Retry-After, X-System-One-Error-Code, X-System-One-Error-Source, X-ESV-Max-Context-Tokens, X-ESV-Reserved-Pages'

// ===== System One Headers & Error Builders =====

fn s1_apply_common_headers(mut hdr http.Header, req_id string, replayed bool) {
	reset_ts := time.now().unix() + 60
	hdr.set(.cache_control, 'no-store')
	infra.header_set_custom_logged(mut hdr, 'Access-Control-Expose-Headers', s1_expose_headers)
	infra.header_set_custom_logged(mut hdr, 'X-Request-Id', req_id)
	infra.header_set_custom_logged(mut hdr, 'X-System-One-Credits', '0')
	infra.header_set_custom_logged(mut hdr, 'X-RateLimit-Limit', '6000')
	infra.header_set_custom_logged(mut hdr, 'X-RateLimit-Remaining', '5999')
	infra.header_set_custom_logged(mut hdr, 'X-RateLimit-Reset', reset_ts.str())
	if replayed {
		infra.header_set_custom_logged(mut hdr, 'X-Idempotency-Replayed', 'true')
	}
}

fn s1_json_resp(status http.Status, body string, req_id string, replayed bool) http.Response {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	s1_apply_common_headers(mut hdr, req_id, replayed)
	return http.new_response(
		status: status
		header: hdr
		body:   body
	)
}

fn s1_err_resp(status http.Status, code string, msg string, req_id string) http.Response {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	s1_apply_common_headers(mut hdr, req_id, false)
	infra.header_set_custom_logged(mut hdr, 'X-System-One-Error-Code', code)
	infra.header_set_custom_logged(mut hdr, 'X-System-One-Error-Source', 'platform')
	if code == 'request_in_progress' {
		hdr.set(.retry_after, '2')
	}
	body := '{"error":{"code":${wire.jstr(code)},"message":${wire.jstr(msg)},"source":"platform"}}'
	return http.new_response(
		status: status
		header: hdr
		body:   body
	)
}

pub fn is_valid_s1_idempotency_key(k string) bool {
	if k.len == 0 || k.len > 128 || k.trim_space().len == 0 {
		return false
	}
	for b in k.bytes() {
		if b < 0x20 || b > 0x7e {
			return false
		}
	}
	return true
}

pub fn is_valid_s1_question_id(id string) bool {
	if id.len == 0 || id.len > s1_max_question_name_len {
		return false
	}
	for b in id.bytes() {
		ok := (b >= `A` && b <= `Z`) || (b >= `a` && b <= `z`) || (b >= `0` && b <= `9`)
			|| b == `_` || b == `.` || b == `-`
		if !ok {
			return false
		}
	}
	return true
}

pub fn is_supported_s1_model(model_name string, served_name string) bool {
	if model_name == served_name {
		return true
	}
	return model_name in ['clairic', 'jev', 'clef', 'clef-flash', 'decisions', 'decider-v1-1']
}

// ===== System One Model Catalog & Public Config =====

pub fn system_one_models_catalog_json_with_vision(cfg &config.RuntimeConfig, has_vision bool) string {
	served := cfg.served_name
	return '[{"name":${wire.jstr(served)},"displayName":${wire.jstr(served)},"description":"Engine Synthesis V native decision and chat model","pricing":{"inputPerMillion":0,"outputPerMillion":0,"creditsPerRequest":0},"capabilities":{"decisions":true,"extraction":true,"noul":true,"choice":true,"score":true,"vision":${has_vision}},"limits":{"bytes":${s1_max_body_bytes},"maxQuestions":${s1_max_questions},"maxChoiceOptions":${s1_max_choice_options},"minChoiceOptions":${s1_min_choice_options},"minScoreLevels":${s1_min_score_levels},"maxScoreLevels":${s1_max_score_levels},"maxContextTokens":${cfg.max_seq_len}}},{"name":"clairic","displayName":"Clairic","description":"Structured extraction and decision alias backed by Engine Synthesis V","pricing":{"inputPerMillion":0,"outputPerMillion":0,"creditsPerRequest":0},"capabilities":{"decisions":true,"extraction":true,"noul":true,"choice":true,"score":true,"vision":${has_vision}},"limits":{"bytes":${s1_max_body_bytes},"maxQuestions":${s1_max_questions},"maxChoiceOptions":${s1_max_choice_options},"minChoiceOptions":${s1_min_choice_options},"minScoreLevels":${s1_min_score_levels},"maxScoreLevels":${s1_max_score_levels},"maxFields":${s1_max_extraction_fields},"maxContextTokens":${cfg.max_seq_len}}}]'
}

pub fn handle_system_one_config(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .get {
		req_id := next_hex_id(mut ctx, 's1') or {
			return s1_err_resp(.internal_server_error, 'internal_error', 'ID generation failed', '')
		}
		return s1_err_resp(.method_not_allowed, 'method_not_allowed', 'GET required on /api/system-one/config',
			req_id)
	}
	cfg := ctx.cfg_store.snapshot()
	free_pages := ctx.free_kv_pages()
	active_jobs := ctx.metrics_snapshot().active_jobs
	eff_kv := config.total_context_tokens(cfg)
	has_vision := ctx.has_vision_encoder()
	models_json := system_one_models_catalog_json_with_vision(&cfg, has_vision)
	body := '{"name":"engine-synthesis","defaultModel":${wire.jstr(cfg.served_name)},"contract":"typesafe-2026-09-18","ready":true,"models":${models_json},"limits":{"bytes":${s1_max_body_bytes},"maxQuestions":${s1_max_questions},"maxChoiceOptions":${s1_max_choice_options},"minChoiceOptions":${s1_min_choice_options},"minScoreLevels":${s1_min_score_levels},"maxScoreLevels":${s1_max_score_levels},"questionNameLength":${s1_max_question_name_len},"questionNamePattern":"^[A-Za-z0-9_.-]+$","requiresInstructions":true},"concurrency":{"max_slots":${cfg.max_batch_size},"active_jobs":${active_jobs},"total_kv_tokens":${eff_kv},"free_kv_pages":${free_pages}}}'
	return wire.json_resp(.ok, body)
}

// ===== Decision Mode Parsing & Evaluation =====

struct S1ParsedQuestion {
	id           string
	qtype        string
	instructions string
	// noul
	true_crit  string
	false_crit string
	// choice
	opt_names []string
	opt_descs []string
	// score
	levels []string
}

struct S1QuestionEvalResult {
	id           string
	answer_json  string
	input_tokens int
	err_msg      string
}

fn parse_s1_questions(q_any json2.Any) ![]S1ParsedQuestion {
	q_map := match q_any {
		map[string]json2.Any { q_any }
		else { return error('questions must be a JSON object') }
	}
	if q_map.len == 0 {
		return error('questions must contain at least 1 question')
	}
	if q_map.len > s1_max_questions {
		return error('questions exceeds maximum of ${s1_max_questions}')
	}
	mut qids := q_map.keys()
	qids.sort()
	mut out := []S1ParsedQuestion{cap: qids.len}
	for qid in qids {
		if !is_valid_s1_question_id(qid) {
			return error('invalid question ID `${qid}`: must match ^[A-Za-z0-9_.-]+$ and length <= ${s1_max_question_name_len}')
		}
		q_val := q_map[qid] or { return error('missing question `${qid}`') }
		qm := match q_val {
			map[string]json2.Any { q_val }
			else { return error('question `${qid}` must be an object') }
		}
		qtype_any := qm['type'] or { return error('question `${qid}` missing required field `type`') }
		qtype_raw := match qtype_any {
			string { qtype_any }
			else { return error('question `${qid}` field `type` must be a string') }
		}
		qtype := infra.normalize_s1_qtype(qtype_raw)
		if qtype !in ['noul', 'choice', 'score'] {
			return error('question `${qid}` has invalid type `${qtype_raw}` (expected noul, bool, choice, or score)')
		}
		inst_any := qm['instructions'] or {
			return error('question `${qid}` missing required field `instructions`')
		}
		inst := match inst_any {
			string { inst_any }
			else { return error('question `${qid}` field `instructions` must be a string') }
		}
		if inst.trim_space().len == 0 {
			return error('question `${qid}` field `instructions` must be non-empty')
		}
		allowed := match qtype {
			'noul' { ['type', 'instructions', 'criteria'] }
			'choice' { ['type', 'instructions', 'options'] }
			else { ['type', 'instructions', 'levels'] }
		}
		for k, _ in qm {
			if k !in allowed {
				return error('unknown field `${k}` in question `${qid}`')
			}
		}
		match qtype {
			'noul' {
				mut tc := ''
				mut fc := ''
				if crit_any := qm['criteria'] {
					tc, fc = infra.parse_s1_noul_criteria(qid, crit_any)!
				}
				out << S1ParsedQuestion{
					id:           qid
					qtype:        qtype
					instructions: inst
					true_crit:    tc
					false_crit:   fc
				}
			}
			'choice' {
				opts_any := qm['options'] or {
					return error('choice question `${qid}` missing required field `options`')
				}
				mut opt_names := []string{}
				mut opt_descs := []string{}
				match opts_any {
					map[string]json2.Any {
						mut okeys := opts_any.keys()
						okeys.sort()
						for ok in okeys {
							if ok.trim_space().len == 0 {
								return error('choice question `${qid}` contains empty option name')
							}
							ov := opts_any[ok] or { json2.Any('') }
							desc := match ov {
								string { ov }
								else {
									return error('choice question `${qid}` option `${ok}` description must be a string')
								}
							}
							opt_names << ok
							opt_descs << desc
						}
					}
					[]json2.Any {
						mut seen_o := map[string]bool{}
						for item in opts_any {
							oname := match item {
								string { item }
								else {
									return error('choice question `${qid}` option must be a string')
								}
							}
							if oname.trim_space().len == 0 {
								return error('choice question `${qid}` contains empty option name')
							}
							if oname in seen_o {
								return error('choice question `${qid}` contains duplicate option `${oname}`')
							}
							seen_o[oname] = true
							opt_names << oname
							opt_descs << ''
						}
					}
					else {
						return error('choice question `${qid}` field `options` must be an object or array')
					}
				}
				if opt_names.len < s1_min_choice_options || opt_names.len > s1_max_choice_options {
					return error('choice question `${qid}` must have between ${s1_min_choice_options} and ${s1_max_choice_options} options (got ${opt_names.len})')
				}
				out << S1ParsedQuestion{
					id:           qid
					qtype:        qtype
					instructions: inst
					opt_names:    opt_names
					opt_descs:    opt_descs
				}
			}
			else {
				// score
				lv_any := qm['levels'] or {
					return error('score question `${qid}` missing required field `levels`')
				}
				lv_arr := match lv_any {
					[]json2.Any { lv_any }
					else { return error('score question `${qid}` field `levels` must be an array') }
				}
				if lv_arr.len < s1_min_score_levels || lv_arr.len > s1_max_score_levels {
					return error('score question `${qid}` must have between ${s1_min_score_levels} and ${s1_max_score_levels} levels (got ${lv_arr.len})')
				}
				mut levels := []string{cap: lv_arr.len}
				for idx, item in lv_arr {
					levels << infra.parse_s1_score_level_item(qid, idx, item)!
				}
				out << S1ParsedQuestion{
					id:           qid
					qtype:        qtype
					instructions: inst
					levels:       levels
				}
			}
		}
	}
	return out
}

fn is_clean_choice_marker(s string) bool {
	if s.len == 0 || s.len > 4 {
		return false
	}
	for b in s.bytes() {
		if b < 0x21 || b > 0x7e || b == `:` || b == `,` || b == `"` || b == `\\` {
			return false
		}
	}
	return true
}

fn build_choice_markers(mut ctx OpenAiProtocolState, n int) !([]string, []u32) {
	mut markers := []string{cap: n}
	mut tok_ids := []u32{cap: n}
	mut used_ids := map[u32]bool{}
	mut used_strs := map[string]bool{}
	alphabet := 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
	for i := 0; i < alphabet.len && markers.len < n; i++ {
		m := alphabet[i..i + 1]
		ids := ctx.encode_prompt(m)
		if ids.len == 1 && ids[0] !in used_ids {
			used_ids[ids[0]] = true
			used_strs[m] = true
			markers << m
			tok_ids << ids[0]
		}
	}
	// Extended option catalogs (>62 options): select real distinct single-token printable
	// markers from the loaded tokenizer vocabulary — never synthesize arbitrary vocab IDs.
	if markers.len < n && ctx.vocab_strs.len > 0 {
		for tid_i, raw_tok in ctx.vocab_strs {
			if markers.len >= n {
				break
			}
			tid := u32(tid_i)
			if tid in used_ids {
				continue
			}
			if !is_clean_choice_marker(raw_tok) || raw_tok in used_strs {
				continue
			}
			enc := ctx.encode_prompt(raw_tok)
			if enc.len == 1 && enc[0] == tid {
				used_ids[tid] = true
				used_strs[raw_tok] = true
				markers << raw_tok
				tok_ids << tid
			}
		}
	}
	// Fallback for no-tokenizer byte-ID mode (printable ASCII single bytes 0x21..0x7e).
	if markers.len < n && ctx.tok == none {
		for b := u8(0x21); b <= u8(0x7e) && markers.len < n; b++ {
			if b == `:` || b == `,` || b == `"` || b == `\\` {
				continue
			}
			m := [b].bytestr()
			if m in used_strs {
				continue
			}
			ids := ctx.encode_prompt(m)
			if ids.len == 1 && ids[0] !in used_ids {
				used_ids[ids[0]] = true
				used_strs[m] = true
				markers << m
				tok_ids << ids[0]
			}
		}
	}
	if markers.len < n {
		return error('insufficient distinct single-token choice markers in vocabulary (need ${n}, found ${markers.len})')
	}
	return markers, tok_ids
}

pub fn s1_softmax_and_confidence(logits []f32) ([]f64, int, f64) {
	if logits.len == 0 {
		return []f64{}, 0, 0.0
	}
	mut max_l := f64(-1e300)
	mut best_idx := 0
	mut any_finite := false
	for i, l in logits {
		fl := f64(l)
		if math.is_nan(fl) || math.is_inf(fl, 0) {
			continue
		}
		if !any_finite || fl > max_l {
			max_l = fl
			best_idx = i
			any_finite = true
		}
	}
	if !any_finite {
		unif := 1.0 / f64(logits.len)
		return []f64{len: logits.len, init: unif}, 0, 0.0
	}
	mut exps := []f64{cap: logits.len}
	mut sum_exp := 0.0
	for l in logits {
		fl := f64(l)
		e := if math.is_nan(fl) || math.is_inf(fl, 0) {
			0.0
		} else {
			infra.sanitize_f64(math.exp(fl - max_l))
		}
		exps << e
		sum_exp += e
	}
	if sum_exp <= 0.0 || math.is_nan(sum_exp) || math.is_inf(sum_exp, 0) {
		unif := 1.0 / f64(logits.len)
		return []f64{len: logits.len, init: unif}, best_idx, 0.0
	}
	mut probs := []f64{cap: logits.len}
	for e in exps {
		probs << infra.sanitize_f64(e / sum_exp)
	}
	mut p_max := 0.0
	mut p_second := 0.0
	for i, p in probs {
		if i == best_idx {
			p_max = p
		} else if p > p_second {
			p_second = p
		}
	}
	mut conf := infra.sanitize_f64(p_max - p_second)
	if conf < 0.0 {
		conf = 0.0
	} else if conf > 1.0 {
		conf = 1.0
	}
	return probs, best_idx, conf
}

pub fn s1_log_sum_exp(vals []f64) f64 {
	if vals.len == 0 {
		return -1e30
	}
	mut m := f64(-1e300)
	mut any_finite := false
	for v in vals {
		if math.is_nan(v) || math.is_inf(v, 0) {
			continue
		}
		if !any_finite || v > m {
			m = v
			any_finite = true
		}
	}
	if !any_finite {
		return -1e30
	}
	mut s := 0.0
	for v in vals {
		if math.is_nan(v) || math.is_inf(v, 0) {
			continue
		}
		s += infra.sanitize_f64(math.exp(v - m))
	}
	if s <= 0.0 || math.is_nan(s) || math.is_inf(s, 0) {
		return m
	}
	res := m + math.log(s)
	if math.is_nan(res) || math.is_inf(res, 0) {
		return m
	}
	return res
}

fn eval_s1_question(mut ctx OpenAiProtocolState, state string, q &S1ParsedQuestion) S1QuestionEvalResult {
	// Shared state-first prompt layout so RadixTree prefix cache hits 100% of `state`
	// across questions 2..Q in the same request and across repeated requests on `state`.
	mut pb := strings.new_builder(state.len + 256)
	pb.write_string('State:\n')
	pb.write_string(state)
	pb.write_string('\n\nQuestion:\n')
	pb.write_string(q.instructions)
	pb.write_string('\n')

	match q.qtype {
		'noul' {
			if q.true_crit.len > 0 || q.false_crit.len > 0 {
				pb.write_string('Criteria:\n')
				if q.true_crit.len > 0 {
					pb.write_string('true: ${q.true_crit}\n')
				}
				if q.false_crit.len > 0 {
					pb.write_string('false: ${q.false_crit}\n')
				}
			}
			pb.write_string('Answer with Yes or No:')
			prompt := tokenizer.render_chat_prompt([
				tokenizer.ChatMessage{
					role:    'user'
					content: pb.str()
				},
			], []tokenizer.ChatTool{}, false, false, default_chat_template(ctx, ''))

			mut cand_ids := []u32{}
			mut is_yes := []bool{}
			mut seen_t := map[u32]bool{}
			for tok_s in ['Yes', 'yes'] {
				ids := ctx.encode_prompt(tok_s)
				if ids.len > 0 && ids[0] !in seen_t {
					seen_t[ids[0]] = true
					cand_ids << ids[0]
					is_yes << true
				}
			}
			for tok_s in ['No', 'no'] {
				ids := ctx.encode_prompt(tok_s)
				if ids.len > 0 && ids[0] !in seen_t {
					seen_t[ids[0]] = true
					cand_ids << ids[0]
					is_yes << false
				}
			}
			logits, in_toks, _, _ := ctx.run_decision_logits(prompt, cand_ids) or {
				return S1QuestionEvalResult{
					id:      q.id
					err_msg: '${err}'
				}
			}
			mut yes_vals := []f64{}
			mut no_vals := []f64{}
			for i := 0; i < logits.len && i < is_yes.len; i++ {
				if is_yes[i] {
					yes_vals << f64(logits[i])
				} else {
					no_vals << f64(logits[i])
				}
			}
			lse_yes := s1_log_sum_exp(yes_vals)
			lse_no := s1_log_sum_exp(no_vals)
			mx := if lse_yes > lse_no { lse_yes } else { lse_no }
			ey := math.exp(lse_yes - mx)
			en := math.exp(lse_no - mx)
			mut p_true := if ey + en > 0.0 { ey / (ey + en) } else { 0.5 }
			if p_true < 0.0 {
				p_true = 0.0
			} else if p_true > 1.0 {
				p_true = 1.0
			}
			// Per spec: noul answer has NO confidence field.
			diag := infra.s1_diagnostics_json([p_true, 1.0 - p_true], logits)
			return S1QuestionEvalResult{
				id:           q.id
				answer_json:  '{"type":"noul","noul":${p_true:.6f},${diag}}'
				input_tokens: in_toks
			}
		}
		'choice' {
			markers, cand_ids := build_choice_markers(mut ctx, q.opt_names.len) or {
				return S1QuestionEvalResult{
					id:      q.id
					err_msg: '${err}'
				}
			}
			pb.write_string('Options:\n')
			for i, name in q.opt_names {
				if q.opt_descs[i].len > 0 {
					pb.write_string('${markers[i]}: ${name} — ${q.opt_descs[i]}\n')
				} else {
					pb.write_string('${markers[i]}: ${name}\n')
				}
			}
			pb.write_string('Answer with the single marker:')
			prompt := tokenizer.render_chat_prompt([
				tokenizer.ChatMessage{
					role:    'user'
					content: pb.str()
				},
			], []tokenizer.ChatTool{}, false, false, default_chat_template(ctx, ''))

			logits, in_toks, _, _ := ctx.run_decision_logits(prompt, cand_ids) or {
				return S1QuestionEvalResult{
					id:      q.id
					err_msg: '${err}'
				}
			}
			probs, best_idx, conf := s1_softmax_and_confidence(logits)
			mut probs_sb := strings.new_builder(128)
			probs_sb.write_string('{')
			for i, name in q.opt_names {
				if i > 0 {
					probs_sb.write_string(',')
				}
				p := if i < probs.len { probs[i] } else { 0.0 }
				probs_sb.write_string('${wire.jstr(name)}:${p:.6f}')
			}
			probs_sb.write_string('}')
			chosen := if best_idx < q.opt_names.len {
				q.opt_names[best_idx]
			} else {
				q.opt_names[0]
			}
			diag := infra.s1_diagnostics_json(probs, logits)
			return S1QuestionEvalResult{
				id:           q.id
				answer_json:  '{"type":"choice","choice":${wire.jstr(chosen)},"confidence":${conf:.6f},"probabilities":${probs_sb.str()},${diag}}'
				input_tokens: in_toks
			}
		}
		else {
			// score
			pb.write_string('Scale:\n')
			mut cand_ids := []u32{cap: q.levels.len}
			for i, desc in q.levels {
				pb.write_string('${i}: ${desc}\n')
				ids := ctx.encode_prompt('${i}')
				cand_ids << if ids.len > 0 { ids[0] } else { u32(i + 1) }
			}
			pb.write_string('Answer with a single digit from 0 to ${q.levels.len - 1}:')
			prompt := tokenizer.render_chat_prompt([
				tokenizer.ChatMessage{
					role:    'user'
					content: pb.str()
				},
			], []tokenizer.ChatTool{}, false, false, default_chat_template(ctx, ''))

			logits, in_toks, _, _ := ctx.run_decision_logits(prompt, cand_ids) or {
				return S1QuestionEvalResult{
					id:      q.id
					err_msg: '${err}'
				}
			}
			probs, _, conf := s1_softmax_and_confidence(logits)
			mut expected_score := 0.0
			mut probs_sb := strings.new_builder(128)
			mut legend_sb := strings.new_builder(128)
			probs_sb.write_string('{')
			legend_sb.write_string('{')
			for i, desc in q.levels {
				if i > 0 {
					probs_sb.write_string(',')
					legend_sb.write_string(',')
				}
				p := if i < probs.len { probs[i] } else { 0.0 }
				expected_score += f64(i) * p
				probs_sb.write_string('"${i}":${p:.6f}')
				legend_sb.write_string('"${i}":${wire.jstr(desc)}')
			}
			probs_sb.write_string('}')
			legend_sb.write_string('}')
			diag := infra.s1_diagnostics_json(probs, logits)
			return S1QuestionEvalResult{
				id:           q.id
				answer_json:  '{"type":"score","score":${expected_score:.6f},"confidence":${conf:.6f},"probabilities":${probs_sb.str()},"legend":${legend_sb.str()},${diag}}'
				input_tokens: in_toks
			}
		}
	}
}

// ===== Extraction Mode (Clairic `fields`) =====

struct S1ParsedField {
	name        string
	ftype       string
	description string
	decimals    int = -1
	nullable    bool
	enum_vals   []string
	schema_json string
}

fn build_s1_field_schema(fname string, fm map[string]json2.Any) !S1ParsedField {
	ft_any := fm['type'] or { return error('field `${fname}` missing required `type`') }
	ftype := match ft_any {
		string { ft_any }
		else { return error('field `${fname}` `type` must be a string') }
	}
	if ftype !in ['text', 'number', 'boolean', 'date', 'enum', 'array', 'object'] {
		return error('field `${fname}` has unsupported type `${ftype}`')
	}
	desc := if d := fm['description'] {
		match d {
			string { d }
			else { return error('field `${fname}` `description` must be a string') }
		}
	} else {
		''
	}
	mut nullable := false
	if nl := fm['nullable'] {
		match nl {
			bool { nullable = nl }
			else { return error('field `${fname}` `nullable` must be a boolean') }
		}
	}
	mut decimals := -1
	if dec := fm['decimals'] {
		if ftype != 'number' {
			return error('field `${fname}` `decimals` is only valid for number fields')
		}
		match dec {
			int {
				if dec < 0 || dec > 12 {
					return error('field `${fname}` `decimals` must be in 0..12')
				}
				decimals = dec
			}
			f64 {
				if dec < 0.0 || dec > 12.0 || dec - f64(int(dec)) != 0.0 {
					return error('field `${fname}` `decimals` must be an integer in 0..12')
				}
				decimals = int(dec)
			}
			else {
				return error('field `${fname}` `decimals` must be an integer')
			}
		}
	}
	mut enum_vals := []string{}
	json_type := match ftype {
		'text', 'date', 'enum' { 'string' }
		'number' { 'number' }
		'boolean' { 'boolean' }
		'array' { 'array' }
		else { 'object' }
	}
	mut sb := strings.new_builder(128)
	sb.write_string('{')
	if nullable {
		sb.write_string('"type":[${wire.jstr(json_type)},"null"]')
	} else {
		sb.write_string('"type":${wire.jstr(json_type)}')
	}
	if desc.len > 0 {
		sb.write_string(',"description":${wire.jstr(desc)}')
	}
	if ftype == 'date' {
		sb.write_string(',"format":"date"')
	} else if ftype == 'enum' {
		ev_any := fm['values'] or {
			fm['options'] or { return error('enum field `${fname}` requires `values` or `options`') }
		}
		ev_arr := match ev_any {
			[]json2.Any { ev_any }
			else { return error('enum field `${fname}` values must be an array') }
		}
		if ev_arr.len == 0 {
			return error('enum field `${fname}` values must be non-empty')
		}
		mut ev_json := []string{cap: ev_arr.len}
		for item in ev_arr {
			s := match item {
				string { item }
				else { return error('enum field `${fname}` values must be strings') }
			}
			enum_vals << s
			ev_json << wire.jstr(s)
		}
		if nullable {
			ev_json << 'null'
		}
		sb.write_string(',"enum":[${ev_json.join(',')}]')
	} else if ftype == 'array' {
		if items_any := fm['items'] {
			sb.write_string(',"items":${items_any.json_str()}')
		}
	} else if ftype == 'object' {
		if props_any := fm['properties'] {
			sb.write_string(',"properties":${props_any.json_str()}')
		} else if sub_fields := fm['fields'] {
			sb.write_string(',"properties":${sub_fields.json_str()}')
		}
	}
	sb.write_string('}')
	return S1ParsedField{
		name:        fname
		ftype:       ftype
		description: desc
		decimals:    decimals
		nullable:    nullable
		enum_vals:   enum_vals
		schema_json: sb.str()
	}
}

pub fn parse_s1_fields(f_any json2.Any) ![]S1ParsedField {
	f_map := match f_any {
		map[string]json2.Any { f_any }
		else { return error('fields must be a JSON object') }
	}
	if f_map.len == 0 {
		return error('fields must contain at least 1 field')
	}
	if f_map.len > s1_max_extraction_fields {
		return error('fields exceeds maximum of ${s1_max_extraction_fields}')
	}
	mut fnames := f_map.keys()
	fnames.sort()
	mut out := []S1ParsedField{cap: fnames.len}
	for fname in fnames {
		if fname.trim_space().len == 0 {
			return error('field name must be non-empty')
		}
		fv := f_map[fname] or { return error('missing field `${fname}`') }
		fm := match fv {
			map[string]json2.Any { fv }
			else { return error('field `${fname}` definition must be an object') }
		}
		out << build_s1_field_schema(fname, fm)!
	}
	return out
}

pub fn extract_json_object_text(raw string) string {
	mut trimmed := raw.trim_space()
	if trimmed.starts_with('```') {
		after_open := trimmed[3..]
		nl_idx := after_open.index_u8(`\n`)
		if nl_idx >= 0 {
			header := after_open[..nl_idx].trim_space().to_lower()
			if header.len == 0 || header == 'json' {
				trimmed = after_open[nl_idx + 1..].trim_space()
				if trimmed.ends_with('```') {
					trimmed = trimmed[..trimmed.len - 3].trim_space()
				}
			}
		} else {
			has_close := after_open.ends_with('```')
			cand := if has_close { after_open[..after_open.len - 3] } else { after_open }
			is_json_hdr := cand.len >= 4 && (cand[0] | 0x20) == `j` && (cand[1] | 0x20) == `s`
				&& (cand[2] | 0x20) == `o` && (cand[3] | 0x20) == `n`
				&& (cand.len == 4 || cand[4] in [` `, `\t`, `{`])
			if is_json_hdr {
				trimmed = cand[4..].trim_space()
			} else {
				rest := cand.trim_space()
				if rest.len == 0 || rest.starts_with('{') {
					trimmed = rest
				}
			}
		}
	}
	if trimmed.starts_with('{') && trimmed.ends_with('}') {
		return trimmed
	}
	start := trimmed.index('{') or { return trimmed }
	end := trimmed.last_index('}') or { return trimmed }
	if end > start {
		return trimmed[start..end + 1]
	}
	return trimmed
}

pub fn format_rounded_number(val f64, decimals int) string {
	clean := infra.sanitize_f64(val)
	if decimals < 0 {
		return '${clean}'
	}
	d := if decimals > 12 { 12 } else { decimals }
	scale := math.pow10(d)
	rounded := infra.sanitize_f64(math.round(clean * scale) / scale)
	if d == 0 {
		return '${i64(rounded)}'
	}
	mut s := match d {
		1 { '${rounded:.1f}' }
		2 { '${rounded:.2f}' }
		3 { '${rounded:.3f}' }
		4 { '${rounded:.4f}' }
		5 { '${rounded:.5f}' }
		6 { '${rounded:.6f}' }
		7 { '${rounded:.7f}' }
		8 { '${rounded:.8f}' }
		9 { '${rounded:.9f}' }
		10 { '${rounded:.10f}' }
		11 { '${rounded:.11f}' }
		else { '${rounded:.12f}' }
	}
	// Avoid -0.00
	if rounded == 0.0 && s.starts_with('-') {
		s = s[1..]
	}
	return s
}

fn s1_default_field_json(f S1ParsedField) string {
	if f.nullable {
		return 'null'
	}
	return match f.ftype {
		'number' {
			if f.decimals >= 0 {
				format_rounded_number(0.0, f.decimals)
			} else {
				'0'
			}
		}
		'boolean' {
			'false'
		}
		'enum' {
			if f.enum_vals.len > 0 {
				wire.jstr(f.enum_vals[0])
			} else {
				'""'
			}
		}
		'array' {
			'[]'
		}
		'object' {
			'{}'
		}
		else {
			'""'
		}
	}
}

pub fn coerce_s1_extracted_fields(raw_text string, fields []S1ParsedField) string {
	json_txt := extract_json_object_text(raw_text)
	parsed := if dec := json2.decode[json2.Any](json_txt) {
		match dec {
			map[string]json2.Any { dec }
			else { map[string]json2.Any{} }
		}
	} else {
		map[string]json2.Any{}
	}
	mut sb := strings.new_builder(256)
	sb.write_string('{')
	for i, f in fields {
		if i > 0 {
			sb.write_string(',')
		}
		sb.write_string('${wire.jstr(f.name)}:')
		if val := parsed[f.name] {
			if val is json2.Null {
				sb.write_string(s1_default_field_json(f))
				continue
			}
			match f.ftype {
				'number' {
					num_val := match val {
						f64 { val }
						int { f64(val) }
						string { val.trim_space().f64() }
						else { val.f64() }
					}
					if math.is_nan(num_val) || math.is_inf(num_val, 0) {
						sb.write_string(s1_default_field_json(f))
					} else if f.decimals >= 0 {
						sb.write_string(format_rounded_number(num_val, f.decimals))
					} else {
						sb.write_string('${num_val}')
					}
				}
				'boolean' {
					bval := match val {
						bool { val }
						string { val.trim_space().to_lower() == 'true' }
						else { val.bool() }
					}
					sb.write_string(if bval { 'true' } else { 'false' })
				}
				'enum' {
					sval := match val {
						string { val }
						else { val.str() }
					}
					if f.enum_vals.len == 0 || sval in f.enum_vals {
						sb.write_string(wire.jstr(sval))
					} else {
						low := sval.trim_space().to_lower()
						mut matched := ''
						for ev in f.enum_vals {
							if ev.trim_space().to_lower() == low {
								matched = ev
								break
							}
						}
						if matched.len > 0 {
							sb.write_string(wire.jstr(matched))
						} else {
							sb.write_string(s1_default_field_json(f))
						}
					}
				}
				'text', 'date' {
					sval := match val {
						string { val }
						else { val.str() }
					}
					sb.write_string(wire.jstr(sval))
				}
				else {
					sb.write_string(val.json_str())
				}
			}
		} else {
			sb.write_string(s1_default_field_json(f))
		}
	}
	sb.write_string('}')
	return sb.str()
}

// ===== Main System One Endpoints: POST /v1/systemone, /evaluate, /v1/extraction, /extraction =====

pub fn handle_system_one(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	return handle_system_one_mode(mut ctx, req, false)
}

pub fn handle_system_one_extraction(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	return handle_system_one_mode(mut ctx, req, true)
}

fn handle_system_one_mode(mut ctx OpenAiProtocolState, req http.Request, extraction_only bool) http.Response {
	incoming_req_id := infra.header_get_custom_opt(req.header, 'X-Request-Id').trim_space()
	mut valid_req_id := incoming_req_id.len > 0 && incoming_req_id.len <= 128
	if valid_req_id {
		for b in incoming_req_id.bytes() {
			if b <= 0x20 || b > 0x7e {
				valid_req_id = false
				break
			}
		}
	}
	req_id := if valid_req_id {
		incoming_req_id
	} else {
		next_hex_id(mut ctx, 's1') or {
			return s1_err_resp(.internal_server_error, 'internal_error', 'ID generation failed', '')
		}
	}
	endpoint_name := if extraction_only { 'extraction' } else { 'System One' }
	if req.method != .post {
		return s1_err_resp(.method_not_allowed, 'method_not_allowed', 'POST required on ${endpoint_name} endpoint',
			req_id)
	}
	ct_raw := wire.header_get_opt(req.header, .content_type)
	ct := ct_raw.to_lower().all_before(';').trim_space()
	if ct != 'application/json' {
		return s1_err_resp(.unsupported_media_type, 'unsupported_media_type', 'Content-Type must be application/json',
			req_id)
	}
	if req.data.len > s1_max_body_bytes {
		return s1_err_resp(.request_entity_too_large, 'request_too_large', 'Request body exceeds maximum size of ${s1_max_body_bytes} bytes',
			req_id)
	}

	// Validate Idempotency-Key header if present.
	mut has_idem := false
	mut idem_key := ''
	if ik := req.header.get_custom('Idempotency-Key') {
		has_idem = true
		if !is_valid_s1_idempotency_key(ik) {
			return s1_err_resp(.unprocessable_entity, 'invalid_idempotency_key', 'Idempotency-Key must be 1..128 printable ASCII characters',
				req_id)
		}
		idem_key = ik
	}

	// Strict JSON pre-validation (syntax, duplicate keys incl. \uXXXX, depth <= 32, finite numbers).
	validate_system_one_json(req.data) or {
		return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Invalid JSON: ${err}',
			req_id)
	}
	decoded := json2.decode[json2.Any](req.data) or {
		return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Invalid JSON body', req_id)
	}
	req_map := match decoded {
		map[string]json2.Any { decoded }
		else {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Request body must be a JSON object',
				req_id)
		}
	}

	// Enforce explicit top-level JSON key allowlist (fail closed).
	mut req_keys := req_map.keys()
	req_keys.sort()
	for k in req_keys {
		if extraction_only && k == 'questions' {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Field `questions` is not allowed on extraction endpoint',
				req_id)
		}
		if k !in ['model', 'state', 'fields', 'questions', 'images', 'reference_date', 'options'] {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Unknown field `${truncate_s1_key(k)}`',
				req_id)
		}
	}

	// Validate full request schema BEFORE claiming the Idempotency-Key so invalid
	// requests never poison an idempotency key for 24h.
	cfg := ctx.cfg_store.snapshot()
	mut actual_model := cfg.served_name
	if mo := req_map['model'] {
		match mo {
			string {
				if mo.trim_space().len == 0 {
					return s1_err_resp(.unprocessable_entity, 'invalid_request', '`model` must be a non-empty string',
						req_id)
				}
				model_ok := if extraction_only {
					mo == cfg.served_name || mo == 'clairic'
				} else {
					is_supported_s1_model(mo, cfg.served_name)
				}
				if !model_ok {
					return s1_err_resp(.unprocessable_entity, 'unsupported_model', 'Unsupported model `${mo}`',
						req_id)
				}
				actual_model = mo
			}
			json2.Null {}
			else {
				return s1_err_resp(.unprocessable_entity, 'invalid_request', '`model` must be a string',
					req_id)
			}
		}
	}

	// Reject non-empty images on text-only model.
	if imgs := req_map['images'] {
		match imgs {
			[]json2.Any {
				if imgs.len > 0 {
					return s1_err_resp(.unprocessable_entity, 'invalid_request', 'images are not supported on text-only models',
						req_id)
				}
			}
			json2.Null {}
			else {
				return s1_err_resp(.unprocessable_entity, 'invalid_request', '`images` must be an array',
					req_id)
			}
		}
	}

	// Validate state.
	state_any := req_map['state'] or {
		return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Missing required field `state`',
			req_id)
	}
	state := infra.parse_s1_state_any(state_any) or {
		return s1_err_resp(.unprocessable_entity, 'invalid_request', '${err}', req_id)
	}
	if state.trim_space().len == 0 {
		return s1_err_resp(.unprocessable_entity, 'invalid_request', '`state` must be a non-empty string',
			req_id)
	}

	// Exactly one of `questions` or `fields` must be provided.
	mut has_questions := false
	if qv := req_map['questions'] {
		if !(qv is json2.Null) {
			has_questions = true
		}
	}
	mut has_fields := false
	if fv := req_map['fields'] {
		if !(fv is json2.Null) {
			has_fields = true
		}
	}
	if extraction_only {
		if has_questions {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Field `questions` is not allowed on extraction endpoint',
				req_id)
		}
		if !has_fields {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Missing required field `fields`',
				req_id)
		}
	} else if (has_questions && has_fields) || (!has_questions && !has_fields) {
		return s1_err_resp(.unprocessable_entity, 'invalid_request', 'Exactly one of `questions` or `fields` must be provided',
			req_id)
	}

	mut parsed_questions := []S1ParsedQuestion{}
	mut parsed_fields := []S1ParsedField{}
	mut ref_date := ''
	if has_questions {
		parsed_questions = parse_s1_questions(req_map['questions'] or { json2.Any('') }) or {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', '${err}', req_id)
		}
	} else {
		if actual_model != cfg.served_name && actual_model != 'clairic' {
			return s1_err_resp(.unprocessable_entity, 'unsupported_model', 'Unsupported model `${actual_model}`',
				req_id)
		}
		parsed_fields = parse_s1_fields(req_map['fields'] or { json2.Any('') }) or {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', '${err}', req_id)
		}
		if rd := req_map['reference_date'] {
			if rd is string {
				if !is_valid_s1_reference_date(rd) {
					return s1_err_resp(.unprocessable_entity, 'invalid_request', '`reference_date` must be a valid ISO-8601 date or timestamp',
						req_id)
				}
				ref_date = rd
			} else if rd !is json2.Null {
				return s1_err_resp(.unprocessable_entity, 'invalid_request', '`reference_date` must be a string',
					req_id)
			}
		}
		if opts_any := req_map['options'] {
			validate_s1_options(opts_any) or {
				return s1_err_resp(.unprocessable_entity, 'invalid_request', '${err}',
					req_id)
			}
		}
	}

	// Check 24h Idempotency Store only after schema validation passes.
	canonical_body := req.data.trim_space()
	if has_idem && ctx.s1_idem != unsafe { nil } {
		outcome := ctx.s1_idem.begin(idem_key, canonical_body, req_id)
		match outcome.action {
			.replay {
				st := http.status_from_int(outcome.status_code)
				return s1_json_resp(st, outcome.body, outcome.request_id, true)
			}
			.in_progress {
				return s1_err_resp(.conflict, 'request_in_progress', 'A request with this Idempotency-Key is currently in progress',
					req_id)
			}
			.conflict {
				return s1_err_resp(.conflict, 'idempotency_conflict', 'Idempotency-Key was already used with a different request payload',
					req_id)
			}
			.failed {
				return s1_err_resp(.conflict, 'idempotency_failed', 'Previous request with this Idempotency-Key failed',
					req_id)
			}
			.proceed {}
		}
	}

	mut idem_finalized := false
	defer {
		if has_idem && !idem_finalized && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.fail(idem_key)
		}
	}

	// ===== Decision Mode (`questions`) =====
	if has_questions {
		questions := parsed_questions
		mut results := []S1QuestionEvalResult{len: questions.len}
		// Evaluate question 0 first so RadixTree caches the shared `state` prefix.
		results[0] = eval_s1_question(mut ctx, state, &questions[0])
		// Bounded worker pool matching openai_decisions.v: spawn at most min(max_batch_size, 32) workers once.
		if questions.len > 1 && results[0].err_msg.len == 0 {
			mut batch_cap := cfg.max_batch_size
			if batch_cap <= 0 || batch_cap > oai_dec_max_parallel {
				batch_cap = oai_dec_max_parallel
			}
			rem := questions.len - 1
			n_workers := if rem < batch_cap { rem } else { batch_cap }
			jobs := chan int{cap: rem}
			for i := 1; i < questions.len; i++ {
				jobs <- i
			}
			jobs.close()
			mut abort_box := &WorkerAbortFlag{}
			mut wg := sync.new_waitgroup()
			wg.add(n_workers)
			mut ctx_ptr := &ctx
			for _ in 0 .. n_workers {
				spawn fn [mut ctx_ptr, state, questions, mut abort_box] (job_ch chan int, mut out_arr []S1QuestionEvalResult, mut w &sync.WaitGroup) {
					defer {
						w.done()
					}
					for {
						if stdatomic.load_i64(&abort_box.flag) != 0 {
							break
						}
						idx := <-job_ch or { break }
						if stdatomic.load_i64(&abort_box.flag) != 0 {
							break
						}
						r := eval_s1_question(mut ctx_ptr, state, &questions[idx])
						out_arr[idx] = r
						if r.err_msg.len > 0 {
							stdatomic.store_i64(&abort_box.flag, 1)
							break
						}
					}
				}(jobs, mut results, mut wg)
			}
			wg.wait()
		}
		mut total_in := 0
		mut ans_sb := strings.new_builder(256)
		ans_sb.write_string('{')
		for i, r in results {
			if r.err_msg.len > 0 {
				is_transient := r.err_msg.contains('overloaded') || r.err_msg.contains('error')
					|| r.err_msg.contains('fault') || r.err_msg.contains('cancelled')
				if is_transient && has_idem && ctx.s1_idem != unsafe { nil } {
					ctx.s1_idem.release(idem_key)
					idem_finalized = true
				}
				if r.err_msg.contains('overloaded') {
					return s1_err_resp(.service_unavailable, 'overloaded', 'Scheduler capacity exceeded',
						req_id)
				}
				return s1_err_resp(.internal_server_error, 'internal_error', 'Decision evaluation failed for `${r.id}`: ${r.err_msg}',
					req_id)
			}
			total_in += r.input_tokens
			if i > 0 {
				ans_sb.write_string(',')
			}
			ans_sb.write_string('${wire.jstr(r.id)}:${r.answer_json}')
		}
		ans_sb.write_string('}')
		body := '{"model":${wire.jstr(actual_model)},"answers":${ans_sb.str()},"usage":{"input_tokens":${total_in},"output_tokens":0}}'
		if has_idem && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.complete(idem_key, 200, body, req_id)
			idem_finalized = true
		}
		budget := ctx.compute_budget_for_request(total_in, &contracts.SamplerParams{ max_tokens: 1 },
			false, &infra.RequestForwardExtras{
				is_decision_only: true
				request_id:       req_id
			})
		return with_openai_budget_headers(s1_json_resp(.ok, body, req_id, false), budget)
	}

	// ===== Extraction Mode (`fields`, Clairic) =====
	fields := parsed_fields

	// Build strict JSON Schema for constrained extraction.
	mut props_sb := strings.new_builder(256)
	mut req_fields_json := []string{cap: fields.len}
	props_sb.write_string('{')
	for i, f in fields {
		if i > 0 {
			props_sb.write_string(',')
		}
		props_sb.write_string('${wire.jstr(f.name)}:${f.schema_json}')
		req_fields_json << wire.jstr(f.name)
	}
	props_sb.write_string('}')
	schema_json := '{"type":"object","properties":${props_sb.str()},"required":[${req_fields_json.join(',')}],"additionalProperties":false}'
	rf_json := '{"type":"json_schema","json_schema":{"name":"system_one_extraction","strict":true,"schema":${schema_json}}}'

	// Schema-first system message enables RadixTree KV prefix caching across
	// requests sharing the same extraction schema on different documents.
	sys_msg := 'Extract the requested fields as a single valid JSON object matching this schema:\n${schema_json}\nOutput only the JSON object.'
	mut user_sb := strings.new_builder(state.len + 128)
	user_sb.write_string('State:\n')
	user_sb.write_string(state)
	if ref_date.len > 0 {
		user_sb.write_string('\n\nReference date: ${ref_date}')
	}
	base_prompt := tokenizer.render_chat_prompt([
		tokenizer.ChatMessage{
			role:    'system'
			content: sys_msg
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: user_sb.str()
		},
	], []tokenizer.ChatTool{}, false, false, default_chat_template(ctx, ''))

	// Fold the deterministic opening JSON template (`{"<first_key>":"`) directly
	// into the assistant turn prefill so token 0 is immediately the first field
	// value (skipping the opening `{` decode step and first fast-forward pass).
	mut init_prefix := ''
	if !ctx.has_infer() {
		if ctx.system_one_template_fast_forward_fn != unsafe { nil } {
			init_prefix = ctx.system_one_template_fast_forward_fn('', rf_json, false)
		} else {
			eprintln('[openai] warn=system_one_template_fast_forward_fn_unwired')
		}
	}
	prompt := if init_prefix.len > 0 { base_prompt + init_prefix } else { base_prompt }

	ext_max_toks := if fields.len * 64 > 256 { fields.len * 64 } else { 256 }
	mut params := contracts.SamplerParams{
		temperature: 0.0
		max_tokens:  ext_max_toks
	}
	params = contracts.normalize_sampler_params(params)
	fwd_extras := infra.RequestForwardExtras{
		is_extraction:        true
		extraction_fields:    fields.len
		prefilled_tpl_prefix: init_prefix
		request_id:           req_id
	}
	if ctx.resolve_loop_decision_fn == unsafe { nil } {
		if has_idem && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.release(idem_key)
			idem_finalized = true
		}
		return s1_err_resp(.service_unavailable, 'callback_unwired', 'Loop router callback is not wired',
			req_id)
	}
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, false, 0, ?bool(none))

	deltas, prompt_toks, comp_toks, _, _, finish_reason, _ := ctx.run_scheduled_request_opts(prompt,
		&params, loop_dec, false, '', rf_json, &fwd_extras)
	if finish_reason == 'overloaded' {
		if has_idem && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.release(idem_key)
			idem_finalized = true
		}
		return s1_err_resp(.service_unavailable, 'overloaded', 'Scheduler capacity exceeded',
			req_id)
	}
	if finish_reason in ['error', 'fault', 'cancelled'] {
		if has_idem && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.release(idem_key)
			idem_finalized = true
		}
		return s1_err_resp(.internal_server_error, 'internal_error', 'Extraction generation failed: ${finish_reason}',
			req_id)
	}
	mut out_sb := strings.new_builder(256)
	if init_prefix.len > 0 {
		out_sb.write_string(init_prefix)
	}
	for d in deltas {
		if d.content.len > 0 {
			out_sb.write_string(d.content)
		}
	}
	raw_ext := out_sb.str()
	has_open_brace := raw_ext.contains('{')
	has_close_brace := raw_ext.contains('}')
	if finish_reason == 'length' {
		eprintln('[openai] extraction_truncated req_id=${req_id} finish_reason=${finish_reason} prompt_toks=${prompt_toks} comp_toks=${comp_toks} init_prefix_len=${init_prefix.len} raw_len=${raw_ext.len} has_open_brace=${has_open_brace} has_close_brace=${has_close_brace}')
		if has_idem && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.release(idem_key)
			idem_finalized = true
		}
		return s1_err_resp(.bad_gateway, 'extraction_truncated', 'Extraction reached token budget before closing JSON object',
			req_id)
	}
	json_txt := extract_json_object_text(raw_ext)
	ext_dec := json2.decode[json2.Any](json_txt) or {
		eprintln('[openai] extraction_invalid_json req_id=${req_id} finish_reason=${finish_reason} prompt_toks=${prompt_toks} comp_toks=${comp_toks} init_prefix_len=${init_prefix.len} raw_len=${raw_ext.len} has_open_brace=${has_open_brace} has_close_brace=${has_close_brace}')
		if has_idem && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.release(idem_key)
			idem_finalized = true
		}
		return s1_err_resp(.bad_gateway, 'invalid_model_output', 'Model output was not valid JSON',
			req_id)
	}
	if ext_dec !is map[string]json2.Any {
		eprintln('[openai] extraction_non_object req_id=${req_id} finish_reason=${finish_reason} prompt_toks=${prompt_toks} comp_toks=${comp_toks} init_prefix_len=${init_prefix.len} raw_len=${raw_ext.len} has_open_brace=${has_open_brace} has_close_brace=${has_close_brace}')
		if has_idem && ctx.s1_idem != unsafe { nil } {
			ctx.s1_idem.release(idem_key)
			idem_finalized = true
		}
		return s1_err_resp(.bad_gateway, 'invalid_model_output', 'Model output was not a JSON object',
			req_id)
	}
	extracted_json := coerce_s1_extracted_fields(raw_ext, fields)
	body := '{"model":${wire.jstr(actual_model)},"fields":${extracted_json},"usage":{"input_tokens":${prompt_toks},"output_tokens":${comp_toks}}}'
	if has_idem && ctx.s1_idem != unsafe { nil } {
		ctx.s1_idem.complete(idem_key, 200, body, req_id)
		idem_finalized = true
	}
	budget := ctx.compute_budget_for_request(prompt_toks, &params, false, &fwd_extras)
	return with_openai_budget_headers(s1_json_resp(.ok, body, req_id, false), budget)
}
