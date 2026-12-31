module openai

import contracts
import json2
import math
import net.http
import server.infra
import server.wire
import strings
import sync
import sync.stdatomic
import tokenizer

const oai_dec_max_questions = 400
const oai_dec_min_choices = 2
const oai_dec_max_choices = 255
const oai_dec_min_levels = 2
const oai_dec_max_levels = 10
const oai_dec_max_parallel = 32

pub fn oai_dec_err(status http.Status, msg string, err_type string, param string, code string) http.Response {
	p_json := if param.len > 0 { wire.jstr(param) } else { 'null' }
	c_json := if code.len > 0 { wire.jstr(code) } else { 'null' }
	body := '{"error":{"message":${wire.jstr(msg)},"type":${wire.jstr(err_type)},"param":${p_json},"code":${c_json}}}'
	return wire.json_resp(status, body)
}

pub fn parse_oai_text_parts(arr []json2.Any, field_name string) !string {
	mut sb := strings.new_builder(128)
	for idx, item in arr {
		pm := match item {
			map[string]json2.Any { item }
			else { return error('${field_name}[${idx}] must be an object') }
		}
		pt_any := pm['type'] or {
			return error('${field_name}[${idx}] missing required field `type`')
		}
		ptype := match pt_any {
			string { pt_any }
			else { return error('${field_name}[${idx}].type must be a string') }
		}
		match ptype {
			'input_image' {
				return error('image inputs are not supported by this text-only model')
			}
			'input_text', 'text' {
				txt_any := pm['text'] or {
					return error('${field_name}[${idx}] missing required field `text`')
				}
				txt := match txt_any {
					string { txt_any }
					else { return error('${field_name}[${idx}].text must be a string') }
				}
				if sb.len > 0 {
					sb.write_u8(`\n`)
				}
				sb.write_string(txt)
			}
			'input_json' {
				data_any := pm['data'] or {
					return error('${field_name}[${idx}] missing required field `data`')
				}
				if sb.len > 0 {
					sb.write_u8(`\n`)
				}
				sb.write_string(data_any.json_str())
			}
			else {
				return error('unsupported content part type `${ptype}` in ${field_name}[${idx}]')
			}
		}
	}
	return sb.str()
}

pub fn format_oai_decisions_input(in_any json2.Any) !string {
	match in_any {
		string {
			if in_any.trim_space().len == 0 {
				return error('`input` must be a non-empty string or array')
			}
			if in_any.len > infra.decisions_max_field_chars {
				return error('`input` exceeds max ${infra.decisions_max_field_chars} chars')
			}
			return in_any
		}
		[]json2.Any {
			if in_any.len == 0 {
				return error('`input` array must not be empty')
			}
			mut sb := strings.new_builder(256)
			for idx, item in in_any {
				im := match item {
					map[string]json2.Any { item }
					else { return error('`input[${idx}]` must be an object') }
				}
				mut item_type := ''
				if t_any := im['type'] {
					item_type = match t_any {
						string { t_any }
						else { return error('`input[${idx}].type` must be a string') }
					}
				}
				if item_type == 'input_image' {
					return error('image inputs are not supported by this text-only model')
				}
				if item_type in ['function_call', 'custom_tool_call'] {
					mut call_id := ''
					if cid := im['call_id'] {
						match cid {
							string { call_id = cid }
							else { return error('`input[${idx}].call_id` must be a string') }
						}
					}
					name_any := im['name'] or {
						return error('`input[${idx}]` missing required field `name`')
					}
					name := match name_any {
						string { name_any }
						else { return error('`input[${idx}].name` must be a string') }
					}
					mut args_str := ''
					if a_any := im['arguments'] {
						match a_any {
							string { args_str = a_any }
							else { args_str = a_any.json_str() }
						}
					}
					if sb.len > 0 {
						sb.write_u8(`\n`)
					}
					if call_id.len > 0 {
						sb.write_string('[${item_type} name=${name} call_id=${call_id}]\n')
					} else {
						sb.write_string('[${item_type} name=${name}]\n')
					}
					sb.write_string(args_str)
					continue
				}
				if item_type in ['function_call_output', 'custom_tool_call_output'] {
					mut call_id := ''
					if cid := im['call_id'] {
						match cid {
							string { call_id = cid }
							else { return error('`input[${idx}].call_id` must be a string') }
						}
					}
					out_any := im['output'] or {
						return error('`input[${idx}]` missing required field `output`')
					}
					out_str := match out_any {
						string { out_any }
						else { out_any.json_str() }
					}
					if sb.len > 0 {
						sb.write_u8(`\n`)
					}
					if call_id.len > 0 {
						sb.write_string('[${item_type} call_id=${call_id}]\n')
					} else {
						sb.write_string('[${item_type}]\n')
					}
					sb.write_string(out_str)
					continue
				}
				if role_any := im['role'] {
					role := match role_any {
						string { role_any }
						else { return error('`input[${idx}].role` must be a string') }
					}
					if role !in ['user', 'assistant', 'system', 'developer'] {
						return error('`input[${idx}].role` has invalid value `${role}`')
					}
					content_any := im['content'] or {
						return error('`input[${idx}]` missing required field `content`')
					}
					content_txt := match content_any {
						string {
							content_any
						}
						[]json2.Any {
							parse_oai_text_parts(content_any, 'input[${idx}].content')!
						}
						else {
							return error('`input[${idx}].content` must be a string or array')
						}
					}
					if sb.len > 0 {
						sb.write_u8(`\n`)
					}
					sb.write_string('[${role}]\n')
					sb.write_string(content_txt)
					continue
				}
				return error('`input[${idx}]` must specify a valid `role` or tool call `type`')
			}
			res := sb.str()
			if res.trim_space().len == 0 {
				return error('`input` rendered to empty text')
			}
			return res
		}
		else {
			return error('`input` must be a string or array')
		}
	}
}

pub struct OaiDecisionChoice {
pub:
	value_json string
	display    string
	desc       string
}

pub struct OaiDecisionLevel {
pub:
	label string
	desc  string
}

pub struct OaiDecisionQuestion {
pub:
	qtype        string
	name         string
	instructions string
	choices      []OaiDecisionChoice
	levels       []OaiDecisionLevel
}

pub struct OaiDecisionEvalResult {
pub:
	answer_json  string
	input_tokens int
	err_msg      string
}

pub fn parse_oai_choice_value(val_any json2.Any, q_idx int, c_idx int) !(string, string) {
	match val_any {
		string {
			if val_any.trim_space().len == 0 {
				return error('questions[${q_idx}].choices[${c_idx}].value must be non-empty')
			}
			return wire.jstr(val_any), val_any
		}
		bool {
			s := if val_any { 'true' } else { 'false' }
			return s, s
		}
		int {
			s := val_any.str()
			return s, s
		}
		i64 {
			s := val_any.str()
			return s, s
		}
		u64 {
			s := val_any.str()
			return s, s
		}
		f64 {
			if math.is_nan(val_any) || math.is_inf(val_any, 0) {
				return error('questions[${q_idx}].choices[${c_idx}].value must be finite')
			}
			s := '${val_any}'
			return s, s
		}
		f32 {
			if math.is_nan(f64(val_any)) || math.is_inf(f64(val_any), 0) {
				return error('questions[${q_idx}].choices[${c_idx}].value must be finite')
			}
			s := '${val_any}'
			return s, s
		}
		else {
			return error('questions[${q_idx}].choices[${c_idx}].value must be a string, boolean, or number')
		}
	}
}

pub fn parse_oai_decisions_questions(q_any json2.Any) ![]OaiDecisionQuestion {
	q_arr := match q_any {
		[]json2.Any { q_any }
		else { return error('`questions` must be an array') }
	}
	if q_arr.len == 0 {
		return error('`questions` must contain at least 1 question')
	}
	if q_arr.len > oai_dec_max_questions {
		return error('`questions` exceeds maximum of ${oai_dec_max_questions}')
	}
	mut out := []OaiDecisionQuestion{cap: q_arr.len}
	for q_idx, item in q_arr {
		qm := match item {
			map[string]json2.Any { item }
			else { return error('questions[${q_idx}] must be an object') }
		}
		for qk, _ in qm {
			if !infra.is_allowed_question_key(qk) {
				return error('unsupported question field `questions[${q_idx}].${qk}`')
			}
		}
		qt_any := qm['type'] or {
			return error('questions[${q_idx}] missing required field `type`')
		}
		qtype := match qt_any {
			string { qt_any }
			else { return error('questions[${q_idx}].type must be a string') }
		}
		if qtype !in ['predicate', 'choice', 'score'] {
			return error('questions[${q_idx}].type `${qtype}` is invalid (expected predicate, choice, or score)')
		}
		mut qname := ''
		if n_any := qm['name'] {
			match n_any {
				string { qname = n_any }
				json2.Null {}
				else { return error('questions[${q_idx}].name must be a string') }
			}
		}
		inst_any := qm['instructions'] or {
			return error('questions[${q_idx}] missing required field `instructions`')
		}
		inst := match inst_any {
			string {
				inst_any
			}
			[]json2.Any {
				parse_oai_text_parts(inst_any, 'questions[${q_idx}].instructions')!
			}
			else {
				return error('questions[${q_idx}].instructions must be a string or array')
			}
		}
		if inst.trim_space().len == 0 {
			return error('questions[${q_idx}].instructions must be non-empty')
		}

		match qtype {
			'predicate' {
				out << OaiDecisionQuestion{
					qtype:        qtype
					name:         qname
					instructions: inst
				}
			}
			'choice' {
				ch_any := qm['choices'] or {
					return error('questions[${q_idx}] missing required field `choices`')
				}
				ch_arr := match ch_any {
					[]json2.Any { ch_any }
					else { return error('questions[${q_idx}].choices must be an array') }
				}
				if ch_arr.len < oai_dec_min_choices || ch_arr.len > oai_dec_max_choices {
					return error('questions[${q_idx}].choices must have between ${oai_dec_min_choices} and ${oai_dec_max_choices} items (got ${ch_arr.len})')
				}
				mut choices := []OaiDecisionChoice{cap: ch_arr.len}
				for c_idx, c_item in ch_arr {
					match c_item {
						string {
							if c_item.trim_space().len == 0 {
								return error('questions[${q_idx}].choices[${c_idx}] must be non-empty')
							}
							choices << OaiDecisionChoice{
								value_json: wire.jstr(c_item)
								display:    c_item
								desc:       ''
							}
						}
						map[string]json2.Any {
							v_any := c_item['value'] or {
								return error('questions[${q_idx}].choices[${c_idx}] missing required field `value`')
							}
							vj, vd := parse_oai_choice_value(v_any, q_idx, c_idx)!
							mut desc := ''
							if d_any := c_item['description'] {
								match d_any {
									string { desc = d_any }
									json2.Null {}
									else {
										return error('questions[${q_idx}].choices[${c_idx}].description must be a string')
									}
								}
							}
							choices << OaiDecisionChoice{
								value_json: vj
								display:    vd
								desc:       desc
							}
						}
						else {
							return error('questions[${q_idx}].choices[${c_idx}] must be a string or object')
						}
					}
				}
				out << OaiDecisionQuestion{
					qtype:        qtype
					name:         qname
					instructions: inst
					choices:      choices
				}
			}
			else {
				// score
				lv_any := qm['levels'] or {
					return error('questions[${q_idx}] missing required field `levels`')
				}
				lv_arr := match lv_any {
					[]json2.Any { lv_any }
					else { return error('questions[${q_idx}].levels must be an array') }
				}
				if lv_arr.len < oai_dec_min_levels || lv_arr.len > oai_dec_max_levels {
					return error('questions[${q_idx}].levels must have between ${oai_dec_min_levels} and ${oai_dec_max_levels} items (got ${lv_arr.len})')
				}
				mut levels := []OaiDecisionLevel{cap: lv_arr.len}
				for l_idx, l_item in lv_arr {
					match l_item {
						string {
							if l_item.trim_space().len == 0 {
								return error('questions[${q_idx}].levels[${l_idx}] must be non-empty')
							}
							levels << OaiDecisionLevel{
								label: l_item
								desc:  ''
							}
						}
						map[string]json2.Any {
							mut label := ''
							if lb_any := l_item['label'] {
								match lb_any {
									string { label = lb_any }
									json2.Null {}
									else {
										return error('questions[${q_idx}].levels[${l_idx}].label must be a string')
									}
								}
							}
							mut desc := ''
							if d_any := l_item['description'] {
								match d_any {
									string { desc = d_any }
									json2.Null {}
									else {
										return error('questions[${q_idx}].levels[${l_idx}].description must be a string')
									}
								}
							}
							if label.trim_space().len == 0 {
								if desc.trim_space().len > 0 {
									label = desc
								} else {
									return error('questions[${q_idx}].levels[${l_idx}] missing non-empty `label`')
								}
							}
							levels << OaiDecisionLevel{
								label: label
								desc:  desc
							}
						}
						else {
							return error('questions[${q_idx}].levels[${l_idx}] must be a string or object')
						}
					}
				}
				out << OaiDecisionQuestion{
					qtype:        qtype
					name:         qname
					instructions: inst
					levels:       levels
				}
			}
		}
	}
	return out
}

pub fn eval_oai_decision_question(mut ctx OpenAiProtocolState, shared_prefix string, q OaiDecisionQuestion) OaiDecisionEvalResult {
	mut memo_key := ''
	use_memo := ctx.has_branch_memo()
	if use_memo {
		cfg_snap := ctx.cfg_store.snapshot()
		mut parts := ['${ctx.namespace_hash:016x}', '${cfg_snap.epoch}', shared_prefix, q.qtype,
			q.name, q.instructions]
		for ch in q.choices {
			parts << '${ch.value_json}\x1f${ch.display}\x1f${ch.desc}'
		}
		for lv in q.levels {
			parts << '${lv.label}\x1f${lv.desc}'
		}
		memo_key = openai_branch_digest_hex(parts)
		if cached := ctx.branch_memo_get(memo_key) {
			return OaiDecisionEvalResult{
				answer_json:  cached.payload
				input_tokens: cached.input_tokens
			}
		}
	}
	res := eval_oai_decision_question_uncached(mut ctx, shared_prefix, q)
	if use_memo && res.err_msg.len == 0 && res.answer_json.len > 0 {
		ctx.branch_memo_put(memo_key, OpenAiBranchReadoutValue{
			payload:       res.answer_json
			input_tokens:  res.input_tokens
			output_tokens: 1
		})
	}
	return res
}

fn eval_oai_decision_question_uncached(mut ctx OpenAiProtocolState, shared_prefix string, q OaiDecisionQuestion) OaiDecisionEvalResult {
	mut pb := strings.new_builder(shared_prefix.len + 256)
	// Place shared_prefix FIRST so RadixTree caches the `input` KV pages across all questions.
	pb.write_string(shared_prefix)
	pb.write_string('Question:\n')
	pb.write_string(q.instructions)
	pb.write_u8(`\n`)

	name_field := if q.name.len > 0 { ',"name":${wire.jstr(q.name)}' } else { '' }

	match q.qtype {
		'predicate' {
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
				return OaiDecisionEvalResult{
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
			ey := infra.sanitize_f64(math.exp(lse_yes - mx))
			en := infra.sanitize_f64(math.exp(lse_no - mx))
			mut p_true := if ey + en > 0.0 { infra.sanitize_f64(ey / (ey + en)) } else { 0.5 }
			if p_true < 0.0 {
				p_true = 0.0
			} else if p_true > 1.0 {
				p_true = 1.0
			}
			return OaiDecisionEvalResult{
				answer_json:  '{"type":"predicate"${name_field},"probability":${p_true:.6f}}'
				input_tokens: in_toks
			}
		}
		'choice' {
			markers, cand_ids := build_choice_markers(mut ctx, q.choices.len) or {
				return OaiDecisionEvalResult{
					err_msg: '${err}'
				}
			}
			pb.write_string('Choices:\n')
			for i, c in q.choices {
				if c.desc.len > 0 {
					pb.write_string('${markers[i]}: ${c.display} — ${c.desc}\n')
				} else {
					pb.write_string('${markers[i]}: ${c.display}\n')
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
				return OaiDecisionEvalResult{
					err_msg: '${err}'
				}
			}
			raw_probs, best_idx, conf := s1_softmax_and_confidence(logits)
			mut probs := raw_probs.clone()
			if probs.len > 0 && !infra.validate_decision_probabilities(probs) {
				u := 1.0 / f64(probs.len)
				for i := 0; i < probs.len; i++ {
					probs[i] = u
				}
			}
			mut probs_sb := strings.new_builder(128)
			probs_sb.write_u8(`[`)
			for i, c in q.choices {
				if i > 0 {
					probs_sb.write_u8(`,`)
				}
				p := if i < probs.len { probs[i] } else { 0.0 }
				probs_sb.write_string('{"value":${c.value_json},"probability":${p:.6f}}')
			}
			probs_sb.write_u8(`]`)
			chosen_json := if best_idx < q.choices.len {
				q.choices[best_idx].value_json
			} else {
				q.choices[0].value_json
			}
			return OaiDecisionEvalResult{
				answer_json:  '{"type":"choice"${name_field},"choice":${chosen_json},"probabilities":${probs_sb.str()},"confidence":${conf:.6f}}'
				input_tokens: in_toks
			}
		}
		else {
			// score
			pb.write_string('Scale:\n')
			mut cand_ids := []u32{cap: q.levels.len}
			for i, lv in q.levels {
				if lv.desc.len > 0 && lv.desc != lv.label {
					pb.write_string('${i}: ${lv.label} — ${lv.desc}\n')
				} else {
					pb.write_string('${i}: ${lv.label}\n')
				}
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
				return OaiDecisionEvalResult{
					err_msg: '${err}'
				}
			}
			raw_probs, _, conf := s1_softmax_and_confidence(logits)
			mut probs := raw_probs.clone()
			if probs.len > 0 && !infra.validate_decision_probabilities(probs) {
				u := 1.0 / f64(probs.len)
				for i := 0; i < probs.len; i++ {
					probs[i] = u
				}
			}
			mut expected_score := 0.0
			mut probs_sb := strings.new_builder(128)
			probs_sb.write_u8(`[`)
			for i, lv in q.levels {
				if i > 0 {
					probs_sb.write_u8(`,`)
				}
				p := if i < probs.len { infra.sanitize_f64(probs[i]) } else { 0.0 }
				expected_score += f64(i) * p
				probs_sb.write_string('{"value":${i},"label":${wire.jstr(lv.label)},"probability":${p:.6f}}')
			}
			expected_score = infra.sanitize_f64(expected_score)
			probs_sb.write_u8(`]`)
			return OaiDecisionEvalResult{
				answer_json:  '{"type":"score"${name_field},"score":${expected_score:.6f},"probabilities":${probs_sb.str()},"confidence":${infra.sanitize_f64(conf):.6f}}'
				input_tokens: in_toks
			}
		}
	}
}

fn format_oai_decisions_inputs(inputs_arr []json2.Any) !string {
	mut sb := strings.new_builder(256)
	for i, inp in inputs_arr {
		if sb.len > 0 {
			sb.write_string('\n\n')
		}
		match inp {
			string {
				sb.write_string(format_oai_decisions_input(inp)!)
			}
			[]json2.Any {
				for j, m_any in inp {
					mm := match m_any {
						map[string]json2.Any { m_any }
						else { return error('`inputs[${i}][${j}]` must be an object') }
					}
					role := (mm['role'] or { json2.Any('user') }).str()
					c_any := mm['content'] or { return error('`inputs[${i}][${j}]` missing `content`') }
					mut c_txt := ''
					match c_any {
						string {
							c_txt = c_any
						}
						[]json2.Any {
							mut psb := strings.new_builder(64)
							for p_any in c_any {
								pm := p_any.as_map()
								pt := (pm['type'] or { json2.Any('') }).str()
								if psb.len > 0 {
									psb.write_u8(`\n`)
								}
								if pt == 'refusal' {
									psb.write_string((pm['refusal'] or { json2.Any('') }).str())
								} else {
									psb.write_string((pm['text'] or { json2.Any('') }).str())
								}
							}
							c_txt = psb.str()
						}
						else {
							return error('`inputs[${i}][${j}].content` must be a string or array')
						}
					}
					if j > 0 {
						sb.write_u8(`\n`)
					}
					sb.write_string('[${role}]\n')
					sb.write_string(c_txt)
				}
			}
			else {
				return error('`inputs[${i}]` must be a string or message array')
			}
		}
	}
	res := sb.str()
	if res.trim_space().len == 0 {
		return error('`inputs` rendered to empty text')
	}
	return res
}

pub fn handle_openai_decisions(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return oai_dec_err(.method_not_allowed, 'POST required on /v1/decisions', 'invalid_request_error',
			'', 'method_not_allowed')
	}
	decoded := json2.decode[json2.Any](req.data) or {
		return oai_dec_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '',
			'invalid_json')
	}
	req_map := match decoded {
		map[string]json2.Any { decoded }
		else {
			return oai_dec_err(.bad_request, 'Request body must be a JSON object', 'invalid_request_error',
				'', 'invalid_json')
		}
	}
	// Strict payload validation: enforce unknown-field rejection, field-length caps,
	// and cross-product amplification limits before dispatching any inference work.
	has_inputs := 'inputs' in req_map
	has_input := 'input' in req_map
	if has_inputs && has_input {
		return oai_dec_err(.bad_request, 'Provide either `input` or `inputs`, not both',
			'invalid_request_error', 'inputs', 'invalid_value')
	}
	if has_inputs {
		_, verr_opt := infra.validate_decisions_payload_strict(req.data)
		if verr := verr_opt {
			return oai_dec_err(.bad_request, verr.message, verr.err_type, verr.param, verr.code)
		}
	} else {
		for k, _ in req_map {
			if k != 'input' && !infra.is_allowed_top_key(k) {
				return oai_dec_err(.bad_request, 'unsupported top-level field `${k}`',
					'invalid_request_error', k, 'unsupported_field')
			}
		}
		if verr := infra.validate_decisions_optional_top_fields(req_map) {
			return oai_dec_err(.bad_request, verr.message, verr.err_type, verr.param, verr.code)
		}
	}

	cfg := ctx.cfg_store.snapshot()
	mut resolved_model := cfg.served_name
	if mo := req_map['model'] {
		match mo {
			string {
				if mo.trim_space().len == 0 {
					return oai_dec_err(.bad_request, '`model` must be a non-empty string',
						'invalid_request_error', 'model', 'invalid_model')
				}
				if mo == cfg.served_name || mo == 'gpt-6-luna' {
					resolved_model = cfg.served_name
				} else {
					return oai_dec_err(.not_found, 'The model `${mo}` does not exist',
						'invalid_request_error', 'model', 'model_not_found')
				}
			}
			json2.Null {}
			else {
				return oai_dec_err(.bad_request, '`model` must be a string', 'invalid_request_error',
					'model', 'invalid_type')
			}
		}
	}

	formatted_input := if has_inputs {
		inputs_any := req_map['inputs'] or { json2.Any([]json2.Any{}) }
		inputs_arr := match inputs_any {
			[]json2.Any { inputs_any }
			else {
				return oai_dec_err(.bad_request, '`inputs` must be an array',
					'invalid_request_error', 'inputs', 'invalid_type')
			}
		}
		format_oai_decisions_inputs(inputs_arr) or {
			return oai_dec_err(.bad_request, '${err}', 'invalid_request_error', 'inputs',
				'invalid_value')
		}
	} else {
		in_any := req_map['input'] or {
			return oai_dec_err(.bad_request, 'Missing required parameter: `input`',
				'invalid_request_error', 'input', 'missing_required_parameter')
		}
		format_oai_decisions_input(in_any) or {
			return oai_dec_err(.bad_request, '${err}', 'invalid_request_error', 'input',
				'invalid_value')
		}
	}

	q_any := req_map['questions'] or {
		return oai_dec_err(.bad_request, 'Missing required parameter: `questions`', 'invalid_request_error',
			'questions', 'missing_required_parameter')
	}
	questions := parse_oai_decisions_questions(q_any) or {
		return oai_dec_err(.bad_request, '${err}', 'invalid_request_error', 'questions',
			'invalid_value')
	}

	shared_prefix := 'Input:\n${formatted_input}\n\n'

	radix_before := if !ctx.has_infer() {
		ctx.radix_prefix_tokens()
	} else {
		u64(0)
	}

	mut results := []OaiDecisionEvalResult{len: questions.len}
	// Evaluate question 0 first to warm the shared `input` prefix in RadixTree.
	results[0] = eval_oai_decision_question(mut ctx, shared_prefix, questions[0])

	// Bounded worker pool for questions[1..]: spawn at most min(max_batch_size, 32) workers once.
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
			spawn fn [mut ctx_ptr, shared_prefix, questions, mut abort_box] (job_ch chan int, mut out_arr []OaiDecisionEvalResult, mut w &sync.WaitGroup) {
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
					r := eval_oai_decision_question(mut ctx_ptr, shared_prefix, questions[idx])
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

	radix_after := if !ctx.has_infer() {
		ctx.radix_prefix_tokens()
	} else {
		radix_before
	}

	mut total_in := 0
	mut ans_sb := strings.new_builder(256)
	ans_sb.write_u8(`[`)
	for i, r in results {
		if r.err_msg.len > 0 {
			if r.err_msg.contains('overloaded') {
				return oai_dec_err(.service_unavailable, 'Scheduler capacity exceeded',
					'server_error', '', 'overloaded')
			}
			if (r.err_msg.starts_with('candidate token id ')
				&& r.err_msg.contains(' out of range for vocab size '))
				|| r.err_msg == 'candidate_token_ids must not be empty' {
				return oai_dec_err(.bad_request, r.err_msg, 'invalid_request_error', 'questions',
					'invalid_value')
			}
			return oai_dec_err(.internal_server_error, 'Decision evaluation failed for question ${i}: ${r.err_msg}',
				'server_error', '', 'internal_error')
		}
		total_in += r.input_tokens
		if i > 0 {
			ans_sb.write_u8(`,`)
		}
		ans_sb.write_string(r.answer_json)
	}
	ans_sb.write_u8(`]`)

	// Report actual RadixTree prefix-cache hits observed during this request (or 0 if none).
	mut cached_toks := if radix_after > radix_before {
		int(radix_after - radix_before)
	} else {
		0
	}
	if cached_toks > total_in {
		cached_toks = total_in
	}
	cache_write_toks := if cached_toks > 0 && results.len > 0 {
		if results[0].input_tokens < total_in - cached_toks {
			results[0].input_tokens
		} else {
			total_in - cached_toks
		}
	} else {
		0
	}

	dec_id := next_hex_id(mut ctx, 'dec') or {
		return wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error')
	}
	body := '{"id":${wire.jstr(dec_id)},"object":"decision","model":${wire.jstr(resolved_model)},"answers":${ans_sb.str()},"usage":{"input_tokens":${total_in},"input_tokens_details":{"cached_tokens":${cached_toks},"cache_write_tokens":${cache_write_toks}},"output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":${total_in}}}'

	budget := ctx.compute_budget_for_request(total_in, &contracts.SamplerParams{ max_tokens: 1 },
		false, &infra.RequestForwardExtras{
			is_decision_only: true
			request_id:       dec_id
		})
	return with_openai_budget_headers(wire.json_resp(.ok, body), budget)
}
