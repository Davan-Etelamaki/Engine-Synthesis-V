module infra

import json2
import math

// ============================================================================
// 4. Strict Decisions Payload Validator (Amplification Caps & Role Enforcement)
// ============================================================================

pub const decisions_max_questions = 200
pub const decisions_max_choices = 255
pub const decisions_max_inputs = 512
pub const decisions_max_messages = 4096
pub const decisions_max_field_chars = 1_048_576
pub const decisions_max_answers = 16_384
pub const decisions_max_answer_name_bytes = 4 * 1024 * 1024
pub const decisions_probability_tolerance = 1e-4

pub struct DecisionsValidationError {
pub:
	status   int
	err_type string
	code     string
	param    string
	message  string
}

pub struct DecisionsValidationSummary {
pub:
	num_inputs              int
	num_questions           int
	total_answers           i64
	total_answer_name_bytes i64
}

fn dec_val_err(code string, param string, msg string) DecisionsValidationError {
	return DecisionsValidationError{
		status:   400
		err_type: 'invalid_request_error'
		code:     code
		param:    param
		message:  msg
	}
}

fn json_string_encoded_bytes(s string) i64 {
	// Include opening and closing quotes plus JSON escape overhead.
	mut total := i64(2)
	for i := 0; i < s.len; i++ {
		b := s[i]
		if b == `"` || b == `\\` || b == `\b` || b == `\f` || b == `\n` || b == `\r` || b == `\t` {
			total += 2
		} else if b < 0x20 {
			total += 6 // \u00XX
		} else {
			total += 1
		}
	}
	return total
}

pub fn is_allowed_top_key(k string) bool {
	return k in ['model', 'inputs', 'questions', 'instructions', 'temperature', 'top_p',
		'max_output_tokens', 'metadata', 'parallel_questions', 'stream', 'seed', 'user',
		'prompt_cache_key', 'prompt_cache_options', 'safety_identifier']
}

pub fn is_allowed_question_key(k string) bool {
	return k in ['name', 'question', 'type', 'choices', 'levels', 'min_level', 'max_level',
		'description', 'instructions']
}

fn is_allowed_message_key(k string) bool {
	return k in ['role', 'content', 'phase', 'name']
}

fn is_allowed_part_key(k string) bool {
	return k in ['type', 'text', 'refusal', 'data']
}

fn validate_message_obj(msg map[string]json2.Any, path string) ?DecisionsValidationError {
	for k, _ in msg {
		if !is_allowed_message_key(k) {
			return dec_val_err('unsupported_field', '${path}.${k}', 'unsupported message field `${k}`')
		}
	}
	role_any := msg['role'] or {
		return dec_val_err('missing_required_parameter', '${path}.role', 'missing required field `role`')
	}
	role := match role_any {
		string { role_any }
		else { return dec_val_err('invalid_type', '${path}.role', '`role` must be a string') }
	}
	if role !in ['user', 'system', 'developer', 'assistant'] {
		return dec_val_err('invalid_value', '${path}.role', 'unsupported role `${role}`')
	}

	if phase_any := msg['phase'] {
		match phase_any {
			json2.Null {}
			string {
				if phase_any !in ['commentary', 'final_answer'] {
					return dec_val_err('invalid_value', '${path}.phase', '`phase` must be null, "commentary", or "final_answer"')
				}
			}
			else {
				return dec_val_err('invalid_type', '${path}.phase', '`phase` must be null or string')
			}
		}
	}

	content_any := msg['content'] or {
		return dec_val_err('missing_required_parameter', '${path}.content', 'missing required field `content`')
	}
	match content_any {
		string {
			if content_any.len > decisions_max_field_chars {
				return dec_val_err('invalid_value', '${path}.content', 'field exceeds ${decisions_max_field_chars} chars')
			}
		}
		[]json2.Any {
			for p_idx, p_any in content_any {
				p_path := '${path}.content[${p_idx}]'
				pm := match p_any {
					map[string]json2.Any { p_any }
					else {
						return dec_val_err('invalid_type', p_path, 'content part must be an object')
					}
				}
				for pk, _ in pm {
					if !is_allowed_part_key(pk) {
						return dec_val_err('unsupported_field', '${p_path}.${pk}', 'unsupported content part field `${pk}`')
					}
				}
				pt_any := pm['type'] or {
					return dec_val_err('missing_required_parameter', '${p_path}.type', 'missing content part `type`')
				}
				ptype := match pt_any {
					string { pt_any }
					else {
						return dec_val_err('invalid_type', '${p_path}.type', 'content part `type` must be a string')
					}
				}
				if role == 'assistant' {
					if ptype == 'output_text' {
						txt_any := pm['text'] or {
							return dec_val_err('missing_required_parameter', '${p_path}.text', 'output_text requires `text`')
						}
						txt := match txt_any {
							string { txt_any }
							else {
								return dec_val_err('invalid_type', '${p_path}.text', '`text` must be a string')
							}
						}
						if txt.len > decisions_max_field_chars {
							return dec_val_err('invalid_value', '${p_path}.text', 'field exceeds ${decisions_max_field_chars} chars')
						}
					} else if ptype == 'refusal' {
						ref_any := pm['refusal'] or {
							return dec_val_err('missing_required_parameter', '${p_path}.refusal', 'refusal requires `refusal`')
						}
						ref_s := match ref_any {
							string { ref_any }
							else {
								return dec_val_err('invalid_type', '${p_path}.refusal', '`refusal` must be a string')
							}
						}
						if ref_s.len > decisions_max_field_chars {
							return dec_val_err('invalid_value', '${p_path}.refusal', 'field exceeds ${decisions_max_field_chars} chars')
						}
					} else {
						return dec_val_err('invalid_content_type', '${p_path}.type', 'assistant messages accept only `output_text` or `refusal`, got `${ptype}`')
					}
				} else {
					if ptype != 'input_text' {
						return dec_val_err('invalid_content_type', '${p_path}.type', '${role} messages accept only `input_text`, got `${ptype}`')
					}
					txt_any := pm['text'] or {
						return dec_val_err('missing_required_parameter', '${p_path}.text', 'input_text requires `text`')
					}
					txt := match txt_any {
						string { txt_any }
						else {
							return dec_val_err('invalid_type', '${p_path}.text', '`text` must be a string')
						}
					}
					if txt.len > decisions_max_field_chars {
						return dec_val_err('invalid_value', '${p_path}.text', 'field exceeds ${decisions_max_field_chars} chars')
					}
				}
			}
		}
		else {
			return dec_val_err('invalid_type', '${path}.content', '`content` must be a string or array of content parts')
		}
	}
	return none
}

// validate_decisions_optional_top_fields strictly validates optional OpenAI/LiteLLM
// top-level cache and safety metadata fields without altering prompt content.
pub fn validate_decisions_optional_top_fields(root map[string]json2.Any) ?DecisionsValidationError {
	for field in ['prompt_cache_key', 'safety_identifier'] {
		if val_any := root[field] {
			match val_any {
				json2.Null {}
				string {
					if val_any.trim_space().len == 0 {
						return dec_val_err('invalid_value', field, '`${field}` must be a non-empty string')
					}
					if val_any.len > 256 {
						return dec_val_err('invalid_value', field, '`${field}` exceeds 256 bytes')
					}
				}
				else {
					return dec_val_err('invalid_type', field, '`${field}` must be a string or null')
				}
			}
		}
	}
	if opts_any := root['prompt_cache_options'] {
		match opts_any {
			json2.Null {}
			map[string]json2.Any {
				if opts_any.len > 16 {
					return dec_val_err('invalid_value', 'prompt_cache_options', '`prompt_cache_options` exceeds max 16 keys')
				}
				for ok, ov in opts_any {
					if ok.trim_space().len == 0 || ok.len > 64 {
						return dec_val_err('invalid_value', 'prompt_cache_options', '`prompt_cache_options` keys must be non-empty strings <= 64 bytes')
					}
					match ov {
						json2.Null {}
						string {
							if ov.len > 128 {
								return dec_val_err('invalid_value', 'prompt_cache_options',
									'option value exceeds 128 bytes')
							}
						}
						else {
							return dec_val_err('invalid_type', 'prompt_cache_options',
								'option value must be a string or null')
						}
					}
				}
			}
			else {
				return dec_val_err('invalid_type', 'prompt_cache_options', '`prompt_cache_options` must be an object or null')
			}
		}
	}
	return none
}

// validate_decisions_payload_strict enforces strict unknown-field rejection, cross-product
// answer-count and answer-name-byte amplification caps, field-length caps, and role-aware
// content-part semantics before any inference work is dispatched.
pub fn validate_decisions_payload_strict(raw_json string) (DecisionsValidationSummary, ?DecisionsValidationError) {
	decoded := json2.decode[json2.Any](raw_json) or {
		return DecisionsValidationSummary{}, dec_val_err('invalid_json', '', 'invalid JSON payload: ${err}')
	}
	root := match decoded {
		map[string]json2.Any { decoded }
		else {
			return DecisionsValidationSummary{}, dec_val_err('invalid_type', '', 'request body must be a JSON object')
		}
	}

	// 1. Top-level unknown-field rejection.
	for k, _ in root {
		if !is_allowed_top_key(k) {
			return DecisionsValidationSummary{}, dec_val_err('unsupported_field', k, 'unsupported top-level field `${k}`')
		}
	}
	if verr := validate_decisions_optional_top_fields(root) {
		return DecisionsValidationSummary{}, verr
	}

	// 2. Optional top-level instructions cap.
	if instr_any := root['instructions'] {
		match instr_any {
			string {
				if instr_any.len > decisions_max_field_chars {
					return DecisionsValidationSummary{}, dec_val_err('invalid_value', 'instructions',
						'field exceeds ${decisions_max_field_chars} chars')
				}
			}
			json2.Null {}
			else {
				return DecisionsValidationSummary{}, dec_val_err('invalid_type', 'instructions',
					'`instructions` must be a string')
			}
		}
	}

	// 3. Validate inputs array.
	inputs_any := root['inputs'] or {
		return DecisionsValidationSummary{}, dec_val_err('missing_required_parameter', 'inputs',
			'missing required field `inputs`')
	}
	inputs_arr := match inputs_any {
		[]json2.Any { inputs_any }
		else {
			return DecisionsValidationSummary{}, dec_val_err('invalid_type', 'inputs', '`inputs` must be an array')
		}
	}
	if inputs_arr.len == 0 {
		return DecisionsValidationSummary{}, dec_val_err('invalid_value', 'inputs', '`inputs` must be non-empty')
	}
	if inputs_arr.len > decisions_max_inputs {
		return DecisionsValidationSummary{}, dec_val_err('invalid_value', 'inputs', '`inputs` exceeds max ${decisions_max_inputs}')
	}

	mut total_msgs := 0
	for i, inp in inputs_arr {
		inp_path := 'inputs[${i}]'
		match inp {
			string {
				if inp.len > decisions_max_field_chars {
					return DecisionsValidationSummary{}, dec_val_err('invalid_value', inp_path,
						'input exceeds ${decisions_max_field_chars} chars')
				}
			}
			[]json2.Any {
				total_msgs += inp.len
				if total_msgs > decisions_max_messages {
					return DecisionsValidationSummary{}, dec_val_err('invalid_value', inp_path,
						'total messages exceeds max ${decisions_max_messages}')
				}
				for j, m_any in inp {
					m_path := '${inp_path}[${j}]'
					mm := match m_any {
						map[string]json2.Any { m_any }
						else {
							return DecisionsValidationSummary{}, dec_val_err('invalid_type', m_path, 'message must be an object')
						}
					}
					if verr := validate_message_obj(mm, m_path) {
						return DecisionsValidationSummary{}, verr
					}
				}
			}
			map[string]json2.Any {
				for k, _ in inp {
					if k != 'messages' {
						return DecisionsValidationSummary{}, dec_val_err('unsupported_field',
							'${inp_path}.${k}', 'unsupported input object field `${k}`')
					}
				}
				msgs_any := inp['messages'] or {
					return DecisionsValidationSummary{}, dec_val_err('missing_required_parameter',
						'${inp_path}.messages', 'missing `messages` array')
				}
				msgs_arr := match msgs_any {
					[]json2.Any { msgs_any }
					else {
						return DecisionsValidationSummary{}, dec_val_err('invalid_type', '${inp_path}.messages', '`messages` must be an array')
					}
				}
				total_msgs += msgs_arr.len
				if total_msgs > decisions_max_messages {
					return DecisionsValidationSummary{}, dec_val_err('invalid_value', '${inp_path}.messages',
						'total messages exceeds max ${decisions_max_messages}')
				}
				for j, m_any in msgs_arr {
					m_path := '${inp_path}.messages[${j}]'
					mm := match m_any {
						map[string]json2.Any { m_any }
						else {
							return DecisionsValidationSummary{}, dec_val_err('invalid_type', m_path, 'message must be an object')
						}
					}
					if verr := validate_message_obj(mm, m_path) {
						return DecisionsValidationSummary{}, verr
					}
				}
			}
			else {
				return DecisionsValidationSummary{}, dec_val_err('invalid_type', inp_path,
					'each input must be a string, message array, or {messages: [...]}')
			}
		}
	}

	// 4. Validate questions array and cross-product amplification caps.
	q_any := root['questions'] or {
		return DecisionsValidationSummary{}, dec_val_err('missing_required_parameter', 'questions',
			'missing required field `questions`')
	}
	q_arr := match q_any {
		[]json2.Any { q_any }
		else {
			return DecisionsValidationSummary{}, dec_val_err('invalid_type', 'questions', '`questions` must be an array')
		}
	}
	if q_arr.len == 0 {
		return DecisionsValidationSummary{}, dec_val_err('invalid_value', 'questions', '`questions` must be non-empty')
	}
	if q_arr.len > decisions_max_questions {
		return DecisionsValidationSummary{}, dec_val_err('invalid_value', 'questions', '`questions` exceeds max ${decisions_max_questions}')
	}

	total_answers := i64(inputs_arr.len) * i64(q_arr.len)
	if total_answers > i64(decisions_max_answers) {
		return DecisionsValidationSummary{}, dec_val_err('invalid_value', 'questions', 'inputs * questions (${total_answers}) exceeds max_answers (${decisions_max_answers})')
	}

	mut sum_name_bytes := i64(0)
	for qi, q_item in q_arr {
		q_path := 'questions[${qi}]'
		qm := match q_item {
			map[string]json2.Any { q_item }
			else {
				return DecisionsValidationSummary{}, dec_val_err('invalid_type', q_path, 'question must be an object')
			}
		}
		for qk, _ in qm {
			if !is_allowed_question_key(qk) {
				return DecisionsValidationSummary{}, dec_val_err('unsupported_field', '${q_path}.${qk}',
					'unsupported question field `${qk}`')
			}
		}
		name_any := qm['name'] or {
			return DecisionsValidationSummary{}, dec_val_err('missing_required_parameter',
				'${q_path}.name', 'missing required field `name`')
		}
		qname := match name_any {
			string { name_any }
			else {
				return DecisionsValidationSummary{}, dec_val_err('invalid_type', '${q_path}.name', '`name` must be a string')
			}
		}
		if qname.len == 0 || qname.len > decisions_max_field_chars {
			return DecisionsValidationSummary{}, dec_val_err('invalid_value', '${q_path}.name',
				'`name` must be 1..${decisions_max_field_chars} chars')
		}
		sum_name_bytes += json_string_encoded_bytes(qname)

		if choices_any := qm['choices'] {
			ch_arr := match choices_any {
				[]json2.Any { choices_any }
				else {
					return DecisionsValidationSummary{}, dec_val_err('invalid_type', '${q_path}.choices', '`choices` must be an array')
				}
			}
			if ch_arr.len < 2 || ch_arr.len > decisions_max_choices {
				return DecisionsValidationSummary{}, dec_val_err('invalid_value', '${q_path}.choices',
					'`choices` must contain 2..${decisions_max_choices} items')
			}
		}
	}

	total_name_bytes := i64(inputs_arr.len) * sum_name_bytes
	if total_name_bytes > i64(decisions_max_answer_name_bytes) {
		return DecisionsValidationSummary{}, dec_val_err('invalid_value', 'questions', 'inputs * sum(json_bytes(name)) (${total_name_bytes}) exceeds max_answer_name_bytes (${decisions_max_answer_name_bytes})')
	}

	return DecisionsValidationSummary{
		num_inputs:              inputs_arr.len
		num_questions:           q_arr.len
		total_answers:           total_answers
		total_answer_name_bytes: total_name_bytes
	}, none
}

// validate_decision_probabilities verifies that choice probabilities are finite, in [0, 1],
// and sum to 1.0 within decisions_probability_tolerance (1e-4).
pub fn validate_decision_probabilities(probs []f64) bool {
	if probs.len == 0 {
		return false
	}
	mut sum := 0.0
	for p in probs {
		if math.is_nan(p) || math.is_inf(p, 0) || p < 0.0 || p > 1.0 {
			return false
		}
		sum += p
	}
	return math.abs(sum - 1.0) <= decisions_probability_tolerance
}
