module server

import cognition
import config
import crypto.sha256
import json2
import math
import net.http
import strings
import sync
import time
import tokenizer

const s1_max_body_bytes = 65536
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

// ===== Strict JSON Pre-Validator (RFC 8259 + no duplicate keys, max depth 32, finite numbers) =====

struct S1JsonScanner {
	src string
mut:
	pos   int
	depth int
}

fn (mut s S1JsonScanner) skip_ws() {
	for s.pos < s.src.len {
		c := s.src[s.pos]
		if c == ` ` || c == `\t` || c == `\r` || c == `\n` {
			s.pos++
		} else {
			break
		}
	}
}

fn parse_hex4(src string, pos int) !u32 {
	if pos + 4 > src.len {
		return error('truncated \\uXXXX escape in JSON string')
	}
	mut val := u32(0)
	for i := 0; i < 4; i++ {
		c := src[pos + i]
		val <<= 4
		if c >= `0` && c <= `9` {
			val |= u32(c - `0`)
		} else if c >= `a` && c <= `f` {
			val |= u32(c - `a` + 10)
		} else if c >= `A` && c <= `F` {
			val |= u32(c - `A` + 10)
		} else {
			return error('invalid hex digit in \\uXXXX escape')
		}
	}
	return val
}

fn (mut s S1JsonScanner) parse_string() !string {
	if s.pos >= s.src.len || s.src[s.pos] != `"` {
		return error('expected string at offset ${s.pos}')
	}
	s.pos++
	mut sb := strings.new_builder(32)
	for s.pos < s.src.len {
		c := s.src[s.pos]
		if c == `"` {
			s.pos++
			return sb.str()
		}
		if c < 0x20 {
			return error('unescaped control character in JSON string at offset ${s.pos}')
		}
		if c == `\\` {
			s.pos++
			if s.pos >= s.src.len {
				return error('unterminated escape sequence in JSON string')
			}
			esc := s.src[s.pos]
			match esc {
				`"` {
					sb.write_u8(`"`)
					s.pos++
				}
				`\\` {
					sb.write_u8(`\\`)
					s.pos++
				}
				`/` {
					sb.write_u8(`/`)
					s.pos++
				}
				`b` {
					sb.write_u8(0x08)
					s.pos++
				}
				`f` {
					sb.write_u8(0x0c)
					s.pos++
				}
				`n` {
					sb.write_u8(`\n`)
					s.pos++
				}
				`r` {
					sb.write_u8(`\r`)
					s.pos++
				}
				`t` {
					sb.write_u8(`\t`)
					s.pos++
				}
				`u` {
					s.pos++
					cu := parse_hex4(s.src, s.pos)!
					s.pos += 4
					if cu >= 0xD800 && cu <= 0xDBFF {
						if s.pos + 6 <= s.src.len && s.src[s.pos] == `\\` && s.src[s.pos + 1] == `u` {
							lo := parse_hex4(s.src, s.pos + 2)!
							if lo >= 0xDC00 && lo <= 0xDFFF {
								s.pos += 6
								cp := u32(0x10000) + ((cu - 0xD800) << 10) + (lo - 0xDC00)
								sb.write_string(rune(cp).str())
								continue
							}
						}
						return error('unpaired high surrogate in JSON string')
					} else if cu >= 0xDC00 && cu <= 0xDFFF {
						return error('unpaired low surrogate in JSON string')
					}
					sb.write_string(rune(cu).str())
				}
				else {
					return error('invalid escape sequence in JSON string')
				}
			}
		} else {
			sb.write_u8(c)
			s.pos++
		}
	}
	return error('unterminated JSON string')
}

fn (mut s S1JsonScanner) parse_number() ! {
	start := s.pos
	if s.pos < s.src.len && s.src[s.pos] == `-` {
		s.pos++
		if s.pos < s.src.len && s.src[s.pos..].starts_with('Infinity') {
			return error('non-finite number (-Infinity) not allowed in JSON')
		}
	}
	if s.pos >= s.src.len {
		return error('unexpected end of number in JSON')
	}
	if s.src[s.pos] == `0` {
		s.pos++
		if s.pos < s.src.len && s.src[s.pos] >= `0` && s.src[s.pos] <= `9` {
			return error('leading zero in JSON number at offset ${start}')
		}
	} else if s.src[s.pos] >= `1` && s.src[s.pos] <= `9` {
		s.pos++
		for s.pos < s.src.len && s.src[s.pos] >= `0` && s.src[s.pos] <= `9` {
			s.pos++
		}
	} else {
		return error('invalid JSON number at offset ${start}')
	}
	if s.pos < s.src.len && s.src[s.pos] == `.` {
		s.pos++
		if s.pos >= s.src.len || s.src[s.pos] < `0` || s.src[s.pos] > `9` {
			return error('invalid fractional part in JSON number at offset ${start}')
		}
		for s.pos < s.src.len && s.src[s.pos] >= `0` && s.src[s.pos] <= `9` {
			s.pos++
		}
	}
	if s.pos < s.src.len && (s.src[s.pos] == `e` || s.src[s.pos] == `E`) {
		s.pos++
		if s.pos < s.src.len && (s.src[s.pos] == `+` || s.src[s.pos] == `-`) {
			s.pos++
		}
		if s.pos >= s.src.len || s.src[s.pos] < `0` || s.src[s.pos] > `9` {
			return error('invalid exponent in JSON number at offset ${start}')
		}
		for s.pos < s.src.len && s.src[s.pos] >= `0` && s.src[s.pos] <= `9` {
			s.pos++
		}
	}
	num_str := s.src[start..s.pos]
	val := num_str.f64()
	if math.is_nan(val) || math.is_inf(val, 0) {
		return error('non-finite number in JSON at offset ${start}')
	}
}

fn (mut s S1JsonScanner) parse_object() ! {
	s.depth++
	if s.depth > s1_max_json_depth {
		return error('JSON nesting depth exceeds maximum of ${s1_max_json_depth}')
	}
	s.pos++ // '{'
	s.skip_ws()
	if s.pos < s.src.len && s.src[s.pos] == `}` {
		s.pos++
		s.depth--
		return
	}
	mut seen := map[string]bool{}
	for {
		s.skip_ws()
		if s.pos >= s.src.len || s.src[s.pos] != `"` {
			return error('expected string key in JSON object at offset ${s.pos}')
		}
		key := s.parse_string()!
		if key in seen {
			return error('duplicate object key: ${key}')
		}
		seen[key] = true
		s.skip_ws()
		if s.pos >= s.src.len || s.src[s.pos] != `:` {
			return error('expected colon after object key at offset ${s.pos}')
		}
		s.pos++
		s.parse_value()!
		s.skip_ws()
		if s.pos >= s.src.len {
			return error('unterminated JSON object')
		}
		if s.src[s.pos] == `,` {
			s.pos++
			continue
		}
		if s.src[s.pos] == `}` {
			s.pos++
			s.depth--
			return
		}
		return error('expected comma or closing brace in JSON object at offset ${s.pos}')
	}
}

fn (mut s S1JsonScanner) parse_array() ! {
	s.depth++
	if s.depth > s1_max_json_depth {
		return error('JSON nesting depth exceeds maximum of ${s1_max_json_depth}')
	}
	s.pos++ // '['
	s.skip_ws()
	if s.pos < s.src.len && s.src[s.pos] == `]` {
		s.pos++
		s.depth--
		return
	}
	for {
		s.parse_value()!
		s.skip_ws()
		if s.pos >= s.src.len {
			return error('unterminated JSON array')
		}
		if s.src[s.pos] == `,` {
			s.pos++
			continue
		}
		if s.src[s.pos] == `]` {
			s.pos++
			s.depth--
			return
		}
		return error('expected comma or closing bracket in JSON array at offset ${s.pos}')
	}
}

fn (mut s S1JsonScanner) parse_value() ! {
	s.skip_ws()
	if s.pos >= s.src.len {
		return error('unexpected end of JSON input')
	}
	c := s.src[s.pos]
	match c {
		`{` {
			s.parse_object()!
		}
		`[` {
			s.parse_array()!
		}
		`"` {
			_ = s.parse_string()!
		}
		`t` {
			if s.pos + 4 <= s.src.len && s.src[s.pos..s.pos + 4] == 'true' {
				s.pos += 4
			} else {
				return error('invalid literal at offset ${s.pos}')
			}
		}
		`f` {
			if s.pos + 5 <= s.src.len && s.src[s.pos..s.pos + 5] == 'false' {
				s.pos += 5
			} else {
				return error('invalid literal at offset ${s.pos}')
			}
		}
		`n` {
			if s.pos + 4 <= s.src.len && s.src[s.pos..s.pos + 4] == 'null' {
				s.pos += 4
			} else {
				return error('invalid literal at offset ${s.pos}')
			}
		}
		`-`, `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9` {
			s.parse_number()!
		}
		else {
			rem := s.src[s.pos..]
			if rem.starts_with('NaN') || rem.starts_with('Infinity') {
				return error('non-finite number not allowed in JSON at offset ${s.pos}')
			}
			return error('unexpected character in JSON at offset ${s.pos}')
		}
	}
}

pub fn validate_system_one_json(raw string) ! {
	if raw.trim_space().len == 0 {
		return error('empty JSON body')
	}
	mut sc := S1JsonScanner{
		src: raw
	}
	sc.parse_value()!
	sc.skip_ws()
	if sc.pos != sc.src.len {
		return error('trailing characters after JSON value at offset ${sc.pos}')
	}
}

// ===== Thread-Safe 24h Idempotency Store =====

pub enum SystemOneIdemState {
	in_progress
	completed
	failed
}

pub struct SystemOneIdemEntry {
pub mut:
	state          SystemOneIdemState
	body_hash      string
	request_id     string
	status_code    int
	response_body  string
	created_at_sec i64
	byte_size      int
}

@[heap]
pub struct SystemOneIdemStore {
pub mut:
	mu          sync.Mutex
	entries     map[string]SystemOneIdemEntry
	order       []string
	total_bytes int
}

pub fn new_system_one_idem_store() &SystemOneIdemStore {
	return &SystemOneIdemStore{
		entries: map[string]SystemOneIdemEntry{}
		order:   []string{}
	}
}

enum S1IdemAction {
	proceed
	replay
	in_progress
	conflict
	failed
}

struct S1IdemBeginOutcome {
	action      S1IdemAction
	status_code int
	body        string
	request_id  string
}

fn s1_canonical_body_hash(canonical_body string) string {
	return sha256.hexhash(canonical_body)
}

fn s1_idem_entry_bytes(key string, e SystemOneIdemEntry) int {
	return key.len + e.body_hash.len + e.response_body.len + e.request_id.len + 128
}

fn (mut st SystemOneIdemStore) evict_unlocked(now_sec i64) {
	for st.order.len > 0 {
		oldest := st.order[0]
		if entry := st.entries[oldest] {
			if now_sec - entry.created_at_sec >= s1_idem_ttl_sec {
				st.order = st.order[1..]
				st.total_bytes -= entry.byte_size
				if st.total_bytes < 0 {
					st.total_bytes = 0
				}
				st.entries.delete(oldest)
				continue
			}
		} else {
			st.order = st.order[1..]
			continue
		}
		break
	}
	for st.entries.len > s1_idem_max_entries
		|| (st.total_bytes > s1_idem_max_bytes && st.order.len > 1) {
		if st.order.len == 0 {
			break
		}
		oldest := st.order[0]
		st.order = st.order[1..]
		if entry := st.entries[oldest] {
			st.total_bytes -= entry.byte_size
			if st.total_bytes < 0 {
				st.total_bytes = 0
			}
			st.entries.delete(oldest)
		}
	}
}

fn (mut st SystemOneIdemStore) begin(key string, canonical_body string, req_id string) S1IdemBeginOutcome {
	now_sec := time.now().unix()
	body_hash := s1_canonical_body_hash(canonical_body)
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	st.evict_unlocked(now_sec)
	if existing := st.entries[key] {
		if now_sec - existing.created_at_sec < s1_idem_ttl_sec {
			if existing.body_hash != body_hash {
				return S1IdemBeginOutcome{
					action: .conflict
				}
			}
			match existing.state {
				.in_progress {
					return S1IdemBeginOutcome{
						action: .in_progress
					}
				}
				.failed {
					return S1IdemBeginOutcome{
						action: .failed
					}
				}
				.completed {
					st.order = st.order.filter(it != key)
					st.order << key
					return S1IdemBeginOutcome{
						action:      .replay
						status_code: existing.status_code
						body:        existing.response_body
						request_id:  existing.request_id
					}
				}
			}
		}
		st.total_bytes -= existing.byte_size
		if st.total_bytes < 0 {
			st.total_bytes = 0
		}
		st.entries.delete(key)
		st.order = st.order.filter(it != key)
	}
	mut entry := SystemOneIdemEntry{
		state:          .in_progress
		body_hash:      body_hash
		request_id:     req_id
		created_at_sec: now_sec
	}
	entry.byte_size = s1_idem_entry_bytes(key, entry)
	st.entries[key] = entry
	st.order << key
	st.total_bytes += entry.byte_size
	st.evict_unlocked(now_sec)
	return S1IdemBeginOutcome{
		action: .proceed
	}
}

fn (mut st SystemOneIdemStore) complete(key string, status_code int, body string, req_id string) {
	now_sec := time.now().unix()
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if mut entry := st.entries[key] {
		st.total_bytes -= entry.byte_size
		entry.state = .completed
		entry.status_code = status_code
		entry.response_body = body
		entry.request_id = req_id
		entry.byte_size = s1_idem_entry_bytes(key, entry)
		st.entries[key] = entry
		st.total_bytes += entry.byte_size
		if st.total_bytes < 0 {
			st.total_bytes = 0
		}
		st.evict_unlocked(now_sec)
	}
}

fn (mut st SystemOneIdemStore) fail(key string) {
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if mut entry := st.entries[key] {
		entry.state = .failed
		st.entries[key] = entry
	}
}

fn (mut st SystemOneIdemStore) release(key string) {
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if entry := st.entries[key] {
		st.total_bytes -= entry.byte_size
		if st.total_bytes < 0 {
			st.total_bytes = 0
		}
		st.entries.delete(key)
		st.order = st.order.filter(it != key)
	}
}

// ===== System One Headers & Error Builders =====

fn s1_apply_common_headers(mut hdr http.Header, req_id string, replayed bool) {
	reset_ts := time.now().unix() + 60
	hdr.set(.access_control_allow_origin, '*')
	hdr.set(.cache_control, 'no-store')
	hdr.set_custom('Access-Control-Expose-Headers', s1_expose_headers) or {}
	hdr.set_custom('X-Request-Id', req_id) or {}
	hdr.set_custom('X-System-One-Credits', '0') or {}
	hdr.set_custom('X-RateLimit-Limit', '6000') or {}
	hdr.set_custom('X-RateLimit-Remaining', '5999') or {}
	hdr.set_custom('X-RateLimit-Reset', reset_ts.str()) or {}
	if replayed {
		hdr.set_custom('X-Idempotency-Replayed', 'true') or {}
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
	hdr.set_custom('X-System-One-Error-Code', code) or {}
	hdr.set_custom('X-System-One-Error-Source', 'platform') or {}
	if code == 'request_in_progress' {
		hdr.set(.retry_after, '2')
	}
	body := '{"error":{"code":${jstr(code)},"message":${jstr(msg)},"source":"platform"}}'
	return http.new_response(
		status: status
		header: hdr
		body:   body
	)
}

fn is_valid_s1_idempotency_key(k string) bool {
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

fn is_valid_s1_question_id(id string) bool {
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

fn is_supported_s1_model(model_name string, served_name string) bool {
	if model_name == served_name {
		return true
	}
	return model_name in ['clairic', 'jev', 'clef', 'clef-flash', 'decisions', 'decider-v1-1']
}

// ===== System One Model Catalog & Public Config =====

fn system_one_models_catalog_json_with_vision(cfg config.RuntimeConfig, has_vision bool) string {
	served := cfg.served_name
	return '[{"name":${jstr(served)},"displayName":${jstr(served)},"description":"Engine Synthesis V native decision and chat model","pricing":{"inputPerMillion":0,"outputPerMillion":0,"creditsPerRequest":0},"capabilities":{"decisions":true,"extraction":true,"noul":true,"choice":true,"score":true,"vision":${has_vision}},"limits":{"bytes":${s1_max_body_bytes},"maxQuestions":${s1_max_questions},"maxChoiceOptions":${s1_max_choice_options},"minChoiceOptions":${s1_min_choice_options},"minScoreLevels":${s1_min_score_levels},"maxScoreLevels":${s1_max_score_levels},"maxContextTokens":${cfg.max_seq_len}}},{"name":"clairic","displayName":"Clairic","description":"Structured extraction and decision alias backed by Engine Synthesis V","pricing":{"inputPerMillion":0,"outputPerMillion":0,"creditsPerRequest":0},"capabilities":{"decisions":true,"extraction":true,"noul":true,"choice":true,"score":true,"vision":${has_vision}},"limits":{"bytes":${s1_max_body_bytes},"maxQuestions":${s1_max_questions},"maxChoiceOptions":${s1_max_choice_options},"minChoiceOptions":${s1_min_choice_options},"minScoreLevels":${s1_min_score_levels},"maxScoreLevels":${s1_max_score_levels},"maxFields":${s1_max_extraction_fields},"maxContextTokens":${cfg.max_seq_len}}}]'
}

fn (mut h Handler) handle_system_one_config(req http.Request) http.Response {
	if req.method != .get {
		req_id := h.next_hex_id('s1')
		return s1_err_resp(.method_not_allowed, 'method_not_allowed', 'GET required on /api/system-one/config',
			req_id)
	}
	cfg := h.cfg_store.snapshot()
	h.mu.@lock()
	free_pages := if h.pt != unsafe { nil } { h.pt.free_list.len } else { 0 }
	h.mu.unlock()
	h.metrics.mu.@lock()
	active_jobs := h.metrics.active_jobs
	h.metrics.mu.unlock()
	eff_kv := config.total_context_tokens(cfg)
	has_vision := h.opts.model != unsafe { nil } && h.opts.model.has_vision_encoder()
	models_json := system_one_models_catalog_json_with_vision(cfg, has_vision)
	body := '{"name":"engine-synthesis","defaultModel":${jstr(cfg.served_name)},"contract":"typesafe-2026-09-18","ready":true,"models":${models_json},"limits":{"bytes":${s1_max_body_bytes},"maxQuestions":${s1_max_questions},"maxChoiceOptions":${s1_max_choice_options},"minChoiceOptions":${s1_min_choice_options},"minScoreLevels":${s1_min_score_levels},"maxScoreLevels":${s1_max_score_levels},"questionNameLength":${s1_max_question_name_len},"questionNamePattern":"^[A-Za-z0-9_.-]+$","requiresInstructions":true},"concurrency":{"max_slots":${cfg.max_batch_size},"active_jobs":${active_jobs},"total_kv_tokens":${eff_kv},"free_kv_pages":${free_pages}}}'
	return json_resp(.ok, body)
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
		qtype := match qtype_any {
			string { qtype_any }
			else { return error('question `${qid}` field `type` must be a string') }
		}
		if qtype !in ['noul', 'choice', 'score'] {
			return error('question `${qid}` has invalid type `${qtype}` (expected noul, choice, or score)')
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
					crit_map := match crit_any {
						map[string]json2.Any { crit_any }
						else { return error('question `${qid}` field `criteria` must be an object') }
					}
					for ck, cv in crit_map {
						if ck != 'true' && ck != 'false' {
							return error('question `${qid}` noul criteria key `${ck}` invalid (only true/false allowed)')
						}
						cv_str := match cv {
							string { cv }
							else { return error('question `${qid}` criteria value for `${ck}` must be a string') }
						}
						if ck == 'true' {
							tc = cv_str
						} else {
							fc = cv_str
						}
					}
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
								else { return error('choice question `${qid}` option `${ok}` description must be a string') }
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
								else { return error('choice question `${qid}` option must be a string') }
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
					ls := match item {
						string { item }
						else { return error('score question `${qid}` level ${idx} must be a non-null string') }
					}
					levels << ls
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

fn (mut h Handler) build_choice_markers(n int) !([]string, []u32) {
	mut markers := []string{cap: n}
	mut tok_ids := []u32{cap: n}
	mut used_ids := map[u32]bool{}
	mut used_strs := map[string]bool{}
	alphabet := 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
	for i := 0; i < alphabet.len && markers.len < n; i++ {
		m := alphabet[i..i + 1]
		ids := h.encode_prompt(m)
		if ids.len == 1 && ids[0] !in used_ids {
			used_ids[ids[0]] = true
			used_strs[m] = true
			markers << m
			tok_ids << ids[0]
		}
	}
	// Extended option catalogs (>62 options): select real distinct single-token printable
	// markers from the loaded tokenizer vocabulary — never synthesize arbitrary vocab IDs.
	if markers.len < n && h.vocab_strs.len > 0 {
		for tid_i, raw_tok in h.vocab_strs {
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
			enc := h.encode_prompt(raw_tok)
			if enc.len == 1 && enc[0] == tid {
				used_ids[tid] = true
				used_strs[raw_tok] = true
				markers << raw_tok
				tok_ids << tid
			}
		}
	}
	// Fallback for no-tokenizer byte-ID mode (printable ASCII single bytes 0x21..0x7e).
	if markers.len < n && h.tok == none {
		for b := u8(0x21); b <= u8(0x7e) && markers.len < n; b++ {
			if b == `:` || b == `,` || b == `"` || b == `\\` {
				continue
			}
			m := [b].bytestr()
			if m in used_strs {
				continue
			}
			ids := h.encode_prompt(m)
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

fn s1_softmax_and_confidence(logits []f32) ([]f64, int, f64) {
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
			sanitize_f64(math.exp(fl - max_l))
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
		probs << sanitize_f64(e / sum_exp)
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
	mut conf := sanitize_f64(p_max - p_second)
	if conf < 0.0 {
		conf = 0.0
	} else if conf > 1.0 {
		conf = 1.0
	}
	return probs, best_idx, conf
}

fn s1_log_sum_exp(vals []f64) f64 {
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
		s += sanitize_f64(math.exp(v - m))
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

fn (mut h Handler) eval_s1_question(state string, q S1ParsedQuestion) S1QuestionEvalResult {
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
			], []tokenizer.ChatTool{}, false, false, '')

			mut cand_ids := []u32{}
			mut is_yes := []bool{}
			mut seen_t := map[u32]bool{}
			for tok_s in ['Yes', 'yes'] {
				ids := h.encode_prompt(tok_s)
				if ids.len > 0 && ids[0] !in seen_t {
					seen_t[ids[0]] = true
					cand_ids << ids[0]
					is_yes << true
				}
			}
			for tok_s in ['No', 'no'] {
				ids := h.encode_prompt(tok_s)
				if ids.len > 0 && ids[0] !in seen_t {
					seen_t[ids[0]] = true
					cand_ids << ids[0]
					is_yes << false
				}
			}
			logits, in_toks, _, _ := h.run_decision_logits(prompt, cand_ids) or {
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
			return S1QuestionEvalResult{
				id:           q.id
				answer_json:  '{"type":"noul","noul":${p_true:.6f}}'
				input_tokens: in_toks
			}
		}
		'choice' {
			markers, cand_ids := h.build_choice_markers(q.opt_names.len) or {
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
			], []tokenizer.ChatTool{}, false, false, '')

			logits, in_toks, _, _ := h.run_decision_logits(prompt, cand_ids) or {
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
				probs_sb.write_string('${jstr(name)}:${p:.6f}')
			}
			probs_sb.write_string('}')
			chosen := if best_idx < q.opt_names.len { q.opt_names[best_idx] } else { q.opt_names[0] }
			return S1QuestionEvalResult{
				id:           q.id
				answer_json:  '{"type":"choice","choice":${jstr(chosen)},"confidence":${conf:.6f},"probabilities":${probs_sb.str()}}'
				input_tokens: in_toks
			}
		}
		else {
			// score
			pb.write_string('Scale:\n')
			mut cand_ids := []u32{cap: q.levels.len}
			for i, desc in q.levels {
				pb.write_string('${i}: ${desc}\n')
				ids := h.encode_prompt('${i}')
				cand_ids << if ids.len > 0 { ids[0] } else { u32(i + 1) }
			}
			pb.write_string('Answer with a single digit from 0 to ${q.levels.len - 1}:')
			prompt := tokenizer.render_chat_prompt([
				tokenizer.ChatMessage{
					role:    'user'
					content: pb.str()
				},
			], []tokenizer.ChatTool{}, false, false, '')

			logits, in_toks, _, _ := h.run_decision_logits(prompt, cand_ids) or {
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
				legend_sb.write_string('"${i}":${jstr(desc)}')
			}
			probs_sb.write_string('}')
			legend_sb.write_string('}')
			return S1QuestionEvalResult{
				id:           q.id
				answer_json:  '{"type":"score","score":${expected_score:.6f},"confidence":${conf:.6f},"probabilities":${probs_sb.str()},"legend":${legend_sb.str()}}'
				input_tokens: in_toks
			}
		}
	}
}

// ===== Extraction Mode (Clairic `fields`) =====

struct S1ParsedField {
	name         string
	ftype        string
	description  string
	decimals     int = -1
	nullable     bool
	enum_vals    []string
	schema_json  string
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
		sb.write_string('"type":[${jstr(json_type)},"null"]')
	} else {
		sb.write_string('"type":${jstr(json_type)}')
	}
	if desc.len > 0 {
		sb.write_string(',"description":${jstr(desc)}')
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
			ev_json << jstr(s)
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

fn parse_s1_fields(f_any json2.Any) ![]S1ParsedField {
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

fn extract_json_object_text(raw string) string {
	trimmed := raw.trim_space()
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

fn format_rounded_number(val f64, decimals int) string {
	clean := sanitize_f64(val)
	if decimals < 0 {
		return '${clean}'
	}
	d := if decimals > 12 { 12 } else { decimals }
	scale := math.pow10(d)
	rounded := sanitize_f64(math.round(clean * scale) / scale)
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
				jstr(f.enum_vals[0])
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

fn coerce_s1_extracted_fields(raw_text string, fields []S1ParsedField) string {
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
		sb.write_string('${jstr(f.name)}:')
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
						sb.write_string(jstr(sval))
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
							sb.write_string(jstr(matched))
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
					sb.write_string(jstr(sval))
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

// ===== Main System One Endpoint: POST /v1/systemone and POST /evaluate =====

fn (mut h Handler) handle_system_one(req http.Request) http.Response {
	req_id := h.next_hex_id('s1')
	if req.method != .post {
		return s1_err_resp(.method_not_allowed, 'method_not_allowed', 'POST required on System One endpoint',
			req_id)
	}
	ct_raw := req.header.get(.content_type) or { '' }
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

	// Validate full request schema BEFORE claiming the Idempotency-Key so invalid
	// requests never poison an idempotency key for 24h.
	cfg := h.cfg_store.snapshot()
	mut actual_model := cfg.served_name
	if mo := req_map['model'] {
		match mo {
			string {
				if mo.trim_space().len == 0 {
					return s1_err_resp(.unprocessable_entity, 'invalid_request', '`model` must be a non-empty string',
						req_id)
				}
				if !is_supported_s1_model(mo, cfg.served_name) {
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
	state := match state_any {
		string { state_any }
		else {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', '`state` must be a string',
				req_id)
		}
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
	if (has_questions && has_fields) || (!has_questions && !has_fields) {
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
		parsed_fields = parse_s1_fields(req_map['fields'] or { json2.Any('') }) or {
			return s1_err_resp(.unprocessable_entity, 'invalid_request', '${err}', req_id)
		}
		if rd := req_map['reference_date'] {
			match rd {
				string { ref_date = rd }
				json2.Null {}
				else {
					return s1_err_resp(.unprocessable_entity, 'invalid_request', '`reference_date` must be a string',
						req_id)
				}
			}
		}
		if opts_any := req_map['options'] {
			match opts_any {
				map[string]json2.Any {}
				json2.Null {}
				else {
					return s1_err_resp(.unprocessable_entity, 'invalid_request', '`options` must be an object',
						req_id)
				}
			}
		}
	}

	// Check 24h Idempotency Store only after schema validation passes.
	canonical_body := req.data.trim_space()
	if has_idem && h.s1_idem != unsafe { nil } {
		outcome := h.s1_idem.begin(idem_key, canonical_body, req_id)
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
		if has_idem && !idem_finalized && h.s1_idem != unsafe { nil } {
			h.s1_idem.fail(idem_key)
		}
	}

	// ===== Decision Mode (`questions`) =====
	if has_questions {
		questions := parsed_questions
		mut results := []S1QuestionEvalResult{len: questions.len}
		// Evaluate question 0 first so RadixTree caches the shared `state` prefix.
		results[0] = h.eval_s1_question(state, questions[0])
		if questions.len > 1 {
			mut threads := []thread S1QuestionEvalResult{cap: questions.len - 1}
			for i := 1; i < questions.len; i++ {
				q_item := questions[i]
				mut h_ptr := &h
				threads << spawn fn [mut h_ptr, state, q_item] () S1QuestionEvalResult {
					return h_ptr.eval_s1_question(state, q_item)
				}()
			}
			for i, th in threads {
				results[i + 1] = th.wait()
			}
		}
		mut total_in := 0
		mut ans_sb := strings.new_builder(256)
		ans_sb.write_string('{')
		for i, r in results {
			if r.err_msg.len > 0 {
				if r.err_msg.contains('overloaded') {
					if has_idem && h.s1_idem != unsafe { nil } {
						h.s1_idem.release(idem_key)
						idem_finalized = true
					}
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
			ans_sb.write_string('${jstr(r.id)}:${r.answer_json}')
		}
		ans_sb.write_string('}')
		body := '{"model":${jstr(actual_model)},"answers":${ans_sb.str()},"usage":{"input_tokens":${total_in},"output_tokens":0}}'
		if has_idem && h.s1_idem != unsafe { nil } {
			h.s1_idem.complete(idem_key, 200, body, req_id)
			idem_finalized = true
		}
		budget := h.compute_budget_for_request(total_in, cognition.SamplerParams{ max_tokens: 1 },
			false, RequestForwardExtras{
			is_decision_only: true
		})
		return with_budget_headers(s1_json_resp(.ok, body, req_id, false), budget)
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
		props_sb.write_string('${jstr(f.name)}:${f.schema_json}')
		req_fields_json << jstr(f.name)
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
	], []tokenizer.ChatTool{}, false, false, '')

	// Fold the deterministic opening JSON template (`{"<first_key>":"`) directly
	// into the assistant turn prefill so token 0 is immediately the first field
	// value (skipping the opening `{` decode step and first fast-forward pass).
	mut init_prefix := ''
	if h.opts.infer_fn == none {
		if mut tc0 := build_template_controller('', rf_json, false) {
			init_prefix = tc0.next_fast_forward_chunk()
		}
	}
	prompt := if init_prefix.len > 0 { base_prompt + init_prefix } else { base_prompt }

	ext_max_toks := if fields.len * 64 > 256 { fields.len * 64 } else { 256 }
	mut params := cognition.SamplerParams{
		temperature: 0.0
		max_tokens:  ext_max_toks
	}
	params = cognition.normalize_sampler_params(params)
	fwd_extras := RequestForwardExtras{
		is_extraction:        true
		extraction_fields:    fields.len
		prefilled_tpl_prefix: init_prefix
	}
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(false, 0, ?bool(none))

	deltas, prompt_toks, comp_toks, _, _, finish_reason, _ := h.run_scheduled_request_opts(prompt,
		params, loop_dec, false, '', rf_json, fwd_extras)
	if finish_reason == 'overloaded' {
		if has_idem && h.s1_idem != unsafe { nil } {
			h.s1_idem.release(idem_key)
			idem_finalized = true
		}
		return s1_err_resp(.service_unavailable, 'overloaded', 'Scheduler capacity exceeded',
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
	extracted_json := coerce_s1_extracted_fields(out_sb.str(), fields)
	body := '{"model":${jstr(actual_model)},"fields":${extracted_json},"usage":{"input_tokens":${prompt_toks},"output_tokens":${comp_toks}}}'
	if has_idem && h.s1_idem != unsafe { nil } {
		h.s1_idem.complete(idem_key, 200, body, req_id)
		idem_finalized = true
	}
	budget := h.compute_budget_for_request(prompt_toks, params, false, fwd_extras)
	return with_budget_headers(s1_json_resp(.ok, body, req_id, false), budget)
}
