module openai

import crypto.sha256
import json2
import math
import strings
import sync
import time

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
	byte_size      i64
}

@[heap]
pub struct SystemOneIdemStore {
pub mut:
	mu          sync.Mutex
	entries     map[string]SystemOneIdemEntry
	order       []string
	total_bytes i64
}

pub fn new_system_one_idem_store() &SystemOneIdemStore {
	return &SystemOneIdemStore{
		entries: map[string]SystemOneIdemEntry{}
		order:   []string{}
	}
}

pub enum S1IdemAction {
	proceed
	replay
	in_progress
	conflict
	failed
}

pub struct S1IdemBeginOutcome {
pub:
	action      S1IdemAction
	status_code int
	body        string
	request_id  string
}

fn s1_canonical_body_hash(canonical_body string) string {
	return sha256.hexhash(canonical_body)
}

fn s1_idem_entry_bytes(key string, e SystemOneIdemEntry) i64 {
	return i64(key.len) + i64(e.body_hash.len) + i64(e.response_body.len) + i64(e.request_id.len) +
		i64(128)
}

fn (mut st SystemOneIdemStore) evict_unlocked(now_sec i64) {
	// Full TTL sweep: replay moves keys to the tail of st.order without resetting
	// created_at_sec, so stopping at the first non-expired key would leave stale entries.
	mut kept := []string{cap: st.order.len}
	for k in st.order {
		if entry := st.entries[k] {
			if now_sec - entry.created_at_sec >= s1_idem_ttl_sec {
				st.total_bytes -= entry.byte_size
				if st.total_bytes < 0 {
					st.total_bytes = 0
				}
				st.entries.delete(k)
				continue
			}
			kept << k
		}
	}
	st.order = kept
	for st.entries.len > s1_idem_max_entries
		|| (st.total_bytes > i64(s1_idem_max_bytes) && st.order.len > 0) {
		if st.order.len == 0 {
			break
		}
		oldest := st.order[0]
		st.order = st.order[1..].clone()
		if entry := st.entries[oldest] {
			st.total_bytes -= entry.byte_size
			if st.total_bytes < 0 {
				st.total_bytes = 0
			}
			st.entries.delete(oldest)
		}
	}
}

pub fn (mut st SystemOneIdemStore) begin(key string, canonical_body string, req_id string) S1IdemBeginOutcome {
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
	if entry.byte_size > i64(s1_idem_max_bytes) {
		return S1IdemBeginOutcome{
			action: .proceed
		}
	}
	st.entries[key] = entry
	st.order << key
	st.total_bytes += entry.byte_size
	st.evict_unlocked(now_sec)
	return S1IdemBeginOutcome{
		action: .proceed
	}
}

pub fn (mut st SystemOneIdemStore) complete(key string, status_code int, body string, req_id string) {
	now_sec := time.now().unix()
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if mut entry := st.entries[key] {
		st.total_bytes -= entry.byte_size
		if st.total_bytes < 0 {
			st.total_bytes = 0
		}
		entry.state = .completed
		entry.status_code = status_code
		entry.response_body = body
		entry.request_id = req_id
		entry.byte_size = s1_idem_entry_bytes(key, entry)
		if entry.byte_size > i64(s1_idem_max_bytes) {
			st.entries.delete(key)
			st.order = st.order.filter(it != key)
			return
		}
		st.entries[key] = entry
		st.total_bytes += entry.byte_size
		st.evict_unlocked(now_sec)
	}
}

pub fn (mut st SystemOneIdemStore) fail(key string) {
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if mut entry := st.entries[key] {
		entry.state = .failed
		st.entries[key] = entry
	}
}

pub fn (mut st SystemOneIdemStore) release(key string) {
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

// ===== Extraction Request Field Validators =====

fn truncate_s1_key(k string) string {
	if k.len <= 64 {
		return k
	}
	mut cut := 64
	for cut > 0 && (k[cut] & 0xc0) == 0x80 {
		cut--
	}
	return '${k[..cut]}...'
}

fn ascii_uint(s string, start int, n int) int {
	if start < 0 || start + n > s.len {
		return -1
	}
	mut v := 0
	for i := start; i < start + n; i++ {
		if s[i] < `0` || s[i] > `9` {
			return -1
		}
		v = v * 10 + int(s[i] - `0`)
	}
	return v
}

fn is_valid_s1_reference_date(rd string) bool {
	if rd.len < 10 || rd.len > 35 || rd[4] != `-` || rd[7] != `-` {
		return false
	}
	y := ascii_uint(rd, 0, 4)
	m := ascii_uint(rd, 5, 2)
	d := ascii_uint(rd, 8, 2)
	leap := (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
	max_days := [0, 31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
	if y < 1 || m < 1 || m > 12 || d < 1 || d > max_days[m] {
		return false
	}
	if rd.len == 10 {
		return true
	}
	if rd.len < 19 || rd[10] != `T` || rd[13] != `:` || rd[16] != `:` {
		return false
	}
	hh := ascii_uint(rd, 11, 2)
	mm := ascii_uint(rd, 14, 2)
	ss := ascii_uint(rd, 17, 2)
	if hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59 {
		return false
	}
	mut i := 19
	if i < rd.len && rd[i] == `.` {
		i++
		f_start := i
		for i < rd.len && rd[i] >= `0` && rd[i] <= `9` {
			i++
		}
		if i == f_start || i - f_start > 9 {
			return false
		}
	}
	if i == rd.len {
		return true
	}
	if rd[i] == `Z` {
		return i + 1 == rd.len
	}
	if (rd[i] == `+` || rd[i] == `-`) && i + 6 == rd.len && rd[i + 3] == `:` {
		oh := ascii_uint(rd, i + 1, 2)
		om := ascii_uint(rd, i + 4, 2)
		return oh >= 0 && oh <= 23 && om >= 0 && om <= 59
	}
	return false
}

fn validate_s1_options(opts_any json2.Any) ! {
	if opts_any is json2.Null {
		return
	}
	if opts_any is map[string]json2.Any {
		mut keys := opts_any.keys()
		keys.sort()
		for k in keys {
			if k !in ['include_quantiles', 'return_state_text'] {
				return error('unsupported option `${truncate_s1_key(k)}`')
			}
			v := opts_any[k] or { continue }
			if v !is bool {
				return error('`options.${k}` must be a boolean')
			}
			if v.bool() {
				return error('option `${k}` is not supported by this backend')
			}
		}
		return
	}
	return error('`options` must be an object')
}
