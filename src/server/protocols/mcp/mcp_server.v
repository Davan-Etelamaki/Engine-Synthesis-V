module mcp

import contracts
import crypto.rand as crand
import json2
import net.http
import os
import server.security
import server.wire
import sync
import time

const mcp_max_response_bytes = 256 * 1024
const mcp_untrusted_text_max_bytes = 64 * 1024
const mcp_max_id_bytes = 128
const mcp_max_passages = 256
const mcp_max_session_id_bytes = 128
const mcp_max_sessions = 1024
const mcp_max_sessions_per_caller = 16
const mcp_session_ttl_ns = i64(3600) * 1_000_000_000
const mcp_session_max_lifetime_ns = i64(24) * 3600 * 1_000_000_000
const mcp_session_header = 'Mcp-Session-Id'
const mcp_json_max_depth = 64
const mcp_json_max_fields = 1000
const mcp_json_max_values = 500_000
const mcp_json_max_key_bytes = 16 * 1024
const mcp_json_max_frame_key_bytes = 256 * 1024
const mcp_json_max_total_key_bytes = 1024 * 1024

struct McpJsonFrame {
mut:
	is_obj    bool
	expect    u8
	count     int
	key_bytes int
	keys      map[string]bool
}

struct McpCallerIdentity {
	principal_hash string
	token_hash     string
	conn_hash      string
}

struct McpSessionBinding {
	principal_hash string
	token_hash     string
	conn_hash      string
	created_ns     i64
	last_seen_ns   i64
}

// McpSessionPinTable stores hashed connection- and principal-bound MCP session pins
// with bounded capacity and monotonic TTL expiry (zero raw tokens or session IDs stored).
@[heap]
pub struct McpSessionPinTable {
mut:
	mu             sync.Mutex
	sessions       map[string]McpSessionBinding
	ttl_ns         i64 = mcp_session_ttl_ns
	max_entries    int = mcp_max_sessions
	max_per_caller int = mcp_max_sessions_per_caller
}

pub fn new_mcp_session_pin_table() &McpSessionPinTable {
	return &McpSessionPinTable{
		sessions:       map[string]McpSessionBinding{}
		ttl_ns:         mcp_session_ttl_ns
		max_entries:    mcp_max_sessions
		max_per_caller: mcp_max_sessions_per_caller
	}
}

fn mcp_hash_field(domain string, val string) string {
	return security.sha256_hex_str('${domain}\x00${val.len}:${val}')
}

fn mcp_caller_identity(ctx &McpCtx, presented_key string) McpCallerIdentity {
	return McpCallerIdentity{
		principal_hash: mcp_hash_field('esv-mcp-principal-v1', ctx.principal_id.trim_space())
		token_hash:     mcp_hash_field('esv-mcp-token-v1', presented_key.trim_space())
		conn_hash:      mcp_hash_field('esv-mcp-conn-v1', ctx.conn_scope.trim_space())
	}
}

fn mcp_is_valid_session_id(sid string) bool {
	if sid.len == 0 || sid.len > mcp_max_session_id_bytes {
		return false
	}
	for b in sid.bytes() {
		if b < 0x21 || b > 0x7e {
			return false
		}
	}
	return true
}

fn mcp_extract_session_id(req http.Request) (string, bool, bool) {
	mut found := false
	mut sid := ''
	for k in req.header.keys() {
		if k.to_lower() != 'mcp-session-id' {
			continue
		}
		vals := req.header.custom_values(k)
		if vals.len == 0 {
			continue
		}
		for raw_v in vals {
			v := raw_v.trim_space()
			if found {
				// Duplicate Mcp-Session-Id headers fail closed to block smuggling.
				return '', true, true
			}
			found = true
			sid = v
		}
	}
	if !found {
		return '', false, false
	}
	if !mcp_is_valid_session_id(sid) {
		return '', true, true
	}
	return sid, true, false
}

fn mcp_generate_session_id() !string {
	raw := crand.bytes(32)!
	return raw.hex()
}

fn (t &McpSessionPinTable) max_lifetime_ns() i64 {
	ttl := if t.ttl_ns > 0 { t.ttl_ns } else { mcp_session_ttl_ns }
	if ttl < mcp_session_max_lifetime_ns / 4 {
		return ttl * 4
	}
	return mcp_session_max_lifetime_ns
}

fn mcp_caller_partition_key(principal_hash string, token_hash string) string {
	return '${principal_hash}:${token_hash}'
}

fn (mut t McpSessionPinTable) prune_for_caller_locked(id McpCallerIdentity, now_ns i64) {
	ttl := if t.ttl_ns > 0 { t.ttl_ns } else { mcp_session_ttl_ns }
	max_life := t.max_lifetime_ns()
	mut expired := []string{}
	for k, b in t.sessions {
		if now_ns < b.created_ns || now_ns < b.last_seen_ns || (now_ns - b.last_seen_ns) >= ttl
			|| (now_ns - b.created_ns) >= max_life {
			expired << k
		}
	}
	for k in expired {
		t.sessions.delete(k)
	}
	caller_key := mcp_caller_partition_key(id.principal_hash, id.token_hash)
	per_caller_cap := if t.max_per_caller > 0 {
		t.max_per_caller
	} else {
		mcp_max_sessions_per_caller
	}
	for {
		mut caller_cnt := 0
		mut oldest_key := ''
		mut oldest_ns := i64(0)
		mut has_oldest := false
		for k, b in t.sessions {
			if mcp_caller_partition_key(b.principal_hash, b.token_hash) != caller_key {
				continue
			}
			caller_cnt++
			if !has_oldest || b.last_seen_ns < oldest_ns {
				oldest_key = k
				oldest_ns = b.last_seen_ns
				has_oldest = true
			}
		}
		if caller_cnt < per_caller_cap || !has_oldest {
			break
		}
		t.sessions.delete(oldest_key)
	}
	cap_limit := if t.max_entries > 0 { t.max_entries } else { mcp_max_sessions }
	mut counts := map[string]int{}
	if t.sessions.len >= cap_limit {
		for _, b in t.sessions {
			pk := mcp_caller_partition_key(b.principal_hash, b.token_hash)
			counts[pk] = counts[pk] + 1
		}
	}
	for t.sessions.len >= cap_limit {
		// Evict from the caller holding the most active sessions (oldest first)
		// so a single flooding principal/token cannot evict smaller callers.
		mut victim_key := ''
		mut victim_pk := ''
		mut victim_cnt := 0
		mut victim_ns := i64(0)
		mut has_victim := false
		for k, b in t.sessions {
			pk := mcp_caller_partition_key(b.principal_hash, b.token_hash)
			cnt := counts[pk]
			if !has_victim || cnt > victim_cnt || (cnt == victim_cnt && b.last_seen_ns < victim_ns) {
				victim_key = k
				victim_pk = pk
				victim_cnt = cnt
				victim_ns = b.last_seen_ns
				has_victim = true
			}
		}
		if !has_victim {
			break
		}
		t.sessions.delete(victim_key)
		counts[victim_pk] = counts[victim_pk] - 1
	}
}

fn (mut t McpSessionPinTable) issue_locked(raw_sid string, id McpCallerIdentity, now_ns i64) {
	sid_key := mcp_hash_field('esv-mcp-sid-v1', raw_sid)
	if sid_key !in t.sessions {
		t.prune_for_caller_locked(id, now_ns)
	}
	t.sessions[sid_key] = McpSessionBinding{
		principal_hash: id.principal_hash
		token_hash:     id.token_hash
		conn_hash:      id.conn_hash
		created_ns:     now_ns
		last_seen_ns:   now_ns
	}
}

fn (mut t McpSessionPinTable) issue_at(raw_sid string, id McpCallerIdentity, now_override ?i64) {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	now_ns := now_override or { time.sys_mono_now() }
	t.issue_locked(raw_sid, id, now_ns)
}

fn (mut t McpSessionPinTable) revoke_raw(raw_sid string) {
	sid_key := mcp_hash_field('esv-mcp-sid-v1', raw_sid)
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	t.sessions.delete(sid_key)
}

fn (mut t McpSessionPinTable) revoke_locked(raw_sid string, id McpCallerIdentity, now_ns i64) bool {
	sid_key := mcp_hash_field('esv-mcp-sid-v1', raw_sid)
	b := t.sessions[sid_key] or { return false }
	ttl := if t.ttl_ns > 0 { t.ttl_ns } else { mcp_session_ttl_ns }
	max_life := t.max_lifetime_ns()
	if now_ns < b.created_ns || now_ns < b.last_seen_ns || (now_ns - b.last_seen_ns) >= ttl
		|| (now_ns - b.created_ns) >= max_life {
		t.sessions.delete(sid_key)
		return false
	}
	p_ok := security.constant_time_eq(b.principal_hash, id.principal_hash)
	t_ok := security.constant_time_eq(b.token_hash, id.token_hash)
	c_ok := security.constant_time_eq(b.conn_hash, id.conn_hash)
	if !(p_ok && t_ok && c_ok) {
		return false
	}
	t.sessions.delete(sid_key)
	return true
}

fn (mut t McpSessionPinTable) revoke_at(raw_sid string, id McpCallerIdentity, now_override ?i64) bool {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	now_ns := now_override or { time.sys_mono_now() }
	return t.revoke_locked(raw_sid, id, now_ns)
}

fn (mut t McpSessionPinTable) verify_locked(raw_sid string, id McpCallerIdentity, now_ns i64) bool {
	sid_key := mcp_hash_field('esv-mcp-sid-v1', raw_sid)
	b := t.sessions[sid_key] or { return false }
	ttl := if t.ttl_ns > 0 { t.ttl_ns } else { mcp_session_ttl_ns }
	max_life := t.max_lifetime_ns()
	if now_ns < b.created_ns || now_ns < b.last_seen_ns || (now_ns - b.last_seen_ns) >= ttl
		|| (now_ns - b.created_ns) >= max_life {
		t.sessions.delete(sid_key)
		return false
	}
	// Evaluate all three constant-time checks unconditionally to avoid timing oracles.
	p_ok := security.constant_time_eq(b.principal_hash, id.principal_hash)
	t_ok := security.constant_time_eq(b.token_hash, id.token_hash)
	c_ok := security.constant_time_eq(b.conn_hash, id.conn_hash)
	if !(p_ok && t_ok && c_ok) {
		return false
	}
	t.sessions[sid_key] = McpSessionBinding{
		principal_hash: b.principal_hash
		token_hash:     b.token_hash
		conn_hash:      b.conn_hash
		created_ns:     b.created_ns
		last_seen_ns:   now_ns
	}
	return true
}

fn (mut t McpSessionPinTable) verify_at(raw_sid string, id McpCallerIdentity, now_override ?i64) bool {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	now_ns := now_override or { time.sys_mono_now() }
	return t.verify_locked(raw_sid, id, now_ns)
}

// McpCtx carries narrow caller-injected capabilities for pure MCP JSON-RPC translation.
@[heap]
pub struct McpCtx {
pub mut:
	served_name          string
	max_seq_len          int
	auth_ok              bool
	active_key           string
	session_nonce        string
	principal_id         string
	conn_scope           string
	session_pins         &McpSessionPinTable                      = new_mcp_session_pin_table()
	authorize_scope      fn (http.Request, string) (bool, string) = unsafe { nil }
	props_status         fn (http.Request) http.Response          = unsafe { nil }
	telemetry_json_fn    fn () (string, bool)                     = unsafe { nil }
	knobs_get_fn         fn () string                                                          = unsafe { nil }
	knobs_set_fn         fn (map[string]string) !u64                                           = unsafe { nil }
	sanitize_boundary_fn fn (string) string                                                    = unsafe { nil }
	benchmark_fn         fn () http.Response                                                   = unsafe { nil }
	prewarm_fn           fn (string) (int, bool, string)                                       = unsafe { nil }
	csr_search_fn        fn (string, []string, int, int) (string, bool)                        = unsafe { nil }
	scrubber_factory     fn (max_secrets int, min_secret_len int) contracts.SecretScrubberPort = unsafe { nil }
}

fn mcp_err_http_resp(status http.Status, msg string, code string) http.Response {
	body := '{"error":{"message":${json2.encode(msg)},"type":"invalid_request_error","code":${json2.encode(code)}}}'
	return http.new_response(
		status: status
		header: http.new_header(key: .content_type, value: 'application/json')
		body:   body
	)
}

fn mcp_hex_digit_val(b u8) int {
	if b >= `0` && b <= `9` {
		return int(b - `0`)
	}
	if b >= `a` && b <= `f` {
		return int(b - `a`) + 10
	}
	if b >= `A` && b <= `F` {
		return int(b - `A`) + 10
	}
	return -1
}

fn mcp_parse_hex4(raw string, start int) !u32 {
	if start + 4 > raw.len {
		return error('json_preflight: truncated unicode escape')
	}
	mut v := u32(0)
	for j := 0; j < 4; j++ {
		d := mcp_hex_digit_val(raw[start + j])
		if d < 0 {
			return error('json_preflight: invalid unicode escape hex digit')
		}
		v = (v << 4) | u32(d)
	}
	return v
}

fn mcp_utf8_cp_len(cp u32) int {
	if cp <= 0x7f {
		return 1
	}
	if cp <= 0x7ff {
		return 2
	}
	if cp <= 0xffff {
		return 3
	}
	return 4
}

fn mcp_append_utf8_cp(mut out []u8, cp u32) {
	if cp <= 0x7f {
		out << u8(cp)
	} else if cp <= 0x7ff {
		out << u8(0xc0 | (cp >> 6))
		out << u8(0x80 | (cp & 0x3f))
	} else if cp <= 0xffff {
		out << u8(0xe0 | (cp >> 12))
		out << u8(0x80 | ((cp >> 6) & 0x3f))
		out << u8(0x80 | (cp & 0x3f))
	} else {
		out << u8(0xf0 | (cp >> 18))
		out << u8(0x80 | ((cp >> 12) & 0x3f))
		out << u8(0x80 | ((cp >> 6) & 0x3f))
		out << u8(0x80 | (cp & 0x3f))
	}
}

fn mcp_valid_utf8_seq_len(raw string, i int) int {
	b := raw[i]
	if (b & 0xe0) == 0xc0 && b >= 0xc2 && i + 1 < raw.len && (raw[i + 1] & 0xc0) == 0x80 {
		return 2
	}
	if (b & 0xf0) == 0xe0 && i + 2 < raw.len && (raw[i + 1] & 0xc0) == 0x80
		&& (raw[i + 2] & 0xc0) == 0x80 {
		cp := (u32(b & 0x0f) << 12) | (u32(raw[i + 1] & 0x3f) << 6) | u32(raw[i + 2] & 0x3f)
		if cp >= 0x0800 && (cp < 0xd800 || cp > 0xdfff) {
			return 3
		}
		return 0
	}
	if (b & 0xf8) == 0xf0 && b <= 0xf4 && i + 3 < raw.len && (raw[i + 1] & 0xc0) == 0x80
		&& (raw[i + 2] & 0xc0) == 0x80 && (raw[i + 3] & 0xc0) == 0x80 {
		cp := (u32(b & 0x07) << 18) | (u32(raw[i + 1] & 0x3f) << 12) |
			(u32(raw[i + 2] & 0x3f) << 6) | u32(raw[i + 3] & 0x3f)
		if cp >= 0x10000 && cp <= 0x10ffff {
			return 4
		}
	}
	return 0
}

fn mcp_decode_json_key(raw string, start int, max_bytes int) !(string, int) {
	mut out := []u8{cap: 32}
	mut i := start + 1
	for i < raw.len {
		b := raw[i]
		if b == `"` {
			return out.bytestr(), i + 1
		}
		if b < 0x20 {
			return error('json_preflight: unescaped control character in string')
		}
		if b == `\\` {
			i++
			if i >= raw.len {
				return error('json_preflight: unterminated escape sequence')
			}
			esc := raw[i]
			match esc {
				`"`, `\\`, `/` {
					out << esc
					i++
				}
				`b` {
					out << u8(0x08)
					i++
				}
				`f` {
					out << u8(0x0c)
					i++
				}
				`n` {
					out << u8(`\n`)
					i++
				}
				`r` {
					out << u8(`\r`)
					i++
				}
				`t` {
					out << u8(`\t`)
					i++
				}
				`u` {
					mut cp := mcp_parse_hex4(raw, i + 1)!
					mut next := i + 5
					if cp >= 0xd800 && cp <= 0xdbff {
						if next + 6 > raw.len || raw[next] != `\\` || raw[next + 1] != `u` {
							return error('json_preflight: lone high surrogate in string')
						}
						low := mcp_parse_hex4(raw, next + 2)!
						if low < 0xdc00 || low > 0xdfff {
							return error('json_preflight: invalid surrogate pair in string')
						}
						cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00)
						next += 6
					} else if cp >= 0xdc00 && cp <= 0xdfff {
						return error('json_preflight: lone low surrogate in string')
					}
					if out.len + mcp_utf8_cp_len(cp) > max_bytes {
						return error('json_preflight: object key exceeds limit ${max_bytes}')
					}
					mcp_append_utf8_cp(mut out, cp)
					i = next
				}
				else {
					return error('json_preflight: invalid escape sequence')
				}
			}
			if out.len > max_bytes {
				return error('json_preflight: object key exceeds limit ${max_bytes}')
			}
			continue
		}
		if b >= 0x80 {
			seq_len := mcp_valid_utf8_seq_len(raw, i)
			if seq_len == 0 {
				return error('json_preflight: invalid UTF-8 byte sequence in string')
			}
			if out.len + seq_len > max_bytes {
				return error('json_preflight: object key exceeds limit ${max_bytes}')
			}
			out << raw[i..i + seq_len].bytes()
			i += seq_len
			continue
		}
		out << b
		if out.len > max_bytes {
			return error('json_preflight: object key exceeds limit ${max_bytes}')
		}
		i++
	}
	return error('json_preflight: unterminated string')
}

fn mcp_scan_json_string(raw string, start int) !int {
	mut i := start + 1
	for i < raw.len {
		b := raw[i]
		if b == `"` {
			return i + 1
		}
		if b < 0x20 {
			return error('json_preflight: unescaped control character in string')
		}
		if b == `\\` {
			i++
			if i >= raw.len {
				return error('json_preflight: unterminated escape sequence')
			}
			esc := raw[i]
			if esc in [`"`, `\\`, `/`, `b`, `f`, `n`, `r`, `t`] {
				i++
				continue
			}
			if esc != `u` {
				return error('json_preflight: invalid escape sequence')
			}
			cp := mcp_parse_hex4(raw, i + 1)!
			mut next := i + 5
			if cp >= 0xd800 && cp <= 0xdbff {
				if next + 6 > raw.len || raw[next] != `\\` || raw[next + 1] != `u` {
					return error('json_preflight: lone high surrogate in string')
				}
				low := mcp_parse_hex4(raw, next + 2)!
				if low < 0xdc00 || low > 0xdfff {
					return error('json_preflight: invalid surrogate pair in string')
				}
				next += 6
			} else if cp >= 0xdc00 && cp <= 0xdfff {
				return error('json_preflight: lone low surrogate in string')
			}
			i = next
			continue
		}
		if b >= 0x80 {
			seq_len := mcp_valid_utf8_seq_len(raw, i)
			if seq_len == 0 {
				return error('json_preflight: invalid UTF-8 byte sequence in string')
			}
			i += seq_len
			continue
		}
		i++
	}
	return error('json_preflight: unterminated string')
}

fn mcp_scan_json_number(raw string, start int) !int {
	mut i := start
	if raw[i] == `-` {
		i++
		if i >= raw.len {
			return error('json_preflight: invalid number')
		}
	}
	if raw[i] == `0` {
		i++
		if i < raw.len && raw[i] >= `0` && raw[i] <= `9` {
			return error('json_preflight: leading zero in number')
		}
	} else if raw[i] >= `1` && raw[i] <= `9` {
		for i < raw.len && raw[i] >= `0` && raw[i] <= `9` {
			i++
		}
	} else {
		return error('json_preflight: invalid number')
	}
	if i < raw.len && raw[i] == `.` {
		i++
		if i >= raw.len || raw[i] < `0` || raw[i] > `9` {
			return error('json_preflight: invalid fractional number')
		}
		for i < raw.len && raw[i] >= `0` && raw[i] <= `9` {
			i++
		}
	}
	if i < raw.len && (raw[i] == `e` || raw[i] == `E`) {
		i++
		if i < raw.len && (raw[i] == `+` || raw[i] == `-`) {
			i++
		}
		if i >= raw.len || raw[i] < `0` || raw[i] > `9` {
			return error('json_preflight: invalid exponent in number')
		}
		for i < raw.len && raw[i] >= `0` && raw[i] <= `9` {
			i++
		}
	}
	return i
}

fn mcp_preflight_json_limits(raw string, max_depth int, max_fields int, max_values int) ! {
	mut stack := []McpJsonFrame{cap: if max_depth > 0 && max_depth <= 64 { max_depth } else { 64 }}
	mut total_values := 0
	mut total_key_bytes := 0
	mut root_done := false
	mut i := 0
	for i < raw.len {
		b := raw[i]
		if b == ` ` || b == `\t` || b == `\n` || b == `\r` {
			i++
			continue
		}
		if stack.len == 0 {
			if root_done {
				return error('json_preflight: unexpected trailing token')
			}
		} else {
			top_idx := stack.len - 1
			if stack[top_idx].is_obj {
				exp := stack[top_idx].expect
				if exp == 0 || exp == 4 {
					if b == `}` && exp == 0 {
						stack.pop()
						if stack.len == 0 {
							root_done = true
						} else {
							stack[stack.len - 1].expect = 3
						}
						i++
						continue
					}
					if b != `"` {
						return error('json_preflight: expected object key string')
					}
					if stack[top_idx].keys.len >= max_fields {
						return error('json_preflight: container entry count exceeds limit ${max_fields}')
					}
					key_str, next_i := mcp_decode_json_key(raw, i, mcp_json_max_key_bytes)!
					if key_str in stack[top_idx].keys {
						return error('json_preflight: duplicate object key')
					}
					stack[top_idx].key_bytes += key_str.len
					if stack[top_idx].key_bytes > mcp_json_max_frame_key_bytes {
						return error('json_preflight: object key bytes exceed limit ${mcp_json_max_frame_key_bytes}')
					}
					total_key_bytes += key_str.len
					if total_key_bytes > mcp_json_max_total_key_bytes {
						return error('json_preflight: total object key bytes exceed limit ${mcp_json_max_total_key_bytes}')
					}
					stack[top_idx].keys[key_str] = true
					i = next_i
					stack[top_idx].expect = 1
					continue
				}
				if exp == 1 {
					if b != `:` {
						return error('json_preflight: expected colon after object key')
					}
					stack[top_idx].expect = 2
					i++
					continue
				}
				if exp == 3 {
					if b == `,` {
						stack[top_idx].expect = 4
						i++
						continue
					}
					if b == `}` {
						stack.pop()
						if stack.len == 0 {
							root_done = true
						} else {
							stack[stack.len - 1].expect = 3
						}
						i++
						continue
					}
					return error('json_preflight: expected comma or closing brace')
				}
			} else {
				exp := stack[top_idx].expect
				if exp == 0 && b == `]` {
					stack.pop()
					if stack.len == 0 {
						root_done = true
					} else {
						stack[stack.len - 1].expect = 3
					}
					i++
					continue
				}
				if exp == 3 {
					if b == `,` {
						stack[top_idx].expect = 2
						i++
						continue
					}
					if b == `]` {
						stack.pop()
						if stack.len == 0 {
							root_done = true
						} else {
							stack[stack.len - 1].expect = 3
						}
						i++
						continue
					}
					return error('json_preflight: expected comma or closing bracket')
				}
			}
		}
		// Expecting a JSON value.
		total_values++
		if total_values > max_values {
			return error('json_preflight: total value count exceeds limit ${max_values}')
		}
		if stack.len > 0 {
			pidx := stack.len - 1
			stack[pidx].count++
			if stack[pidx].count > max_fields {
				return error('json_preflight: container entry count exceeds limit ${max_fields}')
			}
		}
		if b == `{` || b == `[` {
			if stack.len >= max_depth {
				return error('json_preflight: nesting depth exceeds limit ${max_depth}')
			}
			if b == `{` {
				stack << McpJsonFrame{
					is_obj: true
					expect: 0
					count:  0
					keys:   map[string]bool{}
				}
			} else {
				stack << McpJsonFrame{
					is_obj: false
					expect: 0
					count:  0
				}
			}
			i++
			continue
		}
		if b == `"` {
			i = mcp_scan_json_string(raw, i)!
		} else if b == `t` {
			if i + 4 > raw.len || raw[i..i + 4] != 'true' {
				return error('json_preflight: invalid literal')
			}
			i += 4
		} else if b == `f` {
			if i + 5 > raw.len || raw[i..i + 5] != 'false' {
				return error('json_preflight: invalid literal')
			}
			i += 5
		} else if b == `n` {
			if i + 4 > raw.len || raw[i..i + 4] != 'null' {
				return error('json_preflight: invalid literal')
			}
			i += 4
		} else if b == `-` || (b >= `0` && b <= `9`) {
			i = mcp_scan_json_number(raw, i)!
		} else {
			return error('json_preflight: unexpected token')
		}
		if stack.len == 0 {
			root_done = true
		} else {
			stack[stack.len - 1].expect = 3
		}
	}
	if stack.len != 0 {
		return error('json_preflight: unterminated container')
	}
	if !root_done {
		return error('json_preflight: empty JSON payload')
	}
}

fn mcp_preflight_json(raw string) ! {
	mcp_preflight_json_limits(raw, mcp_json_max_depth, mcp_json_max_fields, mcp_json_max_values)!
}

fn mcp_decode_json_obj(raw string) !map[string]json2.Any {
	mcp_preflight_json(raw)!
	dec := json2.decode[json2.Any](raw)!
	if dec is map[string]json2.Any {
		return dec
	}
	return error('JSON root must be an object')
}

fn mcp_sanitize_control(raw string) string {
	mut out := []u8{cap: raw.len}
	for b in raw.bytes() {
		if b >= 0x20 && b != 0x7f {
			out << b
		}
	}
	return out.bytestr().trim_space()
}

fn mcp_extract_bearer_or_key(req http.Request) string {
	return wire.extract_presented_api_key(req)
}

fn mcp_id_json_scrubbed(m map[string]json2.Any, scrubber &contracts.SecretScrubberPort) string {
	v := m['id'] or { return 'null' }
	match v {
		string {
			clean := scrubber.scrub(mcp_sanitize_control(v))
			enc := json2.encode(clean)
			if enc.len <= mcp_max_id_bytes {
				return enc
			}
		}
		int, i64, u64, f64, f32, json2.Null {
			enc := v.json_str()
			if enc.len <= mcp_max_id_bytes {
				return enc
			}
		}
		else {}
	}
	return 'null'
}

fn mcp_ok_resp(id_json string, result_json string) http.Response {
	return wire.json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"result":${result_json}}')
}

fn mcp_err_resp_scrubbed(id_json string, code int, msg string, scrubber &contracts.SecretScrubberPort) http.Response {
	clean_msg := scrubber.scrub(msg)
	prefix := '{"jsonrpc":"2.0","id":${id_json},"error":{"code":${code},"message":"'
	suffix := '"}}'
	mut buf := []u8{len: clean_msg.len, cap: prefix.len + clean_msg.len * 2 + suffix.len}
	for i := 0; i < clean_msg.len; i++ {
		buf[i] = clean_msg[i]
	}
	framed := security.json_escape_string_inplace_between(mut buf, prefix, suffix, mcp_max_response_bytes) or {
		return wire.json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"error":{"code":${code},"message":"response_limit_exceeded"}}')
	}
	return wire.json_resp(.ok, framed.bytestr())
}

fn mcp_tool_result_scrubbed(id_json string, text string, is_error bool, scrubber &contracts.SecretScrubberPort) http.Response {
	mut clean_text := scrubber.scrub(text)
	if clean_text.len > mcp_untrusted_text_max_bytes {
		clean_text = security.cut_text(clean_text, mcp_untrusted_text_max_bytes, '[truncated]')
	}
	prefix := '{"jsonrpc":"2.0","id":${id_json},"result":{"content":[{"type":"text","text":"'
	suffix := '"}],"isError":${is_error}}}'
	mut buf := []u8{len: clean_text.len, cap: prefix.len + clean_text.len * 2 + suffix.len}
	for i := 0; i < clean_text.len; i++ {
		buf[i] = clean_text[i]
	}
	framed := security.json_escape_string_inplace_between(mut buf, prefix, suffix, mcp_max_response_bytes) or {
		return mcp_err_resp_scrubbed(id_json, -32002, 'MCP tool response exceeded byte limit',
			scrubber)
	}
	return wire.json_resp(.ok, framed.bytestr())
}

fn is_mcp_path_knob_key(key string) bool {
	k := key.to_lower()
	return k.ends_with('_path') || k.ends_with('_dir') || k.ends_with('_file') || k == 'path'
		|| k == 'dir'
}

fn mcp_tools_list_json() string {
	return '{"tools":[' +
		'{"name":"esv_status","description":"Get live engine status, model metadata, slot counts, and KV cache utilization.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_telemetry","description":"Get live scheduler, throughput, TTFT, and prefix cache telemetry snapshot.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_knobs_get","description":"Read all current runtime configuration knobs and their descriptors.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_knobs_set","description":"Hot-update one or more runtime knobs without restarting the engine.","inputSchema":{"type":"object","properties":{"knobs":{"type":"object","description":"Map of knob name to new value"}}}},' +
		'{"name":"esv_benchmark","description":"Read live benchmark counters and 10-stage GPU profiler breakdown.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_prewarm","description":"Tokenize and prewarm a prompt prefix to prime tokenizer and prefix caches.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Prompt text to prewarm"}},"required":["prompt"]}},' +
		'{"name":"esv_csr_search","description":"Run embedding-pruned CSR proximity graph beam search over passages using the live embedding model (fails closed if no embedding model is loaded).","inputSchema":{"type":"object","properties":{"query":{"type":"string","description":"Query text"},"passages":{"type":"array","items":{"type":"string"},"description":"Passage strings to index and search"},"top_k":{"type":"integer","description":"Maximum number of nearest passages to return"},"dimensions":{"type":"integer","description":"Embedding dimension (128, 256, 512, or 768; default 768)"}},"required":["query","passages"]}}' +
		']}'
}

fn mcp_required_scope_for_tool(tool_name string) string {
	return match tool_name {
		'esv_status', 'esv_telemetry', 'esv_knobs_get', 'esv_csr_search' { 'read' }
		'esv_knobs_set', 'esv_benchmark' { 'admin' }
		'esv_prewarm' { 'inference' }
		else { 'admin' }
	}
}

// handle_mcp implements the built-in MCP JSON-RPC 2.0 management server on POST/DELETE /mcp.
pub fn handle_mcp(mut ctx McpCtx, req http.Request) http.Response {
	if !ctx.auth_ok {
		return mcp_err_http_resp(.forbidden, 'Forbidden: insufficient API key scope', 'forbidden')
	}
	if req.method != .post && req.method != .delete {
		return mcp_err_http_resp(.method_not_allowed, 'POST or DELETE required on /mcp',
			'method_not_allowed')
	}
	if ctx.scrubber_factory == unsafe { nil } {
		return mcp_err_http_resp(.service_unavailable, 'Secret scrubber unavailable', 'callback_unwired')
	}
	mut scrubber := ctx.scrubber_factory(contracts.default_scrubber_max_secrets, contracts.default_scrubber_min_secret_len)
	presented_key := mcp_extract_bearer_or_key(req)
	if presented_key.len > 0 {
		scrubber.remember_secret(presented_key)
	}
	if ctx.active_key.len > 0 {
		scrubber.remember_secret(ctx.active_key)
	}
	presented_sid, has_sid, sid_bad := mcp_extract_session_id(req)
	if sid_bad {
		return mcp_err_http_resp(.forbidden, 'Forbidden: invalid MCP session binding',
			'mcp_session_forbidden')
	}
	if presented_sid.len > 0 {
		scrubber.remember_secret(presented_sid)
	}
	caller := mcp_caller_identity(ctx, presented_key)
	if req.method == .delete {
		if !has_sid {
			return mcp_err_http_resp(.forbidden, 'Forbidden: invalid MCP session binding',
				'mcp_session_forbidden')
		}
		if ctx.session_pins == unsafe { nil } {
			return mcp_err_http_resp(.service_unavailable, 'MCP session store unavailable',
				'callback_unwired')
		}
		if !ctx.session_pins.revoke_at(presented_sid, caller, none) {
			return mcp_err_http_resp(.forbidden, 'Forbidden: invalid MCP session binding',
				'mcp_session_forbidden')
		}
		return wire.json_resp(.ok, '{"revoked":true}')
	}
	m := mcp_decode_json_obj(req.data) or {
		if has_sid {
			if ctx.session_pins == unsafe { nil }
				|| !ctx.session_pins.verify_at(presented_sid, caller, none) {
				return mcp_err_http_resp(.forbidden, 'Forbidden: invalid MCP session binding',
					'mcp_session_forbidden')
			}
		}
		detail := if err.msg().starts_with('json_preflight:') {
			security.escape_unsafe_diagnostic_chars(err.msg())
		} else {
			'invalid JSON'
		}
		return mcp_err_resp_scrubbed('null', -32700, 'Parse error: ${detail}', &scrubber)
	}
	id_json := mcp_id_json_scrubbed(m, &scrubber)
	raw_method := if v := m['method'] { v.str() } else { '' }
	method := mcp_sanitize_control(raw_method)
	if method == 'initialize' {
		// Reject client-supplied Mcp-Session-Id on initialize to prevent session fixation.
		if has_sid {
			return mcp_err_http_resp(.forbidden, 'Forbidden: invalid MCP session binding',
				'mcp_session_forbidden')
		}
	} else if has_sid {
		if ctx.session_pins == unsafe { nil }
			|| !ctx.session_pins.verify_at(presented_sid, caller, none) {
			return mcp_err_http_resp(.forbidden, 'Forbidden: invalid MCP session binding',
				'mcp_session_forbidden')
		}
	}
	if method.len == 0 {
		return mcp_err_resp_scrubbed(id_json, -32600, 'Invalid Request: missing method', &scrubber)
	}
	session_nonce := ctx.session_nonce
	match method {
		'initialize' {
			if ctx.session_pins == unsafe { nil } {
				return mcp_err_http_resp(.service_unavailable, 'MCP session store unavailable',
					'callback_unwired')
			}
			new_sid := mcp_generate_session_id() or {
				return mcp_err_http_resp(.internal_server_error, 'Failed to allocate MCP session',
					'session_alloc_failed')
			}
			ctx.session_pins.issue_at(new_sid, caller, none)
			mut resp := mcp_ok_resp(id_json, '{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"engine-synthesis-v","version":"1.0.0"}}')
			resp.header.set_custom(mcp_session_header, new_sid) or {
				ctx.session_pins.revoke_raw(new_sid)
				return mcp_err_http_resp(.internal_server_error, 'Failed to set MCP session header',
					'session_header_failed')
			}
			return resp
		}
		'notifications/initialized', 'ping' {
			return mcp_ok_resp(id_json, '{}')
		}
		'tools/list' {
			return mcp_ok_resp(id_json, mcp_tools_list_json())
		}
		'tools/call' {
			params_any := m['params'] or {
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: missing params object',
					&scrubber)
			}
			if params_any !is map[string]json2.Any {
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: params must be an object',
					&scrubber)
			}
			params := params_any.as_map()
			raw_tool_name := if v := params['name'] { v.str() } else { '' }
			tool_name := mcp_sanitize_boundary(ctx, raw_tool_name).trim_space()
			mut args := map[string]json2.Any{}
			if v := params['arguments'] {
				if v !is map[string]json2.Any {
					return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: arguments must be an object',
						&scrubber)
				}
				args = v.as_map()
			}
			return dispatch_mcp_tool(mut ctx, req, id_json, tool_name, args, session_nonce, &scrubber)
		}
		else {
			return mcp_err_resp_scrubbed(id_json, -32601, 'Method not found: ${method}', &scrubber)
		}
	}
}

fn dispatch_mcp_tool(mut ctx McpCtx, req http.Request, id_json string, tool_name string, args map[string]json2.Any, session_nonce string, scrubber &contracts.SecretScrubberPort) http.Response {
	req_scope := mcp_required_scope_for_tool(tool_name)
	auth_ok, auth_msg := if ctx.authorize_scope != unsafe { nil } {
		ctx.authorize_scope(req, req_scope)
	} else {
		false, 'Forbidden: MCP scope authorizer not configured'
	}
	if !auth_ok {
		return mcp_err_resp_scrubbed(id_json, -32001, auth_msg, scrubber)
	}
	match tool_name {
		'esv_status' {
			if ctx.props_status == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'status handler unavailable', scrubber)
			}
			resp := ctx.props_status(http.Request{
				method: .get
				url:    '/v1/status'
			})
			return mcp_tool_result_scrubbed(id_json, resp.body, resp.status_code >= 400, scrubber)
		}
		'esv_telemetry' {
			if ctx.telemetry_json_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'telemetry handler unavailable', scrubber)
			}
			body, is_err := ctx.telemetry_json_fn()
			return mcp_tool_result_scrubbed(id_json, body, is_err, scrubber)
		}
		'esv_knobs_get' {
			if ctx.knobs_get_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'knobs handler unavailable', scrubber)
			}
			return mcp_tool_result_scrubbed(id_json, ctx.knobs_get_fn(), false, scrubber)
		}
		'esv_knobs_set' {
			if k := args['knobs'] {
				if k !is map[string]json2.Any {
					return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: knobs must be an object',
						scrubber)
				}
			}
			if 'confined_root' in args {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"confined_root is server-controlled and cannot be supplied by clients"}',
					true, scrubber)
			}
			server_root := os.getwd()
			src := if k := args['knobs'] { k.as_map() } else { args }
			mut updates := map[string]string{}
			for k, v in src {
				clean_k := mcp_sanitize_boundary(ctx, k).trim_space()
				if clean_k == 'confined_root' {
					return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"confined_root is server-controlled and cannot be supplied by clients"}',
						true, scrubber)
				}
				val_s := v.str()
				if is_mcp_path_knob_key(clean_k) && val_s.len > 0 {
					confined := security.confine_path_to_root(server_root, val_s) or {
						return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${wire.jstr(err.msg())}}',
							true, scrubber)
					}
					updates[clean_k] = confined
				} else {
					updates[clean_k] = val_s
				}
			}
			if updates.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"no knobs provided"}',
					true, scrubber)
			}
			if ctx.knobs_set_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'knobs update handler unavailable', scrubber)
			}
			ep := ctx.knobs_set_fn(updates) or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${wire.jstr(err.msg())}}',
					true, scrubber)
			}
			return mcp_tool_result_scrubbed(id_json, '{"ok":true,"epoch":${ep},"updated":${updates.len}}',
				false, scrubber)
		}
		'esv_benchmark' {
			if ctx.benchmark_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'benchmark handler unavailable', scrubber)
			}
			resp := ctx.benchmark_fn()
			return mcp_tool_result_scrubbed(id_json, resp.body, resp.status_code >= 400, scrubber)
		}
		'esv_prewarm' {
			raw_prompt := if p := args['prompt'] { p.str() } else { '' }
			prompt := security.defuse_untrusted_text(raw_prompt, session_nonce).sanitized
			if prompt.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"prompt is required"}',
					true, scrubber)
			}
			if ctx.prewarm_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'prewarm handler unavailable', scrubber)
			}
			tok_len, prefilled, err_msg := ctx.prewarm_fn(prompt)
			if err_msg.len > 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${wire.jstr(err_msg)}}',
					true, scrubber)
			}
			return mcp_tool_result_scrubbed(id_json, '{"ok":true,"chars":${prompt.len},"tokens":${tok_len},"prefilled":${prefilled}}',
				false, scrubber)
		}
		'esv_csr_search' {
			raw_query := if q := args['query'] { q.str() } else { '' }
			query := security.defuse_untrusted_text(raw_query, session_nonce).sanitized
			if query.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"query is required"}',
					true, scrubber)
			}
			passages_any := args['passages'] or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"passages array is required"}',
					true, scrubber)
			}
			if passages_any !is []json2.Any {
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: passages must be an array',
					scrubber)
			}
			passages_arr := passages_any.as_array()
			if passages_arr.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"passages must be non-empty"}',
					true, scrubber)
			}
			if passages_arr.len > mcp_max_passages {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"too_many_passages","detail":"passages exceeds maximum of ${mcp_max_passages}"}',
					true, scrubber)
			}
			mut defused_passages := []string{cap: passages_arr.len}
			for item in passages_arr {
				dp := security.defuse_untrusted_text(item.str(), session_nonce).sanitized
				defused_passages << dp
			}
			top_k_req := if tk := args['top_k'] { tk.int() } else { 5 }
			top_k := if top_k_req > 0 && top_k_req <= defused_passages.len {
				top_k_req
			} else if defused_passages.len < 5 {
				defused_passages.len
			} else {
				5
			}
			dim := if d := args['dimensions'] { d.int() } else { 768 }
			if dim <= 0 || dim !in contracts.eg2_mrl_dims {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"invalid_dimension","detail":"supported dimensions are 128, 256, 512, 768"}',
					true, scrubber)
			}
			if ctx.csr_search_fn == unsafe { nil } {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"embedding_model_unavailable","detail":"CSR search handler unavailable"}',
					true, scrubber)
			}
			raw_res, is_err := ctx.csr_search_fn(query, defused_passages, top_k, dim)
			return mcp_tool_result_scrubbed(id_json, raw_res, is_err, scrubber)
		}
		else {
			return mcp_err_resp_scrubbed(id_json, -32602, 'Unknown tool: ${tool_name}', scrubber)
		}
	}
}

fn mcp_map_confusable_homoglyph(r rune) rune {
	if r >= 0xFF01 && r <= 0xFF5E {
		return rune(u32(r) - 0xFEE0)
	}
	return match r {
		0x0410 { `A` }
		0x0412 { `B` }
		0x0421 { `C` }
		0x0415 { `E` }
		0x041D { `H` }
		0x0406 { `I` }
		0x0408 { `J` }
		0x041A { `K` }
		0x041C { `M` }
		0x041E { `O` }
		0x0420 { `P` }
		0x0405 { `S` }
		0x0422 { `T` }
		0x0425 { `X` }
		0x0430 { `a` }
		0x0441 { `c` }
		0x0435 { `e` }
		0x0456 { `i` }
		0x0458 { `j` }
		0x043E { `o` }
		0x0440 { `p` }
		0x0455 { `s` }
		0x0445 { `x` }
		0x0443 { `y` }
		0x0391 { `A` }
		0x0392 { `B` }
		0x0395 { `E` }
		0x0397 { `H` }
		0x0399 { `I` }
		0x039A { `K` }
		0x039C { `M` }
		0x039D { `N` }
		0x039F { `O` }
		0x03A1 { `P` }
		0x03A4 { `T` }
		0x03A7 { `X` }
		0x03BF { `o` }
		else { r }
	}
}

fn mcp_sanitize_boundary(ctx &McpCtx, raw string) string {
	if ctx.sanitize_boundary_fn != unsafe { nil } {
		return ctx.sanitize_boundary_fn(raw)
	}
	if raw.len == 0 {
		return ''
	}
	runes := raw.runes()
	mut out := []rune{cap: runes.len}
	for r in runes {
		if r == 0x08 {
			if out.len > 0 {
				out.pop()
			}
			continue
		}
		if (r >= 0xE0000 && r <= 0xE007F) || (r >= 0x202A && r <= 0x202E)
			|| (r >= 0x2066 && r <= 0x2069) || r == 0x061C || r == 0x200E || r == 0x200F
			|| (r >= 0x200B && r <= 0x200D) || r == 0xFEFF || r == 0x2060 || r == 0x180E {
			continue
		}
		out << mcp_map_confusable_homoglyph(r)
	}
	return out.string()
}
