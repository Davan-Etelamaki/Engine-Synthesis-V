module wal_codec

import math
import strings
import sys
import x.json2

// Pure storage-key validation, string sanitization, and CRC32C-framed WAL
// record codec for storage/memory_store. Zero C interop; single-source CRC32C
// delegates to sys.crc32c_hw (when enabled) or sys.crc32c.
//
// Wire format for new WAL records:
//   ESW1:<len_hex8>:<crc32c_hex8>:<json_payload>\n
// where len_hex8 and crc32c_hex8 are lowercase 8-digit hexadecimal values over
// the exact UTF-8 json_payload bytes. Legacy unframed JSONL lines starting with
// '{' remain readable for backward compatibility (callers still strictly decode
// JSON and fail closed on syntax or schema errors). Any malformed/corrupt ESW1
// frame or non-'{' garbage line fails closed.

pub const wal_frame_prefix = 'ESW1:'
pub const wal_max_record_bytes = 16 * 1024 * 1024
pub const wal_frame_header_bytes = 23 // 'ESW1:'(5) + len8(8) + ':'(1) + crc8(8) + ':'(1)
const msg_key_prefix = 'msg:'

fn crc32c_bytes(data []u8) u32 {
	if data.len == 0 {
		return 0
	}
	$if (amd64 && sse42_crc32c ?) || arm64_crc32c ? {
		return sys.crc32c_hw(data.data, u64(data.len))
	}
	return sys.crc32c(data)
}

fn decode_utf8_scalar(bs []u8, pos int) !(u32, int) {
	b0 := u32(bs[pos])
	if b0 < 0x80 {
		return b0, 1
	}
	if b0 >= 0xc2 && b0 <= 0xdf && pos + 1 < bs.len && (bs[pos + 1] & 0xc0) == 0x80 {
		return ((b0 & 0x1f) << 6) | u32(bs[pos + 1] & 0x3f), 2
	}
	if b0 >= 0xe0 && b0 <= 0xef && pos + 2 < bs.len && (bs[pos + 1] & 0xc0) == 0x80
		&& (bs[pos + 2] & 0xc0) == 0x80 {
		cp := ((b0 & 0x0f) << 12) | (u32(bs[pos + 1] & 0x3f) << 6) | u32(bs[pos + 2] & 0x3f)
		if cp >= 0x800 && !(cp >= 0xd800 && cp <= 0xdfff) {
			return cp, 3
		}
	}
	if b0 >= 0xf0 && b0 <= 0xf4 && pos + 3 < bs.len && (bs[pos + 1] & 0xc0) == 0x80
		&& (bs[pos + 2] & 0xc0) == 0x80 && (bs[pos + 3] & 0xc0) == 0x80 {
		cp := ((b0 & 0x07) << 18) | (u32(bs[pos + 1] & 0x3f) << 12) | (u32(bs[pos + 2] & 0x3f) << 6) | u32(bs[pos + 3] & 0x3f)
		if cp >= 0x10000 && cp <= 0x10ffff {
			return cp, 4
		}
	}
	return error('storage_key contains invalid UTF-8 or lone surrogate')
}

// is_default_ignorable_cp matches Unicode DerivedCoreProperties Default_Ignorable_Code_Point.
fn is_default_ignorable_cp(cp u32) bool {
	return cp == 0x00ad || cp == 0x034f || cp == 0x061c || (cp >= 0x115f && cp <= 0x1160)
		|| (cp >= 0x17b4 && cp <= 0x17b5) || (cp >= 0x180b && cp <= 0x180f)
		|| (cp >= 0x200b && cp <= 0x200f) || (cp >= 0x202a && cp <= 0x202e)
		|| (cp >= 0x2060 && cp <= 0x206f) || cp == 0x3164 || (cp >= 0xfe00 && cp <= 0xfe0f)
		|| cp == 0xfeff || cp == 0xffa0 || (cp >= 0xfff0 && cp <= 0xfff8)
		|| (cp >= 0x1bca0 && cp <= 0x1bca3) || (cp >= 0x1d173 && cp <= 0x1d17a)
		|| (cp >= 0xe0000 && cp <= 0xe0fff)
}

fn fold_windows_segment_name(seg string) !string {
	bs := seg.bytes()
	mut sb := strings.new_builder(bs.len)
	for i := 0; i < bs.len; {
		cp, step := decode_utf8_scalar(bs, i)!
		if cp >= 0x41 && cp <= 0x5a {
			sb.write_u8(u8(cp + 32))
		} else if cp == 0x212a {
			sb.write_u8(`k`)
		} else if cp == 0x017f {
			sb.write_u8(`s`)
		} else if cp == 0x0130 || cp == 0x0131 {
			sb.write_u8(`i`)
		} else if cp >= 0xff01 && cp <= 0xff5e {
			mut folded := u8(cp - 0xfee0)
			if folded >= `A` && folded <= `Z` {
				folded += 32
			}
			sb.write_u8(folded)
		} else if cp == 0x00b9 {
			sb.write_u8(`1`)
		} else if cp == 0x00b2 {
			sb.write_u8(`2`)
		} else if cp == 0x00b3 {
			sb.write_u8(`3`)
		} else if cp == 0x3000 {
			sb.write_u8(` `)
		} else {
			for k := 0; k < step; k++ {
				sb.write_u8(bs[i + k])
			}
		}
		i += step
	}
	return sb.str()
}

fn is_windows_reserved_folded(folded string) bool {
	dot_idx := folded.index('.') or { folded.len }
	stem := folded[..dot_idx].trim_right(' ')
	if stem in ['con', 'prn', 'aux', 'nul', 'clock$', 'conin$', 'conout$'] {
		return true
	}
	if stem.starts_with('com') || stem.starts_with('lpt') {
		rest := stem[3..]
		if rest.len == 1 && rest[0] >= `1` && rest[0] <= `9` {
			return true
		}
	}
	return false
}

// validate_storage_key rejects traversal, ':'/'/'/'\\' (raw or folded), trailing
// space/dot per segment (raw or folded), Windows reserved device basenames
// (including Unicode case/fullwidth/superscript/space folds), CTL/DEL/C1, Zl/Zp
// (U+2028/U+2029), bidi, Default_Ignorable_Code_Point, lone surrogates, and
// invalid UTF-8 uniformly across read/list/write/delete. Allows at most one
// leading canonical 'msg:' internal message-namespace prefix whose suffix
// satisfies every rule.
pub fn validate_storage_key(key string) !string {
	check_key := if key.starts_with(msg_key_prefix) { key[msg_key_prefix.len..] } else { key }
	if check_key.len == 0 || check_key.starts_with('/') || check_key.ends_with('/')
		|| check_key.contains('..') || check_key.contains('\\') || check_key.contains('//')
		|| check_key.contains(':') {
		return error('storage_key is empty or contains forbidden path syntax')
	}
	for seg in check_key.split('/') {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('storage_key contains empty or dot segment')
		}
		last := seg[seg.len - 1]
		if last == ` ` || last == `.` {
			return error('storage_key segment ends with forbidden space or dot')
		}
		folded := fold_windows_segment_name(seg)!
		if folded.contains(':') || folded.contains('/') || folded.contains('\\')
			|| folded == '.' || folded == '..' {
			return error('storage_key segment contains forbidden folded path syntax')
		}
		flast := folded[folded.len - 1]
		if flast == ` ` || flast == `.` {
			return error('storage_key segment ends with forbidden space or dot')
		}
		if is_windows_reserved_folded(folded) {
			return error('storage_key segment matches reserved Windows device name')
		}
	}
	bs := check_key.bytes()
	for i := 0; i < bs.len; {
		cp, step := decode_utf8_scalar(bs, i)!
		if cp < 0x20 || cp == 0x7f || (cp >= 0x80 && cp <= 0x9f) || (cp >= 0xd800 && cp <= 0xdfff)
			|| cp == 0x2028 || cp == 0x2029 || cp == 0x061c || cp == 0x200e || cp == 0x200f
			|| (cp >= 0x202a && cp <= 0x202e) || (cp >= 0x2066 && cp <= 0x2069)
			|| is_default_ignorable_cp(cp) {
			return error('storage_key contains forbidden control, separator, bidi, or ignorable character')
		}
		i += step
	}
	return key
}

pub fn sanitize_conversation_id(conv_id string) string {
	if conv_id.len == 0 {
		return 'unknown'
	}
	max_len := if conv_id.len > 200 { 200 } else { conv_id.len }
	mut sb := strings.new_builder(max_len)
	for i in 0 .. max_len {
		ch := conv_id[i]
		if (ch >= `A` && ch <= `Z`) || (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-` {
			sb.write_u8(ch)
		} else {
			sb.write_u8(`_`)
		}
	}
	res := sb.str()
	if res.len == 0 {
		return 'unknown'
	}
	return res
}

pub fn truncate_utf8_bytes(s string, max_bytes int) string {
	if max_bytes <= 0 {
		return ''
	}
	if s.len <= max_bytes {
		return s
	}
	mut cut := max_bytes
	for cut > 0 && (s[cut] & 0xc0) == 0x80 {
		cut--
	}
	return s[..cut]
}

pub fn escape_json_str(s string) string {
	mut sb := strings.new_builder(s.len + 8)
	for b in s.bytes() {
		match b {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else {
				if b < 0x20 {
					sb.write_string('\\u00${b:02x}')
				} else {
					sb.write_u8(b)
				}
			}
		}
	}
	return sb.str()
}

fn parse_lower_hex_u32_8(s string) !u32 {
	if s.len != 8 {
		return error('WAL frame hex field must be 8 characters')
	}
	mut out := u32(0)
	for i := 0; i < 8; i++ {
		b := s[i]
		mut nib := u32(0)
		if b >= `0` && b <= `9` {
			nib = u32(b - `0`)
		} else if b >= `a` && b <= `f` {
			nib = u32(b - `a` + 10)
		} else {
			return error('WAL frame hex field contains non-lowercase-hex byte')
		}
		out = (out << 4) | nib
	}
	return out
}

// frame_wal_record encodes a single-line JSON WAL payload with length + CRC32C framing.
pub fn frame_wal_record(payload string) !string {
	if payload.len == 0 || payload.len > wal_max_record_bytes {
		return error('WAL payload length ${payload.len} out of bounds (1..${wal_max_record_bytes})')
	}
	if payload.contains('\n') || payload.contains('\r') {
		return error('WAL payload must be single-line (no CR/LF)')
	}
	crc := crc32c_bytes(payload.bytes())
	return '${wal_frame_prefix}${u32(payload.len):08x}:${crc:08x}:${payload}\n'
}

// parse_wal_record_line validates and unwraps one WAL line (without trailing '\n').
// Returns (json_payload, is_framed). Blank lines return ('', false).
// Legacy lines starting with '{' are returned unverified so callers perform strict JSON decode.
pub fn parse_wal_record_line(raw_line string) !(string, bool) {
	line := if raw_line.ends_with('\r') { raw_line[..raw_line.len - 1] } else { raw_line }
	if line.len == 0 {
		return '', false
	}
	if line.starts_with('{') {
		if line.len > wal_max_record_bytes {
			return error('legacy WAL record length ${line.len} exceeds cap ${wal_max_record_bytes}')
		}
		return line, false
	}
	if line.len <= wal_frame_header_bytes || !line.starts_with(wal_frame_prefix) {
		return error('corrupt WAL record framing header')
	}
	if line[13] != `:` || line[22] != `:` {
		return error('corrupt WAL record framing delimiters')
	}
	declared_len := parse_lower_hex_u32_8(line[5..13])!
	declared_crc := parse_lower_hex_u32_8(line[14..22])!
	if declared_len == 0 || u64(declared_len) > u64(wal_max_record_bytes) {
		return error('invalid WAL record declared length ${declared_len}')
	}
	payload := line[wal_frame_header_bytes..]
	if u64(payload.len) != u64(declared_len) {
		return error('WAL record length mismatch: actual=${payload.len} declared=${declared_len}')
	}
	actual_crc := crc32c_bytes(payload.bytes())
	if actual_crc != declared_crc {
		return error('WAL record CRC32C mismatch: actual=${actual_crc:08x} declared=${declared_crc:08x}')
	}
	return payload, true
}

pub fn tokenize_ascii(text string) []string {
	mut tokens := []string{}
	mut cur := strings.new_builder(32)
	for b in text.bytes() {
		if b >= `A` && b <= `Z` {
			cur.write_u8(b + 32)
		} else if (b >= `a` && b <= `z`) || (b >= `0` && b <= `9`) {
			cur.write_u8(b)
		} else if cur.len > 0 {
			tokens << cur.str()
			cur = strings.new_builder(32)
		}
	}
	if cur.len > 0 {
		tokens << cur.str()
	}
	return tokens
}

pub fn extract_trigrams(text string) []string {
	if text.len < 3 {
		return []string{}
	}
	mut seen := map[string]bool{}
	mut out := []string{}
	for i in 0 .. text.len - 2 {
		tri := text[i..i + 3]
		if tri !in seen {
			seen[tri] = true
			out << tri
		}
	}
	return out
}

pub fn rank_desc(indices []int, scores []f64) map[int]int {
	mut order := indices.clone()
	order.sort_with_compare(fn [scores] (a &int, b &int) int {
		return if scores[*a] > scores[*b] {
			-1
		} else if scores[*a] < scores[*b] {
			1
		} else {
			0
		}
	})
	mut ranks := map[int]int{}
	for rank_idx, doc_idx in order {
		ranks[doc_idx] = rank_idx + 1
	}
	return ranks
}

pub fn parse_tool_args(args_json string) map[string]json2.Any {
	trimmed := args_json.trim_space()
	return if trimmed.len == 0 {
		map[string]json2.Any{}
	} else {
		(json2.decode[json2.Any](trimmed) or { return map[string]json2.Any{} }).as_map()
	}
}

pub fn get_str_arg(args map[string]json2.Any, key string) string {
	return (args[key] or { return '' }).str()
}

pub fn get_int_arg(args map[string]json2.Any, key string, default_val int) int {
	val := args[key] or { return default_val }
	return match val {
		int { val }
		i64 { int(val) }
		f64 { int(val) }
		string { val.int() }
		else { default_val }
	}
}

pub fn get_str_array_arg(args map[string]json2.Any, key string) []string {
	return (args[key] or { return []string{} }).as_array().map(it.str().trim_space()).filter(it.len > 0)
}

pub fn clamp_int(val int, lo int, hi int) int {
	return math.min(math.max(val, lo), hi)
}

pub fn encode_metadata_fields_json(title string, tags []string, conversation_id string, record_type string, stored_at string, metadata map[string]string) string {
	mut parts := []string{}
	if title.len > 0 {
		parts << '"title":"${escape_json_str(title)}"'
	}
	if tags.len > 0 {
		parts << '"tags":[${tags.map('"${escape_json_str(it)}"').join(',')}]'
	}
	if conversation_id.len > 0 {
		parts << '"conversation_id":"${escape_json_str(conversation_id)}"'
	}
	if record_type.len > 0 {
		parts << '"record_type":"${escape_json_str(record_type)}"'
	}
	if stored_at.len > 0 {
		parts << '"stored_at":"${escape_json_str(stored_at)}"'
	}
	for k, v in metadata {
		if k !in ['title', 'tags', 'conversation_id', 'record_type', 'stored_at'] {
			parts << '"${escape_json_str(k)}":"${escape_json_str(v)}"'
		}
	}
	return '{${parts.join(',')}}'
}

const memory_tool_keywords = [
	'retrieve_stored_message',
	'search_stored_messages',
	'store_memory',
	'msg_store',
	'search_memory',
	'search_stored',
	'find_stored',
	'retrieve_stored',
	'save_memory',
	'recall_memory',
]

pub fn has_memory_tool_name(tool_names []string) bool {
	for raw in tool_names {
		lower := raw.to_lower()
		if lower.len == 0 {
			continue
		}
		for kw in memory_tool_keywords {
			if lower.contains(kw) {
				return true
			}
		}
	}
	return false
}

pub fn candidate_storage_keys(storage_key string) []string {
	if storage_key.starts_with(msg_key_prefix) {
		return [storage_key]
	}
	return [storage_key, msg_key_prefix + storage_key]
}

pub fn is_expired_unix(stored_unix i64, ttl_sec i64, now_unix i64) bool {
	if ttl_sec <= 0 || stored_unix <= 0 {
		return false
	}
	// Subtract instead of adding so backward wall-clock jumps and near-max_i64 timestamps never mis-expire.
	return now_unix > stored_unix && now_unix - stored_unix >= ttl_sec
}

pub fn estimate_record_fields_bytes(storage_key string, content string, title string, conv_id string, record_type string, role string, stored_at string, tags []string, metadata map[string]string) i64 {
	mut total := i64(128) + i64(storage_key.len) + i64(content.len) + i64(title.len) +
		i64(conv_id.len) + i64(record_type.len) + i64(role.len) + i64(stored_at.len)
	for t in tags {
		total += i64(t.len) + 16
	}
	for k, v in metadata {
		total += i64(k.len) + i64(v.len) + 32
	}
	return total
}

pub fn lru_remove(mut prev map[string]string, mut next map[string]string, head string, tail string, key string) (string, string) {
	mut h := head
	mut t := tail
	has_prev := key in prev
	has_next := key in next
	if !has_prev && !has_next {
		if h == key && t == key {
			return '', ''
		}
		return h, t
	}
	if has_prev {
		p := prev[key]
		if has_next {
			n := next[key]
			next[p] = n
			prev[n] = p
		} else {
			next.delete(p)
			t = p
		}
		prev.delete(key)
	} else if has_next {
		n := next[key]
		prev.delete(n)
		h = n
	}
	next.delete(key)
	return h, t
}

pub fn lru_touch(mut prev map[string]string, mut next map[string]string, head string, tail string, key string) (string, string) {
	if tail == key && head != '' {
		return head, tail
	}
	h, t := lru_remove(mut prev, mut next, head, tail, key)
	if h == '' {
		return key, key
	}
	next[t] = key
	prev[key] = t
	return h, key
}
