// Scope: Unit and adversarial tests for storage/wal_codec key validation, sanitization, and CRC32C WAL framing.
// Targets: validate_storage_key, sanitize_conversation_id, truncate_utf8_bytes, escape_json_str, frame_wal_record, parse_wal_record_line.
// Invariants: Rejects ':', trailing [ .], Zl/Zp, Default_Ignorable, lone surrogates, Windows reserved names, and any 1-bit frame flip.
module wal_codec

fn assert_key_rejected(bad string) {
	if _ := validate_storage_key(bad) {
		assert false, 'validate_storage_key must reject bytes=${bad.bytes().hex()}'
	}
}

fn test_validate_storage_key_extended_rules() {
	// Positive controls including valid UTF-8 and single canonical msg: prefix.
	for ok in [
		'simple',
		'tenant_a/café-日本語-🚀',
		'msg:abc123',
		'msg:tenant_a/item-1',
		'common/lpt0',
		'com10/lpt10',
		'.hidden/file.txt',
		'a.b/c d',
	] {
		got := validate_storage_key(ok) or { panic('expected valid key "${ok}": ${err}') }
		assert got == ok
	}

	// Path syntax, colon (drive letter / ADS / non-canonical prefix), and trailing [ .] per segment.
	for bad in [
		'',
		'/abs',
		'../esc',
		'a/../b',
		'a//b',
		'a/',
		'.',
		'./a',
		'a/./b',
		'a/.',
		'a\\b',
		'foo:bar',
		'C:/Windows/win.ini',
		'file.txt:\$DATA',
		'msg:',
		'msg:foo:bar',
		'MSG:abc',
		'tenant/msg:abc',
		'seg ',
		'seg.',
		'dir /file',
		'dir./file',
		'a/b .',
		'a/b. ',
		'msg:abc ',
		'msg:abc.',
	] {
		assert_key_rejected(bad)
	}

	// Windows reserved basenames (case-insensitive, with or without extension, superscripts ¹²³).
	for bad_win in [
		'con',
		'CON',
		'Con.txt',
		'a/prn/b',
		'PRN.log.bak',
		'aux',
		'AUX.json',
		'nul',
		'NUL.txt',
		'nul .txt',
		'clock$',
		'CLOCK$.dat',
		'conin$',
		'ConIn$.tmp',
		'conout$',
		'CONOUT$.1',
		'com1',
		'COM9.txt',
		'lpt1',
		'LPT9.bin',
		'com¹',
		'COM¹.txt',
		'com²',
		'com³',
		'lpt¹',
		'LPT².dat',
		'lpt³.log',
		'msg:NUL',
		'msg:COM².txt',
		'cloc\u212a$.txt',
		'\uff43\uff4f\uff4e',
		'\uff23\uff2c\uff2f\uff23\uff2b\uff04',
		'con\uff1astream',
		'..\uff0f..',
		'a\uff0fb',
		'a\uff3cb',
		'\uff0e\uff0e',
		'CON\u0130N$',
		'con\u0131n$',
		'NUL\u3000.txt',
		'seg\u3000',
		'COM\uff11',
	] {
		assert_key_rejected(bad_win)
	}
	// Long-S U+017F folds to 's' in fold_windows_segment_name; non-reserved stems stay valid.
	assert (validate_storage_key('\u017fafe.txt') or { panic(err) }) == '\u017fafe.txt'
	assert (fold_windows_segment_name('\u017fafe.txt') or { panic(err) }) == 'safe.txt'
	assert (fold_windows_segment_name('cloc\u212a$.txt') or { panic(err) }) == 'clock$.txt'
	if _ := fold_windows_segment_name([u8(0xff)].bytestr()) {
		assert false, 'fold_windows_segment_name must fail closed on invalid UTF-8'
	}

	// Controls, C1, Zl/Zp (U+2028/U+2029), bidi, Default_Ignorable_Code_Point, surrogates, invalid UTF-8.
	bad_bytes := [
		'a\x00b',
		'a\x07b',
		'a\tb',
		'a\nb',
		'a\rb',
		'a\x1fb',
		'a\x7fb',
		[u8(`a`), 0xc2, 0x80, `b`].bytestr(), // C1 U+0080
		[u8(`a`), 0xc2, 0x9f, `b`].bytestr(), // C1 U+009F
		[u8(`a`), 0xc2, 0xad, `b`].bytestr(), // U+00AD soft hyphen (Default_Ignorable)
		[u8(`a`), 0xcd, 0x8f, `b`].bytestr(), // U+034F CGJ
		[u8(`a`), 0xd8, 0x9c, `b`].bytestr(), // U+061C ALM
		[u8(`a`), 0xe1, 0x85, 0x9f, `b`].bytestr(), // U+115F Hangul filler
		[u8(`a`), 0xe1, 0x9e, 0xb4, `b`].bytestr(), // U+17B4 Khmer vowel
		[u8(`a`), 0xe1, 0xa0, 0x8e, `b`].bytestr(), // U+180E MVS
		[u8(`a`), 0xe2, 0x80, 0x8b, `b`].bytestr(), // U+200B ZWSP
		[u8(`a`), 0xe2, 0x80, 0x8e, `b`].bytestr(), // U+200E LRM
		[u8(`a`), 0xe2, 0x80, 0x8f, `b`].bytestr(), // U+200F RLM
		[u8(`a`), 0xe2, 0x80, 0xa8, `b`].bytestr(), // U+2028 Zl
		[u8(`a`), 0xe2, 0x80, 0xa9, `b`].bytestr(), // U+2029 Zp
		[u8(`a`), 0xe2, 0x80, 0xaa, `b`].bytestr(), // U+202A LRE
		[u8(`a`), 0xe2, 0x80, 0xae, `b`].bytestr(), // U+202E RLO
		[u8(`a`), 0xe2, 0x81, 0xa0, `b`].bytestr(), // U+2060 WJ
		[u8(`a`), 0xe2, 0x81, 0xa6, `b`].bytestr(), // U+2066 LRI
		[u8(`a`), 0xe2, 0x81, 0xa9, `b`].bytestr(), // U+2069 PDI
		[u8(`a`), 0xe3, 0x85, 0xa4, `b`].bytestr(), // U+3164 Hangul filler
		[u8(`a`), 0xef, 0xb8, 0x8f, `b`].bytestr(), // U+FE0F VS16
		[u8(`a`), 0xef, 0xbb, 0xbf, `b`].bytestr(), // U+FEFF BOM
		[u8(`a`), 0xef, 0xbe, 0xa0, `b`].bytestr(), // U+FFA0 Halfwidth Hangul filler
		[u8(`a`), 0xef, 0xbf, 0xb0, `b`].bytestr(), // U+FFF0 Default_Ignorable
		[u8(`a`), 0xf0, 0x9b, 0xb2, 0xa0, `b`].bytestr(), // U+1BCA0
		[u8(`a`), 0xf0, 0x9d, 0x85, 0xb3, `b`].bytestr(), // U+1D173
		[u8(`a`), 0xf3, 0xa0, 0x80, 0x81, `b`].bytestr(), // U+E0001 Language Tag
		[u8(0xed), 0xa0, 0x80].bytestr(), // Lone high surrogate U+D800
		[u8(0xed), 0xbf, 0xbf].bytestr(), // Lone low surrogate U+DFFF
		[u8(0xc0), 0x80].bytestr(), // Overlong 2-byte
		[u8(0xe0), 0x80, 0xaf].bytestr(), // Overlong 3-byte
		[u8(0xf0), 0x80, 0x80, 0xaf].bytestr(), // Overlong 4-byte
		[u8(0xf4), 0x90, 0x80, 0x80].bytestr(), // > U+10FFFF
		[u8(0xe2), 0x80].bytestr(), // Truncated sequence
		[u8(0x80)].bytestr(), // Stray continuation
		[u8(0xff)].bytestr(), // Invalid lead byte
	]
	for bad_u in bad_bytes {
		assert_key_rejected(bad_u)
	}
}

fn test_sanitization_and_utf8_helpers() {
	assert sanitize_conversation_id('') == 'unknown'
	long_san := sanitize_conversation_id('conv/with spaces!@#' + 'a'.repeat(250))
	assert long_san.len == 200
	assert !long_san.contains('/') && !long_san.contains(' ')

	assert truncate_utf8_bytes('abc', 0) == ''
	assert truncate_utf8_bytes('abc', 10) == 'abc'
	assert truncate_utf8_bytes('aé', 2) == 'a' // avoids splitting 2-byte UTF-8 sequence

	assert escape_json_str('a"b\\c\n\r\t\x01') == 'a\\"b\\\\c\\n\\r\\t\\u0001'
}

fn test_wal_framing_roundtrip_legacy_and_single_bit_flips() {
	payload := '{"storage_key":"k1","content":"hello world"}'
	framed := frame_wal_record(payload) or { panic(err) }
	assert framed.starts_with(wal_frame_prefix)
	assert framed.ends_with('\n')

	line := framed[..framed.len - 1]
	parsed, is_framed := parse_wal_record_line(line) or { panic(err) }
	assert is_framed
	assert parsed == payload

	// Blank line returns ('', false); CRLF strips single trailing '\r'.
	blank, blank_framed := parse_wal_record_line('') or { panic(err) }
	assert blank == '' && !blank_framed
	crlf_p, crlf_f := parse_wal_record_line(line + '\r') or { panic(err) }
	assert crlf_f && crlf_p == payload

	// Legacy unframed JSONL line remains readable with is_framed=false.
	leg, leg_f := parse_wal_record_line(payload) or { panic(err) }
	assert !leg_f && leg == payload

	// Reject empty and multiline payloads when framing.
	if _ := frame_wal_record('') {
		assert false, 'empty payload must fail'
	}
	if _ := frame_wal_record('{"a":"x\ny"}') {
		assert false, 'multiline payload must fail'
	}

	// Reject single-bit flips across header, delimiters, len, crc, and payload.
	flip_positions := [0, 3, 4, 5, 12, 13, 14, 21, 22, 23, line.len / 2, line.len - 1]
	for pos in flip_positions {
		mut corrupt := line.bytes()
		corrupt[pos] ^= u8(0x01)
		if _, _ := parse_wal_record_line(corrupt.bytestr()) {
			assert false, 'expected CRC/framing rejection for bit flip at byte ${pos}'
		}
	}

	// Reject uppercase hex in CRC/length field and non-framed garbage.
	mut upper_crc := line.bytes()
	upper_crc[14] = if upper_crc[14] >= `a` && upper_crc[14] <= `f` {
		upper_crc[14] - 32
	} else {
		`A`
	}
	if _, _ := parse_wal_record_line(upper_crc.bytestr()) {
		assert false, 'uppercase hex CRC field must be rejected'
	}
	if _, _ := parse_wal_record_line('GARBAGE') {
		assert false, 'non-framed non-JSON line must be rejected'
	}
}

fn test_text_rank_tool_args_and_metadata_json_helpers() {
	assert tokenize_ascii('Hello, World_42!') == ['hello', 'world', '42']
	assert extract_trigrams('ab').len == 0
	assert extract_trigrams('abab') == ['aba', 'bab']
	ranks := rank_desc([0, 1, 2], [0.2, 0.9, 0.5])
	assert ranks[1] == 1 && ranks[2] == 2 && ranks[0] == 3

	args := parse_tool_args('{"k":"v","n":7,"tags":["a"," ","b"]}')
	assert get_str_arg(args, 'k') == 'v'
	assert get_str_arg(args, 'missing') == ''
	assert get_int_arg(args, 'n', 0) == 7
	assert get_int_arg(args, 'missing', 9) == 9
	assert get_str_array_arg(args, 'tags') == ['a', 'b']
	assert clamp_int(-5, 1, 10) == 1
	assert clamp_int(25, 1, 10) == 10
	assert clamp_int(5, 1, 10) == 5

	meta := encode_metadata_fields_json('T', ['x'], 'c1', 'memory', '2026-01-01T00:00:00Z', {
		'extra': 'ok'
		'title': 'ignored'
	})
	assert meta.contains('"title":"T"')
	assert meta.contains('"tags":["x"]')
	assert meta.contains('"extra":"ok"')
	assert !meta.contains('ignored')
}

fn test_memory_tool_candidate_expiry_bytes_and_lru_helpers() {
	assert has_memory_tool_name(['store_memory'])
	assert !has_memory_tool_name(['web_search'])
	assert candidate_storage_keys('foo') == ['foo', 'msg:foo']
	assert candidate_storage_keys('msg:foo') == ['msg:foo']
	assert !is_expired_unix(0, 10, 100)
	assert !is_expired_unix(100, 10, 109)
	assert is_expired_unix(100, 10, 110)
	assert estimate_record_fields_bytes('k', 'cc', 't', 'c', 'm', 'r', 's', ['tg'], {
		'a': 'b'
	}) > 128

	mut prev := map[string]string{}
	mut next := map[string]string{}
	mut head := ''
	mut tail := ''
	head, tail = lru_touch(mut prev, mut next, head, tail, 'k1')
	head, tail = lru_touch(mut prev, mut next, head, tail, 'k2')
	head, tail = lru_touch(mut prev, mut next, head, tail, 'k3')
	assert head == 'k1' && tail == 'k3'
	head, tail = lru_touch(mut prev, mut next, head, tail, 'k1')
	assert head == 'k2' && tail == 'k1'
	head, tail = lru_remove(mut prev, mut next, head, tail, 'k3')
	assert head == 'k2' && tail == 'k1'
	head, tail = lru_remove(mut prev, mut next, head, tail, 'k2')
	head, tail = lru_remove(mut prev, mut next, head, tail, 'k1')
	assert head == '' && tail == ''
}

struct Utf8BoundaryCase {
	raw  []u8
	cp   u32
	step int
}

fn test_decode_utf8_scalar_ascii_boundary_and_crc32c_vector() {
	// Exact valid/invalid UTF-8 boundaries across 1/2/3/4-byte branches (kills line 37 `< -> <=`).
	for tc in [
		Utf8BoundaryCase{ raw: [u8(0x00)], cp: 0x00, step: 1 },
		Utf8BoundaryCase{ raw: [u8(0x7f)], cp: 0x7f, step: 1 },
		Utf8BoundaryCase{ raw: [u8(0xc2), 0x80], cp: 0x80, step: 2 },
		Utf8BoundaryCase{ raw: [u8(0xdf), 0xbf], cp: 0x7ff, step: 2 },
		Utf8BoundaryCase{ raw: [u8(0xe0), 0xa0, 0x80], cp: 0x800, step: 3 },
		Utf8BoundaryCase{ raw: [u8(0xed), 0x9f, 0xbf], cp: 0xd7ff, step: 3 },
		Utf8BoundaryCase{ raw: [u8(0xee), 0x80, 0x80], cp: 0xe000, step: 3 },
		Utf8BoundaryCase{ raw: [u8(0xef), 0xbf, 0xbf], cp: 0xffff, step: 3 },
		Utf8BoundaryCase{ raw: [u8(0xf0), 0x90, 0x80, 0x80], cp: 0x10000, step: 4 },
		Utf8BoundaryCase{ raw: [u8(0xf4), 0x8f, 0xbf, 0xbf], cp: 0x10ffff, step: 4 },
	] {
		got_cp, got_step := decode_utf8_scalar(tc.raw, 0) or {
			panic('valid UTF-8 ${tc.raw.hex()} failed: ${err}')
		}
		assert got_cp == tc.cp && got_step == tc.step
	}
	for bad in [
		[u8(0x80)],
		[u8(0xc1), 0xbf],
		[u8(0xc2), 0x7f],
		[u8(0xc2), 0xc0],
		[u8(0xc2)],
		[u8(0xe0), 0x9f, 0xbf],
		[u8(0xed), 0xa0, 0x80],
		[u8(0xed), 0xbf, 0xbf],
		[u8(0xe0), 0xa0],
		[u8(0xf0), 0x8f, 0xbf, 0xbf],
		[u8(0xf4), 0x90, 0x80, 0x80],
		[u8(0xf5), 0x80, 0x80, 0x80],
		[u8(0xf0), 0x90, 0x80],
	] {
		if _, _ := decode_utf8_scalar(bad, 0) {
			assert false, 'invalid UTF-8 ${bad.hex()} must fail decode_utf8_scalar'
		}
	}

	// Both inclusive endpoints (plus outside neighbors) of every Default_Ignorable_Code_Point
	// range in wal_codec.v:62-68 (decisively kills line 62 `<= 0x1160` -> `<` and all siblings).
	for ign in [
		u32(0x00ad),
		0x034f,
		0x061c,
		0x115f,
		0x1160,
		0x17b4,
		0x17b5,
		0x180b,
		0x180f,
		0x200b,
		0x200f,
		0x202a,
		0x202e,
		0x2060,
		0x206f,
		0x3164,
		0xfe00,
		0xfe0f,
		0xfeff,
		0xffa0,
		0xfff0,
		0xfff8,
		0x1bca0,
		0x1bca3,
		0x1d173,
		0x1d17a,
		0xe0000,
		0xe0fff,
	] {
		assert is_default_ignorable_cp(ign), 'expected Default_Ignorable for U+${ign:04x}'
	}
	for non_ign in [
		u32(0x00ac),
		0x00ae,
		0x115e,
		0x1161,
		0x17b3,
		0x17b6,
		0x180a,
		0x1810,
		0x200a,
		0x2010,
		0x2029,
		0x202f,
		0x205f,
		0x2070,
		0x3163,
		0x3165,
		0xfdff,
		0xfe10,
		0xfefe,
		0xff00,
		0xff9f,
		0xffa1,
		0xffef,
		0xfff9,
		0x1bc9f,
		0x1bca4,
		0x1d172,
		0x1d17b,
		0xdffff,
		0xe1000,
	] {
		assert !is_default_ignorable_cp(non_ign), 'unexpected Default_Ignorable for U+${non_ign:04x}'
	}

	assert crc32c_bytes([]u8{}) == u32(0)
	assert crc32c_bytes('123456789'.bytes()) == u32(0xe3069283)
}
