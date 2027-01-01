module fitq

// FITQ core parser/decoder fail-closed tests and rotation round-trips.
// Targets: canonical JSON, container/header validation, layout/hash/pad/sign checks,
// meta.source_files verification, drafter metadata, codec vectors and §7 rotations.

import crypto.sha256
import math
import os

fn fitq_test_vectors_path(name string) string {
	return os.join_path(os.join_path(os.dir(@FILE), '..', 'fitq_vectors'), name)
}

fn fitq_test_put_u32(mut b []u8, v u32) {
	b << u8(v & 0xff)
	b << u8((v >> 8) & 0xff)
	b << u8((v >> 16) & 0xff)
	b << u8((v >> 24) & 0xff)
}

fn fitq_test_header_elements(tensors_json string, source_files_json string, payload []u8, snapshot string) []u8 {
	tensor_hash := sha256.sum(payload).hex()
	tensor_sha_json := '{"t":"${tensor_hash}"}'
	weights_sha := sha256.sum(('{"tensor_sha256":${tensor_sha_json},"tensors":${tensors_json}}').bytes()).hex()
	placeholder := '0'.repeat(64)
	// meta keys sorted by code point: names, signature, snapshot, source_files, tensor_sha256, weights_sha256 (source_files optional)
	mut meta := '{"names":{"embedding":"e","experts":"x","head":"h","layers":"l."},"signature":"${placeholder}","snapshot":"${snapshot}"'
	if source_files_json.len > 0 {
		meta += ',"source_files":${source_files_json}'
	}
	meta += ',"tensor_sha256":${tensor_sha_json},"weights_sha256":"${weights_sha}"}'
	mut json := '{"format":"FITQ","meta":${meta},"tensors":${tensors_json},"version":1}'
	sig := sha256.sum(json.bytes()).hex()
	json = json.replace(placeholder, sig)
	mut out := []u8{}
	out << 'FITQ'.bytes()
	fitq_test_put_u32(mut out, u32(1))
	// header length H = minimal padding to 64-byte alignment of 16+H
	mut text_len := json.len
	pad := (64 - ((16 + text_len) % 64)) % 64
	mut hdr_len := u64(text_len + pad)
	// little-endian u64 H
	out << u8(hdr_len & 0xff)
	out << u8((hdr_len >> 8) & 0xff)
	out << u8((hdr_len >> 16) & 0xff)
	out << u8((hdr_len >> 24) & 0xff)
	out << u8((hdr_len >> 32) & 0xff)
	out << u8((hdr_len >> 40) & 0xff)
	out << u8((hdr_len >> 48) & 0xff)
	out << u8((hdr_len >> 56) & 0xff)
	out << json.bytes()
	for _ in 0 .. pad {
		out << u8(0x20)
	}
	out << payload
	return out
}

fn fitq_test_build_simple(source_name string, source_bytes []u8, payload []u8, snapshot string) []u8 {
	tensors_json := '{"t":{"dtype":"F32","kind":"exact","layer":0,"parts":{"data":[0,${payload.len}]},"role":"norms","shape":[2]}}'
	sf_hash := sha256.sum(source_bytes).hex()
	sf_json := '{"${source_name}":{"bytes":${source_bytes.len},"sha256":"${sf_hash}"}}'
	return fitq_test_header_elements(tensors_json, sf_json, payload, snapshot)
}

fn fitq_test_write(path string, data []u8) ! {
	mut f := os.create(path)!
	f.write(data)!
	f.close()
}


fn fitq_test_parse_buffer(data []u8, folder string) !FitqFile {
	mut src := FitqSource{
		is_buffer: true
		buf:       data
		file_size: u64(data.len)
	}
	return fitq_parse_source(mut src, '<buffer>', folder)
}

fn fitq_test_find_bytes(hay []u8, needle string) int {
	nb := needle.bytes()
	if nb.len == 0 || nb.len > hay.len {
		return -1
	}
	for i := 0; i <= hay.len - nb.len; i++ {
		mut ok := true
		for j in 0 .. nb.len {
			if hay[i + j] != nb[j] {
				ok = false
				break
			}
		}
		if ok {
			return i
		}
	}
	return -1
}

fn fitq_test_resign(raw []u8) []u8 {
	mut hdr_len := u64(0)
	for i in 0 .. 8 {
		hdr_len |= u64(raw[8 + i]) << (8 * u32(i))
	}
	mut text_len := int(hdr_len)
	for text_len > 0 && raw[16 + text_len - 1] == u8(0x20) {
		text_len--
	}
	at := fitq_test_find_bytes(raw[16..16 + text_len], '"signature":"')
	assert at >= 0
	sig_at := 16 + at + '"signature":"'.len
	mut zeroed := raw[16..16 + text_len].clone()
	for j in 0 .. 64 {
		zeroed[at + '"signature":"'.len + j] = u8(`0`)
	}
	sig := sha256.sum(zeroed).hex()
	mut out := raw.clone()
	for j in 0 .. 64 {
		out[sig_at + j] = sig[j]
	}
	return out
}

fn fitq_test_build_custom(names_json string, tensors_json string, tensor_sha_json string, meta_extra string, snapshot string, payload []u8) []u8 {
	weights_sha := sha256.sum(('{"tensor_sha256":' + tensor_sha_json + ',"tensors":' + tensors_json + '}').bytes()).hex()
	placeholder := '0'.repeat(64)
	mut meta := '{"names":' + names_json + ',"signature":"' + placeholder + '","snapshot":"' + snapshot + '"' + meta_extra + ',"tensor_sha256":' + tensor_sha_json + ',"weights_sha256":"' + weights_sha + '"}'
	mut json := '{"format":"FITQ","meta":' + meta + ',"tensors":' + tensors_json + ',"version":1}'
	sig := sha256.sum(json.bytes()).hex()
	json = json.replace(placeholder, sig)
	mut out := []u8{}
	out << 'FITQ'.bytes()
	fitq_test_put_u32(mut out, u32(1))
	pad := (64 - ((16 + json.len) % 64)) % 64
	hdr_len := u64(json.len + pad)
	for i in 0 .. 8 {
		out << u8((hdr_len >> (8 * u32(i))) & 0xff)
	}
	out << json.bytes()
	for _ in 0 .. pad {
		out << u8(0x20)
	}
	out << payload
	return out
}

fn fitq_test_build_one(tensor_body string, meta_extra string, payload []u8) []u8 {
	names := '{"embedding":"e","experts":"x","head":"h","layers":"l."}'
	tensors_json := '{"t":' + tensor_body + '}'
	tsha := '{"t":"' + sha256.sum(payload).hex() + '"}'
	return fitq_test_build_custom(names, tensors_json, tsha, meta_extra, '1.0', payload)
}

fn fitq_test_refused(container []u8, folder string, needle string) {
	mut refused := false
	fitq_test_parse_buffer(container, folder) or {
		refused = true
		assert err.msg().contains(needle), 'expected error containing [${needle}], got: ${err.msg()}'
	}
	assert refused, 'expected refusal containing [${needle}]'
}

fn fitq_test_exact_body(dtype string, count int) string {
	isz := fitq_exact_item_size(dtype) or { panic('bad test dtype ${dtype}') }
	return '{"dtype":"' + dtype + '","kind":"exact","layer":0,"parts":{"data":[0,' + (count * isz).str() + ']},"role":"norms","shape":[' + count.str() + ']}'
}

fn fitq_test_build_int8row(scale_bits u16) []u8 {
	mut payload := []u8{len: 128}
	for r in 0 .. 32 {
		payload[r * 2] = u8(0x00)
		payload[r * 2 + 1] = u8(0x3C) // f16 1.0
	}
	payload[0] = u8(scale_bits & 0xff)
	payload[1] = u8(scale_bits >> 8)
	for i in 64 .. 128 {
		payload[i] = u8(0x80)
	}
	body := '{"kind":"int8row","layer":0,"parts":{"scale":[0,64],"u8":[64,64]},"role":"r","shape":[32,2]}'
	return fitq_test_build_one(body, '', payload)
}

fn fitq_test_build_signs_pair(sign_n int, sign_block int) []u8 {
	mut payload := []u8{len: 384}
	for r in 0 .. 16 {
		payload[64 + r * 2] = u8(0x00)
		payload[64 + r * 2 + 1] = u8(0x3C) // s_row f16 1.0
	}
	for i in 128 .. 384 {
		payload[i] = u8(0x80)
	}
	a_sha := sha256.sum(payload[0..4]).hex()
	mut bbytes := []u8{}
	bbytes << payload[64..96]
	bbytes << payload[128..384]
	b_sha := sha256.sum(bbytes).hex()
	tensors_json := '{"a":{"kind":"signs","layer":0,"n":' + sign_n.str() + ',"block":' + sign_block.str() + ',"parts":{"bits":[0,4]},"role":"r","shape":[' + sign_n.str() + ']},"b":{"kind":"plain8","layer":0,"parts":{"s_row":[64,32],"u8":[128,256]},"role":"r","shape":[16,16],"rot_in":16,"rot_out":1,"sign_in":"a"}}'
	tsha := '{"a":"' + a_sha + '","b":"' + b_sha + '"}'
	names := '{"embedding":"e","experts":"x","head":"h","layers":"l."}'
	return fitq_test_build_custom(names, tensors_json, tsha, '', '1.0', payload)
}

fn test_fitq_review_regressions() {
	// --- integrity tamper: signature and weights_sha256 ---
	mut payload := []u8{len: 8}
	payload[2] = u8(0x80)
	payload[3] = u8(0x3F)
	valid := fitq_test_build_one(fitq_test_exact_body('F32', 2), '', payload)
	base := fitq_test_parse_buffer(valid, '')!
	assert base.tensor_names == ['t']
	mut sig_bad := valid.clone()
	sig_off := fitq_test_find_bytes(sig_bad, '"signature":"') + '"signature":"'.len
	sig_bad[sig_off] = if sig_bad[sig_off] == u8(`0`) { u8(`1`) } else { u8(`0`) }
	fitq_test_refused(sig_bad, '', 'meta.signature')
	mut w_bad := valid.clone()
	w_off := fitq_test_find_bytes(w_bad, '"weights_sha256":"') + '"weights_sha256":"'.len
	w_bad[w_off] = if w_bad[w_off] == u8(`0`) { u8(`1`) } else { u8(`0`) }
	w_bad = fitq_test_resign(w_bad)
	fitq_test_refused(w_bad, '', 'meta.weights_sha256')

	// --- meta.sizes/meta.stats: refused in 1.0, allowed in later 1.x ---
	fitq_test_refused(fitq_test_build_one(fitq_test_exact_body('F32', 2), ',"sizes":{"x":1}', payload), '', 'meta.sizes')
	fitq_test_refused(fitq_test_build_one(fitq_test_exact_body('F32', 2), ',"stats":{"x":1}', payload), '', 'meta.stats')
	for snap in ['1.1', '1.2'] {
		names := '{"embedding":"e","experts":"x","head":"h","layers":"l."}'
		body := fitq_test_exact_body('F32', 2)
		tensors_json := '{"t":' + body + '}'
		tsha := '{"t":"' + sha256.sum(payload).hex() + '"}'
		c := fitq_test_build_custom(names, tensors_json, tsha, ',"sizes":{"x":1},"stats":{"x":1}', snap, payload)
		f := fitq_test_parse_buffer(c, '')!
		assert f.snapshot == snap
		assert f.has_meta_sizes && f.has_meta_stats
		assert fitq_decode_tensor_f32(f, 't')![0] == f32(1.0)
	}

	// --- meta.names malformed ---
	bad_names := '{"embedding":"e","experts":"x","head":"h"}'
	body := fitq_test_exact_body('F32', 2)
	tensors_json := '{"t":' + body + '}'
	tsha := '{"t":"' + sha256.sum(payload).hex() + '"}'
	fitq_test_refused(fitq_test_build_custom(bad_names, tensors_json, tsha, '', '1.0', payload), '', 'meta.names')
	empty_names := '{"embedding":"","experts":"x","head":"h","layers":"l."}'
	fitq_test_refused(fitq_test_build_custom(empty_names, tensors_json, tsha, '', '1.0', payload), '', 'meta.names')

	// --- meta.partial malformed non-null is refused; null and object accepted ---
	fitq_test_refused(fitq_test_build_one(body, ',"partial":"layers"', payload), '', 'meta.partial')
	fitq_test_refused(fitq_test_build_one(body, ',"partial":true', payload), '', 'meta.partial')
	fitq_test_refused(fitq_test_build_one(body, ',"partial":[0]', payload), '', 'meta.partial')
	f_null := fitq_test_parse_buffer(fitq_test_build_one(body, ',"partial":null', payload), '')!
	assert !f_null.has_partial
	f_part := fitq_test_parse_buffer(fitq_test_build_one(body, ',"partial":{"layers":[0]}', payload), '')!
	assert f_part.has_partial

	// --- unknown record key / kind fail closed ---
	unk_key := '{"dtype":"F32","kind":"exact","layer":0,"parts":{"data":[0,8]},"role":"r","shape":[2],"bogus":1}'
	fitq_test_refused(fitq_test_build_one(unk_key, '', payload), '', 'key not defined')
	unk_kind := '{"kind":"nvfp4","layer":0,"parts":{"data":[0,8]},"role":"r","shape":[2]}'
	fitq_test_refused(fitq_test_build_one(unk_kind, '', payload), '', 'kind')

	// --- sign_in n/block mismatch is refused after records parse ---
	fitq_test_refused(fitq_test_build_signs_pair(32, 16), '', 'sign_in')
	fitq_test_refused(fitq_test_build_signs_pair(16, 8), '', 'sign_in')
	// positive control: matching n/block parses
	ok_pair := fitq_test_parse_buffer(fitq_test_build_signs_pair(16, 16), '')!
	assert ok_pair.tensor_names.len == 2

	// --- row scales: zero, negative zero and non-finite are refused ---
	fitq_test_refused(fitq_test_build_int8row(u16(0x0000)), '', 'row scale zero')
	fitq_test_refused(fitq_test_build_int8row(u16(0x8000)), '', 'row scale zero')
	fitq_test_refused(fitq_test_build_int8row(u16(0x7C00)), '', 'not finite')
	fitq_test_refused(fitq_test_build_int8row(u16(0x7E00)), '', 'not finite')
	ok_scale := fitq_test_parse_buffer(fitq_test_build_int8row(u16(0x3C00)), '')!
	assert ok_scale.tensor_names == ['t']

	// --- BOOL bytes must be 0 or 1 ---
	mut bool_payload := [u8(0), 1, 0, 1, 1, 0, 0, 1]
	bool_body := fitq_test_exact_body('BOOL', 8)
	ok_bool := fitq_test_parse_buffer(fitq_test_build_one(bool_body, '', bool_payload), '')!
	assert fitq_decode_tensor_f32(ok_bool, 't')!.len == 8
	mut bad_bool_payload := bool_payload.clone()
	bad_bool_payload[3] = u8(2)
	fitq_test_refused(fitq_test_build_one(bool_body, '', bad_bool_payload), '', 'BOOL byte')

	// --- uppercase container extension is discovered case-insensitively ---
	tmp := os.join_path(os.temp_dir(), 'es_fitq_upper_${os.getpid()}')
	os.mkdir_all(tmp) or { assert false, '${err}' }
	defer {
		os.rmdir_all(tmp) or {}
	}
	fitq_test_write(os.join_path(tmp, 'MODEL.FITQ'), valid)!
	found := fitq_find_folder_file(tmp)!
	assert os.file_name(found) == 'MODEL.FITQ'
}

fn test_fitq_parse_valid_synthetic_and_source_files() {
	mut payload := []u8{len: 8}
	// f32 1.5 and -2.25 little-endian
	payload[0] = u8(0x00)
	payload[1] = u8(0x00)
	payload[2] = u8(0xC0)
	payload[3] = u8(0x3F)
	payload[4] = u8(0x00)
	payload[5] = u8(0x00)
	payload[6] = u8(0x10)
	payload[7] = u8(0xC0)
	tmp := os.join_path(os.temp_dir(), 'es_fitq_src_${os.getpid()}')
	os.mkdir_all(tmp) or { assert false, '${err}' }
	defer {
		os.rmdir_all(tmp) or {}
	}
	cfg := '{"model_type":"synthetic"}\n'.bytes()
	container := fitq_test_build_simple('config.json', cfg, payload, '1.0')
	fitq_test_write(os.join_path(tmp, 'config.json'), cfg)!
	fitq_test_write(os.join_path(tmp, 'model.fitq'), container)!
	f := fitq_open_folder(tmp)!
	assert f.tensor_names == ['t']
	vals := fitq_decode_tensor_f32(f, 't')!
	assert vals.len == 2
	assert vals[0] == f32(1.5)
	assert vals[1] == f32(-2.25)
	// fitq_read_part and fitq_tensor/enumerate
	assert fitq_enumerate(f) == ['t']
	ti := fitq_tensor(f, 't') or { assert false, 'tensor t missing' }
	assert ti.kind == .exact && ti.dtype == 'F32'
	part := fitq_read_part(f, 't', 'data')!
	assert part == payload
	// cache drop / stats sidecar helper rejects a missing sidecar cleanly
	mut stats_refused := false
	fitq_read_stats_sidecar(f) or { stats_refused = true }
	assert stats_refused
	// source_files validated on open; tampering is refused explicitly
	fitq_validate_source_files(f)!
	fitq_test_write(os.join_path(tmp, 'config.json'), '{"model_type":"tampered"}\n'.bytes())!
	mut bad_refused := false
	fitq_validate_source_files(f) or {
		bad_refused = true
		assert err.msg().contains('sha256') || err.msg().contains('bytes')
	}
	assert bad_refused
	// buffer parse with a missing listed source file is refused at open
	other := os.join_path(os.temp_dir(), 'es_fitq_missing_${os.getpid()}')
	os.mkdir_all(other) or { assert false, '${err}' }
	defer {
		os.rmdir_all(other) or {}
	}
	mut missing_refused := false
	fitq_test_parse_buffer(container, other) or {
		missing_refused = true
		assert err.msg().contains('source_files')
	}
	assert missing_refused
	// invalid source-file name is refused
	inval := fitq_test_build_simple('../config.json', cfg, payload, '1.0')
	mut inval_refused := false
	fitq_test_parse_buffer(inval, tmp) or {
		inval_refused = true
		assert err.msg().contains('source_files')
	}
	assert inval_refused
}

fn test_fitq_fail_closed_container_corruption() {
	raw := os.read_file(fitq_test_vectors_path('rows.fitq'))!.bytes()
	base := fitq_test_parse_buffer(raw, '')!
	assert base.tensor_names.len == 10

	// wrong magic
	mut bad := raw.clone()
	bad[0] = u8(0)
	mut magic_refused := false
	fitq_test_parse_buffer(bad, '') or {
		magic_refused = true
		assert err.msg().contains('magic')
	}
	assert magic_refused
	// unsupported container version 2
	mut bad_ver := raw.clone()
	bad_ver[4] = 2
	mut ver_refused := false
	fitq_test_parse_buffer(bad_ver, '') or {
		ver_refused = true
		assert err.msg().contains('container version')
	}
	assert ver_refused
	// header length not multiple of 64
	mut bad_h := raw.clone()
	bad_h[8] = 1
	bad_h[9] = 0
	bad_h[10] = 0
	bad_h[11] = 0
	mut h_refused := false
	fitq_test_parse_buffer(bad_h, '') or {
		h_refused = true
		assert err.msg().contains('header length')
	}
	assert h_refused
	// truncated payload
	mut truncated := raw[..raw.len - 1].clone()
	mut trunc_refused := false
	fitq_test_parse_buffer(truncated, '') or { trunc_refused = true }
	assert trunc_refused
	// trailing byte after last part
	mut trailing := raw.clone()
	trailing << u8(0)
	mut trail_refused := false
	fitq_test_parse_buffer(trailing, '') or {
		trail_refused = true
		assert err.msg().contains('trailing')
	}
	assert trail_refused
	// flip a payload byte of the first tensor part -> tensor_sha256 mismatch
	mut flipped := raw.clone()
	first_name := base.tensor_names[0]
	first_p := base.tensors[first_name].parts[base.tensors[first_name].parts.keys()[0]]
	flipped[int(base.payload_offset + first_p.offset)] ^= u8(1)
	mut hash_refused := false
	fitq_test_parse_buffer(flipped, '') or {
		hash_refused = true
		assert err.msg().contains('tensor_sha256')
	}
	assert hash_refused
	// non-zero gap bytes between 64-byte aligned parts
	// find a gap in the golden file layout
	mut prev_end := u64(0)
	mut seen_part := false
	mut gap_at := i64(-1)
	outer: for name in base.tensor_names {
		mut pns := base.tensors[name].parts.keys()
		pns.sort()
		for pn in pns {
			p := base.tensors[name].parts[pn]
			if seen_part && p.offset > prev_end {
				gap_at = i64(base.payload_offset + prev_end)
				break outer
			}
			seen_part = true
			prev_end = p.offset + p.nbytes
		}
	}
	assert gap_at >= 0, 'rows.fitq must contain at least one aligned gap to test gap refusal'
	mut gap_bad := raw.clone()
	gap_bad[int(gap_at)] = u8(1)
	mut gap_refused := false
	fitq_test_parse_buffer(gap_bad, '') or {
		gap_refused = true
		assert err.msg().contains('gap')
	}
	assert gap_refused
	// truncated header JSON text: pad with spaces cannot rescue missing '}'
	mut hdr_bad := raw.clone()
	hdr_bad[16] = u8(0x58)
	mut json_refused := false
	fitq_test_parse_buffer(hdr_bad, '') or { json_refused = true }
	assert json_refused
}

fn test_fitq_fail_closed_canonical_json() {
	// duplicate key at any depth
	mut dup_refused := false
	fitq_json_parse('{"a":1,"a":2}') or {
		dup_refused = true
		assert err.msg().contains('duplicate')
	}
	assert dup_refused
	mut dup_nested_refused := false
	fitq_json_parse('{"a":{"b":1,"b":2}}') or {
		dup_nested_refused = true
		assert err.msg().contains('duplicate')
	}
	assert dup_nested_refused
	// non-canonical whitespace / non-ASCII raw bytes / trailing garbage
	mut ws_refused := false
	fitq_json_parse('{"a": 1}') or { ws_refused = true }
	assert ws_refused
	mut trail_space_refused := false
	fitq_json_parse('{"a":1} ') or { trail_space_refused = true }
	assert trail_space_refused
	mut garbage_refused := false
	fitq_json_parse('{"a":1}x') or { garbage_refused = true }
	assert garbage_refused
	mut nf_refused := false
	fitq_json_parse('{"a":"' + [u8(0xc3), u8(0xa9)].bytestr() + '"}') or {
		nf_refused = true
		assert err.msg().contains('ASCII')
	}
	assert nf_refused
	// escaped JSON unicode is accepted (the wire bytes stay ASCII)
	uni := fitq_json_parse('{"a":"\\u00e9"}')!
	uni_val := uni.node(uni.node(uni.root).obj['a']).s
	assert uni_val == [u8(0xc3), u8(0xa9)].bytestr(), 'got ${uni_val.bytes()}'
	// arbitrary-size integers are retained digit for digit; overflow refused by i64 parser
	doc := fitq_json_parse('{"big":123456789012345678901234567890,"small":-7,"real":30.0,"int":30}')!
	root := doc.node(doc.root)
	big_idx := root.obj['big']
	assert doc.node(big_idx).int_raw == '123456789012345678901234567890'
	mut big_refused := false
	fitq_json_i64(&doc.nodes[big_idx]) or { big_refused = true }
	assert big_refused
	assert fitq_json_i64(&doc.nodes[root.obj['small']])! == -7
	assert doc.node(root.obj['real']).kind == .realv
	assert doc.node(root.obj['int']).kind == .intv
	assert doc.node(root.obj['int']).int_raw == '30'
	// escapes round-trip to decoded strings
	esc := fitq_json_parse('{"s":"a\\"b\\\\c\\u00e9"}')!
	assert esc.node(esc.node(esc.root).obj['s']).s == 'a"b\\cé'
	// empty tensor object / missing keys are structural errors in header validation
	// (parse_value is still valid JSON; container validation refuses via parse_header)
}

fn test_fitq_fail_closed_pad_bits_and_regions() {
	// t2p5 packedrow tail ring 160 must carry zero pad bits; setting a pad bit is refused.
	f := fitq_open_file(fitq_test_vectors_path('rows.fitq'))!
	name := 'golden.rows_t2p5_d416.weight'
	info := f.tensors[name]
	raw := fitq_read_part(f, name, 'streams')!
	words := fitq_bytes_to_words(raw, 'streams')!
	row_words := fitq_row_words(416, info.code)
	// row 0: full piece 20 words then tail 13 words; t2p5 tail 160 -> 400 bits in 13 words, 16 pad bits.
	tail_start := row_words - 13
	mut tail := words[tail_start..tail_start + 13].clone()
	assert fitq_check_ring_pad_bits(info.code, tail, 160)
	// decode ring on valid tail succeeds
	q := fitq_decode_ring(info.code, tail, 160)!
	assert q.len == 160
	tail[12] |= u32(1)
	assert !fitq_check_ring_pad_bits(info.code, tail, 160)
	mut pad_refused := false
	fitq_decode_ring(info.code, tail, 160) or {
		pad_refused = true
		assert err.msg().contains('pad bits')
	}
	assert pad_refused
	// wrong word count is refused
	mut wrong_refused := false
	fitq_decode_ring(info.code, tail[..12], 160) or { wrong_refused = true }
	assert wrong_refused
}

fn test_fitq_codec_all_zero_and_ring_shapes() {
	// All-zero invariant on all seven code types: every decoded q == 0.
	for code in [FitqCode.t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6] {
		for nvals in [32, 160, 256] {
			w := fitq_ring_words(nvals, code)
			words := []u32{len: w}
			q := fitq_decode_ring(code, words, nvals)!
			assert q.len == nvals
			for v in q {
				assert v == 0, '${fitq_code_name(code)} nvals=${nvals} all-zero invariant broken'
			}
			// pad bits are zero, so check passes
			assert fitq_check_ring_pad_bits(code, words, nvals)
		}
		// non-multiple-of-32 ring refused
		mut bad_ring := false
		fitq_decode_ring(code, []u32{len: 64}, 28) or { bad_ring = true }
		assert bad_ring
	}
}

fn test_fitq_spec_6_8_vectors_spot() {
	// FORMAT.md §6.8: tile words are xorshift32(0x12345678) first W words.
	// Checks q[0:8], sum and check of each code type's 256-value tile.
	// (Expected values transcribed from the published spec vectors.)
	mut x := u32(0x12345678)
	mut xs := []u32{len: 48}
	for i in 0 .. 48 {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		xs[i] = x
	}
	names := ['t2', 't2p5', 't3', 't3p5', 't4', 't5', 't6']
	sums := [32953, 31815, 33981, 5395, 7444, 29464, 29236]
	checks := [u32(0x0043D88E), 0x003F11F1, 0x0040FF36, 0x000A6906, 0x000E8E63, 0x00395CEA, 0x0038D490]
	firsts := [
		[u8(18), 167, 117, 147, 24, 207, 108, 84],
		[u8(148), 86, 115, 106, 90, 81, 219, 165],
		[u8(246), 172, 230, 149, 124, 140, 148, 104],
		[u8(6), 14, 24, 21, 13, 13, 39, 31],
		[u8(32), 31, 20, 36, 16, 31, 45, 43],
		[u8(110), 134, 108, 163, 78, 108, 139, 131],
		[u8(102), 110, 116, 167, 91, 120, 156, 160],
	]
	for ci in 0 .. names.len {
		code := fitq_code_from_name(names[ci])!
		spec := fitq_code_spec(code)
		words := xs[..spec.w].clone()
		q := fitq_decode_ring(code, words, 256)!
		mut sum := i64(0)
		mut chk := u32(0)
		for p in 0 .. q.len {
			sum += i64(q[p])
			chk = u32(u64(chk) + u64(u32(p + 1)) * u64(q[p]))
		}
		assert sum == i64(sums[ci]), '${names[ci]} sum ${sum} != ${sums[ci]}'
		assert chk == checks[ci], '${names[ci]} check 0x${chk:08x} != 0x${checks[ci]:08x}'
		for p in 0 .. 8 {
			assert q[p] == firsts[ci][p], '${names[ci]} q[${p}] ${q[p]} != ${firsts[ci][p]}'
		}
	}
	// Short tail rings (t2p5 160, t3p5 160, t3p5 32) from the spec vectors.
	t2p5 := [u32(0xF41BFF65), 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC,
		0xA095D974, 0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000]
	q := fitq_decode_ring(.t2p5, t2p5, 160)!
	mut s := i64(0)
	for v in q {
		s += i64(v)
	}
	assert s == 20388
	assert q[0] == 48 && q[1] == 91 && q[2] == 215 && q[3] == 128
	t3p5 := [u32(0x87985AA5), 0x155B0000, 0x4820F4C4, 0x81B3AC98]
	q2 := fitq_decode_ring(.t3p5, t3p5, 32)!
	mut s2 := i64(0)
	for v in q2 {
		s2 += i64(v)
	}
	assert s2 == 633
	assert q2[0] == 10 && q2[1] == 14 && q2[2] == 5 && q2[3] == 20
}

fn test_fitq_rotation_roundtrip_all_blocks() {
	// Exercise must-support blocks: rot_in 1..4096, rot_out 1..128.
	for b in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
		n := 4096
		mut x := []f32{len: n}
		for i in 0 .. n {
			x[i] = f32(math.sin(f64(i + 1) * 0.031) * 1.25 + math.cos(f64(i) * 0.11))
		}
		mut signs := []u8{len: n}
		for i in 0 .. n {
			signs[i] = u8((i * 7 + 3) & 1)
		}
		y := fitq_rotate_vector(x, b, signs)!
		z := fitq_inverse_rotate_vector(y, b, signs)!
		for i in 0 .. n {
			assert math.abs(f64(z[i]) - f64(x[i])) < 1e-5, 'rotate roundtrip block ${b} idx ${i}: ${z[i]} != ${x[i]}'
		}
		// Hadamard energy preserved (orthonormal transform)
		mut ex := f64(0)
		mut ey := f64(0)
		for i in 0 .. n {
			ex += f64(x[i]) * f64(x[i])
			ey += f64(y[i]) * f64(y[i])
		}
		assert math.abs(ex - ey) / ex < 1e-5, 'rotation energy block ${b}: ${ex} vs ${ey}'
	}
	// Matrix unrotation inverts the §7.2 forward rotation W~ = V W U^T.
	// Build W [32, 64]; forward: row rotate (rot_in=64) then column rotate (rot_out=32).
	n := 32
	k := 64
	rot_in := 64
	rot_out := 32
	mut w := []f32{len: n * k}
	for i in 0 .. n * k {
		w[i] = f32(math.sin(f64(i + 1) * 0.017) * 0.9)
	}
	mut sign_in := []u8{len: k}
	for i in 0 .. k {
		sign_in[i] = u8((i * 5 + 1) & 1)
	}
	mut sign_out := []u8{len: n}
	for i in 0 .. n {
		sign_out[i] = u8((i * 3 + 2) & 1)
	}
	mut wt := []f32{len: n * k}
	// right multiply by R_in on each row: R_in(x) = had_in(sign_in * x)
	for r in 0 .. n {
		row := w[r * k..r * k + k].clone()
		rot_row := fitq_rotate_vector(row, rot_in, sign_in)!
		for c in 0 .. k {
			wt[r * k + c] = rot_row[c]
		}
	}
	// left multiply by R_out on each column
	mut col := []f32{len: n}
	for c in 0 .. k {
		for r in 0 .. n {
			col[r] = wt[r * k + c]
		}
		rc := fitq_rotate_vector(col, rot_out, sign_out)!
		for r in 0 .. n {
			wt[r * k + c] = rc[r]
		}
	}
	back := fitq_unrotate_matrix(wt, n, k, rot_in, sign_in, rot_out, sign_out)!
	for i in 0 .. n * k {
		assert math.abs(f64(back[i]) - f64(w[i])) < 1e-4, 'unrotate idx ${i}: ${back[i]} != ${w[i]}'
	}
	// invalid block sizes are refused
	mut bad_block := false
	fitq_hadamard_f64([]f64{len: 8}, 3) or { bad_block = true }
	assert bad_block
	mut bad_in := false
	fitq_unrotate_matrix(wt, n, k, 3, sign_in, rot_out, sign_out) or { bad_in = true }
	assert bad_in
	mut bad_out := false
	fitq_unrotate_matrix(wt, n, k, rot_in, sign_in, 12, sign_out) or { bad_out = true }
	assert bad_out
}

fn test_fitq_numeric_conversions() {
	// f16 exact conversions
	assert fitq_f16_to_f32(0x3C00) == f32(1.0)
	assert fitq_f16_to_f32(0xBC00) == f32(-1.0)
	assert fitq_f16_to_f32(0x0000) == f32(0.0)
	assert fitq_f16_to_f32(0x8000) == f32(-0.0)
	assert fitq_f16_to_f32(0x0001) == f32(1.0 / 16777216.0)
	assert math.is_inf(f64(fitq_f16_to_f32(0x7C00)), 0)
	assert math.is_nan(f64(fitq_f16_to_f32(0x7E00)))
	// f32 -> f16 RNE round trips
	for v in [f32(0.0), -0.0, 1.0, -1.5, 65504.0, 0.000030517578125, 0.333251953125] {
		bits := fitq_f32_to_f16_bits(v)
		back := fitq_f16_to_f32(bits)
		assert back == v, 'f16 roundtrip ${v} -> 0x${bits:04x} -> ${back}'
	}
	assert fitq_f32_to_f16_bits(f32(100000.0)) == u16(0x7C00)
	assert math.is_inf(f64(fitq_f16_to_f32(fitq_f32_to_f16_bits(-100000.0))), 0)
	// bf16 round trip on representable values
	for v in [f32(0.0), 1.0, -2.0, 0.5] {
		assert fitq_bf16_to_f32(fitq_bf16_from_f32(v)) == v
	}
	// fp8 conversions
	assert fitq_fp8_e4m3_to_f32(0x38) == f32(1.0)
	assert math.is_nan(f64(fitq_fp8_e4m3_to_f32(0x7F)))
	assert fitq_fp8_e5m2_to_f32(0x3C) == f32(1.0)
	assert math.is_inf(f64(fitq_fp8_e5m2_to_f32(0x7C)), 0)
	// exact dtype item sizes
	assert fitq_exact_item_size('BOOL')! == 1
	assert fitq_exact_item_size('F16')! == 2
	assert fitq_exact_item_size('F64')! == 8
	mut nope_refused := false
	fitq_exact_item_size('NOPE') or { nope_refused = true }
	assert nope_refused
	// packed weight formula matches §6.7 (float arithmetic steps)
	w := fitq_packed_weight(.t2, u8(18), f32(0.01878814958035946), u16(0x3555))
	// spec vector w[0] for t2: 0xBF2DADD8
	assert math.f32_bits(w) == u32(0xBF2DADD8), 'w0 bits 0x${math.f32_bits(w):08x}'
}

fn test_fitq_add_only_snapshot_tolerance() {
	// §4.2.1 / §12: meta.snapshot is information; later 1.x snapshots must not be refused.
	mut payload := []u8{len: 8}
	payload[0] = u8(0x00)
	payload[1] = u8(0x00)
	payload[2] = u8(0x80)
	payload[3] = u8(0x3F)
	tmp := os.join_path(os.temp_dir(), 'es_fitq_snap_${os.getpid()}')
	os.mkdir_all(tmp) or { assert false, '${err}' }
	defer {
		os.rmdir_all(tmp) or {}
	}
	fitq_test_write(os.join_path(tmp, 'config.json'), '{}'.bytes())!
	for snap in ['1.0', '1.1', '1.2', '1.9'] {
		container := fitq_test_build_simple('config.json', '{}'.bytes(), payload, snap)
		f := fitq_test_parse_buffer(container, tmp)!
		assert f.snapshot == snap
		vals := fitq_decode_tensor_f32(f, 't')!
		assert vals[0] == f32(1.0)
	}
	// Container version 2 still fails closed (no v2 spec published yet).
	mut v2 := fitq_test_build_simple('config.json', '{}'.bytes(), payload, '2.0')
	v2[4] = u8(2)
	mut refused := false
	fitq_test_parse_buffer(v2, tmp) or {
		refused = true
		assert err.msg().contains('container version')
	}
	assert refused
	// Unknown kind / code names fail closed (full reader needs every record).
	mut kind_refused := false
	fitq_kind_from_name('nvfp4') or { kind_refused = true }
	assert kind_refused
	mut code_refused := false
	fitq_code_from_name('t1p5') or { code_refused = true }
	assert code_refused
	buf_src := FitqSource{
		is_buffer: true
		buf:       'abc'.bytes()
		file_size: 3
	}
	h := buf_src.hash_range(0, 3) or { panic(err) }
	assert h.len == 64 && h == fitq_hash_hex('abc'.bytes())
}

fn test_fitq_parse_drafter_linear_re_and_source_prefix_guards() {
	sha := '0'.repeat(64)
	valid_json := '{"drafter":{"target":{"model_type":"qwen3","config_sha256":"${sha}"},"linear_re":"^layers\\\\.[0-9]+\\\\.","source":{"prefix":"model.layers."}}}'
	doc := fitq_json_parse(valid_json) or { panic(err) }
	meta_obj := doc.node(doc.root).obj
	info := fitq_parse_drafter(&doc, meta_obj) or { panic(err) }
	assert info.has_drafter
	assert info.linear_re == '^layers\\.[0-9]+\\.'
	assert info.source_prefix == 'model.layers.'

	// Asymmetric rejection cases for linear_re and source.prefix.
	bad_re := ['', 'a\\tb', 'a\\u007fb']
	for re in bad_re {
		txt := '{"drafter":{"target":{"model_type":"qwen3","config_sha256":"${sha}"},"linear_re":"${re}"}}'
		bd := fitq_json_parse(txt) or { panic(err) }
		if _ := fitq_parse_drafter(&bd, bd.node(bd.root).obj) {
			assert false, 'expected linear_re rejection for ${re}'
		}
	}
	bad_pfx := ['', 'a..b', 'a b', 'a\\u0001b', 'a\\u007fb']
	for pfx in bad_pfx {
		txt := '{"drafter":{"target":{"model_type":"qwen3","config_sha256":"${sha}"},"source":{"prefix":"${pfx}"}}}'
		bd := fitq_json_parse(txt) or { panic(err) }
		if _ := fitq_parse_drafter(&bd, bd.node(bd.root).obj) {
			assert false, 'expected source.prefix rejection for ${pfx}'
		}
	}
}
