// Scope: Adversarial unit tests for multimodal PNG zlib bomb time, ratio, and byte guards.
// Targets: PngInflateBudget, png_inflate_budget_cb.
// Invariants: Expired per-MiB deadline, >100x expansion ratio above 1 MiB, and hard limit
//             overflows abort immediately.
module multimodal

import compress.deflate
import compress.zlib
import time

fn test_png_inflate_budget_cb_time_ratio_and_limit_guards() {
	mut ok_b := PngInflateBudget{
		limit:          4096
		compressed_len: 100
		max_ratio:      png_bomb_max_ratio
		deadline_ns:    i64(time.sys_mono_now()) + i64(time.second)
	}
	assert png_inflate_budget_cb('hello'.bytes(), voidptr(&ok_b)) == 5
	assert !ok_b.exceeded && !ok_b.ratio_exceeded && !ok_b.timeout_exceeded

	mut to_b := PngInflateBudget{
		limit:       4096
		deadline_ns: i64(time.sys_mono_now()) - 1
	}
	assert png_inflate_budget_cb('hello'.bytes(), voidptr(&to_b)) == 0
	assert to_b.timeout_exceeded

	mut ratio_b := PngInflateBudget{
		total:          1024 * 1024
		limit:          32 * 1024 * 1024
		compressed_len: 1024
		max_ratio:      png_bomb_max_ratio
		deadline_ns:    i64(time.sys_mono_now()) + i64(time.second)
	}
	assert png_inflate_budget_cb([u8(1)], voidptr(&ratio_b)) == 0
	assert ratio_b.ratio_exceeded

	mut lim_b := PngInflateBudget{
		total:       10
		limit:       12
		deadline_ns: i64(time.sys_mono_now()) + i64(time.second)
	}
	assert png_inflate_budget_cb('abc'.bytes(), voidptr(&lim_b)) == 0
	assert lim_b.exceeded
}

fn test_doc_inflate_cumulative_deadline_and_trailing_garbage_guards() {
	raw_xml := '<root>hello world</root>'.bytes()
	comp_raw := deflate.compress_raw(raw_xml) or {
		assert false, 'compress_raw failed: ${err}'
		return
	}
	limits := DocExtractLimits{}
	// Valid deflate stream with live cumulative deadline succeeds.
	live_deadline := doc_bomb_deadline_ns(u64(limits.max_uncompressed_bytes))
	txt, next_total := decode_zip_xml_entry('word/document.xml', 8, comp_raw, 0, limits, live_deadline) or {
		assert false, 'expected valid zip xml decode: ${err}'
		return
	}
	assert txt.contains('hello world')
	assert next_total == u64(raw_xml.len)

	// Expired cumulative deadline rejects immediately (never resets per entry).
	mut expired_err := ''
	if _, _ := decode_zip_xml_entry('word/document.xml', 8, comp_raw, 0, limits, i64(time.sys_mono_now()) - 1) {
		assert false, 'expected expired cumulative deadline rejection'
	} else {
		expired_err = err.msg()
	}
	assert expired_err.contains('cumulative CPU time budget')

	// Trailing garbage appended to raw DEFLATE stream must be rejected.
	mut with_garbage := comp_raw.clone()
	with_garbage << [u8(0xde), 0xad, 0xbe, 0xef]
	mut garbage_err := ''
	if _, _ := decode_zip_xml_entry('word/document.xml', 8, with_garbage, 0, limits, live_deadline) {
		assert false, 'expected trailing garbage rejection on zip deflate'
	} else {
		garbage_err = err.msg()
	}
	assert garbage_err.contains('trailing garbage')

	// PDF /FlateDecode must require RFC 1950 zlib header and reject trailing garbage.
	pdf_payload := 'BT (hello pdf) Tj ET'.bytes()
	comp_zlib := zlib.compress(pdf_payload) or {
		assert false, 'zlib.compress failed: ${err}'
		return
	}
	assert is_rfc1950_zlib_header(comp_zlib)
	assert !is_rfc1950_zlib_header([u8(0x1f), 0x8b, 0x08, 0x00, 0x00, 0x00])
	assert !is_rfc1950_zlib_header(comp_raw)
	mut pdf_ok := '%PDF-1.4\n1 0 obj << /Length ${comp_zlib.len} /Filter /FlateDecode >> stream\n'.bytes()
	pdf_ok << comp_zlib
	pdf_ok << '\nendstream\nendobj\n'.bytes()
	res_ok := extract_pdf_text_and_scan_pages(pdf_ok, limits) or {
		assert false, 'expected valid pdf flatedecode parse: ${err}'
		return
	}
	assert res_ok.text.contains('hello pdf')

	mut pdf_garbage := '%PDF-1.4\n1 0 obj << /Length ${comp_zlib.len} /Filter /FlateDecode >> stream\n'.bytes()
	pdf_garbage << comp_zlib
	pdf_garbage << [u8(0xde), 0xad]
	pdf_garbage << '\nendstream\nendobj\n'.bytes()
	if _ := extract_pdf_text_and_scan_pages(pdf_garbage, limits) {
		assert false, 'expected trailing garbage rejection on pdf flatedecode'
	}
	mut pdf_raw_hdr := '%PDF-1.4\n1 0 obj << /Length ${comp_raw.len} /Filter /FlateDecode >> stream\n'.bytes()
	pdf_raw_hdr << comp_raw
	pdf_raw_hdr << '\nendstream\nendobj\n'.bytes()
	if _ := extract_pdf_text_and_scan_pages(pdf_raw_hdr, limits) {
		assert false, 'expected non-zlib header rejection on pdf flatedecode'
	}
}
