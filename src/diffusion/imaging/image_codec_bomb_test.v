// Scope: Adversarial unit tests for diffusion PNG zlib inflation time, ratio, overflow, IDAT, and chunk-bound guards.
// Targets: BoundedInflateSink, bounded_inflate_cb, png_append_idat_bounded, decode_png, embed_png_text_chunk.
// Invariants: Expired deadline, >100x ratio above 1 MiB floor, overflow-safe ratio math, multi-IDAT cap,
//             and 32-bit chunk-length wraparound all abort fail-closed with zero silent truncation.
// Bounds: Exact 100x vs 100x+1 ratio, exact 1 MiB vs 1 MiB+1 floor, max_i64 compressed_len, chunk_len=0x7FFFFFF5.
// Roofline: Host CPU codec boundary proofs on <= 1024x1024 synthetic PNG fixtures.
module imaging

import encoding.binary
import hash.crc32
import time
import diffusion.core

fn test_bounded_inflate_cb_time_ratio_and_limit_guards() {
	// Positive control: normal chunk within budget.
	mut ok_sink := BoundedInflateSink{
		buf:            []u8{cap: 64}
		limit:          4096
		compressed_len: 100
		max_ratio:      max_png_inflate_ratio
		deadline_ns:    time.sys_mono_now() + u64(time.second)
	}
	assert bounded_inflate_cb('hello'.bytes(), voidptr(&ok_sink)) == 5
	assert !ok_sink.overflow && !ok_sink.ratio_exceeded && !ok_sink.timeout_exceeded

	// Expired deadline aborts immediately.
	mut to_sink := BoundedInflateSink{
		buf:         []u8{cap: 16}
		limit:       4096
		deadline_ns: time.sys_mono_now() - 1
	}
	assert bounded_inflate_cb('hello'.bytes(), voidptr(&to_sink)) == 0
	assert to_sink.timeout_exceeded

	// Exact 1 MiB floor allows even >100x; 1 MiB + 1 byte triggers ratio guard.
	mut floor_sink := BoundedInflateSink{
		buf:            []u8{len: 1024 * 1024 - 1}
		limit:          32 * 1024 * 1024
		compressed_len: 1024
		max_ratio:      max_png_inflate_ratio
		deadline_ns:    time.sys_mono_now() + u64(time.second)
	}
	assert bounded_inflate_cb([u8(1)], voidptr(&floor_sink)) == 1
	assert !floor_sink.ratio_exceeded
	assert bounded_inflate_cb([u8(2)], voidptr(&floor_sink)) == 0
	assert floor_sink.ratio_exceeded

	// Exact 100x allowed, 100x + 1 rejected.
	mut exact_sink := BoundedInflateSink{
		buf:            []u8{len: 2_000_000 - 1}
		limit:          32 * 1024 * 1024
		compressed_len: 20_000
		max_ratio:      100
		deadline_ns:    time.sys_mono_now() + u64(time.second)
	}
	assert bounded_inflate_cb([u8(1)], voidptr(&exact_sink)) == 1
	assert !exact_sink.ratio_exceeded
	assert bounded_inflate_cb([u8(2)], voidptr(&exact_sink)) == 0
	assert exact_sink.ratio_exceeded

	// Overflow guard: compressed_len * max_ratio would overflow signed i64.
	mut ov_sink := BoundedInflateSink{
		buf:            []u8{len: 1024 * 1024}
		limit:          32 * 1024 * 1024
		compressed_len: i64(0x7ffffffffffffff0)
		max_ratio:      100
		deadline_ns:    time.sys_mono_now() + u64(time.second)
	}
	assert bounded_inflate_cb([u8(1)], voidptr(&ov_sink)) == 1
	assert !ov_sink.ratio_exceeded

	// Zero compressed_len or zero max_ratio disables ratio check without division by zero.
	mut zc_sink := BoundedInflateSink{
		buf:            []u8{len: 1024 * 1024}
		limit:          32 * 1024 * 1024
		compressed_len: 0
		max_ratio:      100
		deadline_ns:    time.sys_mono_now() + u64(time.second)
	}
	assert bounded_inflate_cb([u8(1)], voidptr(&zc_sink)) == 1
	assert !zc_sink.ratio_exceeded
	mut zr_sink := BoundedInflateSink{
		buf:            []u8{len: 1024 * 1024}
		limit:          32 * 1024 * 1024
		compressed_len: 1024
		max_ratio:      0
		deadline_ns:    time.sys_mono_now() + u64(time.second)
	}
	assert bounded_inflate_cb([u8(1)], voidptr(&zr_sink)) == 1
	assert !zr_sink.ratio_exceeded

	// Hard limit overflow aborts immediately.
	mut lim_sink := BoundedInflateSink{
		buf:         []u8{len: 10}
		limit:       12
		deadline_ns: time.sys_mono_now() + u64(time.second)
	}
	assert bounded_inflate_cb('abc'.bytes(), voidptr(&lim_sink)) == 0
	assert lim_sink.overflow
}

fn test_decode_png_end_to_end_bomb_and_chunk_len_overflow() {
	// Real end-to-end >100x bomb PNG (1024x1024 solid RGBA compresses >500x).
	bomb_png := encode_png([]u8{len: 1024 * 1024 * 4}, 1024, 1024, 4) or { panic(err) }
	mut bomb_err := ''
	_ := decode_png(bomb_png) or {
		bomb_err = err.msg()
		core.DecodedPixels{}
	}
	assert bomb_err.contains('100x expansion ratio cap'), 'expected ratio cap error, got: ${bomb_err}'

	// Multi-IDAT cumulative cap rejects chunks exceeding max_b64_image_bytes without allocating 64 MiB twice.
	mut idat := []u8{len: max_b64_image_bytes - 4}
	mut idat_cap_err := ''
	png_append_idat_bounded(mut idat, [u8(1), 2, 3, 4, 5]) or { idat_cap_err = err.msg() }
	assert idat_cap_err.contains('exceeds'), 'expected IDAT cap error, got: ${idat_cap_err}'
	// Exact cap succeeds.
	png_append_idat_bounded(mut idat, [u8(1), 2, 3, 4]) or { panic('exact IDAT cap must succeed: ${err}') }

	// chunk_len = 0x7FFFFFF5 must not wrap signed 32-bit int in decode_png or embed_png_text_chunk.
	mut bad_chunk := []u8{cap: 32}
	bad_chunk << png_signature
	mut len_be := []u8{len: 4}
	binary.big_endian_put_u32(mut len_be, u32(0x7ffffff5))
	bad_chunk << len_be
	type_bytes := 'IHDR'.bytes()
	bad_chunk << type_bytes
	mut crc_be := []u8{len: 4}
	binary.big_endian_put_u32(mut crc_be, crc32.sum(type_bytes))
	bad_chunk << crc_be

	mut dec_wrap_err := ''
	_ := decode_png(bad_chunk) or {
		dec_wrap_err = err.msg()
		core.DecodedPixels{}
	}
	assert dec_wrap_err.contains('truncated PNG chunk payload'), 'unexpected decode_png error: ${dec_wrap_err}'

	mut emb_wrap_err := ''
	_ := embed_png_text_chunk(bad_chunk, 'comment', 'hello') or {
		emb_wrap_err = err.msg()
		[]u8{}
	}
	assert emb_wrap_err.contains('out of bounds'), 'unexpected embed_png_text_chunk error: ${emb_wrap_err}'
}
