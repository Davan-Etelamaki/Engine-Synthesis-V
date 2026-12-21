// Unit tests for stateless in-memory image codec and base64/data-URI helpers.
// Verifies bit-exact RGB & RGBA PNG round-trips, alpha preservation, all 5 PNG row
// filter decoders, corrupt-header/CRC rejection, data-URI parsing, and real JPEG
// encoding validated by in-memory decoding with zero disk writes.
module diffusion

import compress.zlib
import encoding.binary
import hash.crc32
import stbi

fn test_png_rgb_roundtrip_bit_exact() {
	w := 17
	h := 13
	mut px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			px[off] = u8((x * 15 + y * 7) & 0xFF)
			px[off + 1] = u8((y * 19 + 33) & 0xFF)
			px[off + 2] = u8(((x ^ y) * 29) & 0xFF)
		}
	}
	encoded := encode_png(px, w, h, 3) or {
		assert false, 'encode_png RGB failed: ${err}'
		return
	}
	assert encoded[0..8] == png_signature
	decoded := decode_png(encoded) or {
		assert false, 'decode_png RGB failed: ${err}'
		return
	}
	assert decoded.width == w
	assert decoded.height == h
	assert decoded.channels == 3
	assert decoded.mime == 'image/png'
	assert decoded.pixels == px
}

fn test_png_rgba_roundtrip_preserves_alpha() {
	w := 16
	h := 12
	mut px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			px[off] = u8((x * 16) & 0xFF)
			px[off + 1] = u8((y * 21) & 0xFF)
			px[off + 2] = u8(120)
			px[off + 3] = u8(((x + y) * 9) & 0xFF)
		}
	}
	encoded := encode_image(px, w, h, 4, .png, 90, 42) or {
		assert false, 'encode_image RGBA PNG failed: ${err}'
		return
	}
	assert encoded.mime_type == 'image/png'
	assert encoded.channels == 4
	assert encoded.seed == 42
	decoded := decode_image(encoded.data) or {
		assert false, 'decode_image RGBA PNG failed: ${err}'
		return
	}
	assert decoded.width == w
	assert decoded.height == h
	assert decoded.channels == 4
	assert decoded.pixels == px
}

fn build_png_with_filter(pixels []u8, w int, h int, ch int, filter_mode u8) []u8 {
	row_bytes := w * ch
	mut raw_rows := []u8{len: h * (row_bytes + 1)}
	for y := 0; y < h; y++ {
		dst := y * (row_bytes + 1)
		raw_rows[dst] = filter_mode
		cur_row := y * row_bytes
		prev_row := (y - 1) * row_bytes
		for x := 0; x < row_bytes; x++ {
			val := int(pixels[cur_row + x])
			a := if x >= ch { int(pixels[cur_row + x - ch]) } else { 0 }
			b := if y > 0 { int(pixels[prev_row + x]) } else { 0 }
			c := if y > 0 && x >= ch { int(pixels[prev_row + x - ch]) } else { 0 }
			pred := match filter_mode {
				0 { 0 }
				1 { a }
				2 { b }
				3 { (a + b) >> 1 }
				4 { int(paeth_predictor(a, b, c)) }
				else { 0 }
			}
			raw_rows[dst + 1 + x] = u8((val - pred) & 0xFF)
		}
	}
	comp := zlib.compress(raw_rows) or { panic(err) }
	mut out := []u8{}
	for b in png_signature {
		out << b
	}
	mut ihdr := []u8{len: 13}
	binary.big_endian_put_u32(mut ihdr[0..4], u32(w))
	binary.big_endian_put_u32(mut ihdr[4..8], u32(h))
	ihdr[8] = 8
	ihdr[9] = if ch == 4 { u8(6) } else { u8(2) }
	append_png_chunk(mut out, 'IHDR', ihdr)
	append_png_chunk(mut out, 'IDAT', comp)
	append_png_chunk(mut out, 'IEND', []u8{})
	return out
}

fn test_png_all_five_row_filters() {
	w := 8
	h := 6
	mut px := []u8{len: w * h * 3}
	for i := 0; i < px.len; i++ {
		px[i] = u8((i * 37 + 13) & 0xFF)
	}
	for filter := u8(0); filter <= 4; filter++ {
		png := build_png_with_filter(px, w, h, 3, filter)
		dec := decode_png(png) or {
			assert false, 'decode_png failed for filter ${filter}: ${err}'
			return
		}
		assert dec.pixels == px
	}
}

fn test_png_rejects_corrupt_header_and_crc() {
	bad_hdr := [u8(0x00), 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09]
	if _ := decode_png(bad_hdr) {
		assert false, 'expected invalid PNG signature error'
	}
	px := []u8{len: 4 * 4 * 3, init: 128}
	mut valid := encode_png(px, 4, 4, 3) or { panic(err) }
	// Flip a byte inside the IHDR payload to trip CRC32 verification.
	valid[18] ^= 0xFF
	if _ := decode_png(valid) {
		assert false, 'expected CRC32 mismatch error'
	}
	// Verify crc32 import is exercised explicitly.
	assert crc32.sum('IHDR'.bytes()) != u32(0)
}

fn test_data_uri_roundtrip_and_errors() {
	px := [u8(255), 0, 128, 0, 255, 64, 32, 64, 255, 10, 20, 30]
	png := encode_png(px, 2, 2, 3) or { panic(err) }
	uri := encode_data_uri(png, 'image/png')
	assert uri.starts_with('data:image/png;base64,')
	mime, raw := decode_base64_image(uri) or {
		assert false, 'decode_base64_image failed: ${err}'
		return
	}
	assert mime == 'image/png'
	assert raw == png

	// Raw base64 without data URI prefix.
	b64_only := uri.all_after('base64,')
	_, raw2 := decode_base64_image(b64_only) or { panic(err) }
	assert raw2 == png

	// Reject malformed inputs.
	if _, _ := decode_base64_image('') {
		assert false, 'expected error on empty base64 input'
	}
	if _, _ := decode_base64_image('data:image/png;raw,abc') {
		assert false, 'expected error on non-base64 data URI'
	}
	if _, _ := decode_base64_image('data:image/png;base64,!!!invalid!!!') {
		assert false, 'expected error on invalid base64 payload'
	}
}

fn test_jpeg_encode_and_decode_sanity() {
	w := 24
	h := 16
	mut px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			px[off] = u8((x * 10) & 0xFF)
			px[off + 1] = u8((y * 15) & 0xFF)
			px[off + 2] = u8(180)
		}
	}
	enc := encode_image(px, w, h, 3, .jpeg, 90, 7) or {
		assert false, 'encode_image JPEG failed: ${err}'
		return
	}
	assert enc.mime_type == 'image/jpeg'
	assert enc.data.len > 64
	assert enc.data[0] == 0xFF && enc.data[1] == 0xD8 && enc.data[2] == 0xFF
	assert enc.data[enc.data.len - 2] == 0xFF && enc.data[enc.data.len - 1] == 0xD9

	dec := decode_image(enc.data) or {
		assert false, 'decode_image on encoded JPEG failed: ${err}'
		return
	}
	assert dec.width == w
	assert dec.height == h
	assert dec.channels == 3
	assert dec.mime == 'image/jpeg'
	// Verify average pixel fidelity on smooth gradient (lossy JPEG tolerance).
	mut total_err := 0
	for i := 0; i < px.len; i++ {
		diff := int(dec.pixels[i]) - int(px[i])
		total_err += if diff < 0 { -diff } else { diff }
	}
	mae := f64(total_err) / f64(px.len)
	assert mae < 10.0, 'JPEG MAE too high: ${mae}'
}

fn test_png_text_chunk_crc_and_stbi_decode() {
	w := 8
	h := 8
	px := []u8{len: w * h * 3, init: 140}
	base_png := encode_png(px, w, h, 3) or { panic(err) }
	meta := 'neon cat\nNegative prompt: blurry\nSteps: 8, Sampler: euler, Seed: 123'
	with_txt := embed_png_text_chunk(base_png, 'parameters', meta) or {
		assert false, 'embed_png_text_chunk failed: ${err}'
		return
	}
	// Walk chunks and verify CRC32 + tEXt payload placement strictly before IEND.
	mut pos := 8
	mut found_text := ''
	mut text_before_iend := false
	mut seen_iend := false
	for pos < with_txt.len {
		clen := int(binary.big_endian_u32(with_txt[pos..pos + 4]))
		ctype := with_txt[pos + 4..pos + 8].bytestr()
		dstart := pos + 8
		cstart := dstart + clen
		exp_crc := binary.big_endian_u32(with_txt[cstart..cstart + 4])
		got_crc := crc32.sum(with_txt[pos + 4..cstart])
		assert got_crc == exp_crc, 'CRC mismatch on chunk ${ctype}'
		if ctype == 'tEXt' {
			text_before_iend = !seen_iend
			found_text = with_txt[dstart..cstart].bytestr()
		}
		if ctype == 'IEND' {
			seen_iend = true
		}
		pos = cstart + 4
	}
	assert seen_iend && text_before_iend
	assert found_text == 'parameters\x00${meta}'
	// Verify both pure-V decoder and stbi decode cleanly with the tEXt chunk present.
	dec := decode_png(with_txt) or { panic(err) }
	assert dec.pixels == px
	stbi_img := stbi.load_from_memory(with_txt.data, with_txt.len, stbi.LoadParams{
		desired_channels: 3
	}) or {
		assert false, 'stbi failed on PNG with tEXt chunk: ${err}'
		return
	}
	defer {
		stbi_img.free()
	}
	assert stbi_img.width == w && stbi_img.height == h
	// Reject invalid signature / empty keyword.
	if _ := embed_png_text_chunk([u8(1), 2, 3, 4], 'parameters', 'x') {
		assert false, 'expected error on invalid PNG bytes'
	}
	if _ := embed_png_text_chunk(base_png, '', 'x') {
		assert false, 'expected error on empty keyword'
	}
}
