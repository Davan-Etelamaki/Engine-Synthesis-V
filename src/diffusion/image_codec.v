module diffusion

import compress.zlib
import dl
import encoding.base64
import encoding.binary
import hash.crc32
import math
import stbi

const png_signature = [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
const max_codec_dim = 16384
const max_codec_pixels = i64(64) * 1024 * 1024
const max_png_raw_bytes = max_codec_pixels * 4 + max_codec_dim
const max_b64_image_bytes = 64 * 1024 * 1024

struct BoundedInflateSink {
mut:
	buf      []u8
	limit    i64
	overflow bool
}

fn bounded_inflate_cb(chunk []u8, userdata voidptr) int {
	mut sink := unsafe { &BoundedInflateSink(userdata) }
	if sink.overflow || i64(sink.buf.len) + i64(chunk.len) > sink.limit {
		sink.overflow = true
		return 0
	}
	sink.buf << chunk
	return chunk.len
}

pub struct DecodedPixels {
pub:
	pixels   []u8
	width    int
	height   int
	channels int
	mime     string
}

pub fn mime_type_for_format(format OutputFormat) string {
	return match format {
		.png { 'image/png' }
		.webp { 'image/webp' }
		.jpeg { 'image/jpeg' }
	}
}

pub fn encode_data_uri(data []u8, mime_type string) string {
	mt := if mime_type.trim_space().len > 0 { mime_type.trim_space() } else { 'image/png' }
	return 'data:${mt};base64,${base64.encode(data)}'
}

pub fn decode_base64_image(input string) !(string, []u8) {
	mut mime := 'application/octet-stream'
	mut payload := input.trim_space()
	if payload.len == 0 {
		return error('empty base64 image input')
	}
	if payload.starts_with('data:') {
		comma := payload.index(',') or {
			return error('malformed data URI: missing comma separator')
		}
		header := payload[5..comma]
		if !header.to_lower().contains(';base64') {
			return error('unsupported data URI encoding (expected ;base64): ${header}')
		}
		semi := header.index(';') or { header.len }
		if semi > 0 {
			mime = header[..semi].trim_space().to_lower()
		}
		payload = payload[comma + 1..]
	}
	mut b64_chars := 0
	mut pad_chars := 0
	for i := 0; i < payload.len; i++ {
		c := payload[i]
		if c == `\n` || c == `\r` || c == ` ` || c == `\t` {
			continue
		}
		if c == `=` {
			pad_chars++
		}
		b64_chars++
	}
	if b64_chars == 0 {
		return error('empty base64 image payload')
	}
	est_decoded := (i64(b64_chars) / 4) * 3 - i64(if pad_chars > 2 { 2 } else { pad_chars })
	if est_decoded > i64(max_b64_image_bytes) {
		return error('base64 image payload exceeds ${max_b64_image_bytes} byte limit')
	}
	clean := payload.replace('\n', '').replace('\r', '').replace(' ', '').replace('\t', '')
	raw := base64.decode_strict(clean) or {
		return error('invalid base64 image data: ${err}')
	}
	if raw.len == 0 {
		return error('decoded base64 image is empty')
	}
	if raw.len > max_b64_image_bytes {
		return error('decoded base64 image exceeds ${max_b64_image_bytes} byte limit')
	}
	return mime, raw
}

fn validate_pixel_buffer(pixels []u8, width int, height int, channels int) ! {
	if width <= 0 || height <= 0 || width > max_codec_dim || height > max_codec_dim {
		return error('image dimensions ${width}x${height} out of bounds [1, ${max_codec_dim}]')
	}
	if i64(width) * i64(height) > max_codec_pixels {
		return error('image pixel count exceeds limit')
	}
	if channels != 3 && channels != 4 {
		return error('unsupported channel count ${channels} (expected 3 RGB or 4 RGBA)')
	}
	expected := i64(width) * i64(height) * i64(channels)
	if i64(pixels.len) != expected {
		return error('pixel buffer length mismatch: got ${pixels.len}, expected ${expected}')
	}
}

fn is_png_magic(raw []u8) bool {
	if raw.len < 8 {
		return false
	}
	for i := 0; i < 8; i++ {
		if raw[i] != png_signature[i] {
			return false
		}
	}
	return true
}

fn is_webp_magic(raw []u8) bool {
	return raw.len >= 12 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F`
		&& raw[8] == `W` && raw[9] == `E` && raw[10] == `B` && raw[11] == `P`
}

// ============================================================================
// Pure-V PNG Encoder & Decoder (RGB color type 2 / RGBA color type 6, 8-bit)
// ============================================================================

fn append_png_chunk(mut out []u8, chunk_type string, data []u8) {
	mut len_buf := [4]u8{}
	binary.big_endian_put_u32(mut len_buf[..], u32(data.len))
	out << len_buf[..]
	type_bytes := chunk_type.bytes()
	mut crc_input := []u8{len: 4 + data.len}
	for i := 0; i < 4; i++ {
		crc_input[i] = type_bytes[i]
		out << type_bytes[i]
	}
	if data.len > 0 {
		for i := 0; i < data.len; i++ {
			crc_input[4 + i] = data[i]
		}
		out << data
	}
	crc := crc32.sum(crc_input)
	mut crc_buf := [4]u8{}
	binary.big_endian_put_u32(mut crc_buf[..], crc)
	out << crc_buf[..]
}

pub fn encode_png(pixels []u8, width int, height int, channels int) ![]u8 {
	validate_pixel_buffer(pixels, width, height, channels)!
	row_bytes := width * channels
	mut scanlines := []u8{len: height * (row_bytes + 1)}
	for y := 0; y < height; y++ {
		dst_row := y * (row_bytes + 1)
		src_row := y * row_bytes
		// Sub filter for row bytes improves deflate compression while remaining simple & exact.
		if y == 0 {
			scanlines[dst_row] = 0
			for x := 0; x < row_bytes; x++ {
				scanlines[dst_row + 1 + x] = pixels[src_row + x]
			}
		} else {
			scanlines[dst_row] = 1
			for x := 0; x < row_bytes; x++ {
				left := if x >= channels { pixels[src_row + x - channels] } else { u8(0) }
				scanlines[dst_row + 1 + x] = pixels[src_row + x] - left
			}
		}
	}
	compressed := zlib.compress(scanlines) or {
		return error('PNG zlib compression failed: ${err}')
	}

	mut out := []u8{cap: 64 + compressed.len}
	for b in png_signature {
		out << b
	}
	mut ihdr := []u8{len: 13}
	binary.big_endian_put_u32(mut ihdr[0..4], u32(width))
	binary.big_endian_put_u32(mut ihdr[4..8], u32(height))
	ihdr[8] = 8 // bit depth
	ihdr[9] = if channels == 4 { u8(6) } else { u8(2) } // RGBA or RGB
	ihdr[10] = 0 // compression: deflate
	ihdr[11] = 0 // filter: adaptive
	ihdr[12] = 0 // interlace: none
	append_png_chunk(mut out, 'IHDR', ihdr)
	append_png_chunk(mut out, 'IDAT', compressed)
	append_png_chunk(mut out, 'IEND', []u8{})
	return out
}

// embed_png_text_chunk inserts a CRC32-valid uncompressed PNG tEXt chunk
// immediately before IEND (validating signature, keyword, and chunk bounds).
pub fn embed_png_text_chunk(png_bytes []u8, keyword string, text string) ![]u8 {
	if !is_png_magic(png_bytes) {
		return error('embed_png_text_chunk: invalid PNG signature')
	}
	kw := keyword.trim_space()
	if kw.len == 0 || kw.len > 79 {
		return error('embed_png_text_chunk: keyword length ${kw.len} out of bounds [1, 79]')
	}
	for b in kw.bytes() {
		if b == 0 || b < 0x20 || b == 0x7f {
			return error('embed_png_text_chunk: keyword contains invalid byte')
		}
	}
	if text.len == 0 {
		return png_bytes.clone()
	}
	mut pos := 8
	mut iend_pos := -1
	for pos < png_bytes.len {
		if pos + 12 > png_bytes.len {
			return error('embed_png_text_chunk: truncated PNG chunk at offset ${pos}')
		}
		chunk_len := int(binary.big_endian_u32(png_bytes[pos..pos + 4]))
		if chunk_len < 0 || pos + 12 + chunk_len > png_bytes.len {
			return error('embed_png_text_chunk: chunk payload out of bounds at offset ${pos}')
		}
		ctype := png_bytes[pos + 4..pos + 8].bytestr()
		if ctype == 'IEND' {
			iend_pos = pos
			break
		}
		pos += 12 + chunk_len
	}
	if iend_pos < 0 {
		return error('embed_png_text_chunk: missing IEND chunk')
	}
	mut payload := []u8{cap: kw.len + 1 + text.len}
	payload << kw.bytes()
	payload << u8(0)
	payload << text.bytes()
	mut out := []u8{cap: png_bytes.len + 12 + payload.len}
	out << png_bytes[..iend_pos]
	append_png_chunk(mut out, 'tEXt', payload)
	out << png_bytes[iend_pos..]
	return out
}

fn paeth_predictor(a int, b int, c int) u8 {
	p := a + b - c
	pa := if p >= a { p - a } else { a - p }
	pb := if p >= b { p - b } else { b - p }
	pc := if p >= c { p - c } else { c - p }
	if pa <= pb && pa <= pc {
		return u8(a)
	}
	if pb <= pc {
		return u8(b)
	}
	return u8(c)
}

pub fn decode_png(raw []u8) !DecodedPixels {
	if !is_png_magic(raw) {
		return error('invalid PNG signature')
	}
	mut pos := 8
	mut width := 0
	mut height := 0
	mut bit_depth := u8(0)
	mut color_type := u8(0)
	mut seen_ihdr := false
	mut seen_iend := false
	mut idat := []u8{}

	for pos < raw.len {
		if pos + 12 > raw.len {
			return error('truncated PNG chunk header at offset ${pos}')
		}
		chunk_len := int(binary.big_endian_u32(raw[pos..pos + 4]))
		if chunk_len < 0 || pos + 12 + chunk_len > raw.len {
			return error('truncated PNG chunk payload at offset ${pos}')
		}
		type_start := pos + 4
		data_start := pos + 8
		crc_start := data_start + chunk_len
		expected_crc := binary.big_endian_u32(raw[crc_start..crc_start + 4])
		actual_crc := crc32.sum(raw[type_start..crc_start])
		if actual_crc != expected_crc {
			ctype := raw[type_start..data_start].bytestr()
			return error('PNG CRC32 mismatch in chunk ${ctype}')
		}
		ctype := raw[type_start..data_start].bytestr()
		if ctype == 'IHDR' {
			if seen_ihdr || chunk_len != 13 {
				return error('invalid PNG IHDR chunk')
			}
			width = int(binary.big_endian_u32(raw[data_start..data_start + 4]))
			height = int(binary.big_endian_u32(raw[data_start + 4..data_start + 8]))
			bit_depth = raw[data_start + 8]
			color_type = raw[data_start + 9]
			comp_method := raw[data_start + 10]
			filter_method := raw[data_start + 11]
			interlace := raw[data_start + 12]
			if width <= 0 || height <= 0 || width > max_codec_dim || height > max_codec_dim {
				return error('PNG dimensions ${width}x${height} out of bounds')
			}
			if i64(width) * i64(height) > max_codec_pixels {
				return error('PNG pixel count exceeds limit')
			}
			if bit_depth != 8 {
				return error('unsupported PNG bit depth ${bit_depth} (only 8-bit supported)')
			}
			if comp_method != 0 || filter_method != 0 || interlace != 0 {
				return error('unsupported PNG compression/filter/interlace mode')
			}
			seen_ihdr = true
		} else if ctype == 'IDAT' {
			if !seen_ihdr {
				return error('PNG IDAT appeared before IHDR')
			}
			idat << raw[data_start..crc_start]
		} else if ctype == 'IEND' {
			seen_iend = true
			pos = crc_start + 4
			break
		}
		pos = crc_start + 4
	}
	if !seen_ihdr || !seen_iend || idat.len == 0 {
		return error('incomplete PNG stream (missing IHDR, IDAT, or IEND)')
	}

	src_bpp := match color_type {
		0 { 1 } // grayscale
		2 { 3 } // RGB
		4 { 2 } // grayscale + alpha
		6 { 4 } // RGBA
		else { return error('unsupported PNG color type ${color_type}') }
	}
	row_bytes := width * src_bpp
	expected_raw := i64(height) * i64(row_bytes + 1)
	if expected_raw <= 0 || expected_raw > max_png_raw_bytes {
		return error('PNG raw buffer size ${expected_raw} exceeds limit ${max_png_raw_bytes}')
	}
	mut sink := BoundedInflateSink{
		buf:   []u8{cap: if expected_raw < i64(16 * 1024 * 1024) { int(expected_raw) } else { 16 * 1024 * 1024 }}
		limit: expected_raw
	}
	zlib.decompress_with_callback(idat, bounded_inflate_cb, voidptr(&sink)) or {
		return error('PNG zlib decompression failed: ${err}')
	}
	if sink.overflow {
		return error('PNG zlib decompression exceeded expected size ${expected_raw} bytes')
	}
	decompressed := sink.buf
	if i64(decompressed.len) != expected_raw {
		return error('PNG decompressed length mismatch: got ${decompressed.len}, expected ${expected_raw}')
	}

	mut recon := []u8{len: height * row_bytes}
	for y := 0; y < height; y++ {
		src_off := y * (row_bytes + 1)
		filter := decompressed[src_off]
		dst_off := y * row_bytes
		prev_off := (y - 1) * row_bytes
		for x := 0; x < row_bytes; x++ {
			raw_b := int(decompressed[src_off + 1 + x])
			a := if x >= src_bpp { int(recon[dst_off + x - src_bpp]) } else { 0 }
			b := if y > 0 { int(recon[prev_off + x]) } else { 0 }
			c := if y > 0 && x >= src_bpp { int(recon[prev_off + x - src_bpp]) } else { 0 }
			recon[dst_off + x] = match filter {
				0 { u8(raw_b) }
				1 { u8((raw_b + a) & 0xFF) }
				2 { u8((raw_b + b) & 0xFF) }
				3 { u8((raw_b + ((a + b) >> 1)) & 0xFF) }
				4 { u8((raw_b + int(paeth_predictor(a, b, c))) & 0xFF) }
				else { return error('invalid PNG row filter ${filter} at row ${y}') }
			}
		}
	}

	out_channels := if color_type == 4 || color_type == 6 { 4 } else { 3 }
	if src_bpp == out_channels {
		return DecodedPixels{
			pixels:   recon
			width:    width
			height:   height
			channels: out_channels
			mime:     'image/png'
		}
	}
	// Expand grayscale (1 ch -> RGB) or gray+alpha (2 ch -> RGBA).
	mut out_px := []u8{len: width * height * out_channels}
	n_px := width * height
	for i := 0; i < n_px; i++ {
		if color_type == 0 {
			g := recon[i]
			out_px[i * 3] = g
			out_px[i * 3 + 1] = g
			out_px[i * 3 + 2] = g
		} else {
			g := recon[i * 2]
			al := recon[i * 2 + 1]
			out_px[i * 4] = g
			out_px[i * 4 + 1] = g
			out_px[i * 4 + 2] = g
			out_px[i * 4 + 3] = al
		}
	}
	return DecodedPixels{
		pixels:   out_px
		width:    width
		height:   height
		channels: out_channels
		mime:     'image/png'
	}
}

// ============================================================================
// Pure-V Baseline JPEG Encoder (YCbCr 4:4:4, Annex K Quant + Huffman, JFIF)
// ============================================================================

const jpeg_zigzag = [
	0, 1, 5, 6, 14, 15, 27, 28,
	2, 4, 7, 13, 16, 26, 29, 42,
	3, 8, 12, 17, 25, 30, 41, 43,
	9, 11, 18, 24, 31, 40, 44, 53,
	10, 19, 23, 32, 39, 45, 52, 54,
	20, 22, 33, 38, 46, 51, 55, 60,
	21, 34, 37, 47, 50, 56, 59, 61,
	35, 36, 48, 49, 57, 58, 62, 63,
]

const jpeg_std_lum_quant = [
	16, 11, 10, 16, 24, 40, 51, 61,
	12, 12, 14, 19, 26, 58, 60, 55,
	14, 13, 16, 24, 40, 57, 69, 56,
	14, 17, 22, 29, 51, 87, 80, 62,
	18, 22, 37, 56, 68, 109, 103, 77,
	24, 35, 55, 64, 81, 104, 113, 92,
	49, 64, 78, 87, 103, 121, 120, 101,
	72, 92, 95, 98, 112, 100, 103, 99,
]

const jpeg_std_chr_quant = [
	17, 18, 24, 47, 99, 99, 99, 99,
	18, 21, 26, 66, 99, 99, 99, 99,
	24, 26, 56, 99, 99, 99, 99, 99,
	47, 66, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
]

const jpeg_dc_lum_bits = [u8(0), 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
const jpeg_dc_lum_vals = [u8(0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
const jpeg_dc_chr_bits = [u8(0), 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
const jpeg_dc_chr_vals = [u8(0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

const jpeg_ac_lum_bits = [u8(0), 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d]
const jpeg_ac_lum_vals = [
	u8(0x01), 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
	0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
	0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
	0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
	0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
	0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
	0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
	0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
	0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
	0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
	0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
	0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
	0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
	0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
	0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
	0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
	0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
	0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
	0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
	0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
]

const jpeg_ac_chr_bits = [u8(0), 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77]
const jpeg_ac_chr_vals = [
	u8(0x00), 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
	0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
	0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
	0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
	0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
	0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
	0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
	0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
	0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
	0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
	0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
	0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
	0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
	0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
	0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
	0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
	0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
	0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
	0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
	0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
]

struct JpegHuffCode {
	code u16
	bits u8
}

fn build_jpeg_huff_table(counts []u8, vals []u8) [256]JpegHuffCode {
	mut table := [256]JpegHuffCode{}
	mut code := u32(0)
	mut idx := 0
	for len := 1; len <= 16; len++ {
		n := int(counts[len - 1])
		for i := 0; i < n && idx < vals.len; i++ {
			sym := int(vals[idx])
			table[sym] = JpegHuffCode{
				code: u16(code)
				bits: u8(len)
			}
			code++
			idx++
		}
		code <<= 1
	}
	return table
}

struct JpegBitWriter {
mut:
	out     []u8
	acc     u32
	nbits   int
}

fn (mut bw JpegBitWriter) write_bits(code u32, bits int) {
	bw.acc = (bw.acc << u32(bits)) | (code & ((u32(1) << u32(bits)) - 1))
	bw.nbits += bits
	for bw.nbits >= 8 {
		bw.nbits -= 8
		b := u8((bw.acc >> u32(bw.nbits)) & 0xFF)
		bw.out << b
		if b == 0xFF {
			bw.out << u8(0x00)
		}
	}
}

fn (mut bw JpegBitWriter) flush() {
	if bw.nbits > 0 {
		pad := 8 - bw.nbits
		bw.write_bits((u32(1) << u32(pad)) - 1, pad)
	}
}

fn jpeg_magnitude(val int) (int, u32) {
	if val == 0 {
		return 0, 0
	}
	mut v := val
	mut mag := val
	if v < 0 {
		mag = -v
		v = v - 1
	}
	mut cat := 0
	mut tmp := mag
	for tmp > 0 {
		cat++
		tmp >>= 1
	}
	mask := (u32(1) << u32(cat)) - 1
	return cat, u32(v) & mask
}

fn build_dct_cos() [64]f64 {
	mut c := [64]f64{}
	for u := 0; u < 8; u++ {
		for x := 0; x < 8; x++ {
			c[u * 8 + x] = math.cos(f64(2 * x + 1) * f64(u) * math.pi / 16.0)
		}
	}
	return c
}

fn fdct_8x8_quant(block [64]f64, cos_tbl [64]f64, quant [64]int) [64]int {
	mut tmp := [64]f64{}
	inv_sqrt2 := 1.0 / math.sqrt(2.0)
	// Row 1D DCT
	for y := 0; y < 8; y++ {
		for u := 0; u < 8; u++ {
			cu := if u == 0 { inv_sqrt2 } else { 1.0 }
			mut sum := 0.0
			for x := 0; x < 8; x++ {
				sum += block[y * 8 + x] * cos_tbl[u * 8 + x]
			}
			tmp[y * 8 + u] = 0.5 * cu * sum
		}
	}
	// Column 1D DCT + quantize into zigzag order
	mut out := [64]int{}
	for v := 0; v < 8; v++ {
		cv := if v == 0 { inv_sqrt2 } else { 1.0 }
		for u := 0; u < 8; u++ {
			mut sum := 0.0
			for y := 0; y < 8; y++ {
				sum += tmp[y * 8 + u] * cos_tbl[v * 8 + y]
			}
			coeff := 0.5 * cv * sum
			zz := jpeg_zigzag[v * 8 + u]
			out[zz] = int(math.round(coeff / f64(quant[zz])))
		}
	}
	return out
}

fn build_quant_natural_to_zz(base []int, quality int) [64]int {
	q := if quality < 1 {
		1
	} else if quality > 100 {
		100
	} else {
		quality
	}
	scale := if q < 50 { 5000 / q } else { 200 - q * 2 }
	mut out := [64]int{}
	for r := 0; r < 8; r++ {
		for c := 0; c < 8; c++ {
			idx := r * 8 + c
			mut v := (base[idx] * scale + 50) / 100
			if v < 1 {
				v = 1
			} else if v > 255 {
				v = 255
			}
			out[jpeg_zigzag[idx]] = v
		}
	}
	return out
}

fn write_jpeg_dht(mut out []u8, tc_th u8, bits []u8, vals []u8) {
	length := 2 + 1 + 16 + vals.len
	out << u8(0xFF)
	out << u8(0xC4)
	out << u8((length >> 8) & 0xFF)
	out << u8(length & 0xFF)
	out << tc_th
	out << bits
	out << vals
}

fn encode_jpeg_du(mut bw JpegBitWriter, coeffs [64]int, prev_dc int, dc_tbl [256]JpegHuffCode, ac_tbl [256]JpegHuffCode) int {
	dc := coeffs[0]
	diff := dc - prev_dc
	cat, bits := jpeg_magnitude(diff)
	dc_code := dc_tbl[cat]
	bw.write_bits(u32(dc_code.code), int(dc_code.bits))
	if cat > 0 {
		bw.write_bits(bits, cat)
	}
	mut zero_run := 0
	for k := 1; k < 64; k++ {
		ac := coeffs[k]
		if ac == 0 {
			zero_run++
			continue
		}
		for zero_run >= 16 {
			zrl := ac_tbl[0xF0]
			bw.write_bits(u32(zrl.code), int(zrl.bits))
			zero_run -= 16
		}
		ac_cat, ac_bits := jpeg_magnitude(ac)
		sym := int((u32(zero_run) << 4) | u32(ac_cat))
		ac_code := ac_tbl[sym]
		bw.write_bits(u32(ac_code.code), int(ac_code.bits))
		bw.write_bits(ac_bits, ac_cat)
		zero_run = 0
	}
	if zero_run > 0 {
		eob := ac_tbl[0x00]
		bw.write_bits(u32(eob.code), int(eob.bits))
	}
	return dc
}

pub fn encode_jpeg(pixels []u8, width int, height int, channels int, quality int) ![]u8 {
	validate_pixel_buffer(pixels, width, height, channels)!
	if width > 65535 || height > 65535 {
		return error('JPEG dimensions exceed 65535')
	}
	q_lum := build_quant_natural_to_zz(jpeg_std_lum_quant, quality)
	q_chr := build_quant_natural_to_zz(jpeg_std_chr_quant, quality)
	dc_lum := build_jpeg_huff_table(jpeg_dc_lum_bits, jpeg_dc_lum_vals)
	dc_chr := build_jpeg_huff_table(jpeg_dc_chr_bits, jpeg_dc_chr_vals)
	ac_lum := build_jpeg_huff_table(jpeg_ac_lum_bits, jpeg_ac_lum_vals)
	ac_chr := build_jpeg_huff_table(jpeg_ac_chr_bits, jpeg_ac_chr_vals)
	cos_tbl := build_dct_cos()

	mut bw := JpegBitWriter{
		out: []u8{cap: 1024 + width * height}
	}
	// SOI
	bw.out << [u8(0xFF), 0xD8]
	// JFIF APP0
	bw.out << [u8(0xFF), 0xE0, 0x00, 0x10, `J`, `F`, `I`, `F`, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
		0x00, 0x01, 0x00, 0x00]
	// DQT (0=luminance, 1=chrominance)
	bw.out << [u8(0xFF), 0xDB, 0x00, 0x43, 0x00]
	for i := 0; i < 64; i++ {
		bw.out << u8(q_lum[i])
	}
	bw.out << [u8(0xFF), 0xDB, 0x00, 0x43, 0x01]
	for i := 0; i < 64; i++ {
		bw.out << u8(q_chr[i])
	}
	// SOF0 (baseline DCT, 8-bit, 3 components, 4:4:4 sampling)
	bw.out << [u8(0xFF), 0xC0, 0x00, 0x11, 0x08]
	bw.out << u8((height >> 8) & 0xFF)
	bw.out << u8(height & 0xFF)
	bw.out << u8((width >> 8) & 0xFF)
	bw.out << u8(width & 0xFF)
	bw.out << [u8(0x03), 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01]
	// DHT
	write_jpeg_dht(mut bw.out, 0x00, jpeg_dc_lum_bits, jpeg_dc_lum_vals)
	write_jpeg_dht(mut bw.out, 0x10, jpeg_ac_lum_bits, jpeg_ac_lum_vals)
	write_jpeg_dht(mut bw.out, 0x01, jpeg_dc_chr_bits, jpeg_dc_chr_vals)
	write_jpeg_dht(mut bw.out, 0x11, jpeg_ac_chr_bits, jpeg_ac_chr_vals)
	// SOS
	bw.out << [u8(0xFF), 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F,
		0x00]

	mut prev_y := 0
	mut prev_cb := 0
	mut prev_cr := 0
	mut y_blk := [64]f64{}
	mut cb_blk := [64]f64{}
	mut cr_blk := [64]f64{}

	for by := 0; by < height; by += 8 {
		for bx := 0; bx < width; bx += 8 {
			for dy := 0; dy < 8; dy++ {
				py := if by + dy < height { by + dy } else { height - 1 }
				for dx := 0; dx < 8; dx++ {
					px := if bx + dx < width { bx + dx } else { width - 1 }
					off := (py * width + px) * channels
					mut r := f64(pixels[off])
					mut g := f64(pixels[off + 1])
					mut b := f64(pixels[off + 2])
					if channels == 4 {
						a := f64(pixels[off + 3]) / 255.0
						r = r * a + 255.0 * (1.0 - a)
						g = g * a + 255.0 * (1.0 - a)
						b = b * a + 255.0 * (1.0 - a)
					}
					idx := dy * 8 + dx
					y_blk[idx] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
					cb_blk[idx] = -0.168736 * r - 0.331264 * g + 0.5 * b
					cr_blk[idx] = 0.5 * r - 0.418688 * g - 0.081312 * b
				}
			}
			yq := fdct_8x8_quant(y_blk, cos_tbl, q_lum)
			cbq := fdct_8x8_quant(cb_blk, cos_tbl, q_chr)
			crq := fdct_8x8_quant(cr_blk, cos_tbl, q_chr)
			prev_y = encode_jpeg_du(mut bw, yq, prev_y, dc_lum, ac_lum)
			prev_cb = encode_jpeg_du(mut bw, cbq, prev_cb, dc_chr, ac_chr)
			prev_cr = encode_jpeg_du(mut bw, crq, prev_cr, dc_chr, ac_chr)
		}
	}
	bw.flush()
	// EOI
	bw.out << [u8(0xFF), 0xD9]
	return bw.out
}

// ============================================================================
// Dynamic libwebp Runtime Codec (Zero Link Flags, Explicit Error if Absent)
// ============================================================================

type FnWebPEncodeLossless = fn (data &u8, width int, height int, stride int, output &&u8) u64
type FnWebPEncodeLossy = fn (data &u8, width int, height int, stride int, quality_factor f32, output &&u8) u64
type FnWebPDecode = fn (data &u8, data_size u64, width &int, height &int) &u8
type FnWebPGetInfo = fn (data &u8, data_size u64, width &int, height &int) int
type FnWebPFree = fn (ptr voidptr)

fn open_libwebp() voidptr {
	for lib in ['libwebp.so.7', 'libwebp.so'] {
		h := dl.open(lib, dl.rtld_lazy)
		if h != unsafe { nil } {
			return h
		}
	}
	return unsafe { nil }
}

pub fn encode_webp(pixels []u8, width int, height int, channels int, quality int) ![]u8 {
	validate_pixel_buffer(pixels, width, height, channels)!
	handle := open_libwebp()
	if handle == unsafe { nil } {
		return error('WebP encoding unavailable: libwebp.so.7 not found on runtime path')
	}
	defer {
		dl.close(handle)
	}
	free_sym := dl.sym(handle, 'WebPFree')
	if free_sym == unsafe { nil } {
		return error('WebPFree missing from libwebp')
	}
	free_fn := unsafe { FnWebPFree(free_sym) }
	mut out_ptr := unsafe { &u8(nil) }
	mut out_len := u64(0)
	if quality >= 100 {
		sym_name := if channels == 4 { 'WebPEncodeLosslessRGBA' } else { 'WebPEncodeLosslessRGB' }
		enc_sym := dl.sym(handle, sym_name)
		if enc_sym == unsafe { nil } {
			return error('${sym_name} missing from libwebp')
		}
		enc_fn := unsafe { FnWebPEncodeLossless(enc_sym) }
		out_len = enc_fn(&u8(pixels.data), width, height, width * channels, &out_ptr)
	} else {
		sym_name := if channels == 4 { 'WebPEncodeRGBA' } else { 'WebPEncodeRGB' }
		enc_sym := dl.sym(handle, sym_name)
		if enc_sym == unsafe { nil } {
			return error('${sym_name} missing from libwebp')
		}
		enc_fn := unsafe { FnWebPEncodeLossy(enc_sym) }
		qf := f32(if quality < 1 { 1 } else { quality })
		out_len = enc_fn(&u8(pixels.data), width, height, width * channels, qf, &out_ptr)
	}
	if out_len == 0 || out_ptr == unsafe { nil } {
		return error('libwebp encode failed')
	}
	defer {
		free_fn(voidptr(out_ptr))
	}
	mut bytes := []u8{len: int(out_len)}
	unsafe {
		vmemcpy(bytes.data, out_ptr, int(out_len))
	}
	return bytes
}

pub fn decode_webp(raw []u8) !DecodedPixels {
	if !is_webp_magic(raw) {
		return error('invalid WebP header')
	}
	handle := open_libwebp()
	if handle == unsafe { nil } {
		return error('WebP decoding unavailable: libwebp.so.7 not found on runtime path')
	}
	defer {
		dl.close(handle)
	}
	info_sym := dl.sym(handle, 'WebPGetInfo')
	dec_sym := dl.sym(handle, 'WebPDecodeRGBA')
	free_sym := dl.sym(handle, 'WebPFree')
	if info_sym == unsafe { nil } || dec_sym == unsafe { nil } || free_sym == unsafe { nil } {
		return error('required libwebp decode symbols missing')
	}
	info_fn := unsafe { FnWebPGetInfo(info_sym) }
	dec_fn := unsafe { FnWebPDecode(dec_sym) }
	free_fn := unsafe { FnWebPFree(free_sym) }
	mut w := 0
	mut h := 0
	if info_fn(&u8(raw.data), u64(raw.len), &w, &h) == 0 {
		return error('invalid WebP bitstream')
	}
	if w <= 0 || h <= 0 || w > max_codec_dim || h > max_codec_dim || i64(w) * i64(h) > max_codec_pixels {
		return error('WebP dimensions ${w}x${h} out of bounds')
	}
	mut dw := 0
	mut dh := 0
	ptr := dec_fn(&u8(raw.data), u64(raw.len), &dw, &dh)
	if ptr == unsafe { nil } || dw <= 0 || dh <= 0 {
		return error('libwebp RGBA decode failed')
	}
	defer {
		free_fn(voidptr(ptr))
	}
	n_bytes := dw * dh * 4
	mut out := []u8{len: n_bytes}
	unsafe {
		vmemcpy(out.data, ptr, n_bytes)
	}
	return DecodedPixels{
		pixels:   out
		width:    dw
		height:   dh
		channels: 4
		mime:     'image/webp'
	}
}

// ============================================================================
// Unified Stateless Encode / Decode Entrypoints (Zero Disk I/O)
// ============================================================================

pub fn encode_image(pixels []u8, width int, height int, channels int, format OutputFormat, quality int, seed i64) !EncodedImage {
	data := match format {
		.png { encode_png(pixels, width, height, channels)! }
		.jpeg { encode_jpeg(pixels, width, height, channels, quality)! }
		.webp { encode_webp(pixels, width, height, channels, quality)! }
	}
	out_channels := if format == .jpeg { 3 } else { channels }
	return EncodedImage{
		data:      data
		format:    format
		width:     width
		height:    height
		channels:  out_channels
		seed:      seed
		mime_type: mime_type_for_format(format)
	}
}

pub fn decode_image(raw []u8) !DecodedPixels {
	if raw.len < 4 {
		return error('image payload too short (${raw.len} bytes)')
	}
	if is_png_magic(raw) {
		return decode_png(raw)
	}
	if is_webp_magic(raw) {
		return decode_webp(raw)
	}
	info := stbi.info_from_memory(raw.data, raw.len) or {
		return error('unrecognized or corrupt image payload: ${err}')
	}
	if info.width <= 0 || info.height <= 0 || info.width > max_codec_dim
		|| info.height > max_codec_dim || i64(info.width) * i64(info.height) > max_codec_pixels {
		return error('image dimensions ${info.width}x${info.height} out of bounds')
	}
	desired := if info.nr_channels == 4 { 4 } else { 3 }
	img := stbi.load_from_memory(raw.data, raw.len, stbi.LoadParams{
		desired_channels: desired
	}) or { return error('in-memory image decode failed: ${err}') }
	defer {
		img.free()
	}
	if img.data == unsafe { nil } || img.width <= 0 || img.height <= 0 {
		return error('image decoder returned empty buffer')
	}
	n_bytes := img.width * img.height * desired
	mut pixels := []u8{len: n_bytes}
	unsafe {
		vmemcpy(pixels.data, img.data, n_bytes)
	}
	mime := if raw.len >= 3 && raw[0] == 0xFF && raw[1] == 0xD8 && raw[2] == 0xFF {
		'image/jpeg'
	} else if raw[0] == `B` && raw[1] == `M` {
		'image/bmp'
	} else {
		'application/octet-stream'
	}
	return DecodedPixels{
		pixels:   pixels
		width:    img.width
		height:   img.height
		channels: desired
		mime:     mime
	}
}
