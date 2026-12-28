module diffusion

import compress.zlib
import dl
import encoding.base64
import encoding.binary
import hash.crc32
import stbi
import time

const png_signature = [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
const max_codec_dim = 16384
const max_codec_pixels = i64(64) * 1024 * 1024
const max_png_raw_bytes = max_codec_pixels * 4 + max_codec_dim
const max_b64_image_bytes = 64 * 1024 * 1024

const max_png_inflate_ratio = i64(100)
const png_inflate_ratio_floor_bytes = i64(1024 * 1024)
const png_inflate_ns_per_mib = i64(500 * 1_000_000)
const max_png_inflate_budget_ns = u64(30) * u64(time.second)

struct BoundedInflateSink {
mut:
	buf              []u8
	limit            i64
	compressed_len   i64
	max_ratio        i64 = max_png_inflate_ratio
	deadline_ns      u64
	overflow         bool
	ratio_exceeded   bool
	timeout_exceeded bool
}

fn bounded_inflate_cb(chunk []u8, userdata voidptr) int {
	mut sink := unsafe { &BoundedInflateSink(userdata) }
	if sink.overflow || sink.ratio_exceeded || sink.timeout_exceeded {
		return 0
	}
	if sink.deadline_ns > 0 && time.sys_mono_now() >= sink.deadline_ns {
		sink.timeout_exceeded = true
		return 0
	}
	cur_len := i64(sink.buf.len)
	if chunk.len < 0 || sink.limit < cur_len || i64(chunk.len) > sink.limit - cur_len {
		sink.overflow = true
		return 0
	}
	new_len := cur_len + i64(chunk.len)
	// Overflow-free exact check for: new_len > sink.compressed_len * sink.max_ratio.
	if sink.compressed_len > 0 && sink.max_ratio > 0 && new_len > png_inflate_ratio_floor_bytes
		&& (new_len - 1) / sink.max_ratio >= sink.compressed_len {
		sink.ratio_exceeded = true
		return 0
	}
	sink.buf << chunk
	return chunk.len
}

fn png_append_idat_bounded(mut idat []u8, chunk []u8) ! {
	if u64(chunk.len) > u64(max_b64_image_bytes) || u64(idat.len) > u64(max_b64_image_bytes) - u64(chunk.len) {
		return error('PNG IDAT stream exceeds ${max_b64_image_bytes} byte limit')
	}
	idat << chunk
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
		rem := u64(png_bytes.len - pos)
		if rem < u64(12) {
			return error('embed_png_text_chunk: truncated PNG chunk at offset ${pos}')
		}
		chunk_u := u64(binary.big_endian_u32(png_bytes[pos..pos + 4]))
		if chunk_u > rem - u64(12) {
			return error('embed_png_text_chunk: chunk payload out of bounds at offset ${pos}')
		}
		chunk_len := int(chunk_u)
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
		rem := u64(raw.len - pos)
		if rem < u64(12) {
			return error('truncated PNG chunk header at offset ${pos}')
		}
		chunk_u := u64(binary.big_endian_u32(raw[pos..pos + 4]))
		if chunk_u > rem - u64(12) {
			return error('truncated PNG chunk payload at offset ${pos}')
		}
		chunk_len := int(chunk_u)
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
			png_append_idat_bounded(mut idat, raw[data_start..crc_start])!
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
	budget_mib := (expected_raw + 1024 * 1024 - 1) / (1024 * 1024)
	raw_budget_ns := u64(if budget_mib > 0 { budget_mib } else { i64(1) }) * u64(png_inflate_ns_per_mib)
	eff_budget_ns := if raw_budget_ns < max_png_inflate_budget_ns {
		raw_budget_ns
	} else {
		max_png_inflate_budget_ns
	}
	deadline_ns := time.sys_mono_now() + eff_budget_ns
	est_cap := if i64(idat.len) * 4 > i64(65536) { i64(idat.len) * 4 } else { i64(65536) }
	capped_est := if est_cap < i64(max_b64_image_bytes) { est_cap } else { i64(max_b64_image_bytes) }
	buf_cap := if expected_raw < capped_est { int(expected_raw) } else { int(capped_est) }
	mut sink := BoundedInflateSink{
		buf:            []u8{cap: buf_cap}
		limit:          expected_raw
		compressed_len: i64(idat.len)
		max_ratio:      max_png_inflate_ratio
		deadline_ns:    deadline_ns
	}
	zlib.decompress_with_callback(idat, bounded_inflate_cb, voidptr(&sink)) or {
		if sink.timeout_exceeded {
			return error('PNG zlib decompression exceeded per-MiB CPU time budget')
		}
		if sink.ratio_exceeded {
			return error('PNG zlib decompression exceeded ${max_png_inflate_ratio}x expansion ratio cap')
		}
		return error('PNG zlib decompression failed: ${err}')
	}
	if sink.timeout_exceeded {
		return error('PNG zlib decompression exceeded per-MiB CPU time budget')
	}
	if sink.ratio_exceeded {
		return error('PNG zlib decompression exceeded ${max_png_inflate_ratio}x expansion ratio cap')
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
	defer {
		if out_ptr != unsafe { nil } {
			free_fn(voidptr(out_ptr))
		}
	}
	if out_len == 0 || out_ptr == unsafe { nil } {
		return error('libwebp encode failed')
	}
	if out_len > u64(max_b64_image_bytes) {
		return error('libwebp output ${out_len} bytes exceeds ${max_b64_image_bytes} byte limit')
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
	if dw > max_codec_dim || dh > max_codec_dim || i64(dw) * i64(dh) > max_codec_pixels {
		return error('WebP decoded dimensions ${dw}x${dh} out of bounds')
	}
	n_bytes := int(i64(dw) * i64(dh) * 4)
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
	if img.width > max_codec_dim || img.height > max_codec_dim
		|| i64(img.width) * i64(img.height) > max_codec_pixels {
		return error('decoded image dimensions ${img.width}x${img.height} out of bounds')
	}
	n_bytes := int(i64(img.width) * i64(img.height) * i64(desired))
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
