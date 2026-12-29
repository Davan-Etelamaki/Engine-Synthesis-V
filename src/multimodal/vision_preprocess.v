module multimodal

import compress.zlib
import contracts
import cuda
import encoding.binary
import math
import stbi
import sys
import time

// ---- Header-Only Image Dimension Sniffing (PNG/JPEG/WebP/GIF/BMP) ----

pub struct ImageHeaderInfo {
pub:
	format string
	width  int
	height int
}

fn validate_sniffed_dims(fmt string, w int, h int) !ImageHeaderInfo {
	if w <= 0 || h <= 0 {
		return error('${fmt} header has invalid dimensions: ${w}x${h}')
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('${fmt} image dimensions exceed safe bounds: ${w}x${h}')
	}
	return ImageHeaderInfo{
		format: fmt
		width:  w
		height: h
	}
}

fn sniff_png_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 24 {
		return error('truncated PNG header (${raw.len} bytes)')
	}
	if raw[0] != 0x89 || raw[1] != 0x50 || raw[2] != 0x4E || raw[3] != 0x47
		|| raw[4] != 0x0D || raw[5] != 0x0A || raw[6] != 0x1A || raw[7] != 0x0A {
		return error('invalid PNG signature')
	}
	ihdr_len := binary.big_endian_u32(raw[8..12])
	if ihdr_len < 13 || raw[12] != `I` || raw[13] != `H` || raw[14] != `D` || raw[15] != `R` {
		return error('invalid or missing PNG IHDR chunk')
	}
	w := int(binary.big_endian_u32(raw[16..20]))
	h := int(binary.big_endian_u32(raw[20..24]))
	return validate_sniffed_dims('png', w, h)
}

fn is_jpeg_sof_marker(m u8) bool {
	return m in [
		u8(0xC0),
		0xC1,
		0xC2,
		0xC3,
		0xC5,
		0xC6,
		0xC7,
		0xC9,
		0xCA,
		0xCB,
		0xCD,
		0xCE,
		0xCF,
	]
}

fn sniff_jpeg_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
		return error('invalid JPEG SOI header')
	}
	mut pos := 2
	for pos + 1 < raw.len {
		if raw[pos] != 0xFF {
			return error('malformed JPEG marker stream at offset ${pos}')
		}
		for pos < raw.len && raw[pos] == 0xFF {
			pos++
		}
		if pos >= raw.len {
			break
		}
		marker := raw[pos]
		pos++
		if marker == 0xD9 || marker == 0xDA {
			break
		}
		if (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01 || marker == 0xD8 {
			continue
		}
		if pos + 2 > raw.len {
			return error('truncated JPEG segment length at offset ${pos}')
		}
		seg_len := (int(raw[pos]) << 8) | int(raw[pos + 1])
		if seg_len < 2 || pos + seg_len > raw.len {
			return error('invalid JPEG segment length ${seg_len} at offset ${pos}')
		}
		if is_jpeg_sof_marker(marker) {
			if seg_len < 7 || pos + 7 > raw.len {
				return error('truncated JPEG SOF segment')
			}
			h := (int(raw[pos + 3]) << 8) | int(raw[pos + 4])
			w := (int(raw[pos + 5]) << 8) | int(raw[pos + 6])
			return validate_sniffed_dims('jpeg', w, h)
		}
		pos += seg_len
	}
	return error('JPEG header missing SOF frame dimensions')
}

fn sniff_webp_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 16 || !is_webp_magic(raw) {
		return error('invalid or truncated WebP RIFF header')
	}
	c0 := raw[12]
	c1 := raw[13]
	c2 := raw[14]
	c3 := raw[15]
	// Lossy VP8 ("VP8 ")
	if c0 == `V` && c1 == `P` && c2 == `8` && c3 == ` ` {
		if raw.len < 30 {
			return error('truncated WebP VP8 header (${raw.len} bytes)')
		}
		if (raw[20] & 0x01) != 0 || raw[23] != 0x9D || raw[24] != 0x01 || raw[25] != 0x2A {
			return error('invalid WebP VP8 keyframe start code')
		}
		w := int(u16(raw[26]) | (u16(raw[27]) << 8)) & 0x3FFF
		h := int(u16(raw[28]) | (u16(raw[29]) << 8)) & 0x3FFF
		return validate_sniffed_dims('webp', w, h)
	}
	// Lossless VP8L ("VP8L")
	if c0 == `V` && c1 == `P` && c2 == `8` && c3 == `L` {
		if raw.len < 25 {
			return error('truncated WebP VP8L header (${raw.len} bytes)')
		}
		if raw[20] != 0x2F {
			return error('invalid WebP VP8L signature byte')
		}
		bits := binary.little_endian_u32(raw[21..25])
		w := int(bits & 0x3FFF) + 1
		h := int((bits >> 14) & 0x3FFF) + 1
		return validate_sniffed_dims('webp', w, h)
	}
	// Extended VP8X ("VP8X")
	if c0 == `V` && c1 == `P` && c2 == `8` && c3 == `X` {
		if raw.len < 30 {
			return error('truncated WebP VP8X header (${raw.len} bytes)')
		}
		w := int(u32(raw[24]) | (u32(raw[25]) << 8) | (u32(raw[26]) << 16)) + 1
		h := int(u32(raw[27]) | (u32(raw[28]) << 8) | (u32(raw[29]) << 16)) + 1
		return validate_sniffed_dims('webp', w, h)
	}
	return error('unsupported WebP chunk FourCC')
}

fn sniff_gif_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 10 {
		return error('truncated GIF header (${raw.len} bytes)')
	}
	if raw[0] != `G` || raw[1] != `I` || raw[2] != `F` || raw[3] != `8`
		|| (raw[4] != `7` && raw[4] != `9`) || raw[5] != `a` {
		return error('invalid GIF signature')
	}
	w := int(binary.little_endian_u16(raw[6..8]))
	h := int(binary.little_endian_u16(raw[8..10]))
	return validate_sniffed_dims('gif', w, h)
}

fn sniff_bmp_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 22 {
		return error('truncated BMP header (${raw.len} bytes)')
	}
	if raw[0] != `B` || raw[1] != `M` {
		return error('invalid BMP signature')
	}
	dib_size := binary.little_endian_u32(raw[14..18])
	if dib_size == 12 {
		w := int(binary.little_endian_u16(raw[18..20]))
		h := int(binary.little_endian_u16(raw[20..22]))
		return validate_sniffed_dims('bmp', w, h)
	}
	if dib_size >= 40 {
		if raw.len < 26 {
			return error('truncated BMP DIB header (${raw.len} bytes)')
		}
		w_i32 := i32(binary.little_endian_u32(raw[18..22]))
		h_i32 := i32(binary.little_endian_u32(raw[22..26]))
		if w_i32 <= 0 || h_i32 == 0 {
			return error('invalid BMP DIB dimensions: ${w_i32}x${h_i32}')
		}
		h_abs := if h_i32 < 0 { int(-i64(h_i32)) } else { int(h_i32) }
		return validate_sniffed_dims('bmp', int(w_i32), h_abs)
	}
	return error('unsupported BMP DIB header size: ${dib_size}')
}

// Fast, zero-decode header-only image dimension sniffer supporting PNG, JPEG, WebP, GIF, and BMP.
pub fn sniff_image_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 2 {
		return error('image header too small (${raw.len} bytes)')
	}
	if raw[0] == 0x89 && raw[1] == 0x50 {
		return sniff_png_dimensions(raw)
	}
	if raw[0] == 0xFF && raw[1] == 0xD8 {
		return sniff_jpeg_dimensions(raw)
	}
	if raw.len >= 4 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F` {
		return sniff_webp_dimensions(raw)
	}
	if raw.len >= 3 && raw[0] == `G` && raw[1] == `I` && raw[2] == `F` {
		return sniff_gif_dimensions(raw)
	}
	if raw[0] == `B` && raw[1] == `M` {
		return sniff_bmp_dimensions(raw)
	}
	return error('unrecognized image header magic bytes')
}

// Header-only image token count estimator from raw bytes (zero pixel decode, enforces vision.max_tokens).
pub fn estimate_image_tokens_from_bytes(raw []u8, vcfg VisionModelConfig) !int {
	if raw.len == 0 {
		return error('empty image buffer')
	}
	mut w := 0
	mut h := 0
	if hdr := sniff_image_dimensions(raw) {
		w = hdr.width
		h = hdr.height
	} else {
		if has_encoded_image_magic(raw) {
			return error('failed to parse image header: ${err}')
		}
		info := stbi.info_from_memory(raw.data, raw.len) or {
			return error('failed to read image header: ${err}')
		}
		validated := validate_sniffed_dims('stbi', info.width, info.height)!
		w = validated.width
		h = validated.height
	}
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	factor := ps * merge
	orient := parse_jpeg_exif_orientation(raw)
	eff_h := if orient in [5, 6, 7, 8] { w } else { h }
	eff_w := if orient in [5, 6, 7, 8] { h } else { w }
	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(eff_h, eff_w, factor, eff_min, eff_max)!
	gh := new_h / ps
	gw := new_w / ps
	return (gh / merge) * (gw / merge) + 2
}

// Header-only image token count estimator for /v1/messages/count_tokens (no GPU ViT execution).
pub fn estimate_image_tokens_from_url(url string, vcfg VisionModelConfig) !int {
	_, raw := fetch_image_bytes(url)!
	return estimate_image_tokens_from_bytes(raw, vcfg)
}

fn has_encoded_image_magic(raw []u8) bool {
	if raw.len >= 8 && raw[0] == 0x89 && raw[1] == 0x50 && raw[2] == 0x4E && raw[3] == 0x47 {
		return true // PNG
	}
	if raw.len >= 2 && raw[0] == 0xFF && raw[1] == 0xD8 {
		return true // JPEG
	}
	if raw.len >= 6 && raw[0] == `G` && raw[1] == `I` && raw[2] == `F` {
		return true // GIF
	}
	if raw.len >= 2 && raw[0] == `B` && raw[1] == `M` {
		return true // BMP
	}
	if raw.len >= 4 && raw[0] == `8` && raw[1] == `B` && raw[2] == `P` && raw[3] == `S` {
		return true // PSD
	}
	if is_webp_magic(raw) {
		return true // WebP
	}
	return false
}

const png_bomb_max_ratio = u64(100)
const png_bomb_ratio_floor_bytes = u64(1024 * 1024)
const png_bomb_ns_per_mib = i64(500 * 1_000_000)

struct PngInflateBudget {
mut:
	total            u64
	limit            u64
	compressed_len   u64
	max_ratio        u64 = png_bomb_max_ratio
	deadline_ns      i64
	exceeded         bool
	ratio_exceeded   bool
	timeout_exceeded bool
}

fn png_inflate_budget_cb(chunk []u8, userdata voidptr) int {
	mut b := unsafe { &PngInflateBudget(userdata) }
	if b.exceeded || b.ratio_exceeded || b.timeout_exceeded {
		return 0
	}
	if b.deadline_ns > 0 && time.sys_mono_now() >= b.deadline_ns {
		b.timeout_exceeded = true
		return 0
	}
	b.total += u64(chunk.len)
	if b.total > b.limit {
		b.exceeded = true
		return 0
	}
	if b.compressed_len > 0 && b.max_ratio > 0 && b.total > png_bomb_ratio_floor_bytes
		&& b.total > b.compressed_len * b.max_ratio {
		b.ratio_exceeded = true
		return 0
	}
	return chunk.len
}

// Pre-decode PNG IDAT inflated-size guard against zlib bombs.
// Rejects inflated IDAT payloads exceeding min(32 MiB, max(expected * 2, 1 MiB)).
pub fn check_png_zlib_bomb(raw []u8) ! {
	if raw.len < 8 || raw[0] != 0x89 || raw[1] != 0x50 || raw[2] != 0x4E || raw[3] != 0x47
		|| raw[4] != 0x0D || raw[5] != 0x0A || raw[6] != 0x1A || raw[7] != 0x0A {
		return
	}
	mut pos := u64(8)
	mut have_ihdr := false
	mut expected := u64(0)
	mut idat := []u8{}
	max_raw_idat := u64(64 * 1024 * 1024)
	raw_len := u64(raw.len)
	for pos + 12 <= raw_len {
		clen := u64(binary.big_endian_u32(raw[int(pos)..int(pos + 4)]))
		if clen > raw_len - pos - 12 {
			break
		}
		ctype := raw[int(pos + 4)..int(pos + 8)].bytestr()
		dstart := pos + 8
		dend := dstart + clen
		if ctype == 'IHDR' && clen >= 13 {
			w := binary.big_endian_u32(raw[int(dstart)..int(dstart + 4)])
			h := binary.big_endian_u32(raw[int(dstart + 4)..int(dstart + 8)])
			bit_depth := raw[int(dstart + 8)]
			color_type := raw[int(dstart + 9)]
			channels := match color_type {
				0, 3 { u64(1) }
				2 { u64(3) }
				4 { u64(2) }
				6 { u64(4) }
				else { u64(4) }
			}
			bd := if bit_depth > 0 { u64(bit_depth) } else { u64(8) }
			row_bytes := (u64(w) * channels * bd + 7) / 8 + 1
			expected = row_bytes * u64(h)
			have_ihdr = true
		} else if ctype == 'IDAT' {
			if u64(idat.len) + clen > max_raw_idat {
				return error('PNG IDAT stream exceeds 64 MiB raw size limit')
			}
			idat << raw[int(dstart)..int(dend)]
		} else if ctype == 'IEND' {
			break
		}
		pos = dend + 4
	}
	if !have_ihdr || idat.len == 0 {
		return
	}
	two_x := expected * 2
	floor_1m := u64(1024 * 1024)
	cap_32m := u64(32 * 1024 * 1024)
	mut limit := if two_x > floor_1m { two_x } else { floor_1m }
	if limit > cap_32m {
		limit = cap_32m
	}
	budget_mib := i64((limit + 1024 * 1024 - 1) / (1024 * 1024))
	deadline_ns := i64(time.sys_mono_now()) + (if budget_mib > 0 { budget_mib } else { i64(1) }) * png_bomb_ns_per_mib
	mut budget := PngInflateBudget{
		limit:          limit
		compressed_len: u64(idat.len)
		max_ratio:      png_bomb_max_ratio
		deadline_ns:    deadline_ns
	}
	zlib.decompress_with_callback(idat, png_inflate_budget_cb, voidptr(&budget)) or {
		if budget.timeout_exceeded {
			return error('PNG zlib bomb rejected: inflated IDAT exceeded per-MiB CPU time budget')
		}
		if budget.ratio_exceeded {
			return error('PNG zlib bomb rejected: inflated IDAT exceeded ${png_bomb_max_ratio}x expansion ratio cap')
		}
		if budget.exceeded {
			return error('PNG zlib bomb rejected: inflated IDAT size ${budget.total} exceeds limit ${limit} (expected ${expected} bytes)')
		}
		return
	}
	if budget.timeout_exceeded {
		return error('PNG zlib bomb rejected: inflated IDAT exceeded per-MiB CPU time budget')
	}
	if budget.ratio_exceeded {
		return error('PNG zlib bomb rejected: inflated IDAT exceeded ${png_bomb_max_ratio}x expansion ratio cap')
	}
	if budget.exceeded {
		return error('PNG zlib bomb rejected: inflated IDAT size ${budget.total} exceeds limit ${limit} (expected ${expected} bytes)')
	}
}

// Decode JPEG, PNG, WebP, BMP, GIF, TGA, PSD, PNM via libwebp / optional nvJPEG / stbi, with EXIF auto-rotation and raw RGB fallback.
fn decode_image_bytes_with_stream(mime string, raw []u8, fallback_w int, fallback_h int, stream cuda.Stream) !DecodedImage {
	if raw.len == 0 {
		return error('empty image buffer')
	}
	if is_webp_magic(raw) || mime == 'image/webp' {
		return decode_webp_libwebp(mime, raw)
	}
	check_png_zlib_bomb(raw)!
	orient := parse_jpeg_exif_orientation(raw)

	// Optional hardware nvJPEG fast path for JPEG inputs ONLY when a non-blocking stream is provided.
	if nv_img := decode_jpeg_nvjpeg(mime, raw, stream) {
		return apply_exif_orientation(nv_img, orient)
	}

	// Try stbi first (handles JPEG, PNG, BMP, GIF, TGA, PSD, PNM).
	if info := stbi.info_from_memory(raw.data, raw.len) {
		if info.width <= 0 || info.height <= 0 {
			return error('decoded image has invalid dimensions: ${info.width}x${info.height}')
		}
		if u64(info.width) > max_image_dim || u64(info.height) > max_image_dim
			|| u64(info.width) * u64(info.height) > max_image_pixels {
			return error('image dimensions exceed safe bounds: ${info.width}x${info.height}')
		}
		has_alpha := info.nr_channels == 2 || info.nr_channels == 4
		desired := if has_alpha { 4 } else { 3 }
		img := stbi.load_from_memory(raw.data, raw.len, stbi.LoadParams{
			desired_channels: desired
		}) or { return error('stbi image decode failed: ${err}') }
		defer {
			img.free()
		}
		if img.width <= 0 || img.height <= 0 || img.data == unsafe { nil } {
			return error('stbi returned empty pixel buffer')
		}
		mut rgb := []u8{}
		if has_alpha {
			rgb = composite_rgba_ptr(unsafe { &u8(img.data) }, img.width, img.height, .solid_white)
		} else {
			need := img.width * img.height * 3
			rgb = []u8{len: need}
			unsafe {
				sys.c_memcpy(rgb.data, img.data, u64(need))
			}
		}
		decoded := DecodedImage{
			mime:     if mime.len > 0 { mime } else { 'image/decoded' }
			width:    img.width
			height:   img.height
			channels: 3
			rgb:      rgb
		}
		return apply_exif_orientation(decoded, orient)
	} else if has_encoded_image_magic(raw) || mime in ['image/png', 'image/jpeg', 'image/jpg',
		'image/gif', 'image/bmp', 'image/webp'] {
		return error('failed to decode ${mime} image via stbi (${raw.len} bytes)')
	}

	// Raw RGB fallback: infer square dimensions if fallback_w/h not provided.
	mut w := fallback_w
	mut h := fallback_h
	if w <= 0 || h <= 0 {
		pixels := raw.len / 3
		if pixels <= 0 {
			return error('raw RGB buffer too small (${raw.len} bytes)')
		}
		side := int(math.sqrt(f64(pixels)))
		w = if side > 0 { side } else { 1 }
		h = pixels / w
		if h <= 0 {
			h = 1
		}
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('raw RGB dimensions exceed safe bounds: ${w}x${h}')
	}
	need := w * h * 3
	if raw.len < need {
		return error('truncated raw RGB buffer: got ${raw.len} bytes, need ${need} for ${w}x${h}')
	}
	mut rgb := []u8{len: need}
	for i := 0; i < need; i++ {
		rgb[i] = raw[i]
	}
	return DecodedImage{
		mime:     if mime.len > 0 { mime } else { 'image/raw-rgb' }
		width:    w
		height:   h
		channels: 3
		rgb:      rgb
	}
}

// ---- Qwen2/3-VL Exact Preprocessing & 2D Position Embeddings ----

pub fn qwen2_smart_resize(h_in int, w_in int, factor int, min_pixels int, max_pixels int) !(int, int) {
	if h_in <= 0 || w_in <= 0 || factor <= 0 {
		return error('invalid smart_resize arguments: h=${h_in} w=${w_in} factor=${factor}')
	}
	max_side_in := if h_in > w_in { h_in } else { w_in }
	min_side_in := if h_in < w_in { h_in } else { w_in }
	if f64(max_side_in) / f64(min_side_in) > 200.0 {
		return error('aspect ratio exceeds 200:1 (${h_in}x${w_in})')
	}
	// Uniform integer upscale for tiny images (< factor) preserving aspect ratio.
	mut h := h_in
	mut w := w_in
	if min_side_in < factor {
		mut scale := (factor + min_side_in - 1) / min_side_in
		if max_side_in * scale > 4096 {
			s_dim := 4096 / max_side_in
			scale = if s_dim > 1 { s_dim } else { 1 }
		}
		if max_pixels > 0 && i64(h_in) * i64(scale) * i64(w_in) * i64(scale) > i64(max_pixels) {
			s_pix := int(math.floor(math.sqrt(f64(max_pixels) / f64(i64(h_in) * i64(w_in)))))
			if s_pix < scale {
				scale = if s_pix > 1 { s_pix } else { 1 }
			}
		}
		h = h_in * scale
		w = w_in * scale
	}
	mut h_bar := int(math.round(f64(h) / f64(factor))) * factor
	mut w_bar := int(math.round(f64(w) / f64(factor))) * factor
	if h_bar < factor {
		h_bar = factor
	}
	if w_bar < factor {
		w_bar = factor
	}
	if i64(h_bar) * i64(w_bar) > i64(max_pixels) && max_pixels > 0 {
		beta := math.sqrt(f64(i64(h) * i64(w)) / f64(max_pixels))
		h_bar = int(math.floor(f64(h) / beta / f64(factor))) * factor
		w_bar = int(math.floor(f64(w) / beta / f64(factor))) * factor
		if h_bar < factor {
			h_bar = factor
		}
		if w_bar < factor {
			w_bar = factor
		}
	} else if i64(h_bar) * i64(w_bar) < i64(min_pixels) && min_pixels > 0 {
		beta := math.sqrt(f64(min_pixels) / f64(i64(h) * i64(w)))
		h_bar = int(math.ceil(f64(h) * beta / f64(factor))) * factor
		w_bar = int(math.ceil(f64(w) * beta / f64(factor))) * factor
	}
	return h_bar, w_bar
}

fn bicubic_weight(x f64) f64 {
	ax := math.abs(x)
	if ax <= 1.0 {
		return (1.5 * ax - 2.5) * ax * ax + 1.0
	}
	if ax < 2.0 {
		return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
	}
	return 0.0
}

// PIL-equivalent support-scaled Catmull-Rom/Keys bicubic (a = -0.5) RGB resize.
pub fn resize_rgb_bicubic(img DecodedImage, dst_h int, dst_w int) DecodedImage {
	if img.height == dst_h && img.width == dst_w {
		return img
	}
	src_h := img.height
	src_w := img.width
	if src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 {
		return img
	}
	scale_y := f64(src_h) / f64(dst_h)
	scale_x := f64(src_w) / f64(dst_w)
	filter_scale_y := if scale_y > 1.0 { scale_y } else { 1.0 }
	filter_scale_x := if scale_x > 1.0 { scale_x } else { 1.0 }
	support_y := 2.0 * filter_scale_y
	support_x := 2.0 * filter_scale_x
	inv_fs_y := 1.0 / filter_scale_y
	inv_fs_x := 1.0 / filter_scale_x
	mut radius_y := int(math.ceil(support_y))
	if radius_y > 24 {
		radius_y = 24
	}
	mut radius_x := int(math.ceil(support_x))
	if radius_x > 24 {
		radius_x = 24
	}

	// Pass 1 (horizontal): src_h x dst_w x 3 in f64
	mut horiz := []f64{len: src_h * dst_w * 3}
	for x := 0; x < dst_w; x++ {
		cx := (f64(x) + 0.5) * scale_x - 0.5
		xc := int(math.floor(cx))
		x_start := if xc - radius_x > 0 { xc - radius_x } else { 0 }
		x_end := if xc + radius_x < src_w - 1 { xc + radius_x } else { src_w - 1 }
		mut w_sum_x := 0.0
		mut wx_arr := []f64{len: x_end - x_start + 1}
		for sx := x_start; sx <= x_end; sx++ {
			w := bicubic_weight((f64(sx) - cx) * inv_fs_x)
			wx_arr[sx - x_start] = w
			w_sum_x += w
		}
		inv_wx := if w_sum_x != 0.0 { 1.0 / w_sum_x } else { 0.0 }
		for sy := 0; sy < src_h; sy++ {
			mut acc0 := 0.0
			mut acc1 := 0.0
			mut acc2 := 0.0
			row_base := sy * src_w
			for sx := x_start; sx <= x_end; sx++ {
				w := wx_arr[sx - x_start]
				p := (row_base + sx) * 3
				acc0 += w * f64(img.rgb[p])
				acc1 += w * f64(img.rgb[p + 1])
				acc2 += w * f64(img.rgb[p + 2])
			}
			h_off := (sy * dst_w + x) * 3
			horiz[h_off] = acc0 * inv_wx
			horiz[h_off + 1] = acc1 * inv_wx
			horiz[h_off + 2] = acc2 * inv_wx
		}
	}

	// Pass 2 (vertical): dst_h x dst_w x 3 in u8
	mut out := []u8{len: dst_h * dst_w * 3}
	for y := 0; y < dst_h; y++ {
		cy := (f64(y) + 0.5) * scale_y - 0.5
		yc := int(math.floor(cy))
		y_start := if yc - radius_y > 0 { yc - radius_y } else { 0 }
		y_end := if yc + radius_y < src_h - 1 { yc + radius_y } else { src_h - 1 }
		mut w_sum_y := 0.0
		mut wy_arr := []f64{len: y_end - y_start + 1}
		for sy := y_start; sy <= y_end; sy++ {
			w := bicubic_weight((f64(sy) - cy) * inv_fs_y)
			wy_arr[sy - y_start] = w
			w_sum_y += w
		}
		inv_wy := if w_sum_y != 0.0 { 1.0 / w_sum_y } else { 0.0 }
		for x := 0; x < dst_w; x++ {
			mut acc0 := 0.0
			mut acc1 := 0.0
			mut acc2 := 0.0
			for sy := y_start; sy <= y_end; sy++ {
				w := wy_arr[sy - y_start]
				h_off := (sy * dst_w + x) * 3
				acc0 += w * horiz[h_off]
				acc1 += w * horiz[h_off + 1]
				acc2 += w * horiz[h_off + 2]
			}
			dst_off := (y * dst_w + x) * 3
			vals := [acc0 * inv_wy, acc1 * inv_wy, acc2 * inv_wy]!
			for c := 0; c < 3; c++ {
				mut iv := int(math.round(vals[c]))
				if iv < 0 {
					iv = 0
				} else if iv > 255 {
					iv = 255
				}
				out[dst_off + c] = u8(iv)
			}
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    dst_w
		height:   dst_h
		channels: 3
		rgb:      out
	}
}

// Separable area-average downscaler (exact fractional box coverage in X then Y).
// Strictly non-ringing (no negative filter lobes), exact DC conservation, and O(H*W).
pub fn resize_rgb_area_avg(img DecodedImage, dst_h int, dst_w int) DecodedImage {
	if img.height == dst_h && img.width == dst_w {
		return img
	}
	src_h := img.height
	src_w := img.width
	if src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 || img.rgb.len < src_h * src_w * 3 {
		return img
	}
	scale_x := f64(src_w) / f64(dst_w)
	scale_y := f64(src_h) / f64(dst_h)

	// Pass 1 (horizontal): src_h x dst_w x 3 in f64
	mut horiz := []f64{len: src_h * dst_w * 3}
	for x := 0; x < dst_w; x++ {
		x0 := f64(x) * scale_x
		x1 := f64(x + 1) * scale_x
		mut sx_start := int(math.floor(x0))
		mut sx_end := int(math.ceil(x1)) - 1
		if sx_start < 0 {
			sx_start = 0
		}
		if sx_end >= src_w {
			sx_end = src_w - 1
		}
		if sx_end < sx_start {
			sx_end = sx_start
		}
		mut w_sum := 0.0
		mut wx := []f64{len: sx_end - sx_start + 1}
		for sx := sx_start; sx <= sx_end; sx++ {
			lo := if f64(sx) > x0 { f64(sx) } else { x0 }
			hi := if f64(sx + 1) < x1 { f64(sx + 1) } else { x1 }
			cov := if hi > lo { hi - lo } else { 0.0 }
			wx[sx - sx_start] = cov
			w_sum += cov
		}
		inv_w := if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 }
		for sy := 0; sy < src_h; sy++ {
			mut a0 := 0.0
			mut a1 := 0.0
			mut a2 := 0.0
			row_base := sy * src_w
			for sx := sx_start; sx <= sx_end; sx++ {
				w := wx[sx - sx_start]
				p := (row_base + sx) * 3
				a0 += w * f64(img.rgb[p])
				a1 += w * f64(img.rgb[p + 1])
				a2 += w * f64(img.rgb[p + 2])
			}
			h_off := (sy * dst_w + x) * 3
			horiz[h_off] = a0 * inv_w
			horiz[h_off + 1] = a1 * inv_w
			horiz[h_off + 2] = a2 * inv_w
		}
	}

	// Pass 2 (vertical): dst_h x dst_w x 3 in u8
	mut out := []u8{len: dst_h * dst_w * 3}
	for y := 0; y < dst_h; y++ {
		y0 := f64(y) * scale_y
		y1 := f64(y + 1) * scale_y
		mut sy_start := int(math.floor(y0))
		mut sy_end := int(math.ceil(y1)) - 1
		if sy_start < 0 {
			sy_start = 0
		}
		if sy_end >= src_h {
			sy_end = src_h - 1
		}
		if sy_end < sy_start {
			sy_end = sy_start
		}
		mut w_sum := 0.0
		mut wy := []f64{len: sy_end - sy_start + 1}
		for sy := sy_start; sy <= sy_end; sy++ {
			lo := if f64(sy) > y0 { f64(sy) } else { y0 }
			hi := if f64(sy + 1) < y1 { f64(sy + 1) } else { y1 }
			cov := if hi > lo { hi - lo } else { 0.0 }
			wy[sy - sy_start] = cov
			w_sum += cov
		}
		inv_w := if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 }
		for x := 0; x < dst_w; x++ {
			mut a0 := 0.0
			mut a1 := 0.0
			mut a2 := 0.0
			for sy := sy_start; sy <= sy_end; sy++ {
				w := wy[sy - sy_start]
				h_off := (sy * dst_w + x) * 3
				a0 += w * horiz[h_off]
				a1 += w * horiz[h_off + 1]
				a2 += w * horiz[h_off + 2]
			}
			dst_off := (y * dst_w + x) * 3
			vals := [a0 * inv_w, a1 * inv_w, a2 * inv_w]!
			for c := 0; c < 3; c++ {
				mut iv := int(math.round(vals[c]))
				if iv < 0 {
					iv = 0
				} else if iv > 255 {
					iv = 255
				}
				out[dst_off + c] = u8(iv)
			}
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    dst_w
		height:   dst_h
		channels: 3
		rgb:      out
	}
}

// Dispatches strictly downscaling resizes to separable area-average (no ringing)
// and upscaling resizes to Catmull-Rom bicubic.
pub fn resize_rgb_smart(img DecodedImage, dst_h int, dst_w int) DecodedImage {
	if img.height == dst_h && img.width == dst_w {
		return img
	}
	if dst_h <= img.height && dst_w <= img.width && (dst_h < img.height || dst_w < img.width) {
		return resize_rgb_area_avg(img, dst_h, dst_w)
	}
	return resize_rgb_bicubic(img, dst_h, dst_w)
}

pub enum VitComputePrecision {
	fp16
	bf16
	fp8_e4m3
}

pub struct VitPackedImageSlice {
pub:
	image_idx     int
	patch_offset  int
	patch_len     int
	merged_offset int
	merged_len    int
	grid_t        int
	grid_h        int
	grid_w        int
	img_hash      u64
}

// Packed multi-image ragged TensorCore ViT input layout (zero padding across variable-res images).
pub struct VitPackedInputLayout {
pub:
	precision           VitComputePrecision
	patch_dim           int
	total_patches       int
	total_merged_tokens int
	max_seqlen          int
	cu_seqlens          []i32 // [num_images + 1]: cumulative patch offsets
	slices              []VitPackedImageSlice
	packed_patches_f16  []u16
	packed_inv_freq_f32 []f32
}

pub fn build_vit_packed_layout(imgs []DecodedImage, vcfg VisionModelConfig, precision VitComputePrecision) !VitPackedInputLayout {
	if imgs.len == 0 {
		return error('build_vit_packed_layout requires at least one image')
	}
	if vcfg.patch_size <= 0 {
		return error('invalid vision patch_size: ${vcfg.patch_size}')
	}
	if vcfg.spatial_merge_size <= 0 {
		return error('invalid vision spatial_merge_size: ${vcfg.spatial_merge_size}')
	}
	if vcfg.num_heads <= 0 {
		return error('invalid vision num_heads: ${vcfg.num_heads}')
	}
	ps := vcfg.patch_size
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := vcfg.spatial_merge_size
	merge_sq := merge * merge
	patch_dim := 3 * tp * ps * ps

	mut slices := []VitPackedImageSlice{cap: imgs.len}
	mut cu := []i32{cap: imgs.len + 1}
	cu << i32(0)
	mut packed_patches := []u16{}
	mut packed_inv_freq := []f32{}
	mut total_patches := 0
	mut total_merged := 0
	mut max_seq := 0

	for idx, img in imgs {
		if img.width <= 0 || img.height <= 0 || img.rgb.len < img.width * img.height * 3 {
			return error('invalid image at batch index ${idx}: ${img.width}x${img.height}')
		}
		flat, gt, gh, gw := preprocess_qwen3_vl_image(img, vcfg)!
		seq_len := gt * gh * gw
		if seq_len <= 0 || seq_len % merge_sq != 0 {
			return error('invalid packed vision seq_len=${seq_len} for spatial_merge_size=${merge}')
		}
		if gh <= 0 || gw <= 0 || gh % merge != 0 || gw % merge != 0 {
			return error('invalid packed vision grid ${gh}x${gw} for spatial_merge_size=${merge}')
		}
		merged_len := seq_len / merge_sq
		inv_freq := qwen2_position_embedding_grid_2d(gt, gh, gw, vcfg.head_dim, merge, vcfg.rope_theta)
		ih := fnv1a_hash_bytes(img.rgb)
		slices << VitPackedImageSlice{
			image_idx:     idx
			patch_offset:  total_patches
			patch_len:     seq_len
			merged_offset: total_merged
			merged_len:    merged_len
			grid_t:        gt
			grid_h:        gh
			grid_w:        gw
			img_hash:      ih
		}
		packed_patches << flat
		packed_inv_freq << inv_freq
		total_patches += seq_len
		total_merged += merged_len
		if seq_len > max_seq {
			max_seq = seq_len
		}
		cu << i32(total_patches)
	}

	return VitPackedInputLayout{
		precision:           precision
		patch_dim:           patch_dim
		total_patches:       total_patches
		total_merged_tokens: total_merged
		max_seqlen:          max_seq
		cu_seqlens:          cu
		slices:              slices
		packed_patches_f16:  packed_patches
		packed_inv_freq_f32: packed_inv_freq
	}
}

pub fn slice_packed_output(layout VitPackedInputLayout, packed_embeds []u16, out_hidden int) ![]EncodedImageTokens {
	if out_hidden <= 0 {
		return error('invalid out_hidden: ${out_hidden}')
	}
	expected := layout.total_merged_tokens * out_hidden
	if packed_embeds.len < expected {
		return error('packed_embeds too short: got ${packed_embeds.len}, need ${expected}')
	}
	mut out := []EncodedImageTokens{cap: layout.slices.len}
	for sl in layout.slices {
		start := sl.merged_offset * out_hidden
		end := (sl.merged_offset + sl.merged_len) * out_hidden
		out << EncodedImageTokens{
			embeds_f16:  packed_embeds[start..end].clone()
			num_tokens:  sl.merged_len
			hidden_size: out_hidden
			grid_t:      sl.grid_t
			grid_h:      sl.grid_h
			grid_w:      sl.grid_w
			img_hash:    sl.img_hash
		}
	}
	return out
}

// DeepStack intermediate visual feature tap lookup: returns tap index 0..N-1 or -1.
pub fn should_tap_deepstack_layer(vcfg VisionModelConfig, block_idx int) int {
	for i, idx in vcfg.deepstack_visual_indexes {
		if idx == block_idx {
			return i
		}
	}
	return -1
}

// Exact Qwen3-VL patch extraction in spatial-merge order:
// (t, gh/merge, gw/merge, merge, merge, c, temporal_patch_size, ps, ps)
// Returns (flatten_patches_f16, grid_t, grid_h, grid_w).
pub fn preprocess_qwen3_vl_image(img DecodedImage, vcfg VisionModelConfig) !([]u16, int, int, int) {
	if vcfg.patch_size <= 0 {
		return error('invalid vision patch_size: ${vcfg.patch_size}')
	}
	if vcfg.spatial_merge_size <= 0 {
		return error('invalid vision spatial_merge_size: ${vcfg.spatial_merge_size}')
	}
	ps := vcfg.patch_size
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := vcfg.spatial_merge_size
	factor := ps * merge

	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(img.height, img.width, factor, eff_min, eff_max)!
	resized := resize_rgb_smart(img, new_h, new_w)

	grid_t := 1
	grid_h := new_h / ps
	grid_w := new_w / ps
	num_patches := grid_t * grid_h * grid_w
	patch_dim := 3 * tp * ps * ps
	mut flat := []u16{len: num_patches * patch_dim}

	inv255 := f32(1.0 / 255.0)
	inv_std := validate_vision_inv_std(vcfg.image_std)!

	if grid_h <= 0 || grid_w <= 0 || grid_h % merge != 0 || grid_w % merge != 0 {
		return error('invalid vision grid ${grid_h}x${grid_w} for spatial_merge_size=${merge}')
	}
	gh_m := grid_h / merge
	gw_m := grid_w / merge
	mut row_idx := 0
	for _ in 0 .. grid_t {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge; mh++ {
					for mw := 0; mw < merge; mw++ {
						py_base := (bh * merge + mh) * ps
						px_base := (bw * merge + mw) * ps
						mut col := row_idx * patch_dim
						for c := 0; c < 3; c++ {
							mean_c := vcfg.image_mean[c]
							istd_c := inv_std[c]
							for _ in 0 .. tp {
								for py := 0; py < ps; py++ {
									iy := py_base + py
									row_rgb := iy * new_w
									for px := 0; px < ps; px++ {
										ix := px_base + px
										pix := f32(resized.rgb[(row_rgb + ix) * 3 + c]) * inv255
										norm_v := (pix - mean_c) * istd_c
										flat[col] = f32_to_f16_bits(norm_v)
										col++
									}
								}
							}
						}
						row_idx++
					}
				}
			}
		}
	}
	return flat, grid_t, grid_h, grid_w
}

// Strict temporal frame-pair patch extraction with fail-fast validation.
pub fn preprocess_qwen3_vl_frame_pair_strict(img_a DecodedImage, img_b DecodedImage, vcfg VisionModelConfig) !([]u16, int, int, int) {
	if vcfg.patch_size <= 0 {
		return error('invalid vision patch_size: ${vcfg.patch_size}')
	}
	if vcfg.spatial_merge_size <= 0 {
		return error('invalid vision spatial_merge_size: ${vcfg.spatial_merge_size}')
	}
	ps := vcfg.patch_size
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := vcfg.spatial_merge_size
	factor := ps * merge

	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(img_a.height, img_a.width, factor, eff_min, eff_max)!
	res_a := resize_rgb_smart(img_a, new_h, new_w)
	res_b := resize_rgb_smart(img_b, new_h, new_w)

	same_frame := img_a.width == img_b.width && img_a.height == img_b.height && img_a.rgb == img_b.rgb
	grid_t := if tp == 1 && !same_frame { 2 } else { 1 }
	grid_h := new_h / ps
	grid_w := new_w / ps
	if grid_h <= 0 || grid_w <= 0 || grid_h % merge != 0 || grid_w % merge != 0 {
		return error('invalid vision frame-pair grid ${grid_h}x${grid_w} for spatial_merge_size=${merge}')
	}
	num_patches := grid_t * grid_h * grid_w
	patch_dim := 3 * tp * ps * ps
	mut flat := []u16{len: num_patches * patch_dim}

	inv255 := f32(1.0 / 255.0)
	inv_std := validate_vision_inv_std(vcfg.image_std)!

	gh_m := grid_h / merge
	gw_m := grid_w / merge
	mut row_idx := 0
	for t_idx := 0; t_idx < grid_t; t_idx++ {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge; mh++ {
					for mw := 0; mw < merge; mw++ {
						py_base := (bh * merge + mh) * ps
						px_base := (bw * merge + mw) * ps
						mut col := row_idx * patch_dim
						for c := 0; c < 3; c++ {
							mean_c := vcfg.image_mean[c]
							istd_c := inv_std[c]
							for t_slot := 0; t_slot < tp; t_slot++ {
								src_rgb := if tp == 1 {
									if t_idx == 0 { res_a.rgb } else { res_b.rgb }
								} else {
									if t_slot == 0 { res_a.rgb } else { res_b.rgb }
								}
								for py := 0; py < ps; py++ {
									iy := py_base + py
									row_rgb := iy * new_w
									for px := 0; px < ps; px++ {
										ix := px_base + px
										pix := f32(src_rgb[(row_rgb + ix) * 3 + c]) * inv255
										norm_v := (pix - mean_c) * istd_c
										flat[col] = f32_to_f16_bits(norm_v)
										col++
									}
								}
							}
						}
						row_idx++
					}
				}
			}
		}
	}
	return flat, grid_t, grid_h, grid_w
}

// Exact Qwen3-VL bilinear position embedding interpolation in spatial-merge order.
pub fn fast_pos_embed_interpolate(pos_embed_f32 []f32, num_pos_emb int, hidden_size int, merge_size int, grid_t int, grid_h int, grid_w int) []u16 {
	side := int(math.round(math.sqrt(f64(num_pos_emb))))
	seq_len := grid_t * grid_h * grid_w
	mut out := []u16{len: seq_len * hidden_size}
	if side <= 0 || hidden_size <= 0 || seq_len <= 0 || merge_size <= 0 || grid_h <= 0 || grid_w <= 0
		|| grid_h % merge_size != 0 || grid_w % merge_size != 0
		|| pos_embed_f32.len < num_pos_emb * hidden_size {
		return out
	}

	mut h_floor := []int{len: grid_h}
	mut h_ceil := []int{len: grid_h}
	mut dh_arr := []f32{len: grid_h}
	for y := 0; y < grid_h; y++ {
		h_idx := if grid_h > 1 { f64(y) * f64(side - 1) / f64(grid_h - 1) } else { 0.0 }
		hf := int(math.floor(h_idx))
		hc := if hf + 1 < side { hf + 1 } else { side - 1 }
		h_floor[y] = hf
		h_ceil[y] = hc
		dh_arr[y] = f32(h_idx - f64(hf))
	}

	mut w_floor := []int{len: grid_w}
	mut w_ceil := []int{len: grid_w}
	mut dw_arr := []f32{len: grid_w}
	for x := 0; x < grid_w; x++ {
		w_idx := if grid_w > 1 { f64(x) * f64(side - 1) / f64(grid_w - 1) } else { 0.0 }
		wf := int(math.floor(w_idx))
		wc := if wf + 1 < side { wf + 1 } else { side - 1 }
		w_floor[x] = wf
		w_ceil[x] = wc
		dw_arr[x] = f32(w_idx - f64(wf))
	}

	gh_m := grid_h / merge_size
	gw_m := grid_w / merge_size
	mut tok_idx := 0
	for _ in 0 .. grid_t {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge_size; mh++ {
					for mw := 0; mw < merge_size; mw++ {
						y := bh * merge_size + mh
						x := bw * merge_size + mw
						hf := h_floor[y]
						hc := h_ceil[y]
						wf := w_floor[x]
						wc := w_ceil[x]
						dh := dh_arr[y]
						dw := dw_arr[x]

						w00 := (f32(1.0) - dh) * (f32(1.0) - dw)
						w01 := (f32(1.0) - dh) * dw
						w10 := dh * (f32(1.0) - dw)
						w11 := dh * dw

						off00 := (hf * side + wf) * hidden_size
						off01 := (hf * side + wc) * hidden_size
						off10 := (hc * side + wf) * hidden_size
						off11 := (hc * side + wc) * hidden_size
						dst_off := tok_idx * hidden_size

						for d := 0; d < hidden_size; d++ {
							val := w00 * pos_embed_f32[off00 + d] +
								w01 * pos_embed_f32[off01 + d] +
								w10 * pos_embed_f32[off10 + d] +
								w11 * pos_embed_f32[off11 + d]
							out[dst_off + d] = f32_to_f16_bits(val)
						}
						tok_idx++
					}
				}
			}
		}
	}
	return out
}

// Exact Qwen2/3-VL 2D RoPE angle table: returns [grid_t * grid_h * grid_w, head_dim / 2] f32.
pub fn qwen2_position_embedding_grid_2d(grid_t int, grid_h int, grid_w int, head_dim int, merge_size int, theta f32) []f32 {
	dim := head_dim / 2
	half_dim := dim / 2
	seq_len := grid_t * grid_h * grid_w
	mut out := []f32{len: seq_len * dim}
	if seq_len <= 0 || dim <= 0 || half_dim <= 0 || merge_size <= 0 || grid_h <= 0 || grid_w <= 0
		|| grid_h % merge_size != 0 || grid_w % merge_size != 0 {
		return out
	}

	mut inv_freq := []f64{len: half_dim}
	for k := 0; k < half_dim; k++ {
		inv_freq[k] = 1.0 / math.pow(f64(theta), f64(2 * k) / f64(dim))
	}

	gh_m := grid_h / merge_size
	gw_m := grid_w / merge_size
	mut row := 0
	for _ in 0 .. grid_t {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge_size; mh++ {
					for mw := 0; mw < merge_size; mw++ {
						y := f64(bh * merge_size + mh)
						x := f64(bw * merge_size + mw)
						base := row * dim
						for k := 0; k < half_dim; k++ {
							out[base + k] = f32(y * inv_freq[k])
							out[base + half_dim + k] = f32(x * inv_freq[k])
						}
						row++
					}
				}
			}
		}
	}
	return out
}

// Pixtral 2D RoPE angle table matching mistral-inference/vLLM precompute_freqs_cis_2d:
// base freqs = 1 / theta^(2*m / head_dim) for m in [0, head_dim/2),
// freqs_h uses even indices freqs[::2] (4*k / head_dim),
// freqs_w uses odd indices freqs[1::2] ((4*k+2) / head_dim),
// concatenated [freqs_h, freqs_w] per spatial-merge-ordered token for interleaved (2j, 2j+1) rotation.
pub fn pixtral_position_embedding_grid_2d(grid_t int, grid_h int, grid_w int, head_dim int, merge_size int, theta f32) []f32 {
	half_d := head_dim / 2
	quarter_d := half_d / 2
	seq_len := grid_t * grid_h * grid_w
	mut out := []f32{len: seq_len * half_d}
	if seq_len <= 0 || half_d <= 0 || quarter_d <= 0 || merge_size <= 0
		|| grid_h <= 0 || grid_w <= 0 || grid_h % merge_size != 0 || grid_w % merge_size != 0 {
		return out
	}

	mut inv_freq_h := []f64{len: quarter_d}
	mut inv_freq_w := []f64{len: quarter_d}
	for k := 0; k < quarter_d; k++ {
		inv_freq_h[k] = 1.0 / math.pow(f64(theta), f64(4 * k) / f64(head_dim))
		inv_freq_w[k] = 1.0 / math.pow(f64(theta), f64(4 * k + 2) / f64(head_dim))
	}

	gh_m := grid_h / merge_size
	gw_m := grid_w / merge_size
	mut row := 0
	for _ in 0 .. grid_t {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge_size; mh++ {
					for mw := 0; mw < merge_size; mw++ {
						y := f64(bh * merge_size + mh)
						x := f64(bw * merge_size + mw)
						base := row * half_d
						for k := 0; k < quarter_d; k++ {
							out[base + k] = f32(y * inv_freq_h[k])
							out[base + quarter_d + k] = f32(x * inv_freq_w[k])
						}
						row++
					}
				}
			}
		}
	}
	return out
}

// ---- Image Aspect-Ratio & Header Guard ----

pub type ImageGuardMode = contracts.ImageGuardMode

pub fn parse_image_guard_mode(s string) contracts.ImageGuardMode {
	match s.trim_space().to_lower() {
		'replace' { return .replace }
		'reject' { return .reject }
		else { return .upscale }
	}
}

pub fn guard_image_or_note(bytes []u8, mode contracts.ImageGuardMode) (bool, string) {
	info := sniff_image_dimensions(bytes) or {
		if mode == .replace {
			return false, '[Image omitted: invalid or unsupported image header]'
		}
		return false, 'error: invalid or unsupported image header'
	}
	max_dim := if info.width >= info.height { info.width } else { info.height }
	min_dim := if info.width <= info.height { info.width } else { info.height }
	if min_dim <= 0 || f64(max_dim) / f64(min_dim) > 200.0 {
		if mode == .replace {
			return false, '[Image omitted: extreme aspect ratio ${info.width}x${info.height} exceeds 200:1]'
		}
		if mode == .reject {
			return false, 'error: extreme aspect ratio ${info.width}x${info.height} exceeds 200:1'
		}
		return true, ''
	}
	return true, ''
}
