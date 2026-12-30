module multimodal

import contracts
import crypto.sha256
import cuda
import dl
import encoding.base64
import io
import math
import net
import net.ssl
import strings
import sys
import time

// ---- Hashing, URL Fetching, and Image Decoding ----

pub fn fnv1a_hash_bytes(data []u8) u64 {
	mut h := u64(14695981039346656037)
	for b in data {
		h ^= u64(b)
		h *= u64(1099511628211)
	}
	return h
}

pub fn video_pair_hash(hash_a u64, hash_b u64) u64 {
	mut h := u64(14695981039346656037) ^ hash_a
	h *= u64(1099511628211)
	h ^= hash_b ^ u64(0x9E3779B97F4A7C15)
	h *= u64(1099511628211)
	return h
}

pub fn video_container_hash(raw []u8, fps f32, max_frames int) u64 {
	mut h := fnv1a_hash_bytes(raw)
	fps_q := u64(int(math.round(f64(fps) * 1000.0)))
	h ^= (fps_q << 16) ^ u64(max_frames) ^ u64(0x564944434F4E5431)
	h *= u64(1099511628211)
	return h
}

pub fn video_sequence_hash(frame_hashes []u64, fps f32) u64 {
	mut h := u64(14695981039346656037) ^ u64(0x5649445345513344)
	for fh in frame_hashes {
		h ^= fh
		h *= u64(1099511628211)
	}
	fps_q := u64(int(math.round(f64(fps) * 1000.0)))
	h ^= fps_q
	h *= u64(1099511628211)
	return h
}

// Compute lowercase 64-char SHA-256 hex digest for zero-transfer `es-sha256:` refs.
pub fn compute_image_sha256_hex(raw []u8) string {
	return sha256.sum(raw).hex()
}

// Parse an `es-sha256:<64-hex>` hash-only image reference. Returns normalized lowercase
// 64-char hex digest, or `none` if the URL is not a valid `es-sha256:` reference.
pub fn parse_content_sha256_ref(url string) ?string {
	trimmed := url.trim_space()
	if trimmed.len != 10 + 64 {
		return none
	}
	if trimmed[..10].to_lower() != 'es-sha256:' {
		return none
	}
	hex := trimmed[10..]
	for i := 0; i < hex.len; i++ {
		c := hex[i]
		is_digit := c >= `0` && c <= `9`
		is_lower := c >= `a` && c <= `f`
		is_upper := c >= `A` && c <= `F`
		if !is_digit && !is_lower && !is_upper {
			return none
		}
	}
	return hex.to_lower()
}

// Prefix-cache-stable oldest-image eviction (`leave_out`) descriptor and plan.
pub type ImageEvictionEntry = contracts.ImageEvictionEntry

pub type LeaveOutPlan = contracts.LeaveOutPlan

// Content-addressed synthetic high-bit-set token IDs (0x80000000 | ...) for prefix-cache reuse
// across multi-turn image chats without colliding across different images or vocabulary IDs.
pub fn image_synthetic_token_ids(img_hash u64, num_tokens int) []u32 {
	if num_tokens <= 0 {
		return []u32{}
	}
	// Version salt ("VISIONV3") invalidates pre-fix DiskTier vision prefix-cache pages.
	mut ids := []u32{len: num_tokens}
	for i := 0; i < num_tokens; i++ {
		mut z := (img_hash ^ u64(0x564953494F4E5633)) ^ (u64(i + 1) * u64(0x9E3779B97F4A7C15))
		z = (z ^ (z >> 30)) * u64(0xBF58476D1CE4E5B9)
		z = (z ^ (z >> 27)) * u64(0x94D049BB133111EB)
		z = z ^ (z >> 31)
		ids[i] = u32(0x80000000) | u32(z & u64(0x7FFFFFFF))
	}
	return ids
}

pub fn format_video_timestamp_tag(ts_sec f32) string {
	tenths := int(math.round(f64(ts_sec) * 10.0))
	whole := tenths / 10
	frac := if tenths < 0 { -(tenths % 10) } else { tenths % 10 }
	return '<${whole}.${frac} s>'
}

// ---- Optional Hardware nvJPEG Dynamic Probe ----

struct NvjpegHandle {
	available        bool
	lib              voidptr
	fn_create        voidptr
	fn_destroy       voidptr
	fn_state_create  voidptr
	fn_state_destroy voidptr
	fn_get_info      voidptr
	fn_decode        voidptr
}

struct NvjpegImage {
mut:
	channel [4]&u8
	pitch   [4]u64
}

type FnNvjpegCreateSimple = fn (&voidptr) int
type FnNvjpegDestroy = fn (voidptr) int
type FnNvjpegJpegStateCreate = fn (voidptr, &voidptr) int
type FnNvjpegJpegStateDestroy = fn (voidptr) int
type FnNvjpegGetImageInfo = fn (voidptr, &u8, u64, &int, &int, &int, &int) int
type FnNvjpegDecode = fn (voidptr, voidptr, &u8, u64, int, &NvjpegImage, voidptr) int

const g_nvjpeg = probe_nvjpeg_startup()

fn probe_nvjpeg_startup() NvjpegHandle {
	candidates := ['libnvjpeg.so.12', 'libnvjpeg.so.13', 'libnvjpeg.so']
	for lib_name in candidates {
		handle := dl.open(lib_name, dl.rtld_lazy)
		if handle != unsafe { nil } {
			fn_create := dl.sym(handle, 'nvjpegCreateSimple')
			fn_destroy := dl.sym(handle, 'nvjpegDestroy')
			fn_state_create := dl.sym(handle, 'nvjpegJpegStateCreate')
			fn_state_destroy := dl.sym(handle, 'nvjpegJpegStateDestroy')
			fn_get_info := dl.sym(handle, 'nvjpegGetImageInfo')
			fn_decode := dl.sym(handle, 'nvjpegDecode')
			if fn_create != unsafe { nil } && fn_destroy != unsafe { nil }
				&& fn_state_create != unsafe { nil } && fn_state_destroy != unsafe { nil }
				&& fn_get_info != unsafe { nil } && fn_decode != unsafe { nil } {
				return NvjpegHandle{
					available:        true
					lib:              handle
					fn_create:        fn_create
					fn_destroy:       fn_destroy
					fn_state_create:  fn_state_create
					fn_state_destroy: fn_state_destroy
					fn_get_info:      fn_get_info
					fn_decode:        fn_decode
				}
			}
			dl.close(handle)
		}
	}
	return NvjpegHandle{
		available: false
	}
}

struct WebpHandle {
	available      bool
	lib            voidptr
	fn_get_info    voidptr
	fn_decode_rgb  voidptr
	fn_decode_rgba voidptr
	fn_free        voidptr
}

type FnWebPGetInfo = fn (&u8, u64, &int, &int) int
type FnWebPDecodeRGB = fn (&u8, u64, &int, &int) &u8
type FnWebPDecodeRGBA = fn (&u8, u64, &int, &int) &u8
type FnWebPFree = fn (voidptr)

const g_webp = probe_webp_startup()

fn probe_webp_startup() WebpHandle {
	candidates := ['libwebp.so.7', 'libwebp.so']
	for lib_name in candidates {
		handle := dl.open(lib_name, dl.rtld_lazy)
		if handle != unsafe { nil } {
			fn_info := dl.sym(handle, 'WebPGetInfo')
			fn_dec := dl.sym(handle, 'WebPDecodeRGB')
			fn_dec_rgba := dl.sym(handle, 'WebPDecodeRGBA')
			fn_free := dl.sym(handle, 'WebPFree')
			if fn_info != unsafe { nil } && fn_dec != unsafe { nil } && fn_free != unsafe { nil } {
				return WebpHandle{
					available:      true
					lib:            handle
					fn_get_info:    fn_info
					fn_decode_rgb:  fn_dec
					fn_decode_rgba: fn_dec_rgba
					fn_free:        fn_free
				}
			}
			dl.close(handle)
		}
	}
	return WebpHandle{
		available: false
	}
}

fn is_webp_magic(raw []u8) bool {
	return raw.len >= 12 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F`
		&& raw[8] == `W` && raw[9] == `E` && raw[10] == `B` && raw[11] == `P`
}

pub type AlphaCompositeMode = contracts.AlphaCompositeMode

pub fn composite_rgba_ptr_on_white(rgba &u8, num_pixels int) []u8 {
	mut rgb := []u8{len: num_pixels * 3}
	for i := 0; i < num_pixels; i++ {
		s := i * 4
		d := i * 3
		a := int(unsafe { rgba[s + 3] })
		inv_a := 255 - a
		rgb[d] = u8((int(unsafe { rgba[s] }) * a + 255 * inv_a + 127) / 255)
		rgb[d + 1] = u8((int(unsafe { rgba[s + 1] }) * a + 255 * inv_a + 127) / 255)
		rgb[d + 2] = u8((int(unsafe { rgba[s + 2] }) * a + 255 * inv_a + 127) / 255)
	}
	return rgb
}

// 8x8 checkerboard alpha compositing preserves white-on-transparent foreground details
// (icons, diagrams, UI elements) that would vanish against a solid white background.
pub fn composite_rgba_ptr_checkerboard(rgba &u8, width int, height int, tile_px int, light_luma u8, dark_luma u8) []u8 {
	if width <= 0 || height <= 0 {
		return []u8{}
	}
	tile := if tile_px > 0 { tile_px } else { 8 }
	mut rgb := []u8{len: width * height * 3}
	for y := 0; y < height; y++ {
		ty := y / tile
		row_base := y * width
		for x := 0; x < width; x++ {
			idx := row_base + x
			s := idx * 4
			d := idx * 3
			a := int(unsafe { rgba[s + 3] })
			inv_a := 255 - a
			bg := if ((x / tile) ^ ty) & 1 == 0 { int(light_luma) } else { int(dark_luma) }
			rgb[d] = u8((int(unsafe { rgba[s] }) * a + bg * inv_a + 127) / 255)
			rgb[d + 1] = u8((int(unsafe { rgba[s + 1] }) * a + bg * inv_a + 127) / 255)
			rgb[d + 2] = u8((int(unsafe { rgba[s + 2] }) * a + bg * inv_a + 127) / 255)
		}
	}
	return rgb
}

pub fn composite_rgba_ptr(rgba &u8, width int, height int, mode AlphaCompositeMode) []u8 {
	return match mode {
		.checkerboard_8x8 { composite_rgba_ptr_checkerboard(rgba, width, height, 8, u8(204), u8(153)) }
		.solid_white { composite_rgba_ptr_on_white(rgba, width * height) }
	}
}

fn decode_webp_libwebp(mime string, raw []u8) !DecodedImage {
	if !g_webp.available {
		return error('WebP image decoding requires libwebp.so.7 (not available)')
	}
	get_info_fn := FnWebPGetInfo(g_webp.fn_get_info)
	free_fn := FnWebPFree(g_webp.fn_free)
	mut w := 0
	mut h := 0
	if get_info_fn(raw.data, u64(raw.len), &w, &h) == 0 || w <= 0 || h <= 0 {
		return error('failed to parse WebP image header (${raw.len} bytes)')
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('WebP image dimensions exceed safe bounds: ${w}x${h}')
	}
	mut dw := 0
	mut dh := 0
	if g_webp.fn_decode_rgba != unsafe { nil } {
		decode_rgba_fn := FnWebPDecodeRGBA(g_webp.fn_decode_rgba)
		ptr := decode_rgba_fn(raw.data, u64(raw.len), &dw, &dh)
		if ptr == unsafe { nil } || dw <= 0 || dh <= 0 {
			if ptr != unsafe { nil } {
				free_fn(voidptr(ptr))
			}
			return error('libwebp RGBA decode failed (${raw.len} bytes)')
		}
		defer {
			free_fn(voidptr(ptr))
		}
		rgb := composite_rgba_ptr(ptr, dw, dh, .solid_white)
		return DecodedImage{
			mime:     if mime.len > 0 { mime } else { 'image/webp' }
			width:    dw
			height:   dh
			channels: 3
			rgb:      rgb
		}
	}
	decode_rgb_fn := FnWebPDecodeRGB(g_webp.fn_decode_rgb)
	ptr := decode_rgb_fn(raw.data, u64(raw.len), &dw, &dh)
	if ptr == unsafe { nil } || dw <= 0 || dh <= 0 {
		if ptr != unsafe { nil } {
			free_fn(voidptr(ptr))
		}
		return error('libwebp decode failed (${raw.len} bytes)')
	}
	defer {
		free_fn(voidptr(ptr))
	}
	need := dw * dh * 3
	mut rgb := []u8{len: need}
	unsafe {
		sys.c_memcpy(rgb.data, ptr, u64(need))
	}
	return DecodedImage{
		mime:     if mime.len > 0 { mime } else { 'image/webp' }
		width:    dw
		height:   dh
		channels: 3
		rgb:      rgb
	}
}

fn decode_jpeg_nvjpeg(mime string, raw []u8, stream cuda.Stream) ?DecodedImage {
	if !g_nvjpeg.available || !cuda.is_cuda_enabled() || stream == unsafe { nil } || raw.len < 4 {
		return none
	}
	if raw[0] != 0xFF || raw[1] != 0xD8 {
		return none
	}
	create_fn := FnNvjpegCreateSimple(g_nvjpeg.fn_create)
	destroy_fn := FnNvjpegDestroy(g_nvjpeg.fn_destroy)
	state_create_fn := FnNvjpegJpegStateCreate(g_nvjpeg.fn_state_create)
	state_destroy_fn := FnNvjpegJpegStateDestroy(g_nvjpeg.fn_state_destroy)
	get_info_fn := FnNvjpegGetImageInfo(g_nvjpeg.fn_get_info)
	decode_fn := FnNvjpegDecode(g_nvjpeg.fn_decode)

	mut handle := voidptr(unsafe { nil })
	if create_fn(&handle) != 0 || handle == unsafe { nil } {
		return none
	}
	defer {
		_ = destroy_fn(handle)
	}
	mut state := voidptr(unsafe { nil })
	if state_create_fn(handle, &state) != 0 || state == unsafe { nil } {
		return none
	}
	defer {
		_ = state_destroy_fn(state)
	}

	mut n_comp := 0
	mut subsampling := 0
	mut widths := [4]int{}
	mut heights := [4]int{}
	if get_info_fn(handle, raw.data, u64(raw.len), &n_comp, &subsampling, &widths[0], &heights[0]) != 0 {
		return none
	}
	if n_comp != 1 && n_comp != 3 {
		return none
	}
	w := widths[0]
	h := heights[0]
	if w <= 0 || h <= 0 || u64(w) > max_image_dim || u64(h) > max_image_dim
		|| u64(w) * u64(h) > max_image_pixels {
		return none
	}

	need := u64(w) * u64(h) * 3
	d_rgb := cuda.malloc_device(need) or {
		eprintln('[multimodal] nvjpeg malloc_device(${need}) failed: ${err}')
		return none
	}
	mut stream_synced := true
	defer {
		if !stream_synced {
			rc_sync := cuda.stream_synchronize(stream)
			if rc_sync != 0 {
				eprintln('[multimodal] WARN: nvjpeg stream_synchronize before free failed: rc=${rc_sync}')
			}
		}
		cuda.free_device(d_rgb)
	}

	mut out_img := NvjpegImage{}
	out_img.channel[0] = unsafe { &u8(d_rgb) }
	out_img.pitch[0] = u64(w * 3)
	// NVJPEG_OUTPUT_RGBI = 5 (interleaved RGB) on dedicated non-blocking stream
	stream_synced = false
	if decode_fn(handle, state, raw.data, u64(raw.len), 5, &out_img, stream) != 0 {
		return none
	}
	mut rgb := []u8{len: int(need)}
	if cuda.memcpy_async(rgb.data, d_rgb, need, cuda.cuda_memcpy_device_to_host, stream) != 0 {
		return none
	}
	if cuda.stream_synchronize(stream) != 0 {
		return none
	}
	stream_synced = true
	return DecodedImage{
		mime:     if mime.len > 0 { mime } else { 'image/jpeg' }
		width:    w
		height:   h
		channels: 3
		rgb:      rgb
	}
}

// ---- JPEG EXIF Orientation Parser & Exact Pixel Transforms ----

fn exif_read_u16(buf []u8, off int, little_endian bool) u16 {
	if little_endian {
		return u16(buf[off]) | (u16(buf[off + 1]) << 8)
	}
	return (u16(buf[off]) << 8) | u16(buf[off + 1])
}

fn exif_read_u32(buf []u8, off int, little_endian bool) u32 {
	if little_endian {
		return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
	}
	return (u32(buf[off]) << 24) | (u32(buf[off + 1]) << 16) | (u32(buf[off + 2]) << 8) | u32(buf[off + 3])
}

// Parse JPEG APP1 EXIF Orientation tag (0x0112). Returns 1..8 (1 = normal / absent).
pub fn parse_jpeg_exif_orientation(raw []u8) int {
	if raw.len < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
		return 1
	}
	mut pos := 2
	for pos + 1 < raw.len {
		if raw[pos] != 0xFF {
			return 1
		}
		for pos < raw.len && raw[pos] == 0xFF {
			pos++
		}
		if pos >= raw.len {
			return 1
		}
		marker := raw[pos]
		pos++
		if marker == 0xDA || marker == 0xD9 {
			return 1
		}
		if (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01 {
			continue
		}
		if pos + 2 > raw.len {
			return 1
		}
		seg_len := (int(raw[pos]) << 8) | int(raw[pos + 1])
		if seg_len < 2 || pos + seg_len > raw.len {
			return 1
		}
		if marker == 0xE1 && seg_len >= 16 {
			seg := raw[pos + 2..pos + seg_len]
			if seg.len >= 14 && seg[0] == `E` && seg[1] == `x` && seg[2] == `i`
				&& seg[3] == `f` && seg[4] == 0 && seg[5] == 0 {
				tiff := seg[6..]
				if tiff.len >= 8 {
					little_endian := if tiff[0] == `I` && tiff[1] == `I` {
						true
					} else if tiff[0] == `M` && tiff[1] == `M` {
						false
					} else {
						pos += seg_len
						continue
					}
					if exif_read_u16(tiff, 2, little_endian) == 0x002A {
						ifd0 := int(exif_read_u32(tiff, 4, little_endian))
						if ifd0 >= 8 && ifd0 + 2 <= tiff.len {
							num_entries := int(exif_read_u16(tiff, ifd0, little_endian))
							for i := 0; i < num_entries; i++ {
								e := ifd0 + 2 + i * 12
								if e + 12 > tiff.len {
									break
								}
								tag := exif_read_u16(tiff, e, little_endian)
								if tag == 0x0112 {
									val := int(exif_read_u16(tiff, e + 8, little_endian))
									if val >= 1 && val <= 8 {
										return val
									}
									return 1
								}
							}
						}
					}
				}
			}
		}
		pos += seg_len
	}
	return 1
}

pub fn flip_h(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	mut out := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			src := (y * w + x) * 3
			dst := (y * w + (w - 1 - x)) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    w
		height:   h
		channels: 3
		rgb:      out
	}
}

pub fn rotate_90_cw(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	dst_w := h
	dst_h := w
	mut out := []u8{len: dst_w * dst_h * 3}
	for sy := 0; sy < h; sy++ {
		for sx := 0; sx < w; sx++ {
			dy := sx
			dx := h - 1 - sy
			src := (sy * w + sx) * 3
			dst := (dy * dst_w + dx) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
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


pub fn rotate_180(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	mut out := []u8{len: w * h * 3}
	for sy := 0; sy < h; sy++ {
		for sx := 0; sx < w; sx++ {
			dy := h - 1 - sy
			dx := w - 1 - sx
			src := (sy * w + sx) * 3
			dst := (dy * w + dx) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    w
		height:   h
		channels: 3
		rgb:      out
	}
}

pub fn rotate_270_cw(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	dst_w := h
	dst_h := w
	mut out := []u8{len: dst_w * dst_h * 3}
	for sy := 0; sy < h; sy++ {
		for sx := 0; sx < w; sx++ {
			dy := w - 1 - sx
			dx := sy
			src := (sy * w + sx) * 3
			dst := (dy * dst_w + dx) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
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


pub fn apply_exif_orientation(img DecodedImage, orientation int) DecodedImage {
	return match orientation {
		2 { flip_h(img) }
		3 { rotate_180(img) }
		4 { flip_h(rotate_180(img)) }
		5 { flip_h(rotate_90_cw(img)) }
		6 { rotate_90_cw(img) }
		7 { flip_h(rotate_270_cw(img)) }
		8 { rotate_270_cw(img) }
		else { img }
	}
}

pub fn decode_data_url_image(data_url string) !(string, []u8) {
	mut mime := 'application/octet-stream'
	mut payload := data_url.trim_space()
	if payload.starts_with('data:') {
		comma := payload.index(',') or {
			return error('malformed data URL: missing comma separator')
		}
		header := payload[5..comma]
		if !header.contains(';base64') {
			return error('unsupported data URL encoding (expected ;base64): ${header}')
		}
		semi := header.index(';') or { header.len }
		if semi > 0 {
			mime = header[..semi].to_lower()
		}
		payload = payload[comma + 1..]
	}
	// Pre-allocation decoded-size ceiling BEFORE allocating cleaned or decoded buffers.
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
	if est_decoded > i64(max_http_image_bytes) {
		return error('base64 image payload exceeds ${max_http_image_bytes} byte limit (estimated ${est_decoded} bytes)')
	}
	clean := payload.replace('\n', '').replace('\r', '').replace(' ', '').replace('\t', '')
	raw := base64.decode(clean)
	if raw.len == 0 {
		return error('base64 decode produced empty buffer')
	}
	if raw.len > max_http_image_bytes {
		return error('decoded base64 image exceeds ${max_http_image_bytes} byte limit (${raw.len} bytes)')
	}
	return mime, raw
}

// Strip/escape any client-injected `<|esv_media_N|>` placeholder markers so untrusted
// text can never spoof or misalign multimodal embedding slots.
pub fn sanitize_media_placeholders(s string) string {
	if !s.contains('<|esv_media_') {
		return s
	}
	mut cur := s
	for cur.contains('<|esv_media_') {
		mut sb := strings.new_builder(cur.len)
		mut i := 0
		for i < cur.len {
			if cur[i] == `<` && cur[i..].starts_with('<|esv_media_') {
				if close := cur.index_after('|>', i + 12) {
					// Check if inner segment is digits or empty; strip full marker.
					mut all_digits := true
					for k := i + 12; k < close; k++ {
						if cur[k] < `0` || cur[k] > `9` {
							all_digits = false
							break
						}
					}
					if all_digits {
						i = close + 2
						continue
					}
				}
				// Malformed/partial prefix: neutralize so `<|esv_media_` cannot survive.
				sb.write_string('<_esv_media_')
				i += 12
				continue
			}
			sb.write_u8(cur[i])
			i++
		}
		next := sb.str()
		if next == cur {
			break
		}
		cur = next
	}
	return cur
}

pub const conservative_remote_image_charge_bytes = 256 * 1024
pub const max_remote_image_url_len = 8192
pub const max_tool_media_attachments = 16

pub type SyntheticMediaSplit = contracts.SyntheticMediaSplit

// split_tool_media_to_synthetic_user isolates multimodal attachments arriving in
// `role:"tool"` messages into a synthetic `role:"user"` turn while charging a
// conservative remote-URL byte cap against the request budget (fail-closed).
pub fn split_tool_media_to_synthetic_user(role string, text string, remote_urls []string, max_remote_bytes int) !SyntheticMediaSplit {
	norm_role := role.trim_space().to_lower()
	if remote_urls.len == 0 {
		return SyntheticMediaSplit{
			tool_text: text
		}
	}
	if norm_role != 'user' && norm_role != 'tool' {
		return error('visual attachments are only permitted in user or tool split role, got: ${role}')
	}
	if remote_urls.len > max_tool_media_attachments {
		return error('too many remote media attachments: ${remote_urls.len} > ${max_tool_media_attachments}')
	}
	cap_bytes := if max_remote_bytes > 0 { max_remote_bytes } else { max_http_image_bytes }
	mut charged := i64(0)
	mut clean_urls := []string{cap: remote_urls.len}
	for raw in remote_urls {
		u := raw.trim_space()
		if u.len == 0 || u.len > max_remote_image_url_len {
			return error('remote media URL length out of bounds: ${u.len}')
		}
		if has_unsafe_image_url_bytes(u) {
			return error('remote media URL contains unsafe control bytes')
		}
		parts := parse_outbound_url_parts(u)!
		if is_private_or_reserved_ip(parts.host) || is_unconditionally_denied_outbound_ip(parts.host)
			|| parts.host == 'localhost' || parts.host.ends_with('.localhost') {
			return error('remote media URL targets private, loopback, or metadata host')
		}
		per_url := if u.len > conservative_remote_image_charge_bytes {
			i64(u.len)
		} else {
			i64(conservative_remote_image_charge_bytes)
		}
		if charged > i64(cap_bytes) - per_url {
			return error('remote media byte budget exceeded (${cap_bytes} bytes)')
		}
		charged += per_url
		clean_urls << u
	}
	return SyntheticMediaSplit{
		tool_text:                text
		user_attachment_role:     'user'
		attachment_urls:          clean_urls
		attachment_bytes_charged: int(charged)
		synthetic_user_split:     norm_role == 'tool'
	}
}

struct PinnedImageTarget {
	scheme      string
	host        string
	port        int
	host_header string
	request_uri string
	pinned_ip   string
	is_v6       bool
}

fn has_unsafe_image_url_bytes(s string) bool {
	return has_control_or_unsafe_url_bytes_swar(s)
}

fn parse_pinned_image_target(raw_url string) !PinnedImageTarget {
	u := raw_url.trim_space()
	scheme_end := u.index('://') or {
		return error('unsupported image URL scheme: ${raw_url}')
	}
	scheme := u[..scheme_end].to_lower()
	if scheme != 'http' && scheme != 'https' {
		return error('unsupported image URL scheme: ${raw_url}')
	}
	rest := u[scheme_end + 3..]
	mut auth_end := rest.len
	for i := 0; i < rest.len; i++ {
		c := rest[i]
		if c == `/` || c == `?` || c == `#` {
			auth_end = i
			break
		}
	}
	authority := rest[..auth_end]
	if authority.contains('@') {
		return error('blocked image URL with embedded userinfo (${redact_url_for_log(raw_url)})')
	}
	if authority.contains('%') {
		return error('blocked image URL with percent/zoneid in authority (${redact_url_for_log(raw_url)})')
	}
	if authority.len == 0 {
		return error('invalid image URL: empty host')
	}
	default_port := if scheme == 'https' { 443 } else { 80 }
	mut host := ''
	mut port := default_port
	if authority.starts_with('[') {
		close_idx := authority.index(']') or { return error('invalid IPv6 host in image URL') }
		host = authority[1..close_idx].trim_space().to_lower()
		after := authority[close_idx + 1..]
		if after.len > 0 {
			if !after.starts_with(':') {
				return error('invalid authority suffix in image URL')
			}
			port = parse_strict_image_port(after[1..])!
		}
	} else if colon_idx := authority.last_index(':') {
		host = authority[..colon_idx].trim_space().to_lower()
		port = parse_strict_image_port(authority[colon_idx + 1..])!
	} else {
		host = authority.trim_space().to_lower()
	}
	if host.len == 0 {
		return error('invalid image URL: empty host')
	}
	if is_obfuscated_image_ip_literal(host) {
		return error('blocked SSRF obfuscated numeric IP literal: ${host}')
	}
	if has_unsafe_image_url_bytes(host) {
		return error('invalid control/whitespace/non-ASCII character in image URL host')
	}
	if host == 'localhost' || host == 'localhost.localdomain' || host.ends_with('.localhost') {
		return error('blocked SSRF image URL host: ${host}')
	}
	if is_private_or_reserved_ip(host) {
		return error('blocked SSRF private/reserved IP: ${host}')
	}
	// Resolve host via getaddrinfo ONCE and block if ANY resolved IP is private/reserved.
	resolved := sys.resolve_host_ips(host) or {
		return error('SSRF DNS resolution failed for host ${host}: ${err}')
	}
	mut pinned_ip := ''
	mut pinned_v6 := false
	for addr in resolved {
		if is_private_or_reserved_ip(addr.ip) {
			return error('blocked SSRF image URL host ${host} resolved to private/reserved IP ${addr.ip}')
		}
		if pinned_ip.len == 0 {
			pinned_ip = addr.ip
			pinned_v6 = addr.is_v6
		}
	}
	if pinned_ip.len == 0 {
		return error('SSRF DNS resolution returned no IP addresses for host ${host}')
	}
	mut uri := if auth_end < rest.len { rest[auth_end..] } else { '/' }
	if hash_idx := uri.index('#') {
		uri = uri[..hash_idx]
	}
	if uri.len == 0 {
		uri = '/'
	} else if uri.starts_with('?') {
		uri = '/' + uri
	}
	if has_unsafe_image_url_bytes(uri) {
		return error('invalid control/whitespace/non-ASCII character in image URL request URI')
	}
	host_base := if host.contains(':') { '[${host}]' } else { host }
	host_header := if port == default_port { host_base } else { '${host_base}:${port}' }
	return PinnedImageTarget{
		scheme:      scheme
		host:        host
		port:        port
		host_header: host_header
		request_uri: uri
		pinned_ip:   pinned_ip
		is_v6:       pinned_v6
	}
}

fn validate_http_image_url(url string) ! {
	_ := parse_pinned_image_target(url)!
}

struct PinnedImageResponse {
	status_code    int
	content_type   string
	content_length i64
	location       string
	body           []u8
}

fn read_http_image_response_zero_copy(mut r io.Reader, max_body_bytes int, deadline_ns i64) !PinnedImageResponse {
	max_hdr := 65536
	mut hdr_buf := []u8{cap: 4096}
	mut chunk := [8192]u8{}
	mut hdr_end := -1
	for hdr_end < 0 {
		if time.sys_mono_now() >= deadline_ns {
			return error('image URL header read deadline exceeded')
		}
		if hdr_buf.len >= max_hdr {
			return error('image URL response header exceeds 64 KiB limit')
		}
		rem := max_hdr - hdr_buf.len
		want := if rem < chunk.len { rem } else { chunk.len }
		n := r.read(mut chunk[..want]) or {
			if err is io.Eof {
				break
			}
			emsg := err.msg().to_lower()
			if emsg.contains('eof') || emsg.contains('closed') {
				break
			}
			return err
		}
		if n <= 0 {
			break
		}
		start_scan := if hdr_buf.len >= 3 { hdr_buf.len - 3 } else { 0 }
		hdr_buf << chunk[..n]
		for i := start_scan; i + 3 < hdr_buf.len; i++ {
			if hdr_buf[i] == `\r` && hdr_buf[i + 1] == `\n` && hdr_buf[i + 2] == `\r`
				&& hdr_buf[i + 3] == `\n` {
				hdr_end = i + 4
				break
			}
		}
	}
	if hdr_end < 0 {
		return error('image URL returned empty or incomplete HTTP header')
	}
	hdr_text := hdr_buf[..hdr_end - 4].bytestr()
	lines := hdr_text.split('\r\n')
	if lines.len == 0 || has_header_ctl_byte(lines[0]) {
		return error('image URL returned missing or unsafe status line')
	}
	status_code := parse_strict_http_status_line(lines[0])!
	mut ct := 'application/octet-stream'
	mut cl := i64(-1)
	mut has_cl := false
	mut has_te := false
	mut is_chunked := false
	mut loc := ''
	for i := 1; i < lines.len; i++ {
		ln := lines[i]
		if has_header_ctl_byte(ln) {
			return error('image URL response header contains control bytes')
		}
		colon := ln.index(':') or { continue }
		k := ln[..colon].trim_space().to_lower()
		v := ln[colon + 1..].trim_space()
		match k {
			'content-type' {
				ct = v
			}
			'content-length' {
				parsed_cl := parse_strict_content_length(v)!
				if has_cl && parsed_cl != cl {
					return error('image URL returned conflicting Content-Length headers')
				}
				cl = parsed_cl
				has_cl = true
			}
			'transfer-encoding' {
				has_te = true
				te_low := v.to_lower()
				if te_low == 'chunked' {
					is_chunked = true
				} else {
					return error('image URL returned unsupported Transfer-Encoding')
				}
			}
			'location' {
				loc = v
			}
			else {}
		}
	}
	if has_te && has_cl {
		return error('image URL returned both Transfer-Encoding and Content-Length headers')
	}
	if has_cl && cl > i64(max_body_bytes) {
		return error('image URL Content-Length exceeds ${max_body_bytes} byte limit (${cl} bytes)')
	}
	initial := if hdr_end < hdr_buf.len { hdr_buf[hdr_end..] } else { []u8{} }
	if has_te && is_chunked && status_code !in [301, 302, 303, 307, 308] {
		body := decode_chunked_body_capped(mut r, initial, max_body_bytes, deadline_ns)!
		return PinnedImageResponse{
			status_code:    status_code
			content_type:   ct
			content_length: i64(body.len)
			location:       loc
			body:           body
		}
	}
	// Move any already-read body bytes directly into a single body buffer (zero full-body copies).
	mut body := []u8{cap: if has_cl && cl <= i64(max_body_bytes) { int(cl) } else { 16384 }}
	if initial.len > 0 {
		if initial.len > max_body_bytes {
			return error('image URL body exceeds ${max_body_bytes} byte limit')
		}
		body << initial
	}
	if status_code !in [301, 302, 303, 307, 308] {
		for {
			if has_cl && i64(body.len) >= cl {
				break
			}
			if time.sys_mono_now() >= deadline_ns {
				return error('image URL response read deadline exceeded')
			}
			rem := max_body_bytes - body.len
			want := if rem <= 0 { 1 } else if rem < chunk.len { rem } else { chunk.len }
			n := r.read(mut chunk[..want]) or {
				if err is io.Eof {
					break
				}
				emsg := err.msg().to_lower()
				if emsg.contains('eof') || emsg.contains('closed') {
					break
				}
				return err
			}
			if n <= 0 {
				break
			}
			if rem <= 0 {
				return error('image URL response exceeds ${max_body_bytes} byte limit')
			}
			body << chunk[..n]
		}
	}
	return PinnedImageResponse{
		status_code:    status_code
		content_type:   ct
		content_length: cl
		location:       loc
		body:           body
	}
}

// fetch_image_url_pinned resolves DNS once, validates every returned IP, and connects
// directly to the pinned IP literal to eliminate DNS-rebinding TOCTOU while preserving
// the Host header and TLS SNI/certificate validation.
fn fetch_image_url_pinned(raw_url string, timeout time.Duration, max_body_bytes int) !PinnedImageResponse {
	target := parse_pinned_image_target(raw_url)!
	dial_addr := if target.is_v6 {
		'[${target.pinned_ip}]:${target.port}'
	} else {
		'${target.pinned_ip}:${target.port}'
	}
	deadline := time.now().add(timeout)
	deadline_ns := time.sys_mono_now() + i64(timeout)
	mut conn := net.dial_tcp_with_deadline(dial_addr, deadline)!
	defer {
		conn.close() or {
			eprintln('[vision_fetch] WARN: conn.close failed: ${err}')
		}
	}
	conn.set_read_timeout(timeout)
	conn.set_write_timeout(timeout)
	mut req_sb := strings.new_builder(256)
	req_sb.write_string('GET ${target.request_uri} HTTP/1.1\r\n')
	req_sb.write_string('Host: ${target.host_header}\r\n')
	req_sb.write_string('Accept-Encoding: identity\r\n')
	req_sb.write_string('Connection: close\r\n\r\n')
	req_bytes := req_sb.str().bytes()
	if target.scheme == 'https' {
		mut ssl_conn := ssl.new_ssl_conn(validate: true)!
		defer {
			ssl_conn.shutdown() or {
				eprintln('[vision_fetch] WARN: ssl_conn.shutdown failed: ${err}')
			}
		}
		ssl_conn.connect(mut conn, target.host)!
		ssl_conn.write(req_bytes)!
		return read_http_image_response_zero_copy(mut ssl_conn, max_body_bytes, deadline_ns)
	}
	conn.write(req_bytes)!
	return read_http_image_response_zero_copy(mut conn, max_body_bytes, deadline_ns)
}

pub fn fetch_image_bytes(url string) !(string, []u8) {
	trimmed := url.trim_space()
	lower := trimmed.to_lower()
	if lower.starts_with('http://') || lower.starts_with('https://') {
		mut cur_url := trimmed
		max_redirects := 5
		for hop := 0; hop <= max_redirects; hop++ {
			resp := fetch_image_url_pinned(cur_url, 15 * time.second, max_http_image_bytes) or {
				return error('failed to fetch image URL (${redact_url_for_log(cur_url)}): ${err}')
			}
			if resp.status_code in [301, 302, 303, 307, 308] {
				if hop == max_redirects {
					return error('image URL exceeded maximum redirect hops (${max_redirects})')
				}
				if resp.location.len == 0 {
					return error('image URL returned HTTP ${resp.status_code} without Location header')
				}
				next_url := resolve_redirect_url(cur_url, resp.location)
				// Block HTTPS -> HTTP downgrades, non-http(s) schemes, control bytes, and SSRF targets.
				validate_outbound_redirect(cur_url, next_url)!
				validate_http_image_url(next_url)!
				cur_url = next_url
				continue
			}
			if resp.status_code < 200 || resp.status_code >= 300 {
				return error('image URL returned HTTP ${resp.status_code} (${redact_url_for_log(cur_url)})')
			}
			if resp.body.len == 0 {
				return error('image URL returned empty body')
			}
			if resp.body.len > max_http_image_bytes {
				return error('image URL body exceeds 32 MiB limit (${resp.body.len} bytes)')
			}
			mime := resp.content_type.all_before(';').trim_space().to_lower()
			return mime, resp.body
		}
		return error('image URL redirect loop exhausted')
	}
	if lower.starts_with('es-sha256:') {
		return error('es-sha256 reference requires MultimodalCache lookup; cannot fetch raw bytes')
	}
	if lower.starts_with('data:') {
		return decode_data_url_image(trimmed)
	}
	if lower.contains('://') || lower.starts_with('file:') || lower.starts_with('ftp:')
		|| lower.starts_with('gopher:') {
		return error('unsupported image URL scheme: ${trimmed}')
	}
	return decode_data_url_image(trimmed)
}

