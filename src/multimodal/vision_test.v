// Multimodal vision core: LRU cache, PNG/JPEG/WebP/EXIF decoding, Qwen smart
// resize, 2D RoPE, SSRF/RFC1918 guards, alpha compositing, video framing.
module multimodal

import cuda
import encoding.base64
import loader
import math
import os
import stbi

fn test_multimodal_cache_lru_and_overwrite_accounting() {
	mut cache := new_multimodal_cache(ImagePatchConfig{
		enabled:         true
		sysmem_cache_mb: 1 // 1 MiB
	})
	half_mb := u64(512 * 1024)
	cache.insert_image(1, 10, unsafe { nil }, half_mb)
	cache.insert_image(2, 20, unsafe { nil }, half_mb)
	assert cache.used_bytes == 2 * half_mb
	assert cache.get_image_tokens(1) != none
	assert cache.get_image_tokens(2) != none

	// Overwrite key 1 with smaller size -> used_bytes must subtract old size!
	cache.insert_image(1, 15, unsafe { nil }, 1024)
	assert cache.used_bytes == half_mb + 1024

	// Inserting 600 KiB must evict LRU key 2 cleanly.
	cache.insert_image(3, 30, unsafe { nil }, u64(600 * 1024))
	assert cache.get_image_tokens(2) == none
	assert cache.get_image_tokens(1) != none
	assert cache.get_image_tokens(3) != none
	assert cache.used_bytes == 1024 + u64(600 * 1024)
}

fn decode_image_bytes_for_test(mime string, raw []u8, fallback_w int, fallback_h int) !DecodedImage {
	return decode_image_bytes_with_stream(mime, raw, fallback_w, fallback_h, cuda.Stream(unsafe { nil }))
}

fn test_multimodal_cache_embeds_hit_and_lru() {
	mut cache := new_multimodal_cache(ImagePatchConfig{
		enabled:         true
		sysmem_cache_mb: 1 // 1 MiB = 524288 u16s
	})
	tok1 := EncodedImageTokens{
		embeds_f16:  []u16{len: 300000, init: u16(0x3C00)}
		num_tokens:  100
		hidden_size: 3000
		grid_t:      1
		grid_h:      20
		grid_w:      20
		img_hash:    101
	}
	tok2 := EncodedImageTokens{
		embeds_f16:  []u16{len: 200000, init: u16(0x4000)}
		num_tokens:  100
		hidden_size: 2000
		grid_t:      1
		grid_h:      20
		grid_w:      20
		img_hash:    202
	}
	tok3 := EncodedImageTokens{
		embeds_f16:  []u16{len: 200000, init: u16(0x4200)}
		num_tokens:  100
		hidden_size: 2000
		grid_t:      1
		grid_h:      20
		grid_w:      20
		img_hash:    303
	}

	cache.insert_embeds(101, tok1)
	cache.insert_embeds(202, tok2)
	assert cache.used_bytes == u64(500000) * 2

	// Touch 101 via get_embeds so 202 becomes LRU
	got1 := cache.get_embeds(101) or {
		assert false, 'expected cache hit for 101'
		return
	}
	assert got1.num_tokens == 100
	assert got1.embeds_f16[0] == u16(0x3C00)

	// Insert tok3 (400 KB) -> must evict LRU 202 and keep 101 (600 KB) + 303 (400 KB) <= 1 MiB
	cache.insert_embeds(303, tok3)
	assert cache.get_embeds(202) == none
	assert cache.get_embeds(101) != none
	got3 := cache.get_embeds(303) or {
		assert false, 'expected cache hit for 303'
		return
	}
	assert got3.embeds_f16[0] == u16(0x4200)
	assert cache.used_bytes == u64(300000 + 200000) * 2
}

fn test_real_png_and_jpeg_decode_via_stbi() {
	w := 16
	h := 12
	mut rgb := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			rgb[off] = u8(40 + x * 10)
			rgb[off + 1] = u8(30 + y * 15)
			rgb[off + 2] = u8(180)
		}
	}

	tmp_dir := os.temp_dir()
	png_path := os.join_path(tmp_dir, 'es_v1_test_real.png')
	jpg_path := os.join_path(tmp_dir, 'es_v1_test_real.jpg')
	defer {
		os.rm(png_path) or {}
		os.rm(jpg_path) or {}
	}

	stbi.stbi_write_png(png_path, w, h, 3, rgb.data, w * 3) or {
		assert false, 'stbi_write_png failed: ${err}'
		return
	}
	stbi.stbi_write_jpg(jpg_path, w, h, 3, rgb.data, 95) or {
		assert false, 'stbi_write_jpg failed: ${err}'
		return
	}

	png_bytes := os.read_bytes(png_path) or {
		assert false, 'read png failed: ${err}'
		return
	}
	jpg_bytes := os.read_bytes(jpg_path) or {
		assert false, 'read jpg failed: ${err}'
		return
	}

	// Real PNG decode (lossless -> exact pixel match)
	png_url := 'data:image/png;base64,' + base64.encode(png_bytes)
	pmime, praw := decode_data_url_image(png_url) or {
		assert false, 'decode_data_url_image png failed: ${err}'
		return
	}
	pimg := decode_image_bytes_for_test(pmime, praw, 0, 0) or {
		assert false, 'decode_image_bytes png failed: ${err}'
		return
	}
	assert pimg.width == w
	assert pimg.height == h
	assert pimg.channels == 3
	assert pimg.rgb.len == w * h * 3
	for i := 0; i < rgb.len; i++ {
		assert pimg.rgb[i] == rgb[i]
	}

	// Real JPEG decode (lossy -> close pixel match)
	jimg := decode_image_bytes_for_test('image/jpeg', jpg_bytes, 0, 0) or {
		assert false, 'decode_image_bytes jpeg failed: ${err}'
		return
	}
	assert jimg.width == w
	assert jimg.height == h
	assert jimg.channels == 3
	assert jimg.rgb.len == w * h * 3
	mut max_diff := 0
	for i := 0; i < rgb.len; i++ {
		d := if jimg.rgb[i] > rgb[i] {
			int(jimg.rgb[i]) - int(rgb[i])
		} else {
			int(rgb[i]) - int(jimg.rgb[i])
		}
		if d > max_diff {
			max_diff = d
		}
	}
	assert max_diff <= 16

	// Corrupted PNG and truncated JPEG must still fail cleanly
	bad_png := [
		u8(0x89),
		0x50,
		0x4E,
		0x47,
		0x0D,
		0x0A,
		0x1A,
		0x0A,
		0xFF,
		0xFF,
		0xFF,
		0xFF,
		`I`,
		`H`,
		`D`,
		`R`,
	]
	if _ := decode_image_bytes_for_test('image/png', bad_png, 0, 0) {
		assert false, 'expected error for corrupted PNG'
	}
	bad_jpg := [u8(0xFF), 0xD8, 0xFF, 0xC0, 0x00, 0x02]
	if _ := decode_image_bytes_for_test('image/jpeg', bad_jpg, 0, 0) {
		assert false, 'expected error for truncated JPEG'
	}
}

fn test_qwen2_smart_resize() {
	// Standard 640x480 with factor=32
	h1, w1 := qwen2_smart_resize(480, 640, 32, 65536, 1048576) or {
		assert false, 'smart_resize 480x640 failed: ${err}'
		return
	}
	assert h1 % 32 == 0 && w1 % 32 == 0
	assert h1 * w1 >= 65536 && h1 * w1 <= 1048576
	assert h1 == 480 && w1 == 640

	// Tiny icon 8x8 -> clamped up to >= factor without error
	h2, w2 := qwen2_smart_resize(8, 8, 32, 1024, 1048576) or {
		assert false, 'smart_resize tiny icon failed: ${err}'
		return
	}
	assert h2 >= 32 && w2 >= 32
	assert h2 % 32 == 0 && w2 % 32 == 0

	// Oversized 4096x2048 -> scaled down <= max_pixels
	h3, w3 := qwen2_smart_resize(2048, 4096, 32, 65536, 1048576) or {
		assert false, 'smart_resize oversized failed: ${err}'
		return
	}
	assert h3 % 32 == 0 && w3 % 32 == 0
	assert h3 * w3 <= 1048576
	assert w3 > h3

	// Extreme aspect ratio > 200:1 must error
	if _, _ := qwen2_smart_resize(32, 10000, 32, 65536, 1048576) {
		assert false, 'expected aspect ratio error'
	}
}

fn test_preprocess_qwen3_vl_image_invariants() {
	// 64x64 image with 4 distinct 32x32 quadrants -> grid_h=4, grid_w=4, merge=2 -> 2x2 blocks of 2x2 patches
	w := 64
	h := 64
	mut rgb := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			// Top-left: (255, 0, 0), Top-right: (0, 255, 0), Bottom-left: (0, 0, 255), Bottom-right: (128, 128, 128)
			if y < 32 && x < 32 {
				rgb[off] = 255
			} else if y < 32 && x >= 32 {
				rgb[off + 1] = 255
			} else if y >= 32 && x < 32 {
				rgb[off + 2] = 255
			} else {
				rgb[off] = 128
				rgb[off + 1] = 128
				rgb[off + 2] = 128
			}
		}
	}
	img := DecodedImage{
		mime:     'image/raw-rgb'
		width:    w
		height:   h
		channels: 3
		rgb:      rgb
	}
	mut vcfg := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          1024
		max_pixels:          1048576
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}

	patches, gt, gh, gw := preprocess_qwen3_vl_image(img, vcfg) or { panic(err.msg()) }
	assert gt == 1
	assert gh == 4
	assert gw == 4
	patch_dim := 3 * 2 * 16 * 16 // 1536
	assert patches.len == gt * gh * gw * patch_dim

	// Block (bh=0, bw=0) = rows 0..3 (top-left quadrant, red=(255,0,0) -> norm=(+1,-1,-1))
	// Channel 0 spans [0..512), Channel 1 spans [512..1024), Channel 2 spans [1024..1536)
	assert math.abs(f16_bits_to_f32(patches[0 * patch_dim + 0]) - 1.0) < 1e-3
	assert math.abs(f16_bits_to_f32(patches[0 * patch_dim + 512]) - (-1.0)) < 1e-3
	assert math.abs(f16_bits_to_f32(patches[0 * patch_dim + 1024]) - (-1.0)) < 1e-3

	// Block (bh=0, bw=1) = rows 4..7 (top-right quadrant, green=(0,255,0) -> norm=(-1,+1,-1))
	assert math.abs(f16_bits_to_f32(patches[4 * patch_dim + 0]) - (-1.0)) < 1e-3
	assert math.abs(f16_bits_to_f32(patches[4 * patch_dim + 512]) - 1.0) < 1e-3
	assert math.abs(f16_bits_to_f32(patches[4 * patch_dim + 1024]) - (-1.0)) < 1e-3

	// Block (bh=1, bw=0) = rows 8..11 (bottom-left quadrant, blue=(0,0,255) -> norm=(-1,-1,+1))
	assert math.abs(f16_bits_to_f32(patches[8 * patch_dim + 0]) - (-1.0)) < 1e-3
	assert math.abs(f16_bits_to_f32(patches[8 * patch_dim + 512]) - (-1.0)) < 1e-3
	assert math.abs(f16_bits_to_f32(patches[8 * patch_dim + 1024]) - 1.0) < 1e-3
}

fn test_fast_pos_embed_interpolate_and_rope_2d_grid() {
	// 4x4 pos_embed table (num_pos_emb = 16, hidden_size = 2):
	// emb[r, c, 0] = r, emb[r, c, 1] = c (linear function -> bilinear interp is EXACT!)
	side := 4
	hidden := 2
	mut table := []f32{len: side * side * hidden}
	for r := 0; r < side; r++ {
		for c := 0; c < side; c++ {
			table[(r * side + c) * hidden + 0] = f32(r)
			table[(r * side + c) * hidden + 1] = f32(c)
		}
	}

	// Interpolate to grid_h=4, grid_w=4, merge=2 -> exact coordinates in spatial-merge order
	pos_f16 := fast_pos_embed_interpolate(table, side * side, hidden, 2, 1, 4, 4)
	assert pos_f16.len == 16 * hidden
	// Token 0: (bh=0, bw=0, mh=0, mw=0) -> (y=0, x=0)
	assert math.abs(f16_bits_to_f32(pos_f16[0 * hidden + 0]) - 0.0) < 1e-3
	assert math.abs(f16_bits_to_f32(pos_f16[0 * hidden + 1]) - 0.0) < 1e-3
	// Token 3: (bh=0, bw=0, mh=1, mw=1) -> (y=1, x=1)
	assert math.abs(f16_bits_to_f32(pos_f16[3 * hidden + 0]) - 1.0) < 1e-3
	assert math.abs(f16_bits_to_f32(pos_f16[3 * hidden + 1]) - 1.0) < 1e-3
	// Token 4: (bh=0, bw=1, mh=0, mw=0) -> (y=0, x=2)
	assert math.abs(f16_bits_to_f32(pos_f16[4 * hidden + 0]) - 0.0) < 1e-3
	assert math.abs(f16_bits_to_f32(pos_f16[4 * hidden + 1]) - 2.0) < 1e-3
	// Token 15: (bh=1, bw=1, mh=1, mw=1) -> (y=3, x=3)
	assert math.abs(f16_bits_to_f32(pos_f16[15 * hidden + 0]) - 3.0) < 1e-3
	assert math.abs(f16_bits_to_f32(pos_f16[15 * hidden + 1]) - 3.0) < 1e-3

	// 2D RoPE grid for head_dim=72 (dim=36, half_dim=18)
	grid := qwen2_position_embedding_grid_2d(1, 4, 4, 72, 2, 10000.0)
	assert grid.len == 16 * 36
	// Token 0 -> (y=0, x=0): all angles 0
	for k := 0; k < 36; k++ {
		assert grid[k] == 0.0
	}
	// Token 4 -> (y=0, x=2): first 18 are 0, angle[18] = 2 * 1.0 = 2.0
	assert grid[4 * 36 + 0] == 0.0
	assert math.abs(grid[4 * 36 + 18] - 2.0) < 1e-5
	// Token 15 -> (y=3, x=3): angle[0] = 3.0, angle[18] = 3.0
	assert math.abs(grid[15 * 36 + 0] - 3.0) < 1e-5
	assert math.abs(grid[15 * 36 + 18] - 3.0) < 1e-5
}

fn test_ssrf_url_rejection() {
	blocked := [
		'http://127.0.0.1/x.png',
		'http://127.0.0.1:8080/secret.png',
		'https://localhost/img.jpg',
		'http://169.254.169.254/latest/meta-data/',
		'http://0.0.0.0/a.png',
		'http://[::1]/a.png',
		'file:///etc/passwd',
		'ftp://example.com/a.png',
	]
	for u in blocked {
		if _, _ := fetch_image_bytes(u) {
			assert false, 'expected SSRF/scheme rejection for ${u}'
		}
	}
}

fn test_estimate_image_tokens_from_url_header_only() {
	w := 640
	h := 480
	rgb := []u8{len: w * h * 3, init: u8(120)}
	tmp_dir := os.temp_dir()
	png_path := os.join_path(tmp_dir, 'es_v1_test_est_tokens.png')
	defer {
		os.rm(png_path) or {}
	}
	stbi.stbi_write_png(png_path, w, h, 3, rgb.data, w * 3) or {
		assert false, 'stbi_write_png failed: ${err}'
		return
	}
	png_bytes := os.read_bytes(png_path) or {
		assert false, 'read png failed: ${err}'
		return
	}
	data_url := 'data:image/png;base64,' + base64.encode(png_bytes)
	vcfg := VisionModelConfig{
		patch_size:         16
		spatial_merge_size: 2
		min_pixels:         65536
		max_pixels:         1048576
	}
	toks := estimate_image_tokens_from_url(data_url, vcfg) or {
		assert false, 'estimate_image_tokens_from_url failed: ${err}'
		return
	}
	// 640x480 with patch=16, merge=2 -> factor=32 -> gh=30, gw=40 -> (30/2)*(40/2)+2 = 302
	assert toks == 302
}

fn build_exif_app1_segment(orientation u16, little_endian bool) []u8 {
	mut seg := []u8{}
	// APP1 marker
	seg << u8(0xFF)
	seg << u8(0xE1)
	// Payload: "Exif\0\0" (6) + TIFF header (8) + IFD0 count (2) + 1 entry (12) + next IFD (4) = 32 bytes
	// Segment length = 2 + 32 = 34
	seg << u8(0x00)
	seg << u8(34)
	seg << `E`
	seg << `x`
	seg << `i`
	seg << `f`
	seg << u8(0)
	seg << u8(0)
	if little_endian {
		seg << `I`
		seg << `I`
		seg << u8(0x2A)
		seg << u8(0x00)
		// IFD0 offset = 8
		seg << u8(0x08)
		seg << u8(0x00)
		seg << u8(0x00)
		seg << u8(0x00)
		// 1 entry
		seg << u8(0x01)
		seg << u8(0x00)
		// Tag 0x0112 (Orientation)
		seg << u8(0x12)
		seg << u8(0x01)
		// Type SHORT (3)
		seg << u8(0x03)
		seg << u8(0x00)
		// Count = 1
		seg << u8(0x01)
		seg << u8(0x00)
		seg << u8(0x00)
		seg << u8(0x00)
		// Value
		seg << u8(orientation & 0xFF)
		seg << u8((orientation >> 8) & 0xFF)
		seg << u8(0x00)
		seg << u8(0x00)
	} else {
		seg << `M`
		seg << `M`
		seg << u8(0x00)
		seg << u8(0x2A)
		// IFD0 offset = 8
		seg << u8(0x00)
		seg << u8(0x00)
		seg << u8(0x00)
		seg << u8(0x08)
		// 1 entry
		seg << u8(0x00)
		seg << u8(0x01)
		// Tag 0x0112 (Orientation)
		seg << u8(0x01)
		seg << u8(0x12)
		// Type SHORT (3)
		seg << u8(0x00)
		seg << u8(0x03)
		// Count = 1
		seg << u8(0x00)
		seg << u8(0x00)
		seg << u8(0x00)
		seg << u8(0x01)
		// Value
		seg << u8((orientation >> 8) & 0xFF)
		seg << u8(orientation & 0xFF)
		seg << u8(0x00)
		seg << u8(0x00)
	}
	// Next IFD offset = 0
	seg << u8(0)
	seg << u8(0)
	seg << u8(0)
	seg << u8(0)
	return seg
}

fn test_exif_orientation_parse_and_transforms() {
	// Parse all 1..8 orientations in both little-endian (II) and big-endian (MM) TIFF headers
	for orient := u16(1); orient <= 8; orient++ {
		for le in [true, false] {
			mut fake_jpg := [u8(0xFF), 0xD8]
			fake_jpg << build_exif_app1_segment(orient, le)
			fake_jpg << u8(0xFF)
			fake_jpg << u8(0xD9)
			assert parse_jpeg_exif_orientation(fake_jpg) == int(orient)
		}
	}
	// Non-JPEG returns 1
	assert parse_jpeg_exif_orientation([u8(0x89), 0x50, 0x4E, 0x47]) == 1

	// Asymmetric 3x2 image with unique pixel IDs:
	// row 0: [A=(10,0,0), B=(20,0,0), C=(30,0,0)]
	// row 1: [D=(40,0,0), E=(50,0,0), F=(60,0,0)]
	img := DecodedImage{
		mime:     'image/raw-rgb'
		width:    3
		height:   2
		channels: 3
		rgb:      [
			u8(10),
			0,
			0,
			u8(20),
			0,
			0,
			u8(30),
			0,
			0,
			u8(40),
			0,
			0,
			u8(50),
			0,
			0,
			u8(60),
			0,
			0,
		]
	}

	// flip_h: row 0 = [C, B, A], row 1 = [F, E, D]
	fh := flip_h(img)
	assert fh.width == 3 && fh.height == 2
	assert fh.rgb[0] == 30 && fh.rgb[3] == 20 && fh.rgb[6] == 10
	assert fh.rgb[9] == 60 && fh.rgb[12] == 50 && fh.rgb[15] == 40

	// rotate_90_cw -> 2x3:
	// row 0: [D, A], row 1: [E, B], row 2: [F, C]
	r90 := rotate_90_cw(img)
	assert r90.width == 2 && r90.height == 3
	assert r90.rgb[0] == 40 && r90.rgb[3] == 10
	assert r90.rgb[6] == 50 && r90.rgb[9] == 20
	assert r90.rgb[12] == 60 && r90.rgb[15] == 30

	// rotate_180 -> 3x2:
	// row 0: [F, E, D], row 1: [C, B, A]
	r180 := rotate_180(img)
	assert r180.width == 3 && r180.height == 2
	assert r180.rgb[0] == 60 && r180.rgb[3] == 50 && r180.rgb[6] == 40
	assert r180.rgb[9] == 30 && r180.rgb[12] == 20 && r180.rgb[15] == 10

	// rotate_270_cw -> 2x3:
	// row 0: [C, F], row 1: [B, E], row 2: [A, D]
	r270 := rotate_270_cw(img)
	assert r270.width == 2 && r270.height == 3
	assert r270.rgb[0] == 30 && r270.rgb[3] == 60
	assert r270.rgb[6] == 20 && r270.rgb[9] == 50
	assert r270.rgb[12] == 10 && r270.rgb[15] == 40

	// 4x rotate_90_cw == identity
	rt := rotate_90_cw(rotate_90_cw(rotate_90_cw(rotate_90_cw(img))))
	assert rt.width == img.width && rt.height == img.height && rt.rgb == img.rgb

	// End-to-end EXIF auto-rotation on a real JPEG (16x8 with Orientation=6 -> 8x16)
	w := 16
	h := 8
	rgb := []u8{len: w * h * 3, init: u8(90)}
	tmp_path := os.join_path(os.temp_dir(), 'es_v1_test_exif_rot6.jpg')
	defer {
		os.rm(tmp_path) or {}
	}
	stbi.stbi_write_jpg(tmp_path, w, h, 3, rgb.data, 90) or {
		assert false, 'stbi_write_jpg failed: ${err}'
		return
	}
	jpg_bytes := os.read_bytes(tmp_path) or {
		assert false, 'read jpg failed: ${err}'
		return
	}
	// Inject EXIF APP1 Orientation=6 right after SOI (FF D8)
	mut exif_jpg := []u8{cap: jpg_bytes.len + 36}
	exif_jpg << jpg_bytes[0]
	exif_jpg << jpg_bytes[1]
	exif_jpg << build_exif_app1_segment(6, true)
	exif_jpg << jpg_bytes[2..]

	decoded := decode_image_bytes_for_test('image/jpeg', exif_jpg, 0, 0) or {
		assert false, 'decode_image_bytes exif jpeg failed: ${err}'
		return
	}
	assert decoded.width == h
	assert decoded.height == w
	// Probe g_nvjpeg.available cleanly without error
	_ = g_nvjpeg.available
}

fn test_image_synthetic_token_ids_collision_resistance() {
	hash_a := fnv1a_hash_bytes('image-payload-alpha'.bytes())
	hash_b := fnv1a_hash_bytes('image-payload-beta'.bytes())
	assert hash_a != hash_b

	ids_a1 := image_synthetic_token_ids(hash_a, 256)
	ids_a2 := image_synthetic_token_ids(hash_a, 256)
	ids_b := image_synthetic_token_ids(hash_b, 256)

	assert ids_a1.len == 256
	// Deterministic for identical image hash (enables 0.0 ms prefix-cache reuse)
	assert ids_a1 == ids_a2

	mut seen := map[u32]bool{}
	for id in ids_a1 {
		assert (id & u32(0x80000000)) != 0
		assert id !in seen
		seen[id] = true
	}
	for id in ids_b {
		assert (id & u32(0x80000000)) != 0
		assert id !in seen
		seen[id] = true
	}
	assert seen.len == 512
}

fn test_encode_video_frames_gpu_metadata_and_framing() {
	// Create 3 distinct tiny PNG frames as data URLs -> 2 temporal pairs (0+1, 2+2)
	mut urls := []string{}
	mut raw_hashes := []u64{}
	for f := 0; f < 3; f++ {
		mut rgb := []u8{len: 32 * 32 * 3, init: u8(40 + f * 60)}
		p := os.join_path(os.temp_dir(), 'es_v1_test_vid_f${f}.png')
		defer {
			os.rm(p) or {}
		}
		stbi.stbi_write_png(p, 32, 32, 3, rgb.data, 32 * 3) or {
			assert false, 'stbi_write_png failed: ${err}'
			return
		}
		bytes := os.read_bytes(p) or {
			assert false, 'read png failed: ${err}'
			return
		}
		raw_hashes << fnv1a_hash_bytes(bytes)
		urls << 'data:image/png;base64,' + base64.encode(bytes)
	}

	// Verify temporal frame-pair preprocessing places frame A in slot 0 and frame B in slot 1
	img_a := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(255)}
	}
	img_b := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(0)}
	}
	vcfg := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          1024
		max_pixels:          1048576
	}
	pair_patches, gt, gh, gw := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, vcfg) or {
		assert false, 'preprocess_qwen3_vl_frame_pair_strict failed: ${err}'
		return
	}
	assert gt == 1 && gh == 2 && gw == 2
	// Channel 0, t_slot=0 (offset 0) should be +1.0 (white); t_slot=1 (offset 256) should be -1.0 (black)
	assert math.abs(f16_bits_to_f32(pair_patches[0]) - 1.0) < 1e-3
	assert math.abs(f16_bits_to_f32(pair_patches[256]) - (-1.0)) < 1e-3

	// Pre-populate VisionEncoder cache for the 2 frame pairs to exercise encode_video_frames_gpu framing in CPU test
	mut ve := VisionEncoder{
		vcfg:  vcfg
		cache: new_multimodal_cache(ImagePatchConfig{
			enabled:         true
			sysmem_cache_mb: 16
		})
	}
	pair0_hash := video_pair_hash(raw_hashes[0], raw_hashes[1])
	pair1_hash := video_pair_hash(raw_hashes[2], raw_hashes[2])
	ve.cache.insert_embeds(pair0_hash, EncodedImageTokens{
		embeds_f16:  []u16{len: 16, init: u16(0x3C00)}
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      4
		grid_w:      4
		img_hash:    pair0_hash
	})
	ve.cache.insert_embeds(pair1_hash, EncodedImageTokens{
		embeds_f16:  []u16{len: 16, init: u16(0x4000)}
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      4
		grid_w:      4
		img_hash:    pair1_hash
	})

	vid := ve.encode_video_frames_gpu(urls, 2.0) or {
		assert false, 'encode_video_frames_gpu failed: ${err}'
		return
	}
	assert vid.frames.len == 2
	assert vid.total_tokens == 8
	assert vid.video_token_id == 248057
	assert vid.timestamps_sec.len == 2
	assert math.abs(vid.timestamps_sec[0] - 0.0) < 1e-5
	assert math.abs(vid.timestamps_sec[1] - 1.0) < 1e-5
	assert vid.timestamp_tags == ['<0.0 s>', '<1.0 s>']
}

fn test_webp_magic_fail_closed_and_no_raw_rgb_fallback() {
	// Corrupt RIFF....WEBP header must NEVER fall through to raw RGB static noise
	corrupt_webp := [u8(`R`), `I`, `F`, `F`, 0x10, 0x00, 0x00, 0x00, `W`, `E`, `B`, `P`, 0x00,
		0x00, 0x00, 0x00]
	assert has_encoded_image_magic(corrupt_webp)
	if _ := decode_image_bytes_for_test('image/webp', corrupt_webp, 0, 0) {
		assert false, 'corrupt WebP must fail closed instead of falling back to raw RGB'
	}

	// Real valid 2x2 lossless VP8L WebP: [(255,0,0), (0,255,0), (0,0,255), (255,255,255)]
	valid_webp := [
		u8(0x52),
		0x49,
		0x46,
		0x46,
		0x2c,
		0x00,
		0x00,
		0x00,
		0x57,
		0x45,
		0x42,
		0x50,
		0x56,
		0x50,
		0x38,
		0x4c,
		0x1f,
		0x00,
		0x00,
		0x00,
		0x2f,
		0x01,
		0x40,
		0x00,
		0x00,
		0x1f,
		0x20,
		0x10,
		0x48,
		0xde,
		0x1f,
		0x3a,
		0x8d,
		0xf9,
		0x17,
		0x10,
		0x14,
		0xfc,
		0x1f,
		0xdd,
		0xfc,
		0x47,
		0x64,
		0x0f,
		0xe0,
		0x06,
		0x0c,
		0x11,
		0xfd,
		0x0f,
		0x01,
		0x00,
	]
	assert has_encoded_image_magic(valid_webp)
	img := decode_image_bytes_for_test('image/webp', valid_webp, 0, 0) or {
		assert false, 'decode_image_bytes valid lossless WebP failed: ${err}'
		return
	}
	assert img.width == 2 && img.height == 2 && img.channels == 3
	assert img.rgb == [
		u8(255),
		0,
		0,
		0,
		255,
		0,
		0,
		0,
		255,
		255,
		255,
		255,
	]
}

fn test_video_container_detection_and_ffmpeg_decode() {
	mp4_hdr := [u8(0x00), 0x00, 0x00, 0x18, `f`, `t`, `y`, `p`, `i`, `s`, `o`, `m`]
	webm_hdr := [u8(0x1A), 0x45, 0xDF, 0xA3, 0x01, 0x00, 0x00, 0x00]
	avi_hdr := [u8(`R`), `I`, `F`, `F`, 0x20, 0x00, 0x00, 0x00, `A`, `V`, `I`, ` `]
	gif_hdr := [u8(`G`), `I`, `F`, `8`, `9`, `a`, 0x01, 0x00]
	png_hdr := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
	jpg_hdr := [u8(0xFF), 0xD8, 0xFF, 0xE0, 0x00, 0x10, `J`, `F`]
	webp_hdr := [u8(`R`), `I`, `F`, `F`, 0x10, 0x00, 0x00, 0x00, `W`, `E`, `B`, `P`]

	assert is_video_container('', mp4_hdr)
	assert is_video_container('', webm_hdr)
	assert is_video_container('', avi_hdr)
	assert is_video_container('', gif_hdr)
	assert is_video_container('video/mp4', []u8{})
	assert !is_video_container('image/png', png_hdr)
	assert !is_video_container('image/jpeg', jpg_hdr)
	assert !is_video_container('image/webp', webp_hdr)

	// Corrupt MP4 must always fail closed
	if _, _ := extract_video_container_frames_with_fps('video/mp4', mp4_hdr, 2.0, 8) {
		assert false, 'corrupt MP4 must fail closed'
	}

	// When ffmpeg is installed, synthesize a real 2s 64x64 MP4 and verify multi-frame RGB decode
	if ffmpeg_bin := find_ffmpeg_executable() {
		tmp_mp4 := os.join_path(os.temp_dir(), 'esv_test_synth_video.mp4')
		defer {
			os.rm(tmp_mp4) or {}
		}
		mut proc := os.new_process(ffmpeg_bin)
		proc.set_args([
			'-y',
			'-nostdin',
			'-hide_banner',
			'-loglevel',
			'error',
			'-f',
			'lavfi',
			'-i',
			'testsrc=duration=2:size=64x64:rate=4',
			'-pix_fmt',
			'yuv420p',
			tmp_mp4,
		])
		proc.run()
		proc.wait()
		rc := proc.code
		proc.close()
		if rc == 0 {
			mp4_bytes := os.read_bytes(tmp_mp4) or {
				assert false, 'read synth mp4 failed: ${err}'
				return
			}
			frames, _ := extract_video_container_frames_with_fps('video/mp4', mp4_bytes, 2.0, 8) or {
				assert false, 'extract_video_container_frames failed: ${err}'
				return
			}
			assert frames.len >= 3
			assert frames[0].width == 64 && frames[0].height == 64 && frames[0].channels == 3
			assert frames[0].rgb.len == 64 * 64 * 3
		}
	}
}

fn test_rgba_transparent_png_composited_on_white() {
	w := 8
	h := 8
	mut rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			if x == 3 && y >= 2 && y <= 5 {
				// Dark opaque foreground stroke: (10, 10, 10, 255)
				rgba[off] = 10
				rgba[off + 1] = 10
				rgba[off + 2] = 10
				rgba[off + 3] = 255
			} else if x == 5 && y == 4 {
				// 50% alpha test pixel: (10, 20, 30, 128)
				rgba[off] = 10
				rgba[off + 1] = 20
				rgba[off + 2] = 30
				rgba[off + 3] = 128
			} else {
				// Fully transparent black background: (0, 0, 0, 0)
				rgba[off] = 0
				rgba[off + 1] = 0
				rgba[off + 2] = 0
				rgba[off + 3] = 0
			}
		}
	}

	tmp_path := os.join_path(os.temp_dir(), 'es_v1_test_rgba_alpha_white.png')
	defer {
		os.rm(tmp_path) or {}
	}
	stbi.stbi_write_png(tmp_path, w, h, 4, rgba.data, w * 4) or {
		assert false, 'stbi_write_png (RGBA) failed: ${err}'
		return
	}
	png_bytes := os.read_bytes(tmp_path) or {
		assert false, 'read rgba png failed: ${err}'
		return
	}

	decoded := decode_image_bytes_for_test('image/png', png_bytes, 0, 0) or {
		assert false, 'decode_image_bytes (RGBA PNG) failed: ${err}'
		return
	}
	assert decoded.width == w && decoded.height == h && decoded.channels == 3
	assert decoded.rgb.len == w * h * 3

	// Transparent (0, 0, 0, 0) background MUST become (255, 255, 255) white (NOT black-on-black!)
	bg_off := (0 * w + 0) * 3
	assert decoded.rgb[bg_off] == 255
	assert decoded.rgb[bg_off + 1] == 255
	assert decoded.rgb[bg_off + 2] == 255

	// Opaque dark foreground (10, 10, 10, 255) MUST stay (10, 10, 10)
	for y := 2; y <= 5; y++ {
		fg_off := (y * w + 3) * 3
		assert decoded.rgb[fg_off] == 10
		assert decoded.rgb[fg_off + 1] == 10
		assert decoded.rgb[fg_off + 2] == 10
	}

	// 50% alpha (10, 20, 30, 128) on white: u8((src_c * 128 + 255 * 127 + 127) / 255)
	half_off := (4 * w + 5) * 3
	assert decoded.rgb[half_off] == u8((10 * 128 + 255 * 127 + 127) / 255)
	assert decoded.rgb[half_off + 1] == u8((20 * 128 + 255 * 127 + 127) / 255)
	assert decoded.rgb[half_off + 2] == u8((30 * 128 + 255 * 127 + 127) / 255)
}

fn test_alpha_on_white_compositing_math_and_webp() {
	// Exhaustive spot-check of composite_rgba_ptr_on_white across alpha=0, 64, 128, 192, 255
	rgba := [
		u8(0),
		0,
		0,
		0, // transparent black -> (255, 255, 255)
		u8(10),
		20,
		30,
		128, // 50% alpha -> (132, 137, 142)
		u8(10),
		10,
		10,
		255, // opaque dark -> (10, 10, 10)
		u8(200),
		100,
		50,
		64, // 25% alpha
		u8(40),
		80,
		160,
		192, // 75% alpha
	]
	out := composite_rgba_ptr_on_white(rgba.data, 5)
	assert out.len == 15
	for i := 0; i < 5; i++ {
		a := int(rgba[i * 4 + 3])
		for c := 0; c < 3; c++ {
			expected := u8((int(rgba[i * 4 + c]) * a + 255 * (255 - a) + 127) / 255)
			assert out[i * 3 + c] == expected
		}
	}
	assert out[0] == 255 && out[1] == 255 && out[2] == 255
	assert out[3] == 132 && out[4] == 137 && out[5] == 142
	assert out[6] == 10 && out[7] == 10 && out[8] == 10

	// When libwebp is available, verify WebPDecodeRGBA path on valid opaque WebP
	if g_webp.available {
		valid_webp := [
			u8(0x52),
			0x49,
			0x46,
			0x46,
			0x2c,
			0x00,
			0x00,
			0x00,
			0x57,
			0x45,
			0x42,
			0x50,
			0x56,
			0x50,
			0x38,
			0x4c,
			0x1f,
			0x00,
			0x00,
			0x00,
			0x2f,
			0x01,
			0x40,
			0x00,
			0x00,
			0x1f,
			0x20,
			0x10,
			0x48,
			0xde,
			0x1f,
			0x3a,
			0x8d,
			0xf9,
			0x17,
			0x10,
			0x14,
			0xfc,
			0x1f,
			0xdd,
			0xfc,
			0x47,
			0x64,
			0x0f,
			0xe0,
			0x06,
			0x0c,
			0x11,
			0xfd,
			0x0f,
			0x01,
			0x00,
		]
		img := decode_image_bytes_for_test('image/webp', valid_webp, 0, 0) or {
			assert false, 'decode_image_bytes valid WebP via RGBA path failed: ${err}'
			return
		}
		assert img.width == 2 && img.height == 2 && img.channels == 3
		assert img.rgb == [
			u8(255),
			0,
			0,
			0,
			255,
			0,
			0,
			0,
			255,
			255,
			255,
			255,
		]
	}
}

fn test_visionv3_salt_collision_resistance() {
	hash_img := fnv1a_hash_bytes('vision-v3-salt-proof-image'.bytes())
	ids_v3 := image_synthetic_token_ids(hash_img, 128)
	assert ids_v3.len == 128

	// Compute legacy V2-salted ("VISIONV2" = 0x564953494F4E5632) and unsalted IDs for the same hash
	mut v2_ids := []u32{len: 128}
	mut unsalted_ids := []u32{len: 128}
	for i := 0; i < 128; i++ {
		mut z2 := (hash_img ^ u64(0x564953494F4E5632)) ^ (u64(i + 1) * u64(0x9E3779B97F4A7C15))
		z2 = (z2 ^ (z2 >> 30)) * u64(0xBF58476D1CE4E5B9)
		z2 = (z2 ^ (z2 >> 27)) * u64(0x94D049BB133111EB)
		z2 = z2 ^ (z2 >> 31)
		v2_ids[i] = u32(0x80000000) | u32(z2 & u64(0x7FFFFFFF))

		mut z0 := hash_img ^ (u64(i + 1) * u64(0x9E3779B97F4A7C15))
		z0 = (z0 ^ (z0 >> 30)) * u64(0xBF58476D1CE4E5B9)
		z0 = (z0 ^ (z0 >> 27)) * u64(0x94D049BB133111EB)
		z0 = z0 ^ (z0 >> 31)
		unsalted_ids[i] = u32(0x80000000) | u32(z0 & u64(0x7FFFFFFF))
	}

	mut all_seen := map[u32]bool{}
	for i := 0; i < 128; i++ {
		assert (ids_v3[i] & u32(0x80000000)) != 0
		assert ids_v3[i] != v2_ids[i]
		assert ids_v3[i] != unsalted_ids[i]
		assert ids_v3[i] !in all_seen
		all_seen[ids_v3[i]] = true
	}
	assert all_seen.len == 128
}

fn test_bicubic_downsample_thin_1px_stroke_preservation() {
	src_w := 64
	src_h := 64
	v_lines := [9, 27, 45]
	h_lines := [11, 31, 49]

	mut rgb := []u8{len: src_w * src_h * 3}
	for x in v_lines {
		for y := 0; y < src_h; y++ {
			off := (y * src_w + x) * 3
			rgb[off] = 255
			rgb[off + 1] = 255
			rgb[off + 2] = 255
		}
	}
	for y in h_lines {
		for x := 0; x < src_w; x++ {
			off := (y * src_w + x) * 3
			rgb[off] = 255
			rgb[off + 1] = 255
			rgb[off + 2] = 255
		}
	}
	img := DecodedImage{
		mime:     'image/raw-rgb'
		width:    src_w
		height:   src_h
		channels: 3
		rgb:      rgb
	}

	// Identity fast path
	same := resize_rgb_bicubic(img, src_h, src_w)
	assert same.width == src_w && same.height == src_h && same.rgb == img.rgb

	// 2x downsample (64x64 -> 32x32) and 4x downsample (64x64 -> 16x16)
	for scale in [2, 4] {
		dst_w := src_w / scale
		dst_h := src_h / scale
		down := resize_rgb_bicubic(img, dst_h, dst_w)
		assert down.width == dst_w && down.height == dst_h && down.rgb.len == dst_w * dst_h * 3

		// Every vertical 1px line must preserve non-zero stroke energy at its mapped x
		for vx in v_lines {
			dx := vx / scale
			mut col_max := 0
			mut col_sum := 0
			for y := 0; y < dst_h; y++ {
				// Avoid intersection rows when checking pure vertical stroke energy
				off := (y * dst_w + dx) * 3
				v := int(down.rgb[off])
				if v > col_max {
					col_max = v
				}
				col_sum += v
			}
			assert col_max >= 30, 'vertical 1px stroke at x=${vx} lost on ${scale}x bicubic downsample (col_max=${col_max})'
			assert col_sum > 0
		}

		// Every horizontal 1px line must preserve non-zero stroke energy at its mapped y
		for hy in h_lines {
			dy := hy / scale
			mut row_max := 0
			mut row_sum := 0
			for x := 0; x < dst_w; x++ {
				off := (dy * dst_w + x) * 3
				v := int(down.rgb[off])
				if v > row_max {
					row_max = v
				}
				row_sum += v
			}
			assert row_max >= 30, 'horizontal 1px stroke at y=${hy} lost on ${scale}x bicubic downsample (row_max=${row_max})'
			assert row_sum > 0
		}
	}

	// Constant-color preservation (weight normalization check)
	mut solid_rgb := []u8{len: 32 * 32 * 3}
	for i := 0; i < 32 * 32; i++ {
		solid_rgb[i * 3] = 73
		solid_rgb[i * 3 + 1] = 141
		solid_rgb[i * 3 + 2] = 219
	}
	solid := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      solid_rgb
	}
	solid_down := resize_rgb_bicubic(solid, 16, 16)
	for i := 0; i < 16 * 16; i++ {
		assert solid_down.rgb[i * 3] == 73
		assert solid_down.rgb[i * 3 + 1] == 141
		assert solid_down.rgb[i * 3 + 2] == 219
	}
}

fn test_ssrf_rfc1918_ipv6_mapped_and_base64_ceiling() {
	// Private / reserved IPv4, IPv6, ULA, CGNAT, link-local, and IPv4-mapped IPv6 MUST be blocked.
	private_ips := [
		'0.0.0.0',
		'0.1.2.3',
		'10.0.0.1',
		'10.255.255.254',
		'100.64.0.1',
		'100.127.255.254',
		'127.0.0.1',
		'127.1.2.3',
		'169.254.169.254',
		'172.16.0.1',
		'172.31.255.254',
		'192.168.0.1',
		'192.168.1.100',
		'224.0.0.1',
		'::',
		'::1',
		'fc00::1',
		'fd12:3456:789a::1',
		'fe80::1',
		'fe80::1%eth0',
		'::ffff:127.0.0.1',
		'::ffff:10.0.0.1',
		'::ffff:172.16.0.1',
		'::ffff:192.168.1.1',
		'::ffff:169.254.169.254',
		'[::ffff:127.0.0.1]',
		'[::ffff:10.0.0.1]',
	]
	for ip in private_ips {
		assert is_private_or_reserved_ip(ip), 'expected private/reserved IP blocked: ${ip}'
	}

	// Negative control: public routable IPs MUST NOT be classified as private/reserved.
	public_ips := [
		'1.1.1.1',
		'8.8.8.8',
		'172.15.255.254',
		'172.32.0.1',
		'100.63.255.254',
		'100.128.0.1',
		'2606:4700:4700::1111',
		'::ffff:8.8.8.8',
	]
	for ip in public_ips {
		assert !is_private_or_reserved_ip(ip), 'unexpectedly blocked public IP: ${ip}'
	}

	// End-to-end URL rejection on RFC1918, CGNAT, ULA, and IPv4-mapped IPv6.
	ssrf_urls := [
		'http://10.0.0.1/internal.png',
		'http://172.16.0.5/internal.png',
		'http://192.168.1.1/admin.png',
		'http://100.64.0.1/cgnat.png',
		'http://[::ffff:127.0.0.1]/loopback.png',
		'http://[::ffff:10.0.0.1]/rfc1918.png',
		'http://[fc00::1]/ula.png',
		'http://[fe80::1]/ll.png',
	]
	for u in ssrf_urls {
		if _, _ := fetch_image_bytes(u) {
			assert false, 'SSRF URL must be rejected: ${u}'
		}
	}

	// Redirect URL resolution helper preserves scheme/origin and blocks private targets.
	redir := resolve_redirect_url('https://example.com/a/b.png', 'http://169.254.169.254/latest/meta-data/')
	assert redir == 'http://169.254.169.254/latest/meta-data/'
	if _ := validate_http_image_url(redir) {
		assert false, 'redirect to metadata IP must fail validation'
	}

	// Pre-alloc base64 decoded-size ceiling rejects > 32 MiB payload without full decode.
	oversized_len := (max_http_image_bytes / 3 + 64) * 4
	oversized_b64 := 'data:image/png;base64,' + 'A'.repeat(oversized_len)
	if _, _ := decode_data_url_image(oversized_b64) {
		assert false, 'oversized base64 data URL must be rejected before decode'
	}
}

fn test_video_hls_m3u8_concat_rejected_and_posix_spawn_timeout() {
	// Sabotage proof: HLS/M3U8 and ffconcat playlists MUST be rejected even with video/mp4 MIME.
	hls_payload := '#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:10.0,\nfile:///etc/passwd\n'.bytes()
	if _, _ := sniff_video_container_demuxer(hls_payload) {
		assert false, 'HLS/M3U8 playlist must be rejected by magic sniffer'
	}
	if _, _ := extract_video_container_frames_with_fps('video/mp4', hls_payload, 2.0, 4) {
		assert false, 'HLS/M3U8 playlist must be rejected by extract_video_container_frames'
	}

	concat_payload := "ffconcat version 1.0\nfile '/etc/passwd'\n".bytes()
	if _, _ := sniff_video_container_demuxer(concat_payload) {
		assert false, 'ffconcat playlist must be rejected by magic sniffer'
	}
	if _, _ := extract_video_container_frames_with_fps('video/mp4', concat_payload, 2.0, 4) {
		assert false, 'ffconcat playlist must be rejected by extract_video_container_frames'
	}

	// Allowed container magic bytes map to exact demuxer + format_whitelist.
	mp4_d, _ := sniff_video_container_demuxer([u8(0), 0, 0, 0x18, `f`, `t`, `y`, `p`, `i`, `s`,
		`o`, `m`]) or {
		assert false, 'MP4 magic failed: ${err}'
		return
	}
	assert mp4_d == 'mov'
	mkv_d, _ := sniff_video_container_demuxer([u8(0x1A), 0x45, 0xDF, 0xA3, 0x01, 0x00, 0x00, 0x00]) or {
		assert false, 'MKV magic failed: ${err}'
		return
	}
	assert mkv_d == 'matroska'
	avi_d, _ := sniff_video_container_demuxer([u8(`R`), `I`, `F`, `F`, 0x20, 0, 0, 0, `A`, `V`,
		`I`, ` `]) or {
		assert false, 'AVI magic failed: ${err}'
		return
	}
	assert avi_d == 'avi'
	ogg_d, _ := sniff_video_container_demuxer([u8(`O`), `g`, `g`, `S`, 0, 2, 0, 0]) or {
		assert false, 'Ogg magic failed: ${err}'
		return
	}
	assert ogg_d == 'ogg'
	ts_d, _ := sniff_video_container_demuxer([u8(0x47), 0x40, 0x00, 0x10, 0, 0, 0, 0]) or {
		assert false, 'MPEG-TS magic failed: ${err}'
		return
	}
	assert ts_d == 'mpegts'

	// posix_spawnp timeout + SIGKILL enforcement (busy loop, zero sleep).
	if _, _, _ := run_process_posix_spawn_stdout('/bin/sh', ['-c', 'while true; do :; done'], 120, 4096) {
		assert false, 'expected posix_spawnp deadline timeout + SIGKILL on hanging child'
	}
}

fn test_media_placeholder_sanitization_and_role_guard() {
	// Benign text is preserved verbatim.
	assert sanitize_media_placeholders('Hello world! 2 < 3 and |> ok') == 'Hello world! 2 < 3 and |> ok'

	// Client-injected media markers (single, multiple, nested, malformed) are neutralized.
	s1 := sanitize_media_placeholders('before <|esv_media_0|> middle <|esv_media_12|> after')
	assert !s1.contains('<|esv_media_')
	assert s1 == 'before  middle  after'

	s2 := sanitize_media_placeholders('nested <|esv_media_<|esv_media_0|>1|> end')
	assert !s2.contains('<|esv_media_')

	s3 := sanitize_media_placeholders('partial <|esv_media_abc|>')
	assert !s3.contains('<|esv_media_')

	// Role guard allows only `user` role.
	validate_media_role('user') or {
		assert false, 'user role must be allowed: ${err}'
	}
	validate_media_role('  User ') or {
		assert false, 'case-insensitive user role must be allowed: ${err}'
	}
	for bad_role in ['system', 'assistant', 'tool', 'developer', ''] {
		if _ := validate_media_role(bad_role) {
			assert false, 'visual attachment must be rejected for role: ${bad_role}'
		}
	}
}

fn test_is_native_bf16_vision_tensor_and_set_device_weights() {
	// Positive: Pixtral/NemoChonk native BF16 vision prefixes.
	for name in [
		'vision_encoder.patch_conv.weight',
		'vision_encoder.transformer.layers.0.attention.wq.weight',
		'patch_merger.merging_layer.weight',
		'vision_language_adapter.w_in.weight',
		'pre_mm_projector_norm.weight',
	] {
		assert loader.is_native_bf16_vision_tensor(name), 'expected true for ${name}'
	}
	// Negative: LLM and Qwen3-VL FP16 vision tensors must still be converted.
	for name in [
		'model.layers.0.mlp.gate_proj.weight',
		'model.visual.blocks.0.norm1.weight',
		'visual.patch_embed.proj.weight',
		'vision_tower.encoder.layers.0.weight',
		'embed_tokens.weight',
		'',
	] {
		assert !loader.is_native_bf16_vision_tensor(name), 'expected false for ${name}'
	}

	// Build a minimal Pixtral manifest (native BF16 + one F16 guard tensor).
	pix_manifest := loader.ModelManifest{
		shards: [
			loader.SafetensorsFile{
				path:    'dummy_pix.safetensors'
				tensors: {
					'vision_encoder.patch_conv.weight': loader.TensorMeta{
						name:   'vision_encoder.patch_conv.weight'
						dtype:  'BF16'
						length: 16
					}
					'pre_mm_projector_norm.weight':     loader.TensorMeta{
						name:   'pre_mm_projector_norm.weight'
						dtype:  'F16'
						length: 16
					}
					'model.layers.0.weight':            loader.TensorMeta{
						name:   'model.layers.0.weight'
						dtype:  'BF16'
						length: 16
					}
				}
			},
		]
	}
	pix_vidx := build_vision_tensor_index(pix_manifest)
	mut pix_ve := new_vision_encoder('', pix_manifest, pix_vidx, 128, 0)
	assert pix_ve.vcfg.is_pixtral
	sentinel_conv := voidptr(u64(0x1000))
	sentinel_norm := voidptr(u64(0x2000))
	sentinel_llm := voidptr(u64(0x3000))
	pix_ve.set_device_weights({
		'vision_encoder.patch_conv.weight': sentinel_conv
		'pre_mm_projector_norm.weight':     sentinel_norm
		'model.layers.0.weight':            sentinel_llm
		'vision_encoder.nil_tensor.weight': unsafe { nil }
	})
	assert pix_ve.device_ptrs.len == 2
	assert 'model.layers.0.weight' !in pix_ve.device_ptrs
	assert 'vision_encoder.nil_tensor.weight' !in pix_ve.device_ptrs
	assert pix_ve.pinned_bf16_ptr('vision_encoder.patch_conv.weight') == sentinel_conv
	// Dtype mismatch guard: F16 tensor must never enter BF16 kernel via pinned_bf16_ptr.
	assert pix_ve.pinned_bf16_ptr('pre_mm_projector_norm.weight') == unsafe { nil }
	// Cross-family guard: Pixtral BF16 tensor must never enter FP16 kernel.
	assert pix_ve.pinned_f16_ptr('vision_encoder.patch_conv.weight') == unsafe { nil }
	// Non-owned pointers must be safe on close().
	pix_ve.close()
	assert (pix_ve.device_ptrs['vision_encoder.patch_conv.weight'] or { unsafe { nil } }) == sentinel_conv

	// Build a minimal Qwen3-VL manifest (FP16/BF16 converted to FP16 + one F32 guard tensor).
	qw_manifest := loader.ModelManifest{
		shards: [
			loader.SafetensorsFile{
				path:    'dummy_qw.safetensors'
				tensors: {
					'model.visual.patch_embed.proj.weight': loader.TensorMeta{
						name:   'model.visual.patch_embed.proj.weight'
						dtype:  'F16'
						length: 16
					}
					'model.visual.blocks.0.norm1.weight':   loader.TensorMeta{
						name:   'model.visual.blocks.0.norm1.weight'
						dtype:  'BF16'
						length: 16
					}
					'model.visual.blocks.0.norm1.bias':     loader.TensorMeta{
						name:   'model.visual.blocks.0.norm1.bias'
						dtype:  'F32'
						length: 32
					}
				}
			},
		]
	}
	qw_vidx := build_vision_tensor_index(qw_manifest)
	mut qw_ve := new_vision_encoder('', qw_manifest, qw_vidx, 128, 0)
	assert !qw_ve.vcfg.is_pixtral
	sentinel_proj := voidptr(u64(0x4000))
	sentinel_n1w := voidptr(u64(0x5000))
	sentinel_n1b := voidptr(u64(0x6000))
	qw_ve.set_device_weights({
		'model.visual.patch_embed.proj.weight': sentinel_proj
		'model.visual.blocks.0.norm1.weight':   sentinel_n1w
		'model.visual.blocks.0.norm1.bias':     sentinel_n1b
	})
	assert qw_ve.pinned_f16_ptr('model.visual.patch_embed.proj.weight') == sentinel_proj
	assert qw_ve.pinned_f16_ptr('model.visual.blocks.0.norm1.weight') == sentinel_n1w
	// F32 tensor in arena is not FP16 bits -> must fall back.
	assert qw_ve.pinned_f16_ptr('model.visual.blocks.0.norm1.bias') == unsafe { nil }
	assert qw_ve.pinned_bf16_ptr('model.visual.blocks.0.norm1.weight') == unsafe { nil }
	qw_ve.close()
}
