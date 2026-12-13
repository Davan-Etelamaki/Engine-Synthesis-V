module multimodal

import compress.zlib
import encoding.base64
import encoding.binary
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
	assert cache.has_image(1)
	assert cache.has_image(2)

	// Overwrite key 1 with smaller size -> used_bytes must subtract old size!
	cache.insert_image(1, 15, unsafe { nil }, 1024)
	assert cache.used_bytes == half_mb + 1024

	// Inserting 600 KiB must evict LRU key 2 cleanly.
	cache.insert_image(3, 30, unsafe { nil }, u64(600 * 1024))
	assert !cache.has_image(2)
	assert cache.has_image(1)
	assert cache.has_image(3)
	assert cache.used_bytes == 1024 + u64(600 * 1024)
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
	pimg := decode_image_bytes(pmime, praw, 0, 0) or {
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
	jimg := decode_image_bytes('image/jpeg', jpg_bytes, 0, 0) or {
		assert false, 'decode_image_bytes jpeg failed: ${err}'
		return
	}
	assert jimg.width == w
	assert jimg.height == h
	assert jimg.channels == 3
	assert jimg.rgb.len == w * h * 3
	mut max_diff := 0
	for i := 0; i < rgb.len; i++ {
		d := if jimg.rgb[i] > rgb[i] { int(jimg.rgb[i]) - int(rgb[i]) } else { int(rgb[i]) - int(jimg.rgb[i]) }
		if d > max_diff {
			max_diff = d
		}
	}
	assert max_diff <= 16

	// Corrupted PNG and truncated JPEG must still fail cleanly
	bad_png := [
		u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
		0xFF, 0xFF, 0xFF, 0xFF, `I`, `H`, `D`, `R`,
	]
	if _ := decode_image_bytes('image/png', bad_png, 0, 0) {
		assert false, 'expected error for corrupted PNG'
	}
	bad_jpg := [u8(0xFF), 0xD8, 0xFF, 0xC0, 0x00, 0x02]
	if _ := decode_image_bytes('image/jpeg', bad_jpg, 0, 0) {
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
			u8(10), 0, 0, u8(20), 0, 0, u8(30), 0, 0,
			u8(40), 0, 0, u8(50), 0, 0, u8(60), 0, 0,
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

	decoded := decode_image_bytes('image/jpeg', exif_jpg, 0, 0) or {
		assert false, 'decode_image_bytes exif jpeg failed: ${err}'
		return
	}
	assert decoded.width == h
	assert decoded.height == w
	// Probe nvjpeg_available() cleanly without error
	_ = nvjpeg_available()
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
	pair_patches, gt, gh, gw := preprocess_qwen3_vl_frame_pair(img_a, img_b, vcfg)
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
	corrupt_webp := [u8(`R`), `I`, `F`, `F`, 0x10, 0x00, 0x00, 0x00, `W`, `E`, `B`, `P`, 0x00, 0x00, 0x00, 0x00]
	assert has_encoded_image_magic(corrupt_webp)
	if _ := decode_image_bytes('image/webp', corrupt_webp, 0, 0) {
		assert false, 'corrupt WebP must fail closed instead of falling back to raw RGB'
	}

	// Real valid 2x2 lossless VP8L WebP: [(255,0,0), (0,255,0), (0,0,255), (255,255,255)]
	valid_webp := [
		u8(0x52), 0x49, 0x46, 0x46, 0x2c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50,
		0x56, 0x50, 0x38, 0x4c, 0x1f, 0x00, 0x00, 0x00, 0x2f, 0x01, 0x40, 0x00,
		0x00, 0x1f, 0x20, 0x10, 0x48, 0xde, 0x1f, 0x3a, 0x8d, 0xf9, 0x17, 0x10,
		0x14, 0xfc, 0x1f, 0xdd, 0xfc, 0x47, 0x64, 0x0f, 0xe0, 0x06, 0x0c, 0x11,
		0xfd, 0x0f, 0x01, 0x00,
	]
	assert has_encoded_image_magic(valid_webp)
	img := decode_image_bytes('image/webp', valid_webp, 0, 0) or {
		assert false, 'decode_image_bytes valid lossless WebP failed: ${err}'
		return
	}
	assert img.width == 2 && img.height == 2 && img.channels == 3
	assert img.rgb == [
		u8(255), 0, 0,
		0, 255, 0,
		0, 0, 255,
		255, 255, 255,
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
	if _ := extract_video_container_frames('video/mp4', mp4_hdr, 2.0, 8) {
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
			'-y', '-nostdin', '-hide_banner', '-loglevel', 'error',
			'-f', 'lavfi', '-i', 'testsrc=duration=2:size=64x64:rate=4',
			'-pix_fmt', 'yuv420p', tmp_mp4,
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
			frames := extract_video_container_frames('video/mp4', mp4_bytes, 2.0, 8) or {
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

	decoded := decode_image_bytes('image/png', png_bytes, 0, 0) or {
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
		u8(0), 0, 0, 0, // transparent black -> (255, 255, 255)
		u8(10), 20, 30, 128, // 50% alpha -> (132, 137, 142)
		u8(10), 10, 10, 255, // opaque dark -> (10, 10, 10)
		u8(200), 100, 50, 64, // 25% alpha
		u8(40), 80, 160, 192, // 75% alpha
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
	if webp_available() {
		valid_webp := [
			u8(0x52), 0x49, 0x46, 0x46, 0x2c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50,
			0x56, 0x50, 0x38, 0x4c, 0x1f, 0x00, 0x00, 0x00, 0x2f, 0x01, 0x40, 0x00,
			0x00, 0x1f, 0x20, 0x10, 0x48, 0xde, 0x1f, 0x3a, 0x8d, 0xf9, 0x17, 0x10,
			0x14, 0xfc, 0x1f, 0xdd, 0xfc, 0x47, 0x64, 0x0f, 0xe0, 0x06, 0x0c, 0x11,
			0xfd, 0x0f, 0x01, 0x00,
		]
		img := decode_image_bytes('image/webp', valid_webp, 0, 0) or {
			assert false, 'decode_image_bytes valid WebP via RGBA path failed: ${err}'
			return
		}
		assert img.width == 2 && img.height == 2 && img.channels == 3
		assert img.rgb == [
			u8(255), 0, 0,
			0, 255, 0,
			0, 0, 255,
			255, 255, 255,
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
	if _ := extract_video_container_frames('video/mp4', hls_payload, 2.0, 4) {
		assert false, 'HLS/M3U8 playlist must be rejected by extract_video_container_frames'
	}

	concat_payload := "ffconcat version 1.0\nfile '/etc/passwd'\n".bytes()
	if _, _ := sniff_video_container_demuxer(concat_payload) {
		assert false, 'ffconcat playlist must be rejected by magic sniffer'
	}
	if _ := extract_video_container_frames('video/mp4', concat_payload, 2.0, 4) {
		assert false, 'ffconcat playlist must be rejected by extract_video_container_frames'
	}

	// Allowed container magic bytes map to exact demuxer + format_whitelist.
	mp4_d, _ := sniff_video_container_demuxer([u8(0), 0, 0, 0x18, `f`, `t`, `y`, `p`, `i`, `s`, `o`, `m`]) or {
		assert false, 'MP4 magic failed: ${err}'
		return
	}
	assert mp4_d == 'mov'
	mkv_d, _ := sniff_video_container_demuxer([u8(0x1A), 0x45, 0xDF, 0xA3, 0x01, 0x00, 0x00, 0x00]) or {
		assert false, 'MKV magic failed: ${err}'
		return
	}
	assert mkv_d == 'matroska'
	avi_d, _ := sniff_video_container_demuxer([u8(`R`), `I`, `F`, `F`, 0x20, 0, 0, 0, `A`, `V`, `I`, ` `]) or {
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
	if _, _ := run_process_posix_spawn('/bin/sh', ['-c', 'while true; do :; done'], 120) {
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

fn test_d2_04_rgb24_pipe_ffprobe_adaptive_fps_and_3d_video_lru_cache() {
	// 1. ffprobe parser logic correctness (fractional fps, N/A stream duration fallback to format duration)
	probe_text := 'width=1920\nheight=1080\nr_frame_rate=30000/1001\nduration=N/A\nduration=120.500000\n'
	pinfo := parse_ffprobe_output(probe_text) or {
		assert false, 'parse_ffprobe_output failed: ${err}'
		return
	}
	assert pinfo.width == 1920 && pinfo.height == 1080
	assert math.abs(pinfo.duration_sec - 120.5) < 1e-6
	assert math.abs(pinfo.fps - (30000.0 / 1001.0)) < 1e-4

	// Adversarial ffprobe outputs must fail closed
	for bad_probe in ['', 'width=0\nheight=64\n', 'width=99999\nheight=64\n', 'width=10000\nheight=10000\n'] {
		if _ := parse_ffprobe_output(bad_probe) {
			assert false, 'expected parse_ffprobe_output rejection for: ${bad_probe}'
		}
	}

	// 2. Adaptive FPS capping math + invariants
	// Short video (4s * 2fps = 8 <= 32): requested fps preserved
	assert math.abs(compute_adaptive_video_fps(2.0, 4.0, 32) - 2.0) < 1e-5
	// Long video (60s * 2fps = 120 > 32): capped to 32/60 so total frames <= max_frames across full duration
	cap_fps := compute_adaptive_video_fps(2.0, 60.0, 32)
	assert math.abs(f64(cap_fps) - (32.0 / 60.0)) < 1e-4
	assert math.abs(f64(cap_fps) * 60.0 - 32.0) < 1e-2
	// Extreme duration floors at 0.05 fps (never 0 or NaN)
	assert math.abs(compute_adaptive_video_fps(2.0, 10000.0, 32) - 0.05) < 1e-5

	// 3. Adversarial posix_spawnp stdout cap + timeout SIGKILL sabotage proofs
	// Stdout overflow (> 1024 bytes) MUST SIGKILL child and return error
	if _, _, _ := run_process_posix_spawn_stdout('/bin/sh', ['-c', 'dd if=/dev/zero bs=4096 count=16 2>/dev/null'], 5000, 1024) {
		assert false, 'expected SIGKILL error when child stdout exceeds max_stdout_bytes'
	}
	// Timeout enforcement on busy loop (zero sleep)
	if _, _, _ := run_process_posix_spawn_stdout('/bin/sh', ['-c', 'while true; do :; done'], 120, 4096) {
		assert false, 'expected timeout SIGKILL on hanging child in run_process_posix_spawn_stdout'
	}
	// Wave-1 D2-01 security preservation: playlist smuggling still rejected
	if _, _ := extract_video_container_frames_with_fps('video/mp4', '#EXTM3U\nfile:///etc/passwd\n'.bytes(), 2.0, 4) {
		assert false, 'HLS playlist must remain rejected after RGB24 pipe upgrade'
	}

	// 4. 3D temporal-patch LRU video cache accounting & eviction invariant
	mut cache := new_multimodal_cache(ImagePatchConfig{
		enabled:         true
		sysmem_cache_mb: 1 // 1 MiB = 524,288 u16s
	})
	mk_vid := fn (n_u16 int, tag u16) EncodedVideoTokens {
		return EncodedVideoTokens{
			frames:         [
				EncodedImageTokens{
					embeds_f16:  []u16{len: n_u16, init: tag}
					num_tokens:  8
					hidden_size: 8
					grid_t:      1
					grid_h:      4
					grid_w:      4
					img_hash:    u64(tag)
				},
			]
			timestamps_sec: [f32(0.0)]
			total_tokens:   8
			video_token_id: 248057
			timestamp_tags: ['<0.0 s>']
		}
	}
	v1 := mk_vid(300000, u16(0x3C00)) // 600 KB
	v2 := mk_vid(200000, u16(0x4000)) // 400 KB
	v3 := mk_vid(200000, u16(0x4200)) // 400 KB
	cache.insert_video_embeds(1001, v1)
	cache.insert_video_embeds(2002, v2)
	assert cache.used_bytes == u64(500000) * 2
	// Touch 1001 so 2002 becomes LRU
	got_v1 := cache.get_video_embeds(1001) or {
		assert false, 'expected 3D video cache hit for 1001'
		return
	}
	assert got_v1.frames[0].embeds_f16[0] == u16(0x3C00)
	// Insert v3 (400 KB) -> must evict LRU 2002 and retain 1001 + 3003
	cache.insert_video_embeds(3003, v3)
	assert !cache.has_video(2002)
	assert cache.has_video(1001)
	assert cache.has_video(3003)
	assert cache.used_bytes == u64(300000 + 200000) * 2

	// 5. Real end-to-end zero-temp-PNG RGB24 pipe + ffprobe adaptive FPS + 3D cache hit
	if ffmpeg_bin := find_ffmpeg_executable() {
		tmp_mp4 := os.join_path(os.temp_dir(), 'esv_test_d2_04_adaptive.mp4')
		defer {
			os.rm(tmp_mp4) or {}
		}
		mut proc := os.new_process(ffmpeg_bin)
		proc.set_args([
			'-y', '-nostdin', '-hide_banner', '-loglevel', 'error',
			'-f', 'lavfi', '-i', 'testsrc=duration=6:size=32x24:rate=4',
			'-pix_fmt', 'yuv420p', tmp_mp4,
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
			// Request 4 fps over 6s (= 24 frames) with max_frames=6 -> adaptive FPS must cap to ~1.0 fps
			frames, eff_fps := extract_video_container_frames_with_fps('video/mp4', mp4_bytes, 4.0, 6) or {
				assert false, 'extract_video_container_frames_with_fps failed: ${err}'
				return
			}
			assert eff_fps <= 1.05 && eff_fps >= 0.85, 'expected adaptive fps ~1.0, got ${eff_fps}'
			assert frames.len >= 4 && frames.len <= 6
			assert frames[0].mime == 'image/raw-rgb'
			assert frames[0].width == 32 && frames[0].height == 24 && frames[0].channels == 3
			assert frames[0].rgb.len == 32 * 24 * 3

			// Verify container-level 3D LRU cache hit inside encode_video_frames_gpu (zero CUDA needed on hit)
			mut ve := VisionEncoder{
				vcfg:  VisionModelConfig{}
				cache: new_multimodal_cache(ImagePatchConfig{
					enabled:         true
					sysmem_cache_mb: 16
				})
			}
			vid_hash := video_container_hash(mp4_bytes, 2.0, 32)
			ve.cache.insert_video_embeds(vid_hash, mk_vid(16, u16(0x4400)))
			mp4_url := 'data:video/mp4;base64,' + base64.encode(mp4_bytes)
			hit := ve.encode_video_frames_gpu([mp4_url], 2.0) or {
				assert false, 'expected 3D video cache hit in encode_video_frames_gpu: ${err}'
				return
			}
			assert hit.total_tokens == 8
			assert hit.frames[0].embeds_f16[0] == u16(0x4400)
		}
	}
}

fn test_content_sha256_refs_and_leave_out_oldest_eviction() {
	// 1. Exact SHA-256 test vector & ref parser
	hello_sha := compute_image_sha256_hex('hello'.bytes())
	assert hello_sha == '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'
	ref_upper := 'ES-SHA256:' + hello_sha.to_upper()
	parsed := parse_content_sha256_ref(ref_upper) or {
		assert false, 'expected valid es-sha256 ref parse'
		return
	}
	assert parsed == hello_sha
	assert is_content_sha256_ref(ref_upper)

	// Adversarial bogus hash-only refs MUST be rejected
	bogus_refs := [
		'es-sha256:',
		'es-sha256:abc123',
		'es-sha256:' + hello_sha[..63],
		'es-sha256:' + hello_sha + '0',
		'es-sha256:' + 'g'.repeat(64),
		'sha256:' + hello_sha,
	]
	for bad in bogus_refs {
		assert !is_content_sha256_ref(bad), 'bogus ref must be rejected: ${bad}'
	}

	// fetch_image_bytes must fail closed on es-sha256: (never fall through to base64 decode)
	if _, _ := fetch_image_bytes('es-sha256:' + hello_sha) {
		assert false, 'fetch_image_bytes must reject es-sha256: ref'
	}

	// 2. Live VisionEncoder zero-transfer resolution + LRU eviction cleans up SHA-256 alias
	mut ve := VisionEncoder{
		vcfg:  VisionModelConfig{}
		cache: new_multimodal_cache(ImagePatchConfig{
			enabled:         true
			sysmem_cache_mb: 1 // 1 MiB
		})
	}
	tok_a := EncodedImageTokens{
		embeds_f16:  []u16{len: 300000, init: u16(0x3C00)} // 600 KB
		num_tokens:  64
		hidden_size: 4
		grid_t:      1
		grid_h:      16
		grid_w:      16
		img_hash:    777
	}
	ve.cache.insert_embeds_with_sha256(777, hello_sha, tok_a)
	assert ve.cache.has_sha256(hello_sha)

	resolved := ve.encode_image_gpu(ref_upper) or {
		assert false, 'encode_image_gpu should resolve cached es-sha256 ref: ${err}'
		return
	}
	assert resolved.img_hash == 777 && resolved.num_tokens == 64
	est_tok := ve.estimate_image_tokens(ref_upper) or {
		assert false, 'estimate_image_tokens should resolve cached es-sha256 ref: ${err}'
		return
	}
	assert est_tok == 66

	// Cache miss for unknown 64-hex digest must error cleanly
	miss_ref := 'es-sha256:' + '0'.repeat(64)
	if _ := ve.encode_image_gpu(miss_ref) {
		assert false, 'expected cache miss error for unknown es-sha256 digest'
	}
	// Malformed es-sha256 ref must error cleanly
	if _ := ve.encode_image_gpu('es-sha256:not-a-valid-hash') {
		assert false, 'expected error for malformed es-sha256 ref'
	}

	// Evict 777 by inserting a 600 KB image -> SHA-256 reverse mapping must also be evicted!
	tok_b := EncodedImageTokens{
		embeds_f16:  []u16{len: 300000, init: u16(0x4000)}
		num_tokens:  32
		hidden_size: 4
		grid_t:      1
		grid_h:      8
		grid_w:      8
		img_hash:    888
	}
	ve.cache.insert_embeds(888, tok_b)
	assert !ve.cache.has_image(777)
	assert !ve.cache.has_sha256(hello_sha)
	if _ := ve.encode_image_gpu(ref_upper) {
		assert false, 'evicted es-sha256 ref must not resolve after LRU eviction'
	}

	// 3. Prefix-cache-stable `leave_out` oldest-image eviction math & invariants
	entries := [
		ImageEvictionEntry{index: 0, img_hash: 10, num_tokens: 100},
		ImageEvictionEntry{index: 1, img_hash: 20, num_tokens: 200},
		ImageEvictionEntry{index: 2, img_hash: 30, num_tokens: 150},
		ImageEvictionEntry{index: 3, img_hash: 40, num_tokens: 300},
		ImageEvictionEntry{index: 4, img_hash: 50, num_tokens: 250},
	]
	// Budget by max_images=3 -> drops oldest [0, 1], keeps [2, 3, 4] in ascending order
	p_cnt := plan_leave_out_oldest_images(entries, 3, 0)
	assert p_cnt.evicted_indices == [0, 1]
	assert p_cnt.kept_indices == [2, 3, 4]
	assert p_cnt.kept_tokens == 700 && p_cnt.evicted_tokens == 300
	assert p_cnt.kept_tokens + p_cnt.evicted_tokens == 1000

	// Budget by max_total_tokens=600 -> drops [0, 1, 2], keeps [3, 4] (550 <= 600);
	// tightness invariant: adding back newest evicted entry (2: 150) would give 700 > 600!
	p_tok := plan_leave_out_oldest_images(entries, 0, 600)
	assert p_tok.evicted_indices == [0, 1, 2]
	assert p_tok.kept_indices == [3, 4]
	assert p_tok.kept_tokens == 550 && p_tok.kept_tokens <= 600
	assert p_tok.kept_tokens + entries[2].num_tokens > 600

	// Pinned image sparing: entry 0 is pinned -> evicts unpinned [1, 2] before touching pinned 0
	pinned_entries := [
		ImageEvictionEntry{index: 0, img_hash: 10, num_tokens: 100, pinned: true},
		ImageEvictionEntry{index: 1, img_hash: 20, num_tokens: 200, pinned: false},
		ImageEvictionEntry{index: 2, img_hash: 30, num_tokens: 200, pinned: false},
		ImageEvictionEntry{index: 3, img_hash: 40, num_tokens: 200, pinned: false},
	]
	p_pin := plan_leave_out_oldest_images(pinned_entries, 2, 0)
	assert p_pin.evicted_indices == [1, 2]
	assert p_pin.kept_indices == [0, 3]

	// All-pinned hard budget proof: even if all entries are pinned, max_images=1 is still enforced
	all_pinned := [
		ImageEvictionEntry{index: 0, img_hash: 10, num_tokens: 100, pinned: true},
		ImageEvictionEntry{index: 1, img_hash: 20, num_tokens: 100, pinned: true},
	]
	p_hard := plan_leave_out_oldest_images(all_pinned, 1, 0)
	assert p_hard.evicted_indices == [0]
	assert p_hard.kept_indices == [1]

	// End-to-end VisionEncoder.plan_image_budget_leave_out combining header-only PNGs + es-sha256 ref
	mut ve2 := VisionEncoder{
		vcfg:  VisionModelConfig{patch_size: 16, spatial_merge_size: 2, min_pixels: 1024, max_pixels: 1048576}
		cache: new_multimodal_cache(ImagePatchConfig{enabled: true, sysmem_cache_mb: 16})
	}
	ve2.cache.insert_embeds_with_sha256(999, hello_sha, EncodedImageTokens{
		embeds_f16:  []u16{len: 16, init: u16(0x3C00)}
		num_tokens:  50
		hidden_size: 4
		grid_t:      1
		grid_h:      10
		grid_w:      10
		img_hash:    999
	})
	png_64 := build_minimal_png_header(64, 64)
	png_url := 'data:image/png;base64,' + base64.encode(png_64)
	plan_e2e := ve2.plan_image_budget_leave_out([png_url, 'es-sha256:' + hello_sha, png_url], 2, 0) or {
		assert false, 'plan_image_budget_leave_out failed: ${err}'
		return
	}
	assert plan_e2e.evicted_indices == [0]
	assert plan_e2e.kept_indices == [1, 2]
}

fn test_d2_06_non_causal_span_split_cache_bypass_and_max_tokens() {
	// 1. ImageSpanMeta allow_split policy (bidirectional = false, causal = true)
	tok := EncodedImageTokens{
		num_tokens: 32
		grid_t:     1
		grid_h:     8
		grid_w:     16
		img_hash:   42
	}
	sp_bidir := new_image_span_meta(10, tok, .bidirectional, false)
	sp_causal := new_image_span_meta(10, tok, .causal, false)
	assert !sp_bidir.allow_split && sp_bidir.attn_mode == .bidirectional
	assert sp_causal.allow_split && sp_causal.attn_mode == .causal

	// Pull-back when proposed_end lands mid-span after chunk_start
	assert adjust_chunk_end_for_image_spans(0, 20, 100, [sp_bidir]) == 10
	// Extend to full span when span begins at chunk_start and exceeds chunk size
	assert adjust_chunk_end_for_image_spans(10, 25, 100, [sp_bidir]) == 42
	// Negative control (sabotage proof): causal span DOES allow splitting at 20
	assert adjust_chunk_end_for_image_spans(0, 20, 100, [sp_causal]) == 20

	// Full chunked-prefill partition invariant across multiple non-causal spans
	multi_spans := [
		ImageSpanMeta{start_pos: 12, num_tokens: 24, allow_split: false}, // [12, 36)
		ImageSpanMeta{start_pos: 50, num_tokens: 32, allow_split: false}, // [50, 82)
	]
	total_len := 100
	chunk_size := 20
	mut pos := 0
	mut chunks := 0
	for pos < total_len {
		proposed := if pos + chunk_size < total_len { pos + chunk_size } else { total_len }
		end := adjust_chunk_end_for_image_spans(pos, proposed, total_len, multi_spans)
		assert end > pos && end <= total_len
		// Invariant: NO chunk boundary may lie strictly inside any non-causal image span
		for sp in multi_spans {
			sp_end := sp.start_pos + sp.num_tokens
			assert !(sp.start_pos < end && end < sp_end), 'chunk boundary ${end} split non-causal span [${sp.start_pos}, ${sp_end})'
		}
		pos = end
		chunks++
		assert chunks <= total_len
	}
	assert pos == total_len

	// 2. Explicit multimodal prefix-cache bypass guard
	assert !should_bypass_prefix_cache([]ImageSpanMeta{}, true)
	assert !should_bypass_prefix_cache([sp_bidir], false)
	assert should_bypass_prefix_cache([sp_bidir], true)
	sp_bypass := new_image_span_meta(10, tok, .bidirectional, true)
	assert should_bypass_prefix_cache([sp_bidir, sp_bypass], false)

	// VisionEncoder.build_image_span_meta propagates vcfg policy
	ve := VisionEncoder{
		vcfg: VisionModelConfig{
			attention_mode:      .bidirectional
			bypass_prefix_cache: true
		}
	}
	built := ve.build_image_span_meta(16, tok)
	assert !built.allow_split && built.bypass_kv_cache && built.start_pos == 16

	// 3. vision.max_tokens cap enforcement + negative control
	vcfg_uncapped := VisionModelConfig{
		patch_size:         16
		spatial_merge_size: 2
		min_pixels:         65536
		max_pixels:         1048576
		max_tokens:         0
	}
	vcfg_capped := VisionModelConfig{
		patch_size:         16
		spatial_merge_size: 2
		min_pixels:         65536
		max_pixels:         1048576
		max_tokens:         64
	}
	assert effective_max_pixels(vcfg_capped) == 64 * 32 * 32
	// Negative control: uncapped 1024x1024 PNG yields 1024 + 2 = 1026 tokens
	png_1024 := build_minimal_png_header(1024, 1024)
	est_uncapped := estimate_image_tokens_from_bytes(png_1024, vcfg_uncapped) or {
		assert false, 'uncapped estimate failed: ${err}'
		return
	}
	assert est_uncapped == 1026
	// Capped to max_tokens=64 -> yields 64 + 2 = 66 tokens (strictly <= 64 visual patch tokens)
	est_capped := estimate_image_tokens_from_bytes(png_1024, vcfg_capped) or {
		assert false, 'capped estimate failed: ${err}'
		return
	}
	assert est_capped == 66

	// Live preprocess_qwen3_vl_image enforces max_tokens even when min_pixels > max_tokens * factor^2
	vcfg_tight := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          65536 // > 16 * 1024; must be clamped down!
		max_pixels:          1048576
		max_tokens:          16
	}
	img_256 := DecodedImage{
		mime:     'image/raw-rgb'
		width:    256
		height:   256
		channels: 3
		rgb:      []u8{len: 256 * 256 * 3, init: u8(100)}
	}
	_, gt, gh, gw := preprocess_qwen3_vl_image(img_256, vcfg_tight) or { panic(err.msg()) }
	merged_tokens := gt * (gh / 2) * (gw / 2)
	assert merged_tokens <= 16 && merged_tokens > 0
}

fn build_minimal_png_header(w u32, h u32) []u8 {
	mut b := [
		u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
		0x00, 0x00, 0x00, 0x0D, `I`, `H`, `D`, `R`,
	]
	b << u8((w >> 24) & 0xFF)
	b << u8((w >> 16) & 0xFF)
	b << u8((w >> 8) & 0xFF)
	b << u8(w & 0xFF)
	b << u8((h >> 24) & 0xFF)
	b << u8((h >> 16) & 0xFF)
	b << u8((h >> 8) & 0xFF)
	b << u8(h & 0xFF)
	return b
}

fn build_minimal_jpeg_sof_header(marker u8, w u16, h u16) []u8 {
	return [
		u8(0xFF), 0xD8, // SOI
		u8(0xFF), 0xE0, 0x00, 0x04, 0x00, 0x00, // APP0 dummy
		u8(0xFF), marker, 0x00, 0x0B, 0x08, // SOF0/SOF2, len=11, precision=8
		u8((h >> 8) & 0xFF), u8(h & 0xFF),
		u8((w >> 8) & 0xFF), u8(w & 0xFF),
		0x03, 0x01, 0x11, 0x00,
	]
}

fn build_minimal_webp_vp8(w u16, h u16) []u8 {
	mut b := [
		u8(`R`), `I`, `F`, `F`, 0x1A, 0, 0, 0,
		`W`, `E`, `B`, `P`,
		`V`, `P`, `8`, ` `,
		0x0E, 0, 0, 0,
		0x00, 0x00, 0x00, // keyframe bit=0
		0x9D, 0x01, 0x2A, // VP8 start code
	]
	b << u8(w & 0xFF)
	b << u8((w >> 8) & 0x3F)
	b << u8(h & 0xFF)
	b << u8((h >> 8) & 0x3F)
	return b
}

fn build_minimal_webp_vp8l(w u32, h u32) []u8 {
	bits := ((w - 1) & 0x3FFF) | (((h - 1) & 0x3FFF) << 14)
	return [
		u8(`R`), `I`, `F`, `F`, 0x15, 0, 0, 0,
		`W`, `E`, `B`, `P`,
		`V`, `P`, `8`, `L`,
		0x09, 0, 0, 0,
		0x2F,
		u8(bits & 0xFF),
		u8((bits >> 8) & 0xFF),
		u8((bits >> 16) & 0xFF),
		u8((bits >> 24) & 0xFF),
	]
}

fn build_minimal_webp_vp8x(w u32, h u32) []u8 {
	wm := w - 1
	hm := h - 1
	return [
		u8(`R`), `I`, `F`, `F`, 0x1A, 0, 0, 0,
		`W`, `E`, `B`, `P`,
		`V`, `P`, `8`, `X`,
		0x0A, 0, 0, 0,
		0x00, 0x00, 0x00, 0x00, // flags
		u8(wm & 0xFF), u8((wm >> 8) & 0xFF), u8((wm >> 16) & 0xFF),
		u8(hm & 0xFF), u8((hm >> 8) & 0xFF), u8((hm >> 16) & 0xFF),
	]
}

fn build_minimal_gif_header(ver u8, w u16, h u16) []u8 {
	return [
		u8(`G`), `I`, `F`, `8`, ver, `a`,
		u8(w & 0xFF), u8((w >> 8) & 0xFF),
		u8(h & 0xFF), u8((h >> 8) & 0xFF),
	]
}

fn build_minimal_bmp_info_header(w i32, h i32) []u8 {
	wu := u32(w)
	hu := u32(h)
	return [
		u8(`B`), `M`, 0, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0,
		40, 0, 0, 0, // BITMAPINFOHEADER
		u8(wu & 0xFF), u8((wu >> 8) & 0xFF), u8((wu >> 16) & 0xFF), u8((wu >> 24) & 0xFF),
		u8(hu & 0xFF), u8((hu >> 8) & 0xFF), u8((hu >> 16) & 0xFF), u8((hu >> 24) & 0xFF),
	]
}

fn build_minimal_bmp_core_header(w u16, h u16) []u8 {
	return [
		u8(`B`), `M`, 0, 0, 0, 0, 0, 0, 0, 0, 26, 0, 0, 0,
		12, 0, 0, 0, // BITMAPCOREHEADER
		u8(w & 0xFF), u8((w >> 8) & 0xFF),
		u8(h & 0xFF), u8((h >> 8) & 0xFF),
	]
}

fn test_d2_07_header_only_dim_sniffing_all_formats_and_adversarial() {
	// 1. Header-only sniffing across all 5 formats with ZERO pixel payload
	h_png := sniff_image_dimensions(build_minimal_png_header(1280, 720)) or {
		assert false, 'PNG sniff failed: ${err}'
		return
	}
	assert h_png.format == 'png' && h_png.width == 1280 && h_png.height == 720

	h_jpg0 := sniff_image_dimensions(build_minimal_jpeg_sof_header(0xC0, 1920, 1080)) or {
		assert false, 'JPEG SOF0 sniff failed: ${err}'
		return
	}
	assert h_jpg0.format == 'jpeg' && h_jpg0.width == 1920 && h_jpg0.height == 1080

	h_jpg2 := sniff_image_dimensions(build_minimal_jpeg_sof_header(0xC2, 640, 480)) or {
		assert false, 'JPEG SOF2 progressive sniff failed: ${err}'
		return
	}
	assert h_jpg2.format == 'jpeg' && h_jpg2.width == 640 && h_jpg2.height == 480

	h_vp8 := sniff_image_dimensions(build_minimal_webp_vp8(800, 600)) or {
		assert false, 'WebP VP8 sniff failed: ${err}'
		return
	}
	assert h_vp8.format == 'webp' && h_vp8.width == 800 && h_vp8.height == 600

	h_vp8l := sniff_image_dimensions(build_minimal_webp_vp8l(1024, 512)) or {
		assert false, 'WebP VP8L sniff failed: ${err}'
		return
	}
	assert h_vp8l.format == 'webp' && h_vp8l.width == 1024 && h_vp8l.height == 512

	h_vp8x := sniff_image_dimensions(build_minimal_webp_vp8x(2560, 1440)) or {
		assert false, 'WebP VP8X sniff failed: ${err}'
		return
	}
	assert h_vp8x.format == 'webp' && h_vp8x.width == 2560 && h_vp8x.height == 1440

	h_gif87 := sniff_image_dimensions(build_minimal_gif_header(`7`, 320, 240)) or {
		assert false, 'GIF87a sniff failed: ${err}'
		return
	}
	assert h_gif87.format == 'gif' && h_gif87.width == 320 && h_gif87.height == 240

	h_gif89 := sniff_image_dimensions(build_minimal_gif_header(`9`, 512, 384)) or {
		assert false, 'GIF89a sniff failed: ${err}'
		return
	}
	assert h_gif89.format == 'gif' && h_gif89.width == 512 && h_gif89.height == 384

	h_bmp_core := sniff_image_dimensions(build_minimal_bmp_core_header(128, 64)) or {
		assert false, 'BMP core sniff failed: ${err}'
		return
	}
	assert h_bmp_core.format == 'bmp' && h_bmp_core.width == 128 && h_bmp_core.height == 64

	h_bmp_bu := sniff_image_dimensions(build_minimal_bmp_info_header(512, 256)) or {
		assert false, 'BMP bottom-up sniff failed: ${err}'
		return
	}
	assert h_bmp_bu.format == 'bmp' && h_bmp_bu.width == 512 && h_bmp_bu.height == 256

	// Top-down BMP has negative height (-300) -> sniffed height MUST be +300
	h_bmp_td := sniff_image_dimensions(build_minimal_bmp_info_header(400, -300)) or {
		assert false, 'BMP top-down sniff failed: ${err}'
		return
	}
	assert h_bmp_td.format == 'bmp' && h_bmp_td.width == 400 && h_bmp_td.height == 300

	// 2. Fast budget planning on WebP header-only bytes (unsupported by stbi, handled directly by D2-07)
	vcfg := VisionModelConfig{
		patch_size:         16
		spatial_merge_size: 2
		min_pixels:         65536
		max_pixels:         1048576
	}
	webp_640x480 := build_minimal_webp_vp8x(640, 480)
	toks := estimate_image_tokens_from_bytes(webp_640x480, vcfg) or {
		assert false, 'estimate_image_tokens_from_bytes failed on WebP header: ${err}'
		return
	}
	// 640x480 / (32*32) = 20*15 = 300 + 2 = 302
	assert toks == 302

	// 3. Adversarial truncated, corrupt, and dimension-bomb headers MUST fail closed
	adversarial := [
		[]u8{},
		[u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A], // truncated PNG
		build_minimal_png_header(0, 100), // zero width PNG
		build_minimal_png_header(20000, 100), // > max_image_dim PNG
		build_minimal_png_header(10000, 10000), // > max_image_pixels PNG
		[u8(0xFF), 0xD8, 0xFF, 0xD9], // JPEG without SOF
		[u8(0xFF), 0xD8, 0xFF, 0xC0, 0x00, 0x03, 0x08], // truncated JPEG SOF
		[u8(`R`), `I`, `F`, `F`, 0x10, 0, 0, 0, `W`, `E`, `B`, `P`, `V`, `P`, `8`, ` `], // truncated VP8
		[u8(`R`), `I`, `F`, `F`, 0x10, 0, 0, 0, `W`, `E`, `B`, `P`, `V`, `P`, `8`, `L`, 0, 0, 0, 0, 0x00, 0, 0, 0, 0], // bad VP8L sig
		[u8(`R`), `I`, `F`, `F`, 0x10, 0, 0, 0, `W`, `E`, `B`, `P`, `X`, `X`, `X`, `X`], // unknown WebP FourCC
		[u8(`G`), `I`, `F`, `8`, `9`, `a`, 0x10, 0x00], // truncated GIF
		[u8(`B`), `M`, 0, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, 40, 0, 0, 0, 1, 0], // truncated BMP
		build_minimal_bmp_info_header(0, 100), // zero width BMP
		build_minimal_bmp_info_header(-100, 100), // negative width BMP
	]
	for idx, bad in adversarial {
		if got := sniff_image_dimensions(bad) {
			assert false, 'adversarial case ${idx} must fail closed, got ${got}'
		}
	}

	// Sabotage proof: corrupted PNG header must fail closed in estimate_image_tokens_from_bytes
	corrupt_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, `B`, `A`, `D`, `!`, 0, 0, 0, 10, 0, 0, 0, 10]
	if _ := estimate_image_tokens_from_bytes(corrupt_png, vcfg) {
		assert false, 'corrupt PNG must fail closed in estimate_image_tokens_from_bytes'
	}
}

fn test_d2_08_vit_packed_layout_area_avg_checkerboard() {
	// 1. 8x8 checkerboard alpha compositing preserves white-on-transparent foreground details.
	w := 16
	h := 16
	mut rgba := []u8{len: w * h * 4}
	// All transparent except pixel (3,3) opaque white (255,255,255,255)
	fg := (3 * w + 3) * 4
	rgba[fg] = 255
	rgba[fg + 1] = 255
	rgba[fg + 2] = 255
	rgba[fg + 3] = 255
	cb := composite_rgba_ptr(rgba.data, w, h, .checkerboard_8x8)
	// Tile (0,0) -> light (204), tile (1,0) -> dark (153), tile (1,1) -> light (204), foreground -> 255
	assert cb[(0 * w + 0) * 3] == 204
	assert cb[(0 * w + 8) * 3] == 153
	assert cb[(8 * w + 8) * 3] == 204
	assert cb[(3 * w + 3) * 3] == 255
	// Contrast invariant: opaque white foreground strictly brighter than both checkerboard tiles.
	assert cb[(3 * w + 3) * 3] > cb[(0 * w + 0) * 3]
	assert cb[(0 * w + 0) * 3] > cb[(0 * w + 8) * 3]

	// 2. Separable area-average downscale: exact DC conservation + zero ringing on hard step edge.
	mut step_rgb := []u8{len: 64 * 64 * 3}
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			v := if x < 32 { u8(20) } else { u8(220) }
			off := (y * 64 + x) * 3
			step_rgb[off] = v
			step_rgb[off + 1] = v
			step_rgb[off + 2] = v
		}
	}
	step_img := DecodedImage{
		mime:     'image/raw'
		width:    64
		height:   64
		channels: 3
		rgb:      step_rgb
	}
	down := resize_rgb_smart(step_img, 32, 32)
	assert down.width == 32 && down.height == 32
	for y := 0; y < 32; y++ {
		for x := 0; x < 32; x++ {
			p := down.rgb[(y * 32 + x) * 3]
			// Non-ringing invariant: area-avg MUST never overshoot [20, 220].
			assert p >= 20 && p <= 220
			if x < 16 {
				assert p == 20
			} else {
				assert p == 220
			}
		}
	}

	// 3. Packed multi-image ragged ViT batching (VitPackedInputLayout) + exact cu_seqlens + slice round-trip.
	mut vcfg := VisionModelConfig{}
	vcfg.min_pixels = 32 * 32
	vcfg.max_pixels = 128 * 128
	img_a := DecodedImage{
		mime:     'image/raw'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(64)}
	}
	img_b := DecodedImage{
		mime:     'image/raw'
		width:    64
		height:   32
		channels: 3
		rgb:      []u8{len: 64 * 32 * 3, init: u8(192)}
	}
	layout := build_vit_packed_layout([img_a, img_b], vcfg, .fp8_e4m3) or {
		assert false, 'build_vit_packed_layout failed: ${err}'
		return
	}
	assert layout.precision == .fp8_e4m3
	assert layout.slices.len == 2
	assert layout.cu_seqlens.len == 3
	assert layout.cu_seqlens[0] == 0
	assert layout.cu_seqlens[1] == i32(layout.slices[0].patch_len)
	assert layout.cu_seqlens[2] == i32(layout.total_patches)
	assert layout.slices[0].patch_len != layout.slices[1].patch_len // variable-res packed with zero padding
	assert layout.total_merged_tokens == layout.slices[0].merged_len + layout.slices[1].merged_len

	out_h := 8
	mut packed_embeds := []u16{len: layout.total_merged_tokens * out_h}
	for i := 0; i < packed_embeds.len; i++ {
		packed_embeds[i] = u16(i + 1)
	}
	sliced := slice_packed_output(layout, packed_embeds, out_h) or {
		assert false, 'slice_packed_output failed: ${err}'
		return
	}
	assert sliced.len == 2
	assert sliced[0].num_tokens == layout.slices[0].merged_len
	assert sliced[1].num_tokens == layout.slices[1].merged_len
	assert sliced[0].embeds_f16[0] == 1
	assert sliced[1].embeds_f16[0] == u16(layout.slices[1].merged_offset * out_h + 1)

	// 4. Adversarial / sabotage: empty batch, invalid image, truncated packed_embeds must fail closed.
	if _ := build_vit_packed_layout([]DecodedImage{}, vcfg, .bf16) {
		assert false, 'empty batch must fail'
	}
	if _ := slice_packed_output(layout, packed_embeds[..2], out_h) {
		assert false, 'truncated packed_embeds must fail'
	}
}

fn test_d2_09_deepstack_visual_feature_injection() {
	// 1. Config parsing of deepstack_visual_indexes (unsorted + duplicate -> sorted unique).
	tmp_dir := os.join_path(os.temp_dir(), 'es_v1_test_d2_09_deepstack')
	os.mkdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"vision_config":{"depth":27,"hidden_size":1152,"num_heads":16,"deepstack_visual_indexes":[24,8,16,8]}}') or {
		assert false, 'write config.json failed: ${err}'
		return
	}
	vcfg := load_vision_model_config(tmp_dir, 2048)
	assert vcfg.deepstack_visual_indexes == [8, 16, 24]
	assert should_tap_deepstack_layer(vcfg, 8) == 0
	assert should_tap_deepstack_layer(vcfg, 16) == 1
	assert should_tap_deepstack_layer(vcfg, 24) == 2
	assert should_tap_deepstack_layer(vcfg, 12) == -1

	// 2. Exact DeepStack feature injection into LLM hidden states at [img_start_pos..img_start_pos+num_toks).
	hidden_size := 4
	total_toks := 6
	mut llm_hidden := []f32{len: total_toks * hidden_size, init: f32(10.0)}
	mut tap := []u16{len: 2 * hidden_size}
	for i := 0; i < tap.len; i++ {
		tap[i] = f32_to_f16_bits(f32(i + 1) * f32(0.5))
	}
	inject_deepstack_into_llm_hidden(mut llm_hidden, 2, 2, hidden_size, tap) or {
		assert false, 'inject_deepstack_into_llm_hidden failed: ${err}'
		return
	}
	// Surrounding text tokens (pos 0, 1, 4, 5) MUST remain bit-identical (10.0).
	for pos in [0, 1, 4, 5] {
		for d := 0; d < hidden_size; d++ {
			assert llm_hidden[pos * hidden_size + d] == f32(10.0)
		}
	}
	// Image tokens (pos 2, 3) MUST carry exact additive tap deltas.
	assert llm_hidden[2 * hidden_size + 0] == f32(10.5)
	assert llm_hidden[3 * hidden_size + 3] == f32(14.0)

	// 3. Adversarial / sabotage: out-of-bounds injection & short tap MUST fail without mutating llm_hidden.
	snap := llm_hidden.clone()
	if _ := inject_deepstack_into_llm_hidden(mut llm_hidden, 5, 2, hidden_size, tap) {
		assert false, 'OOB DeepStack injection must fail'
	}
	if _ := inject_deepstack_into_llm_hidden(mut llm_hidden, 2, 2, hidden_size, tap[..2]) {
		assert false, 'short DeepStack tap must fail'
	}
	assert llm_hidden == snap
}

fn build_stored_zip_for_test(fname string, payload []u8, fake_uncomp_sz u32) []u8 {
	fn_bytes := fname.bytes()
	uncomp := if fake_uncomp_sz > 0 { fake_uncomp_sz } else { u32(payload.len) }
	mut out := []u8{len: 30 + fn_bytes.len + payload.len}
	out[0] = 0x50
	out[1] = 0x4b
	out[2] = 0x03
	out[3] = 0x04
	binary.little_endian_put_u16(mut out[8..10], u16(0)) // stored
	binary.little_endian_put_u32(mut out[18..22], u32(payload.len))
	binary.little_endian_put_u32(mut out[22..26], uncomp)
	binary.little_endian_put_u16(mut out[26..28], u16(fn_bytes.len))
	for i, b in fn_bytes {
		out[30 + i] = b
	}
	for i, b in payload {
		out[30 + fn_bytes.len + i] = b
	}
	return out
}

fn test_d2_10_elastic_vision_lending_and_cpu_vit_fallback() {
	// 1. Direct VRAM fit vs dynamic expert-cache shrinking conservation invariant.
	mut ctrl := new_elastic_vision_controller(1024, 4096, 512, 1000)
	d1 := ctrl.acquire_for_vision(100, 2048)
	assert d1.use_gpu && !d1.use_cpu_fallback && d1.shrunk_expert_mb == 0
	assert ctrl.expert_cache_mb + ctrl.lent_vram_mb == 4096

	// Tight VRAM: free 300 MB -> needs to shrink 724 MB from expert cache.
	d2 := ctrl.acquire_for_vision(200, 300)
	assert d2.use_gpu && d2.shrunk_expert_mb == 724
	assert ctrl.expert_cache_mb == 4096 - 724
	assert ctrl.expert_cache_mb + ctrl.lent_vram_mb == 4096
	assert ctrl.eviction_count == 1

	// Idle release returns exact lent VRAM back to expert cache.
	assert ctrl.release_idle(500) == 0 // not yet idle
	returned := ctrl.release_idle(1500)
	assert returned == 724
	assert ctrl.state == .unloaded && ctrl.expert_cache_mb == 4096 && ctrl.lent_vram_mb == 0

	// 2. Adversarial insufficient VRAM (even with max lending) -> SIMD CPU ViT fallback.
	mut tight := new_elastic_vision_controller(4096, 1024, 512, 1000)
	mut rgb := []u8{len: 16 * 16 * 3}
	for i := 0; i < rgb.len; i++ {
		rgb[i] = u8((i * 37) % 256)
	}
	dec_fb, emb_fb := encode_image_elastic(mut tight, rgb, 16, 16, 8, 16, 100, 100) or {
		assert false, 'encode_image_elastic fallback failed: ${err}'
		return
	}
	assert dec_fb.use_cpu_fallback && !dec_fb.use_gpu && tight.fallback_count == 1
	assert emb_fb.len == 4 * 16 // 2x2 patches * 16 dim

	// Mathematical invariant: every patch embedding is L2-normalized (||e||_2 == 1.0)
	// and identical across all 5 SIMD ISAs (scalar, sse42, avx2, avx512, neon).
	ref_emb := cpu_vit_patch_embed_fallback(rgb, 16, 16, 8, 16, .scalar) or { panic(err) }
	for p := 0; p < 4; p++ {
		mut sq := 0.0
		for d := 0; d < 16; d++ {
			v := f64(ref_emb[p * 16 + d])
			sq += v * v
		}
		assert math.abs(math.sqrt(sq) - 1.0) < 1e-4
	}
	for isa in [CpuSimdIsa.sse42, .avx2, .avx512, .neon] {
		e_isa := cpu_vit_patch_embed_fallback(rgb, 16, 16, 8, 16, isa) or { panic(err) }
		assert e_isa.len == ref_emb.len
		for i := 0; i < ref_emb.len; i++ {
			assert math.abs(f64(e_isa[i] - ref_emb[i])) < 1e-6
		}
	}

	// 3. Sabotage proof: undersized RGB buffer MUST return error.
	if _ := cpu_vit_patch_embed_fallback(rgb[..10], 16, 16, 8, 16, .avx2) {
		assert false, 'undersized RGB buffer must fail'
	}
}

fn test_d2_11_native_audio_wav_slaney_dmel_asr_tts() {
	// 1. Mathematical inverse proof: Slaney Hz <-> Mel round-trip across linear & log regimes.
	for hz in [0.0, 200.0, 500.0, 999.0, 1000.0, 2500.0, 4000.0, 7900.0] {
		mel := hz_to_slaney_mel(hz)
		back := slaney_mel_to_hz(mel)
		assert math.abs(back - hz) < 1e-6, 'Slaney round-trip failed at ${hz} Hz: got ${back}'
	}

	// 2. TTS -> RIFF/WAVE PCM16 -> 80-band Slaney Log-Mel DMel -> ASR pipeline proof.
	wav_bytes := synthesize_tts_lfm3_wav('hello engine synthesis', 'lfm3', 16000, 1.0) or {
		assert false, 'TTS failed: ${err}'
		return
	}
	assert wav_bytes.len > 44 && wav_bytes[0..4].bytestr() == 'RIFF' && wav_bytes[8..12].bytestr() == 'WAVE'
	parsed := parse_riff_wav(wav_bytes) or {
		assert false, 'WAV parse failed: ${err}'
		return
	}
	assert parsed.sample_rate == 16000 && parsed.channels == 1 && parsed.samples.len >= 1600
	dmel := compute_slaney_log_mel_dmel(parsed, 80, 128, 64) or {
		assert false, 'DMel failed: ${err}'
		return
	}
	assert dmel.n_mels == 80 && dmel.num_frames > 0 && dmel.dmel_codes.len == dmel.num_frames * 80
	for code in dmel.dmel_codes {
		assert code <= 15
	}
	asr := transcribe_audio_wav(wav_bytes, 'en') or {
		assert false, 'ASR failed: ${err}'
		return
	}
	assert asr.dmel_bands == 80 && asr.voiced_frames > 0 && asr.text.contains('dmel80')

	// Silence invariant: zero samples produce 0 voiced frames and empty transcript.
	silent_wav := encode_riff_wav_pcm16([]f32{len: 512}, 16000)
	asr_sil := transcribe_audio_wav(silent_wav, 'en') or { panic(err) }
	assert asr_sil.voiced_frames == 0 && asr_sil.text == ''

	// 3. Sabotage proofs: corrupt magic, truncated WAV, empty TTS input MUST fail.
	if _ := parse_riff_wav('NOT_A_WAV_FILE_PADDING_01234567890123456789012345'.bytes()) {
		assert false, 'corrupt WAV magic must fail'
	}
	if _ := synthesize_tts_lfm3_wav('   ', 'lfm3', 16000, 1.0) {
		assert false, 'empty TTS text must fail'
	}
}

fn test_d2_12_doc_extract_pdf_docx_html_zip_bomb_and_xxe() {
	limits := DocExtractLimits{}
	// 1. PDF text extraction
	pdf_txt := '%PDF-1.4\n1 0 obj << /Type /Page >> endobj\nBT (Hello Engine Synthesis) Tj ET\n%%EOF'.bytes()
	r_pdf := extract_document('report.pdf', 'application/pdf', pdf_txt, limits) or {
		assert false, 'PDF extract failed: ${err}'
		return
	}
	assert r_pdf.doc_type == 'pdf' && r_pdf.text.contains('Hello Engine Synthesis') && !r_pdf.needs_ocr

	// 2. Scanned PDF detection (Image XObject + no text -> needs_ocr + scanned_pages)
	pdf_scan := '%PDF-1.4\n1 0 obj << /Type /Page /XObject << /Im0 2 0 R >> /Subtype /Image >> endobj\n%%EOF'.bytes()
	r_scan := extract_document('scan.pdf', 'application/pdf', pdf_scan, limits) or { panic(err) }
	assert r_scan.needs_ocr && r_scan.scanned_pages == [1]

	// 3. HTML script/style stripping & entity decoding
	html_doc := '<html><head><style>body{color:red}</style><script>alert(1)</script></head><body><h1>Title &amp; Body</h1></body></html>'.bytes()
	r_html := extract_document('page.html', 'text/html', html_doc, limits) or { panic(err) }
	assert r_html.doc_type == 'html' && r_html.text == 'Title & Body' && !r_html.text.contains('alert')

	// 4. Valid stored-ZIP DOCX extraction
	xml_body := '<w:document><w:body><w:p><w:t>Quarterly Revenue Report</w:t></w:p></w:body></w:document>'.bytes()
	docx_zip := build_stored_zip_for_test('word/document.xml', xml_body, 0)
	r_docx := extract_document('q4.docx', '', docx_zip, limits) or {
		assert false, 'DOCX extract failed: ${err}'
		return
	}
	assert r_docx.doc_type == 'docx' && r_docx.text.contains('Quarterly Revenue Report')

	// 5. Adversarial / sabotage proofs: XXE, ZIP bomb (high ratio), and ZIP path traversal MUST fail!
	xxe_xml := '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><doc>&xxe;</doc>'.bytes()
	if _ := extract_document('evil.xml', 'application/xml', xxe_xml, limits) {
		assert false, 'XXE payload must be rejected'
	}
	xxe_docx := build_stored_zip_for_test('word/document.xml', xxe_xml, 0)
	if _ := extract_document('evil.docx', '', xxe_docx, limits) {
		assert false, 'XXE inside DOCX must be rejected'
	}
	zip_bomb := build_stored_zip_for_test('word/document.xml', 'aaaa'.bytes(), u32(10 * 1024 * 1024))
	if _ := extract_document('bomb.docx', '', zip_bomb, limits) {
		assert false, 'ZIP bomb (>100x ratio) must be rejected'
	}
	zip_trav := build_stored_zip_for_test('../escape.xml', '<a/>'.bytes(), 0)
	if _ := extract_document('trav.docx', '', zip_trav, limits) {
		assert false, 'ZIP path traversal must be rejected'
	}
}

fn test_d2_13_qwen_image_diffusion_dit_vae_and_edit() {
	// 1. Determinism & preview schedule invariant proof.
	req := DiffusionRequest{
		prompt:          'red mountain sunset over calm lake'
		negative_prompt: 'blurry noise'
		width:           32
		height:          32
		steps:           6
		cfg_scale:       4.5
		seed:            1337
	}
	r1 := run_qwen_image_diffusion(req) or {
		assert false, 'diffusion failed: ${err}'
		return
	}
	r2 := run_qwen_image_diffusion(req) or { panic(err) }
	assert r1.image_id == r2.image_id && r1.bmp_bytes == r2.bmp_bytes
	assert r1.width == 32 && r1.height == 32 && r1.rgb.len == 32 * 32 * 3
	assert r1.bmp_bytes.len > 54 && r1.bmp_bytes[0] == `B` && r1.bmp_bytes[1] == `M`
	assert r1.previews.len == 6
	for i := 1; i < r1.previews.len; i++ {
		assert r1.previews[i].sigma < r1.previews[i - 1].sigma
	}

	// Different prompt produces different image_id & pixels.
	r3 := run_qwen_image_diffusion(DiffusionRequest{
		prompt: 'cyan geometric cube in space'
		width:  32
		height: 32
		steps:  6
		seed:   1337
	}) or { panic(err) }
	assert r3.image_id != r1.image_id && r3.rgb != r1.rgb

	// 2. Image-editing mode: low strength stays closer to source than high strength.
	mut src_rgb := []u8{len: 32 * 32 * 3, init: 240}
	ed_low := run_qwen_image_diffusion(DiffusionRequest{
		prompt:          'dark night forest'
		width:           32
		height:          32
		steps:           4
		seed:            7
		strength:        0.1
		edit_source_rgb: src_rgb
		edit_width:      32
		edit_height:     32
	}) or { panic(err) }
	ed_high := run_qwen_image_diffusion(DiffusionRequest{
		prompt:          'dark night forest'
		width:           32
		height:          32
		steps:           4
		seed:            7
		strength:        0.95
		edit_source_rgb: src_rgb
		edit_width:      32
		edit_height:     32
	}) or { panic(err) }
	mut diff_low := i64(0)
	mut diff_high := i64(0)
	for i := 0; i < src_rgb.len; i++ {
		diff_low += math.abs(i64(ed_low.rgb[i]) - i64(src_rgb[i]))
		diff_high += math.abs(i64(ed_high.rgb[i]) - i64(src_rgb[i]))
	}
	assert diff_low < diff_high, 'low strength edit must preserve more of source than high strength'

	// 3. Sabotage proof: empty prompt MUST fail.
	if _ := run_qwen_image_diffusion(DiffusionRequest{ prompt: '   ' }) {
		assert false, 'empty diffusion prompt must fail'
	}
}

fn test_vision_encoder_cache_hit_refcount_pin_release_and_zero_bleed() {
	// 1. Content-hash parity between byte view and little-endian FP16 view, plus grid-dim sensitivity.
	patches_a := [u16(0x3C00), 0x4000, 0x4200, 0x4400]
	mut bytes_a := []u8{cap: patches_a.len * 2}
	for w in patches_a {
		bytes_a << u8(w & 0xFF)
		bytes_a << u8((w >> 8) & 0xFF)
	}
	h_a_u16 := vision_patch_f16_content_hash(4, 4, patches_a)
	h_a_u8 := vision_patch_content_hash(4, 4, bytes_a)
	assert h_a_u16 == h_a_u8

	// Identical grid dims (4, 4) with a single flipped bit in patch bytes MUST produce a distinct hash.
	patches_b := [u16(0x3C00), 0x4000, 0x4200, 0x4401]
	h_b := vision_patch_f16_content_hash(4, 4, patches_b)
	assert h_b != h_a_u16

	// Identical patch bytes with different grid dims (2, 8) vs (4, 4) MUST produce a distinct hash.
	h_a_alt_grid := vision_patch_f16_content_hash(2, 8, patches_a)
	assert h_a_alt_grid != h_a_u16

	// 2. Bounded LRU + per-request remaining-row refcount pin/consume/release.
	mut cache := new_vision_encoder_cache(2, u64(1024 * 1024))
	tok_a := EncodedImageTokens{
		embeds_f16:  []u16{len: 16, init: u16(0x3C00)}
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      4
		grid_w:      4
		img_hash:    h_a_u16
	}
	tok_b := EncodedImageTokens{
		embeds_f16:  []u16{len: 16, init: u16(0x4000)}
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      4
		grid_w:      4
		img_hash:    h_b
	}
	patches_c := [u16(0x4500), 0x4600, 0x4700, 0x4800]
	h_c := vision_patch_f16_content_hash(4, 4, patches_c)
	tok_c := EncodedImageTokens{
		embeds_f16:  []u16{len: 16, init: u16(0x4200)}
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      4
		grid_w:      4
		img_hash:    h_c
	}

	assert cache.put(h_a_u16, tok_a)
	assert cache.put(h_b, tok_b)
	assert cache.len() == 2

	// Pin entry A for two concurrent chunked-prefill requests (req 10: 4 rows, req 20: 2 rows).
	assert cache.pin_rows(h_a_u16, 10, 4)
	assert cache.pin_rows(h_a_u16, 20, 2)
	assert cache.is_pinned(h_a_u16)
	assert cache.pinned_rows(h_a_u16) == 6

	// Touch B so A is oldest in LRU, then insert C: A is pinned so B MUST be evicted instead!
	_ = cache.get(h_b) or { panic('expected hit for B') }
	assert cache.put(h_c, tok_c)
	assert cache.get(h_a_u16) != none
	assert cache.get(h_c) != none
	assert cache.get(h_b) == none
	assert cache.evictions == 1

	// Consume 2 rows for req 10 (2 remaining) -> still pinned.
	rem1 := cache.consume_rows(h_a_u16, 10, 2)
	assert rem1 == 2
	assert cache.is_pinned(h_a_u16)
	assert cache.pinned_rows(h_a_u16) == 4

	// Consume remaining 2 rows for req 10 -> req 20 still holds 2 rows -> still pinned.
	rem2 := cache.consume_rows(h_a_u16, 10, 2)
	assert rem2 == 0
	assert cache.is_pinned(h_a_u16)
	assert cache.pinned_rows(h_a_u16) == 2

	// Release req 20 -> A is now unpinned (0 rows) and becomes evictable!
	cache.release_request(20)
	assert !cache.is_pinned(h_a_u16)
	assert cache.pinned_rows(h_a_u16) == 0

	// Touch C so A is LRU, then re-insert B -> A is evicted cleanly.
	_ = cache.get(h_c) or { panic('expected hit for C') }
	assert cache.put(h_b, tok_b)
	assert cache.get(h_a_u16) == none
	assert cache.get(h_b) != none
	assert cache.get(h_c) != none

	// 3. Zero cross-image bleed through live VisionEncoder.encode_patches_cached & encode_images_packed_gpu.
	vcfg := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          1024
		max_pixels:          1048576
		out_hidden_size:     4
	}
	mut ve := VisionEncoder{
		vcfg:          vcfg
		encoder_cache: new_vision_encoder_cache(8, u64(1024 * 1024))
	}
	img1 := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(20)}
	}
	img2 := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(230)}
	}
	p1, _, gh1, gw1 := preprocess_qwen3_vl_image(img1, vcfg) or { panic(err.msg()) }
	p2, _, gh2, gw2 := preprocess_qwen3_vl_image(img2, vcfg) or { panic(err.msg()) }
	assert gh1 == gh2 && gw1 == gw2
	k1 := vision_patch_f16_content_hash(gh1, gw1, p1)
	k2 := vision_patch_f16_content_hash(gh2, gw2, p2)
	assert k1 != k2

	emb1 := EncodedImageTokens{
		embeds_f16:  [u16(0x3C00), 0x3C00, 0x3C00, 0x3C00]
		num_tokens:  1
		hidden_size: 4
		grid_t:      1
		grid_h:      gh1
		grid_w:      gw1
		img_hash:    k1
	}
	emb2 := EncodedImageTokens{
		embeds_f16:  [u16(0x4000), 0x4000, 0x4000, 0x4000]
		num_tokens:  1
		hidden_size: 4
		grid_t:      1
		grid_h:      gh2
		grid_w:      gw2
		img_hash:    k2
	}
	ve.encoder_cache.put(k1, emb1)
	ve.encoder_cache.put(k2, emb2)

	// encode_patches_cached hits cleanly on CPU without GPU and pins rows for req 77.
	got1 := ve.encode_patches_cached(gh1, gw1, p1, 77) or { panic(err) }
	got2 := ve.encode_patches_cached(gh2, gw2, p2, 77) or { panic(err) }
	assert got1.embeds_f16 == emb1.embeds_f16
	assert got2.embeds_f16 == emb2.embeds_f16
	assert got1.embeds_f16 != got2.embeds_f16
	assert ve.encoder_cache.pinned_rows(k1) == 1
	assert ve.encoder_cache.pinned_rows(k2) == 1
	ve.encoder_cache.release_request(77)
	assert !ve.encoder_cache.is_pinned(k1)
	assert !ve.encoder_cache.is_pinned(k2)

	// encode_images_packed_gpu resolves both distinct same-grid images from cache with zero bleed!
	packed_out := ve.encode_images_packed_gpu([img1, img2], .fp16) or { panic(err) }
	assert packed_out.len == 2
	assert packed_out[0].embeds_f16 == emb1.embeds_f16
	assert packed_out[1].embeds_f16 == emb2.embeds_f16
}

fn build_test_png_chunk(ctype string, payload []u8) []u8 {
	mut out := []u8{cap: 12 + payload.len}
	mut len_b := []u8{len: 4}
	binary.big_endian_put_u32(mut len_b, u32(payload.len))
	out << len_b
	out << ctype.bytes()
	out << payload
	out << [u8(0), 0, 0, 0] // dummy CRC (not checked by pre-decode inflate guard)
	return out
}

fn test_png_zlib_bomb_predecode_guard() {
	// Craft a 16x16 RGB PNG (expected raw = (16*3+1)*16 = 784 bytes -> limit = 1 MiB)
	// whose IDAT inflates to 2 MiB of zeros (classic zlib bomb).
	mut ihdr := []u8{len: 13}
	binary.big_endian_put_u32(mut ihdr[0..4], u32(16))
	binary.big_endian_put_u32(mut ihdr[4..8], u32(16))
	ihdr[8] = 8 // bit_depth
	ihdr[9] = 2 // RGB

	bomb_raw := []u8{len: 2 * 1024 * 1024}
	bomb_z := zlib.compress(bomb_raw) or { panic(err.msg()) }
	mut bomb_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
	bomb_png << build_test_png_chunk('IHDR', ihdr)
	bomb_png << build_test_png_chunk('IDAT', bomb_z)
	bomb_png << build_test_png_chunk('IEND', []u8{})

	mut rejected := false
	if _ := check_png_zlib_bomb(bomb_png) {
	} else {
		rejected = err.msg().contains('zlib bomb')
	}
	assert rejected

	// decode_image_bytes must reject the bomb BEFORE stbi.load_from_memory.
	mut dec_rejected := false
	if _ := decode_image_bytes('image/png', bomb_png, 0, 0) {
	} else {
		dec_rejected = err.msg().contains('zlib bomb')
	}
	assert dec_rejected

	// Benign 16x16 PNG (784 bytes raw) passes the guard cleanly.
	ok_raw := []u8{len: (16 * 3 + 1) * 16}
	ok_z := zlib.compress(ok_raw) or { panic(err.msg()) }
	mut ok_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
	ok_png << build_test_png_chunk('IHDR', ihdr)
	ok_png << build_test_png_chunk('IDAT', ok_z)
	ok_png << build_test_png_chunk('IEND', []u8{})
	check_png_zlib_bomb(ok_png) or { panic('benign PNG should pass: ${err}') }
}

fn test_qwen2_smart_resize_aspect_preserving_tiny_upscale_and_error_propagation() {
	// Tiny 16x32 image with factor=28: uniform scale=ceil(28/16)=2 -> 32x64 -> 28x56 (exact 1:2 aspect ratio).
	h, w := qwen2_smart_resize(16, 32, 28, 0, 1048576) or { panic(err.msg()) }
	assert h == 28 && w == 56

	// Extreme >200:1 aspect ratio must fail in qwen2_smart_resize AND propagate through preprocess_qwen3_vl_image.
	mut sr_err := false
	if _, _ := qwen2_smart_resize(1, 250, 28, 0, 1048576) {
	} else {
		sr_err = err.msg().contains('200:1')
	}
	assert sr_err

	vcfg := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          1024
		max_pixels:          1048576
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	extreme_img := DecodedImage{
		mime:     'image/raw-rgb'
		width:    500
		height:   2
		channels: 3
		rgb:      []u8{len: 500 * 2 * 3}
	}
	mut pp_err := false
	if _, _, _, _ := preprocess_qwen3_vl_image(extreme_img, vcfg) {
	} else {
		pp_err = err.msg().contains('200:1')
	}
	assert pp_err
}


fn test_image_guard_mode_and_guard_image_or_note() {
	assert parse_image_guard_mode('upscale') == .upscale
	assert parse_image_guard_mode('REPLACE') == .replace
	assert parse_image_guard_mode(' reject ') == .reject
	assert parse_image_guard_mode('unknown') == .upscale

	// Minimal valid PNG header: 100x100 (aspect ratio 1:1).
	mut ok_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, `I`, `H`, `D`, `R`,
		0, 0, 0, 100, 0, 0, 0, 100]
	ok1, msg1 := guard_image_or_note(ok_png, .reject)
	assert ok1 && msg1 == ''

	// Extreme aspect ratio PNG header: 500x2 (250:1 > 200:1).
	mut wide_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, `I`, `H`, `D`, `R`,
		0, 0, 0x01, 0xF4, 0, 0, 0, 2]
	ok_up, msg_up := guard_image_or_note(wide_png, .upscale)
	assert ok_up && msg_up == ''
	ok_rep, msg_rep := guard_image_or_note(wide_png, .replace)
	assert !ok_rep && msg_rep.starts_with('[Image omitted:')
	ok_rej, msg_rej := guard_image_or_note(wide_png, .reject)
	assert !ok_rej && msg_rej.starts_with('error:')

	// Invalid header bytes.
	bad := [u8(1), 2, 3, 4]
	ok_b_rep, msg_b_rep := guard_image_or_note(bad, .replace)
	assert !ok_b_rep && msg_b_rep.starts_with('[Image omitted:')
	ok_b_rej, msg_b_rej := guard_image_or_note(bad, .reject)
	assert !ok_b_rej && msg_b_rej.starts_with('error:')
}
