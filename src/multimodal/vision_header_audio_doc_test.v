// Multimodal vision codecs and media pipelines: RGB24 pipe/video LRU,
// content-SHA256 refs, header-only dimension sniffing, ViT, audio, docs, DiT.
module multimodal

import contracts
import encoding.base64
import encoding.binary
import math
import os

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
	for bad_probe in ['', 'width=0\nheight=64\n', 'width=99999\nheight=64\n',
		'width=10000\nheight=10000\n'] {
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
	if _, _, _ := run_process_posix_spawn_stdout('/bin/sh', ['-c',
		'dd if=/dev/zero bs=4096 count=16 2>/dev/null'], 5000, 1024) {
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
	assert 2002 !in cache.cached_videos
	assert 1001 in cache.cached_videos
	assert 3003 in cache.cached_videos
	assert cache.used_bytes == u64(300000 + 200000) * 2

	// 5. Real end-to-end zero-temp-PNG RGB24 pipe + ffprobe adaptive FPS + 3D cache hit
	if ffmpeg_bin := find_ffmpeg_executable() {
		tmp_mp4 := os.join_path(os.temp_dir(), 'esv_test_d2_04_adaptive.mp4')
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
			'testsrc=duration=6:size=32x24:rate=4',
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
			vid_hash := video_container_hash_for_vcfg(mp4_bytes, 2.0, 32, ve.model_dir, ve.vcfg)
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
	// Direct video_container_hash contract checks (determinism + fps/max_frames/bytes sensitivity).
	vh_a := video_container_hash('vid-bytes-a'.bytes(), 2.0, 16)
	assert vh_a == video_container_hash('vid-bytes-a'.bytes(), 2.0, 16)
	assert vh_a != video_container_hash('vid-bytes-b'.bytes(), 2.0, 16)
	assert vh_a != video_container_hash('vid-bytes-a'.bytes(), 4.0, 16)
	assert vh_a != video_container_hash('vid-bytes-a'.bytes(), 2.0, 32)
	// RFC 1950 zlib header validation (CINFO <= 7, FDICT == 0) and PDF /Length whitespace boundary.
	assert is_rfc1950_zlib_header([u8(0x78), 0x9c, 0x03, 0x00, 0x00, 0x00])
	assert !is_rfc1950_zlib_header([u8(0x88), 0x9c, 0x03, 0x00, 0x00, 0x00]) // CINFO=8 invalid
	assert !is_rfc1950_zlib_header([u8(0x78), 0xbb, 0x03, 0x00, 0x00, 0x00]) // FDICT=1 rejected
	assert (parse_pdf_stream_length('<< /Length1 999 /Length 27 /Filter /FlateDecode >>') or { -1 }) == 27
	assert parse_pdf_stream_length('<< /Length1 999 /Filter /FlateDecode >>') == none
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
	assert parse_content_sha256_ref(ref_upper) != none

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
		assert parse_content_sha256_ref(bad) == none, 'bogus ref must be rejected: ${bad}'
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
	assert ve.cache.get_embeds_by_sha256(hello_sha) != none

	resolved := ve.encode_image_gpu(ref_upper) or {
		assert false, 'encode_image_gpu should resolve cached es-sha256 ref: ${err}'
		return
	}
	assert resolved.img_hash == 777 && resolved.num_tokens == 64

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
	assert ve.cache.get_image_tokens(777) == none
	assert ve.cache.get_embeds_by_sha256(hello_sha) == none
	if _ := ve.encode_image_gpu(ref_upper) {
		assert false, 'evicted es-sha256 ref must not resolve after LRU eviction'
	}

	// 3. Prefix-cache-stable `leave_out` oldest-image eviction math & invariants
	entries := [
		ImageEvictionEntry{ index: 0, img_hash: 10, num_tokens: 100 },
		ImageEvictionEntry{ index: 1, img_hash: 20, num_tokens: 200 },
		ImageEvictionEntry{ index: 2, img_hash: 30, num_tokens: 150 },
		ImageEvictionEntry{ index: 3, img_hash: 40, num_tokens: 300 },
		ImageEvictionEntry{ index: 4, img_hash: 50, num_tokens: 250 },
	]
	// Budget by max_images=3 -> drops oldest [0, 1], keeps [2, 3, 4] in ascending order
	p_cnt := contracts.plan_leave_out_oldest_images(entries, 3, 0)
	assert p_cnt.evicted_indices == [0, 1]
	assert p_cnt.kept_indices == [2, 3, 4]
	assert p_cnt.kept_tokens == 700 && p_cnt.evicted_tokens == 300
	assert p_cnt.kept_tokens + p_cnt.evicted_tokens == 1000

	// Budget by max_total_tokens=600 -> drops [0, 1, 2], keeps [3, 4] (550 <= 600);
	// tightness invariant: adding back newest evicted entry (2: 150) would give 700 > 600!
	p_tok := contracts.plan_leave_out_oldest_images(entries, 0, 600)
	assert p_tok.evicted_indices == [0, 1, 2]
	assert p_tok.kept_indices == [3, 4]
	assert p_tok.kept_tokens == 550 && p_tok.kept_tokens <= 600
	assert p_tok.kept_tokens + entries[2].num_tokens > 600

	// Pinned image sparing: entry 0 is pinned -> evicts unpinned [1, 2] before touching pinned 0
	pinned_entries := [
		ImageEvictionEntry{ index: 0, img_hash: 10, num_tokens: 100, pinned: true },
		ImageEvictionEntry{ index: 1, img_hash: 20, num_tokens: 200, pinned: false },
		ImageEvictionEntry{ index: 2, img_hash: 30, num_tokens: 200, pinned: false },
		ImageEvictionEntry{ index: 3, img_hash: 40, num_tokens: 200, pinned: false },
	]
	p_pin := contracts.plan_leave_out_oldest_images(pinned_entries, 2, 0)
	assert p_pin.evicted_indices == [1, 2]
	assert p_pin.kept_indices == [0, 3]

	// All-pinned hard budget proof: even if all entries are pinned, max_images=1 is still enforced
	all_pinned := [
		ImageEvictionEntry{ index: 0, img_hash: 10, num_tokens: 100, pinned: true },
		ImageEvictionEntry{ index: 1, img_hash: 20, num_tokens: 100, pinned: true },
	]
	p_hard := contracts.plan_leave_out_oldest_images(all_pinned, 1, 0)
	assert p_hard.evicted_indices == [0]
	assert p_hard.kept_indices == [1]

	// End-to-end plan_leave_out_oldest_images combining header-only PNGs + es-sha256 ref
	mut ve2 := VisionEncoder{
		vcfg:  VisionModelConfig{ patch_size: 16, spatial_merge_size: 2, min_pixels: 1024, max_pixels: 1048576 }
		cache: new_multimodal_cache(ImagePatchConfig{ enabled: true, sysmem_cache_mb: 16 })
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
	urls_e2e := [png_url, png_url, png_url]
	mut entries_e2e := []ImageEvictionEntry{cap: urls_e2e.len}
	for i, u in urls_e2e {
		toks := estimate_image_tokens_from_url(u, ve2.vcfg) or {
			assert false, 'estimate_image_tokens_from_url failed: ${err}'
			return
		}
		entries_e2e << ImageEvictionEntry{
			index:      i
			img_hash:   fnv1a_hash_bytes(u.bytes())
			num_tokens: toks
		}
	}
	plan_e2e := contracts.plan_leave_out_oldest_images(entries_e2e, 2, 0)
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
	sp_bidir := ImageSpanMeta{
		start_pos:       10
		num_tokens:      tok.num_tokens
		grid_t:          tok.grid_t
		grid_h:          tok.grid_h
		grid_w:          tok.grid_w
		img_hash:        tok.img_hash
		attn_mode:       .bidirectional
		allow_split:     false
		bypass_kv_cache: false
	}
	sp_causal := ImageSpanMeta{
		start_pos:       10
		num_tokens:      tok.num_tokens
		grid_t:          tok.grid_t
		grid_h:          tok.grid_h
		grid_w:          tok.grid_w
		img_hash:        tok.img_hash
		attn_mode:       .causal
		allow_split:     true
		bypass_kv_cache: false
	}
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
		ImageSpanMeta{ start_pos: 12, num_tokens: 24, allow_split: false }, // [12, 36)
		ImageSpanMeta{ start_pos: 50, num_tokens: 32, allow_split: false }, // [50, 82)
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
	sp_bypass := ImageSpanMeta{
		start_pos:       10
		num_tokens:      tok.num_tokens
		grid_t:          tok.grid_t
		grid_h:          tok.grid_h
		grid_w:          tok.grid_w
		img_hash:        tok.img_hash
		attn_mode:       .bidirectional
		allow_split:     false
		bypass_kv_cache: true
	}
	assert should_bypass_prefix_cache([sp_bidir, sp_bypass], false)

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
	_, eff_max_capped := effective_min_max_pixels(vcfg_capped)
	assert eff_max_capped == 64 * 32 * 32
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
		u8(0x89),
		0x50,
		0x4E,
		0x47,
		0x0D,
		0x0A,
		0x1A,
		0x0A,
		0x00,
		0x00,
		0x00,
		0x0D,
		`I`,
		`H`,
		`D`,
		`R`,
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
		u8(0xFF),
		0xD8, // SOI
		u8(0xFF),
		0xE0,
		0x00,
		0x04,
		0x00,
		0x00, // APP0 dummy
		u8(0xFF),
		marker,
		0x00,
		0x0B,
		0x08, // SOF0/SOF2, len=11, precision=8
		u8((h >> 8) & 0xFF),
		u8(h & 0xFF),
		u8((w >> 8) & 0xFF),
		u8(w & 0xFF),
		0x03,
		0x01,
		0x11,
		0x00,
	]
}

fn build_minimal_webp_vp8(w u16, h u16) []u8 {
	mut b := [
		u8(`R`),
		`I`,
		`F`,
		`F`,
		0x1A,
		0,
		0,
		0,
		`W`,
		`E`,
		`B`,
		`P`,
		`V`,
		`P`,
		`8`,
		` `,
		0x0E,
		0,
		0,
		0,
		0x00,
		0x00,
		0x00, // keyframe bit=0
		0x9D,
		0x01,
		0x2A, // VP8 start code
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
		u8(`R`),
		`I`,
		`F`,
		`F`,
		0x15,
		0,
		0,
		0,
		`W`,
		`E`,
		`B`,
		`P`,
		`V`,
		`P`,
		`8`,
		`L`,
		0x09,
		0,
		0,
		0,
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
		u8(`R`),
		`I`,
		`F`,
		`F`,
		0x1A,
		0,
		0,
		0,
		`W`,
		`E`,
		`B`,
		`P`,
		`V`,
		`P`,
		`8`,
		`X`,
		0x0A,
		0,
		0,
		0,
		0x00,
		0x00,
		0x00,
		0x00, // flags
		u8(wm & 0xFF),
		u8((wm >> 8) & 0xFF),
		u8((wm >> 16) & 0xFF),
		u8(hm & 0xFF),
		u8((hm >> 8) & 0xFF),
		u8((hm >> 16) & 0xFF),
	]
}

fn build_minimal_gif_header(ver u8, w u16, h u16) []u8 {
	return [
		u8(`G`),
		`I`,
		`F`,
		`8`,
		ver,
		`a`,
		u8(w & 0xFF),
		u8((w >> 8) & 0xFF),
		u8(h & 0xFF),
		u8((h >> 8) & 0xFF),
	]
}

fn build_minimal_bmp_info_header(w i32, h i32) []u8 {
	wu := u32(w)
	hu := u32(h)
	return [
		u8(`B`),
		`M`,
		0,
		0,
		0,
		0,
		0,
		0,
		0,
		0,
		54,
		0,
		0,
		0,
		40,
		0,
		0,
		0, // BITMAPINFOHEADER
		u8(wu & 0xFF),
		u8((wu >> 8) & 0xFF),
		u8((wu >> 16) & 0xFF),
		u8((wu >> 24) & 0xFF),
		u8(hu & 0xFF),
		u8((hu >> 8) & 0xFF),
		u8((hu >> 16) & 0xFF),
		u8((hu >> 24) & 0xFF),
	]
}

fn build_minimal_bmp_core_header(w u16, h u16) []u8 {
	return [
		u8(`B`),
		`M`,
		0,
		0,
		0,
		0,
		0,
		0,
		0,
		0,
		26,
		0,
		0,
		0,
		12,
		0,
		0,
		0, // BITMAPCOREHEADER
		u8(w & 0xFF),
		u8((w >> 8) & 0xFF),
		u8(h & 0xFF),
		u8((h >> 8) & 0xFF),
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
		[u8(`R`), `I`, `F`, `F`, 0x10, 0, 0, 0, `W`, `E`, `B`, `P`, `V`, `P`, `8`, `L`, 0, 0, 0,
			0, 0x00, 0, 0, 0, 0], // bad VP8L sig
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
	corrupt_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, `B`, `A`,
		`D`, `!`, 0, 0, 0, 10, 0, 0, 0, 10]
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

fn test_d2_11_native_audio_wav_slaney_dmel_asr_tts() {
	// 1. Mathematical inverse proof: Slaney Hz <-> Mel round-trip across linear & log regimes.
	for hz in [0.0, 200.0, 500.0, 999.0, 1000.0, 2500.0, 4000.0, 7900.0] {
		mel := hz_to_slaney_mel(hz)
		back := slaney_mel_to_hz(mel)
		assert math.abs(back - hz) < 1e-6, 'Slaney round-trip failed at ${hz} Hz: got ${back}'
	}

	// 2. Real RIFF/WAVE PCM16 -> 80-band Slaney Log-Mel DMel proof using a deterministic 440Hz tone.
	sr := 16000
	mut tone := []f32{len: 1600}
	for i := 0; i < tone.len; i++ {
		tone[i] = f32(0.5 * math.sin(2.0 * math.pi * 440.0 * f64(i) / f64(sr)))
	}
	wav_bytes := encode_riff_wav_pcm16(tone, sr)
	assert wav_bytes.len > 44 && wav_bytes[0..4].bytestr() == 'RIFF' && wav_bytes[8..12].bytestr() == 'WAVE'
	parsed := parse_riff_wav(wav_bytes) or {
		assert false, 'WAV parse failed: ${err}'
		return
	}
	assert parsed.sample_rate == 16000 && parsed.channels == 1 && parsed.samples.len == 1600
	dmel := compute_slaney_log_mel_dmel(parsed, 80, 128, 64) or {
		assert false, 'DMel failed: ${err}'
		return
	}
	assert dmel.n_mels == 80 && dmel.num_frames > 0 && dmel.dmel_codes.len == dmel.num_frames * 80
	for code in dmel.dmel_codes {
		assert code <= 15
	}

	// Default-DENY: ASR and TTS must return explicit unsupported errors without a loaded model backend.
	if _ := transcribe_audio_wav(wav_bytes, 'en') {
		assert false, 'transcribe_audio_wav must default-DENY without loaded ASR backend'
	} else {
		assert err.msg().contains('unsupported'), 'unexpected ASR error: ${err}'
	}
	if _ := synthesize_tts_lfm3_wav('hello engine synthesis', 'lfm3', 16000, 1.0) {
		assert false, 'synthesize_tts_lfm3_wav must default-DENY without loaded TTS backend'
	} else {
		assert err.msg().contains('unsupported'), 'unexpected TTS error: ${err}'
	}

	// 3. Sabotage proofs: corrupt magic, truncated WAV, empty TTS input, IEEE float NaN MUST fail.
	if _ := parse_riff_wav('NOT_A_WAV_FILE_PADDING_01234567890123456789012345'.bytes()) {
		assert false, 'corrupt WAV magic must fail'
	}
	if _ := synthesize_tts_lfm3_wav('   ', 'lfm3', 16000, 1.0) {
		assert false, 'empty TTS text must fail'
	}
	mut nan_wav := [
		u8(`R`),
		`I`,
		`F`,
		`F`,
		40,
		0,
		0,
		0,
		`W`,
		`A`,
		`V`,
		`E`,
		`f`,
		`m`,
		`t`,
		` `,
		16,
		0,
		0,
		0,
		3,
		0,
		1,
		0,
		0x80,
		0x3e,
		0,
		0,
		0x00,
		0xfa,
		0,
		0,
		4,
		0,
		32,
		0,
		`d`,
		`a`,
		`t`,
		`a`,
		4,
		0,
		0,
		0,
		0x00,
		0x00,
		0xc0,
		0x7f,
	]
	if _ := parse_riff_wav(nan_wav) {
		assert false, 'WAV with IEEE float NaN sample must fail'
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
	packed_id := vision_cache_identity_digest(ve.model_dir, 'fp16', vcfg)
	k1 := vision_combine_image_key(packed_id, vision_patch_f16_content_hash_with_config(gh1, gw1, p1, vcfg))
	k2 := vision_combine_image_key(packed_id, vision_patch_f16_content_hash_with_config(gh2, gw2, p2, vcfg))
	assert k1 != k2

	emb1 := EncodedImageTokens{
		embeds_f16:  [u16(0x3C00), 0x3C00, 0x3C00, 0x3C00]
		num_tokens:  1
		hidden_size: 4
		grid_t:      1
		grid_h:      gh1
		grid_w:      gw1
		img_hash:    u64(0x1111)
	}
	emb2 := EncodedImageTokens{
		embeds_f16:  [u16(0x4000), 0x4000, 0x4000, 0x4000]
		num_tokens:  1
		hidden_size: 4
		grid_t:      1
		grid_h:      gh2
		grid_w:      gw2
		img_hash:    u64(0x2222)
	}
	ve.encoder_cache.put(k1, emb1)
	ve.encoder_cache.put(k2, emb2)

	// VisionEncoderCache resolves distinct keys cleanly on CPU and pins rows for req 77.
	got1 := ve.encoder_cache.get(k1) or { panic('expected k1 hit') }
	ve.encoder_cache.pin_rows(k1, 77, got1.num_tokens)
	got2 := ve.encoder_cache.get(k2) or { panic('expected k2 hit') }
	ve.encoder_cache.pin_rows(k2, 77, got2.num_tokens)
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

fn (mut c VisionEncoderCache) pin_rows(content_key_in VisionCacheKey, req_id u64, rows int) bool {
	content_key := vision_cache_key_string(content_key_in)
	if rows <= 0 || req_id == 0 {
		return false
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	return c.pin_rows_locked(content_key, req_id, rows)
}

fn (mut c VisionEncoderCache) consume_rows(content_key_in VisionCacheKey, req_id u64, consumed int) int {
	content_key := vision_cache_key_string(content_key_in)
	if consumed <= 0 {
		return 0
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	return c.consume_rows_locked(content_key, req_id, consumed)
}

fn (mut c VisionEncoderCache) is_pinned(content_key_in VisionCacheKey) bool {
	return c.pinned_rows(content_key_in) > 0
}
