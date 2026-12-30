// Scope: Unit and negative-fixture tests for the H412 zstd_1 reusable-context swap codec.
// Targets: new_zstd_swap_codec, compress_page, decompress_page, close.
// Invariants: ctx_allocs == 1 across repeated pages, compressible payloads shrink via zstd_1, incompressible/small payloads bypass verbatim under flag_raw, pre-alloc frame content size validation prevents OOM DoS, corrupted/truncated/wrap/bomb/closed frames fail closed; non-zstd builds fail closed explicitly.
// Roofline: zero per-page CCtx/DCtx allocation; O(n) single-pass zstd_1 level-1 framing.
module codecs

import encoding.binary
import sys

fn make_raw_header_frame(flag u8, raw_len u64, payload_len u64, tail []u8) []u8 {
	mut out := []u8{len: zstd_swap_header_bytes + tail.len}
	write_zstd_swap_header(mut out, flag, raw_len, payload_len)
	for i, b in tail {
		out[zstd_swap_header_bytes + i] = b
	}
	return out
}

fn test_zstd_swap_codec_compress_reuse_and_roundtrip() {
	$if linux {
		$if zstd ? {
			// Verify level clamping (<= 0 -> 1, > 22 -> 22).
			mut c_low := new_zstd_swap_codec(0) or { panic(err) }
			assert c_low.level == 1
			c_low.close()
			mut c_neg := new_zstd_swap_codec(-9) or { panic(err) }
			assert c_neg.level == 1
			c_neg.close()
			mut c_hi := new_zstd_swap_codec(99) or { panic(err) }
			assert c_hi.level == 22
			c_hi.close()

			mut codec := new_zstd_swap_codec(zstd_swap_default_level) or { panic(err) }
			defer {
				codec.close()
			}
			assert codec.level == 1
			assert codec.ctx_allocs == 1

			// Compress and decompress 32 structured pages of varying sizes with zero extra ctx allocs.
			for i in 0 .. 32 {
				sz := 4096 + (i * 1973)
				mut raw := []u8{len: sz}
				for j in 0 .. sz {
					raw[j] = u8(((j / 32) + i) & 0x3f)
				}
				frame := codec.compress_page(raw) or { panic(err) }
				assert frame.len >= zstd_swap_header_bytes
				assert frame[4] == zstd_swap_flag_zstd
				assert frame.len < raw.len / 2, 'expected strong zstd_1 compression on structured page ${i}'
				decoded := codec.decompress_page(frame) or { panic(err) }
				assert decoded == raw
			}
			assert codec.ctx_allocs == 1
			assert codec.pages_compressed == 32
			assert codec.pages_bypassed == 0
			return
		}
	}
	if _ := new_zstd_swap_codec(zstd_swap_default_level) {
		assert false, 'expected fail-closed error when built without Linux -d zstd'
	}
}

fn test_zstd_swap_codec_incompressible_and_small_bypass() {
	$if linux {
		$if zstd ? {
			mut codec := new_zstd_swap_codec(1) or { panic(err) }
			defer {
				codec.close()
			}
			// Empty and sub-threshold payloads bypass directly under flag_raw.
			for raw in [[]u8{}, 'short'.bytes(),
				[]u8{len: zstd_swap_default_min_bytes - 1, init: 0x42}] {
				frame := codec.compress_page(raw) or { panic(err) }
				assert frame.len == zstd_swap_header_bytes + raw.len
				assert frame[4] == zstd_swap_flag_raw
				decoded := codec.decompress_page(frame) or { panic(err) }
				assert decoded == raw
			}

			// Dense high-entropy 64 KiB buffer triggers incompressible-skip bypass (>= raw.len).
			mut dense := []u8{len: 65536}
			mut rng := u64(0xdeadbeefcafebabe)
			for i in 0 .. dense.len {
				rng = splitmix64(rng + u64(i) * 0x9e3779b97f4a7c15)
				dense[i] = u8((rng >> 24) & 0xff)
			}
			frame := codec.compress_page(dense) or { panic(err) }
			assert frame[4] == zstd_swap_flag_raw
			assert frame.len == zstd_swap_header_bytes + dense.len
			decoded := codec.decompress_page(frame) or { panic(err) }
			assert decoded == dense
			assert codec.pages_bypassed == 4
			return
		}
	}
	if _ := new_zstd_swap_codec(1) {
		assert false, 'expected fail-closed error when built without Linux -d zstd'
	}
}

fn test_zstd_swap_codec_fail_closed_guards_and_close() {
	$if linux {
		$if zstd ? {
			mut codec := new_zstd_swap_codec(1) or { panic(err) }
			mut raw := []u8{len: 4096}
			for i in 0 .. raw.len {
				raw[i] = u8((i / 16) & 0x0f)
			}
			good := codec.compress_page(raw) or { panic(err) }

			// Truncated header.
			if _ := codec.decompress_page(good[..10]) {
				assert false, 'expected truncated header error'
			}
			// Bad magic.
			mut bad_magic := good.clone()
			bad_magic[0] = `X`
			if _ := codec.decompress_page(bad_magic) {
				assert false, 'expected bad magic error'
			}
			// Non-zero reserved bytes.
			mut bad_res := good.clone()
			bad_res[6] = 1
			if _ := codec.decompress_page(bad_res) {
				assert false, 'expected non-zero reserved error'
			}
			// Unsupported flag.
			mut bad_flag := good.clone()
			bad_flag[4] = 9
			if _ := codec.decompress_page(bad_flag) {
				assert false, 'expected unsupported flag error'
			}
			// Corrupt zstd payload.
			mut bad_pay := good.clone()
			bad_pay[bad_pay.len - 1] ^= 0xff
			bad_pay[zstd_swap_header_bytes] ^= 0xaa
			if _ := codec.decompress_page(bad_pay) {
				assert false, 'expected corrupt zstd payload error'
			}
			// Raw bypass payload_len != raw_len.
			bad_raw_len := make_raw_header_frame(zstd_swap_flag_raw, 16, 8, []u8{len: 8})
			if _ := codec.decompress_page(bad_raw_len) {
				assert false, 'expected raw length mismatch error'
			}
			// Bomb cap exceeded.
			bomb := make_raw_header_frame(zstd_swap_flag_zstd, codec.max_decompressed_bytes + 1, 0,
				[]u8{})
			if _ := codec.decompress_page(bomb) {
				assert false, 'expected bomb cap error'
			}
			// Pre-allocation OOM DoS guard: max_decompressed_bytes header with 1-byte corrupt frame
			// must fail content-size validation without allocating 256 MiB.
			oom_probe := make_raw_header_frame(zstd_swap_flag_zstd, codec.max_decompressed_bytes,
				1, [u8(0xff)])
			if _ := codec.decompress_page(oom_probe) {
				assert false, 'expected content-size error before OOM allocation'
			}
			// payload_len max_u64 wraparound check.
			wrap_pay := make_raw_header_frame(zstd_swap_flag_zstd, 64, max_u64, []u8{})
			if _ := codec.decompress_page(wrap_pay) {
				assert false, 'expected payload_len wraparound error'
			}
			// flag=zstd with raw_len == 0 or payload_len == 0.
			empty_zstd := make_raw_header_frame(zstd_swap_flag_zstd, 0, 0, []u8{})
			if _ := codec.decompress_page(empty_zstd) {
				assert false, 'expected empty compressed frame error'
			}
			// compress_page exceeding max_decompressed_bytes fails closed (independent context, zero copy).
			mut capped := &ZstdSwapCodec{
				level:                  1
				min_compress_bytes:     zstd_swap_default_min_bytes
				max_decompressed_bytes: 16
				ctx_allocs:             1
				cctx:                   sys.zstd_create_cctx()
				dctx:                   sys.zstd_create_dctx()
			}
			assert capped.cctx != unsafe { nil } && capped.dctx != unsafe { nil }
			if _ := capped.compress_page([]u8{len: 32}) {
				capped.close()
				assert false, 'expected compress_page over max_decompressed_bytes error'
			}
			capped.close()
			// Also verify header helper wrote exact LE raw_len.
			assert binary.little_endian_u64(bad_raw_len[8..16]) == 16
			// Verify rollback_stats decrements exact deltas and saturates cleanly at 0.
			mut rb_c := new_zstd_swap_codec(1) or { panic(err) }
			rb_raw := []u8{len: 256, init: 0x33}
			rb_frame := rb_c.compress_page(rb_raw) or { panic(err) }
			assert rb_c.pages_compressed == 1 && rb_c.bytes_in == 256
			rb_c.rollback_stats(u64(rb_raw.len), u64(rb_frame.len), true)
			assert rb_c.pages_compressed == 0 && rb_c.bytes_in == 0 && rb_c.bytes_out == 0
			rb_c.rollback_stats(999, 999, false)
			assert rb_c.pages_bypassed == 0 && rb_c.bytes_in == 0 && rb_c.bytes_out == 0
			rb_c.close()

			// Idempotent close and fail-closed post-close calls.
			codec.close()
			codec.close()
			if _ := codec.compress_page(raw) {
				assert false, 'expected closed codec compress error'
			}
			if _ := codec.decompress_page(good) {
				assert false, 'expected closed codec decompress error'
			}
			return
		}
	}
	if _ := new_zstd_swap_codec(1) {
		assert false, 'expected fail-closed error when built without Linux -d zstd'
	}
}

fn test_zstd_swap_raw_frame_and_header_validation_plain() {
	// Always runs (with or without -d zstd) so framing/header mutants are killed in plain builds.
	empty_frame := build_zstd_swap_raw_frame([]u8{})
	assert empty_frame.len == zstd_swap_header_bytes
	ef, eraw, epay := validate_zstd_swap_header(empty_frame) or { panic(err) }
	assert ef == zstd_swap_flag_raw && eraw == 0 && epay == 0

	msg := 'hello'.bytes()
	msg_frame := build_zstd_swap_raw_frame(msg)
	assert msg_frame.len == zstd_swap_header_bytes + msg.len
	assert msg_frame[zstd_swap_header_bytes..] == msg
	mf, mraw, mpay := validate_zstd_swap_header(msg_frame) or { panic(err) }
	assert mf == zstd_swap_flag_raw && mraw == u64(msg.len) && mpay == u64(msg.len)

	// Truncated header fails closed.
	if _, _, _ := validate_zstd_swap_header(msg_frame[..zstd_swap_header_bytes - 1]) {
		assert false, 'expected truncated header error'
	}
	// Each magic byte 0..3 mismatch fails closed.
	for i in 0 .. 4 {
		mut bad := msg_frame.clone()
		bad[i] ^= 0x01
		if _, _, _ := validate_zstd_swap_header(bad) {
			assert false, 'expected bad magic error at byte ${i}'
		}
	}
	// Each reserved byte 5..7 non-zero fails closed.
	for i in 5 .. 8 {
		mut bad := msg_frame.clone()
		bad[i] = 0x01
		if _, _, _ := validate_zstd_swap_header(bad) {
			assert false, 'expected non-zero reserved error at byte ${i}'
		}
	}

	// ensure_scratch grows when smaller and reuses in-place (preserving contents) when len == bound.
	mut sc := &ZstdSwapCodec{}
	sc.ensure_scratch(16)
	assert sc.scratch.len == 16
	sc.scratch[0] = 0x5a
	sc.ensure_scratch(16)
	assert sc.scratch.len == 16 && sc.scratch[0] == 0x5a
	sc.ensure_scratch(32)
	assert sc.scratch.len == 32
	sc.scratch[0] = 0x7b
	// Defense-in-depth: validate exact scratch bound helper and ensure_scratch guards.
	assert !is_valid_scratch_bound(0)
	assert is_valid_scratch_bound(1)
	assert is_valid_scratch_bound(u64(max_i32))
	assert !is_valid_scratch_bound(u64(max_i32) + 1)
	assert should_bypass_compress_bound(0)
	if sys.zstd_available() {
		assert !should_bypass_compress_bound(1) && !should_bypass_compress_bound(u64(max_i32))
	} else {
		assert should_bypass_compress_bound(1) && should_bypass_compress_bound(u64(max_i32))
	}
	assert should_bypass_compress_bound(u64(max_i32) + 1)
	assert should_bypass_compress_bound(u64(0xffffffffffffffff))
	sc.ensure_scratch(0)
	assert sc.scratch.len == 32 && sc.scratch[0] == 0x7b
	sc.ensure_scratch(u64(max_i32) + 1)
	assert sc.scratch.len == 32 && sc.scratch[0] == 0x7b
}
