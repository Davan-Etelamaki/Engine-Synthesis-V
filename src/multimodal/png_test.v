module multimodal

import os
import compress.zlib
import encoding.base64

fn png_u32(mut out []u8, v u32) {
	out << u8(v >> 24)
	out << u8(v >> 16)
	out << u8(v >> 8)
	out << u8(v)
}

// synth_png builds a minimal non-interlaced RGB8 PNG (vertical red->blue
// gradient). CRC fields are zero-filled: decode_png trusts the container
// and validates via inflate + structure instead.
fn synth_png(w int, h int) ![]u8 {
	mut raw := []u8{cap: h * (w * 3 + 1)}
	for y in 0 .. h {
		raw << u8(0) // filter: None
		r := u8(255 - y * 255 / (h - 1))
		b := u8(y * 255 / (h - 1))
		for _ in 0 .. w {
			raw << r
			raw << u8(0)
			raw << b
		}
	}
	idat := zlib.compress(raw) or { return error('synth: compress failed') }
	mut out := []u8{cap: 64 + idat.len}
	out << [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
	// IHDR
	png_u32(mut out, 13)
	out << [u8(0x49), 0x48, 0x44, 0x52]
	png_u32(mut out, u32(w))
	png_u32(mut out, u32(h))
	out << u8(8) // bit depth
	out << u8(2) // color type: RGB
	out << u8(0)
	out << u8(0)
	out << u8(0)
	out << [u8(0), 0, 0, 0] // crc (unchecked)
	// IDAT
	png_u32(mut out, u32(idat.len))
	out << [u8(0x49), 0x44, 0x41, 0x54]
	out << idat
	out << [u8(0), 0, 0, 0]
	// IEND
	png_u32(mut out, 0)
	out << [u8(0x49), 0x45, 0x4e, 0x44]
	out << [u8(0), 0, 0, 0]
	return out
}

fn check_gradient(img &PngImage) {
	assert img.width > 0 && img.height > 0
	assert img.rgb.len == img.width * img.height * 3
	mut top_r := 0
	mut top_b := 0
	for x in 0 .. img.width {
		o := x * 3
		top_r += int(img.rgb[o])
		top_b += int(img.rgb[o + 2])
	}
	mut bot_r := 0
	mut bot_b := 0
	base := (img.height - 1) * img.width * 3
	for x in 0 .. img.width {
		o := base + x * 3
		bot_r += int(img.rgb[o])
		bot_b += int(img.rgb[o + 2])
	}
	assert top_r > top_b, 'gradient orientation broken (top)'
	assert bot_b > bot_r, 'gradient orientation broken (bottom)'
}

fn test_decode_synthetic_roundtrip() {
	data := synth_png(5, 8) or { assert false }
	img := decode_png(data) or {
		println('decode failed: ${err}')
		assert false
	}
	check_gradient(img)
}

fn test_decode_data_uri_and_garbage() {
	data := synth_png(4, 6) or { assert false }
	uri := 'data:image/png;base64,${base64.encode(data)}'
	img := decode_data_uri(uri) or {
		println('data uri decode failed: ${err}')
		assert false
	}
	check_gradient(img)
	// junk payload must be a clean error, not a panic
	bad := decode_data_uri('data:image/png;base64,QUJDRA==notapng') or { PngImage{} }
	assert bad.width == 0 && bad.height == 0
	// unsupported media type is an error (caller passes it through)
	decode_data_uri('data:image/jpeg;base64,AAAA') or { assert true; return }
	assert false
}

fn fixture_path() string {
	for cand in ['evidence/parity-probe/20261208T234922Z_incumbent/vision_fixture.png',
		'../../evidence/parity-probe/20261208T234922Z_incumbent/vision_fixture.png'] {
		if os.exists(cand) {
			return cand
		}
	}
	return ''
}

fn test_decode_parity_fixture() {
	// fixture lives outside the tree since the evidence-db migration; run
	// when reachable (point ESV_VISION_FIXTURE at it or keep the legacy path)
	path := os.getenv('ESV_VISION_FIXTURE')
	p := if path != '' && os.exists(path) {
		path
	} else {
		fixture_path()
	}
	if p == '' {
		println('skip: parity fixture not reachable')
		return
	}
	data := os.read_bytes(p) or { assert false }
	img := decode_png(data) or {
		println('fixture decode failed: ${err}')
		assert false
	}
	// fixture is a black square with a colored vertical stripe down the
	// middle column fading red (top) -> purple -> blue (bottom)
	assert img.width == 36 && img.height == 36
	assert img.rgb.len == img.width * img.height * 3
	cx := img.width / 2
	mut up_r := 0
	mut up_b := 0
	for y in img.height / 8 .. img.height * 3 / 8 {
		o := (y * img.width + cx) * 3
		up_r += int(img.rgb[o])
		up_b += int(img.rgb[o + 2])
	}
	mut dn_r := 0
	mut dn_b := 0
	for y in img.height * 5 / 8 .. img.height * 7 / 8 {
		o := (y * img.width + cx) * 3
		dn_r += int(img.rgb[o])
		dn_b += int(img.rgb[o + 2])
	}
	println('fixture stripe top r=${up_r} b=${up_b} | bottom r=${dn_r} b=${dn_b}')
	assert up_r > up_b, 'fixture stripe orientation broken (top redder)'
	assert dn_b > dn_r, 'fixture stripe orientation broken (bottom bluer)'
}

