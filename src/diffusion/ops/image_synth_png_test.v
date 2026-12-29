// Scope: Analytical oracle and round-trip tests for L1-streaming 2-row PNG encoder.
// Targets: streaming_png_crc32, streaming_png_adler32, encode_png_streaming_2row, build_workflow_preview_png.
// Invariants: standard CRC32/Adler32 vectors match exactly; 1ch/3ch/4ch PNGs round-trip bit-exact via decode_png.
module ops

import diffusion.imaging

fn test_streaming_png_crc32_and_adler32_standard_vectors() {
	crc := streaming_crc32_update(0, '123456789'.bytes())
	assert crc == u32(0xCBF43926), 'CRC32 mismatch: got 0x${crc:08x}'

	mut adler_st := Adler32State{}
	adler_st.update('Wikipedia'.bytes())
	adler := adler_st.sum()
	assert adler == u32(0x11E60398), 'Adler32 mismatch: got 0x${adler:08x}'
}

fn test_encode_png_streaming_2row_roundtrip_bit_exact() {
	cases := [
		[1, 1, 3],
		[13, 7, 1],
		[17, 11, 3],
		[32, 24, 4],
		[65, 33, 3],
	]
	for tc in cases {
		w := tc[0]
		h := tc[1]
		ch := tc[2]
		mut pixels := []u8{len: w * h * ch}
		for y in 0 .. h {
			for x in 0 .. w {
				idx := (y * w + x) * ch
				// Mix constant runs (exercises RLE) with smooth gradients (exercises Sub/Up/Avg/Paeth)
				if y < h / 3 {
					for c in 0 .. ch {
						pixels[idx + c] = u8((c * 60 + 40) & 0xFF)
					}
				} else {
					for c in 0 .. ch {
						pixels[idx + c] = u8((x * 7 + y * 13 + c * 53) & 0xFF)
					}
				}
			}
		}
		png := encode_png_streaming_2row(pixels, w, h, ch) or { panic(err) }
		// Verify PNG magic signature
		assert png.len > 33
		assert png[0] == 0x89 && png[1] == 0x50 && png[2] == 0x4E && png[3] == 0x47
		// Independent round-trip decode via decode_png
		dec := imaging.decode_png(png) or { panic('decode_png failed for ${w}x${h}x${ch}: ${err}') }
		assert dec.width == w
		assert dec.height == h
		if ch == 1 {
			// decode_png expands grayscale to 3 channels or preserves 1ch; check channel values match
			for i in 0 .. w * h {
				assert dec.pixels[i * dec.channels] == pixels[i], 'gray pixel mismatch at ${i}'
			}
		} else {
			assert dec.channels == ch
			assert dec.pixels == pixels, 'bit-exact mismatch for ${w}x${h}x${ch}'
		}
	}
}

fn test_workflow_preview_png_downscale_and_stream_encode() {
	src_w := 32
	src_h := 16
	mut rgba := []u8{len: src_w * src_h * 4}
	for y in 0 .. src_h {
		for x in 0 .. src_w {
			idx := (y * src_w + x) * 4
			rgba[idx] = 200
			rgba[idx + 1] = 100
			rgba[idx + 2] = 50
			rgba[idx + 3] = 255
		}
	}
	png := build_workflow_preview_png(rgba, src_w, src_h, 16) or { panic(err) }
	dec := imaging.decode_png(png) or { panic(err) }
	assert dec.width == 16
	assert dec.height == 8
	assert dec.channels == 4
	assert dec.pixels[0] == 200 && dec.pixels[1] == 100 && dec.pixels[2] == 50 && dec.pixels[3] == 255
}
