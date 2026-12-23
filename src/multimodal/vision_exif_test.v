// Vision EXIF orientation parsing and transform tests.
module multimodal

import cuda
import os
import stbi

fn decode_exif_image_for_test(mime string, raw []u8, fallback_w int, fallback_h int) !DecodedImage {
	return decode_image_bytes_with_stream(mime, raw, fallback_w, fallback_h, cuda.Stream(unsafe { nil }))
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

	decoded := decode_exif_image_for_test('image/jpeg', exif_jpg, 0, 0) or {
		assert false, 'decode_image_bytes exif jpeg failed: ${err}'
		return
	}
	assert decoded.width == h
	assert decoded.height == w
	// Probe g_nvjpeg.available cleanly without error
	_ = g_nvjpeg.available
}
