module diffusion

import math

// ============================================================================
// Pure-V Baseline JPEG Encoder (YCbCr 4:4:4, Annex K Quant + Huffman, JFIF)
// ============================================================================

const jpeg_zigzag = [
	0, 1, 5, 6, 14, 15, 27, 28,
	2, 4, 7, 13, 16, 26, 29, 42,
	3, 8, 12, 17, 25, 30, 41, 43,
	9, 11, 18, 24, 31, 40, 44, 53,
	10, 19, 23, 32, 39, 45, 52, 54,
	20, 22, 33, 38, 46, 51, 55, 60,
	21, 34, 37, 47, 50, 56, 59, 61,
	35, 36, 48, 49, 57, 58, 62, 63,
]

const jpeg_std_lum_quant = [
	16, 11, 10, 16, 24, 40, 51, 61,
	12, 12, 14, 19, 26, 58, 60, 55,
	14, 13, 16, 24, 40, 57, 69, 56,
	14, 17, 22, 29, 51, 87, 80, 62,
	18, 22, 37, 56, 68, 109, 103, 77,
	24, 35, 55, 64, 81, 104, 113, 92,
	49, 64, 78, 87, 103, 121, 120, 101,
	72, 92, 95, 98, 112, 100, 103, 99,
]

const jpeg_std_chr_quant = [
	17, 18, 24, 47, 99, 99, 99, 99,
	18, 21, 26, 66, 99, 99, 99, 99,
	24, 26, 56, 99, 99, 99, 99, 99,
	47, 66, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
	99, 99, 99, 99, 99, 99, 99, 99,
]

const jpeg_dc_lum_bits = [u8(0), 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
const jpeg_dc_lum_vals = [u8(0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
const jpeg_dc_chr_bits = [u8(0), 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
const jpeg_dc_chr_vals = [u8(0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

const jpeg_ac_lum_bits = [u8(0), 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d]
const jpeg_ac_lum_vals = [
	u8(0x01), 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
	0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
	0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
	0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
	0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
	0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
	0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
	0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
	0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
	0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
	0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
	0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
	0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
	0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
	0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
	0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
	0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
	0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
	0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
	0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
]

const jpeg_ac_chr_bits = [u8(0), 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77]
const jpeg_ac_chr_vals = [
	u8(0x00), 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
	0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
	0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
	0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
	0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
	0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
	0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
	0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
	0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
	0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
	0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
	0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
	0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
	0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
	0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
	0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
	0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
	0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
	0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
	0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
]

struct JpegHuffCode {
	code u16
	bits u8
}

fn build_jpeg_huff_table(counts []u8, vals []u8) [256]JpegHuffCode {
	mut table := [256]JpegHuffCode{}
	mut code := u32(0)
	mut idx := 0
	for len := 1; len <= 16; len++ {
		n := int(counts[len - 1])
		for i := 0; i < n && idx < vals.len; i++ {
			sym := int(vals[idx])
			table[sym] = JpegHuffCode{
				code: u16(code)
				bits: u8(len)
			}
			code++
			idx++
		}
		code <<= 1
	}
	return table
}

struct JpegBitWriter {
mut:
	out   []u8
	acc   u32
	nbits int
}

fn (mut bw JpegBitWriter) write_bits(code u32, bits int) {
	bw.acc = (bw.acc << u32(bits)) | (code & ((u32(1) << u32(bits)) - 1))
	bw.nbits += bits
	for bw.nbits >= 8 {
		bw.nbits -= 8
		b := u8((bw.acc >> u32(bw.nbits)) & 0xFF)
		bw.out << b
		if b == 0xFF {
			bw.out << u8(0x00)
		}
	}
}

fn (mut bw JpegBitWriter) flush() {
	if bw.nbits > 0 {
		pad := 8 - bw.nbits
		bw.write_bits((u32(1) << u32(pad)) - 1, pad)
	}
}

fn jpeg_magnitude(val int) (int, u32) {
	if val == 0 {
		return 0, 0
	}
	mut v := val
	mut mag := val
	if v < 0 {
		mag = -v
		v = v - 1
	}
	mut cat := 0
	mut tmp := mag
	for tmp > 0 {
		cat++
		tmp >>= 1
	}
	mask := (u32(1) << u32(cat)) - 1
	return cat, u32(v) & mask
}

fn build_dct_cos() [64]f64 {
	mut c := [64]f64{}
	for u := 0; u < 8; u++ {
		for x := 0; x < 8; x++ {
			c[u * 8 + x] = math.cos(f64(2 * x + 1) * f64(u) * math.pi / 16.0)
		}
	}
	return c
}

fn fdct_8x8_quant(block [64]f64, cos_tbl [64]f64, quant [64]int) [64]int {
	mut tmp := [64]f64{}
	inv_sqrt2 := 1.0 / math.sqrt(2.0)
	// Row 1D DCT
	for y := 0; y < 8; y++ {
		for u := 0; u < 8; u++ {
			cu := if u == 0 { inv_sqrt2 } else { 1.0 }
			mut sum := 0.0
			for x := 0; x < 8; x++ {
				sum += block[y * 8 + x] * cos_tbl[u * 8 + x]
			}
			tmp[y * 8 + u] = 0.5 * cu * sum
		}
	}
	// Column 1D DCT + quantize into zigzag order
	mut out := [64]int{}
	for v := 0; v < 8; v++ {
		cv := if v == 0 { inv_sqrt2 } else { 1.0 }
		for u := 0; u < 8; u++ {
			mut sum := 0.0
			for y := 0; y < 8; y++ {
				sum += tmp[y * 8 + u] * cos_tbl[v * 8 + y]
			}
			coeff := 0.5 * cv * sum
			zz := jpeg_zigzag[v * 8 + u]
			out[zz] = int(math.round(coeff / f64(quant[zz])))
		}
	}
	return out
}

fn build_quant_natural_to_zz(base []int, quality int) [64]int {
	q := if quality < 1 {
		1
	} else if quality > 100 {
		100
	} else {
		quality
	}
	scale := if q < 50 { 5000 / q } else { 200 - q * 2 }
	mut out := [64]int{}
	for r := 0; r < 8; r++ {
		for c := 0; c < 8; c++ {
			idx := r * 8 + c
			mut v := (base[idx] * scale + 50) / 100
			if v < 1 {
				v = 1
			} else if v > 255 {
				v = 255
			}
			out[jpeg_zigzag[idx]] = v
		}
	}
	return out
}

fn write_jpeg_dht(mut out []u8, tc_th u8, bits []u8, vals []u8) {
	length := 2 + 1 + 16 + vals.len
	out << u8(0xFF)
	out << u8(0xC4)
	out << u8((length >> 8) & 0xFF)
	out << u8(length & 0xFF)
	out << tc_th
	out << bits
	out << vals
}

fn encode_jpeg_du(mut bw JpegBitWriter, coeffs [64]int, prev_dc int, dc_tbl [256]JpegHuffCode, ac_tbl [256]JpegHuffCode) int {
	dc := coeffs[0]
	diff := dc - prev_dc
	cat, bits := jpeg_magnitude(diff)
	dc_code := dc_tbl[cat]
	bw.write_bits(u32(dc_code.code), int(dc_code.bits))
	if cat > 0 {
		bw.write_bits(bits, cat)
	}
	mut zero_run := 0
	for k := 1; k < 64; k++ {
		ac := coeffs[k]
		if ac == 0 {
			zero_run++
			continue
		}
		for zero_run >= 16 {
			zrl := ac_tbl[0xF0]
			bw.write_bits(u32(zrl.code), int(zrl.bits))
			zero_run -= 16
		}
		ac_cat, ac_bits := jpeg_magnitude(ac)
		sym := int((u32(zero_run) << 4) | u32(ac_cat))
		ac_code := ac_tbl[sym]
		bw.write_bits(u32(ac_code.code), int(ac_code.bits))
		bw.write_bits(ac_bits, ac_cat)
		zero_run = 0
	}
	if zero_run > 0 {
		eob := ac_tbl[0x00]
		bw.write_bits(u32(eob.code), int(eob.bits))
	}
	return dc
}

pub fn encode_jpeg(pixels []u8, width int, height int, channels int, quality int) ![]u8 {
	validate_pixel_buffer(pixels, width, height, channels)!
	if width > 65535 || height > 65535 {
		return error('JPEG dimensions exceed 65535')
	}
	q_lum := build_quant_natural_to_zz(jpeg_std_lum_quant, quality)
	q_chr := build_quant_natural_to_zz(jpeg_std_chr_quant, quality)
	dc_lum := build_jpeg_huff_table(jpeg_dc_lum_bits, jpeg_dc_lum_vals)
	dc_chr := build_jpeg_huff_table(jpeg_dc_chr_bits, jpeg_dc_chr_vals)
	ac_lum := build_jpeg_huff_table(jpeg_ac_lum_bits, jpeg_ac_lum_vals)
	ac_chr := build_jpeg_huff_table(jpeg_ac_chr_bits, jpeg_ac_chr_vals)
	cos_tbl := build_dct_cos()

	mut bw := JpegBitWriter{
		out: []u8{cap: 1024 + width * height}
	}
	// SOI
	bw.out << [u8(0xFF), 0xD8]
	// JFIF APP0
	bw.out << [u8(0xFF), 0xE0, 0x00, 0x10, `J`, `F`, `I`, `F`, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
		0x00, 0x01, 0x00, 0x00]
	// DQT (0=luminance, 1=chrominance)
	bw.out << [u8(0xFF), 0xDB, 0x00, 0x43, 0x00]
	for i := 0; i < 64; i++ {
		bw.out << u8(q_lum[i])
	}
	bw.out << [u8(0xFF), 0xDB, 0x00, 0x43, 0x01]
	for i := 0; i < 64; i++ {
		bw.out << u8(q_chr[i])
	}
	// SOF0 (baseline DCT, 8-bit, 3 components, 4:4:4 sampling)
	bw.out << [u8(0xFF), 0xC0, 0x00, 0x11, 0x08]
	bw.out << u8((height >> 8) & 0xFF)
	bw.out << u8(height & 0xFF)
	bw.out << u8((width >> 8) & 0xFF)
	bw.out << u8(width & 0xFF)
	bw.out << [u8(0x03), 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01]
	// DHT
	write_jpeg_dht(mut bw.out, 0x00, jpeg_dc_lum_bits, jpeg_dc_lum_vals)
	write_jpeg_dht(mut bw.out, 0x10, jpeg_ac_lum_bits, jpeg_ac_lum_vals)
	write_jpeg_dht(mut bw.out, 0x01, jpeg_dc_chr_bits, jpeg_dc_chr_vals)
	write_jpeg_dht(mut bw.out, 0x11, jpeg_ac_chr_bits, jpeg_ac_chr_vals)
	// SOS
	bw.out << [u8(0xFF), 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F,
		0x00]

	mut prev_y := 0
	mut prev_cb := 0
	mut prev_cr := 0
	mut y_blk := [64]f64{}
	mut cb_blk := [64]f64{}
	mut cr_blk := [64]f64{}

	for by := 0; by < height; by += 8 {
		for bx := 0; bx < width; bx += 8 {
			for dy := 0; dy < 8; dy++ {
				py := if by + dy < height { by + dy } else { height - 1 }
				for dx := 0; dx < 8; dx++ {
					px := if bx + dx < width { bx + dx } else { width - 1 }
					off := (py * width + px) * channels
					mut r := f64(pixels[off])
					mut g := f64(pixels[off + 1])
					mut b := f64(pixels[off + 2])
					if channels == 4 {
						a := f64(pixels[off + 3]) / 255.0
						r = r * a + 255.0 * (1.0 - a)
						g = g * a + 255.0 * (1.0 - a)
						b = b * a + 255.0 * (1.0 - a)
					}
					idx := dy * 8 + dx
					y_blk[idx] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
					cb_blk[idx] = -0.168736 * r - 0.331264 * g + 0.5 * b
					cr_blk[idx] = 0.5 * r - 0.418688 * g - 0.081312 * b
				}
			}
			yq := fdct_8x8_quant(y_blk, cos_tbl, q_lum)
			cbq := fdct_8x8_quant(cb_blk, cos_tbl, q_chr)
			crq := fdct_8x8_quant(cr_blk, cos_tbl, q_chr)
			prev_y = encode_jpeg_du(mut bw, yq, prev_y, dc_lum, ac_lum)
			prev_cb = encode_jpeg_du(mut bw, cbq, prev_cb, dc_chr, ac_chr)
			prev_cr = encode_jpeg_du(mut bw, crq, prev_cr, dc_chr, ac_chr)
		}
	}
	bw.flush()
	// EOI
	bw.out << [u8(0xFF), 0xD9]
	return bw.out
}
