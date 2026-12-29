module ops

import diffusion.imaging

// L1-streaming 2-row PNG encoder with adaptive Sub/Up/Avg/Paeth row filter selection,
// incremental dual-accumulator Adler-32, IEEE 802.3 CRC32, and Fixed-Huffman RLE DEFLATE
// compression operating strictly over a 2-row ring buffer (zero full-frame filter buffer).

fn streaming_crc32_update(crc u32, data []u8) u32 {
	mut c := crc ^ u32(0xFFFFFFFF)
	for b in data {
		c ^= u32(b)
		for _ in 0 .. 8 {
			if (c & 1) != 0 {
				c = (c >> 1) ^ u32(0xEDB88320)
			} else {
				c >>= 1
			}
		}
	}
	return c ^ u32(0xFFFFFFFF)
}

struct Adler32State {
mut:
	s1 u32 = 1
	s2 u32
}

fn (mut a Adler32State) update(data []u8) {
	// NMAX = 5552 is the largest chunk size before u32 overflow in s2.
	mut i := 0
	for i < data.len {
		mut end := i + 5552
		if end > data.len {
			end = data.len
		}
		mut s1 := a.s1
		mut s2 := a.s2
		for j in i .. end {
			s1 += u32(data[j])
			s2 += s1
		}
		a.s1 = s1 % 65521
		a.s2 = s2 % 65521
		i = end
	}
}

fn (a Adler32State) sum() u32 {
	return (a.s2 << 16) | a.s1
}

struct DeflateBitWriter {
mut:
	out   []u8
	buf   u64
	nbits int
}

fn (mut w DeflateBitWriter) write_bits_lsb(val u32, n int) {
	w.buf |= u64(val) << u64(w.nbits)
	w.nbits += n
	for w.nbits >= 8 {
		w.out << u8(w.buf & 0xFF)
		w.buf >>= 8
		w.nbits -= 8
	}
}

fn (mut w DeflateBitWriter) write_bits_msb(code u32, n int) {
	mut rev := u32(0)
	for i in 0 .. n {
		rev = (rev << 1) | ((code >> u32(i)) & 1)
	}
	w.write_bits_lsb(rev, n)
}

fn (mut w DeflateBitWriter) write_fixed_litlen(sym int) {
	if sym <= 143 {
		w.write_bits_msb(u32(0x30 + sym), 8)
	} else if sym <= 255 {
		w.write_bits_msb(u32(0x190 + (sym - 144)), 9)
	} else if sym <= 279 {
		w.write_bits_msb(u32(sym - 256), 7)
	} else {
		w.write_bits_msb(u32(0xC0 + (sym - 280)), 8)
	}
}

fn (mut w DeflateBitWriter) write_rle_match(length int) {
	// RFC 1951 length code table for lengths 3..258 with distance 1 (code 0, 5 bits).
	len_bases := [
		3, 4, 5, 6, 7, 8, 9, 10,
		11, 13, 15, 17, 19, 23, 27, 31,
		35, 43, 51, 59, 67, 83, 99, 115,
		131, 163, 195, 227, 258,
	]
	len_extra := [
		0, 0, 0, 0, 0, 0, 0, 0,
		1, 1, 1, 1, 2, 2, 2, 2,
		3, 3, 3, 3, 4, 4, 4, 4,
		5, 5, 5, 5, 0,
	]
	mut idx := len_bases.len - 1
	for i in 0 .. len_bases.len - 1 {
		if length < len_bases[i + 1] {
			idx = i
			break
		}
	}
	w.write_fixed_litlen(257 + idx)
	eb := len_extra[idx]
	if eb > 0 {
		w.write_bits_lsb(u32(length - len_bases[idx]), eb)
	}
	// Distance code 0 represents distance 1 (5 bits MSB-first = 00000).
	w.write_bits_msb(0, 5)
}

fn (mut w DeflateBitWriter) encode_row_rle(row []u8) {
	mut i := 0
	for i < row.len {
		b := row[i]
		mut run := 1
		for i + run < row.len && row[i + run] == b && run < 259 {
			run++
		}
		if run >= 4 {
			w.write_fixed_litlen(int(b))
			mut rem := run - 1
			for rem >= 3 {
				chunk := if rem > 258 { 258 } else { rem }
				w.write_rle_match(chunk)
				rem -= chunk
			}
			for _ in 0 .. rem {
				w.write_fixed_litlen(int(b))
			}
			i += run
		} else {
			w.write_fixed_litlen(int(b))
			i++
		}
	}
}

fn (mut w DeflateBitWriter) finish() {
	if w.nbits > 0 {
		w.out << u8(w.buf & 0xFF)
		w.buf = 0
		w.nbits = 0
	}
}

fn signed_abs_u8(v u8) int {
	return if v <= 128 { int(v) } else { 256 - int(v) }
}

// select_and_apply_png_filter evaluates None/Sub/Up/Avg/Paeth over cur_row and prev_row
// using the minimum-sum-of-absolute-signed-differences heuristic, writing the winning
// filter byte + filtered row into dst (length 1 + cur_row.len).
fn select_and_apply_png_filter(cur_row []u8, prev_row []u8, bpp int, mut cand []u8, mut dst []u8) u8 {
	n := cur_row.len
	mut best_filter := u8(0)
	mut best_score := 0x7FFFFFFF

	for ftype in 0 .. 5 {
		mut score := 0
		cand[0] = u8(ftype)
		for i in 0 .. n {
			x := int(cur_row[i])
			a := if i >= bpp { int(cur_row[i - bpp]) } else { 0 }
			b := int(prev_row[i])
			c := if i >= bpp { int(prev_row[i - bpp]) } else { 0 }
			pred := match ftype {
				0 { 0 }
				1 { a }
				2 { b }
				3 { (a + b) >> 1 }
				else { int(imaging.paeth_predictor(a, b, c)) }
			}
			fbyte := u8((x - pred) & 0xFF)
			cand[1 + i] = fbyte
			score += signed_abs_u8(fbyte)
		}
		if score < best_score {
			best_score = score
			best_filter = u8(ftype)
			for j in 0 .. n + 1 {
				dst[j] = cand[j]
			}
		}
	}
	return best_filter
}

fn append_be32(mut out []u8, v u32) {
	out << u8((v >> 24) & 0xFF)
	out << u8((v >> 16) & 0xFF)
	out << u8((v >> 8) & 0xFF)
	out << u8(v & 0xFF)
}

fn append_streaming_png_chunk(mut out []u8, chunk_type string, data []u8) {
	append_be32(mut out, u32(data.len))
	type_bytes := chunk_type.bytes()
	out << type_bytes
	out << data
	mut crc := streaming_crc32_update(0, type_bytes)
	crc = streaming_crc32_update(crc, data)
	append_be32(mut out, crc)
}

// encode_png_streaming_2row encodes an 8-bit grayscale (1ch), RGB (3ch), or RGBA (4ch)
// image into a valid PNG byte stream using an L1-hot 2-row ring buffer, adaptive
// Sub/Up/Avg/Paeth row filtering, Fixed-Huffman RLE DEFLATE, and incremental Adler-32.
pub fn encode_png_streaming_2row(pixels []u8, width int, height int, channels int) ![]u8 {
	validate_u8_image_dims(pixels, width, height, channels)!
	color_type := match channels {
		1 { u8(0) }
		3 { u8(2) }
		4 { u8(6) }
		else { return error('unsupported PNG channel count: ${channels}') }
	}
	row_bytes := width * channels

	// 2-row ring buffer + 2 single-row filter scratch buffers (O(row_bytes) working set).
	mut ring0 := []u8{len: row_bytes}
	mut ring1 := []u8{len: row_bytes}
	mut cand_row := []u8{len: 1 + row_bytes}
	mut best_row := []u8{len: 1 + row_bytes}

	mut bw := DeflateBitWriter{
		out: []u8{cap: row_bytes * height / 2 + 64}
	}
	// Zlib header: CMF=0x78 (DEFLATE, 32K window), FLG=0x01 (FCHECK valid: 0x7801 % 31 == 0)
	bw.out << u8(0x78)
	bw.out << u8(0x01)
	// Single final Fixed-Huffman DEFLATE block: BFINAL=1, BTYPE=01
	bw.write_bits_lsb(1, 1)
	bw.write_bits_lsb(1, 2)

	mut adler := Adler32State{}
	for y in 0 .. height {
		src_off := y * row_bytes
		use_zero := (y & 1) == 0
		if use_zero {
			for i in 0 .. row_bytes {
				ring0[i] = pixels[src_off + i]
			}
			_ = select_and_apply_png_filter(ring0, ring1, channels, mut cand_row, mut best_row)
		} else {
			for i in 0 .. row_bytes {
				ring1[i] = pixels[src_off + i]
			}
			_ = select_and_apply_png_filter(ring1, ring0, channels, mut cand_row, mut best_row)
		}
		adler.update(best_row)
		bw.encode_row_rle(best_row)
	}
	// End-of-block symbol (256) + byte align + big-endian Adler-32 trailer
	bw.write_fixed_litlen(256)
	bw.finish()
	append_be32(mut bw.out, adler.sum())

	mut png := []u8{cap: bw.out.len + 64}
	png << [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]

	mut ihdr := []u8{cap: 13}
	append_be32(mut ihdr, u32(width))
	append_be32(mut ihdr, u32(height))
	ihdr << u8(8) // bit depth
	ihdr << color_type
	ihdr << u8(0) // compression method
	ihdr << u8(0) // filter method
	ihdr << u8(0) // interlace method
	append_streaming_png_chunk(mut png, 'IHDR', ihdr)
	append_streaming_png_chunk(mut png, 'IDAT', bw.out)
	append_streaming_png_chunk(mut png, 'IEND', []u8{})
	return png
}
