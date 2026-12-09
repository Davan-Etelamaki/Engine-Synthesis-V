module multimodal

// Pure-V PNG decoder for vision input ingestion (D-1 parity).
// Supports: non-interlaced truecolor PNG, bit depth 8 and 16, color types
// 2 (RGB) and 6 (RGBA). Palette / gray / interlaced payloads return a
// descriptive error so the HTTP layer can tolerate them (pass-through with
// a well-formed 200) instead of failing the request.
// Decoding is CPU-side only: base64 + zlib inflate + scanline unfilter.

import compress.zlib
import encoding.base64

pub const max_png_bytes = 32 * 1024 * 1024 // 32 MiB hard cap per encoded image

pub struct PngImage {
pub:
	width  int
	height int
	rgb    []u8 // packed RGB24, row-major, len == width*height*3
}

fn png_u32be(b []u8, at int) u32 {
	return (u32(b[at]) << 24) | (u32(b[at + 1]) << 16) | (u32(b[at + 2]) << 8) | u32(b[at + 3])
}

const png_sig = [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

// chunk tags compared as big-endian u32 to avoid per-chunk string allocs
const tag_ihdr = u32(0x49484452) // 'IHDR'
const tag_idat = u32(0x49444154) // 'IDAT'
const tag_iend = u32(0x49454e44) // 'IEND'

fn paeth_predictor(a u8, b u8, c u8) u8 {
	ia := int(a)
	ib := int(b)
	ic := int(c)
	p := ia + ib - ic
	mut pa := p - ia
	if pa < 0 {
		pa = -pa
	}
	mut pb := p - ib
	if pb < 0 {
		pb = -pb
	}
	mut pc := p - ic
	if pc < 0 {
		pc = -pc
	}
	if pa <= pb && pa <= pc {
		return u8(ia)
	}
	if pb <= pc {
		return u8(ib)
	}
	return u8(ic)
}

pub fn decode_png(data []u8) !PngImage {
	if data.len < 8 {
		return error('png: truncated payload')
	}
	for i, sig_byte in png_sig {
		if data[i] != sig_byte {
			return error('png: bad signature')
		}
	}
	if data.len > max_png_bytes {
		return error('png: payload exceeds ${max_png_bytes} bytes')
	}
	mut idat := []u8{cap: 128 * 1024}
	mut w := 0
	mut h := 0
	mut bit_depth := u8(0)
	mut color_type := u8(0)
	mut pos := 8
	for pos + 12 <= data.len {
		clen := int(png_u32be(data, pos))
		if clen < 0 || pos + 8 + clen + 4 > data.len {
			return error('png: bad chunk length')
		}
		tag := png_u32be(data, pos + 4)
		payload := data[pos + 8 .. pos + 8 + clen]
		if tag == tag_ihdr {
			if clen < 13 {
				return error('png: bad IHDR')
			}
			w = int(png_u32be(payload, 0))
			h = int(png_u32be(payload, 4))
			bit_depth = payload[8]
			color_type = payload[9]
			if payload[12] != 0 {
				return error('png: interlaced images not supported')
			}
			if bit_depth != 8 && bit_depth != 16 {
				return error('png: bit depth ${bit_depth} unsupported')
			}
			if color_type != 2 && color_type != 6 {
				return error('png: color type ${color_type} unsupported')
			}
			if w <= 0 || h <= 0 {
				return error('png: bad dimensions')
			}
		} else if tag == tag_idat {
			idat << payload
		} else if tag == tag_iend {
			break
		}
		pos += 8 + clen + 4
	}
	if w == 0 || h == 0 {
		return error('png: no IHDR')
	}
	if idat.len == 0 {
		return error('png: no image data')
	}
	dec := zlib.decompress(idat) or {
		return error('png: inflate failed: ${err}')
	}
	channels := if color_type == 6 { 4 } else { 3 }
	bytes_per_sample := int(bit_depth / 8)
	sample_stride := channels * bytes_per_sample // bytes per pixel on the wire
	stride := w * sample_stride
	if dec.len < h * (stride + 1) {
		return error('png: inflated scanlines too short')
	}
	mut rgb := []u8{len: h * w * 3}
	mut row := []u8{len: stride}
	mut prev := []u8{len: stride}
	for y in 0 .. h {
		fs := y * (stride + 1)
		ft := dec[fs]
		for i in 0 .. stride {
			row[i] = dec[fs + 1 + i]
		}
		match ft {
			0 {}
			1 {
				for i in sample_stride .. stride {
					row[i] = u8(u32(row[i]) + u32(row[i - sample_stride]))
				}
			}
			2 {
				for i in 0 .. stride {
					row[i] = u8(u32(row[i]) + u32(prev[i]))
				}
			}
			3 {
				for i in 0 .. stride {
					left := if i >= sample_stride { u32(row[i - sample_stride]) } else { 0 }
					row[i] = u8(u32(row[i]) + (left + u32(prev[i])) / 2)
				}
			}
			4 {
				for i in 0 .. stride {
					left := if i >= sample_stride { row[i - sample_stride] } else { u8(0) }
					upleft := if i >= sample_stride { prev[i - sample_stride] } else { u8(0) }
					row[i] = u8(u32(row[i]) + u32(paeth_predictor(left, prev[i], upleft)))
				}
			}
			else {
				return error('png: bad scanline filter ${ft}')
			}
		}
		mut di := y * w * 3
		for x in 0 .. w {
			so := x * sample_stride
			// 16-bit samples are stored big-endian: the high byte is first
			rgb[di + 0] = row[so]
			rgb[di + 1] = row[so + bytes_per_sample]
			rgb[di + 2] = row[so + 2 * bytes_per_sample]
			di += 3
		}
		for i in 0 .. stride {
			prev[i] = row[i]
		}
	}
	return PngImage{
		width:  w
		height: h
		rgb:    rgb
	}
}

// decode_data_uri ingests an OpenAI image_url data URI. Remote URLs,
// non-base64 encodings and media types other than image/png return a
// descriptive error so callers can pass them through unchanged.
pub fn decode_data_uri(url string) !PngImage {
	if !url.starts_with('data:') {
		return error('image: only data: URIs are decoded (got remote URL)')
	}
	comma := url.index(',') or {
		return error('image: malformed data URI')
	}
	meta := url[5 .. comma]
	media := if semi := meta.index(';') { meta[..semi] } else { meta }
	if !meta.contains(';base64') {
		return error('image: only base64 data URIs are decoded (${media})')
	}
	if media != 'image/png' {
		return error('image: unsupported media type ${media}')
	}
	b64 := url[comma + 1 ..].replace('%20', '').replace(' ', '').replace('\n', '').replace('\r', '')
	raw := base64.decode(b64)
	if raw.len == 0 {
		return error('image: base64 decode produced no bytes')
	}
	return decode_png(raw)
}
