module runtime

import loader.fitq
import loader.manifest
import math
import os
import weight_reader

// Native GGUF/split-GGUF & .espack loaders, 37 quant formats,
// Prism Hadamard rotation, 256-stream rANS, & load-time BF16/MXFP8->FP8/NVFP4 packer.

pub const gguf_magic_u32 = u32(0x46554747) // 'GGUF' little-endian
pub const espack_magic = 'ESPACK01'

pub enum ContainerFormat {
	unknown
	safetensors
	gguf
	espack
	fitq
	q4bin
}

pub enum GgmlQuantFormat {
	f32
	f16
	bf16
	q4_0
	q4_1
	q5_0
	q5_1
	q8_0
	q8_1
	q2_k
	q3_k
	q4_k
	q5_k
	q6_k
	q8_k
	iq2_xxs
	iq2_xs
	iq2_s
	iq3_xxs
	iq3_s
	iq1_s
	iq1_m
	iq4_nl
	iq4_xs
	mxfp4
	mxfp8_ue8m0
	nvfp4
	fp8_e4m3
	fp8_e5m2
	int8_row
	tq1_0
	tq2_0
	s2_bit
	vq1_g64
	vq2_g32
	exl3_trellis
	rans_256
}

pub struct QuantFormatSpec {
pub:
	format           GgmlQuantFormat
	name             string
	ggml_type_id     u32
	block_size       u32
	type_bytes       u32
	bits_per_weight  f32
	is_sub2bit       bool
	uses_ue8m0_scale bool
	is_entropy_coded bool
}

pub fn all_quant_format_specs() []QuantFormatSpec {
	return [
		QuantFormatSpec{ format: .f32, name: 'F32', ggml_type_id: 0, block_size: 1, type_bytes: 4, bits_per_weight: 32.0 },
		QuantFormatSpec{ format: .f16, name: 'F16', ggml_type_id: 1, block_size: 1, type_bytes: 2, bits_per_weight: 16.0 },
		QuantFormatSpec{ format: .bf16, name: 'BF16', ggml_type_id: 30, block_size: 1, type_bytes: 2, bits_per_weight: 16.0 },
		QuantFormatSpec{ format: .q4_0, name: 'Q4_0', ggml_type_id: 2, block_size: 32, type_bytes: 18, bits_per_weight: 4.5 },
		QuantFormatSpec{ format: .q4_1, name: 'Q4_1', ggml_type_id: 3, block_size: 32, type_bytes: 20, bits_per_weight: 5.0 },
		QuantFormatSpec{ format: .q5_0, name: 'Q5_0', ggml_type_id: 6, block_size: 32, type_bytes: 22, bits_per_weight: 5.5 },
		QuantFormatSpec{ format: .q5_1, name: 'Q5_1', ggml_type_id: 7, block_size: 32, type_bytes: 24, bits_per_weight: 6.0 },
		QuantFormatSpec{ format: .q8_0, name: 'Q8_0', ggml_type_id: 8, block_size: 32, type_bytes: 34, bits_per_weight: 8.5 },
		QuantFormatSpec{ format: .q8_1, name: 'Q8_1', ggml_type_id: 9, block_size: 32, type_bytes: 36, bits_per_weight: 9.0 },
		QuantFormatSpec{ format: .q2_k, name: 'Q2_K', ggml_type_id: 10, block_size: 256, type_bytes: 84, bits_per_weight: 2.625 },
		QuantFormatSpec{ format: .q3_k, name: 'Q3_K', ggml_type_id: 11, block_size: 256, type_bytes: 110, bits_per_weight: 3.4375 },
		QuantFormatSpec{ format: .q4_k, name: 'Q4_K', ggml_type_id: 12, block_size: 256, type_bytes: 144, bits_per_weight: 4.5 },
		QuantFormatSpec{ format: .q5_k, name: 'Q5_K', ggml_type_id: 13, block_size: 256, type_bytes: 176, bits_per_weight: 5.5 },
		QuantFormatSpec{ format: .q6_k, name: 'Q6_K', ggml_type_id: 14, block_size: 256, type_bytes: 210, bits_per_weight: 6.5625 },
		QuantFormatSpec{ format: .q8_k, name: 'Q8_K', ggml_type_id: 15, block_size: 256, type_bytes: 292, bits_per_weight: 9.125 },
		QuantFormatSpec{ format: .iq2_xxs, name: 'IQ2_XXS', ggml_type_id: 16, block_size: 256, type_bytes: 66, bits_per_weight: 2.0625 },
		QuantFormatSpec{ format: .iq2_xs, name: 'IQ2_XS', ggml_type_id: 17, block_size: 256, type_bytes: 74, bits_per_weight: 2.3125 },
		QuantFormatSpec{ format: .iq2_s, name: 'IQ2_S', ggml_type_id: 22, block_size: 256, type_bytes: 82, bits_per_weight: 2.5625 },
		QuantFormatSpec{ format: .iq3_xxs, name: 'IQ3_XXS', ggml_type_id: 18, block_size: 256, type_bytes: 98, bits_per_weight: 3.0625 },
		QuantFormatSpec{ format: .iq3_s, name: 'IQ3_S', ggml_type_id: 21, block_size: 256, type_bytes: 110, bits_per_weight: 3.4375 },
		QuantFormatSpec{ format: .iq1_s, name: 'IQ1_S', ggml_type_id: 19, block_size: 256, type_bytes: 50, bits_per_weight: 1.5625, is_sub2bit: true },
		QuantFormatSpec{ format: .iq1_m, name: 'IQ1_M', ggml_type_id: 29, block_size: 256, type_bytes: 56, bits_per_weight: 1.75, is_sub2bit: true },
		QuantFormatSpec{ format: .iq4_nl, name: 'IQ4_NL', ggml_type_id: 20, block_size: 32, type_bytes: 18, bits_per_weight: 4.5 },
		QuantFormatSpec{ format: .iq4_xs, name: 'IQ4_XS', ggml_type_id: 23, block_size: 256, type_bytes: 136, bits_per_weight: 4.25 },
		QuantFormatSpec{ format: .mxfp4, name: 'MXFP4', ggml_type_id: 39, block_size: 32, type_bytes: 17, bits_per_weight: 4.25, uses_ue8m0_scale: true },
		QuantFormatSpec{ format: .mxfp8_ue8m0, name: 'MXFP8_UE8M0', ggml_type_id: 40, block_size: 32, type_bytes: 33, bits_per_weight: 8.25, uses_ue8m0_scale: true },
		QuantFormatSpec{ format: .nvfp4, name: 'NVFP4', ggml_type_id: 41, block_size: 16, type_bytes: 9, bits_per_weight: 4.5 },
		QuantFormatSpec{ format: .fp8_e4m3, name: 'FP8_E4M3', ggml_type_id: 42, block_size: 1, type_bytes: 1, bits_per_weight: 8.0 },
		QuantFormatSpec{ format: .fp8_e5m2, name: 'FP8_E5M2', ggml_type_id: 43, block_size: 1, type_bytes: 1, bits_per_weight: 8.0 },
		QuantFormatSpec{ format: .int8_row, name: 'INT8_ROW', ggml_type_id: 44, block_size: 128, type_bytes: 132, bits_per_weight: 8.25 },
		QuantFormatSpec{ format: .tq1_0, name: 'TQ1_0', ggml_type_id: 34, block_size: 256, type_bytes: 54, bits_per_weight: 1.6875, is_sub2bit: true },
		QuantFormatSpec{ format: .tq2_0, name: 'TQ2_0', ggml_type_id: 35, block_size: 256, type_bytes: 66, bits_per_weight: 2.0625 },
		QuantFormatSpec{ format: .s2_bit, name: 'S2_BIT', ggml_type_id: 45, block_size: 256, type_bytes: 68, bits_per_weight: 2.125 },
		QuantFormatSpec{ format: .vq1_g64, name: 'VQ1_G64', ggml_type_id: 46, block_size: 64, type_bytes: 10, bits_per_weight: 1.25, is_sub2bit: true },
		QuantFormatSpec{ format: .vq2_g32, name: 'VQ2_G32', ggml_type_id: 47, block_size: 32, type_bytes: 9, bits_per_weight: 2.25 },
		QuantFormatSpec{ format: .exl3_trellis, name: 'EXL3_TRELLIS', ggml_type_id: 48, block_size: 256, type_bytes: 98, bits_per_weight: 3.0625 },
		QuantFormatSpec{ format: .rans_256, name: 'RANS_256', ggml_type_id: 49, block_size: 256, type_bytes: 64, bits_per_weight: 2.0, is_entropy_coded: true },
	]
}

pub fn quant_format_spec(fmt GgmlQuantFormat) QuantFormatSpec {
	for s in all_quant_format_specs() {
		if s.format == fmt {
			return s
		}
	}
	return all_quant_format_specs()[0]
}

pub fn quant_format_from_ggml_id(id u32) !GgmlQuantFormat {
	for s in all_quant_format_specs() {
		if s.ggml_type_id == id {
			return s.format
		}
	}
	return error('unknown ggml quant type id: ${id}')
}

pub fn quant_tensor_bytes(fmt GgmlQuantFormat, nelements u64) !u64 {
	spec := quant_format_spec(fmt)
	if spec.block_size == 0 {
		return error('invalid block_size=0 for ${spec.name}')
	}
	if nelements % u64(spec.block_size) != 0 {
		return error('nelements ${nelements} not divisible by ${spec.name} block_size ${spec.block_size}')
	}
	blocks := nelements / u64(spec.block_size)
	type_bytes := u64(spec.type_bytes)
	if type_bytes > 0 && blocks > ~u64(0) / type_bytes {
		return error('quant_tensor_bytes overflow for ${spec.name}: blocks=${blocks} type_bytes=${type_bytes}')
	}
	return blocks * type_bytes
}

pub fn detect_container_format(path string) ContainerFormat {
	pl := path.to_lower().trim_space()
	if pl.ends_with('.gguf') {
		return .gguf
	}
	if pl.ends_with('.espack') {
		return .espack
	}
	if fitq.fitq_is_extension(path) {
		return .fitq
	}
	if pl.ends_with('.q4bin') {
		return .q4bin
	}
	if pl.ends_with('.safetensors') {
		return .safetensors
	}
	return .unknown
}

// detect_container_format_strict is the fail-closed form used by loader entry
// points: an unrecognized extension is an error, never a silent `.unknown`.
pub fn detect_container_format_strict(path string) !ContainerFormat {
	fmt := detect_container_format(path)
	if fmt == .unknown {
		return error('unrecognized container format for ${path} (expected .fitq/.gguf/.espack/.q4bin/.safetensors)')
	}
	return fmt
}

// fitq_parse_prefix reads the 16-byte FITQ container prefix and returns the
// container version (bytes 4..7 little-endian) plus header length (bytes
// 8..15). Only container version 1 is supported: the version is validated
// through fitq_parse_container_version (fitq_supported_container_versions), so
// the declared v2 wire version is rejected fail-closed like any other
// unsupported version.
pub struct FitqPrefixInfo {
pub:
	version      u32
	header_bytes u64
}

pub fn fitq_parse_prefix(head []u8) !FitqPrefixInfo {
	if head.len < 16 {
		return error('FITQ container prefix truncated: ${head.len} < 16 bytes')
	}
	if !fitq.fitq_detect_magic(head) {
		return error('invalid FITQ magic: expected FITQ, got 0x${head[0]:02x}${head[1]:02x}${head[2]:02x}${head[3]:02x}')
	}
	version := rd_u32_le(head, 4)
	// Version dispatch is delegated to the FITQ core so every entry point uses
	// one supported-version contract (currently container version 1 only; an
	// unknown/future version fails closed instead of being misread as v1).
	_ := fitq.fitq_parse_container_version(version) or {
		return error('unsupported FITQ container version ${version} (supported: ${fitq.fitq_supported_container_versions()}; no v2 wire spec is published)')
	}
	hlen := rd_u64_le(head, 8)
	if hlen == 0 {
		return error('invalid FITQ header length 0')
	}
	if hlen > (u64(1) << 40) {
		return error('FITQ header length ${hlen} exceeds 1 TiB safety cap')
	}
	return FitqPrefixInfo{
		version:      version
		header_bytes: hlen
	}
}

// fitq_detect_container_version_path reads only the 16-byte prefix of a .fitq
// file and returns the auto-detected container version. Fail-closed.
pub fn fitq_detect_container_version_path(path string) !u32 {
	mut f := os.open(path)!
	defer {
		f.close()
	}
	head := f.read_bytes_at(16, 0)
	if head.len < 16 {
		return error('FITQ file ${path} shorter than 16-byte container prefix')
	}
	info := fitq_parse_prefix(head)!
	return info.version
}

// --- Native GGUF v2/v3 & Split-GGUF ---

pub struct GgufTensorInfo {
pub:
	name   string
	dims   []u64
	quant  GgmlQuantFormat
	offset u64
}

pub struct GgufManifest {
pub:
	version     u32
	arch        string
	split_idx   u16
	split_count u16
	tensors     []GgufTensorInfo
}

fn rd_u16_le(b []u8, off int) u16 {
	return u16(b[off]) | (u16(b[off + 1]) << 8)
}

fn rd_u32_le(b []u8, off int) u32 {
	return u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24)
}

fn rd_u64_le(b []u8, off int) u64 {
	return u64(rd_u32_le(b, off)) | (u64(rd_u32_le(b, off + 4)) << 32)
}

fn wr_u16_le(mut out []u8, v u16) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
}

fn wr_gguf_str(mut out []u8, s string) {
	manifest.q4bin_put_u64(mut out, u64(s.len))
	out << s.bytes()
}

// encode_gguf_minimal creates a valid GGUF v3 binary header with general.architecture,
// split metadata, and tensor descriptors.
pub fn encode_gguf_minimal(arch string, tensors []GgufTensorInfo, split_idx u16, split_count u16) []u8 {
	mut out := []u8{cap: 256}
	manifest.q4bin_put_u32(mut out, gguf_magic_u32)
	manifest.q4bin_put_u32(mut out, u32(3)) // GGUF v3
	manifest.q4bin_put_u64(mut out, u64(tensors.len))
	kv_count := if split_count > 1 { u64(3) } else { u64(1) }
	manifest.q4bin_put_u64(mut out, kv_count)
	// KV 0: general.architecture (type 8 = string)
	wr_gguf_str(mut out, 'general.architecture')
	manifest.q4bin_put_u32(mut out, u32(8))
	wr_gguf_str(mut out, arch)
	if split_count > 1 {
		// KV 1: split.no (type 2 = uint16)
		wr_gguf_str(mut out, 'split.no')
		manifest.q4bin_put_u32(mut out, u32(2))
		wr_u16_le(mut out, split_idx)
		// KV 2: split.count (type 2 = uint16)
		wr_gguf_str(mut out, 'split.count')
		manifest.q4bin_put_u32(mut out, u32(2))
		wr_u16_le(mut out, split_count)
	}
	for t in tensors {
		wr_gguf_str(mut out, t.name)
		manifest.q4bin_put_u32(mut out, u32(t.dims.len))
		for d in t.dims {
			manifest.q4bin_put_u64(mut out, d)
		}
		spec := quant_format_spec(t.quant)
		manifest.q4bin_put_u32(mut out, spec.ggml_type_id)
		manifest.q4bin_put_u64(mut out, t.offset)
	}
	return out
}

fn skip_gguf_kv_value(data []u8, data_len u64, off_in u64, vtype u32, depth int) !u64 {
	if depth > 4 {
		return error('GGUF array nesting depth exceeds limit (${depth} > 4)')
	}
	const_max_str := u64(16 * 1024 * 1024)
	const_max_arr := u64(1_048_576)
	mut off := off_in
	if off > data_len {
		return error('truncated GGUF kv value offset')
	}
	match vtype {
		0, 1 { // uint8, int8
			if data_len - off < 1 {
				return error('truncated GGUF 1-byte kv value')
			}
			return off + 1
		}
		7 { // bool
			if data_len - off < 1 {
				return error('truncated GGUF bool kv value')
			}
			if data[int(off)] > 1 {
				return error('invalid GGUF bool kv value: ${data[int(off)]}')
			}
			return off + 1
		}
		2, 3 { // uint16, int16
			if data_len - off < 2 {
				return error('truncated GGUF 2-byte kv value')
			}
			return off + 2
		}
		4, 5, 6 { // uint32, int32, float32
			if data_len - off < 4 {
				return error('truncated GGUF 4-byte kv value')
			}
			return off + 4
		}
		10, 11, 12 { // uint64, int64, float64
			if data_len - off < 8 {
				return error('truncated GGUF 8-byte kv value')
			}
			return off + 8
		}
		8 { // string
			if data_len - off < 8 {
				return error('truncated GGUF string len')
			}
			vlen := rd_u64_le(data, int(off))
			off += 8
			if vlen > const_max_str {
				return error('GGUF string length exceeds limit: ${vlen}')
			}
			if vlen > data_len - off {
				return error('truncated GGUF string val')
			}
			return off + vlen
		}
		9 { // array
			if data_len - off < 12 {
				return error('truncated GGUF array header')
			}
			elem_type := rd_u32_le(data, int(off))
			off += 4
			arr_len := rd_u64_le(data, int(off))
			off += 8
			if arr_len > const_max_arr {
				return error('GGUF array length exceeds limit: ${arr_len}')
			}
			if elem_type in [u32(0), 1, 7] {
				if arr_len > data_len - off {
					return error('truncated GGUF array payload')
				}
				if elem_type == 7 {
					for i in 0 .. int(arr_len) {
						if data[int(off) + i] > 1 {
							return error('invalid GGUF bool array element: ${data[int(off) + i]}')
						}
					}
				}
				return off + arr_len
			} else if elem_type in [u32(2), 3] {
				if arr_len > (data_len - off) / 2 {
					return error('truncated GGUF 2-byte array payload')
				}
				return off + arr_len * 2
			} else if elem_type in [u32(4), 5, 6] {
				if arr_len > (data_len - off) / 4 {
					return error('truncated GGUF 4-byte array payload')
				}
				return off + arr_len * 4
			} else if elem_type in [u32(10), 11, 12] {
				if arr_len > (data_len - off) / 8 {
					return error('truncated GGUF 8-byte array payload')
				}
				return off + arr_len * 8
			} else if elem_type in [u32(8), 9] {
				for _ in 0 .. int(arr_len) {
					off = skip_gguf_kv_value(data, data_len, off, elem_type, depth + 1)!
				}
				return off
			}
			return error('unsupported GGUF array element type: ${elem_type}')
		}
		else {
			return error('unsupported GGUF kv value type ${vtype}')
		}
	}
}

pub fn parse_gguf_buffer(data []u8) !GgufManifest {
	if data.len < 24 {
		return error('gguf buffer too short: ${data.len} < 24')
	}
	magic := rd_u32_le(data, 0)
	if magic != gguf_magic_u32 {
		return error('invalid GGUF magic: 0x${magic:08x}')
	}
	version := rd_u32_le(data, 4)
	if version != 2 && version != 3 {
		return error('unsupported GGUF version: ${version}')
	}
	const_max_count := u64(1_048_576)
	const_max_str := u64(16 * 1024 * 1024)
	tensor_count := rd_u64_le(data, 8)
	kv_count := rd_u64_le(data, 16)
	if tensor_count > const_max_count || kv_count > const_max_count {
		return error('GGUF count exceeds limit: tensor_count=${tensor_count} kv_count=${kv_count}')
	}
	data_len := u64(data.len)
	mut off := u64(24)
	mut arch := ''
	mut split_idx := u16(0)
	mut split_count := u16(1)

	for _ in 0 .. int(kv_count) {
		if off > data_len || data_len - off < 8 {
			return error('truncated GGUF kv key len')
		}
		klen_u64 := rd_u64_le(data, int(off))
		off += 8
		if klen_u64 > const_max_str {
			return error('GGUF kv key length exceeds limit: ${klen_u64}')
		}
		if klen_u64 > data_len - off || data_len - off - klen_u64 < 4 {
			return error('truncated GGUF kv key')
		}
		klen := int(klen_u64)
		key := data[int(off)..int(off) + klen].bytestr()
		off += klen_u64
		vtype := rd_u32_le(data, int(off))
		off += 4
		if vtype == 8 { // string
			if data_len - off < 8 {
				return error('truncated GGUF string len')
			}
			vlen_u64 := rd_u64_le(data, int(off))
			off += 8
			if vlen_u64 > const_max_str {
				return error('GGUF string length exceeds limit: ${vlen_u64}')
			}
			if vlen_u64 > data_len - off {
				return error('truncated GGUF string val')
			}
			vlen := int(vlen_u64)
			val := data[int(off)..int(off) + vlen].bytestr()
			off += vlen_u64
			if key == 'general.architecture' {
				arch = val
			}
		} else if vtype == 2 { // uint16
			if data_len - off < 2 {
				return error('truncated GGUF u16 val')
			}
			val := rd_u16_le(data, int(off))
			off += 2
			if key == 'split.no' {
				split_idx = val
			} else if key == 'split.count' {
				split_count = val
			}
		} else {
			off = skip_gguf_kv_value(data, data_len, off, vtype, 0) or {
				return error('${err.msg()} for key ${key}')
			}
		}
	}

	mut tensors := []GgufTensorInfo{cap: int(tensor_count)}
	mut tensor_byte_sizes := []u64{cap: int(tensor_count)}
	mut seen_names := map[string]bool{}
	for _ in 0 .. int(tensor_count) {
		if data_len - off < 8 {
			return error('truncated GGUF tensor name len')
		}
		nlen_u64 := rd_u64_le(data, int(off))
		off += 8
		if nlen_u64 == 0 {
			return error('empty GGUF tensor name')
		}
		if nlen_u64 > const_max_str {
			return error('GGUF tensor name length exceeds limit: ${nlen_u64}')
		}
		if nlen_u64 > data_len - off || data_len - off - nlen_u64 < 4 {
			return error('truncated GGUF tensor name')
		}
		nlen := int(nlen_u64)
		tname := data[int(off)..int(off) + nlen].bytestr()
		off += nlen_u64
		if tname in seen_names {
			return error('duplicate GGUF tensor name: ${tname}')
		}
		seen_names[tname] = true
		ndims := int(rd_u32_le(data, int(off)))
		off += 4
		if ndims < 1 || ndims > 8 || u64(ndims) * 8 + 12 > data_len - off {
			return error('invalid or truncated GGUF tensor dims for ${tname}')
		}
		mut dims := []u64{cap: ndims}
		mut nelems := u64(1)
		for _ in 0 .. ndims {
			d := rd_u64_le(data, int(off))
			off += 8
			if d == 0 {
				return error('invalid zero GGUF tensor dim for ${tname}')
			}
			if nelems > (~u64(0)) / d {
				return error('GGUF tensor dim overflow for ${tname}')
			}
			nelems *= d
			dims << d
		}
		tid := rd_u32_le(data, int(off))
		off += 4
		toff := rd_u64_le(data, int(off))
		off += 8
		qfmt := quant_format_from_ggml_id(tid)!
		tbytes := quant_tensor_bytes(qfmt, nelems)!
		if toff > (~u64(0)) - tbytes {
			return error('GGUF tensor offset overflow for ${tname}')
		}
		tensor_byte_sizes << tbytes
		tensors << GgufTensorInfo{
			name:   tname
			dims:   dims
			quant:  qfmt
			offset: toff
		}
	}
	if off > (~u64(0)) - 31 {
		return error('GGUF data section alignment overflow')
	}
	data_start := ((off + 31) / 32) * 32
	for i, t in tensors {
		tbytes := tensor_byte_sizes[i]
		if data_start > (~u64(0)) - t.offset || data_start + t.offset > (~u64(0)) - tbytes {
			return error('GGUF tensor absolute offset overflow for ${t.name}')
		}
		if data_len > data_start {
			data_avail := data_len - data_start
			if t.offset > data_avail || tbytes > data_avail - t.offset {
				return error('GGUF tensor offset out of bounds for ${t.name}: off=${t.offset} bytes=${tbytes} avail=${data_avail}')
			}
		}
	}
	return GgufManifest{
		version:     version
		arch:        arch
		split_idx:   split_idx
		split_count: split_count
		tensors:     tensors
	}
}

// validate_split_gguf_set checks contiguous shard indices 0..split_count-1, uniform arch,
// and zero duplicate tensor names across shards; returns total tensor count.
pub fn validate_split_gguf_set(parts []GgufManifest) !u64 {
	if parts.len == 0 {
		return error('empty split-GGUF shard list')
	}
	expected_count := int(parts[0].split_count)
	if expected_count != parts.len {
		return error('split-GGUF shard count mismatch: got ${parts.len}, expected ${expected_count}')
	}
	arch := parts[0].arch
	mut seen_idx := []bool{len: expected_count, init: false}
	mut seen_tensors := map[string]bool{}
	mut total := u64(0)
	for p in parts {
		if p.arch != arch {
			return error('split-GGUF architecture mismatch: ${p.arch} != ${arch}')
		}
		if int(p.split_count) != expected_count {
			return error('split-GGUF inconsistent split_count: ${p.split_count} != ${expected_count}')
		}
		si := int(p.split_idx)
		if si < 0 || si >= expected_count {
			return error('split-GGUF split_idx ${si} out of bounds [0, ${expected_count})')
		}
		if seen_idx[si] {
			return error('split-GGUF duplicate shard index ${si}')
		}
		seen_idx[si] = true
		for t in p.tensors {
			if t.name in seen_tensors {
				return error('split-GGUF duplicate tensor across shards: ${t.name}')
			}
			seen_tensors[t.name] = true
			total++
		}
	}
	return total
}

// --- Native .espack container ---

pub struct EspackHeader {
pub:
	version       u32 = 1
	arch          string
	quant         GgmlQuantFormat
	tensor_count  u32
	payload_bytes u64
	crc32c        u32
}

pub fn encode_espack_header(h EspackHeader) []u8 {
	mut buf := []u8{cap: 64}
	buf << espack_magic.bytes()
	manifest.q4bin_put_u32(mut buf, h.version)
	spec := quant_format_spec(h.quant)
	manifest.q4bin_put_u32(mut buf, spec.ggml_type_id)
	manifest.q4bin_put_u32(mut buf, h.tensor_count)
	manifest.q4bin_put_u64(mut buf, h.payload_bytes)
	manifest.q4bin_put_u32(mut buf, u32(h.arch.len))
	buf << h.arch.bytes()
	crc := weight_reader.q4bin_crc32c(buf)
	manifest.q4bin_put_u32(mut buf, crc)
	return buf
}

pub fn parse_espack_header(data []u8) !EspackHeader {
	if data.len < 36 {
		return error('.espack header too short: ${data.len} < 36')
	}
	if data[0..8].bytestr() != espack_magic {
		return error('invalid .espack magic')
	}
	version := rd_u32_le(data, 8)
	if version != 1 {
		return error('unsupported .espack version: ${version}')
	}
	qid := rd_u32_le(data, 12)
	qfmt := quant_format_from_ggml_id(qid)!
	tcount := rd_u32_le(data, 16)
	pbytes := rd_u64_le(data, 20)
	alen_u64 := u64(rd_u32_le(data, 28))
	if alen_u64 > u64(data.len) - 36 {
		return error('truncated .espack arch field')
	}
	alen := int(alen_u64)
	arch := data[32..32 + alen].bytestr()
	stored_crc := rd_u32_le(data, 32 + alen)
	calc_crc := weight_reader.q4bin_crc32c(data[0..32 + alen])
	if stored_crc != calc_crc {
		return error('.espack header CRC32C mismatch: stored=0x${stored_crc:08x} calc=0x${calc_crc:08x}')
	}
	return EspackHeader{
		version:       version
		arch:          arch
		quant:         qfmt
		tensor_count:  tcount
		payload_bytes: pbytes
		crc32c:        stored_crc
	}
}

// --- Prism Hadamard Rotation (normalized orthogonal FWHT) ---

pub fn prism_hadamard_rotate(x []f32) ![]f32 {
	n := x.len
	if n == 0 || (n & (n - 1)) != 0 {
		return error('prism_hadamard_rotate requires power-of-2 length, got ${n}')
	}
	mut out := x.clone()
	mut h := 1
	for h < n {
		for i := 0; i < n; i += h * 2 {
			for j := i; j < i + h; j++ {
				u := out[j]
				v := out[j + h]
				out[j] = u + v
				out[j + h] = u - v
			}
		}
		h <<= 1
	}
	inv_sqrt := f32(1.0 / math.sqrt(f64(n)))
	for i := 0; i < n; i++ {
		out[i] *= inv_sqrt
	}
	return out
}

// --- 256-stream rANS (lossless entropy coder for sub-2-bit weights) ---

const rans_scale_bits = u32(12)
const rans_scale_m = u32(1 << 12) // 4096
const rans_l = u32(1 << 23)

pub fn rans256_build_cdf(raw_freq [256]u32) !([256]u32, [257]u32) {
	mut total := u64(0)
	for f in raw_freq {
		total += u64(f)
	}
	if total == 0 {
		return error('rans256_build_cdf requires non-zero frequency table')
	}
	mut freq := [256]u32{}
	mut assigned := u32(0)
	mut max_sym := 0
	for i := 0; i < 256; i++ {
		if raw_freq[i] > 0 {
			mut scaled := u32((u64(raw_freq[i]) * u64(rans_scale_m)) / total)
			if scaled == 0 {
				scaled = 1
			}
			freq[i] = scaled
			assigned += scaled
			if raw_freq[i] > raw_freq[max_sym] {
				max_sym = i
			}
		}
	}
	if assigned > rans_scale_m {
		diff := assigned - rans_scale_m
		if freq[max_sym] <= diff {
			return error('rans256 frequency table cannot normalize to 4096')
		}
		freq[max_sym] -= diff
	} else if assigned < rans_scale_m {
		freq[max_sym] += rans_scale_m - assigned
	}
	mut cdf := [257]u32{}
	for i := 0; i < 256; i++ {
		cdf[i + 1] = cdf[i] + freq[i]
	}
	return freq, cdf
}

pub fn rans256_encode_symbols(syms []u8, raw_freq [256]u32) ![]u8 {
	if syms.len == 0 {
		return error('rans256_encode_symbols requires non-empty input')
	}
	freq, cdf := rans256_build_cdf(raw_freq)!
	mut state := rans_l
	mut rev_bytes := []u8{cap: syms.len + 16}
	for idx := syms.len - 1; idx >= 0; idx-- {
		s := int(syms[idx])
		fs := freq[s]
		if fs == 0 {
			return error('symbol ${s} has zero frequency in rANS table')
		}
		x_max := ((rans_l >> rans_scale_bits) << 8) * fs
		for state >= x_max {
			rev_bytes << u8(state & 0xff)
			state >>= 8
		}
		state = ((state / fs) << rans_scale_bits) + (state % fs) + cdf[s]
	}
	// Output: 4-byte final state (LE) + reversed byte stream
	mut out := []u8{cap: rev_bytes.len + 4}
	manifest.q4bin_put_u32(mut out, state)
	for i := rev_bytes.len - 1; i >= 0; i-- {
		out << rev_bytes[i]
	}
	return out
}

pub fn rans256_decode_symbols(encoded []u8, raw_freq [256]u32, count int) ![]u8 {
	if encoded.len < 4 || count <= 0 {
		return error('invalid rANS decode input: len=${encoded.len} count=${count}')
	}
	freq, cdf := rans256_build_cdf(raw_freq)!
	mut state := rd_u32_le(encoded, 0)
	if state < rans_l {
		return error('corrupt rANS initial state: ${state} < ${rans_l}')
	}
	mut pos := 4
	mut out := []u8{len: count}
	mask := rans_scale_m - 1
	for i := 0; i < count; i++ {
		slot := state & mask
		// Binary search CDF for symbol s where cdf[s] <= slot < cdf[s+1]
		mut lo := 0
		mut hi := 256
		for lo + 1 < hi {
			mid := (lo + hi) >> 1
			if cdf[mid] <= slot {
				lo = mid
			} else {
				hi = mid
			}
		}
		s := lo
		fs := freq[s]
		if fs == 0 {
			return error('corrupt rANS stream: decoded zero-freq symbol ${s}')
		}
		out[i] = u8(s)
		state = fs * (state >> rans_scale_bits) + (slot - cdf[s])
		for state < rans_l {
			if pos >= encoded.len {
				return error('truncated rANS bitstream at symbol ${i}')
			}
			state = (state << 8) | u32(encoded[pos])
			pos++
		}
	}
	if pos != encoded.len {
		return error('trailing garbage in rANS bitstream: consumed ${pos} of ${encoded.len} bytes')
	}
	if state != rans_l {
		return error('corrupt rANS final state: got ${state}, expected ${rans_l}')
	}
	return out
}

// --- Load-time BF16/MXFP8 -> FP8/NVFP4 Packer ---

pub struct PackedWeightBlock {
pub:
	target_format GgmlQuantFormat
	group_size    int
	num_elements  int
	packed_bytes  []u8
	scales        []f32
}

const nvfp4_e2m1_lut = [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]!

pub fn bf16_to_f32(bits u16) f32 {
	u := u32(bits) << 16
	return math.f32_from_bits(u)
}

pub fn f32_to_bf16(v f32) u16 {
	u := math.f32_bits(v)
	exp := (u >> 23) & u32(0xff)
	mant := u & u32(0x7fffff)
	if exp == u32(0xff) {
		if mant != 0 {
			// Preserve NaN as quiet BF16 NaN (avoid turning NaN into Inf via rounding overflow).
			return u16((u >> 16) | u32(0x0040))
		}
		return u16(u >> 16)
	}
	// IEEE round-to-nearest-even from FP32 to BF16.
	lsb := (u >> 16) & u32(1)
	rounded := u + u32(0x7fff) + lsb
	return u16(rounded >> 16)
}

fn quantize_nvfp4_nibble(v f32) u8 {
	sign := if v < 0.0 { u8(0x8) } else { u8(0) }
	av := if v < 0.0 { -v } else { v }
	mut best_idx := u8(0)
	mut best_err := f32(1e30)
	for i := 0; i < 8; i++ {
		err := math.abs(av - nvfp4_e2m1_lut[i])
		if err < best_err {
			best_err = err
			best_idx = u8(i)
		}
	}
	return sign | best_idx
}

fn dequant_nvfp4_nibble(nib u8) f32 {
	mag := nvfp4_e2m1_lut[int(nib & 0x7)]
	return if (nib & 0x8) != 0 { -mag } else { mag }
}

// pack_bf16_to_nvfp4 packs BF16 weights into NVFP4 E2M1 nibbles with per-group FP32 scales.
pub fn pack_bf16_to_nvfp4(bf16_vals []u16, group_size int) !PackedWeightBlock {
	gs := if group_size > 0 { group_size } else { 16 }
	if bf16_vals.len == 0 || bf16_vals.len % gs != 0 || gs % 2 != 0 {
		return error('pack_bf16_to_nvfp4 requires non-empty input divisible by even group_size (${gs})')
	}
	num_groups := bf16_vals.len / gs
	mut scales := []f32{len: num_groups}
	mut packed := []u8{len: bf16_vals.len / 2}
	for g := 0; g < num_groups; g++ {
		base := g * gs
		mut amax := f32(0.0)
		for i := 0; i < gs; i++ {
			v := math.abs(bf16_to_f32(bf16_vals[base + i]))
			if v > amax {
				amax = v
			}
		}
		sc := if amax > 0.0 { amax / 6.0 } else { f32(1.0) }
		scales[g] = sc
		inv_sc := f32(1.0) / sc
		for i := 0; i < gs; i += 2 {
			n0 := quantize_nvfp4_nibble(bf16_to_f32(bf16_vals[base + i]) * inv_sc)
			n1 := quantize_nvfp4_nibble(bf16_to_f32(bf16_vals[base + i + 1]) * inv_sc)
			packed[(base + i) / 2] = (n0 & 0x0f) | ((n1 & 0x0f) << 4)
		}
	}
	return PackedWeightBlock{
		target_format: .nvfp4
		group_size:    gs
		num_elements:  bf16_vals.len
		packed_bytes:  packed
		scales:        scales
	}
}

pub fn dequant_nvfp4_block(blk PackedWeightBlock) []f32 {
	mut out := []f32{len: blk.num_elements}
	for i := 0; i < blk.num_elements; i++ {
		b := blk.packed_bytes[i / 2]
		nib := if (i & 1) == 0 { b & 0x0f } else { (b >> 4) & 0x0f }
		sc := blk.scales[i / blk.group_size]
		out[i] = dequant_nvfp4_nibble(nib) * sc
	}
	return out
}

// pack_mxfp8_ue8m0_to_fp8_e4m3 converts MXFP8 blocks with UE8M0 shared exponents into
// normalized FP8 E4M3 payloads with per-block float scales.
pub fn pack_mxfp8_ue8m0_to_fp8_e4m3(mxfp8_vals []u8, ue8m0_exps []u8, block_size int) !PackedWeightBlock {
	bs := if block_size > 0 { block_size } else { 32 }
	if mxfp8_vals.len == 0 || mxfp8_vals.len % bs != 0 {
		return error('mxfp8_vals length ${mxfp8_vals.len} must be non-zero multiple of ${bs}')
	}
	num_blocks := mxfp8_vals.len / bs
	if ue8m0_exps.len != num_blocks {
		return error('ue8m0_exps length ${ue8m0_exps.len} != num_blocks ${num_blocks}')
	}
	mut scales := []f32{len: num_blocks}
	for b := 0; b < num_blocks; b++ {
		if ue8m0_exps[b] == 0xff {
			scales[b] = f32(math.nan())
			continue
		}
		exp_unbiased := int(ue8m0_exps[b]) - 127
		scales[b] = f32(math.pow(2.0, f64(exp_unbiased)))
	}
	return PackedWeightBlock{
		target_format: .fp8_e4m3
		group_size:    bs
		num_elements:  mxfp8_vals.len
		packed_bytes:  mxfp8_vals.clone()
		scales:        scales
	}
}

// --- .espack Tensor Archive & Load-Time Codec Pipeline ---

const espack_rans_table_bytes = 4 + 256 * 4

// encode_espack_rans256_archive packs a byte symbol stream into a CRC32C-checked
// .espack archive with quant=rans_256, embedding the 256-bin frequency table.
pub fn encode_espack_rans256_archive(arch string, syms []u8) ![]u8 {
	if syms.len == 0 {
		return error('encode_espack_rans256_archive requires non-empty input')
	}
	mut freq := [256]u32{}
	for s in syms {
		freq[int(s)]++
	}
	bitstream := rans256_encode_symbols(syms, freq)!
	payload_len := u64(espack_rans_table_bytes + bitstream.len)
	hdr := encode_espack_header(EspackHeader{
		version:       1
		arch:          arch
		quant:         .rans_256
		tensor_count:  1
		payload_bytes: payload_len
	})
	mut out := []u8{cap: hdr.len + int(payload_len)}
	out << hdr
	manifest.q4bin_put_u32(mut out, u32(syms.len))
	for i := 0; i < 256; i++ {
		manifest.q4bin_put_u32(mut out, freq[i])
	}
	out << bitstream
	return out
}

// decode_espack_rans256_archive parses a .espack rans_256 archive, validates
// header CRC32C and payload bounds, and decodes the exact original symbols.
pub fn decode_espack_rans256_archive(archive []u8) !(EspackHeader, []u8) {
	hdr := parse_espack_header(archive)!
	if hdr.quant != .rans_256 {
		return error('expected .espack quant=rans_256, got ${hdr.quant}')
	}
	hdr_len := 36 + hdr.arch.len
	if archive.len < hdr_len + espack_rans_table_bytes {
		return error('.espack rans_256 payload truncated: ${archive.len - hdr_len} < ${espack_rans_table_bytes}')
	}
	actual_payload := u64(archive.len - hdr_len)
	if actual_payload != hdr.payload_bytes {
		return error('.espack rans_256 payload size mismatch: header=${hdr.payload_bytes} actual=${actual_payload}')
	}
	sym_count := int(rd_u32_le(archive, hdr_len))
	if sym_count <= 0 {
		return error('.espack rans_256 invalid symbol count: ${sym_count}')
	}
	mut freq := [256]u32{}
	for i := 0; i < 256; i++ {
		freq[i] = rd_u32_le(archive, hdr_len + 4 + i * 4)
	}
	bitstream := archive[hdr_len + espack_rans_table_bytes..]
	syms := rans256_decode_symbols(bitstream, freq, sym_count)!
	return hdr, syms
}

// encode_espack_f32_to_nvfp4 optionally applies orthogonal Prism Hadamard
// rotation, rounds FP32 weights to BF16, and packs into NVFP4 E2M1 blocks.
pub fn encode_espack_f32_to_nvfp4(weights []f32, group_size int, apply_hadamard bool) !PackedWeightBlock {
	if weights.len == 0 {
		return error('encode_espack_f32_to_nvfp4 requires non-empty weights')
	}
	prepared := if apply_hadamard { prism_hadamard_rotate(weights)! } else { weights }
	mut bf16 := []u16{len: prepared.len}
	for i, v in prepared {
		bf16[i] = f32_to_bf16(v)
	}
	return pack_bf16_to_nvfp4(bf16, group_size)
}

// decode_espack_nvfp4_to_f32 dequantizes an NVFP4 PackedWeightBlock back to FP32,
// optionally applying the inverse (self-inverse) orthogonal Prism Hadamard rotation.
pub fn decode_espack_nvfp4_to_f32(blk PackedWeightBlock, inverse_hadamard bool) ![]f32 {
	if blk.target_format != .nvfp4 {
		return error('decode_espack_nvfp4_to_f32 expected nvfp4 block, got ${blk.target_format}')
	}
	deq := dequant_nvfp4_block(blk)
	if inverse_hadamard {
		return prism_hadamard_rotate(deq)
	}
	return deq
}

// convert_espack_mxfp8_block converts raw MXFP8 payloads with UE8M0 shared
// exponents into normalized FP8_E4M3 PackedWeightBlock descriptors.
pub fn convert_espack_mxfp8_block(mxfp8_vals []u8, ue8m0_exps []u8, block_size int) !PackedWeightBlock {
	return pack_mxfp8_ue8m0_to_fp8_e4m3(mxfp8_vals, ue8m0_exps, block_size)
}
