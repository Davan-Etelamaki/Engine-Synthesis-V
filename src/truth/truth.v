module truth

import encoding.binary
import math
import os
import draft

pub struct BuildIdentity {
pub:
	engine_sha   string
	kernel_abi   string = 'es_kernels_v1'
	model_dir    string
	kv_cache_fmt string = 'nvfp4_sealkv'
}

pub struct ConformanceResult {
pub:
	vector_name string
	passed      bool
	max_abs_err f64
	detail      string
}

fn decode_e4m3fn(b u8) f32 {
	sign := if (b & 0x80) != 0 { f32(-1.0) } else { f32(1.0) }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 0 {
		return sign * (f32(mant) / 8.0) * f32(math.pow(2.0, -6))
	}
	if exp == 15 && mant == 7 {
		return f32(0.0)
	}
	return sign * (f32(1.0) + f32(mant) / 8.0) * f32(math.pow(2.0, exp - 7))
}

fn decode_e2m1_nibble(n u8) f32 {
	mags := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
	mag := mags[int(n & 7)]
	return if (n & 8) != 0 { -mag } else { mag }
}

fn splitmix64(x u64) u64 {
	mut z := x ^ 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

pub fn verify_nvfp4_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 12 || data[0..8].bytestr() != 'ESVECNP4' {
		return error('bad nvfp4 vector header: ${path}')
	}
	count := int(binary.little_endian_u32(data[8..12]))
	packed_off := 12
	scales_off := packed_off + count / 2
	exp_off := scales_off + count / 16
	if data.len < exp_off + count * 4 {
		return error('truncated nvfp4 vector: ${path}')
	}
	mut max_err := f64(0.0)
	for i := 0; i < count; i++ {
		byte_val := data[packed_off + i / 2]
		nibble := if (i % 2) == 0 { byte_val & 0x0f } else { (byte_val >> 4) & 0x0f }
		sc := decode_e4m3fn(data[scales_off + i / 16])
		got := decode_e2m1_nibble(nibble) * sc
		bits := binary.little_endian_u32(data[exp_off + i * 4..exp_off + i * 4 + 4])
		want := math.f32_from_bits(bits)
		err := math.abs(f64(got) - f64(want))
		if err > max_err {
			max_err = err
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed: max_err <= 1e-6
		max_abs_err: max_err
		detail: '${count} elements checked'
	}
}

pub fn verify_page_hash_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 12 || data[0..8].bytestr() != 'ESVECPH1' {
		return error('bad page_hash vector header: ${path}')
	}
	num_cases := int(binary.little_endian_u32(data[8..12]))
	mut off := 12
	for c := 0; c < num_cases; c++ {
		prev_h := binary.little_endian_u64(data[off..off + 8])
		off += 8
		ntoks := int(binary.little_endian_u32(data[off..off + 4]))
		off += 4
		mut h := prev_h
		for _ in 0 .. ntoks {
			tok := u64(binary.little_endian_u32(data[off..off + 4]))
			off += 4
			h = splitmix64(h ^ (tok + 0x517cc1b727220a95))
		}
		want := binary.little_endian_u64(data[off..off + 8])
		off += 8
		if h != want {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed: false
				max_abs_err: 1.0
				detail: 'case ${c} hash mismatch'
			}
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed: true
		max_abs_err: 0.0
		detail: '${num_cases} chained hash cases checked'
	}
}

pub fn verify_store_mmap_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 16 || data[0..8].bytestr() != 'ESVECGS1' {
		return error('bad store_mmap vector header: ${path}')
	}
	cap := int(binary.little_endian_u32(data[8..12]))
	npairs := int(binary.little_endian_u32(data[12..16]))
	mut store := draft.new_mmap_store('', cap)
	mut expected := map[u64]u32{}
	mut off := 16
	for _ in 0 .. npairs {
		k := binary.little_endian_u64(data[off..off + 8])
		v := binary.little_endian_u32(data[off + 8..off + 12])
		off += 12
		store.insert(k, v)
		expected[k] = v
	}
	for k, want in expected {
		got := store.lookup(k) or {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed: false
				max_abs_err: 1.0
				detail: 'missing key ${k}'
			}
		}
		if got != want {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed: false
				max_abs_err: 1.0
				detail: 'key ${k}: got ${got}, want ${want}'
			}
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed: true
		max_abs_err: 0.0
		detail: '${npairs} store ops verified'
	}
}

pub fn run_all_conformance(dir string) ![]ConformanceResult {
	mut results := []ConformanceResult{}
	results << verify_nvfp4_vector(os.join_path(dir, 'nvfp4_quant_dequant.bin'))!
	results << verify_page_hash_vector(os.join_path(dir, 'page_hash.bin'))!
	results << verify_store_mmap_vector(os.join_path(dir, 'store_mmap.bin'))!
	return results
}

pub fn check_telemetry_invariants(acc_a u64, acc_w u64) bool {
	return acc_w == 0 || acc_a <= acc_w
}
