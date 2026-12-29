// Scope: CPU unit proofs for the Qwen-Image GPU pipeline test-support helpers
//        (BF16 encoding, deterministic tensor generation, safetensors writer and
//        recursive directory snapshotting) split out of the GPU parity test.
// Targets: qpg_u16_le, qpg_f32_to_bf16, qpg_bf16_to_f32, qpg_rel_l2_and_max_abs,
//          qpg_det_f32, qpg_write_safetensors, qpg_dir_snapshot.
// Invariants: helpers stay pure/deterministic on host; no CUDA calls are made.
module gpu_pipeline

import crypto.sha256
import encoding.binary
import encoding.hex
import math
import os
import diffusion.core

$if !cuda ? {
struct QpgTensor {
	name  string
	dtype string
	shape []i64
	bytes []u8
}

fn qpg_u16_le(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn qpg_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn qpg_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn qpg_f32_arr_to_bf16_bytes(vals []f32) []u8 {
	mut words := []u16{len: vals.len}
	for i, v in vals {
		words[i] = qpg_f32_to_bf16(v)
	}
	return qpg_u16_le(words)
}

fn qpg_det_f32(n int, seed u64, amp f32) []f32 {
	raw := core.philox_randn_f32(seed, n)
	mut out := []f32{len: n}
	for i, v in raw {
		out[i] = v * amp
	}
	return out
}

fn qpg_rel_l2_and_max_abs(got []f32, want []f32) (f64, f64) {
	assert got.len == want.len, 'length mismatch: got=${got.len} want=${want.len}'
	mut num := 0.0
	mut den := 0.0
	mut max_abs := 0.0
	for i := 0; i < got.len; i++ {
		g := f64(got[i])
		w := f64(want[i])
		diff := g - w
		num += diff * diff
		den += w * w
		ad := math.abs(diff)
		if ad > max_abs {
			max_abs = ad
		}
	}
	rel := if den > 1e-24 { math.sqrt(num / den) } else { math.sqrt(num) }
	return rel, max_abs
}

fn qpg_write_safetensors(path string, tensors []QpgTensor) string {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	mut parts := []string{cap: tensors.len}
	mut offset := u64(0)
	for t in tensors {
		mut dims := []string{cap: t.shape.len}
		for d in t.shape {
			dims << d.str()
		}
		end := offset + u64(t.bytes.len)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${dims.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr_bytes := '{${parts.join(',')}}'.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + int(offset)}
	binary.little_endian_put_u64(mut buf[..8], u64(hdr_bytes.len))
	for i, b in hdr_bytes {
		buf[8 + i] = b
	}
	mut pos := 8 + hdr_bytes.len
	for t in tensors {
		for b in t.bytes {
			buf[pos] = b
			pos++
		}
	}
	os.write_file_array(path, buf) or { panic(err) }
	return hex.encode(sha256.sum(buf))
}

fn qpg_dir_snapshot(dir string) []string {
	mut out := []string{}
	entries := os.ls(dir) or { return out }
	for e in entries {
		full := os.join_path(dir, e)
		if os.is_dir(full) {
			for child in qpg_dir_snapshot(full) {
				out << child
			}
		} else {
			out << full
		}
	}
	out.sort()
	return out
}
}

fn test_qpg_bf16_roundtrip_and_endian() {
	assert qpg_f32_to_bf16(1.0) == 0x3f80
	assert qpg_f32_to_bf16(-2.0) == 0xc000
	assert qpg_bf16_to_f32(0x3f80) == 1.0
	assert qpg_bf16_to_f32(0xc000) == -2.0
	// 1.5 is exactly representable in BF16 and must round-trip bit-exactly.
	assert qpg_bf16_to_f32(qpg_f32_to_bf16(1.5)) == 1.5
	le := qpg_u16_le([u16(0x1234), 0x00ff])
	assert le == [u8(0x34), 0x12, 0xff, 0x00]
	bytes_arr := qpg_f32_arr_to_bf16_bytes([f32(1.0), -2.0])
	assert bytes_arr == [u8(0x80), 0x3f, 0x00, 0xc0]
}

fn test_qpg_rel_l2_and_max_abs_metric() {
	rel_l2, max_abs := qpg_rel_l2_and_max_abs([f32(3.0), 0.0], [0.0, 4.0])
	assert (rel_l2 - 1.25) < 1e-9 && (rel_l2 - 1.25) > -1e-9
	assert (max_abs - 4.0) < 1e-9 && (max_abs - 4.0) > -1e-9
	zero_rel, zero_max := qpg_rel_l2_and_max_abs([f32(1.0), 2.0], [1.0, 2.0])
	assert zero_rel == 0.0 && zero_max == 0.0
}

fn test_qpg_det_f32_deterministic_and_snapshot_safetensors() {
	a := qpg_det_f32(16, 12345, 0.5)
	b := qpg_det_f32(16, 12345, 0.5)
	c := qpg_det_f32(16, 12346, 0.5)
	assert a == b
	assert a != c
	tmp := os.join_path(os.temp_dir(), 'esv_qpg_helpers_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }
	ts := [
		QpgTensor{'w.b', 'BF16', [i64(2)], qpg_f32_arr_to_bf16_bytes([f32(1.0), -2.0])},
	]
	digest := qpg_write_safetensors(os.join_path(tmp, 'model.safetensors'), ts)
	assert digest.len == 64
	raw := os.read_file_array[u8](os.join_path(tmp, 'model.safetensors'))
	assert raw.len > 8
	hdr_len := int(raw[0]) | (int(raw[1]) << 8) | (int(raw[2]) << 16) | (int(raw[3]) << 24) |
		(int(raw[4]) << 32) | (int(raw[5]) << 40) | (int(raw[6]) << 48) | (int(raw[7]) << 56)
	assert hdr_len > 0 && hdr_len + 8 + 4 == raw.len
	data := raw[hdr_len + 8..]
	assert data == [u8(0x80), 0x3f, 0x00, 0xc0]
	os.mkdir_all(os.join_path(tmp, 'nested', 'sub')) or { panic(err) }
	os.write_file(os.join_path(tmp, 'nested', 'z.bin'), 'z') or { panic(err) }
	os.write_file(os.join_path(tmp, 'nested', 'sub', 'a.bin'), 'a') or { panic(err) }
	snap := qpg_dir_snapshot(tmp)
	expected_tail := [os.join_path(tmp, 'nested', 'sub', 'a.bin'), os.join_path(tmp, 'nested', 'z.bin')]
	assert snap[snap.len - 2..] == expected_tail
}
