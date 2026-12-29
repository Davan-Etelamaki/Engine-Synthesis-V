module fitq

// FITQ conformance vectors (CC-BY-4.0):
// rows.fitq, ends.fitq, drafter.fitq and EXPECTED.json (fitq-golden/1).
// Verifies every tensor's decoded values bit-exactly (sha256 of little-endian fp32 /
// raw bytes / sign bytes) and spot-checks first16 values.

import crypto.sha256
import encoding.base64
import json2
import math
import os

fn fitq_test_jget(m map[string]json2.Any, key string) json2.Any {
	return m[key] or { panic('golden EXPECTED.json missing key ${key}') }
}

fn fitq_test_vectors_dir() string {
	return os.join_path(os.dir(@FILE), '..', 'fitq_vectors')
}

fn fitq_test_f32_le(vals []f32) []u8 {
	mut out := []u8{cap: vals.len * 4}
	for v in vals {
		b := math.f32_bits(v)
		out << u8(b & 0xff)
		out << u8((b >> 8) & 0xff)
		out << u8((b >> 16) & 0xff)
		out << u8((b >> 24) & 0xff)
	}
	return out
}

fn fitq_test_close(a f32, b f64, tol f64) bool {
	return math.abs(f64(a) - b) <= tol
}

fn fitq_test_check_first16(vals []f32, exp_arr []json2.Any, label string) {
	assert vals.len >= exp_arr.len, '${label}: fewer than ${exp_arr.len} values'
	for i in 0 .. exp_arr.len {
		ev := exp_arr[i].f64()
		assert fitq_test_close(vals[i], ev, 1e-6), '${label}[${i}]: ${vals[i]} != ${ev}'
	}
}

fn test_fitq_golden_vectors_all_tensors() {
	dir := fitq_test_vectors_dir()
	exp_txt := os.read_file(os.join_path(dir, 'EXPECTED.json'))!
	root := json2.decode[json2.Any](exp_txt)!.as_map()
	assert fitq_test_jget(root, 'format').str() == 'fitq-golden/1'
	files := fitq_test_jget(root, 'files').as_map()
	mut total_tensors := 0
	for fname in ['rows.fitq', 'ends.fitq', 'drafter.fitq'] {
		path := os.join_path(dir, fname)
		raw := os.read_file(path)!.bytes()
		ent := fitq_test_jget(files, fname).as_map()
		assert sha256.sum(raw).hex() == fitq_test_jget(ent, 'file_sha256').str(), '${fname}: file_sha256 mismatch'
		assert u64(raw.len) == u64(fitq_test_jget(ent, 'bytes').int()), '${fname}: byte count mismatch'
		f := fitq_open_file(path)!
		tensors := fitq_test_jget(ent, 'tensors').as_map()
		assert f.tensor_names.len == tensors.len, '${fname}: tensor count'
		for tn in f.tensor_names {
			info := f.tensors[tn]
			e := fitq_test_jget(tensors, tn).as_map()
			kind := fitq_test_jget(e, 'kind').str()
			assert kind == info.kind_name, '${fname}:${tn}: kind ${kind} != ${info.kind_name}'
			if kind != 'signs' {
				eshape := fitq_test_jget(e, 'shape').as_array()
				assert eshape.len == info.shape.len, '${fname}:${tn}: shape rank'
				for si, sd in eshape {
					assert i64(sd.int()) == info.shape[si], '${fname}:${tn}: shape[${si}]'
				}
			}
			if kind == 'signs' {
				neg := fitq_decode_tensor_signs(f, tn)!
				assert int(fitq_test_jget(e, 'n').int()) == info.n
				assert int(fitq_test_jget(e, 'block').int()) == info.block
				assert sha256.sum(neg).hex() == fitq_test_jget(e, 'neg_sha256').str(), '${fname}:${tn}: neg_sha256'
				first := fitq_test_jget(e, 'first16_neg').as_array()
				for i in 0 .. first.len {
					assert int(neg[i]) == first[i].int(), '${fname}:${tn}: first16_neg[${i}]'
				}
				// signs -> +-1 fp32
				sv := fitq_decode_tensor_rotated_f32(f, tn)!
				for i in 0 .. first.len {
					assert sv[i] == if first[i].int() != 0 { f32(-1.0) } else { f32(1.0) }
				}
			} else if kind == 'exact' {
				data := fitq_read_part(f, tn, 'data')!
				assert sha256.sum(data).hex() == fitq_test_jget(e, 'raw_sha256').str(), '${fname}:${tn}: raw_sha256'
				assert info.dtype == fitq_test_jget(e, 'dtype').str(), '${fname}:${tn}: dtype'
				// exact -> fp32 must have the expected length and be finite where input is finite.
				vals := fitq_decode_tensor_f32(f, tn)!
				mut prod := 1
				for d in info.shape {
					prod *= int(d)
				}
				assert vals.len == prod, '${fname}:${tn}: exact fp32 length'
			} else if kind == 'packed' || kind == 'plain8' {
				rot := fitq_decode_tensor_rotated_f32(f, tn)!
				orig := fitq_decode_tensor_f32(f, tn)!
				assert sha256.sum(fitq_test_f32_le(rot)).hex() == fitq_test_jget(e, 'rotated_f32_sha256').str(), '${fname}:${tn}: rotated_f32_sha256'
				// Rotated basis is bit-exact; original basis follows the §7.4 per-row rule:
				// max_j |W[r,j] - ref[r,j]| <= 2^-22 * max_j |ref[r,j]| (exact for all-zero rows).
				ref_raw := base64.decode_strict(fitq_test_jget(e, 'orig_f32_b64').str())!
				assert ref_raw.len == orig.len * 4
				nrows := int(info.shape[0])
				ncols := int(info.shape[1])
				for r in 0 .. nrows {
					mut row_max := f64(0)
					for c in 0 .. ncols {
						refv := math.f32_from_bits(u32(ref_raw[(r * ncols + c) * 4]) | (u32(ref_raw[(r * ncols + c) * 4 + 1]) << 8) | (u32(ref_raw[(r * ncols + c) * 4 + 2]) << 16) | (u32(ref_raw[(r * ncols + c) * 4 + 3]) << 24))
						av := math.abs(f64(refv))
						if av > row_max {
							row_max = av
						}
					}
					mut row_diff := f64(0)
					for c in 0 .. ncols {
						refv := math.f32_from_bits(u32(ref_raw[(r * ncols + c) * 4]) | (u32(ref_raw[(r * ncols + c) * 4 + 1]) << 8) | (u32(ref_raw[(r * ncols + c) * 4 + 2]) << 16) | (u32(ref_raw[(r * ncols + c) * 4 + 3]) << 24))
						d := math.abs(f64(orig[r * ncols + c]) - f64(refv))
						if d > row_diff {
							row_diff = d
						}
					}
					lim := row_max * f64(1.0) / f64(4194304.0)
					assert row_diff <= lim, '${fname}:${tn}: row ${r} orig error ${row_diff} > ${lim}'
				}
				fitq_test_check_first16(rot, fitq_test_jget(e, 'first16_rotated').as_array(), '${fname}:${tn}:rot')
				fitq_test_check_first16(orig, fitq_test_jget(e, 'first16_orig').as_array(), '${fname}:${tn}:orig')
				assert fitq_f32_finite(rot) && fitq_f32_finite(orig), '${fname}:${tn}: non-finite weight'
				// f16 / bf16 decode paths agree with fp32 bit rounding.
				f16 := fitq_decode_tensor_f16_bits(f, tn)!
				assert f16.len == orig.len
				bf16 := fitq_decode_tensor_bf16_bits(f, tn)!
				assert bf16.len == orig.len
				for vi in 0 .. orig.len {
					assert f16[vi] == fitq_f32_to_f16_bits(orig[vi]), '${fname}:${tn}: f16 bits mismatch at ${vi}: 0x${f16[vi]:04x} != 0x${fitq_f32_to_f16_bits(orig[vi]):04x}'
					assert bf16[vi] == fitq_bf16_from_f32(orig[vi]), '${fname}:${tn}: bf16 bits mismatch at ${vi}: 0x${bf16[vi]:04x} != 0x${fitq_bf16_from_f32(orig[vi]):04x}'
				}
			} else {
				// int8row / packedrow: values are in the original basis (no rotation).
				vals := fitq_decode_tensor_rotated_f32(f, tn)!
				orig := fitq_decode_tensor_f32(f, tn)!
				assert vals == orig, '${fname}:${tn}: table decode must be basis-identical'
				assert sha256.sum(fitq_test_f32_le(vals)).hex() == fitq_test_jget(e, 'values_f32_sha256').str(), '${fname}:${tn}: values_f32_sha256'
				fitq_test_check_first16(vals, fitq_test_jget(e, 'first16').as_array(), '${fname}:${tn}:vals')
				code := fitq_test_jget(e, 'code')
				if code !is json2.Null {
					assert info.has_code && info.code_name == code.str(), '${fname}:${tn}: code'
				}
				// int8 decode path: i8(int(q) - 128)
				i8v := fitq_decode_tensor_int8(f, tn)!
				qv := fitq_decode_tensor_q(f, tn)!
				assert i8v.len == qv.len
				for i in 0 .. qv.len {
					assert int(i8v[i]) == int(qv[i]) - 128
				}
			}
			total_tensors++
		}
	}
	assert total_tensors == 30, 'golden vectors total tensor count: ${total_tensors}'
}

fn test_fitq_golden_folder_and_drafter_pairing() {
	dir := fitq_test_vectors_dir()
	rows_path := os.join_path(dir, 'rows.fitq')
	raw := os.read_file(rows_path)!.bytes()
	tmp := os.join_path(os.temp_dir(), 'es_fitq_folder_${os.getpid()}')
	os.mkdir_all(tmp) or { assert false, '${err}' }
	defer {
		os.rmdir_all(tmp) or {}
	}
	// zero .fitq files -> refuse
	mut none_refused := false
	fitq_find_folder_file(tmp) or { none_refused = true }
	assert none_refused, 'empty folder must be refused'
	// exactly one .fitq (custom branded name) -> accepted
	model_name := 'Golden-FITQ-2.5bpw-Test.fitq'
	raw_path := os.join_path(tmp, model_name)
	mut f := os.create(raw_path) or { assert false, '${err}' }
	f.write(raw) or { assert false, '${err}' }
	f.close()
	found := fitq_find_folder_file(tmp)!
	assert os.file_name(found) == model_name
	folder := fitq_open_folder(tmp)!
	assert folder.tensor_names.len == 10
	// two .fitq files -> ambiguous folder refused
	extra := os.join_path(tmp, 'second.fitq')
	mut f2 := os.create(extra) or { assert false, '${err}' }
	f2.write(raw) or { assert false, '${err}' }
	f2.close()
	mut two_refused := false
	fitq_find_folder_file(tmp) or {
		two_refused = true
		assert err.msg().contains('multiple')
	}
	assert two_refused, 'folder with two .fitq files must be refused'
	// drafter pairs with target ends.fitq by model_type + config_sha256.
	target := fitq_open_file(os.join_path(dir, 'ends.fitq'))!
	drafter := fitq_open_file(os.join_path(dir, 'drafter.fitq'))!
	assert drafter.has_drafter
	assert target.has_meta_model
	fitq_check_drafter(drafter, target)!
	// a non-drafter file is refused
	mut bad_refused := false
	fitq_check_drafter(target, target) or { bad_refused = true }
	assert bad_refused
}

fn test_fitq_detection_helpers() {
	assert fitq_is_extension('model.fitq')
	assert fitq_is_extension('X.FITQ')
	assert !fitq_is_extension('model.gguf')
	assert fitq_detect_magic('FITQ'.bytes())
	assert !fitq_detect_magic('FIT'.bytes())
	assert !fitq_detect_magic('GGUF'.bytes())
	assert fitq_supported_container_versions() == [u32(1)]
	fitq_parse_container_version(1)!
	mut v2_refused := false
	fitq_parse_container_version(2) or { v2_refused = true }
	assert v2_refused, 'container version 2 must fail closed until a v2 spec exists'
}
