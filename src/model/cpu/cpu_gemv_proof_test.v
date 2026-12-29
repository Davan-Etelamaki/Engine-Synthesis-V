// CPU BF16 GEMV and argmax numerical equivalence tests.
//
// Scope & shapes:
//   - Single-threaded path (out_d < 256): (13, 37), (1, 5), (7, 65).
//   - Multi-threaded pool dispatch path (out_d >= 256): 12 rounds of (317, 73).
//   - Argmax reduction across cacheline-isolated slots at (317, 73) and
//     fewer-rows-than-threads cases (1, 5, 13) to cover idle worker slices.
//
// Invariants:
//   - Every output row matches an FP64 BF16-decoded dot product within 1e-4.
//   - Argmax matches the exact FP64 maximum index across all rows.
module cpu

import math
import sys.cpu_ops

fn f32_to_bf16_bits(v f32) u16 {
	bits := math.f32_bits(v)
	return u16((bits + u32(0x7fff) + ((bits >> 16) & u32(1))) >> 16)
}

fn bf16_bits_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn run_gemv_equivalence(out_d int, in_d int, seed int) f64 {
	mut w := []u16{len: out_d * in_d}
	mut x := []f32{len: in_d}
	mut out := []f32{len: out_d}

	for c in 0 .. in_d {
		val := f32(math.sin(f64(c + 1 + seed * 7) * 0.37))
		x[c] = val
	}
	for r in 0 .. out_d {
		for c in 0 .. in_d {
			v := f32(math.cos(f64((r + 1) * 13 + (c + 1) * 5 + seed * 11) * 0.19))
			w[r * in_d + c] = f32_to_bf16_bits(v)
		}
	}

	cpu_ops.cpu_bf16_gemv(w.data, x.data, out.data, i32(out_d), i32(in_d))

	mut max_diff := f64(0.0)
	for r in 0 .. out_d {
		mut ref := f64(0.0)
		for c in 0 .. in_d {
			ref += f64(bf16_bits_to_f32(w[r * in_d + c])) * f64(x[c])
		}
		diff := math.abs(f64(out[r]) - ref)
		if diff > max_diff {
			max_diff = diff
		}
		assert diff < 1e-4, 'out_d=${out_d} in_d=${in_d} r=${r} got=${out[r]} ref=${ref} diff=${diff}'
	}
	return max_diff
}

fn test_cpu_bf16_gemv_non_multiple_of_4_and_pool_dispatches() {
	// Single-threaded path (< 256 rows), non-multiple-of-4 rows and non-multiple-of-16 cols.
	assert run_gemv_equivalence(13, 37, 1) < 1e-4
	assert run_gemv_equivalence(1, 5, 2) < 1e-4
	assert run_gemv_equivalence(7, 65, 3) < 1e-4

	// Multi-threaded lock-free pool dispatch path (>= 256 rows), multiple consecutive dispatches.
	for round in 0 .. 12 {
		assert run_gemv_equivalence(317, 73, 10 + round) < 1e-4
	}
}

fn test_cpu_bf16_argmax_cacheline_isolated_slots() {
	out_d := 317
	in_d := 73
	mut w := []u16{len: out_d * in_d}
	mut x := []f32{len: in_d}
	for c in 0 .. in_d {
		x[c] = f32(math.sin(f64(c + 1) * 0.23))
	}
	mut best_ref_i := 0
	mut best_ref_v := f64(-1e30)
	for r in 0 .. out_d {
		mut acc := f64(0.0)
		for c in 0 .. in_d {
			v := f32(math.cos(f64((r + 3) * 17 + (c + 1) * 3) * 0.11))
			b := f32_to_bf16_bits(v)
			w[r * in_d + c] = b
			acc += f64(bf16_bits_to_f32(b)) * f64(x[c])
		}
		if acc > best_ref_v {
			best_ref_v = acc
			best_ref_i = r
		}
	}
	got_i := int(cpu_ops.cpu_bf16_argmax(w.data, x.data, i32(out_d), i32(in_d)))
	assert got_i == best_ref_i, 'argmax mismatch: got=${got_i} ref=${best_ref_i}'
}

fn test_cpu_bf16_argmax_fewer_rows_than_threads() {
	in_d := 37
	mut x := []f32{len: in_d}
	for c in 0 .. in_d {
		x[c] = f32(math.cos(f64(c + 2) * 0.29))
	}
	for out_d in [1, 5, 13] {
		mut w := []u16{len: out_d * in_d}
		mut best_ref_i := 0
		mut best_ref_v := f64(-1e30)
		for r in 0 .. out_d {
			mut acc := f64(0.0)
			for c in 0 .. in_d {
				v := f32(math.sin(f64((r + 1) * 19 + (c + 1) * 7 + out_d * 3) * 0.17))
				b := f32_to_bf16_bits(v)
				w[r * in_d + c] = b
				acc += f64(bf16_bits_to_f32(b)) * f64(x[c])
			}
			if acc > best_ref_v {
				best_ref_v = acc
				best_ref_i = r
			}
		}
		got_i := int(cpu_ops.cpu_bf16_argmax(w.data, x.data, i32(out_d), i32(in_d)))
		assert got_i == best_ref_i, 'small argmax out_d=${out_d}: got=${got_i} ref=${best_ref_i}'
	}
}
