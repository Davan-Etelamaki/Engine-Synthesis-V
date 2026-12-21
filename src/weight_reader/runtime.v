module weight_reader

import math
import runtime

// Strictly generic neural-network primitives ONLY.
// Zero weight-analysis logic, zero norms, zero percentiles, zero z-scores, zero heuristics.

pub fn runtime_num_threads() int {
	n := runtime.nr_cpus()
	if n <= 1 {
		return 1
	}
	if n > 8 {
		return 8
	}
	return n
}

fn linear_worker(x_ptr &f32, w_ptr &f32, b_ptr &f32, out_ptr &f32, r0 int, r1 int, in_d int, out_d int) {
	unsafe {
		if in_d == 1 {
			for i in r0 .. r1 {
				xv := x_ptr[i]
				y_off := i * out_d
				for o in 0 .. out_d {
					out_ptr[y_off + o] = b_ptr[o] + xv * w_ptr[o]
				}
			}
			return
		}
		for i in r0 .. r1 {
			x_off := i * in_d
			y_off := i * out_d
			for o in 0 .. out_d {
				w_off := o * in_d
				mut acc := b_ptr[o]
				for k in 0 .. in_d {
					acc += x_ptr[x_off + k] * w_ptr[w_off + k]
				}
				out_ptr[y_off + o] = acc
			}
		}
	}
}

pub fn linear(x Tensor2D, w Tensor2D, b []f32) Tensor2D {
	// x: (N, in_dim), w: (out_dim, in_dim), b: (out_dim) -> (N, out_dim)
	n := x.rows
	in_d := x.cols
	out_d := w.rows
	mut out := []f32{len: n * out_d}
	n_threads := runtime_num_threads()
	if n_threads > 1 && n * out_d >= 65536 {
		mut threads := []thread{cap: n_threads}
		chunk := (n + n_threads - 1) / n_threads
		for t in 0 .. n_threads {
			r0 := t * chunk
			if r0 >= n {
				break
			}
			mut r1 := r0 + chunk
			if r1 > n {
				r1 = n
			}
			threads << spawn linear_worker(x.data.data, w.data.data, b.data, out.data, r0, r1, in_d, out_d)
		}
		threads.wait()
		return Tensor2D{
			rows: n
			cols: out_d
			data: out
		}
	}
	linear_worker(x.data.data, w.data.data, b.data, out.data, 0, n, in_d, out_d)
	return Tensor2D{
		rows: n
		cols: out_d
		data: out
	}
}

pub fn relu(x Tensor2D) Tensor2D {
	mut out := []f32{len: x.data.len}
	for i, v in x.data {
		out[i] = if v > 0.0 { v } else { f32(0.0) }
	}
	return Tensor2D{
		rows: x.rows
		cols: x.cols
		data: out
	}
}

pub fn silu(x Tensor2D) Tensor2D {
	mut out := []f32{len: x.data.len}
	for i, v in x.data {
		out[i] = f32(f64(v) / (1.0 + math.exp(-f64(v))))
	}
	return Tensor2D{
		rows: x.rows
		cols: x.cols
		data: out
	}
}

pub fn logit_margins(x Tensor2D) []f32 {
	mut out := []f32{len: x.rows}
	for r in 0 .. x.rows {
		off := r * x.cols
		mut top1 := f32(-1e30)
		mut top2 := f32(-1e30)
		for c in 0 .. x.cols {
			v := x.data[off + c]
			if v > top1 {
				top2 = top1
				top1 = v
			} else if v > top2 {
				top2 = v
			}
		}
		out[r] = top1 - top2
	}
	return out
}

pub fn l2_diff_rms(a Tensor2D, b Tensor2D) f32 {
	mut acc := f64(0.0)
	for i in 0 .. a.data.len {
		d := f64(a.data[i]) - f64(b.data[i])
		acc += d * d
	}
	return f32(math.sqrt(acc / f64(a.data.len)))
}

pub fn rms_norm_tensor(x Tensor2D) Tensor2D {
	// Standard neural RMSNorm targeting canonical 0.05 RMS (zeros stay exact zero).
	mut acc := f64(0.0)
	for v in x.data {
		acc += f64(v) * f64(v)
	}
	rms := math.sqrt(acc / f64(x.data.len))
	mut out := []f32{len: x.data.len}
	if rms < 1e-7 {
		return Tensor2D{rows: x.rows, cols: x.cols, data: out}
	}
	sc := f32(0.05 / rms)
	for i, v in x.data {
		out[i] = v * sc
	}
	return Tensor2D{rows: x.rows, cols: x.cols, data: out}
}

pub fn tensor_checksum(t Tensor2D) u64 {
	mut h := u64(14695981039346656037)
	for v in t.data {
		h ^= u64(math.f32_bits(v))
		h *= u64(1099511628211)
	}
	return h
}

pub fn hadamard(a Tensor2D, b Tensor2D) Tensor2D {
	mut out := []f32{len: a.data.len}
	for i in 0 .. a.data.len {
		out[i] = a.data[i] * b.data[i]
	}
	return Tensor2D{
		rows: a.rows
		cols: a.cols
		data: out
	}
}

pub fn reduce_mean_cols(x Tensor2D, outer_rows int, inner_cols int) Tensor2D {
	// x: (outer_rows * inner_cols, D) -> (outer_rows, D)
	d := x.cols
	inv := f32(1.0) / f32(inner_cols)
	mut out := []f32{len: outer_rows * d}
	for r in 0 .. outer_rows {
		out_off := r * d
		base_row := r * inner_cols
		for c in 0 .. inner_cols {
			in_off := (base_row + c) * d
			for k in 0 .. d {
				out[out_off + k] += x.data[in_off + k]
			}
		}
		for k in 0 .. d {
			out[out_off + k] *= inv
		}
	}
	return Tensor2D{
		rows: outer_rows
		cols: d
		data: out
	}
}

pub fn reduce_mean_rows(x Tensor2D) Tensor2D {
	// x: (R, D) -> (1, D)
	r := x.rows
	d := x.cols
	inv := f32(1.0) / f32(r)
	mut out := []f32{len: d}
	for i in 0 .. r {
		off := i * d
		for k in 0 .. d {
			out[k] += x.data[off + k]
		}
	}
	for k in 0 .. d {
		out[k] *= inv
	}
	return Tensor2D{
		rows: 1
		cols: d
		data: out
	}
}

pub fn broadcast_concat(u Tensor2D, g Tensor2D) Tensor2D {
	// u: (R, Du), g: (1, Dg) -> (R, Du + Dg)
	r := u.rows
	du := u.cols
	dg := g.cols
	tot := du + dg
	mut out := []f32{len: r * tot}
	for i in 0 .. r {
		u_off := i * du
		o_off := i * tot
		for k in 0 .. du {
			out[o_off + k] = u.data[u_off + k]
		}
		for k in 0 .. dg {
			out[o_off + du + k] = g.data[k]
		}
	}
	return Tensor2D{
		rows: r
		cols: tot
		data: out
	}
}

pub fn concat_cols(a Tensor2D, b Tensor2D) Tensor2D {
	// a: (R, Da), b: (R, Db) -> (R, Da + Db)
	r := a.rows
	da := a.cols
	db := b.cols
	tot := da + db
	mut out := []f32{len: r * tot}
	for i in 0 .. r {
		a_off := i * da
		b_off := i * db
		o_off := i * tot
		for k in 0 .. da {
			out[o_off + k] = a.data[a_off + k]
		}
		for k in 0 .. db {
			out[o_off + da + k] = b.data[b_off + k]
		}
	}
	return Tensor2D{
		rows: r
		cols: tot
		data: out
	}
}

pub fn gqa_repeat_rows(x Tensor2D, repeat int) Tensor2D {
	// Purely structural row repetition for GQA KV-head alignment: (N_kv, D) -> (N_kv * repeat, D)
	d := x.cols
	mut out := []f32{len: x.rows * repeat * d}
	for r in 0 .. x.rows {
		src_off := r * d
		for rep in 0 .. repeat {
			dst_off := (r * repeat + rep) * d
			for k in 0 .. d {
				out[dst_off + k] = x.data[src_off + k]
			}
		}
	}
	return Tensor2D{
		rows: x.rows * repeat
		cols: d
		data: out
	}
}

pub fn argmax_rows(x Tensor2D) []int {
	mut out := []int{len: x.rows}
	for r in 0 .. x.rows {
		off := r * x.cols
		mut best_i := 0
		mut best_v := x.data[off]
		for c in 1 .. x.cols {
			v := x.data[off + c]
			if v > best_v {
				best_v = v
				best_i = c
			}
		}
		out[r] = best_i
	}
	return out
}

pub fn argmax_vec(v []f32) int {
	mut best_i := 0
	mut best_v := v[0]
	for i in 1 .. v.len {
		if v[i] > best_v {
			best_v = v[i]
			best_i = i
		}
	}
	return best_i
}

pub fn topk_indices_for_class(logits Tensor2D, classes []int, target_class int, k int) []int {
	// Pure generic top-K index selection over rows assigned to target_class, ranked by logits[:, target_class].
	mut best_idx := []int{cap: k}
	mut best_val := []f32{cap: k}
	for r in 0 .. logits.rows {
		if classes[r] != target_class {
			continue
		}
		v := logits.data[r * logits.cols + target_class]
		if best_idx.len < k {
			best_idx << r
			best_val << v
			// Keep sorted descending
			mut j := best_idx.len - 1
			for j > 0 && best_val[j] > best_val[j - 1] {
				tmp_v := best_val[j - 1]
				best_val[j - 1] = best_val[j]
				best_val[j] = tmp_v
				tmp_i := best_idx[j - 1]
				best_idx[j - 1] = best_idx[j]
				best_idx[j] = tmp_i
				j--
			}
		} else if k > 0 && v > best_val[k - 1] {
			best_idx[k - 1] = r
			best_val[k - 1] = v
			mut j := k - 1
			for j > 0 && best_val[j] > best_val[j - 1] {
				tmp_v := best_val[j - 1]
				best_val[j - 1] = best_val[j]
				best_val[j] = tmp_v
				tmp_i := best_idx[j - 1]
				best_idx[j - 1] = best_idx[j]
				best_idx[j] = tmp_i
				j--
			}
		}
	}
	return best_idx
}
