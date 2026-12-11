module kv

import math

pub enum KvCodec {
	nvfp4
	fp8_e4m3
	k8v8
	k8v4
	k4v4
	k4v4_kvlinc
	turbo4
	fp16
	kvarn
	d_lsa
	wht_q4_0
	polar_quant
	full_kv_bf16
}

pub fn parse_kv_codec(raw string) KvCodec {
	match raw.trim_space().to_lower() {
		'nvfp4', 'fp4' { return .nvfp4 }
		'fp8', 'fp8_e4m3', 'e4m3', 'e4m3fn' { return .fp8_e4m3 }
		'k8v8', 'int8', 'q8' { return .k8v8 }
		'k8v4' { return .k8v4 }
		'k4v4' { return .k4v4 }
		'k4v4_kvlinc', 'kvlinc' { return .k4v4_kvlinc }
		'turbo4', 'turboquant', 'tq4', 'tq3' { return .turbo4 }
		'fp16', 'f16' { return .fp16 }
		'kvarn', 'k4v2' { return .kvarn }
		'd_lsa', 'dlsa', 'lsa' { return .d_lsa }
		'wht_q4_0', 'whtq4' { return .wht_q4_0 }
		'polar_quant', 'polar' { return .polar_quant }
		'full_kv_bf16', 'bf16' { return .full_kv_bf16 }
		else { return .nvfp4 }
	}
}

pub fn kv_codec_name(c KvCodec) string {
	return match c {
		.nvfp4 { 'nvfp4' }
		.fp8_e4m3 { 'fp8_e4m3' }
		.k8v8 { 'k8v8' }
		.k8v4 { 'k8v4' }
		.k4v4 { 'k4v4' }
		.k4v4_kvlinc { 'k4v4_kvlinc' }
		.turbo4 { 'turbo4' }
		.fp16 { 'fp16' }
		.kvarn { 'kvarn' }
		.d_lsa { 'd_lsa' }
		.wht_q4_0 { 'wht_q4_0' }
		.polar_quant { 'polar_quant' }
		.full_kv_bf16 { 'full_kv_bf16' }
	}
}

// kv_codec_bytes_per_pair returns average bytes per (K, V) element pair (including scale overhead).
pub fn kv_codec_bytes_per_pair(c KvCodec) f64 {
	return match c {
		.kvarn { 0.8125 } // 4-bit K + 2-bit V + Sinkhorn/Hadamard scale overhead
		.d_lsa { 0.75 } // Flat latent projection compressed K/V
		.wht_q4_0 { 1.125 } // WHT-rotated 4-bit Q4_0 K + V
		.polar_quant { 1.0 } // Polar angle+radius quantized K + V
		.nvfp4 { 1.125 } // 0.5625 B/elem K + 0.5625 B/elem V (4-bit + e4m3 scale/16)
		.k4v4 { 1.125 }
		.k4v4_kvlinc { 1.078125 } // Asymmetric per-channel 4-bit K + Signed-FWHT Lloyd-Max 4-bit V
		.turbo4 { 1.3125 } // 4-bit + 1-bit QJL + 8B header per 128 elems, K + V
		.k8v4 { 1.625 } // 1.0625 B/elem K + 0.5625 B/elem V
		.fp8_e4m3 { 2.0 } // 1 B/elem K + 1 B/elem V
		.k8v8 { 2.0625 } // 1 B/elem + scale overhead, K + V
		.fp16 { 4.0 } // 2 B/elem K + 2 B/elem V
		.full_kv_bf16 { 4.0 } // 2 B/elem BF16 K + 2 B/elem BF16 V
	}
}

// kv_codec_bytes_per_token computes KV cache bytes per token across all full-attention layers.
pub fn kv_codec_bytes_per_token(c KvCodec, num_kv_layers int, num_kv_heads int, head_dim int) f64 {
	layers := if num_kv_layers > 0 { num_kv_layers } else { 12 }
	heads := if num_kv_heads > 0 { num_kv_heads } else { 4 }
	dim := if head_dim > 0 { head_dim } else { 256 }
	return f64(layers) * f64(heads) * f64(dim) * kv_codec_bytes_per_pair(c)
}

// OCP FP8 E4M3FN conversion (1 sign, 4 exp bias 7, 3 mantissa, max normal 448.0, no Inf).
pub const fp8_e4m3_max_val = f32(448.0)

pub fn f32_to_fp8_e4m3(val f32) u8 {
	if math.is_nan(f64(val)) {
		return u8(0x7f)
	}
	sign := if val < 0.0 { u8(0x80) } else { u8(0) }
	mut a := if val < 0.0 { -val } else { val }
	if a == 0.0 {
		return sign
	}
	if a >= fp8_e4m3_max_val {
		return sign | u8(0x7e) // exp=15, mant=6 => 448.0
	}
	// Smallest normal in E4M3FN is 2^(1-7) = 2^-6 = 1/64 = 0.015625
	// Smallest subnormal is 2^-9 = 1/512 = 0.001953125
	if a < f32(0.015625) {
		mant := int(math.round(f64(a) * 512.0))
		if mant <= 0 {
			return sign
		}
		if mant >= 8 {
			return sign | u8(0x08) // promoted to smallest normal (exp=1, mant=0)
		}
		return sign | u8(mant & 0x07)
	}
	// Normal range: find exponent e such that 2^e <= a < 2^(e+1)
	mut e := int(math.floor(math.log2(f64(a))))
	if e < -6 {
		e = -6
	}
	if e > 8 {
		e = 8
	}
	pow2 := math.pow(2.0, f64(e))
	frac := (f64(a) / pow2) - 1.0
	mut m := int(math.round(frac * 8.0))
	if m >= 8 {
		m = 0
		e++
	}
	exp_bits := e + 7
	if exp_bits >= 15 {
		if m > 6 {
			m = 6
		}
		return sign | u8((15 << 3) | (m & 0x07))
	}
	return sign | u8(((exp_bits & 0x0f) << 3) | (m & 0x07))
}

pub fn fp8_e4m3_to_f32(b u8) f32 {
	sign := if (b & 0x80) != 0 { f32(-1.0) } else { f32(1.0) }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 15 && mant == 7 {
		return f32(math.nan())
	}
	if exp == 0 {
		if mant == 0 {
			return f32(0.0)
		}
		return sign * f32(f64(mant) / 512.0)
	}
	val := (1.0 + f64(mant) / 8.0) * math.pow(2.0, f64(exp - 7))
	return sign * f32(val)
}

pub fn quantize_fp8_e4m3_vec(src []f32) ([]u8, f32) {
	if src.len == 0 {
		return []u8{}, f32(1.0)
	}
	mut absmax := f32(0.0)
	for x in src {
		ax := if x < 0.0 { -x } else { x }
		if ax > absmax {
			absmax = ax
		}
	}
	scale := if absmax > 0.0 { absmax / fp8_e4m3_max_val } else { f32(1.0) }
	inv_scale := f32(1.0) / scale
	mut out := []u8{len: src.len}
	for i, x in src {
		out[i] = f32_to_fp8_e4m3(x * inv_scale)
	}
	return out, scale
}

pub fn dequantize_fp8_e4m3_vec(src []u8, scale f32) []f32 {
	mut out := []f32{len: src.len}
	for i, b in src {
		out[i] = fp8_e4m3_to_f32(b) * scale
	}
	return out
}

// K8 symmetric int8 quantization ([-127, 127]).
pub fn quantize_k8_vec(src []f32) ([]i8, f32) {
	if src.len == 0 {
		return []i8{}, f32(1.0)
	}
	mut absmax := f32(0.0)
	for x in src {
		ax := if x < 0.0 { -x } else { x }
		if ax > absmax {
			absmax = ax
		}
	}
	scale := if absmax > 0.0 { absmax / f32(127.0) } else { f32(1.0) }
	inv_scale := f64(1.0) / f64(scale)
	mut out := []i8{len: src.len}
	for i, x in src {
		mut q := int(math.round(f64(x) * inv_scale))
		if q > 127 {
			q = 127
		} else if q < -127 {
			q = -127
		}
		out[i] = i8(q)
	}
	return out, scale
}

pub fn dequantize_k8_vec(src []i8, scale f32) []f32 {
	mut out := []f32{len: src.len}
	for i, q in src {
		out[i] = f32(q) * scale
	}
	return out
}

// TurboQuant WHT-128 + 4-bit Lloyd-Max + 1-bit QJL Residual.
// Optimal 16-level Lloyd-Max centroids for N(0, 1).
const lloyd_max_4bit_centroids = [
	f32(-2.7326),
	f32(-2.0690),
	f32(-1.6180),
	f32(-1.2562),
	f32(-0.9424),
	f32(-0.6568),
	f32(-0.3881),
	f32(-0.1284),
	f32(0.1284),
	f32(0.3881),
	f32(0.6568),
	f32(0.9424),
	f32(1.2562),
	f32(1.6180),
	f32(2.0690),
	f32(2.7326),
]!

// Exact Voronoi midpoint thresholds between adjacent 16-level N(0,1) Lloyd-Max centroids.
const lloyd_max_4bit_thresholds = [
	f32(-2.4008),
	f32(-1.8435),
	f32(-1.4371),
	f32(-1.0993),
	f32(-0.7996),
	f32(-0.52245),
	f32(-0.25825),
	f32(0.0),
	f32(0.25825),
	f32(0.52245),
	f32(0.7996),
	f32(1.0993),
	f32(1.4371),
	f32(1.8435),
	f32(2.4008),
]!

// lloyd_max_4bit_quant_branchless performs exact 4-step branchless binary-tree
// quantization over the 16 N(0,1) Lloyd-Max centroids using 4 comparisons -> 4-bit code.
@[inline]
pub fn lloyd_max_4bit_quant_branchless(z f32) u8 {
	mut idx := 0
	idx += int(z >= lloyd_max_4bit_thresholds[idx + 7]) << 3
	idx += int(z >= lloyd_max_4bit_thresholds[idx + 3]) << 2
	idx += int(z >= lloyd_max_4bit_thresholds[idx + 1]) << 1
	idx += int(z >= lloyd_max_4bit_thresholds[idx])
	return u8(idx)
}

const wht128_inv_sqrt = f32(0.08838834764831845) // 1 / sqrt(128)

@[inline]
fn rademacher_sign(idx int, seed u64) f32 {
	mut h := u64(idx) * u64(0x9e3779b97f4a7c15) ^ seed
	h ^= h >> 30
	h *= u64(0xbf58476d1ce4e5b9)
	h ^= h >> 27
	return if (h & 1) == 0 { f32(1.0) } else { f32(-1.0) }
}

// Exact normalized Sylvester Walsh-Hadamard transform of size 128 (self-inverse).
pub fn wht128_inplace(mut x []f32) {
	if x.len < 128 {
		return
	}
	mut h := 1
	for h < 128 {
		step := h * 2
		for i := 0; i < 128; i += step {
			for j := i; j < i + h; j++ {
				u := x[j]
				v := x[j + h]
				x[j] = u + v
				x[j + h] = u - v
			}
		}
		h = step
	}
	for i := 0; i < 128; i++ {
		x[i] *= wht128_inv_sqrt
	}
}

pub struct Turbo4Block128 {
pub mut:
	sigma       f32
	res_scale   f32
	packed_4bit [64]u8
	qjl_bits    [16]u8
}

fn nearest_lloyd_max_idx(z f32) u8 {
	mut best_idx := 0
	mut best_err := math.abs(f64(z - lloyd_max_4bit_centroids[0]))
	for k := 1; k < 16; k++ {
		err := math.abs(f64(z - lloyd_max_4bit_centroids[k]))
		if err < best_err {
			best_err = err
			best_idx = k
		}
	}
	return u8(best_idx)
}

pub fn turbo4_encode_block128(src []f32) Turbo4Block128 {
	mut blk := Turbo4Block128{}
	mut y := []f32{len: 128}
	n := if src.len < 128 { src.len } else { 128 }
	for i := 0; i < n; i++ {
		y[i] = src[i] * rademacher_sign(i, u64(0x517cc1b727220a95))
	}
	wht128_inplace(mut y)

	mut sum_sq := 0.0
	for i := 0; i < 128; i++ {
		sum_sq += f64(y[i]) * f64(y[i])
	}
	sigma := f32(math.sqrt(sum_sq / 128.0))
	blk.sigma = sigma
	if sigma <= 1.0e-12 {
		return blk
	}
	inv_sigma := f32(1.0) / sigma

	// 4-bit Lloyd-Max quantization + residual extraction.
	mut res := []f32{len: 128}
	for i := 0; i < 128; i++ {
		q := nearest_lloyd_max_idx(y[i] * inv_sigma)
		if (i & 1) == 0 {
			blk.packed_4bit[i >> 1] = q & 0x0f
		} else {
			blk.packed_4bit[i >> 1] |= (q & 0x0f) << 4
		}
		res[i] = y[i] - sigma * lloyd_max_4bit_centroids[int(q)]
	}

	// 1-bit QJL residual projection via second randomized Hadamard transform.
	for i := 0; i < 128; i++ {
		res[i] *= rademacher_sign(i, u64(0x94d049bb133111eb))
	}
	wht128_inplace(mut res)

	mut sum_abs := 0.0
	for i := 0; i < 128; i++ {
		if res[i] >= 0.0 {
			blk.qjl_bits[i >> 3] |= u8(1 << (i & 7))
			sum_abs += f64(res[i])
		} else {
			sum_abs += f64(-res[i])
		}
	}
	// Optimal MSE step size for 1-bit sign quantizer is mean(|res_proj|).
	blk.res_scale = f32(sum_abs / 128.0)
	return blk
}

pub fn turbo4_decode_block128(blk Turbo4Block128) []f32 {
	mut out := []f32{len: 128}
	if blk.sigma <= 1.0e-12 {
		return out
	}

	// Reconstruct 1-bit QJL residual.
	mut res := []f32{len: 128}
	if blk.res_scale > 0.0 {
		for i := 0; i < 128; i++ {
			bit := (blk.qjl_bits[i >> 3] >> (i & 7)) & 1
			res[i] = if bit == 1 { blk.res_scale } else { -blk.res_scale }
		}
		wht128_inplace(mut res)
		for i := 0; i < 128; i++ {
			res[i] *= rademacher_sign(i, u64(0x94d049bb133111eb))
		}
	}

	// Combine 4-bit Lloyd-Max centroids + QJL residual and apply inverse RHT.
	for i := 0; i < 128; i++ {
		byte_val := blk.packed_4bit[i >> 1]
		q := if (i & 1) == 0 { int(byte_val & 0x0f) } else { int((byte_val >> 4) & 0x0f) }
		out[i] = blk.sigma * lloyd_max_4bit_centroids[q] + res[i]
	}
	wht128_inplace(mut out)
	for i := 0; i < 128; i++ {
		out[i] *= rademacher_sign(i, u64(0x517cc1b727220a95))
	}
	return out
}

// GlobalLruKvPool implements an O(1) generation-counter bulk-invalidation
// exact-LRU HBM KV pool.
pub struct GlobalLruSlot {
pub mut:
	slot_id  int
	key      u64
	layer_id int
	req_id   u64
	gen      u64
	prev     int = -1
	next     int = -1
}

pub struct GlobalLruKvPool {
pub:
	capacity int
pub mut:
	generation       u64 = 1
	head             int = -1 // MRU
	tail             int = -1 // LRU
	live_count       int
	next_free_cursor int
	slots            []GlobalLruSlot
	key_to_slot      map[u64]int
	hits             u64
	misses           u64
	evictions        u64
	bulk_flushes     u64
}

pub fn new_global_lru_kv_pool(capacity int) GlobalLruKvPool {
	cap_n := if capacity > 0 { capacity } else { 1 }
	mut slots := []GlobalLruSlot{len: cap_n}
	for i := 0; i < cap_n; i++ {
		slots[i] = GlobalLruSlot{
			slot_id: i
			prev:    -1
			next:    -1
		}
	}
	return GlobalLruKvPool{
		capacity:    cap_n
		generation:  1
		head:        -1
		tail:        -1
		slots:       slots
		key_to_slot: map[u64]int{}
	}
}

// invalidate_all performs O(1) bulk invalidation via generation-counter bump
// with zero per-slot scrub on flush.
pub fn (mut p GlobalLruKvPool) invalidate_all() u64 {
	p.generation++
	p.head = -1
	p.tail = -1
	p.live_count = 0
	p.next_free_cursor = 0
	p.bulk_flushes++
	return p.generation
}

fn (mut p GlobalLruKvPool) unlink_slot(idx int) {
	prev_i := p.slots[idx].prev
	next_i := p.slots[idx].next
	if prev_i >= 0 {
		p.slots[prev_i].next = next_i
	} else {
		p.head = next_i
	}
	if next_i >= 0 {
		p.slots[next_i].prev = prev_i
	} else {
		p.tail = prev_i
	}
	p.slots[idx].prev = -1
	p.slots[idx].next = -1
}

fn (mut p GlobalLruKvPool) push_head(idx int) {
	p.slots[idx].prev = -1
	p.slots[idx].next = p.head
	if p.head >= 0 {
		p.slots[p.head].prev = idx
	} else {
		p.tail = idx
	}
	p.head = idx
}

pub fn (p &GlobalLruKvPool) is_live(key u64) bool {
	idx := p.key_to_slot[key] or { return false }
	if idx < 0 || idx >= p.slots.len {
		return false
	}
	return p.slots[idx].gen == p.generation && p.slots[idx].key == key
}

pub fn (mut p GlobalLruKvPool) access(key u64) ?int {
	idx := p.key_to_slot[key] or {
		p.misses++
		return none
	}
	if idx < 0 || idx >= p.slots.len || p.slots[idx].gen != p.generation
		|| p.slots[idx].key != key {
		p.misses++
		return none
	}
	if idx != p.head {
		p.unlink_slot(idx)
		p.push_head(idx)
	}
	p.hits++
	return idx
}

pub fn (mut p GlobalLruKvPool) allocate(key u64, layer_id int, req_id u64) (int, ?u64) {
	if existing := p.access(key) {
		p.slots[existing].layer_id = layer_id
		p.slots[existing].req_id = req_id
		return existing, none
	}
	mut slot_idx := -1
	mut evicted := ?u64(none)
	if p.next_free_cursor < p.capacity {
		slot_idx = p.next_free_cursor
		p.next_free_cursor++
		p.live_count++
	} else {
		// Exact-LRU eviction from tail in O(1).
		slot_idx = p.tail
		evicted_key := p.slots[slot_idx].key
		p.unlink_slot(slot_idx)
		if mapped := p.key_to_slot[evicted_key] {
			if mapped == slot_idx {
				p.key_to_slot.delete(evicted_key)
			}
		}
		evicted = evicted_key
		p.evictions++
	}
	p.slots[slot_idx] = GlobalLruSlot{
		slot_id:  slot_idx
		key:      key
		layer_id: layer_id
		req_id:   req_id
		gen:      p.generation
		prev:     -1
		next:     -1
	}
	p.key_to_slot[key] = slot_idx
	p.push_head(slot_idx)
	return slot_idx, evicted
}

pub fn (p &GlobalLruKvPool) live_len() int {
	return p.live_count
}

// ---- D7-09: Advanced KV Compression & Attention Codecs ----

// Orthogonal normalized Sylvester Walsh-Hadamard transform (power-of-2 length, involutive: H(H(x)) == x).
pub fn sylvester_hadamard_transform(src []f32) ![]f32 {
	n := src.len
	if n == 0 || (n & (n - 1)) != 0 {
		return error('sylvester_hadamard_transform requires power-of-2 length, got ${n}')
	}
	mut a := src.clone()
	mut h := 1
	for h < n {
		for i := 0; i < n; i += h * 2 {
			for j := i; j < i + h; j++ {
				x := a[j]
				y := a[j + h]
				a[j] = x + y
				a[j + h] = x - y
			}
		}
		h <<= 1
	}
	inv_sqrt_n := f32(1.0 / math.sqrt(f64(n)))
	for i := 0; i < n; i++ {
		a[i] *= inv_sqrt_n
	}
	return a
}

// Sylvester H256 specialized entry point (strict 256-dim orthogonal involution).
pub fn sylvester_hadamard_256(src []f32) ![]f32 {
	if src.len != 256 {
		return error('sylvester_hadamard_256 requires len == 256, got ${src.len}')
	}
	return sylvester_hadamard_transform(src)
}

// FP16 hi+lo split MMA helper: splits FP32 into an FP16-rounded hi part and residual lo part.
pub fn fp16_split_hi_lo(val f32) (f32, f32) {
	// Emulate IEEE-754 binary16 mantissa truncation (10 mantissa bits => step 2^(exp-10)).
	if val == 0.0 || math.is_nan(f64(val)) || math.is_inf(f64(val), 0) {
		return val, f32(0.0)
	}
	bits := unsafe { *(&u32(&val)) }
	// Round-to-nearest-even to 10 mantissa bits (drop low 13 bits of FP32's 23-bit mantissa).
	rounded := (bits + u32(0x1000)) & u32(0xffffe000)
	hi := unsafe { *(&f32(&rounded)) }
	lo := val - hi
	return hi, lo
}

// Dual-FP16 split dot product (hi*hi + hi*lo + lo*hi + lo*lo) recovering near-FP32 accuracy.
pub fn fp16_split_dot(a []f32, b []f32) f32 {
	n := if a.len < b.len { a.len } else { b.len }
	mut acc := f64(0.0)
	for i := 0; i < n; i++ {
		ahi, alo := fp16_split_hi_lo(a[i])
		bhi, blo := fp16_split_hi_lo(b[i])
		acc += f64(ahi) * f64(bhi) + f64(ahi) * f64(blo) + f64(alo) * f64(bhi) + f64(alo) * f64(blo)
	}
	return f32(acc)
}

// Magic-bias Q4 unpack: branchless offset-8 signed 4-bit nibble unpack [-8..7].
@[inline]
pub fn q4_magic_bias_unpack_pair(packed u8) (f32, f32) {
	lo := f32(int(packed & u8(0x0f)) - 8)
	hi := f32(int((packed >> 4) & u8(0x0f)) - 8)
	return lo, hi
}

// WHT-Q4_0 streaming quantizer / dequantizer (Walsh-Hadamard rotation + 4-bit offset-8 pack).
pub fn wht_q4_0_quantize(src []f32) !([]u8, f32) {
	rot := sylvester_hadamard_transform(src)!
	mut absmax := f32(0.0)
	for v in rot {
		av := if v < 0.0 { -v } else { v }
		if av > absmax {
			absmax = av
		}
	}
	scale := if absmax > 0.0 { absmax / f32(7.0) } else { f32(1.0) }
	inv_s := f32(1.0) / scale
	mut packed := []u8{len: (rot.len + 1) / 2}
	for i := 0; i < rot.len; i += 2 {
		mut q0 := int(math.round(f64(rot[i] * inv_s)))
		if q0 < -8 {
			q0 = -8
		} else if q0 > 7 {
			q0 = 7
		}
		mut q1 := 0
		if i + 1 < rot.len {
			q1 = int(math.round(f64(rot[i + 1] * inv_s)))
			if q1 < -8 {
				q1 = -8
			} else if q1 > 7 {
				q1 = 7
			}
		}
		packed[i / 2] = u8((q0 + 8) & 0x0f) | (u8((q1 + 8) & 0x0f) << 4)
	}
	return packed, scale
}

pub fn wht_q4_0_dequantize(packed []u8, scale f32, n int) ![]f32 {
	if n == 0 || (n & (n - 1)) != 0 || packed.len * 2 < n {
		return error('wht_q4_0_dequantize invalid dimensions: n=${n}, packed=${packed.len}')
	}
	mut rot := []f32{len: n}
	for i := 0; i < n; i += 2 {
		lo, hi := q4_magic_bias_unpack_pair(packed[i / 2])
		rot[i] = lo * scale
		if i + 1 < n {
			rot[i + 1] = hi * scale
		}
	}
	return sylvester_hadamard_transform(rot)
}

// KVarN: Hadamard + Sinkhorn-equilibrated 4-bit K / 2-bit V block with recycled-page generation guard.
pub struct KVarNQuantizedBlock {
pub:
	dim             int
	page_generation u64
	k_packed_4b     []u8
	v_packed_2b     []u8
	k_scale         f32
	v_scale         f32
	sinkhorn_scale  f32
}

pub fn kvarn_quantize_kv(k []f32, v []f32, page_generation u64) !KVarNQuantizedBlock {
	if k.len == 0 || k.len != v.len || (k.len & (k.len - 1)) != 0 {
		return error('kvarn_quantize_kv requires matching power-of-2 K/V lengths')
	}
	// Sinkhorn-style equilibration factor balancing K/V norms before Hadamard rotation.
	mut k_norm := f64(0.0)
	mut v_norm := f64(0.0)
	for i := 0; i < k.len; i++ {
		k_norm += f64(k[i]) * f64(k[i])
		v_norm += f64(v[i]) * f64(v[i])
	}
	k_rms := math.sqrt(k_norm / f64(k.len))
	v_rms := math.sqrt(v_norm / f64(v.len))
	sinkhorn := if k_rms > 1e-6 && v_rms > 1e-6 { f32(math.sqrt(k_rms / v_rms)) } else { f32(1.0) }

	mut k_eq := []f32{len: k.len}
	mut v_eq := []f32{len: v.len}
	for i := 0; i < k.len; i++ {
		k_eq[i] = k[i] / sinkhorn
		v_eq[i] = v[i] * sinkhorn
	}
	k_packed, k_scale := wht_q4_0_quantize(k_eq)!
	v_rot := sylvester_hadamard_transform(v_eq)!
	mut v_absmax := f32(0.0)
	for x in v_rot {
		ax := if x < 0.0 { -x } else { x }
		if ax > v_absmax {
			v_absmax = ax
		}
	}
	// 2-bit symmetric levels {-1.5, -0.5, +0.5, +1.5} mapped to codes {0, 1, 2, 3}.
	v_scale := if v_absmax > 0.0 { v_absmax / f32(1.5) } else { f32(1.0) }
	inv_vs := f32(1.0) / v_scale
	mut v_packed := []u8{len: (v_rot.len + 3) / 4}
	for i := 0; i < v_rot.len; i++ {
		nv := v_rot[i] * inv_vs
		code := if nv < -1.0 {
			u8(0)
		} else if nv < 0.0 {
			u8(1)
		} else if nv < 1.0 {
			u8(2)
		} else {
			u8(3)
		}
		v_packed[i / 4] |= code << u8((i % 4) * 2)
	}
	return KVarNQuantizedBlock{
		dim:             k.len
		page_generation: page_generation
		k_packed_4b:     k_packed
		v_packed_2b:     v_packed
		k_scale:         k_scale
		v_scale:         v_scale
		sinkhorn_scale:  sinkhorn
	}
}

pub fn kvarn_dequantize_checked(blk KVarNQuantizedBlock, expected_generation u64) !([]f32, []f32) {
	if blk.page_generation != expected_generation {
		return error('KVarN recycled-page guard triggered: block gen=${blk.page_generation} != expected ${expected_generation}')
	}
	mut k_rec := wht_q4_0_dequantize(blk.k_packed_4b, blk.k_scale, blk.dim)!
	mut v_rot := []f32{len: blk.dim}
	levels := [f32(-1.5), f32(-0.5), f32(0.5), f32(1.5)]!
	for i := 0; i < blk.dim; i++ {
		code := (blk.v_packed_2b[i / 4] >> u8((i % 4) * 2)) & u8(0x03)
		v_rot[i] = levels[int(code)] * blk.v_scale
	}
	mut v_rec := sylvester_hadamard_transform(v_rot)!
	for i := 0; i < blk.dim; i++ {
		k_rec[i] *= blk.sinkhorn_scale
		v_rec[i] /= blk.sinkhorn_scale
	}
	return k_rec, v_rec
}

// Latent Sparse Attention (D-LSA Flat): deterministic strided latent summary for fast block scoring.
pub struct DlsaFlatBlock {
pub:
	orig_dim   int
	latent_dim int
	k_latent   []f32
	v_latent   []f32
}

pub fn dlsa_compress_kv(k []f32, v []f32, latent_dim int) !DlsaFlatBlock {
	if k.len == 0 || k.len != v.len || latent_dim <= 0 || latent_dim > k.len || k.len % latent_dim != 0 {
		return error('dlsa_compress_kv requires latent_dim dividing k.len (k=${k.len}, latent=${latent_dim})')
	}
	group := k.len / latent_dim
	inv_g := f32(1.0) / f32(group)
	mut kl := []f32{len: latent_dim}
	mut vl := []f32{len: latent_dim}
	for i := 0; i < latent_dim; i++ {
		mut ks := f32(0.0)
		mut vs := f32(0.0)
		for g := 0; g < group; g++ {
			ks += k[i * group + g]
			vs += v[i * group + g]
		}
		kl[i] = ks * inv_g
		vl[i] = vs * inv_g
	}
	return DlsaFlatBlock{
		orig_dim:   k.len
		latent_dim: latent_dim
		k_latent:   kl
		v_latent:   vl
	}
}

pub fn dlsa_score_block(q []f32, blk DlsaFlatBlock) !f32 {
	if q.len != blk.orig_dim {
		return error('dlsa_score_block query dim ${q.len} != block orig_dim ${blk.orig_dim}')
	}
	group := blk.orig_dim / blk.latent_dim
	mut score := f64(0.0)
	for i := 0; i < blk.latent_dim; i++ {
		mut q_sum := f64(0.0)
		for g := 0; g < group; g++ {
			q_sum += f64(q[i * group + g])
		}
		score += q_sum * f64(blk.k_latent[i])
	}
	return f32(score / math.sqrt(f64(blk.orig_dim)))
}

// PolarQuant: converts adjacent (x, y) pairs to polar (r, theta) with uniform quantized angles.
pub struct PolarQuantBlock {
pub:
	dim        int
	angle_bits int
	r_scale    f32
	radii_q8   []u8
	angles_q   []u16
}

pub fn polar_quantize_vec(src []f32, angle_bits int) !PolarQuantBlock {
	if src.len == 0 || (src.len & 1) != 0 {
		return error('polar_quantize_vec requires non-empty even length, got ${src.len}')
	}
	bits := if angle_bits < 2 { 2 } else if angle_bits > 12 { 12 } else { angle_bits }
	pairs := src.len / 2
	mut radii := []f32{len: pairs}
	mut angles := []f64{len: pairs}
	mut max_r := f32(0.0)
	for i := 0; i < pairs; i++ {
		x := f64(src[i * 2])
		y := f64(src[i * 2 + 1])
		r := f32(math.sqrt(x * x + y * y))
		radii[i] = r
		if r > max_r {
			max_r = r
		}
		angles[i] = math.atan2(y, x) // [-pi, pi]
	}
	r_scale := if max_r > 0.0 { max_r / f32(255.0) } else { f32(1.0) }
	levels := f64(u32(1) << u32(bits))
	mut rq := []u8{len: pairs}
	mut aq := []u16{len: pairs}
	for i := 0; i < pairs; i++ {
		mut qr := int(math.round(f64(radii[i] / r_scale)))
		if qr < 0 {
			qr = 0
		} else if qr > 255 {
			qr = 255
		}
		rq[i] = u8(qr)
		norm_a := (angles[i] + math.pi) / (2.0 * math.pi) // [0, 1]
		mut qa := int(math.floor(norm_a * levels))
		if qa < 0 {
			qa = 0
		} else if qa >= int(levels) {
			qa = int(levels) - 1
		}
		aq[i] = u16(qa)
	}
	return PolarQuantBlock{
		dim:        src.len
		angle_bits: bits
		r_scale:    r_scale
		radii_q8:   rq
		angles_q:   aq
	}
}

pub fn polar_dequantize_vec(blk PolarQuantBlock) []f32 {
	pairs := blk.dim / 2
	levels := f64(u32(1) << u32(blk.angle_bits))
	mut out := []f32{len: blk.dim}
	for i := 0; i < pairs; i++ {
		r := f64(blk.radii_q8[i]) * f64(blk.r_scale)
		theta := ((f64(blk.angles_q[i]) + 0.5) / levels) * (2.0 * math.pi) - math.pi
		out[i * 2] = f32(r * math.cos(theta))
		out[i * 2 + 1] = f32(r * math.sin(theta))
	}
	return out
}

// Mixed-precision per-layer KV policy (e.g. FULL_KV_BF16 on sensitive layers, KVarN/NVFP4 elsewhere).
pub struct MixedPrecisionKvPolicy {
pub:
	num_layers      int
	default_codec   KvCodec = .nvfp4
	layer_overrides map[int]KvCodec
}

pub fn new_mixed_precision_kv_policy(num_layers int, default_codec KvCodec, full_bf16_layers []int) MixedPrecisionKvPolicy {
	mut ov := map[int]KvCodec{}
	for l in full_bf16_layers {
		if l >= 0 && l < num_layers {
			ov[l] = .full_kv_bf16
		}
	}
	return MixedPrecisionKvPolicy{
		num_layers:      if num_layers > 0 { num_layers } else { 1 }
		default_codec:   default_codec
		layer_overrides: ov
	}
}

pub fn (p &MixedPrecisionKvPolicy) codec_for_layer(layer_idx int) KvCodec {
	return p.layer_overrides[layer_idx] or { p.default_codec }
}

pub fn (p &MixedPrecisionKvPolicy) avg_bytes_per_pair() f64 {
	mut sum := 0.0
	for l := 0; l < p.num_layers; l++ {
		sum += kv_codec_bytes_per_pair(p.codec_for_layer(l))
	}
	return sum / f64(p.num_layers)
}

// ---- Asymmetric KVLinC 4-bit Codec (k4v4_kvlinc) ----
// Key (K): Per-channel asymmetric 4-bit quantization WITHOUT FWHT (preserves outlier channels).
// Value (V): Random-sign Signed-FWHT (H_d * diag(s) * v) + 4-bit Gaussian Lloyd-Max
//            quantization via 4-step branchless binary-tree quantizer.

pub struct K4V4KvlincBlock {
pub:
	num_tokens  int
	head_dim    int
	sign_seed   u64
	k_min       []f32
	k_scale     []f32
	k_packed_4b []u8
	v_sigma     []f32
	v_packed_4b []u8
}

pub fn k4v4_kvlinc_encode(k_block []f32, v_block []f32, num_tokens int, head_dim int, sign_seed u64) !K4V4KvlincBlock {
	if num_tokens <= 0 || head_dim <= 0 || (head_dim & (head_dim - 1)) != 0 {
		return error('k4v4_kvlinc_encode requires num_tokens > 0 and power-of-2 head_dim, got tokens=${num_tokens}, dim=${head_dim}')
	}
	total := num_tokens * head_dim
	if k_block.len < total || v_block.len < total {
		return error('k4v4_kvlinc_encode buffer too small: k=${k_block.len}, v=${v_block.len}, need=${total}')
	}
	seed := if sign_seed != 0 { sign_seed } else { u64(0x517cc1b727220a95) }

	// 1. Key (K): per-channel asymmetric 4-bit quantization WITHOUT FWHT.
	mut k_min := []f32{len: head_dim}
	mut k_scale := []f32{len: head_dim}
	for d := 0; d < head_dim; d++ {
		mut cmin := k_block[d]
		mut cmax := k_block[d]
		for t := 1; t < num_tokens; t++ {
			val := k_block[t * head_dim + d]
			if val < cmin {
				cmin = val
			}
			if val > cmax {
				cmax = val
			}
		}
		k_min[d] = cmin
		span := cmax - cmin
		k_scale[d] = if span > f32(1e-12) { span / f32(15.0) } else { f32(1.0) }
	}
	mut k_packed := []u8{len: (total + 1) / 2}
	for t := 0; t < num_tokens; t++ {
		row_base := t * head_dim
		for d := 0; d < head_dim; d++ {
			idx := row_base + d
			mut q := int(math.round(f64((k_block[idx] - k_min[d]) / k_scale[d])))
			if q < 0 {
				q = 0
			} else if q > 15 {
				q = 15
			}
			if (idx & 1) == 0 {
				k_packed[idx >> 1] |= u8(q & 0x0f)
			} else {
				k_packed[idx >> 1] |= u8((q & 0x0f) << 4)
			}
		}
	}

	// 2. Value (V): Signed-FWHT (H_d * diag(s) * v) + 4-bit Lloyd-Max branchless binary tree.
	mut v_sigma := []f32{len: num_tokens}
	mut v_packed := []u8{len: (total + 1) / 2}
	mut v_signed := []f32{len: head_dim}
	for t := 0; t < num_tokens; t++ {
		row_base := t * head_dim
		for d := 0; d < head_dim; d++ {
			v_signed[d] = v_block[row_base + d] * rademacher_sign(d, seed)
		}
		y := sylvester_hadamard_transform(v_signed)!
		mut sum_sq := f64(0.0)
		for d := 0; d < head_dim; d++ {
			sum_sq += f64(y[d]) * f64(y[d])
		}
		sigma := f32(math.sqrt(sum_sq / f64(head_dim)))
		v_sigma[t] = sigma
		if sigma <= f32(1e-12) {
			continue
		}
		inv_sigma := f32(1.0) / sigma
		for d := 0; d < head_dim; d++ {
			q := lloyd_max_4bit_quant_branchless(y[d] * inv_sigma)
			idx := row_base + d
			if (idx & 1) == 0 {
				v_packed[idx >> 1] |= q & 0x0f
			} else {
				v_packed[idx >> 1] |= (q & 0x0f) << 4
			}
		}
	}

	return K4V4KvlincBlock{
		num_tokens:  num_tokens
		head_dim:    head_dim
		sign_seed:   seed
		k_min:       k_min
		k_scale:     k_scale
		k_packed_4b: k_packed
		v_sigma:     v_sigma
		v_packed_4b: v_packed
	}
}

pub fn k4v4_kvlinc_decode(blk K4V4KvlincBlock) !([]f32, []f32) {
	if blk.num_tokens <= 0 || blk.head_dim <= 0 || (blk.head_dim & (blk.head_dim - 1)) != 0 {
		return error('k4v4_kvlinc_decode invalid shape: tokens=${blk.num_tokens}, dim=${blk.head_dim}')
	}
	total := blk.num_tokens * blk.head_dim
	if blk.k_min.len < blk.head_dim || blk.k_scale.len < blk.head_dim || blk.v_sigma.len < blk.num_tokens
		|| blk.k_packed_4b.len * 2 < total || blk.v_packed_4b.len * 2 < total {
		return error('k4v4_kvlinc_decode truncated block buffers')
	}

	// 1. Reconstruct K via per-channel asymmetric dequantization.
	mut k_out := []f32{len: total}
	for t := 0; t < blk.num_tokens; t++ {
		row_base := t * blk.head_dim
		for d := 0; d < blk.head_dim; d++ {
			idx := row_base + d
			b := blk.k_packed_4b[idx >> 1]
			q := if (idx & 1) == 0 { int(b & 0x0f) } else { int((b >> 4) & 0x0f) }
			k_out[idx] = blk.k_min[d] + f32(q) * blk.k_scale[d]
		}
	}

	// 2. Reconstruct V via Lloyd-Max centroid lookup + inverse Signed-FWHT.
	mut v_out := []f32{len: total}
	mut y_hat := []f32{len: blk.head_dim}
	for t := 0; t < blk.num_tokens; t++ {
		row_base := t * blk.head_dim
		sigma := blk.v_sigma[t]
		if sigma <= f32(1e-12) {
			continue
		}
		for d := 0; d < blk.head_dim; d++ {
			idx := row_base + d
			b := blk.v_packed_4b[idx >> 1]
			q := if (idx & 1) == 0 { int(b & 0x0f) } else { int((b >> 4) & 0x0f) }
			y_hat[d] = sigma * lloyd_max_4bit_centroids[q]
		}
		v_rot := sylvester_hadamard_transform(y_hat)!
		for d := 0; d < blk.head_dim; d++ {
			v_out[row_base + d] = v_rot[d] * rademacher_sign(d, blk.sign_seed)
		}
	}
	return k_out, v_out
}
