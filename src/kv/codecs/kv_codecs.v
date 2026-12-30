module codecs

import encoding.binary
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
	aqua_kv
}

pub fn parse_kv_codec_strict(raw string) !KvCodec {
	norm := raw.trim_space().to_lower()
	has_fp8_tok := norm.contains('e4m3') || norm.contains('e5m2') || norm.contains('fp8')
		|| norm.contains('float8') || norm.contains('f8_') || norm.contains('_f8')
		|| norm.contains('-f8') || norm.contains('=f8') || norm == 'f8'
	has_q_scope := norm.starts_with('q_') || norm.starts_with('q-') || norm.starts_with('q=')
		|| norm.ends_with('_q') || norm.ends_with('-q') || norm.contains('_q_')
		|| norm.contains('-q-') || norm.contains('qkv') || norm.contains('_qk')
		|| norm.contains('-qk') || norm.contains('qk_') || norm.contains('qk-')
		|| norm.contains('query')
	if has_fp8_tok && has_q_scope {
		validate_attention_q_precision(norm)!
	}
	match norm {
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
		'aqua_kv', 'aquakv', 'aqua' { return .aqua_kv }
		else { return error('unknown KV codec: ${raw}') }
	}
}

pub fn parse_kv_codec(raw string) KvCodec {
	return parse_kv_codec_strict(raw) or { panic(err.msg()) }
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
		.aqua_kv { 'aqua_kv' }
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
		.aqua_kv { 0.625 } // 2-bit K + 2-bit V residuals + per-group scale overhead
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

// validate_attention_q_precision enforces H266:
// BF16 query (Q) has 0 mismatches across 2^16, whereas FP8-E4M3 Q quantization
// adds +86% max_KL. Rejects any FP8/Float8/E4M3/E5M2 query quantization request
// while K/V FP8-E4M3 codecs remain allowed via parse_kv_codec_strict.
pub fn validate_attention_q_precision(q_precision string) ! {
	norm := q_precision.trim_space().to_lower()
	if norm.len == 0 {
		return error('H266: attention query (Q) precision must be explicit (bf16/fp16/fp32); empty value rejected')
	}
	if norm.contains('e5m2') && !norm.contains('e4m3') {
		return error('H266: FP8-E5M2 attention query (Q) quantization rejected (${q_precision}); use BF16/FP16/FP32 for Q (E4M3-Q adds +86% max_KL vs BF16 Q with 0 mismatches across 2^16; K/V FP8-E4M3 remains allowed)')
	}
	if norm.contains('e4m3') || norm.contains('fp8') || norm.contains('float8')
		|| norm.contains('f8_') || norm.contains('_f8') || norm.contains('-f8')
		|| norm.contains('=f8') || norm == 'f8' {
		return error('H266: FP8/E4M3 attention query (Q) quantization rejected (${q_precision}); BF16 Q has 0 mismatches across 2^16 whereas E4M3-Q adds +86% max_KL (K/V FP8-E4M3 remains allowed)')
	}
	if norm !in ['bf16', 'bfloat16', 'fp16', 'f16', 'float16', 'fp32', 'f32', 'float32'] {
		return error('H266: unsupported attention query (Q) precision: ${q_precision}')
	}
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


@[inline]
fn rademacher_sign(idx int, seed u64) f32 {
	mut h := u64(idx) * u64(0x9e3779b97f4a7c15) ^ seed
	h ^= h >> 30
	h *= u64(0xbf58476d1ce4e5b9)
	h ^= h >> 27
	return if (h & 1) == 0 { f32(1.0) } else { f32(-1.0) }
}

pub struct Turbo4Block128 {
pub mut:
	sigma       f32
	res_scale   f32
	packed_4bit [64]u8
	qjl_bits    [16]u8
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

// Latent Sparse Attention (D-LSA Flat): deterministic strided latent summary for fast block scoring.
pub struct DlsaFlatBlock {
pub:
	orig_dim   int
	latent_dim int
	k_latent   []f32
	v_latent   []f32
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

// ---- Shared low-level helpers & cold-frame header codec (used by gdn, alloc, core) ----

@[inline]
pub fn splitmix64(x u64) u64 {
	mut z := x ^ 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// compute_gdsf_priority computes H_p = L + (freq * cost_p) / size_p.
pub fn compute_gdsf_priority(clock_l f64, freq u32, cost_p f64, size_p int) f64 {
	eff_freq := if freq > 0 { f64(freq) } else { 1.0 }
	eff_size := if size_p > 0 { f64(size_p) } else { 1.0 }
	eff_cost := if cost_p > 0.0 { cost_p } else { 0.0 }
	return clock_l + (eff_freq * eff_cost) / eff_size
}

pub const radix_frame_header_bytes = 160
pub const radix_frame_magic = 'ESRN'
pub const radix_frame_fmt_ver = u32(1)
pub const radix_flag_has_index = u32(1 << 0)
pub const radix_flag_has_recurrent = u32(1 << 1)
pub const radix_flag_encrypted = u32(1 << 2)

pub struct RadixFrameHeader {
pub:
	fmt_ver         u32 = radix_frame_fmt_ver
	page_tokens     u32
	n_tokens        u32
	flags           u32
	depth_pages     u32
	prefix_tokens   u32
	kv_bytes        u64
	index_bytes     u64
	recurrent_bytes u64
	reserved        u64
	node_key        [32]u8
	parent_key      [32]u8
	payload_sha256  [32]u8
}

// encode_radix_frame_header serializes a 160-byte immutable radix cold-node header.
pub fn encode_radix_frame_header(hdr RadixFrameHeader) ![radix_frame_header_bytes]u8 {
	if hdr.fmt_ver != radix_frame_fmt_ver {
		return error('encode_radix_frame_header: unsupported fmt_ver ${hdr.fmt_ver}')
	}
	if hdr.page_tokens == 0 || hdr.n_tokens > hdr.page_tokens {
		return error('encode_radix_frame_header: invalid token counts n=${hdr.n_tokens} page=${hdr.page_tokens}')
	}
	if hdr.reserved != 0 {
		return error('encode_radix_frame_header: reserved must be 0, got ${hdr.reserved}')
	}
	if hdr.kv_bytes > max_u64 - hdr.index_bytes || hdr.kv_bytes + hdr.index_bytes > max_u64 - hdr.recurrent_bytes {
		return error('encode_radix_frame_header: payload byte sum overflow')
	}
	mut out := [radix_frame_header_bytes]u8{}
	out[0] = radix_frame_magic[0]
	out[1] = radix_frame_magic[1]
	out[2] = radix_frame_magic[2]
	out[3] = radix_frame_magic[3]
	binary.little_endian_put_u32(mut out[4..8], hdr.fmt_ver)
	binary.little_endian_put_u32(mut out[8..12], hdr.page_tokens)
	binary.little_endian_put_u32(mut out[12..16], hdr.n_tokens)
	binary.little_endian_put_u32(mut out[16..20], hdr.flags)
	binary.little_endian_put_u32(mut out[20..24], hdr.depth_pages)
	binary.little_endian_put_u32(mut out[24..28], hdr.prefix_tokens)
	// bytes 28..32 reserved padding = 0
	binary.little_endian_put_u64(mut out[32..40], hdr.kv_bytes)
	binary.little_endian_put_u64(mut out[40..48], hdr.index_bytes)
	binary.little_endian_put_u64(mut out[48..56], hdr.recurrent_bytes)
	binary.little_endian_put_u64(mut out[56..64], hdr.reserved)
	for i := 0; i < 32; i++ {
		out[64 + i] = hdr.node_key[i]
		out[96 + i] = hdr.parent_key[i]
		out[128 + i] = hdr.payload_sha256[i]
	}
	return out
}

// decode_radix_frame_header validates and decodes a 160-byte radix cold-node header.
pub fn decode_radix_frame_header(raw []u8) !RadixFrameHeader {
	if raw.len != radix_frame_header_bytes {
		return error('decode_radix_frame_header: expected ${radix_frame_header_bytes} bytes, got ${raw.len}')
	}
	if raw[0] != radix_frame_magic[0] || raw[1] != radix_frame_magic[1]
		|| raw[2] != radix_frame_magic[2] || raw[3] != radix_frame_magic[3] {
		return error('decode_radix_frame_header: invalid magic')
	}
	fmt_ver := binary.little_endian_u32(raw[4..8])
	if fmt_ver != radix_frame_fmt_ver {
		return error('decode_radix_frame_header: unsupported fmt_ver ${fmt_ver}')
	}
	page_tokens := binary.little_endian_u32(raw[8..12])
	n_tokens := binary.little_endian_u32(raw[12..16])
	if page_tokens == 0 || n_tokens > page_tokens {
		return error('decode_radix_frame_header: invalid token counts n=${n_tokens} page=${page_tokens}')
	}
	if (raw[28] | raw[29] | raw[30] | raw[31]) != 0 {
		return error('decode_radix_frame_header: non-zero padding bytes at offset 28..32')
	}
	kv_b := binary.little_endian_u64(raw[32..40])
	idx_b := binary.little_endian_u64(raw[40..48])
	rec_b := binary.little_endian_u64(raw[48..56])
	reserved := binary.little_endian_u64(raw[56..64])
	if reserved != 0 {
		return error('decode_radix_frame_header: non-zero reserved field ${reserved}')
	}
	if kv_b > max_u64 - idx_b || kv_b + idx_b > max_u64 - rec_b {
		return error('decode_radix_frame_header: payload byte sum overflow')
	}
	mut node_k := [32]u8{}
	mut parent_k := [32]u8{}
	mut pay_k := [32]u8{}
	for i := 0; i < 32; i++ {
		node_k[i] = raw[64 + i]
		parent_k[i] = raw[96 + i]
		pay_k[i] = raw[128 + i]
	}
	return RadixFrameHeader{
		fmt_ver:         fmt_ver
		page_tokens:     page_tokens
		n_tokens:        n_tokens
		flags:           binary.little_endian_u32(raw[16..20])
		depth_pages:     binary.little_endian_u32(raw[20..24])
		prefix_tokens:   binary.little_endian_u32(raw[24..28])
		kv_bytes:        kv_b
		index_bytes:     idx_b
		recurrent_bytes: rec_b
		reserved:        reserved
		node_key:        node_k
		parent_key:      parent_k
		payload_sha256:  pay_k
	}
}
