// Scope: KV retrieval feature projection, query scoring, DuoAttn head selection, and VMM page geometry.
// Targets: build_kv_retrieval_vector, set_retrieval_query, retrieval_score, retrieval_head_count,
//          vmm_tx_layer_page_bytes, set_page_token_key, index_page_retrieval_bounds.
// Invariants & Bounds: projection matches independent hash oracle and golden vectors; zero/negative dims and
//   empty tokens return empty; upper-bound score analytic max(q*kmin,q*kmax); DuoAttn disabled=all heads,
//   enabled=ceil-ish int(num_heads*ratio) clamped >=1 rotated by head+layer; VMM bytes = ceil(bpt*page_size)
//   with 256-page/4-head/256-dim defaults (Law 33 finite/non-empty checks).
// Roofline: O(tokens + dim) vector build; O(dim) score; O(layers*heads) head count; no GPU kernels.
module core

import kv.alloc
import kv.codecs
import math

struct PrtRatioCase {
	ratio    f32
	heads    int
	expected int
}

struct PrtFracCase {
	codec codecs.KvCodec
	bytes u64
}

fn prt_near(a f32, b f32) bool {
	return math.abs(a - b) <= f32(1e-5) * (f32(1.0) + math.abs(b))
}

// Independent token-feature projection oracle derived from the published formula:
// mix = t*2654435761 + i*131 + (t>>7); bin = mix % dim; sign = bit11; mag = 1 + ((t>>8)&7)/8.
fn prt_vector_oracle(tokens []u32, dim int) []f32 {
	if dim <= 0 || tokens.len == 0 {
		return []f32{}
	}
	mut out := []f32{len: dim}
	for i, t in tokens {
		mix := (u64(t) * u64(2654435761)) + u64(i * 131) + (u64(t) >> 7)
		bin := int(mix % u64(dim))
		mut mag := f32(1.0) + f32((t >> 8) & 7) * f32(0.125)
		if ((mix >> 11) & 1) != 0 {
			mag = -mag
		}
		out[bin] += mag
	}
	scale := f32(1.0) / f32(tokens.len)
	for i in 0 .. dim {
		out[i] *= scale
	}
	return out
}

fn prt_pair_bytes_oracle(c codecs.KvCodec) f64 {
	return match c {
		.kvarn { 0.8125 }
		.d_lsa { 0.75 }
		.wht_q4_0 { 1.125 }
		.polar_quant { 1.0 }
		.nvfp4 { 1.125 }
		.k4v4 { 1.125 }
		.k4v4_kvlinc { 1.078125 }
		.turbo4 { 1.3125 }
		.k8v4 { 1.625 }
		.fp8_e4m3 { 2.0 }
		.k8v8 { 2.0625 }
		.fp16 { 4.0 }
		.full_kv_bf16 { 4.0 }
		.aqua_kv { 0.625 }
	}
}

fn test_build_kv_retrieval_vector_golden_and_oracle() {
	// Hardcoded golden vectors (independent Python integer/float evaluation).
	v0 := build_kv_retrieval_vector([u32(0)], 4)
	assert v0.len == 4
	assert v0 == [f32(1.0), f32(0.0), f32(0.0), f32(0.0)]
	v1 := build_kv_retrieval_vector([u32(1)], 4)
	assert v1 == [f32(0.0), f32(-1.0), f32(0.0), f32(0.0)]
	v01 := build_kv_retrieval_vector([u32(0), u32(1)], 4)
	assert v01 == [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
	v123 := build_kv_retrieval_vector([u32(1), u32(2), u32(3)], 4)
	assert prt_near(v123[1], f32(-1.0) / f32(3.0))
	assert v123[0] == 0.0 && v123[2] == 0.0 && v123[3] == 0.0
	v_pair := build_kv_retrieval_vector([u32(258), u32(259)], 8)
	assert v_pair[0] == f32(-0.5625)
	assert v_pair[4] == f32(0.5625)
	for i in 0 .. 8 {
		if i != 0 && i != 4 {
			assert v_pair[i] == 0.0
		}
	}
	v_hi := build_kv_retrieval_vector([u32(0x1234)], 8)
	assert v_hi == [f32(-1.25), f32(0.0), f32(0.0), f32(0.0), f32(0.0), f32(0.0), f32(0.0),
		f32(0.0)]

	// Empty and invalid dimensions return an empty vector.
	assert build_kv_retrieval_vector([]u32{}, 8).len == 0
	assert build_kv_retrieval_vector([u32(1), u32(2)], 0).len == 0
	assert build_kv_retrieval_vector([u32(1), u32(2)], -1).len == 0
	assert build_kv_retrieval_vector([u32(1), u32(2)], -256).len == 0
	assert build_kv_retrieval_vector([]u32{}, 0).len == 0
	assert build_kv_retrieval_vector([]u32{}, -4).len == 0

	// Colliding dim=1: all tokens map to bin 0 with signed magnitudes averaged.
	v_dim1 := build_kv_retrieval_vector([u32(0), u32(0), u32(0)], 1)
	assert v_dim1 == [f32(1.0)]

	// Deterministic oracle parity across varied token ids / dimensions.
	tokens := [u32(0), 1, 2, 3, 255, 256, 257, 258, 259, 0x1234, 0xdeadbeef, 7, 7, 7]
	for dim in [1, 2, 3, 4, 7, 16, 32, 257] {
		got := build_kv_retrieval_vector(tokens, dim)
		exp := prt_vector_oracle(tokens, dim)
		assert got.len == dim
		assert exp.len == dim
		mut energy := f32(0.0)
		for i in 0 .. dim {
			assert !math.is_nan(got[i]) && !math.is_inf(got[i], 0)
			assert prt_near(got[i], exp[i])
			energy += math.abs(got[i])
		}
		assert energy > 0.0
		// Deterministic across consecutive calls.
		got_again := build_kv_retrieval_vector(tokens, dim)
		assert got_again == got
	}
	// Caller mutating the input slice after projection cannot affect the returned vector.
	mut mut_tokens := tokens.clone()
	before := build_kv_retrieval_vector(mut_tokens, 16)
	mut_tokens[0] = u32(0xffff)
	mut_tokens[1] = u32(0xeeee)
	assert build_kv_retrieval_vector(mut_tokens, 16) != before
	assert before == prt_vector_oracle(tokens, 16)
}

fn test_retrieval_query_bounds_and_score_oracle() {
	mut pt := new_page_table(4, 256, false, false)
	defer {
		pt.close_pools()
	}
	pid := pt.alloc_page(false) or {
		assert false, 'alloc_page failed: ${err}'
		return
	}
	// query dim follows live vmm_head_dim clamped to [1,256].
	pt.vmm_head_dim = 7
	query_tokens := [u32(101), 202, 303, 404]
	pt.set_retrieval_query(query_tokens)
	assert pt.retrieval_query.len == 7
	q_oracle := prt_vector_oracle(query_tokens, 7)
	for i in 0 .. 7 {
		assert prt_near(pt.retrieval_query[i], q_oracle[i])
	}

	// Without page bounds or FAS direction, score is zero even for valid/invalid pids.
	assert pt.retrieval_score(pid) == 0.0
	assert pt.retrieval_score(-1) == 0.0
	assert pt.retrieval_score(99) == 0.0

	// Token-key validation fails closed for invalid/free pages and empty keys.
	mut err_invalid := ''
	pt.set_page_token_key(-1, query_tokens) or { err_invalid = err.msg() }
	assert err_invalid.contains('invalid or free page')
	err_invalid = ''
	pt.set_page_token_key(99, query_tokens) or { err_invalid = err.msg() }
	assert err_invalid.contains('invalid or free page')
	err_invalid = ''
	pt.set_page_token_key(1, query_tokens) or { err_invalid = err.msg() }
	assert err_invalid.contains('invalid or free page')
	err_invalid = ''
	pt.set_page_token_key(pid, []u32{}) or { err_invalid = err.msg() }
	assert err_invalid.contains('non-empty')

	// Missing token key fails bounds indexing closed.
	mut err_missing := ''
	pt.index_page_retrieval_bounds(pid) or { err_missing = err.msg() }
	assert err_missing.contains('missing retrieval token key')
	err_missing = ''
	pt.index_page_retrieval_bounds(1) or { err_missing = err.msg() }
	assert err_missing.contains('invalid or free page')

	// Indexing derives bounds from the explicit token key (not payload bytes).
	pt.set_page_token_key(pid, query_tokens) or { panic(err) }
	pt.index_page_retrieval_bounds(pid) or { panic(err) }
	assert pid in pt.page_bounds
	qb := pt.page_bounds[pid]
	assert qb.k_min.len == 7 && qb.k_max.len == 7
	for i in 0 .. 7 {
		assert qb.k_min[i] == q_oracle[i]
		assert qb.k_max[i] == q_oracle[i]
	}
	// Analytic upper-bound score for identical query/key: sum(q_i * k_i).
	mut expected := f32(0.0)
	for i in 0 .. 7 {
		a := q_oracle[i] * qb.k_min[i]
		b := q_oracle[i] * qb.k_max[i]
		expected += if a > b { a } else { b }
	}
	got := pt.retrieval_score(pid)
	assert prt_near(got, expected)
	assert got > 0.0

	// A second key widens bounds and can only increase the upper-bound score.
	other_tokens := [u32(999), 1000, 1001]
	pt.set_page_token_key(pid, other_tokens) or { panic(err) }
	pt.index_page_retrieval_bounds(pid) or { panic(err) }
	other_oracle := prt_vector_oracle(other_tokens, 7)
	qb2 := pt.page_bounds[pid]
	for i in 0 .. 7 {
		assert qb2.k_min[i] == math.min(q_oracle[i], other_oracle[i])
		assert qb2.k_max[i] == math.max(q_oracle[i], other_oracle[i])
	}
	mut expected2 := f32(0.0)
	for i in 0 .. 7 {
		a := pt.retrieval_query[i] * qb2.k_min[i]
		b := pt.retrieval_query[i] * qb2.k_max[i]
		expected2 += if a > b { a } else { b }
	}
	got2 := pt.retrieval_score(pid)
	assert prt_near(got2, expected2)
	assert got2 >= got

	// Empty query clears and returns zero score even with live bounds.
	pt.set_retrieval_query([]u32{})
	assert pt.retrieval_query.len == 0
	assert pt.retrieval_score(pid) == 0.0

	// Dimension clamp/default behavior of set_retrieval_query.
	pt.vmm_head_dim = 0
	pt.set_retrieval_query([u32(7)])
	assert pt.retrieval_query.len == 256
	pt.vmm_head_dim = -9
	pt.set_retrieval_query([u32(7)])
	assert pt.retrieval_query.len == 256
	pt.vmm_head_dim = 300
	pt.set_retrieval_query([u32(7)])
	assert pt.retrieval_query.len == 256
	pt.vmm_head_dim = 37
	pt.set_retrieval_query([u32(7)])
	assert pt.retrieval_query.len == 37
	pt.vmm_head_dim = 1
	pt.set_retrieval_query([u32(7)])
	assert pt.retrieval_query.len == 1

	// FAS scorer fallback only applies when no page bounds exist; bounds take precedence.
	mut pt_fas := new_page_table(2, 16, false, false)
	defer {
		pt_fas.close_pools()
	}
	pt_fas.fas_scorer = FasKvScorer{
		direction: [f32(2.0), f32(-1.0), f32(0.5)]
	}
	pt_fas.retrieval_query = [f32(3.0), f32(4.0), f32(-2.0)]
	// dot = 6 - 4 - 1 = 1.0.
	assert prt_near(pt_fas.retrieval_score(0), f32(1.0))
	pt_fas.page_bounds[0] = QuestPageBounds{
		k_min: [f32(1.0), f32(1.0), f32(1.0)]
		k_max: [f32(1.0), f32(1.0), f32(1.0)]
	}
	// bounds score = 3 + 4 - 2 = 5.0, overriding FAS direction dot.
	assert prt_near(pt_fas.retrieval_score(0), f32(5.0))
	assert prt_near(pt_fas.retrieval_score(1), f32(1.0))
}

fn test_retrieval_head_count_duo_attn_rotation_and_clamps() {
	mut pt := new_page_table(16, 256, false, false)
	defer {
		pt.close_pools()
	}
	// Default construction enables DuoAttn (safe retention default); explicitly
	// opt out to exercise the all-heads retrieval fallback.
	assert pt.duo_attn.enabled
	pt.duo_attn.enabled = false
	assert !pt.duo_attn.enabled
	for layer in [0, 1, 7, -3] {
		assert pt.retrieval_head_count(layer, 8) == 8
		assert pt.retrieval_head_count(layer, 1) == 1
	}
	assert pt.retrieval_head_count(0, 0) == 0
	assert pt.retrieval_head_count(0, -4) == 0
	assert pt.is_retrieval_head(-5, 99, 8)

	// Enabled ratio=0.25, 12 heads => 3 retrieval heads per layer rotated by head+layer.
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: f32(0.25)
		sink_tokens:          4
		window_tokens:        8
	}
	for layer in [-3, -1, 0, 1, 5, 17] {
		mut count := 0
		for head in 0 .. 12 {
			rot := ((head + layer) % 12 + 12) % 12
			expected := rot < 3
			got := pt.is_retrieval_head(layer, head, 12)
			assert got == expected
			if got {
				count++
			}
		}
		assert count == 3
		assert pt.retrieval_head_count(layer, 12) == 3
	}
	// Exact rotation sanity: layer 1 with 8 heads, ratio .25 -> 2 heads at 7 and 0.
	pt.duo_attn.retrieval_head_ratio = f32(0.25)
	assert pt.retrieval_head_count(0, 8) == 2
	assert pt.retrieval_head_count(1, 8) == 2
	assert pt.retrieval_head_count(-1, 8) == 2
	assert pt.is_retrieval_head(1, 7, 8)
	assert pt.is_retrieval_head(1, 0, 8)
	assert !pt.is_retrieval_head(1, 1, 8)
	assert pt.is_retrieval_head(-1, 1, 8)
	assert !pt.is_retrieval_head(-1, 0, 8)

	// Ratio boundaries and clamping using exact binary fractions.
	ratios := [
		PrtRatioCase{
			ratio:    f32(0.0)
			heads:    8
			expected: 0
		},
		PrtRatioCase{
			ratio:    f32(-0.5)
			heads:    8
			expected: 0
		},
		PrtRatioCase{
			ratio:    f32(1.0)
			heads:    8
			expected: 8
		},
		PrtRatioCase{
			ratio:    f32(1.5)
			heads:    8
			expected: 8
		},
		PrtRatioCase{
			ratio:    f32(0.0625)
			heads:    4
			expected: 1
		},
		PrtRatioCase{
			ratio:    f32(0.125)
			heads:    8
			expected: 1
		},
		PrtRatioCase{
			ratio:    f32(0.25)
			heads:    8
			expected: 2
		},
		PrtRatioCase{
			ratio:    f32(0.375)
			heads:    8
			expected: 3
		},
		PrtRatioCase{
			ratio:    f32(0.5)
			heads:    8
			expected: 4
		},
		PrtRatioCase{
			ratio:    f32(0.75)
			heads:    8
			expected: 6
		},
		PrtRatioCase{
			ratio:    f32(0.875)
			heads:    8
			expected: 7
		},
		PrtRatioCase{
			ratio:    f32(0.5)
			heads:    1
			expected: 1
		},
		PrtRatioCase{
			ratio:    f32(0.75)
			heads:    1
			expected: 1
		},
	]
	for r in ratios {
		pt.duo_attn.retrieval_head_ratio = r.ratio
		assert pt.retrieval_head_count(0, r.heads) == r.expected
		assert pt.retrieval_head_count(5, r.heads) == r.expected
		assert pt.retrieval_head_count(-2, r.heads) == r.expected
	}
	// Zero/negative head counts yield zero retrieval heads via the loop bound.
	pt.duo_attn.retrieval_head_ratio = f32(0.5)
	assert pt.retrieval_head_count(0, 0) == 0
	assert pt.retrieval_head_count(0, -2) == 0
	// Disabling again restores all-heads retrieval.
	pt.duo_attn.enabled = false
	assert pt.retrieval_head_count(0, 8) == 8
	assert pt.retrieval_head_count(0, 0) == 0

	// Ratio/default interaction: DuoAttnConfig default ratio 0.25 when enabled only.
	pt.duo_attn = DuoAttnConfig{
		enabled: true
	}
	assert pt.duo_attn.retrieval_head_ratio == f32(0.25)
	assert pt.retrieval_head_count(2, 8) == 2
}

fn test_vmm_tx_layer_page_bytes_codecs_geometry_and_defaults() {
	// Analytic table over every codec with geometry 32 pagesize * 2 heads * 64 dim = 4096.
	codec_list := [
		codecs.KvCodec.nvfp4, .fp8_e4m3, .k8v8, .k8v4, .k4v4, .k4v4_kvlinc, .turbo4, .fp16, .kvarn,
		.d_lsa, .wht_q4_0, .polar_quant, .full_kv_bf16, .aqua_kv,
	]
	for c in codec_list {
		mut pt := new_page_table(4, 32, false, false)
		pt.kv_codec = c
		pt.vmm_num_kv_heads = 2
		pt.vmm_head_dim = 64
		expected := u64(math.ceil(4096.0 * prt_pair_bytes_oracle(c)))
		got := pt.vmm_tx_layer_page_bytes()
		assert got == expected
		// Layer count does not change per-layer page bytes.
		pt.vmm_num_kv_layers = 1
		assert pt.vmm_tx_layer_page_bytes() == expected
		pt.vmm_num_kv_layers = 48
		assert pt.vmm_tx_layer_page_bytes() == expected
		// Repeated reads are pure.
		assert pt.vmm_tx_layer_page_bytes() == expected
		pt.close_pools()
	}

	// Fractional byte per page must round up (ceil), never truncate.
	frac_cases := [
		PrtFracCase{
			codec: .nvfp4
			bytes: u64(4)
		},
		PrtFracCase{
			codec: .kvarn
			bytes: u64(3)
		},
		PrtFracCase{
			codec: .d_lsa
			bytes: u64(3)
		},
		PrtFracCase{
			codec: .aqua_kv
			bytes: u64(2)
		},
		PrtFracCase{
			codec: .k4v4_kvlinc
			bytes: u64(4)
		},
		PrtFracCase{
			codec: .fp16
			bytes: u64(12)
		},
		PrtFracCase{
			codec: .fp8_e4m3
			bytes: u64(6)
		},
	]
	for fc in frac_cases {
		mut pt := new_page_table(2, 3, false, false)
		pt.kv_codec = fc.codec
		pt.vmm_num_kv_heads = 1
		pt.vmm_head_dim = 1
		assert pt.page_size == 3
		assert pt.vmm_tx_layer_page_bytes() == fc.bytes
		pt.close_pools()
	}
	// Single-token geometry ceil(1.125)=2 for nvfp4.
	mut one := new_page_table(2, 1, false, false)
	one.kv_codec = .nvfp4
	one.vmm_num_kv_heads = 1
	one.vmm_head_dim = 1
	assert one.vmm_tx_layer_page_bytes() == u64(2)
	one.close_pools()

	// Zero/negative geometry falls back to page_size=256, heads=4, head_dim=256.
	pt_zero := PageTable{
		page_size:         0
		kv_codec:          .nvfp4
		vmm_num_kv_layers: 3
		vmm_num_kv_heads:  0
		vmm_head_dim:      0
	}
	// 1 layer * 4 heads * 256 dim * 1.125 * 256 page = 294912.
	assert pt_zero.vmm_tx_layer_page_bytes() == u64(294912)
	pt_neg := PageTable{
		page_size:         -10
		kv_codec:          .fp16
		vmm_num_kv_layers: -2
		vmm_num_kv_heads:  -4
		vmm_head_dim:      -8
	}
	// 1 * 4 * 256 * 4.0 * 256 = 1048576.
	assert pt_neg.vmm_tx_layer_page_bytes() == u64(1048576)
	// Explicit >256 head_dim is honored by the VMM byte footprint (no clamp here).
	pt_big := PageTable{
		page_size:         16
		kv_codec:          .fp8_e4m3
		vmm_num_kv_heads:  8
		vmm_head_dim:      512
	}
	// 8 * 512 * 2.0 = 8192 B/token * 16 = 131072.
	assert pt_big.vmm_tx_layer_page_bytes() == u64(131072)

	// Guard non-positive num_pages or page_size independently (kills || -> && mutant).
	assert compute_vmm_pool_bytes(.fp16, -1, 64, 1, 1, 64) == u64(0)
	assert compute_vmm_pool_bytes(.fp16, 4, -1, 1, 1, 64) == u64(0)
	assert compute_vmm_pool_bytes(.fp16, 4, 64, 1, 1, 64) == u64(4 * 64 * 256)

	// vmm_tx_layer_budget: zero max_slabs or zero slab_bytes must not cap total to 0
	// (kills > -> >= mutants on max_slabs and slab_bytes).
	mut pt_b := new_page_table(16, 256, false, false)
	defer {
		pt_b.close_pools()
	}
	pt_b.kv_codec = .fp16
	pt_b.vmm_num_kv_layers = 2
	pt_b.vmm_num_kv_heads = 4
	pt_b.vmm_head_dim = 256
	pb := pt_b.vmm_tx_layer_page_bytes()
	assert pb == u64(1048576)
	pt_b.vmm_pool = alloc.ElasticVmmPool{
		max_slabs:  0
		slab_bytes: u64(2 * 1024 * 1024)
	}
	assert pt_b.vmm_tx_layer_budget(pb) == u64(16 * 1024 * 1024)
	pt_b.vmm_pool = alloc.ElasticVmmPool{
		max_slabs:  4
		slab_bytes: 0
	}
	assert pt_b.vmm_tx_layer_budget(pb) == u64(16 * 1024 * 1024)
	pt_b.vmm_pool = alloc.ElasticVmmPool{
		max_slabs:  4
		slab_bytes: u64(2 * 1024 * 1024)
	}
	assert pt_b.vmm_tx_layer_budget(pb) == u64(4 * 1024 * 1024)
}
