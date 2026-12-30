module contracts

// Pure L0 cross-layer port DTOs and validation helpers shared across model,
// scheduler, multimodal, diffusion, and cognition without C flags, unsafe,
// OS, or I/O dependencies.

// ============================================================================
// Single-Capture-Stream Shared-Pool CUDA Graph Guard (DEBT-EDGE-003)
// ============================================================================

pub const graph_max_tokens = 10240

pub struct SharedGraphPoolGuard {
pub:
	device_id          int
	capture_stream_id  u64
	shared_pool_handle u64
	max_tokens         int
	num_model_layers   int
	full_attn_layers   []int
	static_kv_seq_cap  int
pub mut:
	captured_shapes                map[int]u64
	captured_graph_keys            map[string]u64
	capture_key                    string
	next_graph_id                  u64
	eager_fallback_count           u64
	rejected_stream_mismatch_count u64
}

pub struct GraphCaptureDecision {
pub:
	should_capture      bool
	cache_hit           bool
	graph_id            u64
	allocated_kv_tokens int
	reason              string
}

pub fn new_shared_graph_pool_guard(device_id int, capture_stream_id u64, shared_pool_handle u64, seq_max int, num_model_layers int, full_attn_layers []int) !SharedGraphPoolGuard {
	if device_id < 0 {
		return error('device_id must be non-negative, got ${device_id}')
	}
	if capture_stream_id == 0 {
		return error('capture_stream_id must be non-zero')
	}
	if shared_pool_handle == 0 {
		return error('shared_pool_handle must be non-zero')
	}
	if seq_max <= 0 {
		return error('seq_max must be positive, got ${seq_max}')
	}
	kv_cap := if seq_max < graph_max_tokens { seq_max } else { graph_max_tokens }
	return SharedGraphPoolGuard{
		device_id:           device_id
		capture_stream_id:   capture_stream_id
		shared_pool_handle:  shared_pool_handle
		max_tokens:          graph_max_tokens
		num_model_layers:    num_model_layers
		full_attn_layers:    full_attn_layers.clone()
		static_kv_seq_cap:   kv_cap
		captured_shapes:     map[int]u64{}
		captured_graph_keys: map[string]u64{}
		next_graph_id:       1
	}
}

pub fn (mut g SharedGraphPoolGuard) request_capture(token_count int, stream_id u64, pool_handle u64) !GraphCaptureDecision {
	if token_count <= 0 {
		return error('token_count must be positive, got ${token_count}')
	}
	graph_key := if g.capture_key.len > 0 {
		'${g.capture_key}|tok=${token_count}|dev=${g.device_id}|stream=${stream_id}|pool=${pool_handle}|kv=${g.static_kv_seq_cap}'
	} else {
		'tok=${token_count}|dev=${g.device_id}|stream=${stream_id}|pool=${pool_handle}|kv=${g.static_kv_seq_cap}'
	}
	g.capture_key = ''
	if graph_key.len == 0 {
		return error('graph_key must be non-empty')
	}
	if stream_id != g.capture_stream_id {
		g.rejected_stream_mismatch_count++
		return error('single-capture-stream invariant violated: got stream=${stream_id}, expected=${g.capture_stream_id}')
	}
	if pool_handle != g.shared_pool_handle {
		return error('shared-pool invariant violated: got pool=${pool_handle}, expected=${g.shared_pool_handle}')
	}
	if token_count > g.max_tokens {
		g.eager_fallback_count++
		return GraphCaptureDecision{
			should_capture:      false
			cache_hit:           false
			graph_id:            0
			allocated_kv_tokens: 0
			reason:              'exceeds_graph_max_tokens'
		}
	}
	if existing_id := g.captured_graph_keys[graph_key] {
		return GraphCaptureDecision{
			should_capture:      true
			cache_hit:           true
			graph_id:            existing_id
			allocated_kv_tokens: g.static_kv_seq_cap
			reason:              'replay_cached_graph'
		}
	}
	if g.captured_shapes.len >= 256 && token_count !in g.captured_shapes {
		mut oldest_shape := -1
		mut oldest_gid := u64(0xffffffffffffffff)
		for shape_k, shape_gid in g.captured_shapes {
			if shape_gid < oldest_gid {
				oldest_gid = shape_gid
				oldest_shape = shape_k
			}
		}
		if oldest_shape >= 0 {
			g.captured_shapes.delete(oldest_shape)
		}
	}
	if g.captured_graph_keys.len >= 256 && graph_key !in g.captured_graph_keys {
		mut oldest_key := ''
		mut oldest_gid := u64(0xffffffffffffffff)
		for gk, ggid in g.captured_graph_keys {
			if ggid < oldest_gid {
				oldest_gid = ggid
				oldest_key = gk
			}
		}
		if oldest_key.len > 0 {
			g.captured_graph_keys.delete(oldest_key)
		}
	}
	gid := g.next_graph_id
	g.next_graph_id++
	g.captured_graph_keys[graph_key] = gid
	g.captured_shapes[token_count] = gid
	return GraphCaptureDecision{
		should_capture:      true
		cache_hit:           false
		graph_id:            gid
		allocated_kv_tokens: g.static_kv_seq_cap
		reason:              'captured_new_shape'
	}
}

pub fn (g &SharedGraphPoolGuard) is_full_attn_layer(layer_idx int) bool {
	for l in g.full_attn_layers {
		if l == layer_idx {
			return true
		}
	}
	return false
}

pub fn (g &SharedGraphPoolGuard) validate_pool_invariants() ! {
	if g.capture_stream_id == 0 || g.shared_pool_handle == 0 {
		return error('invalid zero stream or shared pool handle')
	}
	if g.max_tokens <= 0 || g.max_tokens > graph_max_tokens {
		return error('max_tokens=${g.max_tokens} exceeds graph_max_tokens=${graph_max_tokens}')
	}
	if g.static_kv_seq_cap <= 0 || g.static_kv_seq_cap > g.max_tokens {
		return error('static_kv_seq_cap=${g.static_kv_seq_cap} out of [1..${g.max_tokens}]')
	}
	if g.num_model_layers <= 0 {
		return error('num_model_layers=${g.num_model_layers} must be positive')
	}
	mut seen_layers := map[int]bool{}
	for layer_idx in g.full_attn_layers {
		if layer_idx < 0 || layer_idx >= g.num_model_layers {
			return error('full_attn_layer entry ${layer_idx} out of model layer range [0, ${g.num_model_layers})')
		}
		if seen_layers[layer_idx] {
			return error('duplicate full_attn_layer entry: ${layer_idx}')
		}
		if !g.is_full_attn_layer(layer_idx) {
			return error('full_attn_layer entry ${layer_idx} missing from full-attention layer set')
		}
		seen_layers[layer_idx] = true
	}
	for shape_toks, gid in g.captured_shapes {
		if shape_toks <= 0 || shape_toks > g.max_tokens {
			return error('captured shape token_count=${shape_toks} violates graph_max_tokens=${g.max_tokens}')
		}
		if gid == 0 {
			return error('captured shape token_count=${shape_toks} has invalid graph_id=0')
		}
	}
	for graph_key, gid in g.captured_graph_keys {
		if graph_key.len == 0 {
			return error('captured graph key must be non-empty')
		}
		if gid == 0 {
			return error('captured graph key=${graph_key} has invalid graph_id=0')
		}
	}
}

// ============================================================================
// EXL3 Quantized Linear Descriptor & Launch Validation (DEBT-EDGE-004)
// ============================================================================

pub struct Exl3LinearDesc {
pub:
	name            string
	bits_per_weight int
	codebook_id     int
	in_features     int
	out_features    int
	has_suh         bool
	has_svh         bool
	has_bias        bool
	mcg             bool
	mul1            bool
	trellis_shard   string
	suh_shard       string
	svh_shard       string
	trellis_key     string
	suh_key         string
	svh_key         string
	sha256          string
}

pub fn exl3_valid_bpw(bpw int) bool {
	return (bpw >= 1 && bpw <= 8) || bpw == 103 || bpw == 105 || bpw == 107
}

// validate_exl3_linear_launch validates EXL3/EXLR8 geometry, alignment, bpw,
// codebook, and pointer-presence flags. Returns (is_exlr8, err_code) where
// err_code == 0 indicates a valid launch and negative codes match
// exl3_linear_forward_f16_gpu.
pub fn validate_exl3_linear_launch(desc &Exl3LinearDesc, rows int, has_x bool, has_trellis bool, has_suh bool, has_svh bool, has_work_x bool, has_w_f16_scratch bool, has_y bool) (bool, int) {
	if rows <= 0 || desc.in_features <= 0 || desc.out_features <= 0 {
		return false, -1
	}
	k_dim := desc.in_features
	n_dim := desc.out_features
	if desc.codebook_id >= 6 && desc.codebook_id <= 14 {
		if (k_dim & 127) != 0 || (n_dim & 127) != 0 {
			return true, -2
		}
		if !has_x || !has_trellis || !has_w_f16_scratch || !has_y {
			return true, -7
		}
		if !has_suh || !has_svh || !has_work_x {
			return true, -8
		}
		return true, 0
	}
	if (k_dim & 15) != 0 || (n_dim & 15) != 0 {
		return false, -2
	}
	if !exl3_valid_bpw(desc.bits_per_weight) {
		return false, -3
	}
	if desc.codebook_id < 0 || desc.codebook_id > 5 {
		return false, -4
	}
	is_half_bpw := desc.bits_per_weight >= 103
	if is_half_bpw && desc.codebook_id != 2 && desc.codebook_id != 5 {
		return false, -5
	}
	if (desc.codebook_id == 3 || desc.codebook_id == 4) && desc.bits_per_weight > 6 {
		return false, -6
	}
	if !has_x || !has_trellis || !has_w_f16_scratch || !has_y {
		return false, -7
	}
	if has_suh && ((k_dim & 127) != 0 || !has_work_x) {
		return false, -8
	}
	if has_svh && (n_dim & 127) != 0 {
		return false, -9
	}
	return false, 0
}

// ============================================================================
// Model Token / Loop-CD / CJK-Head-Block / EOS Port DTOs (DEBT-EDGE-014)
// ============================================================================

pub struct LoopCDState {
pub:
	max_passes   int = 1
	min_passes   int = 1
	delta_thresh f32 = 0.02
	conf_thresh  f32 = 0.92
pub mut:
	credits      f32
	passes_run   int
	early_exited bool
}

pub fn new_loop_cd_state(max_passes int, min_passes int, delta_thresh f32, conf_thresh f32) LoopCDState {
	mp := if max_passes > 0 { max_passes } else { 1 }
	minp := if min_passes > 0 && min_passes <= mp { min_passes } else { 1 }
	return LoopCDState{
		max_passes:   mp
		min_passes:   minp
		delta_thresh: delta_thresh
		conf_thresh:  conf_thresh
		credits:      f32(mp - 1)
	}
}

pub fn (mut s LoopCDState) should_continue(pass_idx int, delta_norm f32, top_prob f32) bool {
	s.passes_run = pass_idx + 1
	if s.passes_run < s.min_passes {
		return true
	}
	if s.passes_run >= s.max_passes {
		return false
	}
	if delta_norm <= s.delta_thresh && top_prob >= s.conf_thresh {
		s.early_exited = true
		return false
	}
	clamped_prob := if top_prob < 0.0 {
		f32(0.0)
	} else if top_prob > 1.0 {
		f32(1.0)
	} else {
		top_prob
	}
	cost := if clamped_prob >= s.conf_thresh {
		f32(1.0)
	} else {
		f32(0.5) + clamped_prob * f32(0.5)
	}
	s.credits -= cost
	if s.credits < 0.0 {
		s.early_exited = true
		return false
	}
	return true
}

pub struct VocabBitmask {
pub:
	vocab_size int
pub mut:
	words []u32
}

pub fn new_vocab_bitmask(vocab_size int) VocabBitmask {
	n := if vocab_size > 0 { vocab_size } else { 0 }
	n_words := (n + 31) / 32
	return VocabBitmask{
		vocab_size: n
		words:      []u32{len: n_words}
	}
}

pub fn (mut b VocabBitmask) set_allowed(id int) {
	if id < 0 || id >= b.vocab_size {
		return
	}
	b.words[id >> 5] |= u32(1) << u32(id & 31)
}

pub fn (mut b VocabBitmask) clear_allowed(id int) {
	if id < 0 || id >= b.vocab_size {
		return
	}
	b.words[id >> 5] &= ~(u32(1) << u32(id & 31))
}

pub fn (mut b VocabBitmask) allow_all() {
	if b.vocab_size <= 0 || b.words.len == 0 {
		return
	}
	full_words := b.vocab_size >> 5
	for i := 0; i < full_words; i++ {
		b.words[i] = u32(0xffffffff)
	}
	rem := b.vocab_size & 31
	if rem > 0 {
		b.words[full_words] = (u32(1) << u32(rem)) - u32(1)
	}
}

pub fn (b &VocabBitmask) is_allowed(id int) bool {
	if id < 0 || id >= b.vocab_size {
		return false
	}
	return ((b.words[id >> 5] >> u32(id & 31)) & u32(1)) != 0
}

pub fn (b &VocabBitmask) allowed_count() int {
	mut count := 0
	for id := 0; id < b.vocab_size; id++ {
		if b.is_allowed(id) {
			count++
		}
	}
	return count
}

pub fn (b &VocabBitmask) as_u32_words() []u32 {
	return b.words
}

pub struct CjkHeadBlockConfig {
pub:
	enabled                 bool = true
	block_cjk               bool = true
	block_kana              bool = true
	block_hangul            bool = true
	block_fullwidth         bool
	allow_if_prompt_has_cjk bool = true
}

pub struct CjkHeadBlock {
pub:
	cfg           CjkHeadBlockConfig
	vocab_size    int
	allowed_mask  VocabBitmask
	blocked_ids   []int
	blocked_count int
}

@[inline]
pub fn is_cjk_codepoint(cp u32, cfg CjkHeadBlockConfig) bool {
	if cfg.block_cjk {
		if cp >= 0x2E80 && cp <= 0x303F {
			return true
		}
		if cp >= 0x3100 && cp <= 0x312F {
			return true
		}
		if cp >= 0x3190 && cp <= 0x33FF {
			return true
		}
		if cp >= 0x3400 && cp <= 0x4DBF {
			return true
		}
		if cp >= 0x4E00 && cp <= 0x9FFF {
			return true
		}
		if cp >= 0xF900 && cp <= 0xFAFF {
			return true
		}
		if cp >= 0x20000 && cp <= 0x323AF {
			return true
		}
	}
	if cfg.block_kana {
		if (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) {
			return true
		}
	}
	if cfg.block_hangul {
		if (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F)
			|| (cp >= 0xAC00 && cp <= 0xD7AF) {
			return true
		}
	}
	if cfg.block_fullwidth {
		if cp >= 0xFF00 && cp <= 0xFFEF {
			return true
		}
	}
	return false
}

pub fn is_cjk_token(tok string, cfg CjkHeadBlockConfig) bool {
	mut i := 0
	for i < tok.len {
		b0 := tok[i]
		if b0 < 0x80 {
			i++
			continue
		}
		mut cp := u32(0)
		mut step := 1
		if (b0 & 0xE0) == 0xC0 && i + 1 < tok.len {
			b1 := tok[i + 1]
			if (b1 & 0xC0) == 0x80 {
				cand := (u32(b0 & 0x1F) << 6) | u32(b1 & 0x3F)
				if cand >= 0x80 {
					cp = cand
					step = 2
				}
			}
		} else if (b0 & 0xF0) == 0xE0 && i + 2 < tok.len {
			b1 := tok[i + 1]
			b2 := tok[i + 2]
			if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
				cand := (u32(b0 & 0x0F) << 12) | (u32(b1 & 0x3F) << 6) | u32(b2 & 0x3F)
				if cand >= 0x800 && !(cand >= 0xD800 && cand <= 0xDFFF) {
					cp = cand
					step = 3
				}
			}
		} else if (b0 & 0xF8) == 0xF0 && i + 3 < tok.len {
			b1 := tok[i + 1]
			b2 := tok[i + 2]
			b3 := tok[i + 3]
			if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
				cand := (u32(b0 & 0x07) << 18) | (u32(b1 & 0x3F) << 12) | (u32(b2 & 0x3F) << 6) | u32(b3 & 0x3F)
				if cand >= 0x10000 && cand <= 0x10FFFF {
					cp = cand
					step = 4
				}
			}
		}
		if cp > 0 && is_cjk_codepoint(cp, cfg) {
			return true
		}
		i += step
	}
	return false
}

pub fn text_contains_cjk(text string) bool {
	return is_cjk_token(text, CjkHeadBlockConfig{})
}

pub fn build_cjk_head_block(vocab_strs []string, cfg CjkHeadBlockConfig) CjkHeadBlock {
	mut mask := new_vocab_bitmask(vocab_strs.len)
	mask.allow_all()
	mut blocked := []int{}
	if cfg.enabled {
		for id, tok in vocab_strs {
			if is_cjk_token(tok, cfg) {
				mask.clear_allowed(id)
				blocked << id
			}
		}
	}
	return CjkHeadBlock{
		cfg:           cfg
		vocab_size:    vocab_strs.len
		allowed_mask:  mask
		blocked_ids:   blocked
		blocked_count: blocked.len
	}
}

pub fn (b &CjkHeadBlock) should_apply(prompt_text string) bool {
	if !b.cfg.enabled || b.blocked_count == 0 {
		return false
	}
	if b.cfg.allow_if_prompt_has_cjk && is_cjk_token(prompt_text, b.cfg) {
		return false
	}
	return true
}

pub struct EosResolutionResult {
pub:
	eos_ids []int
	tier    int
	source  string
}

fn dedup_valid_eos(raw []int, vocab_size int) []int {
	mut seen := map[int]bool{}
	mut out := []int{}
	for id in raw {
		if id >= 0 && (vocab_size <= 0 || id < vocab_size) && id !in seen {
			seen[id] = true
			out << id
		}
	}
	return out
}

pub fn resolve_eos_tokens_3tier(gen_config_eos []int, config_eos []int, vocab_strs []string, vocab_size int) EosResolutionResult {
	eff_v := if vocab_size > 0 { vocab_size } else { vocab_strs.len }
	t1 := dedup_valid_eos(gen_config_eos, eff_v)
	if t1.len > 0 {
		return EosResolutionResult{
			eos_ids: t1
			tier:    1
			source:  'generation_config'
		}
	}
	t2 := dedup_valid_eos(config_eos, eff_v)
	if t2.len > 0 {
		return EosResolutionResult{
			eos_ids: t2
			tier:    2
			source:  'config'
		}
	}
	sentinels := [
		'<|im_end|>',
		'<|endoftext|>',
		'</s>',
		'<|eot_id|>',
		'<end_of_turn>',
		'<eos>',
		'<|end|>',
	]
	mut found := []int{}
	mut seen := map[int]bool{}
	for s in sentinels {
		for tid, tok in vocab_strs {
			if tok == s && tid !in seen {
				seen[tid] = true
				found << tid
			}
		}
	}
	if found.len > 0 {
		return EosResolutionResult{
			eos_ids: found
			tier:    3
			source:  'vocab_sentinel_probe'
		}
	}
	return EosResolutionResult{
		eos_ids: []int{}
		tier:    0
		source:  'none'
	}
}

pub struct ParsedToolCall {
pub:
	id   string
	name string
	args map[string]string
}

pub struct ToolCallDelta {
pub:
	index       int
	id          string
	name        string
	arg_key     string
	arg_delta   string
	is_start    bool
	is_end      bool
	is_raw_json bool
}

pub struct StreamDelta {
pub:
	content         string
	reasoning       string
	error_code      string
	tool_call       ?ParsedToolCall
	tool_call_delta ?ToolCallDelta
}
