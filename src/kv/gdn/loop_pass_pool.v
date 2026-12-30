module gdn

import math

// D4-14: Per-pass GDN/QSA state pools for 4-stream recurrent-depth loop adapters.
// Isolates recurrent state per (slot_id, pass_idx) so pass p never clobbers pass p-1.

pub struct LoopPassStateSlot {
pub:
	slot_id         int
	pass_idx        int
	gdn_state_bytes u64
	qsa_page_offset int
pub mut:
	gdn_epoch       u64
	qsa_tokens      int
	dirty           bool
	checksum        u64
}

pub struct LoopPassStatePool {
pub:
	max_slots       int
	max_passes      int
	gdn_bytes_per_p u64
	qsa_pages_per_p int
pub mut:
	slots           []LoopPassStateSlot
	active_pass     int
	rollbacks       u64
}

pub fn new_loop_pass_state_pool(max_slots int, max_passes int, gdn_bytes_per_pass u64, qsa_pages_per_pass int) !LoopPassStatePool {
	if max_slots <= 0 || max_passes <= 0 {
		return error('loop pass state pool requires positive max_slots (${max_slots}) and max_passes (${max_passes})')
	}
	total := max_slots * max_passes
	mut slots := []LoopPassStateSlot{cap: total}
	for s := 0; s < max_slots; s++ {
		for p := 0; p < max_passes; p++ {
			slots << LoopPassStateSlot{
				slot_id:         s
				pass_idx:        p
				gdn_state_bytes: gdn_bytes_per_pass
				qsa_page_offset: (s * max_passes + p) * qsa_pages_per_pass
			}
		}
	}
	return LoopPassStatePool{
		max_slots:       max_slots
		max_passes:      max_passes
		gdn_bytes_per_p: gdn_bytes_per_pass
		qsa_pages_per_p: qsa_pages_per_pass
		slots:           slots
	}
}

fn (p &LoopPassStatePool) flat_index(slot_id int, pass_idx int) !int {
	if slot_id < 0 || slot_id >= p.max_slots {
		return error('slot_id ${slot_id} out of range [0, ${p.max_slots})')
	}
	if pass_idx < 0 || pass_idx >= p.max_passes {
		return error('pass_idx ${pass_idx} out of range [0, ${p.max_passes})')
	}
	return slot_id * p.max_passes + pass_idx
}

pub fn (mut p LoopPassStatePool) touch_pass(slot_id int, pass_idx int, tokens_delta int, state_checksum u64) !LoopPassStateSlot {
	idx := p.flat_index(slot_id, pass_idx)!
	p.active_pass = pass_idx
	p.slots[idx].gdn_epoch++
	p.slots[idx].qsa_tokens += tokens_delta
	if p.slots[idx].qsa_tokens < 0 {
		p.slots[idx].qsa_tokens = 0
	}
	p.slots[idx].dirty = true
	p.slots[idx].checksum = state_checksum
	return p.slots[idx]
}

pub fn (p &LoopPassStatePool) get_pass(slot_id int, pass_idx int) !LoopPassStateSlot {
	idx := p.flat_index(slot_id, pass_idx)!
	return p.slots[idx]
}

// pass_kv_slot maps a logical (base_slot, pass_idx) pair to an isolated flat
// KV/GDN slot index so recurrent passes never overwrite earlier-pass state.
// Returns -1 when inputs are out of bounds.
pub fn (p &LoopPassStatePool) pass_kv_slot(base_slot int, pass_idx int) int {
	if base_slot < 0 || base_slot >= p.max_slots {
		return -1
	}
	if p.max_passes <= 1 {
		return if pass_idx == 0 { base_slot } else { -1 }
	}
	if pass_idx < 0 || pass_idx >= p.max_passes {
		return -1
	}
	return base_slot * p.max_passes + pass_idx
}

// pass_qsa_page_base returns the starting QSA page offset for (base_slot, pass_idx),
// or -1 when out of range.
pub fn (p &LoopPassStatePool) pass_qsa_page_base(base_slot int, pass_idx int) int {
	slot := p.pass_kv_slot(base_slot, pass_idx)
	if slot < 0 {
		return -1
	}
	return slot * p.qsa_pages_per_p
}

// rollback_slot resets all passes >= from_pass_idx for a slot while leaving earlier passes intact.
pub fn (mut p LoopPassStatePool) rollback_slot(slot_id int, from_pass_idx int) !int {
	if slot_id < 0 || slot_id >= p.max_slots {
		return error('slot_id ${slot_id} out of range [0, ${p.max_slots})')
	}
	if from_pass_idx < 0 || from_pass_idx >= p.max_passes {
		return error('from_pass_idx ${from_pass_idx} out of range [0, ${p.max_passes})')
	}
	mut cleared := 0
	for pass_i := from_pass_idx; pass_i < p.max_passes; pass_i++ {
		idx := slot_id * p.max_passes + pass_i
		p.slots[idx].gdn_epoch = 0
		p.slots[idx].qsa_tokens = 0
		p.slots[idx].dirty = false
		p.slots[idx].checksum = 0
		cleared++
	}
	p.rollbacks++
	return cleared
}

// loop_adapter_cache_key computes a 64-bit FNV-1a prefix-cache invalidation key from
// loop passes, omega, and sidecar hash so changing loop adapter params never hits stale KV.
pub fn loop_adapter_cache_key(num_passes int, omega f32, sidecar_hash string) u64 {
	mut h := u64(14695981039346656037)
	mix_u64 := fn (cur u64, v u64) u64 {
		mut x := cur
		for i := 0; i < 8; i++ {
			x ^= (v >> u64(i * 8)) & 0xff
			x *= 1099511628211
		}
		return x
	}
	h = mix_u64(h, u64(num_passes))
	omega_bits := u64(i64(omega * 1000000.0))
	h = mix_u64(h, omega_bits)
	for b in sidecar_hash.bytes() {
		h ^= u64(b)
		h *= 1099511628211
	}
	return h
}

// ============================================================================
// Multi-pass SWA KV pool (Pass-1 global KV + Pass-2+ W=64 ring)
// and exact logaddexp online-softmax merger
// ============================================================================

pub const loop_default_swa_window = 64

pub struct LoopSwaRingEntry {
pub:
	token_pos int
	key       []f32
	value     []f32
}

pub struct LoopSwaPassRing {
pub:
	pass_idx    int
	window_size int
	head_dim    int
pub mut:
	write_cursor int
	valid_count  int
	total_writes u64
	entries      []LoopSwaRingEntry
}

pub const loop_swa_max_global_bytes = u64(64 * 1024 * 1024)

pub struct LoopSwaPool {
pub:
	max_passes  int
	window_size int
	head_dim    int
pub mut:
	pass1_head             int
	pass1_count            int
	pass1_cap_tokens       int
	pass1_max_bytes        u64 = loop_swa_max_global_bytes
	pass1_global_keys      [][]f32
	pass1_global_values    [][]f32
	pass1_global_positions []int
	extra_pass_rings       []LoopSwaPassRing
}

pub struct AttentionPartial {
pub:
	out []f32
	lse f64
}

fn loop_swa_global_cap_tokens(head_dim int, max_bytes u64) !int {
	if head_dim <= 0 {
		return error('loop_swa_global_cap_tokens requires head_dim > 0, got ${head_dim}')
	}
	eff_max := if max_bytes > 0 { max_bytes } else { loop_swa_max_global_bytes }
	hdr_bytes := u64(2) * u64(sizeof([]f32)) + u64(sizeof(int))
	if u64(head_dim) > (~u64(0) - hdr_bytes) / 8 {
		return error('loop_swa_global_cap_tokens overflow for head_dim ${head_dim}')
	}
	bytes_per_tok := u64(head_dim) * 8 + hdr_bytes
	if bytes_per_tok > eff_max {
		return error('loop_swa_global_cap_tokens: token size ${bytes_per_tok} B exceeds byte cap ${eff_max} B')
	}
	max_by_bytes := eff_max / bytes_per_tok
	return if max_by_bytes < u64(loop_swa_max_global_tokens) {
		int(max_by_bytes)
	} else {
		loop_swa_max_global_tokens
	}
}

pub fn new_loop_swa_pool(max_passes int, head_dim int, swa_window int) !LoopSwaPool {
	if max_passes < 1 {
		return error('new_loop_swa_pool requires max_passes >= 1, got ${max_passes}')
	}
	if head_dim <= 0 {
		return error('new_loop_swa_pool requires head_dim > 0, got ${head_dim}')
	}
	cap_toks := loop_swa_global_cap_tokens(head_dim, loop_swa_max_global_bytes)!
	win := if swa_window > 0 { swa_window } else { loop_default_swa_window }
	mut rings := []LoopSwaPassRing{cap: if max_passes > 1 { max_passes - 1 } else { 0 }}
	for p := 1; p < max_passes; p++ {
		rings << LoopSwaPassRing{
			pass_idx:     p
			window_size:  win
			head_dim:     head_dim
			write_cursor: 0
			valid_count:  0
			total_writes: 0
			entries:      []LoopSwaRingEntry{len: win}
		}
	}
	return LoopSwaPool{
		max_passes:       max_passes
		window_size:      win
		head_dim:         head_dim
		pass1_cap_tokens: cap_toks
		pass1_max_bytes:  loop_swa_max_global_bytes
		extra_pass_rings: rings
	}
}

const loop_swa_max_global_tokens = 131072

// append_kv writes a (key, value) vector into Pass-1's fixed-capacity in-place
// global KV ring (pass_idx == 0; zero per-token heap allocation once full and
// zero interior-slice views) or into Pass-p's bounded SWA ring (pass_idx >= 1).
pub fn (mut p LoopSwaPool) append_kv(pass_idx int, token_pos int, key []f32, value []f32) ! {
	if pass_idx < 0 || pass_idx >= p.max_passes {
		return error('pass_idx ${pass_idx} out of range [0, ${p.max_passes})')
	}
	if key.len != p.head_dim || value.len != p.head_dim {
		return error('key/value dim mismatch: got (${key.len}, ${value.len}), expected ${p.head_dim}')
	}
	if pass_idx == 0 {
		dim := p.head_dim
		cap_toks := if p.pass1_cap_tokens > 0 {
			p.pass1_cap_tokens
		} else {
			loop_swa_global_cap_tokens(dim, p.pass1_max_bytes)!
		}
		if cap_toks <= 0 {
			return error('append_kv: pass1_cap_tokens must be > 0, got ${cap_toks}')
		}
		p.pass1_cap_tokens = cap_toks
		if p.pass1_count < cap_toks {
			p.pass1_global_keys << key.clone()
			p.pass1_global_values << value.clone()
			p.pass1_global_positions << token_pos
			p.pass1_count++
			return
		}
		// Full ring: overwrite oldest slot in place with zero per-token heap allocation.
		slot := if p.pass1_head >= 0 { p.pass1_head % cap_toks } else { 0 }
		if p.pass1_global_keys[slot].len == dim {
			copy(mut p.pass1_global_keys[slot], key)
		} else {
			p.pass1_global_keys[slot] = key.clone()
		}
		if p.pass1_global_values[slot].len == dim {
			copy(mut p.pass1_global_values[slot], value)
		} else {
			p.pass1_global_values[slot] = value.clone()
		}
		p.pass1_global_positions[slot] = token_pos
		p.pass1_head = (slot + 1) % cap_toks
		return
	}
	ridx := pass_idx - 1
	mut ring := &p.extra_pass_rings[ridx]
	ring.entries[ring.write_cursor] = LoopSwaRingEntry{
		token_pos: token_pos
		key:       key.clone()
		value:     value.clone()
	}
	ring.write_cursor = (ring.write_cursor + 1) % ring.window_size
	if ring.valid_count < ring.window_size {
		ring.valid_count++
	}
	ring.total_writes++
}

// ring_active_entries returns active SWA ring entries for pass_idx >= 1 in chronological
// (oldest-to-newest) order.
pub fn (p &LoopSwaPool) ring_active_entries(pass_idx int) ![]LoopSwaRingEntry {
	if pass_idx < 1 || pass_idx >= p.max_passes {
		return error('ring_active_entries requires pass_idx in [1, ${p.max_passes}), got ${pass_idx}')
	}
	ring := p.extra_pass_rings[pass_idx - 1]
	mut out := []LoopSwaRingEntry{cap: ring.valid_count}
	if ring.valid_count == 0 {
		return out
	}
	start := if ring.valid_count < ring.window_size { 0 } else { ring.write_cursor }
	for i := 0; i < ring.valid_count; i++ {
		idx := (start + i) % ring.window_size
		out << ring.entries[idx]
	}
	return out
}

pub fn (p &LoopSwaPool) kv_entry_count(pass_idx int) !int {
	if pass_idx < 0 || pass_idx >= p.max_passes {
		return error('pass_idx ${pass_idx} out of range [0, ${p.max_passes})')
	}
	if pass_idx == 0 {
		return p.pass1_count
	}
	return p.extra_pass_rings[pass_idx - 1].valid_count
}

// reset releases Pass-1 global KV arrays and resets all Pass-2+ SWA rings so pooled
// backing buffers and inner slice references are reclaimed between generations or on teardown.
pub fn (mut p LoopSwaPool) reset() {
	p.pass1_head = 0
	p.pass1_count = 0
	p.pass1_global_keys = [][]f32{}
	p.pass1_global_values = [][]f32{}
	p.pass1_global_positions = []int{}
	for i := 0; i < p.extra_pass_rings.len; i++ {
		p.extra_pass_rings[i].write_cursor = 0
		p.extra_pass_rings[i].valid_count = 0
		p.extra_pass_rings[i].total_writes = 0
		p.extra_pass_rings[i].entries = []LoopSwaRingEntry{len: p.extra_pass_rings[i].window_size}
	}
}

// logaddexp_f64 computes log(exp(a) + exp(b)) without overflow/underflow.
pub fn logaddexp_f64(a f64, b f64) f64 {
	if math.is_inf(a, -1) {
		return b
	}
	if math.is_inf(b, -1) {
		return a
	}
	m := if a > b { a } else { b }
	return m + math.log(math.exp(a - m) + math.exp(b - m))
}

// compute_attention_partial_fp64 computes exact FP64 scaled dot-product attention
// output vector and log-sum-exp denominator over a set of (keys, values).
pub fn compute_attention_partial_fp64(query []f32, keys [][]f32, values [][]f32, scale f64) !AttentionPartial {
	if query.len == 0 {
		return error('query must be non-empty')
	}
	if keys.len != values.len {
		return error('keys/values count mismatch: ${keys.len} != ${values.len}')
	}
	dim := query.len
	if keys.len == 0 {
		return AttentionPartial{
			out: []f32{len: dim, init: f32(0.0)}
			lse: math.inf(-1)
		}
	}
	mut scores := []f64{len: keys.len}
	mut max_s := math.inf(-1)
	for i := 0; i < keys.len; i++ {
		if keys[i].len != dim || values[i].len != dim {
			return error('key/value dim mismatch at index ${i}')
		}
		mut dot := f64(0.0)
		for d := 0; d < dim; d++ {
			dot += f64(query[d]) * f64(keys[i][d])
		}
		s := dot * scale
		scores[i] = s
		if s > max_s {
			max_s = s
		}
	}
	mut sum_exp := f64(0.0)
	mut acc := []f64{len: dim, init: f64(0.0)}
	for i := 0; i < keys.len; i++ {
		w := math.exp(scores[i] - max_s)
		sum_exp += w
		for d := 0; d < dim; d++ {
			acc[d] += w * f64(values[i][d])
		}
	}
	lse := max_s + math.log(sum_exp)
	mut out := []f32{len: dim}
	for d := 0; d < dim; d++ {
		out[d] = f32(acc[d] / sum_exp)
	}
	return AttentionPartial{
		out: out
		lse: lse
	}
}

// merge_pass1_global_and_swa_ring combines Pass-1 global attention (o_global, lse_global)
// and Pass-p local SWA ring attention (o_swa, lse_swa) via exact logaddexp online-softmax.
pub fn merge_pass1_global_and_swa_ring(global_part AttentionPartial, swa_part AttentionPartial) !AttentionPartial {
	if global_part.out.len == 0 || global_part.out.len != swa_part.out.len {
		return error('partial output dimension mismatch: ${global_part.out.len} vs ${swa_part.out.len}')
	}
	dim := global_part.out.len
	if math.is_inf(global_part.lse, -1) {
		return AttentionPartial{
			out: swa_part.out.clone()
			lse: swa_part.lse
		}
	}
	if math.is_inf(swa_part.lse, -1) {
		return AttentionPartial{
			out: global_part.out.clone()
			lse: global_part.lse
		}
	}
	lse_merged := logaddexp_f64(global_part.lse, swa_part.lse)
	w_g := math.exp(global_part.lse - lse_merged)
	w_s := math.exp(swa_part.lse - lse_merged)
	mut out := []f32{len: dim}
	for d := 0; d < dim; d++ {
		out[d] = f32(f64(global_part.out[d]) * w_g + f64(swa_part.out[d]) * w_s)
	}
	return AttentionPartial{
		out: out
		lse: lse_merged
	}
}
