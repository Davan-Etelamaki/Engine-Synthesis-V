module methods

import math

// Bidirectional self-speculative drafting and top-256 factored Markov head.

pub const markov_shortlist_cap = 256

// ============================================================================
// slot0_clean_bidir attention mask + 0-byte-KV read-only prefix drafting
// ============================================================================

pub struct Slot0CleanBidirMask {
pub:
	prefix_len int
	draft_len  int
	total_len  int
pub mut:
	mask []bool
}

// build_slot0_clean_bidir_mask builds a (prefix_len + draft_len)^2 attention mask:
//   - Prefix rows [0..prefix_len-1]: strictly causal (col <= row).
//   - Draft slot 0 (row == prefix_len): attends to prefix + itself only (col <= prefix_len),
//     blocking noisy future mask tokens in slots 1..draft_len-1.
//   - Draft slots 1..draft_len-1 (row > prefix_len): attend causally to prefix and
//     bidirectionally across the entire draft block [prefix_len..total_len-1].
pub fn build_slot0_clean_bidir_mask(prefix_len int, draft_len int) !Slot0CleanBidirMask {
	if prefix_len < 0 {
		return error('prefix_len must be non-negative, got ${prefix_len}')
	}
	if draft_len <= 0 {
		return error('draft_len must be positive, got ${draft_len}')
	}
	total := prefix_len + draft_len
	mut mask := []bool{len: total * total, init: false}
	for r := 0; r < total; r++ {
		row_off := r * total
		if r < prefix_len {
			// Causal read-only prefix.
			for c := 0; c <= r; c++ {
				mask[row_off + c] = true
			}
		} else if r == prefix_len {
			// Clean anchor slot 0: prefix + self only.
			for c := 0; c <= prefix_len; c++ {
				mask[row_off + c] = true
			}
		} else {
			// Draft slots 1..K-1: prefix + full bidirectional draft block.
			for c := 0; c < total; c++ {
				mask[row_off + c] = true
			}
		}
	}
	return Slot0CleanBidirMask{
		prefix_len: prefix_len
		draft_len:  draft_len
		total_len:  total
		mask:       mask
	}
}

pub fn (m &Slot0CleanBidirMask) can_attend(query_pos int, key_pos int) bool {
	if query_pos < 0 || query_pos >= m.total_len || key_pos < 0 || key_pos >= m.total_len {
		return false
	}
	idx := query_pos * m.total_len + key_pos
	if idx < 0 || idx >= m.mask.len {
		return false
	}
	return m.mask[idx]
}

// validate_slot0_clean_bidir_mask verifies all structural invariants of the mask.
pub fn validate_slot0_clean_bidir_mask(m &Slot0CleanBidirMask) ! {
	if m.prefix_len < 0 || m.draft_len <= 0 || m.total_len != m.prefix_len + m.draft_len {
		return error('invalid mask geometry: prefix=${m.prefix_len} draft=${m.draft_len} total=${m.total_len}')
	}
	if m.mask.len != m.total_len * m.total_len {
		return error('mask buffer length mismatch: ${m.mask.len} != ${m.total_len * m.total_len}')
	}
	for r := 0; r < m.total_len; r++ {
		for c := 0; c < m.total_len; c++ {
			got := m.can_attend(r, c)
			expected := if r < m.prefix_len {
				c <= r
			} else if r == m.prefix_len {
				c <= m.prefix_len
			} else {
				true
			}
			if got != expected {
				return error('slot0_clean_bidir invariant violated at (row=${r}, col=${c}): got=${got} expected=${expected}')
			}
		}
	}
}

// BidirPrefixDraftState tracks read-only prefix drafting with strictly 0 bytes of
// speculative KV cache allocated for draft slots.
pub struct BidirPrefixDraftState {
pub:
	max_draft_k   int
	mask_token_id int
pub mut:
	prefix_len               int
	anchor_token_id          int
	draft_tokens             []int
	draft_kv_bytes_allocated u64
	in_draft                 bool
	total_accepted           u64
	total_rollbacks          u64
}

pub fn new_bidir_prefix_draft_state(prefix_len int, max_draft_k int, mask_token_id int) !BidirPrefixDraftState {
	if prefix_len < 0 {
		return error('prefix_len must be non-negative, got ${prefix_len}')
	}
	if max_draft_k <= 0 {
		return error('max_draft_k must be positive, got ${max_draft_k}')
	}
	return BidirPrefixDraftState{
		max_draft_k:              max_draft_k
		mask_token_id:            mask_token_id
		prefix_len:               prefix_len
		draft_kv_bytes_allocated: 0
		in_draft:                 false
	}
}

// begin_draft_block prepares a speculative block [anchor_token_id, mask_id, ..., mask_id]
// against the frozen read-only prefix without allocating any draft KV cache bytes.
pub fn (mut s BidirPrefixDraftState) begin_draft_block(anchor_token_id int, k int) !Slot0CleanBidirMask {
	if s.in_draft {
		return error('draft block already active; commit or rollback before starting a new block')
	}
	if s.draft_kv_bytes_allocated != 0 {
		return error('draft_kv_bytes_allocated must be 0, got ${s.draft_kv_bytes_allocated}')
	}
	if k <= 0 || k > s.max_draft_k {
		return error('draft block length ${k} out of bounds [1, ${s.max_draft_k}]')
	}
	mask := build_slot0_clean_bidir_mask(s.prefix_len, k)!
	s.anchor_token_id = anchor_token_id
	s.draft_tokens = []int{len: k, init: s.mask_token_id}
	s.draft_tokens[0] = anchor_token_id
	s.in_draft = true
	// Ephemeral draft activations never allocate persistent draft KV bytes.
	s.draft_kv_bytes_allocated = 0
	return mask
}

// commit_or_rollback applies zero-allocation transition after target verification:
// advances the read-only prefix length by accepted_count and discards ephemeral draft slots.
pub fn (mut s BidirPrefixDraftState) commit_or_rollback(accepted_count int) !int {
	if !s.in_draft {
		return error('cannot commit or rollback without an active draft block')
	}
	if s.draft_kv_bytes_allocated != 0 {
		return error('draft_kv_bytes_allocated must be 0, got ${s.draft_kv_bytes_allocated}')
	}
	if accepted_count < 0 || accepted_count > s.draft_tokens.len {
		return error('accepted_count ${accepted_count} out of bounds [0, ${s.draft_tokens.len}]')
	}
	if s.prefix_len < 0 || s.total_accepted > u64(s.prefix_len) {
		return error('bidir draft invariant violated: total_accepted ${s.total_accepted} > prefix_len ${s.prefix_len}')
	}
	s.prefix_len += accepted_count
	s.total_accepted += u64(accepted_count)
	if accepted_count < s.draft_tokens.len {
		s.total_rollbacks++
	}
	s.draft_tokens = []int{}
	s.in_draft = false
	s.draft_kv_bytes_allocated = 0
	return s.prefix_len
}

// ============================================================================
// Top-256 FactoredMarkovHead (U_256 x V_256) with post-correction softcap
// and exact step-0 identity invariant
// ============================================================================

pub struct FactoredMarkovHead {
pub:
	shortlist_size int
	rank           int
	softcap        f32
	vocab_ids      []int
pub mut:
	id_to_slot map[int]int
	u_mat      []f32 // [shortlist_size, rank] source token embeddings
	v_mat      []f32 // [shortlist_size, rank] target transition projection (zero-init)
	updates    u64
}

// apply_logit_softcap applies cap * tanh(x / cap) elementwise in FP64 precision.
pub fn apply_logit_softcap(logits []f32, cap f32) []f32 {
	if cap <= f32(0.0) {
		return logits.clone()
	}
	c64 := f64(cap)
	mut out := []f32{len: logits.len}
	for i, x in logits {
		out[i] = f32(c64 * math.tanh(f64(x) / c64))
	}
	return out
}

// new_factored_markov_head constructs a rank-r factored Markov head over up to 256
// hot vocabulary tokens. v_mat is zero-initialized so an untrained head has zero bias.
pub fn new_factored_markov_head(vocab_ids []int, rank int, softcap f32) !FactoredMarkovHead {
	if vocab_ids.len == 0 || vocab_ids.len > markov_shortlist_cap {
		return error('shortlist size must be in [1, ${markov_shortlist_cap}], got ${vocab_ids.len}')
	}
	if rank <= 0 {
		return error('rank must be positive, got ${rank}')
	}
	if softcap <= f32(0.0) || math.is_nan(f64(softcap)) || math.is_inf(f64(softcap), 0) {
		return error('softcap must be finite and positive, got ${softcap}')
	}
	n := vocab_ids.len
	mut id_to_slot := map[int]int{}
	for idx, tid in vocab_ids {
		if tid in id_to_slot {
			return error('duplicate vocab_id ${tid} in shortlist')
		}
		id_to_slot[tid] = idx
	}
	// Deterministic unit-norm source features U[slot, r].
	mut u_mat := []f32{len: n * rank}
	for s := 0; s < n; s++ {
		mut sq_sum := f64(0.0)
		for r := 0; r < rank; r++ {
			angle := f64((s + 1) * (r + 1)) * 0.37 + f64(r) * 0.13
			val := math.cos(angle)
			u_mat[s * rank + r] = f32(val)
			sq_sum += val * val
		}
		inv_norm := if sq_sum > 1e-12 { 1.0 / math.sqrt(sq_sum) } else { 1.0 }
		for r := 0; r < rank; r++ {
			u_mat[s * rank + r] = f32(f64(u_mat[s * rank + r]) * inv_norm)
		}
	}
	// Zero-initialized output projection V[slot, r].
	v_mat := []f32{len: n * rank, init: f32(0.0)}
	return FactoredMarkovHead{
		shortlist_size: n
		rank:           rank
		softcap:        softcap
		vocab_ids:      vocab_ids.clone()
		id_to_slot:     id_to_slot
		u_mat:          u_mat
		v_mat:          v_mat
		updates:        0
	}
}

// score_step refines base_logits over the top-256 shortlist.
// At step_idx == 0, enforces exact step-0 identity (returns base_logits untouched).
// At step_idx > 0, adds low-rank transition bias U[prev] @ V^T and applies post-correction softcap.
pub fn (h &FactoredMarkovHead) score_step(step_idx int, prev_token_id int, base_logits []f32) ![]f32 {
	if base_logits.len != h.shortlist_size {
		return error('base_logits length ${base_logits.len} != shortlist_size ${h.shortlist_size}')
	}
	if step_idx < 0 {
		return error('step_idx must be non-negative, got ${step_idx}')
	}
	if step_idx == 0 {
		return base_logits.clone()
	}
	mut corrected := base_logits.clone()
	if prev_slot := h.id_to_slot[prev_token_id] {
		u_off := prev_slot * h.rank
		for c := 0; c < h.shortlist_size; c++ {
			v_off := c * h.rank
			mut dot := f64(0.0)
			for r := 0; r < h.rank; r++ {
				dot += f64(h.u_mat[u_off + r]) * f64(h.v_mat[v_off + r])
			}
			corrected[c] = f32(f64(corrected[c]) + dot)
		}
	}
	return apply_logit_softcap(corrected, h.softcap)
}

// update_transition applies an online bigram update shifting V[next] along U[prev].
// Returns true if both tokens are in the top-256 shortlist and the update was applied.
pub fn (mut h FactoredMarkovHead) update_transition(prev_token_id int, next_token_id int, lr f32) bool {
	if lr <= f32(0.0) || math.is_nan(f64(lr)) || math.is_inf(f64(lr), 0) {
		return false
	}
	prev_slot := h.id_to_slot[prev_token_id] or { return false }
	next_slot := h.id_to_slot[next_token_id] or { return false }
	u_off := prev_slot * h.rank
	v_off := next_slot * h.rank
	for r := 0; r < h.rank; r++ {
		h.v_mat[v_off + r] += lr * h.u_mat[u_off + r]
	}
	h.updates++
	return true
}

// propose_top_k scores the shortlist and returns the top-k candidate vocabulary token IDs.
pub fn (h &FactoredMarkovHead) propose_top_k(step_idx int, prev_token_id int, base_logits []f32, k int) ![]int {
	if k <= 0 || k > h.shortlist_size {
		return error('k must be in [1, ${h.shortlist_size}], got ${k}')
	}
	scored := h.score_step(step_idx, prev_token_id, base_logits)!
	mut used := []bool{len: h.shortlist_size, init: false}
	mut out := []int{cap: k}
	for _ in 0 .. k {
		mut best_idx := -1
		mut best_val := f32(-1e38)
		for i := 0; i < h.shortlist_size; i++ {
			if used[i] {
				continue
			}
			if best_idx < 0 || scored[i] > best_val {
				best_idx = i
				best_val = scored[i]
			}
		}
		if best_idx < 0 {
			break
		}
		used[best_idx] = true
		out << h.vocab_ids[best_idx]
	}
	return out
}
