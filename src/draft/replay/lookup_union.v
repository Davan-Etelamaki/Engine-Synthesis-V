module replay

// D6-04: GPU-resident spec-lookup with intra-step drafter-edit splicing,
// PLD suffix leaf-grafting onto neural draft spines + MoE route-replay hints,
// GPU-drafter bypass on suffix hit, 6 n-gram modes + EOS-boundary avoidance,
// & pluggable DraftProposer / tri-proposer union.

pub enum NgramMode {
	exact_longest
	suffix_tree
	rolling_hash
	sticky_follow
	periodic_tile
	hybrid_cascade
}

@[inline]
fn is_eos_token(tok u32, eos_tokens []u32) bool {
	for e in eos_tokens {
		if tok == e {
			return true
		}
	}
	return false
}

// trim_at_eos prevents drafting past an EOS token boundary.
// If avoid_leading_eos is true and the first drafted token is EOS, returns empty.
// Otherwise stops strictly before any EOS token (no token after EOS is ever drafted).
pub fn trim_at_eos(tokens []u32, eos_tokens []u32, avoid_leading_eos bool) []u32 {
	if tokens.len == 0 || eos_tokens.len == 0 {
		return tokens.clone()
	}
	for i, tok in tokens {
		if is_eos_token(tok, eos_tokens) {
			if i == 0 && avoid_leading_eos {
				return []u32{}
			}
			return tokens[..i].clone()
		}
	}
	return tokens.clone()
}

pub struct SpecLookupSplice {
pub:
	tokens             []u32
	spliced            bool
	spliced_from_pos   int
	edit_delta         int
	bypass_gpu_drafter bool
}

// splice_edit_lookup performs intra-step drafter-edit splicing against a corpus/lookup buffer.
// When the verified prefix diverges by a small edit (insertion/deletion/substitution within
// +/- edit_window of expected_pos), it re-anchors on the trailing anchor of `verified_prefix`
// and splices the surviving continuation without discarding the lookup hit.
pub fn splice_edit_lookup(corpus []u32, verified_prefix []u32, expected_pos int, anchor_len int, edit_window int, max_draft int, bypass_threshold int, eos_tokens []u32) SpecLookupSplice {
	return splice_edit_lookup_with_boundary_heal(corpus, verified_prefix, expected_pos, anchor_len,
		edit_window, max_draft, bypass_threshold, eos_tokens, BoundaryTokenizer{})
}

// splice_edit_lookup_with_boundary_heal matches splice_edit_lookup and invokes
// bounded trailing-whitespace/punctuation boundary healing when the primary
// exact anchor misses and a tokenizer hook is provided.
pub fn splice_edit_lookup_with_boundary_heal(corpus []u32, verified_prefix []u32, expected_pos int, anchor_len int, edit_window int, max_draft int, bypass_threshold int, eos_tokens []u32, tok BoundaryTokenizer) SpecLookupSplice {
	if corpus.len == 0 || verified_prefix.len == 0 || max_draft <= 0 {
		return SpecLookupSplice{}
	}
	alen := if anchor_len > 0 {
		if anchor_len < verified_prefix.len { anchor_len } else { verified_prefix.len }
	} else {
		if verified_prefix.len >= 4 { 4 } else { verified_prefix.len }
	}
	win := if edit_window > 0 { edit_window } else { 32 }
	mut best_pos := -1
	mut best_delta := 0

	if expected_pos >= alen && expected_pos < corpus.len
		&& matches_recent_tail(corpus, verified_prefix, expected_pos, alen) {
		best_pos = expected_pos
		best_delta = 0
	} else {
		for d := 1; d <= win; d++ {
			fwd := expected_pos + d
			if fwd >= alen && fwd < corpus.len
				&& matches_recent_tail(corpus, verified_prefix, fwd, alen) {
				best_pos = fwd
				best_delta = d
				break
			}
			bwd := expected_pos - d
			if bwd >= alen && bwd < corpus.len
				&& matches_recent_tail(corpus, verified_prefix, bwd, alen) {
				best_pos = bwd
				best_delta = -d
				break
			}
		}
	}
	thresh := if bypass_threshold > 0 { bypass_threshold } else { 4 }
	if best_pos < 0 {
		healed := heal_trailing_boundary_match(corpus, verified_prefix, 0, alen, max_draft, tok)
		if !healed.matched {
			return SpecLookupSplice{}
		}
		trimmed_h := trim_at_eos(healed.continuation, eos_tokens, true)
		if trimmed_h.len == 0 {
			return SpecLookupSplice{}
		}
		return SpecLookupSplice{
			tokens:             trimmed_h
			spliced:            true
			spliced_from_pos:   healed.match_pos
			edit_delta:         healed.match_pos - expected_pos
			bypass_gpu_drafter: trimmed_h.len >= thresh
		}
	}
	avail := corpus.len - best_pos
	take := if max_draft < avail { max_draft } else { avail }
	raw := corpus[best_pos..best_pos + take].clone()
	trimmed := trim_at_eos(raw, eos_tokens, true)
	if trimmed.len == 0 {
		return SpecLookupSplice{}
	}
	return SpecLookupSplice{
		tokens:             trimmed
		spliced:            best_delta != 0
		spliced_from_pos:   best_pos
		edit_delta:         best_delta
		bypass_gpu_drafter: trimmed.len >= thresh
	}
}

pub struct GraftedDraft {
pub:
	tokens          []u32
	neural_len      int
	grafted_len     int
	moe_route_hints []u16
	grafted         bool
}

// graft_pld_leaves grafts PLD suffix leaf tokens onto the tail of a neural draft spine
// using `sam` (and optional `corpus_route_hints` indexed by corpus position) so MoE layers
// can replay routed experts along the grafted suffix.
pub fn graft_pld_leaves(context []u32, neural_spine []u32, mut sam ReplaySAM, corpus_route_hints []u16, max_total_width int, eos_tokens []u32) GraftedDraft {
	if max_total_width <= 0 {
		return GraftedDraft{}
	}
	clean_spine := trim_at_eos(neural_spine, eos_tokens, false)
	spine_take := if clean_spine.len < max_total_width { clean_spine.len } else { max_total_width }
	mut out := clean_spine[..spine_take].clone()
	mut hints := []u16{len: spine_take, init: u16(0)}

	rem := max_total_width - out.len
	if rem <= 0 {
		return GraftedDraft{
			tokens:          out
			neural_len:      spine_take
			grafted_len:     0
			moe_route_hints: hints
			grafted:         false
		}
	}
	// Build combined tail = context + neural_spine to query PLD suffix continuation.
	tail_cap := if context.len > 16 { 16 } else { context.len }
	mut query := []u32{cap: tail_cap + out.len}
	if tail_cap > 0 {
		query << context[context.len - tail_cap..]
	}
	query << out

	anchor := if query.len >= 4 { 4 } else { query.len }
	if anchor == 0 || sam.tokens.len <= anchor {
		return GraftedDraft{
			tokens:          out
			neural_len:      spine_take
			grafted_len:     0
			moe_route_hints: hints
			grafted:         false
		}
	}
	// Search most recent matching position in sam.tokens for `query` tail (bounded window).
	mut hit_pos := -1
	scan_floor := if sam.tokens.len > 4096 && sam.tokens.len - 4096 > anchor {
		sam.tokens.len - 4096
	} else {
		anchor
	}
	for cand := sam.tokens.len - 1; cand >= scan_floor; cand-- {
		if matches_recent_tail(sam.tokens, query, cand, anchor) {
			hit_pos = cand
			break
		}
	}
	if hit_pos < 0 {
		return GraftedDraft{
			tokens:          out
			neural_len:      spine_take
			grafted_len:     0
			moe_route_hints: hints
			grafted:         false
		}
	}
	avail := sam.tokens.len - hit_pos
	take := if rem < avail { rem } else { avail }
	raw_leaf := sam.tokens[hit_pos..hit_pos + take].clone()
	clean_leaf := trim_at_eos(raw_leaf, eos_tokens, true)
	for i, tok in clean_leaf {
		out << tok
		src_idx := hit_pos + i
		if src_idx >= 0 && src_idx < corpus_route_hints.len {
			hints << corpus_route_hints[src_idx]
		} else {
			// Deterministic non-zero fallback route hint derived from token id.
			hints << u16((tok % 63) + 1)
		}
	}
	return GraftedDraft{
		tokens:          out
		neural_len:      spine_take
		grafted_len:     clean_leaf.len
		moe_route_hints: hints
		grafted:         clean_leaf.len > 0
	}
}

pub enum ProposerKind {
	neural
	suffix
	session
	poly_numeric
	tree_spine
	external
}

pub struct DraftCandidate {
pub:
	kind       ProposerKind
	tokens     []u32
	confidence f32 = 1.0
	matched    int
}

pub struct TriUnionConfig {
pub:
	max_width        int = 16
	bypass_threshold int = 4
	min_confidence   f32 = 0.25
	eos_tokens       []u32
}

pub struct TriUnionResult {
pub:
	tokens             []u32
	primary_source     DraftSource
	used_neural        bool
	used_suffix        bool
	used_session       bool
	bypass_gpu_drafter bool
}

// union_tri_proposers implements the pluggable tri-proposer union (neural + suffix + session):
//   1. Strong suffix hit (>= bypass_threshold) sets bypass_gpu_drafter = true and leads the draft,
//      with non-conflicting session extension if room remains.
//   2. Otherwise, complementary proposers UNION: neural spine + suffix/session tail extension
//      whenever overlap agrees, respecting EOS boundaries and max_width.
pub fn union_tri_proposers(neural DraftCandidate, suffix DraftCandidate, session DraftCandidate, cfg TriUnionConfig) TriUnionResult {
	max_w := if cfg.max_width > 0 { cfg.max_width } else { 16 }
	bypass_thr := if cfg.bypass_threshold > 0 { cfg.bypass_threshold } else { 4 }

	s_toks := if suffix.confidence >= cfg.min_confidence {
		trim_at_eos(suffix.tokens, cfg.eos_tokens, true)
	} else {
		[]u32{}
	}
	n_toks := if neural.confidence >= cfg.min_confidence {
		trim_at_eos(neural.tokens, cfg.eos_tokens, false)
	} else {
		[]u32{}
	}
	p_toks := if session.confidence >= cfg.min_confidence {
		trim_at_eos(session.tokens, cfg.eos_tokens, true)
	} else {
		[]u32{}
	}

	// 1. Suffix bypass path: strong suffix match bypasses neural GPU drafter.
	if s_toks.len >= bypass_thr {
		take := if s_toks.len < max_w { s_toks.len } else { max_w }
		mut out := s_toks[..take].clone()
		mut used_sess := false
		if out.len < max_w && p_toks.len > out.len {
			mut prefix_ok := true
			for i := 0; i < out.len; i++ {
				if p_toks[i] != out[i] {
					prefix_ok = false
					break
				}
			}
			if prefix_ok {
				ext := if p_toks.len < max_w { p_toks.len } else { max_w }
				out = p_toks[..ext].clone()
				used_sess = true
			}
		}
		return TriUnionResult{
			tokens:             out
			primary_source:     .replay
			used_neural:        false
			used_suffix:        true
			used_session:       used_sess
			bypass_gpu_drafter: true
		}
	}

	// 2. Neural spine + complementary suffix / session union.
	if n_toks.len > 0 {
		take := if n_toks.len < max_w { n_toks.len } else { max_w }
		mut out := n_toks[..take].clone()
		mut used_suf := false
		mut used_sess := false

		// Try extending neural spine with suffix if suffix agrees on shared prefix.
		if s_toks.len > out.len && out.len < max_w {
			mut ok := true
			for i := 0; i < out.len; i++ {
				if s_toks[i] != out[i] {
					ok = false
					break
				}
			}
			if ok {
				ext := if s_toks.len < max_w { s_toks.len } else { max_w }
				out = s_toks[..ext].clone()
				used_suf = true
			}
		}
		// Try extending further with session candidate if it agrees on shared prefix.
		if p_toks.len > out.len && out.len < max_w {
			mut ok := true
			for i := 0; i < out.len; i++ {
				if p_toks[i] != out[i] {
					ok = false
					break
				}
			}
			if ok {
				ext := if p_toks.len < max_w { p_toks.len } else { max_w }
				out = p_toks[..ext].clone()
				used_sess = true
			}
		}
		src := if used_suf { DraftSource.gs_mtp_ride } else { DraftSource.mtp }
		return TriUnionResult{
			tokens:             out
			primary_source:     src
			used_neural:        true
			used_suffix:        used_suf
			used_session:       used_sess
			bypass_gpu_drafter: false
		}
	}

	// 3. Suffix fallback (short match < bypass_thr)
	if s_toks.len > 0 {
		take := if s_toks.len < max_w { s_toks.len } else { max_w }
		return TriUnionResult{
			tokens:             s_toks[..take].clone()
			primary_source:     .ngram
			used_neural:        false
			used_suffix:        true
			used_session:       false
			bypass_gpu_drafter: false
		}
	}

	// 4. Session fallback
	if p_toks.len > 0 {
		take := if p_toks.len < max_w { p_toks.len } else { max_w }
		return TriUnionResult{
			tokens:             p_toks[..take].clone()
			primary_source:     .ngram
			used_neural:        false
			used_suffix:        false
			used_session:       true
			bypass_gpu_drafter: false
		}
	}

	return TriUnionResult{
		tokens:             []u32{}
		primary_source:     .none
		used_neural:        false
		used_suffix:        false
		used_session:       false
		bypass_gpu_drafter: false
	}
}

// splice_virtual_tail_suffix extends a neural draft spine (e.g. DFlash2 drafts) by querying
// consensus scaffold and suffix matches on the virtual tail `[context, neural_draft...]`,
// up to verify bucket 15 or 31.
pub fn splice_virtual_tail_suffix(context []u32, neural_draft []u32, sam &ReplaySAM, max_total int) []u32 {
	if neural_draft.len == 0 || sam.tokens.len < 8 {
		return neural_draft
	}
	cap_w := if max_total > 31 { 31 } else { max_total }
	if cap_w <= neural_draft.len {
		return neural_draft
	}
	ctx_take := if context.len > 32 { 32 } else { context.len }
	mut vtail := []u32{cap: ctx_take + cap_w}
	if ctx_take > 0 {
		vtail << context[context.len - ctx_take..]
	}
	vtail << neural_draft
	rem := cap_w - neural_draft.len
	ext := sam.match_consensus(vtail, rem)
	if ext.len < 4 {
		return neural_draft
	}
	mut out := []u32{cap: neural_draft.len + ext.len}
	out << neural_draft
	out << ext
	return out
}

pub const failed_pair_ring_cap = 64

// 64-entry per-request negative ring suppressing recently rejected (anchor_tok, first_cont_tok)
// suffix transitions so they are not repeatedly re-proposed in the same request.
pub struct FailedPairRing {
pub mut:
	anchors [64]u32
	conts   [64]u32
	valid   [64]bool
	head    int
	count   int
}

pub fn new_failed_pair_ring() FailedPairRing {
	return FailedPairRing{}
}

pub fn (mut r FailedPairRing) record_failed_pair(anchor_tok u32, first_cont_tok u32) {
	if r.is_failed_pair(anchor_tok, first_cont_tok) {
		return
	}
	idx := r.head & (failed_pair_ring_cap - 1)
	r.anchors[idx] = anchor_tok
	r.conts[idx] = first_cont_tok
	r.valid[idx] = true
	r.head = (idx + 1) & (failed_pair_ring_cap - 1)
	if r.count < failed_pair_ring_cap {
		r.count++
	}
}

pub fn (r &FailedPairRing) is_failed_pair(anchor_tok u32, first_cont_tok u32) bool {
	for i in 0 .. failed_pair_ring_cap {
		if r.valid[i] && r.anchors[i] == anchor_tok && r.conts[i] == first_cont_tok {
			return true
		}
	}
	return false
}

pub fn (mut r FailedPairRing) clear() {
	for i in 0 .. failed_pair_ring_cap {
		r.anchors[i] = 0
		r.conts[i] = 0
		r.valid[i] = false
	}
	r.head = 0
	r.count = 0
}
