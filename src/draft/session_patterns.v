module draft

// D6-08: Cross-turn per-session pattern store (SessionPatternStore with TTL),
// polynomial numeric progression drafter (degree 0..3), & Jacobi free-prediction
// probe (JacobiProbe / DraftWidthController).

pub struct SessionPatternEntry {
pub:
	session_id string
pub mut:
	drafter       SuffixTreeDrafter
	last_touch_ms i64
	turns         u64
}

pub struct SessionPatternStore {
pub:
	ttl_ms       i64 = 300_000 // 5 minutes default TTL
	max_sessions int = 64
	tree_depth   int = 12
	tree_nodes   int = 8192
pub mut:
	sessions     map[string]SessionPatternEntry
	evictions    u64
	ttl_expiries u64
}

pub fn new_session_pattern_store(ttl_ms i64, max_sessions int, tree_depth int, tree_nodes int) SessionPatternStore {
	return SessionPatternStore{
		ttl_ms:       if ttl_ms > 0 { ttl_ms } else { i64(300_000) }
		max_sessions: if max_sessions > 0 { max_sessions } else { 64 }
		tree_depth:   if tree_depth > 0 { tree_depth } else { 12 }
		tree_nodes:   if tree_nodes > 0 { tree_nodes } else { 8192 }
		sessions:     map[string]SessionPatternEntry{}
	}
}

// evict_expired removes all sessions where `now_ms - last_touch_ms > ttl_ms`.
pub fn (mut s SessionPatternStore) evict_expired(now_ms i64) int {
	mut dead := []string{}
	for sid, entry in s.sessions {
		if now_ms - entry.last_touch_ms > s.ttl_ms {
			dead << sid
		}
	}
	for sid in dead {
		s.sessions.delete(sid)
		s.ttl_expiries++
	}
	return dead.len
}

fn (mut s SessionPatternStore) evict_lru_one() bool {
	if s.sessions.len == 0 {
		return false
	}
	mut oldest_sid := ''
	mut oldest_ts := i64(0)
	mut first := true
	for sid, entry in s.sessions {
		if first || entry.last_touch_ms < oldest_ts {
			oldest_sid = sid
			oldest_ts = entry.last_touch_ms
			first = false
		}
	}
	if oldest_sid.len == 0 {
		return false
	}
	s.sessions.delete(oldest_sid)
	s.evictions++
	return true
}

// ingest_turn ingests a turn's tokens into `session_id`'s isolated SuffixTreeDrafter.
pub fn (mut s SessionPatternStore) ingest_turn(session_id string, tokens []u32, now_ms i64) bool {
	if session_id.len == 0 || tokens.len == 0 {
		return false
	}
	s.evict_expired(now_ms)
	if session_id !in s.sessions {
		for s.sessions.len >= s.max_sessions {
			if !s.evict_lru_one() {
				break
			}
		}
		s.sessions[session_id] = SessionPatternEntry{
			session_id:    session_id
			drafter:       new_suffix_tree_drafter(s.tree_depth, s.tree_nodes)
			last_touch_ms: now_ms
			turns:         0
		}
	}
	mut entry := s.sessions[session_id]
	entry.drafter.ingest(tokens)
	entry.last_touch_ms = now_ms
	entry.turns++
	s.sessions[session_id] = entry
	return true
}

// query drafts continuation tokens strictly from `session_id`'s store, respecting TTL.
pub fn (mut s SessionPatternStore) query(session_id string, context []u32, max_len int, min_conf f32, now_ms i64, eos_tokens []u32) []u32 {
	if session_id.len == 0 || context.len == 0 || max_len <= 0 {
		return []u32{}
	}
	if session_id !in s.sessions {
		return []u32{}
	}
	mut entry := s.sessions[session_id]
	if now_ms - entry.last_touch_ms > s.ttl_ms {
		s.sessions.delete(session_id)
		s.ttl_expiries++
		return []u32{}
	}
	out := entry.drafter.draft_with_eos(context, max_len, min_conf, eos_tokens, true)
	entry.last_touch_ms = now_ms
	s.sessions[session_id] = entry
	return out
}

// --- Polynomial numeric progression drafter (degree 0..3) ---

pub struct PolyProgressionResult {
pub:
	detected    bool
	degree      int // 0..3
	predictions []i64
}

fn finite_diffs(vals []i64) []i64 {
	if vals.len < 2 {
		return []i64{}
	}
	mut out := []i64{cap: vals.len - 1}
	for i := 0; i < vals.len - 1; i++ {
		out << vals[i + 1] - vals[i]
	}
	return out
}

fn all_equal(vals []i64) bool {
	if vals.len == 0 {
		return false
	}
	v0 := vals[0]
	for v in vals {
		if v != v0 {
			return false
		}
	}
	return true
}

// predict_poly_progression detects the minimum exact polynomial degree in 0..3
// using Newton forward finite differences and extrapolates `k` next integer values.
// Requires at least (degree + 2) consecutive samples to confirm degree `d` uniquely:
//   deg 0 (constant):  >= 2 samples (all equal)
//   deg 1 (linear):    >= 3 samples (d1 constant, non-zero)
//   deg 2 (quadratic): >= 4 samples (d2 constant, non-zero)
//   deg 3 (cubic):     >= 5 samples (d3 constant, non-zero)
pub fn predict_poly_progression(values []i64, k int) PolyProgressionResult {
	if values.len < 2 || k <= 0 {
		return PolyProgressionResult{}
	}
	// Use up to trailing 8 samples for exact polynomial fit.
	win := if values.len > 8 { values[values.len - 8..] } else { values }

	// Check degree 0 (constant).
	if all_equal(win) {
		return PolyProgressionResult{
			detected:    true
			degree:      0
			predictions: []i64{len: k, init: win[win.len - 1]}
		}
	}

	// Build difference table up to order 3.
	d1 := finite_diffs(win)
	if win.len >= 3 && all_equal(d1) {
		step := d1[0]
		mut preds := []i64{cap: k}
		mut cur := win[win.len - 1]
		for _ in 0 .. k {
			cur += step
			preds << cur
		}
		return PolyProgressionResult{
			detected:    true
			degree:      1
			predictions: preds
		}
	}

	d2 := finite_diffs(d1)
	if win.len >= 4 && all_equal(d2) {
		c2 := d2[0]
		mut cur_d1 := d1[d1.len - 1]
		mut cur := win[win.len - 1]
		mut preds := []i64{cap: k}
		for _ in 0 .. k {
			cur_d1 += c2
			cur += cur_d1
			preds << cur
		}
		return PolyProgressionResult{
			detected:    true
			degree:      2
			predictions: preds
		}
	}

	d3 := finite_diffs(d2)
	if win.len >= 5 && all_equal(d3) {
		c3 := d3[0]
		mut cur_d2 := d2[d2.len - 1]
		mut cur_d1 := d1[d1.len - 1]
		mut cur := win[win.len - 1]
		mut preds := []i64{cap: k}
		for _ in 0 .. k {
			cur_d2 += c3
			cur_d1 += cur_d2
			cur += cur_d1
			preds << cur
		}
		return PolyProgressionResult{
			detected:    true
			degree:      3
			predictions: preds
		}
	}

	return PolyProgressionResult{}
}

// draft_numeric_tokens detects a polynomial numeric progression (with optional constant
// delimiter stride 1..4, e.g. `1, 2, 3, 4,` or `1 2 3 4`) in the trailing token stream
// and maps extrapolated integers back to token IDs via `int_to_tok`.
pub fn draft_numeric_tokens(tokens []u32, tok_to_int map[u32]i64, int_to_tok map[i64]u32, max_tokens int) []u32 {
	if tokens.len < 2 || max_tokens <= 0 {
		return []u32{}
	}
	for stride := 1; stride <= 4; stride++ {
		// Check if trailing tokens end with a delimiter pattern of length (stride - 1)
		// or directly with a numeric token.
		mut num_positions := []int{}
		mut vals := []i64{}
		// Find last numeric token within last `stride` tokens.
		mut last_num_idx := -1
		for back := 0; back < stride && tokens.len - 1 - back >= 0; back++ {
			idx := tokens.len - 1 - back
			if tokens[idx] in tok_to_int {
				last_num_idx = idx
				break
			}
		}
		if last_num_idx < 0 {
			continue
		}
		// Walk backward by `stride` collecting numeric tokens and verifying consistent delimiters.
		mut idx := last_num_idx
		for idx >= 0 && vals.len < 8 {
			if v := tok_to_int[tokens[idx]] {
				num_positions << idx
				vals << v
				idx -= stride
			} else {
				break
			}
		}
		if vals.len < 2 {
			continue
		}
		// Reverse to chronological order.
		mut chrono := []i64{len: vals.len}
		for i := 0; i < vals.len; i++ {
			chrono[i] = vals[vals.len - 1 - i]
		}
		// Verify delimiter tokens between consecutive numbers match if stride > 1.
		mut delim := []u32{}
		if stride > 1 {
			first_num := num_positions[num_positions.len - 1]
			if first_num + stride <= tokens.len {
				delim = tokens[first_num + 1..first_num + stride].clone()
				mut delim_ok := true
				for p_i := 0; p_i < num_positions.len - 1; p_i++ {
					p := num_positions[p_i] - stride
					for d_i := 0; d_i < delim.len; d_i++ {
						if p + 1 + d_i >= tokens.len || tokens[p + 1 + d_i] != delim[d_i] {
							delim_ok = false
							break
						}
					}
					if !delim_ok {
						break
					}
				}
				if !delim_ok {
					continue
				}
			} else {
				continue
			}
		}
		poly := predict_poly_progression(chrono, max_tokens)
		if !poly.detected {
			continue
		}
		// Emit remaining delimiter suffix if tokens ended on a number, then alternating number + delimiter.
		mut out := []u32{cap: max_tokens}
		trailing_after_last := (tokens.len - 1) - last_num_idx
		if stride > 1 && trailing_after_last < delim.len {
			for d_i := trailing_after_last; d_i < delim.len && out.len < max_tokens; d_i++ {
				out << delim[d_i]
			}
		}
		for pred in poly.predictions {
			if out.len >= max_tokens {
				break
			}
			tok := int_to_tok[pred] or { break }
			out << tok
			for d_tok in delim {
				if out.len >= max_tokens {
					break
				}
				out << d_tok
			}
		}
		if out.len > 0 {
			return out
		}
	}
	return []u32{}
}

// --- Jacobi free-prediction probe (JacobiProbe / DraftWidthController) ---

pub struct JacobiProbeObservation {
pub:
	fixed_prefix_len  int
	width             int
	convergence_ratio f64
	free_gain_tokens  int
}

pub struct JacobiProbe {
pub mut:
	prev_draft      []u32
	conv_ema        f64 = 0.5
	alpha           f64 = 0.25
	probes          u64
	total_fixed_tok u64
}

pub fn new_jacobi_probe(alpha f64) JacobiProbe {
	return JacobiProbe{
		alpha: if alpha > 0.0 && alpha <= 1.0 { alpha } else { 0.25 }
	}
}

// observe_iteration compares `curr_draft` against the previous Jacobi iteration's draft
// to measure the exact fixed-point prefix length (free-prediction convergence).
pub fn (mut jp JacobiProbe) observe_iteration(curr_draft []u32) JacobiProbeObservation {
	w := curr_draft.len
	if w == 0 {
		jp.prev_draft = []u32{}
		return JacobiProbeObservation{}
	}
	mut fixed := 0
	lim := if jp.prev_draft.len < w { jp.prev_draft.len } else { w }
	for fixed < lim && jp.prev_draft[fixed] == curr_draft[fixed] {
		fixed++
	}
	ratio := f64(fixed) / f64(w)
	jp.conv_ema = (1.0 - jp.alpha) * jp.conv_ema + jp.alpha * ratio
	jp.probes++
	jp.total_fixed_tok += u64(fixed)
	jp.prev_draft = curr_draft.clone()
	return JacobiProbeObservation{
		fixed_prefix_len:  fixed
		width:             w
		convergence_ratio: ratio
		free_gain_tokens:  if fixed > 1 { fixed - 1 } else { 0 }
	}
}

pub struct DraftWidthController {
pub:
	min_width  int = 2
	max_width  int = 16
	grow_thr   f64 = 0.70
	shrink_thr f64 = 0.30
pub mut:
	current_width int = 4
	probe         JacobiProbe
	grow_streak   int
	shrink_streak int
}

pub fn new_draft_width_controller(min_width int, max_width int, init_width int) DraftWidthController {
	lo := if min_width > 0 { min_width } else { 2 }
	hi := if max_width >= lo { max_width } else { lo }
	iw := if init_width < lo { lo } else if init_width > hi { hi } else { init_width }
	return DraftWidthController{
		min_width:     lo
		max_width:     hi
		current_width: iw
		probe:         new_jacobi_probe(0.25)
	}
}

// step_jacobi feeds a Jacobi draft iteration and adjusts `current_width` within
// [min_width, max_width] with 2-step hysteresis.
pub fn (mut dw DraftWidthController) step_jacobi(curr_draft []u32) (int, JacobiProbeObservation) {
	obs := dw.probe.observe_iteration(curr_draft)
	if dw.probe.conv_ema >= dw.grow_thr {
		dw.grow_streak++
		dw.shrink_streak = 0
		if dw.grow_streak >= 2 && dw.current_width < dw.max_width {
			dw.current_width += 2
			if dw.current_width > dw.max_width {
				dw.current_width = dw.max_width
			}
			dw.grow_streak = 0
		}
	} else if dw.probe.conv_ema <= dw.shrink_thr {
		dw.shrink_streak++
		dw.grow_streak = 0
		if dw.shrink_streak >= 2 && dw.current_width > dw.min_width {
			dw.current_width -= 2
			if dw.current_width < dw.min_width {
				dw.current_width = dw.min_width
			}
			dw.shrink_streak = 0
		}
	} else {
		dw.grow_streak = 0
		dw.shrink_streak = 0
	}
	return dw.current_width, obs
}
