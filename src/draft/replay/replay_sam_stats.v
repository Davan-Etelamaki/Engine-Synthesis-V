// Scope: Reverse-topological endpos/branch-count propagation (S-1), bounded
// anchor-bucket indexing (S-2), and dual-generation sliding-window swap helpers
// for ReplaySAM.
module replay

const sam_hh_cap = 16
const sam_anchor_bucket_cap = 16
const sam_anchor_max_k = 6

@[inline]
fn hash_anchor_key(tokens []u32, end_excl int, alen int) u64 {
	mut h := u64(0xcbf29ce484222325) ^ (u64(alen) * 0x9e3779b97f4a7c15)
	base := end_excl - alen
	for i := 0; i < alen; i++ {
		h ^= u64(tokens[base + i])
		h *= 0x100000001b3
	}
	return h
}

@[inline]
fn (mut sam ReplaySAM) record_anchor_positions(pos int) {
	max_k := if pos < sam_anchor_max_k { pos } else { sam_anchor_max_k }
	for alen := 1; alen <= max_k; alen++ {
		key := hash_anchor_key(sam.tokens, pos, alen)
		mut b := sam.anchor_idx[key]
		b << pos
		if b.len > sam_anchor_bucket_cap {
			b = b[b.len - sam_anchor_bucket_cap..].clone()
		}
		sam.anchor_idx[key] = b
	}
}

fn (mut sam ReplaySAM) alloc_warm_sam() {
	if sam.warm_sam != unsafe { nil } {
		return
	}
	mut ws := &ReplaySAM{
		max_window: sam.max_window
		states:     []SamState{cap: 1024}
		last:       0
		tokens:     []u32{cap: 1024}
		anchor_idx: map[u64][]int{}
		follow_pos: -1
		follow_base_pos: -1
		warm_sam:   unsafe { nil }
	}
	ws.states << SamState{
		len:      0
		link:     -1
		last_pos: -1
		prev_pos: -1
		raw_pos:  -1
		p1:       -1
		next:     map[u32]int{}
	}
	sam.warm_sam = ws
}

fn (mut sam ReplaySAM) swap_in_warm_sam() {
	if sam.warm_sam == unsafe { nil } {
		return
	}
	shift := sam.tokens.len - sam.warm_sam.tokens.len
	sam.states = sam.warm_sam.states
	sam.last = sam.warm_sam.last
	sam.tokens = sam.warm_sam.tokens
	sam.ingested = sam.warm_sam.ingested
	sam.anchor_idx = sam.warm_sam.anchor_idx
	sam.warm_sam = unsafe { nil }
	sam.stats_dirty = true
	if sam.follow_pos >= shift {
		sam.follow_pos -= shift
	} else {
		sam.follow_pos = -1
		sam.follow_streak = 0
	}
	if sam.follow_base_pos >= shift {
		sam.follow_base_pos -= shift
	} else {
		sam.follow_base_pos = -1
	}
}

// propagate_endpos_and_counts performs reverse-topological bucket-sorted
// propagation across suffix links in O(|Q| + t), computing exact
// p1(u) = max(endpos_{<t-1}(u)), total count n_tot(u), modal uniqueness
// u_mode(u), and latest-candidate confidence u_latest(u).
fn (mut sam ReplaySAM) propagate_endpos_and_counts() {
	n := sam.tokens.len
	ns := sam.states.len
	if ns <= 1 || n <= 0 {
		sam.stats_dirty = false
		return
	}
	mut max_len := 0
	for i := 1; i < ns; i++ {
		if sam.states[i].len > max_len {
			max_len = sam.states[i].len
		}
	}
	mut bucket_cnt := []int{len: max_len + 1}
	for i := 1; i < ns; i++ {
		bucket_cnt[sam.states[i].len]++
	}
	mut bucket_off := []int{len: max_len + 1}
	mut run := 0
	for l := 0; l <= max_len; l++ {
		bucket_off[l] = run
		run += bucket_cnt[l]
	}
	mut cursor := bucket_off.clone()
	mut order := []int{len: ns - 1}
	for i := 1; i < ns; i++ {
		l := sam.states[i].len
		order[cursor[l]] = i
		cursor[l]++
	}

	mut ep_excl := []int{len: ns, init: -1}
	mut n_tot := []u32{len: ns}
	mut exact := []bool{len: ns, init: true}
	mut hh := []map[u32]u32{len: ns}

	for v := 1; v < ns; v++ {
		rp := sam.states[v].raw_pos
		if rp >= 0 && rp < n - 1 {
			ep_excl[v] = rp
			nxt := sam.tokens[rp + 1]
			mut m := map[u32]u32{}
			m[nxt] = 1
			hh[v] = m
			n_tot[v] = 1
		}
	}

	// Reverse topological order: decreasing state length.
	for oi := order.len - 1; oi >= 0; oi-- {
		v := order[oi]
		p1 := ep_excl[v]
		tot := n_tot[v]
		mut max_c := u32(0)
		mut latest_c := u32(0)
		if tot > 0 {
			for _, c in hh[v] {
				if c > max_c {
					max_c = c
				}
			}
			if p1 >= 0 && p1 + 1 < n {
				latest_c = hh[v][sam.tokens[p1 + 1]] or { u32(0) }
			}
		}
		sam.states[v].p1 = p1
		sam.states[v].n_tot = tot
		sam.states[v].exact_counts = exact[v]
		if tot > 0 {
			sam.states[v].u_mode = f32(max_c) / f32(tot)
			sam.states[v].u_latest = f32(latest_c) / f32(tot)
		} else {
			sam.states[v].u_mode = 0.0
			sam.states[v].u_latest = 0.0
		}

		u := sam.states[v].link
		if u > 0 {
			if p1 > ep_excl[u] {
				ep_excl[u] = p1
			}
			if tot > 0 {
				n_tot[u] += tot
				if !exact[v] {
					exact[u] = false
				}
				if hh[u].len == 0 && hh[v].len > 0 {
					hh[u] = hh[v].clone()
				} else {
					for tok, cnt in hh[v] {
						if prev := hh[u][tok] {
							hh[u][tok] = prev + cnt
						} else if hh[u].len < sam_hh_cap {
							hh[u][tok] = cnt
						} else {
							exact[u] = false
						}
					}
				}
			}
		}
	}
	sam.stats_dirty = false
}

pub fn (s &ReplaySAM) lookup_anchor_candidates(recent []u32, alen int, min_cand int, max_hits int) []int {
	if alen <= 0 || recent.len < alen || max_hits <= 0 {
		return []int{}
	}
	key := hash_anchor_key(recent, recent.len, alen)
	bucket := s.anchor_idx[key] or { return []int{} }
	mut hits := []int{cap: max_hits}
	for i := bucket.len - 1; i >= 0; i-- {
		cand := bucket[i]
		if cand < min_cand || cand >= s.tokens.len {
			continue
		}
		if matches_recent_tail(s.tokens, recent, cand, alen) {
			hits << cand
			if hits.len >= max_hits {
				break
			}
		}
	}
	return hits
}
