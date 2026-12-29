// Scope: Reverse-topological endpos/branch-count propagation (S-1), bounded
// anchor-bucket indexing (S-2), and dual-generation sliding-window swap helpers
// for ReplaySAM.
module replay

const sam_hh_cap = 16
const sam_anchor_bucket_cap = 16
const sam_anchor_max_k = 6
pub const sam_anchor_max_keys = 131072

pub struct SamAnchorBucket {
pub mut:
	pos  [16]int
	head u8
	len  u8
}

struct SamHhBucket {
mut:
	tok [16]u32
	cnt [16]u32
	len u8
}

@[inline]
fn sam_hh_merge_one(mut b SamHhBucket, tok u32, cnt u32) bool {
	n := int(b.len)
	for i := 0; i < n; i++ {
		if b.tok[i] == tok {
			b.cnt[i] += cnt
			return true
		}
	}
	if n < sam_hh_cap {
		b.tok[n] = tok
		b.cnt[n] = cnt
		b.len = u8(n + 1)
		return true
	}
	return false
}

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
		if key !in sam.anchor_idx && sam.anchor_idx.len >= sam_anchor_max_keys {
			continue
		}
		mut b := sam.anchor_idx[key]
		b.pos[int(b.head)] = pos
		b.head = u8((int(b.head) + 1) % sam_anchor_bucket_cap)
		if int(b.len) < sam_anchor_bucket_cap {
			b.len++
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
		anchor_idx: map[u64]SamAnchorBucket{}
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
	sam.dirty_steps = 0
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
		sam.dirty_steps = 0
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
	mut hh_idx := []int{len: ns, init: -1}
	mut hh_tok := []u32{len: ns}
	mut hh_cnt := []u32{len: ns}
	mut hh_pool := []SamHhBucket{cap: if ns / 4 > 16 { ns / 4 } else { 16 }}

	for v := 1; v < ns; v++ {
		rp := sam.states[v].raw_pos
		if rp >= 0 && rp < n - 1 {
			ep_excl[v] = rp
			nxt := sam.tokens[rp + 1]
			hh_idx[v] = -2
			hh_tok[v] = nxt
			hh_cnt[v] = 1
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
			latest_tok_valid := p1 >= 0 && p1 + 1 < n
			latest_tok := if latest_tok_valid { sam.tokens[p1 + 1] } else { u32(0) }
			idx_v := hh_idx[v]
			if idx_v == -2 {
				max_c = hh_cnt[v]
				if latest_tok_valid && hh_tok[v] == latest_tok {
					latest_c = hh_cnt[v]
				}
			} else if idx_v >= 0 {
				b_v := hh_pool[idx_v]
				bn := int(b_v.len)
				for k := 0; k < bn; k++ {
					c := b_v.cnt[k]
					if c > max_c {
						max_c = c
					}
					if latest_tok_valid && b_v.tok[k] == latest_tok {
						latest_c = c
					}
				}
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
				if hh_idx[u] == -1 {
					hh_idx[u] = hh_idx[v]
					hh_tok[u] = hh_tok[v]
					hh_cnt[u] = hh_cnt[v]
					hh_idx[v] = -1
				} else if hh_idx[u] == -2 && hh_idx[v] == -2 && hh_tok[u] == hh_tok[v] {
					hh_cnt[u] += hh_cnt[v]
					hh_idx[v] = -1
				} else if hh_idx[v] != -1 {
					if hh_idx[u] == -2 {
						mut b_new := SamHhBucket{
							len: 1
						}
						b_new.tok[0] = hh_tok[u]
						b_new.cnt[0] = hh_cnt[u]
						hh_idx[u] = hh_pool.len
						hh_pool << b_new
					}
					idx_u := hh_idx[u]
					idx_v := hh_idx[v]
					if idx_u >= 0 {
						if idx_v == -2 {
							if !sam_hh_merge_one(mut hh_pool[idx_u], hh_tok[v], hh_cnt[v]) {
								exact[u] = false
							}
						} else if idx_v >= 0 {
							b_v := hh_pool[idx_v]
							bn := int(b_v.len)
							for k := 0; k < bn; k++ {
								if !sam_hh_merge_one(mut hh_pool[idx_u], b_v.tok[k], b_v.cnt[k]) {
									exact[u] = false
								}
							}
						}
					}
					hh_idx[v] = -1
				}
			}
		}
	}
	sam.stats_dirty = false
	sam.dirty_steps = 0
}

pub fn (s &ReplaySAM) lookup_anchor_candidates(recent []u32, alen int, min_cand int, max_hits int) []int {
	if alen <= 0 || recent.len < alen || max_hits <= 0 {
		return []int{}
	}
	key := hash_anchor_key(recent, recent.len, alen)
	bucket := s.anchor_idx[key] or { return []int{} }
	mut hits := []int{cap: max_hits}
	for i := 0; i < int(bucket.len); i++ {
		idx := (int(bucket.head) - 1 - i + sam_anchor_bucket_cap) % sam_anchor_bucket_cap
		cand := bucket.pos[idx]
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
