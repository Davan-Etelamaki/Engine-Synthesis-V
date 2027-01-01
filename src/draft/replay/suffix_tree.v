module replay

pub const suffix_tree_max_depth = 16
pub const suffix_tree_max_nodes = 65536
pub const suffix_dh_table_size = 16384
pub const suffix_dh_table_mask = suffix_dh_table_size - 1
pub const suffix_dh_bucket_ways = 16
pub const suffix_dh_max_match = 128
pub const suffix_dh_max_tokens = 32768
pub const suffix_dh_trim_keep = suffix_dh_max_tokens / 2
const suffix_dh_sentinel = u32(0xffffffff)

pub struct DualHashSuffixIndex {
pub mut:
	tokens    []u32
	buckets_3 []int
	counts_3  []u8
	dirty_3   []int
	buckets_8 []int
	counts_8  []u8
	dirty_8   []int
}

@[inline]
fn dh_hash_gram(tokens []u32, start int, n int) int {
	mut h := u64(0x9e3779b97f4a7c15)
	for i := 0; i < n; i++ {
		h = (h ^ u64(tokens[start + i])) * u64(0xbf58476d1ce4e5b9)
		h ^= h >> 31
	}
	return int(h & u64(suffix_dh_table_mask))
}

fn (mut idx DualHashSuffixIndex) ensure_init() {
	if idx.counts_3.len == 0 {
		idx.buckets_3 = []int{len: suffix_dh_table_size * suffix_dh_bucket_ways}
		idx.counts_3 = []u8{len: suffix_dh_table_size}
		idx.dirty_3 = []int{cap: 256}
		idx.buckets_8 = []int{len: suffix_dh_table_size * suffix_dh_bucket_ways}
		idx.counts_8 = []u8{len: suffix_dh_table_size}
		idx.dirty_8 = []int{cap: 256}
	}
}

fn (mut idx DualHashSuffixIndex) reset() {
	for b in idx.dirty_3 {
		idx.counts_3[b] = 0
	}
	idx.dirty_3.clear()
	for b in idx.dirty_8 {
		idx.counts_8[b] = 0
	}
	idx.dirty_8.clear()
	idx.tokens.clear()
}

fn (mut idx DualHashSuffixIndex) index_range(base int, count int) {
	for i := 0; i < count; i++ {
		p := base + i
		if i >= 2 {
			b3 := dh_hash_gram(idx.tokens, p - 2, 3)
			c3 := idx.counts_3[b3]
			if c3 == 0 {
				idx.dirty_3 << b3
			}
			slot3 := int(c3 & 15)
			idx.buckets_3[b3 * suffix_dh_bucket_ways + slot3] = p
			idx.counts_3[b3] = if c3 < 16 { c3 + 1 } else { u8(16 + ((int(c3) + 1) & 15)) }
		}
		if i >= 7 {
			b8 := dh_hash_gram(idx.tokens, p - 7, 8)
			c8 := idx.counts_8[b8]
			if c8 == 0 {
				idx.dirty_8 << b8
			}
			slot8 := int(c8 & 15)
			idx.buckets_8[b8 * suffix_dh_bucket_ways + slot8] = p
			idx.counts_8[b8] = if c8 < 16 { c8 + 1 } else { u8(16 + ((int(c8) + 1) & 15)) }
		}
	}
}

fn (mut idx DualHashSuffixIndex) ingest(tokens []u32) {
	if tokens.len == 0 {
		return
	}
	idx.ensure_init()
	need_sep := if idx.tokens.len > 0 { 1 } else { 0 }
	if idx.tokens.len + need_sep + tokens.len > suffix_dh_max_tokens {
		if tokens.len >= suffix_dh_max_tokens {
			tail := tokens[tokens.len - suffix_dh_max_tokens..]
			idx.reset()
			idx.tokens << tail
			idx.index_range(0, tail.len)
			return
		}
		max_keep := suffix_dh_max_tokens - tokens.len - 1
		keep_cap := if max_keep < suffix_dh_trim_keep { max_keep } else { suffix_dh_trim_keep }
		mut prev := []u32{}
		if keep_cap > 0 && idx.tokens.len > 0 {
			start := if idx.tokens.len > keep_cap { idx.tokens.len - keep_cap } else { 0 }
			prev = idx.tokens[start..].clone()
		}
		idx.reset()
		mut p_start := 0
		for p_start < prev.len && prev[p_start] == suffix_dh_sentinel {
			p_start++
		}
		mut p_end := prev.len
		for p_end > p_start && prev[p_end - 1] == suffix_dh_sentinel {
			p_end--
		}
		if p_end > p_start {
			kept := unsafe { prev[p_start..p_end] }
			idx.tokens << kept
			mut run_start := 0
			for i := 0; i <= kept.len; i++ {
				if i == kept.len || kept[i] == suffix_dh_sentinel {
					if i > run_start {
						idx.index_range(run_start, i - run_start)
					}
					run_start = i + 1
				}
			}
		}
	}
	if idx.tokens.len > 0 {
		idx.tokens << suffix_dh_sentinel
	}
	base := idx.tokens.len
	idx.tokens << tokens
	idx.index_range(base, tokens.len)
}

fn (idx &DualHashSuffixIndex) probe_bucket(context []u32, gram_len int, max_len int, min_conf f32) []u32 {
	if idx.tokens.len <= gram_len || context.len < gram_len || max_len <= 0 {
		return []u32{}
	}
	if gram_len == 8 && idx.counts_8.len == 0 {
		return []u32{}
	}
	if gram_len == 3 && idx.counts_3.len == 0 {
		return []u32{}
	}
	b := dh_hash_gram(context, context.len - gram_len, gram_len)
	raw_cnt := if gram_len == 8 { idx.counts_8[b] } else { idx.counts_3[b] }
	if raw_cnt == 0 {
		return []u32{}
	}
	ways := if raw_cnt < 16 { int(raw_cnt) } else { suffix_dh_bucket_ways }
	base_off := b * suffix_dh_bucket_ways
	mut best_len := 0
	mut best_pos := -1
	mut cand_pos := []int{cap: ways}
	mut cand_len := []int{cap: ways}
	for w := 0; w < ways; w++ {
		end_pos := if gram_len == 8 {
			idx.buckets_8[base_off + w]
		} else {
			idx.buckets_3[base_off + w]
		}
		if end_pos + 1 >= idx.tokens.len || idx.tokens[end_pos + 1] == suffix_dh_sentinel {
			continue
		}
		mut mlen := 0
		max_back := if context.len < suffix_dh_max_match { context.len } else { suffix_dh_max_match }
		for mlen < max_back && end_pos - mlen >= 0 {
			htok := idx.tokens[end_pos - mlen]
			if htok == suffix_dh_sentinel || htok != context[context.len - 1 - mlen] {
				break
			}
			mlen++
		}
		if mlen < gram_len {
			continue
		}
		cand_pos << end_pos
		cand_len << mlen
		if mlen > best_len || (mlen == best_len && (best_pos < 0 || end_pos < best_pos)) {
			best_len = mlen
			best_pos = end_pos
		}
	}
	if best_pos < 0 || best_len < gram_len {
		return []u32{}
	}
	mut total_best := 0
	mut win_tok := u32(0)
	mut win_cnt := 0
	mut win_pos := -1
	for i := 0; i < cand_pos.len; i++ {
		if cand_len[i] != best_len {
			continue
		}
		total_best++
		ntok := idx.tokens[cand_pos[i] + 1]
		mut cnt := 0
		for j := 0; j < cand_pos.len; j++ {
			if cand_len[j] == best_len && idx.tokens[cand_pos[j] + 1] == ntok {
				cnt++
			}
		}
		if cnt > win_cnt || (cnt == win_cnt && (win_pos < 0 || cand_pos[i] < win_pos)) {
			win_cnt = cnt
			win_tok = ntok
			win_pos = cand_pos[i]
		}
	}
	if total_best == 0 || win_pos < 0 {
		return []u32{}
	}
	if f32(win_cnt) / f32(total_best) < min_conf {
		return []u32{}
	}
	mut out := []u32{cap: max_len}
	out << win_tok
	for k := 2; k <= max_len && win_pos + k < idx.tokens.len; k++ {
		nt := idx.tokens[win_pos + k]
		if nt == suffix_dh_sentinel {
			break
		}
		out << nt
	}
	return out
}

const suffix_edge_hash_threshold = 16

pub struct SuffixTreeNode {
pub mut:
	count        u32
	first_edge   int = -1
	edge_count   int
	edge_map_idx int = -1
}

pub struct SuffixTreeDrafter {
pub:
	max_depth int = suffix_tree_max_depth
	max_nodes int = suffix_tree_max_nodes
pub mut:
	nodes          []SuffixTreeNode
	edge_tok       []u32
	edge_dst       []int
	edge_next      []int
	edge_maps      []map[u32]int
	total_ingested u64
	fast_idx       DualHashSuffixIndex
}

pub fn new_suffix_tree_drafter(max_depth int, max_nodes int) SuffixTreeDrafter {
	d := if max_depth > 0 { max_depth } else { suffix_tree_max_depth }
	n := if max_nodes > 0 { max_nodes } else { suffix_tree_max_nodes }
	mut nodes := []SuffixTreeNode{cap: 1024}
	nodes << SuffixTreeNode{
		count:      0
		first_edge: -1
	}
	return SuffixTreeDrafter{
		max_depth: d
		max_nodes: n
		nodes:     nodes
		edge_tok:  []u32{cap: 1024}
		edge_dst:  []int{cap: 1024}
		edge_next: []int{cap: 1024}
	}
}

pub fn (mut st SuffixTreeDrafter) reset() {
	st.nodes.clear()
	st.edge_tok.clear()
	st.edge_dst.clear()
	st.edge_next.clear()
	st.edge_maps.clear()
	st.nodes << SuffixTreeNode{
		count:        0
		first_edge:   -1
		edge_count:   0
		edge_map_idx: -1
	}
	st.total_ingested = 0
	st.fast_idx.reset()
}

@[inline]
fn (st &SuffixTreeDrafter) find_child(node_idx int, tok u32) int {
	mi := st.nodes[node_idx].edge_map_idx
	if mi >= 0 {
		return st.edge_maps[mi][tok] or { -1 }
	}
	mut e := st.nodes[node_idx].first_edge
	for e >= 0 {
		if st.edge_tok[e] == tok {
			return st.edge_dst[e]
		}
		e = st.edge_next[e]
	}
	return -1
}

@[inline]
fn (mut st SuffixTreeDrafter) add_edge(parent_idx int, tok u32, child_idx int) {
	e := st.edge_tok.len
	st.edge_tok << tok
	st.edge_dst << child_idx
	st.edge_next << st.nodes[parent_idx].first_edge
	st.nodes[parent_idx].first_edge = e
	st.nodes[parent_idx].edge_count++
	mi := st.nodes[parent_idx].edge_map_idx
	if mi >= 0 {
		st.edge_maps[mi][tok] = child_idx
	} else if st.nodes[parent_idx].edge_count > suffix_edge_hash_threshold {
		mut m := map[u32]int{}
		mut cur_e := st.nodes[parent_idx].first_edge
		for cur_e >= 0 {
			m[st.edge_tok[cur_e]] = st.edge_dst[cur_e]
			cur_e = st.edge_next[cur_e]
		}
		new_mi := st.edge_maps.len
		st.edge_maps << m
		st.nodes[parent_idx].edge_map_idx = new_mi
	}
}

pub fn (mut st SuffixTreeDrafter) ingest(tokens []u32) {
	if tokens.len == 0 {
		return
	}
	if st.nodes.len == 0 {
		st.nodes << SuffixTreeNode{
			count:      0
			first_edge: -1
		}
	}
	depth_lim := if st.max_depth > 0 { st.max_depth } else { suffix_tree_max_depth }
	node_lim := if st.max_nodes > 0 { st.max_nodes } else { suffix_tree_max_nodes }
	for i := 0; i < tokens.len; i++ {
		mut cur := 0
		st.nodes[cur].count++
		end := if i + depth_lim < tokens.len { i + depth_lim } else { tokens.len }
		for j := i; j < end; j++ {
			tok := tokens[j]
			child := st.find_child(cur, tok)
			if child >= 0 {
				cur = child
				st.nodes[cur].count++
			} else {
				if st.nodes.len >= node_lim {
					break
				}
				new_idx := st.nodes.len
				st.nodes << SuffixTreeNode{
					count:      1
					first_edge: -1
				}
				st.add_edge(cur, tok, new_idx)
				cur = new_idx
			}
		}
	}
	st.fast_idx.ingest(tokens)
	st.total_ingested += u64(tokens.len)
}

pub fn (st &SuffixTreeDrafter) draft(context []u32, max_len int, min_conf f32) []u32 {
	if st.nodes.len == 0 || st.total_ingested == 0 || context.len == 0 || max_len <= 0 {
		return []u32{}
	}
	if context.len >= 8 {
		fast8 := st.fast_idx.probe_bucket(context, 8, max_len, min_conf)
		if fast8.len > 0 {
			return fast8
		}
	}
	depth_lim := if st.max_depth > 0 { st.max_depth } else { suffix_tree_max_depth }
	max_ctx := if context.len < depth_lim - 1 { context.len } else { depth_lim - 1 }
	mut out := []u32{}
	for slen := max_ctx; slen >= 1; slen-- {
		mut cur := 0
		mut matched := true
		start := context.len - slen
		for i := start; i < context.len; i++ {
			child := st.find_child(cur, context[i])
			if child >= 0 {
				cur = child
			} else {
				matched = false
				break
			}
		}
		if !matched || st.nodes[cur].first_edge < 0 {
			continue
		}
		for out.len < max_len {
			if st.nodes[cur].first_edge < 0 {
				break
			}
			mut best_tok := u32(0)
			mut best_child := -1
			mut best_cnt := u32(0)
			mut total_cnt := u64(0)
			mut e := st.nodes[cur].first_edge
			for e >= 0 {
				tok := st.edge_tok[e]
				child_idx := st.edge_dst[e]
				cnt := st.nodes[child_idx].count
				total_cnt += u64(cnt)
				if cnt > best_cnt || (cnt == best_cnt && (best_child < 0 || child_idx < best_child)) {
					best_cnt = cnt
					best_tok = tok
					best_child = child_idx
				}
				e = st.edge_next[e]
			}
			if best_child < 0 || total_cnt == 0 {
				break
			}
			conf := f32(best_cnt) / f32(total_cnt)
			if conf < min_conf {
				break
			}
			if out.cap == 0 {
				out = []u32{cap: max_len}
			}
			out << best_tok
			cur = best_child
		}
		if out.len > 0 {
			return out
		}
	}
	if context.len >= 3 {
		fast3 := st.fast_idx.probe_bucket(context, 3, max_len, min_conf)
		if fast3.len > 0 {
			return fast3
		}
	}
	return []u32{}
}

// draft_with_eos drafts from the suffix tree while avoiding EOS-boundary overshoot.
pub fn (st &SuffixTreeDrafter) draft_with_eos(context []u32, max_len int, min_conf f32, eos_tokens []u32, avoid_leading_eos bool) []u32 {
	raw := st.draft(context, max_len, min_conf)
	return trim_at_eos(raw, eos_tokens, avoid_leading_eos)
}
