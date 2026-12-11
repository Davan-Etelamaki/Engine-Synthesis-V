module draft

pub const suffix_tree_max_depth = 16
pub const suffix_tree_max_nodes = 65536

pub struct SuffixTreeNode {
pub mut:
	count    u32
	children map[u32]int
}

pub struct SuffixTreeDrafter {
pub:
	max_depth int = suffix_tree_max_depth
	max_nodes int = suffix_tree_max_nodes
pub mut:
	nodes          []SuffixTreeNode
	total_ingested u64
}

pub fn new_suffix_tree_drafter(max_depth int, max_nodes int) SuffixTreeDrafter {
	d := if max_depth > 0 { max_depth } else { suffix_tree_max_depth }
	n := if max_nodes > 0 { max_nodes } else { suffix_tree_max_nodes }
	mut nodes := []SuffixTreeNode{cap: 1024}
	nodes << SuffixTreeNode{
		count:    0
		children: map[u32]int{}
	}
	return SuffixTreeDrafter{
		max_depth: d
		max_nodes: n
		nodes:     nodes
	}
}

pub fn (mut st SuffixTreeDrafter) reset() {
	st.nodes = [
		SuffixTreeNode{
			count:    0
			children: map[u32]int{}
		},
	]
	st.total_ingested = 0
}

pub fn (mut st SuffixTreeDrafter) ingest(tokens []u32) {
	if tokens.len == 0 {
		return
	}
	if st.nodes.len == 0 {
		st.nodes << SuffixTreeNode{
			count:    0
			children: map[u32]int{}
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
			if child := st.nodes[cur].children[tok] {
				cur = child
				st.nodes[cur].count++
			} else {
				if st.nodes.len >= node_lim {
					break
				}
				new_idx := st.nodes.len
				st.nodes << SuffixTreeNode{
					count:    1
					children: map[u32]int{}
				}
				st.nodes[cur].children[tok] = new_idx
				cur = new_idx
			}
		}
	}
	st.total_ingested += u64(tokens.len)
}

pub fn (st &SuffixTreeDrafter) draft(context []u32, max_len int, min_conf f32) []u32 {
	if st.nodes.len == 0 || context.len == 0 || max_len <= 0 {
		return []u32{}
	}
	depth_lim := if st.max_depth > 0 { st.max_depth } else { suffix_tree_max_depth }
	max_ctx := if context.len < depth_lim - 1 { context.len } else { depth_lim - 1 }
	for slen := max_ctx; slen >= 1; slen-- {
		mut cur := 0
		mut matched := true
		start := context.len - slen
		for i := start; i < context.len; i++ {
			if child := st.nodes[cur].children[context[i]] {
				cur = child
			} else {
				matched = false
				break
			}
		}
		if !matched || st.nodes[cur].children.len == 0 {
			continue
		}
		mut out := []u32{cap: max_len}
		for out.len < max_len {
			if st.nodes[cur].children.len == 0 {
				break
			}
			mut best_tok := u32(0)
			mut best_child := -1
			mut best_cnt := u32(0)
			mut total_cnt := u64(0)
			for tok, child_idx in st.nodes[cur].children {
				cnt := st.nodes[child_idx].count
				total_cnt += u64(cnt)
				if cnt > best_cnt || (cnt == best_cnt && best_child < 0) {
					best_cnt = cnt
					best_tok = tok
					best_child = child_idx
				}
			}
			if best_child < 0 || total_cnt == 0 {
				break
			}
			conf := f32(best_cnt) / f32(total_cnt)
			if conf < min_conf {
				break
			}
			out << best_tok
			cur = best_child
		}
		if out.len > 0 {
			return out
		}
	}
	return []u32{}
}

// draft_with_eos drafts from the suffix tree while avoiding EOS-boundary overshoot.
pub fn (st &SuffixTreeDrafter) draft_with_eos(context []u32, max_len int, min_conf f32, eos_tokens []u32, avoid_leading_eos bool) []u32 {
	raw := st.draft(context, max_len, min_conf)
	return trim_at_eos(raw, eos_tokens, avoid_leading_eos)
}
