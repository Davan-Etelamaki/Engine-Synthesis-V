// Scope: DSpine code-bridge and best-first speculative tree expansion co-located
// with SmartTreeController (extracted from drafter_registry.v).
// Targets: TreeCandidateEdge, DraftTreeNode, BestFirstTree, SmartTreeController.expand_best_first.
module replay

// --- DSpine code-bridge + best-first TreeGenerator wired into SmartTreeController ---

pub struct TreeCandidateEdge {
pub:
	parent_idx     int
	token_id       u32
	cond_prob      f32
	is_code_bridge bool
}

pub struct DraftTreeNode {
pub:
	idx            int
	parent_idx     int
	depth          int
	token_id       u32
	cum_prob       f32
	marginal_gain  f32
	is_code_bridge bool
}

pub struct BestFirstTree {
pub:
	nodes     []DraftTreeNode
	max_depth int
}

// expand_best_first builds a bounded speculative verification tree using best-first
// expansion governed by SmartTreeController.marginal_gain() and DSpine code-bridge boost.
pub fn (c &SmartTreeController) expand_best_first(root_tok u32, edges []TreeCandidateEdge, batch_size int, max_nodes int, max_depth int, code_bridge_boost f32) BestFirstTree {
	m_nodes := if max_nodes > 1 { max_nodes } else { 1 }
	m_depth := if max_depth > 0 { max_depth } else { 4 }
	mut nodes := []DraftTreeNode{cap: m_nodes}
	nodes << DraftTreeNode{
		idx:           0
		parent_idx:    -1
		depth:         0
		token_id:      root_tok
		cum_prob:      1.0
		marginal_gain: 1.0
	}
	if !c.enabled || edges.len == 0 {
		return BestFirstTree{
			nodes:     nodes
			max_depth: 0
		}
	}
	mut used := []bool{len: edges.len, init: false}
	mut reached_depth := 0
	for nodes.len < m_nodes {
		mut best_edge := -1
		mut best_score := f32(-1e9)
		mut best_cum := f32(0.0)
		mut best_depth := 0
		for ei, e in edges {
			if used[ei] {
				continue
			}
			if e.parent_idx < 0 || e.parent_idx >= nodes.len {
				continue
			}
			pnode := nodes[e.parent_idx]
			nd := pnode.depth + 1
			if nd > m_depth {
				continue
			}
			cum := pnode.cum_prob * e.cond_prob
			eff_prob := if e.is_code_bridge {
				boosted := cum + code_bridge_boost
				if boosted > 1.0 { f32(1.0) } else { boosted }
			} else {
				cum
			}
			if !c.should_expand(nd, batch_size, eff_prob) {
				continue
			}
			gain := c.marginal_gain(nd, batch_size, eff_prob)
			if best_edge < 0 || gain > best_score {
				best_edge = ei
				best_score = gain
				best_cum = cum
				best_depth = nd
			}
		}
		if best_edge < 0 {
			break
		}
		used[best_edge] = true
		e := edges[best_edge]
		nodes << DraftTreeNode{
			idx:            nodes.len
			parent_idx:     e.parent_idx
			depth:          best_depth
			token_id:       e.token_id
			cum_prob:       best_cum
			marginal_gain:  best_score
			is_code_bridge: e.is_code_bridge
		}
		if best_depth > reached_depth {
			reached_depth = best_depth
		}
	}
	return BestFirstTree{
		nodes:     nodes
		max_depth: reached_depth
	}
}
