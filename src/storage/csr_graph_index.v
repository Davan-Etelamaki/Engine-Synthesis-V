module storage

import math

// Embedding-pruned CSR proximity graph index, LDG block-aligned node relayout,
// primitive byte-offset passage map, and on-demand embedding recomputation
// during hierarchical best-first beam search.

pub const csr_graph_magic = 'CSRGRAPH'
pub const csr_embedding_null_fourcc = 'NULL'

pub struct CsrGraphNodeSpec {
pub:
	id     int
	levels [][]int
}

pub struct CsrProximityGraph {
pub:
	num_nodes         int
	max_level         int
	entry_node        int
	dim               int
	embeddings_pruned bool
pub mut:
	// node_offsets[u]..node_offsets[u+1] indexes into level_ptr for node u.
	// For node u with L_u levels, level_ptr holds L_u + 1 offsets into neighbors.
	node_offsets []int
	level_ptr    []int
	neighbors    []int
}

pub struct LdgPartitionConfig {
pub:
	block_size_bytes  int = 4096
	node_record_bytes int = 64
	passes            int = 10
	balance_penalty   f64 = 1.0
}

pub struct LdgRelayoutResult {
pub:
	old_to_new       []int
	new_to_old       []int
	node_block       []int
	num_blocks       int
	nodes_per_block  int
	cut_edges_before int
	cut_edges_after  int
}

pub struct PassageOffsetEntry {
pub:
	passage_id  int
	byte_offset u64
	byte_len    u32
}

pub struct PassageOffsetMap {
pub mut:
	offsets      map[int]PassageOffsetEntry
	corpus_bytes []u8
}

pub type OnDemandEmbedFn = fn (passage_ids []int, passages [][]u8) ![][]f32

pub struct BeamSearchConfig {
pub:
	top_k                 int = 5
	ef_search             int = 16
	batch_size            int = 8
	timeout_fallback_dist f64 = 1e9
	enforce_l2_norm       bool = true
}

pub struct BeamSearchHit {
pub:
	passage_id int
	distance   f64
}

pub struct BeamSearchStats {
pub:
	recomputed_batches int
	recomputed_nodes   int
	fallback_timeouts  int
}

// Build an embedding-pruned CSR proximity graph from multi-level adjacency specs.
// Strips all negative padding slots and duplicate/self-loop edges.
pub fn build_pruned_csr_graph(nodes []CsrGraphNodeSpec, entry_node int, dim int) !CsrProximityGraph {
	if nodes.len == 0 {
		return error('nodes must be non-empty')
	}
	if dim <= 0 {
		return error('dim must be > 0')
	}
	if entry_node < 0 || entry_node >= nodes.len {
		return error('entry_node out of range')
	}

	// Place specs in dense node-id order 0..N-1.
	n := nodes.len
	mut ordered := []CsrGraphNodeSpec{len: n}
	mut seen_id := []bool{len: n}
	mut max_level := 0
	for spec in nodes {
		if spec.id < 0 || spec.id >= n {
			return error('node id ${spec.id} out of range [0, ${n})')
		}
		if seen_id[spec.id] {
			return error('duplicate node id ${spec.id}')
		}
		seen_id[spec.id] = true
		ordered[spec.id] = spec
		if spec.levels.len > 0 && spec.levels.len - 1 > max_level {
			max_level = spec.levels.len - 1
		}
	}

	mut node_offsets := []int{cap: n + 1}
	mut level_ptr := []int{}
	mut neighbors := []int{}

	for u := 0; u < n; u++ {
		node_offsets << level_ptr.len
		lvls := ordered[u].levels
		num_lvls := if lvls.len == 0 { 1 } else { lvls.len }
		for l := 0; l < num_lvls; l++ {
			level_ptr << neighbors.len
			if l < lvls.len {
				mut dedup := map[int]bool{}
				for nb in lvls[l] {
					if nb < 0 {
						// Strip -1 / negative padding slots.
						continue
					}
					if nb >= n {
						return error('neighbor id ${nb} out of range [0, ${n})')
					}
					if nb == u || dedup[nb] {
						continue
					}
					dedup[nb] = true
					neighbors << nb
				}
			}
		}
		// Sentinel end offset for node u's last level.
		level_ptr << neighbors.len
	}
	node_offsets << level_ptr.len

	return CsrProximityGraph{
		num_nodes:         n
		max_level:         max_level
		entry_node:        entry_node
		dim:               dim
		embeddings_pruned: true
		node_offsets:      node_offsets
		level_ptr:         level_ptr
		neighbors:         neighbors
	}
}

// Return the compacted neighbor list for (node_id, level).
pub fn (g &CsrProximityGraph) node_neighbors(node_id int, level int) ![]int {
	if node_id < 0 || node_id >= g.num_nodes {
		return error('node_id ${node_id} out of range')
	}
	if level < 0 {
		return error('level must be >= 0')
	}
	lp_start := g.node_offsets[node_id]
	lp_end := g.node_offsets[node_id + 1]
	num_levels := lp_end - lp_start - 1
	if level >= num_levels {
		return []int{}
	}
	n_start := g.level_ptr[lp_start + level]
	n_end := g.level_ptr[lp_start + level + 1]
	mut out := []int{cap: n_end - n_start}
	for i := n_start; i < n_end; i++ {
		out << g.neighbors[i]
	}
	return out
}

fn csr_append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

fn csr_read_u32_le(data []u8, off int) !u32 {
	if off < 0 || off + 4 > data.len {
		return error('buffer underflow reading u32 at ${off}')
	}
	return u32(data[off]) | (u32(data[off + 1]) << 8) | (u32(data[off + 2]) << 16) | (u32(data[off + 3]) << 24)
}

// Serialize CSR topology with NULL FourCC embedding section (zero dense vectors stored) + CRC32C.
pub fn (g &CsrProximityGraph) serialize_pruned_bytes() []u8 {
	mut buf := []u8{cap: 40 + (g.node_offsets.len + g.level_ptr.len + g.neighbors.len) * 4 + 4}
	for ch in csr_graph_magic.bytes() {
		buf << ch
	}
	for ch in csr_embedding_null_fourcc.bytes() {
		buf << ch
	}
	csr_append_u32_le(mut buf, u32(g.num_nodes))
	csr_append_u32_le(mut buf, u32(g.max_level))
	csr_append_u32_le(mut buf, u32(g.entry_node))
	csr_append_u32_le(mut buf, u32(g.dim))
	csr_append_u32_le(mut buf, u32(g.node_offsets.len))
	csr_append_u32_le(mut buf, u32(g.level_ptr.len))
	csr_append_u32_le(mut buf, u32(g.neighbors.len))
	for v in g.node_offsets {
		csr_append_u32_le(mut buf, u32(v))
	}
	for v in g.level_ptr {
		csr_append_u32_le(mut buf, u32(v))
	}
	for v in g.neighbors {
		csr_append_u32_le(mut buf, u32(v))
	}
	chk := crc32c(buf)
	csr_append_u32_le(mut buf, chk)
	return buf
}

// Deserialize and validate an embedding-pruned CSR graph (magic, NULL FourCC, bounds, CRC32C).
pub fn deserialize_pruned_csr_graph(data []u8) !CsrProximityGraph {
	if data.len < 44 {
		return error('serialized CSR graph too short: ${data.len} bytes')
	}
	magic := data[0..8].bytestr()
	if magic != csr_graph_magic {
		return error('invalid CSR graph magic: ${magic}')
	}
	fourcc := data[8..12].bytestr()
	if fourcc != csr_embedding_null_fourcc {
		return error('expected pruned NULL embedding FourCC, got ${fourcc}')
	}
	payload_len := data.len - 4
	stored_crc := csr_read_u32_le(data, payload_len)!
	calc_crc := crc32c(data[0..payload_len])
	if stored_crc != calc_crc {
		return error('CSR graph CRC32C mismatch: stored=0x${stored_crc:08x} calc=0x${calc_crc:08x}')
	}

	num_nodes := int(csr_read_u32_le(data, 12)!)
	max_level := int(csr_read_u32_le(data, 16)!)
	entry_node := int(csr_read_u32_le(data, 20)!)
	dim := int(csr_read_u32_le(data, 24)!)
	no_len := int(csr_read_u32_le(data, 28)!)
	lp_len := int(csr_read_u32_le(data, 32)!)
	nb_len := int(csr_read_u32_le(data, 36)!)

	if num_nodes <= 0 || dim <= 0 || entry_node < 0 || entry_node >= num_nodes {
		return error('invalid CSR header dimensions')
	}
	if no_len != num_nodes + 1 {
		return error('node_offsets length mismatch: got ${no_len}, expected ${num_nodes + 1}')
	}
	expected_bytes := 40 + (no_len + lp_len + nb_len) * 4 + 4
	if data.len != expected_bytes {
		return error('CSR payload length mismatch: got ${data.len}, expected ${expected_bytes}')
	}

	mut off := 40
	mut node_offsets := []int{cap: no_len}
	for i := 0; i < no_len; i++ {
		v := int(csr_read_u32_le(data, off)!)
		off += 4
		if v < 0 || v > lp_len {
			return error('node_offsets[${i}]=${v} out of range [0, ${lp_len}]')
		}
		if i > 0 && v < node_offsets[i - 1] {
			return error('node_offsets not monotonic at ${i}')
		}
		node_offsets << v
	}

	mut level_ptr := []int{cap: lp_len}
	for i := 0; i < lp_len; i++ {
		v := int(csr_read_u32_le(data, off)!)
		off += 4
		if v < 0 || v > nb_len {
			return error('level_ptr[${i}]=${v} out of range [0, ${nb_len}]')
		}
		level_ptr << v
	}

	mut neighbors := []int{cap: nb_len}
	for i := 0; i < nb_len; i++ {
		v := int(csr_read_u32_le(data, off)!)
		off += 4
		if v < 0 || v >= num_nodes {
			return error('neighbor[${i}]=${v} out of range [0, ${num_nodes})')
		}
		neighbors << v
	}

	return CsrProximityGraph{
		num_nodes:         num_nodes
		max_level:         max_level
		entry_node:        entry_node
		dim:               dim
		embeddings_pruned: true
		node_offsets:      node_offsets
		level_ptr:         level_ptr
		neighbors:         neighbors
	}
}

// Compute storage savings ratio achieved by pruning dense vectors from the serialized index.
pub fn (g &CsrProximityGraph) storage_savings_ratio(bytes_per_float int) f64 {
	if g.num_nodes <= 0 || g.dim <= 0 || bytes_per_float <= 0 {
		return 0.0
	}
	topo_bytes := f64(g.serialize_pruned_bytes().len)
	dense_bytes := f64(g.num_nodes) * f64(g.dim) * f64(bytes_per_float)
	total := topo_bytes + dense_bytes
	if total <= 0.0 {
		return 0.0
	}
	return 1.0 - (topo_bytes / total)
}

// Count level-0 edges crossing 4KB block boundaries under node permutation `perm` (old_id -> new_id).
pub fn count_cross_block_edges(g &CsrProximityGraph, nodes_per_block int, perm []int) !int {
	if nodes_per_block <= 0 {
		return error('nodes_per_block must be > 0')
	}
	if perm.len != g.num_nodes {
		return error('perm length must match num_nodes')
	}
	mut cut := 0
	for u := 0; u < g.num_nodes; u++ {
		bu := perm[u] / nodes_per_block
		nbs := g.node_neighbors(u, 0)!
		for v in nbs {
			bv := perm[v] / nodes_per_block
			if bu != bv {
				cut++
			}
		}
	}
	return cut
}

// Run Linear Deterministic Greedy (LDG) graph partitioning and block-aligned index relayout
// so graph-adjacent nodes co-locate onto the same storage blocks, minimizing cross-block reads.
pub fn ldg_partition_and_relayout(g &CsrProximityGraph, cfg LdgPartitionConfig) !(CsrProximityGraph, LdgRelayoutResult) {
	if cfg.block_size_bytes <= 0 || cfg.node_record_bytes <= 0 {
		return error('block_size_bytes and node_record_bytes must be > 0')
	}
	nodes_per_block := cfg.block_size_bytes / cfg.node_record_bytes
	if nodes_per_block <= 0 {
		return error('block_size_bytes must be >= node_record_bytes')
	}
	if cfg.passes <= 0 {
		return error('passes must be > 0')
	}

	n := g.num_nodes
	num_blocks := (n + nodes_per_block - 1) / nodes_per_block

	// Build undirected level-0 adjacency for locality partitioning.
	mut adj := [][]int{len: n}
	for u := 0; u < n; u++ {
		nbs := g.node_neighbors(u, 0)!
		for v in nbs {
			adj[u] << v
			adj[v] << u
		}
	}

	// Identity permutation baseline cut count.
	mut ident := []int{len: n}
	for i := 0; i < n; i++ {
		ident[i] = i
	}
	cut_before := count_cross_block_edges(g, nodes_per_block, ident)!

	// Initial assignment: -1 (unassigned), then multi-pass LDG refinement.
	mut block_of := []int{len: n, init: -1}
	mut load := []int{len: num_blocks}

	// Pass 0: greedy streaming assignment with LDG penalty (1 - (load/cap)^p).
	for u := 0; u < n; u++ {
		mut best_b := -1
		mut best_score := -1.0
		for b := 0; b < num_blocks; b++ {
			if load[b] >= nodes_per_block {
				continue
			}
			mut common := 0
			for nb in adj[u] {
				if block_of[nb] == b {
					common++
				}
			}
			ratio := f64(load[b]) / f64(nodes_per_block)
			penalty := 1.0 - math.pow(ratio, cfg.balance_penalty)
			score := (f64(common) + 1e-6) * penalty
			if best_b < 0 || score > best_score {
				best_b = b
				best_score = score
			}
		}
		block_of[u] = best_b
		load[best_b]++
	}

	// Refinement passes: move or pairwise-swap nodes to strictly reduce cross-block edges.
	for pass := 1; pass < cfg.passes; pass++ {
		mut moved := false
		for u := 0; u < n; u++ {
			cur_b := block_of[u]
			mut cur_same := 0
			for nb in adj[u] {
				if block_of[nb] == cur_b {
					cur_same++
				}
			}
			mut best_b := cur_b
			mut best_same := cur_same
			// First check direct move to any non-full block.
			for b := 0; b < num_blocks; b++ {
				if b == cur_b || load[b] >= nodes_per_block {
					continue
				}
				mut same := 0
				for nb in adj[u] {
					if block_of[nb] == b {
						same++
					}
				}
				if same > best_same {
					best_same = same
					best_b = b
				}
			}
			if best_b != cur_b {
				load[cur_b]--
				block_of[u] = best_b
				load[best_b]++
				moved = true
				continue
			}

			// Pairwise swap with a node in another block if it strictly improves total internal edges.
			mut best_v := -1
			mut best_gain := 0
			for v := u + 1; v < n; v++ {
				bv := block_of[v]
				if bv == cur_b {
					continue
				}
				mut u_in_bv := 0
				mut v_in_cur := 0
				mut v_in_bv := 0
				for nb in adj[u] {
					if nb != v && block_of[nb] == bv {
						u_in_bv++
					}
				}
				for nb in adj[v] {
					if nb != u && block_of[nb] == cur_b {
						v_in_cur++
					}
					if nb != u && block_of[nb] == bv {
						v_in_bv++
					}
				}
				mut u_in_cur := 0
				for nb in adj[u] {
					if nb != v && block_of[nb] == cur_b {
						u_in_cur++
					}
				}
				gain := (u_in_bv + v_in_cur) - (u_in_cur + v_in_bv)
				if gain > best_gain {
					best_gain = gain
					best_v = v
				}
			}
			if best_v >= 0 {
				bv := block_of[best_v]
				block_of[u] = bv
				block_of[best_v] = cur_b
				moved = true
			}
		}
		if !moved {
			break
		}
	}

	// Build contiguous block-aligned permutation old_to_new / new_to_old.
	mut old_to_new := []int{len: n}
	mut new_to_old := []int{len: n}
	mut cursor := 0
	for b := 0; b < num_blocks; b++ {
		for u := 0; u < n; u++ {
			if block_of[u] == b {
				old_to_new[u] = cursor
				new_to_old[cursor] = u
				cursor++
			}
		}
	}

	cut_after := count_cross_block_edges(g, nodes_per_block, old_to_new)!

	// Rebuild CSR graph in relayout order with remapped neighbor IDs.
	mut new_specs := []CsrGraphNodeSpec{cap: n}
	for new_id := 0; new_id < n; new_id++ {
		old_id := new_to_old[new_id]
		lp_start := g.node_offsets[old_id]
		lp_end := g.node_offsets[old_id + 1]
		num_levels := lp_end - lp_start - 1
		mut remapped_lvls := [][]int{cap: num_levels}
		for l := 0; l < num_levels; l++ {
			old_nbs := g.node_neighbors(old_id, l)!
			mut new_nbs := []int{cap: old_nbs.len}
			for nb in old_nbs {
				new_nbs << old_to_new[nb]
			}
			remapped_lvls << new_nbs
		}
		new_specs << CsrGraphNodeSpec{
			id:     new_id
			levels: remapped_lvls
		}
	}
	relayout_graph := build_pruned_csr_graph(new_specs, old_to_new[g.entry_node], g.dim)!
	verified_graph := deserialize_pruned_csr_graph(relayout_graph.serialize_pruned_bytes())!

	return verified_graph, LdgRelayoutResult{
		old_to_new:       old_to_new
		new_to_old:       new_to_old
		node_block:       block_of
		num_blocks:       num_blocks
		nodes_per_block:  nodes_per_block
		cut_edges_before: cut_before
		cut_edges_after:  cut_after
	}
}

// Build a primitive-only passage_id -> (byte_offset, byte_len) map backed by raw corpus bytes.
pub fn build_passage_offset_map(passages [][]u8) PassageOffsetMap {
	mut total := 0
	for p in passages {
		total += p.len
	}
	mut corpus := []u8{cap: total}
	mut offsets := map[int]PassageOffsetEntry{}
	for idx, p in passages {
		off := u64(corpus.len)
		for b in p {
			corpus << b
		}
		offsets[idx] = PassageOffsetEntry{
			passage_id:  idx
			byte_offset: off
			byte_len:    u32(p.len)
		}
	}
	return PassageOffsetMap{
		offsets:      offsets
		corpus_bytes: corpus
	}
}

// O(1) bounds-checked byte-offset lookup for a passage by ID.
pub fn (m &PassageOffsetMap) read_passage_bytes(passage_id int) ![]u8 {
	if passage_id !in m.offsets {
		return error('passage_id ${passage_id} not found in offset map')
	}
	entry := m.offsets[passage_id]
	start := int(entry.byte_offset)
	end := start + int(entry.byte_len)
	if start < 0 || end < start || end > m.corpus_bytes.len {
		return error('passage_id ${passage_id} byte range [${start}, ${end}) out of bounds')
	}
	return m.corpus_bytes[start..end].clone()
}

// L2-normalize a vector for cosine distance parity; rejects empty, non-finite, or zero-norm vectors.
pub fn l2_normalize_vec(v []f32) ![]f32 {
	if v.len == 0 {
		return error('cannot L2-normalize empty vector')
	}
	mut sum_sq := f64(0.0)
	for x in v {
		xf := f64(x)
		if math.is_nan(xf) || math.is_inf(xf, 0) {
			return error('non-finite component in vector')
		}
		sum_sq += xf * xf
	}
	norm := math.sqrt(sum_sq)
	if norm <= 1e-12 {
		return error('cannot L2-normalize zero-norm vector')
	}
	mut out := []f32{len: v.len}
	for i := 0; i < v.len; i++ {
		out[i] = f32(f64(v[i]) / norm)
	}
	return out
}

fn cosine_distance_normalized(a []f32, b []f32) f64 {
	mut dot := f64(0.0)
	for i := 0; i < a.len; i++ {
		dot += f64(a[i]) * f64(b[i])
	}
	if dot > 1.0 {
		dot = 1.0
	} else if dot < -1.0 {
		dot = -1.0
	}
	return 1.0 - dot
}

struct BeamEvalState {
mut:
	batches    int
	recomputed int
	timeouts   int
}

// Best-first beam search over an embedding-pruned CSR graph using batched on-demand
// embedding recomputation from raw passage bytes, with L2-norm parity and timeout fallback.
pub fn beam_search_on_demand(g &CsrProximityGraph, pmap &PassageOffsetMap, query []f32, cfg BeamSearchConfig, embed_fn OnDemandEmbedFn) !([]BeamSearchHit, BeamSearchStats) {
	if query.len != g.dim {
		return error('query dim ${query.len} != graph dim ${g.dim}')
	}
	if cfg.top_k <= 0 || cfg.ef_search <= 0 || cfg.batch_size <= 0 {
		return error('top_k, ef_search, and batch_size must be > 0')
	}
	q_vec := if cfg.enforce_l2_norm { l2_normalize_vec(query)! } else { query.clone() }

	mut dist_cache := map[int]f64{}
	mut st := BeamEvalState{}

	eval_batch := fn [pmap, g, q_vec, cfg, embed_fn] (ids []int, mut cache map[int]f64, mut eval_st BeamEvalState) ! {
		mut missing := []int{}
		for id in ids {
			if id !in cache {
				missing << id
			}
		}
		if missing.len == 0 {
			return
		}
		mut pos := 0
		for pos < missing.len {
			mut end := pos + cfg.batch_size
			if end > missing.len {
				end = missing.len
			}
			chunk_ids := missing[pos..end].clone()
			mut raw_passages := [][]u8{cap: chunk_ids.len}
			for id in chunk_ids {
				raw_passages << pmap.read_passage_bytes(id)!
			}
			eval_st.batches++
			recomputed_vecs := embed_fn(chunk_ids, raw_passages) or {
				// Timeout / RPC failure fallback: assign safe large distance instead of failing or NaN.
				for id in chunk_ids {
					cache[id] = cfg.timeout_fallback_dist
					eval_st.timeouts++
				}
				pos = end
				continue
			}
			if recomputed_vecs.len != chunk_ids.len {
				return error('embed_fn returned ${recomputed_vecs.len} vectors for ${chunk_ids.len} ids')
			}
			for i, id in chunk_ids {
				if recomputed_vecs[i].len != g.dim {
					return error('recomputed vector dim ${recomputed_vecs[i].len} != graph dim ${g.dim}')
				}
				v_norm := if cfg.enforce_l2_norm {
					l2_normalize_vec(recomputed_vecs[i])!
				} else {
					recomputed_vecs[i]
				}
				cache[id] = cosine_distance_normalized(q_vec, v_norm)
				eval_st.recomputed++
			}
			pos = end
		}
	}

	// Phase 1: Greedy descent from max_level down to level 1.
	mut cur := g.entry_node
	eval_batch([cur], mut dist_cache, mut st)!
	for lvl := g.max_level; lvl >= 1; lvl-- {
		for {
			nbs := g.node_neighbors(cur, lvl)!
			if nbs.len == 0 {
				break
			}
			eval_batch(nbs, mut dist_cache, mut st)!
			mut best_nb := cur
			mut best_d := dist_cache[cur]
			for nb in nbs {
				if dist_cache[nb] < best_d {
					best_d = dist_cache[nb]
					best_nb = nb
				}
			}
			if best_nb == cur {
				break
			}
			cur = best_nb
		}
	}

	// Phase 2: Best-first beam search at level 0.
	mut visited := map[int]bool{}
	mut candidates := []BeamSearchHit{}
	mut results := []BeamSearchHit{}

	visited[cur] = true
	start_hit := BeamSearchHit{
		passage_id: cur
		distance:   dist_cache[cur]
	}
	candidates << start_hit
	results << start_hit

	for candidates.len > 0 {
		// Pick closest unexpanded candidate.
		mut best_idx := 0
		for i := 1; i < candidates.len; i++ {
			if candidates[i].distance < candidates[best_idx].distance {
				best_idx = i
			}
		}
		cand := candidates[best_idx]
		candidates.delete(best_idx)

		// Find worst distance currently in results beam.
		mut worst_res := results[0].distance
		for r in results {
			if r.distance > worst_res {
				worst_res = r.distance
			}
		}
		if results.len >= cfg.ef_search && cand.distance > worst_res {
			break
		}

		nbs := g.node_neighbors(cand.passage_id, 0)!
		mut unvisited := []int{}
		for nb in nbs {
			if !visited[nb] {
				visited[nb] = true
				unvisited << nb
			}
		}
		if unvisited.len == 0 {
			continue
		}
		eval_batch(unvisited, mut dist_cache, mut st)!

		for nb in unvisited {
			d := dist_cache[nb]
			hit := BeamSearchHit{
				passage_id: nb
				distance:   d
			}
			mut cur_worst_idx := 0
			for i := 1; i < results.len; i++ {
				if results[i].distance > results[cur_worst_idx].distance {
					cur_worst_idx = i
				}
			}
			if results.len < cfg.ef_search || d < results[cur_worst_idx].distance {
				candidates << hit
				results << hit
				if results.len > cfg.ef_search {
					// Recompute worst index and evict.
					mut evict_idx := 0
					for i := 1; i < results.len; i++ {
						if results[i].distance > results[evict_idx].distance {
							evict_idx = i
						}
					}
					results.delete(evict_idx)
				}
			}
		}
	}

	// Sort results ascending by distance (deterministic tie-break on passage_id).
	results.sort_with_compare(fn (a &BeamSearchHit, b &BeamSearchHit) int {
		if a.distance < b.distance {
			return -1
		}
		if a.distance > b.distance {
			return 1
		}
		if a.passage_id < b.passage_id {
			return -1
		}
		if a.passage_id > b.passage_id {
			return 1
		}
		return 0
	})

	k := if cfg.top_k < results.len { cfg.top_k } else { results.len }
	return results[0..k].clone(), BeamSearchStats{
		recomputed_batches: st.batches
		recomputed_nodes:   st.recomputed
		fallback_timeouts:  st.timeouts
	}
}
