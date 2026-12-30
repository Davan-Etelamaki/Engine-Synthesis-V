// Scope: Unit and adversarial tests for the embedding-pruned CSR proximity graph subpackage.
// Targets: build_pruned_csr_graph, serialize/deserialize CRC32C, LDG relayout, PassageOffsetMap, and beam_search_on_demand.
// Invariants: duplicate/self-loop/padding stripping, CRC32C & NULL FourCC tamper rejection, cut reduction to 0, and timeout fallback.
module csr_graph

import contracts
import math

fn csr_approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_csr_graph_build_serialize_and_tamper_rejection() {
	specs := [
		contracts.CsrGraphNodeSpec{
			id:     0
			levels: [[1, 2, -1, 0, 1], [3, -1]]
		},
		contracts.CsrGraphNodeSpec{
			id:     1
			levels: [[0, 2, 3, -1], []int{}]
		},
		contracts.CsrGraphNodeSpec{
			id:     2
			levels: [[0, 1, 4, -1], []int{}]
		},
		contracts.CsrGraphNodeSpec{
			id:     3
			levels: [[1, 4, 5, -1], [0, -1]]
		},
		contracts.CsrGraphNodeSpec{
			id:     4
			levels: [[2, 3, 5, -1], []int{}]
		},
		contracts.CsrGraphNodeSpec{
			id:     5
			levels: [[3, 4, -1], []int{}]
		},
	]
	g := build_pruned_csr_graph(specs, 0, 768) or { panic(err) }
	assert g.num_nodes == 6
	assert g.max_level == 1
	assert g.entry_node == 0
	assert g.embeddings_pruned

	assert (g.node_neighbors(0, 0) or { panic(err) }) == [1, 2]
	assert (g.node_neighbors(0, 1) or { panic(err) }) == [3]
	assert (g.node_neighbors(1, 2) or { panic(err) }).len == 0

	raw := g.serialize_pruned_bytes()
	assert raw[0..8].bytestr() == csr_graph_magic
	assert raw[8..12].bytestr() == csr_embedding_null_fourcc
	g2 := deserialize_pruned_csr_graph(raw) or { panic(err) }
	assert g2.num_nodes == g.num_nodes
	assert g2.max_level == g.max_level
	assert g2.entry_node == g.entry_node
	assert g2.dim == g.dim
	assert g2.embeddings_pruned
	assert g2.node_offsets == g.node_offsets
	assert g2.level_ptr == g.level_ptr
	assert g2.neighbors == g.neighbors
	assert g.storage_savings_ratio(4) > 0.90

	// Sabotage 1: flip a payload byte -> CRC32C must fail.
	mut bad_crc := raw.clone()
	bad_crc[raw.len - 8] ^= u8(0x01)
	mut crc_err := ''
	deserialize_pruned_csr_graph(bad_crc) or { crc_err = err.msg() }
	assert crc_err.contains('CRC32C mismatch')

	// Sabotage 2: replace NULL FourCC -> must fail.
	mut bad_fourcc := raw.clone()
	bad_fourcc[8] = `D`
	bad_fourcc[9] = `E`
	bad_fourcc[10] = `N`
	bad_fourcc[11] = `S`
	mut fourcc_err := ''
	deserialize_pruned_csr_graph(bad_fourcc) or { fourcc_err = err.msg() }
	assert fourcc_err.contains('expected pruned NULL embedding FourCC')

	// Sabotage 3: out-of-range entry_node & node_neighbors lookup.
	mut bad_entry := ''
	build_pruned_csr_graph(specs, 99, 768) or { bad_entry = err.msg() }
	assert bad_entry.contains('entry_node out of range')
	mut bad_nb := ''
	g.node_neighbors(99, 0) or { bad_nb = err.msg() }
	assert bad_nb.contains('node_id 99 out of range')
}

fn test_csr_graph_ldg_relayout_and_beam_search() {
	// Two disjoint 4-node cliques interleaved across 2 blocks of 4 nodes.
	clique_specs := [
		contracts.CsrGraphNodeSpec{ id: 0, levels: [[2, 4, 6]] },
		contracts.CsrGraphNodeSpec{ id: 1, levels: [[3, 5, 7]] },
		contracts.CsrGraphNodeSpec{ id: 2, levels: [[0, 4, 6]] },
		contracts.CsrGraphNodeSpec{ id: 3, levels: [[1, 5, 7]] },
		contracts.CsrGraphNodeSpec{ id: 4, levels: [[0, 2, 6]] },
		contracts.CsrGraphNodeSpec{ id: 5, levels: [[1, 3, 7]] },
		contracts.CsrGraphNodeSpec{ id: 6, levels: [[0, 2, 4]] },
		contracts.CsrGraphNodeSpec{ id: 7, levels: [[1, 3, 5]] },
	]
	cg := build_pruned_csr_graph(clique_specs, 0, 16) or { panic(err) }
	ident_cut := count_cross_block_edges(&cg, 4, [0, 1, 2, 3, 4, 5, 6, 7]) or { panic(err) }
	assert ident_cut == 16

	relayout_g, res := ldg_partition_and_relayout(&cg, contracts.LdgPartitionConfig{
		block_size_bytes:  256
		node_record_bytes: 64
		passes:            10
		balance_penalty:   1.0
	}) or { panic(err) }
	assert res.cut_edges_before == 16
	assert res.cut_edges_after == 0
	assert (count_cross_block_edges(&relayout_g, 4, [0, 1, 2, 3, 4, 5, 6, 7]) or { panic(err) }) == 0

	mut bad_cfg := ''
	ldg_partition_and_relayout(&cg, contracts.LdgPartitionConfig{
		block_size_bytes:  32
		node_record_bytes: 64
		passes:            4
	}) or { bad_cfg = err.msg() }
	assert bad_cfg.contains('block_size_bytes must be >= node_record_bytes')

	// Passage map + L2 normalization + on-demand beam search + timeout fallback.
	pmap := build_passage_offset_map([
		'p0:alpha'.bytes(),
		'p1:beta'.bytes(),
		'p2:gamma'.bytes(),
		'p3:delta'.bytes(),
		'p4:epsilon'.bytes(),
	])
	assert (pmap.read_passage_bytes(2) or { panic(err) }).bytestr() == 'p2:gamma'
	mut miss_err := ''
	pmap.read_passage_bytes(99) or { miss_err = err.msg() }
	assert miss_err.contains('passage_id 99 not found in offset map')

	normed := l2_normalize_vec([f32(3.0), 4.0, 0.0, 0.0]) or { panic(err) }
	assert csr_approx_eq(f64(normed[0]), 0.6, 1e-6)
	assert csr_approx_eq(f64(normed[1]), 0.8, 1e-6)
	mut zero_err := ''
	l2_normalize_vec([f32(0.0), 0.0, 0.0, 0.0]) or { zero_err = err.msg() }
	assert zero_err.contains('cannot L2-normalize zero-norm vector')

	search_specs := [
		contracts.CsrGraphNodeSpec{ id: 0, levels: [[1, 2], [3]] },
		contracts.CsrGraphNodeSpec{ id: 1, levels: [[0, 2, 3], []int{}] },
		contracts.CsrGraphNodeSpec{ id: 2, levels: [[0, 1, 4], []int{}] },
		contracts.CsrGraphNodeSpec{ id: 3, levels: [[1, 4], [0]] },
		contracts.CsrGraphNodeSpec{ id: 4, levels: [[2, 3], []int{}] },
	]
	sg := build_pruned_csr_graph(search_specs, 0, 4) or { panic(err) }
	embed_fn := fn (ids []int, raw_passages [][]u8) ![][]f32 {
		mut out := [][]f32{cap: ids.len}
		for i, id in ids {
			assert raw_passages[i].len > 0
			match id {
				0 { out << [f32(10.0), 0.0, 0.0, 0.0] }
				1 { out << [f32(5.0), 5.0, 0.0, 0.0] }
				2 { out << [f32(0.0), 10.0, 0.0, 0.0] }
				3 { out << [f32(0.0), 1.0, 5.0, 2.0] }
				4 { out << [f32(0.0), 0.0, 0.0, 20.0] }
				else { return error('unknown id') }
			}
		}
		return out
	}
	hits, stats := beam_search_on_demand(&sg, &pmap, [f32(0.0), 0.0, 0.0, 3.0], contracts.BeamSearchConfig{
		top_k:           2
		ef_search:       4
		batch_size:      2
		enforce_l2_norm: true
	}, embed_fn) or { panic(err) }
	assert hits.len == 2
	assert hits[0].passage_id == 4
	assert csr_approx_eq(hits[0].distance, 0.0, 1e-6)
	assert stats.recomputed_nodes == 5
	assert stats.fallback_timeouts == 0

	timeout_fn := fn (ids []int, raw_passages [][]u8) ![][]f32 {
		return error('rpc timeout')
	}
	t_hits, t_stats := beam_search_on_demand(&sg, &pmap, [f32(0.0), 0.0, 0.0, 1.0], contracts.BeamSearchConfig{
		top_k:                 2
		ef_search:             4
		batch_size:            2
		timeout_fallback_dist: 1e9
		enforce_l2_norm:       true
	}, timeout_fn) or { panic(err) }
	assert t_hits.len >= 1
	assert csr_approx_eq(t_hits[0].distance, 1e9, 1e-3)
	assert t_stats.fallback_timeouts > 0
}
