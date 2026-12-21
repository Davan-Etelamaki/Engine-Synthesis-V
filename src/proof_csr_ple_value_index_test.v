// Scope: Graph partitioning, value-block indexing, trellis manifests, and PLE bounce planning.
// Targets: pruned CSR serialization, LDG relayout, on-demand beam search, hugepage planner, and radix milestones.
// Invariants: stripped self-loops/duplicates, >90% dense savings, and zero cross-block edges on identity order.
module main

import kv
import loader
import math
import storage

fn approx_eq_f64(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

// ============================================================================
// 1. Embedding-Pruned CSR Proximity Graph + Serialization + Negative Controls
// ============================================================================

fn test_proof_pruned_csr_graph_and_serialization() {
	// Build a 6-node 2-level graph with -1 padding slots and duplicate/self-loop entries.
	specs := [
		storage.CsrGraphNodeSpec{
			id:     0
			levels: [[1, 2, -1, 0, 1], [3, -1]]
		},
		storage.CsrGraphNodeSpec{
			id:     1
			levels: [[0, 2, 3, -1], []int{}]
		},
		storage.CsrGraphNodeSpec{
			id:     2
			levels: [[0, 1, 4, -1], []int{}]
		},
		storage.CsrGraphNodeSpec{
			id:     3
			levels: [[1, 4, 5, -1], [0, -1]]
		},
		storage.CsrGraphNodeSpec{
			id:     4
			levels: [[2, 3, 5, -1], []int{}]
		},
		storage.CsrGraphNodeSpec{
			id:     5
			levels: [[3, 4, -1], []int{}]
		},
	]
	g := storage.build_pruned_csr_graph(specs, 0, 768) or { panic(err) }
	assert g.num_nodes == 6
	assert g.max_level == 1
	assert g.entry_node == 0
	assert g.embeddings_pruned

	// Verify -1 padding, self-loop (0), and duplicate (1) were stripped.
	n0_l0 := g.node_neighbors(0, 0) or { panic(err) }
	assert n0_l0 == [1, 2]
	n0_l1 := g.node_neighbors(0, 1) or { panic(err) }
	assert n0_l1 == [3]
	n1_l2 := g.node_neighbors(1, 2) or { panic(err) }
	assert n1_l2.len == 0

	// Serialize with NULL FourCC and deserialize back identically.
	raw := g.serialize_pruned_bytes()
	assert raw[0..8].bytestr() == storage.csr_graph_magic
	assert raw[8..12].bytestr() == storage.csr_embedding_null_fourcc
	g2 := storage.deserialize_pruned_csr_graph(raw) or { panic(err) }
	assert g2.num_nodes == g.num_nodes
	assert g2.node_offsets == g.node_offsets
	assert g2.level_ptr == g.level_ptr
	assert g2.neighbors == g.neighbors

	// Verify >90% storage savings vs dense float32 vectors at dim=768.
	savings := g.storage_savings_ratio(4)
	assert savings > 0.90

	// Negative-control sabotage arm 1: flip a payload byte -> CRC32C must reject.
	mut bad_crc := raw.clone()
	bad_crc[raw.len - 8] ^= u8(0x01)
	mut crc_rejected := false
	storage.deserialize_pruned_csr_graph(bad_crc) or { crc_rejected = true }
	assert crc_rejected

	// Negative-control sabotage arm 2: replace NULL FourCC with DENS -> must reject.
	mut bad_fourcc := raw.clone()
	bad_fourcc[8] = `D`
	bad_fourcc[9] = `E`
	bad_fourcc[10] = `N`
	bad_fourcc[11] = `S`
	mut fourcc_rejected := false
	storage.deserialize_pruned_csr_graph(bad_fourcc) or { fourcc_rejected = true }
	assert fourcc_rejected

	// Negative-control sabotage arm 3: invalid entry_node or out-of-range neighbor.
	mut bad_entry := false
	storage.build_pruned_csr_graph(specs, 99, 768) or { bad_entry = true }
	assert bad_entry

	mut bad_nb_lookup := false
	g.node_neighbors(99, 0) or { bad_nb_lookup = true }
	assert bad_nb_lookup
}

// ============================================================================
// 2. LDG Block-Aligned Node Relayout + Cut-Edge Reduction Proof
// ============================================================================

fn test_proof_ldg_partition_and_block_relayout() {
	// Construct two disjoint 4-node cliques whose initial IDs are interleaved across blocks:
	// Clique A = {0, 2, 4, 6}, Clique B = {1, 3, 5, 7}.
	// With 4 nodes per block (block_size=256, node_record=64), initial blocks {0,1,2,3} and {4,5,6,7}
	// split every clique in half (high cross-block cut). LDG relayout must co-locate cliques -> 0 cuts.
	specs := [
		storage.CsrGraphNodeSpec{
			id:     0
			levels: [[2, 4, 6]]
		},
		storage.CsrGraphNodeSpec{
			id:     1
			levels: [[3, 5, 7]]
		},
		storage.CsrGraphNodeSpec{
			id:     2
			levels: [[0, 4, 6]]
		},
		storage.CsrGraphNodeSpec{
			id:     3
			levels: [[1, 5, 7]]
		},
		storage.CsrGraphNodeSpec{
			id:     4
			levels: [[0, 2, 6]]
		},
		storage.CsrGraphNodeSpec{
			id:     5
			levels: [[1, 3, 7]]
		},
		storage.CsrGraphNodeSpec{
			id:     6
			levels: [[0, 2, 4]]
		},
		storage.CsrGraphNodeSpec{
			id:     7
			levels: [[1, 3, 5]]
		},
	]
	g := storage.build_pruned_csr_graph(specs, 0, 16) or { panic(err) }

	// Baseline identity cut count > 0.
	ident_cut := storage.count_cross_block_edges(&g, 4, [0, 1, 2, 3, 4, 5, 6, 7]) or {
		panic(err)
	}
	assert ident_cut == 16

	cfg := storage.LdgPartitionConfig{
		block_size_bytes:  256
		node_record_bytes: 64
		passes:            10
		balance_penalty:   1.0
	}
	relayout_g, res := storage.ldg_partition_and_relayout(&g, cfg) or { panic(err) }
	assert res.nodes_per_block == 4
	assert res.num_blocks == 2
	assert res.cut_edges_before == 16
	assert res.cut_edges_after == 0
	assert relayout_g.num_nodes == g.num_nodes

	// Verify relayout graph itself has 0 cross-block edges under identity order.
	relayout_cut := storage.count_cross_block_edges(&relayout_g, 4, [0, 1, 2, 3, 4, 5, 6, 7]) or {
		panic(err)
	}
	assert relayout_cut == 0

	// Negative-control sabotage arm: node_record_bytes > block_size_bytes must fail.
	mut bad_cfg := false
	storage.ldg_partition_and_relayout(&g, storage.LdgPartitionConfig{
		block_size_bytes:  32
		node_record_bytes: 64
		passes:            4
	}) or { bad_cfg = true }
	assert bad_cfg
}

// ============================================================================
// 3. Passage Byte-Offset Map + On-Demand Beam Search + Timeout Fallback
// ============================================================================

fn test_proof_passage_offset_map_and_ondemand_beam_search() {
	passages := [
		'p0:alpha'.bytes(),
		'p1:beta'.bytes(),
		'p2:gamma'.bytes(),
		'p3:delta'.bytes(),
		'p4:epsilon'.bytes(),
	]
	pmap := storage.build_passage_offset_map(passages)
	assert (pmap.read_passage_bytes(2) or { panic(err) }).bytestr() == 'p2:gamma'
	assert (pmap.read_passage_bytes(4) or { panic(err) }).bytestr() == 'p4:epsilon'

	// Negative-control: missing passage_id must fail.
	mut missing_passage := false
	pmap.read_passage_bytes(99) or { missing_passage = true }
	assert missing_passage

	// Verify L2 normalization parity and negative control on zero-norm vector.
	normed := storage.l2_normalize_vec([f32(3.0), 4.0, 0.0, 0.0]) or { panic(err) }
	assert approx_eq_f64(f64(normed[0]), 0.6, 1e-6)
	assert approx_eq_f64(f64(normed[1]), 0.8, 1e-6)

	mut zero_norm_err := false
	storage.l2_normalize_vec([f32(0.0), 0.0, 0.0, 0.0]) or { zero_norm_err = true }
	assert zero_norm_err

	// Build a 5-node 2-level proximity graph.
	specs := [
		storage.CsrGraphNodeSpec{
			id:     0
			levels: [[1, 2], [3]]
		},
		storage.CsrGraphNodeSpec{
			id:     1
			levels: [[0, 2, 3], []int{}]
		},
		storage.CsrGraphNodeSpec{
			id:     2
			levels: [[0, 1, 4], []int{}]
		},
		storage.CsrGraphNodeSpec{
			id:     3
			levels: [[1, 4], [0]]
		},
		storage.CsrGraphNodeSpec{
			id:     4
			levels: [[2, 3], []int{}]
		},
	]
	g := storage.build_pruned_csr_graph(specs, 0, 4) or { panic(err) }

	// Unnormalized deterministic passage embeddings (embed_fn reads raw passage bytes).
	// Target query points strongly along axis 3 -> passage 4 should win (cosine distance ~ 0).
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

	hits, stats := storage.beam_search_on_demand(&g, &pmap, [f32(0.0), 0.0, 0.0, 3.0], storage.BeamSearchConfig{
		top_k:           2
		ef_search:       4
		batch_size:      2
		enforce_l2_norm: true
	}, embed_fn) or { panic(err) }
	assert hits.len == 2
	assert hits[0].passage_id == 4
	assert approx_eq_f64(hits[0].distance, 0.0, 1e-6)
	assert stats.recomputed_batches >= 2
	assert stats.recomputed_nodes == 5
	assert stats.fallback_timeouts == 0

	// Negative-control sabotage arm: simulated embedder timeout -> safe 1e9 fallback distance (no crash/NaN).
	timeout_fn := fn (ids []int, raw_passages [][]u8) ![][]f32 {
		return error('rpc timeout')
	}
	t_hits, t_stats := storage.beam_search_on_demand(&g, &pmap, [f32(0.0), 0.0, 0.0, 1.0], storage.BeamSearchConfig{
		top_k:                 2
		ef_search:             4
		batch_size:            2
		timeout_fallback_dist: 1e9
		enforce_l2_norm:       true
	}, timeout_fn) or { panic(err) }
	assert t_hits.len >= 1
	assert approx_eq_f64(t_hits[0].distance, 1e9, 1e-3)
	assert t_stats.fallback_timeouts > 0
}

// ============================================================================
// 4. Trellis v4 Manifest, Scale-Overlay Validation & Per-Expert Codebooks
// ============================================================================

fn test_proof_trellis_v4_manifest_and_overlays() {
	// Standard IEEE CRC32 check vector: CRC32("123456789") == 0xCBF43926.
	assert loader.trellis_crc32_ieee('123456789'.bytes()) == u32(0xcbf43926)

	base_crcs := {
		'layer0.q_proj.suh': u32(0x11223344)
		'layer0.mlp.norm':   u32(0x55667788)
	}
	mut hdr := loader.TrellisManifestHeader{
		format_version:          4
		required_min_engine_ver: 2
		rotation_groups:         {
			'layer0.q_proj':    .attn_in
			'layer0.k_proj':    .attn_in
			'layer0.v_proj':    .attn_in
			'layer0.gate_proj': .mlp_in
			'layer0.up_proj':   .mlp_in
		}
		expert_codebooks:        [u8(1), 2, 3, 4, 5, 2]
		overlays:                [
			loader.TrellisTensorOverlay{
				name:       'layer0.q_proj.suh'
				kind:       .side_vector
				values:     [f32(1.0), -1.0, 0.5, 0.25]
				base_crc32: u32(0x11223344)
			},
			loader.TrellisTensorOverlay{
				name:       'layer0.mlp.norm'
				kind:       .norm
				values:     [f32(0.98), 1.02]
				base_crc32: u32(0x55667788)
			},
		]
		manifest_crc32:          0
	}
	valid_crc := loader.compute_trellis_manifest_crc32(&hdr)
	valid_hdr := loader.TrellisManifestHeader{
		...hdr
		manifest_crc32: valid_crc
	}

	loader.validate_trellis_v4_manifest(&valid_hdr, 2, base_crcs, 5) or { panic(err) }
	assert (loader.lookup_expert_codebook(&valid_hdr, 3) or { panic(err) }) == u8(4)
	assert loader.share_input_rotation(&valid_hdr, 'layer0.q_proj', 'layer0.k_proj')
	assert loader.share_input_rotation(&valid_hdr, 'layer0.gate_proj', 'layer0.up_proj')
	assert !loader.share_input_rotation(&valid_hdr, 'layer0.q_proj', 'layer0.gate_proj')

	// Negative-control sabotage arm 1: NaN overlay value -> rejected.
	nan_val := f32(math.nan())
	mut nan_hdr := loader.TrellisManifestHeader{
		...valid_hdr
		overlays: [
			loader.TrellisTensorOverlay{
				name:       'layer0.q_proj.suh'
				kind:       .scale
				values:     [f32(1.0), nan_val]
				base_crc32: u32(0x11223344)
			},
		]
	}
	nan_hdr = loader.TrellisManifestHeader{
		...nan_hdr
		manifest_crc32: loader.compute_trellis_manifest_crc32(&nan_hdr)
	}
	mut nan_rejected := false
	loader.validate_trellis_v4_manifest(&nan_hdr, 2, base_crcs, 5) or { nan_rejected = true }
	assert nan_rejected

	// Negative-control sabotage arm 2: +Inf overlay value -> rejected.
	inf_val := f32(math.inf(1))
	mut inf_hdr := loader.TrellisManifestHeader{
		...valid_hdr
		overlays: [
			loader.TrellisTensorOverlay{
				name:       'layer0.q_proj.suh'
				kind:       .scale
				values:     [f32(1.0), inf_val]
				base_crc32: u32(0x11223344)
			},
		]
	}
	inf_hdr = loader.TrellisManifestHeader{
		...inf_hdr
		manifest_crc32: loader.compute_trellis_manifest_crc32(&inf_hdr)
	}
	mut inf_rejected := false
	loader.validate_trellis_v4_manifest(&inf_hdr, 2, base_crcs, 5) or { inf_rejected = true }
	assert inf_rejected

	// Negative-control sabotage arm 3: discrete_code override -> strictly forbidden.
	mut code_hdr := loader.TrellisManifestHeader{
		...valid_hdr
		overlays: [
			loader.TrellisTensorOverlay{
				name:       'layer0.q_proj.suh'
				kind:       .discrete_code
				values:     [f32(1.0)]
				base_crc32: u32(0x11223344)
			},
		]
	}
	code_hdr = loader.TrellisManifestHeader{
		...code_hdr
		manifest_crc32: loader.compute_trellis_manifest_crc32(&code_hdr)
	}
	mut discrete_rejected := false
	loader.validate_trellis_v4_manifest(&code_hdr, 2, base_crcs, 5) or { discrete_rejected = true }
	assert discrete_rejected

	// Negative-control sabotage arm 4: bad manifest CRC32 -> rejected.
	bad_crc_hdr := loader.TrellisManifestHeader{
		...valid_hdr
		manifest_crc32: valid_hdr.manifest_crc32 ^ u32(1)
	}
	mut bad_crc_rejected := false
	loader.validate_trellis_v4_manifest(&bad_crc_hdr, 2, base_crcs, 5) or {
		bad_crc_rejected = true
	}
	assert bad_crc_rejected

	// Negative-control sabotage arm 5: base tensor CRC mismatch, low engine version, OOB codebook.
	mut base_mismatch := false
	loader.validate_trellis_v4_manifest(&valid_hdr, 2, {
		'layer0.q_proj.suh': u32(0xdeadbeef)
		'layer0.mlp.norm':   u32(0x55667788)
	}, 5) or { base_mismatch = true }
	assert base_mismatch

	mut ver_rejected := false
	loader.validate_trellis_v4_manifest(&valid_hdr, 1, base_crcs, 5) or { ver_rejected = true }
	assert ver_rejected

	mut cb_oob := false
	loader.lookup_expert_codebook(&valid_hdr, 99) or { cb_oob = true }
	assert cb_oob
}

// ============================================================================
// 5. Hugepage mmap PLE 4-Thread Gather Planner + DirectBounce Fallback
// ============================================================================

fn test_proof_ple_hugepage_and_direct_bounce_planner() {
	// Headroom clamp: clamp(RAM/8, 1 GiB, 4 GiB).
	gib := loader.ple_gib_bytes
	assert loader.compute_ple_ram_headroom_threshold(4 * gib) == 1 * gib
	assert loader.compute_ple_ram_headroom_threshold(16 * gib) == 2 * gib
	assert loader.compute_ple_ram_headroom_threshold(128 * gib) == 4 * gib

	tokens := [u32(7), 0, 15, 3, 12, 5, 1, 9, 14, 2]
	// Abundant RAM -> hugepage_mmap with 0 VRAM, 4 threads, layer-0 overlap.
	plan_hp := loader.plan_ple_gather(loader.PlePlannerConfig{
		total_host_ram_bytes: 64 * gib
		avail_host_ram_bytes: 32 * gib
		ple_shard_bytes:      11 * gib
		row_bytes:            512
		num_threads:          4
	}, tokens) or { panic(err) }
	assert plan_hp.mode == .hugepage_mmap
	assert plan_hp.alignment_bytes == 2 * 1024 * 1024
	assert plan_hp.mapped_vram_bytes == 0
	assert plan_hp.overlap_behind_layer0
	assert plan_hp.ranges.len == 4
	assert plan_hp.ranges[0].start_idx == 0
	assert plan_hp.ranges[3].end_idx == tokens.len

	// Low-RAM host -> DirectBounce 4K-aligned fallback.
	plan_db := loader.plan_ple_gather(loader.PlePlannerConfig{
		total_host_ram_bytes: 16 * gib
		avail_host_ram_bytes: 1 * gib
		ple_shard_bytes:      11 * gib
		row_bytes:            512
		num_threads:          4
	}, tokens) or { panic(err) }
	assert plan_db.mode == .direct_bounce_4k
	assert plan_db.alignment_bytes == 4096
	assert plan_db.mapped_vram_bytes == 0
	assert plan_db.ranges.len == 4

	// Create synthetic 16-row shard (16 * 512 = 8192 bytes) and verify bit-exact parity
	// between hugepage_mmap and direct_bounce_4k execution.
	mut shard := []u8{len: 16 * 512}
	for row := 0; row < 16; row++ {
		for col := 0; col < 512; col++ {
			shard[row * 512 + col] = u8((row * 31 + col * 7) & 0xff)
		}
	}
	out_hp := loader.execute_ple_gather_cpu(shard, tokens, 512, &plan_hp) or { panic(err) }
	out_db := loader.execute_ple_gather_cpu(shard, tokens, 512, &plan_db) or { panic(err) }
	assert out_hp.len == tokens.len * 512
	assert out_hp == out_db
	// Verify first gathered token (token_id=7) matches row 7 verbatim.
	assert out_hp[0..512] == shard[7 * 512..8 * 512]

	// Negative-control sabotage arm: out-of-bounds token_id -> error.
	mut oob_tok := false
	loader.execute_ple_gather_cpu(shard, [u32(99)], 512, &loader.PleGatherPlan{
		mode:            .direct_bounce_4k
		alignment_bytes: 4096
		ranges:          [
			loader.PleThreadRange{
				thread_id: 0
				start_idx: 0
				end_idx:   1
				byte_span: 512
			},
		]
	}) or { oob_tok = true }
	assert oob_tok
}

// ============================================================================
// 6. ValueBlockIndex (Standardized Cross-Layer V-Similarity + Right-Neighbor)
// ============================================================================

fn test_proof_value_block_index_and_right_neighbor_expansion() {
	mut idx := kv.new_value_block_index(kv.ValueBlockIndexConfig{
		num_layers: 2
		head_dim:   4
		block_size: 4
		eps:        1e-6
	}) or { panic(err) }

	// Populate 4 blocks (16 tokens):
	// Block 0: background [1,0,0,0]
	// Block 1: target fact [0,0,10,0] at token 5 (with split continuation in Block 2)
	// Block 2: continuation [0,1,0,0]
	// Block 3: background [0,0,0,1]
	for pos := 0; pos < 16; pos++ {
		b := pos / 4
		mut v0 := [f32(1.0), 0.0, 0.0, 0.0]
		mut v1 := [f32(1.0), 0.0, 0.0, 0.0]
		if pos == 5 {
			v0 = [f32(0.0), 0.0, 10.0, 0.0]
			v1 = [f32(0.0), 0.0, 10.0, 0.0]
		} else if b == 2 {
			v0 = [f32(0.0), 2.0, 0.0, 0.0]
			v1 = [f32(0.0), 2.0, 0.0, 0.0]
		} else if b == 3 {
			v0 = [f32(0.0), 0.0, 0.0, 2.0]
			v1 = [f32(0.0), 0.0, 0.0, 2.0]
		}
		idx.add_token_values(pos, [v0, v1]) or { panic(err) }
	}

	mean0, inv_sd0 := idx.running_stats(0) or { panic(err) }
	assert mean0.len == 4
	assert inv_sd0.len == 4
	assert mean0[2] > 0.5 && inv_sd0[2] > 0.0

	// Query matching token 5's V-signature with top_k=1 and right-neighbor expansion enabled.
	q := [
		[[f32(0.0), 0.0, 10.0, 0.0], [f32(0.0), 0.0, 10.0, 0.0]],
	]
	no_exp := idx.query_blocks(q, 1, false) or { panic(err) }
	assert no_exp.len == 1
	assert no_exp[0].block_id == 1
	assert !no_exp[0].is_right_neighbor
	assert no_exp[0].score > 1.0

	with_exp := idx.query_blocks(q, 1, true) or { panic(err) }
	assert with_exp.len == 2
	assert with_exp[0].block_id == 1
	assert !with_exp[0].is_right_neighbor
	assert with_exp[1].block_id == 2
	assert with_exp[1].is_right_neighbor

	// Negative-control sabotage arms: NaN input and wrong layer count must fail.
	mut bad_nan := false
	idx.add_token_values(16, [[f32(math.nan()), 0.0, 0.0, 0.0], [f32(0.0), 0.0, 0.0, 0.0]]) or {
		bad_nan = true
	}
	assert bad_nan

	mut bad_layer_query := false
	idx.query_blocks([[[f32(1.0), 0.0, 0.0, 0.0]]], 1, true) or { bad_layer_query = true }
	assert bad_layer_query
}

// ============================================================================
// 7. Seekable GDN Radix Milestone Table (O(log N) Seek + Corruption Guard)
// ============================================================================

fn test_proof_gdn_radix_milestone_table() {
	mut tbl := kv.new_gdn_radix_milestone_table(4, 8, 64) or { panic(err) }

	// Insert 128 milestones (positions 0, 64, 128, ..., 8128).
	for i := 0; i < 128; i++ {
		pos := i * 64
		conv := [f32(i), f32(i) * 0.5, -1.0, 2.0]
		rec := [f32(i) * 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, f32(pos)]
		tbl.record_milestone(pos, u64(0xa0000000) + u64(pos), conv, rec) or { panic(err) }
	}
	assert tbl.checkpoints.len == 128

	// O(log 128) <= 8 binary search probes to seek target_pos = 5000 -> milestone 4992 (replay=8).
	res := tbl.seek_nearest_prior(5000) or { panic(err) }
	assert res.found
	assert res.milestone_pos == 4992
	assert res.replay_tokens == 8
	assert res.binary_search_steps <= 8
	assert res.checkpoint.state_checksum == kv.gdn_checkpoint_checksum(res.checkpoint.conv_state,
		res.checkpoint.recurrent_state)

	// Branch-aware radix seek: suffix diverges after pos=1024 -> must fall back to pos=1024.
	branch_hashes := {
		0:    u64(0xa0000000) + 0
		64:   u64(0xa0000000) + 64
		1024: u64(0xa0000000) + 1024
		1088: u64(0xdeadbeef) // diverged branch hash
		1152: u64(0xdeadc0de) // diverged branch hash
	}
	bres := tbl.seek_branch_milestone(1200, branch_hashes) or { panic(err) }
	assert bres.found
	assert bres.milestone_pos == 1024
	assert bres.replay_tokens == 176

	// Prune milestones after pos=4096 (rollback).
	removed := tbl.prune_after(4096)
	assert removed == 63
	assert tbl.checkpoints.len == 65
	assert tbl.checkpoints[tbl.checkpoints.len - 1].token_pos == 4096

	// Negative-control sabotage arm: corrupt stored recurrent_state -> seek must detect checksum mismatch.
	mut bad_rec := tbl.checkpoints[10].recurrent_state.clone()
	bad_rec[0] = 99999.0
	tbl.checkpoints[10] = kv.GdnMilestoneCheckpoint{
		...tbl.checkpoints[10]
		recurrent_state: bad_rec
	}
	mut corrupt_caught := false
	tbl.seek_nearest_prior(10 * 64 + 5) or { corrupt_caught = true }
	assert corrupt_caught

	// Negative-control sabotage arm: wrong state length -> record_milestone must reject.
	mut bad_len := false
	tbl.record_milestone(9000, u64(1), [f32(1.0)], [f32(1.0)]) or { bad_len = true }
	assert bad_len
}
