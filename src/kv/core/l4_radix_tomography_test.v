// Scope: Unit tests for 256-bit chained SHA-256 radix keys, 160-byte cold-node frame header,
//        find_nearest_recurrent_ancestor rollback, staggered refresh phases, and tomography compiler.
// Targets: compute_radix_root_key_sha256, compute_radix_block_key_sha256, encode/decode_radix_frame_header,
//          export/validate_node_frame_header, find_nearest_recurrent_ancestor,
//          compute_staggered_refresh_phase, should_refresh_layer_at_step, compile_tomography_slot_budget.
// Invariants: Exact 160-byte framing with fail-closed validation; full 32-byte key sensitivity
//             enforced on insert/match; cycle-safe ancestor walk; exact slot-budget conservation.
module core

import kv.alloc
import kv.codecs
import math

fn test_radix_sha256_keys_and_160b_frame_header_roundtrip() {
	mut fp := [32]u8{}
	mut schema := [32]u8{}
	for i := 0; i < 32; i++ {
		fp[i] = u8(i + 1)
		schema[i] = u8(0xa0 + i)
	}
	root_a := compute_radix_root_key_sha256(codecs.radix_frame_fmt_ver, 32, fp, schema, 'nvfp4', '')
	root_b := compute_radix_root_key_sha256(codecs.radix_frame_fmt_ver, 32, fp, schema, 'fp16', '')
	root_c := compute_radix_root_key_sha256(codecs.radix_frame_fmt_ver, 32, fp, schema, 'nvfp4', 'lora_1')
	root_d := compute_radix_root_key_sha256(codecs.radix_frame_fmt_ver, 16, fp, schema, 'nvfp4', '')
	assert root_a != root_b
	assert root_a != root_c
	assert root_a != root_d

	k1 := compute_radix_block_key_sha256(root_a, 4, [u32(1), 2, 3, 4], codecs.radix_flag_has_index, 0)
	k2 := compute_radix_block_key_sha256(root_a, 4, [u32(1), 2, 3, 4], codecs.radix_flag_has_recurrent, 0)
	k3 := compute_radix_block_key_sha256(root_a, 4, [u32(1), 2, 3, 4], codecs.radix_flag_has_index, 1)
	assert k1 != k2
	assert k1 != k3

	hdr := codecs.RadixFrameHeader{
		fmt_ver:         codecs.radix_frame_fmt_ver
		page_tokens:     16
		n_tokens:        16
		flags:           codecs.radix_flag_has_index | codecs.radix_flag_has_recurrent
		depth_pages:     3
		prefix_tokens:   48
		kv_bytes:        4096
		index_bytes:     512
		recurrent_bytes: 1024
		reserved:        0
		node_key:        k1
		parent_key:      root_a
		payload_sha256:  k2
	}
	raw := codecs.encode_radix_frame_header(hdr) or { panic(err.msg()) }
	assert raw.len == codecs.radix_frame_header_bytes
	dec := codecs.decode_radix_frame_header(raw[..]) or { panic(err.msg()) }
	assert dec.fmt_ver == hdr.fmt_ver
	assert dec.page_tokens == 16
	assert dec.n_tokens == 16
	assert dec.flags == hdr.flags
	assert dec.kv_bytes == 4096
	assert dec.index_bytes == 512
	assert dec.recurrent_bytes == 1024
	assert dec.node_key == k1
	assert dec.parent_key == root_a
	assert dec.payload_sha256 == k2

	// Fail-closed checks: bad fmt_ver, short header, bad magic, non-zero reserved/padding, overflow.
	if _ := codecs.encode_radix_frame_header(codecs.RadixFrameHeader{
		fmt_ver:     codecs.radix_frame_fmt_ver + 1
		page_tokens: 16
		n_tokens:    16
	}) {
		assert false, 'unsupported fmt_ver must fail'
	}
	if _ := codecs.decode_radix_frame_header(raw[..10]) {
		assert false, 'short header must fail'
	}
	mut bad_magic := raw.clone()
	bad_magic[0] = u8(`X`)
	if _ := codecs.decode_radix_frame_header(bad_magic[..]) {
		assert false, 'bad magic must fail'
	}
	mut bad_res := raw.clone()
	bad_res[56] = u8(1)
	if _ := codecs.decode_radix_frame_header(bad_res[..]) {
		assert false, 'non-zero reserved must fail'
	}
	mut bad_pad := raw.clone()
	bad_pad[29] = u8(0x01)
	if _ := codecs.decode_radix_frame_header(bad_pad[..]) {
		assert false, 'non-zero padding bytes 28..32 must fail'
	}
	if _ := codecs.encode_radix_frame_header(codecs.RadixFrameHeader{
		page_tokens: 16
		n_tokens:    16
		kv_bytes:    max_u64
		index_bytes: 1
	}) {
		assert false, 'overflow byte sum must fail'
	}
}

fn test_radix_root_page_size_key_enforcement_and_frame_export() {
	mut rt := new_radix_tree()
	assert rt.page_tokens == 0
	toks := [u32(10), 11, 12, 13, 14, 15, 16, 17]
	nidx := rt.insert_prefix_with_state(toks, [0, 1], 4, 9, 0)
	assert nidx == 2
	assert rt.page_tokens == 4
	expected_root := compute_radix_root_key_sha256(codecs.radix_frame_fmt_ver, 4, [32]u8{}, [32]u8{},
		'', '')
	assert rt.nodes[0].key_sha256 == expected_root

	// Export and validate cold-node frame header bound to live node chain.
	mut pay_sha := [32]u8{}
	pay_sha[0] = u8(0x5a)
	encoded := rt.export_node_frame_header(nidx, 4, 2048, 0, 512, pay_sha) or { panic(err.msg()) }
	decoded := rt.validate_node_frame_header(nidx, encoded[..]) or { panic(err.msg()) }
	assert decoded.depth_pages == 2
	assert decoded.prefix_tokens == 8
	assert (decoded.flags & codecs.radix_flag_has_recurrent) != 0
	assert decoded.node_key == rt.nodes[nidx].key_sha256
	assert decoded.parent_key == rt.nodes[1].key_sha256
	assert decoded.payload_sha256 == pay_sha

	mut bad_key := encoded.clone()
	bad_key[64] ^= u8(0xff)
	if _ := rt.validate_node_frame_header(nidx, bad_key[..]) {
		assert false, 'tampered node_key must fail validation'
	}

	// HostChatsPool cold-frame round-trip + payload tamper rejection.
	mut pool := alloc.new_host_chats_pool(1)
	kv_pay := [u8(1), 2, 3, 4]
	idx_pay := [u8(5), 6]
	rec_pay := [u8(7), 8, 9]
	put_radix_cold_frame(mut pool, 'cold_1', &rt, nidx, 4, kv_pay, idx_pay, rec_pay) or {
		panic(err.msg())
	}
	got_frame := get_radix_cold_frame(mut pool, 'cold_1', &rt, nidx) or { panic(err.msg()) }
	assert got_frame.kv_bytes == kv_pay
	assert got_frame.index_bytes == idx_pay
	assert got_frame.recurrent_bytes == rec_pay
	assert pool.hits == 1
	orig_snap := pool.chats['cold_1'] or { panic('missing cold_1 snapshot') }
	mut tampered_state := orig_snap.gdn_state_bytes.clone()
	tampered_state[codecs.radix_frame_header_bytes] ^= u8(0xff)
	pool.chats['cold_1'] = alloc.ChatStateSnapshot{
		...orig_snap
		gdn_state_bytes: tampered_state
	}
	if _ := get_radix_cold_frame(mut pool, 'cold_1', &rt, nidx) {
		assert false, 'tampered cold-frame payload must fail SHA-256 verification'
	}

	// Corrupting node key_sha256 causes match and insert collision checks to fail closed.
	rt.nodes[1].key_sha256[0] ^= u8(0x01)
	assert rt.match_prefix_vram_only(toks, 4).matched_tokens == 0
	keys := [u64(10), 11, 12, 13, 14, 15, 16, 17]
	assert rt.match_prefix_with_keys_u64(keys, 4).matched_tokens == 0
	bad_ins, _ := rt.insert_prefix_with_keys_u64_tracked(toks, keys, [2, 3], 4, -1, 0)
	assert bad_ins == -1
}

fn test_find_nearest_recurrent_ancestor_and_cycle_guard() {
	mut rt := new_radix_tree()
	rt.nodes << RadixNode{
		parent:            0
		tokens:            [u32(10), 11]
		gdn_checkpoint_id: 7
		alive:             true
	}
	rt.nodes << RadixNode{
		parent:            1
		tokens:            [u32(12), 13]
		gdn_checkpoint_id: -1
		alive:             true
	}
	rt.nodes << RadixNode{
		parent:            2
		tokens:            [u32(14), 15]
		gdn_checkpoint_id: -1
		alive:             true
	}
	res := rt.find_nearest_recurrent_ancestor(3) or { panic('expected ancestor 1') }
	assert res.ancestor_idx == 1
	assert res.gdn_checkpoint_id == 7
	assert res.gap_node_indices == [2, 3]
	assert res.gap_tokens == 4

	// Inject cycle on nodes 2 <-> 3 with no checkpoint: must terminate returning none.
	rt.nodes[1].gdn_checkpoint_id = -1
	rt.nodes[2].parent = 3
	rt.nodes[3].parent = 2
	assert rt.find_nearest_recurrent_ancestor(3) == none
}

fn test_staggered_refresh_and_tomography_slot_budget() {
	num_layers := 16
	interval := 8
	mut per_phase := []int{len: interval}
	for l := 0; l < num_layers; l++ {
		p := codecs.compute_staggered_refresh_phase(l, num_layers, interval)
		assert p >= 0 && p < interval
		assert codecs.should_refresh_layer_at_step(l, num_layers, p, interval)
		assert !codecs.should_refresh_layer_at_step(l, num_layers, (p + 1) % interval, interval)
		per_phase[p]++
	}
	for cnt in per_phase {
		assert cnt == 2
	}
	assert !codecs.should_refresh_layer_at_step(0, 0, 0, interval)

	mut rt := new_radix_tree()
	rt.refresh_interval = 8
	assert rt.should_refresh_layer(2, 16, 1)
	assert !rt.should_refresh_layer(2, 16, 2)

	samples := [
		codecs.KvGroupTomographySample{
			layer_idx:           0
			kv_group:            0
			retrieval_mass:      0.5
			residual_excess_err: 0.2
			min_slots:           2
		},
		codecs.KvGroupTomographySample{
			layer_idx:           0
			kv_group:            1
			retrieval_mass:      0.2
			residual_excess_err: 0.0
			min_slots:           1
		},
		codecs.KvGroupTomographySample{
			layer_idx:           1
			kv_group:            0
			retrieval_mass:      0.3
			residual_excess_err: 0.5
			min_slots:           2
		},
	]
	allocs := rt.configure_tomography_budget(samples, 25) or { panic(err.msg()) }
	mut sum := 0
	for i, a in allocs {
		assert a.slots >= samples[i].min_slots
		assert rt.lookup_tomography_slots(a.layer_idx, a.kv_group) == a.slots
		sum += a.slots
	}
	assert sum == 25
	assert allocs[0].slots > allocs[1].slots
	assert rt.lookup_tomography_slots(99, 99) == 0

	rt.set_cache_salt(u64(42), 'lora_a', 'nvfp4')
	assert rt.lookup_tomography_slots(0, 0) == 0

	// Non-finite sample and min_slots overflow must fail closed.
	if _ := codecs.compile_tomography_slot_budget([
		codecs.KvGroupTomographySample{
			retrieval_mass: math.nan()
		},
	], 8) {
		assert false, 'NaN tomography sample must fail'
	}
	if _ := codecs.compile_tomography_slot_budget([
		codecs.KvGroupTomographySample{
			min_slots: max_int
		},
		codecs.KvGroupTomographySample{
			min_slots: 1
		},
	], 8) {
		assert false, 'min_slots sum overflow must fail'
	}
}

fn test_h19_brewer_nash_tenant_hmac_radix_isolation() {
	tokens := [u32(101), 102, 103, 104, 105, 106, 107, 108]
	keys_u64 := [u64(101), 102, 103, 104, 105, 106, 107, 108]

	// Default single-tenant mode keeps root 0 and exact unkeyed backward compatibility.
	mut rt_default := new_radix_tree()
	assert rt_default.tenant_id == ''
	assert rt_default.salt_hash() == 0
	assert radix_secret_is_nonzero(rt_default.hmac_secret)
	def_leaf := rt_default.insert_prefix_with_state(tokens, [1, 2], 4, -1, 0)
	assert def_leaf > 0
	assert rt_default.active_root_idx() == 0
	def_hit := rt_default.match_prefix_full(tokens, 4)
	assert def_hit.matched_tokens == 8 && def_hit.page_ids == [1, 2]

	// Tenant A inserts the exact same token prefix: strictly disjoint root, salt, and keys.
	rt_default.tenant_id = 'tenant_a'
	assert rt_default.salt_hash() != 0
	assert rt_default.active_root_idx() == -1
	assert rt_default.match_prefix_full(tokens, 4).matched_tokens == 0
	assert rt_default.match_prefix_with_keys_u64(keys_u64, 4).matched_tokens == 0
	leaf_a := rt_default.insert_prefix_with_state(tokens, [10, 11], 4, 7, 0)
	assert leaf_a > 0
	root_a := rt_default.active_root_idx()
	assert root_a > 0
	salt_a := rt_default.salt_hash()
	root_key_a := rt_default.nodes[root_a].key_sha256
	assert root_key_a != rt_default.nodes[0].key_sha256
	hit_a := rt_default.match_prefix_full(tokens, 4)
	assert hit_a.matched_tokens == 8 && hit_a.page_ids == [10, 11]
	assert hit_a.gdn_checkpoint_id == 7
	access_a_before := rt_default.nodes[leaf_a].access_count
	last_a_before := rt_default.nodes[leaf_a].last_access

	// Named-tenant 1-block leaf depth matches default tenant depth (1).
	assert rt_default.node_depth(rt_default.nodes[leaf_a].parent) == 1
	rt_default.tenant_id = ''
	assert rt_default.node_depth(rt_default.nodes[def_leaf].parent) == 1
	rt_default.tenant_id = 'tenant_a'

	// Cold-frame header export/validate binds tenant A's HMAC-SHA256 root key.
	mut pay_sha := [32]u8{}
	pay_sha[0] = u8(0x33)
	hdr_a := rt_default.export_node_frame_header(leaf_a, 4, 512, 0, 128, pay_sha) or {
		panic(err.msg())
	}
	dec_a := rt_default.validate_node_frame_header(leaf_a, hdr_a[..]) or { panic(err.msg()) }
	assert dec_a.depth_pages == 2
	assert dec_a.prefix_tokens == 8

	// Cross-tenant cold-frame export/validate must fail closed (both default '' and tenant_b).
	rt_default.tenant_id = ''
	if _ := rt_default.export_node_frame_header(leaf_a, 4, 512, 0, 128, pay_sha) {
		assert false, 'default tenant must not export tenant_a cold frame'
	}
	if _ := rt_default.validate_node_frame_header(leaf_a, hdr_a[..]) {
		assert false, 'default tenant must not validate tenant_a cold frame'
	}
	rt_default.tenant_id = 'tenant_a'
	if _ := rt_default.export_node_frame_header(def_leaf, 4, 512, 0, 128, pay_sha) {
		assert false, 'tenant_a must not export default tenant cold frame'
	}

	// Tenant B probing the exact same tokens gets zero hits and does not touch tenant A's node.
	rt_default.tenant_id = 'tenant_b'
	salt_b := rt_default.salt_hash()
	assert salt_b != salt_a && salt_b != 0
	assert rt_default.active_root_idx() == -1
	assert rt_default.match_prefix_full(tokens, 4).matched_tokens == 0
	assert rt_default.match_prefix_with_keys_u64(keys_u64, 4).matched_tokens == 0
	assert rt_default.nodes[leaf_a].access_count == access_a_before
	assert rt_default.nodes[leaf_a].last_access == last_a_before
	if _ := rt_default.export_node_frame_header(leaf_a, 4, 512, 0, 128, pay_sha) {
		assert false, 'tenant_b must not export tenant_a cold frame'
	}
	if _ := rt_default.validate_node_frame_header(leaf_a, hdr_a[..]) {
		assert false, 'tenant_b must not validate tenant_a cold frame'
	}

	// Tenant B inserts the exact same tokens into its own disjoint root/pages without evicting tenant A.
	leaf_b := rt_default.insert_prefix_with_state(tokens, [20, 21], 4, 9, 0)
	assert leaf_b > 0 && leaf_b != leaf_a
	root_b := rt_default.active_root_idx()
	assert root_b > 0 && root_b != root_a
	if _ := rt_default.export_node_frame_header(leaf_a, 4, 512, 0, 128, pay_sha) {
		assert false, 'tenant_b with active root must not export tenant_a cold frame'
	}
	if _ := rt_default.validate_node_frame_header(leaf_a, hdr_a[..]) {
		assert false, 'tenant_b with active root must not validate tenant_a cold frame'
	}
	assert rt_default.nodes[root_b].key_sha256 != root_key_a
	assert rt_default.nodes[leaf_b].chained_hash != rt_default.nodes[leaf_a].chained_hash
	assert rt_default.nodes[leaf_b].block_hash != rt_default.nodes[leaf_a].block_hash
	assert rt_default.nodes[leaf_b].key_sha256 != rt_default.nodes[leaf_a].key_sha256
	hit_b := rt_default.match_prefix_full(tokens, 4)
	assert hit_b.matched_tokens == 8 && hit_b.page_ids == [20, 21]
	assert hit_b.gdn_checkpoint_id == 9

	// Tenant A and default single-tenant caches remain intact and completely isolated.
	rt_default.tenant_id = 'tenant_a'
	hit_a_again := rt_default.match_prefix_full(tokens, 4)
	assert hit_a_again.matched_tokens == 8 && hit_a_again.page_ids == [10, 11]
	assert hit_a_again.gdn_checkpoint_id == 7
	rt_default.tenant_id = ''
	def_hit_again := rt_default.match_prefix_full(tokens, 4)
	assert def_hit_again.matched_tokens == 8 && def_hit_again.page_ids == [1, 2]

	// Distinct instances with the SAME tenant_id have distinct per-instance CSPRNG HMAC secrets.
	mut rt_inst2 := new_radix_tree()
	assert rt_inst2.hmac_secret != rt_default.hmac_secret
	rt_inst2.tenant_id = 'tenant_a'
	assert rt_inst2.salt_hash() != salt_a
	assert rt_inst2.compute_current_root_key_sha256(4) != root_key_a
	// Boundary-collision test: 'tenant_a' + 'b' vs 'tenant_ab' + '' must differ.
	assert compute_radix_tenant_hmac(rt_default.hmac_secret, radix_tenant_root_domain, 'tenant_a',
		[u8(`b`)]) != compute_radix_tenant_hmac(rt_default.hmac_secret, radix_tenant_root_domain,
		'tenant_ab', []u8{})

	// Evicting tenant A's sole prefix cleanly releases its root so tenant B cannot alias it.
	mut rt_ev := new_radix_tree()
	rt_ev.portfolio_evict_enabled = false
	rt_ev.tenant_id = 'tenant_a'
	_ = rt_ev.insert_prefix_with_state([u32(1), 2, 3, 4], [50], 4, -1, 0)
	ev_root_a := rt_ev.active_root_idx()
	assert ev_root_a > 0
	ev_pids, _ := rt_ev.evict_lru_with_checkpoints(1)
	assert ev_pids == [50]
	assert rt_ev.tenant_roots.len == 0
	assert rt_ev.tenant_root_owners.len == 0
	assert rt_ev.active_root_idx() == -1
	rt_ev.tenant_id = 'tenant_b'
	_ = rt_ev.insert_prefix_with_state([u32(1), 2, 3, 4], [60], 4, -1, 0)
	ev_root_b := rt_ev.active_root_idx()
	assert ev_root_b > 0
	rt_ev.tenant_id = 'tenant_a'
	assert rt_ev.active_root_idx() == -1
	assert rt_ev.match_prefix_full([u32(1), 2, 3, 4], 4).matched_tokens == 0
	_ = rt_ev.insert_prefix_with_state([u32(1), 2, 3, 4], [70], 4, -1, 0)
	ev_root_a2 := rt_ev.active_root_idx()
	assert ev_root_a2 > 0 && ev_root_a2 != ev_root_b

	// Tampered root key_sha256 fails closed in both active_root_idx and ensure_active_root_idx.
	rt_ev.nodes[ev_root_a2].key_sha256[0] ^= u8(0x55)
	assert rt_ev.active_root_idx() == -1
	assert rt_ev.ensure_active_root_idx(4) == -1

	// set_cache_salt resets tenant roots cleanly while preserving tenant_id and CSPRNG secret.
	secret_before := rt_default.hmac_secret
	rt_default.tenant_id = 'tenant_a'
	rt_default.set_cache_salt(u64(0x9999), 'lora_t', 'nvfp4')
	assert rt_default.tenant_id == 'tenant_a'
	assert rt_default.hmac_secret == secret_before
	assert rt_default.tenant_roots.len == 0
	assert rt_default.tenant_root_owners.len == 0
	assert rt_default.match_prefix_full(tokens, 4).matched_tokens == 0
	assert rt_default.insert_prefix_with_state(tokens, [30, 31], 4, -1, 0) > 0
	assert rt_default.match_prefix_full(tokens, 4).page_ids == [30, 31]

	// Direct zero-secret struct fails closed before insert and auto-initializes on insert/match.
	mut rt_bare := RadixTree{
		tenant_id: 'tenant_c'
	}
	assert !radix_secret_is_nonzero(rt_bare.hmac_secret)
	assert rt_bare.active_root_idx() == -1
	assert rt_bare.insert_prefix_with_state(tokens, [40, 41], 4, -1, 0) > 0
	assert radix_secret_is_nonzero(rt_bare.hmac_secret)
	assert rt_bare.match_prefix_full(tokens, 4).page_ids == [40, 41]
}

fn test_h73_per_tenant_radix_node_quota_isolation_and_counts() {
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = false
	assert rt.tenant_node_quota == 0

	// Default single-tenant mode stays untracked for backward compatibility.
	assert rt.insert_prefix_with_state([u32(1), 2, 3, 4], [1], 4, -1, 0) > 0
	assert rt.tenant_node_counts.len == 0
	assert rt.node_tenant_slots.len == 0

	// Enforce hard per-tenant quota = 2 live non-root nodes per named tenant.
	rt.tenant_node_quota = 2
	rt.tenant_id = 'tenant_a'
	slot_a := rt.tenant_slot_key('tenant_a')
	slot_b := rt.tenant_slot_key('tenant_b')

	// Insert 1-block prefix -> count 1; cache hit does not increment or fail quota.
	assert rt.insert_prefix_with_state([u32(10), 11, 12, 13], [10], 4, -1, 0) > 0
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 1
	assert 'tenant_a' !in rt.tenant_node_counts
	assert rt.insert_prefix_with_state([u32(10), 11, 12, 13], [10], 4, -1, 0) > 0
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 1

	// Second distinct block fills tenant A quota (count == 2); third fails closed.
	assert rt.insert_prefix_with_state([u32(20), 21, 22, 23], [11], 4, -1, 0) > 0
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 2
	fail_idx, fail_pids := rt.insert_prefix_with_state_tracked([u32(30), 31, 32, 33], [12], 4, -1, 0)
	assert fail_idx == -1 && fail_pids.len == 0
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 2

	// Tenant A hitting quota cannot block or exhaust Tenant B's own quota.
	rt.tenant_id = 'tenant_b'
	// Zero-node tenant calling evict must never touch Tenant A.
	empty_ev, _ := rt.evict_lru_with_checkpoints(1)
	assert empty_ev.len == 0
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 2
	empty_gdsf := rt.evict_vram_gdsf(1, GdsfEvictConfig{})
	assert empty_gdsf.victims.len == 0
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 2

	assert rt.insert_prefix_with_state([u32(10), 11, 12, 13, 14, 15, 16, 17], [20, 21], 4, -1, 0) > 0
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 2
	assert 'tenant_b' !in rt.tenant_node_counts
	// Tenant B partial-prefix insert beyond quota fails closed without leaking count > 2.
	fail_b, fail_b_pids := rt.insert_prefix_with_state_tracked([u32(40), 41, 42, 43], [22], 4, -1, 0)
	assert fail_b == -1 && fail_b_pids.len == 0
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 2

	// Tenant-scoped compaction shrinks Tenant B count 2 -> 1 without touching Tenant A.
	comp := rt.compact_interior_checkpoints()
	assert comp.compacted_nodes == 1
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 2

	// Tenant B can now insert a new block up to quota = 2, then evict strictly its own nodes.
	// GDSF evicts the compacted 2-page node first (lower cost/size_pages), emitting 2 page victims
	// from 1 freed node and leaving node [50..53] (page 23) intact.
	assert rt.insert_prefix_with_state([u32(50), 51, 52, 53], [23], 4, -1, 0) > 0
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 2
	ev_b := rt.evict_vram_gdsf(1, GdsfEvictConfig{})
	assert ev_b.victims.len == 2
	assert ev_b.victims[0].node_idx == ev_b.victims[1].node_idx
	assert ev_b.victims[0].page_id == 20 && ev_b.victims[1].page_id == 21
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 2

	// Tenant A evicts its 2 nodes via LRU + portfolio; Tenant B remains completely untouched.
	rt.tenant_id = 'tenant_a'
	ev_a1, _ := rt.evict_lru_with_checkpoints(1)
	assert ev_a1.len == 1 && ev_a1[0] in [10, 11]
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 1
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
	ev_a2, _ := rt.evict_portfolio_with_checkpoints(1, u64(0), 4, u64(262144))
	assert ev_a2.len == 1 && ev_a2[0] in [10, 11] && ev_a2[0] != ev_a1[0]
	assert slot_a !in rt.tenant_node_counts
	assert rt.active_root_idx() == -1
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1

	// Re-insert for Tenant A after full eviction & root release tracks exact counts again.
	assert rt.insert_prefix_with_state([u32(60), 61, 62, 63], [30], 4, -1, 0) > 0
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 1
	// Multi-block insert that hits quota mid-prefix inserts only up to quota, returns tracked
	// pids, and does not attach gdn_checkpoint_id / photon_coarse_len to the incomplete prefix.
	part_idx, part_pids := rt.insert_prefix_with_state_tracked([u32(70), 71, 72, 73, 74, 75, 76,
		77],
		[31, 32], 4, 42, 8)
	assert part_idx == -1 && part_pids == [31]
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 2
	partial_hit := rt.match_prefix_full([u32(70), 71, 72, 73], 4)
	assert partial_hit.last_node_idx > 0
	assert rt.nodes[partial_hit.last_node_idx].gdn_checkpoint_id == -1
	assert rt.nodes[partial_hit.last_node_idx].photon_coarse_len == 0

	// Evicting all of Tenant A's nodes frees them and releases its root slot cleanly.
	ev_a_all, _ := rt.evict_lru_with_checkpoints(2)
	assert ev_a_all.len == 2
	assert slot_a !in rt.tenant_node_counts
	assert rt.active_root_idx() == -1
	assert rt.tenant_roots.len == 1 // Only Tenant B remains.

	// Verify Tenant B data survived all Tenant A pressure and eviction untouched.
	rt.tenant_id = 'tenant_b'
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
	hit_b := rt.match_prefix_full([u32(50), 51, 52, 53], 4)
	assert hit_b.matched_tokens == 4 && hit_b.page_ids == [23]

	// Direct release_tenant_root_idx rejects a non-empty root while live children exist.
	root_b := rt.active_root_idx()
	assert root_b > 0
	assert !rt.release_tenant_root_idx(root_b)
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
	assert rt.tenant_roots.len == 1
	// Evicting Tenant B's sole remaining node frees the node and auto-releases root_b cleanly.
	ev_b_last, _ := rt.evict_lru_with_checkpoints(1)
	assert ev_b_last == [23]
	assert rt.tenant_node_counts.len == 0
	assert rt.node_tenant_slots.len == 0
	assert rt.tenant_roots.len == 0
	assert rt.tenant_root_owners.len == 0

	// Re-insert one node so set_cache_salt proves clearing non-empty tracking maps.
	assert rt.insert_prefix_with_state([u32(80), 81, 82, 83], [40], 4, -1, 0) > 0
	assert rt.tenant_node_counts.len == 1
	assert rt.node_tenant_slots.len == 1

	// set_cache_salt resets tenant_node_counts and node_tenant_slots cleanly.
	rt.set_cache_salt(u64(0x12345), 'lora_q', 'fp16')
	assert rt.tenant_node_counts.len == 0
	assert rt.node_tenant_slots.len == 0
	assert rt.tenant_roots.len == 0
	assert rt.tenant_root_owners.len == 0
	assert rt.tenant_node_quota == 2
}

fn test_h73_shared_heap_offload_prune_zero_secret_and_neg_quota() {
	// 1. Negative tenant_node_quota fails closed for named tenants without creating a root.
	mut rt_neg := new_radix_tree()
	rt_neg.tenant_id = 'tenant_neg'
	rt_neg.tenant_node_quota = -1
	neg_idx, neg_pids := rt_neg.insert_prefix_with_state_tracked([u32(1), 2, 3, 4], [1], 4, -1, 0)
	assert neg_idx == -1 && neg_pids.len == 0
	assert rt_neg.tenant_roots.len == 0
	assert rt_neg.tenant_node_counts.len == 0

	// 2. Zero-secret struct fails closed across active_tenant_slot_key and eviction/prune helpers.
	mut rt_zero := RadixTree{
		tenant_id: 'tenant_z'
	}
	scoped_z, slot_z := rt_zero.active_tenant_slot_key()
	assert scoped_z && slot_z == ''
	z_lru, _ := rt_zero.evict_lru_with_checkpoints(1)
	assert z_lru.len == 0
	assert rt_zero.evict_vram_gdsf(1, GdsfEvictConfig{}).victims.len == 0
	assert rt_zero.prune_orphaned_offloaded_nodes(0) == 0
	assert rt_zero.drop_offloaded_by_phash(u64(0x99)) == 0

	// 3. Shared lru_heap skip path: Tenant B is strictly older than Tenant A, yet Tenant A's
	//    eviction skips Tenant B, evicts Tenant A's newer node, and keeps B indexed in lru_heap.
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = false
	rt.tenant_id = 'tenant_b'
	slot_b := rt.tenant_slot_key('tenant_b')
	node_b := rt.insert_prefix_with_state([u32(10), 11, 12, 13], [1], 4, -1, 0)
	assert node_b > 0
	rt.tenant_id = 'tenant_a'
	slot_a := rt.tenant_slot_key('tenant_a')
	node_a := rt.insert_prefix_with_state([u32(20), 21, 22, 23], [2], 4, -1, 0)
	assert node_a > 0
	assert rt.nodes[node_b].last_access < rt.nodes[node_a].last_access
	rt.ensure_lru_heap()
	ev_a, _ := rt.evict_lru_with_checkpoints(1)
	assert ev_a == [2]
	assert rt.nodes[node_b].alive && rt.nodes[node_b].page_id == 1
	assert node_b in rt.lru_heap_pos
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
	assert slot_a !in rt.tenant_node_counts

	// 4. prune_orphaned_offloaded_nodes Pass 1 & 2, drop_offloaded_by_phash, and drop_offloaded_node
	//    stay strictly isolated across tenants even when offloaded_phash collides.
	mut pt := new_page_table(4, 4, false, false)
	rt.tier_pt = &pt
	shared_ph := u64(0xabcd1234)
	rt.tenant_id = 'tenant_a'
	node_a_off := rt.insert_prefix_with_state([u32(30), 31, 32, 33], [3], 4, -1, 0)
	assert node_a_off > 0
	rt.nodes[node_a_off].page_id = -1
	rt.on_node_vram_removed(node_a_off)
	assert rt.mark_node_offloaded_ram(node_a_off, shared_ph)
	rt.nodes[node_b].page_id = -1
	rt.on_node_vram_removed(node_b)
	assert rt.mark_node_offloaded_ram(node_b, shared_ph)

	// Zero-node Tenant C cannot prune or drop either sibling tenant's offloaded node.
	rt.tenant_id = 'tenant_c'
	assert rt.prune_orphaned_offloaded_nodes(0) == 0
	assert rt.drop_offloaded_by_phash(shared_ph) == 0
	rt.drop_offloaded_node(node_b)
	assert rt.nodes[node_a_off].alive && rt.nodes[node_b].alive

	// Pass 1 as Tenant A reclaims only Tenant A's node; Tenant B's matching phash survives.
	rt.tenant_id = 'tenant_a'
	assert rt.prune_orphaned_offloaded_nodes(0) == 1
	assert !rt.nodes[node_a_off].alive
	assert slot_a !in rt.tenant_node_counts
	assert rt.nodes[node_b].alive && rt.nodes[node_b].offloaded_phash == shared_ph
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
	// Direct cross-tenant drop calls as Tenant A also fail closed.
	assert rt.drop_offloaded_by_phash(shared_ph) == 0
	rt.drop_offloaded_node(node_b)
	assert rt.nodes[node_b].alive

	// Pass 2 as Tenant A caps only Tenant A's offloaded leaves; Tenant B's older leaf survives.
	rt.tier_pt = unsafe { nil }
	n_a1 := rt.insert_prefix_with_state([u32(40), 41, 42, 43], [4], 4, -1, 0)
	n_a2 := rt.insert_prefix_with_state([u32(50), 51, 52, 53], [5], 4, -1, 0)
	rt.nodes[n_a1].page_id = -1
	rt.on_node_vram_removed(n_a1)
	assert rt.mark_node_offloaded_ram(n_a1, u64(0x1111))
	rt.nodes[n_a2].page_id = -1
	rt.on_node_vram_removed(n_a2)
	assert rt.mark_node_offloaded_ram(n_a2, u64(0x2222))
	assert rt.nodes[node_b].last_access < rt.nodes[n_a1].last_access
	assert rt.prune_orphaned_offloaded_nodes(1) == 1
	assert (rt.tenant_node_counts[slot_a] or { 0 }) == 1
	assert rt.nodes[node_b].alive
	assert (rt.tenant_node_counts[slot_b] or { 0 }) == 1
}

fn test_h19_h73_mode2_per_tenant_arena_flood_isolation() {
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = false
	rt.tenant_isolation_mode2 = true
	rt.tenant_node_quota = 3
	mut evicted_ckpts := []int{}
	ev_ptr := &evicted_ckpts
	rt.on_evict_gdn_ckpt = fn [ev_ptr] (cid int) {
		unsafe {
			(*ev_ptr) << cid
		}
	}

	// Tenant A inserts 3 protected prefix blocks (pages 10, 11, 12) with checkpoint 77.
	rt.tenant_id = 'tenant_a'
	a_toks := [u32(101), 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
	a_leaf := rt.insert_prefix_with_state(a_toks, [10, 11, 12], 4, 77, 4)
	assert a_leaf > 0
	slot_a := rt.tenant_slot_key('tenant_a')
	arena_a := rt.tenant_arenas[slot_a] or { panic('missing arena for tenant_a') }
	assert voidptr(arena_a) != voidptr(&rt)
	assert rt.total_pages == 0
	assert arena_a.total_pages == 3
	a_salt := rt.salt_hash()
	a_ticks_before := arena_a.access_tick
	a_free_before := arena_a.free_nodes.len

	// Tenant B inserts 3 blocks then floods 60 distinct blocks under its own quota=3 pressure.
	rt.tenant_id = 'tenant_b'
	slot_b := rt.tenant_slot_key('tenant_b')
	for i := 0; i < 63; i++ {
		base := u32(1000 + i * 16)
		toks_b := [base, base + 1, base + 2, base + 3]
		b_leaf, b_ins := rt.insert_prefix_with_state_tracked(toks_b, [100 + i], 4, 200 + i, 0)
		assert b_leaf > 0
		assert b_ins == [100 + i]
	}
	arena_b := rt.tenant_arenas[slot_b] or { panic('missing arena for tenant_b') }
	assert voidptr(arena_b) != voidptr(arena_a)
	assert arena_b.hmac_secret != arena_a.hmac_secret
	assert rt.salt_hash() != a_salt
	assert arena_b.cached_pages() <= 3
	assert evicted_ckpts.len >= 60
	assert 77 !in evicted_ckpts, 'noisy Tenant B flood evicted Tenant A checkpoint'

	// Oldest Tenant B blocks were evicted; newest Tenant B block survives.
	assert rt.match_prefix_full([u32(1000), 1001, 1002, 1003], 4).matched_tokens == 0
	last_b := u32(1000 + 62 * 16)
	hit_b := rt.match_prefix_full([last_b, last_b + 1, last_b + 2, last_b + 3], 4)
	assert hit_b.matched_tokens == 4 && hit_b.page_ids == [162]

	// Oversized single insert (> quota) fails closed without evicting Tenant B or Tenant A.
	big_b := [u32(9000), 9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012,
		9013, 9014, 9015]
	big_idx, big_ins := rt.insert_prefix_with_state_tracked(big_b, [501, 502, 503, 504], 4, -1, 0)
	assert big_idx == -1 && big_ins.len == 0
	assert rt.match_prefix_full([last_b, last_b + 1, last_b + 2, last_b + 3], 4).matched_tokens == 4

	// Unscoped evict cannot touch either isolated tenant arena.
	rt.tenant_id = ''
	unscoped_ev, _ := rt.evict_lru_with_checkpoints(10)
	assert unscoped_ev.len == 0

	// Tenant A arena layout, tick counter, free list, pages, and checkpoint are 100% untouched.
	assert arena_a.access_tick == a_ticks_before
	assert arena_a.free_nodes.len == a_free_before
	assert arena_a.cached_pages() == 3
	rt.tenant_id = 'tenant_a'
	hit_a := rt.match_prefix_full(a_toks, 4)
	assert hit_a.matched_tokens == 12 && hit_a.page_ids == [10, 11, 12]
	assert hit_a.gdn_checkpoint_id == 77

	// Cold-frame export/validate routes through Tenant A's arena; Tenant B fails closed.
	mut pay_sha := [32]u8{}
	pay_sha[0] = u8(0x42)
	hdr_a := rt.export_node_frame_header(a_leaf, 4, 256, 0, 64, pay_sha) or {
		panic('mode2 export_node_frame_header failed: ${err.msg()}')
	}
	dec_a := rt.validate_node_frame_header(a_leaf, hdr_a[..]) or {
		panic('mode2 validate_node_frame_header failed: ${err.msg()}')
	}
	assert dec_a.depth_pages == 3
	rt.tenant_id = 'tenant_b'
	if _ := rt.validate_node_frame_header(a_leaf, hdr_a[..]) {
		assert false, 'tenant_b must not validate tenant_a mode2 cold frame'
	}

	// Identical-token cross-tenant cold-frame rejection in Mode 2.
	rt.tenant_id = 'tenant_b'
	b_same_leaf := rt.insert_prefix_with_state(a_toks, [701, 702, 703], 4, -1, 0)
	assert b_same_leaf > 0
	if _ := rt.validate_node_frame_header(b_same_leaf, hdr_a[..]) {
		assert false, 'tenant_b identical-token node must reject tenant_a mode2 cold frame'
	}

	// Mode-2 dispatch in radix_evict.v and pagetable_tiers.v: cached_pages, fences, scoped eviction.
	rt.tenant_id = 'tenant_a'
	assert rt.cached_pages() == 3
	assert rt.set_node_fence_epoch(a_leaf, 5)
	assert !rt.is_node_fence_retired(a_leaf)
	rt.tenant_id = ''
	assert rt.advance_fence_epoch(5) == 5
	rt.tenant_id = 'tenant_a'
	assert rt.is_node_fence_retired(a_leaf)
	ub_nodes := rt.user_branch_nodes_for_pages({
		10: true
	})
	assert ub_nodes.len == 1
	rt.tenant_id = 'tenant_b'
	assert rt.cached_pages() == 3
	ev_vpb, _ := rt.evict_value_per_byte_with_checkpoints(1, PrefixEvictPolicy{}, map[int]bool{})
	assert ev_vpb.len == 1 && ev_vpb[0] == 703
	assert rt.cached_pages() == 2
	ev_gdsf := rt.evict_vram_gdsf(1, GdsfEvictConfig{})
	assert ev_gdsf.victims.len == 1 && ev_gdsf.victims[0].page_id == 702
	assert rt.cached_pages() == 1
	rt.tenant_id = 'tenant_a'
	assert rt.cached_pages() == 3
	// Discarded checkpoints from Mode-2 pressure evictions mirrored to rt.discarded_gdn_ckpts (bounded).
	assert rt.discarded_gdn_ckpts.len > 0 && rt.discarded_gdn_ckpts.len <= radix_max_discarded_gdn_ckpts
	assert 77 !in rt.discarded_gdn_ckpts

	// Default tenant_isolation_mode2 == false keeps Tenant A/B mode1 and single-tenant untouched.
	mut rt_m1 := new_radix_tree()
	assert !rt_m1.tenant_isolation_mode2
	assert rt_m1.insert_prefix_with_state([u32(1), 2, 3, 4], [1], 4, -1, 0) > 0
	assert rt_m1.tenant_arenas.len == 0
	assert rt_m1.active_root_idx() == 0

	// set_cache_salt clears all Mode-2 arenas, fires callbacks, and mirrors checkpoint 77.
	rt.set_cache_salt(u64(0xbeef), 'lora_m2', 'nvfp4')
	assert rt.tenant_arenas.len == 0
	assert 77 in evicted_ckpts
	assert 77 in rt.discarded_gdn_ckpts
	assert rt.tenant_isolation_mode2 && rt.tenant_node_quota == 3
}

fn test_h19_h73_mode2_hot_sibling_no_self_evict_sync_and_arena_cap() {
	// Repro: quota = 3, 2 hot leaves (worth >= 2) + 1 cold leaf (worth = 1), insert [X, Y].
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = false
	rt.tenant_isolation_mode2 = true
	rt.tenant_node_quota = 3
	rt.tenant_id = 'tenant_hot'
	h1 := [u32(10), 11, 12, 13]
	h2 := [u32(20), 21, 22, 23]
	c1 := [u32(30), 31, 32, 33]
	assert rt.insert_prefix_with_state(h1, [1], 4, -1, 0) > 0
	assert rt.insert_prefix_with_state(h2, [2], 4, -1, 0) > 0
	assert rt.insert_prefix_with_state(c1, [3], 4, -1, 0) > 0
	assert rt.match_prefix_full(h1, 4).matched_tokens == 4
	assert rt.match_prefix_full(h2, 4).matched_tokens == 4
	xy := [u32(40), 41, 42, 43, 44, 45, 46, 47]
	xy_idx, xy_ins := rt.insert_prefix_with_state_tracked(xy, [40, 41], 4, -1, 0)
	assert xy_idx > 0
	assert xy_ins == [40, 41], 'must not self-evict or duplicate pids: got ${xy_ins}'
	hit_xy := rt.match_prefix_full(xy, 4)
	assert hit_xy.matched_tokens == 8 && hit_xy.page_ids == [40, 41]
	slot_hot := rt.tenant_slot_key('tenant_hot')
	arena_hot := rt.tenant_arenas[slot_hot] or { panic('missing hot arena') }
	for n in arena_hot.nodes {
		if n.alive {
			assert n.ref_count == 0, 'in-flight pin leaked on node'
		}
	}

	// Post-creation config sync propagates to existing arena.
	rt.refresh_interval = 32
	rt.planned_taps = [4, 8]
	rt.portfolio_evict_enabled = true
	rt.completed_fence_epoch = 99
	_ = rt.cached_pages()
	ev_sync, _ := rt.evict_lru_with_checkpoints(0)
	assert ev_sync.len == 0
	assert arena_hot.refresh_interval == 32
	assert arena_hot.planned_taps == [4, 8]
	assert arena_hot.portfolio_evict_enabled
	assert arena_hot.completed_fence_epoch == 99

	// radix_max_tenant_arenas cap: 1024 active arenas deny 1025th; reclaiming 1 idle admits 1025th.
	mut rt_cap := new_radix_tree()
	rt_cap.portfolio_evict_enabled = false
	rt_cap.tenant_isolation_mode2 = true
	rt_cap.tenant_node_quota = 1
	for i := 0; i < radix_max_tenant_arenas; i++ {
		rt_cap.tenant_id = 't_${i}'
		assert rt_cap.insert_prefix_with_state([u32(i + 1), 2, 3, 4], [i], 4, -1, 0) > 0
	}
	assert rt_cap.tenant_arenas.len == radix_max_tenant_arenas
	rt_cap.tenant_id = 't_overflow_blocked'
	ov_idx, ov_ins := rt_cap.insert_prefix_with_state_tracked([u32(9999), 2, 3, 4], [9999], 4, -1, 0)
	assert ov_idx == -1 && ov_ins.len == 0
	// Free t_0 to make exactly one strictly idle arena; overflow tenant now succeeds.
	rt_cap.tenant_id = 't_0'
	ev_t0, _ := rt_cap.evict_lru_with_checkpoints(1)
	assert ev_t0 == [0]
	assert rt_cap.cached_pages() == 0
	rt_cap.tenant_id = 't_overflow_ok'
	ok_idx, ok_ins := rt_cap.insert_prefix_with_state_tracked([u32(9998), 2, 3, 4], [9998], 4, -1, 0)
	assert ok_idx > 0 && ok_ins == [9998]
	assert rt_cap.tenant_arenas.len == radix_max_tenant_arenas
	rt_cap.tenant_id = 't_1'
	assert rt_cap.match_prefix_full([u32(2), 2, 3, 4], 4).page_ids == [1]
}

fn test_mode2_global_node_ceiling_zero_quota_and_reset_owner_cleanup() {
	// With tenant_node_quota == 0, Mode-2 arenas share rt.max_nodes globally
	// (including free_nodes reuse) instead of granting max_nodes per tenant.
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = false
	rt.tenant_isolation_mode2 = true
	rt.tenant_node_quota = 0
	rt.max_nodes = 12
	rt.tenant_id = 'ta'
	a_toks := [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
	a_leaf, a_ins := rt.insert_prefix_with_state_tracked(a_toks, [1, 2, 3, 4, 5], 4, -1, 0)
	assert a_leaf > 0 && a_ins.len == 5
	assert rt.global_arena_nodes_used(unsafe { nil }) == 5

	rt.tenant_id = 'tb'
	b_toks := [u32(21), 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
		40]
	b_leaf, b_ins := rt.insert_prefix_with_state_tracked(b_toks, [6, 7, 8, 9, 10], 4, -1, 0)
	assert b_leaf > 0 && b_ins.len == 5
	assert rt.global_arena_nodes_used(unsafe { nil }) == 10

	// Tenant C requests 4 blocks when only 2 global slots remain.
	rt.tenant_id = 'tc'
	c_toks := [u32(41), 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56]
	c_leaf, c_ins := rt.insert_prefix_with_state_tracked(c_toks, [11, 12, 13, 14], 4, -1, 0)
	assert c_leaf == -1 && c_ins.len == 2
	assert rt.global_arena_nodes_used(unsafe { nil }) == 12

	// Tenant D must fail closed without allocating a new empty arena.
	arenas_before := rt.tenant_arenas.len
	rt.tenant_id = 'td'
	d_leaf, d_ins := rt.insert_prefix_with_state_tracked([u32(61), 62, 63, 64], [15], 4, -1, 0)
	assert d_leaf == -1 && d_ins.len == 0
	assert rt.tenant_arenas.len == arenas_before

	// Evict 2 nodes from ta (creating free_nodes in ta), refill global budget via tb,
	// and verify ta cannot bypass the global ceiling by popping from its own free_nodes.
	rt.tenant_id = 'ta'
	ev_a, _ := rt.evict_lru_with_checkpoints(2)
	assert ev_a.len == 2
	slot_a := rt.tenant_slot_key('ta')
	arena_a := rt.tenant_arenas[slot_a] or { panic('missing ta arena') }
	assert arena_a.free_nodes.len == 2
	assert rt.global_arena_nodes_used(unsafe { nil }) == 10

	rt.tenant_id = 'tb'
	b2_toks := [u32(71), 72, 73, 74, 75, 76, 77, 78]
	b2_leaf, b2_ins := rt.insert_prefix_with_state_tracked(b2_toks, [16, 17], 4, -1, 0)
	assert b2_leaf > 0 && b2_ins.len == 2
	assert rt.global_arena_nodes_used(unsafe { nil }) == 12

	rt.tenant_id = 'ta'
	a2_leaf, a2_ins := rt.insert_prefix_with_state_tracked([u32(81), 82, 83, 84], [18], 4, -1, 0)
	assert a2_leaf == -1 && a2_ins.len == 0
	assert rt.global_arena_nodes_used(unsafe { nil }) == 12

	// Verify single-tenant q==0 gets full max_nodes data capacity (not max_nodes - overhead).
	mut rt_full := new_radix_tree()
	rt_full.portfolio_evict_enabled = false
	rt_full.tenant_isolation_mode2 = true
	rt_full.tenant_node_quota = 0
	rt_full.max_nodes = 12
	rt_full.tenant_id = 'solo'
	mut solo_toks := []u32{len: 48, init: u32(200 + index)}
	mut solo_pids := []int{len: 12, init: 200 + index}
	solo_leaf, solo_ins := rt_full.insert_prefix_with_state_tracked(solo_toks, solo_pids, 4, -1, 0)
	assert solo_leaf > 0 && solo_ins.len == 12
	assert rt_full.global_arena_nodes_used(unsafe { nil }) == 12

	// Cross-component RadixTree <-> PageTable eviction + O(1) reverse-index host_kv_owners cleanup.
	mut pt := new_page_table(4, 16, false, false)
	pid := pt.alloc_page(false) or { panic(err) }
	pid_live := pt.alloc_page(false) or { panic(err) }
	owner_key := u64(0x123456)
	live_key := u64(0xabcdef)
	pt.set_host_kv_owner(owner_key, HostKvOwnerLoc{
		seq_id:   7
		page_idx: 0
		pid:      pid
	})
	pt.set_host_kv_owner(live_key, HostKvOwnerLoc{
		seq_id:   9
		page_idx: 0
		pid:      pid_live
	})
	mut rt_x := new_radix_tree()
	rt_x.portfolio_evict_enabled = false
	rt_x.tier_pt = &pt
	rt_x.insert_prefix([u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [pid], 16)
	ev_x, _ := rt_x.evict_lru_with_checkpoints(1)
	assert ev_x == [pid]
	pt.free_page(pid)
	assert owner_key !in pt.host_kv_owners
	assert pid !in pt.host_kv_pid_owners
	assert live_key in pt.host_kv_owners && pid_live in pt.host_kv_pid_owners
	// Idempotent when caller already removed owner entry before free_page.
	pid2 := pt.alloc_page(false) or { panic(err) }
	owner_key2 := u64(0x654321)
	pt.set_host_kv_owner(owner_key2, HostKvOwnerLoc{
		seq_id:   8
		page_idx: 0
		pid:      pid2
	})
	pt.delete_host_kv_owner(owner_key2)
	pt.free_page(pid2)
	assert owner_key2 !in pt.host_kv_owners && pid2 !in pt.host_kv_pid_owners
	assert live_key in pt.host_kv_owners
	pt.clear_ram_and_host_kv()
	assert pt.host_kv_owners.len == 0 && pt.host_kv_pid_owners.len == 0
}
