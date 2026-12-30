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
