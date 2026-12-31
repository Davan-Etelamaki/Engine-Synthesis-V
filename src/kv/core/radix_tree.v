module core

import contracts
import crypto.hmac
import crypto.rand
import crypto.sha256
import encoding.binary
import encoding.hex
import kv.codecs

pub struct RadixNode {
pub mut:
	block_hash                  u64
	chained_hash                u64
	tokens                      []u32
	keys_u64                    []u64
	page_id                     int = -1
	compacted_page_ids          []int
	compacted_offloaded_phashes []u64
	offloaded_phash             u64
	offloaded_to_ram            bool
	parent                      int = -1
	children                    map[u64]int
	last_access                 u64
	access_count                u32
	reuse_hits                  u32
	disk_persisted              bool
	ref_count                   int
	alive                       bool = true
	gdn_checkpoint_id           int  = -1
	photon_coarse_len           int
	fence_epoch                 u64
	gdsf_base_l                 f64
	size_pages                  int = 1
	vram_child_count            int
	shape_hash                  u64
	turn_count                  int
	key_sha256                  [32]u8
}

pub struct RadixEvictVictim {
pub:
	node_idx          int
	page_id           int
	block_hash        u64
	gdn_checkpoint_id int
}

pub struct RadixPrefixMatch {
pub:
	matched_tokens     int
	page_ids           []int
	node_indices       []int
	offloaded_hashes   []u64
	last_node_idx      int = -1
	last_chained_hash  u64
	gdn_checkpoint_id  int = -1
	gdn_matched_tokens int
	photon_coarse_len  int
}

pub const radix_tree_default_max_nodes = 1 << 20

pub struct RadixTree {
pub mut:
	nodes                    []RadixNode
	max_nodes                int = radix_tree_default_max_nodes
	free_nodes               []int
	access_tick              u64
	total_pages              int
	gdsf_clock               f64
	completed_fence_epoch    u64
	gdsf_evictions           u64
	compacted_interior_nodes u64
	model_fp                 u64
	lora_id                  string
	kv_codec                 string
	tenant_id                string
	// Per-tenant node cap (0 = unlimited, <0 = deny); tenant_isolation_mode2 isolates
	// each named tenant into a disjoint HMAC-keyed RadixTree arena with local LRU eviction.
	tenant_node_quota       int
	tenant_isolation_mode2  bool
	tier_pt                 &PageTable = unsafe { nil }
	lru_heap                []EvictHeapEntry
	lru_heap_pos            map[int]int
	lru_heap_ready          bool
	img_span_hash_cache     map[u64]u64
	last_replaced_ckpt      int              = -1
	on_evict_gdn_ckpt       fn (ckpt_id int) = unsafe { nil }
	discarded_gdn_ckpts     []int
	portfolio               codecs.KvPortfolioEvaluator = codecs.new_kv_portfolio_evaluator(codecs.PrefillCostModel{})
	portfolio_evict_enabled bool                        = true
	active_shape_hash       u64
	active_prompt_tokens    int
	planned_taps            []int
	page_tokens             int
	tomography_slots        []codecs.KvGroupSlotAllocation
	refresh_interval        int                       = 16
	seal_slot               &contracts.SealWindowSlot = unsafe { nil }
mut:
	hmac_secret        [32]u8
	tenant_roots       map[string]int
	tenant_root_owners map[int]string
	tenant_node_counts map[string]int
	node_tenant_slots  map[int]string
	tenant_arenas      map[string]&RadixTree
}

const radix_max_tenant_arenas = 1024
const radix_max_discarded_gdn_ckpts = 256

const radix_tenant_root_domain = 'esv-radix-tenant-root-v1\x00'
const radix_tenant_slot_domain = 'esv-radix-tenant-slot-v1\x00'
const radix_tenant_salt_domain = 'esv-radix-tenant-salt-v1\x00'

fn radix_secret_is_nonzero(secret [32]u8) bool {
	mut acc := u8(0)
	for b in secret {
		acc |= b
	}
	return acc != 0
}

fn generate_radix_hmac_secret() [32]u8 {
	bytes := rand.bytes(32) or { panic('radix_tree: CSPRNG unavailable for HMAC secret: ${err}') }
	if bytes.len != 32 {
		panic('radix_tree: CSPRNG returned ${bytes.len} bytes (expected 32)')
	}
	mut secret := [32]u8{}
	for i := 0; i < 32; i++ {
		secret[i] = bytes[i]
	}
	if !radix_secret_is_nonzero(secret) {
		panic('radix_tree: CSPRNG returned all-zero HMAC secret')
	}
	return secret
}

fn (mut rt RadixTree) ensure_hmac_secret() {
	if !radix_secret_is_nonzero(rt.hmac_secret) {
		rt.hmac_secret = generate_radix_hmac_secret()
	}
}

fn compute_radix_tenant_hmac(secret [32]u8, domain string, tenant_id string, payload []u8) [32]u8 {
	if !radix_secret_is_nonzero(secret) {
		panic('radix_tree: tenant HMAC requires non-zero CSPRNG secret')
	}
	mut msg := []u8{cap: domain.len + 8 + tenant_id.len + payload.len}
	msg << domain.bytes()
	mut lens := []u8{len: 8}
	binary.little_endian_put_u32(mut lens[0..4], u32(tenant_id.len))
	binary.little_endian_put_u32(mut lens[4..8], u32(payload.len))
	msg << lens
	msg << tenant_id.bytes()
	if payload.len > 0 {
		msg << payload
	}
	digest := hmac.new(secret[..], msg, sha256.sum, sha256.block_size)
	mut out := [32]u8{}
	for i := 0; i < 32 && i < digest.len; i++ {
		out[i] = digest[i]
	}
	return out
}

fn compute_radix_tenant_salt_hmac(secret [32]u8, tenant_id string, base_salt u64) u64 {
	mut salt_bytes := []u8{len: 8}
	binary.little_endian_put_u64(mut salt_bytes, base_salt)
	digest := compute_radix_tenant_hmac(secret, radix_tenant_salt_domain, tenant_id, salt_bytes)
	h := binary.little_endian_u64(digest[0..8])
	return if h == 0 { u64(1) } else { h }
}

fn (rt &RadixTree) tenant_slot_key(tenant_id string) string {
	slot_digest := compute_radix_tenant_hmac(rt.hmac_secret, radix_tenant_slot_domain, tenant_id,
		[]u8{})
	return hex.encode(slot_digest[..])
}

fn (rt &RadixTree) active_tenant_slot_key() (bool, string) {
	if rt.tenant_id.len == 0 {
		return false, ''
	}
	if !radix_secret_is_nonzero(rt.hmac_secret) {
		return true, ''
	}
	return true, rt.tenant_slot_key(rt.tenant_id)
}

fn (mut rt RadixTree) on_tenant_node_freed(node_idx int) {
	if slot_key := rt.node_tenant_slots[node_idx] {
		rt.node_tenant_slots.delete(node_idx)
		cur := rt.tenant_node_counts[slot_key] or { 0 }
		if cur <= 1 {
			rt.tenant_node_counts.delete(slot_key)
		} else {
			rt.tenant_node_counts[slot_key] = cur - 1
		}
	}
}

fn (rt &RadixTree) current_root_page_tokens() int {
	if rt.page_tokens > 0 {
		return rt.page_tokens
	}
	if rt.tier_pt != unsafe { nil } && rt.tier_pt.page_size > 0 {
		return rt.tier_pt.page_size
	}
	return 0
}

fn (rt &RadixTree) compute_base_root_key_sha256(page_tokens int) [32]u8 {
	mut root_fp := [32]u8{}
	mut root_schema := [32]u8{}
	for i := 0; i < 8; i++ {
		root_fp[i] = u8((rt.model_fp >> u64(i * 8)) & u64(0xff))
	}
	return compute_radix_root_key_sha256(codecs.radix_frame_fmt_ver, u32(page_tokens), root_fp,
		root_schema, rt.kv_codec, rt.lora_id)
}

fn (rt &RadixTree) compute_current_root_key_sha256(page_tokens int) [32]u8 {
	base_root := rt.compute_base_root_key_sha256(page_tokens)
	if rt.tenant_id.len == 0 {
		return base_root
	}
	return compute_radix_tenant_hmac(rt.hmac_secret, radix_tenant_root_domain, rt.tenant_id,
		base_root[..])
}

fn (rt &RadixTree) lookup_tenant_arena() ?&RadixTree {
	if !rt.tenant_isolation_mode2 || rt.tenant_id.len == 0
		|| !radix_secret_is_nonzero(rt.hmac_secret) {
		return none
	}
	return rt.tenant_arenas[rt.tenant_slot_key(rt.tenant_id)] or { return none }
}

fn (mut rt RadixTree) sync_arena_config(mut a RadixTree) {
	a.tenant_node_quota = rt.tenant_node_quota
	a.max_nodes = rt.arena_effective_max_nodes(mut a)
	a.model_fp = rt.model_fp
	a.lora_id = rt.lora_id
	a.kv_codec = rt.kv_codec
	if rt.page_tokens > 0 && a.page_tokens == 0 {
		a.page_tokens = rt.page_tokens
	}
	if rt.completed_fence_epoch > a.completed_fence_epoch {
		a.completed_fence_epoch = rt.completed_fence_epoch
	}
	a.portfolio_evict_enabled = rt.portfolio_evict_enabled
	a.refresh_interval = rt.refresh_interval
	a.tier_pt = rt.tier_pt
	a.on_evict_gdn_ckpt = rt.on_evict_gdn_ckpt
	a.seal_slot = rt.seal_slot
	a.active_shape_hash = rt.active_shape_hash
	a.active_prompt_tokens = rt.active_prompt_tokens
	if a.planned_taps != rt.planned_taps {
		a.planned_taps = rt.planned_taps.clone()
	}
	if a.tomography_slots != rt.tomography_slots {
		a.tomography_slots = rt.tomography_slots.clone()
	}
}

fn (mut rt RadixTree) lookup_tenant_arena_synced() ?&RadixTree {
	if !rt.tenant_isolation_mode2 || rt.tenant_id.len == 0
		|| !radix_secret_is_nonzero(rt.hmac_secret) {
		return none
	}
	mut a := rt.tenant_arenas[rt.tenant_slot_key(rt.tenant_id)] or { return none }
	rt.sync_arena_config(mut a)
	return a
}

fn (rt &RadixTree) active_root_idx() int {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return -1 }).active_root_idx()
	}
	if rt.nodes.len == 0 {
		return -1
	}
	if rt.tenant_id.len == 0 {
		return 0
	}
	if !radix_secret_is_nonzero(rt.hmac_secret) {
		return -1
	}
	slot_key := rt.tenant_slot_key(rt.tenant_id)
	ridx := rt.tenant_roots[slot_key] or { return -1 }
	if ridx <= 0 || ridx >= rt.nodes.len || !rt.nodes[ridx].alive || rt.nodes[ridx].parent != -1 {
		return -1
	}
	eff_pt := rt.current_root_page_tokens()
	if rt.nodes[ridx].key_sha256 != rt.compute_current_root_key_sha256(eff_pt) {
		return -1
	}
	return ridx
}

fn (mut rt RadixTree) release_tenant_root_idx(ridx int) bool {
	if ridx <= 0 || ridx >= rt.nodes.len || rt.nodes[ridx].children.len > 0 {
		return false
	}
	if slot_key := rt.tenant_root_owners[ridx] {
		rt.tenant_roots.delete(slot_key)
		rt.tenant_root_owners.delete(ridx)
		if (rt.tenant_node_counts[slot_key] or { 0 }) <= 0 {
			rt.tenant_node_counts.delete(slot_key)
		}
		return true
	}
	return false
}

fn (mut rt RadixTree) ensure_active_root_idx(page_size int) int {
	if rt.max_nodes <= 0 {
		rt.max_nodes = radix_tree_default_max_nodes
	}
	cap_nodes := rt.max_nodes
	if rt.nodes.len == 0 {
		if rt.nodes.len < cap_nodes {
			rt.page_tokens = page_size
			rt.nodes << RadixNode{
				page_id:    -1
				parent:     -1
				children:   map[u64]int{}
				alive:      true
				key_sha256: rt.compute_base_root_key_sha256(page_size)
			}
		} else {
			return -1
		}
	}
	if rt.tenant_id.len == 0 {
		rt.bind_root_page_tokens(page_size)
		return 0
	}
	rt.ensure_hmac_secret()
	eff_pt := if rt.page_tokens > 0 {
		rt.page_tokens
	} else {
		rt.page_tokens = page_size
		if rt.total_pages == 0 && rt.nodes.len == 1 {
			rt.nodes[0].key_sha256 = rt.compute_base_root_key_sha256(page_size)
		}
		page_size
	}
	root_key_sha := rt.compute_current_root_key_sha256(eff_pt)
	slot_key := rt.tenant_slot_key(rt.tenant_id)
	if existing := rt.tenant_roots[slot_key] {
		if existing <= 0 || existing >= rt.nodes.len || !rt.nodes[existing].alive
			|| rt.nodes[existing].parent != -1 {
			return -1
		}
		if rt.nodes[existing].key_sha256 != root_key_sha {
			return -1
		}
		return existing
	}
	root := RadixNode{
		page_id:    -1
		parent:     -1
		children:   map[u64]int{}
		alive:      true
		key_sha256: root_key_sha
	}
	mut ridx := -1
	if rt.free_nodes.len > 0 {
		ridx = rt.free_nodes.pop()
		rt.nodes[ridx] = root
	} else if rt.nodes.len < cap_nodes {
		ridx = rt.nodes.len
		rt.nodes << root
	} else {
		return -1
	}
	rt.tenant_roots[slot_key] = ridx
	rt.tenant_root_owners[ridx] = slot_key
	return ridx
}

fn (mut rt RadixTree) bind_root_page_tokens(page_size int) {
	if page_size <= 0 || rt.page_tokens == page_size {
		return
	}
	if rt.tenant_id.len == 0 && rt.total_pages == 0 && rt.nodes.len == 1 {
		rt.page_tokens = page_size
		rt.nodes[0].key_sha256 = rt.compute_base_root_key_sha256(page_size)
	}
}

pub fn (mut rt RadixTree) configure_tomography_budget(samples []codecs.KvGroupTomographySample, total_slots int) ![]codecs.KvGroupSlotAllocation {
	allocs := codecs.compile_tomography_slot_budget(samples, total_slots)!
	rt.tomography_slots = allocs
	return allocs
}

pub fn (rt &RadixTree) lookup_tomography_slots(layer_idx int, kv_group int) int {
	for alloc in rt.tomography_slots {
		if alloc.layer_idx == layer_idx && alloc.kv_group == kv_group {
			return alloc.slots
		}
	}
	return 0
}

pub fn (rt &RadixTree) should_refresh_layer(layer_idx int, num_layers int, step int) bool {
	return codecs.should_refresh_layer_at_step(layer_idx, num_layers, step, rt.refresh_interval)
}

pub fn (mut rt RadixTree) set_cache_salt(model_fp u64, lora_id string, kv_codec string) {
	if rt.model_fp == model_fp && rt.lora_id == lora_id && rt.kv_codec == kv_codec {
		return
	}
	mut arena_ckpts := []int{}
	for _, mut arena in rt.tenant_arenas {
		arena.on_evict_gdn_ckpt = rt.on_evict_gdn_ckpt
		arena.tier_pt = rt.tier_pt
		for cid in arena.discarded_gdn_ckpts {
			append_discarded_gdn_ckpt(mut arena_ckpts, cid)
		}
		arena.set_cache_salt(model_fp, lora_id, kv_codec)
		for cid in arena.discarded_gdn_ckpts {
			append_discarded_gdn_ckpt(mut arena_ckpts, cid)
		}
	}
	rt.tenant_arenas.clear()
	mut discarded_ckpts := []int{}
	mut pids := []int{}
	for n in rt.nodes {
		if !n.alive {
			continue
		}
		if n.gdn_checkpoint_id >= 0 {
			discarded_ckpts << n.gdn_checkpoint_id
		}
		if rt.tier_pt != unsafe { nil } {
			if n.page_id >= 0 {
				pids << n.page_id
			}
			for cpid in n.compacted_page_ids {
				if cpid >= 0 {
					pids << cpid
				}
			}
		}
	}
	if rt.tier_pt != unsafe { nil } && pids.len > 0 {
		unsafe {
			rt.tier_pt.unpin_pages(pids)
		}
	}
	if rt.on_evict_gdn_ckpt != unsafe { nil } {
		for ckpt_id in discarded_ckpts {
			rt.on_evict_gdn_ckpt(ckpt_id)
		}
	}
	for cid in arena_ckpts {
		append_discarded_gdn_ckpt(mut discarded_ckpts, cid)
	}
	rt.discarded_gdn_ckpts = discarded_ckpts
	rt.model_fp = model_fp
	rt.lora_id = lora_id
	rt.kv_codec = kv_codec
	page_tokens := rt.current_root_page_tokens()
	rt.page_tokens = page_tokens
	if rt.tenant_id.len > 0 {
		rt.ensure_hmac_secret()
	}
	root_key_sha := rt.compute_base_root_key_sha256(page_tokens)
	root := RadixNode{
		page_id:    -1
		parent:     -1
		children:   map[u64]int{}
		alive:      true
		key_sha256: root_key_sha
	}
	rt.nodes = [root]
	rt.tenant_roots = map[string]int{}
	rt.tenant_root_owners = map[int]string{}
	rt.tenant_node_counts = map[string]int{}
	rt.node_tenant_slots = map[int]string{}
	rt.free_nodes = []int{}
	rt.total_pages = 0
	rt.gdsf_clock = 0
	rt.completed_fence_epoch = 0
	rt.gdsf_evictions = 0
	rt.compacted_interior_nodes = 0
	rt.last_replaced_ckpt = -1
	rt.lru_heap = []EvictHeapEntry{}
	rt.lru_heap_pos = map[int]int{}
	rt.lru_heap_ready = true
	rt.img_span_hash_cache = map[u64]u64{}
	rt.portfolio = codecs.new_kv_portfolio_evaluator(codecs.PrefillCostModel{})
	rt.planned_taps = []int{}
	rt.tomography_slots = []codecs.KvGroupSlotAllocation{}
}

fn (rt &RadixTree) base_salt_hash() u64 {
	if rt.model_fp == 0 && rt.lora_id.len == 0 && rt.kv_codec.len == 0 {
		return 0
	}
	prime := u64(0x100000001b3)
	mut h := u64(0xcbf29ce484222325) ^ rt.model_fp
	h *= prime
	for b in rt.lora_id.bytes() {
		h ^= u64(b)
		h *= prime
	}
	h ^= u64(0xff)
	h *= prime
	for b in rt.kv_codec.bytes() {
		h ^= u64(b)
		h *= prime
	}
	h = codecs.splitmix64(h)
	return if h == 0 { u64(1) } else { h }
}

pub fn (rt &RadixTree) salt_hash() u64 {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		if arena := rt.lookup_tenant_arena() {
			return arena.salt_hash()
		}
	}
	base := rt.base_salt_hash()
	if rt.tenant_id.len == 0 {
		return base
	}
	return compute_radix_tenant_salt_hmac(rt.hmac_secret, rt.tenant_id, base)
}

pub fn new_radix_tree() RadixTree {
	root_key_sha := compute_radix_root_key_sha256(codecs.radix_frame_fmt_ver, 0, [32]u8{}, [32]u8{},
		'', '')
	root := RadixNode{
		page_id:    -1
		parent:     -1
		children:   map[u64]int{}
		alive:      true
		key_sha256: root_key_sha
	}
	return RadixTree{
		nodes:                   [root]
		free_nodes:              []int{}
		lru_heap:                []EvictHeapEntry{}
		lru_heap_pos:            map[int]int{}
		lru_heap_ready:          true
		img_span_hash_cache:     map[u64]u64{}
		portfolio:               codecs.new_kv_portfolio_evaluator(codecs.PrefillCostModel{})
		portfolio_evict_enabled: true
		planned_taps:            []int{}
		hmac_secret:             generate_radix_hmac_secret()
		tenant_roots:            map[string]int{}
		tenant_root_owners:      map[int]string{}
		tenant_node_counts:      map[string]int{}
		node_tenant_slots:       map[int]string{}
		tenant_arenas:           map[string]&RadixTree{}
	}
}

@[inline]
fn hash_token_block_salted(block []u32, salt u64) u64 {
	mut h := if salt == 0 {
		u64(0xcbf29ce484222325)
	} else {
		codecs.splitmix64(u64(0xcbf29ce484222325) ^ salt)
	}
	n := block.len
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		h = chain_token_hash(h, block[i])
		h = chain_token_hash(h, block[i + 1])
		h = chain_token_hash(h, block[i + 2])
		h = chain_token_hash(h, block[i + 3])
	}
	for ; i < n; i++ {
		h = chain_token_hash(h, block[i])
	}
	return h
}

@[inline]
fn key_u64_to_radix_token(k u64) u32 {
	if (k & u64(0x8000000000000000)) != 0 {
		return hash_image_content_token(k)
	}
	return u32(k)
}

fn keys_u64_to_radix_tokens(keys_u64 []u64) []u32 {
	mut out := []u32{len: keys_u64.len}
	for i, k in keys_u64 {
		out[i] = key_u64_to_radix_token(k)
	}
	return out
}

@[inline]
pub fn hash_image_content_token(img_hash u64) u32 {
	return u32(0x80000000) | u32((img_hash ^ (img_hash >> 32)) & 0x7fffffff)
}

pub type RadixImageSpan = contracts.RadixImageSpan

fn image_span_cache_key(span &RadixImageSpan) u64 {
	grid_3d := ((u64(u32(span.grid_t)) & u64(0x1fffff)) << 42) | ((u64(u32(span.grid_h)) & u64(0x1fffff)) << 21) | (u64(u32(span.grid_w)) & u64(0x1fffff))
	return codecs.splitmix64(grid_3d ^ codecs.splitmix64(span.img_hash) ^ (u64(span.embeds_f16.len) * u64(0x9e3779b97f4a7c15)))
}

fn resolve_span_hash(span &RadixImageSpan) u64 {
	if span.span_hash != 0 {
		return span.span_hash
	}
	return hash_image_span_content(span.grid_t, span.grid_h, span.grid_w, span.img_hash,
		span.embeds_f16)
}

fn (mut rt RadixTree) resolve_span_hash_cached(span &RadixImageSpan) u64 {
	if span.span_hash != 0 {
		return span.span_hash
	}
	if span.img_hash != 0 && span.embeds_f16.len == 0 {
		ck := image_span_cache_key(span)
		if cached := rt.img_span_hash_cache[ck] {
			return cached
		}
		h := hash_image_span_content(span.grid_t, span.grid_h, span.grid_w, span.img_hash,
			span.embeds_f16)
		if rt.img_span_hash_cache.len >= 4096 {
			rt.img_span_hash_cache.clear()
		}
		rt.img_span_hash_cache[ck] = h
		return h
	}
	return hash_image_span_content(span.grid_t, span.grid_h, span.grid_w, span.img_hash,
		span.embeds_f16)
}

// hash_image_span_content computes a deterministic 64-bit FNV-1a digest of an
// image/video span's grid geometry, explicit content hash, and patch embedding bytes.
pub fn hash_image_span_content(grid_t int, grid_h int, grid_w int, img_hash u64, embeds_f16 []u16) u64 {
	// Branchless bit-packed 3D spatiotemporal grid pre-hash (Graphics Gems, Wyvill, Hash3D.c).
	grid_3d := ((u64(u32(grid_t)) & u64(0x1fffff)) << 42) | ((u64(u32(grid_h)) & u64(0x1fffff)) << 21) | (u64(u32(grid_w)) & u64(0x1fffff))
	prime := u64(0x100000001b3)
	mut h := (u64(0xcbf29ce484222325) ^ grid_3d) * prime
	dims := [img_hash, u64(embeds_f16.len)]
	for v in dims {
		for shift := 0; shift < 64; shift += 8 {
			h ^= (v >> u64(shift)) & u64(0xff)
			h *= prime
		}
	}
	for e in embeds_f16 {
		h ^= u64(e & u16(0xff))
		h *= prime
		h ^= u64((e >> 8) & u16(0xff))
		h *= prime
	}
	h = codecs.splitmix64(h)
	return if h == 0 { u64(1) } else { h }
}

@[inline]
pub fn hash_image_span_key_u64_at(span_hash u64, offset int, orig_tok u32) u64 {
	mixed := codecs.splitmix64(span_hash ^ (u64(u32(offset)) * u64(0x9e3779b97f4a7c15)) ^ u64(orig_tok))
	return u64(0x8000000000000000) | (mixed & u64(0x7fffffffffffffff))
}

@[inline]
pub fn hash_image_span_token_at(span_hash u64, offset int, orig_tok u32) u32 {
	return hash_image_content_token(hash_image_span_key_u64_at(span_hash, offset, orig_tok))
}

// build_multimodal_radix_tokens returns a content-keyed token slice for RadixTree
// lookup/insert where every image span placeholder token is replaced by a
// deterministic content-derived token with bit31=1. prompt_ids is never mutated.
pub fn build_multimodal_radix_tokens(prompt_ids []u32, spans []RadixImageSpan) []u32 {
	if spans.len == 0 || prompt_ids.len == 0 {
		return prompt_ids.clone()
	}
	mut out := prompt_ids.clone()
	for span in spans {
		if span.num_tokens <= 0 {
			continue
		}
		span_hash := resolve_span_hash(&span)
		for off := 0; off < span.num_tokens; off++ {
			pos := span.start_pos + off
			if pos < 0 || pos >= out.len {
				continue
			}
			out[pos] = hash_image_span_token_at(span_hash, off, prompt_ids[pos])
		}
	}
	return out
}

// build_multimodal_radix_keys_u64 builds a 64-bit content-keyed token sequence
// where text tokens have bit63=0 and image span tokens have bit63=1.
pub fn build_multimodal_radix_keys_u64(prompt_ids []u32, spans []RadixImageSpan) []u64 {
	mut out := []u64{len: prompt_ids.len}
	for i, tok in prompt_ids {
		out[i] = u64(tok)
	}
	for span in spans {
		if span.num_tokens <= 0 {
			continue
		}
		span_hash := resolve_span_hash(&span)
		for off := 0; off < span.num_tokens; off++ {
			pos := span.start_pos + off
			if pos < 0 || pos >= out.len {
				continue
			}
			out[pos] = hash_image_span_key_u64_at(span_hash, off, prompt_ids[pos])
		}
	}
	return out
}

fn (mut rt RadixTree) build_multimodal_radix_keys_u64_cached(prompt_ids []u32, spans []RadixImageSpan) []u64 {
	mut out := []u64{len: prompt_ids.len}
	for i, tok in prompt_ids {
		out[i] = u64(tok)
	}
	for span in spans {
		if span.num_tokens <= 0 {
			continue
		}
		span_hash := rt.resolve_span_hash_cached(&span)
		for off := 0; off < span.num_tokens; off++ {
			pos := span.start_pos + off
			if pos < 0 || pos >= out.len {
				continue
			}
			out[pos] = hash_image_span_key_u64_at(span_hash, off, prompt_ids[pos])
		}
	}
	return out
}

pub fn (mut rt RadixTree) insert_prefix_multimodal(tokens []u32, spans []RadixImageSpan, page_ids []int, page_size int, gdn_checkpoint_id int, photon_coarse_len int) (int, []int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.ensure_tenant_arena() or { return -1, []int{} }
		keys_u64 := arena.build_multimodal_radix_keys_u64_cached(tokens, spans)
		return rt.insert_in_mode2_arena(mut arena, tokens, keys_u64, page_ids, page_size,
			gdn_checkpoint_id, photon_coarse_len)
	}
	keys_u64 := rt.build_multimodal_radix_keys_u64_cached(tokens, spans)
	return rt.insert_prefix_with_keys_u64_tracked(tokens, keys_u64, page_ids, page_size,
		gdn_checkpoint_id, photon_coarse_len)
}

pub fn (mut rt RadixTree) match_prefix_multimodal(tokens []u32, spans []RadixImageSpan, page_size int) RadixPrefixMatch {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.lookup_tenant_arena_synced() or { return RadixPrefixMatch{} }
		return arena.match_prefix_multimodal(tokens, spans, page_size)
	}
	keys_u64 := rt.build_multimodal_radix_keys_u64_cached(tokens, spans)
	return rt.match_prefix_with_keys_u64(keys_u64, page_size)
}

pub fn (mut rt RadixTree) insert_prefix_with_keys_u64_tracked(tokens []u32, keys_u64 []u64, page_ids []int, page_size int, gdn_checkpoint_id int, photon_coarse_len int) (int, []int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.ensure_tenant_arena() or { return -1, []int{} }
		return rt.insert_in_mode2_arena(mut arena, tokens, keys_u64, page_ids, page_size,
			gdn_checkpoint_id, photon_coarse_len)
	}
	if page_size <= 0 || keys_u64.len < page_size || tokens.len != keys_u64.len || page_ids.len == 0 {
		return -1, []int{}
	}
	if rt.tenant_id.len > 0 && rt.tenant_node_quota < 0 {
		return -1, []int{}
	}
	if rt.max_nodes <= 0 {
		rt.max_nodes = radix_tree_default_max_nodes
	}
	cap_nodes := rt.max_nodes
	root_idx := rt.ensure_active_root_idx(page_size)
	if root_idx < 0 {
		return -1, []int{}
	}
	active_slot := if rt.tenant_id.len > 0 { rt.tenant_slot_key(rt.tenant_id) } else { '' }
	mut num_blocks := keys_u64.len / page_size
	if page_ids.len < num_blocks {
		num_blocks = page_ids.len
	}
	if num_blocks <= 0 {
		return -1, []int{}
	}
	radix_toks := keys_u64_to_radix_tokens(keys_u64)
	salt := rt.salt_hash()
	rt.last_replaced_ckpt = -1
	rt.access_tick++
	mut cur := root_idx
	mut inserted_pids := []int{cap: num_blocks}
	mut completed := true
	for b := 0; b < num_blocks; b++ {
		start := b * page_size
		block_toks := radix_toks[start..start + page_size]
		block_keys := keys_u64[start..start + page_size]
		h := hash_token_block_salted(block_toks, salt)
		parent_ch := if cur == root_idx { salt } else { rt.nodes[cur].chained_hash }
		ch := chain_page_hash(parent_ch, h)
		pid := page_ids[b]
		node_key_sha := compute_radix_block_key_sha256(rt.nodes[cur].key_sha256,
			u32(block_toks.len), block_toks, 0, u64(b))
		if child_idx := rt.nodes[cur].children[h] {
			if rt.nodes[child_idx].alive {
				keys_match := if rt.nodes[child_idx].keys_u64.len == page_size {
					rt.nodes[child_idx].keys_u64 == block_keys
				} else {
					rt.nodes[child_idx].tokens == block_toks
				}
				if !keys_match {
					completed = false
					break
				}
				if rt.nodes[child_idx].key_sha256 != zero_radix_key_sha256 {
					if rt.nodes[child_idx].key_sha256 != node_key_sha {
						completed = false
						break
					}
				} else {
					rt.nodes[child_idx].key_sha256 = node_key_sha
				}
				if rt.nodes[child_idx].keys_u64.len == 0 {
					rt.nodes[child_idx].keys_u64 = block_keys.clone()
				}
				if rt.nodes[child_idx].chained_hash == 0 {
					rt.nodes[child_idx].chained_hash = ch
				}
				if rt.nodes[child_idx].page_id < 0 {
					rt.nodes[child_idx].page_id = pid
					rt.nodes[child_idx].offloaded_phash = 0
					rt.total_pages++
					inserted_pids << pid
					rt.on_node_vram_added(child_idx)
				}
				rt.nodes[child_idx].last_access = rt.access_tick
				rt.nodes[child_idx].access_count++
				rt.nodes[child_idx].gdsf_base_l = rt.gdsf_clock
				if rt.lru_heap_ready && rt.nodes[child_idx].vram_child_count == 0
					&& rt.nodes[child_idx].page_id >= 0 {
					rt.lru_heap_upsert(child_idx)
				}
				cur = child_idx
				continue
			}
		}
		node := RadixNode{
			block_hash:   h
			chained_hash: ch
			tokens:       block_toks.clone()
			keys_u64:     block_keys.clone()
			page_id:      pid
			parent:       cur
			children:     map[u64]int{}
			last_access:  rt.access_tick
			alive:        true
			gdsf_base_l:  rt.gdsf_clock
			size_pages:   1
			key_sha256:   node_key_sha
		}
		if active_slot.len > 0 {
			tenant_limit := if rt.tenant_node_quota > 0 { rt.tenant_node_quota } else { cap_nodes }
			if (rt.tenant_node_counts[active_slot] or { 0 }) >= tenant_limit {
				completed = false
				break
			}
		}
		live_nodes := if rt.nodes.len > rt.free_nodes.len {
			rt.nodes.len - rt.free_nodes.len
		} else {
			0
		}
		if live_nodes >= cap_nodes {
			completed = false
			break
		}
		mut new_idx := -1
		if rt.free_nodes.len > 0 {
			new_idx = rt.free_nodes.pop()
			rt.nodes[new_idx] = node
		} else if rt.nodes.len < cap_nodes {
			new_idx = rt.nodes.len
			rt.nodes << node
		} else {
			completed = false
			break
		}
		if active_slot.len > 0 {
			rt.node_tenant_slots[new_idx] = active_slot
			rt.tenant_node_counts[active_slot] = (rt.tenant_node_counts[active_slot] or { 0 }) + 1
		}
		rt.nodes[cur].children[h] = new_idx
		rt.total_pages++
		inserted_pids << pid
		rt.on_node_vram_added(new_idx)
		cur = new_idx
	}
	if completed && cur != root_idx && cur > 0 {
		if gdn_checkpoint_id >= 0 || photon_coarse_len > 0 {
			_ = rt.attach_state(cur, gdn_checkpoint_id, if photon_coarse_len > 0 {
				photon_coarse_len
			} else {
				-1
			})
		}
	}
	return if completed { cur } else { -1 }, inserted_pids
}

pub fn (mut rt RadixTree) match_prefix_with_keys_u64(keys_u64 []u64, page_size int) RadixPrefixMatch {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.lookup_tenant_arena_synced() or { return RadixPrefixMatch{} }
		return arena.match_prefix_with_keys_u64(keys_u64, page_size)
	}
	if page_size <= 0 || keys_u64.len < page_size || rt.nodes.len == 0 {
		return RadixPrefixMatch{}
	}
	radix_toks := keys_u64_to_radix_tokens(keys_u64)
	base := rt.match_prefix_keys_vram_only(radix_toks, keys_u64, page_size)
	if rt.tier_pt != unsafe { nil } {
		return rt.extend_match_with_tiers(&base, radix_toks, page_size, rt.tier_pt)
	}
	return base
}

@[inline]
pub fn chain_page_hash(parent_hash u64, block_hash u64) u64 {
	mut h := codecs.splitmix64(parent_hash ^ 0x9e3779b97f4a7c15)
	h = codecs.splitmix64(h ^ (block_hash + 0x517cc1b727220a95))
	return if h == 0 { u64(1) } else { h }
}

pub fn compute_block_chained_hashes_salted(tokens []u32, page_size int, salt u64) []u64 {
	if page_size <= 0 || tokens.len < page_size {
		return []u64{}
	}
	num_blocks := tokens.len / page_size
	mut out := []u64{len: num_blocks}
	mut prev := salt
	for b := 0; b < num_blocks; b++ {
		start := b * page_size
		block := tokens[start..start + page_size]
		bh := hash_token_block_salted(block, salt)
		prev = chain_page_hash(prev, bh)
		out[b] = prev
	}
	return out
}

pub fn (rt &RadixTree) node_chained_hash(node_idx int) u64 {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return 0 }).node_chained_hash(node_idx)
	}
	if node_idx < 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return 0
	}
	return rt.nodes[node_idx].chained_hash
}

pub fn (mut rt RadixTree) insert_prefix(tokens []u32, page_ids []int, page_size int) {
	rt.insert_prefix_with_state(tokens, page_ids, page_size, -1, 0)
}

pub fn (mut rt RadixTree) insert_prefix_with_state(tokens []u32, page_ids []int, page_size int, gdn_checkpoint_id int, photon_coarse_len int) int {
	node_idx, _ := rt.insert_prefix_with_state_tracked(tokens, page_ids, page_size,
		gdn_checkpoint_id, photon_coarse_len)
	return node_idx
}

pub fn (mut rt RadixTree) insert_prefix_with_state_tracked(tokens []u32, page_ids []int, page_size int, gdn_checkpoint_id int, photon_coarse_len int) (int, []int) {
	// Text-only prefix inserts share the canonical multimodal insertion path with
	// an empty image-span list so key construction and node storage stay identical.
	return rt.insert_prefix_multimodal(tokens, []RadixImageSpan{}, page_ids, page_size,
		gdn_checkpoint_id, photon_coarse_len)
}

pub fn (mut rt RadixTree) clear_gdn_checkpoint(ckpt_id int) {
	if ckpt_id < 0 {
		return
	}
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.lookup_tenant_arena() or { return }
		arena.clear_gdn_checkpoint(ckpt_id)
		return
	}
	for _, mut arena in rt.tenant_arenas {
		arena.clear_gdn_checkpoint(ckpt_id)
	}
	for i := 1; i < rt.nodes.len; i++ {
		if rt.nodes[i].alive && rt.nodes[i].gdn_checkpoint_id == ckpt_id {
			rt.nodes[i].gdn_checkpoint_id = -1
			rt.nodes[i].photon_coarse_len = 0
		}
	}
}

pub fn (mut rt RadixTree) attach_state(node_idx int, gdn_checkpoint_id int, photon_coarse_len int) bool {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.lookup_tenant_arena() or { return false }
		return arena.attach_state(node_idx, gdn_checkpoint_id, photon_coarse_len)
	}
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	if gdn_checkpoint_id >= 0 {
		prev := rt.nodes[node_idx].gdn_checkpoint_id
		if prev >= 0 && prev != gdn_checkpoint_id {
			rt.last_replaced_ckpt = prev
		}
		rt.nodes[node_idx].gdn_checkpoint_id = gdn_checkpoint_id
	}
	if photon_coarse_len >= 0 {
		rt.nodes[node_idx].photon_coarse_len = photon_coarse_len
	}
	return true
}

pub fn (mut rt RadixTree) match_prefix(tokens []u32, page_size int) (int, []int) {
	res := rt.match_prefix_full(tokens, page_size)
	return res.matched_tokens, res.page_ids
}

pub fn (mut rt RadixTree) match_prefix_full(tokens []u32, page_size int) RadixPrefixMatch {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.lookup_tenant_arena_synced() or { return RadixPrefixMatch{} }
		return arena.match_prefix_full(tokens, page_size)
	}
	rt.active_prompt_tokens = tokens.len
	res := if rt.tier_pt != unsafe { nil } {
		rt.match_prefix_with_tiers(tokens, page_size, rt.tier_pt)
	} else {
		rt.match_prefix_vram_only(tokens, page_size)
	}
	if res.node_indices.len > 0 {
		rt.ensure_portfolio_entries(res.node_indices)
		_ = rt.portfolio.record_request_demand(res.node_indices)
		first_nidx := res.node_indices[0]
		if rt.portfolio_evict_enabled && first_nidx > 0 && first_nidx < rt.nodes.len
			&& rt.nodes[first_nidx].shape_hash == 0 {
			shape_h := rt.tag_node_request_shape(first_nidx, tokens, []u32{}, 1, [res.matched_tokens])
			if shape_h == 0 {
				eprintln('[radix] WARN: tag_node_request_shape returned 0 for node=${first_nidx}')
			}
		}
	}
	if res.gdn_checkpoint_id < 0 && res.last_node_idx > 0 {
		if anc := rt.find_nearest_recurrent_ancestor(res.last_node_idx) {
			anc_toks := res.matched_tokens - anc.gap_tokens
			return RadixPrefixMatch{
				...res
				gdn_checkpoint_id:  anc.gdn_checkpoint_id
				gdn_matched_tokens: if anc_toks > 0 { anc_toks } else { 0 }
			}
		}
	}
	return res
}

// match_prefix_with_tiers matches the deepest prefix across resident RadixTree
// nodes and deeper RAM/DiskTier pages keyed by block chained hashes, preventing
// a shallower VRAM prefix from shadowing deeper offloaded/disk-persisted pages.
pub fn (mut rt RadixTree) match_prefix_with_tiers(tokens []u32, page_size int, pt &PageTable) RadixPrefixMatch {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.lookup_tenant_arena_synced() or { return RadixPrefixMatch{} }
		return arena.match_prefix_with_tiers(tokens, page_size, pt)
	}
	if voidptr(pt) == voidptr(rt.tier_pt) {
		// Canonical production match path: content-keyed lookup (shared with the
		// multimodal API) followed by tier extension against the attached PageTable.
		return rt.match_prefix_multimodal(tokens, []RadixImageSpan{}, page_size)
	}
	base := rt.match_prefix_vram_only(tokens, page_size)
	return rt.extend_match_with_tiers(&base, tokens, page_size, pt)
}

fn (rt &RadixTree) extend_match_with_tiers(base &RadixPrefixMatch, tokens []u32, page_size int, pt &PageTable) RadixPrefixMatch {
	if pt == unsafe { nil } || page_size <= 0 || tokens.len < page_size {
		return *base
	}
	num_blocks := tokens.len / page_size
	matched_blocks := base.page_ids.len
	if matched_blocks >= num_blocks {
		return *base
	}
	salt := rt.salt_hash()
	mut prev := salt
	if matched_blocks > 0 && base.node_indices.len >= matched_blocks {
		last_nidx := base.node_indices[matched_blocks - 1]
		if last_nidx >= 0 && last_nidx < rt.nodes.len && rt.nodes[last_nidx].chained_hash != 0 {
			prev = rt.nodes[last_nidx].chained_hash
		}
	}
	if prev == salt && matched_blocks > 0 {
		for b := 0; b < matched_blocks; b++ {
			start := b * page_size
			prev = chain_page_hash(prev, hash_token_block_salted(tokens[start..start + page_size], salt))
		}
	}
	mut extra_hashes := []u64{cap: num_blocks - matched_blocks}
	for b := matched_blocks; b < num_blocks; b++ {
		start := b * page_size
		prev = chain_page_hash(prev, hash_token_block_salted(tokens[start..start + page_size], salt))
		if !pt.has_offloaded_prefix_page(prev) {
			break
		}
		extra_hashes << prev
	}
	if extra_hashes.len == 0 {
		return *base
	}
	total_blocks := matched_blocks + extra_hashes.len
	mut page_ids := []int{cap: total_blocks}
	mut node_indices := []int{cap: total_blocks}
	mut offloaded_hashes := []u64{cap: total_blocks}
	page_ids << base.page_ids
	node_indices << base.node_indices
	offloaded_hashes << base.offloaded_hashes
	for ch in extra_hashes {
		page_ids << -1
		node_indices << -1
		offloaded_hashes << ch
	}
	return RadixPrefixMatch{
		matched_tokens:     page_ids.len * page_size
		page_ids:           page_ids
		node_indices:       node_indices
		offloaded_hashes:   offloaded_hashes
		last_node_idx:      base.last_node_idx
		last_chained_hash:  prev
		gdn_checkpoint_id:  base.gdn_checkpoint_id
		gdn_matched_tokens: base.gdn_matched_tokens
		photon_coarse_len:  base.photon_coarse_len
	}
}

fn (mut rt RadixTree) match_prefix_vram_only(tokens []u32, page_size int) RadixPrefixMatch {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut arena := rt.lookup_tenant_arena() or { return RadixPrefixMatch{} }
		return arena.match_prefix_vram_only(tokens, page_size)
	}
	return rt.match_prefix_keys_vram_only(tokens, []u64{}, page_size)
}

fn (mut rt RadixTree) match_prefix_keys_vram_only(radix_toks []u32, keys_u64 []u64, page_size int) RadixPrefixMatch {
	has_keys := keys_u64.len > 0
	if page_size <= 0 || radix_toks.len < page_size || (has_keys && keys_u64.len != radix_toks.len)
		|| rt.nodes.len == 0 {
		return RadixPrefixMatch{}
	}
	if rt.tenant_id.len > 0 {
		rt.ensure_hmac_secret()
	}
	root_idx := rt.active_root_idx()
	if root_idx < 0 {
		return RadixPrefixMatch{}
	}
	num_blocks := radix_toks.len / page_size
	mut cur := root_idx
	mut matched_pages := []int{cap: num_blocks}
	mut matched_node_indices := []int{cap: num_blocks}
	mut matched_offloaded_hashes := []u64{cap: num_blocks}
	mut last_node := -1
	mut best_gdn_ckpt := -1
	mut best_gdn_tokens := 0
	mut best_photon_coarse := 0
	salt := rt.salt_hash()
	rt.access_tick++
	for b := 0; b < num_blocks; {
		start := b * page_size
		block_toks := radix_toks[start..start + page_size]
		h := hash_token_block_salted(block_toks, salt)
		child_idx := rt.nodes[cur].children[h] or { break }
		mut node := &rt.nodes[child_idx]
		if !node.alive || (node.page_id < 0 && node.offloaded_phash == 0) {
			break
		}
		use_keys := has_keys && node.keys_u64.len > 0
		if use_keys && node.keys_u64.len == page_size {
			if node.keys_u64 != keys_u64[start..start + page_size] {
				break
			}
			if node.key_sha256 != zero_radix_key_sha256 {
				expected_sha := compute_radix_block_key_sha256(rt.nodes[cur].key_sha256,
					u32(block_toks.len), block_toks, 0, u64(b))
				if node.key_sha256 != expected_sha {
					break
				}
			}
		} else if use_keys && node.keys_u64.len > page_size && node.keys_u64.len % page_size == 0
			&& start + node.keys_u64.len <= keys_u64.len {
			if keys_u64[start..start + node.keys_u64.len] != node.keys_u64 {
				break
			}
		} else if !use_keys && node.tokens.len == page_size {
			if node.tokens != block_toks {
				break
			}
			if node.key_sha256 != zero_radix_key_sha256 {
				expected_sha := compute_radix_block_key_sha256(rt.nodes[cur].key_sha256,
					u32(block_toks.len), block_toks, 0, u64(b))
				if node.key_sha256 != expected_sha {
					break
				}
			}
		} else if !use_keys && node.tokens.len > page_size && node.tokens.len % page_size == 0
			&& start + node.tokens.len <= radix_toks.len {
			if radix_toks[start..start + node.tokens.len] != node.tokens {
				break
			}
		} else {
			break
		}
		span_blocks := if use_keys {
			node.keys_u64.len / page_size
		} else {
			node.tokens.len / page_size
		}
		node.last_access = rt.access_tick
		node.access_count++
		node.gdsf_base_l = rt.gdsf_clock
		if rt.lru_heap_ready && node.vram_child_count == 0 && node.page_id >= 0 {
			rt.lru_heap_upsert(child_idx)
		}
		for ci, cpid in node.compacted_page_ids {
			matched_pages << cpid
			matched_node_indices << child_idx
			cph := if ci < node.compacted_offloaded_phashes.len {
				node.compacted_offloaded_phashes[ci]
			} else {
				u64(0)
			}
			matched_offloaded_hashes << cph
		}
		matched_pages << node.page_id
		matched_node_indices << child_idx
		matched_offloaded_hashes << node.offloaded_phash
		last_node = child_idx
		if node.gdn_checkpoint_id >= 0 {
			best_gdn_ckpt = node.gdn_checkpoint_id
			best_gdn_tokens = (b + span_blocks) * page_size
			best_photon_coarse = node.photon_coarse_len
		}
		cur = child_idx
		b += span_blocks
	}
	return RadixPrefixMatch{
		matched_tokens:     matched_pages.len * page_size
		page_ids:           matched_pages
		node_indices:       matched_node_indices
		offloaded_hashes:   matched_offloaded_hashes
		last_node_idx:      last_node
		last_chained_hash:  if last_node >= 0 && last_node < rt.nodes.len {
			rt.nodes[last_node].chained_hash
		} else {
			u64(0)
		}
		gdn_checkpoint_id:  best_gdn_ckpt
		gdn_matched_tokens: best_gdn_tokens
		photon_coarse_len:  best_photon_coarse
	}
}

// ---- 256-bit domain-separated chained SHA-256 radix keys & 160-byte framing ----

const zero_radix_key_sha256 = [32]u8{}

// compute_radix_root_key_sha256 returns the collision-resistant 256-bit domain-separated
// root key binding format version, page size, model fingerprint, schema hash, KV codec, and LoRA ID.
pub fn compute_radix_root_key_sha256(fmt_ver u32, page_tokens u32, model_fp [32]u8, schema_hash [32]u8, kv_codec string, lora_id string) [32]u8 {
	mut h := sha256.new()
	mut hdr := []u8{len: 16}
	h.write('esv-radix-v1\x00'.bytes()) or { panic('sha256 write failed: ${err}') }
	binary.little_endian_put_u32(mut hdr[0..4], fmt_ver)
	binary.little_endian_put_u32(mut hdr[4..8], page_tokens)
	binary.little_endian_put_u32(mut hdr[8..12], u32(kv_codec.len))
	binary.little_endian_put_u32(mut hdr[12..16], u32(lora_id.len))
	h.write(hdr) or { panic('sha256 write failed: ${err}') }
	h.write(model_fp[..]) or { panic('sha256 write failed: ${err}') }
	h.write(schema_hash[..]) or { panic('sha256 write failed: ${err}') }
	h.write(kv_codec.bytes()) or { panic('sha256 write failed: ${err}') }
	h.write(lora_id.bytes()) or { panic('sha256 write failed: ${err}') }
	digest := h.sum([]u8{})
	mut out := [32]u8{}
	for i := 0; i < 32 && i < digest.len; i++ {
		out[i] = digest[i]
	}
	return out
}

// compute_radix_block_key_sha256 chains parent_key, token payload, flags, and layer/position
// domain tag into a full 256-bit SHA-256 block key (never truncated).
pub fn compute_radix_block_key_sha256(parent_key [32]u8, n_tokens u32, tokens []u32, flags u32, layer_pos u64) [32]u8 {
	mut h := sha256.new()
	h.write('esv-radix-node-v1\x00'.bytes()) or { panic('sha256 write failed: ${err}') }
	h.write(parent_key[..]) or { panic('sha256 write failed: ${err}') }
	mut meta := []u8{len: 16}
	binary.little_endian_put_u32(mut meta[0..4], n_tokens)
	binary.little_endian_put_u32(mut meta[4..8], flags)
	binary.little_endian_put_u64(mut meta[8..16], layer_pos)
	h.write(meta) or { panic('sha256 write failed: ${err}') }
	mut tok_buf := []u8{len: tokens.len * 4}
	for i, t in tokens {
		binary.little_endian_put_u32(mut tok_buf[i * 4..i * 4 + 4], t)
	}
	if tok_buf.len > 0 {
		h.write(tok_buf) or { panic('sha256 write failed: ${err}') }
	}
	digest := h.sum([]u8{})
	mut out := [32]u8{}
	for i := 0; i < 32 && i < digest.len; i++ {
		out[i] = digest[i]
	}
	return out
}

fn (rt &RadixTree) verify_node_under_active_root(node_idx int, label string) !(u32, u32) {
	active_root := rt.active_root_idx()
	if active_root < 0 {
		return error('${label}: no valid active root for current tenant')
	}
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return error('${label}: invalid or dead node_idx ${node_idx}')
	}
	node := &rt.nodes[node_idx]
	if node.parent < 0 || node.parent >= rt.nodes.len || !rt.nodes[node.parent].alive {
		return error('${label}: invalid parent ${node.parent} for node ${node_idx}')
	}
	mut depth_pages := u32(0)
	mut prefix_tokens := u32(0)
	mut visited := map[int]bool{}
	mut cur := node_idx
	mut reached_root := false
	for steps := 0; steps < rt.nodes.len; steps++ {
		if cur < 0 || cur >= rt.nodes.len || !rt.nodes[cur].alive || cur in visited {
			return error('${label}: cycle or dead ancestor at node ${cur}')
		}
		if cur == active_root {
			reached_root = true
			break
		}
		if rt.nodes[cur].parent < 0 {
			return error('${label}: node ${node_idx} belongs to root ${cur} != active root ${active_root}')
		}
		visited[cur] = true
		depth_pages++
		prefix_tokens += u32(rt.nodes[cur].tokens.len)
		cur = rt.nodes[cur].parent
	}
	if !reached_root {
		return error('${label}: node ${node_idx} did not reach active root ${active_root}')
	}
	return depth_pages, prefix_tokens
}

// export_node_frame_header builds and encodes the immutable 160-byte cold-node header
// bound to node_idx's chained SHA-256 identity and parent key.
pub fn (rt &RadixTree) export_node_frame_header(node_idx int, page_tokens u32, kv_bytes u64, index_bytes u64, recurrent_bytes u64, payload_sha256 [32]u8) ![codecs.radix_frame_header_bytes]u8 {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		arena := rt.lookup_tenant_arena() or { return error('export_node_frame_header: missing tenant arena') }
		return arena.export_node_frame_header(node_idx, page_tokens, kv_bytes, index_bytes, recurrent_bytes, payload_sha256)
	}
	depth_pages, prefix_tokens := rt.verify_node_under_active_root(node_idx,
		'export_node_frame_header')!
	node := &rt.nodes[node_idx]
	eff_page_tokens := if page_tokens > 0 { page_tokens } else { u32(rt.page_tokens) }
	mut flags := u32(0)
	if index_bytes > 0 {
		flags |= codecs.radix_flag_has_index
	}
	if node.gdn_checkpoint_id >= 0 || recurrent_bytes > 0 {
		flags |= codecs.radix_flag_has_recurrent
	}
	hdr := codecs.RadixFrameHeader{
		fmt_ver:         codecs.radix_frame_fmt_ver
		page_tokens:     eff_page_tokens
		n_tokens:        u32(node.tokens.len)
		flags:           flags
		depth_pages:     depth_pages
		prefix_tokens:   prefix_tokens
		kv_bytes:        kv_bytes
		index_bytes:     index_bytes
		recurrent_bytes: recurrent_bytes
		reserved:        0
		node_key:        node.key_sha256
		parent_key:      rt.nodes[node.parent].key_sha256
		payload_sha256:  payload_sha256
	}
	return codecs.encode_radix_frame_header(hdr)
}

// validate_node_frame_header decodes a 160-byte cold-node header and verifies that
// node_key and parent_key match the live RadixTree node chain.
pub fn (rt &RadixTree) validate_node_frame_header(node_idx int, raw []u8) !codecs.RadixFrameHeader {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		arena := rt.lookup_tenant_arena() or { return error('validate_node_frame_header: missing tenant arena') }
		return arena.validate_node_frame_header(node_idx, raw)
	}
	_, _ := rt.verify_node_under_active_root(node_idx, 'validate_node_frame_header')!
	node := &rt.nodes[node_idx]
	hdr := codecs.decode_radix_frame_header(raw)!
	if hdr.node_key != node.key_sha256 {
		return error('validate_node_frame_header: node_key mismatch for node ${node_idx}')
	}
	if hdr.parent_key != rt.nodes[node.parent].key_sha256 {
		return error('validate_node_frame_header: parent_key mismatch for node ${node_idx}')
	}
	if hdr.n_tokens != u32(node.tokens.len) {
		return error('validate_node_frame_header: n_tokens mismatch (${hdr.n_tokens} != ${node.tokens.len})')
	}
	return hdr
}

pub struct RadixRecurrentAncestor {
pub:
	ancestor_idx      int
	gdn_checkpoint_id int
	gap_node_indices  []int
	gap_tokens        int
}

// find_nearest_recurrent_ancestor walks parent links from node_idx with cycle protection
// to find the nearest alive ancestor holding a valid GDN recurrent checkpoint.
pub fn (rt &RadixTree) find_nearest_recurrent_ancestor(node_idx int) ?RadixRecurrentAncestor {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return none }).find_nearest_recurrent_ancestor(node_idx)
	}
	if node_idx < 0 || node_idx >= rt.nodes.len {
		return none
	}
	mut visited := map[int]bool{}
	mut gap_rev := []int{}
	mut gap_toks := 0
	mut cur := node_idx
	for steps := 0; steps < rt.nodes.len; steps++ {
		if cur < 0 || cur >= rt.nodes.len || cur in visited {
			return none
		}
		visited[cur] = true
		node := &rt.nodes[cur]
		if !node.alive {
			return none
		}
		if node.gdn_checkpoint_id >= 0 {
			mut gap := []int{len: gap_rev.len}
			for i := 0; i < gap_rev.len; i++ {
				gap[i] = gap_rev[gap_rev.len - 1 - i]
			}
			return RadixRecurrentAncestor{
				ancestor_idx:      cur
				gdn_checkpoint_id: node.gdn_checkpoint_id
				gap_node_indices:  gap
				gap_tokens:        gap_toks
			}
		}
		gap_rev << cur
		gap_toks += node.tokens.len
		if node.parent < 0 {
			break
		}
		cur = node.parent
	}
	return none
}
