module kv

pub struct RadixNode {
pub mut:
	block_hash         u64
	chained_hash       u64
	tokens             []u32
	page_id            int = -1
	compacted_page_ids []int
	offloaded_phash    u64
	offloaded_to_ram   bool
	parent             int = -1
	children           map[u64]int
	last_access        u64
	access_count       u32
	reuse_hits         u32
	disk_persisted     bool
	ref_count          int
	alive              bool = true
	gdn_checkpoint_id  int  = -1
	photon_coarse_len  int
	fence_epoch        u64
	gdsf_base_l        f64
	size_pages         int = 1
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
	gdn_checkpoint_id  int = -1
	gdn_matched_tokens int
	photon_coarse_len  int
}

pub struct RadixTree {
pub mut:
	nodes                    []RadixNode
	free_nodes               []int
	access_tick              u64
	total_pages              int
	gdsf_clock               f64
	completed_fence_epoch    u64
	gdsf_evictions           u64
	compacted_interior_nodes u64
	tier_pt                  &PageTable = unsafe { nil }
}

pub fn new_radix_tree() RadixTree {
	root := RadixNode{
		page_id: -1
		parent: -1
		children: map[u64]int{}
		alive: true
	}
	return RadixTree{
		nodes: [root]
		free_nodes: []int{}
	}
}

@[inline]
fn hash_token_block(block []u32) u64 {
	mut h := u64(0xcbf29ce484222325)
	for tok in block {
		h = chain_token_hash(h, tok)
	}
	return h
}

@[inline]
pub fn hash_image_content_token(img_hash u64) u32 {
	return u32(0x80000000) | u32((img_hash ^ (img_hash >> 32)) & 0x7fffffff)
}

pub struct RadixImageSpan {
pub:
	start_pos  int
	num_tokens int
	grid_t     int
	grid_h     int
	grid_w     int
	img_hash   u64
	embeds_f16 []u16
}

// hash_image_span_content computes a deterministic 64-bit FNV-1a digest of an
// image/video span's grid geometry, explicit content hash, and patch embedding bytes.
pub fn hash_image_span_content(grid_t int, grid_h int, grid_w int, img_hash u64, embeds_f16 []u16) u64 {
	mut h := u64(0xcbf29ce484222325)
	prime := u64(0x100000001b3)
	dims := [u64(grid_t), u64(grid_h), u64(grid_w), img_hash, u64(embeds_f16.len)]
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
	h = splitmix64(h)
	return if h == 0 { u64(1) } else { h }
}

@[inline]
pub fn hash_image_span_key_u64_at(span_hash u64, offset int, orig_tok u32) u64 {
	mixed := splitmix64(span_hash ^ (u64(u32(offset)) * u64(0x9e3779b97f4a7c15)) ^ u64(orig_tok))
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
		span_hash := hash_image_span_content(span.grid_t, span.grid_h, span.grid_w, span.img_hash,
			span.embeds_f16)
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
		span_hash := hash_image_span_content(span.grid_t, span.grid_h, span.grid_w, span.img_hash,
			span.embeds_f16)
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
	radix_toks := build_multimodal_radix_tokens(tokens, spans)
	return rt.insert_prefix_with_state_tracked(radix_toks, page_ids, page_size, gdn_checkpoint_id,
		photon_coarse_len)
}

pub fn (mut rt RadixTree) match_prefix_multimodal(tokens []u32, spans []RadixImageSpan, page_size int) RadixPrefixMatch {
	radix_toks := build_multimodal_radix_tokens(tokens, spans)
	return rt.match_prefix_full(radix_toks, page_size)
}

@[inline]
pub fn chain_page_hash(parent_hash u64, block_hash u64) u64 {
	mut h := splitmix64(parent_hash ^ 0x9e3779b97f4a7c15)
	h = splitmix64(h ^ (block_hash + 0x517cc1b727220a95))
	return if h == 0 { u64(1) } else { h }
}

pub fn compute_block_chained_hashes(tokens []u32, page_size int) []u64 {
	if page_size <= 0 || tokens.len < page_size {
		return []u64{}
	}
	num_blocks := tokens.len / page_size
	mut out := []u64{cap: num_blocks}
	mut prev := u64(0)
	for b := 0; b < num_blocks; b++ {
		start := b * page_size
		block := tokens[start..start + page_size]
		bh := hash_token_block(block)
		prev = chain_page_hash(prev, bh)
		out << prev
	}
	return out
}

pub fn (rt &RadixTree) node_chained_hash(node_idx int) u64 {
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
	if page_size <= 0 || tokens.len < page_size || page_ids.len == 0 {
		return -1, []int{}
	}
	if rt.nodes.len == 0 {
		rt.nodes << RadixNode{
			page_id: -1
			parent: -1
			children: map[u64]int{}
			alive: true
		}
	}
	mut num_blocks := tokens.len / page_size
	if page_ids.len < num_blocks {
		num_blocks = page_ids.len
	}
	if num_blocks <= 0 {
		return -1, []int{}
	}
	rt.access_tick++
	mut cur := 0
	mut inserted_pids := []int{}
	mut completed := true
	for b := 0; b < num_blocks; b++ {
		start := b * page_size
		block := tokens[start..start + page_size]
		h := hash_token_block(block)
		ch := chain_page_hash(rt.nodes[cur].chained_hash, h)
		pid := page_ids[b]
		if child_idx := rt.nodes[cur].children[h] {
			if rt.nodes[child_idx].alive {
				if rt.nodes[child_idx].tokens != block {
					// Hash collision with a different token block: never overwrite live page_id.
					completed = false
					break
				}
				if rt.nodes[child_idx].chained_hash == 0 {
					rt.nodes[child_idx].chained_hash = ch
				}
				if rt.nodes[child_idx].page_id < 0 {
					rt.nodes[child_idx].page_id = pid
					rt.nodes[child_idx].offloaded_phash = 0
					rt.total_pages++
					inserted_pids << pid
				}
				rt.nodes[child_idx].last_access = rt.access_tick
				rt.nodes[child_idx].access_count++
				rt.nodes[child_idx].gdsf_base_l = rt.gdsf_clock
				cur = child_idx
				continue
			}
		}
		node := RadixNode{
			block_hash: h
			chained_hash: ch
			tokens: block.clone()
			page_id: pid
			parent: cur
			children: map[u64]int{}
			last_access: rt.access_tick
			alive: true
			gdsf_base_l: rt.gdsf_clock
			size_pages: 1
		}
		mut new_idx := -1
		if rt.free_nodes.len > 0 {
			new_idx = rt.free_nodes.pop()
			rt.nodes[new_idx] = node
		} else {
			new_idx = rt.nodes.len
			rt.nodes << node
		}
		rt.nodes[cur].children[h] = new_idx
		rt.total_pages++
		inserted_pids << pid
		cur = new_idx
	}
	if completed && cur > 0 {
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

pub fn (mut rt RadixTree) clear_gdn_checkpoint(ckpt_id int) {
	if ckpt_id < 0 {
		return
	}
	for i := 1; i < rt.nodes.len; i++ {
		if rt.nodes[i].alive && rt.nodes[i].gdn_checkpoint_id == ckpt_id {
			rt.nodes[i].gdn_checkpoint_id = -1
			rt.nodes[i].photon_coarse_len = 0
		}
	}
}

pub fn (mut rt RadixTree) attach_state(node_idx int, gdn_checkpoint_id int, photon_coarse_len int) bool {
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	if gdn_checkpoint_id >= 0 {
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
	if rt.tier_pt != unsafe { nil } {
		return rt.match_prefix_with_tiers(tokens, page_size, rt.tier_pt)
	}
	return rt.match_prefix_vram_only(tokens, page_size)
}

// match_prefix_with_tiers matches the deepest prefix across resident RadixTree
// nodes and deeper RAM/DiskTier pages keyed by block chained hashes, preventing
// a shallower VRAM prefix from shadowing deeper offloaded/disk-persisted pages.
pub fn (mut rt RadixTree) match_prefix_with_tiers(tokens []u32, page_size int, pt &PageTable) RadixPrefixMatch {
	base := rt.match_prefix_vram_only(tokens, page_size)
	if pt == unsafe { nil } || page_size <= 0 || tokens.len < page_size {
		return base
	}
	num_blocks := tokens.len / page_size
	matched_blocks := base.page_ids.len
	if matched_blocks >= num_blocks {
		return base
	}
	chashes := compute_block_chained_hashes(tokens, page_size)
	mut extra_hashes := []u64{}
	for b := matched_blocks; b < num_blocks && b < chashes.len; b++ {
		if !pt.has_offloaded_prefix_page(chashes[b]) {
			break
		}
		extra_hashes << chashes[b]
	}
	if extra_hashes.len == 0 {
		return base
	}
	mut page_ids := base.page_ids.clone()
	mut node_indices := base.node_indices.clone()
	mut offloaded_hashes := base.offloaded_hashes.clone()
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
		gdn_checkpoint_id:  base.gdn_checkpoint_id
		gdn_matched_tokens: base.gdn_matched_tokens
		photon_coarse_len:  base.photon_coarse_len
	}
}

fn (mut rt RadixTree) match_prefix_vram_only(tokens []u32, page_size int) RadixPrefixMatch {
	if page_size <= 0 || tokens.len < page_size || rt.nodes.len == 0 {
		return RadixPrefixMatch{}
	}
	num_blocks := tokens.len / page_size
	mut cur := 0
	mut matched_pages := []int{cap: num_blocks}
	mut matched_node_indices := []int{cap: num_blocks}
	mut matched_offloaded_hashes := []u64{cap: num_blocks}
	mut last_node := -1
	mut best_gdn_ckpt := -1
	mut best_gdn_tokens := 0
	mut best_photon_coarse := 0
	rt.access_tick++
	for b := 0; b < num_blocks; {
		start := b * page_size
		block := tokens[start..start + page_size]
		h := hash_token_block(block)
		child_idx := rt.nodes[cur].children[h] or { break }
		if !rt.nodes[child_idx].alive
			|| (rt.nodes[child_idx].page_id < 0 && rt.nodes[child_idx].offloaded_phash == 0) {
			break
		}
		node_toks := rt.nodes[child_idx].tokens
		if node_toks.len == page_size {
			if node_toks != block {
				break
			}
			rt.nodes[child_idx].last_access = rt.access_tick
			rt.nodes[child_idx].access_count++
			rt.nodes[child_idx].gdsf_base_l = rt.gdsf_clock
			matched_pages << rt.nodes[child_idx].page_id
			matched_node_indices << child_idx
			matched_offloaded_hashes << rt.nodes[child_idx].offloaded_phash
			last_node = child_idx
			if rt.nodes[child_idx].gdn_checkpoint_id >= 0 {
				best_gdn_ckpt = rt.nodes[child_idx].gdn_checkpoint_id
				best_gdn_tokens = (b + 1) * page_size
				best_photon_coarse = rt.nodes[child_idx].photon_coarse_len
			}
			cur = child_idx
			b++
		} else if node_toks.len > page_size && node_toks.len % page_size == 0
			&& start + node_toks.len <= tokens.len {
			if tokens[start..start + node_toks.len] != node_toks {
				break
			}
			span_blocks := node_toks.len / page_size
			rt.nodes[child_idx].last_access = rt.access_tick
			rt.nodes[child_idx].access_count++
			rt.nodes[child_idx].gdsf_base_l = rt.gdsf_clock
			for cpid in rt.nodes[child_idx].compacted_page_ids {
				matched_pages << cpid
				matched_node_indices << child_idx
				matched_offloaded_hashes << rt.nodes[child_idx].offloaded_phash
			}
			matched_pages << rt.nodes[child_idx].page_id
			matched_node_indices << child_idx
			matched_offloaded_hashes << rt.nodes[child_idx].offloaded_phash
			last_node = child_idx
			if rt.nodes[child_idx].gdn_checkpoint_id >= 0 {
				best_gdn_ckpt = rt.nodes[child_idx].gdn_checkpoint_id
				best_gdn_tokens = (b + span_blocks) * page_size
				best_photon_coarse = rt.nodes[child_idx].photon_coarse_len
			}
			cur = child_idx
			b += span_blocks
		} else {
			break
		}
	}
	return RadixPrefixMatch{
		matched_tokens: matched_pages.len * page_size
		page_ids: matched_pages
		node_indices: matched_node_indices
		offloaded_hashes: matched_offloaded_hashes
		last_node_idx: last_node
		gdn_checkpoint_id: best_gdn_ckpt
		gdn_matched_tokens: best_gdn_tokens
		photon_coarse_len: best_photon_coarse
	}
}

pub fn (mut rt RadixTree) evict_vram_lru_to_offload(need_pages int, phash_fn fn (int, u64) u64) []RadixEvictVictim {
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []RadixEvictVictim{}
	}
	mut victims := []RadixEvictVictim{cap: need_pages}
	for victims.len < need_pages {
		mut best_idx := -1
		mut best_worth := u64(0xffffffffffffffff)
		mut best_tick := u64(0xffffffffffffffff)
		for i := 1; i < rt.nodes.len; i++ {
			n := rt.nodes[i]
			if !n.alive || n.page_id < 0 || n.ref_count > 0 {
				continue
			}
			mut has_vram_child := false
			for _, cidx in n.children {
				if cidx >= 0 && cidx < rt.nodes.len && rt.nodes[cidx].alive
					&& rt.nodes[cidx].page_id >= 0 {
					has_vram_child = true
					break
				}
			}
			if has_vram_child {
				continue
			}
			worth := u64(1) + u64(n.access_count)
			if worth < best_worth || (worth == best_worth && n.last_access < best_tick) {
				best_worth = worth
				best_tick = n.last_access
				best_idx = i
			}
		}
		if best_idx < 0 {
			break
		}
		pid := rt.nodes[best_idx].page_id
		bh := rt.nodes[best_idx].block_hash
		ckpt_id := rt.nodes[best_idx].gdn_checkpoint_id
		raw_ph := phash_fn(best_idx, bh)
		ph := if raw_ph == 0 { u64(1) } else { raw_ph }
		victims << RadixEvictVictim{
			node_idx: best_idx
			page_id: pid
			block_hash: bh
			gdn_checkpoint_id: ckpt_id
		}
		rt.nodes[best_idx].page_id = -1
		_ = rt.mark_node_offloaded_ram(best_idx, ph)
		if rt.total_pages > 0 {
			rt.total_pages--
		}
	}
	return victims
}

pub fn (mut rt RadixTree) promote_node_to_vram(node_idx int, pid int) {
	if node_idx <= 0 || node_idx >= rt.nodes.len || pid < 0 {
		return
	}
	if !rt.nodes[node_idx].alive || rt.nodes[node_idx].page_id >= 0 {
		return
	}
	rt.access_tick++
	rt.nodes[node_idx].page_id = pid
	rt.nodes[node_idx].offloaded_phash = 0
	rt.nodes[node_idx].last_access = rt.access_tick
	rt.total_pages++
}

pub fn (mut rt RadixTree) drop_offloaded_node(node_idx int) {
	if node_idx <= 0 || node_idx >= rt.nodes.len {
		return
	}
	if !rt.nodes[node_idx].alive || rt.nodes[node_idx].page_id >= 0
		|| rt.nodes[node_idx].children.len > 0 {
		return
	}
	parent_idx := rt.nodes[node_idx].parent
	h := rt.nodes[node_idx].block_hash
	if parent_idx >= 0 && parent_idx < rt.nodes.len {
		rt.nodes[parent_idx].children.delete(h)
	}
	rt.nodes[node_idx].alive = false
	rt.nodes[node_idx].chained_hash = 0
	rt.nodes[node_idx].offloaded_phash = 0
	rt.nodes[node_idx].tokens = []u32{}
	rt.nodes[node_idx].gdn_checkpoint_id = -1
	rt.nodes[node_idx].photon_coarse_len = 0
	rt.nodes[node_idx].access_count = 0
	rt.nodes[node_idx].reuse_hits = 0
	rt.nodes[node_idx].disk_persisted = false
	rt.free_nodes << node_idx
}

pub fn (mut rt RadixTree) evict_lru(need_pages int) []int {
	evicted_pages, _ := rt.evict_lru_with_checkpoints(need_pages)
	return evicted_pages
}

pub fn (mut rt RadixTree) evict_lru_with_checkpoints(need_pages int) ([]int, []int) {
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []int{}, []int{}
	}
	mut evicted := []int{cap: need_pages}
	mut evicted_ckpts := []int{}
	for evicted.len < need_pages {
		mut best_idx := -1
		mut best_worth := u64(0xffffffffffffffff)
		mut best_tick := u64(0xffffffffffffffff)
		for i := 1; i < rt.nodes.len; i++ {
			n := rt.nodes[i]
			if !n.alive || n.page_id < 0 || n.children.len > 0 || n.ref_count > 0 {
				continue
			}
			worth := u64(1) + u64(n.access_count)
			if worth < best_worth || (worth == best_worth && n.last_access < best_tick) {
				best_worth = worth
				best_tick = n.last_access
				best_idx = i
			}
		}
		if best_idx < 0 {
			break
		}
		pid := rt.nodes[best_idx].page_id
		ckpt_id := rt.nodes[best_idx].gdn_checkpoint_id
		parent_idx := rt.nodes[best_idx].parent
		h := rt.nodes[best_idx].block_hash
		if parent_idx >= 0 && parent_idx < rt.nodes.len {
			rt.nodes[parent_idx].children.delete(h)
		}
		rt.nodes[best_idx].alive = false
		rt.nodes[best_idx].chained_hash = 0
		rt.nodes[best_idx].page_id = -1
		rt.nodes[best_idx].offloaded_phash = 0
		rt.nodes[best_idx].tokens = []u32{}
		rt.nodes[best_idx].gdn_checkpoint_id = -1
		rt.nodes[best_idx].photon_coarse_len = 0
		rt.nodes[best_idx].access_count = 0
		rt.nodes[best_idx].reuse_hits = 0
		rt.nodes[best_idx].disk_persisted = false
		rt.free_nodes << best_idx
		if rt.total_pages > 0 {
			rt.total_pages--
		}
		evicted << pid
		if ckpt_id >= 0 {
			evicted_ckpts << ckpt_id
		}
	}
	return evicted, evicted_ckpts
}

pub fn (rt &RadixTree) cached_pages() int {
	return rt.total_pages
}

// ---- Offload-Aware GDSF Clock VRAM Eviction, Interior Compaction & Fence Retirement ----

pub struct GdsfEvictConfig {
pub:
	recompute_cost_ns   f64 = 100000.0 // High cost for VRAM-only unoffloaded pages
	ram_reload_cost_ns  f64 = 5000.0   // Low cost when already offloaded to host RAM
	disk_reload_cost_ns f64 = 25000.0  // Medium cost when persisted to NVMe/disk
}

pub struct GdsfEvictResult {
pub:
	victims     []RadixEvictVictim
	clock_after f64
	skipped_fenced int
}

pub struct InteriorCompactionResult {
pub:
	compacted_nodes    int
	retained_milestones int
	skipped_fenced     int
}

// compute_gdsf_priority computes H_p = L + (freq * cost_p) / size_p.
pub fn compute_gdsf_priority(clock_l f64, freq u32, cost_p f64, size_p int) f64 {
	eff_freq := if freq > 0 { f64(freq) } else { 1.0 }
	eff_size := if size_p > 0 { f64(size_p) } else { 1.0 }
	eff_cost := if cost_p > 0.0 { cost_p } else { 0.0 }
	return clock_l + (eff_freq * eff_cost) / eff_size
}

pub fn (mut rt RadixTree) mark_node_offloaded_ram(node_idx int, phash u64) bool {
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	rt.nodes[node_idx].offloaded_to_ram = true
	if phash != 0 {
		rt.nodes[node_idx].offloaded_phash = phash
	}
	return true
}

pub fn (mut rt RadixTree) set_node_fence_epoch(node_idx int, fence_epoch u64) bool {
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	rt.nodes[node_idx].fence_epoch = fence_epoch
	return true
}

pub fn (mut rt RadixTree) advance_fence_epoch(completed_epoch u64) u64 {
	if completed_epoch > rt.completed_fence_epoch {
		rt.completed_fence_epoch = completed_epoch
	}
	return rt.completed_fence_epoch
}

pub fn (rt &RadixTree) is_node_fence_retired(node_idx int) bool {
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	fe := rt.nodes[node_idx].fence_epoch
	return fe == 0 || fe <= rt.completed_fence_epoch
}

// evict_vram_gdsf evicts up to need_pages leaf VRAM nodes using offload-aware
// Greedy-Dual-Size-Frequency (GDSF) clock priority H_p = L + (freq * cost_p) / size_p.
// Nodes with an in-flight async DMA/offload fence (fence_epoch > completed_fence_epoch)
// are never recycled until the fence retires.
pub fn (mut rt RadixTree) evict_vram_gdsf(need_pages int, cfg GdsfEvictConfig) GdsfEvictResult {
	if need_pages <= 0 || rt.total_pages <= 0 {
		return GdsfEvictResult{
			victims: []RadixEvictVictim{}
			clock_after: rt.gdsf_clock
		}
	}
	mut victims := []RadixEvictVictim{cap: need_pages}
	mut skipped_fenced := 0
	for victims.len < need_pages {
		mut best_idx := -1
		mut best_h := f64(1e300)
		mut best_tick := u64(0xffffffffffffffff)
		for i := 1; i < rt.nodes.len; i++ {
			n := rt.nodes[i]
			if !n.alive || n.page_id < 0 || n.ref_count > 0 {
				continue
			}
			// Only evict VRAM leaves (no VRAM-resident children).
			mut has_vram_child := false
			for _, cidx in n.children {
				if cidx >= 0 && cidx < rt.nodes.len && rt.nodes[cidx].alive
					&& rt.nodes[cidx].page_id >= 0 {
					has_vram_child = true
					break
				}
			}
			if has_vram_child {
				continue
			}
			if !rt.is_node_fence_retired(i) {
				skipped_fenced++
				continue
			}
			cost_p := if n.offloaded_to_ram || n.offloaded_phash != 0 {
				cfg.ram_reload_cost_ns
			} else if n.disk_persisted {
				cfg.disk_reload_cost_ns
			} else {
				cfg.recompute_cost_ns
			}
			freq := u32(1) + n.access_count + n.reuse_hits
			size_p := if n.size_pages > 0 { n.size_pages } else { 1 }
			h_p := compute_gdsf_priority(n.gdsf_base_l, freq, cost_p, size_p)
			if h_p < best_h || (h_p == best_h && n.last_access < best_tick) {
				best_h = h_p
				best_tick = n.last_access
				best_idx = i
			}
		}
		if best_idx < 0 {
			break
		}
		if best_h > rt.gdsf_clock {
			rt.gdsf_clock = best_h
		}
		pid := rt.nodes[best_idx].page_id
		bh := rt.nodes[best_idx].block_hash
		ckpt_id := rt.nodes[best_idx].gdn_checkpoint_id
		victims << RadixEvictVictim{
			node_idx: best_idx
			page_id: pid
			block_hash: bh
			gdn_checkpoint_id: ckpt_id
		}
		rt.nodes[best_idx].page_id = -1
		if rt.nodes[best_idx].offloaded_phash == 0 && rt.nodes[best_idx].offloaded_to_ram {
			rt.nodes[best_idx].offloaded_phash = if bh != 0 { bh } else { u64(1) }
		}
		if rt.total_pages > 0 {
			rt.total_pages--
		}
		rt.gdsf_evictions++
	}
	return GdsfEvictResult{
		victims: victims
		clock_after: rt.gdsf_clock
		skipped_fenced: skipped_fenced
	}
}

// compact_interior_checkpoints compresses redundant single-child unpinned interior
// nodes into their sole child while keeping checkpoint milestones (gdn_checkpoint_id >= 0),
// branch points (children.len > 1), pinned nodes (ref_count > 0), and fence-active nodes
// intact so prefix sharing never fragments and prefix lookup remains exact.
pub fn (mut rt RadixTree) compact_interior_checkpoints() InteriorCompactionResult {
	mut compacted := 0
	mut retained_milestones := 0
	mut skipped_fenced := 0
	mut changed := true
	for changed {
		changed = false
		for i := 1; i < rt.nodes.len; i++ {
			if !rt.nodes[i].alive {
				continue
			}
			if rt.nodes[i].children.len != 1 {
				continue
			}
			if rt.nodes[i].gdn_checkpoint_id >= 0 {
				continue
			}
			if rt.nodes[i].ref_count > 0 {
				continue
			}
			if !rt.is_node_fence_retired(i) {
				skipped_fenced++
				continue
			}
			mut only_child := -1
			for _, cidx in rt.nodes[i].children {
				only_child = cidx
				break
			}
			if only_child <= 0 || only_child >= rt.nodes.len || !rt.nodes[only_child].alive {
				continue
			}
			if !rt.is_node_fence_retired(only_child) {
				skipped_fenced++
				continue
			}
			parent_idx := rt.nodes[i].parent
			if parent_idx < 0 || parent_idx >= rt.nodes.len || !rt.nodes[parent_idx].alive {
				continue
			}
			// Merge node i into only_child: prepend i's tokens and page_ids to only_child.
			mut merged_tokens := []u32{cap: rt.nodes[i].tokens.len + rt.nodes[only_child].tokens.len}
			merged_tokens << rt.nodes[i].tokens
			merged_tokens << rt.nodes[only_child].tokens
			mut merged_pids := []int{cap: rt.nodes[i].compacted_page_ids.len + 1 + rt.nodes[only_child].compacted_page_ids.len}
			merged_pids << rt.nodes[i].compacted_page_ids
			merged_pids << rt.nodes[i].page_id
			merged_pids << rt.nodes[only_child].compacted_page_ids
			rt.nodes[only_child].tokens = merged_tokens
			rt.nodes[only_child].compacted_page_ids = merged_pids
			rt.nodes[only_child].block_hash = rt.nodes[i].block_hash
			rt.nodes[only_child].parent = parent_idx
			rt.nodes[only_child].size_pages += if rt.nodes[i].size_pages > 0 {
				rt.nodes[i].size_pages
			} else {
				1
			}
			// Re-link parent -> only_child under i's leading block_hash.
			rt.nodes[parent_idx].children[rt.nodes[i].block_hash] = only_child
			// Retire interior node i to free_nodes.
			rt.nodes[i].alive = false
			rt.nodes[i].children = map[u64]int{}
			rt.nodes[i].tokens = []u32{}
			rt.nodes[i].compacted_page_ids = []int{}
			rt.nodes[i].page_id = -1
			rt.nodes[i].offloaded_phash = 0
			rt.nodes[i].offloaded_to_ram = false
			rt.nodes[i].fence_epoch = 0
			rt.nodes[i].gdn_checkpoint_id = -1
			rt.nodes[i].photon_coarse_len = 0
			rt.nodes[i].size_pages = 1
			rt.free_nodes << i
			rt.compacted_interior_nodes++
			compacted++
			changed = true
			break
		}
	}
	for i := 1; i < rt.nodes.len; i++ {
		if rt.nodes[i].alive && rt.nodes[i].gdn_checkpoint_id >= 0 {
			retained_milestones++
		}
	}
	return InteriorCompactionResult{
		compacted_nodes: compacted
		retained_milestones: retained_milestones
		skipped_fenced: skipped_fenced
	}
}

// ---- D7-13: Deterministic Greedy ResponseCache (O(1) lookup for identical (prompt, params)) ----

pub struct GreedyResponseParams {
pub:
	temperature     f32
	top_p           f32 = 1.0
	top_k           int
	max_tokens      int
	seed            i64
	grammar_hash    u64
	model_fp_hash   u64
	stop_words_hash u64
}

pub struct ResponseCacheEntry {
pub:
	key_hi        u64
	key_lo        u64
	prompt_tokens []u32
	output_tokens []u32
	finish_reason string
	inserted_tick u64
}

pub struct ResponseCache {
pub:
	capacity int = 256
pub mut:
	entries map[u64]ResponseCacheEntry
	order   []u64
	tick    u64
	hits    u64
	misses  u64
	bypass  u64
}

pub fn new_response_cache(capacity int) ResponseCache {
	return ResponseCache{
		capacity: if capacity > 0 { capacity } else { 256 }
		entries:  map[u64]ResponseCacheEntry{}
		order:    []u64{}
	}
}

pub fn is_deterministic_greedy(params GreedyResponseParams) bool {
	return params.temperature <= 0.0
}

pub fn response_cache_key(prompt_tokens []u32, params GreedyResponseParams) (u64, u64) {
	mut h0 := u64(0xcbf29ce484222325) ^ params.model_fp_hash
	mut h1 := u64(0x9e3779b97f4a7c15) ^ params.grammar_hash
	h0 = splitmix64(h0 ^ u64(params.max_tokens) ^ (u64(params.top_k) << 32))
	h1 = splitmix64(h1 ^ u64(params.seed) ^ params.stop_words_hash)
	for tok in prompt_tokens {
		h0 = splitmix64(h0 ^ u64(tok) ^ 0x517cc1b727220a95)
		h1 = splitmix64(h1 ^ (u64(tok) * 0xbf58476d1ce4e5b9) ^ h0)
	}
	return h0, h1
}

pub fn (mut c ResponseCache) get(prompt_tokens []u32, params GreedyResponseParams) ?ResponseCacheEntry {
	if !is_deterministic_greedy(params) {
		c.bypass++
		return none
	}
	khi, klo := response_cache_key(prompt_tokens, params)
	entry := c.entries[khi] or {
		c.misses++
		return none
	}
	// Exact collision guard: verify both 128-bit digest halves and exact prompt token sequence.
	if entry.key_lo != klo || entry.prompt_tokens.len != prompt_tokens.len {
		c.misses++
		return none
	}
	for i := 0; i < prompt_tokens.len; i++ {
		if entry.prompt_tokens[i] != prompt_tokens[i] {
			c.misses++
			return none
		}
	}
	c.hits++
	return entry
}

pub fn (mut c ResponseCache) put(prompt_tokens []u32, params GreedyResponseParams, output_tokens []u32, finish_reason string) bool {
	if !is_deterministic_greedy(params) || prompt_tokens.len == 0 {
		c.bypass++
		return false
	}
	khi, klo := response_cache_key(prompt_tokens, params)
	if khi !in c.entries && c.entries.len >= c.capacity && c.order.len > 0 {
		oldest := c.order[0]
		c.order.delete(0)
		c.entries.delete(oldest)
	}
	c.tick++
	if khi !in c.entries {
		c.order << khi
	}
	c.entries[khi] = ResponseCacheEntry{
		key_hi:        khi
		key_lo:        klo
		prompt_tokens: prompt_tokens.clone()
		output_tokens: output_tokens.clone()
		finish_reason: finish_reason
		inserted_tick: c.tick
	}
	return true
}
