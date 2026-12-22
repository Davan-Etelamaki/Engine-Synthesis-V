module kv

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
	model_fp                 u64
	lora_id                  string
	kv_codec                 string
	tier_pt                  &PageTable = unsafe { nil }
	lru_heap                 []EvictHeapEntry
	lru_heap_pos             map[int]int
	lru_heap_ready           bool
	img_span_hash_cache      map[u64]u64
	last_replaced_ckpt       int = -1
}

pub fn (mut rt RadixTree) set_cache_salt(model_fp u64, lora_id string, kv_codec string) {
	if rt.model_fp == model_fp && rt.lora_id == lora_id && rt.kv_codec == kv_codec {
		return
	}
	if rt.tier_pt != unsafe { nil } {
		mut pids := []int{}
		for n in rt.nodes {
			if !n.alive {
				continue
			}
			if n.page_id >= 0 {
				pids << n.page_id
			}
			for cpid in n.compacted_page_ids {
				if cpid >= 0 {
					pids << cpid
				}
			}
		}
		if pids.len > 0 {
			unsafe {
				rt.tier_pt.unpin_pages(pids)
			}
		}
	}
	rt.model_fp = model_fp
	rt.lora_id = lora_id
	rt.kv_codec = kv_codec
	root := RadixNode{
		page_id:  -1
		parent:   -1
		children: map[u64]int{}
		alive:    true
	}
	rt.nodes = [root]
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
}

pub fn (rt &RadixTree) salt_hash() u64 {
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
	h = splitmix64(h)
	return if h == 0 { u64(1) } else { h }
}

pub fn new_radix_tree() RadixTree {
	root := RadixNode{
		page_id:  -1
		parent:   -1
		children: map[u64]int{}
		alive:    true
	}
	return RadixTree{
		nodes:               [root]
		free_nodes:          []int{}
		lru_heap:            []EvictHeapEntry{}
		lru_heap_pos:        map[int]int{}
		lru_heap_ready:      true
		img_span_hash_cache: map[u64]u64{}
	}
}

@[inline]
fn hash_token_block_salted(block []u32, salt u64) u64 {
	mut h := if salt == 0 {
		u64(0xcbf29ce484222325)
	} else {
		splitmix64(u64(0xcbf29ce484222325) ^ salt)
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

pub struct RadixImageSpan {
pub:
	start_pos  int
	num_tokens int
	grid_t     int
	grid_h     int
	grid_w     int
	img_hash   u64
	embeds_f16 []u16
	span_hash  u64
}

fn image_span_cache_key(span &RadixImageSpan) u64 {
	grid_3d := ((u64(u32(span.grid_t)) & u64(0x1fffff)) << 42) | ((u64(u32(span.grid_h)) & u64(0x1fffff)) << 21) | (u64(u32(span.grid_w)) & u64(0x1fffff))
	return splitmix64(grid_3d ^ splitmix64(span.img_hash) ^ (u64(span.embeds_f16.len) * u64(0x9e3779b97f4a7c15)))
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
	keys_u64 := rt.build_multimodal_radix_keys_u64_cached(tokens, spans)
	return rt.insert_prefix_with_keys_u64_tracked(tokens, keys_u64, page_ids, page_size,
		gdn_checkpoint_id, photon_coarse_len)
}

pub fn (mut rt RadixTree) match_prefix_multimodal(tokens []u32, spans []RadixImageSpan, page_size int) RadixPrefixMatch {
	keys_u64 := rt.build_multimodal_radix_keys_u64_cached(tokens, spans)
	return rt.match_prefix_with_keys_u64(keys_u64, page_size)
}

pub fn (mut rt RadixTree) insert_prefix_with_keys_u64_tracked(tokens []u32, keys_u64 []u64, page_ids []int, page_size int, gdn_checkpoint_id int, photon_coarse_len int) (int, []int) {
	if page_size <= 0 || keys_u64.len < page_size || tokens.len != keys_u64.len || page_ids.len == 0 {
		return -1, []int{}
	}
	if rt.nodes.len == 0 {
		rt.nodes << RadixNode{
			page_id:  -1
			parent:   -1
			children: map[u64]int{}
			alive:    true
		}
	}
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
	mut cur := 0
	mut inserted_pids := []int{cap: num_blocks}
	mut completed := true
	for b := 0; b < num_blocks; b++ {
		start := b * page_size
		block_toks := radix_toks[start..start + page_size]
		block_keys := keys_u64[start..start + page_size]
		h := hash_token_block_salted(block_toks, salt)
		parent_ch := if cur == 0 { salt } else { rt.nodes[cur].chained_hash }
		ch := chain_page_hash(parent_ch, h)
		pid := page_ids[b]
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
		rt.on_node_vram_added(new_idx)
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

pub fn (mut rt RadixTree) match_prefix_with_keys_u64(keys_u64 []u64, page_size int) RadixPrefixMatch {
	if page_size <= 0 || keys_u64.len < page_size || rt.nodes.len == 0 {
		return RadixPrefixMatch{}
	}
	radix_toks := keys_u64_to_radix_tokens(keys_u64)
	salt := rt.salt_hash()
	num_blocks := keys_u64.len / page_size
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
		block_toks := radix_toks[start..start + page_size]
		block_keys := keys_u64[start..start + page_size]
		h := hash_token_block_salted(block_toks, salt)
		child_idx := rt.nodes[cur].children[h] or { break }
		mut node := &rt.nodes[child_idx]
		if !node.alive || (node.page_id < 0 && node.offloaded_phash == 0) {
			break
		}
		if node.keys_u64.len == page_size {
			if node.keys_u64 != block_keys {
				break
			}
		} else if node.keys_u64.len > page_size && node.keys_u64.len % page_size == 0
			&& start + node.keys_u64.len <= keys_u64.len {
			if keys_u64[start..start + node.keys_u64.len] != node.keys_u64 {
				break
			}
		} else if node.keys_u64.len == 0 && node.tokens.len == page_size {
			if node.tokens != block_toks {
				break
			}
		} else if node.keys_u64.len == 0 && node.tokens.len > page_size
			&& node.tokens.len % page_size == 0 && start + node.tokens.len <= radix_toks.len {
			if radix_toks[start..start + node.tokens.len] != node.tokens {
				break
			}
		} else {
			break
		}
		span_blocks := if node.keys_u64.len > 0 {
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
	base := RadixPrefixMatch{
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
	if rt.tier_pt != unsafe { nil } {
		return rt.extend_match_with_tiers(base, radix_toks, page_size, rt.tier_pt)
	}
	return base
}

@[inline]
pub fn chain_page_hash(parent_hash u64, block_hash u64) u64 {
	mut h := splitmix64(parent_hash ^ 0x9e3779b97f4a7c15)
	h = splitmix64(h ^ (block_hash + 0x517cc1b727220a95))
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
			page_id:  -1
			parent:   -1
			children: map[u64]int{}
			alive:    true
		}
	}
	mut num_blocks := tokens.len / page_size
	if page_ids.len < num_blocks {
		num_blocks = page_ids.len
	}
	if num_blocks <= 0 {
		return -1, []int{}
	}
	salt := rt.salt_hash()
	rt.last_replaced_ckpt = -1
	rt.access_tick++
	mut cur := 0
	mut inserted_pids := []int{cap: num_blocks}
	mut completed := true
	for b := 0; b < num_blocks; b++ {
		start := b * page_size
		block := tokens[start..start + page_size]
		h := hash_token_block_salted(block, salt)
		parent_ch := if cur == 0 { salt } else { rt.nodes[cur].chained_hash }
		ch := chain_page_hash(parent_ch, h)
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
			tokens:       block.clone()
			page_id:      pid
			parent:       cur
			children:     map[u64]int{}
			last_access:  rt.access_tick
			alive:        true
			gdsf_base_l:  rt.gdsf_clock
			size_pages:   1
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
		rt.on_node_vram_added(new_idx)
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
	return rt.extend_match_with_tiers(base, tokens, page_size, pt)
}

fn (rt &RadixTree) extend_match_with_tiers(base RadixPrefixMatch, tokens []u32, page_size int, pt &PageTable) RadixPrefixMatch {
	if pt == unsafe { nil } || page_size <= 0 || tokens.len < page_size {
		return base
	}
	num_blocks := tokens.len / page_size
	matched_blocks := base.page_ids.len
	if matched_blocks >= num_blocks {
		return base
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
	mut extra_hashes := []u64{}
	for b := matched_blocks; b < num_blocks; b++ {
		start := b * page_size
		prev = chain_page_hash(prev, hash_token_block_salted(tokens[start..start + page_size], salt))
		if !pt.has_offloaded_prefix_page(prev) {
			break
		}
		if extra_hashes.cap == 0 {
			extra_hashes = []u64{cap: num_blocks - matched_blocks}
		}
		extra_hashes << prev
	}
	if extra_hashes.len == 0 {
		return base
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
	salt := rt.salt_hash()
	rt.access_tick++
	for b := 0; b < num_blocks; {
		start := b * page_size
		block := tokens[start..start + page_size]
		h := hash_token_block_salted(block, salt)
		child_idx := rt.nodes[cur].children[h] or { break }
		mut node := &rt.nodes[child_idx]
		if !node.alive || (node.page_id < 0 && node.offloaded_phash == 0) {
			break
		}
		node_toks := node.tokens
		if node_toks.len == page_size {
			if node_toks != block {
				break
			}
			node.last_access = rt.access_tick
			node.access_count++
			node.gdsf_base_l = rt.gdsf_clock
			if rt.lru_heap_ready && node.vram_child_count == 0 && node.page_id >= 0 {
				rt.lru_heap_upsert(child_idx)
			}
			matched_pages << node.page_id
			matched_node_indices << child_idx
			matched_offloaded_hashes << node.offloaded_phash
			last_node = child_idx
			if node.gdn_checkpoint_id >= 0 {
				best_gdn_ckpt = node.gdn_checkpoint_id
				best_gdn_tokens = (b + 1) * page_size
				best_photon_coarse = node.photon_coarse_len
			}
			cur = child_idx
			b++
		} else if node_toks.len > page_size && node_toks.len % page_size == 0
			&& start + node_toks.len <= tokens.len {
			if tokens[start..start + node_toks.len] != node_toks {
				break
			}
			span_blocks := node_toks.len / page_size
			node.last_access = rt.access_tick
			node.access_count++
			node.gdsf_base_l = rt.gdsf_clock
			if rt.lru_heap_ready && node.vram_child_count == 0 && node.page_id >= 0 {
				rt.lru_heap_upsert(child_idx)
			}
			off_phash := node.offloaded_phash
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
			matched_offloaded_hashes << off_phash
			last_node = child_idx
			if node.gdn_checkpoint_id >= 0 {
				best_gdn_ckpt = node.gdn_checkpoint_id
				best_gdn_tokens = (b + span_blocks) * page_size
				best_photon_coarse = node.photon_coarse_len
			}
			cur = child_idx
			b += span_blocks
		} else {
			break
		}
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
