module codecs

import math

// Standardized cross-layer Value-vector block similarity index with right-neighbor
// chunk expansion, and seekable GDN radix milestone checkpoint table supporting
// O(log N) binary-search restore to the nearest prior verified milestone.

pub const value_block_index_max_entries = 4096
pub const gdn_milestone_max_checkpoints = 1024

pub struct ValueBlockIndexConfig {
pub:
	num_layers int
	head_dim   int
	block_size int = 16
	eps        f64 = 1e-6
}

pub struct ValueBlockEntry {
pub:
	block_id  int
	token_pos int
	layer_v   [][]f32
}

pub struct ValueBlockScore {
pub:
	block_id          int
	score             f64
	is_right_neighbor bool
}

pub struct ValueBlockIndex {
pub:
	cfg ValueBlockIndexConfig
pub mut:
	entries      []ValueBlockEntry
	count        int
	mean         [][]f64
	m2           [][]f64
	inv_sd       [][]f64
	max_block_id int = -1
}

pub struct GdnMilestoneCheckpoint {
pub:
	token_pos       int
	prefix_hash     u64
	conv_state      []f32
	recurrent_state []f32
	state_checksum  u32
}

pub struct GdnRadixMilestoneTable {
pub:
	conv_len         int
	recurrent_len    int
	milestone_stride int
pub mut:
	checkpoints []GdnMilestoneCheckpoint
}

pub struct GdnSeekResult {
pub:
	found               bool
	milestone_pos       int
	replay_tokens       int
	binary_search_steps int
	checkpoint          GdnMilestoneCheckpoint
}

// Create a new standardized cross-layer ValueBlockIndex.
pub fn new_value_block_index(cfg ValueBlockIndexConfig) !ValueBlockIndex {
	if cfg.num_layers <= 0 || cfg.head_dim <= 0 || cfg.block_size <= 0 {
		return error('num_layers, head_dim, and block_size must be > 0')
	}
	if cfg.eps <= 0.0 || math.is_nan(cfg.eps) || math.is_inf(cfg.eps, 0) {
		return error('eps must be finite and > 0')
	}
	mut mean := [][]f64{len: cfg.num_layers}
	mut m2 := [][]f64{len: cfg.num_layers}
	mut inv_sd := [][]f64{len: cfg.num_layers}
	for l := 0; l < cfg.num_layers; l++ {
		mean[l] = []f64{len: cfg.head_dim}
		m2[l] = []f64{len: cfg.head_dim}
		inv_sd[l] = []f64{len: cfg.head_dim, init: 1.0}
	}
	return ValueBlockIndex{
		cfg:          cfg
		entries:      []ValueBlockEntry{}
		count:        0
		mean:         mean
		m2:           m2
		inv_sd:       inv_sd
		max_block_id: -1
	}
}

// Append one token's V-vectors across selected layers and update per-dimension running (mean, inv_sd).
pub fn (mut idx ValueBlockIndex) add_token_values(token_pos int, layer_v [][]f32) ! {
	if token_pos < 0 {
		return error('token_pos must be >= 0')
	}
	if layer_v.len != idx.cfg.num_layers {
		return error('layer_v length ${layer_v.len} != num_layers ${idx.cfg.num_layers}')
	}
	for l := 0; l < idx.cfg.num_layers; l++ {
		if layer_v[l].len != idx.cfg.head_dim {
			return error('layer ${l} dim ${layer_v[l].len} != head_dim ${idx.cfg.head_dim}')
		}
		for d := 0; d < idx.cfg.head_dim; d++ {
			vf := f64(layer_v[l][d])
			if math.is_nan(vf) || math.is_inf(vf, 0) {
				return error('non-finite V value at layer ${l}, dim ${d}')
			}
		}
	}

	// Welford online update for per-(layer, dim) mean and variance.
	idx.count++
	n := f64(idx.count)
	for l := 0; l < idx.cfg.num_layers; l++ {
		for d := 0; d < idx.cfg.head_dim; d++ {
			x := f64(layer_v[l][d])
			delta := x - idx.mean[l][d]
			idx.mean[l][d] += delta / n
			delta2 := x - idx.mean[l][d]
			idx.m2[l][d] += delta * delta2
			variance := if idx.count > 1 { idx.m2[l][d] / n } else { 0.0 }
			idx.inv_sd[l][d] = 1.0 / math.sqrt(variance + idx.cfg.eps)
		}
	}

	bid := token_pos / idx.cfg.block_size
	if bid > idx.max_block_id {
		idx.max_block_id = bid
	}
	mut copied := [][]f32{cap: idx.cfg.num_layers}
	for l := 0; l < idx.cfg.num_layers; l++ {
		copied << layer_v[l].clone()
	}
	if idx.entries.len >= value_block_index_max_entries {
		drop := idx.entries.len - value_block_index_max_entries + 1
		idx.entries.delete_many(0, drop)
	}
	idx.entries << ValueBlockEntry{
		block_id:  bid
		token_pos: token_pos
		layer_v:   copied
	}
}

// Return a copy of running (mean, inv_sd) for a selected layer.
pub fn (idx &ValueBlockIndex) running_stats(layer int) !([]f64, []f64) {
	if layer < 0 || layer >= idx.cfg.num_layers {
		return error('layer ${layer} out of range [0, ${idx.cfg.num_layers})')
	}
	return idx.mean[layer].clone(), idx.inv_sd[layer].clone()
}

fn standardized_cosine(a []f32, b []f32, mean []f64, inv_sd []f64) f64 {
	mut dot := f64(0.0)
	mut na := f64(0.0)
	mut nb := f64(0.0)
	for d := 0; d < a.len; d++ {
		za := (f64(a[d]) - mean[d]) * inv_sd[d]
		zb := (f64(b[d]) - mean[d]) * inv_sd[d]
		dot += za * zb
		na += za * za
		nb += zb * zb
	}
	denom := math.sqrt(na * nb)
	if denom <= 1e-12 {
		return 0.0
	}
	return dot / denom
}

// Score indexed blocks against one or more query tokens using standardized cross-layer
// cosine similarity, per-block max reduction, cross-block z-score accumulation sum(max(0, z_b)),
// and optional right-neighbor (b + 1) chunk expansion to avoid split-fact boundaries.
pub fn (idx &ValueBlockIndex) query_blocks(query_tokens [][][]f32, top_k int, expand_right_neighbor bool) ![]ValueBlockScore {
	if idx.entries.len == 0 {
		return error('ValueBlockIndex is empty')
	}
	if query_tokens.len == 0 {
		return error('query_tokens must be non-empty')
	}
	if top_k <= 0 {
		return error('top_k must be > 0')
	}
	for qt_idx, qt in query_tokens {
		if qt.len != idx.cfg.num_layers {
			return error('query_tokens[${qt_idx}] layer count ${qt.len} != ${idx.cfg.num_layers}')
		}
		for l := 0; l < idx.cfg.num_layers; l++ {
			if qt[l].len != idx.cfg.head_dim {
				return error('query_tokens[${qt_idx}][${l}] dim ${qt[l].len} != ${idx.cfg.head_dim}')
			}
			for v in qt[l] {
				vf := f64(v)
				if math.is_nan(vf) || math.is_inf(vf, 0) {
					return error('non-finite query value')
				}
			}
		}
	}

	num_blocks := idx.max_block_id + 1
	mut has_block := []bool{len: num_blocks}
	for e in idx.entries {
		has_block[e.block_id] = true
	}

	mut acc_score := []f64{len: num_blocks}
	mut best_per_block := []f64{len: num_blocks}
	for qt in query_tokens {
		for b := 0; b < num_blocks; b++ {
			best_per_block[b] = -1e30
		}
		for e in idx.entries {
			mut sim := f64(0.0)
			for l := 0; l < idx.cfg.num_layers; l++ {
				sim += standardized_cosine(qt[l], e.layer_v[l], idx.mean[l], idx.inv_sd[l])
			}
			if sim > best_per_block[e.block_id] {
				best_per_block[e.block_id] = sim
			}
		}

		// Compute mean and std across active blocks for z-score normalization.
		mut active_n := 0
		mut mu := f64(0.0)
		for b := 0; b < num_blocks; b++ {
			if has_block[b] {
				mu += best_per_block[b]
				active_n++
			}
		}
		if active_n == 0 {
			continue
		}
		mu /= f64(active_n)
		mut var_sum := f64(0.0)
		for b := 0; b < num_blocks; b++ {
			if has_block[b] {
				d := best_per_block[b] - mu
				var_sum += d * d
			}
		}
		sd := math.sqrt(var_sum / f64(active_n))
		if sd > 1e-12 {
			for b := 0; b < num_blocks; b++ {
				if has_block[b] {
					z := (best_per_block[b] - mu) / sd
					if z > 0.0 {
						acc_score[b] += z
					}
				}
			}
		}
	}

	mut ranked := []ValueBlockScore{}
	for b := 0; b < num_blocks; b++ {
		if has_block[b] {
			ranked << ValueBlockScore{
				block_id:          b
				score:             acc_score[b]
				is_right_neighbor: false
			}
		}
	}
	ranked.sort_with_compare(fn (a &ValueBlockScore, b &ValueBlockScore) int {
		if a.score > b.score {
			return -1
		}
		if a.score < b.score {
			return 1
		}
		if a.block_id < b.block_id {
			return -1
		}
		if a.block_id > b.block_id {
			return 1
		}
		return 0
	})

	k := if top_k < ranked.len { top_k } else { ranked.len }
	mut selected := ranked[0..k].clone()

	if !expand_right_neighbor {
		return selected
	}

	mut included := map[int]bool{}
	for s in selected {
		included[s.block_id] = true
	}
	mut expanded := selected.clone()
	for s in selected {
		rn := s.block_id + 1
		if rn < num_blocks && has_block[rn] && !included[rn] {
			included[rn] = true
			expanded << ValueBlockScore{
				block_id:          rn
				score:             acc_score[rn]
				is_right_neighbor: true
			}
		}
	}
	return expanded
}

// Compute IEEE CRC32 checksum over GDN (conv_state, recurrent_state) floats.
pub fn gdn_checkpoint_checksum(conv_state []f32, recurrent_state []f32) u32 {
	mut crc := u32(0xffffffff)
	for v in conv_state {
		bits := math.f32_bits(v)
		for shift := 0; shift < 32; shift += 8 {
			b := u8((bits >> u32(shift)) & 0xff)
			crc ^= u32(b)
			for bit := 0; bit < 8; bit++ {
				if (crc & 1) != 0 {
					crc = (crc >> 1) ^ u32(0xedb88320)
				} else {
					crc >>= 1
				}
			}
		}
	}
	for v in recurrent_state {
		bits := math.f32_bits(v)
		for shift := 0; shift < 32; shift += 8 {
			b := u8((bits >> u32(shift)) & 0xff)
			crc ^= u32(b)
			for bit := 0; bit < 8; bit++ {
				if (crc & 1) != 0 {
					crc = (crc >> 1) ^ u32(0xedb88320)
				} else {
					crc >>= 1
				}
			}
		}
	}
	return ~crc
}

// Create a seekable GDN radix milestone checkpoint table.
pub fn new_gdn_radix_milestone_table(conv_len int, recurrent_len int, milestone_stride int) !GdnRadixMilestoneTable {
	if conv_len <= 0 || recurrent_len <= 0 || milestone_stride <= 0 {
		return error('conv_len, recurrent_len, and milestone_stride must be > 0')
	}
	return GdnRadixMilestoneTable{
		conv_len:         conv_len
		recurrent_len:    recurrent_len
		milestone_stride: milestone_stride
		checkpoints:      []GdnMilestoneCheckpoint{}
	}
}

// Record (or update) a GDN (conv_state, recurrent_state) milestone at `token_pos`,
// maintaining checkpoints in strictly sorted ascending order for O(log N) binary search.
pub fn (mut tbl GdnRadixMilestoneTable) record_milestone(token_pos int, prefix_hash u64, conv_state []f32, recurrent_state []f32) ! {
	if token_pos < 0 {
		return error('token_pos must be >= 0')
	}
	if conv_state.len != tbl.conv_len {
		return error('conv_state length ${conv_state.len} != ${tbl.conv_len}')
	}
	if recurrent_state.len != tbl.recurrent_len {
		return error('recurrent_state length ${recurrent_state.len} != ${tbl.recurrent_len}')
	}
	for v in conv_state {
		vf := f64(v)
		if math.is_nan(vf) || math.is_inf(vf, 0) {
			return error('non-finite value in conv_state')
		}
	}
	for v in recurrent_state {
		vf := f64(v)
		if math.is_nan(vf) || math.is_inf(vf, 0) {
			return error('non-finite value in recurrent_state')
		}
	}

	cp := GdnMilestoneCheckpoint{
		token_pos:       token_pos
		prefix_hash:     prefix_hash
		conv_state:      conv_state.clone()
		recurrent_state: recurrent_state.clone()
		state_checksum:  gdn_checkpoint_checksum(conv_state, recurrent_state)
	}

	// Fast-path append when monotonic.
	if tbl.checkpoints.len == 0 || token_pos > tbl.checkpoints[tbl.checkpoints.len - 1].token_pos {
		if tbl.checkpoints.len >= gdn_milestone_max_checkpoints {
			drop := tbl.checkpoints.len - gdn_milestone_max_checkpoints + 1
			tbl.checkpoints.delete_many(0, drop)
		}
		tbl.checkpoints << cp
		return
	}

	// Binary search insertion / upsert position.
	mut lo := 0
	mut hi := tbl.checkpoints.len - 1
	for lo <= hi {
		mid := lo + (hi - lo) / 2
		mp := tbl.checkpoints[mid].token_pos
		if mp == token_pos {
			tbl.checkpoints[mid] = cp
			return
		} else if mp < token_pos {
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	tbl.checkpoints.insert(lo, cp)
}

// O(log N) binary-search restore to the nearest prior milestone with token_pos <= target_pos.
// Verifies state_checksum before returning; fails on corrupted state.
pub fn (tbl &GdnRadixMilestoneTable) seek_nearest_prior(target_pos int) !GdnSeekResult {
	if target_pos < 0 {
		return error('target_pos must be >= 0')
	}
	if tbl.checkpoints.len == 0 {
		return GdnSeekResult{
			found:               false
			milestone_pos:       -1
			replay_tokens:       target_pos
			binary_search_steps: 0
		}
	}

	mut lo := 0
	mut hi := tbl.checkpoints.len - 1
	mut best_idx := -1
	mut steps := 0
	for lo <= hi {
		steps++
		mid := lo + (hi - lo) / 2
		if tbl.checkpoints[mid].token_pos <= target_pos {
			best_idx = mid
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	if best_idx < 0 {
		return GdnSeekResult{
			found:               false
			milestone_pos:       -1
			replay_tokens:       target_pos
			binary_search_steps: steps
		}
	}

	cp := tbl.checkpoints[best_idx]
	calc_crc := gdn_checkpoint_checksum(cp.conv_state, cp.recurrent_state)
	if calc_crc != cp.state_checksum {
		return error('corrupted GDN milestone at token_pos ${cp.token_pos}: stored=0x${cp.state_checksum:08x} calc=0x${calc_crc:08x}')
	}
	return GdnSeekResult{
		found:               true
		milestone_pos:       cp.token_pos
		replay_tokens:       target_pos - cp.token_pos
		binary_search_steps: steps
		checkpoint:          cp
	}
}

// Branch-aware radix seek: binary-searches for nearest prior milestone <= target_pos,
// then verifies its prefix_hash against `branch_hashes[pos]`, stepping back to the
// deepest common ancestor milestone if the suffix branch diverged.
pub fn (tbl &GdnRadixMilestoneTable) seek_branch_milestone(target_pos int, branch_hashes map[int]u64) !GdnSeekResult {
	if target_pos < 0 {
		return error('target_pos must be >= 0')
	}
	if tbl.checkpoints.len == 0 {
		return GdnSeekResult{
			found:               false
			milestone_pos:       -1
			replay_tokens:       target_pos
			binary_search_steps: 0
		}
	}

	mut lo := 0
	mut hi := tbl.checkpoints.len - 1
	mut idx := -1
	mut steps := 0
	for lo <= hi {
		steps++
		mid := lo + (hi - lo) / 2
		if tbl.checkpoints[mid].token_pos <= target_pos {
			idx = mid
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	for idx >= 0 {
		cp := tbl.checkpoints[idx]
		if cp.token_pos in branch_hashes && branch_hashes[cp.token_pos] == cp.prefix_hash {
			calc_crc := gdn_checkpoint_checksum(cp.conv_state, cp.recurrent_state)
			if calc_crc != cp.state_checksum {
				return error('corrupted GDN milestone at token_pos ${cp.token_pos}')
			}
			return GdnSeekResult{
				found:               true
				milestone_pos:       cp.token_pos
				replay_tokens:       target_pos - cp.token_pos
				binary_search_steps: steps
				checkpoint:          cp
			}
		}
		idx--
	}
	return GdnSeekResult{
		found:               false
		milestone_pos:       -1
		replay_tokens:       target_pos
		binary_search_steps: steps
	}
}

// Prune all milestones strictly after `cutoff_pos` (e.g., on speculative rollback or eviction).
pub fn (mut tbl GdnRadixMilestoneTable) prune_after(cutoff_pos int) int {
	if tbl.checkpoints.len == 0 {
		return 0
	}
	mut keep := tbl.checkpoints.len
	for keep > 0 && tbl.checkpoints[keep - 1].token_pos > cutoff_pos {
		keep--
	}
	removed := tbl.checkpoints.len - keep
	if removed > 0 {
		tbl.checkpoints = tbl.checkpoints[0..keep].clone()
	}
	return removed
}
