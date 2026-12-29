module ple

import os
import sync
import sys

pub struct PleShardLoc {
pub:
	name      string
	offset    u64
	length    u64
	num_rows  i64
	row_words int
}

pub struct PleTable {
pub:
	markov_active bool
pub mut:
	hot_rows_cap       int
	file_path          string
	data_offset        u64
	file_open          bool
	fd                 os.File
	mmap_ptr           voidptr
	mmap_len           u64
	hot_cache          map[u32][]u8
	hot_freq           map[u32]u32
	hot_tick           map[u32]u64
	hot_ring           []u32
	hot_hand           int
	shard_hot_cache    map[i64][]u8
	shard_hot_freq     map[i64]u32
	shard_hot_tick     map[i64]u64
	shard_hot_ring     []i64
	shard_hot_hand     int
	bf16_hot_cap       int
	bf16_hot_sets      int
	bf16_hot_shift     u32
	bf16_hot_tags      []i64
	bf16_hot_data      []u8
	bf16_hot_next      []u8
	bf16_miss_idxs     []int
	bf16_miss_gids     []i64
	bf16_miss_srcs     []voidptr
	bf16_miss_sets     []int
	bf16_raw_scratch   []u8
	vram_hot_ptrs      map[u32]voidptr
	vram_hot_order     []u32
	vram_hot_mu        &sync.Mutex = sync.new_mutex()
	state_mu           &sync.Mutex = sync.new_mutex()
	tick               u64
	markov_counts      map[u32]map[u32]u32
	markov_top         map[u32][]u32
	hot_hits           u64
	vram_hits          u64
	disk_reads         u64
	evictions          u64
	prefetched         u64
	ple_prefix         string
	metadata_loaded    bool
	raw_bf16           bool
	fp32_hot_cache     &PleHotRowCache = unsafe { nil }
	fp32_hot_mu        &sync.Mutex = sync.new_mutex()
	raw_f16            bool
	ngram_size         int = 3
	heads_per_ngram    int = 8
	num_heads          int = 16
	head_dim           int = 160
	eos_token_id       i64 = 248044
	row_words          int = 31
	row_bytes          int = 62
	trellis_k          int = 3
	rows_per_shard     i64
	total_rows         i64
	shards             []PleShardLoc
	head_vocab_sizes   []i64
	head_offsets       []i64
	layer_multipliers  []i64
	head_bias_f16      []u16
	// FITQ-backed tables keep the decoded f16/bf16 row payload in memory
	// (concatenated shards at fitq_shard_offsets) instead of mmapping a file.
	fitq_backed        bool
	fitq_rows          []u8
	fitq_shard_offsets []u64
}

// trim_mmap_rss_1gib issues madvise(MADV_DONTNEED) in 1 GiB slices to release
// cold page-cache pages from large mmap tables without stalling the VM subsystem.
pub fn trim_mmap_rss_1gib(base voidptr, total_len u64) int {
	if base == unsafe { nil } || total_len == 0 {
		return 0
	}
	slice_bytes := u64(1) << 30
	mut off := u64(0)
	mut slices := 0
	for off < total_len {
		rem := total_len - off
		len := if rem > slice_bytes { slice_bytes } else { rem }
		_ = sys.madvise(unsafe { voidptr(u64(base) + off) }, len, sys.madv_dontneed)
		off += len
		slices++
	}
	return slices
}

// ple_resident_admit checks whether a large mmap PLE table can safely reside
// in host RAM while preserving at least reserve_headroom_bytes (default 1 GiB).
pub fn ple_resident_admit(ple_bytes u64, avail_ram_bytes u64, reserve_headroom_bytes u64) bool {
	if ple_bytes == 0 {
		return false
	}
	headroom := if reserve_headroom_bytes > 0 {
		reserve_headroom_bytes
	} else {
		ple_min_headroom_bytes
	}
	if avail_ram_bytes <= headroom {
		return false
	}
	return ple_bytes <= (avail_ram_bytes - headroom)
}

pub fn (mut pt PleTable) trim_mmap_rss() int {
	return trim_mmap_rss_1gib(pt.mmap_ptr, pt.mmap_len)
}
