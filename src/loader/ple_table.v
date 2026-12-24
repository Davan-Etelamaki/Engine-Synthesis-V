module loader

import cuda
import encoding.binary
import math
import os
import substrate

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

fn ple_checked_madvise(addr voidptr, len u64, advice int, label string) int {
	rc := C.madvise(addr, len, advice)
	if rc != 0 {
		eprintln('[ple_table] WARNING: madvise(${label}, advice=${advice}, len=${len}) returned ${rc}')
	}
	return rc
}

fn ple_checked_fadvise(fd int, offset i64, len i64, advice int, label string) int {
	rc := C.posix_fadvise(fd, offset, len, advice)
	if rc != 0 {
		eprintln('[ple_table] WARNING: posix_fadvise(${label}, advice=${advice}, off=${offset}, len=${len}) returned ${rc}')
	}
	return rc
}

fn (mut p PleTable) try_mmap_and_advise() {
	if !p.file_open || p.fd.fd < 0 {
		return
	}
	ple_checked_fadvise(p.fd.fd, 0, 0, C.POSIX_FADV_RANDOM, 'try_mmap_random')
	if p.mmap_ptr != unsafe { nil } {
		return
	}
	fsize := os.file_size(p.file_path)
	if fsize == 0 {
		return
	}
	ptr := C.mmap(unsafe { nil }, fsize, C.PROT_READ, C.MAP_PRIVATE, p.fd.fd, 0)
	if ptr == unsafe { nil } || ptr == unsafe { voidptr(~u64(0)) } {
		return
	}
	p.mmap_ptr = ptr
	p.mmap_len = fsize
	ple_checked_madvise(ptr, fsize, C.MADV_RANDOM, 'try_mmap_random')
}

pub fn new_ple_table(file_path string, data_offset u64, hot_rows_cap int, markov_active bool) PleTable {
	mut file_open := false
	mut f := os.File{
		fd: -1
	}
	if opened := os.open(file_path) {
		if opened.fd >= 0 {
			f = opened
			file_open = true
		}
	}
	mut p := PleTable{
		file_path:       file_path
		data_offset:     data_offset
		hot_rows_cap:    hot_rows_cap
		markov_active:   markov_active
		file_open:       file_open
		fd:              f
		hot_cache:       map[u32][]u8{}
		hot_freq:        map[u32]u32{}
		hot_tick:        map[u32]u64{}
		shard_hot_cache: map[i64][]u8{}
		shard_hot_freq:  map[i64]u32{}
		shard_hot_tick:  map[i64]u64{}
		vram_hot_ptrs:   map[u32]voidptr{}
		markov_counts:   map[u32]map[u32]u32{}
		markov_top:      map[u32][]u32{}
	}
	p.try_mmap_and_advise()
	return p
}

pub fn (mut p PleTable) close() {
	p.fp32_hot_mu.lock()
	if p.fp32_hot_cache != unsafe { nil } {
		p.fp32_hot_cache.free()
		p.fp32_hot_cache = unsafe { nil }
	}
	p.fp32_hot_mu.unlock()
	p.vram_hot_mu.lock()
	p.vram_hot_ptrs.clear()
	p.vram_hot_order.clear()
	p.vram_hot_mu.unlock()
	if p.fitq_backed {
		p.fitq_rows = []u8{}
		p.fitq_shard_offsets = []u64{}
		return
	}
	if p.mmap_ptr != unsafe { nil } && p.mmap_len > 0 {
		trimmed := p.trim_mmap_rss()
		if trimmed <= 0 {
			eprintln('[ple_table] WARNING: trim_mmap_rss on ${p.file_path} returned ${trimmed}')
		}
		C.munmap(p.mmap_ptr, p.mmap_len)
		p.mmap_ptr = unsafe { nil }
		p.mmap_len = 0
	}
	if p.file_open {
		p.fd.close()
		p.file_open = false
	}
}

pub fn (mut pt PleTable) preload_ram() int {
	if pt.fitq_backed {
		// FITQ rows are already decoded in memory; nothing to page in.
		return 0
	}
	if pt.mmap_ptr == unsafe { nil } {
		pt.try_mmap_and_advise()
	}
	if pt.mmap_ptr == unsafe { nil } || pt.mmap_len == 0 {
		return 0
	}
	mut preload_bytes := pt.mmap_len
	if pt.shards.len > 0 {
		page_mask := ~u64(4095)
		mut shard_bytes := u64(0)
		for s in pt.shards {
			abs_off := pt.data_offset + s.offset
			if s.length == 0 || abs_off >= pt.mmap_len {
				continue
			}
			p_start := abs_off & page_mask
			mut p_end := (abs_off + s.length + u64(4095)) & page_mask
			if p_end > pt.mmap_len {
				p_end = pt.mmap_len
			}
			if p_end > p_start {
				shard_bytes += p_end - p_start
			}
		}
		if shard_bytes == 0 {
			return 0
		}
		preload_bytes = if shard_bytes < pt.mmap_len { shard_bytes } else { pt.mmap_len }
	}
	cuda.guard_host_ram_alloc(preload_bytes, 'loader.ple_table.preload_ram') or {
		eprintln('[ple_table] preload_ram skipped: ${err}')
		return 0
	}
	hw := cuda.probe_hardware_resources('/')
	if !hw.meminfo_ok
		|| !ple_resident_admit(preload_bytes, hw.effective_available_bytes, ple_min_headroom_bytes) {
		eprintln('[ple_table] preload_ram skipped: host RAM admission denied (req=${preload_bytes}, avail=${hw.effective_available_bytes}, meminfo_ok=${hw.meminfo_ok})')
		return 0
	}
	mut advised := 0
	if pt.shards.len > 0 {
		page_mask := ~u64(4095)
		for s in pt.shards {
			abs_off := pt.data_offset + s.offset
			if s.length == 0 || abs_off >= pt.mmap_len {
				continue
			}
			p_start := abs_off & page_mask
			mut p_end := (abs_off + s.length + u64(4095)) & page_mask
			if p_end > pt.mmap_len {
				p_end = pt.mmap_len
			}
			if p_end > p_start {
				ple_checked_madvise(unsafe { voidptr(u64(pt.mmap_ptr) + p_start) }, p_end - p_start,
					3 /* MADV_WILLNEED */, 'preload_ram_shard')
				advised++
			}
		}
		return advised
	}
	ple_checked_madvise(pt.mmap_ptr, pt.mmap_len, 3 /* MADV_WILLNEED */, 'preload_ram_full')
	return 1
}

struct MarkovPair {
	cnt u32
	tok u32
}

const markov_max_keys = 4096
const markov_max_succ_per_key = 64

pub fn (mut p PleTable) update_markov(prev_tok u32, next_tok u32) {
	if !p.markov_active {
		return
	}
	if prev_tok !in p.markov_counts && p.markov_counts.len >= markov_max_keys {
		// Evict one existing key deterministically to cap memory usage.
		for k, _ in p.markov_counts {
			p.markov_counts.delete(k)
			p.markov_top.delete(k)
			break
		}
	}
	mut cmap := if prev_tok in p.markov_counts {
		unsafe { p.markov_counts[prev_tok].clone() }
	} else {
		map[u32]u32{}
	}
	if next_tok !in cmap && cmap.len >= markov_max_succ_per_key {
		mut min_tok := u32(0)
		mut min_cnt := u32(0xffffffff)
		mut found := false
		for tok, cnt in cmap {
			if !found || cnt < min_cnt {
				min_tok = tok
				min_cnt = cnt
				found = true
			}
		}
		if found {
			cmap.delete(min_tok)
		}
	}
	cmap[next_tok] = (cmap[next_tok] or { u32(0) }) + 1
	p.markov_counts[prev_tok] = cmap.clone()

	// Recompute top-4 highest-frequency successors
	mut pairs := []MarkovPair{cap: cmap.len}
	for tok, cnt in cmap {
		pairs << MarkovPair{
			cnt: cnt
			tok: tok
		}
	}
	pairs.sort_with_compare(fn (a &MarkovPair, b &MarkovPair) int {
		if a.cnt > b.cnt {
			return -1
		}
		if a.cnt < b.cnt {
			return 1
		}
		if a.tok < b.tok {
			return -1
		}
		if a.tok > b.tok {
			return 1
		}
		return 0
	})
	limit := if pairs.len < 4 { pairs.len } else { 4 }
	mut top := []u32{cap: limit}
	for i := 0; i < limit; i++ {
		top << pairs[i].tok
	}
	p.markov_top[prev_tok] = top
}

pub fn (p &PleTable) predict_top4(prev_tok u32) []u32 {
	return p.markov_top[prev_tok] or { []u32{} }
}

pub fn (mut p PleTable) is_vram_hot(tok_id u32) bool {
	p.vram_hot_mu.lock()
	defer {
		p.vram_hot_mu.unlock()
	}
	return tok_id in p.vram_hot_ptrs
}

// vram_hot_drop_unlocked removes a row from both the pointer map and the LRU order
// (including any duplicate/stale order entries) so the two stay one invariant.
fn (mut p PleTable) vram_hot_drop_unlocked(tok_id u32) {
	p.vram_hot_ptrs.delete(tok_id)
	mut i := 0
	for i < p.vram_hot_order.len {
		if p.vram_hot_order[i] == tok_id {
			p.vram_hot_order.delete(i)
		} else {
			i++
		}
	}
}

// vram_hot_order_unlocked repairs the map/order invariant before a VRAM-hot
// update: duplicate order entries are collapsed to their first occurrence, and
// if the order still outnumbers the map every stale entry is dropped.
fn (mut p PleTable) vram_hot_order_unlocked() {
	mut seen := map[u32]bool{}
	mut i := 0
	for i < p.vram_hot_order.len {
		tok := p.vram_hot_order[i]
		if tok in seen {
			p.vram_hot_order.delete(i)
		} else {
			seen[tok] = true
			i++
		}
	}
	if p.vram_hot_order.len > p.vram_hot_ptrs.len {
		mut j := 0
		for j < p.vram_hot_order.len {
			if p.vram_hot_order[j] !in p.vram_hot_ptrs {
				p.vram_hot_order.delete(j)
			} else {
				j++
			}
		}
	}
}

pub fn (mut p PleTable) promote_to_vram_hot(tok_id u32, dev_ptr voidptr) {
	if dev_ptr == unsafe { nil } {
		return
	}
	p.vram_hot_mu.lock()
	defer {
		p.vram_hot_mu.unlock()
	}
	if p.hot_rows_cap <= 0 {
		return
	}
	p.vram_hot_order_unlocked()
	if tok_id in p.vram_hot_ptrs {
		p.vram_hot_ptrs[tok_id] = dev_ptr
		// LRU touch: drop every existing occurrence and re-append at the MRU end.
		mut i := 0
		for i < p.vram_hot_order.len {
			if p.vram_hot_order[i] == tok_id {
				p.vram_hot_order.delete(i)
			} else {
				i++
			}
		}
		p.vram_hot_order << tok_id
		return
	}
	for p.vram_hot_ptrs.len >= p.hot_rows_cap {
		if p.vram_hot_order.len > 0 {
			victim := p.vram_hot_order[0]
			p.vram_hot_drop_unlocked(victim)
		} else {
			// Defensive: if the order list ever missed entries, evict an arbitrary
			// map key through the same helper so order and map cannot desync.
			mut victim := u32(0)
			mut found := false
			for k, _ in p.vram_hot_ptrs {
				victim = k
				found = true
				break
			}
			if !found {
				break
			}
			p.vram_hot_drop_unlocked(victim)
		}
	}
	p.vram_hot_ptrs[tok_id] = dev_ptr
	p.vram_hot_order << tok_id
}

fn (mut p PleTable) evict_lru_one() {
	if p.hot_cache.len == 0 {
		return
	}
	mut victim := u32(0)
	mut min_tick := u64(0xFFFFFFFFFFFFFFFF)
	mut found := false
	for k, _ in p.hot_cache {
		t := p.hot_tick[k] or { u64(0) }
		if !found || t < min_tick {
			min_tick = t
			victim = k
			found = true
		}
	}
	if found {
		p.hot_cache.delete(victim)
		p.hot_tick.delete(victim)
		p.hot_freq.delete(victim)
		p.evictions++
	}
}

pub fn (mut p PleTable) read_row_bytes(rel_offset u64, nbytes int) ![]u8 {
	if p.fitq_backed {
		if nbytes <= 0 {
			return []u8{}
		}
		off := rel_offset
		if off > u64(p.fitq_rows.len) || u64(nbytes) > u64(p.fitq_rows.len) - off {
			return error('FITQ PLE row read out of range: off=${off} nbytes=${nbytes} total=${p.fitq_rows.len}')
		}
		mut buf := []u8{len: nbytes}
		unsafe { C.memcpy(buf.data, voidptr(u64(p.fitq_rows.data) + off), nbytes) }
		p.disk_reads++
		return buf
	}
	if !p.file_open || p.fd.fd < 0 {
		opened := os.open(p.file_path)!
		if opened.fd < 0 {
			return error('failed to open PLE file ${p.file_path}: invalid fd ${opened.fd}')
		}
		p.fd = opened
		p.file_open = true
		p.try_mmap_and_advise()
	}
	if nbytes <= 0 {
		return []u8{}
	}
	if rel_offset > ~u64(0) - p.data_offset {
		return error('PLE row read offset overflow: data_offset=${p.data_offset} rel_offset=${rel_offset}')
	}
	abs_off := p.data_offset + rel_offset
	if p.mmap_ptr != unsafe { nil } && abs_off <= p.mmap_len && u64(nbytes) <= p.mmap_len - abs_off {
		mut buf := []u8{len: nbytes}
		unsafe {
			C.memcpy(buf.data, voidptr(u64(p.mmap_ptr) + abs_off), nbytes)
		}
		p.disk_reads++
		return buf
	}
	mut buf := []u8{len: nbytes}
	_ = substrate.pread_all_eintr(p.fd.fd, buf.data, u64(nbytes), abs_off)!
	p.disk_reads++
	return buf
}

fn (mut p PleTable) insert_hot_row(key u32, buf []u8) {
	if p.hot_rows_cap <= 0 {
		return
	}
	if p.hot_cache.len >= p.hot_rows_cap && p.hot_ring.len > 0 {
		sample := if p.hot_ring.len < 8 { p.hot_ring.len } else { 8 }
		mut best_idx := p.hot_hand % p.hot_ring.len
		mut best_key := p.hot_ring[best_idx]
		mut min_tick := p.hot_tick[best_key] or { u64(0) }
		for s := 1; s < sample; s++ {
			idx := (p.hot_hand + s) % p.hot_ring.len
			cand := p.hot_ring[idx]
			t := p.hot_tick[cand] or { u64(0) }
			if t < min_tick {
				min_tick = t
				best_idx = idx
				best_key = cand
			}
		}
		p.hot_cache.delete(best_key)
		p.hot_tick.delete(best_key)
		p.hot_freq.delete(best_key)
		p.evictions++
		p.hot_ring[best_idx] = key
		p.hot_hand = (p.hot_hand + sample) % p.hot_ring.len
	} else {
		for p.hot_cache.len >= p.hot_rows_cap {
			p.evict_lru_one()
		}
		p.hot_ring << key
	}
	p.hot_cache[key] = buf
	p.hot_freq[key] = 1
	p.hot_tick[key] = p.tick
}

pub fn (mut p PleTable) fetch_token_row(tok_id u32, row_bytes int) ![]u8 {
	p.tick++
	if p.is_vram_hot(tok_id) {
		p.vram_hits++
	}
	if cached := p.hot_cache[tok_id] {
		p.hot_hits++
		p.hot_freq[tok_id] = (p.hot_freq[tok_id] or { u32(0) }) + 1
		p.hot_tick[tok_id] = p.tick
		return cached
	}
	buf := p.read_row_bytes(u64(tok_id) * u64(row_bytes), row_bytes)!
	p.insert_hot_row(tok_id, buf)
	return buf
}

pub fn (mut p PleTable) prefetch_next(prev_tok u32, row_bytes int) int {
	if !p.markov_active || !p.file_open || row_bytes <= 0 {
		return 0
	}
	preds := p.predict_top4(prev_tok)
	if p.mmap_ptr != unsafe { nil } {
		mut offs := []u64{cap: preds.len}
		for tok in preds {
			if tok in p.hot_cache || p.is_vram_hot(tok) {
				continue
			}
			abs_off := p.data_offset + u64(tok) * u64(row_bytes)
			if abs_off + u64(row_bytes) <= p.mmap_len {
				offs << abs_off
			}
		}
		if offs.len == 0 {
			return 0
		}
		_ = substrate.prefetch_mmap_pages_dedup(p.mmap_ptr, p.mmap_len, offs, u64(row_bytes))
		p.prefetched += u64(offs.len)
		return offs.len
	}
	mut loaded := 0
	page_mask := ~u64(4095)
	for tok in preds {
		if tok in p.hot_cache || p.is_vram_hot(tok) {
			continue
		}
		abs_off := p.data_offset + u64(tok) * u64(row_bytes)
		p_start := abs_off & page_mask
		p_end := (abs_off + u64(row_bytes) + u64(4095)) & page_mask
		if p.fd.fd >= 0 && p_end > p_start {
			ple_checked_fadvise(p.fd.fd, i64(p_start), i64(p_end - p_start), C.POSIX_FADV_WILLNEED,
				'prefetch_next')
			p.prefetched++
			loaded++
		}
	}
	return loaded
}

fn read_le_i64_array(raw []u8) []i64 {
	n := raw.len / 8
	mut out := []i64{cap: n}
	for i := 0; i < n; i++ {
		v := binary.little_endian_u64(raw[i * 8..i * 8 + 8])
		out << i64(v)
	}
	return out
}

fn read_le_u16_array(raw []u8) []u16 {
	n := raw.len / 2
	mut out := []u16{cap: n}
	for i := 0; i < n; i++ {
		out << binary.little_endian_u16(raw[i * 2..i * 2 + 2])
	}
	return out
}

fn ple_f16_to_f32(h u16) f32 {
	sign := (u32(h) & 0x8000) << 16
	exp := (u32(h) >> 10) & 0x1F
	mant := u32(h) & 0x3FF
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign
		} else {
			mut m := mant
			mut e := u32(127 - 14)
			for (m & 0x400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x3FF
			bits = sign | (e << 23) | (m << 13)
		}
	} else if exp == 31 {
		bits = sign | 0x7F800000 | (mant << 13)
	} else {
		bits = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return *unsafe { &f32(&bits) }
}

pub fn (mut p PleTable) load_ple_metadata(manifest &ModelManifest, ngram_size int, heads_per_ngram int, ple_embed_dim int, eos_token_id int) ! {
	p.vram_hot_mu.lock()
	p.vram_hot_ptrs.clear()
	p.vram_hot_order.clear()
	p.vram_hot_mu.unlock()
	if manifest.ple_path.len == 0 {
		return error('no ngram_embedding.safetensors path in manifest')
	}
	mut ple_shard := SafetensorsFile{}
	mut found := false
	for s in manifest.shards {
		if s.path == manifest.ple_path {
			ple_shard = s
			found = true
			break
		}
	}
	if !found {
		return error('ple shard not found in manifest: ${manifest.ple_path}')
	}
	mut prefix := ''
	for k, _ in ple_shard.tensors {
		if k.ends_with('.head_offsets') {
			prefix = k.all_before('.head_offsets')
			break
		}
		if k.ends_with('.ngram_heads_offsets') {
			prefix = k.all_before('.ngram_heads_offsets')
			break
		}
	}
	if prefix.len == 0 {
		return error('no .head_offsets/.ngram_heads_offsets metadata in ${manifest.ple_path}')
	}
	p.ple_prefix = prefix
	p.ngram_size = if ngram_size > 1 { ngram_size } else { 3 }
	p.heads_per_ngram = if heads_per_ngram > 0 { heads_per_ngram } else { 8 }
	p.num_heads = (p.ngram_size - 1) * p.heads_per_ngram
	p.head_dim = if ple_embed_dim > 0 && p.num_heads > 0 {
		ple_embed_dim / p.num_heads
	} else {
		160
	}
	p.eos_token_id = i64(eos_token_id)

	off_meta := ple_shard.tensors['${prefix}.head_offsets'] or {
		ple_shard.tensors['${prefix}.ngram_heads_offsets'] or {
			return error('missing ${prefix}.head_offsets')
		}
	}
	sz_meta := ple_shard.tensors['${prefix}.head_vocab_sizes'] or {
		ple_shard.tensors['${prefix}.ngram_heads_vocab_sizes'] or {
			return error('missing ${prefix}.head_vocab_sizes')
		}
	}
	mul_meta := ple_shard.tensors['${prefix}.layer_multipliers'] or {
		return error('missing ${prefix}.layer_multipliers')
	}
	p.head_offsets = read_le_i64_array(p.read_row_bytes(off_meta.offset, int(off_meta.length))!)
	p.head_vocab_sizes = read_le_i64_array(p.read_row_bytes(sz_meta.offset, int(sz_meta.length))!)
	p.layer_multipliers = read_le_i64_array(p.read_row_bytes(mul_meta.offset, int(mul_meta.length))!)
	if p.layer_multipliers.len < p.ngram_size {
		return error('PLE layer_multipliers len ${p.layer_multipliers.len} < ngram_size ${p.ngram_size}')
	}
	if bias_meta := ple_shard.tensors['${prefix}.head_bias'] {
		p.head_bias_f16 = read_le_u16_array(p.read_row_bytes(bias_meta.offset, int(bias_meta.length))!)
	}

	mut shards := []PleShardLoc{}
	mut total := i64(0)
	mut idx := 0
	for {
		mut sname := '${prefix}.shard_${idx}.trellis'
		mut tm := ple_shard.tensors[sname] or { TensorMeta{} }
		if tm.shape.len == 0 {
			sname = '${prefix}.ngram_embedding.shard_${idx}.weight'
			tm = ple_shard.tensors[sname] or { TensorMeta{} }
		}
		if tm.shape.len == 0 {
			sname = '${prefix}.shard_${idx}.weight'
			tm = ple_shard.tensors[sname] or { TensorMeta{} }
		}
		if tm.shape.len > 0 {
			nr := if tm.shape.len >= 1 { tm.shape[0] } else { i64(0) }
			rw := if tm.shape.len >= 2 { int(tm.shape[1]) } else { 31 }
			if tm.dtype == 'BF16' {
				p.raw_bf16 = true
			} else if tm.dtype == 'F16' {
				p.raw_f16 = true
			}
			shards << PleShardLoc{
				name:      sname
				offset:    tm.offset
				length:    tm.length
				num_rows:  nr
				row_words: rw
			}
			total += nr
			idx++
		} else {
			break
		}
	}
	if shards.len == 0 {
		if tm := ple_shard.tensors['${prefix}.trellis'] {
			nr := if tm.shape.len >= 1 { tm.shape[0] } else { i64(0) }
			rw := if tm.shape.len >= 2 { int(tm.shape[1]) } else { 31 }
			shards << PleShardLoc{
				name:      '${prefix}.trellis'
				offset:    tm.offset
				length:    tm.length
				num_rows:  nr
				row_words: rw
			}
			total = nr
		}
	}
	if shards.len == 0 {
		return error('no shard_N.trellis tensors found under ${prefix}')
	}
	p.shards = shards
	p.rows_per_shard = shards[0].num_rows
	p.total_rows = total
	p.row_words = shards[0].row_words
	p.row_bytes = p.row_words * 2
	p.trellis_k = if p.head_dim > 0 { (p.row_words - 1) * 16 / p.head_dim } else { 3 }
	if p.raw_bf16 && p.hot_rows_cap > 0 && p.head_dim > 0 && p.row_bytes >= p.head_dim * 2 {
		copy_bytes := p.head_dim * 2
		ple_fsize := if p.mmap_len > 0 { p.mmap_len } else { os.file_size(p.file_path) }
		mut eff_hot_rows := p.hot_rows_cap
		if eff_hot_rows == 16384 && ple_fsize > u64(4) * u64(1024) * u64(1024) * u64(1024) {
			eff_hot_rows = 262144
		}
		target := if eff_hot_rows > 1048576 { 1048576 } else { eff_hot_rows }
		mut cap := 8
		for cap < target {
			cap <<= 1
		}
		sets := cap >> 2
		mut set_bits := u32(0)
		mut tmp := sets
		for tmp > 1 {
			tmp >>= 1
			set_bits++
		}
		p.bf16_hot_cap = cap
		p.bf16_hot_sets = sets
		p.bf16_hot_shift = 64 - set_bits
		p.bf16_hot_tags = []i64{len: cap, init: i64(-1)}
		p.bf16_hot_data = []u8{len: cap * copy_bytes}
		p.bf16_hot_next = []u8{len: sets}
		mut init_hot_limit := if p.num_heads > 0 && 16 * p.num_heads > 1024 { 16 * p.num_heads } else { 1024 }
		if copy_bytes > 0 {
			kb64_rows := (64 * 1024) / copy_bytes
			if kb64_rows > init_hot_limit {
				init_hot_limit = kb64_rows
			}
		}
		p.bf16_miss_idxs = []int{cap: init_hot_limit}
		p.bf16_miss_gids = []i64{cap: init_hot_limit}
		p.bf16_miss_srcs = []voidptr{cap: init_hot_limit}
		p.bf16_miss_sets = []int{cap: init_hot_limit}
		init_raw_len := if p.row_bytes > 0 { p.row_bytes } else { copy_bytes }
		p.bf16_raw_scratch = []u8{len: init_raw_len}
	}
	p.init_fp32_hot_cache()
	p.metadata_loaded = true
}

pub fn (p &PleTable) shard_row_offset(global_row i64) !(int, i64, u64) {
	if !p.metadata_loaded || p.rows_per_shard <= 0 {
		return error('PLE metadata not loaded')
	}
	if global_row < 0 || global_row >= p.total_rows {
		return error('PLE global row ${global_row} out of range [0..${p.total_rows})')
	}
	s_idx := int(global_row / p.rows_per_shard)
	local := global_row % p.rows_per_shard
	if s_idx < 0 || s_idx >= p.shards.len || local >= p.shards[s_idx].num_rows {
		return error('PLE shard index ${s_idx} / local ${local} out of bounds')
	}
	rel_off := p.shards[s_idx].offset + u64(local) * u64(p.row_bytes)
	return s_idx, local, rel_off
}

fn (mut p PleTable) evict_shard_lru_one() {
	if p.shard_hot_cache.len == 0 {
		return
	}
	mut victim := i64(0)
	mut min_tick := u64(0xFFFFFFFFFFFFFFFF)
	mut found := false
	for k, _ in p.shard_hot_cache {
		t := p.shard_hot_tick[k] or { u64(0) }
		if !found || t < min_tick {
			min_tick = t
			victim = k
			found = true
		}
	}
	if found {
		p.shard_hot_cache.delete(victim)
		p.shard_hot_tick.delete(victim)
		p.shard_hot_freq.delete(victim)
		p.evictions++
	}
}

fn (mut p PleTable) insert_shard_hot_row(key i64, buf []u8) {
	if p.hot_rows_cap <= 0 {
		return
	}
	if p.shard_hot_cache.len >= p.hot_rows_cap && p.shard_hot_ring.len > 0 {
		sample := if p.shard_hot_ring.len < 8 { p.shard_hot_ring.len } else { 8 }
		mut best_idx := p.shard_hot_hand % p.shard_hot_ring.len
		mut best_key := p.shard_hot_ring[best_idx]
		mut min_tick := p.shard_hot_tick[best_key] or { u64(0) }
		for s := 1; s < sample; s++ {
			idx := (p.shard_hot_hand + s) % p.shard_hot_ring.len
			cand := p.shard_hot_ring[idx]
			t := p.shard_hot_tick[cand] or { u64(0) }
			if t < min_tick {
				min_tick = t
				best_idx = idx
				best_key = cand
			}
		}
		p.shard_hot_cache.delete(best_key)
		p.shard_hot_tick.delete(best_key)
		p.shard_hot_freq.delete(best_key)
		p.evictions++
		p.shard_hot_ring[best_idx] = key
		p.shard_hot_hand = (p.shard_hot_hand + sample) % p.shard_hot_ring.len
	} else {
		for p.shard_hot_cache.len >= p.hot_rows_cap {
			p.evict_shard_lru_one()
		}
		p.shard_hot_ring << key
	}
	p.shard_hot_cache[key] = buf
	p.shard_hot_freq[key] = 1
	p.shard_hot_tick[key] = p.tick
}

pub fn (mut p PleTable) fetch_shard_row(global_row i64) ![]u8 {
	p.tick++
	if global_row >= 0 && global_row <= i64(0xffffffff) && p.is_vram_hot(u32(global_row)) {
		p.vram_hits++
	}
	if cached := p.shard_hot_cache[global_row] {
		p.hot_hits++
		p.shard_hot_freq[global_row] = (p.shard_hot_freq[global_row] or { u32(0) }) + 1
		p.shard_hot_tick[global_row] = p.tick
		return cached
	}
	_, _, rel_off := p.shard_row_offset(global_row)!
	buf := p.read_row_bytes(rel_off, p.row_bytes)!
	p.insert_shard_hot_row(global_row, buf)
	return buf
}

// Compute (out_len * num_heads) global table row indices for token_history of length (context_len + out_len).
pub fn (p &PleTable) compute_ngram_row_ids(token_history []i64) []i64 {
	ctx := p.ngram_size - 1
	if !p.metadata_loaded || token_history.len <= ctx || p.num_heads <= 0
		|| p.layer_multipliers.len < p.ngram_size {
		return []i64{}
	}
	total_len := token_history.len
	out_len := total_len - ctx
	// Precompute previous EOS index strictly before each position.
	mut prev_eos := []i64{len: total_len, init: i64(-1)}
	mut last_eos := i64(-1)
	for pos := 0; pos < total_len; pos++ {
		prev_eos[pos] = last_eos
		if token_history[pos] == p.eos_token_id {
			last_eos = i64(pos)
		}
	}
	mut out := []i64{len: out_len * p.num_heads}
	for t := 0; t < out_len; t++ {
		pos := ctx + t
		pos_in_seg := i64(pos) - (prev_eos[pos] + 1)
		for ngram := 2; ngram <= p.ngram_size; ngram++ {
			lo := (ngram - 2) * p.heads_per_ngram
			hi := lo + p.heads_per_ngram
			mut mixed := token_history[pos] * p.layer_multipliers[0]
			for s := 1; s < ngram; s++ {
				src_tok := if pos_in_seg >= i64(s) && pos >= s {
					token_history[pos - s]
				} else {
					p.eos_token_id
				}
				mixed ^= src_tok * p.layer_multipliers[s]
			}
			for h := lo; h < hi && h < p.head_vocab_sizes.len && h < p.head_offsets.len; h++ {
				sz := p.head_vocab_sizes[h]
				mut rem := if sz > 0 { mixed % sz } else { i64(0) }
				if rem < 0 {
					rem += sz
				}
				out[t * p.num_heads + h] = rem + p.head_offsets[h]
			}
		}
	}
	return out
}

pub fn (p &PleTable) dequant_trellis_row_f32(packed []u8, head_idx int) []f32 {
	dim := p.head_dim
	if p.raw_bf16 {
		mut out := []f32{len: dim}
		if packed.len < dim * 2 {
			return out
		}
		for i := 0; i < dim; i++ {
			u := u32(binary.little_endian_u16(packed[i * 2..i * 2 + 2])) << 16
			out[i] = *unsafe { &f32(&u) }
		}
		return out
	}
	if p.raw_f16 {
		mut out := []f32{len: dim}
		if packed.len < dim * 2 {
			return out
		}
		for i := 0; i < dim; i++ {
			out[i] = ple_f16_to_f32(binary.little_endian_u16(packed[i * 2..i * 2 + 2]))
		}
		return out
	}
	k_bits := p.trellis_k
	if packed.len < 2 || dim <= 0 || k_bits <= 0 {
		return []f32{len: dim}
	}
	scale_u16 := binary.little_endian_u16(packed[0..2])
	scale := ple_f16_to_f32(scale_u16)
	words := p.row_words - 1
	if words <= 0 || packed.len < (1 + words) * 2 {
		return []f32{len: dim}
	}
	mut stream := []u32{len: words}
	for w := 0; w < words; w++ {
		stream[w] = u32(binary.little_endian_u16(packed[(1 + w) * 2..(2 + w) * 2]))
	}
	sym_mask := u32((1 << k_bits) - 1)
	mut symbols := []u32{len: dim}
	for i := 0; i < dim; i++ {
		bit := i * k_bits
		w_idx := bit >> 4
		w_next := (w_idx + 1) % words
		window := stream[w_idx] | (stream[w_next] << 16)
		symbols[i] = (window >> u32(bit & 15)) & sym_mask
	}
	k_inv := ple_f16_to_f32(0x1eee)
	k_bias := ple_f16_to_f32(0xc931)
	rounds := (15 + k_bits) / k_bits
	mut out := []f32{len: dim}
	bias_base := head_idx * dim
	for i := 0; i < dim; i++ {
		mut st := u32(0)
		for j := 0; j < rounds; j++ {
			src_i := (i - j + dim) % dim
			st |= symbols[src_i] << u32(j * k_bits)
		}
		st &= 0xFFFF
		prod := st * u32(0x83DCD12D)
		bsum := (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
		cb_val := f32(1024 + bsum) * k_inv + k_bias
		mut v := cb_val * scale
		if bias_base + i < p.head_bias_f16.len {
			v += ple_f16_to_f32(p.head_bias_f16[bias_base + i])
		}
		out[i] = v
	}
	return out
}

@[inline]
fn ple_f32_to_f16_u16(f f32) u16 {
	bits := math.f32_bits(f)
	sign := (bits >> 16) & 0x8000
	exp_raw := int((bits >> 23) & 0xFF)
	mant := bits & 0x7FFFFF
	if exp_raw == 255 {
		if mant != 0 {
			return u16(sign | 0x7E00 | (mant >> 13))
		}
		return u16(sign | 0x7C00)
	}
	exp := exp_raw - 112
	if exp <= 0 {
		if exp < -10 {
			return u16(sign)
		}
		m := (mant | 0x800000) >> u32(14 - exp)
		return u16(sign | m)
	}
	if exp >= 31 {
		return u16(sign | 0x7C00)
	}
	return u16(sign | (u32(exp) << 10) | (mant >> 13))
}

// Lock-free, read-only shard row access: returns a direct mmap pointer when mapped,
// or falls back to POSIX pread into caller-owned fallback_buf. Safe across threads.
pub fn (p &PleTable) shard_row_ptr(global_row i64, fallback_buf &u8, fallback_len int) ?&u8 {
	_, _, rel_off := p.shard_row_offset(global_row) or { return none }
	if p.fitq_backed {
		if p.row_bytes < 0 || rel_off > u64(p.fitq_rows.len)
			|| u64(p.row_bytes) > u64(p.fitq_rows.len) - rel_off {
			return none
		}
		return unsafe { &u8(u64(p.fitq_rows.data) + rel_off) }
	}
	if p.row_bytes < 0 || rel_off > ~u64(0) - p.data_offset {
		return none
	}
	abs_off := p.data_offset + rel_off
	if p.mmap_ptr != unsafe { nil } && abs_off <= p.mmap_len
		&& u64(p.row_bytes) <= p.mmap_len - abs_off {
		return unsafe { &u8(u64(p.mmap_ptr) + abs_off) }
	}
	if p.file_open && fallback_buf != unsafe { nil } && fallback_len >= p.row_bytes {
		substrate.pread_all_eintr(p.fd.fd, fallback_buf, u64(p.row_bytes), abs_off) or {
			eprintln('[ple_table] ERROR: pread row=${global_row} off=${abs_off}: ${err}')
			return none
		}
		return fallback_buf
	}
	return none
}

// Lock-free, allocation-free shard fetch + dequantization for one (global_row, head_idx).
// Writes head_dim outputs directly into dst_f16 (if non-nil) and/or dst_f32 (if non-nil)
// using caller-provided per-thread scratch buffers.
pub fn (p &PleTable) dequant_shard_row_into(global_row i64, head_idx int, dst_f16 &u16, dst_f32 &f32, mut raw_buf []u8, mut stream_buf []u32, mut sym_buf []u32) {
	dim := p.head_dim
	if dim <= 0 {
		return
	}
	use_fp32_cache := p.fp32_hot_cache != unsafe { nil } && (!p.raw_f16 || dst_f16 == unsafe { nil })
	mut cached_f32 := if use_fp32_cache { []f32{len: dim} } else { []f32{} }
	if use_fp32_cache && p.fp32_hot_cache_try_hit(global_row, head_idx, dst_f16, dst_f32, mut cached_f32) {
		return
	}
	eff_f32 := if dst_f32 != unsafe { nil } { dst_f32 } else if use_fp32_cache { unsafe { &f32(cached_f32.data) } } else { unsafe { &f32(nil) } }
	row_ptr := p.shard_row_ptr(global_row, raw_buf.data, raw_buf.len) or {
		unsafe {
			if dst_f16 != nil {
				for i := 0; i < dim; i++ {
					dst_f16[i] = 0
				}
			}
			if dst_f32 != nil {
				for i := 0; i < dim; i++ {
					dst_f32[i] = 0.0
				}
			}
		}
		return
	}
	if p.raw_bf16 {
		if p.row_bytes < dim * 2 {
			unsafe {
				if dst_f16 != nil {
					for i := 0; i < dim; i++ {
						dst_f16[i] = 0
					}
				}
				if dst_f32 != nil {
					for i := 0; i < dim; i++ {
						dst_f32[i] = 0.0
					}
				}
			}
			return
		}
		for i := 0; i < dim; i++ {
			lo := unsafe { u16(row_ptr[i * 2]) }
			hi := unsafe { u16(row_ptr[i * 2 + 1]) }
			u := u32(lo | (hi << 8)) << 16
			v := *unsafe { &f32(&u) }
			unsafe {
				if dst_f16 != nil {
					dst_f16[i] = ple_f32_to_f16_u16(v)
				}
				if eff_f32 != nil {
					eff_f32[i] = v
				}
			}
		}
		if use_fp32_cache {
			p.fp32_hot_cache_store(global_row, head_idx, dst_f32, mut cached_f32)
		}
		return
	}
	if p.raw_f16 {
		if p.row_bytes < dim * 2 {
			unsafe {
				if dst_f16 != nil {
					for i := 0; i < dim; i++ {
						dst_f16[i] = 0
					}
				}
				if dst_f32 != nil {
					for i := 0; i < dim; i++ {
						dst_f32[i] = 0.0
					}
				}
			}
			return
		}
		for i := 0; i < dim; i++ {
			lo := unsafe { u16(row_ptr[i * 2]) }
			hi := unsafe { u16(row_ptr[i * 2 + 1]) }
			h := lo | (hi << 8)
			unsafe {
				if dst_f16 != nil {
					dst_f16[i] = h
				}
				if eff_f32 != nil {
					eff_f32[i] = ple_f16_to_f32(h)
				}
			}
		}
		if use_fp32_cache {
			p.fp32_hot_cache_store(global_row, head_idx, dst_f32, mut cached_f32)
		}
		return
	}
	k_bits := p.trellis_k
	words := p.row_words - 1
	if p.row_bytes < 2 || k_bits <= 0 || words <= 0 || p.row_bytes < (1 + words) * 2
		|| stream_buf.len < words || sym_buf.len < dim {
		unsafe {
			if dst_f16 != nil {
				for i := 0; i < dim; i++ {
					dst_f16[i] = 0
				}
			}
			if dst_f32 != nil {
				for i := 0; i < dim; i++ {
					dst_f32[i] = 0.0
				}
			}
		}
		return
	}
	scale_u16 := unsafe { u16(row_ptr[0]) | (u16(row_ptr[1]) << 8) }
	scale := ple_f16_to_f32(scale_u16)
	for w := 0; w < words; w++ {
		off := (1 + w) * 2
		stream_buf[w] = unsafe { u32(row_ptr[off]) | (u32(row_ptr[off + 1]) << 8) }
	}
	sym_mask := u32((1 << k_bits) - 1)
	for i := 0; i < dim; i++ {
		bit := i * k_bits
		w_idx := bit >> 4
		w_next := if w_idx + 1 < words { w_idx + 1 } else { 0 }
		window := stream_buf[w_idx] | (stream_buf[w_next] << 16)
		sym_buf[i] = (window >> u32(bit & 15)) & sym_mask
	}
	k_inv := ple_f16_to_f32(0x1eee)
	k_bias := ple_f16_to_f32(0xc931)
	rounds := (15 + k_bits) / k_bits
	bias_base := head_idx * dim
	bias_len := p.head_bias_f16.len
	for i := 0; i < dim; i++ {
		mut st := u32(0)
		for j := 0; j < rounds; j++ {
			src_i := if i >= j { i - j } else { (i - j + dim) % dim }
			st |= sym_buf[src_i] << u32(j * k_bits)
		}
		st &= 0xFFFF
		prod := st * u32(0x83DCD12D)
		bsum := (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
		cb_val := f32(1024 + bsum) * k_inv + k_bias
		mut v := cb_val * scale
		if bias_base + i < bias_len {
			v += ple_f16_to_f32(p.head_bias_f16[bias_base + i])
		}
		unsafe {
			if dst_f16 != nil {
				dst_f16[i] = ple_f32_to_f16_u16(v)
			}
			if eff_f32 != nil {
				eff_f32[i] = v
			}
		}
	}
	if use_fp32_cache {
		p.fp32_hot_cache_store(global_row, head_idx, dst_f32, mut cached_f32)
	}
}

struct PleAdviseSpan {
	start u64
	end   u64
}

// Compute file offsets for row_ids[start_idx..end_idx], sort page-aligned offsets
// ascending, and issue coalesced batched MADV_WILLNEED / POSIX_FADV_WILLNEED in LBA order.
pub fn (pt &PleTable) ple_advise_rows_ptr(row_ids &i64, start_idx int, end_idx int) {
	if pt.fitq_backed {
		return
	}
	if !pt.metadata_loaded || row_ids == unsafe { nil } || end_idx <= start_idx || pt.row_bytes <= 0 {
		return
	}
	has_mmap := pt.mmap_ptr != unsafe { nil } && pt.mmap_len > 0
	if !has_mmap && (!pt.file_open || pt.fd.fd < 0) {
		return
	}
	n := end_idx - start_idx
	page_mask := ~u64(4095)
	mut spans := []PleAdviseSpan{cap: n}
	for i := start_idx; i < end_idx; i++ {
		gid := unsafe { row_ids[i] }
		_, _, rel_off := pt.shard_row_offset(gid) or { continue }
		abs_off := pt.data_offset + rel_off
		if has_mmap && abs_off + u64(pt.row_bytes) > pt.mmap_len {
			continue
		}
		p_start := abs_off & page_mask
		mut p_end := (abs_off + u64(pt.row_bytes) + u64(4095)) & page_mask
		if has_mmap && p_end > pt.mmap_len {
			p_end = pt.mmap_len
		}
		if p_end > p_start {
			spans << PleAdviseSpan{
				start: p_start
				end:   p_end
			}
		}
	}
	if spans.len == 0 {
		return
	}
	if spans.len <= 32 {
		for i := 1; i < spans.len; i++ {
			key := spans[i]
			mut j := i - 1
			for j >= 0 && (spans[j].start > key.start
				|| (spans[j].start == key.start && spans[j].end > key.end)) {
				spans[j + 1] = spans[j]
				j--
			}
			spans[j + 1] = key
		}
	} else {
		spans.sort_with_compare(fn (a &PleAdviseSpan, b &PleAdviseSpan) int {
			if a.start < b.start {
				return -1
			}
			if a.start > b.start {
				return 1
			}
			if a.end < b.end {
				return -1
			}
			if a.end > b.end {
				return 1
			}
			return 0
		})
	}
	mut cur_start := spans[0].start
	mut cur_end := spans[0].end
	for i := 1; i < spans.len; i++ {
		if spans[i].start <= cur_end {
			if spans[i].end > cur_end {
				cur_end = spans[i].end
			}
		} else {
			if has_mmap {
				ple_checked_madvise(unsafe { voidptr(u64(pt.mmap_ptr) + cur_start) }, cur_end - cur_start,
					C.MADV_WILLNEED, 'advise_rows_span')
			} else {
				ple_checked_fadvise(pt.fd.fd, i64(cur_start), i64(cur_end - cur_start),
					C.POSIX_FADV_WILLNEED, 'advise_rows_span')
			}
			cur_start = spans[i].start
			cur_end = spans[i].end
		}
	}
	if has_mmap {
		ple_checked_madvise(unsafe { voidptr(u64(pt.mmap_ptr) + cur_start) }, cur_end - cur_start,
			C.MADV_WILLNEED, 'advise_rows_tail')
	} else {
		ple_checked_fadvise(pt.fd.fd, i64(cur_start), i64(cur_end - cur_start),
			C.POSIX_FADV_WILLNEED, 'advise_rows_tail')
	}
}

// Compute file offsets for all requested rows, sort page-aligned offsets ascending,
// and issue coalesced batched madvise(MADV_WILLNEED) in LBA order.
pub fn (pt &PleTable) ple_advise_rows(all_row_ids []i64) {
	if all_row_ids.len == 0 {
		return
	}
	pt.ple_advise_rows_ptr(unsafe { &i64(all_row_ids.data) }, 0, all_row_ids.len)
}

fn ple_stage_raw_bf16_worker(pt &PleTable, row_ids &i64, dst_bf16 &u16, start_idx int, end_idx int, copy_bytes int) {
	mut raw_buf := []u8{len: if pt.row_bytes > 0 { pt.row_bytes } else { copy_bytes }}
	for idx := start_idx; idx < end_idx; idx++ {
		gid := unsafe { row_ids[idx] }
		dst_ptr := unsafe { voidptr(u64(dst_bf16) + u64(idx) * u64(copy_bytes)) }
		if src_ptr := pt.shard_row_ptr(gid, raw_buf.data, raw_buf.len) {
			unsafe {
				C.memcpy(dst_ptr, src_ptr, copy_bytes)
			}
		} else {
			unsafe {
				C.memset(dst_ptr, 0, copy_bytes)
			}
		}
	}
}

// For raw_bf16 == true tables, copies raw 16-bit BF16 rows directly into dst_bf16.
// For decode/verify (T <= 16, i.e. total <= 16 * num_heads), uses a 4-way set-associative
// hot cache with a 2-pass non-temporal prefetch gather on misses; larger prefill ranges
// fan out across 8 worker threads.
pub fn (mut pt PleTable) ple_stage_raw_bf16_range(all_row_ids []i64, dst_bf16 &u16) ! {
	if !pt.metadata_loaded {
		return error('PLE metadata not loaded')
	}
	if !pt.raw_bf16 {
		return error('ple_stage_raw_bf16_range requires raw_bf16 PLE table')
	}
	if all_row_ids.len == 0 {
		return
	}
	if dst_bf16 == unsafe { nil } {
		return error('dst_bf16 is nil')
	}
	dim := pt.head_dim
	copy_bytes := dim * 2
	if dim <= 0 || pt.row_bytes < copy_bytes {
		return error('invalid PLE head_dim ${dim} / row_bytes ${pt.row_bytes}')
	}
	total := all_row_ids.len
	rids_ptr := unsafe { &i64(all_row_ids.data) }
	hot_limit := if pt.num_heads > 0 && 16 * pt.num_heads > 1024 { 16 * pt.num_heads } else { 1024 }
	total_bytes := u64(total) * u64(copy_bytes)
	if total > hot_limit && total_bytes >= u64(64 * 1024) {
		n_workers := 8
		chunk := (total + n_workers - 1) / n_workers
		mut threads := []thread{cap: n_workers}
		for w := 0; w < n_workers; w++ {
			r0 := w * chunk
			if r0 >= total {
				break
			}
			r1 := if r0 + chunk < total { r0 + chunk } else { total }
			threads << spawn ple_stage_raw_bf16_worker(pt, rids_ptr, dst_bf16, r0, r1, copy_bytes)
		}
		threads.wait()
	} else if pt.bf16_hot_cap > 0 && pt.bf16_hot_sets > 0
		&& pt.bf16_hot_tags.len == pt.bf16_hot_cap
		&& pt.bf16_hot_data.len >= pt.bf16_hot_cap * copy_bytes
		&& pt.bf16_hot_next.len == pt.bf16_hot_sets {
		tags := unsafe { &i64(pt.bf16_hot_tags.data) }
		data := unsafe { &u8(pt.bf16_hot_data.data) }
		next_ptr := unsafe { &u8(pt.bf16_hot_next.data) }
		shift := u64(pt.bf16_hot_shift)
		has_mmap := pt.mmap_ptr != unsafe { nil } && pt.mmap_len > 0
		pt.bf16_miss_idxs.clear()
		pt.bf16_miss_gids.clear()
		pt.bf16_miss_srcs.clear()
		pt.bf16_miss_sets.clear()
		if pt.bf16_miss_idxs.cap < total {
			pt.bf16_miss_idxs = []int{cap: total}
		}
		if pt.bf16_miss_gids.cap < total {
			pt.bf16_miss_gids = []i64{cap: total}
		}
		if pt.bf16_miss_srcs.cap < total {
			pt.bf16_miss_srcs = []voidptr{cap: total}
		}
		if pt.bf16_miss_sets.cap < total {
			pt.bf16_miss_sets = []int{cap: total}
		}
		// Pass 1: check 4-way set-associative hot cache; issue non-temporal prefetches
		// for all misses in parallel before touching any miss payload.
		for idx := 0; idx < total; idx++ {
			gid := unsafe { rids_ptr[idx] }
			dst_ptr := unsafe { voidptr(u64(dst_bf16) + u64(idx) * u64(copy_bytes)) }
			mut set_idx := -1
			if gid >= 0 {
				set_idx = int((u64(gid) * u64(0x9e3779b97f4a7c15)) >> shift)
				base := int(u64(set_idx) << 2)
				mut hit_slot := -1
				for w := 0; w < 4; w++ {
					if unsafe { tags[base + w] } == gid {
						hit_slot = base + w
						break
					}
				}
				if hit_slot >= 0 {
					unsafe {
						C.memcpy(dst_ptr, voidptr(u64(data) + u64(hit_slot) * u64(copy_bytes)),
							copy_bytes)
					}
					pt.hot_hits++
					continue
				}
			}
			mut src_ptr := unsafe { voidptr(nil) }
			if has_mmap && gid >= 0 && gid < pt.total_rows && pt.rows_per_shard > 0 {
				s_idx := int(gid / pt.rows_per_shard)
				local := gid % pt.rows_per_shard
				if s_idx >= 0 && s_idx < pt.shards.len && local < pt.shards[s_idx].num_rows {
					abs_off := pt.data_offset + pt.shards[s_idx].offset + u64(local) * u64(pt.row_bytes)
					if abs_off + u64(copy_bytes) <= pt.mmap_len {
						src_ptr = unsafe { voidptr(u64(pt.mmap_ptr) + abs_off) }
						$if !tinyc {
							for off := 0; off < copy_bytes; off += 64 {
								C.__builtin_prefetch(unsafe { voidptr(u64(src_ptr) + u64(off)) }, 0, 0)
							}
						}
					}
				}
			}
			pt.bf16_miss_idxs << idx
			pt.bf16_miss_gids << gid
			pt.bf16_miss_srcs << src_ptr
			pt.bf16_miss_sets << set_idx
		}
		if !has_mmap && pt.bf16_miss_gids.len >= 2 {
			pt.ple_advise_rows(pt.bf16_miss_gids)
		}
		// Pass 2: copy misses and insert into the 4-way set-associative hot cache.
		if pt.bf16_miss_idxs.len > 0 {
			raw_len := if pt.row_bytes > 0 { pt.row_bytes } else { copy_bytes }
			if pt.bf16_raw_scratch.len < raw_len {
				pt.bf16_raw_scratch = []u8{len: raw_len}
			}
			for mi := 0; mi < pt.bf16_miss_idxs.len; mi++ {
				idx := pt.bf16_miss_idxs[mi]
				gid := pt.bf16_miss_gids[mi]
				set_idx := pt.bf16_miss_sets[mi]
				dst_ptr := unsafe { voidptr(u64(dst_bf16) + u64(idx) * u64(copy_bytes)) }
				mut src_ptr := pt.bf16_miss_srcs[mi]
				if src_ptr == unsafe { nil } {
					if p_fb := pt.shard_row_ptr(gid, pt.bf16_raw_scratch.data, raw_len) {
						src_ptr = voidptr(p_fb)
					}
				}
				if src_ptr != unsafe { nil } {
					unsafe {
						C.memcpy(dst_ptr, src_ptr, copy_bytes)
						if set_idx >= 0 {
							base := set_idx << 2
							victim_w := int(next_ptr[set_idx] & 3)
							next_ptr[set_idx] = u8((victim_w + 1) & 3)
							slot := base + victim_w
							C.memcpy(voidptr(u64(data) + u64(slot) * u64(copy_bytes)), src_ptr,
								copy_bytes)
							tags[slot] = gid
						}
					}
				} else {
					unsafe {
						C.memset(dst_ptr, 0, copy_bytes)
					}
				}
			}
		}
	} else {
		has_mmap := pt.mmap_ptr != unsafe { nil } && pt.mmap_len > 0
		if has_mmap {
			mut srcs := []voidptr{len: total, init: unsafe { nil }}
			for idx := 0; idx < total; idx++ {
				gid := unsafe { rids_ptr[idx] }
				if gid >= 0 && gid < pt.total_rows && pt.rows_per_shard > 0 {
					s_idx := int(gid / pt.rows_per_shard)
					local := gid % pt.rows_per_shard
					if s_idx >= 0 && s_idx < pt.shards.len && local < pt.shards[s_idx].num_rows {
						abs_off := pt.data_offset + pt.shards[s_idx].offset + u64(local) * u64(pt.row_bytes)
						if abs_off + u64(copy_bytes) <= pt.mmap_len {
							p := unsafe { voidptr(u64(pt.mmap_ptr) + abs_off) }
							srcs[idx] = p
							$if !tinyc {
								C.__builtin_prefetch(p, 0, 0)
								if copy_bytes > 64 { C.__builtin_prefetch(unsafe { voidptr(u64(p) + 64) }, 0, 0) }
							}
						}
					}
				}
			}
			for idx := 0; idx < total; idx++ {
				dst_ptr := unsafe { voidptr(u64(dst_bf16) + u64(idx) * u64(copy_bytes)) }
				if srcs[idx] != unsafe { nil } {
					unsafe {
						C.memcpy(dst_ptr, srcs[idx], copy_bytes)
					}
				} else {
					unsafe {
						C.memset(dst_ptr, 0, copy_bytes)
					}
				}
			}
		} else {
			if total > 1 && total == pt.num_heads {
				pt.ple_advise_rows(all_row_ids)
			}
			ple_stage_raw_bf16_worker(pt, rids_ptr, dst_bf16, 0, total, copy_bytes)
		}
	}
}
