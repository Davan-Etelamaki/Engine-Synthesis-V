module loader

import cuda
import time

#include <fcntl.h>
#include <string.h>
#include <unistd.h>

pub struct MoePrefetchEntry {
pub:
	layer_idx   int
	expert_id   int
	byte_offset u64
	size        u64
pub mut:
	ready bool
}

pub struct MoePrefetchQueue {
pub mut:
	entries        []MoePrefetchEntry
	enqueued_count u64
	drained_count  u64
	bytes_staged   u64
}

pub fn new_moe_prefetch_queue(cap int) MoePrefetchQueue {
	c := if cap > 0 { cap } else { 64 }
	return MoePrefetchQueue{
		entries: []MoePrefetchEntry{cap: c}
	}
}

pub fn (mut q MoePrefetchQueue) enqueue(layer_idx int, expert_id int, byte_offset u64, size u64) {
	q.entries << MoePrefetchEntry{
		layer_idx:   layer_idx
		expert_id:   expert_id
		byte_offset: byte_offset
		size:        size
		ready:       true
	}
	q.enqueued_count++
	q.bytes_staged += size
}

pub fn (mut q MoePrefetchQueue) drain_ready() int {
	if q.entries.len == 0 {
		return 0
	}
	mut all_ready := true
	for e in q.entries {
		if !e.ready {
			all_ready = false
			break
		}
	}
	if all_ready {
		drained := q.entries.len
		q.entries.clear()
		q.drained_count += u64(drained)
		return drained
	}
	mut drained := 0
	mut write_idx := 0
	for i := 0; i < q.entries.len; i++ {
		if q.entries[i].ready {
			drained++
		} else {
			if write_idx != i {
				q.entries[write_idx] = q.entries[i]
			}
			write_idx++
		}
	}
	q.entries.trim(write_idx)
	q.drained_count += u64(drained)
	return drained
}

pub fn (q &MoePrefetchQueue) stats() (u64, u64) {
	return q.enqueued_count, q.bytes_staged
}

// ---- Parallel Cold-Boot Shard Preloader & Deterministic Warm Layout ----

pub struct PreloadTensorSlice {
pub:
	name        string
	file_off    u64
	length      u64
	rel_dst_off u64
	is_bf16     bool
}

pub struct PreloadChunk {
pub:
	shard_path string
	file_start u64
	file_len   u64
	gpu_dst    voidptr
	gpu_len    u64
	slices     []PreloadTensorSlice
}

pub struct PreloadPlan {
pub:
	chunks        []PreloadChunk
	tensor_ptrs   map[string]voidptr
	total_bytes   u64
	total_aligned u64
	tensor_count  int
}

struct PreloadSortItem {
	name     string
	file_off u64
	length   u64
	is_bf16  bool
}

struct PreloadDoneMsg {
	slab_idx  int
	chunk_idx int
	err_msg   string
}

fn is_embed_tokens_tensor(name string) bool {
	return name.starts_with('model.embed_tokens.')
		|| name.starts_with('model.language_model.embed_tokens.')
		|| name == 'model.embed_tokens'
		|| name == 'model.language_model.embed_tokens'
}

// is_native_bf16_vision_tensor returns true for Pixtral/NemoChonk vision tower
// tensors whose GPU kernels consume native BF16 weights directly without
// BF16->FP16 preload conversion.
pub fn is_native_bf16_vision_tensor(name string) bool {
	return name.starts_with('vision_encoder.')
		|| name.starts_with('patch_merger.')
		|| name.starts_with('vision_language_adapter.')
		|| name.starts_with('pre_mm_projector_norm.')
}

pub fn plan_parallel_shard_preload(manifest ModelManifest, weight_base voidptr, weight_limit u64, skip_embed_tokens bool, max_chunk_bytes u64) !PreloadPlan {
	eff_chunk_cap := if max_chunk_bytes >= 4096 {
		max_chunk_bytes & ~u64(1)
	} else {
		preload_chunk_bytes
	}
	mut chunks := []PreloadChunk{}
	mut tensor_ptrs := map[string]voidptr{}
	mut cursor := u64(0)
	mut total_bytes := u64(0)
	mut tensor_count := 0

	// Sort non-PLE shards strictly alphabetically by path so daemon & client
	// compute identical layouts; tensor_index enforces overlay precedence below.
	mut shard_idxs := []int{cap: manifest.shards.len}
	for si, s in manifest.shards {
		if s.path != manifest.ple_path {
			shard_idxs << si
		}
	}
	shard_idxs.sort_with_compare(fn [manifest] (a &int, b &int) int {
		pa := manifest.shards[*a].path
		pb := manifest.shards[*b].path
		if pa < pb {
			return -1
		}
		if pa > pb {
			return 1
		}
		return 0
	})

	for si in shard_idxs {
		s := manifest.shards[si]
		mut items := []PreloadSortItem{cap: s.tensors.len}
		for name, tm in s.tensors {
			if tm.length == 0 {
				continue
			}
			if skip_embed_tokens && is_embed_tokens_tensor(name) {
				continue
			}
			if manifest.tensor_index.len > 0 {
				if loc := manifest.tensor_index[name] {
					if loc.shard_idx != si {
						continue
					}
				}
			}
			if name in tensor_ptrs {
				continue
			}
			items << PreloadSortItem{
				name:     name
				file_off: s.data_offset + tm.offset
				length:   tm.length
				is_bf16:  tm.dtype == 'BF16' && !is_native_bf16_vision_tensor(name)
			}
		}
		if items.len == 0 {
			continue
		}
		items.sort_with_compare(fn (a &PreloadSortItem, b &PreloadSortItem) int {
			if a.file_off < b.file_off {
				return -1
			}
			if a.file_off > b.file_off {
				return 1
			}
			if a.name < b.name {
				return -1
			}
			if a.name > b.name {
				return 1
			}
			return 0
		})

		mut cur_slices := []PreloadTensorSlice{}
		mut cur_file_start := u64(0)
		mut cur_file_end := u64(0)
		mut cur_gpu_start := u64(0)
		mut cur_gpu_len := u64(0)

		for it in items {
			aligned := align_up(it.length, 256)
			if weight_limit > 0 && cursor + aligned > weight_limit {
				return error('weights arena exhausted planning ${it.name}: ${cursor + aligned} > ${weight_limit}')
			}
			dst_off := cursor
			tensor_ptrs[it.name] = unsafe { voidptr(u64(weight_base) + dst_off) }
			cursor += aligned
			total_bytes += it.length
			tensor_count++

			if it.length > eff_chunk_cap {
				if cur_slices.len > 0 {
					chunks << PreloadChunk{
						shard_path: s.path
						file_start: cur_file_start
						file_len:   cur_file_end - cur_file_start
						gpu_dst:    unsafe { voidptr(u64(weight_base) + cur_gpu_start) }
						gpu_len:    cur_gpu_len
						slices:     cur_slices.clone()
					}
					cur_slices.clear()
					cur_file_start = 0
					cur_file_end = 0
					cur_gpu_start = 0
					cur_gpu_len = 0
				}
				mut sub_off := u64(0)
				for sub_off < it.length {
					rem := it.length - sub_off
					take := if rem > eff_chunk_cap { eff_chunk_cap } else { rem }
					chunks << PreloadChunk{
						shard_path: s.path
						file_start: it.file_off + sub_off
						file_len:   take
						gpu_dst:    unsafe { voidptr(u64(weight_base) + dst_off + sub_off) }
						gpu_len:    take
						slices:     [
							PreloadTensorSlice{
								name:        it.name
								file_off:    it.file_off + sub_off
								length:      take
								rel_dst_off: 0
								is_bf16:     it.is_bf16
							},
						]
					}
					sub_off += take
				}
				continue
			}

			if cur_slices.len > 0 {
				new_file_end := if it.file_off + it.length > cur_file_end {
					it.file_off + it.length
				} else {
					cur_file_end
				}
				new_file_span := new_file_end - cur_file_start
				new_gpu_span := (dst_off + it.length) - cur_gpu_start
				file_gap := if it.file_off > cur_file_end {
					it.file_off - cur_file_end
				} else {
					u64(0)
				}
				if new_file_span > eff_chunk_cap || new_gpu_span > eff_chunk_cap
					|| file_gap > preload_max_hole_bytes {
					chunks << PreloadChunk{
						shard_path: s.path
						file_start: cur_file_start
						file_len:   cur_file_end - cur_file_start
						gpu_dst:    unsafe { voidptr(u64(weight_base) + cur_gpu_start) }
						gpu_len:    cur_gpu_len
						slices:     cur_slices.clone()
					}
					cur_slices.clear()
					cur_file_start = 0
					cur_file_end = 0
					cur_gpu_start = 0
					cur_gpu_len = 0
				}
			}
			if cur_slices.len == 0 {
				cur_file_start = it.file_off
				cur_file_end = it.file_off + it.length
				cur_gpu_start = dst_off
				cur_gpu_len = it.length
			} else {
				if it.file_off + it.length > cur_file_end {
					cur_file_end = it.file_off + it.length
				}
				cur_gpu_len = (dst_off + it.length) - cur_gpu_start
			}
			cur_slices << PreloadTensorSlice{
				name:        it.name
				file_off:    it.file_off
				length:      it.length
				rel_dst_off: dst_off - cur_gpu_start
				is_bf16:     it.is_bf16
			}
		}
		if cur_slices.len > 0 {
			chunks << PreloadChunk{
				shard_path: s.path
				file_start: cur_file_start
				file_len:   cur_file_end - cur_file_start
				gpu_dst:    unsafe { voidptr(u64(weight_base) + cur_gpu_start) }
				gpu_len:    cur_gpu_len
				slices:     cur_slices.clone()
			}
		}
	}

	return PreloadPlan{
		chunks:        chunks
		tensor_ptrs:   tensor_ptrs
		total_bytes:   total_bytes
		total_aligned: cursor
		tensor_count:  tensor_count
	}
}

pub fn pack_preload_chunk(raw_buf &u8, chunk PreloadChunk, dst_buf &u8) {
	for sl in chunk.slices {
		if sl.length == 0 {
			continue
		}
		src_off := sl.file_off - chunk.file_start
		src_ptr := unsafe { voidptr(u64(raw_buf) + src_off) }
		dst_ptr := unsafe { voidptr(u64(dst_buf) + sl.rel_dst_off) }
		if sl.is_bf16 {
			n_elem := sl.length / 2
			src_u16 := unsafe { &u16(src_ptr) }
			mut dst_u16 := unsafe { &u16(dst_ptr) }
			for i := u64(0); i < n_elem; i++ {
				unsafe {
					dst_u16[i] = bf16_bits_to_f16_bits(src_u16[i])
				}
			}
		} else {
			unsafe { C.memcpy(dst_ptr, src_ptr, sl.length) }
		}
	}
}

fn pread_exact(fd int, buf voidptr, count u64, offset u64) ! {
	mut got := u64(0)
	for got < count {
		n := C.pread(fd, unsafe { voidptr(u64(buf) + got) }, count - got, i64(offset + got))
		if n <= 0 {
			return error('short pread at off=${offset + got}: got=${got}/${count} rc=${n}')
		}
		got += u64(n)
	}
}

pub fn (mut l ShardLoader) populate_warm_device_ptrs(skip_embed_tokens bool) !int {
	rem_limit := if l.weight_limit > l.weight_cursor {
		l.weight_limit - l.weight_cursor
	} else {
		u64(0)
	}
	base := unsafe { voidptr(u64(l.weight_base) + l.weight_cursor) }
	plan := plan_parallel_shard_preload(l.manifest, base, rem_limit, skip_embed_tokens, preload_chunk_bytes)!
	for name, ptr in plan.tensor_ptrs {
		l.device_ptrs[name] = ptr
	}
	l.weight_cursor += plan.total_aligned
	l.loaded_bytes += plan.total_bytes
	l.loaded_count += plan.tensor_count
	return plan.tensor_count
}

pub fn (mut l ShardLoader) preload_shards_parallel(sp &cuda.StreamPair, skip_embed_tokens bool) !int {
	if l.dry_run || !cuda.is_cuda_enabled() || l.weight_base == unsafe { nil } {
		return 0
	}
	t0 := time.sys_mono_now()
	rem_limit := if l.weight_limit > l.weight_cursor {
		l.weight_limit - l.weight_cursor
	} else {
		u64(0)
	}
	base := unsafe { voidptr(u64(l.weight_base) + l.weight_cursor) }
	plan := plan_parallel_shard_preload(l.manifest, base, rem_limit, skip_embed_tokens, preload_chunk_bytes)!
	if plan.chunks.len == 0 {
		return 0
	}

	is_fuse := is_fuse_filesystem(plan.chunks[0].shard_path)
	max_w := if is_fuse { 1 } else { preload_max_workers }
	num_workers := if plan.chunks.len < max_w {
		plan.chunks.len
	} else {
		max_w
	}
	num_slabs := num_workers * 2
	slab_bytes := preload_chunk_bytes + preload_slab_pad

	mut slabs := []voidptr{len: num_slabs, init: unsafe { nil }}
	mut evs := []cuda.Event{len: num_slabs, init: cuda.Event(unsafe { nil })}
	defer {
		for ev in evs {
			if ev != unsafe { nil } {
				cuda.event_destroy(ev)
			}
		}
		for sptr in slabs {
			if sptr != unsafe { nil } {
				cuda.free_host_pinned(sptr)
			}
		}
	}
	for i := 0; i < num_slabs; i++ {
		slabs[i] = cuda.malloc_host_pinned(slab_bytes)!
		// Note: src/cuda/ffi.v currently exposes only cuda.event_create() (default flags);
		// using cudaEventBlockingSync requires a dedicated helper in src/cuda/.
		evs[i] = cuda.event_create()
	}

	free_ch := chan int{cap: num_slabs}
	work_ch := chan int{cap: plan.chunks.len}
	done_ch := chan PreloadDoneMsg{cap: num_slabs}
	for i := 0; i < num_slabs; i++ {
		free_ch <- i
	}
	for ci := 0; ci < plan.chunks.len; ci++ {
		work_ch <- ci
	}
	work_ch.close()

	chunks_ref := plan.chunks
	slabs_ref := slabs
	mut threads := []thread{cap: num_workers}
	for _ in 0 .. num_workers {
		threads << spawn fn [chunks_ref, slabs_ref, free_ch, work_ch, done_ch] () {
			mut fds := map[string]int{}
			mut raw_buf := []u8{}
			defer {
				for _, fd in fds {
					if fd >= 0 {
						C.posix_fadvise(fd, 0, 0, preload_fadv_dontneed)
						C.close(fd)
					}
				}
			}
			for {
				cidx := <-work_ch or { break }
				slab_idx := <-free_ch or { break }
				ch := chunks_ref[cidx]
				mut err_msg := ''
				mut fd := fds[ch.shard_path] or { -1 }
				if fd < 0 {
					fd = C.open(ch.shard_path.str, C.O_RDONLY, 0)
					if fd < 0 {
						err_msg = 'open failed for ${ch.shard_path}'
					} else {
						C.posix_fadvise(fd, 0, 0, preload_fadv_noreuse)
						fds[ch.shard_path] = fd
					}
				}
				if err_msg.len == 0 && ch.file_len > 0 {
					direct_ok := ch.slices.len == 1 && !ch.slices[0].is_bf16
						&& ch.slices[0].rel_dst_off == 0 && ch.slices[0].file_off == ch.file_start
						&& ch.slices[0].length == ch.file_len && ch.file_len == ch.gpu_len
					if direct_ok {
						pread_exact(fd, slabs_ref[slab_idx], ch.file_len, ch.file_start) or {
							err_msg = err.msg()
						}
					} else {
						if u64(raw_buf.len) < ch.file_len {
							raw_buf = []u8{len: int(ch.file_len)}
						}
						pread_exact(fd, raw_buf.data, ch.file_len, ch.file_start) or {
							err_msg = err.msg()
						}
						if err_msg.len == 0 {
							pack_preload_chunk(raw_buf.data, ch, unsafe { &u8(slabs_ref[slab_idx]) })
						}
					}
					fadv_start := ch.file_start & ~(preload_page_size - 1)
					fadv_end := align_up(ch.file_start + ch.file_len, preload_page_size)
					fadv_len := if fadv_end > fadv_start { fadv_end - fadv_start } else { u64(0) }
					C.posix_fadvise(fd, i64(fadv_start), i64(fadv_len), preload_fadv_dontneed)
				}
				done_ch <- PreloadDoneMsg{
					slab_idx:  slab_idx
					chunk_idx: cidx
					err_msg:   err_msg
				}
			}
		}()
	}

	mut in_flight := []int{cap: num_slabs}
	mut moe_q := new_moe_prefetch_queue(plan.chunks.len)
	mut first_err := ''
	for _ in 0 .. plan.chunks.len {
		msg := <-done_ch
		if msg.err_msg.len > 0 {
			if first_err.len == 0 {
				first_err = msg.err_msg
			}
			free_ch <- msg.slab_idx
			continue
		}
		if first_err.len > 0 {
			free_ch <- msg.slab_idx
			continue
		}
		ch := plan.chunks[msg.chunk_idx]
		for si, sl in ch.slices {
			if sl.name.contains('.experts.') {
				moe_q.enqueue(msg.chunk_idx, si, sl.file_off, sl.length)
			}
		}
		if ch.gpu_len > 0 {
			rc := cuda.memcpy_async(ch.gpu_dst, slabs[msg.slab_idx], ch.gpu_len, cuda.cuda_memcpy_host_to_device, sp.dma)
			if rc != 0 {
				first_err = 'cuda.memcpy_async(preload) failed: rc=${rc}'
				free_ch <- msg.slab_idx
				continue
			}
			rc_rec := cuda.event_record(evs[msg.slab_idx], sp.dma)
			if rc_rec != 0 {
				first_err = 'cuda.event_record(preload) failed: rc=${rc_rec}'
				free_ch <- msg.slab_idx
				continue
			}
			in_flight << msg.slab_idx
			if in_flight.len >= num_workers {
				old := in_flight[0]
				in_flight.delete(0)
				rc_ev := cuda.event_synchronize(evs[old])
				if rc_ev != 0 && first_err.len == 0 {
					first_err = 'cuda.event_synchronize(preload) failed: rc=${rc_ev}'
				}
				moe_q.drain_ready()
				free_ch <- old
			}
		} else {
			moe_q.drain_ready()
			free_ch <- msg.slab_idx
		}
	}
	for old in in_flight {
		rc_ev := cuda.event_synchronize(evs[old])
		if rc_ev != 0 && first_err.len == 0 {
			first_err = 'cuda.event_synchronize(preload drain) failed: rc=${rc_ev}'
		}
		moe_q.drain_ready()
		free_ch <- old
	}
	moe_q.drain_ready()
	free_ch.close()
	for t in threads {
		t.wait()
	}
	rc_sync := cuda.stream_synchronize(sp.dma)
	if rc_sync != 0 && first_err.len == 0 {
		first_err = 'cuda.stream_synchronize(preload) failed: rc=${rc_sync}'
	}
	if first_err.len > 0 {
		return error('preload_shards_parallel failed: ${first_err}')
	}

	for name, ptr in plan.tensor_ptrs {
		l.device_ptrs[name] = ptr
	}
	l.weight_cursor += plan.total_aligned
	l.loaded_bytes += plan.total_bytes
	l.loaded_count += plan.tensor_count

	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	gib := f64(plan.total_bytes) / (1024.0 * 1024.0 * 1024.0)
	gb_s := if elapsed_ms > 0.0 { f64(plan.total_bytes) / (elapsed_ms * 1e6) } else { 0.0 }
	moe_enq, moe_bytes := moe_q.stats()
	moe_suffix := if moe_enq > 0 { ', moe_prefetched=${moe_enq}/${moe_bytes}B' } else { '' }
	println('[loader] parallel preload: ${plan.tensor_count} tensors (${gib:.2f} GiB) in ${elapsed_ms:.0f} ms (${gb_s:.2f} GB/s, workers=${num_workers}, chunks=${plan.chunks.len}${moe_suffix})')
	return plan.tensor_count
}
