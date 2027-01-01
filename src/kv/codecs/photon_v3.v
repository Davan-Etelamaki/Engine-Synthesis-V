module codecs

import contracts
import cuda

// ---- PHOTON v3 Post-L2 8x Prefill Compression ----

pub struct PhotonV3Config {
pub:
	enabled              bool
	compress_ratio       int = 8
	exact_prefix_layers  int = 3
	exact_tail_tokens    int = 512
	pinned_system_tokens int
}

pub struct PhotonV3Plan {
pub:
	exact_prefix_end    int
	compressed_chunks   int
	exact_tail_start    int
	effective_kv_tokens int
}

pub fn (c PhotonV3Config) is_exact_layer(layer_idx int) bool {
	if !c.enabled {
		return true
	}
	return layer_idx < c.exact_prefix_layers
}

// Plan PHOTON v3 prefill layout:
// - [0, exact_prefix_end): 100% exact pinned system + tools prefix
// - [exact_prefix_end, exact_tail_start): compressed 8x into compressed_chunks
// - [exact_tail_start, seq_len): 100% exact tail tokens
pub fn plan_photon_v3_prefill(seq_len int, cfg PhotonV3Config) PhotonV3Plan {
	if seq_len <= 0 {
		return PhotonV3Plan{}
	}
	ratio := if cfg.compress_ratio > 1 { cfg.compress_ratio } else { 1 }
	if !cfg.enabled || ratio <= 1 {
		return PhotonV3Plan{
			exact_prefix_end:    seq_len
			compressed_chunks:   0
			exact_tail_start:    seq_len
			effective_kv_tokens: seq_len
		}
	}
	pinned := if cfg.pinned_system_tokens > 0 { cfg.pinned_system_tokens } else { 0 }
	tail := if cfg.exact_tail_tokens > 0 { cfg.exact_tail_tokens } else { 0 }

	if pinned + tail >= seq_len {
		prefix_end := if pinned < seq_len { pinned } else { seq_len }
		return PhotonV3Plan{
			exact_prefix_end:    prefix_end
			compressed_chunks:   0
			exact_tail_start:    prefix_end
			effective_kv_tokens: seq_len
		}
	}

	middle_len := seq_len - pinned - tail
	chunks := middle_len / ratio
	if chunks <= 0 {
		return PhotonV3Plan{
			exact_prefix_end:    pinned
			compressed_chunks:   0
			exact_tail_start:    pinned
			effective_kv_tokens: seq_len
		}
	}

	// Keep any remainder (< ratio) at the start of the exact tail so every compressed chunk is exact-width.
	tail_start := pinned + chunks * ratio
	exact_tail_len := seq_len - tail_start
	return PhotonV3Plan{
		exact_prefix_end:    pinned
		compressed_chunks:   chunks
		exact_tail_start:    tail_start
		effective_kv_tokens: pinned + chunks + exact_tail_len
	}
}

// ---- Guest Mode (<= 90 MiB Side-Request VRAM Spill/Restore) ----

pub const guest_mode_max_spill_bytes = contracts.guest_mode_max_spill_bytes

pub struct GuestSpilledSlice {
pub:
	page_id    int
	byte_count u64
	host_buf   []u8
}

pub struct GuestModeGuard {
pub:
	max_spill_bytes u64 = guest_mode_max_spill_bytes
pub mut:
	active        bool
	spilled_bytes u64
	slices        []GuestSpilledSlice
}

pub fn new_guest_mode_guard(max_spill_bytes u64) GuestModeGuard {
	cap := if max_spill_bytes > 0 { max_spill_bytes } else { guest_mode_max_spill_bytes }
	return GuestModeGuard{
		max_spill_bytes: cap
		slices:          []GuestSpilledSlice{}
	}
}

pub fn (g &GuestModeGuard) can_spill(bytes u64) bool {
	return bytes > 0 && g.spilled_bytes + bytes <= g.max_spill_bytes
}

pub fn (g &GuestModeGuard) spilled_page_count() int {
	return g.slices.len
}

pub fn (mut g GuestModeGuard) spill_page(page_id int, page_data []u8) ! {
	if page_data.len == 0 {
		return error('guest mode cannot spill empty page ${page_id}')
	}
	bytes := u64(page_data.len)
	if g.spilled_bytes + bytes > g.max_spill_bytes {
		return error('guest mode spill cap exceeded: ${g.spilled_bytes + bytes} > ${g.max_spill_bytes} bytes')
	}
	for s in g.slices {
		if s.page_id == page_id {
			return error('guest mode page ${page_id} is already spilled')
		}
	}
	g.slices << GuestSpilledSlice{
		page_id:    page_id
		byte_count: bytes
		host_buf:   page_data.clone()
	}
	g.spilled_bytes += bytes
	g.active = true
}

pub fn (mut g GuestModeGuard) spill_device_page(page_id int, dev_ptr voidptr, bytes u64, stream cuda.Stream) ! {
	if bytes == 0 {
		return error('guest mode cannot spill zero bytes for page ${page_id}')
	}
	if bytes > u64(0x7fffffff) {
		return error('guest mode spill size exceeds int max for page ${page_id}: ${bytes}')
	}
	if bytes > g.max_spill_bytes || g.spilled_bytes > g.max_spill_bytes - bytes {
		return error('guest mode spill cap exceeded for page ${page_id}: ${bytes} bytes')
	}
	for s in g.slices {
		if s.page_id == page_id {
			return error('guest mode page ${page_id} is already spilled')
		}
	}
	if !cuda.is_cuda_enabled() || dev_ptr == unsafe { nil } {
		return error('guest mode device spill requires CUDA and non-nil dev_ptr for page ${page_id}')
	}
	mut host_buf := []u8{len: int(bytes)}
	rc := cuda.memcpy_async(host_buf.data, dev_ptr, bytes, cuda.cuda_memcpy_device_to_host, stream)
	if rc != 0 {
		return error('guest mode D2H spill failed for page ${page_id}: rc=${rc}')
	}
	rc_s := cuda.stream_synchronize(stream)
	if rc_s != 0 {
		return error('guest mode D2H sync failed for page ${page_id}: rc=${rc_s}')
	}
	g.slices << GuestSpilledSlice{
		page_id:    page_id
		byte_count: bytes
		host_buf:   host_buf
	}
	g.spilled_bytes += bytes
	g.active = true
}

pub fn (mut g GuestModeGuard) restore_all() map[int][]u8 {
	mut restored := map[int][]u8{}
	for s in g.slices {
		restored[s.page_id] = s.host_buf.clone()
	}
	g.slices.clear()
	g.spilled_bytes = 0
	g.active = false
	return restored
}

pub fn (mut g GuestModeGuard) restore_device_page(page_id int, dev_ptr voidptr, stream cuda.Stream) !bool {
	for i, s in g.slices {
		if s.page_id == page_id {
			if !cuda.is_cuda_enabled() || dev_ptr == unsafe { nil } {
				return error('guest mode device restore requires CUDA and non-nil dev_ptr for page ${page_id}')
			}
			rc := cuda.memcpy_async(dev_ptr, s.host_buf.data, s.byte_count, cuda.cuda_memcpy_host_to_device, stream)
			if rc != 0 {
				return error('guest mode H2D restore failed for page ${page_id}: rc=${rc}')
			}
			rc_s := cuda.stream_synchronize(stream)
			if rc_s != 0 {
				return error('guest mode H2D sync failed for page ${page_id}: rc=${rc_s}')
			}
			if g.spilled_bytes >= s.byte_count {
				g.spilled_bytes -= s.byte_count
			} else {
				g.spilled_bytes = 0
			}
			g.slices.delete(i)
			g.active = g.slices.len > 0
			return true
		}
	}
	return false
}
