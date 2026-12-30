// Scope: Double-buffered PCIe prefix ring, scatter-gather pack/unpack,
// branch write-behind queue, and KV-head streaming retention mask helpers.
module core

import kv.codecs

// ---- D7-10: Double-Buffered PCIe 22.5 MiB Prefix Ring, Scatter-Gather, Branch Write-Behind & PageStamp ----

pub const prefix_ring_slot_bytes = u64(225 * 1024 * 1024 / 10) // 22.5 MiB per double-buffer slot

// 128-bit domain-separated prefix digest (two independent 64-bit mixing lanes).
pub fn prefix_ring_digest128(tokens []u32, salt u64) (u64, u64) {
	mut h0 := u64(0x6a09e667f3bcc908) ^ salt
	mut h1 := u64(0xbb67ae8584caa73b) ^ (salt * 0x9e3779b97f4a7c15)
	for tok in tokens {
		h0 = codecs.splitmix64(h0 ^ u64(tok) ^ 0x517cc1b727220a95)
		h1 = codecs.splitmix64(h1 ^ (u64(tok) * 0xbf58476d1ce4e5b9) ^ h0)
	}
	return h0, h1
}

pub struct AllLayerScatterDesc {
pub:
	layer_idx      int
	offset_in_ring u64
	length         u64
	is_ssm         bool
}

pub struct PrefixRingSlot {
pub mut:
	slot_id     int
	digest_hi   u64
	digest_lo   u64
	used_bytes  u64
	in_flight   bool
	descriptors []AllLayerScatterDesc
	buf         []u8
}

pub const prefix_ring_default_slots = 64

// Multi-slot PCIe pack/unpack prefix ring (default 64 slots matching prefix_ring_records).
pub struct DoubleBufferedPrefixRing {
pub:
	slot_cap_bytes u64 = prefix_ring_slot_bytes
	ring_cap       int = prefix_ring_default_slots
pub mut:
	slots       []PrefixRingSlot
	active_slot int
	packs       u64
	unpacks     u64
}

pub fn new_double_buffered_prefix_ring(slot_cap_bytes u64) DoubleBufferedPrefixRing {
	return new_prefix_ring_with_slots(slot_cap_bytes, prefix_ring_default_slots)
}

pub fn new_prefix_ring_with_slots(slot_cap_bytes u64, ring_slots int) DoubleBufferedPrefixRing {
	raw_cap := if slot_cap_bytes > 0 { slot_cap_bytes } else { prefix_ring_slot_bytes }
	cap_b := if raw_cap > u64(0x7fffffff) { u64(0x7fffffff) } else { raw_cap }
	rcap := if ring_slots >= 2 { ring_slots } else { 2 }
	mut slots := []PrefixRingSlot{cap: rcap}
	for i := 0; i < rcap; i++ {
		slots << PrefixRingSlot{
			slot_id:     i
			descriptors: []AllLayerScatterDesc{}
			buf:         []u8{}
		}
	}
	return DoubleBufferedPrefixRing{
		slot_cap_bytes: cap_b
		ring_cap:       rcap
		slots:          slots
	}
}

// Single-launch all-layer KV + SSM gather into a free (non-in_flight) ring slot.
pub fn (mut r DoubleBufferedPrefixRing) pack_all_layers(tokens []u32, salt u64, kv_layers [][]u8, ssm_layers [][]u8) !(int, u64, u64) {
	eff_cap := if r.slot_cap_bytes > u64(0x7fffffff) {
		u64(0x7fffffff)
	} else {
		r.slot_cap_bytes
	}
	mut total := u64(0)
	for b in kv_layers {
		add := u64(b.len)
		if add > eff_cap || total > eff_cap - add {
			return error('all-layer pack overflows or exceeds prefix ring slot capacity (${eff_cap} B)')
		}
		total += add
	}
	for b in ssm_layers {
		add := u64(b.len)
		if add > eff_cap || total > eff_cap - add {
			return error('all-layer pack overflows or exceeds prefix ring slot capacity (${eff_cap} B)')
		}
		total += add
	}
	if r.slots.len == 0 {
		return error('prefix ring has zero slots')
	}
	mut sid := -1
	start_idx := r.active_slot % r.slots.len
	for step := 0; step < r.slots.len; step++ {
		cand := (start_idx + step) % r.slots.len
		if !r.slots[cand].in_flight {
			sid = cand
			break
		}
	}
	if sid < 0 {
		return error('all ${r.slots.len} prefix ring slots are currently in_flight')
	}
	dhi, dlo := prefix_ring_digest128(tokens, salt)
	mut descs := []AllLayerScatterDesc{cap: kv_layers.len + ssm_layers.len}
	mut packed := []u8{len: int(total)}
	mut off := u64(0)
	for i, b in kv_layers {
		for k := 0; k < b.len; k++ {
			packed[int(off) + k] = b[k]
		}
		descs << AllLayerScatterDesc{
			layer_idx:      i
			offset_in_ring: off
			length:         u64(b.len)
			is_ssm:         false
		}
		off += u64(b.len)
	}
	for i, b in ssm_layers {
		for k := 0; k < b.len; k++ {
			packed[int(off) + k] = b[k]
		}
		descs << AllLayerScatterDesc{
			layer_idx:      i
			offset_in_ring: off
			length:         u64(b.len)
			is_ssm:         true
		}
		off += u64(b.len)
	}
	r.slots[sid] = PrefixRingSlot{
		slot_id:     sid
		digest_hi:   dhi
		digest_lo:   dlo
		used_bytes:  total
		in_flight:   true
		descriptors: descs
		buf:         packed
	}
	r.active_slot = (sid + 1) % r.slots.len
	r.packs++
	return sid, dhi, dlo
}

// release_slot clears a prefix ring slot's buffer, descriptors, digest, and in_flight flag.
pub fn (mut r DoubleBufferedPrefixRing) release_slot(slot_id int) {
	if slot_id < 0 || slot_id >= r.slots.len {
		return
	}
	r.slots[slot_id].buf = []u8{}
	r.slots[slot_id].descriptors = []AllLayerScatterDesc{}
	r.slots[slot_id].used_bytes = 0
	r.slots[slot_id].digest_hi = 0
	r.slots[slot_id].digest_lo = 0
	r.slots[slot_id].in_flight = false
}

pub fn (mut r DoubleBufferedPrefixRing) unpack_all_layers(slot_id int, expected_hi u64, expected_lo u64) !([][]u8, [][]u8) {
	if slot_id < 0 || slot_id >= r.slots.len {
		return error('invalid prefix ring slot_id: ${slot_id} (cap=${r.slots.len})')
	}
	sl := r.slots[slot_id]
	if sl.digest_hi != expected_hi || sl.digest_lo != expected_lo {
		return error('prefix ring digest mismatch on slot ${slot_id}')
	}
	mut kv_out := [][]u8{}
	mut ssm_out := [][]u8{}
	buf_len_u := u64(sl.buf.len)
	for d in sl.descriptors {
		if d.offset_in_ring > buf_len_u || d.length > buf_len_u - d.offset_in_ring
			|| d.offset_in_ring > u64(0x7fffffff)
			|| d.length > u64(0x7fffffff) - d.offset_in_ring {
			return error('corrupt ring descriptor bounds: off=${d.offset_in_ring} len=${d.length} buf=${buf_len_u}')
		}
		start := int(d.offset_in_ring)
		end := int(d.offset_in_ring + d.length)
		chunk := sl.buf[start..end].clone()
		if d.is_ssm {
			ssm_out << chunk
		} else {
			kv_out << chunk
		}
	}
	r.unpacks++
	r.release_slot(slot_id)
	return kv_out, ssm_out
}

pub struct BranchWriteTask {
pub:
	task_id   u64
	fence_id  u64
	branch_id u64
	stamp     PageStamp
	payload   []u8
}

// Branch-point write-behind queue with fence cancellation so superseded branches never write stale pages.
pub struct BranchWriteBehindQueue {
pub mut:
	next_task_id    u64 = 1
	pending         []BranchWriteTask
	pending_bytes   u64
	cancelled_fence map[u64]bool
	committed_count u64
	cancelled_count u64
	dropped_count   u64
}

// duo_retention_fraction_with_mask returns the retained-tail head fraction from
// an optional per-KV-head mask (0=full/quant tail, 1=sink+recent ring only).
pub fn (pt &PageTable) duo_retention_fraction_with_mask(layer_idx int, num_kv_heads int, is_streaming_head []u8) !f64 {
	if num_kv_heads <= 0 {
		return error('kv_head_ring_mask: num_kv_heads must be > 0')
	}
	if is_streaming_head.len == 0 {
		return f64(pt.retrieval_head_count(layer_idx, num_kv_heads)) / f64(num_kv_heads)
	}
	if is_streaming_head.len != num_kv_heads {
		return error('kv_head_ring_mask: mask len ${is_streaming_head.len} != ${num_kv_heads}')
	}
	mut retained := 0
	for kvh in 0 .. num_kv_heads {
		if is_streaming_head[kvh] > 1 {
			return error('kv_head_ring_mask: invalid flag ${is_streaming_head[kvh]} at head ${kvh}')
		}
		if is_streaming_head[kvh] == 0 {
			retained++
		}
	}
	return f64(retained) / f64(num_kv_heads)
}

pub fn new_branch_write_behind_queue() BranchWriteBehindQueue {
	return BranchWriteBehindQueue{
		pending:         []BranchWriteTask{}
		cancelled_fence: map[u64]bool{}
	}
}
