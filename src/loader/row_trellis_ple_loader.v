module loader

import math

// Trellis v4 manifest & scale-overlay validation (strict finite/NaN/Inf,
// CRC32 checksum, shared input rotation groups, per-expert codebook table)
// and zero-VRAM hugepage-aligned mmap PLE 4-thread parallel gather planner
// with 4K-aligned DirectBounce low-RAM fallback.

pub const trellis_v4_format_version = u32(4)
pub const ple_gib_bytes = u64(1024) * 1024 * 1024
pub const ple_min_headroom_bytes = u64(1) * ple_gib_bytes
pub const ple_max_headroom_bytes = u64(4) * ple_gib_bytes

pub enum RotationGroup {
	none
	attn_in
	mlp_in
}

pub enum OverlayTensorKind {
	scale
	norm
	side_vector
	discrete_code
}

pub struct TrellisTensorOverlay {
pub:
	name       string
	kind       OverlayTensorKind
	values     []f32
	base_crc32 u32
}

pub struct TrellisManifestHeader {
pub:
	format_version          u32 = trellis_v4_format_version
	required_min_engine_ver u32 = 1
	rotation_groups         map[string]RotationGroup
	expert_codebooks        []u8
	overlays                []TrellisTensorOverlay
	manifest_crc32          u32
}

pub enum PleIoMode {
	hugepage_mmap
	direct_bounce_4k
}

pub struct PlePlannerConfig {
pub:
	total_host_ram_bytes u64
	avail_host_ram_bytes u64
	ple_shard_bytes      u64
	row_bytes            u32 = 512
	num_threads          int = 4
	hugepage_bytes       u64 = 2 * 1024 * 1024
	direct_align_bytes   u64 = 4096
}

pub struct PleThreadRange {
pub:
	thread_id int
	start_idx int
	end_idx   int
	byte_span u64
}

pub struct PleGatherPlan {
pub:
	mode                    PleIoMode
	alignment_bytes         u64
	mapped_vram_bytes       u64
	headroom_threshold_bytes u64
	overlap_behind_layer0   bool
	ranges                  []PleThreadRange
}

// Compute standard IEEE 802.3 CRC32 (reflected polynomial 0xEDB88320).
pub fn trellis_crc32_ieee(data []u8) u32 {
	mut crc := u32(0xffffffff)
	for b in data {
		crc ^= u32(b)
		for bit := 0; bit < 8; bit++ {
			if (crc & 1) != 0 {
				crc = (crc >> 1) ^ u32(0xedb88320)
			} else {
				crc >>= 1
			}
		}
	}
	return ~crc
}

fn push_u32_le_bytes(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

// Compute deterministic canonical IEEE CRC32 over a TrellisManifestHeader's payload fields.
pub fn compute_trellis_manifest_crc32(h &TrellisManifestHeader) u32 {
	mut buf := []u8{}
	push_u32_le_bytes(mut buf, h.format_version)
	push_u32_le_bytes(mut buf, h.required_min_engine_ver)

	// Canonicalize rotation_groups map by sorted key order.
	mut rkeys := h.rotation_groups.keys()
	rkeys.sort()
	push_u32_le_bytes(mut buf, u32(rkeys.len))
	for k in rkeys {
		push_u32_le_bytes(mut buf, u32(k.len))
		for b in k.bytes() {
			buf << b
		}
		buf << u8(int(h.rotation_groups[k]))
	}

	// Per-expert codebook table.
	push_u32_le_bytes(mut buf, u32(h.expert_codebooks.len))
	for cb in h.expert_codebooks {
		buf << cb
	}

	// Scale/norm/side-vector overlays.
	push_u32_le_bytes(mut buf, u32(h.overlays.len))
	for ov in h.overlays {
		push_u32_le_bytes(mut buf, u32(ov.name.len))
		for b in ov.name.bytes() {
			buf << b
		}
		buf << u8(int(ov.kind))
		push_u32_le_bytes(mut buf, ov.base_crc32)
		push_u32_le_bytes(mut buf, u32(ov.values.len))
		for v in ov.values {
			push_u32_le_bytes(mut buf, math.f32_bits(v))
		}
	}
	return trellis_crc32_ieee(buf)
}

// Strictly validate a trellis v4 manifest and its scale overlays:
// 1) format_version == 4 and preflight engine_ver >= required_min_engine_ver
// 2) manifest_crc32 matches canonical payload CRC32
// 3) per-expert codebook IDs within [0, max_codebook_id]
// 4) every overlay refuses discrete_code kind, matches base_tensor_crcs, and is strictly finite (no NaN/Inf).
pub fn validate_trellis_v4_manifest(h &TrellisManifestHeader, engine_ver u32, base_tensor_crcs map[string]u32, max_codebook_id u8) ! {
	if h.format_version != trellis_v4_format_version {
		return error('unsupported trellis manifest version ${h.format_version}, expected ${trellis_v4_format_version}')
	}
	if engine_ver < h.required_min_engine_ver {
		return error('engine version ${engine_ver} below manifest preflight requirement ${h.required_min_engine_ver}')
	}
	calc_crc := compute_trellis_manifest_crc32(h)
	if h.manifest_crc32 != calc_crc {
		return error('manifest CRC32 mismatch: stored=0x${h.manifest_crc32:08x} calc=0x${calc_crc:08x}')
	}
	for e_idx := 0; e_idx < h.expert_codebooks.len; e_idx++ {
		cb := lookup_expert_codebook(h, e_idx)!
		if cb > max_codebook_id {
			return error('expert ${e_idx} codebook id ${cb} exceeds max ${max_codebook_id}')
		}
	}
	mut rkeys := h.rotation_groups.keys()
	rkeys.sort()
	for i := 0; i < rkeys.len; i++ {
		for j := i + 1; j < rkeys.len; j++ {
			ga := h.rotation_groups[rkeys[i]]
			gb := h.rotation_groups[rkeys[j]]
			if ga != .none && ga == gb && !share_input_rotation(h, rkeys[i], rkeys[j]) {
				return error('rotation group consistency error for ${rkeys[i]} and ${rkeys[j]}')
			}
		}
	}
	for ov in h.overlays {
		if ov.name.len == 0 {
			return error('overlay tensor name must be non-empty')
		}
		if ov.kind == .discrete_code {
			return error('overlay ${ov.name} rejected: discrete code overrides are forbidden in scale-overlay manifests')
		}
		if ov.name !in base_tensor_crcs {
			return error('overlay ${ov.name} has no matching base tensor checksum')
		}
		expected_base := base_tensor_crcs[ov.name]
		if ov.base_crc32 != expected_base {
			return error('overlay ${ov.name} base CRC32 mismatch: manifest=0x${ov.base_crc32:08x} base=0x${expected_base:08x}')
		}
		if ov.values.len == 0 {
			return error('overlay ${ov.name} values must be non-empty')
		}
		for i, val in ov.values {
			vf := f64(val)
			if math.is_nan(vf) || math.is_inf(vf, 0) {
				return error('overlay ${ov.name}[${i}] contains non-finite value')
			}
		}
	}
}

// Bounds-checked per-expert codebook lookup from the manifest's U8[E] table.
pub fn lookup_expert_codebook(h &TrellisManifestHeader, expert_idx int) !u8 {
	if expert_idx < 0 || expert_idx >= h.expert_codebooks.len {
		return error('expert_idx ${expert_idx} out of range [0, ${h.expert_codebooks.len})')
	}
	return h.expert_codebooks[expert_idx]
}

// Return true iff two projections belong to the same non-empty shared input rotation group
// (allowing a single shared Hadamard rotation pass for Q/K/V or gate/up).
pub fn share_input_rotation(h &TrellisManifestHeader, tensor_a string, tensor_b string) bool {
	if tensor_a !in h.rotation_groups || tensor_b !in h.rotation_groups {
		return false
	}
	ga := h.rotation_groups[tensor_a]
	gb := h.rotation_groups[tensor_b]
	return ga != .none && ga == gb
}

// Compute the low-RAM headroom threshold: clamp(total_host_ram_bytes / 8, 1 GiB, 4 GiB).
pub fn compute_ple_ram_headroom_threshold(total_host_ram_bytes u64) u64 {
	eighth := total_host_ram_bytes / 8
	if eighth < ple_min_headroom_bytes {
		return ple_min_headroom_bytes
	}
	if eighth > ple_max_headroom_bytes {
		return ple_max_headroom_bytes
	}
	return eighth
}

fn is_power_of_two_u64(x u64) bool {
	return x > 0 && (x & (x - 1)) == 0
}

// Plan a zero-VRAM host-side PLE gather across up to `num_threads` (default 4) parallel ranges.
// Selects hugepage_mmap when available RAM meets both the clamped headroom threshold and shard size;
// otherwise falls back to 4K-aligned DirectBounce streaming.
pub fn plan_ple_gather(cfg PlePlannerConfig, token_ids []u32) !PleGatherPlan {
	if cfg.row_bytes == 0 {
		return error('row_bytes must be > 0')
	}
	if cfg.num_threads <= 0 {
		return error('num_threads must be > 0')
	}
	if cfg.ple_shard_bytes == 0 {
		return error('ple_shard_bytes must be > 0')
	}
	if !is_power_of_two_u64(cfg.hugepage_bytes) || cfg.hugepage_bytes < 4096 {
		return error('hugepage_bytes must be a power of two >= 4096')
	}
	if !is_power_of_two_u64(cfg.direct_align_bytes) || cfg.direct_align_bytes < 512 {
		return error('direct_align_bytes must be a power of two >= 512')
	}

	threshold := compute_ple_ram_headroom_threshold(cfg.total_host_ram_bytes)
	use_direct_bounce := cfg.avail_host_ram_bytes < threshold || cfg.avail_host_ram_bytes < cfg.ple_shard_bytes
	mode := if use_direct_bounce { PleIoMode.direct_bounce_4k } else { PleIoMode.hugepage_mmap }
	align := if use_direct_bounce { cfg.direct_align_bytes } else { cfg.hugepage_bytes }

	// Partition token_ids across up to cfg.num_threads disjoint contiguous ranges.
	n := token_ids.len
	active_threads := if n == 0 {
		0
	} else if n < cfg.num_threads {
		n
	} else {
		cfg.num_threads
	}
	mut ranges := []PleThreadRange{cap: active_threads}
	if active_threads > 0 {
		base_chunk := n / active_threads
		rem := n % active_threads
		mut cur := 0
		for t := 0; t < active_threads; t++ {
			len_t := base_chunk + if t < rem { 1 } else { 0 }
			ranges << PleThreadRange{
				thread_id: t
				start_idx: cur
				end_idx:   cur + len_t
				byte_span: u64(len_t) * u64(cfg.row_bytes)
			}
			cur += len_t
		}
	}

	return PleGatherPlan{
		mode:                     mode
		alignment_bytes:          align
		mapped_vram_bytes:        0
		headroom_threshold_bytes: threshold
		overlap_behind_layer0:    true
		ranges:                   ranges
	}
}

// Execute a planned PLE gather against a host shard buffer into a contiguous row-packed output.
// Both hugepage_mmap and direct_bounce_4k modes produce bit-identical output rows;
// direct_bounce_4k stages each read through a 4K-aligned bounce window.
pub fn execute_ple_gather_cpu(shard []u8, token_ids []u32, row_bytes u32, plan &PleGatherPlan) ![]u8 {
	if row_bytes == 0 {
		return error('row_bytes must be > 0')
	}
	rb := int(row_bytes)
	if token_ids.len == 0 {
		return []u8{}
	}
	// Verify plan ranges cover [0, token_ids.len) contiguously without gaps or overlaps.
	mut expected_start := 0
	for r in plan.ranges {
		if r.start_idx != expected_start || r.end_idx < r.start_idx || r.end_idx > token_ids.len {
			return error('invalid gather range [${r.start_idx}, ${r.end_idx}) at thread ${r.thread_id}')
		}
		expected_start = r.end_idx
	}
	if expected_start != token_ids.len {
		return error('gather plan covers ${expected_start} tokens, expected ${token_ids.len}')
	}

	rb_u64 := u64(row_bytes)
	if u64(token_ids.len) > u64(0x7fffffff) / rb_u64 {
		return error('gather output size overflow: tokens=${token_ids.len} row_bytes=${row_bytes}')
	}
	shard_len_u64 := u64(shard.len)
	mut out := []u8{len: token_ids.len * rb}
	if plan.mode == .direct_bounce_4k {
		align := int(plan.alignment_bytes)
		if align <= 0 {
			return error('invalid direct_bounce alignment')
		}
		// 4K-aligned bounce buffer sizing: enough to cover any row spanning an alignment boundary.
		bounce_len := ((rb + align - 1) / align + 1) * align
		mut bounce := []u8{len: bounce_len}
		for r in plan.ranges {
			for idx := r.start_idx; idx < r.end_idx; idx++ {
				tok_u64 := u64(token_ids[idx])
				if tok_u64 > shard_len_u64 / rb_u64 {
					return error('token_id ${token_ids[idx]} row offset overflow for shard len ${shard.len}')
				}
				src_off_u64 := tok_u64 * rb_u64
				if src_off_u64 > shard_len_u64 || rb_u64 > shard_len_u64 - src_off_u64 {
					return error('token_id ${token_ids[idx]} row out of shard bounds')
				}
				src_off := int(src_off_u64)
				aligned_off := (src_off / align) * align
				in_block_off := src_off - aligned_off
				mut read_end := aligned_off + bounce_len
				if read_end > shard.len {
					read_end = shard.len
				}
				read_n := read_end - aligned_off
				for k := 0; k < read_n; k++ {
					bounce[k] = shard[aligned_off + k]
				}
				dst_off := idx * rb
				for k := 0; k < rb; k++ {
					out[dst_off + k] = bounce[in_block_off + k]
				}
			}
		}
	} else {
		for r in plan.ranges {
			for idx := r.start_idx; idx < r.end_idx; idx++ {
				tok_u64 := u64(token_ids[idx])
				if tok_u64 > shard_len_u64 / rb_u64 {
					return error('token_id ${token_ids[idx]} row offset overflow for shard len ${shard.len}')
				}
				src_off_u64 := tok_u64 * rb_u64
				if src_off_u64 > shard_len_u64 || rb_u64 > shard_len_u64 - src_off_u64 {
					return error('token_id ${token_ids[idx]} row out of shard bounds')
				}
				src_off := int(src_off_u64)
				dst_off := idx * rb
				for k := 0; k < rb; k++ {
					out[dst_off + k] = shard[src_off + k]
				}
			}
		}
	}
	return out
}
