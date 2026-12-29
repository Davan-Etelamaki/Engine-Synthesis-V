module manifest

import encoding.binary

pub const weight_keeper_magic = 'Q4WK0001'

pub fn q4bin_put_u32(mut out []u8, v u32) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
}

pub fn q4bin_put_u64(mut out []u8, v u64) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
	out << u8((v >> 32) & 0xff)
	out << u8((v >> 40) & 0xff)
	out << u8((v >> 48) & 0xff)
	out << u8((v >> 56) & 0xff)
}

pub fn align_up(v u64, align u64) u64 {
	if align == 0 {
		return v
	}
	if (align & (align - 1)) == 0 {
		mask := align - 1
		if v > (~u64(0)) - mask {
			return ~u64(0)
		}
		return (v + mask) & ~mask
	}
	rem := v % align
	if rem == 0 {
		return v
	}
	add := align - rem
	if v > (~u64(0)) - add {
		return ~u64(0)
	}
	return v + add
}

// ---- VMM POSIX FD Weight-Keeper Daemon Protocol (SCM_RIGHTS warm restart) ----

pub struct WeightKeeperHandle {
pub:
	model_fingerprint string
	vmm_fd            int = -1
	total_bytes       u64
	num_tensors       int
	generation        u64
}

pub struct WeightKeeperRegistry {
pub mut:
	handles map[string]WeightKeeperHandle
	hits    u64
	misses  u64
}

pub fn new_weight_keeper_registry() WeightKeeperRegistry {
	return WeightKeeperRegistry{
		handles: map[string]WeightKeeperHandle{}
	}
}

pub fn (mut r WeightKeeperRegistry) register_handle(h WeightKeeperHandle) ! {
	if h.model_fingerprint.len != 64 {
		return error('WeightKeeperHandle requires 64-hex SHA-256 fingerprint, got len=${h.model_fingerprint.len}')
	}
	if h.vmm_fd < 0 {
		return error('WeightKeeperHandle requires valid POSIX fd >= 0, got ${h.vmm_fd}')
	}
	r.handles[h.model_fingerprint] = h
}

pub fn (mut r WeightKeeperRegistry) acquire_warm(fingerprint string) ?WeightKeeperHandle {
	if h := r.handles[fingerprint] {
		r.hits++
		return h
	}
	r.misses++
	return none
}

pub fn (mut r WeightKeeperRegistry) release_handle(fingerprint string) bool {
	if fingerprint in r.handles {
		r.handles.delete(fingerprint)
		return true
	}
	return false
}

pub fn encode_scm_rights_header(h WeightKeeperHandle) []u8 {
	mut out := []u8{cap: 96}
	out << weight_keeper_magic.bytes()
	out << h.model_fingerprint.bytes()
	q4bin_put_u64(mut out, h.total_bytes)
	q4bin_put_u32(mut out, u32(h.num_tensors))
	q4bin_put_u64(mut out, h.generation)
	return out
}

pub fn decode_scm_rights_header(buf []u8, passed_fd int) !WeightKeeperHandle {
	if buf.len < 92 {
		return error('weight-keeper header too small: ${buf.len} B')
	}
	magic := buf[0..8].bytestr()
	if magic != weight_keeper_magic {
		return error('invalid weight-keeper magic: ${magic}')
	}
	if passed_fd < 0 {
		return error('missing SCM_RIGHTS fd (${passed_fd})')
	}
	fp := buf[8..72].bytestr()
	total := binary.little_endian_u64(buf[72..80])
	nt := int(binary.little_endian_u32(buf[80..84]))
	gen := binary.little_endian_u64(buf[84..92])
	return WeightKeeperHandle{
		model_fingerprint: fp
		vmm_fd:            passed_fd
		total_bytes:       total
		num_tensors:       nt
		generation:        gen
	}
}
