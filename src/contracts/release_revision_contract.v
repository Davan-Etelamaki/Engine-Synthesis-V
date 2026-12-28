// Branded positive-integer release revision contract and build-time pinned
// publisher public-key verification (A2-N8). Fails closed on zero/negative/
// regressed revisions, placeholder/all-zero keys, and constant-time mismatches.
module contracts

pub struct ReleaseRevision {
pub:
	value i64
}

pub fn new_release_revision(v i64) !ReleaseRevision {
	if v <= 0 {
		return error('release_revision: revision must be a positive integer (got ${v})')
	}
	return ReleaseRevision{
		value: v
	}
}

pub fn (r ReleaseRevision) must_advance_from(prev ReleaseRevision) ! {
	if r.value <= 0 || prev.value <= 0 {
		return error('release_revision: invalid non-positive revision comparison')
	}
	if r.value <= prev.value {
		return error('release_revision: revision ${r.value} must strictly advance past ${prev.value}')
	}
}

pub struct PublisherKeyPin {
pub:
	hex   string
	bytes [32]u8
}

fn hex_nibble_contract(ch u8) int {
	if ch >= `0` && ch <= `9` {
		return int(ch - `0`)
	}
	if ch >= `a` && ch <= `f` {
		return int(ch - `a` + 10)
	}
	if ch >= `A` && ch <= `F` {
		return int(ch - `A` + 10)
	}
	return -1
}

// parse_pinned_pubkey_hex validates an exact 64-hex (32-byte) publisher pubkey,
// rejecting wildcards, placeholders, non-hex chars, and all-zero / all-0xff keys.
pub fn parse_pinned_pubkey_hex(raw_hex string) !PublisherKeyPin {
	trimmed := raw_hex.trim_space()
	if trimmed.len != 64 {
		return error('publisher_key_pin: expected exact 64 hex chars (got ${trimmed.len})')
	}
	mut out := [32]u8{}
	mut all_zero := true
	mut all_ff := true
	for i := 0; i < 32; i++ {
		hi := hex_nibble_contract(trimmed[i * 2])
		lo := hex_nibble_contract(trimmed[i * 2 + 1])
		if hi < 0 || lo < 0 {
			return error('publisher_key_pin: invalid hex character at byte ${i}')
		}
		b := u8((hi << 4) | lo)
		out[i] = b
		if b != 0x00 {
			all_zero = false
		}
		if b != 0xff {
			all_ff = false
		}
	}
	if all_zero || all_ff {
		return error('publisher_key_pin: degenerate constant key rejected')
	}
	return PublisherKeyPin{
		hex:   trimmed.to_lower()
		bytes: out
	}
}

// verify_publisher_pubkey_pin performs constant-time comparison against the
// build-time pinned publisher public key.
pub fn verify_publisher_pubkey_pin(expected &PublisherKeyPin, candidate_hex string) ! {
	cand := parse_pinned_pubkey_hex(candidate_hex)!
	mut diff := u8(0)
	for i := 0; i < 32; i++ {
		diff |= expected.bytes[i] ^ cand.bytes[i]
	}
	if diff != 0 {
		return error('publisher_key_pin: candidate publisher pubkey does not match pinned key')
	}
}
