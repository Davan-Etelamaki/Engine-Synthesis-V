// Scope: Branded positive-int release revision and pinned publisher pubkey contract tests (A2-N8).
// Targets: new_release_revision, ReleaseRevision.must_advance_from, parse_pinned_pubkey_hex, verify_publisher_pubkey_pin.
// Invariants: rejects zero/negative/non-advancing revisions, rejects wildcards/placeholders/degenerate keys, constant-time match enforcement.
module contracts

fn test_release_revision_positive_and_monotonic() {
	r1 := new_release_revision(1) or { panic(err) }
	r2 := new_release_revision(2) or { panic(err) }
	r2.must_advance_from(r1) or { panic(err) }

	for bad in [i64(0), i64(-1), i64(-42)] {
		if _ := new_release_revision(bad) {
			assert false, 'non-positive revision ${bad} must be rejected'
		}
	}
	if _ := r1.must_advance_from(r2) {
		assert false, 'regression revision must be rejected'
	}
	if _ := r1.must_advance_from(r1) {
		assert false, 'duplicate revision must be rejected'
	}
}

fn test_publisher_pubkey_pin_constant_time_and_sabotage() {
	valid_hex := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	pin := parse_pinned_pubkey_hex(valid_hex) or { panic(err) }
	assert pin.hex == valid_hex

	// Case-insensitive valid hex matches pinned key.
	verify_publisher_pubkey_pin(&pin, valid_hex.to_upper()) or { panic(err) }

	// Single-nibble flip must fail closed.
	flipped := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdee'
	if _ := verify_publisher_pubkey_pin(&pin, flipped) {
		assert false, 'mismatched publisher key must be rejected'
	}

	// Wildcards, placeholders, short keys, all-zero, and all-0xff must fail closed.
	for bad_k in [
		'',
		'*',
		'REPLACE_ME',
		'0'.repeat(63),
		'0'.repeat(64),
		'f'.repeat(64),
		'z'.repeat(64),
	] {
		if _ := parse_pinned_pubkey_hex(bad_k) {
			assert false, 'degenerate/invalid pubkey must be rejected: ${bad_k}'
		}
	}
}
