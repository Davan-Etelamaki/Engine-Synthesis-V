// Scope: Positive and sabotage unit tests for SHA-256 prefix-16 hashed
// hygiene deny-list matching: runtime-constructed blocked tokens match
// case-insensitively with boundary validation, while clean inputs pass.
module main

import os

fn test_hashed_hygiene_matcher_positive_and_negative() {
	m := new_hashed_hygiene_matcher()
	clean := 'pub fn render_frame(w int, h int) string { return "ok" }\n'
	assert m.find_all(clean.bytes()).len == 0

	// Construct forbidden test samples dynamically at runtime (never verbatim literals in source).
	home_tok := '/' + 'ho' + 'me/' + 'alice/file.txt'
	hits_home := m.find_all(home_tok.bytes())
	mut home_ok := false
	for h in hits_home {
		ok, is_ip := validate_hygiene_match(home_tok.bytes(), h, false)
		if ok && !is_ip {
			home_ok = true
		}
	}
	assert home_ok, 'expected hashed match for home path pattern'

	// Case-insensitive match.
	home_upper := '/' + 'HO' + 'ME/' + 'Bob/notes.txt'
	mut upper_ok := false
	for h in m.find_all(home_upper.bytes()) {
		ok, _ := validate_hygiene_match(home_upper.bytes(), h, false)
		if ok {
			upper_ok = true
		}
	}
	assert upper_ok, 'expected case-insensitive hashed match'

	// Internal host token boundary check in filenames.
	host_bad := 'deploy_' + 'do' + 't26' + '.sh'
	assert has_internal_host_in_name(host_bad)
	assert !has_internal_host_in_name('nota' + 'do' + 't260' + '.sh')

	// Self-scan: scan_hygiene.v itself must produce 0 valid hygiene hits!
	self_raw := os.read_bytes('tools/gate_scan/scan_hygiene.v') or {
		assert false, 'cannot read scan_hygiene.v: ${err}'
		return
	}
	for h in m.find_all(self_raw) {
		ok, _ := validate_hygiene_match(self_raw, h, false)
		assert !ok, 'scan_hygiene.v must not embed blocked token (pat_idx=${h.pat_idx})'
	}
}
