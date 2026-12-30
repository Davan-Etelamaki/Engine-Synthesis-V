// Scope: Provenance-bound release receipt verifier for
// .reviews/latest_review_receipt.json and .reviews/latest_verify_receipt.json.
// Fails closed on missing files, malformed JSON, non-hex/mismatched digests,
// findings_count != 0, cuda_gpu_test_pass != true, or missing required fields.
module main

import json2
import os

struct ReceiptVerifyResult {
pub:
	ok     bool
	errors []string
}

fn is_lower_hex64(s string) bool {
	if s.len != 64 {
		return false
	}
	for ch in s {
		if !((ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`)) {
			return false
		}
	}
	return true
}

fn verify_review_receipt_json_for_phase(raw string, expected_tree_sha string, phase string) ReceiptVerifyResult {
	if phase != 'pre-swap' && phase != 'post-swap' {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['invalid phase "${phase}" (expected pre-swap or post-swap)']
		}
	}
	mut errs := []string{}
	validate_receipt_json_strict(raw) or {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['review receipt pre-parse rejected: ${err}']
		}
	}
	decoded := json2.decode[json2.Any](raw) or {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['malformed review receipt JSON: ${err}']
		}
	}
	m := decoded.as_map()
	if m.len == 0 {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['review receipt must be a non-empty JSON object']
		}
	}
	tree_any := m['source_tree_sha256'] or {
		errs << 'missing source_tree_sha256'
		json2.Any('')
	}
	tree_sha := tree_any.str()
	if !is_lower_hex64(tree_sha) {
		errs << 'invalid source_tree_sha256 format (expected 64 lowercase hex chars)'
	} else if expected_tree_sha.len > 0 && tree_sha != expected_tree_sha {
		errs << 'stale source_tree_sha256: got ${tree_sha}, expected ${expected_tree_sha}'
	}
	if f_any := m['findings_count'] {
		if f_any is i8 || f_any is i16 || f_any is int || f_any is i64 || f_any is u8 || f_any is u16
			|| f_any is u32 || f_any is u64 {
			fc := f_any.i64()
			if fc != 0 {
				errs << 'findings_count must be 0, got ${fc}'
			}
		} else if f_any is f64 {
			// V's json2 decodes JSON integers inside Any as f64; verify exact zero and reject fractional literals.
			if f_any != 0.0 || raw.contains('"findings_count":0.')
				|| raw.contains('"findings_count": 0.') {
				errs << 'findings_count must be integer 0, got ${f_any}'
			}
		} else {
			errs << 'findings_count must be an integer, got ${f_any.type_name()}'
		}
	} else {
		errs << 'missing findings_count'
	}
	if g_any := m['cuda_gpu_test_pass'] {
		if g_any is bool {
			if !g_any {
				errs << 'cuda_gpu_test_pass must be true'
			}
		} else {
			errs << 'cuda_gpu_test_pass must be a boolean'
		}
	} else {
		errs << 'missing cuda_gpu_test_pass'
	}
	if art_any := m['artifact_sha256'] {
		if art_any is string {
			if !is_lower_hex64(art_any) {
				errs << 'invalid artifact_sha256 format'
			}
		} else {
			errs << 'artifact_sha256 must be a 64-char lowercase hex string'
		}
	}
	mut receipt_phase := 'post-swap'
	mut receipt_phase_valid := true
	if p_any := m['phase'] {
		if p_any is string {
			if p_any != 'pre-swap' && p_any != 'post-swap' {
				errs << 'invalid receipt phase "${p_any}" (expected pre-swap or post-swap)'
				receipt_phase_valid = false
			} else {
				receipt_phase = p_any
			}
		} else {
			errs << 'receipt phase must be a string (expected pre-swap or post-swap)'
			receipt_phase_valid = false
		}
	}
	if receipt_phase_valid {
		if phase == 'post-swap' && receipt_phase == 'pre-swap' {
			errs << 'receipt phase is "pre-swap" (expected post-swap)'
		}
		if receipt_phase == 'pre-swap' {
			if l_any := m['live_behavioral_pass'] {
				if l_any is bool {
					if l_any {
						errs << 'pre-swap receipt live_behavioral_pass must be false'
					}
				} else {
					errs << 'live_behavioral_pass must be a boolean'
				}
			} else {
				errs << 'missing live_behavioral_pass'
			}
			if 'e2e_receipt_sha256' in m {
				errs << 'pre-swap receipt must omit e2e_receipt_sha256'
			}
		} else {
			if l_any := m['live_behavioral_pass'] {
				if l_any is bool {
					if !l_any {
						errs << 'post-swap receipt live_behavioral_pass must be true'
					}
				} else {
					errs << 'live_behavioral_pass must be a boolean'
				}
			} else {
				errs << 'missing live_behavioral_pass'
			}
			if e_any := m['e2e_receipt_sha256'] {
				if e_any is string {
					if !is_lower_hex64(e_any) {
						errs << 'invalid e2e_receipt_sha256 format (expected 64 lowercase hex chars)'
					}
				} else {
					errs << 'e2e_receipt_sha256 must be a 64-char lowercase hex string'
				}
			} else {
				errs << 'missing e2e_receipt_sha256'
			}
		}
	}
	return ReceiptVerifyResult{
		ok:     errs.len == 0
		errors: errs
	}
}

fn verify_verify_receipt_json(raw string, expected_tree_sha string) ReceiptVerifyResult {
	mut errs := []string{}
	validate_receipt_json_strict(raw) or {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['verify receipt pre-parse rejected: ${err}']
		}
	}
	decoded := json2.decode[json2.Any](raw) or {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['malformed verify receipt JSON: ${err}']
		}
	}
	m := decoded.as_map()
	if m.len == 0 {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['verify receipt must be a non-empty JSON object']
		}
	}
	tree_any := m['source_tree_sha256'] or {
		errs << 'missing source_tree_sha256'
		json2.Any('')
	}
	tree_sha := tree_any.str()
	if !is_lower_hex64(tree_sha) {
		errs << 'invalid source_tree_sha256 format'
	} else if expected_tree_sha.len > 0 && tree_sha != expected_tree_sha {
		errs << 'stale source_tree_sha256: got ${tree_sha}, expected ${expected_tree_sha}'
	}
	has_status := 'status' in m
	has_verdict := 'verdict' in m
	if !has_status && !has_verdict {
		errs << 'missing status/verdict'
	} else {
		mut st_val := ''
		mut vd_val := ''
		if has_status {
			st_any := m['status'] or { json2.Any('') }
			if st_any is string {
				st_val = st_any
				if st_val != 'PASS' && st_val != 'GREEN' {
					errs << 'verify receipt status must be PASS/GREEN, got ${st_val}'
				}
			} else {
				errs << 'verify receipt status must be a string'
			}
		}
		if has_verdict {
			vd_any := m['verdict'] or { json2.Any('') }
			if vd_any is string {
				vd_val = vd_any
				if vd_val != 'PASS' && vd_val != 'GREEN' {
					errs << 'verify receipt verdict must be PASS/GREEN, got ${vd_val}'
				}
			} else {
				errs << 'verify receipt verdict must be a string'
			}
		}
		if has_status && has_verdict && st_val.len > 0 && vd_val.len > 0 && st_val != vd_val {
			errs << 'conflicting status and verdict in verify receipt: "${st_val}" != "${vd_val}"'
		}
	}
	if art_any := m['artifact_sha256'] {
		if art_any is string {
			if !is_lower_hex64(art_any) {
				errs << 'invalid artifact_sha256 format'
			}
		} else {
			errs << 'artifact_sha256 must be a 64-char lowercase hex string'
		}
	}
	return ReceiptVerifyResult{
		ok:     errs.len == 0
		errors: errs
	}
}

fn verify_receipt_pair_for_phase(review_path string, verify_path string, expected_tree_sha string, phase string) ReceiptVerifyResult {
	if phase != 'pre-swap' && phase != 'post-swap' {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['invalid phase "${phase}" (expected pre-swap or post-swap)']
		}
	}
	mut errs := []string{}
	rev_raw := os.read_file(review_path) or {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['missing review receipt: ${review_path}']
		}
	}
	ver_raw := os.read_file(verify_path) or {
		return ReceiptVerifyResult{
			ok:     false
			errors: ['missing verify receipt: ${verify_path}']
		}
	}
	rr := verify_review_receipt_json_for_phase(rev_raw, expected_tree_sha, phase)
	vr := verify_verify_receipt_json(ver_raw, expected_tree_sha)
	errs << rr.errors
	errs << vr.errors
	if rr.ok && vr.ok && expected_tree_sha.len == 0 {
		rm := (json2.decode[json2.Any](rev_raw) or { json2.Any('') }).as_map()
		vm := (json2.decode[json2.Any](ver_raw) or { json2.Any('') }).as_map()
		rs := (rm['source_tree_sha256'] or { json2.Any('') }).str()
		vs := (vm['source_tree_sha256'] or { json2.Any('') }).str()
		if rs != vs {
			errs << 'review/verify source_tree_sha256 mismatch: ${rs} != ${vs}'
		}
	}
	return ReceiptVerifyResult{
		ok:     errs.len == 0
		errors: errs
	}
}

fn main() {
	args := os.args[1..]
	mut review_path := '.reviews/latest_review_receipt.json'
	mut verify_path := '.reviews/latest_verify_receipt.json'
	mut expected_sha := ''
	mut phase := 'post-swap'
	mut verify_table_path := ''
	mut canonical_hash_path := ''
	mut sidecar_hash_path := ''
	mut i := 0
	for i < args.len {
		match args[i] {
			'--review' {
				if i + 1 >= args.len {
					eprintln('FATAL: --review requires a path')
					exit(2)
				}
				review_path = args[i + 1]
				i += 2
			}
			'--verify' {
				if i + 1 >= args.len {
					eprintln('FATAL: --verify requires a path')
					exit(2)
				}
				verify_path = args[i + 1]
				i += 2
			}
			'--expected-tree-sha' {
				if i + 1 >= args.len {
					eprintln('FATAL: --expected-tree-sha requires a 64-hex SHA256')
					exit(2)
				}
				expected_sha = args[i + 1]
				i += 2
			}
			'--phase' {
				if i + 1 >= args.len {
					eprintln('FATAL: --phase requires pre-swap or post-swap')
					exit(2)
				}
				phase = args[i + 1]
				if phase != 'pre-swap' && phase != 'post-swap' {
					eprintln('FATAL: --phase requires pre-swap or post-swap, got "${phase}"')
					exit(2)
				}
				i += 2
			}
			'--verify-table' {
				if i + 1 >= args.len {
					eprintln('FATAL: --verify-table requires a markdown path')
					exit(2)
				}
				verify_table_path = args[i + 1]
				i += 2
			}
			'--canonical-hash' {
				if i + 1 >= args.len {
					eprintln('FATAL: --canonical-hash requires a JSON path')
					exit(2)
				}
				canonical_hash_path = args[i + 1]
				i += 2
			}
			'--sidecar-hash' {
				if i + 1 >= args.len {
					eprintln('FATAL: --sidecar-hash requires a JSON path')
					exit(2)
				}
				sidecar_hash_path = args[i + 1]
				i += 2
			}
			'-h', '--help' {
				println('Usage: es-receipt-verify [--review <path>] [--verify <path>] [--expected-tree-sha <sha256>] [--phase <pre-swap|post-swap>] [--verify-table <md>] [--canonical-hash <json>] [--sidecar-hash <json>]')
				exit(0)
			}
			else {
				eprintln('FATAL: unknown arg: ${args[i]}')
				exit(2)
			}
		}
	}
	if canonical_hash_path.len > 0 {
		raw := os.read_file(canonical_hash_path) or {
			eprintln('FAIL [canonical-hash] cannot read ${canonical_hash_path}: ${err}')
			exit(1)
		}
		h := canonical_json_sha256(raw) or {
			eprintln('FAIL [canonical-hash] ${err}')
			exit(1)
		}
		println(h)
		exit(0)
	}
	if sidecar_hash_path.len > 0 {
		raw := os.read_file(sidecar_hash_path) or {
			eprintln('FAIL [sidecar-hash] cannot read ${sidecar_hash_path}: ${err}')
			exit(1)
		}
		h := volatile_free_sidecar_sha256(raw) or {
			eprintln('FAIL [sidecar-hash] ${err}')
			exit(1)
		}
		println(h)
		exit(0)
	}
	if verify_table_path.len > 0 {
		md := os.read_file(verify_table_path) or {
			eprintln('FAIL [verify-table] cannot read ${verify_table_path}: ${err}')
			exit(1)
		}
		tres := verify_markdown_tables(md)
		if !tres.ok {
			for e in tres.errors {
				eprintln('FAIL [verify-table] ${e}')
			}
			exit(1)
		}
		println('[PASS] verify-table: markdown tables consistent')
		exit(0)
	}
	res := verify_receipt_pair_for_phase(review_path, verify_path, expected_sha, phase)
	if !res.ok {
		for e in res.errors {
			eprintln('FAIL [receipt-verify] ${e}')
		}
		exit(1)
	}
	println('[PASS] receipt-verify: review and verify receipts valid and provenance-bound')
}
