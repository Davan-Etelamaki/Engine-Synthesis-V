// anti_facade_scan.v — Compiled scanner for scripts/gates/safety/anti_facade_gate.sh.
// Implements anti-facade checks 1-7, 10-14, and 15a-15d with no external text-scan utilities.
// Module main is split across sibling files anti_facade_scan_lex.v,
// anti_facade_scan_cuda.v, anti_facade_scan_checks.v, anti_facade_scan_extra_checks.v,
// and anti_facade_scan_c15.v.
module main

import os

fn rel_path(path string, root string) string {
	prefix := root + '/'
	if starts_with_str(path, prefix) {
		return path[prefix.len..path.len]
	}
	return path
}

fn read_text(path string) string {
	return os.read_file(path) or {
		eprintln('[anti_facade_gate] ERROR: cannot read file: ${path}')
		panic('anti_facade_scan read failed')
	}
}

fn walk_dir(dir string, mut out []string) {
	entries := os.ls(dir) or { return }
	for name in entries {
		if name == '.' || name == '..' {
			continue
		}
		p := os.join_path(dir, name)
		if os.is_dir(p) {
			walk_dir(p, mut out)
		} else if os.is_file(p) {
			if ends_with_str(name, '.v') && !ends_with_str(name, '_test.v') {
				out << p
			}
		}
	}
}

fn collect_prod_files(root string) []string {
	mut files := []string{}
	src_dir := os.join_path(root, 'src')
	if !os.is_dir(src_dir) {
		return files
	}
	walk_dir(src_dir, mut files)
	files.sort()
	return files
}

fn load_scanned_files(files []string, root string) []ScannedFile {
	mut scanned := []ScannedFile{cap: files.len}
	for path in files {
		rel := rel_path(path, root)
		content := read_text(path)
		raw_lines := split_lines(content)
		mut stripped := []string{cap: raw_lines.len}
		mut lex := LexState{}
		for raw in raw_lines {
			stripped << strip_comments(raw, mut lex)
		}
		stmts := file_statements_from_stripped(stripped)
		scanned << ScannedFile{
			path:           path
			rel:            rel
			stripped_lines: stripped
			stmts:          stmts
		}
	}
	return scanned
}

fn main() {
	mut root := ''
	mut i := 0
	for i < os.args.len {
		arg := os.args[i]
		if arg == '--root' {
			if i + 1 >= os.args.len {
				eprintln('FATAL: --root requires a directory path')
				exit(2)
			}
			root = os.args[i + 1]
			i += 2
			continue
		}
		if i == 0 {
			i++
			continue
		}
		eprintln('Unknown argument: ${arg}')
		exit(2)
	}
	if root == '' {
		eprintln('FATAL: --root is required')
		exit(2)
	}
	if !os.is_dir(root) {
		eprintln('[anti_facade_gate] ERROR: root does not exist: ${root}')
		exit(2)
	}
	files := collect_prod_files(root)
	mut c1 := []string{}
	mut c2 := []string{}
	mut c3 := []string{}
	mut c4 := []string{}
	mut c5 := []string{}
	mut c6 := []string{}
	mut c7 := []string{}
	mut c10 := []string{}
	mut c11 := []string{}
	mut c12 := []string{}
	mut c13 := []string{}
	mut c14 := []string{}
	mut c15a := []string{}
	mut c15b := []string{}
	mut c15c := []string{}
	mut c15d := []string{}
	if files.len > 0 {
		scanned := load_scanned_files(files, root)
		check_shadow_wiring(scanned, mut c1)
		check_cuda_calls(scanned, mut c2)
		check_discarded_density(scanned, mut c3)
		check_server_fixtures(scanned, mut c4)
		check_write_only_fields(scanned, mut c5)
		c5.sort()
		check_dry_run_facade(scanned, mut c6)
		check_nil_pointer_dispatch_facade(scanned, mut c7)
		c7.sort()
		check_discarded_dummy_args(scanned, mut c10)
		check_write_only_all_fields(scanned, mut c11)
		c11.sort()
		check_unassigned_gating_fields(scanned, mut c12)
		c12.sort()
		check_encode_decode_self_roundtrip(scanned, mut c13)
		check_tautological_const_facades(scanned, mut c14)
		check_literal_array_discard_15a(scanned, mut c15a)
		check_throwaway_new_local_15b(scanned, mut c15b)
		check_env_probe_vector_block_15c(scanned, mut c15c)
		check_unreachable_dry_run_15d(scanned, mut c15d)
	}
	println('=== anti_facade_gate.sh ===')
	println('root: ${root} (files=${files.len})')
	println('check1_shadow_wiring_facade: ${c1.len}')
	println('check2_null_cuda_ffi: ${c2.len}')
	println('check3_discarded_call_density: ${c3.len}')
	println('check4_synthetic_server_fixtures: ${c4.len}')
	println('check5_write_only_last_fields: ${c5.len}')
	println('check6_dry_run_facade: ${c6.len}')
	println('check7_nil_pointer_dispatch_facade: ${c7.len}')
	println('check10_discarded_dummy_literal_args: ${c10.len}')
	println('check11_write_only_struct_fields: ${c11.len}')
	println('check12_unassigned_gating_fields: ${c12.len}')
	println('check13_encode_decode_self_roundtrip: ${c13.len}')
	println('check14_tautological_const_facades: ${c14.len}')
	println('check15a_literal_array_discard: ${c15a.len}')
	println('check15b_throwaway_new_local: ${c15b.len}')
	println('check15c_env_probe_vector_block: ${c15c.len}')
	println('check15d_unreachable_dry_run: ${c15d.len}')
	mut failed := false
	if c1.len > 0 {
		eprintln('[FAIL] CHECK 1 (shadow-state wiring facade):')
		for h in c1 {
			eprintln(h)
		}
		failed = true
	}
	if c2.len > 0 {
		eprintln('[FAIL] CHECK 2 (null-pointer CUDA FFI facade calls):')
		for h in c2 {
			eprintln(h)
		}
		failed = true
	}
	if c3.len > 0 {
		eprintln('[FAIL] CHECK 3 (discarded-call density facade >= 8):')
		for h in c3 {
			eprintln(h)
		}
		failed = true
	}
	if c4.len > 0 {
		eprintln('[FAIL] CHECK 4 (synthetic server route fixtures / sentinels):')
		for h in c4 {
			eprintln(h)
		}
		failed = true
	}
	if c5.len > 0 {
		eprintln('[FAIL] CHECK 5 (write-only last_* struct fields):')
		for h in c5 {
			eprintln(h)
		}
		failed = true
	}
	if c6.len > 0 {
		eprintln('[FAIL] CHECK 6 (hardcoded dry_run: true / synthetic dry_run_* facade helper or call):')
		for h in c6 {
			eprintln(h)
		}
		failed = true
	}
	if c7.len > 0 {
		eprintln('[FAIL] CHECK 7 (nil-pointer dispatch facade: _ = dispatch_* with 0 device-pointer assignments):')
		for h in c7 {
			eprintln(h)
		}
		failed = true
	}
	if c10.len > 0 {
		eprintln('[FAIL] CHECK 10 (discarded-return call with bare literal dummy args):')
		for h in c10 {
			eprintln(h)
		}
		failed = true
	}
	if c11.len > 0 {
		eprintln('[FAIL] CHECK 11 (generalized write-only struct fields):')
		for h in c11 {
			eprintln(h)
		}
		failed = true
	}
	if c12.len > 0 {
		eprintln('[FAIL] CHECK 12 (unassigned gating field guarding new_*/register_*/open_*):')
		for h in c12 {
			eprintln(h)
		}
		failed = true
	}
	if c13.len > 0 {
		eprintln('[FAIL] CHECK 13 (encode_* immediately fed into discarded decode_* self-round-trip):')
		for h in c13 {
			eprintln(h)
		}
		failed = true
	}
	if c14.len > 0 {
		eprintln('[FAIL] CHECK 14 (tautological self-checks / constant-arg normalize_* facades):')
		for h in c14 {
			eprintln(h)
		}
		failed = true
	}
	if c15a.len > 0 {
		eprintln('[FAIL] CHECK 15a (numeric literal array call discarded / note-only / non-escaping):')
		for h in c15a {
			eprintln(h)
		}
		failed = true
	}
	if c15b.len > 0 {
		eprintln('[FAIL] CHECK 15b (throwaway mut x := new_*(...) dropped after method calls):')
		for h in c15b {
			eprintln(h)
		}
		failed = true
	}
	if c15c.len > 0 {
		eprintln('[FAIL] CHECK 15c (ES_*_CHECK/_SELFTEST/_PROBE literal vector block feeding notes/eprintln):')
		for h in c15c {
			eprintln(h)
		}
		failed = true
	}
	if c15d.len > 0 {
		eprintln('[FAIL] CHECK 15d (structurally unreachable nested dry_run condition):')
		for h in c15d {
			eprintln(h)
		}
		failed = true
	}
	if failed {
		eprintln('VERDICT: RED')
		exit(1)
	}
	println('VERDICT: GREEN')
}
