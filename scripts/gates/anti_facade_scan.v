// anti_facade_scan.v — Compiled scanner for scripts/gates/anti_facade_gate.sh.
// Implements all six anti-facade checks with no external text-scan utilities.
// Module main is split across sibling files anti_facade_scan_lex.v,
// anti_facade_scan_cuda.v, and anti_facade_scan_checks.v.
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
	if failed {
		eprintln('VERDICT: RED')
		exit(1)
	}
	println('VERDICT: GREEN')
}
